# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import ctypes
import functools
import math
import os
import struct
from typing import NamedTuple

import torch

from aiter.jit.core import AITER_ASM_DIR
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.ops.asm.asm_utils import (
    current_raw_stream,
    device_guard,
    get_function,
    launch_co,
)

_DIR = os.path.join(AITER_ASM_DIR, "gfx942", "moe_w4a16")
_HIDDEN = {384: 7168, 768: 7168, 3072: 7168, 2304: 5120}
_TOPK = 6
_EXPERTS = 384
_LOGITS_MAX_ROWS = 16
_SPREAD_MIN_ROWS = {384: 12288, 768: 12288, 3072: 6144, 2304: 6144}


class _Set(NamedTuple):
    max_tokens: float
    name: str
    groups: int
    threads: int
    rows: int
    up: int
    down: int


_SETS = {
    inter: (
        _Set(few, "xs", 304, 512, 16, 2 * up, narrow),
        _Set(512, "s", 608, 512, 16, 2 * up, narrow),
        _Set(2048, "m", 304, 768, 64, up, down),
        _Set(math.inf, "l", 304, 768, 128, up, down),
    )
    for inter, few, up, down, narrow in (
        (384, 8, 3, 7, 28),
        (768, 8, 6, 28, 56),
        (3072, 3, 24, 28, 56),
        (2304, 1, 18, 20, 40),
    )
}


def moe_w4a16_supports(
    hidden: int, inter: int, topk: int, experts: int, act_limit: float | None
) -> bool:
    return (
        inter in _SETS
        and hidden == _HIDDEN[inter]
        and topk == _TOPK
        and experts == _EXPERTS
        and act_limit == 10.0
        and get_gfx_runtime() == "gfx942"
        and get_cu_num() == 304
    )


def _pack_codes(w: torch.Tensor) -> torch.Tensor:
    b = [w[..., i].clone() for i in range(4)]
    v = [b[i // 2] >> 4 if i % 2 else b[i // 2] & 15 for i in range(8)]
    v = [t * ((t & 7) != 0) for t in v]
    for i in range(4):
        w[..., i] = (
            (v[i] & 7)
            | ((v[i] >> 3) << 7)
            | ((v[4 + i] & 7) << 4)
            | ((v[4 + (i + 3) % 4] >> 3) << 3)
        )
    return w


def _pack_scales(s: torch.Tensor) -> torch.Tensor:
    d = [252 - s[..., i] for i in range(4)]
    for i, (a, b) in enumerate(((3, 0), (0, 2), (2, 1), (1, 3))):
        s[..., i] = (d[a] >> 1) | ((d[b] & 1) << 7)
    return s


def _layout_up(w: torch.Tensor, s: torch.Tensor):
    e, n, k = w.shape[0], w.shape[1], w.shape[2] * 2
    b, c = n // 32, k // 128
    w = w.reshape(e, 2, b // 8, 8, 16, c, 4, 2, 4, 2)
    s = s.reshape(e, 2, b, 16, c, 4)
    return (
        _pack_codes(w.permute(0, 2, 5, 3, 1, 8, 4, 6, 7, 9).reshape(e, -1, 4)),
        _pack_scales(s.permute(0, 2, 4, 3, 1, 5).contiguous()),
    )


def _layout_down_narrow(w: torch.Tensor, s: torch.Tensor):
    e, n, k = w.shape[0], w.shape[1], w.shape[2] * 2
    c = k // 128
    w = w.reshape(e, n // 32, 2, 16, c, 4, 2, 4, 2)
    s = s.reshape(e, n // 32, 2, 16, c, 4)
    return (
        _pack_codes(w.permute(0, 1, 4, 2, 7, 3, 5, 6, 8).reshape(e, -1, 4)),
        _pack_scales(s.permute(0, 1, 4, 3, 2, 5).contiguous()),
    )


def _split_rows(t: torch.Tensor) -> torch.Tensor:
    e, n, k = t.shape
    t = t.reshape(e, n // 32, 4, 2, 4, k).permute(0, 3, 1, 2, 4, 5)
    return t.reshape(e, n, k)


def _layout_down_wide(w: torch.Tensor, s: torch.Tensor):
    return _layout_up(_split_rows(w), _split_rows(s))


def _pack_codes_f16(w: torch.Tensor) -> torch.Tensor:
    v = [w[..., i // 2] >> 4 if i % 2 else w[..., i // 2] & 15 for i in range(8)]
    v = [t * ((t & 7) != 0) for t in v]
    for i in (0, 1):
        a, b, c, d = v[i], v[2 + i], v[4 + i], v[6 + i]
        w[..., 2 * i] = (b & 7) | (c & 7) << 3 | (b >> 3) << 6 | (a & 1) << 7
        hi = (a >> 1 & 1) | (c >> 3) << 1 | (d >> 1 & 1) << 2 | (a >> 2 & 1) << 3
        hi |= (d & 1) << 4 | (a >> 3) << 5 | (d >> 2 & 1) << 6 | (d >> 3) << 7
        w[..., 2 * i + 1] = hi
    return w


def _layout_up_f16(w: torch.Tensor, s: torch.Tensor):
    e, n, k = w.shape[0], w.shape[1], w.shape[2] * 2
    b, c = n // 32, k // 128
    w = w.reshape(e, 2, b // 8, 8, 16, c, 2, 2, 2, 4, 2)
    s = s.reshape(e, 2, b, 16, c, 4).permute(0, 2, 4, 3, 1, 5) - 114
    return (
        _pack_codes_f16(
            w.permute(0, 2, 5, 3, 6, 9, 4, 7, 1, 8, 10).reshape(e, -1, 4).contiguous()
        ),
        (s[..., :2] | s[..., 2:] << 4).transpose(-1, -2),
    )


def _layout_down_f16(w: torch.Tensor, s: torch.Tensor):
    return _layout_up_f16(_split_rows(w), _split_rows(s))


def _use_f16(experts: int, inter: int) -> bool:
    return experts == _EXPERTS and inter in (2304, 3072)


def moe_w4a16_prepare(
    w1: torch.Tensor, w2: torch.Tensor, w1_scale: torch.Tensor, w2_scale: torch.Tensor
) -> bool:
    pairs = ((w1, w1_scale), (w2, w2_scale))
    f16 = _use_f16(w1.shape[0], w2.shape[2] * 2)
    if w2.shape[2] * 2 == 2304 and not f16:
        return False
    lo, hi = (114, 128) if f16 else (2, 252)
    scales = []
    for w, s in pairs:
        empty = [((t & 0x77) == 0).view(*s.shape[1:], 16).all(-1) for t in w]
        s = s.masked_fill(torch.stack(empty), 127)
        if bool(((s < lo) | (s > hi)).any()):
            return False
        scales.append(s)
    if f16:
        layouts = (_layout_up_f16, _layout_down_f16)
    elif w2.shape[2] * 2 == 384:
        layouts = (_layout_up, _layout_down_narrow)
    else:
        layouts = (_layout_up, _layout_down_wide)
    for (w, dst), s, layout in zip(pairs, scales, layouts):
        for i in range(0, w.shape[0], 8):
            part = slice(i, i + 8)
            a, b = layout(w[part], s[part])
            w[part] = a.reshape(w[part].shape)
            size = b[0].numel()
            dst.view(-1)[i * size : i * size + b.numel()] = b.reshape(-1)
    return True


@functools.cache
def _args_type(sig: str):
    kinds = {"p": ctypes.c_void_p, "i": ctypes.c_int32}
    fields = [(f"a{i}", kinds[c]) for i, c in enumerate(sig)]
    return type("_Args", (ctypes.Structure,), {"_fields_": fields})


def _launch(co: str, name: str, groups: int, threads: int, *args):
    dev = args[0].device.index
    sig = "".join("i" if isinstance(a, int) else "p" for a in args)
    vals = [a.data_ptr() if isinstance(a, torch.Tensor) else a for a in args]
    launch_co(
        get_function(os.path.join(_DIR, co), f"moe_w4a16_{name}", dev),
        (groups, 1, 1),
        (threads, 1, 1),
        _args_type(sig)(*vals),
        stream=current_raw_stream(dev),
    )


_main = functools.partial(_launch, "moe_w4a16.co")
_main_f32 = functools.partial(_launch, "moe_w4a16_f32.co")
_aux = functools.partial(_launch, "moe_w4a16_aux.co")


def _f16_launchers(hidden: int):
    tag = "" if hidden == 7168 else f"_h{hidden}"
    return tuple(
        functools.partial(_launch, f"moe_w4a16_{part}f16{tag}.co")
        for part in ("", "aux_")
    )


def _check_operands(x, w1, w1_scale, w2, w2_scale, gates, ids, expert_map, out):
    m, e, n = x.shape[0], w1.shape[0], 2 * w2.shape[2]
    hidden = _HIDDEN.get(n, 0)
    device = x.device
    want = [(t, (m, hidden), torch.bfloat16) for t in (x, out)]
    for w, s, rows, cols in (
        (w1, w1_scale, 2 * n, hidden),
        (w2, w2_scale, hidden, n),
    ):
        want += [(w, (e, rows, cols // 2), torch.uint8)]
        want += [(s, (e, rows, cols // 32), torch.uint8)]
    ok = all(
        t.shape == shape
        and t.dtype == dtype
        and t.device == device
        and t.is_contiguous()
        and t.data_ptr() % 4 == 0
        for t, shape, dtype in want
    )
    ok &= n != 2304 or e == _EXPERTS
    if ids is not None:
        ok &= ids.shape == gates.shape == (m, _TOPK)
    ok &= (e,) == (_EXPERTS,) if expert_map is None else expert_map.shape == (_EXPERTS,)
    for t in (gates, ids, expert_map):
        ok &= t is None or t.device == device
    if not (ok and moe_w4a16_supports(hidden, n, _TOPK, _EXPERTS, 10.0)):
        raise ValueError("moe_w4a16: operand shape, dtype or layout not supported")


def moe_w4a16(
    x: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    use_index_add: bool = False,
) -> torch.Tensor:
    """Weights as rewritten by `moe_w4a16_prepare`; `use_index_add` has no effect at 384 x 2304 or 3072."""
    out = torch.empty_like(x) if out is None else out
    _check_operands(
        x, w1, w1_scale, w2, w2_scale, topk_weights, topk_ids, expert_map, out
    )
    m, hidden = x.shape
    inter = w2.shape[2] * 2
    kset = next(k for k in _SETS[inter] if m <= k.max_tokens)
    slots = m * _TOPK
    ids = topk_ids.to(torch.int32).contiguous()
    gates = topk_weights.to(torch.float32).contiguous()
    emap = None if expert_map is None else expert_map.to(torch.int32).contiguous()

    def buf(*shape, dtype=torch.int32):
        return torch.empty(shape, dtype=dtype, device=x.device)

    f16 = _use_f16(w1.shape[0], inter)
    if f16:
        main_f16, aux_f16 = _f16_launchers(hidden)
    use_index_add = use_index_add and not f16
    direct = f16 or (use_index_add and emap is None)
    parts = buf(slots, hidden, dtype=torch.float32 if direct else x.dtype)
    blocks = 2 * _EXPERTS + 8 * (slots // kset.rows) + 64
    row_token = buf(slots + 144)
    row_gate = buf(slots + 144, dtype=torch.float32)
    if use_index_add:
        index = buf(slots, dtype=torch.int64)
        source_row = None if direct else buf(slots)
        rows = (row_token, row_gate, index, source_row, parts if direct else None)
    else:
        slot_row = buf(slots)
        rows = (row_token, row_gate, slot_row)
    up = buf(blocks * kset.up, 4)
    down = buf(blocks * kset.down, 4)
    ends = buf(32)
    mid = buf(slots, inter, dtype=x.dtype)
    spread = slots * w1.shape[0] >= _SPREAD_MIN_ROWS[inter] * _EXPERTS
    grid = (kset.groups, kset.threads)
    order = "_ix" if use_index_add else ""
    wide = kset.name == "l" or (kset.name == "m" and spread)
    if f16:
        act, drop = buf(m, hidden, dtype=torch.float16), buf(m)
    with device_guard(x.device.index):
        if wide:
            segs = 16 * ((slots + 65535) // 65536)
            seg = ((slots + segs - 1) // segs + 1023) // 1024 * 1024
            hist = buf((_EXPERTS + 1) * segs)
            tail = (segs, kset.rows // 16, kset.up, kset.down, 0)
            place = (ids, gates, emap, hist, *rows, m, segs, seg)
            _aux(f"count{order}", segs, 256, ids, emap, hist, m, segs, seg)
            if f16 and kset.name == "m":
                aux_f16("plan2", 1, 512, hist, up, down, ends, *tail[:-1])
            else:
                _aux("plan", 1, 512, hist, up, down, ends, *tail)
            _aux(f"place{order}", segs, 256, *place)
        elif f16 and m <= 4:
            tail = (m, kset.rows, kset.up, kset.down)
            args = (x, act, ids, gates, emap, *rows, up, down, ends, *tail)
            aux_f16("route_f16", 1 + (m + 3) // 4, 256, *args)
        elif f16:
            aux_f16("to_f16", (m + 3) // 4, 256, x, act, drop, m)
            tail = (m, kset.rows, kset.up, kset.down)
            args = (drop, ids, gates, emap, *rows, up, down, ends, *tail)
            aux_f16("route2", 1, 1024, *args)
        else:
            name, threads = ("route_few", 256) if m <= 16 else ("route", 1024)
            tail = (m, kset.rows, kset.up, kset.down)
            args = (ids, gates, emap, *rows, up, down, ends, *tail)
            _aux(name + order, 1, threads, *args)
        if f16:
            if wide:
                aux_f16("to_f16", (m + 3) // 4, 256, x, act, drop, m)
                tasks = up.shape[0]
                aux_f16("mark", (tasks + 3) // 4, 256, up, row_token, drop, ends)
            name = f"up_i{inter}_{kset.name}"
            args = (act, w1, w1_scale, up, row_token, mid, ends, x)
            main_f16(name, *grid, *args)
            name = f"down_i{inter}_{kset.name}"
            args = (mid, w2, w2_scale, down, row_gate, parts, ends[8:], 0)
            main_f16(name, *grid, *args)
            groups = (hidden // 1024 * m + 1) // 2
            aux_f16("sum_f32", groups, 256, parts, slot_row, out, m)
            return out
        name = f"up_i{inter}_{kset.name}"
        _main(name, *grid, x, w1, w1_scale, up, row_token, mid, ends, 0)
        name = f"down_i{inter}_{kset.name}"
        args = (mid, w2, w2_scale, down, row_gate, parts, ends[8:], 0)
        if direct:
            _main_f32(f"{name}_f32", *grid, *args)
        else:
            _main(name, *grid, *args)
        if not use_index_add:
            _aux("sum", (7 * m + 1) // 2, 256, parts, slot_row, gates, out, m, 0)
            return out
        source = parts
        if not direct:
            source = buf(slots, hidden, dtype=torch.float32)
            grid = ((7 * slots + 1) // 2, 256)
            _aux("widen", *grid, parts, source_row, source, slots)
    acc = torch.zeros((m, hidden), dtype=torch.float32, device=x.device)
    return out.copy_(acc.index_add_(0, index, source))


def moe_w4a16_takes_logits(hidden: int, inter: int, rows: int) -> bool:
    """True for 1 to 16 rows of hidden 5120, intermediate 2304, on gfx942 with 304 CUs."""
    return (
        (hidden, inter) == (5120, 2304)
        and 0 < rows <= _LOGITS_MAX_ROWS
        and moe_w4a16_supports(hidden, inter, _TOPK, _EXPERTS, 10.0)
    )


def moe_w4a16_from_logits(
    x: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    logits: torch.Tensor,
    bias: torch.Tensor,
    routed_scale: float = 1.0,
) -> torch.Tensor:
    """Routes to the top 6 of `sqrt(softplus(logits)) + bias`, all 384 experts; see docs/api/operators.rst."""
    out = torch.empty_like(x)
    _check_operands(x, w1, w1_scale, w2, w2_scale, None, None, None, out)
    m, hidden = x.shape
    inter = w2.shape[2] * 2
    if not moe_w4a16_takes_logits(hidden, inter, m):
        raise ValueError(
            f"moe_w4a16_from_logits: takes 1 to {_LOGITS_MAX_ROWS} rows of hidden 5120, "
            f"intermediate 2304; got {m} rows of {hidden}, {inter}"
        )
    for name, t, shape in (
        ("logits", logits, (m, _EXPERTS)),
        ("bias", bias, (_EXPERTS,)),
    ):
        ok = t.shape == shape and t.dtype == torch.float32 and t.device == x.device
        if not (ok and t.is_contiguous()):
            raise ValueError(
                f"moe_w4a16_from_logits: {name} must be contiguous FP32 of shape "
                f"{shape} on {x.device}"
            )

    def buf(*shape, dtype=torch.int32):
        return torch.empty(shape, dtype=dtype, device=x.device)

    kset = next(k for k in _SETS[inter] if m <= k.max_tokens)
    main_f16, aux_f16 = _f16_launchers(hidden)
    select = functools.partial(_launch, f"moe_w4a16_select_h{hidden}.co")
    slots = m * _TOPK
    parts = buf(slots, hidden, dtype=torch.float32)
    blocks = 2 * _EXPERTS + 8 * (slots // kset.rows) + 64
    row_token = buf(slots + 144)
    row_gate = buf(slots + 144, dtype=torch.float32)
    slot_row = buf(slots)
    up = buf(blocks * kset.up, 4)
    down = buf(blocks * kset.down, 4)
    ends = buf(32)
    mid = buf(slots, inter, dtype=x.dtype)
    act = buf(m, hidden, dtype=torch.float16)
    grid = (kset.groups, kset.threads)
    groups = (hidden // 1024 * m + 1) // 2
    scale = struct.unpack("i", struct.pack("f", routed_scale))[0]
    with device_guard(x.device.index):
        args = (x, act, logits, bias, row_token, row_gate, slot_row, up, down, ends)
        tail = (m, kset.rows, kset.up, kset.down, scale)
        select("select_f16", 2, 1024, *args, *tail)
        args = (act, w1, w1_scale, up, row_token, mid, ends, x)
        main_f16(f"up_i{inter}_{kset.name}", *grid, *args)
        args = (mid, w2, w2_scale, down, row_gate, parts, ends[8:], 0)
        main_f16(f"down_i{inter}_{kset.name}", *grid, *args)
        aux_f16("sum_f32", groups, 256, parts, slot_row, out, m)
    return out
