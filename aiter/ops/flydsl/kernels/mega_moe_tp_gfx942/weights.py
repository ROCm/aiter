# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# fmt: off

import contextlib
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .common import MAX_DELTA, delta_dwords_w16

_E8M0_DTYPES = (torch.uint8, getattr(torch, "float8_e8m0fnu", torch.uint8))
_E8M0_NAN = 255
_FP8_FORMATS = (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
_E4M3FN_MAX = 448.0
_SCALE_BLOCKS = (32, 128)
SHARED_NAMES = ("shared_w1", "shared_w1_scale", "shared_w2", "shared_w2_scale")
CONVERT_CHUNK_BYTES = 16 << 20


@dataclass(frozen=True)
class MoeA8W4PtpcWeight:
    w1: torch.Tensor
    w1_delta: torch.Tensor
    w1_scale: torch.Tensor
    shared_w1: torch.Tensor
    shared_w1_scale: torch.Tensor
    shared_w2: torch.Tensor | None
    shared_w2_scale: torch.Tensor | None
    shared_w1_s: torch.Tensor


def _to_w16_layout(q: torch.Tensor, codes: torch.Tensor):
    n, half_k = q.shape
    k = half_k * 2
    kc, kd = k // 128, delta_dwords_w16(k)
    codes = codes.to(torch.int32)
    cmax = codes.amax(dim=-1)
    diff = cmax[:, None] - codes
    nib = torch.stack([q & 0xF, q >> 4], dim=-1).view(n, k // 32, 32)
    nib = nib.masked_fill(nib == 8, 0).masked_fill((diff > MAX_DELTA)[..., None], 0)
    nib = nib.view(n, k // 8, 8)
    out_q = (nib[..., :4] | (nib[..., 4:] << 4)).view(n // 16, 16, k // 32, 16)
    out_q = out_q.permute(0, 2, 1, 3).reshape(-1)
    delta = (diff.clamp(max=MAX_DELTA) * 8).to(torch.uint8).view(n, kc, 4)
    delta = F.pad(delta, (0, 0, 0, kd * 4 - kc))
    out_d = delta.view(n // 16, 16, kd, 4, 4).permute(0, 2, 4, 1, 3).reshape(-1)
    scale = torch.ldexp(torch.ones_like(cmax, dtype=torch.float64), cmax - 132)
    return out_q.contiguous(), out_d.contiguous(), scale.float().contiguous()


def scratch_pool(device):
    device = torch.device(device)
    if device.type != "cuda" or not hasattr(torch.cuda, "MemPool") or not hasattr(torch.cuda, "use_mem_pool"):
        return None
    return torch.cuda.MemPool()


def _scratch(device, pool):
    return contextlib.nullcontext() if pool is None else torch.cuda.use_mem_pool(pool, device=torch.device(device))


def unshuffle_experts(w, e0, e1, rows, cols):
    t = w.view(torch.uint8)[e0:e1].reshape(e1 - e0, rows // 16, cols // 16, 16, 16)
    return t.permute(0, 1, 3, 2, 4).reshape(e1 - e0, rows, cols)


def unshuffle_codes(s, e0, e1, rows, groups):
    sm, sn = s.shape
    t = s.view(torch.uint8).reshape(sm // 32, sn // 8, 4, 16, 2, 2)[e0 * rows // 32 : e1 * rows // 32]
    return t.permute(0, 5, 3, 1, 4, 2).reshape(-1, sn)[:, :groups].reshape(e1 - e0, rows, groups)


def convert_experts(load, experts, rows, half_k, device, pool):
    u8 = torch.uint8
    probe = _to_w16_layout(torch.zeros((16, half_k), dtype=u8), torch.zeros((16, half_k // 16), dtype=u8))
    outs = tuple(torch.empty((experts, t.numel() // 16 * rows), dtype=t.dtype, device=device) for t in probe)
    step = max(1, CONVERT_CHUNK_BYTES // (rows * half_k))
    with _scratch(device, pool):
        for e0 in range(0, experts, step):
            e1 = min(e0 + step, experts)
            q, codes = load(e0, e1)
            parts = _to_w16_layout(q.reshape(-1, half_k), codes.reshape(-1, half_k // 16))
            for out, part in zip(outs, parts):
                out[e0:e1].view(-1).copy_(part)
            del q, codes, parts
    return outs


def _check_codes(codes, experts, rows, groups, device, pool):
    step = max(1, CONVERT_CHUNK_BYTES // (rows * groups))
    with _scratch(device, pool):
        nan = torch.zeros((), dtype=torch.bool, device=device)
        for e0 in range(0, experts, step):
            nan |= (codes(e0, min(e0 + step, experts)) == _E8M0_NAN).any()
        found = bool(nan)
        del nan
    if found:
        raise ValueError("E8M0 scale code 255 (NaN) is not supported")


def _shared_scale_format(name, w, scale):
    rows, cols = w.shape
    shape = tuple(scale.shape)
    if scale.dtype == torch.float32:
        if shape not in ((rows,), (rows, 1)):
            raise ValueError(
                f"{name}_scale: per-row float32 scales of a [{rows}, {cols}] weight are [{rows}] or [{rows}, 1], "
                f"got {list(shape)}"
            )
        return "row"
    if scale.dtype in _E8M0_DTYPES:
        for block in _SCALE_BLOCKS:
            if shape == (-(-rows // block), -(-cols // block)):
                if rows % block or cols % block:
                    raise ValueError(
                        f"{name}_scale: E8M0 scales of {block}x{block} blocks need both weight dimensions to be "
                        f"multiples of {block}, got [{rows}, {cols}]"
                    )
                return block
        raise ValueError(
            f"{name}_scale: E8M0 scales of a [{rows}, {cols}] weight are [{-(-rows // 32)}, {-(-cols // 32)}] "
            f"(32x32 blocks) or [{-(-rows // 128)}, {-(-cols // 128)}] (128x128 blocks), got {list(shape)}"
        )
    raise ValueError(
        f"{name}_scale must be float32 per-row scales ([N] or [N, 1]) or E8M0 scales of 32x32 or 128x128 blocks "
        f"([N/32, K/32] or [N/128, K/128], float8_e8m0fnu or uint8), got {scale.dtype} {list(shape)}"
    )


def _shared_inputs(tensors, hidden, inter):
    missing = [n for n, t in zip(SHARED_NAMES, tensors) if t is None]
    if missing:
        raise ValueError(f"a shared expert needs all of {', '.join(SHARED_NAMES)}; missing {', '.join(missing)}")
    for name, t in zip(SHARED_NAMES, tensors):
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{name} must be a tensor, got {type(t).__name__}")
    w1, s1, w2, s2 = tensors
    for name, w in (("shared_w1", w1), ("shared_w2", w2)):
        if w.dtype not in _FP8_FORMATS or w.dim() != 2:
            raise ValueError(
                f"{name} must be a 2-D float8_e4m3fn (the checkpoint's OCP E4M3) or float8_e4m3fnuz tensor, got "
                f"{w.dtype} {list(w.shape)}"
            )
    if w1.dtype != w2.dtype:
        raise ValueError(f"shared_w1 and shared_w2 must have one FP8 format, got {w1.dtype} and {w2.dtype}")
    formats = {_shared_scale_format("shared_w1", w1, s1), _shared_scale_format("shared_w2", w2, s2)}
    if len(formats) != 1:
        raise ValueError(
            "shared_w1_scale and shared_w2_scale must have one format (both per-row float32, both E8M0 32x32 "
            f"blocks or both E8M0 128x128 blocks), got {s1.dtype} {list(s1.shape)} and {s2.dtype} {list(s2.shape)}"
        )
    want1, want2 = (2 * inter, hidden), (hidden, inter)
    if tuple(w1.shape) != want1 or tuple(w2.shape) != want2:
        raise ValueError(
            f"shared expert shapes must match the routed experts' H = {hidden} and I = {inter}: shared_w1 [2I, H] = "
            f"{list(want1)} (gate rows, then up rows) and shared_w2 [H, I] = {list(want2)}, got "
            f"{list(w1.shape)} and {list(w2.shape)}"
        )
    return formats.pop()


def _e4m3fn_to_fnuz(bits):
    return bits.masked_fill(bits == 0x80, 0).view(torch.float8_e4m3fnuz)


def _fold_rows(v):
    amax = v.abs().amax(dim=1).double()
    a = torch.where(amax > 0, amax, torch.full_like(amax, _E4M3FN_MAX))
    k = torch.ceil(torch.log2(a / _E4M3FN_MAX))
    k = torch.where(a > _E4M3FN_MAX * torch.exp2(k), k + 1, k)
    k = torch.where(a <= _E4M3FN_MAX * torch.exp2(k - 1), k - 1, k)
    scale = torch.exp2(k).float()
    return (v / scale[:, None]).to(torch.float8_e4m3fn), scale


def _shared_rows(name, w, scale, fmt):
    w = w.contiguous()
    bits = w.view(torch.uint8)
    fnuz = w.dtype == torch.float8_e4m3fnuz
    nan = (bits == 0x80) if fnuz else ((bits & 0x7F) == 0x7F)
    if bool(nan.any()):
        raise ValueError(f"{name} holds NaN elements")
    if fmt == "row":
        s = scale.reshape(-1).float()
        if not bool(torch.isfinite(s).all()):
            raise ValueError(f"{name}_scale holds non-finite scales")
        if fnuz:
            return w, s.contiguous()
        return _e4m3fn_to_fnuz(bits), (s * 2).contiguous()
    codes = scale.contiguous().view(torch.uint8)
    if bool((codes == _E8M0_NAN).any()):
        raise ValueError(f"{name}_scale: E8M0 code 255 (NaN) is not supported")
    if fmt > 32:
        codes = codes.repeat_interleave(fmt // 32, 0).repeat_interleave(fmt // 32, 1)
    factor = torch.exp2(codes.float() - 127).repeat_interleave(32, 0).repeat_interleave(32, 1)
    folded, s = _fold_rows(w.float() * factor)
    return _e4m3fn_to_fnuz(folded.view(torch.uint8)), s * 2


def _shuffled(q1, t1, q2, t2):
    from aiter.ops.shuffle import shuffle_weight

    return (shuffle_weight(q1.contiguous(), layout=(16, 16)), t1.reshape(-1, 1).contiguous(),
            shuffle_weight(q2.contiguous(), layout=(16, 16), pad_k_to=128), t2.reshape(-1, 1).contiguous())


def _grid(device, *sizes):
    return [torch.arange(n, device=device).view([-1 if j == i else 1 for j in range(len(sizes))])
            for i, n in enumerate(sizes)]


def shared_stream_w1(q1):
    n, k = q1.shape
    rb, kb, p, g, r, byte = _grid(q1.device, n // 32, k // 64, 2, 4, 16, 16)
    ch = p * (n // 2) + rb * 16 + r
    kk = 128 * (kb // 2) + 32 * g + 16 * (kb % 2) + byte
    return q1.view(torch.uint8)[ch, kk].contiguous().view(-1)


def shared_stream_w2(q2):
    n, k = q2.shape
    pr, kb, x, g, r, byte = _grid(q2.device, n // 32, k // 64, 2, 4, 16, 16)
    ch = 32 * pr + 8 * (r // 4) + 2 * (r % 4) + x
    kk = 64 * kb + 16 * g + byte
    return q2.view(torch.uint8)[ch, kk].contiguous().view(-1)


def whole_shared(parts):
    inter = parts[0][2].shape[1]
    gate = [q.view(torch.uint8)[:inter] for q, _, _, _ in parts]
    up = [q.view(torch.uint8)[inter:] for q, _, _, _ in parts]
    q1 = torch.cat(gate + up).view(torch.float8_e4m3fnuz)
    t1 = torch.cat([t[:inter] for _, t, _, _ in parts] + [t[inter:] for _, t, _, _ in parts])
    folded, t2 = _fold_rows(torch.cat([q.float() * t[:, None] for _, _, q, t in parts], dim=1))
    return _shuffled(q1, t1, _e4m3fn_to_fnuz(folded.view(torch.uint8)), t2 * 2)


def prepare_moe_a8w4_ptpc_weight(w1, w1_scale, w2_scale, shared):
    E, n1, half_h = w1.shape
    I, H = n1 // 2, half_h * 2
    dev = w1.device
    fmt = _shared_inputs(shared, H, I)
    pool = scratch_pool(dev)
    _check_codes(lambda a, b: unshuffle_codes(w1_scale, a, b, n1, H // 32), E, n1, H // 32, dev, pool)
    _check_codes(lambda a, b: unshuffle_codes(w2_scale, a, b, H, I // 32), E, H, I // 32, dev, pool)
    rows = (*_shared_rows("shared_w1", *shared[:2], fmt), *_shared_rows("shared_w2", *shared[2:], fmt))
    converted = (*_shuffled(*rows), shared_stream_w1(rows[0]))

    def load(a, b):
        return unshuffle_experts(w1, a, b, n1, half_h), unshuffle_codes(w1_scale, a, b, n1, H // 32)

    return MoeA8W4PtpcWeight(*convert_experts(load, E, n1, half_h, dev, pool), *converted), rows


def w2_k_order(world, inter):
    nf, units = inter // 128, inter // 64
    order = [q * units + 2 * j + h for q in range(world) for j in range(nf) for h in range(2)]
    return order + [q * units + 2 * nf for q in range(world) if inter % 128]
