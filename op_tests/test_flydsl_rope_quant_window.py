# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL ``rope_quant_window`` (gfx1250) against a torch reference and, when
ATOM is importable, ATOM's Triton ``rope_quant_window`` it replaces.

DeepSeek-V4.1 attention, BF16 KV cache: query ``[T, 64, 512]`` with a 64-wide
RoPE tail, KV row ``[T, 512]``. Modes are the ATOM call sites:

- ``decode``: query in place + KV into a BF16 window ring.
- ``decode_fp8win``: query in place + KV into a planar MXFP8 ring.
- ``prefill``: query in place + the dequantized KV row (``qat``).
- ``prefill_fp8win``: ``prefill`` plus the FP8 values / E8M0 scales.
- ``kv_only``: no query heads (a prefill whose queries are rotated apart).
- ``kv_only_fp8win`` / ``kv_only_ring``: ``kv_only`` with FP8 values / scales,
  or into a planar MXFP8 ring (the KV-only lane layout through every sink).
- ``query_only``: no KV sink, ``kv`` None (``rotate_query``).

Every output is compared bit for bit, whole buffers (bytes a candidate must
not write included), for FlyDSL and ATOM alike. Decode padding rows (batch -1)
have position -1; their query rows are excluded (each implementation reads
outside the table there). KV rows carry signed zeros, an all-zero group, a
NaN and an amax on a power of two. ``prefill_fp8win`` / ``kv_only_fp8win``
use int32 positions, ``decode_fp8win`` int64 ring metadata. ``-q`` is the
query length per request (1 for a plain decode, 2 for MTP-1 verify); other
modes put all ``T`` rows in one request.
"""

import argparse
import itertools
import types
from dataclasses import dataclass

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import benchmark, run_perftest

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx1250"]
HEADS, HEAD_DIM, ROPE_DIM = 64, 512, 64
MAX_POSITION = 65536
MODES = [
    "decode",
    "decode_fp8win",
    "prefill",
    "prefill_fp8win",
    "kv_only",
    "kv_only_fp8win",
    "kv_only_ring",
    "query_only",
]


def ring_mode(mode):
    return mode.startswith("decode") or mode == "kv_only_ring"


def fp8_mode(mode):
    """Packed FP8 output: a planar ring or values / scales."""
    return mode.endswith("fp8win") or mode == "kv_only_ring"


GRAPH = False  # --graph: time a captured HIP graph (how a decode runs)

try:  # ATOM's Triton kernel, the implementation this replaces; optional.
    from atom.model_ops.deepseek_v41.rope_window import (
        rope_quant_window as atom_rope_quant_window,
    )
except Exception:  # noqa: BLE001 - any import failure just drops the candidate
    atom_rope_quant_window = None


@dataclass(frozen=True)
class Window:
    """ATOM's ``WindowParams``: the row of position p in slot s."""

    ring_start: int
    slot_rows: int
    ring_slots: int
    ring_stride: int
    run_rows: int

    def rows(self, slot, pos):
        ring_pos = pos % self.ring_slots
        return (
            slot * self.slot_rows
            + self.ring_start
            + ring_pos // self.ring_stride * self.run_rows
            + ring_pos % self.ring_stride
        )


# 128 SWA rows split into runs of 32 interleaved with other classes' rows, so
# the run arithmetic is exercised; slots far apart so a wrong one shows.
WINDOW = Window(
    ring_start=4096, slot_rows=640, ring_slots=128, ring_stride=32, run_rows=64
)


def rotate_pairs(x, cos, sin):
    """GPT-J pairs of fp32 ``x [..., 2n]`` by ``cos / sin [..., n]``, unfused."""
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1).flatten(-2)


def run_torch(query, kv, cos, sin, positions, rope_dim, batch_ids, cu, slots):
    """Reference: rotated query, then the KV row's qat / FP8 values / E8M0 codes
    and the ring rows it lands on (None for a row the ring does not take)."""
    tokens, heads, dim = query.shape
    pos = positions[:tokens].long()
    c = cos[pos.clamp_min(0)].float()  # a padding row's query is not compared
    s = sin[pos.clamp_min(0)].float()
    q = query.clone()
    if heads:
        tail = q[..., dim - rope_dim :].float()
        q[..., dim - rope_dim :] = rotate_pairs(tail, c[:, None], s[:, None]).to(
            q.dtype
        )
    # Every KV pair rotates: a NoPE pair by cos 1, sin 0, as the kernel does.
    nope = (dim - rope_dim) // 2
    c_row = torch.cat((torch.ones(tokens, nope), c), -1)
    s_row = torch.cat((torch.zeros(tokens, nope), s), -1)
    y = rotate_pairs(kv.float(), c_row, s_row).to(torch.bfloat16).float()
    y = y.view(tokens, dim // 32, 32)
    # max / min ignore a NaN operand, as Triton's tl.maximum / tl.minimum do.
    amax = y.abs().nan_to_num(nan=0.0).amax(-1).clamp_min(1e-10)
    bits = (amax * torch.tensor(1.0 / 448.0, dtype=torch.float32)).view(torch.int32)
    code = (bits >> 23) + ((bits & 0x7FFFFF) != 0).int()
    recip = ((254 - code).clamp_min(0) << 23).view(torch.float32)
    step = (code << 23).view(torch.float32)
    scaled = y * recip[..., None]
    scaled = torch.where(scaled.isnan(), -448.0, scaled.clamp(-448.0, 448.0))
    fp8 = scaled.to(dtypes.fp8)
    qat = (fp8.float() * step[..., None]).to(torch.bfloat16).view(tokens, dim)
    rows = None
    if batch_ids is not None:
        t = torch.arange(tokens)
        b = batch_ids[:tokens].long()
        # A padding row (batch -1) reads entry 0 of padded copies, which exist
        # even with no request at all (bs = 0); its result is discarded.
        safe = b.clamp_min(0)
        pad = torch.zeros(1, dtype=torch.long)
        end = torch.cat((cu.long()[1:], pad))[safe]
        slot = torch.cat((slots.long(), pad))[safe]
        live = (b >= 0) & (t >= end - WINDOW.ring_slots)
        rows = torch.where(live, WINDOW.rows(slot, pos), -1)
    return q, qat, fp8.view(tokens, dim), code.to(torch.uint8), rows, pos >= 0


def make_step(tokens, q_len, prefill, pos_dtype, meta_dtype):
    """Requests of ``q_len`` rows each (one request for a prefill), the tail
    past the last whole request padding rows (batch -1, position -1)."""
    if prefill:
        lengths = [tokens]
    else:
        lengths = [q_len] * (tokens // q_len)
    bs = len(lengths)
    cu = torch.tensor([0] + list(itertools.accumulate(lengths)), dtype=meta_dtype)
    batch_ids = torch.full((tokens,), -1, dtype=meta_dtype)
    positions = torch.full((tokens,), -1, dtype=pos_dtype)
    starts = torch.randint(0, MAX_POSITION - tokens - 1, (bs,))
    for i, n in enumerate(lengths):
        batch_ids[cu[i] : cu[i + 1]] = i
        positions[cu[i] : cu[i + 1]] = starts[i] + torch.arange(n)
    slots = torch.randperm(max(bs, 8), dtype=meta_dtype)[:bs]
    return (
        types.SimpleNamespace(batch_ids=batch_ids, cu_seqlens_q=cu, slots=slots),
        positions,
    )


def make_case(tokens, q_len, mode):
    heads = 0 if mode.startswith("kv_only") else HEADS
    pos_dtype = (
        torch.int32 if mode.endswith("_fp8win") and not ring_mode(mode) else torch.int64
    )
    meta_dtype = torch.int64 if mode == "decode_fp8win" else torch.int32
    step, positions = make_step(
        tokens, q_len, not ring_mode(mode), pos_dtype, meta_dtype
    )
    angles = torch.outer(
        torch.arange(MAX_POSITION, dtype=torch.float32),
        1.0 / (10000 ** (torch.arange(0, ROPE_DIM, 2) / ROPE_DIM)),
    )
    cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
    query = torch.randn(tokens, heads, HEAD_DIM).bfloat16()
    # The KV row comes out of a wider projection (row stride > head_dim), with
    # exact zeros of both signs and an amax that rounds onto a power of two.
    kv = (torch.randn(tokens, HEAD_DIM + 64) * 4).bfloat16()[:, :HEAD_DIM]
    kv[:, 0::97] = 0.0
    kv[:, 1::89] = -0.0
    if tokens:
        kv[0, :32] = 448.0
    if tokens > 1:
        kv[1, 32:64] = 0.0  # a zero group: the amax floor
        kv[1, 70] = float("nan")  # ignored by the group amax, -> -448
    return query, kv, cos, sin, positions, step


def make_sinks(mode, tokens, step):
    """Fresh output buffers for one candidate, as the ATOM caller passes them."""
    sinks = {}
    # Slots are drawn from range(max(bs, 8)) (make_step).
    rows = WINDOW.ring_start + max(len(step.slots), 8) * WINDOW.slot_rows
    if mode == "decode":
        sinks["ring"] = (torch.zeros(rows, HEAD_DIM).bfloat16(), step, WINDOW)
    elif mode in ("decode_fp8win", "kv_only_ring"):
        pool = (
            torch.zeros(rows * HEAD_DIM, dtype=torch.uint8),
            torch.zeros(rows * HEAD_DIM // 32, dtype=torch.uint8),
        )
        sinks["ring"] = (pool, step, WINDOW)
    elif mode == "query_only":
        pass
    else:
        sinks["qat"] = torch.zeros(tokens, HEAD_DIM).bfloat16()
        if fp8_mode(mode):
            # One byte plane holding both, as ATOM's split window source does.
            plane = torch.zeros(
                tokens, HEAD_DIM + HEAD_DIM // 32 + 16, dtype=torch.uint8
            )
            sinks["values"] = plane[:, :HEAD_DIM].view(dtypes.fp8)
            sinks["scales"] = plane[:, HEAD_DIM : HEAD_DIM + HEAD_DIM // 32].view(
                torch.float8_e8m0fnu
            )
    return sinks


def clear_sinks(sinks):
    for key, value in sinks.items():
        if key == "ring":
            pool = value[0]
            for plane in pool if isinstance(pool, tuple) else (pool,):
                plane.zero_()
        else:
            value.view(torch.uint8).zero_()


def mismatch(name, ref, out):
    ref = ref.contiguous().view(torch.uint8).flatten()
    out = out.contiguous().view(torch.uint8).flatten()
    bad = (ref != out).sum().item()
    return bad / max(ref.numel(), 1), f"{name}: {bad}/{ref.numel()} bytes differ"


def whole_storage(t):
    """Every byte of the allocation ``t`` views."""
    return torch.empty(0, dtype=torch.uint8).set_(t.untyped_storage())


def check(mode, ref, query, sinks):
    q_ref, qat_ref, fp8_ref, code_ref, rows, valid = ref
    errs = [mismatch("query", q_ref[valid], query[valid])]
    if "qat" in sinks:
        errs.append(mismatch("qat", qat_ref, sinks["qat"]))
    if "values" in sinks:
        # The plane around values / scales (row padding) must stay zero.
        values, scales = sinks["values"], sinks["scales"]
        plane = whole_storage(values)
        expect = torch.zeros_like(plane)
        for view, src in ((values, fp8_ref), (scales, code_ref)):
            expect.as_strided(view.shape, view.stride(), view.storage_offset()).copy_(
                src.view(torch.uint8)
            )
        errs.append(mismatch("values / scales plane", expect, plane))
    if "ring" in sinks:
        pool = sinks["ring"][0]
        live = rows >= 0
        if isinstance(pool, tuple):
            data, scale = pool
            expect = torch.zeros_like(data).view(-1, HEAD_DIM)
            expect_s = torch.zeros_like(scale).view(-1, HEAD_DIM // 32)
            expect[rows[live]] = fp8_ref[live].view(torch.uint8)
            expect_s[rows[live]] = code_ref[live]
            errs.append(mismatch("ring", expect, data))
            errs.append(mismatch("ring scales", expect_s, scale))
        else:
            expect = torch.zeros_like(pool)
            expect[rows[live]] = qat_ref[live]
            errs.append(mismatch("ring", expect, pool))
    return max(e for e, _ in errs), "; ".join(m for e, m in errs if e)


def candidates():
    from aiter.ops.flydsl.rope_quant_window import rope_quant_window

    out = {"flydsl": rope_quant_window}
    if atom_rope_quant_window is not None:
        out["atom_triton"] = atom_rope_quant_window
    return out


@benchmark()
def test_rope_quant_window(mode, tokens, q_len):
    query, kv, cos, sin, positions, step = make_case(tokens, q_len, mode)
    ref = run_torch(
        query,
        kv,
        cos,
        sin,
        positions,
        ROPE_DIM,
        *(
            (step.batch_ids, step.cu_seqlens_q, step.slots)
            if ring_mode(mode)
            else (None, None, None)
        ),
    )
    heads = query.shape[1]
    packed = HEAD_DIM + HEAD_DIM // 32
    kv_bytes = HEAD_DIM * 2 + (  # KV row in, then its sinks
        (0 if ring_mode(mode) and fp8_mode(mode) else HEAD_DIM * 2)
        + (packed if fp8_mode(mode) else 0)
    )
    nbytes = tokens * (
        2 * heads * ROPE_DIM * 2  # query tail in and out
        + (kv_bytes if mode != "query_only" else 0)
    )
    if mode == "query_only":
        kv = None
    ret = {"gfx": get_gfx_runtime()}
    # One set of sinks, cleared per candidate: both time the same memory (a
    # fresh allocation measured slower for whichever candidate ran first).
    sinks = make_sinks(mode, tokens, step)
    for name, fn in candidates().items():
        q = query.clone()
        clear_sinks(sinks)
        fn(q, kv, cos, sin, positions, rope_dim=ROPE_DIM, **sinks)
        err, msg = check(mode, ref, q, sinks)
        if err:
            aiter.logger.error("%s %s T=%d: %s", name, mode, tokens, msg)
        assert err == 0, f"{name} {mode} T={tokens}: {msg}"
        _, us = run_perftest(
            fn, q, kv, cos, sin, positions, rope_dim=ROPE_DIM, testGraph=GRAPH, **sinks
        )
        ret[f"{name} us"] = us
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "rope_quant_window FlyDSL is gfx1250 only; skipping on %s",
            get_gfx_runtime(),
        )
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="FlyDSL rope_quant_window vs torch / ATOM Triton",
    )
    parser.add_argument("-m", "--mode", nargs="*", choices=MODES, default=MODES)
    parser.add_argument(
        "-t",
        "--tokens",
        type=int,
        nargs="*",
        default=None,
        help="rows T (default: decode 1,8,64,512; others also 2048,8192,16384)",
    )
    parser.add_argument(
        "-q",
        "--q_len",
        type=int,
        nargs="*",
        default=[1, 2, 160],
        help="rows per decode request (160: more than the ring holds)",
    )
    parser.add_argument(
        "--graph", action="store_true", help="time a captured graph, not launches"
    )
    args = parser.parse_args()
    global GRAPH
    GRAPH = args.graph
    torch.manual_seed(0)
    df = []
    for mode in args.mode:
        decode = ring_mode(mode)
        tokens = args.tokens or (
            [1, 8, 64, 512] if decode else [1, 8, 64, 512, 2048, 8192, 16384]
        )
        for t, q_len in itertools.product(tokens, args.q_len if decode else [1]):
            df.append(test_rope_quant_window(mode, t, q_len))
    df = pd.DataFrame(df)
    aiter.logger.info(
        "rope_quant_window summary (markdown):\n%s", df.to_markdown(index=False)
    )


if __name__ == "__main__":
    main()
