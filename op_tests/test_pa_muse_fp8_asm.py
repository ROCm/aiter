# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Functional + perf test for pa_muse_fp8_asm (Muse Spark paged attention, gfx1250).

Kernel contract: FP8 e4m3fn Q/K/V (unit scales), BF16 output, head_dim 64, page 64,
GQA 8, kv_heads 2/4, q_len 1 (decode) or 8 (speculative verify, per-row causal mask),
window_left -1 or 2047, split-KV merged by a reduce kernel.

Checks
  * every output element against an FP64 dense reference, within the error bound
    of the kernel's FP8 rounding of P * 256 (sum_t (p_t / 16 + 2^-18) |v_t| / l) plus
    BF16 output rounding;
  * cache padding (page tails, unused page-table entries) holds FP8 NaN, so any
    unmasked read poisons the output;
  * every verify row is bitwise equal to the same row run as a q_len 1 decode
    with the KV length shortened accordingly (splits = 1).
"""

import argparse
import sys

import torch

import aiter
from aiter import dtypes
from aiter.test_common import run_perftest

if aiter.get_gfx() != "gfx1250":
    print(f"Skipping test_pa_muse_fp8_asm.py: requires gfx1250, got {aiter.get_gfx()}")
    sys.exit(0)

torch.set_default_device("cuda")
FP8 = dtypes.fp8
PAGE, DIM, GQA = 64, 64, 8


def gather(t, index):
    """Advanced indexing of an FP8 tensor through its byte view."""
    return t.view(torch.uint8)[index].view(FP8)


def make_inputs(lengths, q_len, kv_heads, seed=0, nan_padding=True):
    """Shuffled physical pages; one extra all-NaN page fills unused table entries."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    batch = len(lengths)
    pages = [(length + PAGE - 1) // PAGE for length in lengths]
    total = sum(pages)
    table = torch.full((batch, max(pages) + 2), total, dtype=torch.int32)
    perm = torch.randperm(total, generator=gen).to(torch.int32)
    start = 0
    for b, n in enumerate(pages):
        table[b, :n] = perm[start : start + n]
        start += n
    fill = float("nan") if nan_padding else 0.0
    k = torch.full((total + 1, PAGE, kv_heads, DIM), fill).to(FP8)
    v = torch.full((total + 1, PAGE, kv_heads, DIM), fill).to(FP8)
    for b, length in enumerate(lengths):
        tok = torch.arange(length)
        phys, slot = table[b, tok // PAGE].long(), tok % PAGE
        for cache in (k, v):
            vals = torch.rand(length, kv_heads, DIM, generator=gen) * 4 - 2
            cache.view(torch.uint8)[phys, slot] = vals.to(FP8).view(torch.uint8)
    q = (torch.rand(batch * q_len, kv_heads * GQA, DIM, generator=gen) * 4 - 2).to(FP8)
    kv_lens = torch.tensor(lengths, dtype=torch.int32)
    return q, k, v, table, kv_lens


def reference(q, k, v, table, kv_lens, q_len, window_left):
    """FP64 dense attention and the per-element FP8-P error bound, [rows, heads, 64]."""
    out = torch.empty(q.shape, dtype=torch.float64)
    bound = torch.empty(q.shape, dtype=torch.float64)
    for b, length in enumerate(kv_lens.tolist()):
        tok = torch.arange(length)
        phys, slot = table[b, tok // PAGE].long(), tok % PAGE
        kb = (
            gather(k, (phys, slot)).double().repeat_interleave(GQA, dim=1)
        )  # [L, heads, 64]
        vb = gather(v, (phys, slot)).double().repeat_interleave(GQA, dim=1)
        for i in range(q_len):
            pos = length - q_len + i
            first = 0 if window_left < 0 else max(0, pos - window_left)
            qi = q[b * q_len + i].double()  # [heads, 64]
            s = torch.einsum("hd,thd->ht", qi, kb[first : pos + 1]) * 0.125
            p = torch.softmax(s, dim=-1)
            vs = vb[first : pos + 1]
            out[b * q_len + i] = torch.einsum("ht,thd->hd", p, vs)
            bound[b * q_len + i] = torch.einsum(
                "ht,thd->hd", p / 16 + 2.0**-18, vs.abs()
            )
    return out, bound


def check(lengths, q_len, kv_heads, window_left, splits):
    q, k, v, table, kv_lens = make_inputs(lengths, q_len, kv_heads)
    out = aiter.pa_muse_fp8_asm(q, k, v, table, kv_lens, q_len, window_left, splits)
    ref, bound = reference(q, k, v, table, kv_lens, q_len, window_left)
    got = out.double()
    err = (got - ref).abs()
    tol = bound + 2e-3 + 8e-3 * ref.abs()
    ok = bool(torch.isfinite(got).all()) and bool((err <= tol).all())

    bitwise = None
    if q_len == 8 and splits == 1:
        bitwise = True
        for i in range(q_len):
            rows = torch.arange(len(lengths)) * q_len + i
            short = kv_lens - (q_len - 1 - i)
            one = aiter.pa_muse_fp8_asm(
                gather(q, (rows,)), k, v, table, short, 1, window_left, 1
            )
            bitwise &= bool(
                torch.equal(one.view(torch.int16), out[rows].view(torch.int16))
            )
        ok &= bitwise

    print(
        f"{'PASS' if ok else 'FAIL'} q_len={q_len} Hkv={kv_heads} window={window_left:5d} "
        f"S={splits:3d} lens={lengths} max_err={err.max().item():.3g} "
        f"err/tol={(err / tol).max().item():.3f}"
        + ("" if bitwise is None else f" verify==decode bitwise={bitwise}")
    )
    return ok


def perf(batch, ctx, q_len, kv_heads, window_left):
    q, k, v, table, kv_lens = make_inputs(
        [ctx] * batch, q_len, kv_heads, nan_padding=False
    )
    splits = aiter.pa_muse_fp8_splits(batch, q_len, kv_heads, ctx, window_left)
    _, us = run_perftest(
        aiter.pa_muse_fp8_asm,
        q,
        k,
        v,
        table,
        kv_lens,
        q_len,
        window_left,
        splits,
        num_rotate_args=1,
    )
    first = 0 if window_left < 0 else max(0, ctx - q_len - window_left)
    pages = (ctx - 1) // PAGE - first // PAGE + 1
    kv_bytes = batch * pages * PAGE * kv_heads * DIM * 2
    mode = ("swa-" if window_left >= 0 else "") + ("verify" if q_len == 8 else "decode")
    print(
        f"perf {mode:11s} Hkv={kv_heads} B={batch:4d} ctx={ctx:6d} S={splits:3d} | "
        f"{us:8.1f} us  {kv_bytes / us / 1e6:6.2f} TB/s"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--skip-perf", action="store_true")
    parser.add_argument("--skip-check", action="store_true")
    args = parser.parse_args()

    ok = True
    if not args.skip_check:
        for kv_heads in (2, 4):
            ok &= check([1, 63, 64, 65, 257], 1, kv_heads, -1, 1)
            ok &= check([1, 65, 32769], 1, kv_heads, -1, 32)
            ok &= check([1, 65, 4161, 32769], 1, kv_heads, -1, 128)
            ok &= check([2047, 2048, 2049, 2085], 1, kv_heads, 2047, 1)
            ok &= check([2049, 2085], 1, kv_heads, 2047, 8)
            ok &= check([8, 63, 65, 68, 131], 8, kv_heads, -1, 1)
            ok &= check([8, 65, 68], 8, kv_heads, -1, 8)
            ok &= check([8, 1100, 4100], 8, kv_heads, -1, 64)
            ok &= check([2047, 2048, 2049, 2115], 8, kv_heads, 2047, 4)
            ok &= check([2047, 2115], 8, kv_heads, 2047, 1)

    if not args.skip_perf:
        for kv_heads in (2, 4):
            for batch, ctx in (
                (1, 8192),
                (8, 8192),
                (64, 8192),
                (8, 131072),
                (64, 131072),
                (128, 131072),
                (1024, 16384),
            ):
                perf(batch, ctx, 1, kv_heads, -1)
            for batch in (8, 64, 128):
                perf(batch, 8192, 1, kv_heads, 2047)
            for batch, ctx in ((8, 131072), (64, 8192), (64, 32768)):
                perf(batch, ctx, 8, kv_heads, -1)
            perf(64, 8192, 8, kv_heads, 2047)

    print("ALL PASS" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
