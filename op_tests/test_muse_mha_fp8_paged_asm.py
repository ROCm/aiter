# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Correctness and performance sweep for the experimental gfx1250 Muse FP8
paged causal prefill MHA (`_muse_mha_fp8_paged`).

Shape mapping (Muse Spark, amd/Muse-Spark-Open-816B-A42B config): 128 Q heads,
16 KV heads (GQA 8), head dim 64, 256-token KV pages, sliding window 2048 on
the sliding layers. `-s q_len,kv_len` places Q at the tail of each KV sequence
(kv_len > q_len is a chunked prefill or a prefill on top of a prefix cache).
"""

import argparse
import itertools
import os

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.mha import _muse_mha_fp8_paged, _muse_mha_fp8_paged_asm
from aiter.test_common import benchmark, checkAllclose, run_perftest

SUPPORTED_GFX = ["gfx1250"]
Q_HEADS, KV_HEADS, HEAD_DIM, PAGE = 128, 16, 64, 256
# q_scale * k_scale != 1 so that dropping or misapplying the Q/K descales
# changes the scores.
Q_SCALE, K_SCALE, V_SCALE, SOFTMAX_SCALE = 0.5, 1.5, 1.25, 0.125


def run_torch(q_bhsd, k, v, page_table, kv_len, window_size):
    """FP32 reference for BHSD Q and a paged [pool, 16, 256, 64] K/V cache."""
    q_len = q_bhsd.shape[2]
    q_pos = torch.arange(kv_len - q_len, kv_len, device=q_bhsd.device)
    k_pos = torch.arange(kv_len, device=q_bhsd.device)
    valid = k_pos[None, :] <= q_pos[:, None]
    if window_size:
        valid &= k_pos[None, :] > q_pos[:, None] - window_size
    outs, lses = [], []
    for b in range(q_bhsd.shape[0]):
        pages = page_table[b].long()
        keys = k.float()[pages].permute(1, 0, 2, 3).reshape(KV_HEADS, -1, HEAD_DIM)
        values = v.float()[pages].permute(1, 0, 2, 3).reshape(KV_HEADS, -1, HEAD_DIM)
        keys = keys[:, :kv_len].repeat_interleave(Q_HEADS // KV_HEADS, dim=0)
        values = values[:, :kv_len].repeat_interleave(Q_HEADS // KV_HEADS, dim=0)
        scores = torch.matmul(q_bhsd[b].float(), keys.transpose(-1, -2))
        scores = (scores * (Q_SCALE * K_SCALE * SOFTMAX_SCALE)).masked_fill(
            ~valid, -float("inf")
        )
        lses.append(torch.logsumexp(scores, dim=-1))
        outs.append(torch.matmul(torch.softmax(scores, dim=-1), values) * V_SCALE)
    return torch.stack(outs).transpose(1, 2), torch.stack(lses)


@benchmark()
def test_muse_mha_fp8_paged(batch, q_len, kv_len, window_size):
    gen = torch.Generator(device="cuda").manual_seed(20261210)
    pages = (kv_len + PAGE - 1) // PAGE
    pool = batch * pages
    q_bhsd = (
        torch.randn((batch, Q_HEADS, q_len, HEAD_DIM), device="cuda", generator=gen)
        * 0.5
    ).to(dtypes.fp8)
    q = q_bhsd.transpose(1, 2)  # BSHD view of BHSD storage, as the kernel reads it
    kv_shape = (pool, KV_HEADS, PAGE, HEAD_DIM)
    k = (torch.randn(kv_shape, device="cuda", generator=gen) * 0.5).to(dtypes.fp8)
    v = (torch.randn(kv_shape, device="cuda", generator=gen) * 0.5).to(dtypes.fp8)
    # Every batch entry gets its own shuffled pages from one shared pool.
    page_table = (
        torch.randperm(pool, device="cuda", generator=gen)
        .to(torch.int32)
        .view(batch, pages)
    )
    ref_out, ref_lse = run_torch(q_bhsd, k, v, page_table, kv_len, window_size)

    out, lse = _muse_mha_fp8_paged(
        q,
        k,
        v,
        page_table,
        kv_len,
        Q_SCALE,
        K_SCALE,
        V_SCALE,
        SOFTMAX_SCALE,
        window_size=window_size,
    )
    err = checkAllclose(
        ref_out, out.float(), rtol=0.03, atol=0.025, tol_err_ratio=0, msg="O: "
    )
    assert err == 0, f"{err:.2%} of O elements outside tolerance"
    err_lse = checkAllclose(
        ref_lse, lse, rtol=0.005, atol=0.01, tol_err_ratio=0, msg="LSE: "
    )
    assert err_lse == 0, f"{err_lse:.2%} of LSE elements outside tolerance"

    # Time the native launch on NaN-filled preallocated buffers; every timed
    # launch must rewrite them with the same bits as the wrapper call.
    q_tiles = (q_len + 255) // 256
    scale_bytes = (
        max(
            batch * Q_HEADS * q_tiles * 256 * 2,
            batch * KV_HEADS * ((kv_len + 127) // 128) * 128 * 2,
        )
        + 4096
    )
    unit_scales = torch.full((scale_bytes,), 0x7F, dtype=torch.uint8, device="cuda")
    out_t = torch.full_like(out, float("nan"))
    lse_t = torch.full_like(lse, float("nan"))
    _, us = run_perftest(
        _muse_mha_fp8_paged_asm,
        q,
        k,
        v,
        page_table,
        unit_scales,
        out_t,
        lse_t,
        kv_len,
        Q_SCALE * K_SCALE * SOFTMAX_SCALE,
        V_SCALE,
        window_size,
    )
    assert torch.equal(out_t.view(torch.int16), out.view(torch.int16))
    assert torch.equal(lse_t, lse)

    q_pos = torch.arange(kv_len - q_len, kv_len)
    first_key = (q_pos - window_size + 1).clamp(min=0) if window_size else 0
    valid_pairs = int((q_pos + 1 - first_key).sum())
    flops = batch * Q_HEADS * valid_pairs * 4 * HEAD_DIM
    kv_bytes = 2 * batch * KV_HEADS * kv_len * HEAD_DIM * k.element_size()
    nbytes = q.numel() * q.element_size() + kv_bytes + out.numel() * 2 + lse.numel() * 4
    return {
        "gfx": get_gfx_runtime(),
        "unpaired": q_tiles * batch <= 2,
        "asm us": us,
        "asm TFLOPS": flops / us / 1e6,
        "asm TB/s": nbytes / us / 1e6,
        "asm err": err,
    }


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "muse_mha_fp8_paged unsupported on %s; skipping", get_gfx_runtime()
        )
        return
    # The backend is experimental and only reachable with this flag.
    os.environ["AITER_ENABLE_EXPERIMENTAL"] = "1"

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="Muse FP8 paged prefill MHA correctness and performance",
    )
    parser.add_argument(
        "-b", "--batch", type=int, nargs="*", default=[1, 2], help="batch sizes"
    )
    parser.add_argument(
        "-s",
        "--shape",
        type=dtypes.str2tuple,
        nargs="*",
        default=[
            (2, 129),
            (63, 2304),
            (256, 2048),
            (512, 1024),
            (1000, 3000),
            (1300, 5000),
        ],
        help="q_len,kv_len pairs (Q at the tail of KV). Keep kv_len - q_len >= 64:\n"
        "rows that see only a few keys exceed the O tolerance because P is\n"
        "quantized to FP8 before the PV product.",
    )
    parser.add_argument(
        "-w",
        "--window",
        type=int,
        nargs="*",
        default=[0, 2048, 300],
        help="sliding window sizes (0 = full causal; keep >= 65, see --shape)",
    )
    args = parser.parse_args()

    df = [
        test_muse_mha_fp8_paged(batch, q_len, kv_len, window)
        for batch, (q_len, kv_len), window in itertools.product(
            args.batch, args.shape, args.window
        )
    ]
    df = pd.DataFrame(df)
    aiter.logger.info(
        "muse_mha_fp8_paged summary (markdown):\n%s", df.to_markdown(index=False)
    )


if __name__ == "__main__":
    main()
