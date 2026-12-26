# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

import aiter
from aiter.ops.asm.gemm_a16w8_blockscale import (
    gemm_a16w8_blockscale,
    gemm_a16w8_blockscale_max_m,
)
from aiter.utility import dtypes

SHAPES = [(n, 3072) for n in (6144, 8704, 10240)]
KINDS = ("normal", "wide", "sparse", "cancel")


def make_weight(n, k, pad, gen):
    codes = torch.randint(
        0, 255, (n, k + pad), dtype=torch.uint8, device="cuda", generator=gen
    )
    codes += codes >= 0x80
    weight = codes.view(dtypes.fp8)
    scale = torch.rand((n // 128, k // 128), device="cuda", generator=gen) * 1e-2 + 1e-4
    return weight[:, :k], scale


def make_input(kind, m, k, gen):
    x = torch.randn((m, k), device="cuda", generator=gen)
    if kind == "wide":
        x *= torch.exp2(
            torch.randint(-20, 21, (m, k), device="cuda", generator=gen).float()
        )
    elif kind == "sparse":
        x *= torch.rand((m, k), device="cuda", generator=gen) < 0.02
        x[:: max(m // 2, 1), : k // 2] = 0
    elif kind == "cancel":
        x[:, k // 2 :] = -x[:, : k // 2]
    return x.to(dtypes.bf16)


def default_path(x, weight, scale):
    quant = aiter.get_hip_quant(aiter.QuantType.per_1x128)
    q, x_scale = quant(x, quant_dtype=dtypes.fp8)
    return aiter.gemm_a8w8_blockscale(q, weight, x_scale, scale, dtypes.bf16)


def check(n, k, pad, rows, gen):
    weight, scale = make_weight(n, k, pad, gen)
    if "cancel" in KINDS:
        half = weight[:, : k // 2].clone()
        paired = torch.cat([half, half], 1)
        paired_scale = scale[:, : k // 256].repeat(1, 2)
    for m in rows:
        for kind in KINDS:
            w, s = (paired, paired_scale) if kind == "cancel" else (weight, scale)
            x = make_input(kind, m, k, gen)
            out = gemm_a16w8_blockscale(x, w, s)
            assert out is not None, (m, n, k, pad, kind)
            ref = default_path(x, w, s)
            diff = int((out.view(torch.int16) != ref.view(torch.int16)).sum())
            assert (
                diff == 0
            ), f"{m} x {n} x {k} pad {pad} {kind}: {diff} of {m * n} differ"
    x = make_input("normal", rows[-1] + 1, k, gen)
    if rows[-1] == gemm_a16w8_blockscale_max_m(n, k):
        assert gemm_a16w8_blockscale(x, weight, scale) is None
    x = make_input("normal", 1, k, gen)
    assert gemm_a16w8_blockscale(x.float(), weight, scale) is None
    assert gemm_a16w8_blockscale(x[:, : k // 2], weight[:, : k // 2], scale) is None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not gemm_a16w8_blockscale_max_m(*SHAPES[0]):
        print("skipped: needs a gfx942 GPU with 304 compute units")
        return
    gen = torch.Generator("cuda").manual_seed(args.seed)
    count = 0
    for n, k in SHAPES:
        rows = list(range(1, gemm_a16w8_blockscale_max_m(n, k) + 1))
        for pad in (0, 256):
            check(n, k, pad, rows, gen)
            count += len(rows) * len(KINDS)
    print(f"passed: {count} cases, same bits as the default path")


if __name__ == "__main__":
    main()
