# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
import torch
import torch.nn.functional as F

import aiter
from aiter.ops.asm.gemm_mid_m import _KERNELS, gemm_mid_m, gemm_mid_m_supports

FP8, BF16 = torch.float8_e4m3fnuz, torch.bfloat16


def integers(dtype, *shape):
    return torch.randint(-15, 16, shape, device="cuda").to(torch.float32).to(dtype)


def powers_of_two(*shape):
    return 2.0 ** torch.randint(-1, 2, shape, device="cuda")


def padded_weight(dtype, n, k):
    row = k + 256 // (1 if dtype == FP8 else 2)
    w = torch.full((n, row), float("nan"), device="cuda").to(dtype)[:, :k]
    return w.copy_(integers(dtype, n, k))


def scales(kind, m, n, k):
    if kind == "bf16":
        return ()
    if kind == "block":
        return powers_of_two(m, k // 128), powers_of_two(n // 128, k // 128)
    return powers_of_two(m if kind == "channel" else 1), powers_of_two(
        n if kind == "channel" else 1
    )


def exact(kind, x, w, xs=None, ws=None):
    x, w = x.float(), w.float()
    if kind == "block":
        xs = xs.repeat_interleave(128, 1)
        ws = ws.repeat_interleave(128, 0).repeat_interleave(128, 1)
    elif kind != "bf16":
        xs, ws = xs[:, None], ws[:, None]
    return (F.linear(x, w) if xs is None else F.linear(x * xs, w * ws)).to(BF16)


def test_gemm_mid_m():
    if not gemm_mid_m_supports("bf16", 16, 4096, 8192):
        aiter.logger.info("gemm_mid_m skipped: needs gfx942 with 304 CUs")
        return
    for (kind, n, k), kernels in _KERNELS.items():
        dtype = BF16 if kind == "bf16" else FP8
        w = padded_weight(dtype, n, k)
        for m in sorted({row for c in kernels for row in (c.first_row, c.last_row)}):
            x, s = integers(dtype, m, k), scales(kind, m, n, k)
            out = torch.full((m + 2, n), 7.0, dtype=BF16, device="cuda")
            gemm_mid_m(kind, x, w, *s, out=out[1:-1])
            assert torch.equal(out[1:-1], exact(kind, x, w, *s)), (kind, m, n, k)
            assert (out[[0, -1]] == 7).all(), f"wrote past the end: {(kind, m, n, k)}"
        aiter.logger.info("gemm_mid_m %s N=%s K=%s: exact", kind, n, k)


def test_refuses():
    if not gemm_mid_m_supports("bf16", 16, 4096, 8192):
        return
    for kind, m, n, k in (
        ("bf16", 5, 4096, 8192),
        ("bf16", 65, 4096, 8192),
        ("bf16", 32, 20480, 4096),
        ("channel", 17, 4096, 8192),
        ("tensor", 40, 17408, 4096),
        ("block", 8, 17408, 4096),
        ("token", 8, 4096, 8192),
        ("bf16", 8, 8192, 4096),
    ):
        assert not gemm_mid_m_supports(kind, m, n, k), (kind, m, n, k)
    m, n, k = 8, 4096, 8192
    x, w, wide = integers(FP8, m, k), integers(FP8, n, k), integers(FP8, m, 2 * k)
    xs, ws = scales("tensor", m, n, k)
    gemm_mid_m("tensor", x, w, xs, ws)
    for args in (
        ("tensor", wide[:, ::2], w, xs, ws),
        ("tensor", wide[:, 1 : k + 1], w, xs, ws),
        ("tensor", x, w[:, : k // 2], xs, ws),
        ("tensor", x, integers(FP8, k, n).t(), xs, ws),
        ("tensor", x, w, xs.double(), ws),
        ("tensor", x, w),
        ("channel", x, w, xs, ws),
        ("bf16", x, w),
        ("bf16", x.to(BF16), w.to(BF16), xs, ws),
        ("token", x, w, xs, ws),
    ):
        try:
            gemm_mid_m(*args)
        except ValueError:
            continue
        raise AssertionError(f"took {args[0]} x {tuple(args[1].shape)}")


if __name__ == "__main__":
    test_gemm_mid_m()
    test_refuses()
