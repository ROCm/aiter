# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx950 OPUS MXFP8 1x128 blockscale GEMM on plain A / B (NT / NN / TT / TN).

Each row is one (layout, M, N, K): ``gemm_a8w8_blockscale_opus`` on operands stored
that way, against an fp32 torch reference, with its time. For NT the preshuffled-B
kernel (``a8w8_blockscale_bpreshuffle`` on ``shuffle_weight(B)``) runs next to it when
this build has a launcher for one of its CO kids, i.e. when the tuned CSV
(AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE) lists them as opus rows.

    python3 op_tests/test_opus_a8w8_blockscale_mxfp8.py
    python3 op_tests/test_opus_a8w8_blockscale_mxfp8.py -l NT TN -s 8192,8192,8192
"""

import argparse
import itertools

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.opus import gemm_a8w8_blockscale_opus
from aiter.ops.opus._arch import _device_arch_and_cu
from aiter.ops.opus.gemm_op_a8w8 import _launch_a8w8_blockscale_bpreshuffle_gemm
from aiter.ops.shuffle import shuffle_weight
from aiter.test_common import benchmark, checkAllclose, run_perftest
from csrc.opus_gemm.opus_gemm_common import candidate_kids_for_shape, get_registry

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx950"]
LAYOUTS = ["NT", "NN", "TT", "TN"]
# Aligned shapes, and their neighbours with a ragged M, N and K: M tiles that overlap,
# a partial last N tile and a partial last K tile, read in place.
DEFAULT_MNK = [
    (1024, 1024, 1024),
    (1023, 1023, 1023),
    (4096, 4096, 4096),
    (4095, 4096, 4096),
    (4096, 4095, 4096),
    (4096, 4096, 4095),
    (4095, 4095, 4095),
    (2048, 7168, 1536),
    (16384, 1536, 7168),
]


def make_inputs(m, n, k):
    """Logical FP8 A [M, K] / B [N, K] with E8M0 scales (1x128 for A, 128x128 for B,
    exponents around 2^0, distinct per row / block so a misplaced scale shows)."""
    gen = torch.Generator(device="cuda").manual_seed(m + 7 * n + 13 * k)
    k_groups, n_groups = -(-k // 128), -(-n // 128)

    def fp8(rows, cols):  # in row chunks: the fp32 source of a large operand is big
        out = torch.empty(rows, cols, dtype=dtypes.fp8)
        for r in range(0, rows, 4096):
            out[r : r + 4096] = torch.randn(
                min(4096, rows - r), cols, generator=gen
            ).to(dtypes.fp8)
        return out

    a, b = fp8(m, k), fp8(n, k)
    scale_a = torch.randint(124, 131, (m, k_groups), generator=gen, dtype=torch.uint8)
    scale_b = torch.randint(
        124, 131, (n_groups, k_groups), generator=gen, dtype=torch.uint8
    )
    return a, b, scale_a, scale_b


def run_torch(a, b, scale_a, scale_b):
    """Reference only: fp32 A @ B^T with the E8M0 scales applied."""
    m, k = a.shape
    n = b.shape[0]
    sa = torch.exp2(scale_a.float() - 127).repeat_interleave(128, dim=1)[:, :k]
    sb = (
        torch.exp2(scale_b.float() - 127)
        .repeat_interleave(128, dim=0)[:n]
        .repeat_interleave(128, dim=1)[:, :k]
    )
    bf = b.float() * sb
    out = torch.empty(m, n, dtype=dtypes.fp32)
    step = max(1, (256 << 20) // max(k, n))
    for r in range(0, m, step):
        out[r : r + step] = (a[r : r + step].float() * sa[r : r + step]) @ bf.t()
    return out


def stored(layout, a, b, scale_a, scale_b):
    """The operands as `layout` stores them (first letter A, second B, BLAS op): A "T"
    is stored [K, M], B "N" is stored [K, N]; x_scale has column-major bytes and
    w_scale is stored like B."""
    xq = a if layout[0] == "N" else a.t().contiguous().t()
    if layout[1] == "T":
        wq, w_scale = b, scale_b
    else:
        wq, w_scale = b.t().contiguous().t(), scale_b.t().contiguous().t()
    x_scale = scale_a.t().contiguous().t()
    return xq, wq, x_scale, w_scale


def bpreshuffle_kid(m, n, k):
    """A preshuffled-B CO kid this build can launch for the shape, or None."""
    arch, cu_num = _device_arch_and_cu(torch.device("cuda"))
    registry = get_registry("a8w8_blockscale_bpreshuffle", arch, cu_num)
    xq = torch.zeros(m, k, dtype=dtypes.fp8)
    wq = torch.zeros(n, k, dtype=dtypes.fp8)
    x_scale = torch.full((m, -(-k // 128)), 127, dtype=torch.uint8)
    w_scale = torch.full((n // 128, -(-k // 128)), 127, dtype=torch.uint8)
    out = torch.empty(m, n, dtype=dtypes.bf16)
    for kid in candidate_kids_for_shape(arch, m, n, k, cu_num=cu_num):
        if registry[kid].bpreshuffle_co is None:
            continue
        try:
            _launch_a8w8_blockscale_bpreshuffle_gemm(
                xq, wq, x_scale, w_scale, out, kid=kid, instance=registry[kid]
            )
        except RuntimeError:
            continue  # registered, but not compiled into this build
        return kid, registry[kid]
    return None


@benchmark()
def test_gemm(layout, m, n, k):
    a, b, scale_a, scale_b = make_inputs(m, n, k)
    ref = run_torch(a, b, scale_a, scale_b)
    xq, wq, x_scale, w_scale = stored(layout, a, b, scale_a, scale_b)
    # The caller's own output buffer, NaN so that an element left unwritten fails.
    out = torch.full((m, n), float("nan"), dtype=dtypes.bf16)
    candidates = {
        "opus": lambda: gemm_a8w8_blockscale_opus(xq, wq, x_scale, w_scale, out=out),
    }
    # The preshuffled-B kernel is NT only and takes N and K in multiples of 128 (M of 16).
    shuffled = bpreshuffle_kid(m, n, k) if layout == "NT" else None
    if shuffled is not None:
        kid, instance = shuffled
        wq_shuffled = shuffle_weight(b, layout=(16, 16))
        x_scale_packed = x_scale.t().contiguous().view(m, -1)
        out_shuffled = torch.full((m, n), float("nan"), dtype=dtypes.bf16)
        candidates["opus bpreshuffle"] = (
            lambda: _launch_a8w8_blockscale_bpreshuffle_gemm(
                xq,
                wq_shuffled,
                x_scale_packed,
                scale_b,
                out_shuffled,
                kid=kid,
                instance=instance,
            )
        )

    # BF16 rounds to 0.4%. An element near zero is a cancelled sum of K fp32 products
    # and differs by the rounding of those, which scales with the typical element:
    # allow 0.5% of the mean magnitude on top of 1% of the element.
    atol = 5e-3 * ref.abs().mean().item()
    flops = 2 * m * n * k
    nbytes = m * k + n * k + 2 * m * n  # FP8 A and B in, BF16 C out
    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates.items():
        y, us = run_perftest(fn)
        err = checkAllclose(
            ref,
            y.to(dtypes.fp32),
            rtol=1e-2,
            atol=atol,
            msg=f"{name} {layout} {m}x{n}x{k}: ",
        )
        assert err == 0, f"{name} {layout}: {err:.2%} of elements outside rtol/atol"
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "OPUS a8w8_blockscale_mxfp8 is unsupported on %s; skipping",
            get_gfx_runtime(),
        )
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument(
        "-l",
        "--layout",
        type=str,
        choices=LAYOUTS,
        nargs="*",
        default=LAYOUTS,
        help="""Operand storage, first letter A, second B (BLAS op).
    e.g.: -l NT TN""",
    )
    parser.add_argument(
        "-s",
        "--mnk",
        type=dtypes.str2tuple,
        nargs="*",
        default=DEFAULT_MNK,
        help="""Shape of mnk.
    e.g.: -s 4096,4096,4096""",
    )
    args = parser.parse_args()

    df = []
    for (m, n, k), layout in itertools.product(args.mnk, args.layout):
        df.append(test_gemm(layout, m, n, k))
    df = pd.DataFrame(df)
    aiter.logger.info(
        "opus a8w8_blockscale_mxfp8 summary (markdown):\n%s",
        df.to_markdown(index=False),
    )


if __name__ == "__main__":
    main()
