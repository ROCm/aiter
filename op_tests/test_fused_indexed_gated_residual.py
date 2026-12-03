# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import sys

import pandas as pd
import pytest
import torch

import aiter
from aiter import fused_indexed_gated_residual
from aiter.test_common import benchmark, checkAllclose, run_perftest

try:
    from aiter.ops.triton.fusions.fused_indexed_gated_residual import (
        fused_indexed_gated_residual as triton_fused_indexed_gated_residual,
    )
except ImportError:  # the HIP op runs without Triton
    triton_fused_indexed_gated_residual = None


def reference(residual, x, gate, indices, round_intermediate=False):
    """What the fused op replaces; with rounding it is the eager expression."""
    gated = gate.index_select(0, indices).float() * x.float()
    if round_intermediate:
        gated = gated.to(x.dtype).float()
    return (residual.float() + gated).to(residual.dtype)


def make(M, N, G, dtype, *, runs=True, seed=0):
    """``runs`` mirrors a packed diffusion sequence: consecutive tokens share a
    gate index. The scattered case is the adversarial one."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    residual = torch.randn(M, N, generator=gen, device="cuda", dtype=dtype) * 4
    x = torch.randn(M, N, generator=gen, device="cuda", dtype=dtype)
    gate = torch.randn(G, N, generator=gen, device="cuda", dtype=dtype)
    if runs:
        indices = (torch.arange(M, device="cuda") * G // max(M, 1)).to(torch.int64)
    else:
        indices = torch.randint(
            0, G, (M,), generator=gen, device="cuda", dtype=torch.int64
        )
    return residual, x, gate, indices


@pytest.mark.parametrize("round_intermediate", [False, True])
@pytest.mark.parametrize(
    "M,N,G",
    [
        (1, 5376, 3),  # single token
        (128, 5376, 9),  # MiniMax-H3: hidden 5376, 3 modalities x 3 timesteps
        (1024, 1536, 2),
        (333, 320, 4),
        (64, 8192, 6),
        (17, 5, 2),  # N not a multiple of the vector width: scalar path
    ],
)
@pytest.mark.parametrize("runs", [True, False])
def test_matches_gathered_gate_then_add(M, N, G, runs, round_intermediate):
    residual, x, gate, indices = make(M, N, G, torch.bfloat16, runs=runs)
    got = fused_indexed_gated_residual(
        residual, x, gate, indices, round_intermediate=round_intermediate
    )
    want = reference(residual, x, gate, indices, round_intermediate)
    assert got.shape == residual.shape and got.dtype == residual.dtype
    if round_intermediate:
        # One rounding of the product and one of the sum, like the eager
        # expression, so the result is reproduced bit for bit.
        torch.testing.assert_close(got, want, atol=0, rtol=0)
        torch.testing.assert_close(
            got, residual + gate.index_select(0, indices) * x, atol=0, rtol=0
        )
    else:
        # The product stays in fp32; only the sum is rounded, like the reference.
        torch.testing.assert_close(got, want, atol=0, rtol=0)


def test_round_intermediate_changes_the_result():
    residual, x, gate, indices = make(512, 5376, 3, torch.bfloat16)
    rounded = fused_indexed_gated_residual(
        residual, x, gate, indices, round_intermediate=True
    )
    full = fused_indexed_gated_residual(residual, x, gate, indices)
    assert not torch.equal(rounded, full), "test input does not expose rounding"


def test_every_index_is_honoured():
    N, G = 512, 6
    residual, x, gate, _ = make(G, N, G, torch.bfloat16)
    indices = torch.arange(G, device="cuda", dtype=torch.int64)
    got = fused_indexed_gated_residual(residual, x, gate, indices)
    torch.testing.assert_close(
        got, reference(residual, x, gate, indices), atol=0, rtol=0
    )


def test_out_parameter_and_in_place_update():
    residual, x, gate, indices = make(64, 1024, 3, torch.bfloat16)
    want = reference(residual, x, gate, indices, round_intermediate=True)
    dst = torch.empty_like(residual)
    got = fused_indexed_gated_residual(
        residual, x, gate, indices, out=dst, round_intermediate=True
    )
    assert got.data_ptr() == dst.data_ptr()
    torch.testing.assert_close(dst, want, atol=0, rtol=0)

    got = fused_indexed_gated_residual(
        residual, x, gate, indices, out=residual, round_intermediate=True
    )
    assert got.data_ptr() == residual.data_ptr()
    torch.testing.assert_close(residual, want, atol=0, rtol=0)


def view_in_wider_buffer(t, offset, extra):
    """Copy of ``t`` as a column slice of a zeroed [rows, 2 * N + extra] buffer."""
    rows, n = t.shape
    wide = torch.zeros(rows, 2 * n + extra, device=t.device, dtype=t.dtype)
    view = wide[:, offset : offset + n]
    view.copy_(t)
    return wide, view


@pytest.mark.parametrize(
    "offset,extra",
    [
        (0, 8),  # row stride 2N+8: a multiple of 8 but not N -> vectorized path
        (8, 8),  # same, with a 16-byte-aligned column offset
        (1, 1),  # odd stride and offset break 16-byte alignment -> scalar path
    ],
)
def test_strided_rows(offset, extra):
    """Every operand is a view into a wider buffer."""
    M, N, G = 96, 640, 4
    residual, x, gate, indices = make(M, N, G, torch.bfloat16, runs=False)
    want = reference(residual, x, gate, indices, True)
    _, residual_v = view_in_wider_buffer(residual, offset, extra)
    _, x_v = view_in_wider_buffer(x, offset, extra)
    _, gate_v = view_in_wider_buffer(gate, offset, extra)
    out_wide, out_v = view_in_wider_buffer(torch.zeros_like(residual), offset, extra)
    got = fused_indexed_gated_residual(
        residual_v, x_v, gate_v, indices, out=out_v, round_intermediate=True
    )
    assert got.data_ptr() == out_v.data_ptr()
    torch.testing.assert_close(got, want, atol=0, rtol=0)
    assert torch.count_nonzero(out_wide[:, :offset]) == 0
    assert torch.count_nonzero(out_wide[:, offset + N :]) == 0


def test_int32_indices_are_accepted():
    residual, x, gate, indices = make(64, 1024, 3, torch.bfloat16, runs=False)
    got = fused_indexed_gated_residual(residual, x, gate, indices.to(torch.int32))
    want = fused_indexed_gated_residual(residual, x, gate, indices)
    torch.testing.assert_close(got, want, atol=0, rtol=0)


def test_special_values_match_eager():
    residual, x, gate, indices = make(8, 64, 2, torch.bfloat16)
    residual[0, :4] = torch.tensor([float("nan"), float("inf"), -float("inf"), 0.0])
    x[1, :3] = torch.tensor([float("inf"), float("nan"), 1e38])
    gate[indices[1], :3] = torch.tensor([0.0, 1.0, 1e3])
    got = fused_indexed_gated_residual(
        residual, x, gate, indices, round_intermediate=True
    )
    want = residual + gate.index_select(0, indices) * x
    torch.testing.assert_close(got, want, atol=0, rtol=0, equal_nan=True)


def test_empty_rows():
    residual, x, gate, indices = make(0, 256, 2, torch.bfloat16)
    assert fused_indexed_gated_residual(residual, x, gate, indices).shape == (0, 256)


# (column offset, padding columns) of the [M, N + padding] buffer each operand
# is a view of. The padding is small because perftest sizes its input copies
# from the views, not from the buffers behind them.
_LAYOUTS = {
    "contiguous": None,
    "padded": (0, 8),  # row stride N+8, 16-byte aligned: HIP vectorized path
    "unaligned": (1, 1),  # odd row stride and offset: HIP scalar path
}


def with_row_padding(t, offset, padding):
    rows, n = t.shape
    wide = torch.zeros(rows, n + padding, device=t.device, dtype=t.dtype)
    view = wide[:, offset : offset + n]
    view.copy_(t)
    return view


def eager(residual, x, gate, indices):
    return residual + gate[indices] * x


@benchmark()
def perf_fused_indexed_gated_residual(M, N, G, layout, scattered):
    """Time eager, HIP and Triton on the same inputs, all rounding like eager."""
    residual, x, gate, indices = make(M, N, G, torch.bfloat16, runs=not scattered)
    out = torch.empty_like(residual)
    if _LAYOUTS[layout] is not None:
        residual, x, gate, out = (
            with_row_padding(t, *_LAYOUTS[layout]) for t in (residual, x, gate, out)
        )

    ret = {}
    want, ret["eager_us"] = run_perftest(eager, residual, x, gate, indices)
    backends = {"hip": fused_indexed_gated_residual}
    if triton_fused_indexed_gated_residual is None:
        aiter.logger.info("skip Triton fused_indexed_gated_residual: import failed")
    else:
        backends["triton"] = triton_fused_indexed_gated_residual
    for name, fn in backends.items():
        got, us = run_perftest(fn, residual, x, gate, indices, out, True)
        ret[f"{name}_us"] = us
        ret[f"{name}_err"] = checkAllclose(
            want, got, rtol=0, atol=0, msg=f"{name} [{M}, {N}] {layout}: {us:.1f} us "
        )
        assert torch.equal(got, want), f"{name} differs from the eager expression"
    # residual and x read, out written.
    ret["hip_bw(GB/s)"] = 3 * residual.nbytes / ret["hip_us"] * 1e-3
    if "triton_us" in ret:
        ret["hip/triton"] = ret["hip_us"] / ret["triton_us"]
    return ret


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="Accuracy tests of the HIP fused_indexed_gated_residual, then its\n"
        "timing against the eager expression and the Triton implementation.",
    )
    parser.add_argument(
        "-m", type=int, nargs="*", default=[4096, 16384, 65536], help="Token counts"
    )
    parser.add_argument(
        "-n",
        "--hidden_size",
        type=int,
        nargs="*",
        default=[5376],
        help="Hidden sizes (MiniMax-H3: 5376)",
    )
    parser.add_argument("-g", type=int, default=9, help="Gate table rows")
    parser.add_argument(
        "--layout",
        nargs="*",
        choices=list(_LAYOUTS),
        default=list(_LAYOUTS),
        help="Operand layouts to time",
    )
    parser.add_argument(
        "--scattered",
        action="store_true",
        help="Random index per token instead of runs of one index",
    )
    args = parser.parse_args()

    status = pytest.main([__file__, "-q"])
    if status == 0:
        df = [
            perf_fused_indexed_gated_residual(m, n, args.g, layout, args.scattered)
            for n in args.hidden_size
            for m in args.m
            for layout in args.layout
        ]
        aiter.logger.info(
            "fused_indexed_gated_residual summary (markdown):\n%s",
            pd.DataFrame(df).to_markdown(index=False),
        )
    sys.exit(status)
