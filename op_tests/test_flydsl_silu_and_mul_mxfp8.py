# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""``silu_and_mul_mxfp8`` on gfx1250 (FlyDSL).

Checks ``aiter.silu_and_mul_mxfp8`` (FlyDSL on gfx1250) against the two launches
it replaces -- HIP ``aiter.silu_and_mul`` (SwiGLU clamp ``limit``) followed by a
group-32 MXFP8 quant of its bf16 output -- bit for bit (E4M3 codes and E8M0
scales), and times both. The quant is ATOM's Triton ``quantize_fp8`` (what the
DeepSeek-V4 shared expert runs today) when ATOM is importable (``PYTHONPATH``
holding an ATOM checkout), else a torch reference of the same math.
"""

import argparse
import itertools

import pandas as pd
import pytest
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import benchmark, run_perftest

SUPPORTED_GFX = ["gfx1250"]

try:  # ATOM's Triton MXFP8 quant (the original second launch); optional.
    from atom.model_ops.blockscale import quantize_fp8 as atom_quantize_fp8
except Exception:  # noqa: BLE001
    atom_quantize_fp8 = None


def torch_mxfp8(mid: torch.Tensor):
    """Group-32 MXFP8 of bf16 values: E8M0 = ceil_pow2(max(amax, 1e-10) / 448)
    (capped at 254), E4M3 RNE of ``mid / 2^(E8M0 - 127)``."""
    rows, d = mid.shape
    v = mid.float().view(rows, d // 32, 32)
    amax = v.abs().amax(-1).clamp_min(1e-10)
    inv448 = torch.tensor(1.0 / 448.0, dtype=torch.float32, device=mid.device)
    bits = (amax * inv448).view(torch.int32)
    e = ((bits + 0x7FFFFF) >> 23).clamp(1, 254)
    scale = (e << 23).view(torch.float32)
    q = (v / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(dtypes.fp8).view(rows, d)
    return q, e.to(torch.uint8).view(dtypes.fp8_e8m0)


def mxfp8_quant(mid: torch.Tensor):
    if atom_quantize_fp8 is not None:
        return atom_quantize_fp8(mid)
    return torch_mxfp8(mid)


def run_2launch(x: torch.Tensor, limit: float):
    """What ATOM's ``Expert.forward`` runs where ``silu_and_mul_mxfp8`` is not
    available: HIP ``silu_and_mul`` + the w2 input quant of its bf16 output."""
    mid = torch.empty(x.shape[0], x.shape[1] // 2, dtype=x.dtype, device=x.device)
    aiter.silu_and_mul(mid, x, limit)
    return mxfp8_quant(mid)


def run_fused(x: torch.Tensor, limit: float, out=None, scale=None):
    d = x.shape[-1] // 2
    if out is None:
        out = torch.empty(*x.shape[:-1], d, dtype=dtypes.fp8, device=x.device)
    if scale is None:
        scale = torch.empty(
            *x.shape[:-1], d // 32, dtype=dtypes.fp8_e8m0, device=x.device
        )
    aiter.silu_and_mul_mxfp8(out, x, scale, limit)
    return out, scale


def make_input(rows: int, d: int, limit: float, seed: int = 0) -> torch.Tensor:
    """Gaussian rows over a wide range of magnitudes, plus edge rows: all zero
    (amax floor), values at / beyond the clamp, tiny magnitudes, silu ~ 0."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    row_scale = torch.exp(torch.randn(rows, 1, device="cuda", generator=g) * 1.5)
    x = torch.randn(rows, 2 * d, device="cuda", generator=g) * row_scale
    if rows > 4:
        lim = limit if limit > 0 else 10.0
        # at / around / beyond the clamp (a limit off the bf16 grid rounds the
        # clamped gate: lim * (1 +- 2^-8) straddle that rounding)
        edge = torch.tensor(
            [lim, -lim, lim * 1.5, -lim * 3, lim * (1 + 2**-8), lim * (1 - 2**-8)],
            device="cuda",
        )
        n = min(64, 2 * d)
        x[0].zero_()
        x[1, :n] = edge.repeat(11)[:n]
        x[2] *= 1e-30
        x[3, :d] = -x[3, :d].abs() * 1e3
    return x.to(torch.bfloat16)


def mismatches(a: torch.Tensor, b: torch.Tensor) -> int:
    return int((a.view(torch.uint8) != b.view(torch.uint8)).sum())


def check(rows: int, d: int, limit: float, seed: int = 0):
    x = make_input(rows, d, limit, seed)
    rq, rs = run_2launch(x, limit)
    q, s = run_fused(x, limit)
    assert q.dtype == dtypes.fp8 and s.dtype == dtypes.fp8_e8m0
    assert q.shape == (rows, d) and s.shape == (rows, d // 32)
    return x, (q, s), (rq, rs), mismatches(q, rq), mismatches(s, rs)


def _skip_unsupported():
    if not torch.cuda.is_available() or get_gfx_runtime() not in SUPPORTED_GFX:
        pytest.skip("FlyDSL silu_and_mul_mxfp8 is gfx1250 only")


@pytest.mark.parametrize("limit", [10.0, 0.0, 7.3, 0.5])
@pytest.mark.parametrize("d", [2304, 32, 512, 1536, 4096, 7168])
@pytest.mark.parametrize("rows", [1, 5, 8, 33, 64, 300, 512, 1025, 2048, 8195])
def test_bitexact(rows, d, limit):
    _skip_unsupported()
    *_, nq, ns = check(rows, d, limit)
    assert (
        nq == 0 and ns == 0
    ), f"rows={rows} d={d} limit={limit}: {nq} codes, {ns} scales"


def quant_sweep_input(rows: int, d: int, seed: int = 0) -> torch.Tensor:
    """gate = 64 (``silu(64) == 64`` in f32), so the bf16 product is exactly
    ``64 * up``: each 32-column group holds random bf16 mantissas over the 24
    binades below its first value (amax exponents -40..40), which walks the
    E4M3 normal, subnormal and flush-to-zero ranges, ties included."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    shape = (rows, d // 32, 32)
    top = torch.randint(-40, 40, (rows, d // 32, 1), device="cuda", generator=g)
    below = torch.randint(0, 25, shape, device="cuda", generator=g)
    below[..., 0] = 0
    exp = (top - below + 127).clamp(1, 254)
    mant = torch.randint(0, 128, shape, device="cuda", generator=g)
    sign = torch.randint(0, 2, shape, device="cuda", generator=g)
    up = ((sign << 15) | (exp << 7) | mant).to(torch.int16).view(torch.bfloat16)
    up = up.view(rows, d) * (1.0 / 64)  # exact: a power-of-two scaling
    return torch.cat([torch.full_like(up, 64.0), up], -1)


def test_quant_rounding():
    """The MXFP8 quant of the bf16 product, rounding of every E4M3 range."""
    _skip_unsupported()
    for seed in range(2):
        x = quant_sweep_input(4096, 2304, seed)
        rq, rs = run_2launch(x, 0.0)
        q, s = run_fused(x, 0.0)
        assert mismatches(q, rq) == 0 and mismatches(s, rs) == 0, f"seed {seed}"


def test_edge_cases():
    """Leading dims, T = 0, uint8 scales, no write past the outputs, bad args."""
    _skip_unsupported()
    d = 2304
    x = make_input(24, d, 10.0, seed=3)
    rq, rs = run_2launch(x, 10.0)
    q, s = run_fused(x.view(2, 3, 4, 2 * d), 10.0)
    assert q.shape == (2, 3, 4, d) and s.shape == (2, 3, 4, d // 32)
    assert mismatches(q.view(24, d), rq) == 0 and mismatches(s.view(24, -1), rs) == 0

    q, s = run_fused(x[:0], 10.0)
    assert q.shape == (0, d) and s.shape == (0, d // 32)

    # caller buffers one row longer, filled with a sentinel; uint8 scales
    for dd in (2304, 7168, 32):
        x = make_input(37, dd, 10.0, seed=4)
        rq, rs = run_2launch(x, 10.0)
        q_buf = torch.full((38, dd), 0x5A, dtype=torch.uint8, device="cuda")
        s_buf = torch.full((38, dd // 32), 0x5A, dtype=torch.uint8, device="cuda")
        aiter.silu_and_mul_mxfp8(q_buf[:37].view(dtypes.fp8), x, s_buf[:37], 10.0)
        assert mismatches(q_buf[:37], rq) == 0 and mismatches(s_buf[:37], rs) == 0
        assert (q_buf[37] == 0x5A).all() and (
            s_buf[37] == 0x5A
        ).all(), f"d={dd}: overrun"

    x = make_input(4, d, 10.0)
    out = torch.empty(4, d, dtype=dtypes.fp8, device="cuda")
    scale = torch.empty(4, d // 32, dtype=dtypes.fp8_e8m0, device="cuda")
    bad = [
        (out, x.float(), scale, 10.0),  # fp32 input
        (out, x[:, : 2 * d - 64].contiguous(), scale, 10.0),  # out / input width
        (out, x, scale[:, :-1].contiguous(), 10.0),  # scale width
        (out, x, scale, -1.0),  # negative limit
        (out, x.t().contiguous().t(), scale, 10.0),  # non-contiguous input
    ]
    for args in bad:
        with pytest.raises((ValueError, RuntimeError)):
            aiter.silu_and_mul_mxfp8(*args)


@pytest.mark.parametrize("rows_per_block", [1, 2, 3, 8])
def test_rows_per_block(rows_per_block, monkeypatch):
    """Every block geometry, partial last blocks included, writes exactly the
    output rows (sentinel row after them)."""
    _skip_unsupported()
    monkeypatch.setenv("AITER_FLYDSL_SILU_MUL_MXFP8_ROWS", str(rows_per_block))
    for tokens, d in ((37, 2304), (1025, 2304), (13, 7168), (11, 32)):
        x = make_input(tokens, d, 10.0, seed=5)
        rq, rs = run_2launch(x, 10.0)
        q_buf = torch.full((tokens + 1, d), 0x5A, dtype=torch.uint8, device="cuda")
        s_buf = torch.full(
            (tokens + 1, d // 32), 0x5A, dtype=torch.uint8, device="cuda"
        )
        aiter.silu_and_mul_mxfp8(
            q_buf[:tokens].view(dtypes.fp8), x, s_buf[:tokens], 10.0
        )
        assert mismatches(q_buf[:tokens], rq) == 0, (tokens, d)
        assert mismatches(s_buf[:tokens], rs) == 0, (tokens, d)
        assert (q_buf[tokens] == 0x5A).all() and (
            s_buf[tokens] == 0x5A
        ).all(), f"tokens={tokens} d={d}: overrun"


def test_dispatch_env(monkeypatch):
    """``AITER_FLYDSL_SILU_MUL_MXFP8``: 1 FlyDSL, 0 the (gfx950-only) HIP kernel,
    anything else an error."""
    _skip_unsupported()
    x = make_input(4, 2304, 10.0)
    monkeypatch.setenv("AITER_FLYDSL_SILU_MUL_MXFP8", "1")
    run_fused(x, 10.0)
    monkeypatch.setenv("AITER_FLYDSL_SILU_MUL_MXFP8", "yes")
    with pytest.raises(ValueError):
        run_fused(x, 10.0)
    monkeypatch.setenv("AITER_FLYDSL_SILU_MUL_MXFP8", "0")
    with pytest.raises(RuntimeError):  # HIP: "requires gfx950"
        run_fused(x, 10.0)


@benchmark()
def bench_silu_and_mul_mxfp8(tokens: int, d: int, limit: float):
    x, (q, s), _, nq, ns = check(tokens, d, limit)
    # bf16 in, fp8 + e8m0 out
    nbytes = tokens * (4 * d + d + d // 32)
    _, us_ref = run_perftest(run_2launch, x, limit)
    _, us = run_perftest(run_fused, x, limit, q, s)
    return {
        "gfx": get_gfx_runtime(),
        "quant": "atom_triton" if atom_quantize_fp8 is not None else "torch",
        "code mismatch": nq,
        "scale mismatch": ns,
        "2launch us": us_ref,
        "flydsl us": us,
        "speedup": us_ref / us,
        "flydsl TB/s": nbytes / us / 1e6,
    }


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "FlyDSL silu_and_mul_mxfp8 unsupported on %s; skipping", get_gfx_runtime()
        )
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="silu_and_mul + MXFP8 quant in one launch (FlyDSL, gfx1250)",
    )
    parser.add_argument(
        "-t",
        "--tokens",
        type=int,
        nargs="*",
        # DeepSeek-V4.1 EP4 on MI455X: decode 1..512, prefill chunks up to 16384
        default=[1, 8, 64, 512, 2048, 8192, 16384],
    )
    # the V4.1 shared expert's intermediate width (gate_up output 4608)
    parser.add_argument("-d", "--dim", type=int, nargs="*", default=[2304])
    parser.add_argument("-l", "--limit", type=float, nargs="*", default=[10.0])
    parser.add_argument("--skip-edge", action="store_true")
    args = parser.parse_args()

    if not args.skip_edge:
        test_edge_cases()
        test_quant_rounding()
        aiter.logger.info("silu_and_mul_mxfp8 edge cases and quant rounding passed")
    df = []
    for limit, d, tokens in itertools.product(args.limit, args.dim, args.tokens):
        df.append(bench_silu_and_mul_mxfp8(tokens, d, limit))
    df = pd.DataFrame(df)
    aiter.logger.info(
        "silu_and_mul_mxfp8 summary (markdown):\n%s", df.to_markdown(index=False)
    )
    bad = df[(df["code mismatch"] != 0) | (df["scale mismatch"] != 0)]
    assert bad.empty, f"bit mismatches:\n{bad}"


if __name__ == "__main__":
    main()
