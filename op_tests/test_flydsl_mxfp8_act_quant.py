# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Group-32 MXFP8 activation quant on gfx1250 (FlyDSL).

Checks ``aiter.ops.flydsl.mxfp8_act_quant.flydsl_mxfp8_act_quant`` bit for bit
(E4M3 codes and E8M0 scales) against ATOM's Triton ``quantize_fp8`` (what
DeepSeek-V4.1 runs for its unfused MXFP8 activation quants) when ATOM is
importable (``PYTHONPATH`` holding an ATOM checkout), else a torch reference of
the same math, and against aiter's HIP ``per_group_quant_hip(group_size=32,
fp8, e8m0)``, which routes to it under ``AITER_FLYDSL_MXFP8_ACT_QUANT=1``; then
times it against both.
"""

import argparse
import itertools

import pandas as pd
import pytest
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops import quant as aiter_quant
from aiter.ops.flydsl import mxfp8_act_quant as fly
from aiter.ops.flydsl.kernels.mxfp8_act_quant_gfx1250 import VECS
from aiter.test_common import benchmark, run_perftest

SUPPORTED_GFX = ["gfx1250"]
ENV = "AITER_FLYDSL_MXFP8_ACT_QUANT"

try:  # ATOM's Triton MXFP8 quant (the original kernel); optional.
    from atom.model_ops.blockscale import quantize_fp8 as atom_quantize_fp8
except Exception:  # noqa: BLE001
    atom_quantize_fp8 = None


def torch_mxfp8(x: torch.Tensor):
    """Group-32 MXFP8 of bf16 values (finite): E8M0 = ceil_pow2(max(amax, 1e-10)
    * f32(1 / 448)), E4M3 RNE of ``x / 2^(E8M0 - 127)``."""
    k = x.shape[-1]
    v = x.float().reshape(-1, k // 32, 32)
    amax = v.abs().amax(-1).clamp_min(1e-10)
    inv448 = torch.tensor(1.0 / 448.0, dtype=torch.float32, device=x.device)
    bits = (amax * inv448).view(torch.int32)
    e = ((bits + 0x7FFFFF) >> 23).clamp(1, 254)
    scale = (e << 23).view(torch.float32)
    q = (v / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(dtypes.fp8)
    return q.view(x.shape), e.to(torch.uint8).view(dtypes.fp8_e8m0).view(
        *x.shape[:-1], k // 32
    )


def ref_quant(x: torch.Tensor):
    if atom_quantize_fp8 is not None:
        return atom_quantize_fp8(x)
    return torch_mxfp8(x)


def hip_quant(x: torch.Tensor):
    """aiter's HIP MXFP8 1x32 (row-major e8m0): ``per_group_quant`` at group 32."""
    return aiter_quant.per_group_quant_hip(
        x, quant_dtype=dtypes.fp8, group_size=32, scale_type=dtypes.fp8_e8m0
    )


def run_flydsl(x: torch.Tensor, out=None, scale=None):
    return fly.flydsl_mxfp8_act_quant(x, out, scale)


def make_input(rows: int, k: int, seed: int = 0) -> torch.Tensor:
    """Gaussian groups over a wide range of magnitudes (a log-normal factor a
    group), plus edge rows: all zero (amax floor), tiny, huge, and a group whose
    amax is exactly 448 * 2^n (the ceil boundary)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    grp = torch.exp(torch.randn(rows, k // 32, 1, device="cuda", generator=g) * 3)
    x = (torch.randn(rows, k // 32, 32, device="cuda", generator=g) * grp).view(rows, k)
    if rows > 4:
        x[0].zero_()
        x[1] *= 1e-30
        x[2] = x[2].clamp(-1, 1) * 3e36
        x[3, :32] = torch.linspace(-448.0, 448.0, 32, device="cuda")
        if k >= 64:
            x[3, 32:64] = torch.linspace(-1.0, 1.0, 32, device="cuda") * 448 * 2**-20
    return x.to(torch.bfloat16)


def mismatches(a: torch.Tensor, b: torch.Tensor) -> int:
    return int((a.view(torch.uint8) != b.view(torch.uint8)).sum())


def check(rows: int, k: int, seed: int = 0):
    x = make_input(rows, k, seed)
    rq, rs = ref_quant(x)
    q, s = run_flydsl(x)
    assert q.dtype == dtypes.fp8 and s.dtype == dtypes.fp8_e8m0
    assert q.shape == (rows, k) and s.shape == (rows, k // 32)
    return x, (q, s), mismatches(q, rq), mismatches(s, rs)


def _skip_unsupported():
    if not torch.cuda.is_available() or get_gfx_runtime() not in SUPPORTED_GFX:
        pytest.skip("FlyDSL mxfp8_act_quant is gfx1250 only")


# DeepSeek-V4.1 EP4: Engram wkv input 6144, unfused wo_b input 8192, hidden 5120,
# shared-expert down input 2304, q_lora 1280; plus small / odd widths.
KS = [1280, 2304, 5120, 6144, 8192, 32, 96]


@pytest.mark.parametrize("k", KS)
@pytest.mark.parametrize("rows", [1, 3, 8, 64, 512, 1025, 2048, 8192, 16384])
def test_bitexact(rows, k):
    _skip_unsupported()
    if rows * k > 1 << 27:
        pytest.skip("too large")
    *_, nq, ns = check(rows, k)
    assert nq == 0 and ns == 0, f"rows={rows} k={k}: {nq} codes, {ns} scales"


def sweep_input(rows: int, k: int, seed: int = 0) -> torch.Tensor:
    """Each 32-value group holds random bf16 mantissas over the 24 binades below
    its first value (amax exponents -100..100): walks the E4M3 normal, subnormal
    and flush-to-zero ranges, ties included."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    shape = (rows, k // 32, 32)
    top = torch.randint(-100, 100, (rows, k // 32, 1), device="cuda", generator=g)
    below = torch.randint(0, 25, shape, device="cuda", generator=g)
    below[..., 0] = 0
    exp = (top - below + 127).clamp(1, 254)
    mant = torch.randint(0, 128, shape, device="cuda", generator=g)
    sign = torch.randint(0, 2, shape, device="cuda", generator=g)
    x = ((sign << 15) | (exp << 7) | mant).to(torch.int16).view(torch.bfloat16)
    return x.view(rows, k)


def test_quant_rounding():
    """Every E4M3 range and every E8M0 boundary, against ATOM and HIP."""
    _skip_unsupported()
    for seed in range(3):
        x = sweep_input(4096, 2304, seed)
        q, s = run_flydsl(x)
        for name, (rq, rs) in (("ref", ref_quant(x)), ("hip", hip_quant(x))):
            assert mismatches(q, rq) == 0 and mismatches(s, rs) == 0, (name, seed)


@pytest.mark.parametrize("vec", VECS)
def test_nonfinite(vec, monkeypatch):
    """Inf / NaN: aiter HIP's rule (a NaN does not raise the scale; a group
    holding an Inf gets 2^127, 0xFE), byte for byte, through every lane width's
    amax reduction. (ATOM writes 0xFF for an Inf group, and its NaN handling
    follows Triton's max.)"""
    _skip_unsupported()
    monkeypatch.setattr(fly, "launch_config", lambda numel: (vec, 256, 2))
    check_nonfinite()


def check_nonfinite():
    x = make_input(64, 1280, seed=7)
    x[5, 3] = float("inf")
    x[6, 40] = float("-inf")
    x[7, 70] = float("nan")
    x[8, 96:128] = float("nan")
    x[9, 0] = float("nan")
    x[9, 1] = float("inf")
    q, s = run_flydsl(x)
    rq, rs = hip_quant(x)
    assert mismatches(q, rq) == 0 and mismatches(s, rs) == 0


def test_edge_cases():
    """Leading dims, 1-D, empty, caller buffers (uint8 scales), no write past the
    outputs, a non-contiguous input, bad args."""
    _skip_unsupported()
    k = 2304
    x = make_input(24, k, seed=3)
    rq, rs = ref_quant(x)
    q, s = run_flydsl(x.view(2, 3, 4, k))
    assert q.shape == (2, 3, 4, k) and s.shape == (2, 3, 4, k // 32)
    assert mismatches(q.view(24, k), rq) == 0 and mismatches(s.view(24, -1), rs) == 0

    q, s = run_flydsl(x[5])
    assert q.shape == (k,) and s.shape == (k // 32,)
    assert mismatches(q, rq[5]) == 0 and mismatches(s, rs[5]) == 0

    q, s = run_flydsl(x[:0])
    assert q.shape == (0, k) and s.shape == (0, k // 32)

    # a column slice: copied to contiguous first
    q, s = run_flydsl(x[:, 64:])
    rq2, rs2 = ref_quant(x[:, 64:].contiguous())
    assert mismatches(q, rq2) == 0 and mismatches(s, rs2) == 0

    # caller buffers one row longer, filled with a sentinel; uint8 scales
    for kk in (2304, 8192, 32):
        x = make_input(37, kk, seed=4)
        rq, rs = ref_quant(x)
        q_buf = torch.full((38, kk), 0x5A, dtype=torch.uint8, device="cuda")
        s_buf = torch.full((38, kk // 32), 0x5A, dtype=torch.uint8, device="cuda")
        run_flydsl(x, q_buf[:37].view(dtypes.fp8), s_buf[:37])
        assert mismatches(q_buf[:37], rq) == 0 and mismatches(s_buf[:37], rs) == 0
        assert (q_buf[37] == 0x5A).all() and (s_buf[37] == 0x5A).all(), kk

    x = make_input(4, k)
    out = torch.empty(4, k, dtype=dtypes.fp8, device="cuda")
    scale = torch.empty(4, k // 32, dtype=dtypes.fp8_e8m0, device="cuda")
    bad = [
        (x.float(), None, None),  # fp32 input
        (x[:, :48].contiguous(), None, None),  # K not a multiple of 32
        (x, out[:, :-32].contiguous(), None),  # out shape
        (x, out.view(torch.uint8), None),  # out dtype
        (x, None, scale[:, :-1].contiguous()),  # scale shape
        (x, None, scale.float()),  # scale dtype
        (x, None, torch.empty(k // 32, 4, device="cuda", dtype=torch.uint8).t()),
    ]
    for args in bad:
        with pytest.raises((ValueError, RuntimeError)):
            run_flydsl(*args)


def test_unaligned():
    """Input and outputs at odd byte offsets (views into larger buffers)."""
    _skip_unsupported()
    rows, k = 33, 1280
    x = make_input(rows, k, seed=6)
    rq, rs = ref_quant(x)
    flat = torch.empty(rows * k + 1, dtype=torch.bfloat16, device="cuda")
    xs = flat[1:].view(rows, k)
    xs.copy_(x)
    q_buf = torch.empty(rows * k + 3, dtype=torch.uint8, device="cuda")
    s_buf = torch.empty(rows * k // 32 + 1, dtype=torch.uint8, device="cuda")
    q, s = run_flydsl(
        xs, q_buf[3:].view(dtypes.fp8).view(rows, k), s_buf[1:].view(rows, k // 32)
    )
    assert mismatches(q, rq) == 0 and mismatches(s, rs) == 0


@pytest.mark.parametrize(
    "cfg",
    [(v, t, i) for v in VECS for t in (64, 256) for i in (1, 2, 4)]
    + [(8, 1024, 8), (32, 1024, 8)],
)
def test_launch_configs(cfg, monkeypatch):
    """Every lane width and block shape, partial last blocks included, writes
    exactly the outputs (sentinel after them)."""
    _skip_unsupported()
    monkeypatch.setattr(fly, "launch_config", lambda numel: cfg)
    for rows, k in ((37, 2304), (1025, 1280), (13, 8192), (11, 32), (3, 96)):
        x = make_input(rows, k, seed=5)
        rq, rs = ref_quant(x)
        q_buf = torch.full((rows + 1, k), 0x5A, dtype=torch.uint8, device="cuda")
        s_buf = torch.full((rows + 1, k // 32), 0x5A, dtype=torch.uint8, device="cuda")
        run_flydsl(x, q_buf[:rows].view(dtypes.fp8), s_buf[:rows])
        assert mismatches(q_buf[:rows], rq) == 0, (rows, k)
        assert mismatches(s_buf[:rows], rs) == 0, (rows, k)
        assert (q_buf[rows] == 0x5A).all() and (
            s_buf[rows] == 0x5A
        ).all(), f"rows={rows} k={k}: overrun"


def test_dispatch_env(monkeypatch):
    """``AITER_FLYDSL_MXFP8_ACT_QUANT``: 1 routes aiter's MXFP8 1x32 quant
    (``per_group_quant_hip`` / ``per_1x32_mx_quant_hip``, row-major e8m0) of a
    bf16 input to FlyDSL, unset / 0 keeps HIP, anything else is an error."""
    _skip_unsupported()
    calls = []
    real = fly.flydsl_mxfp8_act_quant

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(fly, "flydsl_mxfp8_act_quant", spy)
    x = make_input(64, 6144)
    monkeypatch.delenv(ENV, raising=False)
    hq, hs = hip_quant(x)
    assert not calls
    monkeypatch.setenv(ENV, "1")
    q, s = hip_quant(x)
    assert len(calls) == 1
    assert q.shape == hq.shape and s.shape == hs.shape and s.dtype == hs.dtype
    assert mismatches(q, hq) == 0 and mismatches(s, hs) == 0
    q, s = aiter_quant.per_1x32_mx_quant_hip(
        x, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
    )
    assert len(calls) == 2
    assert mismatches(q, hq) == 0 and mismatches(s, hs) == 0
    # not taken: fp32 scales, another group size, fp16 input
    aiter_quant.per_group_quant_hip(
        x, quant_dtype=dtypes.fp8, group_size=32, scale_type=dtypes.fp32
    )
    hip_quant(x.half())
    aiter_quant.per_group_quant_hip(
        x, quant_dtype=dtypes.fp8, group_size=64, scale_type=dtypes.fp8_e8m0
    )
    assert len(calls) == 2
    monkeypatch.setenv(ENV, "0")
    hip_quant(x)
    assert len(calls) == 2
    monkeypatch.setenv(ENV, "yes")
    with pytest.raises(ValueError):
        hip_quant(x)


@benchmark()
def bench_mxfp8_act_quant(tokens: int, k: int):
    x, (q, s), nq, ns = check(tokens, k)
    nbytes = tokens * (2 * k + k + k // 32)  # bf16 in, fp8 + e8m0 out
    _, us_ref = run_perftest(ref_quant, x)
    _, us_hip = run_perftest(hip_quant, x)
    _, us = run_perftest(run_flydsl, x, q, s)
    return {
        "gfx": get_gfx_runtime(),
        "ref": "atom_triton" if atom_quantize_fp8 is not None else "torch",
        "code mismatch": nq,
        "scale mismatch": ns,
        "ref us": us_ref,
        "hip us": us_hip,
        "flydsl us": us,
        "vs ref": us_ref / us,
        "flydsl TB/s": nbytes / us / 1e6,
    }


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "FlyDSL mxfp8_act_quant unsupported on %s; skipping", get_gfx_runtime()
        )
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="group-32 MXFP8 activation quant (FlyDSL, gfx1250)",
    )
    parser.add_argument(
        "-t",
        "--tokens",
        type=int,
        nargs="*",
        # DeepSeek-V4.1 EP4 on MI455X: decode 1..512, prefill chunks up to 16384
        default=[1, 8, 64, 512, 2048, 8192, 16384],
    )
    parser.add_argument(
        "-k", "--dim", type=int, nargs="*", default=[1280, 2304, 5120, 6144, 8192]
    )
    parser.add_argument("--skip-edge", action="store_true")
    args = parser.parse_args()

    if not args.skip_edge:
        test_edge_cases()
        test_quant_rounding()
        check_nonfinite()
        aiter.logger.info("mxfp8_act_quant edge cases and rounding passed")
    df = []
    for k, tokens in itertools.product(args.dim, args.tokens):
        df.append(bench_mxfp8_act_quant(tokens, k))
    df = pd.DataFrame(df)
    aiter.logger.info(
        "mxfp8_act_quant summary (markdown):\n%s", df.to_markdown(index=False)
    )
    bad = df[(df["code mismatch"] != 0) | (df["scale mismatch"] != 0)]
    assert bad.empty, f"bit mismatches:\n{bad}"


if __name__ == "__main__":
    main()
