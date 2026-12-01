# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import sys

import pytest
import torch

from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime, get_gfx_runtime_for_device
from aiter.ops.gfx1201_gemm_a8w8 import (
    gemm_a8w8_bpreshuffle_gfx1201,
    gemm_a8w8_bpreshuffle_gfx1201_supported,
    gfx1201_gemm_a8w8_bpreshuffle_hip,
    shuffle_weight_gfx1201,
)
from aiter.test_common import run_perftest


def _on_gfx1201():
    try:
        return torch.cuda.is_available() and get_gfx_runtime() == "gfx1201"
    except (RuntimeError, KeyError):
        return False


ON_GFX1201 = _on_gfx1201()
requires_gfx1201 = pytest.mark.skipif(not ON_GFX1201, reason="needs a gfx1201 GPU")
requires_two_gfx1201 = pytest.mark.skipif(
    not ON_GFX1201
    or torch.cuda.device_count() < 2
    or get_gfx_runtime_for_device(1) != "gfx1201",
    reason="needs two gfx1201 GPUs",
)
DEVICE = "cuda"


def unshuffle_weight_gfx1201(wq):
    """Inverse of shuffle_weight_gfx1201, written from the documented layout."""
    n, k = wq.shape
    src = wq.view(torch.uint8).reshape(n // 32, k // 64, 32, 2, 4, 8)
    out = torch.empty(n, k, dtype=torch.uint8, device=wq.device)
    for lane in range(32):
        h, hb, e = lane // 16, (lane // 8) % 2, lane % 8
        for t in range(2):
            col = 16 * hb + 8 * t + e
            for s in range(4):
                kb = 32 * h + 8 * s
                dst = out.view(n // 32, 32, k // 64, 64)[:, col, :, kb : kb + 8]
                dst.copy_(src[:, :, lane, t, s, :])
    return out.view(wq.dtype)


def quantize(x, per_row):
    amax = x.abs().amax(dim=1, keepdim=True) if per_row else x.abs().amax()
    scale = (amax.float() / 448.0).clamp_min(1e-12)
    q = (x.float() / scale).clamp(-448, 448).to(dtypes.fp8)
    return q, scale.reshape(-1, 1) if per_row else scale.reshape(1)


def reference(xq, w, x_scale, w_scale):
    """fp64 result and the fp64 sum of |products| (bounds fp32 accumulation)."""
    scale = x_scale.double().reshape(-1, 1) * w_scale.double().reshape(1, -1)
    acc = xq.double() @ w.double().t()
    mag = xq.double().abs() @ w.double().abs().t()
    return acc * scale, mag * scale


def assert_matches_reference(got, ref):
    want, mag = ref
    want_bf16 = want.to(torch.bfloat16)
    assert got.dtype == torch.bfloat16 and got.shape == want.shape
    # One bf16 ulp of the correctly rounded result plus an fp32 accumulation
    # error term, so a different summation order may flip the last bit.
    ulp = want_bf16.double().abs() * 2.0**-7 + mag * 2.0**-20
    diff = (got.double() - want_bf16.double()).abs()
    assert bool((diff <= ulp).all()), f"max excess {(diff - ulp).max().item():.3e}"
    # Round-to-nearest-even: all but rare accumulation-order ties match exactly.
    exact = (got == want_bf16).float().mean().item()
    assert exact >= 0.999, f"only {exact:.4f} of outputs are bit-exact"


def make_case(m, n, k, per_token=True, per_channel=True, device=DEVICE):
    x = torch.randn(m, k, device=device) * 3
    w = torch.randn(n, k, device=device) * 0.05
    w[: n // 7] *= 20  # spread the per-channel scales
    x[m // 2 :] *= 0.01  # and the per-token ones
    xq, xs = quantize(x, per_token)
    wq, ws = quantize(w, per_channel)
    return xq, wq, xs, ws


# CPU checks: these run on every machine.


def test_shuffle_weight_matches_documented_layout():
    torch.manual_seed(0)
    wq = torch.randn(512, 384).to(dtypes.fp8)
    got = unshuffle_weight_gfx1201(shuffle_weight_gfx1201(wq))
    assert torch.equal(got.view(torch.uint8), wq.view(torch.uint8))


@pytest.mark.parametrize("n, k", [(500, 384), (512, 96)])
def test_shuffle_weight_rejects_unaligned(n, k):
    with pytest.raises(ValueError):
        shuffle_weight_gfx1201(torch.zeros(n, k).to(dtypes.fp8))


@pytest.mark.parametrize(
    "n, k, dtype, expected",
    [
        (256, 128, dtypes.bf16, True),
        (5376, 14336, dtypes.bf16, True),
        (0, 128, dtypes.bf16, False),
        (256, 0, dtypes.bf16, False),
        (480, 128, dtypes.bf16, False),
        (256, 192, dtypes.bf16, False),
        (256, 128, torch.float16, False),
    ],
)
def test_supported(n, k, dtype, expected):
    assert gemm_a8w8_bpreshuffle_gfx1201_supported(n, k, dtype) is expected


# GPU checks: gfx1201 only.


@requires_gfx1201
@pytest.mark.parametrize(
    "m, n, k",
    [
        (1, 256, 128),
        (7, 512, 384),
        (128, 256, 256),
        (129, 768, 640),
        (300, 1024, 1152),
        (4144, 5376, 5376),
        (1000, 2048, 14336),
    ],
)
def test_gemm(m, n, k):
    torch.manual_seed(0)
    xq, wq, xs, ws = make_case(m, n, k)
    got = gemm_a8w8_bpreshuffle_gfx1201(xq, shuffle_weight_gfx1201(wq), xs, ws)
    assert_matches_reference(got, reference(xq, wq, xs, ws))


@requires_gfx1201
@pytest.mark.parametrize("per_token", [True, False])
@pytest.mark.parametrize("per_channel", [True, False])
def test_gemm_scale_modes(per_token, per_channel):
    torch.manual_seed(0)
    xq, wq, xs, ws = make_case(77, 512, 256, per_token, per_channel)
    got = gemm_a8w8_bpreshuffle_gfx1201(xq, shuffle_weight_gfx1201(wq), xs, ws)
    assert_matches_reference(got, reference(xq, wq, xs, ws))


@requires_gfx1201
def test_zero_rows_and_columns_stay_zero():
    torch.manual_seed(0)
    xq, wq, xs, ws = make_case(200, 256, 256)
    xq[5:9] = 0
    wq[17] = 0
    got = gemm_a8w8_bpreshuffle_gfx1201(xq, shuffle_weight_gfx1201(wq), xs, ws)
    assert bool((got[5:9] == 0).all() and (got[:, 17] == 0).all())


@requires_gfx1201
def test_empty_m_returns_empty_output():
    _, wq, _, ws = make_case(1, 256, 128)
    xq = torch.empty(0, 128, device=DEVICE).to(dtypes.fp8)
    xs = torch.empty(0, 1, device=DEVICE)
    got = gemm_a8w8_bpreshuffle_gfx1201(xq, shuffle_weight_gfx1201(wq), xs, ws)
    assert got.shape == (0, 256) and got.dtype == torch.bfloat16


@requires_gfx1201
def test_non_default_stream():
    torch.manual_seed(0)
    xq, wq, xs, ws = make_case(333, 512, 512)
    wp = shuffle_weight_gfx1201(wq)
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        got = gemm_a8w8_bpreshuffle_gfx1201(xq, wp, xs, ws)
    stream.synchronize()
    assert_matches_reference(got, reference(xq, wq, xs, ws))


@requires_two_gfx1201
def test_tensors_on_a_non_current_gpu():
    torch.manual_seed(0)
    xq, wq, xs, ws = make_case(333, 512, 512, device="cuda:1")
    wp = shuffle_weight_gfx1201(wq)
    with torch.cuda.device(0):
        got = gemm_a8w8_bpreshuffle_gfx1201(xq, wp, xs, ws)
    torch.cuda.synchronize(1)
    assert got.device == xq.device
    assert_matches_reference(got, reference(xq, wq, xs, ws))


@requires_two_gfx1201
def test_rejects_tensors_on_different_gpus():
    xq, wq, xs, ws = make_case(64, 256, 128)
    with pytest.raises(ValueError, match="same GPU"):
        gemm_a8w8_bpreshuffle_gfx1201(
            xq, shuffle_weight_gfx1201(wq).to("cuda:1"), xs, ws
        )


def _invalid_calls():
    xq, wq, xs, ws = make_case(333, 512, 512)
    wp = shuffle_weight_gfx1201(wq)
    fp8 = dtypes.fp8
    empty = torch.empty
    return {
        "N % 256 != 0": (
            lambda: gemm_a8w8_bpreshuffle_gfx1201(
                xq, shuffle_weight_gfx1201(wq[:480]), xs, ws[:480]
            ),
            ValueError,
        ),
        "K % 128 != 0": (
            lambda: gemm_a8w8_bpreshuffle_gfx1201(
                xq[:, :448].contiguous(),
                shuffle_weight_gfx1201(wq[:, :448].contiguous()),
                xs,
                ws,
            ),
            ValueError,
        ),
        "N == 0": (
            lambda: gemm_a8w8_bpreshuffle_gfx1201(
                xq, empty(0, 512, device=DEVICE).to(fp8), xs, empty(0, 1, device=DEVICE)
            ),
            ValueError,
        ),
        "K == 0": (
            lambda: gemm_a8w8_bpreshuffle_gfx1201(
                empty(1, 0, device=DEVICE).to(fp8),
                empty(256, 0, device=DEVICE).to(fp8),
                xs[:1],
                ws[:256],
            ),
            ValueError,
        ),
        "WQ K != XQ K": (
            lambda: gemm_a8w8_bpreshuffle_gfx1201(xq[:, :256].contiguous(), wp, xs, ws),
            ValueError,
        ),
        "fp16 output": (
            lambda: gemm_a8w8_bpreshuffle_gfx1201(xq, wp, xs, ws, dtype=torch.float16),
            ValueError,
        ),
        "bf16 activation": (
            lambda: gemm_a8w8_bpreshuffle_gfx1201(xq.to(torch.bfloat16), wp, xs, ws),
            TypeError,
        ),
        "x_scale length": (
            lambda: gemm_a8w8_bpreshuffle_gfx1201(xq, wp, xs[:10], ws),
            ValueError,
        ),
        "CPU x_scale": (
            lambda: gemm_a8w8_bpreshuffle_gfx1201(xq, wp, xs.cpu(), ws),
            ValueError,
        ),
    }


@requires_gfx1201
@pytest.mark.parametrize(
    "case",
    [
        "N % 256 != 0",
        "K % 128 != 0",
        "N == 0",
        "K == 0",
        "WQ K != XQ K",
        "fp16 output",
        "bf16 activation",
        "x_scale length",
        "CPU x_scale",
    ],
)
def test_rejects_invalid_arguments(case):
    fn, exc = _invalid_calls()[case]
    with pytest.raises(exc):
        fn()


@requires_gfx1201
@pytest.mark.parametrize("m, n, k", [(0, 256, 128), (1, 0, 128), (1, 256, 0)])
def test_hip_entry_rejects_empty_dimensions(m, n, k):
    # The C++ entry checks again, for callers that skip the Python wrapper.
    xq = torch.zeros(m, k, device=DEVICE).to(dtypes.fp8)
    wq = torch.zeros(n, k, device=DEVICE).to(dtypes.fp8)
    one = torch.ones(1, device=DEVICE)
    y = torch.empty(m, n, dtype=torch.bfloat16, device=DEVICE)
    with pytest.raises((ValueError, RuntimeError)):
        gfx1201_gemm_a8w8_bpreshuffle_hip(xq, wq, one, one, y)


def _misaligned_copy(t):
    """Contiguous copy of t whose data pointer is one element past a 16-byte boundary."""
    es = t.element_size()
    nbytes = t.numel() * es
    buf = torch.empty(nbytes + 16, dtype=torch.uint8, device=t.device)
    out = buf[es : es + nbytes].view(t.dtype).view(t.shape)
    out.copy_(t)
    return out


@requires_gfx1201
@pytest.mark.parametrize("operand", ["XQ", "WQ", "Y"])
def test_hip_entry_rejects_misaligned_operands(operand):
    # The kernel reads XQ and WQ and writes Y with 16-byte vector accesses.
    xq, wq, xs, ws = make_case(64, 256, 128)
    wp = shuffle_weight_gfx1201(wq)
    y = torch.empty(64, 256, dtype=torch.bfloat16, device=DEVICE)
    if operand == "XQ":
        xq = _misaligned_copy(xq)
    elif operand == "WQ":
        wp = _misaligned_copy(wp)
    else:
        y = _misaligned_copy(y)
    with pytest.raises((ValueError, RuntimeError), match="16-byte aligned"):
        gfx1201_gemm_a8w8_bpreshuffle_hip(xq, wp, xs, ws, y)


@requires_gfx1201
def test_wrapper_rejects_misaligned_activation():
    xq, wq, xs, ws = make_case(64, 256, 128)
    with pytest.raises((ValueError, RuntimeError), match="16-byte aligned"):
        gemm_a8w8_bpreshuffle_gfx1201(
            _misaligned_copy(xq), shuffle_weight_gfx1201(wq), xs, ws
        )


# Benchmark: python3 op_tests/test_gfx1201_gemm_a8w8.py --scenario bench

# MiniMax-H3-Image DiT linear layers: N x K of the weight.
DIT_WEIGHTS = ((21504, 5376), (28672, 5376), (5376, 14336))


def bench_shape(m, n, k, num_iters, num_warmup):
    xq, xs = quantize(torch.randn(m, k, device=DEVICE), True)
    wq, ws = quantize(torch.randn(n, k, device=DEVICE) * 0.05, True)
    wp = shuffle_weight_gfx1201(wq)
    wt = wq.t()
    one = torch.ones(1, device=DEVICE)
    runs = {
        "gfx1201": lambda: gemm_a8w8_bpreshuffle_gfx1201(xq, wp, xs, ws),
        "scaled_mm row/col": lambda: torch._scaled_mm(
            xq, wt, scale_a=xs, scale_b=ws.reshape(1, -1), out_dtype=torch.bfloat16
        ),
        "scaled_mm tensor": lambda: torch._scaled_mm(
            xq, wt, scale_a=one, scale_b=one, out_dtype=torch.bfloat16
        ),
    }
    us = {}
    for name, fn in runs.items():
        try:
            _, us[name] = run_perftest(fn, num_iters=num_iters, num_warmup=num_warmup)
        except RuntimeError as err:
            print(f"  M{m} N{n} K{k} {name}: {str(err).splitlines()[0]}")
    return us


def bench(m_list, num_iters, num_warmup):
    names = ("gfx1201", "scaled_mm row/col", "scaled_mm tensor")
    print(
        "| M x N x K | "
        + " | ".join(f"{name} us (TFLOPS)" for name in names)
        + " | gfx1201 vs row/col |"
    )
    print("|---" * (len(names) + 2) + "|")
    for n, k in DIT_WEIGHTS:
        for m in m_list:
            us = bench_shape(m, n, k, num_iters, num_warmup)
            cells = [
                (
                    f"{us[name]:.1f} ({2 * m * n * k / us[name] / 1e6:.0f})"
                    if name in us
                    else "-"
                )
                for name in names
            ]
            ratio = (
                us.get("scaled_mm row/col", 0) / us["gfx1201"] if "gfx1201" in us else 0
            )
            print(f"| {m} x {n} x {k} | " + " | ".join(cells) + f" | {ratio:.2f}x |")


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="gemm_a8w8_bpreshuffle_gfx1201 correctness and performance",
    )
    parser.add_argument(
        "--scenario",
        choices=("verify", "bench", "all"),
        default="verify",
        help="verify: the pytest cases of this file (default)\n"
        "bench:  timings against torch._scaled_mm on the DiT weight shapes\n"
        "all:    both, verify first",
    )
    parser.add_argument(
        "-m",
        type=int,
        nargs="+",
        default=[1, 16, 64, 256, 4144],
        help="token counts to benchmark: decode / small M and the DiT M = 4144",
    )
    parser.add_argument("--iters", type=int, default=100, help="timed calls per case")
    parser.add_argument("--warmup", type=int, default=10, help="warm-up calls per case")
    args = parser.parse_args()

    rc = 0
    if args.scenario in ("verify", "all"):
        rc = pytest.main(["-q", "-p", "no:cacheprovider", __file__])
    if args.scenario in ("bench", "all"):
        if not ON_GFX1201:
            print("skip bench: gemm_a8w8_bpreshuffle_gfx1201 needs a gfx1201 GPU")
        else:
            bench(args.m, args.iters, args.warmup)
    return int(rc)


if __name__ == "__main__":
    sys.exit(main())
