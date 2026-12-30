import argparse
import os
import random
import resource
import subprocess
import sys

import numpy as np
import torch

from aiter.ops.groupnorm import GroupNorm
from aiter.test_common import checkAllclose, perftest

random.seed(0)
torch.manual_seed(0)
np.random.seed(0)


@perftest(num_iters=25, num_warmup=5, num_rotate_args=1, use_cuda_event=True)
def run_torch_autocast(norm, x):
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
        return norm(x, use_torch=True)


@perftest(num_iters=25, num_warmup=5, num_rotate_args=1, use_cuda_event=True)
def run_aiter_autocast(norm, x):
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
        return norm(x)


def test_autocast_matches_torch(spatial_size=64):
    device = torch.device("cuda")
    num_groups = 32
    num_channels = 128
    norm = GroupNorm(
        num_groups,
        num_channels,
        eps=1e-6,
        affine=True,
        device=device,
        dtype=torch.bfloat16,
    )
    norm.weight = torch.nn.Parameter(
        torch.randn(num_channels, dtype=torch.bfloat16, device=device)
    )
    norm.bias = torch.nn.Parameter(
        torch.randn(num_channels, dtype=torch.bfloat16, device=device)
    )
    x = torch.randn(
        (1, num_channels, 4, spatial_size, spatial_size),
        dtype=torch.float16,
        device=device,
    )

    expected, torch_us = run_torch_autocast(norm, x)
    actual, aiter_us = run_aiter_autocast(norm, x)

    assert expected.dtype == torch.float32
    assert actual.dtype == expected.dtype
    message = (
        f"[perf] shape: {tuple(x.shape)}, torch: {torch_us:.2f} us, "
        f"aiter: {aiter_us:.2f} us, speedup: {torch_us / aiter_us:.2f}x "
    )
    mismatch_ratio = checkAllclose(
        actual,
        expected,
        rtol=1e-3,
        atol=1e-2,
        tol_err_ratio=0,
        msg=message,
    )
    assert mismatch_ratio == 0


def _group_norm_float64(x, num_groups, weight, bias, eps):
    """GroupNorm computed in float64, so the reference has no cancellation error."""
    shape = x.shape
    xg = x.double().reshape(shape[0], num_groups, -1)
    mean = xg.mean(dim=-1, keepdim=True)
    var = xg.var(dim=-1, unbiased=False, keepdim=True)
    y = ((xg - mean) / torch.sqrt(var + eps)).reshape(shape)
    affine_shape = (1, shape[1]) + (1,) * (len(shape) - 2)
    return y * weight.double().reshape(affine_shape) + bias.double().reshape(
        affine_shape
    )


# (dtype, value, spatial size): constant groups whose one-pass variance
# E[x^2] - E[x]^2 rounds below -eps in float32 without the clamp, so the output is
# NaN (#9897). Each case was checked to give NaN on gfx950 before the fix.
_CONSTANT_INPUTS = (
    (torch.float32, 10000.1, 3),
    (torch.bfloat16, 14.0625, 333),
    (torch.float16, 14.3203125, 5),
)


def test_constant_input_is_finite_and_exact():
    device = torch.device("cuda")
    num_groups, num_channels = 2, 4
    for dtype, value, spatial in _CONSTANT_INPUTS:
        norm = GroupNorm(
            num_groups, num_channels, eps=1e-5, affine=True, device=device, dtype=dtype
        )
        norm.weight = torch.nn.Parameter(
            torch.tensor([1.0, -2.0, 0.5, 3.0], dtype=dtype, device=device)
        )
        norm.bias = torch.nn.Parameter(
            torch.tensor([0.25, -1.0, 2.0, 0.0], dtype=dtype, device=device)
        )
        x = torch.full((2, num_channels, spatial), value, dtype=dtype, device=device)

        actual = norm(x)
        expected = _group_norm_float64(x, num_groups, norm.weight, norm.bias, 1e-5)

        assert torch.isfinite(actual).all(), f"{dtype}: constant input gave {actual}"
        # A constant group normalizes to 0, so the output is the bias.
        torch.testing.assert_close(
            actual.double(),
            expected,
            rtol=0,
            atol=1e-2,
            msg=lambda m, dtype=dtype: f"{dtype}: {m}",
        )


def test_mixed_dtype_without_autocast_is_rejected():
    code = """
import torch
from aiter.ops.groupnorm import groupnorm_run

x = torch.randn((1, 8, 4, 4), dtype=torch.float16, device="cuda")
weight = torch.randn(8, dtype=torch.bfloat16, device="cuda")
bias = torch.randn(8, dtype=torch.bfloat16, device="cuda")
groupnorm_run(x, 4, weight, bias, 1e-6)
"""
    env = os.environ.copy()
    env.pop("AITER_REBUILD", None)

    def disable_core_dump():
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    process = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        preexec_fn=disable_core_dump,
        check=False,
    )
    output = process.stdout + process.stderr
    assert process.returncode != 0
    assert (
        "groupnorm requires input, output, weight, and bias to have the same dtype"
        in output
    )


class GroupNormTimer:
    def __init__(self, num_groups, num_channels, device, dtype):
        self.norm = GroupNorm(
            num_groups, num_channels, eps=1e-6, affine=True, device=device, dtype=dtype
        )
        self.norm.weight = torch.nn.Parameter(
            torch.randn((num_channels,), dtype=dtype, device=device)
        )
        self.norm.bias = torch.nn.Parameter(
            torch.randn((num_channels,), dtype=dtype, device=device)
        )
        self.num_channels = num_channels
        self.device = device
        self.dtype = dtype

    @torch.inference_mode()
    def run_and_get_time(self, input_dims: list, print_tensors: bool = False):
        num_warmups = 5
        num_iters = 25

        assert len(input_dims) >= 3
        assert input_dims[1] == self.num_channels

        x = torch.randn(tuple(input_dims), dtype=self.dtype, device=self.device)
        if print_tensors:
            print("x :")
            print(x)

        with torch.no_grad():
            for _ in range(num_warmups):
                y = self.norm(x, use_torch=True)
        e_start = torch.cuda.Event(enable_timing=True)
        e_end = torch.cuda.Event(enable_timing=True)
        e_start.record()
        with torch.no_grad():
            for _ in range(num_iters):
                y = self.norm(x, use_torch=True)
        e_end.record()
        e_end.synchronize()
        time_elapsed_torch = e_start.elapsed_time(e_end) / num_iters
        if print_tensors:
            print("y :")
            print(y)

        for _ in range(num_warmups):
            z = self.norm(x, use_torch=False)
        e_start = torch.cuda.Event(enable_timing=True)
        e_end = torch.cuda.Event(enable_timing=True)
        e_start.record()
        for _ in range(num_iters):
            z = self.norm(x, use_torch=False)
        e_end.record()
        e_end.synchronize()
        time_elapsed_opt = e_start.elapsed_time(e_end) / num_iters
        if print_tensors:
            print("z :")
            print(z)

        rtol = 1e-2 if self.dtype == torch.bfloat16 else 1e-3
        is_equal = torch.allclose(y, z, rtol=rtol, atol=1e-2)
        return (time_elapsed_torch, time_elapsed_opt, is_equal)


def str2tuple(s):
    return tuple(map(int, s.split(",")))


def main(args):
    torch.set_printoptions(precision=6)

    device = torch.device(args.device)
    if args.dtype == "float16":
        dtype = torch.float16
    elif args.dtype == "float32":
        dtype = torch.float32
    elif args.dtype == "bfloat16":
        dtype = torch.bfloat16
    else:
        raise ValueError(f"Unsupported dtype: {args.dtype}")

    bench_shapes = args.bench_shapes

    speedups = []
    for shape in bench_shapes:
        norm_timer = GroupNormTimer(shape[0], shape[2], device, dtype)
        torch_time, opt_time, is_equal = norm_timer.run_and_get_time(
            shape[1:], print_tensors=args.print_tensors
        )
        speedup = torch_time / opt_time if opt_time > 0 else float("inf")
        speedups.append(speedup)

        print(
            f"shape={shape} torch_time={torch_time:.4f} ms, opt_time={opt_time:.4f} ms, speedup={speedup:.4f} is_equal={is_equal}",
            flush=True,
        )

    print("\n=== Performance Summary ===")
    print("Speedups with all shapes, including batch_size > 1 and odd hw values:")
    print(f"Average speedup: {np.mean(speedups):.4f}", flush=True)
    print(f"Median speedup: {np.median(speedups):.4f}", flush=True)

    if len(speedups) > 6:
        print("\nSpeedups with batch_size == 1 only")
        speedups_batch1 = speedups[:-6]
        print(f"Average speedup: {np.mean(speedups_batch1):.4f}", flush=True)
        print(f"Median speedup: {np.median(speedups_batch1):.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="GroupNorm Performance Benchmark",
    )

    parser.add_argument(
        "-b",
        "--bench_shapes",
        nargs="*",
        type=str2tuple,
        default=[
            [1, 1, 1, 2],
            [4, 1, 4, 4],
            [8, 1, 512, 1728],
            [16, 1, 128, 9, 144, 256],
            [32, 1, 512, 1728],
            [32, 1, 512, 5120],
            [32, 1, 128, 9, 144, 256],
            [32, 1, 128, 17, 256, 128],
            [32, 1, 128, 17, 256, 256],
            [32, 1, 256, 9, 128, 128],
            [32, 1, 256, 9, 128, 256],
            [32, 1, 256, 17, 144, 256],
            [32, 1, 256, 17, 256, 256],
            [32, 1, 512, 3, 18, 32],
            [32, 1, 512, 3, 64, 64],
            [32, 1, 512, 5, 32, 32],
            [32, 1, 512, 5, 64, 64],
            [32, 1, 512, 9, 128, 128],
            [32, 4, 256, 17, 144, 256],
            [32, 7, 512, 3, 18, 32],
            [32, 3, 512, 5, 64, 64],
            [16, 3, 256, 5, 7, 11],
            [16, 1, 32, 15, 17, 11],
            [16, 5, 32, 2, 5, 3],
        ],
        help="""Benchmark shapes in format [num_groups, batch_size, num_channels, ...]
        e.g.: -b 1,1,1,2 4,1,4,4 8,1,512,1728""",
    )

    parser.add_argument(
        "-d",
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device to run benchmark on (default: cuda)",
    )

    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["float16", "float32", "bfloat16"],
        help="Data type to use (default: float16)",
    )

    parser.add_argument(
        "--print_tensors",
        action="store_true",
        help="Print input and output tensors for debugging",
    )

    parser.add_argument(
        "--num_warmups",
        type=int,
        default=5,
        help="Number of warmup iterations (default: 5)",
    )

    parser.add_argument(
        "--num_iters",
        type=int,
        default=25,
        help="Number of measurement iterations (default: 25)",
    )

    parser.add_argument(
        "--autocast-spatial-size",
        type=int,
        default=64,
        help="Spatial size for the Hunyuan autocast regression (default: 64)",
    )

    args = parser.parse_args()

    test_autocast_matches_torch(args.autocast_spatial_size)
    test_constant_input_is_finite_and_exact()
    test_mixed_dtype_without_autocast_is_rejected()

    print("=== GroupNorm Performance Benchmark ===", flush=True)
    print(f"Device: {args.device}", flush=True)
    print(f"Data type: {args.dtype}", flush=True)
    print(f"Number of warmups: {args.num_warmups}", flush=True)
    print(f"Number of iterations: {args.num_iters}", flush=True)
    print(f"Number of benchmark shapes: {len(args.bench_shapes)}", flush=True)
    print("=" * 50, flush=True)

    main(args)

    print("\n=== Benchmark Complete ===", flush=True)
