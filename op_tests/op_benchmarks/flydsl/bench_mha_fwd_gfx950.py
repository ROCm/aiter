# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Compare dense FlyDSL and the original flash_attn_func GPU kernels on gfx950.

Run e.g. HIP_VISIBLE_DEVICES=0 python op_tests/op_benchmarks/flydsl/bench_mha_fwd_gfx950.py --csv gpu0.csv
Use --shard I --shards N for parallel runs. Each pair shares Q/K/V and GPU.
Timing includes all GPU kernels (conversions and fills included), excluding
compilation, warmup and host time. The GPU trace must contain the target kernel.
Use --backend fp8 for a separate sweep of dense E4M3, the previous BF16
conversion path, native dual-wave FlyDSL and ASM v3 on their valid shapes.
"""

import argparse
import csv
import os
from dataclasses import asdict, dataclass
from functools import partial
from statistics import median
from unittest.mock import patch

import torch

import aiter
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops import mha
from aiter.test_mha_common import attention_ref


@dataclass(frozen=True)
class Case:
    backend: str
    d: int
    dv: int
    causal: bool
    b: int = 2
    sq: int = 1024
    sk: int = 1024
    h: int = 8
    hk: int = 2
    dtype: str = "bf16"
    feature: str = ""


def cases():
    for causal in (False, True):
        for backend in ("opus", "asm", "triton"):
            for d in ((128, 192) if backend == "asm" else (64, 128, 192)):
                dv = min(d, 128)
                yield Case(backend, d, dv, causal)
                yield Case(backend, d, dv, causal, 1, 512, 512, 16, 16)
                yield Case(backend, d, dv, causal, 1, 4096, 4096, 16, 4)
                if backend != "asm":
                    yield Case(backend, d, dv, causal, 2, 128, 2048, 8, 2)
            if backend != "asm":
                yield Case(backend, 128, 128, causal, feature="sink")
                if causal:
                    yield Case(backend, 128, 128, causal, feature="window")
            if backend != "opus":
                for d in (128, 256):
                    yield Case(backend, d, d, causal, dtype="fp8", feature="head")
                    if backend == "asm":
                        yield Case(backend, d, d, causal, dtype="fp8", feature="tensor")
        for d in (64, 128, 256):
            yield Case("triton", d, d, causal, dtype="fp16")
        for d in (80, 256):
            yield Case("triton", d, d, causal)
    for causal in (False, True):
        for d, dv in ((64, 64), (128, 128), (192, 128), (256, 256)):
            yield Case("triton", d, dv, causal, dtype="fp32")


def fp8_cases():
    """Cover every native BSHD dimension pair plus ASM D256 and per-head scales."""
    for causal in (False, True):
        for d in (64, 128, 192, 256, 320):
            max_dv = {256: 160, 320: 96}.get(d, 192)
            for dv in range(64, max_dv + 1, 32):
                yield Case("fp8", d, dv, causal, dtype="fp8", feature="tensor")
            if d == 256:
                yield Case("fp8", d, d, causal, dtype="fp8", feature="tensor")
        for d in (128, 256):
            for b, sq, sk, h, hk in (
                (1, 256, 256, 16, 4),
                (1, 512, 512, 16, 16),
                (1, 2048, 2048, 16, 4),
                (1, 4096, 4096, 16, 4),
                (2, 128, 2048, 8, 2),
                (2, 257, 513, 8, 2),
                (1, 1024, 1024, 8, 1),
            ):
                yield Case("fp8", d, d, causal, b, sq, sk, h, hk, "fp8", "tensor")
            for s in (512, 1024, 2048):
                yield Case("fp8", d, d, causal, 2, s, s, 8, 2, "fp8", "head")
        for sq, sk, d, dv, h, hk in (
            (1, 4096, 128, 128, 32, 8),
            (73, 317, 192, 128, 6, 2),
            (2048, 2048, 64, 64, 16, 16),
            (4096, 4096, 192, 128, 16, 4),
            (2048, 2048, 128, 128, 32, 8),
        ):
            yield Case("fp8", d, dv, causal, 1, sq, sk, h, hk, "fp8", "tensor")


def inputs(c):
    torch.manual_seed(42)
    dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp8": torch.float8_e4m3fn,
        "fp32": torch.float32,
    }[c.dtype]

    def rand(s, h, d):
        return torch.randn(c.b, s, h, d, device="cuda", dtype=torch.float32).to(dtype)

    q, k, v = rand(c.sq, c.h, c.d), rand(c.sk, c.hk, c.d), rand(c.sk, c.hk, c.dv)
    sink = torch.linspace(-2, 5, c.h, device="cuda") if c.feature == "sink" else None
    window = (255 if c.feature == "window" else -1, -1)
    args = {"causal": c.causal, "window_size": window, "sink_ptr": sink}
    fn = aiter.flash_attn_func
    ref_inputs = [x.float() for x in (q, k, v)]
    if c.dtype == "fp8":
        fn = aiter.flash_attn_fp8_pertensor_func
        shape = (c.b, c.hk) if c.feature == "head" else (1,)
        for i, name in enumerate(("q_descale", "k_descale", "v_descale")):
            factor = torch.rand(shape, device="cuda") * 0.4 + 0.75
            args[name] = factor
            if factor.ndim == 2:
                factor = factor.repeat_interleave(c.h // c.hk if i == 0 else 1, 1)[
                    :, None, :, None
                ]
            ref_inputs[i] *= factor
    ref = attention_ref(*ref_inputs, causal=c.causal, window_size=window, sink=sink)[0]
    public = partial(fn, q, k, v, **args)
    # Call each baseline directly. The public route is now shape-dependent
    # for both values of ENABLE_CK and may select FlyDSL on its own.
    if c.backend == "opus":
        baseline = partial(
            mha.fmha_fwd_bf16_opus_fwd,
            q,
            k,
            v,
            c.d**-0.5,
            c.causal,
            window_size_left=window[0],
            sink=sink,
        )
        return (baseline, public), ref
    if c.backend in ("asm", "fp8"):

        def asm():
            return mha.fmha_v3_fwd(
                q,
                k,
                v,
                0.0,
                c.d**-0.5,
                c.causal,
                *window,
                False,
                False,
                1,
                q_descale=args.get("q_descale"),
                k_descale=args.get("k_descale"),
                v_descale=args.get("v_descale"),
            )[0]

        if c.backend == "asm":
            return (asm, public), ref

        from aiter.ops.flydsl.fmha_kernels import (
            flydsl_flash_attn_batch_fwd,
            flydsl_mha_fwd,
        )

        scales = {key: args[key] for key in ("q_descale", "k_descale", "v_descale")}
        native = partial(
            flydsl_flash_attn_batch_fwd, q, k, v, causal=c.causal, **scales
        )

        def cast():
            return flydsl_mha_fwd(
                q, k, v, 0.0, c.d**-0.5, c.causal, fp8_mfma=False, **scales
            )[0]

        candidates = {
            "dense": (public, "dense_fwd_kernel"),
            "cast": (cast, "dense_fwd_kernel"),
        }
        if native() is not None:
            candidates["native"] = (native, "flash_attn_dualwave")
        if (
            c.sq > 128
            and c.d == c.dv
            and c.d in (128, 256)
            and c.h // c.hk in (1, 2, 4, 8, 16)
        ):
            candidates["asm"] = (asm, "fmha_fwd_hd")
        return candidates, ref
    if c.dtype == "fp8":
        from aiter.ops.triton.attention.mha_v3 import flash_attn_func as triton_fwd

        args.pop("sink_ptr")
    else:
        from aiter.ops.triton.attention.mha import flash_attn_func as triton_fwd

        args["sink"] = args.pop("sink_ptr")
    return (partial(triton_fwd, q, k, v, **args), public), ref


def measure(fn, expected, repeat, *, single_kernel=False):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    # rocprofiler may drop part of a trace under load. Discard that
    # entire sample and retry. Never average a partial list of kernels.
    for _ in range(3):
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            for _ in range(repeat):
                fn()
            torch.cuda.synchronize()
        events = [e for e in prof.key_averages() if e.device_time_total]
        hits = [e for e in events if expected in e.key]
        if single_kernel and len(events) > 1:
            raise RuntimeError(
                f"Expected a single kernel, got {[e.key[:80] for e in events]}"
            )
        if (
            len(hits) == 1
            and hits[0].count == repeat
            and all(e.count % repeat == 0 for e in events)
        ):
            return (
                sum(e.device_time_total for e in events) / repeat,
                hits[0].device_time_total / repeat,
                hits[0].key,
            )
    raise RuntimeError(
        f"Expected {repeat} {expected} launches, got {[(e.key[:80], e.count) for e in events]}"
    )


@torch.no_grad()
def compare(c, repeat, rounds):
    functions, ref = inputs(c)
    fp8 = c.dtype == "fp8"
    triton = c.backend == "triton"
    expected = {
        "opus": "opus_gqa",
        "asm": "fmha_fwd_hd",
        "triton": "attn_fwd.kd" if fp8 else "_attn_fwd_IS_CAUSAL",
    }[c.backend]
    fly = "dense_fwd_kernel"
    settings = {"AITER_FORCE_FLYDSL_MHA_FWD": "1"}
    row = asdict(c)
    times = [[], []]
    core = [[], []]
    with patch.object(mha, "ENABLE_CK", not triton), patch.dict(os.environ, settings):
        for r in range(rounds):
            for i in ((0, 1) if r % 2 == 0 else (1, 0)):
                fn = functions[i]
                label = ("base", "fly")[i]
                if r == 0:
                    out = fn()
                    assert out.dtype == (
                        torch.float32
                        if (fp8 and triton) or c.dtype == "fp32"
                        else torch.float16 if c.dtype == "fp16" else torch.bfloat16
                    )
                    row[label + "_max_err"] = (out.float() - ref).abs().max().item()
                    row[label + "_rmse"] = (
                        (out.float() - ref).square().mean().sqrt().item()
                    )
                    rtol, atol = {
                        "fp8": (0.1, 0.1),
                        "bf16": (0.02, 0.01),
                        "fp16": (0.002, 0.002),
                        "fp32": (1e-4, 1e-5),
                    }[c.dtype]
                    passed = torch.allclose(out.float(), ref, rtol=rtol, atol=atol)
                    row[label + "_ok"] = passed
                    if not passed:
                        if i:
                            torch.testing.assert_close(
                                out.float(), ref, rtol=rtol, atol=atol
                            )
                        print(
                            "Baseline failed the FP32 check. Excluding its speedup.",
                            flush=True,
                        )
                total, main, kernel = measure(fn, (expected, fly)[i], repeat)
                times[i].append(total)
                core[i].append(main)
                row[label + "_kernel"] = kernel
    for i, label in enumerate(("base", "fly")):
        row[label + "_us"] = median(times[i])
        row[label + "_main_us"] = median(core[i])
    row["speedup"] = row["base_us"] / row["fly_us"] if row["base_ok"] else None
    row["latency_pct"] = (1 / row["speedup"] - 1) * 100 if row["base_ok"] else None
    return row


@torch.no_grad()
def compare_fp8(c, repeat, rounds):
    """Time all eligible implementations with identical FP8 values and scales."""
    row = asdict(c)
    with patch.object(mha, "ENABLE_CK", True), patch.dict(
        os.environ, {"AITER_FORCE_FLYDSL_MHA_FWD": "1"}
    ):
        candidates, ref = inputs(c)
        samples = {name: [] for name in candidates}
        for name in ("dense", "cast", "native", "asm"):
            for key in ("max_err", "rmse", "ok", "us", "main_us", "kernel"):
                row[f"{name}_{key}"] = None
            if name not in candidates:
                continue
            out = candidates[name][0]()
            assert out.dtype == torch.bfloat16 and out.shape == ref.shape
            err = (out.float() - ref).abs()
            row[name + "_max_err"] = err.max().item()
            row[name + "_rmse"] = err.square().mean().sqrt().item()
            row[name + "_ok"] = torch.allclose(out.float(), ref, rtol=0.1, atol=0.1)
            if name == "dense":
                tol = 0.01 if c.feature == "head" else 0.1
                torch.testing.assert_close(out.float(), ref, rtol=tol, atol=tol)
        names = list(candidates)
        for r in range(rounds):
            j = r % len(names)
            for name in names[j:] + names[:j]:
                total, main, kernel = measure(
                    *candidates[name], repeat, single_kernel=name == "dense"
                )
                samples[name].append((total, main))
                row[name + "_kernel"] = kernel
        for name in names:
            row[name + "_us"], row[name + "_main_us"] = map(median, zip(*samples[name]))
        for name in ("cast", "native", "asm"):
            row[name + "_speedup"] = (
                row[name + "_us"] / row["dense_us"] if row[name + "_ok"] else None
            )
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--repeat", type=int, default=20)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--backend", choices=("opus", "asm", "triton", "fp8"))
    args = p.parse_args()
    if get_gfx_runtime() != "gfx950" or not mha._FLYDSL_AVAILABLE:
        p.error("FlyDSL on gfx950 required")
    if not 0 <= args.shard < args.shards or min(args.rounds, args.repeat) < 1:
        p.error("invalid shard, rounds or repeat")
    writer = None
    with open(args.csv, "w", newline="") as f:
        suite = fp8_cases() if args.backend == "fp8" else cases()
        for n, c in enumerate(suite):
            if n % args.shards != args.shard or (
                args.backend and args.backend != c.backend
            ):
                continue
            print(n, c, flush=True)
            run = compare_fp8 if c.backend == "fp8" else compare
            row = dict(case=n, **run(c, args.repeat, args.rounds))
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            f.flush()


if __name__ == "__main__":
    main()
