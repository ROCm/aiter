# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Mega-MHC correctness checks and HIP / FlyDSL / Triton performance table.

Each selected shape runs reference checks before timing.
Use --check-only to check those shapes and backends without benchmarking.
--backends asm runs mega_mhc with AITER_MEGA_MHC_ASM on, the gfx1250 default:
shapes with an asm kernel run it, the others take the HIP fallback, and the
asm_path column shows which one ran. hip forces AITER_MEGA_MHC_ASM=0.
--asm-suite reuses one workspace per T across every mode, BF16 and both MXFP8
scale layouts on both sides of the asm/HIP boundaries, then replays the same
calls from one CUDA graph with new inputs.
"""

import argparse
import contextlib
import copy
import itertools
import math
import os
from functools import cache
from statistics import median

import aiter
import aiter.ops.mega_mhc as mega_mhc_module
import pandas as pd
import pytest
import torch
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.mega_mhc import (
    _STREAM_VARIANTS,
    _asm_tile,
    _counter_state_ok,
    mega_mhc,
    mega_mhc_shuffle_fn,
    prepare_mega_mhc,
)
from aiter.ops.shuffle import shuffle_mxfp8fp4_scale
from aiter.test_common import (
    benchmark,
    checkAllclose,
    device_memory_profiling,
    run_perftest,
)

# rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult, sinkhorn_repeat
ARGS = (1e-6, 1e-6, 1e-6, 2.0, 20)
MODES = ("post", "no_post", "identity_pre", "no_post_identity")
BACKENDS = ("hip", "flydsl", "triton")
# asm shares mega_mhc and its arguments with hip.
NATIVE_BACKENDS = ("hip", "asm")
OUT_DTYPES = ("bf16", "mxfp8")
# M covers decode through prefill; the ragged prefill sizes cover the split tail.
# 1152 and 1280 (72 and 80 token tiles) take the gfx1250 three-way split.
DECODE_TOKEN_COUNTS = (
    1,
    4,
    8,
    16,
    32,
    64,
    128,
    192,
    256,
    384,
    512,
    640,
    768,
    1024,
    1152,
    1280,
    2048,
)
# 16128 also covers the measured complete BF16 PS production replacement.
PREFILL_TOKEN_COUNTS = (
    4096,
    4097,
    4160,
    4224,
    6000,
    8192,
    8200,
    8320,
    9000,
    16128,
    16384,
)
# Captured PS nopost calls: T tokens, four streams, H=5120, MXFP8 row scales.
PS_NOPOST_API_CASES = tuple(
    (tokens, "eager")
    for tokens in (768, 896, 1408, 1536, 1920, 2176, 2304, 2688, 2944, 3072)
) + ((1024, "cudagraph"), (2048, "cudagraph"), (3072, "cudagraph"))
TOKEN_COUNTS = tuple(
    sorted(
        {
            *DECODE_TOKEN_COUNTS,
            *PREFILL_TOKEN_COUNTS,
            *(tokens for tokens, _ in PS_NOPOST_API_CASES),
        }
    )
)
HIDDEN_SIZES = (5120, 7168)
# H=5120 post + pre calls of 9..128 tokens take the small_m launch on gfx950.
SMALL_M_TOKEN_COUNTS = (9, 12, 16, 18, 24, 30, 36, 42, 48, 64, 72, 96, 127, 128)
# With asm: both sides of every dispatch boundary (tiles 16/32/64, the HIP
# split-3 range and the tile-64 limit without post-mix).
ASM_TOKEN_COUNTS = (256, 257, 512, 513, 1024, 1025, 1280, 1281, 3072, 3073)
# --asm-suite: asm-only, asm/HIP mixed by mode, HIP-only (1025) and the tile-64
# tail with a partial round.
ASM_SUITE_TOKENS = (16, 512, 1025, 3073, 4160)
ASM_SUITE_CALLS = tuple(
    (mode, out_dtype, row_major)
    for out_dtype, row_major in (("bf16", False), ("mxfp8", True), ("mxfp8", False))
    for mode in MODES
)


def ref_mhc_fused_post_pre_delayed_rmsnorm(
    residual,
    fn,
    hc_scale,
    hc_base,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult,
    sinkhorn_repeat,
    pre_mix,
    sublayer_out=None,
    post_layer_mix=None,
    comb_res_mix=None,
    norm_weight=None,
    norm_eps=1e-6,
):
    """FP32 post-mix, delayed pre-mix and RMSNorm, with BF16 seam rounding."""
    t, n, _ = residual.shape
    if sublayer_out is not None:
        mixed = torch.einsum(
            "tij,tih->tjh", comb_res_mix.float().view(t, n, n), residual.float()
        )
        r = (
            mixed
            + post_layer_mix.float().view(t, n, 1) * sublayer_out.float().unsqueeze(1)
        ).to(residual.dtype)
    else:
        r = residual
    x = r.flatten(1).float()
    mixes = (x @ fn.t()) * torch.rsqrt(x.square().mean(-1, keepdim=True) + rms_eps)
    pre = torch.sigmoid(mixes[:, :n] * hc_scale[0] + hc_base[:n]) + hc_pre_eps
    post = (
        torch.sigmoid(mixes[:, n : 2 * n] * hc_scale[1] + hc_base[n : 2 * n])
        * hc_post_mult
    )
    comb = mixes[:, 2 * n :].view(-1, n, n) * hc_scale[2] + hc_base[2 * n :].view(
        1, n, n
    )
    comb = torch.softmax(comb, dim=-1) + hc_sinkhorn_eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)
    for _ in range(sinkhorn_repeat - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + hc_sinkhorn_eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)
    li = (pre_mix.float().view(t, n, 1) * r.float()).sum(dim=1).to(residual.dtype)
    lf = li.float()
    li = (
        lf
        * torch.rsqrt(lf.square().mean(-1, keepdim=True) + norm_eps)
        * norm_weight.float()
    ).to(residual.dtype)
    return r, post.unsqueeze(-1), comb, li, pre


def make_inputs(t, h, device="cuda", seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    residual = (torch.randn(t, 4, h, device=device, generator=g) * 1.5).to(
        torch.bfloat16
    )
    y = torch.randn(t, h, device=device, generator=g).to(torch.bfloat16)
    fn = torch.randn(24, 4 * h, device=device, generator=g) * 0.01
    scale = torch.tensor([0.7, 1.3, 0.9], device=device)
    base = torch.randn(24, device=device, generator=g) * 0.5
    post = torch.rand(t, 4, 1, device=device, generator=g) * 2
    comb = torch.softmax(torch.randn(t, 4, 4, device=device, generator=g), -1)
    pre = torch.sigmoid(torch.randn(t, 4, device=device, generator=g)) + 1e-6
    weight = (1 + 0.2 * torch.randn(h, device=device, generator=g)).to(torch.bfloat16)
    return residual, y, fn, scale, base, post, comb, pre, weight


def reference_for(args, kw):
    reference_kw = dict(kw)
    if kw["pre_mix"] is None:
        identity = torch.zeros(
            (args[0].shape[0], 4), device=args[0].device, dtype=torch.float32
        )
        identity[:, 0] = 1
        reference_kw["pre_mix"] = identity
    return ref_mhc_fused_post_pre_delayed_rmsnorm(*args, **reference_kw)


def case(t, h, mode, seed=0):
    r, y, fn, scale, base, post, comb, pre, w = make_inputs(t, h, seed=seed)
    args = (r, fn, scale, base, *ARGS)
    kw = {"pre_mix": pre, "norm_weight": w}
    if "no_post" not in mode:
        kw.update(sublayer_out=y, post_layer_mix=post, comb_res_mix=comb)
    if "identity" in mode:
        kw["pre_mix"] = None
    return args, kw, reference_for(args, kw)


def shuffle_residual(x, ks=32):
    """(T, 4, H) -> resS[k // ks][stream][token][k % ks], same shape."""
    t, n, h = x.shape
    return x.view(t, n, h // ks, ks).permute(2, 1, 0, 3).contiguous().view(t, n, h)


def unshuffle_residual(x, ks=32):
    """Inverse of shuffle_residual."""
    t, n, h = x.shape
    return x.view(h // ks, n, t, ks).permute(2, 1, 0, 3).contiguous().view(t, n, h)


def ref_mxfp8(norm):
    """Group32 E4M3 with ceil-power-of-two scaling on the rounded BF16 norm."""
    t, h = norm.shape
    amax = norm.float().view(t, h // 32, 32).abs().amax(-1).clamp_min(1e-10)
    exponent = torch.ceil(torch.log2(amax / 448)).clamp(-126, 127)
    scale = torch.exp2(exponent).repeat_interleave(32, dim=-1)
    q = (norm.float() / scale).to(torch.float8_e4m3fn)
    return q, (exponent + 127).to(torch.uint8)


def check(out, reference, scale_row_major=False):
    torch.testing.assert_close(out[0], reference[0], rtol=1.6e-2, atol=1e-5)
    norm = out[3]
    if isinstance(norm, tuple):
        norm, q, scale = norm
        assert norm.dtype == torch.bfloat16
        assert q.dtype == torch.float8_e4m3fn and q.shape == norm.shape
        # gfx1250 writes the m32k4 GEMM A-scale layout with rows padded to 32,
        # unless asked for the row-major layout gfx950 always writes.
        m32k4 = get_gfx_runtime() == "gfx1250" and not scale_row_major
        rows = (norm.shape[0] + 31) // 32 * 32 if m32k4 else norm.shape[0]
        assert scale.dtype == torch.uint8 and scale.shape == (rows, norm.shape[1] // 32)
        assert all(t.is_contiguous() and t.device == norm.device for t in (q, scale))
        # HIP and FlyDSL can round the MHC norm differently within its existing
        # tolerance. Quantization itself must be exact on each backend's norm.
        ref_q, ref_scale = ref_mxfp8(norm)
        if m32k4:
            ref_scale = shuffle_mxfp8fp4_scale(ref_scale)
        torch.testing.assert_close(
            q.view(torch.uint8), ref_q.view(torch.uint8), rtol=0, atol=0
        )
        torch.testing.assert_close(scale, ref_scale, rtol=0, atol=0)
    torch.testing.assert_close(norm, reference[3], rtol=1e-2, atol=2e-2)
    for i in (1, 2, 4):
        torch.testing.assert_close(out[i], reference[i], rtol=1e-3, atol=5e-4)


@contextlib.contextmanager
def asm_env(enabled):
    """Set AITER_MEGA_MHC_ASM for one call, then restore it."""
    previous = os.environ.get("AITER_MEGA_MHC_ASM")
    os.environ["AITER_MEGA_MHC_ASM"] = "1" if enabled else "0"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("AITER_MEGA_MHC_ASM")
        else:
            os.environ["AITER_MEGA_MHC_ASM"] = previous


def _asm_tile_for(m, hidden_size, mode, out_dtype, scalar_args, scale_row_major):
    """Token tile of the asm kernel the asm backend runs, None if it has none."""
    with asm_env(True):
        return _asm_tile(
            get_gfx_runtime(),
            m,
            hidden_size,
            out_dtype,
            "no_post" not in mode,
            "identity" in mode,
            scale_row_major=scale_row_major,
            sinkhorn_repeat=scalar_args[4],
        )


@cache
def backend_function(name):
    if name == "wave32":
        return mega_mhc
    if name in NATIVE_BACKENDS:
        return mega_mhc
    if name == "flydsl":
        from aiter.ops.flydsl.mega_mhc_kernels import flydsl_mega_mhc

        return flydsl_mega_mhc
    if name == "triton":
        from aiter.ops.triton.fusions.mhc_fused_post_pre_delayed_rmsnorm import (
            mhc_fused_post_pre_delayed_rmsnorm,
        )

        return mhc_fused_post_pre_delayed_rmsnorm
    raise ValueError(f"unknown backend: {name}")


def check_small_m_bitwise(t, out_dtype, seed=0):
    """small_m against the standard small-variant launch on the same inputs and
    workspace: residual_out, post, comb, the layer input (and MXFP8 codes and
    scales) and next_pre must be equal bit for bit. Returns the mismatching outputs."""
    args, kw, _ = case(t, 5120, "post", seed)
    calls = []
    real = mega_mhc_module._native_launcher

    def capture(hidden):
        launch = real(hidden)

        def run(*launch_args):
            calls.append(launch_args)
            return launch(*launch_args)

        return run

    mega_mhc_module._native_launcher = capture
    try:
        mega_mhc(*args, **kw, out_dtype=out_dtype)
    finally:
        mega_mhc_module._native_launcher = real
    (launch_args,) = calls
    variant = _STREAM_VARIANTS[launch_args[27]]
    if variant != "small_m":
        return [f"took {variant}"]
    standard = list(launch_args)
    # outputs: residual_out, post, comb, norm, q, scale, next_pre
    for i in (0, 1, 2, 3, 4, 5, 6):
        standard[i] = torch.empty_like(launch_args[i])
    standard[27] = _STREAM_VARIANTS.index(mega_mhc_module._select_stream_variant(t)[0])
    real(5120)(*standard)
    torch.cuda.synchronize()
    names = ("residual_out", "post", "comb", "norm", "q", "scale", "next_pre")
    compared = (0, 1, 2, 3, 6) + ((4, 5) if out_dtype == "mxfp8" else ())
    return [
        names[i]
        for i in compared
        if not torch.equal(
            launch_args[i].view(torch.uint8), standard[i].view(torch.uint8)
        )
    ]


def benchmark_bytes(m, hidden_size, mode, out_dtype="bf16"):
    """Dominant tensor traffic, matching the FlyDSL Mega-MHC benchmark.

    Count BF16 residual input and norm output, plus sublayer input and residual
    output with post-mix. Read the FP32 projection weight once (equivalently its
    BF16 hi/lo pack). Exclude scratch, repeated loads and small gate/norm tensors;
    this is a common effective-bandwidth model, not measured HBM traffic.
    MXFP8 adds one output byte per element and one exponent byte per group32.
    """
    if not m:
        return 0
    per_token = hidden_size * (10 if "no_post" in mode else 20)
    if out_dtype == "mxfp8":
        per_token += hidden_size + hidden_size // 32
    fn_bytes = 24 * 4 * hidden_size * 4
    return m * per_token + fn_bytes


class _BenchmarkBackend:
    """Call one backend with its native weights and shared scratch."""

    def __init__(
        self,
        name,
        scalar_args,
        out_dtype="bf16",
        workspace=None,
        res_preshuffle=False,
        scale_row_major=False,
    ):
        self.name = name
        self.res_preshuffle = res_preshuffle
        self.scale_row_major = scale_row_major
        self.backend = backend_function(name)
        self.scalar_args = scalar_args
        self.out_dtype = out_dtype
        if name == "triton" and out_dtype != "bf16":
            raise ValueError("Triton Mega-MHC has no fused mxfp8 output")
        self.workspace = workspace

    def __call__(
        self, r, fn, scale, base, pre, sublayer, post, comb, weight, residual_out
    ):
        kw = {
            "pre_mix": pre,
            "sublayer_out": sublayer,
            "post_layer_mix": post,
            "comb_res_mix": comb,
            "norm_weight": weight,
            "residual_out": residual_out,
        }
        if self.name == "wave32":
            kw["w_preshuffle_bf16"] = True
            kw["scale_row_major"] = True
        if self.name in NATIVE_BACKENDS:
            kw["workspace"] = self.workspace
            kw["w_preshuffle_bf16"] = True
            if self.res_preshuffle:
                kw["res_preshuffle"] = True
            if self.scale_row_major:
                kw["scale_row_major"] = True
        if self.name != "triton":
            kw["out_dtype"] = self.out_dtype
        if self.name not in NATIVE_BACKENDS:
            return self.backend(r, fn, scale, base, *self.scalar_args, **kw)
        with asm_env(self.name == "asm"):
            return self.backend(r, fn, scale, base, *self.scalar_args, **kw)


def _run_rotating_perftest(caller, tensors, num_iters):
    """Prepare and rotate inputs locally, keeping FlyDSL's first pack untimed."""
    # Match run_perftest's automatic rotation budget using the actual tensors.
    iter_memory, input_bytes, _, _ = device_memory_profiling(caller, *tensors)
    device = tensors[0].device
    properties = torch.cuda.get_device_properties(device)
    free_memory = torch.cuda.mem_get_info(device)[0]
    cache_bytes = min(
        getattr(properties, "L2_cache_size", 4096 * 1024) * 64 * 128,
        (free_memory - iter_memory + input_bytes) * 0.9,
    )
    num_copies = min(num_iters, max(1, math.ceil(max(cache_bytes, 0) / input_bytes)))
    rotated = [copy.deepcopy(tensors) for _ in range(num_copies - 1)] + [tensors]
    if caller.name == "flydsl":
        # The original fn is warm; each new tensor needs its own first call.
        for copied in rotated[:-1]:
            caller(*copied)
    # Preserve the usual two warmup calls on the original inputs.
    for _ in range(2):
        caller(*tensors)
    inputs = itertools.cycle(rotated)
    return run_perftest(
        lambda: caller(*next(inputs)),
        num_iters=num_iters,
        num_warmup=0,
        num_rotate_args=1,  # Input rotation is already handled by this helper.
    )


@benchmark()
def benchmark_mega_mhc(
    m,
    hidden_size,
    mode,
    backends=BACKENDS,
    seed=0,
    num_iters=101,
    out_dtype="bf16",
    check_only=False,
    res_preshuffle=False,
    scale_row_major=False,
):
    """Check one M/H/mode/dtype combination and return its backend results.

    res_preshuffle passes HIP a shuffled residual (gfx1250); the residual it
    returns is unshuffled outside the timed calls before the checks.
    scale_row_major asks HIP for row-major MXFP8 scales (affects gfx1250).
    """
    args, kw, reference = case(m, hidden_size, mode, seed)
    result = {"status": "PASS"}
    num_bytes = benchmark_bytes(m, hidden_size, mode, out_dtype)
    # Include all inputs and the residual output buffer in rotation sizing.
    tensors = (
        *args[:4],
        kw["pre_mix"],
        kw.get("sublayer_out"),
        kw.get("post_layer_mix"),
        kw.get("comb_res_mix"),
        kw["norm_weight"],
        torch.empty_like(args[0]) if "sublayer_out" in kw else None,
    )
    for name in backends:
        if name == "triton" and m:
            from aiter.ops.triton.utils.mhc_config_utils import (
                get_mhc_fused_post_pre_delayed_rmsnorm_config,
            )

            config = get_mhc_fused_post_pre_delayed_rmsnorm_config(m)
            if hidden_size % (config["NUM_KSPLIT"] * config["TILE_K"]):
                # The Triton k-loop has no column mask. Its default launch
                # config is tuned for H=5120 and cannot cover every width.
                result[name] = "SKIP"
                result[f"{name}_us"] = result[f"{name}_TB/s"] = float("nan")
                continue
        path = None
        if name == "asm":
            tile = None
            if not res_preshuffle:
                tile = _asm_tile_for(
                    m, hidden_size, mode, out_dtype, args[4:], scale_row_major
                )
            path = f"asm{tile}" if tile else "hip"
            result["asm_path"] = path
        backend_tensors = tensors
        workspace = None
        shuffled = name in NATIVE_BACKENDS and res_preshuffle
        if name in NATIVE_BACKENDS:
            # Rotate already-packed weights; deepcopy preserves their layout.
            fn_packed = mega_mhc_shuffle_fn(args[1])
            residual = shuffle_residual(tensors[0]) if shuffled else tensors[0]
            backend_tensors = (residual, fn_packed, *tensors[2:])
            with asm_env(name == "asm"):
                workspace = prepare_mega_mhc(args[0].device, m, hidden_size)
            if name == "hip":
                assert workspace.asm_partials is None
            elif path != "hip":
                assert workspace.asm_partials is not None
        if name == "wave32":
            backend_tensors = (tensors[0], mega_mhc_shuffle_fn(args[1]), *tensors[2:])
        row_major = name == "wave32" or (name in NATIVE_BACKENDS and scale_row_major)
        caller = _BenchmarkBackend(
            name, args[4:], out_dtype, workspace, shuffled, row_major
        )

        def check_backend(out, shuffled=shuffled, row_major=row_major):
            if shuffled:
                out = (unshuffle_residual(out[0]), *out[1:])
            check(out, reference, row_major)

        out = caller(*backend_tensors)
        check_backend(out)
        result[name] = "PASS"
        if not check_only:
            us = float("nan")  # Empty tensors have no kernel to time.
            if m:
                out, us = _run_rotating_perftest(caller, backend_tensors, num_iters)
                if not math.isfinite(us) or us <= 0:
                    raise RuntimeError(f"{name} returned an invalid GPU timing: {us}")
                check_backend(out)
            result[f"{name}_us"] = us
            result[f"{name}_TB/s"] = num_bytes / us / 1e6
        if caller.workspace is not None:
            assert _counter_state_ok(caller.workspace)
    result["status"] = (
        "PASS" if any(result[name] == "PASS" for name in backends) else "SKIP"
    )
    return result


def _asm_suite_call(workspace, inputs, out_dtype, scale_row_major):
    args, kw, fn_packed = inputs
    return mega_mhc(
        args[0],
        fn_packed,
        *args[2:],
        **kw,
        workspace=workspace,
        w_preshuffle_bf16=True,
        out_dtype=out_dtype,
        scale_row_major=scale_row_major,
    )


def _asm_suite_inputs(t, hidden_size, mode, seed):
    args, kw, reference = case(t, hidden_size, mode, seed)
    return (args, kw, mega_mhc_shuffle_fn(args[1])), reference


@pytest.mark.parametrize(
    "tokens,width",
    [(1, 4096), (15, 5120), (16, 7168), (17, 5120), (64, 8192), (65, 5120)],
)
@pytest.mark.parametrize("out_dtype", OUT_DTYPES)
def test_wave32_post_replay(monkeypatch, tokens, width, out_dtype):
    """Verify fused dispatch, tail stores and changed inputs on graph replay."""
    if not torch.cuda.is_available() or get_gfx_runtime() != "gfx1250":
        pytest.skip("Wave32 Mega-MHC requires gfx1250")
    from aiter.ops.flydsl.kernels import mhc_wave32

    monkeypatch.setenv("AITER_FLYDSL_MHC_WAVE32", "1")
    monkeypatch.setenv("AITER_FLYDSL_MHC_POST", "1")
    build = mhc_wave32.build_mhc
    dispatches = []

    def record_build(device, hidden, repeats, quantize, fuse_post, *options):
        dispatches.append(fuse_post)
        return build(device, hidden, repeats, quantize, fuse_post, *options)

    monkeypatch.setattr(mhc_wave32, "build_mhc", record_build)
    inputs, reference = _asm_suite_inputs(tokens, width, "post", 10)
    args, kwargs, packed = inputs
    guarded = args[0].new_full((tokens + 2, 4, width), -17)
    kwargs["residual_out"] = guarded[1:-1]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        eager = _asm_suite_call(None, inputs, out_dtype, True)
        check(eager, reference, True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = _asm_suite_call(None, inputs, out_dtype, True)
    torch.cuda.current_stream().wait_stream(stream)
    assert dispatches == [tokens <= 64] * 2
    assert outputs[0].data_ptr() == guarded[1:-1].data_ptr()
    for seed in (11, 12):
        updated, values, reference = case(tokens, width, "post", seed)
        for target, source in zip(args[:4], updated[:4]):
            target.copy_(source)
        packed.copy_(mega_mhc_shuffle_fn(updated[1]))
        for name, value in values.items():
            kwargs[name].copy_(value)
        guarded[1:-1].fill_(float("nan"))
        graph.replay()
        check(outputs, reference, True)
        assert (guarded[[0, -1]] == -17).all().item()


def asm_suite(hidden_size, seed):
    """Check serial workspace reuse and graph replay with AITER_MEGA_MHC_ASM on.

    Per T, one workspace runs ASM_SUITE_CALLS twice, so asm and HIP calls of
    every mode and output layout alternate on shared partials. A second
    workspace on a side stream captures the same calls in one graph, which
    replays twice with new inputs copied into the captured tensors.
    """
    device = torch.device("cuda")
    rows = []
    with asm_env(True):
        for t in ASM_SUITE_TOKENS:
            paths = [
                _asm_tile_for(t, hidden_size, mode, out_dtype, ARGS, row_major)
                for mode, out_dtype, row_major in ASM_SUITE_CALLS
            ]
            paths = [f"asm{tile}" if tile else "hip" for tile in paths]
            workspace = prepare_mega_mhc(device, t, hidden_size)
            for round_ in range(2):
                for (mode, out_dtype, row_major), path in zip(ASM_SUITE_CALLS, paths):
                    inputs, reference = _asm_suite_inputs(
                        t, hidden_size, mode, seed + round_
                    )
                    out = _asm_suite_call(workspace, inputs, out_dtype, row_major)
                    check(out, reference, row_major)
            assert _counter_state_ok(workspace)
            rows.append({"m": t, "check": "serial", "calls": 2 * len(paths)})

            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                graph_workspace = prepare_mega_mhc(device, t, hidden_size)
                static = [
                    _asm_suite_inputs(t, hidden_size, mode, seed)[0]
                    for mode, _, _ in ASM_SUITE_CALLS
                ]
                # Warm up on the capture stream before capture.
                for (_, out_dtype, row_major), inputs in zip(ASM_SUITE_CALLS, static):
                    _asm_suite_call(graph_workspace, inputs, out_dtype, row_major)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    outs = [
                        _asm_suite_call(graph_workspace, inputs, out_dtype, row_major)
                        for (_, out_dtype, row_major), inputs in zip(
                            ASM_SUITE_CALLS, static
                        )
                    ]
            torch.cuda.current_stream().wait_stream(stream)
            for replay_seed in (seed + 7, seed + 8):
                references = []
                for (mode, _, _), (args, kw, fn_packed) in zip(ASM_SUITE_CALLS, static):
                    new_args, new_kw, reference = case(
                        t, hidden_size, mode, replay_seed
                    )
                    for old, new in zip(args[:4], new_args[:4]):
                        old.copy_(new)
                    fn_packed.copy_(mega_mhc_shuffle_fn(new_args[1]))
                    for key, value in kw.items():
                        if value is not None:
                            value.copy_(new_kw[key])
                    references.append(reference)
                graph.replay()
                torch.cuda.synchronize()
                for (_, _, row_major), out, reference in zip(
                    ASM_SUITE_CALLS, outs, references
                ):
                    check(out, reference, row_major)
            assert _counter_state_ok(graph_workspace)
            rows.append({"m": t, "check": "graph", "calls": 2 * len(paths)})
            for row in rows[-2:]:
                row["asm_calls"] = sum(path != "hip" for path in paths)
                row["hip_calls"] = sum(path == "hip" for path in paths)
                row["paths"] = ",".join(sorted(set(paths)))
            del graph, outs, static
    return rows


@benchmark()
def test_ps_nopost_api_default(tokens, execution_mode, seed=0, check_only=False):
    """Default API dispatch, every output, and changed-input graph replay.

    The untimed witness forwards the original launcher unchanged. It makes a
    native fallback fail this regression test even when its numerics agree.
    The witness is removed before the three steady-state measurements.
    """
    from aiter.ops.flydsl import mhc_pre_ps_nopost_api as api

    inputs, reference = _asm_suite_inputs(tokens, 5120, "no_post", seed)
    args, kwargs, packed = inputs
    workspace = prepare_mega_mhc(args[0].device, tokens, 5120)

    def invoke():
        return _asm_suite_call(workspace, inputs, "mxfp8", True)

    original = api._run_compiled
    dispatches = []

    def record(launcher, *arguments, **keywords):
        assert len(arguments) == 30  # Complete main raw29 contract plus stream.
        dispatches.append(len(arguments))
        return original(launcher, *arguments, **keywords)

    api._run_compiled = record
    graph = None
    try:
        if execution_mode == "cudagraph":
            stream = torch.cuda.Stream(device=args[0].device)
            stream.wait_stream(torch.cuda.current_stream(args[0].device))
            with torch.cuda.stream(stream):
                workspace = prepare_mega_mhc(args[0].device, tokens, 5120)
                outputs = invoke()
                check(outputs, reference, True)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    outputs = invoke()
            torch.cuda.current_stream(args[0].device).wait_stream(stream)
            graph.replay()
        else:
            outputs = invoke()
        check(outputs, reference, True)
        assert dispatches, "Default PS nopost call did not use the FlyDSL API"
        assert outputs[0].data_ptr() == args[0].data_ptr()
    finally:
        api._run_compiled = original

    # Distinct row data and norms expose stale pointers, scales and unwritten
    # outputs; keep the same captured buffers and workspace between replays.
    for replay_seed in (seed + 1, seed + 2):
        updated, values, reference = case(tokens, 5120, "no_post", replay_seed)
        for target, source in zip(args[:4], updated[:4]):
            target.copy_(source)
        packed.copy_(mega_mhc_shuffle_fn(updated[1]))
        for name, target in kwargs.items():
            if isinstance(target, torch.Tensor):
                target.copy_(values[name])
        if graph is None:
            outputs = invoke()
        else:
            graph.replay()
        check(outputs, reference, True)
        assert _counter_state_ok(workspace)

    def run():
        if graph is None:
            return invoke()
        graph.replay()
        return outputs

    # Projection contributes 2*T*24*(4*H) FLOPs; bytes count the actual inputs
    # and observable outputs, excluding repeated split reads and workspace.
    flops = 2 * tokens * 24 * (4 * 5120)
    nbytes = benchmark_bytes(tokens, 5120, "no_post", "mxfp8")
    candidates = {"api": run}
    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates.items():
        us = float("nan")
        if not check_only:
            samples = [
                run_perftest(fn, num_iters=31, use_cuda_event=True)[1] for _ in range(3)
            ]
            us = median(samples)
            assert math.isfinite(us) and us > 0
        outputs = fn()
        check(outputs, reference, True)
        err = checkAllclose(
            reference[4].float(),
            outputs[4].float(),
            rtol=1e-3,
            atol=5e-4,
            msg=f"{name}: PS nopost next_pre",
        )
        assert err == 0, f"{name}: {err:.2%} mismatching next_pre elements"
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


def main():
    parser = argparse.ArgumentParser(
        description="Mega-MHC reference checks and HIP / FlyDSL / Triton timings",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-m",
        "-t",
        "--tokens",
        type=int,
        nargs="+",
        help="M: number of tokens (decode to prefill); default: "
        f"{TOKEN_COUNTS}, plus {ASM_TOKEN_COUNTS} with --backends asm",
    )
    parser.add_argument(
        "-n",
        "--hidden",
        "--hidden-size",
        "--hidden_size",
        type=int,
        nargs="+",
        default=HIDDEN_SIZES,
        help="H: hidden size per stream; four streams per token",
    )
    parser.add_argument(
        "--mode",
        "--modes",
        choices=MODES,
        nargs="+",
        default=("post", "no_post"),
        help="post: include post-mix; no_post: start from residual; "
        "identity variants select stream 0 instead of learned pre-mix",
    )
    parser.add_argument(
        "--out-dtype",
        choices=OUT_DTYPES,
        nargs="+",
        default=("bf16",),
        help="BF16 norm, or BF16 norm plus fused MXFP8 codes and scales",
    )
    parser.add_argument(
        "--backends",
        choices=BACKENDS + ("asm", "wave32"),
        nargs="+",
        help="default: HIP/FlyDSL/Triton on gfx950; HIP/Triton on gfx942/gfx1250; "
        "Triton is omitted for MXFP8; asm: gfx1250 asm kernels",
    )
    parser.add_argument(
        "--res-preshuffle",
        action="store_true",
        help="HIP reads and returns the ks=32 shuffled residual (gfx1250)",
    )
    parser.add_argument(
        "--scale-row-major",
        action="store_true",
        help="HIP/asm write row-major [T, H/32] MXFP8 scales (gfx1250; gfx950 always)",
    )
    parser.add_argument("--seed", type=int, default=0, help="shared input seed")
    parser.add_argument(
        "--iters",
        type=int,
        default=101,
        help="timed calls with automatic buffer rotation",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="check the selected shapes and backends, without timing",
    )
    parser.add_argument(
        "--asm-suite",
        action="store_true",
        help="gfx1250, asm on: workspace reuse across modes and output layouts, "
        f"then graph replay, at M={ASM_SUITE_TOKENS}",
    )
    args = parser.parse_args()
    if args.tokens is None:
        asm = "asm" in (args.backends or ())
        args.tokens = sorted({*TOKEN_COUNTS, *(ASM_TOKEN_COUNTS if asm else ())})
    if any(m < 0 for m in args.tokens):
        parser.error("tokens must be nonnegative")
    if any(not 0 < h <= 65536 or h % 32 for h in args.hidden):
        parser.error("hidden size must be a multiple of 32 in [32, 65536]")
    if not args.check_only and args.iters < 2:
        parser.error("iters must be at least 2 (the first sample is warmup)")
    if not torch.cuda.is_available():
        parser.error("Mega-MHC requires a GPU")
    arch = get_gfx_runtime()
    if arch not in ("gfx950", "gfx942", "gfx1250"):
        parser.error("Mega-MHC requires gfx950, gfx942 or gfx1250")
    if "mxfp8" in args.out_dtype and arch not in ("gfx950", "gfx1250"):
        parser.error("Mega-MHC mxfp8 requires gfx950 or gfx1250")
    if args.res_preshuffle and arch != "gfx1250":
        parser.error("Mega-MHC res_preshuffle requires gfx1250")
    if args.asm_suite:
        if arch != "gfx1250":
            parser.error("--asm-suite requires gfx1250")
        print(f"Mega-MHC asm suite | {arch} | {torch.cuda.get_device_name()}")
        rows = [row for h in args.hidden for row in asm_suite(h, args.seed)]
        print(pd.DataFrame(rows).to_string(index=False))
        print(f"\nPassed: {sum(row['calls'] for row in rows)} checked calls.")
        return
    backends = tuple(
        dict.fromkeys(
            args.backends or (BACKENDS if arch == "gfx950" else ("hip", "triton"))
        )
    )
    selected = {
        dtype: tuple(name for name in backends if dtype == "bf16" or name != "triton")
        for dtype in args.out_dtype
    }
    if any(not names for names in selected.values()):
        parser.error("Triton has no fused MXFP8 output; select HIP or FlyDSL")
    backends = tuple(
        name for name in backends if any(name in names for names in selected.values())
    )
    if "wave32" in backends:
        if (
            arch != "gfx1250"
            or args.res_preshuffle
            or any("identity" in mode for mode in args.mode)
            or min(args.tokens) < 1
            or any(width % 256 or not 256 <= width <= 8192 for width in args.hidden)
        ):
            parser.error(
                "wave32 needs plain gfx1250 inputs, learned pre-mix and supported widths"
            )
        os.environ["AITER_FLYDSL_MHC_WAVE32"] = "1"
    if "flydsl" in backends and arch != "gfx950":
        parser.error("FlyDSL Mega-MHC requires gfx950")
    if "asm" in backends and arch != "gfx1250":
        parser.error("Mega-MHC asm kernels require gfx1250")
    for name in backends:
        try:
            backend_function(name)
        except ImportError as error:
            parser.error(f"{name} is unavailable: {error}; select installed --backends")
    print(f"Mega-MHC | {arch} | {torch.cuda.get_device_name()}", flush=True)
    if "triton" in backends:
        print(
            "Triton: skip MXFP8 and H not divisible by its default split_k * tile_k; "
            "skipped results show SKIP or '-'.",
            flush=True,
        )
    if not args.check_only:
        print(
            f"GPU time: {args.iters} calls with automatic buffer rotation. "
            "TB/s is effective tensor bandwidth; excludes scratch and repeated loads.",
            flush=True,
        )
    small_m_failures = []
    if arch == "gfx950" and 5120 in args.hidden and "post" in args.mode:
        for dtype, m in itertools.product(selected, SMALL_M_TOKEN_COUNTS):
            bad = check_small_m_bitwise(m, dtype, args.seed)
            if bad:
                small_m_failures.append((m, dtype, bad))
        print(
            f"small_m vs standard launch, bit for bit: "
            f"{len(SMALL_M_TOKEN_COUNTS) * len(selected) - len(small_m_failures)}/"
            f"{len(SMALL_M_TOKEN_COUNTS) * len(selected)} PASS",
            flush=True,
        )
        for failure in small_m_failures:
            print(f"  FAIL small_m m={failure[0]} {failure[1]}: {failure[2]}")
    rows = []
    for dtype, h, mode, m in itertools.product(
        selected,
        dict.fromkeys(args.hidden),
        dict.fromkeys(args.mode),
        dict.fromkeys(args.tokens),
    ):
        rows.append(
            benchmark_mega_mhc(
                m,
                h,
                mode,
                selected[dtype],
                args.seed,
                args.iters,
                dtype,
                args.check_only,
                args.res_preshuffle,
                args.scale_row_major,
            )
        )
    columns = ["m", "hidden_size", "mode", "out_dtype"]
    if args.check_only:
        columns += list(backends)
    else:
        columns += [f"{name}_{unit}" for name in backends for unit in ("us", "TB/s")]
        columns += ["status"]
    if "asm" in backends:
        columns += ["asm_path"]
    title = "correctness" if args.check_only else "performance (us, TB/s)"
    print(f"\nMega-MHC {title}:", flush=True)
    print(
        pd.DataFrame(rows)[columns].to_string(
            index=False, float_format="{:.3f}".format, na_rep="-"
        )
    )
    passed = sum(row["status"] == "PASS" for row in rows)
    count = sum(row.get(name) == "PASS" for row in rows for name in backends)
    skipped = len(rows) * len(backends) - count
    print(
        f"\nPassed: {passed}/{len(rows)} cases, {count} backend checks; "
        f"{skipped} backend comparisons skipped.",
        flush=True,
    )
    if small_m_failures:
        raise SystemExit("small_m differs from the standard launch")
    # Other architectures keep their existing tests. This specialization is
    # gfx1250-only and optional when the FlyDSL runtime is not installed.
    if arch == "gfx1250" and "wave32" not in backends:
        try:
            import flydsl  # noqa: F401
        except ImportError:
            aiter.logger.warning("PS nopost API tests require FlyDSL; skipping")
        else:
            api_rows = [
                test_ps_nopost_api_default(
                    tokens, execution_mode, args.seed, args.check_only
                )
                for tokens, execution_mode in PS_NOPOST_API_CASES
                if tokens in args.tokens and 5120 in args.hidden
            ]
            if api_rows:
                aiter.logger.info(
                    "PS nopost default API summary (three medians):\n%s",
                    pd.DataFrame(api_rows).to_markdown(index=False),
                )


if __name__ == "__main__":
    main()
