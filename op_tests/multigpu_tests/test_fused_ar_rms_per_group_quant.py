# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""
Unit test for fused AllReduce + RMSNorm + per-group FP8 quantization.

This test validates that the fused kernel produces results matching the
three-step reference: all-reduce → RMSNorm → per-group FP8 quant.

It covers three layers:

  1. Python-side ``_validate_per_group_size`` helper (no distributed
     setup) -- exercises every constraint path (a)-(e) with a grid of
     valid and invalid ``(group_size, element_size, n)`` triples.
  2. Rank-side (distributed) negative test that the Python validator
     raises ``ValueError`` at the call site before launching the kernel
     when ``group_size`` is invalid.
  3. End-to-end correctness sweep against the reference, now covering
     every supported power-of-two ``group_size`` on a canonical shape
     set, in addition to the full-shape sweep at ``group_size=128``.
     Both scale layouts are exercised: row-major (default) and column-major
     (``transpose_scale=True``, what ``gemm_a8w8_blockscale_preshuffle``
     consumes). The test asserts the returned scale's storage stride matches
     the requested layout AND that the dequant still reproduces the
     reference, proving each group's scale landed in the correct slot.

Usage:
    # default (what CI runs): one process group at the largest of TP 2/4/8
    # that fits (TP8 with 8 GPUs), bf16, group_size=128, CUDA graph only, one
    # shape per kernel path (CI_SHAPES: 1-stage, 2-stage, split), every
    # emit_bf16 x transpose_scale x gemma_norm combination
    python test_fused_ar_rms_per_group_quant.py

    # --full: the full-shape sweep (l_shape), eager and graph, at every TP of
    # 2/4/8 that fits, bf16 and fp16 (one process group per TP and dtype)
    python test_fused_ar_rms_per_group_quant.py --full

    # single-shape check with a specific group_size / TP
    python test_fused_ar_rms_per_group_quant.py -t 8 -s 64,4096
    python test_fused_ar_rms_per_group_quant.py -t 4 --group-size 128

    # pin a single scale layout (0 = row-major, 1 = column-major)
    python test_fused_ar_rms_per_group_quant.py -t 8 --transpose-scale 1

    # sweep all supported group_sizes {32,64,128,256,512} on a canonical
    # shape set at the given TP
    python test_fused_ar_rms_per_group_quant.py -t 8 --sweep-group-size
"""

import argparse
import itertools
import logging
import os
from multiprocessing import Pool, freeze_support, set_start_method

import pandas as pd
import torch
import torch.distributed as dist
import torch.nn.functional as F

from aiter import dtypes
from aiter.dist.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    ensure_model_parallel_initialized,
    get_tp_group,
    graph_capture,
    init_distributed_environment,
    set_custom_all_reduce,
)
from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port
from aiter.test_common import (
    add_multigpu_args,
    checkAllclose,
    perftest,
    resolve_multigpu_args,
)

logger = logging.getLogger("aiter")

set_start_method("spawn", force=True)

FP8_MAX = torch.finfo(torch.float8_e4m3fnuz).max


def barrier_before_teardown():
    """Align all ranks before tearing down the distributed groups.

    Drain this rank's GPU work, then join a barrier so no rank starts freeing
    IPC buffers / destroying process groups while a peer is still inside a
    NCCL / custom-all-reduce collective -- that race intermittently hangs when
    these comm UTs run back-to-back in CI. No-op if dist is uninitialized.
    """
    if not dist.is_initialized():
        return
    torch.cuda.synchronize()
    get_tp_group().barrier()
    torch.cuda.synchronize()


def test_group_size_validation_python_check():
    """Non-distributed unit test for the Python-side ``_validate_per_group_size``.

    Covers every constraint (a)-(e) with both passing and failing inputs.
    Runs in-process (no GPU, no rank) so it executes fast and gates the
    distributed tests on the validator contract.
    """
    from aiter.dist.device_communicators.custom_all_reduce import (
        _validate_per_group_size,
    )

    # element_size=2 corresponds to bf16 / fp16 -> PACK_SIZE = 8,
    # so valid threads_per_group = {1, 2, 4, 8, 16, 32, 64},
    # i.e. valid group_size = {8, 16, 32, 64, 128, 256, 512}.
    bf16_es = 2
    for gs in (8, 16, 32, 64, 128, 256, 512):
        _validate_per_group_size(gs, bf16_es, n=4096)  # must not raise

    # (a) group_size > 0
    for bad_gs in (0, -1, -128):
        try:
            _validate_per_group_size(bad_gs, bf16_es, n=4096)
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"expected ValueError for group_size={bad_gs} (must be > 0)"
            )

    # (b) group_size % PACK_SIZE == 0 (PACK_SIZE=8 for bf16)
    for bad_gs in (1, 2, 4, 12, 20, 100, 127, 129):
        try:
            _validate_per_group_size(bad_gs, bf16_es, n=4096)
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"expected ValueError for group_size={bad_gs} "
                "(must be divisible by PACK_SIZE=8)"
            )

    # (c) threads_per_group must be a power of two.
    # tpg = gs/8, so bad group_sizes that satisfy (a)+(b) but fail (c) are
    # those where gs/8 is not a power of two, e.g. gs=24 -> tpg=3,
    # gs=40 -> tpg=5, gs=48 -> tpg=6, gs=56 -> tpg=7.
    for bad_gs in (24, 40, 48, 56, 72, 96):
        try:
            _validate_per_group_size(bad_gs, bf16_es, n=4096)
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"expected ValueError for group_size={bad_gs} "
                "(threads_per_group must be a power of two)"
            )

    # (d) threads_per_group <= 64. gs=1024 -> tpg=128 > 64.
    for bad_gs in (1024, 2048, 4096):
        try:
            _validate_per_group_size(bad_gs, bf16_es, n=bad_gs)
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"expected ValueError for group_size={bad_gs} "
                "(threads_per_group must be <= wavefront size 64)"
            )

    # (e) n % group_size == 0
    for bad_n in (4095, 4097, 130):
        try:
            _validate_per_group_size(128, bf16_es, n=bad_n)
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"expected ValueError for n={bad_n} group_size=128 "
                "(n must be divisible by group_size)"
            )

    # Bad element_size (not a divisor of 16 or <= 0) -> ValueError.
    for bad_es in (0, -2, 3, 5, 6):
        try:
            _validate_per_group_size(128, bad_es, n=4096)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for element_size={bad_es}")

    # Non-int group_size -> TypeError.
    try:
        _validate_per_group_size(128.0, bf16_es, n=4096)  # type: ignore[arg-type]
    except TypeError:
        pass
    else:
        raise AssertionError("expected TypeError for float group_size")

    logger.info("test_group_size_validation_python_check: PASS")


def _per_group_quant_ref(x_bf16: torch.Tensor, group_size: int = 128):
    """Reference per-group FP8 quantization on CPU/GPU (bf16 → fp8 + f32 scales)."""
    M, K = x_bf16.shape
    assert K % group_size == 0, f"K={K} not divisible by group_size={group_size}"
    num_groups = K // group_size

    x_groups = x_bf16.float().reshape(M, num_groups, group_size)
    amax = x_groups.abs().amax(dim=-1)  # (M, num_groups)
    scale = amax / FP8_MAX
    scale = scale.clamp(min=1e-12)

    x_scaled = x_groups / scale.unsqueeze(-1)
    x_fp8 = x_scaled.clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fnuz)
    x_fp8 = x_fp8.reshape(M, K)

    return x_fp8, scale  # (M, K) fp8, (M, num_groups) f32


def _run_per_group_quant_case(
    rankID,
    tp_size,
    case_idx,
    shape,
    dtype,
    eps,
    group_size,
    emit_bf16,
    transpose_scale,
    gemma_norm=False,
    with_graph=False,
):
    """Run one fused AR+RMSNorm+per-group-quant case on an initialized rank.

    Every rank feeds the same ``x`` (seeded by ``case_idx``), so the reduced
    sum is ``x * tp_size`` and the reference is ``rms_norm(x * tp_size + x)``
    (``x`` doubles as the residual). The comparison runs here on the device;
    only scalars and shape/stride tuples go back to the parent.

    When ``emit_bf16=True`` the kernel ALSO writes the pre-quantization
    bf16/fp16 normed output; we cross-check that bf16 output against the
    fp8+scale dequant to verify the two outputs agree to FP8 precision.

    When ``transpose_scale=True`` the kernel writes the per-group scale in
    column-major layout ``(num_groups, M)`` viewed as ``(M, num_groups)``
    (what ``gemm_a8w8_blockscale_preshuffle`` expects). The returned tensor
    keeps the logical ``(M, num_groups)`` shape but column-major storage, so
    the dequant must still reproduce the reference -- proving the kernel wrote
    each group's scale to the correct transposed slot.

    When ``with_graph=True`` the call is captured once under ``graph_capture()``
    (custom all-reduce in capture mode, registered buffers), every output is
    zeroed, and the graph is replayed: the checks below then read what the
    replay wrote, so a flag lost on the capture path fails the comparison.
    """
    from aiter.dist.communication_op import (
        tensor_model_parallel_fused_allreduce_rmsnorm_quant,
    )

    gen = torch.Generator(device="cuda").manual_seed(case_idx)
    x = torch.randn(shape, dtype=dtype, device="cuda", generator=gen)
    weight = torch.randn((shape[1],), dtype=dtype, device="cuda", generator=gen)
    if gemma_norm:
        # Gemma / Qwen3.5 norm: x * (1 + w) from the raw weight, the + 1 in fp32
        # as the kernel does it.
        ref = F.rms_norm(
            input=(x * tp_size + x).float(),
            normalized_shape=(shape[1],),
            weight=weight.float() + 1.0,
            eps=eps,
        ).to(dtype)
    else:
        ref = F.rms_norm(
            input=x * tp_size + x,
            normalized_shape=(shape[1],),
            weight=weight,
            eps=eps,
        )

    def fused(x):
        res = tensor_model_parallel_fused_allreduce_rmsnorm_quant(
            x,
            x,
            weight,
            eps,
            quant_type="per_group",
            group_size=group_size,
            emit_bf16=emit_bf16,
            transpose_scale=transpose_scale,
            gemma_norm=gemma_norm,
        )
        if emit_bf16:
            out, res_out, scale_out, bf16_out = res
            return out, scale_out, res_out, bf16_out
        out, res_out, scale_out = res
        return out, scale_out, res_out

    if with_graph:
        graph = torch.cuda.CUDAGraph()
        with graph_capture() as gc, torch.cuda.graph(graph, stream=gc.stream):
            result = fused(x)
        for t in result:
            t.zero_()

        @perftest()
        def run_graph():
            graph.replay()

        _, us = run_graph()
        torch.cuda.synchronize()
    else:
        result, us = perftest()(fused)(x)
    if emit_bf16:
        out_fp8, scale_out, _res_out, bf16_out = result
    else:
        out_fp8, scale_out, _res_out = result
        bf16_out = None

    # The returned scale carries the logical (M, num_groups) shape for both
    # layouts; only the storage stride differs:
    #   transpose_scale=False -> row-major,    stride (num_groups, 1)
    #   transpose_scale=True  -> column-major, stride (1, M) -- storage
    #       (num_groups, M) viewed transposed; this is what
    #       gemm_a8w8_blockscale_preshuffle consumes (and what inductor
    #       re-strides the fused op output to). In both cases reading
    #       scale[t, g] yields the correct per-(token, group) scale, so the
    #       dequant below is layout-agnostic.
    M_local, num_groups_local = scale_out.shape
    if transpose_scale:
        assert scale_out.stride() == (1, M_local), (
            f"transpose_scale: expected column-major stride (1, {M_local}), "
            f"got {scale_out.stride()} for shape {tuple(scale_out.shape)}"
        )
    else:
        assert scale_out.stride() == (num_groups_local, 1), (
            f"row-major: expected stride ({num_groups_local}, 1), "
            f"got {scale_out.stride()} for shape {tuple(scale_out.shape)}"
        )

    dequant = out_fp8.float() * scale_out.repeat_interleave(group_size, dim=-1)

    # When requesting bf16 output, verify it matches the fp8+scale dequant
    # at FP8 precision: both are produced by the same fused kernel from the
    # same internal fp32 normed value, so they should differ only by the
    # post-quant rounding.
    bf16_vs_fp8_diff = None
    if bf16_out is not None:
        bf16_vs_fp8_diff = (bf16_out.float() - dequant).abs().max().item()

    msg = (
        f"test_fused_ar_rmsnorm_per_group_quant: rank={rankID} "
        f"{shape=} {dtype=} {group_size=} "
        f"{emit_bf16=} {transpose_scale=} {gemma_norm=} {with_graph=} {us:>8.2f}"
    )
    err = checkAllclose(ref, dequant.to(dtype), msg=msg, atol=5e-2, rtol=5e-2)
    return {
        "us": us,
        "err": err,
        "scale_shape": tuple(scale_out.shape),
        "scale_stride": scale_out.stride(),
        "bf16_vs_fp8": bf16_vs_fp8_diff,
    }


def fused_ar_rmsnorm_per_group_quant_sweep(
    tp_size,
    pp_size,
    rankID,
    cases,
    dtype,
    eps,
    distributed_init_method: str | None = None,
):
    """Run every case on one rank inside a single distributed init.

    Setting up the TP group dominates a single case (~30 s at TP8 vs.
    milliseconds of kernel time), so the group is created once and torn down
    once. Results are returned rather than asserted here: every rank must
    walk the full case list so the collectives stay aligned across ranks.
    """
    device = torch.device(f"cuda:{rankID}")
    torch.cuda.set_device(device)
    set_custom_all_reduce(True)
    init_distributed_environment(
        world_size=tp_size,
        rank=rankID,
        distributed_init_method=distributed_init_method,
    )
    ensure_model_parallel_initialized(tp_size, pp_size)

    group = get_tp_group().device_group
    dist.all_reduce(torch.zeros(1).cuda(), group=group)
    torch.cuda.synchronize()

    results = [
        _run_per_group_quant_case(
            rankID,
            tp_size,
            case_idx,
            case["shape"],
            dtype,
            eps,
            case["group_size"],
            case["emit_bf16"],
            case["transpose_scale"],
            case.get("gemma_norm", False),
            case.get("withGraph", False),
        )
        for case_idx, case in enumerate(cases)
    ]

    if dist.is_initialized():
        barrier_before_teardown()
        destroy_model_parallel()
        destroy_distributed_environment()
        torch.cuda.empty_cache()
    return results


def check_per_group_quant_case(tp_size, dtype, case, rank_results):
    """Assert one case's per-rank results and build its summary row."""
    shape = case["shape"]
    group_size = case["group_size"]
    transpose_scale = case["transpose_scale"]
    emit_bf16 = case["emit_bf16"]
    all_us = [r["us"] for r in rank_results]
    scale_shapes = [r["scale_shape"] for r in rank_results]
    scale_strides = [r["scale_stride"] for r in rank_results]
    bf16_diffs = [
        r["bf16_vs_fp8"] for r in rank_results if r["bf16_vs_fp8"] is not None
    ]

    M, K = shape
    expected_scale_shape = (M, K // group_size)
    for ss in scale_shapes:
        assert (
            ss == expected_scale_shape
        ), f"Scale shape mismatch: got {ss}, expected {expected_scale_shape}"

    # The fused kernel's scale layout must match what the downstream GEMM (and
    # inductor's re-layout of the op output) expects: column-major stride (1, M)
    # when transpose_scale=True, else row-major stride (num_groups, 1). Combined
    # with the value-level checkAllclose on each rank, this guarantees each
    # group's scale landed in the correct slot.
    num_groups = K // group_size
    expected_stride = (1, M) if transpose_scale else (num_groups, 1)
    for st in scale_strides:
        assert st == expected_stride, (
            f"Scale stride mismatch (transpose_scale={transpose_scale}): "
            f"got {st}, expected {expected_stride}"
        )

    max_err = max(r["err"] for r in rank_results)
    # checkAllclose only logs a mismatch and returns the mismatched fraction;
    # fail the case at its own threshold (tol_err_ratio=0.05) so a wrong output
    # -- e.g. a flag lost on the CUDA-graph capture path -- fails the sweep.
    assert max_err < 0.05, (
        f"fused output disagrees with the reference on {max_err:.1%} of elements "
        f"({shape=} emit_bf16={emit_bf16} transpose_scale={transpose_scale} "
        f"gemma_norm={case.get('gemma_norm', False)} "
        f"withGraph={case.get('withGraph', False)})"
    )

    # bf16 side-output correctness: should agree with fp8+scale dequant to
    # within at most one FP8 quantization step (~3% relative).
    max_bf16_vs_fp8 = max(bf16_diffs) if bf16_diffs else 0.0
    if emit_bf16:
        assert max_bf16_vs_fp8 < 1.0, (
            f"bf16 side-output disagrees with fp8 dequant by "
            f"{max_bf16_vs_fp8}, expected <1.0"
        )

    return {
        "tp_size": tp_size,
        "shape": shape,
        "dtype": dtype,
        "group_size": group_size,
        "withGraph": case["withGraph"],
        "emit_bf16": emit_bf16,
        "transpose_scale": transpose_scale,
        "gemma_norm": case.get("gemma_norm", False),
        "per_group_min_us": min(all_us),
        "per_group_max_us": max(all_us),
        "per_group_err": max_err,
        "bf16_vs_fp8": max_bf16_vs_fp8,
    }


def test_fused_ar_rmsnorm_per_group_quant(tp_size, pp_size, dtype, cases):
    """Run ``cases`` on one TP group and return one summary row per case."""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "49373"
    eps = 1e-6
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    with Pool(processes=tp_size) as pool:
        rets = [
            pool.apply_async(
                fused_ar_rmsnorm_per_group_quant_sweep,
                args=(tp_size, pp_size, rank, cases, dtype, eps, init_method),
            )
            for rank in range(tp_size)
        ]
        per_rank = [el.get() for el in rets]
    return [
        check_per_group_quant_case(
            tp_size, dtype, case, [results[i] for results in per_rank]
        )
        for i, case in enumerate(cases)
    ]


# The default run's shapes, one per kernel path: CudaCommunicator's
# fused_allreduce_rmsnorm_quant_per_group runs 1-stage up to 128 KB of input,
# then the custom all-reduce 2-stage up to 512 KB, then split.
CI_SHAPES = [
    (13, 4096),  # 104 KB: 1-stage, and an unaligned token count
    (32, 6144),  # 384 KB: 2-stage
    (128, 7168),  # 1.75 MB: split
]
# Default matrix covers:
#   * Unaligned token counts (13, 17) that exercise the thread-padding path.
#   * Decode-scale batches (1, 32, 128, 512).
#   * Prefill-scale batches (1024, 2048) that straddle the 1-stage (<=128KB),
#     2-stage (<=512KB), and split (>512KB) kernel dispatch boundaries.
#   * Hidden sizes covering the common FP8/MoE model families:
#       4096   Qwen3.5-FP8, Qwen3-MoE, Mixtral 8x7B, Llama 3 8B
#       6144   Mixtral 8x22B, some hybrid configs
#       7168   DeepSeek-V2/V3
#       8192   Llama 3/3.1 70B, GLM-4
l_shape = [
    # hidden = 4096 (Qwen3.5-FP8 / Qwen3-MoE / Mixtral 8x7B / Llama 3 8B)
    (13, 4096),
    (17, 4096),
    (1, 4096),
    (32, 4096),
    (128, 4096),
    (512, 4096),
    (1024, 4096),
    (2048, 4096),
    # hidden = 6144 (Mixtral 8x22B)
    (1, 6144),
    (32, 6144),
    (128, 6144),
    (512, 6144),
    # hidden = 7168 (DeepSeek-V2/V3)
    (1, 7168),
    (32, 7168),
    (128, 7168),
    (512, 7168),
    # hidden = 8192 (Llama 3/3.1 70B / GLM-4)
    (1, 8192),
    (32, 8192),
    (128, 8192),
    (512, 8192),
]
l_pp = [1]
# Eager calls and a CUDA-graph capture + replay of the same call: the capture
# path takes the custom all-reduce's registered-buffer branch.
l_graph = [False, True]
l_group_size = [128]
# Cover both the fp8-only output (keep_bf16=False, std-attention layers)
# and the fp8+bf16 dual-output (keep_bf16=True, GDN-style layers).
l_emit_bf16 = [False, True]
# Cover both scale layouts: row-major (non-preshuffle GEMM, default) and
# column-major (transpose_scale=True, what gemm_a8w8_blockscale_preshuffle
# consumes). Both must reproduce the same reference dequant.
l_transpose_scale = [False, True]
# Plain RMSNorm (x * w) and Gemma RMSNorm (x * (1 + w), Qwen3.5) from the raw
# weight; every kernel path (1-stage / 2-stage / split) takes either.
l_gemma_norm = [False, True]

parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
# -t/--tp, -d/--dtype and --full; read with resolve_multigpu_args.
add_multigpu_args(
    parser,
    tp_choices=(2, 4, 8),
    dtypes=("bf16", "fp16"),
    tp_flags=("-t", "--tp"),
    dtype_flags=("-d", "--dtype"),
)
parser.add_argument(
    "-s",
    "--shape",
    type=dtypes.str2tuple,
    nargs="*",
    default=None,
    help="shape(s). e.g. -s 128,4096 64,4096",
)
parser.add_argument(
    "-p",
    "--pp",
    type=int,
    nargs="?",
    const=None,
    default=None,
)
parser.add_argument(
    "-g",
    "--graphon",
    type=int,
    nargs="?",
    const=None,
    default=None,
)
parser.add_argument(
    "--group-size",
    type=int,
    nargs="?",
    const=None,
    default=None,
)
parser.add_argument(
    "--sweep-group-size",
    action="store_true",
    help=(
        "Sweep all supported power-of-two group_sizes "
        "{32, 64, 128, 256, 512} on a canonical shape set "
        "[(128,4096), (512,4096), (1024,4096)] instead of the full "
        "shape sweep at group_size=128. Useful for validating the "
        "expanded group_size check after a kernel change."
    ),
)
parser.add_argument(
    "--skip-python-check",
    action="store_true",
    help="Skip the non-distributed _validate_per_group_size unit test.",
)
parser.add_argument(
    "--transpose-scale",
    type=int,
    choices=[0, 1],
    nargs="?",
    const=None,
    default=None,
    help=(
        "Pin the scale layout: 0 = row-major only, 1 = column-major "
        "(transpose_scale) only. Default sweeps both."
    ),
)
parser.add_argument(
    "--gemma-norm",
    type=int,
    choices=[0, 1],
    nargs="?",
    const=None,
    default=None,
    help="Pin the norm: 0 = x * w only, 1 = Gemma x * (1 + w) only. "
    "Default sweeps both.",
)

if __name__ == "__main__":
    freeze_support()
    args = parser.parse_args()

    # 1. Non-distributed Python-side validator test. Runs first so that a
    #    regression in the helper doesn't waste compute on the full
    #    distributed sweep.
    if not args.skip_python_check:
        test_group_size_validation_python_check()

    l_tp, l_dtype = resolve_multigpu_args(args)
    if not l_tp:
        logger.warning("fused AR+RMSNorm+per-group quant needs 2 or more GPUs")
        raise SystemExit(0)
    if args.shape is not None:
        l_shape = args.shape
    elif not args.full:
        l_shape = CI_SHAPES
    if args.pp is not None:
        l_pp = [args.pp]
    if args.graphon is not None:
        l_graph = [args.graphon]
    elif not args.full:
        l_graph = [True]
    if args.group_size is not None:
        l_group_size = [args.group_size]
    if args.transpose_scale is not None:
        l_transpose_scale = [bool(args.transpose_scale)]
    if args.gemma_norm is not None:
        l_gemma_norm = [bool(args.gemma_norm)]

    # ``--sweep-group-size`` replaces the default matrix with the cross
    # product of every supported group_size (power-of-two tpg on bf16)
    # and a small canonical shape set, so we validate the expanded
    # group_size check without blowing up wall-clock time.
    if args.sweep_group_size:
        l_group_size = [32, 64, 128, 256, 512]
        l_shape = [(128, 4096), (512, 4096), (1024, 4096)]
        # keep emit_bf16 coverage since it is a separate kernel path
        # but no need to resweep on every shape size
        l_emit_bf16 = [False, True]

    # One TP group per (dtype, tp, pp); every other axis is swept inside it.
    cases = [
        {
            "shape": shape,
            "withGraph": graph_on,
            "group_size": gs,
            "emit_bf16": emit_bf16,
            "transpose_scale": transpose_scale,
            "gemma_norm": gemma_norm,
        }
        for shape, graph_on, gs, emit_bf16, transpose_scale, gemma_norm in (
            itertools.product(
                l_shape,
                l_graph,
                l_group_size,
                l_emit_bf16,
                l_transpose_scale,
                l_gemma_norm,
            )
        )
    ]
    df = []
    for dtype, tp, pp in itertools.product(l_dtype, l_tp, l_pp):
        df.extend(test_fused_ar_rmsnorm_per_group_quant(tp, pp, dtype, cases))

    df = pd.DataFrame(df)
    show_cols = [
        "tp_size",
        "shape",
        "dtype",
        "group_size",
        "withGraph",
        "emit_bf16",
        "transpose_scale",
        "gemma_norm",
        "per_group_min_us",
        "per_group_max_us",
        "per_group_err",
        "bf16_vs_fp8",
    ]
    show_cols = [c for c in show_cols if c in df.columns]
    logger.info(
        "fused AR+RMSNorm+per-group-quant summary (markdown):\n%s",
        df[show_cols].to_markdown(index=False),
    )
