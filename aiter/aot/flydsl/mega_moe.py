#!/usr/bin/env python3

# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""AOT pre-compilation for the MegaMoE A8W4 and A4W4 deployment profiles.

Each job builds the runtime's own ``MegaMoEV2`` for a deployment profile and
calls its ``preload_aot_bundles()``. The kernels take the rank at launch, so
rank 0's instance builds the kernels of every rank. The runtime derives the
bundle plan, sizes its buffers and loads every production Stage1/prepare,
Stage2 and combine variant itself; inside
:func:`aiter.aot.flydsl.dry_run.dry_run` those kernels are compiled into the
cache instead of launched. mori shmem, through which the runtime allocates
symmetric buffers and exchanges peer pointers, hands out FakeTensors and fake
addresses, so no GPU or process group is needed. This module only owns the
deployment profiles.

aiter fixes some arch-dependent values at import (e.g. ``dtypes.fp8``), so like
the MoE replay this one runs in a process of its own, started with
``GPU_ARCHS`` naming gfx950 and ``AITER_AOT_REPLAY=1``. It is skipped when
``GPU_ARCHS`` names targets without gfx950.

The instance builds every route its plan has (the staged path, and the small-
and large-input kernels where the layout and MTPR support them), and
``preload_aot_bundles()`` loads the kernels of all of them; an EP8 Kimi-K3
instance takes no staged route (FUSED_ONLY_LAYOUTS), so its profiles (MTPR
8192, 16384 and 32768, each with its large-input route at the instance MTPR)
ship the small- and large-input kernels only.

Usage:
    # Every profile the service ships (DeepSeek-V4-Pro, Kimi-K3, DeepSeek-V4.1-Flash EP4, EP2 and EP8 with their
    # DSpark draft layers and their prefill with EPLB redundant experts (EP4 R=64, EP2 R=32), Kimi-K2.6,
    # MiniMax-M3.1 EP4 / EP8, Muse Spark and DeepSeek-R1 / V3)
    python -m aiter.aot.flydsl.mega_moe

    # One custom profile
    python -m aiter.aot.flydsl.mega_moe --experts-per-rank 48 --mtpr 8192

    # Check that a cache holds every kernel of the same jobs (compiles nothing)
    python -m aiter.aot.flydsl.mega_moe --experts-per-rank 48 --mtpr 8192 --check
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from types import ModuleType
from unittest import mock

import torch

from aiter.aot.flydsl.common import (
    aot_target_archs,
    check_replay_process,
    replay_env,
    run_jobs_parallel,
)
from aiter_worker_limits import adopt_legacy_max_jobs

ARCH = "gfx950"
# The combine launch geometry is tuned per GPU model, read from the device name.
DEVICE_NAME = "AMD Instinct MI355X"
NUM_CU = 256
DEFAULT_MTPRS = (8192, 16384, 32768)
DEFAULT_QUANTS = ("a8w4", "a4w4")
# DeepSeek-V4-Pro deployment profiles: r0, r32, and r64 redundant experts.
# Keep all three in the default AOT job set so the service never falls back to
# an online compile merely because EPLB changes the physical expert count.
DEFAULT_EXPERTS_PER_RANKS = (48, 52, 56)
# Kimi-K3 deployment profile (EP8 / epr112, topk16, d3584 / i3072).  Added to
# the default AOT job set so K3 serving never falls back to an online compile.
K3_EXPERTS_PER_RANKS = (112,)
K3_TOPK = 16
K3_MODEL_DIM = 3584
K3_INTER_DIM = 3072
# K3 uses SiTUv2 (hidden_act="situ"); tanh self-saturates so no hard clamp.
# beta=4.0 / linear_beta=25.0 are the K3 checkpoint constants the MegaMoE SiTU
# kernel bakes in (SGLang kimi_k3.py asserts exactly these).
K3_ACT = "situv2"
K3_SITU_BETA = 4.0
K3_SITU_LINEAR_BETA = 25.0
# DeepSeek-V4.1-Flash EP4 deployment profile (epr96, d5120 / i2304). Its MTPRs
# are those of ATOM's instances: decode (128: staged + small-input 256) and
# prefill (8192, 16384 and 32768: staged + small-input + large-input, for a8w4
# and a4w4).
V41_FLASH_WORLD_SIZE = 4
V41_FLASH_EXPERTS_PER_RANKS = (96,)
V41_FLASH_MODEL_DIM = 5120
V41_FLASH_INTER_DIM = 2304
V41_FLASH_MTPRS = (128, 8192, 16384, 32768)
# (world_size, experts_per_rank) of the V4.1-Flash redundant-expert layouts ATOM's prefill recipe runs: EP4 R=64
# and EP2 R=32. Prefill only, so the prefill MTPRs; other R compile on first use.
V41_FLASH_REDUNDANT_PROFILES = ((4, 112), (2, 208))
V41_FLASH_REDUNDANT_MTPRS = (8192, 16384, 32768)
# DeepSeek-V4.1-Flash EP2 deployment profile (epr192, the EP4 shape and MTPRs).
V41_FLASH_EP2_WORLD_SIZE = 2
V41_FLASH_EP2_EXPERTS_PER_RANKS = (192,)
# DeepSeek-V4.1-Flash EP8 deployment profile (epr48, the EP4 shape and MTPRs).
V41_FLASH_EP8_WORLD_SIZE = 8
V41_FLASH_EP8_EXPERTS_PER_RANKS = (48,)
# Kimi-K2.6 deployment profile (EP8 / epr48, topk8, d7168 / i2048, SiLU without a
# SwiGLU clamp), a8w4 only.
K26_EXPERTS_PER_RANKS = (48,)
K26_TOPK = 8
K26_MODEL_DIM = 7168
K26_INTER_DIM = 2048
K26_QUANTS = ("a8w4",)
# DeepSeek-R1 (a4w4) / DeepSeek-V3 (a8w4) deployment profile (EP8 / epr32, topk8, d7168 / i2048, SiLU without a
# SwiGLU clamp).
R1_EXPERTS_PER_RANKS = (32,)
R1_TOPK = 8
R1_MODEL_DIM = 7168
R1_INTER_DIM = 2048
# Muse Spark profiles (EP8 and EP4, a4w4): post-GEMM2 RMSNorm, separated W1, every large-input capacity.
MUSE_SPARK_PROFILES = ((8, 32), (4, 64))
MUSE_SPARK_TOPK = 8
MUSE_SPARK_MODEL_DIM = 4096
MUSE_SPARK_INTER_DIM = 4096
MUSE_SPARK_QUANTS = ("a4w4",)
MUSE_SPARK_MTPRS = (1024, 2048, 4096, 8192, 16384, 32768)
# DeepSeek-V4.1-Flash DSpark draft MoE (128 routed experts, topk 3, the target's
# d5120 / i2304) on the same EP widths: epr 16 (EP8), 32 (EP4), 64 (EP2). ATOM
# builds the draft layers' instance at its max_num_tokens (the decode-capacity
# instance is the target layers' only), so only the prefill MTPRs; the plan adds
# the small-input runtimes the layout has (EP8).
V41_FLASH_DRAFT_TOPK = 3
V41_FLASH_DRAFT_EXPERTS = 128
V41_FLASH_DRAFT_MTPRS = (8192, 16384, 32768)
# MiniMax-M3.1 EP4 and EP8 deployment profiles ((world_size, experts_per_rank):
# 128 experts, top-4, d6144 / i3072, SwiGLU-OAI clamped at 7). ATOM builds its
# capacity as max_num_batched_tokens a rank: 512 (decode) and 16384 (the staged
# route plus the small-input route; M3.1 has no large-input route). The A8W4
# small-input runtime also preloads its in-kernel shared expert variants (1x32
# scales). ATOM asks for a BF16 combine wire: at 16384 that is another staged
# Stage2 than the default FP8 one.
M31_PROFILES = ((4, 32), (8, 16))
M31_TOPK = 4
M31_MODEL_DIM = 6144
M31_INTER_DIM = 3072
M31_ACT = "swigluoai"
M31_SWIGLU_LIMIT = 7.0
M31_MTPRS = (512, 16384)
M31_COMBINE_WIRE = "bf16"
WORLD_SIZE = 8
TOPK = 6
MODEL_DIM = 7168
INTER_DIM = 3072
SWIGLU_LIMIT = 10.0


def default_jobs(
    mtprs=DEFAULT_MTPRS,
    experts_per_ranks=DEFAULT_EXPERTS_PER_RANKS,
    *,
    quants=DEFAULT_QUANTS,
    world_size=WORLD_SIZE,
    topk=TOPK,
    model_dim=MODEL_DIM,
    inter_dim=INTER_DIM,
    swiglu_limit=SWIGLU_LIMIT,
    act="silu",
    situ_beta=1.0,
    situ_linear_beta=1.0,
    combine_wire="auto",
    post_gemm2_rmsnorm=False,
    post_gemm2_rms_zero_centered=False,
    w1_gate_up="interleaved",
):
    """One job per (max tokens per rank, experts per rank, quant); the kernels
    take the rank at launch, so one job serves every rank."""
    shape_suffix = ""
    if (world_size, topk, model_dim, inter_dim) != (
        WORLD_SIZE,
        TOPK,
        MODEL_DIM,
        INTER_DIM,
    ):
        shape_suffix = f"_w{world_size}_k{topk}_d{model_dim}_i{inter_dim}"
    act_suffix = "" if act == "silu" else f"_{act}"
    act_suffix += "" if combine_wire == "auto" else f"_{combine_wire}wire"
    norm_suffix = ""
    if post_gemm2_rmsnorm:
        norm_suffix = "_norm_zc" if post_gemm2_rms_zero_centered else "_norm"
    w1_suffix = "" if w1_gate_up == "interleaved" else f"_w1{w1_gate_up}"
    return [
        {
            "kernel_name": (
                f"mega_moe_{quant}_mtpr{mtpr}_epr{experts_per_rank}"
                f"{shape_suffix}{act_suffix}{norm_suffix}{w1_suffix}"
            ),
            "quant": quant,
            "mtpr": mtpr,
            "experts_per_rank": experts_per_rank,
            "world_size": world_size,
            "topk": topk,
            "model_dim": model_dim,
            "inter_dim": inter_dim,
            "swiglu_limit": swiglu_limit,
            "act": act,
            "situ_beta": situ_beta,
            "situ_linear_beta": situ_linear_beta,
            "combine_wire": combine_wire,
            "post_gemm2_rmsnorm": post_gemm2_rmsnorm,
            "post_gemm2_rms_zero_centered": post_gemm2_rms_zero_centered,
            "w1_gate_up": w1_gate_up,
        }
        for mtpr in mtprs
        for experts_per_rank in experts_per_ranks
        for quant in quants
    ]


def _a8w8_job_supported(job: dict) -> bool:
    """Whether an ``a8w8`` production job has full fused-route coverage for its capacity."""
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import (
        LARGE_M_ONLY_LAYOUTS,
        fused_layout_supported,
        instance_small_m_mtprs,
        large_m_layout_mtpr,
        small_m_cu_supported,
        small_m_max_mtpr,
        small_m_mtprs_for,
    )

    world = job["world_size"]
    epr = job["experts_per_rank"]
    model_dim, inter_dim = job["model_dim"], job["inter_dim"]
    mtpr = job["mtpr"]
    layout = (world, epr, model_dim, inter_dim)
    if not fused_layout_supported(
        arch=ARCH,
        world_size=world,
        model_dim=model_dim,
        inter_dim=inter_dim,
        experts=world * epr,
        topk=job["topk"],
        quant="a8w8",
        swiglu_limit=float(job["swiglu_limit"]),
        act=job["act"],
    ):
        return False
    combine_wire = job["combine_wire"]
    large_m = combine_wire != "bf16" and large_m_layout_mtpr(
        mtpr,
        world_size=world,
        experts_per_rank=epr,
        model_dim=model_dim,
        inter_dim=inter_dim,
        quant="a8w8",
        combine_wire=combine_wire,
    )
    small = ()
    if (
        not job["post_gemm2_rmsnorm"]
        and job["w1_gate_up"] != "separated"
        and small_m_cu_supported(NUM_CU)
        and layout not in LARGE_M_ONLY_LAYOUTS
    ):
        raw_small = instance_small_m_mtprs(None, True, world, epr, model_dim, inter_dim)
        small = small_m_mtprs_for(mtpr, raw_small, max_mtpr=small_m_max_mtpr(*layout))
    return large_m or (bool(small) and small[-1] >= mtpr)


def production_jobs(
    mtprs=DEFAULT_MTPRS,
    *,
    quants=DEFAULT_QUANTS,
    world_size=WORLD_SIZE,
    swiglu_limit=SWIGLU_LIMIT,
    v41_flash_mtprs=V41_FLASH_MTPRS,
    v41_flash_redundant_mtprs=V41_FLASH_REDUNDANT_MTPRS,
    m31_mtprs=M31_MTPRS,
    muse_spark_mtprs=MUSE_SPARK_MTPRS,
):
    """Every geometry the service ships: V4-Pro (default shape), Kimi-K3,
    V4.1-Flash EP4 / EP2 / EP8 (``v41_flash_mtprs``), with the DSpark draft
    layers' topk-3 instances on each of those EP widths
    (``V41_FLASH_DRAFT_MTPRS``), V4.1-Flash prefill with redundant experts
    (``v41_flash_redundant_mtprs``), Kimi-K2.6 (a8w4 in ``quants`` only),
    MiniMax-M3.1 EP4 / EP8 (``m31_mtprs``), Muse Spark (a4w4 in ``quants`` only,
    ``muse_spark_mtprs``) and DeepSeek-R1 / V3.

    Used by the default build so every profile is AOT-covered and none
    triggers an online JIT compile at serving time.
    """
    jobs = default_jobs(
        mtprs, quants=quants, world_size=world_size, swiglu_limit=swiglu_limit
    )
    jobs += default_jobs(
        mtprs,
        K3_EXPERTS_PER_RANKS,
        quants=quants,
        world_size=world_size,
        topk=K3_TOPK,
        model_dim=K3_MODEL_DIM,
        inter_dim=K3_INTER_DIM,
        swiglu_limit=0.0,
        act=K3_ACT,
        situ_beta=K3_SITU_BETA,
        situ_linear_beta=K3_SITU_LINEAR_BETA,
    )
    for flash_world_size, flash_experts_per_ranks in (
        (V41_FLASH_WORLD_SIZE, V41_FLASH_EXPERTS_PER_RANKS),
        (V41_FLASH_EP2_WORLD_SIZE, V41_FLASH_EP2_EXPERTS_PER_RANKS),
        (V41_FLASH_EP8_WORLD_SIZE, V41_FLASH_EP8_EXPERTS_PER_RANKS),
    ):
        jobs += default_jobs(
            v41_flash_mtprs,
            flash_experts_per_ranks,
            quants=quants,
            world_size=flash_world_size,
            model_dim=V41_FLASH_MODEL_DIM,
            inter_dim=V41_FLASH_INTER_DIM,
            swiglu_limit=swiglu_limit,
        )
        jobs += default_jobs(
            V41_FLASH_DRAFT_MTPRS,
            (V41_FLASH_DRAFT_EXPERTS // flash_world_size,),
            quants=quants,
            world_size=flash_world_size,
            topk=V41_FLASH_DRAFT_TOPK,
            model_dim=V41_FLASH_MODEL_DIM,
            inter_dim=V41_FLASH_INTER_DIM,
            swiglu_limit=swiglu_limit,
        )
    for flash_world_size, experts_per_rank in V41_FLASH_REDUNDANT_PROFILES:
        jobs += default_jobs(
            v41_flash_redundant_mtprs,
            (experts_per_rank,),
            quants=quants,
            world_size=flash_world_size,
            model_dim=V41_FLASH_MODEL_DIM,
            inter_dim=V41_FLASH_INTER_DIM,
            swiglu_limit=swiglu_limit,
        )
    jobs += default_jobs(
        mtprs,
        K26_EXPERTS_PER_RANKS,
        quants=tuple(q for q in quants if q in K26_QUANTS),
        world_size=world_size,
        topk=K26_TOPK,
        model_dim=K26_MODEL_DIM,
        inter_dim=K26_INTER_DIM,
        swiglu_limit=0.0,
    )
    for m31_world_size, experts_per_rank in M31_PROFILES:
        jobs += default_jobs(
            m31_mtprs,
            (experts_per_rank,),
            quants=quants,
            world_size=m31_world_size,
            topk=M31_TOPK,
            model_dim=M31_MODEL_DIM,
            inter_dim=M31_INTER_DIM,
            swiglu_limit=M31_SWIGLU_LIMIT,
            act=M31_ACT,
            combine_wire=M31_COMBINE_WIRE,
        )
    jobs += default_jobs(
        mtprs,
        R1_EXPERTS_PER_RANKS,
        quants=quants,
        world_size=world_size,
        topk=R1_TOPK,
        model_dim=R1_MODEL_DIM,
        inter_dim=R1_INTER_DIM,
        swiglu_limit=0.0,
    )
    for muse_world_size, muse_experts_per_rank in MUSE_SPARK_PROFILES:
        jobs += default_jobs(
            muse_spark_mtprs,
            (muse_experts_per_rank,),
            quants=tuple(q for q in quants if q in MUSE_SPARK_QUANTS),
            world_size=muse_world_size,
            topk=MUSE_SPARK_TOPK,
            model_dim=MUSE_SPARK_MODEL_DIM,
            inter_dim=MUSE_SPARK_INTER_DIM,
            swiglu_limit=0.0,
            post_gemm2_rmsnorm=True,
            post_gemm2_rms_zero_centered=True,
            w1_gate_up="separated",
        )
    # a8w8 is fused-only: drop unsupported layouts/capacities for a8w8 without altering a8w4/a4w4 jobs.
    return [j for j in jobs if j["quant"] != "a8w8" or _a8w8_job_supported(j)]


def _mori_unavailable(*_args, **_kwargs):
    raise RuntimeError("mori is not installed")


@contextmanager
def _fake_shmem(device):
    """mori shmem that hands out FakeTensors and fake peer addresses."""
    if sys.modules.get("mori") is None and importlib.util.find_spec("mori") is None:
        # The replay never reaches mori itself, so a build host need not have
        # it. The stand-in then stays, since modules imported under it keep it.
        package, shmem = ModuleType("mori"), ModuleType("mori.shmem")
        package.shmem = shmem
        shmem.shmem_barrier_all = _mori_unavailable
        shmem.shmem_ptr_p2p = _mori_unavailable
        shmem.mori_shmem_create_tensor = _mori_unavailable
        sys.modules.update({"mori": package, "mori.shmem": shmem})
    import mori.shmem as ms

    from aiter.ops.flydsl.kernels import (
        flydsl_dispatch_combine_intranode_op as dispatch_combine,
    )

    def create_tensor(shape, dtype):
        return torch.empty(shape, dtype=dtype, device=device)

    with (
        mock.patch.object(ms, "shmem_barrier_all", lambda: None),
        mock.patch.object(ms, "shmem_ptr_p2p", lambda ptr, _rank, _pe: ptr),
        mock.patch.object(dispatch_combine, "mori_shmem_create_tensor", create_tensor),
    ):
        yield


def _weights(job: dict, device) -> dict:
    """Expert weights as the runtime takes them: preshuffled MXFP4 values with
    E8M0 scales; W1 in the job's gate/up order (``w1_gate_up``), its scale
    gate/up-interleaved either way."""
    from aiter import dtypes
    from aiter.ops.shuffle import (
        shuffle_scale_a16w4,
        shuffle_weight,
        shuffle_weight_a16w4,
    )

    experts = job["experts_per_rank"]
    model_dim, inter_dim = job["model_dim"], job["inter_dim"]

    def empty(*shape, dtype):
        return torch.empty(shape, dtype=dtype, device=device)

    w_fp8 = job.get("quant") == "a8w8"
    w_dtype = torch.float8_e4m3fn if w_fp8 else dtypes.fp4x2
    w_pack = 1 if w_fp8 else 2
    w1 = empty(experts, 2 * inter_dim, model_dim // w_pack, dtype=w_dtype)
    w1_scale = empty(experts * 2 * inter_dim, model_dim // 32, dtype=dtypes.fp8_e8m0)
    w2 = empty(experts, model_dim, inter_dim // w_pack, dtype=w_dtype)
    w2_scale = empty(experts * model_dim, inter_dim // 32, dtype=dtypes.fp8_e8m0)
    if job["w1_gate_up"] == "separated":
        # The staged MoE's W1: AITER's 16x16 shuffle of the [gate; up] rows.
        w1 = shuffle_weight(w1, (16, 16))
    else:
        w1 = shuffle_weight_a16w4(w1, 16, True)
    return {
        "w1": w1,
        "w1_scale": shuffle_scale_a16w4(w1_scale, experts, True),
        "w2": shuffle_weight_a16w4(w2, 16, False),
        "w2_scale": shuffle_scale_a16w4(w2_scale, experts, False),
    }


def _moe_kwargs(job: dict) -> dict:
    """MegaMoEV2's arguments for a job, but the weights."""
    return {
        "rank": 0,
        "world_size": job["world_size"],
        "model_dim": job["model_dim"],
        "inter_dim": job["inter_dim"],
        "experts": job["experts_per_rank"] * job["world_size"],
        "topk": job["topk"],
        "quant": job["quant"],
        "max_tok_per_rank": job["mtpr"],
        "swiglu_limit": job["swiglu_limit"],
        "act": job["act"],
        "situ_beta": job["situ_beta"],
        "situ_linear_beta": job["situ_linear_beta"],
        "combine_wire": job["combine_wire"],
        "post_gemm2_rmsnorm": job["post_gemm2_rmsnorm"],
        "post_gemm2_rms_zero_centered": job["post_gemm2_rms_zero_centered"],
        "w1_gate_up": job["w1_gate_up"],
        "routed": True,
    }


def compile_one_config(**job):
    """Build a profile and leave its production kernels in the cache."""
    from aiter.aot.flydsl.dry_run import dry_run

    result = {**job, "compile_time": None}
    started = time.time()
    try:
        device = torch.device("cuda", 0)
        with (
            dry_run(ARCH, NUM_CU, name=DEVICE_NAME),
            _fake_shmem(device),
        ):
            # Imported only now: without mori, its stand-in must be in place.
            from aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2 import MegaMoEV2

            moe = MegaMoEV2(**_moe_kwargs(job), **_weights(job, device))
            moe.preload_aot_bundles()
            # preload_aot_bundles() leaves out the input quant kernel, which
            # fixed-slot forward, quantize() and the per-stage benchmarks launch.
            moe.quantize(
                torch.empty((2, job["model_dim"]), dtype=torch.bfloat16, device=device)
            )
        result["compile_time"] = time.time() - started
    except Exception as error:  # noqa: BLE001
        print(f"  [FAIL] {job['kernel_name']}: {type(error).__name__}: {error}")
    return result


def run(argv: list[str] | None = None) -> int:
    """Replay in a process of its own; returns its exit status."""
    targets = aot_target_archs()
    if targets and ARCH not in targets:
        print(
            f"[aiter] FlyDSL MegaMoE replay: skipped, GPU_ARCHS omits {ARCH}",
            flush=True,
        )
        return 0
    command = [sys.executable, "-m", "aiter.aot.flydsl.mega_moe", *(argv or [])]
    return subprocess.run(command, env=replay_env(ARCH), check=False).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mtpr", type=int, nargs="+", default=list(DEFAULT_MTPRS))
    parser.add_argument(
        "--experts-per-rank",
        type=int,
        nargs="+",
        default=list(DEFAULT_EXPERTS_PER_RANKS),
        help="deployment profiles to compile (for example 48 52 56 for r0/r32/r64)",
    )
    parser.add_argument("--world-size", type=int, default=WORLD_SIZE)
    parser.add_argument("--topk", type=int, default=TOPK)
    parser.add_argument("--model-dim", type=int, default=MODEL_DIM)
    parser.add_argument("--inter-dim", type=int, default=INTER_DIM)
    parser.add_argument("--swiglu-limit", type=float, default=SWIGLU_LIMIT)
    # swigluoai: SwiGLU-OAI (alpha 1.702, fixed in the kernel), clamped at --swiglu-limit.
    parser.add_argument(
        "--act", default="silu", choices=("silu", "situv2", "swigluoai")
    )
    parser.add_argument("--situ-beta", type=float, default=1.0)
    parser.add_argument("--situ-linear-beta", type=float, default=1.0)
    # fp8: MegaMoEV2(combine_wire="fp8"), the opt-in that builds the EP8 DSpark draft's large-input kernel (A4W4,
    # max tokens a rank above 1024).
    parser.add_argument(
        "--combine-wire", default="auto", choices=("auto", "bf16", "fp8")
    )
    parser.add_argument(
        "--quant",
        nargs="+",
        choices=("a8w4", "a4w4", "a8w8"),
        default=list(DEFAULT_QUANTS),
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="compile nothing; fail on any kernel the replay needs but the cache lacks",
    )
    args = parser.parse_args()
    if args.check:
        # Every launch the replay reaches must load from the cache instead of compiling.
        os.environ["FLYDSL_RUNTIME_RUN_ONLY"] = "1"
    if os.environ.get("AITER_AOT_REPLAY") != "1":
        raise SystemExit(run(sys.argv[1:]))
    check_replay_process(ARCH)
    default_shape = (
        list(args.experts_per_rank) == list(DEFAULT_EXPERTS_PER_RANKS)
        and args.topk == TOPK
        and args.model_dim == MODEL_DIM
        and args.inter_dim == INTER_DIM
    )
    if default_shape:
        # An explicit --mtpr also applies to V4.1-Flash, M3.1 EP4 / EP8 and Muse Spark.
        default_mtprs = list(args.mtpr) == list(DEFAULT_MTPRS)
        jobs = production_jobs(
            tuple(args.mtpr),
            quants=tuple(args.quant),
            world_size=args.world_size,
            swiglu_limit=args.swiglu_limit,
            v41_flash_mtprs=V41_FLASH_MTPRS if default_mtprs else tuple(args.mtpr),
            v41_flash_redundant_mtprs=(
                V41_FLASH_REDUNDANT_MTPRS if default_mtprs else tuple(args.mtpr)
            ),
            m31_mtprs=M31_MTPRS if default_mtprs else tuple(args.mtpr),
            muse_spark_mtprs=MUSE_SPARK_MTPRS if default_mtprs else tuple(args.mtpr),
        )
    else:
        jobs = default_jobs(
            tuple(args.mtpr),
            tuple(args.experts_per_rank),
            quants=tuple(args.quant),
            world_size=args.world_size,
            topk=args.topk,
            model_dim=args.model_dim,
            inter_dim=args.inter_dim,
            swiglu_limit=args.swiglu_limit,
            act=args.act,
            situ_beta=args.situ_beta,
            situ_linear_beta=args.situ_linear_beta,
            combine_wire=args.combine_wire,
        )
    results = run_jobs_parallel(compile_one_config, jobs)
    failed = sum(result["compile_time"] is None for result in results)
    print(
        f"[aiter] FlyDSL MegaMoE {'cache check' if args.check else 'replay'}: "
        f"{len(results) - failed} ok, {failed} failed",
        flush=True,
    )
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    adopt_legacy_max_jobs()
    main()
