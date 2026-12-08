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
``preload_aot_bundles()`` loads the kernels of all of them.

Usage:
    # Every profile the service ships (DeepSeek-V4-Pro, Kimi-K3, DeepSeek-V4.1-Flash EP4, EP2 and EP8 with their
    # DSpark draft layers and their prefill with EPLB redundant experts (EP4 R=64, EP2 R=32), Kimi-K2.6,
    # MiniMax-M3.1 EP4)
    python -m aiter.aot.flydsl.mega_moe

    # One custom profile
    python -m aiter.aot.flydsl.mega_moe --experts-per-rank 48 --mtpr 8192

    # Check that a cache holds every kernel of the same jobs (compiles nothing)
    python -m aiter.aot.flydsl.mega_moe --experts-per-rank 48 --mtpr 8192 --check
"""

from __future__ import annotations

import argparse
import contextlib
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
    get_max_workers,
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
# DeepSeek-V4.1-Flash DSpark draft MoE (128 routed experts, topk 3, the target's
# d5120 / i2304) on the same EP widths: epr 16 (EP8), 32 (EP4), 64 (EP2). ATOM
# builds the draft layers' instance at its max_num_tokens (the decode-capacity
# instance is the target layers' only), so only the prefill MTPRs; the plan adds
# the small-input runtimes the layout has (EP8).
V41_FLASH_DRAFT_TOPK = 3
V41_FLASH_DRAFT_EXPERTS = 128
V41_FLASH_DRAFT_MTPRS = (8192, 16384, 32768)
# MiniMax-M3.1 EP4 deployment profile (epr32, top-4, d6144 / i3072, SwiGLU-OAI
# clamped at 7). ATOM builds its capacity as max_num_batched_tokens a rank:
# 512 (decode) and 16384 (the staged route plus the small-input route; M3.1 has
# no large-input route). ATOM asks for a BF16 combine wire: at 16384 that is
# another staged Stage2 than the default FP8 one.
M31_WORLD_SIZE = 4
M31_EXPERTS_PER_RANKS = (32,)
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
# A job's instance requests some tens of kernels (every Stage1/prepare variant
# at every token bucket, the Stage2, combine and small- and large-input
# kernels), which one worker would build one after another. Up to this many
# workers replay the same job instead, each building its share
# (``aot_cache.build_share``); ``AITER_MEGA_MOE_AOT_SHARES`` names another
# count. A share also pays the host code (some seconds), so more would idle.
MAX_SHARES = 64
SHARES_ENV = "AITER_MEGA_MOE_AOT_SHARES"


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
    return [
        {
            "kernel_name": (
                f"mega_moe_{quant}_mtpr{mtpr}_epr{experts_per_rank}"
                f"{shape_suffix}{act_suffix}"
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
        }
        for mtpr in mtprs
        for experts_per_rank in experts_per_ranks
        for quant in quants
    ]


def production_jobs(
    mtprs=DEFAULT_MTPRS,
    *,
    quants=DEFAULT_QUANTS,
    world_size=WORLD_SIZE,
    swiglu_limit=SWIGLU_LIMIT,
    v41_flash_mtprs=V41_FLASH_MTPRS,
    v41_flash_redundant_mtprs=V41_FLASH_REDUNDANT_MTPRS,
    m31_mtprs=M31_MTPRS,
):
    """Every geometry the service ships: V4-Pro (default shape), Kimi-K3,
    V4.1-Flash EP4 / EP2 / EP8 (``v41_flash_mtprs``), with the DSpark draft
    layers' topk-3 instances on each of those EP widths
    (``V41_FLASH_DRAFT_MTPRS``), V4.1-Flash prefill with redundant experts
    (``v41_flash_redundant_mtprs``), Kimi-K2.6 (a8w4 in ``quants`` only) and
    MiniMax-M3.1 EP4 (``m31_mtprs``).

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
    jobs += default_jobs(
        m31_mtprs,
        M31_EXPERTS_PER_RANKS,
        quants=quants,
        world_size=M31_WORLD_SIZE,
        topk=M31_TOPK,
        model_dim=M31_MODEL_DIM,
        inter_dim=M31_INTER_DIM,
        swiglu_limit=M31_SWIGLU_LIMIT,
        act=M31_ACT,
        combine_wire=M31_COMBINE_WIRE,
    )
    return jobs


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
    E8M0 scales."""
    from aiter import dtypes
    from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

    experts = job["experts_per_rank"]
    model_dim, inter_dim = job["model_dim"], job["inter_dim"]

    def empty(*shape, dtype):
        return torch.empty(shape, dtype=dtype, device=device)

    w1 = empty(experts, 2 * inter_dim, model_dim // 2, dtype=dtypes.fp4x2)
    w1_scale = empty(experts * 2 * inter_dim, model_dim // 32, dtype=dtypes.fp8_e8m0)
    w2 = empty(experts, model_dim, inter_dim // 2, dtype=dtypes.fp4x2)
    w2_scale = empty(experts * model_dim, inter_dim // 32, dtype=dtypes.fp8_e8m0)
    return {
        "w1": shuffle_weight_a16w4(w1, 16, True),
        "w1_scale": shuffle_scale_a16w4(w1_scale, experts, True),
        "w2": shuffle_weight_a16w4(w2, 16, False),
        "w2_scale": shuffle_scale_a16w4(w2_scale, experts, False),
    }


def compile_one_config(**job):
    """Build a profile and leave its production kernels in the cache: all of
    them, or with ``share`` = (index, count) that share of them."""
    from aiter.aot.flydsl.dry_run import dry_run
    from aiter.ops.flydsl.aot_cache import build_share

    result = {**job, "compile_time": None}
    started = time.time()
    share = job.get("share")
    try:
        device = torch.device("cuda", 0)
        with (
            dry_run(
                ARCH,
                job.get("cu_num", NUM_CU),
                name=job.get("device_name", DEVICE_NAME),
            ),
            _fake_shmem(device),
            build_share(*share) if share else contextlib.nullcontext(),
        ):
            # Imported only now: without mori, its stand-in must be in place.
            from aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2 import MegaMoEV2

            moe = MegaMoEV2(
                rank=0,
                world_size=job["world_size"],
                model_dim=job["model_dim"],
                inter_dim=job["inter_dim"],
                experts=job["experts_per_rank"] * job["world_size"],
                topk=job["topk"],
                quant=job["quant"],
                max_tok_per_rank=job["mtpr"],
                swiglu_limit=job["swiglu_limit"],
                act=job["act"],
                situ_beta=job["situ_beta"],
                situ_linear_beta=job["situ_linear_beta"],
                combine_wire=job["combine_wire"],
                routed=True,
                **_weights(job, device),
            )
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


def share_count(jobs: int, shares: int | None = None) -> int:
    """Workers that replay each job: ``shares`` (``--shares``, or
    ``SHARES_ENV``) if given, else as many as the worker budget has for every
    job, at most ``MAX_SHARES``: all of it for the one job of an instance's
    warm-up, and one or two for each job of a build of every profile, which
    has about as many jobs as workers."""
    if shares is None:
        try:
            shares = int(os.environ[SHARES_ENV])
        except (KeyError, ValueError):
            shares = get_max_workers(jobs * MAX_SHARES) // max(1, jobs)
    return max(1, min(int(shares), 256))


def shared_jobs(jobs: list[dict], shares: int) -> list[dict]:
    """Each job as ``shares`` jobs, each building its share of the entries."""
    if shares <= 1:
        return jobs
    return [
        {
            **job,
            "share": (index, shares),
            "kernel_name": f"{job['kernel_name']}_share{index}of{shares}",
        }
        for job in jobs
        for index in range(shares)
    ]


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
    parser.add_argument("--combine-wire", default="auto", choices=("auto", "bf16"))
    parser.add_argument(
        "--quant",
        nargs="+",
        choices=DEFAULT_QUANTS,
        default=list(DEFAULT_QUANTS),
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="compile nothing; fail on any kernel the replay needs but the cache lacks",
    )
    parser.add_argument(
        "--shares",
        type=int,
        default=None,
        help=f"workers that build each job's kernels side by side (default: as "
        f"the worker budget allows, at most {MAX_SHARES}; {SHARES_ENV})",
    )
    parser.add_argument(
        "--cu-num",
        type=int,
        default=NUM_CU,
        help="the device's CU count, which names the directory entries are filed in",
    )
    parser.add_argument(
        "--device-name",
        default=DEVICE_NAME,
        help="the device's name, by which the tuned combine table names its rows",
    )
    parser.add_argument(
        "--entries-only",
        action="store_true",
        help="leave an entry on disk as it is (a warm-up's replay)",
    )
    parser.add_argument("--arch", default=ARCH, choices=(ARCH,))
    args = parser.parse_args()
    if args.entries_only:
        from aiter.ops.flydsl.aot_cache import ENTRIES_ONLY_ENV

        os.environ[ENTRIES_ONLY_ENV] = "1"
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
        # Default build ships V4-Pro, Kimi-K3, V4.1-Flash EP4 / EP2 / EP8 and M3.1 EP4 so
        # none JITs online. An explicit --mtpr applies to the V4.1-Flash and M3.1 profiles too.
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
    # A device other than the build's is named in its jobs.
    device = {}
    if args.cu_num != NUM_CU:
        device["cu_num"] = args.cu_num
    if args.device_name != DEVICE_NAME:
        device["device_name"] = args.device_name
    if device:
        jobs = [{**job, **device} for job in jobs]
    # --check compiles nothing, so one worker a job checks it all.
    shares = 1 if args.check else share_count(len(jobs), args.shares)
    results = run_jobs_parallel(compile_one_config, shared_jobs(jobs, shares))
    failed = sum(result["compile_time"] is None for result in results)
    times = sorted(
        (r["compile_time"], r["kernel_name"])
        for r in results
        if r["compile_time"] is not None
    )
    if times:
        print(
            f"[aiter] FlyDSL MegaMoE: {len(jobs)} jobs x {shares} shares, slowest "
            f"{times[-1][1]} {times[-1][0]:.1f} s, fastest {times[0][0]:.1f} s",
            flush=True,
        )
    print(
        f"[aiter] FlyDSL MegaMoE {'cache check' if args.check else 'replay'}: "
        f"{len(results) - failed} ok, {failed} failed",
        flush=True,
    )
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    adopt_legacy_max_jobs()
    main()
