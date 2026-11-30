#!/usr/bin/env python3

# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""AOT pre-compilation for the gfx1250 MegaMoE (``MegaMoEGfx1250``).

Each job builds the runtime's own ``MegaMoEGfx1250`` for one deployment
profile and one EP rank, from the recipe and geometry ATOM's
``mori_v2_prepare_finalize`` builds, and runs the steps a server runs on it:
the compact-plan warmup of every decode capture size, then one forward per
token count, on the bf16 and the fp4 combine wire, with and without the
shared expert's output. Inside :func:`aiter.aot.flydsl.dry_run.dry_run` the
launches it reaches -- the TDM dispatch, the compact plan, the stage-1 kernel,
the combine barrier and its reduces, and the grouped GEMMs -- are compiled
into the cache instead of launched. The cco communicator, through which the
runtime allocates and registers its symmetric arena, hands out a fake window,
so no GPU, process group or NIC is needed.

The kernels bake the EP rank, so every rank is a job of its own. They take
the window handle at launch, except the grouped GEMM2 that scatters into the
peers' combine staging: that one bakes this process's handle, stays on the
JIT path, and is not built here.

The dispatch, the combine barrier, the compact plan and the stage-1 kernel
link MORI's cco device bitcode (the ``mori:cco_bitcode`` source of their
caches), so the replay needs mori: without it, it is skipped, and those
kernels stay on the JIT path.

The profiles are those of ATOM's gfx1250 recipes and of the dispatch
schedules tuned in ``mega_moe_gfx1250/config.py``: DeepSeek-V4-Pro EP4 and
DeepSeek-V4.1-Flash EP4 and EP2, with ``MEGA_DISPATCH_WIRE=fp4`` and
``ATOM_MEGA_COMBINE_WIRE=fp4`` (the compact dispatch, the fused combine on
the bf16 and the fp4 wire), interleaved gate/up, and ``max_num_batched_tokens``
16384 tokens per rank.

Like the MegaMoE replay this one runs in a process of its own, started with
``GPU_ARCHS`` naming the gfx1250-family target and ``AITER_AOT_REPLAY=1``. It
is skipped when ``GPU_ARCHS`` names no gfx1250-family target.

Usage:
    # Every profile
    python -m aiter.aot.flydsl.mega_moe_gfx1250

    # One custom profile
    python -m aiter.aot.flydsl.mega_moe_gfx1250 --world-size 4 --model-dim 7168 \\
        --inter-dim 3072 --experts 384 --topk 6 --mtpr 16384

    # Check that a cache holds every kernel of the same jobs (compiles nothing)
    python -m aiter.aot.flydsl.mega_moe_gfx1250 --check
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest import mock

import torch

from aiter.aot.flydsl.common import (
    aot_target_archs,
    check_replay_process,
    mori_missing,
    replay_env,
    resolve_target_arch,
    run_jobs_parallel,
)
from aiter_worker_limits import adopt_legacy_max_jobs

ARCH = "gfx1250"
NUM_CU = 256
# (name, world_size, model_dim, inter_dim, experts, topk): ATOM's geometry,
# whose experts and topk are the model's (no shared expert fused into them).
PROFILES = (
    ("dsv4_pro_ep4", 4, 7168, 3072, 384, 6),
    ("dsv41_flash_ep4", 4, 5120, 2304, 384, 6),
    ("dsv41_flash_ep2", 2, 5120, 2304, 384, 6),
)
# ATOM's max_num_batched_tokens: an EP rank's token capacity.
MTPR = 16384
SWIGLU_LIMIT = 10.0
DISPATCH_WIRE = "fp4"
COMBINE_WIRES = ("bf16", "fp4")
# ATOM's default cudagraph capture sizes: the decode steps, each warmed and
# run with the recv bound of a uniform batch (its size on every rank).
CAPTURE_SIZES = (1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 320, 384, 448, 512)
# Eager (prefill) token counts, with the full arena as the recv bound: one per
# dispatch schedule bucket, up to the capacity.
PREFILL_TOKENS = (1, 64, 256, 512, 1024, 2048, 4096, 8192)
# Where the fake arena lives; never dereferenced.
_FAKE_ARENA = 1 << 46
_FAKE_WINDOW = 0x1000


def default_jobs(profiles=PROFILES, *, mtpr=MTPR, swiglu_limit=SWIGLU_LIMIT):
    """One job per (profile, EP rank): the kernels bake the rank."""
    return [
        {
            "kernel_name": f"mega_moe_gfx1250_{name}_mtpr{mtpr}_r{rank}",
            "rank": rank,
            "world_size": world_size,
            "model_dim": model_dim,
            "inter_dim": inter_dim,
            "experts": experts,
            "topk": topk,
            "mtpr": mtpr,
            "swiglu_limit": swiglu_limit,
        }
        for name, world_size, model_dim, inter_dim, experts, topk in profiles
        for rank in range(world_size)
    ]


class _FakeCommunicator:
    """A cco communicator whose one allocation is a fake window."""

    def alloc_mem(self, _nbytes):
        return SimpleNamespace(ptr=_FAKE_ARENA, close=lambda: None)

    def register_window(self, ptr, _nbytes):
        return SimpleNamespace(handle=_FAKE_WINDOW, local_ptr=ptr, close=lambda: None)

    def barrier(self):
        pass


def _fake_window_view(_pointer, shape, dtype):
    """A view of the arena: a FakeTensor of its shape (the address is not read
    as the arena's)."""
    return torch.empty(shape, dtype=dtype, device="cuda")


@contextmanager
def _fake_cco():
    """Arena views as FakeTensors, and no grouped GEMM2 launch that scatters
    into the window: it bakes the window handle, so it is not cached."""
    from aiter.ops.flydsl import grouped_gemm_mxfp4
    from aiter.ops.flydsl.kernels import mxfp4_preshuffle_gfx1250_tdm as tdm
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import arena, types
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.stages import (
        base,
        dispatch_compact,
    )

    run_compiled = grouped_gemm_mxfp4._run_compiled

    def run_cached(exe, *args, **kwargs):
        if exe is not tdm.launch_gemm_a8w4_tdm_ep():
            run_compiled(exe, *args, **kwargs)

    with ExitStack() as stack:
        for module in (types, arena, base, dispatch_compact):
            stack.enter_context(
                mock.patch.object(module, "_from_gpu_ptr", _fake_window_view)
            )
        stack.enter_context(
            mock.patch.object(grouped_gemm_mxfp4, "_run_compiled", run_cached)
        )
        yield


def _weights(job: dict, device) -> dict:
    """MXFP4 expert weights with E8M0 scales, as ATOM hands them to forward."""
    from aiter import dtypes

    experts = job["experts"] // job["world_size"]
    model_dim, inter_dim = job["model_dim"], job["inter_dim"]

    def empty(*shape, dtype):
        return torch.empty(shape, dtype=dtype, device=device)

    return {
        "w1": empty(experts, 2 * inter_dim, model_dim // 2, dtype=dtypes.fp4x2),
        "w1_scale": empty(
            experts * 2 * inter_dim, model_dim // 32, dtype=dtypes.fp8_e8m0
        ),
        "w2": empty(experts, model_dim, inter_dim // 2, dtype=dtypes.fp4x2),
        "w2_scale": empty(experts * model_dim, inter_dim // 32, dtype=dtypes.fp8_e8m0),
    }


def _steps(job: dict):
    """(tokens, recv bound, combine wire, shared expert output) of each forward:
    the decode capture sizes (bf16 combine, ATOM's default off prefill), then
    the prefill sizes on the full arena (the fp4 combine). The first of each
    runs every combine variant."""
    world_size, mtpr = job["world_size"], job["mtpr"]
    arena_rows = world_size * mtpr
    steps = []
    for tokens in (t for t in CAPTURE_SIZES if t <= mtpr):
        bound = tokens * world_size
        steps.append((tokens, bound if bound < arena_rows else None))
    decode_steps = len(steps)
    for tokens in sorted({t for t in PREFILL_TOKENS if t < mtpr} | {mtpr}):
        steps.append((tokens, None))
    combines = [(wire, shared) for wire in COMBINE_WIRES for shared in (False, True)]
    out = []
    for index, (tokens, bound) in enumerate(steps):
        if index in (0, decode_steps):
            out += [(tokens, bound, wire, shared) for wire, shared in combines]
        else:
            out.append((tokens, bound, "bf16" if bound else "fp4", not bound))
    return out


def _run_steps(moe, job: dict, device) -> None:
    """Warm the compact plan of every decode capture size, then run each forward
    of :func:`_steps`."""
    world_size = job["world_size"]
    for tokens in CAPTURE_SIZES:
        bound = tokens * world_size
        if bound < world_size * job["mtpr"]:
            moe.warmup_compact_plan(bound, tokens)
    weights = _weights(job, device)
    model_dim, topk = job["model_dim"], job["topk"]
    for tokens, bound, wire, shared in _steps(job):
        hidden = torch.empty((tokens, model_dim), dtype=torch.bfloat16, device=device)
        moe(
            hidden,
            torch.empty((tokens, topk), dtype=torch.float32, device=device),
            torch.zeros((tokens, topk), dtype=torch.int32, device=device),
            **weights,
            recv_token_bound=bound,
            combine_wire=wire,
            shared_add=torch.empty_like(hidden) if shared else None,
        )


def compile_one_config(**job):
    """Build a profile on one rank and leave its production kernels in the cache."""
    from aiter import ActivationType, QuantType
    from aiter.aot.flydsl.dry_run import dry_run

    result = {**job, "compile_time": None}
    started = time.time()
    try:
        device = torch.device("cuda", 0)
        with dry_run(os.environ["GPU_ARCHS"], NUM_CU, python_ops=True), _fake_cco():
            from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import (
                CombineKind,
                DispatchKind,
                ExpertComputeConfig,
                MegaMoEGeometry,
                MegaMoEGfx1250,
                MegaMoERecipe,
            )
            from aiter.ops.flydsl.moe_common import GateMode

            # ATOM's _mega_recipe with stage 1 and stage 2 fused.
            recipe = MegaMoERecipe(
                dispatch=DispatchKind.COMPACT,
                combine=CombineKind.FUSED_SCATTER,
                dispatch_wire=DISPATCH_WIRE,
                combine_wires=COMBINE_WIRES,
                compute=ExpertComputeConfig(
                    activation=ActivationType.Silu,
                    gate_mode=GateMode.INTERLEAVE,
                    quant_type=QuantType.per_1x32,
                    swiglu_limit=job["swiglu_limit"],
                ),
            )
            geometry = MegaMoEGeometry(
                rank=job["rank"],
                world_size=job["world_size"],
                model_dim=job["model_dim"],
                inter_dim=job["inter_dim"],
                experts=job["experts"],
                topk=job["topk"],
                max_tokens_per_rank=job["mtpr"],
            )
            # The constructor compiles the plan of every stage-1 step itself.
            moe = MegaMoEGfx1250.from_recipe(
                recipe, geometry, communicator=_FakeCommunicator()
            )
            try:
                _run_steps(moe, job, device)
            finally:
                moe.close()
        result["compile_time"] = time.time() - started
    except Exception as error:  # noqa: BLE001
        print(f"  [FAIL] {job['kernel_name']}: {type(error).__name__}: {error}")
    return result


def run(argv: list[str] | None = None) -> int:
    """Replay in a process of its own; returns its exit status."""
    arch = resolve_target_arch(ARCH, aot_target_archs())
    if arch is None:
        print(
            f"[aiter] FlyDSL MegaMoE gfx1250 replay: skipped, GPU_ARCHS omits {ARCH}",
            flush=True,
        )
        return 0
    command = [sys.executable, "-m", "aiter.aot.flydsl.mega_moe_gfx1250", *(argv or [])]
    return subprocess.run(command, env=replay_env(arch), check=False).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world-size", type=int)
    parser.add_argument("--model-dim", type=int)
    parser.add_argument("--inter-dim", type=int)
    parser.add_argument("--experts", type=int)
    parser.add_argument("--topk", type=int)
    parser.add_argument("--mtpr", type=int, default=MTPR)
    parser.add_argument("--swiglu-limit", type=float, default=SWIGLU_LIMIT)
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
    check_replay_process(os.environ.get("GPU_ARCHS", ARCH))
    missing = mori_missing(os.environ["GPU_ARCHS"], device_api=True)
    if missing:
        print(
            "[aiter] FlyDSL MegaMoE gfx1250 replay: skipped (its kernels stay on "
            f"the JIT path), MORI's cco bitcode not found: {missing}",
            flush=True,
        )
        raise SystemExit(0)
    shape = (args.world_size, args.model_dim, args.inter_dim, args.experts, args.topk)
    if any(value is not None for value in shape):
        if any(value is None for value in shape):
            parser.error(
                "a custom profile needs --world-size, --model-dim, --inter-dim, "
                "--experts and --topk"
            )
        profiles = (("custom", *shape),)
    else:
        profiles = PROFILES
    jobs = default_jobs(profiles, mtpr=args.mtpr, swiglu_limit=args.swiglu_limit)
    results = run_jobs_parallel(compile_one_config, jobs)
    failed = sum(result["compile_time"] is None for result in results)
    print(
        f"[aiter] FlyDSL MegaMoE gfx1250 {'cache check' if args.check else 'replay'}: "
        f"{len(results) - failed} ok, {failed} failed",
        flush=True,
    )
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    adopt_legacy_max_jobs()
    main()
