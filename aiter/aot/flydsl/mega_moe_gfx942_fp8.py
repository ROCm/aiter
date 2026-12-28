#!/usr/bin/env python3

# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""AOT pre-compilation for MegaMoEGfx942Fp8 (EP 2 / 4 / 8 Qwen3 / Qwen3.5 / Qwen3-Next
routed-expert MoE, one FlyDSL launch per rank).

One kernel per (model geometry, EP size, token capacity 128 / 512) on the 38-CU-per-XCD
parts (MI300X / MI325X): every launch argument (pointers, token count, rank) is a
runtime value, so a configuration has exactly one cache entry, shared by every rank and
every token count up to its capacity. Each job calls ``mega_moe_gfx942_fp8.precompile``
inside :func:`aiter.aot.flydsl.dry_run.dry_run` (see ``replay.py``), i.e. the runtime's
own launch path, so the AOT and runtime keys match. Other CU counts (e.g. MI308X) build
their entry at the first launch. gfx942 only.

First use: this module is a ``WARM_UP_MODULES`` entry (``sources.py``), so with a cold
cache the first MegaMoEGfx942Fp8 launch in a process runs this whole replay, all 36
entries (6 geometries x EP 2 / 4 / 8 x 128 / 512 tokens), not only its own, and waits
for it (41-110 s on an MI300X host). Prebuild them where the image is built (the command
below), or set ``AITER_FLYDSL_AOT_WARM_UP=0`` to build only the instance's own entry at
its first launch.

Usage:
    python -m aiter.aot.flydsl.mega_moe_gfx942_fp8
    python -m aiter.aot.flydsl.mega_moe_gfx942_fp8 --check
"""

from __future__ import annotations

import argparse

from aiter.aot.flydsl import replay as _replay

LABEL = "MEGA_MOE_GFX942_FP8"
# No tuned table: the jobs are the operator's geometry table.
DEFAULT_CSVS: list[str] = []
AOT_ARCH_DEFAULT = "gfx942"
NUM_CU = 304


def default_jobs() -> list[dict]:
    from aiter.ops.flydsl.mega_moe_gfx942_fp8 import _MAXT, MODELS, WORLD_SIZES

    return [
        {
            "kernel_name": f"mega_moe_gfx942_{m.lower()}_ep{w}_t{t}",
            "gfx": AOT_ARCH_DEFAULT,
            "cu_num": NUM_CU,
            "model_dim": h,
            "inter_dim": i,
            "experts": e,
            "topk": k,
            "world_size": w,
            "max_tok_per_rank": t,
        }
        for m, (h, i, e, k) in MODELS.items()
        for w in WORLD_SIZES
        for t in _MAXT
    ]


def replay(job: dict) -> None:
    from aiter.ops.flydsl.mega_moe_gfx942_fp8 import precompile

    precompile(
        job["model_dim"],
        job["inter_dim"],
        job["experts"],
        job["topk"],
        job["world_size"],
        job["max_tok_per_rank"],
        NUM_CU // 8,
    )


def describe(job: dict) -> str:
    return (
        f"{job['kernel_name']} d{job['model_dim']} i{job['inter_dim']} "
        f"e{job['experts']} k{job['topk']} ep{job['world_size']} "
        f"t{job['max_tok_per_rank']}"
    )


def collect_jobs(_csv_paths: list[str], _args: argparse.Namespace | None) -> list:
    return default_jobs()


def main() -> None:
    _replay.main(
        "aiter.aot.flydsl.mega_moe_gfx942_fp8",
        "AOT pre-compile the gfx942 one-launch EP MegaMoE (Qwen3 / Qwen3.5 / "
        "Qwen3-Next)",
    )


if __name__ == "__main__":
    main()
