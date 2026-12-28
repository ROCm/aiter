#!/usr/bin/env python3

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""AOT pre-compilation for the gfx950 two-launch FlyDSL GDN prefill.

Replays ``gdn_two_pass_prefill_fwd`` for each head shape in ``DEFAULT_SHAPES``,
with an fp32 and a bf16 state pool, with and without each optional argument, over
batches of 1 to 256 sequences, bisected where the wrapper switches kernels. Each
batch is replayed with sequences of one length, as the wrapper takes them without
``max_seqlen``, and with one long sequence among short ones, which it walks at
another width. The snapshots have the pool's dtype.

The jobs are built from those of ``gdn_fused_prefill.py``. This is a module of its
own, so that a first launch of that kernel does not build these entries. Other head
shapes, larger batches, another scale and fp32 snapshots of a bf16 pool compile at
their first launch.

Usage:
    python -m aiter.aot.flydsl.gdn_two_pass_prefill               # DEFAULT_SHAPES
    python -m aiter.aot.flydsl.gdn_two_pass_prefill --shape 8:2    # ad hoc H:Hg
    python -m aiter.aot.flydsl.gdn_two_pass_prefill --check
"""

from __future__ import annotations

import argparse
import itertools
import sys

from aiter.aot.flydsl import gdn_fused_prefill as _fused
from aiter.aot.flydsl import replay as _replay
from aiter.aot.flydsl.common import dedupe_jobs

LABEL = "GDN_TWO_PASS_PREFILL"
# No tuned table: the jobs come from DEFAULT_SHAPES or --shape.
DEFAULT_CSVS: list[str] = []
AOT_ARCH_DEFAULT = _fused.AOT_ARCH_DEFAULT
_CU_NUM = _fused._CU_NUM
# Qwen3.8-Flash-Next at TP1/2/4/8, Qwen3.5-397B and Qwen4-35B-A3B at TP1/2.
DEFAULT_SHAPES = ["48:16", "24:8", "12:4", "6:2", "64:16", "32:8", "32:16", "16:8"]
# More sequences make a deeper search for a chunk's sequence, so other kernels.
_MAX_SEQUENCES = 256
_KD = _VD = 128
_BT = 64

configure = _fused.configure


def collect_jobs(_csv_paths: list[str], args: argparse.Namespace | None) -> list:
    cu_num = _replay.job_cu_num(args, _CU_NUM)
    jobs = []
    for spec in (args.shape if args is not None else None) or DEFAULT_SHAPES:
        h, hg = _fused.parse_shape(spec)
        reason = _fused.unsupported_reason(h, hg)
        if reason:
            print(f"Error: {spec} is unsupported: {reason}")
            sys.exit(1)
        name = f"gdn_two_pass_prefill_h{h}_hg{hg}"
        jobs += [
            {
                **job,
                "kernel_name": name,
                "m": _MAX_SEQUENCES,
                "bf16_pool": bf16_pool,
                "one_long": one_long,
            }
            for job in _fused.jobs_for_shape(h, hg, cu_num)
            for bf16_pool, one_long in itertools.product((False, True), repeat=2)
        ]
    return dedupe_jobs(jobs)


def replay(job: dict) -> None:
    import torch

    from aiter.ops.flydsl import gdn_two_pass_prefill as op

    # Per-process caches of the device the wrapper reads: a worker may replay
    # jobs of several cu_num in turn.
    op._num_cus.cache_clear()
    op._is_gfx950.cache_clear()

    def empty(*shape, dtype=torch.float32):
        return torch.empty(shape, dtype=dtype, device="cuda")

    h, hg, n = job["H"], job["Hg"], job["m"]
    state = torch.bfloat16 if job["bf16_pool"] else torch.float32
    t = n * _BT
    # q/k/v as views of one packed projection, as serving stacks pass them.
    mixed = empty(t, 2 * hg * _KD + h * _VD, dtype=torch.bfloat16)
    q, k, v = torch.split(mixed, [hg * _KD, hg * _KD, h * _VD], dim=-1)
    kwargs = {}
    if job["one_long"]:
        kwargs["max_seqlen"] = t - (n - 1)  # the others have a token each
    if job["has_track"]:
        kwargs["track_state"] = empty(n, h, _VD, _KD, dtype=state)
        kwargs["track_chunk_idx"] = empty(n, dtype=torch.int32)
    if job["has_init"]:
        kwargs["has_initial_state"] = empty(n, dtype=torch.bool)
    op.gdn_two_pass_prefill_fwd(
        q.view(1, t, hg, _KD),
        k.view(1, t, hg, _KD),
        v.view(1, t, h, _VD),
        empty(1, t, h),
        empty(1, t, h),
        ssm_states=empty(n, h, _VD, _KD, dtype=state),
        cache_indices=empty(n, dtype=torch.int32),
        cu_seqlens=empty(n + 1, dtype=torch.int32),
        **kwargs,
    )


def describe(job: dict) -> str:
    pool = " bf16 pool" * job["bf16_pool"]
    return _fused.describe(job) + pool + " one long" * job["one_long"]


def main() -> None:
    _replay.main(
        "aiter.aot.flydsl.gdn_two_pass_prefill",
        "AOT pre-compile the gfx950 two-launch FlyDSL GDN prefill",
    )


if __name__ == "__main__":
    main()
