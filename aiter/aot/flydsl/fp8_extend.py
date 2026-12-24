#!/usr/bin/env python3

# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""AOT pre-compilation for the gfx950 FlyDSL fp8_extend kernel (head_dim 64).

fp8_extend has no tuning CSV. Its launcher key (``fp8_extend_gfx950._launcher``)
is fixed by the model: KV heads per rank, sliding window, softmax scale and the
variant switches. This module enrolls the Muse (Qwen3.8 / Muse Spark) shapes:
head_dim 64, GQA 8, KV heads 4 (TEP4, 32/4) and 2 (TP8, 16/2), full-attention
layers (window 0) and sliding layers (window 2048), FP8 e4m3 query and K|V-packed
16-token pages, bf16 output, causal. Each job replays the public
``unified_attention(..., backend="flydsl")`` on FakeTensors inside
:func:`aiter.aot.flydsl.dry_run.dry_run` (see ``replay.py``), so the router's own
host code picks the key; a gate change that strands a job fails the build.
Split-KV and decode rows are runtime-only, so one job per key suffices. The
batch-size bucket ``logb`` is compile-time (``max(8, num_seqs.bit_length())``):
the jobs (2 sequences) cover fewer than 256 sequences only, and a larger batch
compiles another kernel that run-only mode declines (the runtime gate follows
this in ``_fp8_extend_aot_built``).

Usage:
    python -m aiter.aot.flydsl.fp8_extend
    python -m aiter.aot.flydsl.fp8_extend --check
"""

from __future__ import annotations

from aiter.aot.flydsl import replay as _replay

LABEL = "FP8_EXTEND"
# No tuned table: the jobs are the Muse key space.
DEFAULT_CSVS: list[str] = []
AOT_ARCH_DEFAULT = "gfx950"
_CU_NUM = 256

_HEAD_DIM = 64
_GQA = 8
_PAGE = 16
# Muse's per-tensor softmax scale: head_dim ** -0.5 times the model's scale factor.
_SOFTMAX_SCALE = _HEAD_DIM**-0.5 * 5.4730064863875
# Sliding layers' left window (2047, 0), i.e. 2048 keys; full layers are (-1, -1).
# AOT scope is Muse only: enrolled keys are Muse shapes (logb bucket < 256 seqs, the
# exact Muse softmax scale, exp_free=False). Other shapes decline in run-only mode and
# fall back to the next backend; the run-only gate-parity test covers this.
_WINDOW_SIZES = ((-1, -1), (2047, 0))
# KV heads per rank: TEP4 (32 Q heads) and TP8 (16 Q heads).
_NUM_KV_HEADS = (4, 2)
# The exp_free variants to enroll; add True here for the exp-free softmax
# (AITER_FLYDSL_FP8_EXTEND_EXP_FREE=1).
_EXP_FREE = (False,)

_NUM_SEQS = 2
# Above 1, and with more rows than (B - 1) * S + 1, so the gate sees no decode rows.
_SEQLEN_Q = 4
_KV_LEN = 4096


def default_jobs(cu_num: int = _CU_NUM) -> list[dict]:
    """One job per launcher key, for a device with ``cu_num`` CUs."""
    jobs = []
    for exp_free in _EXP_FREE:
        for hkv in _NUM_KV_HEADS:
            for window_size in _WINDOW_SIZES:
                window = window_size[0] + 1 if window_size[0] >= 0 else 0
                jobs.append(
                    {
                        "kernel_name": (
                            f"fp8_extend_d{_HEAD_DIM}_g{_GQA}_hkv{hkv}_w{window}"
                            f"_ef{int(exp_free)}"
                        ),
                        "gfx": AOT_ARCH_DEFAULT,
                        "cu_num": cu_num,
                        "num_kv_heads": hkv,
                        "window_size": window_size,
                        "exp_free": exp_free,
                    }
                )
    return jobs


def replay(job: dict) -> None:
    import os

    import torch

    from aiter.ops.unified_attention import unified_attention

    def empty(*shape, dtype):
        return torch.empty(shape, dtype=dtype, device="cuda")

    fp8 = torch.float8_e4m3fn
    hkv, d = job["num_kv_heads"], _HEAD_DIM
    heads = hkv * _GQA
    num_blocks = 8
    # vLLM's K|V-packed page: K and V are halves of each [page, 2 * D] head row.
    kv = empty(num_blocks, hkv, _PAGE, 2 * d, dtype=fp8)
    k, v = kv[..., :d].permute(0, 2, 1, 3), kv[..., d:].permute(0, 2, 1, 3)
    total_q = _SEQLEN_Q * _NUM_SEQS
    descales = [empty(1, dtype=torch.float32) for _ in range(3)]
    # The launcher reads the exp_free switch from the environment at call time.
    saved = os.environ.get("AITER_FLYDSL_FP8_EXTEND_EXP_FREE")
    os.environ["AITER_FLYDSL_FP8_EXTEND_EXP_FREE"] = "1" if job["exp_free"] else "0"
    try:
        unified_attention(
            empty(total_q, heads, d, dtype=fp8),
            k,
            v,
            empty(total_q, heads, d, dtype=torch.bfloat16),
            empty(_NUM_SEQS + 1, dtype=torch.int32),
            _SEQLEN_Q,
            empty(_NUM_SEQS, dtype=torch.int32),
            _KV_LEN,
            _SOFTMAX_SCALE,
            True,
            job["window_size"],
            empty(_NUM_SEQS, -(-_KV_LEN // _PAGE), dtype=torch.int32),
            0,
            *descales,
            backend="flydsl",
        )
    finally:
        if saved is None:
            os.environ.pop("AITER_FLYDSL_FP8_EXTEND_EXP_FREE", None)
        else:
            os.environ["AITER_FLYDSL_FP8_EXTEND_EXP_FREE"] = saved


def describe(job: dict) -> str:
    return (
        f"{job['kernel_name']} B={_NUM_SEQS} skv={_KV_LEN} "
        f"window={job['window_size']}"
    )


def collect_jobs(_csv_paths: list[str], args) -> list:
    return default_jobs(_replay.job_cu_num(args, _CU_NUM))


def main() -> None:
    _replay.main(
        "aiter.aot.flydsl.fp8_extend",
        "AOT pre-compile the gfx950 FlyDSL fp8_extend kernel for the Muse shapes",
    )


if __name__ == "__main__":
    main()
