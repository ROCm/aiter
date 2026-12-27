#!/usr/bin/env python3

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""AOT pre-compilation for the gfx950 FlyDSL Muse D64 attention kernels.

27 jobs in two export caches:
- ``muse_attn_fp8_d64`` (18): 16 fp8_extend keys (D64, GQA 8, TP4/TP8 KV
  heads 4/2, shuffled KV page 16/64, full/window 2048, fused gate off/on)
  plus 2 split-KV row reduce/gate epilogue keys (has_gate False/True);
- ``muse_balanced_verify`` (9): balanced full-verify plan (1), main
  (page 16/64 x hkv 4/2 = 4), reduce (hkv x gate = 4).
This module replays the public ``unified_attention(..., backend="flydsl")`` on
FakeTensors inside :func:`aiter.aot.flydsl.dry_run.dry_run` (see ``replay.py``)
for each job, so the router's own host code picks the key and a router change
that strands a job fails the build. Launches go through the export caches
(``bind_aot``), so a warmed process loads exported objects instead of tracing.

Usage:
    python -m aiter.aot.flydsl.muse_attention
    python -m aiter.aot.flydsl.muse_attention --check
"""

from __future__ import annotations

from aiter.aot.flydsl import replay as _replay

LABEL = "MUSE_ATTENTION"
DEFAULT_CSVS: list[str] = []
AOT_ARCH_DEFAULT = "gfx950"
_CU_NUM = 256

_HEAD_DIM = 64
_GROUP = 8
_KV_HEADS = (4, 2)  # TP4 32Q/4KV and TP8 16Q/2KV, both GQA 8
_PAGES = (16, 64)
_WINDOWS = (0, 2048)  # 0 = full; 2048 = SW query (2047, 0)
_GATES = (False, True)
_SEQLEN_Q = 8
_KV_LEN = 4096
_NUM_SEQS = 2
_SOFTMAX_SCALE = 0.125
_VEC = 16
_GATE_WIDTH = 4608
_GATE_OFFSET = 2560
_GATE_EPS = 1e-6


def default_jobs(cu_num: int = _CU_NUM) -> list[dict]:
    """27 jobs: 16 main + 2 split-KV reduce + 9 balanced (plan/main/reduce)."""
    jobs = []
    for hkv in _KV_HEADS:
        for page in _PAGES:
            for window in _WINDOWS:
                for gate in _GATES:
                    jobs.append(
                        {
                            "kernel_name": (
                                "flydsl_muse_fp8_extend_d64"
                                f"_hkv{hkv}_p{page}_w{window}_g{int(gate)}"
                            ),
                            "gfx": AOT_ARCH_DEFAULT,
                            "cu_num": cu_num,
                            "group": _GROUP,
                            "num_kv_heads": hkv,
                            "page": page,
                            "window": window,
                            "gate": gate,
                            "num_seqs": _NUM_SEQS,
                            "max_seqlen_q": _SEQLEN_Q,
                            "max_seqlen_k": _KV_LEN,
                            "softmax_scale": _SOFTMAX_SCALE,
                        }
                    )
    # Split-KV row reduce + gate epilogue (2 keys: has_gate False/True).
    for gate in (False, True):
        jobs.append(
            {
                "kernel_name": f"flydsl_muse_extend_reduce_d64_g{int(gate)}",
                "gfx": AOT_ARCH_DEFAULT,
                "cu_num": cu_num,
                "reduce": True,
                "has_gate": gate,
                "group": _GROUP,
                "num_kv_heads": 4,
                "page": 16,
                "window": 2048,
                "gate": gate,
                "num_seqs": 8,
                "max_seqlen_q": _SEQLEN_Q,
                "max_seqlen_k": _KV_LEN,
                "softmax_scale": _SOFTMAX_SCALE,
            }
        )
    # Balanced full-verify: plan 1 + main 4 + reduce 4 = 9 jobs in the
    # muse_balanced_verify export cache.
    jobs.append(
        {
            "kernel_name": "flydsl_muse_balanced_plan",
            "gfx": AOT_ARCH_DEFAULT,
            "cu_num": cu_num,
            "balanced": "plan",
            "group": _GROUP,
            "num_kv_heads": 4,
            "page": 16,
            "window": 0,
            "gate": False,
            "num_seqs": _NUM_SEQS,
            "max_seqlen_q": _SEQLEN_Q,
            "max_seqlen_k": _KV_LEN,
            "softmax_scale": _SOFTMAX_SCALE,
        }
    )
    for hkv in _KV_HEADS:
        for page in _PAGES:
            jobs.append(
                {
                    "kernel_name": f"flydsl_muse_balanced_main_hkv{hkv}_p{page}",
                    "gfx": AOT_ARCH_DEFAULT,
                    "cu_num": cu_num,
                    "balanced": "main",
                    "group": _GROUP,
                    "num_kv_heads": hkv,
                    "page": page,
                    "window": 0,
                    "gate": False,
                    "num_seqs": _NUM_SEQS,
                    "max_seqlen_q": _SEQLEN_Q,
                    "max_seqlen_k": _KV_LEN,
                    "softmax_scale": _SOFTMAX_SCALE,
                }
            )
    for hkv in _KV_HEADS:
        for gate in (False, True):
            jobs.append(
                {
                    "kernel_name": f"flydsl_muse_balanced_reduce_hkv{hkv}_g{int(gate)}",
                    "gfx": AOT_ARCH_DEFAULT,
                    "cu_num": cu_num,
                    "balanced": "reduce",
                    "group": _GROUP,
                    "num_kv_heads": hkv,
                    "page": 16,
                    "window": 0,
                    "gate": gate,
                    "num_seqs": _NUM_SEQS,
                    "max_seqlen_q": _SEQLEN_Q,
                    "max_seqlen_k": _KV_LEN,
                    "softmax_scale": _SOFTMAX_SCALE,
                }
            )
    return jobs


def _fake_kv(torch, hkv: int, page: int, num_blocks: int):
    fp8 = torch.float8_e4m3fn
    k_shape = (num_blocks, hkv, _HEAD_DIM // _VEC, page, _VEC)
    v_shape = (num_blocks, hkv, page // _VEC, _HEAD_DIM, _VEC)
    return (
        torch.empty(k_shape, dtype=fp8, device="cuda"),
        torch.empty(v_shape, dtype=fp8, device="cuda"),
    )


def replay(job: dict) -> None:
    import torch

    from aiter.ops.unified_attention import unified_attention

    def empty(*shape, dtype):
        return torch.empty(shape, dtype=dtype, device="cuda")

    hkv, page = job["num_kv_heads"], job["page"]
    heads = hkv * job["group"]
    num_seqs, kv_len = job["num_seqs"], job["max_seqlen_k"]
    max_seqlen_q = job["max_seqlen_q"]
    total_q = num_seqs * max_seqlen_q
    q = empty(total_q, heads, _HEAD_DIM, dtype=torch.float8_e4m3fn)
    out = empty(total_q, heads, _HEAD_DIM, dtype=torch.bfloat16)
    k, v = _fake_kv(torch, hkv, page, -(-kv_len // page))
    cu_seqlens_q = empty(num_seqs + 1, dtype=torch.int32)
    seqused_k = empty(num_seqs, dtype=torch.int32)
    block_table = empty(num_seqs, -(-kv_len // page), dtype=torch.int32)
    k_descale = empty(1, dtype=torch.float32)
    v_descale = empty(1, dtype=torch.float32)
    window = job["window"]
    window_size = (-1, -1) if window == 0 else (window - 1, 0)
    gate_kwargs = {}
    if job["gate"]:
        gate_width = heads * _HEAD_DIM
        if _GATE_OFFSET + gate_width > _GATE_WIDTH:
            raise ValueError(
                f"gate slice {_GATE_OFFSET}:{_GATE_OFFSET + gate_width} "
                f"exceeds the {_GATE_WIDTH}-column projected buffer"
            )
        projected = empty(total_q, _GATE_WIDTH, dtype=torch.bfloat16)
        gate = projected[:, _GATE_OFFSET : _GATE_OFFSET + gate_width]
        gate_kwargs = {
            "output_gate": gate,
            "output_gate_norm_eps": _GATE_EPS,
        }
    split_kwargs = {} if job.get("balanced") else {"segments": 1}
    if job.get("reduce"):
        segs = 8
        gate_kwargs = gate_kwargs if job["gate"] else {}
        parts_o = empty(total_q * heads * segs * 64, dtype=torch.float32)
        parts_m = empty(total_q * heads * segs, dtype=torch.float32)
        parts_l = empty(total_q * heads * segs, dtype=torch.float32)
        split_kwargs = {
            "partials": (parts_o, parts_m, parts_l, segs),
        }
    unified_attention(
        q,
        k,
        v,
        out,
        cu_seqlens_q,
        max_seqlen_q,
        seqused_k,
        kv_len,
        job["softmax_scale"],
        True,
        window_size,
        block_table,
        0.0,
        None,
        k_descale,
        v_descale,
        shuffled_kv_cache=True,
        backend="flydsl",
        **gate_kwargs,
        **split_kwargs,
    )


def describe(job: dict) -> str:
    if job.get("balanced"):
        return (
            f"{job['kernel_name']} hkv={job['num_kv_heads']} page={job['page']} "
            f"gate={int(job['gate'])} B={job['num_seqs']} skv={job['max_seqlen_k']}"
        )
    if job.get("reduce"):
        return (
            f"{job['kernel_name']} hkv={job['num_kv_heads']} "
            f"gate={int(job['has_gate'])} B={job['num_seqs']} "
            f"skv={job['max_seqlen_k']}"
        )
    return (
        f"{job['kernel_name']} hkv={job['num_kv_heads']} page={job['page']} "
        f"window={job['window']} gate={int(job['gate'])} "
        f"B={job['num_seqs']} skv={job['max_seqlen_k']}"
    )


def collect_jobs(_csv_paths: list[str], args) -> list:
    return default_jobs(_replay.job_cu_num(args, _CU_NUM))


def main() -> None:
    _replay.main(
        "aiter.aot.flydsl.muse_attention",
        "AOT pre-compile the gfx950 FlyDSL Muse D64 fp8_extend kernel",
    )


if __name__ == "__main__":
    main()
