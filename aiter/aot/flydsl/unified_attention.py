#!/usr/bin/env python3

# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""AOT pre-compilation for the gfx950 FlyDSL fp8 unified-attention kernel.

Unified attention has no tuning CSV. Its kernel key is a cross-product of the
router's build-time choices for the Qwen3-VL shape (Hkv=4, GQA group 16/8/4,
head_dim=128, fp8 QKV, paged + varlen): causal mask, output dtype, KV layout,
rescale threshold, ``batch_chunks`` bucket and the interleaved hint. This module
replays the public ``unified_attention(..., backend="flydsl")`` on FakeTensors
inside :func:`aiter.aot.flydsl.dry_run.dry_run` (see ``replay.py``), one job per
key, so the router's own host code picks the key and a router change that
strands a job fails the build (the replay raises when the router declines).
Decode calls (``max_seqlen_q == 1``) reach the same packed keys as prefill, so
these jobs cover them. The linear layout is enrolled dense and as vLLM's K|V-packed
page (K and V as strided views of one ``[pages, Hkv, page, 2 * D]`` buffer). vLLM
ROCM_AITER_FA's 16- and 32-token K|V-packed pages are enrolled causal (its prefill;
its decode routes to Triton) for the (Hkv, group) pairs of _AOT_SUBPAGE_HEADS.

Usage:
    python -m aiter.aot.flydsl.unified_attention
    python -m aiter.aot.flydsl.unified_attention --check
"""

from __future__ import annotations

from aiter.aot.flydsl import replay as _replay

LABEL = "UNIFIED_ATTENTION"
# No tuned table: the jobs are the router's key space.
DEFAULT_CSVS: list[str] = []
AOT_ARCH_DEFAULT = "gfx950"
_CU_NUM = 256

_HEAD_DIM = 128
_NUM_KV_HEADS = 4  # Qwen3-VL production KV heads
# GQA group sizes the router packs into BN64 (_PACKED_BN64_GROUPS); Q heads = 4 * group.
_GROUPS = (16, 8, 4)
_OUT_DTYPES = ("bf16", "f16")
# Linear dense, linear K|V-packed (vLLM, a strided key), 5D shuffled.
_KV_LAYOUTS = ("dense", "packed", "shuffled")
_PAGE = 64
_VEC = 16  # 5D-shuffled vectorization width
# Query length of the prefill jobs: several rows per sequence, so the replay takes
# the prefill key rather than the single-row decode path.
_PREFILL_SEQLEN_Q = 4
_FAKE_NUM_BLOCKS = 8


def _kv_lens() -> dict[float, int]:
    """One key/value length per rescale threshold the router can pick."""
    from aiter.ops.flydsl.kernels.flash_attn_func_fp8_gfx950 import (
        _FP8_LONG_SEQ,
        _fp8_rescale_threshold,
    )

    lens: dict[float, int] = {}
    for kv_len in (_FP8_LONG_SEQ, _FP8_LONG_SEQ + _PAGE):
        lens.setdefault(_fp8_rescale_threshold(kv_len), kv_len)
    return lens


def _key_jobs(num_kv_heads, group, causal, layout, page, kv_lens, cu_num) -> list[dict]:
    """The jobs of one (heads, mask, layout, page) point for a device with
    ``cu_num`` CUs: every output dtype, rescale threshold, batch_chunks bucket
    and interleaved hint."""
    # The router's own bucket set: every key it can select needs an artifact.
    from aiter.ops.flydsl.unified_attention_kernels import (
        _SCAN_LANES,
        _buckets_for,
        _interleaved,
        _split_plan,
    )

    shuffled = layout == "shuffled"
    name = (
        f"flydsl_unified_attn_c{int(causal)}_{{dtype}}_g{group}_shuf{int(shuffled)}"
        "_thr{thr:g}_bc{chunks}_il{il}{split}"
        + ("_kvpacked" if layout == "packed" else "")
        + (f"_hkv{num_kv_heads}" if num_kv_heads != _NUM_KV_HEADS else "")
        + (f"_p{page}" if page != _PAGE else "")
    )
    jobs = []
    seen = set()
    for out_dtype in _OUT_DTYPES:
        for threshold, kv_len in kv_lens.items():
            for chunks in _buckets_for(causal):
                # Rank-major order is causal only; the router never sets it otherwise.
                for uniform in (True, False) if causal else (False,):
                    num_seqs = chunks * _SCAN_LANES - 1
                    # A uniform batch fills q at _PREFILL_SEQLEN_Q per sequence; one
                    # row fewer is ragged, with the same grid.
                    total_q = _PREFILL_SEQLEN_Q * num_seqs - (0 if uniform else 1)
                    # The router's own rules pick the hint and the split count, so
                    # the job's key is the one a call requests, run-only or not.
                    il = _interleaved(
                        num_kv_heads, causal, total_q, _PREFILL_SEQLEN_Q, num_seqs
                    )
                    s_cap = 1
                    if out_dtype == "bf16":
                        _, s_cap = _split_plan(
                            num_kv_heads,
                            num_kv_heads * group,
                            _HEAD_DIM,
                            total_q,
                            _PREFILL_SEQLEN_Q,
                            kv_len,
                            num_seqs,
                        )
                    key = (out_dtype, threshold, chunks, il, s_cap)
                    if key in seen:
                        continue
                    seen.add(key)
                    jobs.append(
                        {
                            "kernel_name": name.format(
                                dtype=out_dtype,
                                thr=threshold,
                                chunks=chunks,
                                il=int(il),
                                split=f"_s{s_cap}" if s_cap > 1 else "",
                            ),
                            "gfx": AOT_ARCH_DEFAULT,
                            "cu_num": cu_num,
                            "num_kv_heads": num_kv_heads,
                            "group": group,
                            "causal": causal,
                            "out_dtype_str": out_dtype,
                            "kv_layout": layout,
                            "page": page,
                            "shuffled_kv_cache": shuffled,
                            "max_seqlen_k": kv_len,
                            # Largest batch of the bucket: need = ceil((B + 1) / 64) == chunks.
                            "num_seqs": num_seqs,
                            "uniform": uniform,
                        }
                    )
    return jobs


def default_jobs(cu_num: int = _CU_NUM) -> list[dict]:
    """One job per kernel key the router can select for the enrolled shapes,
    for a device with ``cu_num`` CUs."""
    from aiter.ops.flydsl.unified_attention_kernels import (
        _AOT_SUBPAGE_HEADS,
        _SUBPAGE_SIZES,
    )

    kv_lens = _kv_lens()
    jobs = []
    for group in _GROUPS:
        for causal in (True, False):
            for layout in _KV_LAYOUTS:
                jobs += _key_jobs(
                    _NUM_KV_HEADS, group, causal, layout, _PAGE, kv_lens, cu_num
                )
    for page in _SUBPAGE_SIZES:
        for num_kv_heads, group in _AOT_SUBPAGE_HEADS:
            jobs += _key_jobs(
                num_kv_heads, group, True, "packed", page, kv_lens, cu_num
            )
    return jobs


def _fake_kv(torch, layout: str, hkv: int, page: int):
    """Fake paged K/V pools in the layout the router expects."""
    fp8 = torch.float8_e4m3fn
    d = _HEAD_DIM
    if layout == "packed":
        # vLLM's ROCM_AITER_FA cache: K and V are halves of each [page, 2 * D] head row.
        kv = torch.empty((_FAKE_NUM_BLOCKS, hkv, page, 2 * d), dtype=fp8, device="cuda")
        return kv[..., :d].permute(0, 2, 1, 3), kv[..., d:].permute(0, 2, 1, 3)
    if layout == "shuffled":
        # 5D shuffled: K [nb, Hkv, D//x, PAGE, x]; V [nb, Hkv, PAGE//x, D, x].
        shapes = (
            (_FAKE_NUM_BLOCKS, hkv, d // _VEC, _PAGE, _VEC),
            (_FAKE_NUM_BLOCKS, hkv, _PAGE // _VEC, d, _VEC),
        )
    else:
        shapes = ((_FAKE_NUM_BLOCKS, _PAGE, hkv, d),) * 2
    return tuple(torch.empty(s, dtype=fp8, device="cuda") for s in shapes)


def replay(job: dict) -> None:
    import torch

    from aiter.ops.unified_attention import unified_attention

    def empty(*shape, dtype):
        return torch.empty(shape, dtype=dtype, device="cuda")

    out_dtype = torch.bfloat16 if job["out_dtype_str"] == "bf16" else torch.float16
    hkv, page = job["num_kv_heads"], job["page"]
    heads = hkv * job["group"]
    num_seqs, kv_len = job["num_seqs"], job["max_seqlen_k"]
    max_seqlen_q = _PREFILL_SEQLEN_Q
    # A uniform batch fills q at max_seqlen_q per sequence (the router's interleaved
    # hint); one row fewer is ragged, with the same grid.
    total_q = max_seqlen_q * num_seqs - (0 if job["uniform"] else 1)
    k, v = _fake_kv(torch, job["kv_layout"], hkv, page)
    descales = [empty(1, dtype=torch.float32) for _ in range(3)]
    unified_attention(
        empty(total_q, heads, _HEAD_DIM, dtype=torch.float8_e4m3fn),
        k,
        v,
        empty(total_q, heads, _HEAD_DIM, dtype=out_dtype),
        empty(num_seqs + 1, dtype=torch.int32),
        max_seqlen_q,
        empty(num_seqs, dtype=torch.int32),
        kv_len,
        _HEAD_DIM**-0.5,
        job["causal"],
        (-1, -1),
        empty(num_seqs, -(-kv_len // page), dtype=torch.int32),
        0,
        *descales,
        shuffled_kv_cache=job["shuffled_kv_cache"],
        backend="flydsl",
    )


def describe(job: dict) -> str:
    return (
        f"{job['kernel_name']} B={job['num_seqs']} skv={job['max_seqlen_k']} "
        f"uniform={job['uniform']}"
    )


def collect_jobs(_csv_paths: list[str], args) -> list:
    return default_jobs(_replay.job_cu_num(args, _CU_NUM))


def main() -> None:
    _replay.main(
        "aiter.aot.flydsl.unified_attention",
        "AOT pre-compile the gfx950 FlyDSL fp8 unified-attention kernel",
    )


if __name__ == "__main__":
    main()
