#!/usr/bin/env python3

# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""AOT pre-compilation for the gfx950 FlyDSL fp8 unified-attention kernel.

Unified attention has no tuning CSV. Its kernel key is a cross-product of the
router's build-time choices for two model shapes: Qwen3-VL (head_dim=128, Hkv=4,
GQA group 16/8/4, dense/K|V-packed/shuffled, causal and non-causal) and Qwen3.8
(head_dim=256, per-rank (Hkv, group) of _AOT_D256_HEADS, causal, linear cache
only). Each is fp8 QKV, paged + varlen. The key parts are: causal mask, output
dtype, KV layout, rescale threshold, ``batch_chunks`` bucket, the interleaved
hint and, for bf16 prefill, the split-KV grid size ``s_cap``. Every ``s_cap`` the
router's split rule reaches up to 262144 keys is enrolled, each with the
(max_seqlen_q, max_seqlen_k) that selects it. The shape tables live in
``aiter.ops.flydsl.unified_attention_kernels`` and ``_aot_built`` reads the same
ones, so the run-only gate agrees with the enrolled set. This module
replays the public ``unified_attention(..., backend="flydsl")`` on FakeTensors
inside :func:`aiter.aot.flydsl.dry_run.dry_run` (see ``replay.py``), one job per
key, so the router's own host code picks the key and a router change that
strands a job fails the build (the replay raises when the router declines).
Decode calls (``max_seqlen_q == 1``) reach the same packed keys as prefill, so
these jobs cover them. The linear layout is enrolled dense and as vLLM's K|V-packed
page (K and V as strided views of one ``[pages, Hkv, page, 2 * D]`` buffer). vLLM
ROCM_AITER_FA's 16- and 32-token K|V-packed pages are enrolled causal (its prefill;
its decode routes to Triton) for the D128 (Hkv, group) pairs of _AOT_SUBPAGE_HEADS
and for every D256 shape.

Usage:
    python -m aiter.aot.flydsl.unified_attention
    python -m aiter.aot.flydsl.unified_attention --check
"""

from __future__ import annotations

import functools

from aiter.aot.flydsl import replay as _replay

LABEL = "UNIFIED_ATTENTION"
# No tuned table: the jobs are the router's key space.
DEFAULT_CSVS: list[str] = []
AOT_ARCH_DEFAULT = "gfx950"
_CU_NUM = 256

_HEAD_DIM = 128  # Qwen3-VL; the D256 (Qwen3.8) shapes carry head_dim in their jobs
_NUM_KV_HEADS = 4  # Qwen3-VL production KV heads
_OUT_DTYPES = ("bf16", "f16")
# Linear dense, linear K|V-packed (vLLM, a strided key), 5D shuffled.
_KV_LAYOUTS = ("dense", "packed", "shuffled")
_PAGE = 64
_VEC = 16  # 5D-shuffled vectorization width
# Query length of the prefill jobs: several rows per sequence, so the replay takes
# the prefill key rather than the single-row decode path.
_PREFILL_SEQLEN_Q = 4
_FAKE_NUM_BLOCKS = 8
# The split-KV key depends on max_seqlen_q and max_seqlen_k through the split rule,
# so the jobs that reach every grid size scan these (geometric, ~sqrt(2) apart in
# query length so no power-of-two split interval is skipped).
_MAX_SEQLEN_K = 262144
_MAX_SEQLEN_Q = 262144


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


def _scan_grid(first: int, last: int, ratio: float) -> list[int]:
    grid, x = {last}, float(first)
    while x < last:
        grid.add(int(x))
        x *= ratio
    return sorted(grid)


@functools.cache
def _reachable_splits(num_kv_heads, group, head_dim, causal, chunks):
    """{(threshold, interleaved, s_cap): (max_seqlen_q, total_q, max_seqlen_k,
    num_seqs)}: one call that makes the router pick each bf16 split-KV key of a batch bucket,
    over max_seqlen_k <= _MAX_SEQLEN_K. total_q is free within a bucket (sequences
    may be empty), so the uniform, ragged and one-sequence fills are all tried.
    Calls whose Q would reach the flattened-tensor limit are declined by the
    router and are not reachable."""
    from aiter.ops.flydsl.kernels.flash_attn_func_fp8_gfx950 import (
        _fp8_rescale_threshold,
    )
    from aiter.ops.flydsl.unified_attention_kernels import (
        _FP8_MAX_FLAT_ELEMS,
        _SCAN_LANES,
        _interleaved,
        _split_plan,
    )

    heads = num_kv_heads * group
    # Batch sizes that land in this bucket (need = ceil((B + 1) / 64) == chunks).
    hi = chunks * _SCAN_LANES - 1
    lo = (chunks // 2) * _SCAN_LANES if chunks > 1 else 1
    found: dict = {}

    def probe(max_seqlen_q, total_q, num_seqs):
        if total_q * heads * head_dim >= _FP8_MAX_FLAT_ELEMS:
            return
        il = _interleaved(num_kv_heads, causal, total_q, max_seqlen_q, num_seqs)
        for kv_len in _scan_grid(1, _MAX_SEQLEN_K, 1.25) + [4096, 4097]:
            _, s_cap = _split_plan(
                num_kv_heads, heads, head_dim, total_q, max_seqlen_q, kv_len
            )
            found.setdefault(
                (_fp8_rescale_threshold(kv_len), il, s_cap),
                # num_seqs is part of the key (the hint reads it), so replay it.
                (max_seqlen_q, total_q, kv_len, num_seqs),
            )

    for max_seqlen_q in _scan_grid(_PREFILL_SEQLEN_Q, _MAX_SEQLEN_Q, 1.4):
        # Uniform batches (the rank-major hint) at the bucket's smallest, middle
        # and largest size, a ragged one, and a lone sequence.
        for num_seqs in {lo, (lo + hi) // 2, hi}:
            probe(max_seqlen_q, max_seqlen_q * num_seqs, num_seqs)
            probe(max_seqlen_q, max_seqlen_q * num_seqs - 1, num_seqs)
        probe(max_seqlen_q, max_seqlen_q, 1 if chunks == 1 else lo)
    # The split count depends on total_q alone (through the grid size), so a fine
    # total_q grid (max_seqlen_q the smallest that fits) covers the ragged fills the
    # uniform probes skip.
    for total_q in _scan_grid(_PREFILL_SEQLEN_Q, _MAX_SEQLEN_Q * hi, 1.1):
        probe(max(_PREFILL_SEQLEN_Q, -(-total_q // hi)), total_q, hi)
    return found


def _key_jobs(
    num_kv_heads,
    group,
    causal,
    layout,
    page,
    kv_lens,
    cu_num,
    head_dim=_HEAD_DIM,
    all_splits=True,
) -> list[dict]:
    """The jobs of one (heads, mask, layout, page) point for a device with
    ``cu_num`` CUs: every output dtype, rescale threshold, batch_chunks bucket
    and interleaved hint, and for bf16 every split grid size the router reaches
    (``all_splits=False`` stops at the two-length ``kv_lens`` sample)."""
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
        + (f"_d{head_dim}" if head_dim != _HEAD_DIM else "")
        + (f"_p{page}" if page != _PAGE else "")
    )
    jobs = []
    seen = set()

    def add(
        out_dtype,
        threshold,
        chunks,
        uniform,
        il,
        s_cap,
        max_seqlen_q,
        total_q,
        kv_len,
        num_seqs=None,
    ):
        key = (out_dtype, threshold, chunks, il, s_cap)
        if key in seen:
            return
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
                "head_dim": head_dim,
                "causal": causal,
                "out_dtype_str": out_dtype,
                "kv_layout": layout,
                "page": page,
                "shuffled_kv_cache": shuffled,
                "max_seqlen_q": max_seqlen_q,
                "total_q": total_q,
                "s_cap": s_cap,
                "max_seqlen_k": kv_len,
                "interleaved": il,
                "threshold": threshold,
                "batch_chunks": chunks,
                # Default: largest batch of the bucket (need = ceil((B + 1) / 64)
                # == chunks). A probe-supplied batch keeps the hint it derived.
                "num_seqs": chunks * _SCAN_LANES - 1 if num_seqs is None else num_seqs,
                "uniform": uniform,
            }
        )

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
                            head_dim,
                            total_q,
                            _PREFILL_SEQLEN_Q,
                            kv_len,
                        )
                    add(
                        out_dtype,
                        threshold,
                        chunks,
                        uniform,
                        il,
                        s_cap,
                        _PREFILL_SEQLEN_Q,
                        total_q,
                        kv_len,
                    )
    if all_splits:
        # The two lengths above reach only a few grid sizes; the router selects any
        # power of two up to _SPLIT_S_MAX from max_seqlen_k and the batch's tile
        # count, and run-only must find each of them built.
        for chunks in _buckets_for(causal):
            reach = _reachable_splits(num_kv_heads, group, head_dim, causal, chunks)
            for (threshold, il, s_cap), (
                max_seqlen_q,
                total_q,
                kv_len,
                num_seqs,
            ) in reach.items():
                add(
                    "bf16",
                    threshold,
                    chunks,
                    False,
                    il,
                    s_cap,
                    max_seqlen_q,
                    total_q,
                    kv_len,
                    num_seqs,
                )
    return jobs


def default_jobs(cu_num: int = _CU_NUM, all_splits: bool = True) -> list[dict]:
    """One job per kernel key the router can select for the enrolled shapes,
    for a device with ``cu_num`` CUs. ``all_splits=False`` keeps only the keys of
    the two-length ``_kv_lens`` sample (the set before split-grid coverage)."""
    from aiter.ops.flydsl.unified_attention_kernels import (
        _AOT_D128_GROUPS,
        _AOT_D256_HEADS,
        _AOT_SUBPAGE_HEADS,
        _SUBPAGE_SIZES,
    )

    kv_lens = _kv_lens()
    jobs = []
    for group in _AOT_D128_GROUPS:
        for causal in (True, False):
            for layout in _KV_LAYOUTS:
                jobs += _key_jobs(
                    _NUM_KV_HEADS,
                    group,
                    causal,
                    layout,
                    _PAGE,
                    kv_lens,
                    cu_num,
                    all_splits=all_splits,
                )
    for page in _SUBPAGE_SIZES:
        for num_kv_heads, group in _AOT_SUBPAGE_HEADS:
            jobs += _key_jobs(
                num_kv_heads,
                group,
                True,
                "packed",
                page,
                kv_lens,
                cu_num,
                all_splits=all_splits,
            )
    # Qwen3.8 head_dim 256: causal, linear cache only (the router declines the
    # shuffled cache at D256), dense and K|V-packed at 64-token pages, K|V-packed
    # at vLLM's sub-pages. Decode (max_seqlen_q == 1) reaches the single-pass keys
    # of these jobs: auto routing sends causal decode to Triton, and a forced
    # FlyDSL decode (no shuffled cache, so no pa_decode) runs the same fmha key.
    for num_kv_heads, group in _AOT_D256_HEADS:
        for layout, page in (
            ("dense", _PAGE),
            *(("packed", p) for p in (_PAGE, *_SUBPAGE_SIZES)),
        ):
            jobs += _key_jobs(
                num_kv_heads,
                group,
                True,
                layout,
                page,
                kv_lens,
                cu_num,
                256,
                all_splits,
            )
    return jobs


def _fake_kv(torch, layout: str, hkv: int, page: int, d: int):
    """Fake paged K/V pools in the layout the router expects."""
    fp8 = torch.float8_e4m3fn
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
    max_seqlen_q, head_dim = job["max_seqlen_q"], job["head_dim"]
    total_q = job["total_q"]
    k, v = _fake_kv(torch, job["kv_layout"], hkv, page, head_dim)
    descales = [empty(1, dtype=torch.float32) for _ in range(3)]
    unified_attention(
        empty(total_q, heads, head_dim, dtype=torch.float8_e4m3fn),
        k,
        v,
        empty(total_q, heads, head_dim, dtype=out_dtype),
        empty(num_seqs + 1, dtype=torch.int32),
        max_seqlen_q,
        empty(num_seqs, dtype=torch.int32),
        kv_len,
        head_dim**-0.5,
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
        f"sq={job['max_seqlen_q']} tq={job['total_q']}"
    )


def key_mismatches(jobs: list[dict]) -> list[tuple]:
    """(kernel_name, claimed, replayed) of every job whose replay arguments do not
    reach the (out dtype, threshold, chunks, il, s_cap) key it is named for."""
    from aiter.ops.flydsl.kernels.flash_attn_func_fp8_gfx950 import (
        _fp8_rescale_threshold,
    )
    from aiter.ops.flydsl.unified_attention_kernels import (
        _bucket_batch_chunks,
        _interleaved,
        _split_plan,
    )

    bad = []
    for job in jobs:
        hkv, causal = job["num_kv_heads"], job["causal"]
        total_q, max_q, kv_len = (
            job["total_q"],
            job["max_seqlen_q"],
            job["max_seqlen_k"],
        )
        s_cap = 1
        if job["out_dtype_str"] == "bf16" and max_q > 1:
            _, s_cap = _split_plan(
                hkv, hkv * job["group"], job["head_dim"], total_q, max_q, kv_len
            )
        replayed = (
            _fp8_rescale_threshold(kv_len),
            _bucket_batch_chunks(job["num_seqs"], causal),
            _interleaved(hkv, causal, total_q, max_q, job["num_seqs"]),
            s_cap,
        )
        claimed = (
            job["threshold"],
            job["batch_chunks"],
            job["interleaved"],
            job["s_cap"],
        )
        if claimed != replayed:
            bad.append((job["kernel_name"], claimed, replayed))
    return bad


def collect_jobs(_csv_paths: list[str], args) -> list:
    jobs = default_jobs(_replay.job_cu_num(args, _CU_NUM))
    # A job that replays another key leaves its named key unbuilt (--check misses it
    # only on a cold cache), so fail the listing itself.
    bad = key_mismatches(jobs)
    if bad:
        raise RuntimeError(f"{len(bad)} jobs replay a different key, e.g. {bad[:3]}")
    return jobs


def main() -> None:
    _replay.main(
        "aiter.aot.flydsl.unified_attention",
        "AOT pre-compile the gfx950 FlyDSL fp8 unified-attention kernel",
    )


if __name__ == "__main__":
    main()
