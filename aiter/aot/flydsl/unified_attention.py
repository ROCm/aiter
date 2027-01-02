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
bf16 output also enrolls the packed split-KV keys (``num_kv_splits`` 2, 3, 4, 6, 8). The
router picks a split count from the grid's workgroups and the KV length, so each
split job steers its shape (``_steer_split``) until the router's own
``_packed_kv_splits`` returns that count, within the same ``batch_chunks`` bucket,
rescale threshold and interleaved hint as the key. A key no shape of at least one
query row per sequence reaches gets no job. Run-only serves a split key only when
``_split_aot_built`` says a job enrolls it, else the call runs single-pass.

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
# Least query length of the base jobs (more rows when the grid needs them to fill a
# resident round). Above 2 so that a ragged batch (fewer rows than a uniform one)
# still has more rows than (B - 1) * S + 1 and passes the router's no-decode proof
# for causal batches.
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


def _split_kv_candidates(threshold: float, kv_len: int) -> list[int]:
    """KV lengths from ``kv_len`` upward in page steps, at ``threshold``, one per
    split cap (``_SPLIT_MIN_TILES`` tiles per split): the split choice depends on
    the length only through its cap, which stops mattering past the largest count."""
    from aiter.ops.flydsl.kernels.flash_attn_func_fp8_gfx950 import (
        _fp8_rescale_threshold,
    )
    from aiter.ops.flydsl.unified_attention_kernels import (
        _SPLIT_CHOICES,
        _SPLIT_MIN_TILES,
    )

    top = _SPLIT_CHOICES[-1] * _SPLIT_MIN_TILES
    found: dict[int, int] = {}
    kv = kv_len
    while _fp8_rescale_threshold(kv) == threshold and kv <= (top + 2) * _PAGE:
        found.setdefault(min(-(-kv // _PAGE) // _SPLIT_MIN_TILES, top), kv)
        kv += _PAGE
    return list(found.values())


def _batch_shape(causal, uniform, num_seqs, total_q):
    """``max_seqlen_q`` of a batch of ``num_seqs`` sequences holding ``total_q``
    rows that the router accepts as a split call and keys with this interleaved
    hint; None when there is none. A split call has max_seqlen_q > 1 and covers
    the longest sequence. A causal batch must also have more rows than decode
    alone ((B - 1) * S + 1), and is uniform exactly when it fills q at
    max_seqlen_q per sequence."""
    base = max(2, -(-total_q // num_seqs))
    for max_seqlen_q in (base, base + 1):
        if not causal:
            return max_seqlen_q
        if (total_q == max_seqlen_q * num_seqs) != uniform:
            continue
        if num_seqs == 1 or total_q > (num_seqs - 1) * max_seqlen_q + 1:
            return max_seqlen_q
    return None


def _steer_split(
    num_kv_heads, group, causal, uniform, chunks, threshold, kv_len, splits, cu_num
):
    """A call (num_seqs, total_q, max_seqlen_q, max_seqlen_k) whose key is this
    split count, found by asking the router's own ``_packed_kv_splits``: batches of
    the ``batch_chunks`` bucket, from the shortest KV length that allows the count.
    None when no such call exists."""
    from aiter.ops.flydsl.unified_attention_kernels import (
        _BATCH_CHUNK_BUCKETS,
        _SCAN_LANES,
        _packed_kv_splits,
        _packed_q_block_wgs,
    )

    # The bucket holds the batches with ceil((B + 1) / _SCAN_LANES) in (previous
    # bucket, chunks]: B from previous * _SCAN_LANES (buckets are not consecutive).
    prev = max((b for b in _BATCH_CHUNK_BUCKETS if b < chunks), default=0)
    low = max(prev * _SCAN_LANES, 1)
    high = chunks * _SCAN_LANES - 1
    # A causal split call has more rows than sequences (the no-decode proof).
    extra = 1 if causal else 0
    slots = 3 * cu_num
    block_q = 128 // group
    # The split count depends only on the q-block count c (workgroups grow with it)
    # and the KV length, so walk those and build a batch of the bucket for a match.
    for kv in _split_kv_candidates(threshold, kv_len):
        c = -(-(low + extra) // block_q)
        while c * block_q - extra >= low:
            wgs = _packed_q_block_wgs(num_kv_heads, group, (c - 1) * block_q + 1)
            if wgs >= slots:
                break
            if _packed_kv_splits(wgs, kv, slots) == splits:
                for num_seqs in range(min(high, c * block_q - extra), low - 1, -1):
                    for total_q in range(
                        max(num_seqs + extra, (c - 1) * block_q + 1), c * block_q + 1
                    ):
                        max_seqlen_q = _batch_shape(causal, uniform, num_seqs, total_q)
                        if max_seqlen_q is not None:
                            return num_seqs, total_q, max_seqlen_q, kv
            c += 1
    return None


def _key_jobs(num_kv_heads, group, causal, layout, page, kv_lens, cu_num) -> list[dict]:
    """The jobs of one (heads, mask, layout, page) point for a device with
    ``cu_num`` CUs: every output dtype, rescale threshold, batch_chunks bucket
    and interleaved hint, and for bf16 each split count the router can reach."""
    # The router's own bucket set: every key it can select needs an artifact.
    from aiter.ops.flydsl.unified_attention_kernels import (
        _SCAN_LANES,
        _SPLIT_CHOICES,
        _buckets_for,
    )

    shuffled = layout == "shuffled"
    name = (
        f"flydsl_unified_attn_c{int(causal)}_{{dtype}}_g{group}_shuf{int(shuffled)}"
        "_thr{thr:g}_bc{chunks}_il{il}"
        + ("_kvpacked" if layout == "packed" else "")
        + (f"_hkv{num_kv_heads}" if num_kv_heads != _NUM_KV_HEADS else "")
        + (f"_p{page}" if page != _PAGE else "")
        + "{split}"
    )
    # A base job is the single-pass key, so its grid must fill a resident round
    # (3 WGs per CU, the router's ``slots``) or a long KV would make the router split
    # it. Fewest rows that do: the q-block count that reaches the slots.
    slots = 3 * cu_num
    fill_q = (-(-slots // num_kv_heads) - 1) * (128 // group) + 1
    jobs = []
    for out_dtype in _OUT_DTYPES:
        for threshold, kv_len in kv_lens.items():
            for chunks in _buckets_for(causal):
                # Largest batch of the bucket: need = ceil((B + 1) / 64) == chunks.
                num_seqs = chunks * _SCAN_LANES - 1
                # One row fewer (ragged) must still fill it.
                max_seqlen_q = max(_PREFILL_SEQLEN_Q, -(-(fill_q + 1) // num_seqs))
                # Rank-major order is causal only; the router never sets it otherwise.
                for uniform in (True, False) if causal else (False,):
                    jobs.append(
                        {
                            "kernel_name": name.format(
                                dtype=out_dtype,
                                thr=threshold,
                                chunks=chunks,
                                il=int(uniform),
                                split="",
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
                            "num_seqs": num_seqs,
                            "max_seqlen_q": max_seqlen_q,
                            "total_q": max_seqlen_q * num_seqs - (0 if uniform else 1),
                            "uniform": uniform,
                            "num_kv_splits": 1,
                        }
                    )
                    if out_dtype != "bf16":
                        continue
                    for splits in _SPLIT_CHOICES[1:]:
                        steer = _steer_split(
                            num_kv_heads,
                            group,
                            causal,
                            uniform,
                            chunks,
                            threshold,
                            kv_len,
                            splits,
                            cu_num,
                        )
                        if steer is None:
                            continue
                        split_seqs, split_q, split_max_q, split_kv = steer
                        jobs.append(
                            {
                                **jobs[-1],
                                "kernel_name": name.format(
                                    dtype=out_dtype,
                                    thr=threshold,
                                    chunks=chunks,
                                    il=int(uniform),
                                    split=f"_s{splits}",
                                ),
                                "max_seqlen_k": split_kv,
                                "num_seqs": split_seqs,
                                "total_q": split_q,
                                "max_seqlen_q": split_max_q,
                                "num_kv_splits": splits,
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
    max_seqlen_q = job.get("max_seqlen_q", _PREFILL_SEQLEN_Q)
    # A uniform batch fills q at max_seqlen_q per sequence (the router's interleaved
    # hint); one row fewer is ragged, with the same grid. A split job carries the
    # steered shape instead.
    total_q = job.get("total_q", max_seqlen_q * num_seqs - (0 if job["uniform"] else 1))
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
        f"uniform={job['uniform']} splits={job['num_kv_splits']}"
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
