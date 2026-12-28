# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Unified attention: gfx950 FP8 dispatch and gfx1201 HIP paged prefill.

Timings use warm, fixed buffers; TB/s is logical traffic, not measured HBM bandwidth.
"""

import argparse
import itertools
import math
import os
import subprocess
import sys
from contextlib import contextmanager
from functools import partial
from types import ModuleType
from unittest import mock

import pandas as pd
import pytest
import torch

# Plain-script CI invocation must select this checkout, not another editable install.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import aiter
import aiter.ops.unified_attention as ua
from aiter import dtypes
from aiter.jit.utils.chip_info import (
    get_gfx,
    get_gfx_runtime,
    get_gfx_runtime_for_device,
)
from aiter.ops.paged_prefill_gfx1201 import (
    paged_prefill_gfx1201,
    paged_prefill_gfx1201_supported,
)
from aiter.ops.quant import per_tensor_quant
from aiter.test_common import benchmark, checkAllclose, run_perftest

PAGE, H, HKV, D = 64, 64, 4, 128
FP8_REL_ERR = {dtypes.bf16: 7.7e-2, dtypes.fp16: 7.7e-2}


def ref_paged_attn(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    query_lens: list[int],
    kv_lens: list[int],
    block_tables: torch.Tensor,
    scale: float,
    out_dtype: torch.dtype = torch.float32,
    sliding_window: int | None = None,
    soft_cap: float | None = None,
    sinks: torch.Tensor | None = None,
    q_descale: torch.Tensor | None = None,
    k_descale: torch.Tensor | None = None,
    v_descale: torch.Tensor | None = None,
    output_scale: torch.Tensor | None = None,
    causal: int = 1,
) -> torch.Tensor:
    num_seqs = len(query_lens)
    block_tables = block_tables.cpu().numpy()
    _, block_size, num_kv_heads, head_size = key_cache.shape
    v_head_size = value_cache.shape[-1]
    outputs: list[torch.Tensor] = []
    start_idx = 0
    query = query.to(torch.float32)
    key_cache = key_cache.to(torch.float32)
    value_cache = value_cache.to(torch.float32)
    if q_descale is not None:
        query = query * q_descale
    if k_descale is not None:
        key_cache = key_cache * k_descale
    if v_descale is not None:
        value_cache = value_cache * v_descale
    for i in range(num_seqs):
        query_len = query_lens[i]
        kv_len = kv_lens[i]
        q = query[start_idx : start_idx + query_len]
        q = q * scale
        num_kv_blocks = (kv_len + block_size - 1) // block_size
        block_indices = block_tables[i, :num_kv_blocks]
        k = key_cache[block_indices].reshape(-1, num_kv_heads, head_size)[:kv_len]
        v = value_cache[block_indices].reshape(-1, num_kv_heads, v_head_size)[:kv_len]
        if q.shape[1] != k.shape[1]:
            k = torch.repeat_interleave(k, q.shape[1] // k.shape[1], dim=1)
            v = torch.repeat_interleave(v, q.shape[1] // v.shape[1], dim=1)
        attn = torch.einsum("qhd,khd->hqk", q, k).float()
        empty_mask = torch.ones(query_len, kv_len, device=q.device)
        mask = torch.triu(empty_mask, diagonal=kv_len - query_len + 1).bool()
        if sliding_window is not None:
            sliding_window_mask = (
                torch.triu(
                    empty_mask, diagonal=kv_len - (query_len + sliding_window) + 1
                )
                .bool()
                .logical_not()
            )
            mask |= sliding_window_mask
        if soft_cap is not None and soft_cap > 0:
            attn = soft_cap * torch.tanh(attn / soft_cap)
        if causal:
            attn.masked_fill_(mask, float("-inf"))
        if sinks is not None:
            s_aux = sinks[:, None, None].repeat_interleave(attn.shape[-2], dim=-2)
            attn = torch.cat((attn, s_aux), dim=-1)
        attn = torch.softmax(attn, dim=-1).to(v.dtype)
        if sinks is not None:
            attn = attn[..., :-1]
        outputs.append(torch.einsum("hqk,khd->qhd", attn, v))
        start_idx += query_len
    out = torch.cat(outputs, dim=0)
    if output_scale is not None:
        out = out / output_scale
    return out.to(out_dtype)


def shuffle_kv_cache(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
):
    """
    Shuffle key and value cache layout for optimized memory access.

        layout: (num_lanes, num_elements_per_thread)
            gfx1250: (16, 8) for BF16 and FP8.
            gfx950: (16, 8) for BF16 and (16, 16) for FP8.

        WMMA/MFMA instruction shape:
            BF16: 16x16x32
            FP8: 16x16x64
    """
    dtype = key_cache.dtype
    assert value_cache.dtype == dtype
    assert dtype in (torch.bfloat16, dtypes.fp8)

    num_blocks, block_size, num_kv_heads, head_size = key_cache.shape
    num_blocks_v, block_size_v, num_kv_heads_v, head_size_v = value_cache.shape
    assert block_size >= 16
    assert num_blocks == num_blocks_v
    assert num_kv_heads == num_kv_heads_v
    assert head_size == head_size_v
    assert block_size == block_size_v

    k_width = 16 // key_cache.element_size()
    key_cache_shuffled = key_cache.view(
        -1, block_size, num_kv_heads, head_size
    ).permute(0, 2, 3, 1)
    key_cache_shuffled = key_cache_shuffled.view(
        -1,
        num_kv_heads,
        head_size // k_width,
        k_width,
        block_size,
    )
    key_cache_shuffled = key_cache_shuffled.permute(0, 1, 2, 4, 3).contiguous()

    value_cache_shuffled = value_cache.view(
        -1, block_size, num_kv_heads, head_size
    ).permute(0, 2, 1, 3)
    value_cache_shuffled = value_cache_shuffled.view(
        -1,
        num_kv_heads,
        block_size // k_width,
        k_width,
        head_size,
    )
    value_cache_shuffled = value_cache_shuffled.permute(0, 1, 2, 4, 3).contiguous()

    return key_cache_shuffled, value_cache_shuffled


def pack_kv_cache(key_cache, value_cache):
    """vLLM's ROCM_AITER_UNIFIED_ATTN layout: one [pages, kv_heads, PAGE, 2 * D]
    buffer with K and V in the two halves of the last dim, passed as strided
    [pages, PAGE, kv_heads, D] views."""
    head_size = key_cache.shape[-1]
    kv = torch.cat((key_cache.view(torch.uint8), value_cache.view(torch.uint8)), -1)
    kv = kv.transpose(1, 2).contiguous().view(key_cache.dtype)
    return kv[..., :head_size].transpose(1, 2), kv[..., head_size:].transpose(1, 2)


def pad_pages(cache):
    """The same linear pages one token row apart: a strided layout AOT does not build."""
    padded = cache.new_zeros(cache.shape[0], cache.shape[1] + 1, *cache.shape[2:])
    padded[:, : cache.shape[1]] = cache
    return padded[:, : cache.shape[1]]


LAYOUTS = ("linear", "vectorized", "packed")


def apply_layout(case, layout):
    """Rewrite the case's dense linear K/V pools into ``layout``."""
    if layout == "vectorized":
        case["k"], case["v"] = shuffle_kv_cache(case["k"], case["v"])
    elif layout == "packed":
        case["k"], case["v"] = pack_kv_cache(case["k"], case["v"])
    case["shuffled_kv_cache"] = layout == "vectorized"


def q8(x):
    return per_tensor_quant(x, quant_dtype=torch.float8_e4m3fn)


def make_case(
    query_lens,
    kv_lens,
    dtype,
    causal=True,
    seed=3,
    group=H // HKV,
    page=PAGE,
    head_size=D,
    hkv=HKV,
):
    heads = hkv * group
    g = torch.Generator(device="cuda").manual_seed(seed)
    pages = [max(0, (n + page - 1) // page) for n in kv_lens]
    n_pages = max(1, sum(pages))
    q, qs = q8(
        torch.randn(
            sum(query_lens),
            heads,
            head_size,
            device="cuda",
            dtype=dtypes.bf16,
            generator=g,
        )
    )
    k, ks = q8(
        torch.randn(
            n_pages,
            page,
            hkv,
            head_size,
            device="cuda",
            dtype=dtypes.bf16,
            generator=g,
        )
    )
    v, vs = q8(
        torch.randn(
            n_pages,
            page,
            hkv,
            head_size,
            device="cuda",
            dtype=dtypes.bf16,
            generator=g,
        )
    )
    perm = torch.randperm(
        n_pages, generator=torch.Generator().manual_seed(seed + 1)
    ).tolist()
    bt = torch.zeros(len(pages), max(1, max(pages)), device="cuda", dtype=torch.int32)
    offset = 0
    for i, count in enumerate(pages):
        bt[i, :count] = torch.tensor(
            perm[offset : offset + count], device="cuda", dtype=torch.int32
        )
        offset += count
    cu_q = torch.tensor(
        [0] + list(itertools.accumulate(query_lens)), device="cuda", dtype=torch.int32
    )
    return {
        "q": q,
        "k": k,
        "v": v,
        "out": torch.full(q.shape, float("nan"), device="cuda", dtype=dtype),
        "cu_seqlens_q": cu_q,
        "max_seqlen_q": max(query_lens),
        "seqused_k": torch.tensor(kv_lens, device="cuda", dtype=torch.int32),
        "max_seqlen_k": max(kv_lens),
        "softmax_scale": head_size**-0.5,
        "causal": causal,
        "window_size": (-1, -1),
        "block_table": bt,
        "softcap": 0,
        "q_descale": qs,
        "k_descale": ks,
        "v_descale": vs,
    }


def reference(case, query_lens, kv_lens):
    return ref_paged_attn(
        case["q"],
        case["k"],
        case["v"],
        query_lens,
        kv_lens,
        case["block_table"],
        case["softmax_scale"],
        q_descale=case["q_descale"],
        k_descale=case["k_descale"],
        v_descale=case["v_descale"],
        causal=case["causal"],
        sinks=case.get("sinks"),
        soft_cap=case["softcap"],
        sliding_window=(
            None if case["window_size"][0] < 0 else case["window_size"][0] + 1
        ),
    )


# Floor of the per-row bound, as a fraction of the batch-wide absmax. fp8 error in
# a near-zero row is dominated by the absolute scale of the other rows (shared
# descales, e4m3 rounding of P and V), so a bound relative to the row alone would
# reject correct output; a bound relative to the whole batch alone lets an entirely
# corrupted low-magnitude row pass. 1/16 keeps a zeroed 0.01 row in a batch of
# max 1 failing (bound 0.0048).
ROW_ATOL_FLOOR = 1 / 16


def row_atol(want, dtype=dtypes.bf16, floor=ROW_ATOL_FLOOR):
    """Per-row absolute tolerance, shape [rows, 1, ...] to broadcast over ``want``:
    FP8_REL_ERR * max(row absmax, floor * batch absmax). A row is one query token."""
    w = want.float().abs()
    if w.dim() < 2 or w.numel() == 0:
        return FP8_REL_ERR[dtype] * w.max().item() if w.numel() else 0.0
    row = w.reshape(w.shape[0], -1).amax(dim=1)
    bound = FP8_REL_ERR[dtype] * torch.maximum(row, floor * w.max())
    return bound.reshape((-1,) + (1,) * (w.dim() - 1))


def compare(want, got, atol, name):
    want, got = want.float(), got.float()
    if torch.is_tensor(atol):
        # NaN (unwritten or corrupt) fails the <= test.
        bad = ~((want - got).abs() <= atol)
        if bad.any():
            diff = (want - got).abs()
            finite = diff[~diff.isnan()]
            worst = finite.max().item() if finite.numel() else float("nan")
            rows = bad.reshape(bad.shape[0], -1).any(dim=1).nonzero().flatten()
            raise AssertionError(
                f"{name}: {bad.float().mean().item():.3%} elements exceed the per-row "
                f"atol; max abs err {worst}, {int(got.isnan().sum())} NaN of "
                f"{got.numel()}, first bad rows {rows[:8].tolist()}"
            )
        return 0.0
    err = checkAllclose(want, got, rtol=0, atol=atol, tol_err_ratio=0, msg=name)
    if err:
        diff = (want - got).abs()
        finite = diff[~diff.isnan()]
        worst = finite.max().item() if finite.numel() else float("nan")
        raise AssertionError(
            f"{name}: {err:.3%} elements exceed atol={atol}; max abs err {worst}, "
            f"{int(got.isnan().sum())} NaN of {got.numel()}"
        )
    return err


def measure(candidates, case, want, query_lens, kv_lens, atol=None):
    # Per-row output-dtype bound rather than an element-relative rtol.
    if atol is None:
        atol = row_atol(want, case["out"].dtype)
    heads = case["q"].shape[1]
    # Bottom-right-aligned causal: query i sees kv_len - q_len + i + 1 keys.
    pairs = sum(
        (
            sum(max(0, min(k, k - q + i + 1)) for i in range(q))
            if case["causal"]
            else q * k
        )
        for q, k in zip(query_lens, kv_lens)
    )
    head_size, hkv = case["q"].shape[-1], case["k"].shape[2]
    flops = 4 * heads * head_size * pairs
    nbytes = sum(query_lens) * heads * head_size * (1 + case["out"].element_size())
    nbytes += 2 * sum(kv_lens) * hkv * head_size
    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates.items():
        # An unwritten row must read as NaN, not as a previous candidate's output.
        case["out"].fill_(float("nan"))
        got = fn()
        err = compare(want, got, atol, name)
        _, us = run_perftest(fn, num_rotate_args=1)
        assert us > 0, f"{name}: empty timing"
        compare(want, got, atol, f"{name} after timing")
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


PREFILL_CASES = {
    "base": ([512, 256], [512, 256], 16),
    # Uniform short prefill exercises graph capture without host synchronization.
    "small_sq": ([64, 64], [2048, 2048], 16),
    # Ragged pure prefill: M=970 > (B-1)*S+1=961, so no row can have query length 1.
    "varlen": ([320, 300, 200, 150], [2048, 5000, 8192, 3000], 16),
    # Ragged causal prefill with partial KV pages.
    "varlen_causal": ([93, 80, 71, 60], [157, 100, 90, 70], 4),
    # Long group-2 paged prefill: 4096 KV tokens = 64 tiles > 48 selects the BM256
    # tile; group 2 is not a packed-BN64 group. Single sequence also passes the
    # causal no-decode proof, which the ragged rows cannot.
    "long_g2": ([256], [4096], 2),
    **{f"ragged_g{g}": ([93, 17, 41, 9], [157, 0, 70, 1], g) for g in (1, 2, 4, 8, 16)},
}


@benchmark()
def test_prefill(dtype, causal, kind, layout):
    query_lens, kv_lens, group = PREFILL_CASES[kind]
    case = make_case(query_lens, kv_lens, dtype, causal, group=group)
    if kind.startswith("ragged"):
        # Poison V past each row's valid tokens: stale tails and page-zero prefetches
        # must not reach PV. Out is a slice of a NaN canary buffer, so any write past
        # the last query row is detected.
        for row, n in enumerate(kv_lens):
            if n % PAGE:
                page = int(case["block_table"][row, n // PAGE])
                case["v"].view(torch.uint8)[page, n % PAGE :] = 0x7F
        total = sum(query_lens)
        storage = torch.full(
            (total + 128, *case["q"].shape[1:]),
            float("nan"),
            device="cuda",
            dtype=dtype,
        )
        case["out"] = storage[:total]
    # An empty-KV row has no softmax support; the kernel writes zeros there.
    want = torch.nan_to_num(reference(case, query_lens, kv_lens))
    apply_layout(case, layout)
    call = partial(ua.unified_attention, **case, backend="flydsl")
    ret = measure({"flydsl": call}, case, want, query_lens, kv_lens)
    if kind.startswith("ragged"):
        empty = query_lens[0], query_lens[0] + query_lens[1]
        assert torch.count_nonzero(case["out"][empty[0] : empty[1]]) == 0
        assert torch.isnan(storage[total:]).all(), "write past the last query row"
    if kind == "small_sq" and causal:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call()
        case["out"].fill_(float("nan"))
        graph.replay()
        compare(
            want,
            case["out"],
            row_atol(want, case["out"].dtype),
            "small-Sq graph",
        )
    return ret


# 16- and 32-token pages (vLLM ROCM_AITER_FA's cache) run on the packed body only,
# so these cases use group 8; 64 is the same body's control. Causal batches are
# uniform in query length (the no-decode proof); KV tails end mid-page. The
# empty-KV row is non-causal only (bottom-right causal needs kv >= q).
GEOMETRY_CASES = {
    "single": ([777], [2011]),
    "uniform": ([256, 256], [1000, 3001]),
    "empty_row": ([256, 64], [3001, 0]),
}
# Block-table entries past a row's pages: vLLM pads with -1 (or a sentinel);
# a table entry the kernel dereferences there faults rather than mis-reads.
TABLE_PADS = (-1, 2**30)


def poison_kv_tails(case, kv_lens):
    """Fill K and V past each row's last valid token in its last page with fp8 NaN bytes."""
    page = case["k"].shape[1]
    for row, n in enumerate(kv_lens):
        if n % page:
            pid = int(case["block_table"][row, n // page])
            for key in ("k", "v"):
                case[key].view(torch.uint8)[pid, n % page :] = 0x7F


@benchmark()
def test_geometry(dtype, causal, page, kind, layout):
    query_lens, kv_lens = GEOMETRY_CASES[kind]
    case = make_case(query_lens, kv_lens, dtype, causal, group=8, page=page)
    poison_kv_tails(case, kv_lens)
    # An empty-KV row has no softmax support; the kernel writes zeros there.
    want = torch.nan_to_num(reference(case, query_lens, kv_lens))
    # Four padding columns, so even the widest row has entries past its pages.
    table = case["block_table"]
    case["block_table"] = torch.zeros(
        table.shape[0], table.shape[1] + 4, device="cuda", dtype=torch.int32
    )
    case["block_table"][:, : table.shape[1]] = table
    for row, n in enumerate(kv_lens):
        case["block_table"][row, -(-n // page) :] = TABLE_PADS[row % len(TABLE_PADS)]
    apply_layout(case, layout)
    with spy_backends() as spies:
        ret = measure(
            {"flydsl": partial(ua.unified_attention, **case, backend="flydsl")},
            case,
            want,
            query_lens,
            kv_lens,
        )
    assert called(spies) == {"fmha"}, f"page={page}: ran {called(spies)}"
    return ret


_LAYER_GRAPH_CHECKED = set()


@benchmark()
def test_decode(dtype, depth, layout):
    query_lens = [1] * 8
    # Only the FlyDSL layout defines empty-KV output (zero); the Triton fallback gives NaN.
    empty_kv = 0 if layout == "vectorized" else 1
    kv_lens = [depth, max(1, depth // 2 + 3), depth, 65, depth, 1, depth, empty_kv]
    case = make_case(query_lens, kv_lens, dtype)
    want = reference(case, query_lens, kv_lens)
    apply_layout(case, layout)
    backend = "flydsl" if layout == "vectorized" else None
    name = "flydsl" if layout == "vectorized" else "triton_fallback"
    candidates = {name: partial(ua.unified_attention, **case, backend=backend)}
    ret = measure(candidates, case, want, query_lens, kv_lens)
    if layout == "vectorized":
        compare(torch.zeros_like(want[-1]), case["out"][-1], 0, "empty KV")
        # Layer-graph coverage depends on dtype only, so run it once per dtype.
        if dtype not in _LAYER_GRAPH_CHECKED:
            _LAYER_GRAPH_CHECKED.add(dtype)
            check_decode_routing(dtype)
            if pa_decode_route_live():
                check_decode_layer_graphs(dtype)
                check_decode_workspace_growth(dtype)
    if layout != "vectorized":
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            candidates[name]()
        case["out"].fill_(float("nan"))
        graph.replay()
        compare(
            want,
            case["out"],
            row_atol(want, case["out"].dtype),
            "decode graph",
        )
    return ret


def check_split_workspace_per_stream():
    """Split-KV launches on two streams of one device run concurrently, so each stream
    needs its own partials and arrival counters (cache keyed by device and stream)."""
    from aiter.ops.flydsl.kernels.fmha_gfx950_d64 import fp8_extend_gfx950 as ext

    # max_seqlen_q > 1 keeps the call off the decode kernels; the length-1 rows are
    # what split.
    query_lens = [1] * 7 + [2]
    kv_lens = [8192] * 8
    cases, wants = [], []
    # Only D64 reaches fp8_extend with full attention, and only a long full-attention
    # context is long enough to split.
    for seed in (11, 12):
        # fp8_extend serves only bf16 output, so this runs once, not per sweep dtype.
        case = make_case(query_lens, kv_lens, dtypes.bf16, seed=seed, head_size=64)
        wants.append(reference(case, query_lens, kv_lens))
        apply_layout(case, "linear")
        cases.append(case)
    _run_split_streams(ext, cases, wants)
    # "0" restores the decline of a batch that may hold length-1 rows.
    with mock.patch.dict(os.environ, {"AITER_FLYDSL_FP8_EXTEND_DECODE_ROWS": "0"}):
        try:
            ua.unified_attention(**cases[0], backend="flydsl")
        except RuntimeError as error:
            assert "does not support" in str(error), error
        else:
            raise AssertionError("decode rows off did not decline")


def _run_split_streams(ext, cases, wants):
    ext._split_bufs.clear()
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    torch.cuda.synchronize()
    # Warm-up compiles on one stream without concurrency; the race run follows.
    for case in cases:
        ua.unified_attention(**case, backend="flydsl")
    torch.cuda.synchronize()
    ext._split_bufs.clear()
    for _ in range(20):
        for case in cases:
            case["out"].fill_(float("nan"))
        for st, case in zip(streams, cases):
            st.wait_stream(torch.cuda.current_stream())
        # No synchronisation between the two launches.
        for st, case in zip(streams, cases):
            with torch.cuda.stream(st):
                for _ in range(8):
                    ua.unified_attention(**case, backend="flydsl")
        torch.cuda.synchronize()
        for i, (case, want) in enumerate(zip(cases, wants)):
            atol = row_atol(want, case["out"].dtype)
            compare(want, case["out"], atol, f"concurrent split-KV stream {i}")
    assert len(ext._split_bufs) == 2, (
        f"split workspace cache holds {len(ext._split_bufs)} entries, expected one "
        "per stream"
    )


def _kernels():
    # Imported lazily: the module needs FlyDSL, which main() gates on.
    from aiter.ops.flydsl import unified_attention_kernels

    return unified_attention_kernels


@contextmanager
def spy_backends():
    """Count calls into each decode backend: Triton, the fmha kernel (through its
    builder cache) and the pa_decode route. Numerics alone cannot tell them apart."""
    from aiter.ops.triton.attention import unified_attention as triton_ua

    kernels = _kernels()
    with (
        mock.patch.object(
            triton_ua, "unified_attention", wraps=triton_ua.unified_attention
        ) as triton,
        mock.patch.object(kernels, "_get_kernel", wraps=kernels._get_kernel) as fmha,
        mock.patch.object(
            kernels, "_route_pa_decode", wraps=kernels._route_pa_decode
        ) as pa_decode,
    ):
        yield {"triton": triton, "fmha": fmha, "pa_decode": pa_decode}


def pa_decode_route_live():
    """The pa_decode route is dormant until pa_decode exports SUPPORTS_FP8_QUERY;
    its graph and workspace checks skip, loudly, while it is."""
    if _kernels()._PA_DECODE_FP8_QUERY:
        return True
    aiter.logger.warning(
        "SKIPPED check_decode_layer_graphs and check_decode_workspace_growth: "
        "the pa_decode route is dormant (pa_decode.SUPPORTS_FP8_QUERY is unset)"
    )
    return False


def called(spies):
    return {name for name, spy in spies.items() if spy.call_count}


def decode_case(
    query_lens, kv_lens, dtype, causal, layout, group=H // HKV, with_reference=True
):
    case = make_case(query_lens, kv_lens, dtype, causal=causal, group=group)
    want = reference(case, query_lens, kv_lens) if with_reference else None
    apply_layout(case, layout)
    return case, want


def check_decode_routing(dtype):
    """Decode routing, asserted on which backend ran: Triton for auto causal
    decode, pa_decode on a shuffled cache when it takes FP8 queries, else the
    fmha kernel (non-causal and forced causal)."""
    kernels = _kernels()
    query_lens, kv_lens = [1] * 4, [64, 777, 1024, 129]

    def expected(causal, backend, layout, env):
        if backend is None and causal and env != "1":
            return "triton"
        if kernels._PA_DECODE_FP8_QUERY and layout == "vectorized" and env != "0":
            return "pa_decode"
        return "fmha"

    # G2 is not a packed-BN64 group, so it runs the default fmha body.
    for group, env in itertools.product((H // HKV, 2), (None, "1")):
        for causal, backend, layout in itertools.product(
            (True, False), (None, "flydsl"), LAYOUTS
        ):
            if group == 2 and env == "1":
                continue
            want_backend = expected(causal, backend, layout, env)
            case, want = decode_case(query_lens, kv_lens, dtype, causal, layout, group)
            environ = {} if env is None else {"AITER_UNIFIED_ATTN_PA_DECODE": env}
            with mock.patch.dict(os.environ, environ):
                if env is None:
                    os.environ.pop("AITER_UNIFIED_ATTN_PA_DECODE", None)
                with spy_backends() as spies:
                    ua.unified_attention(**case, backend=backend)
            label = (
                f"decode routing G{group} causal={causal} backend={backend} "
                f"{layout} env={env}"
            )
            assert called(spies) == {
                want_backend
            }, f"{label}: ran {called(spies)}, expected {want_backend}"
            compare(want, case["out"], row_atol(want, dtype), label)

    # With the pa_decode route live, decode it declines must still reach fmha: linear
    # cache and AITER_UNIFIED_ATTN_PA_DECODE=0 on a shuffled cache.
    for layout, env in (("linear", None), ("vectorized", "0")):
        case, want = decode_case(query_lens, kv_lens, dtype, False, layout)
        environ = {} if env is None else {"AITER_UNIFIED_ATTN_PA_DECODE": env}
        with (
            mock.patch.dict(os.environ, environ),
            mock.patch.object(kernels, "_PA_DECODE_FP8_QUERY", True),
            spy_backends() as spies,
        ):
            ua.unified_attention(**case, backend=None)
        assert called(spies) == {"fmha"}, f"flag set, {layout}, env={env}: {spies}"
        compare(
            want,
            case["out"],
            row_atol(want, dtype),
            f"decode fallthrough with flag set {layout} env={env}",
        )

    # Under FLYDSL_RUNTIME_RUN_ONLY only the AOT-built packed Hkv=4 decode keys serve,
    # on the dense and the vLLM K|V-packed linear layouts; any other decode shape or
    # strides decline instead of compiling.
    run_only = mock.patch.object(kernels, "_flydsl_runtime", mock.Mock(run_only=True))
    for group, layout, serves in (
        (H // HKV, "linear", True),
        (H // HKV, "packed", True),
        (H // HKV, "padded", False),
        (2, "linear", False),
    ):
        case, want = decode_case(
            query_lens,
            kv_lens,
            dtype,
            False,
            "packed" if layout == "packed" else "linear",
            group,
        )
        if layout == "padded":
            case["k"], case["v"] = pad_pages(case["k"]), pad_pages(case["v"])
        label = f"run-only decode G{group} {layout}"
        with run_only, spy_backends() as spies:
            if serves:
                ua.unified_attention(**case, backend="flydsl")
                assert called(spies) == {"fmha"}, f"{label}: ran {called(spies)}"
                compare(
                    want,
                    case["out"],
                    row_atol(want, dtype),
                    label,
                )
            else:
                try:
                    ua.unified_attention(**case, backend="flydsl")
                except RuntimeError as error:
                    assert "does not support this configuration" in str(error)
                else:
                    raise AssertionError(f"{label} did not decline")
                assert not called(spies), label


# Muse (per rank): TEP4 runs 32 q / 4 KV heads, TP8 16 / 2, both GQA 8 at head 64,
# fp8 e4m3 per-tensor KV and bf16 out. Window (2047, 0) is a sliding layer, None a
# full-attention layer.
MUSE_SCALE = 64**-0.5 * 5.4730064863875
MUSE_HEADS = ((32, 4), (16, 2))
MUSE_WINDOW = (2047, 0)
DECLINE = "does not support"
# Decode rows (length 1) beside prefill/extend rows; the 8192-token rows are deep
# enough to split over KV.
FP8_EXTEND_KINDS = {
    "prefill": ([1100, 700], [1100, 700]),
    "extend": ([256, 128], [3000, 2500]),
    "mixed": (
        [1] * 8 + [64, 200],
        [8192, 3000, 5000, 2500, 8192, 4100, 6000, 2200, 1000, 4000],
    ),
    "decode": ([1] * 8, [2600, 1000, 4000, 65, 3000, 1, 2200, 500]),
}


def muse_case(
    query_lens,
    kv_lens,
    heads=MUSE_HEADS[0],
    page=16,
    head_size=64,
    window=None,
    layout="packed",
    dtype=dtypes.bf16,
    seed=3,
    softmax_scale=MUSE_SCALE,
):
    """A Muse-shaped call (K|V-packed 16-token pages as vLLM builds them, or dense
    linear pages) and its reference output."""
    hq, hkv = heads
    case = make_case(
        query_lens,
        kv_lens,
        dtype,
        group=hq // hkv,
        page=page,
        head_size=head_size,
        hkv=hkv,
        seed=seed,
    )
    case["softmax_scale"] = softmax_scale
    case["window_size"] = window or (-1, -1)
    want = reference(case, query_lens, kv_lens)
    apply_layout(case, layout)
    return case, want


def check_close(want, got, label):
    atol = row_atol(want, dtypes.bf16)
    compare(want, got, atol, label)


def declines(call, label):
    """True when a forced flydsl call declines; a call that runs is a failure."""
    try:
        call()
    except RuntimeError as error:
        assert DECLINE in str(error), f"{label}: {error}"
    else:
        raise AssertionError(f"{label}: forced flydsl call did not decline")


def run_fp8_extend(heads, head_size, window, kind, page, layout, backend):
    query_lens, kv_lens = FP8_EXTEND_KINDS[kind]
    case, want = muse_case(
        query_lens, kv_lens, heads, page, head_size, window, layout=layout
    )
    call = partial(ua.unified_attention, **case, backend=backend)
    return measure({backend or "auto": call}, case, want, query_lens, kv_lens)


@benchmark()
def test_fp8_extend(heads, head_size, window, kind, page, layout, backend):
    return run_fp8_extend(heads, head_size, window, kind, page, layout, backend)


@benchmark()
def test_fp8_extend_exp_free(heads, head_size, window, kind, page, layout, backend):
    """Exp-free softmax variant against the same reference and tolerance. The env var
    is read per call (gate and launch), so set it around the call; it also routes the
    call off the AOT-enrolled path onto the JIT one."""
    key = "AITER_FLYDSL_FP8_EXTEND_EXP_FREE"
    saved = os.environ.get(key)
    os.environ[key] = "1"
    try:
        return run_fp8_extend(heads, head_size, window, kind, page, layout, backend)
    finally:
        if saved is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = saved


def fp8_extend_exp_free_sweep():
    """D64 and D128, one prefill and one extend/mixed shape each, full and windowed."""
    h = MUSE_HEADS[0]
    return [
        (h, 64, None, "prefill", 16, "packed", "flydsl"),
        (h, 64, MUSE_WINDOW, "mixed", 16, "packed", "flydsl"),
        (h, 64, None, "extend", 16, "packed", "flydsl"),
        (h, 128, MUSE_WINDOW, "extend", 16, "packed", "flydsl"),
        (h, 128, MUSE_WINDOW, "mixed", 64, "linear", "flydsl"),
    ]


def fp8_extend_sweep():
    """(heads, head_size, window, kind, page, layout, backend) rows: both Muse head
    configs, full and windowed, on vLLM's 16-token K|V-packed pages; 64-token dense
    pages and a windowed D128 as controls. Pure decode is not an fp8_extend call:
    it runs the auto route (Triton). One auto row covers a mixed batch."""
    rows = []
    for heads, window, kind in itertools.product(
        MUSE_HEADS, (None, MUSE_WINDOW), FP8_EXTEND_KINDS
    ):
        backend = None if kind == "decode" else "flydsl"
        rows.append((heads, 64, window, kind, 16, "packed", backend))
    for window, kind in itertools.product((None, MUSE_WINDOW), ("extend", "mixed")):
        rows.append((MUSE_HEADS[0], 64, window, kind, 64, "linear", "flydsl"))
    for kind, (page, layout) in itertools.product(
        ("extend", "mixed"), ((16, "packed"), (64, "linear"))
    ):
        rows.append((MUSE_HEADS[0], 128, MUSE_WINDOW, kind, page, layout, "flydsl"))
    rows.append((MUSE_HEADS[0], 64, MUSE_WINDOW, "mixed", 16, "packed", None))
    return rows


def check_fp8_extend_declines():
    """Calls the fp8_extend gate must refuse raise "does not support" under a forced
    flydsl call. Each case differs from an accepted control in one attribute."""
    query_lens, kv_lens = FP8_EXTEND_KINDS["mixed"]
    control, _ = muse_case(query_lens, kv_lens, window=MUSE_WINDOW)
    ua.unified_attention(**control, backend="flydsl")

    def forced(case):
        return partial(ua.unified_attention, **case, backend="flydsl")

    bf16_kv = dict(
        control, k=control["k"].to(dtypes.bf16), v=control["v"].to(dtypes.bf16)
    )
    declines(forced(bf16_kv), "non-fp8 KV")
    fp16_out = dict(control, out=torch.empty_like(control["out"], dtype=dtypes.fp16))
    declines(forced(fp16_out), "fp16 out")
    odd_page, _ = muse_case(query_lens, kv_lens, page=24, layout="linear")
    declines(forced(odd_page), "24-token pages")
    decode_only, _ = muse_case(*FP8_EXTEND_KINDS["decode"])
    declines(forced(decode_only), "pure decode")
    with mock.patch.dict(os.environ, {"AITER_FLYDSL_FP8_EXTEND_DECODE_ROWS": "0"}):
        declines(
            forced(control), "decode rows with AITER_FLYDSL_FP8_EXTEND_DECODE_ROWS=0"
        )


def check_fp8_extend_empty_query():
    """An empty D64 shard (no query tokens, one sequence, zero length bounds, a [1, 0]
    block table) passes the gate; the launcher must return before its page-id
    prologue reads entry 0 of the empty table."""
    control, _ = muse_case(*FP8_EXTEND_KINDS["mixed"], window=MUSE_WINDOW)
    q = control["q"][:0]
    empty = dict(
        control,
        q=q,
        out=control["out"][:0],
        cu_seqlens_q=torch.zeros(2, device="cuda", dtype=torch.int32),
        max_seqlen_q=0,
        seqused_k=torch.zeros(1, device="cuda", dtype=torch.int32),
        max_seqlen_k=0,
        block_table=torch.zeros(1, 0, device="cuda", dtype=torch.int32),
    )
    ua.unified_attention(**empty, backend="flydsl")
    torch.cuda.synchronize()


def check_fp8_extend_loose_k_bound():
    """A max_seqlen_k below the longest row (a loose caller bound, or a graph replayed
    on longer contexts) must neither strand the split merge nor leave the arrival
    counters non-zero for the next call on the stream."""
    from aiter.ops.flydsl.kernels.fmha_gfx950_d64 import fp8_extend_gfx950 as ext

    # The 65536-token row is a length-1 row, so it splits over KV from the bound.
    query_lens = [1] * 7 + [64]
    kv_lens = [65536, 3000, 4096, 5000, 2500, 8000, 6000, 1000]
    case, want = muse_case(query_lens, kv_lens)
    # Compile first, then drop the workspace so the first call under test starts at
    # zero counters.
    ua.unified_attention(**case, backend="flydsl")
    torch.cuda.synchronize()
    ext._split_bufs.clear()
    # A bound of 4096 keys is one split (no split path); 8192 is the shortest bound
    # that splits (two splits of 32 tiles), and rows of 65536 need 16.
    failures = []
    for label, bound in (
        ("max_seqlen_k=4096", 4096),
        ("max_seqlen_k=8192", 8192),
        ("normal call after", 65536),
    ):
        case["out"].fill_(float("nan"))
        ua.unified_attention(**dict(case, max_seqlen_k=bound), backend="flydsl")
        torch.cuda.synchronize()
        # The kernel re-arms every counter it uses, so all are zero between calls.
        stale = int(next(iter(ext._split_bufs.values()))[0].count_nonzero())
        if stale:
            failures.append(f"loose-bound {label}: {stale} counters left non-zero")
        try:
            check_close(want, case["out"], f"loose-bound {label}")
        except AssertionError as error:
            failures.append(str(error))
    assert not failures, "; ".join(failures)


def check_fp8_extend_causal_split_keyless():
    """Causal split-KV D128 at scale 128**-0.5: a short extend whose causal KV ends
    one key past a 64-key boundary leaves its early rows with no key in the later
    split. Such a partial must merge as an empty split, not as NaN. The Muse scale
    (~0.68) hides the defect, so this case uses the plain head-size scale."""
    query_lens = [16] * 8
    failures = []
    for kv_short in (65, 70):
        kv_lens = [16447, 1000, 2000, 3000, kv_short, 513, 4000, 5000]
        for page, layout in ((16, "packed"), (64, "linear")):
            case, want = muse_case(
                query_lens,
                kv_lens,
                page=page,
                head_size=128,
                layout=layout,
                softmax_scale=128**-0.5,
            )
            case["out"].fill_(float("nan"))
            ua.unified_attention(**case, backend="flydsl")
            try:
                check_close(want, case["out"], f"keyless split kv={kv_short} {layout}")
            except AssertionError as error:
                failures.append(str(error))
    assert not failures, "; ".join(failures)


def check_fp8_extend_odd_subpages():
    """Pages of an odd number (> 1) of 16-row blocks: forced flydsl declines, and the
    auto route matches the reference."""
    query_lens, kv_lens = [128, 64], [2500, 1000]
    failures = []
    for layout in ("packed", "linear"):
        case, want = muse_case(query_lens, kv_lens, page=48, layout=layout)
        auto = dict(case, out=torch.full_like(case["out"], float("nan")))
        ua.unified_attention(**auto, backend=None)
        try:
            check_close(want, auto["out"], f"48-token pages {layout} auto")
        except AssertionError as error:
            failures.append(str(error))
        try:
            ua.unified_attention(**case, backend="flydsl")
        except RuntimeError as error:
            assert DECLINE in str(error), error
        else:
            diff = (want - case["out"].float()).abs()
            failures.append(
                f"48-token pages {layout}: forced flydsl served them, max abs err "
                f"{diff.nan_to_num(nan=float('inf')).max().item()}"
            )
    assert not failures, "; ".join(failures)


def check_fp8_extend_auto_route():
    """A Muse mixed batch on the auto route runs fp8_extend; with decode rows
    switched off it goes to Triton."""
    kernels = _kernels()
    query_lens, kv_lens = [1] * 4 + [64, 200], [8192, 3000, 5000, 2500, 1000, 4000]
    # Exactly the call the router cannot rule out decode rows for.
    assert sum(query_lens) <= (len(query_lens) - 1) * max(query_lens) + 1
    failures = []
    for env, want_ran in (("1", "fp8_extend"), ("0", "triton")):
        case, want = muse_case(query_lens, kv_lens, window=MUSE_WINDOW)
        with (
            mock.patch.dict(os.environ, {"AITER_FLYDSL_FP8_EXTEND_DECODE_ROWS": env}),
            mock.patch.object(
                kernels, "flydsl_fp8_extend", wraps=kernels.flydsl_fp8_extend
            ) as extend,
            spy_backends() as spies,
        ):
            ua.unified_attention(**case, backend=None)
        spies["fp8_extend"] = extend
        label = f"auto route, DECODE_ROWS={env}"
        if called(spies) != {want_ran}:
            failures.append(f"{label}: ran {called(spies)}, expected {want_ran}")
            continue
        check_close(want, case["out"], label)
    assert not failures, "; ".join(failures)


def check_fp8_extend_d128_window_auto_route():
    """D128 with a sliding window is an fp8_extend call, so auto routing does not
    veto it with the packed-BN64 workgroup estimate (which models the fmha launch):
    the mixed batch below launches 108 packed workgroups, under the 2-per-CU floor.
    D128 full attention keeps that policy and stays on Triton."""
    kernels = _kernels()
    query_lens, kv_lens = FP8_EXTEND_KINDS["mixed"]
    failures = []
    for window, want_ran in ((MUSE_WINDOW, "fp8_extend"), (None, "triton")):
        # Full attention at D128: the same shape has decode rows, which the D128
        # gate declines, so use a prefill-only one that is under-filled instead.
        lens = (query_lens, kv_lens) if window else ([200, 64], [3000, 2500])
        case, want = muse_case(*lens, head_size=128, window=window)
        label = f"D128 auto route, window={window}"
        with (
            mock.patch.object(
                kernels, "flydsl_fp8_extend", wraps=kernels.flydsl_fp8_extend
            ) as extend,
            spy_backends() as spies,
        ):
            ua.unified_attention(**case, backend=None)
        spies["fp8_extend"] = extend
        if called(spies) != {want_ran}:
            failures.append(f"{label}: ran {called(spies)}, expected {want_ran}")
            continue
        check_close(want, case["out"], label)
    assert not failures, "; ".join(failures)


def check_fp8_extend_graph_capture():
    """The split workspace allocated while a graph is captured must be valid for an
    eager call before any replay, and for the replay."""
    from aiter.ops.flydsl.kernels.fmha_gfx950_d64 import fp8_extend_gfx950 as ext

    query_lens, kv_lens = [1] * 7 + [2], [8192] * 8
    case, want = muse_case(query_lens, kv_lens)
    ua.unified_attention(**case, backend="flydsl")
    torch.cuda.synchronize()
    # A fresh stream with no cached workspace: the capture allocates it.
    ext._split_bufs.clear()
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        ua.unified_attention(**case, backend="flydsl")
    # The capture only records the counters' zero fill; nothing has run yet.
    counters = next(iter(ext._split_bufs.values()))[0]
    assert counters.numel() > 1 and ext._split_bufs, "capture built no split workspace"
    stale = int(counters.count_nonzero())
    failures = []
    if stale:
        failures.append(f"{stale} arrival counters non-zero before any replay")
    with torch.cuda.stream(stream):
        case["out"].fill_(float("nan"))
        ua.unified_attention(**case, backend="flydsl")
    torch.cuda.synchronize()
    for label, run in (
        ("eager call after capture", None),
        ("replay", lambda: graph.replay()),
    ):
        if run is not None:
            case["out"].fill_(float("nan"))
            with torch.cuda.stream(stream):
                run()
            torch.cuda.synchronize()
        try:
            check_close(want, case["out"], f"graph capture: {label}")
        except AssertionError as error:
            failures.append(str(error))
    assert not failures, "; ".join(failures)


def check_triton_only_arg_routing(dtype):
    """Host-side routing of the Triton-only arguments; no kernel launches. The
    FlyDSL entry and Triton are mocked at their source modules because the wrapper
    imports both inside the function."""
    try:
        from aiter.ops.flydsl import unified_attention as fly_ua
    except ModuleNotFoundError as error:
        if error.name != "flydsl":
            raise
        fly_ua = ModuleType("aiter.ops.flydsl.unified_attention")
        fly_ua.unified_attention_flydsl = mock.Mock()
        flydsl_package = ModuleType("aiter.ops.flydsl")
        flydsl_package.unified_attention = fly_ua
        sys.modules["aiter.ops.flydsl"] = flydsl_package
        sys.modules["aiter.ops.flydsl.unified_attention"] = fly_ua
    from aiter.ops.triton.attention import unified_attention as triton_ua

    sentinel = object()
    case, _ = decode_case([5, 9], [64, 80], dtype, True, "linear", with_reference=False)
    gate = torch.empty(14, H * D, device=case["q"].device, dtype=dtype)
    rows = torch.arange(14, device=case["q"].device, dtype=torch.int32)
    unsupported = {
        "output_gate": gate,
        "output_rows": rows,
        "force_fp8_pv_on_fp4_kv_cache": True,
        "bidirectional_query_block": True,
    }

    def run(backend, **extra):
        with (
            mock.patch.object(fly_ua, "unified_attention_flydsl") as fly,
            mock.patch.object(
                triton_ua, "unified_attention", return_value=sentinel
            ) as triton,
        ):
            try:
                result = ua.unified_attention(**case, backend=backend, **extra)
            except RuntimeError as error:
                result = error
        return fly, triton, result

    for name, value in unsupported.items():
        fly, triton, result = run(None, **{name: value})
        assert not fly.called, f"{name}: auto routing called FlyDSL"
        assert result is sentinel and triton.call_count == 1, f"{name}: no Triton call"
        assert triton.call_args.kwargs[name] is value, f"{name}: not forwarded"

        fly, triton, result = run("flydsl", **{name: value})
        assert isinstance(result, RuntimeError) and name in str(result), (name, result)
        assert not fly.called and not triton.called, f"{name}: flydsl did not raise"

    # 14 query rows leave the device idle, so auto routing would send them to
    # Triton for occupancy; lift that rule to test only the flag.
    with mock.patch.object(ua, "_flydsl_fills_device", return_value=True):
        fly, triton, result = run(None, bidirectional_query_block=False)
    assert fly.called and not triton.called
    assert result is fly.return_value

    # equal_seqlen_q / attn_work reach Triton and do not change the FlyDSL decision.
    fly, triton, result = run(
        "triton", equal_seqlen_q=True, attn_work=123, output_rows=rows
    )
    assert result is sentinel and not fly.called
    assert triton.call_args.kwargs["equal_seqlen_q"] is True
    assert triton.call_args.kwargs["attn_work"] == 123
    fly, triton, result = run("triton", equal_seqlen_q=True, attn_work=123)
    assert triton.call_args.kwargs["equal_seqlen_q"] is True
    assert triton.call_args.kwargs["attn_work"] == 123
    fly, triton, result = run("triton")
    assert triton.call_args.kwargs["equal_seqlen_q"] is False
    assert triton.call_args.kwargs["attn_work"] is None


def test_bidirectional_query_block_flydsl_routing():
    check_triton_only_arg_routing(torch.bfloat16)


def check_noncausal_decline(dtype):
    """A non-causal call FlyDSL declines must raise before Triton, including under
    `python -O`, where Triton's old `assert causal` vanished and the call ran
    causally. Host-only: FlyDSL and Triton are mocked, no kernel launches."""
    from aiter.ops.flydsl import unified_attention as fly_ua
    from aiter.ops.triton.attention import unified_attention as triton_ua

    case, _ = decode_case(
        [5, 9], [64, 80], dtype, False, "linear", with_reference=False
    )
    with (
        mock.patch.object(fly_ua, "unified_attention_flydsl", return_value=None),
        mock.patch.object(triton_ua, "unified_attention") as triton,
    ):
        try:
            ua.unified_attention(**case, backend=None)
        except ValueError as error:
            assert "non-causal" in str(error), error
        else:
            raise AssertionError("declined non-causal call did not raise")
        assert not triton.called, "declined non-causal call reached Triton"

    if sys.flags.optimize:
        return
    # Same check with asserts stripped.
    here = os.path.dirname(os.path.abspath(__file__))
    name = str(dtype).split(".")[-1]
    code = (
        f"import sys; sys.path.insert(0, {here!r}); import torch\n"
        "import test_unified_attention as t\n"
        "assert sys.flags.optimize\n"
        f"t.check_noncausal_decline(getattr(torch, {name!r}))\n"
    )
    result = subprocess.run(
        [sys.executable, "-O", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]


def check_batch_limits(dtype):
    """Batch-chunk bucket edges and the causal / non-causal batch limits."""
    kernels = _kernels()
    bucket = kernels._bucket_batch_chunks
    # need = ceil((B + 1) / 64); 63 and 64 straddle the first crossing.
    for num_seqs, causal, want in (
        (1, True, 1),
        (63, True, 1),
        (64, True, 2),
        (127, True, 2),
        (128, True, 4),
        (511, True, 8),
        (512, True, None),
        (511, False, 8),
        (512, False, 16),
        (1023, False, 16),
        (1024, False, 32),
        (2047, False, 32),
        (2048, False, None),
    ):
        got = bucket(num_seqs, causal)
        assert (
            got == want
        ), f"bucket(B={num_seqs}, causal={causal}) = {got}, want {want}"

    def decode(num_seqs, causal, with_reference=True):
        kv_lens = [(1, 64, 70)[i % 3] for i in range(num_seqs)]
        return decode_case(
            [1] * num_seqs,
            kv_lens,
            dtype,
            causal,
            "linear",
            with_reference=with_reference,
        )

    # Causal B=512 has no packed kernel and declines. Triton serves it once FlyDSL
    # decode is forced on (env=1 would otherwise send auto causal decode to FlyDSL).
    case, want = decode(512, True)
    try:
        ua.unified_attention(**case, backend="flydsl")
    except RuntimeError as error:
        assert "does not support this configuration" in str(error)
    else:
        raise AssertionError("causal B=512 did not decline")
    with (
        mock.patch.dict(os.environ, {"AITER_UNIFIED_ATTN_PA_DECODE": "1"}),
        spy_backends() as spies,
    ):
        ua.unified_attention(**case, backend=None)
    assert called(spies) == {"triton"}, f"causal B=512 auto: {called(spies)}"
    compare(
        want,
        case["out"],
        row_atol(want, dtype),
        "causal B=512 falls back to Triton",
    )
    # Non-causal has no fallback, so B=2048 raises rather than declines.
    case, _ = decode(2048, False, with_reference=False)
    for backend in (None, "flydsl"):
        try:
            ua.unified_attention(**case, backend=backend)
        except ValueError as error:
            assert "non-causal batches are limited" in str(error)
        else:
            raise AssertionError(f"non-causal B=2048 did not raise ({backend})")

    # The largest batch each limit admits.
    for num_seqs, causal in ((511, True), (512, False), (2047, False)):
        case, want = decode(num_seqs, causal)
        ua.unified_attention(**case, backend="flydsl")
        compare(
            want,
            case["out"],
            row_atol(want, dtype),
            f"batch limit B={num_seqs} causal={causal}",
        )


def check_strided_kv_gate(dtype):
    """Which linear K/V strides FlyDSL addresses: the dense layout (the AOT keys),
    vLLM's K|V-packed page, and nothing whose head tile leaves its page."""
    kernels = _kernels()
    case, _ = decode_case([5, 9], [64, 80], dtype, True, "linear", with_reference=False)
    k, v = case["k"], case["v"]
    strides = partial(kernels._linear_kv_strides, num_kv_heads=HKV, head_size=D)
    assert strides(k, v) is None
    # One KV head never steps the head stride, so an expanded head axis keeps the dense key.
    one = torch.zeros(k.shape[0], PAGE, D, device=k.device, dtype=k.dtype)
    for head_stride in (0, D, 7):
        view = one.as_strided((k.shape[0], PAGE, 1, D), (PAGE * D, D, head_stride, 1))
        assert kernels._linear_kv_strides(view, view, 1, D) is None, head_stride
    pk, pv = pack_kv_cache(k, v)
    assert strides(pk, pv) == (HKV * PAGE * 2 * D, 2 * D, PAGE * 2 * D)
    # K and V share one set of compile-time strides.
    assert strides(pk, v) is False
    # A head stride that is not a 16-byte multiple.
    wide = torch.zeros(k.shape[0], PAGE, HKV, D + 8, device=k.device, dtype=k.dtype)
    assert strides(wide[..., :D], wide[..., :D]) is False
    # Head-major across pages (vLLM's LHBNC): a head's tile lies pages apart.
    kv = torch.zeros(HKV, k.shape[0], PAGE, 2 * D, device=k.device, dtype=k.dtype)
    hk, hv = (kv[..., :D].permute(1, 2, 0, 3), kv[..., D:].permute(1, 2, 0, 3))
    assert strides(hk, hv) is False
    try:
        ua.unified_attention(**dict(case, k=hk, v=hv), backend="flydsl")
    except RuntimeError as error:
        assert "does not support this configuration" in str(error)
    else:
        raise AssertionError("head-major KV did not decline")


def check_subpage_gate(dtype):
    """16-token pages reach FlyDSL with vLLM ROCM_AITER_FA's inputs
    (descales broadcast to [num_seqs, num_kv_heads] with expand) and decline what
    the packed sub-page path cannot run."""
    kernels = _kernels()
    query_lens, kv_lens = [256, 256], [1000, 3001]

    def run(case, backend=None):
        case["out"].fill_(float("nan"))
        with spy_backends() as spies:
            ua.unified_attention(**case, backend=backend)
        return called(spies)

    case = make_case(query_lens, kv_lens, dtype, group=8, page=16)
    want = reference(case, query_lens, kv_lens)
    apply_layout(case, "packed")
    atol = row_atol(want, dtype)
    seqs = len(query_lens)
    wide = dict(
        case,
        k_descale=case["k_descale"].reshape(1, 1).expand(seqs, HKV),
        v_descale=case["v_descale"].reshape(1, 1).expand(seqs, HKV),
    )
    assert run(wide, "flydsl") == {"fmha"}
    compare(want, wide["out"], atol, "broadcast descales")
    # One sequence and one KV head: a [1, 1] descale must reach the kernel as [1].
    unit = torch.ones(1, device="cuda").reshape(1, 1)
    assert kernels._as_1d_descale(unit.expand(1, 1)).shape == (1,)
    # One sequence: expand keeps the size-1 axis's nonzero stride.
    one = make_case([777], [2011], dtype, group=8, page=16)
    one_want = reference(one, [777], [2011])
    apply_layout(one, "packed")
    one.update(
        k_descale=one["k_descale"].reshape(1, 1).expand(1, HKV),
        v_descale=one["v_descale"].reshape(1, 1).expand(1, HKV),
    )
    assert run(one, "flydsl") == {"fmha"}
    compare(
        one_want,
        one["out"],
        row_atol(one_want, dtype),
        "broadcast descales, one sequence",
    )

    def declines(case, label):
        try:
            run(case, "flydsl")
        except RuntimeError as error:
            assert "does not support this configuration" in str(error), label
        else:
            raise AssertionError(f"{label} did not decline")

    per_head = dict(case, k_descale=case["k_descale"].reshape(1, 1).repeat(seqs, HKV))
    declines(per_head, "per-head k descale")
    g2 = make_case(query_lens, kv_lens, dtype, group=2, page=16)
    declines(g2, "16-token pages off the packed body")

    # Under FLYDSL_RUNTIME_RUN_ONLY only the AOT-built sub-page keys serve: causal,
    # vLLM's K|V-packed strides, (Hkv, group) in _AOT_SUBPAGE_HEADS.
    assert (HKV, 8) in kernels._AOT_SUBPAGE_HEADS
    run_only = mock.patch.object(kernels, "_flydsl_runtime", mock.Mock(run_only=True))
    dense = make_case(query_lens, kv_lens, dtype, group=8, page=16)
    noncausal = make_case(query_lens, kv_lens, dtype, causal=False, group=8, page=16)
    apply_layout(noncausal, "packed")
    with run_only:
        assert run(case, "flydsl") == {"fmha"}
        compare(want, case["out"], atol, "run-only 16-token K|V-packed")
        declines(dense, "run-only 16-token dense")
        declines(noncausal, "run-only non-causal 16-token")


def check_auto_occupancy_guard(dtype):
    """Auto causal prefill below two FlyDSL workgroups per CU runs Triton; a device
    it fills and forced FlyDSL run the fmha kernel."""
    query_lens, kv_lens = [64, 64], [2048, 2048]
    case, want = decode_case(query_lens, kv_lens, dtype, True, "packed")
    atol = row_atol(want, dtype)
    # The launched grid, idle compact slots included.
    wgs = _kernels().packed_bn64_workgroups(sum(query_lens), H, HKV, len(query_lens))
    assert wgs == HKV * (sum(query_lens) // (128 // (H // HKV)) + len(query_lens))
    for num_cu, backend, ran in (
        (wgs, None, "triton"),
        (wgs // 2, None, "fmha"),
        (wgs, "flydsl", "fmha"),
    ):
        case["out"].fill_(float("nan"))
        with (
            mock.patch.object(ua, "_device_info", return_value=("gfx950", num_cu)),
            spy_backends() as spies,
        ):
            ua.unified_attention(**case, backend=backend)
        label = f"occupancy guard {wgs} WGs on {num_cu} CUs backend={backend}"
        assert called(spies) == {ran}, f"{label}: ran {called(spies)}, expected {ran}"
        compare(want, case["out"], atol, label)


def check_auto_precheck(dtype):
    """Auto routing skips FlyDSL's entry point on another arch and on a causal batch
    that may hold a length-1 query row; forced FlyDSL is not pre-checked."""
    from aiter.ops.flydsl import unified_attention as flydsl_entry

    for label, query_lens, arch, backend, ran in (
        ("gfx942 prefill", [256, 256], "gfx942", None, "triton"),
        # 256 rows over 2 sequences of at most 255 may be 255 + 1.
        ("possible decode row", [255, 1], "gfx950", None, "triton"),
        ("forced possible decode row", [255, 1], "gfx950", "flydsl", None),
    ):
        kv_lens = [1024] * len(query_lens)
        case, want = decode_case(query_lens, kv_lens, dtype, True, "packed")
        case["out"].fill_(float("nan"))
        with (
            mock.patch.object(ua, "_device_info", return_value=(arch, 256)),
            mock.patch.object(
                flydsl_entry,
                "unified_attention_flydsl",
                wraps=flydsl_entry.unified_attention_flydsl,
            ) as entry,
            spy_backends() as spies,
        ):
            try:
                ua.unified_attention(**case, backend=backend)
            except RuntimeError as error:
                # FlyDSL's own gate declines a possible decode row.
                assert ran is None and "does not support" in str(error), (label, error)
            else:
                assert ran is not None, f"{label}: forced FlyDSL did not decline"
        if ran is None:
            assert entry.call_count == 1, f"{label}: entry called {entry.call_count}x"
            continue
        assert not entry.called, f"{label}: reached the FlyDSL entry point"
        assert called(spies) == {ran}, f"{label}: ran {called(spies)}, expected {ran}"
        compare(want, case["out"], row_atol(want, dtype), label)


def check_bucket_crossings(dtype):
    """Prefill at batch sizes on both sides of each batch_chunks bucket edge. Causal
    batches are uniform (the no-decode proof rejects a ragged one, which has fewer
    rows than (B - 1) * S + 1); non-causal ones are ragged with zero-length query
    sequences, which exercise the compact-slot scan."""
    for num_seqs in (63, 64, 128):
        for causal in (True, False):
            if causal:
                query_lens = [2] * num_seqs
            else:
                query_lens = [(3, 0, 2, 1)[i % 4] for i in range(num_seqs)]
            kv_lens = [(70, 200, 5, 129)[i % 4] for i in range(num_seqs)]
            case = make_case(query_lens, kv_lens, dtype, causal=causal)
            want = reference(case, query_lens, kv_lens)
            atol = row_atol(want, dtype)
            for layout in LAYOUTS:
                got = dict(case, out=torch.full_like(case["out"], float("nan")))
                apply_layout(got, layout)
                ua.unified_attention(**got, backend="flydsl")
                compare(
                    want,
                    got["out"],
                    atol,
                    f"bucket crossing B={num_seqs} causal={causal} {layout}",
                )


def check_uniform_capture_ragged_replay(dtype, kv_lens=(300, 777, 100, 2048)):
    """A graph captured on a uniform batch compiles the interleaved (rank-major)
    q-block order. The kernel re-checks uniformity on the device, so replaying the
    graph with a ragged cu_seqlens_q of the same total must stay correct. A context
    of 128 tiles or more is deep enough for the router to split over KV outside a
    capture; the capture must keep the single-pass body, whose split workspace and
    combine grid would be bound to the captured max_seqlen_q."""
    capture_lens, replay_lens = [32] * 4, [64, 16, 32, 16]
    for layout in LAYOUTS:
        case = make_case(capture_lens, kv_lens, dtype, causal=True)
        linear = dict(case)  # the reference reads the linear pools
        apply_layout(case, layout)
        call = partial(ua.unified_attention, **case, backend="flydsl")
        with mock.patch.object(
            _kernels(), "_get_kernel", wraps=_kernels()._get_kernel
        ) as launchers:
            call()  # warm the kernel outside capture
        eager_splits = max(
            c.kwargs.get("num_kv_splits", 1) for c in launchers.call_args_list
        )
        graph = torch.cuda.CUDAGraph()
        with (
            mock.patch.object(
                _kernels(), "_get_kernel", wraps=_kernels()._get_kernel
            ) as launchers,
            torch.cuda.graph(graph),
        ):
            call()
        captured_splits = max(
            c.kwargs.get("num_kv_splits", 1) for c in launchers.call_args_list
        )
        # Only bf16 output splits; the deep context makes the eager call do so, so
        # that the capture guard is what keeps the graph single-pass.
        assert (eager_splits > 1) == (dtype == dtypes.bf16 and max(kv_lens) >= 8192)
        assert captured_splits == 1, f"capture launched {captured_splits} KV splits"
        for lens in (capture_lens, replay_lens):
            case["cu_seqlens_q"].copy_(
                torch.tensor(
                    [0, *itertools.accumulate(lens)], device="cuda", dtype=torch.int32
                )
            )
            case["out"].fill_(float("nan"))
            graph.replay()
            want = reference(linear, lens, kv_lens)
            compare(
                want,
                case["out"],
                row_atol(want, dtype),
                f"uniform capture, replay lens={lens} {layout}",
            )


def check_decode_layer_graphs(dtype):
    query_lens, capacity_lens = [1] * 3, [1024] * 3
    layers = [
        make_case(query_lens, capacity_lens, dtype, seed=seed) for seed in (7, 19)
    ]
    lengths = layers[0]["seqused_k"]
    table = layers[0]["block_table"]
    calls, linear_layers = [], []
    for layer in layers:
        layer["seqused_k"], layer["block_table"] = lengths, table
        linear_layers.append(dict(layer))
        layer["k"], layer["v"] = shuffle_kv_cache(layer["k"], layer["v"])
        layer["shuffled_kv_cache"] = True
        calls.append(partial(ua.unified_attention, **layer, backend="flydsl"))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for call in calls:
            call()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for call in calls:
            call()

    def replay_and_check(graph, cases, context_lengths, label):
        for case in cases:
            case["out"].fill_(float("nan"))
        graph.replay()
        for i, case in enumerate(cases):
            want = reference(case, query_lens, context_lengths)
            compare(
                want,
                case["out"],
                row_atol(want, case["out"].dtype),
                f"{label} layer {i}",
            )

    for context_lengths in ([65, 513, 0], [1024, 1, 257]):
        lengths.copy_(torch.tensor(context_lengths, device="cuda", dtype=torch.int32))
        table.copy_(table.roll(1, dims=1))
        replay_and_check(graph, linear_layers, context_lengths, "shared decode graph")

    # Each captured call's planner refresh must observe lengths changed between captures.
    second_lengths = torch.tensor([769, 129, 3], device="cuda", dtype=torch.int32)
    second_cases = [dict(case, seqused_k=second_lengths) for case in linear_layers]
    second_calls = [
        partial(
            ua.unified_attention,
            **dict(layer, seqused_k=second_lengths),
            backend="flydsl",
        )
        for layer in layers
    ]
    second_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(second_graph, stream=stream):
        for call in second_calls:
            call()
    replay_and_check(second_graph, second_cases, [769, 129, 3], "second decode graph")
    second_lengths.copy_(torch.tensor([0, 1024, 65], device="cuda", dtype=torch.int32))
    table.copy_(table.roll(2, dims=1))
    replay_and_check(second_graph, second_cases, [0, 1024, 65], "second decode replay")
    replay_and_check(graph, linear_layers, [1024, 1, 257], "first graph after second")

    second_graph.reset()
    with torch.cuda.graph(second_graph, stream=stream):
        for call in second_calls:
            call()
    replay_and_check(
        second_graph, second_cases, [0, 1024, 65], "recaptured decode graph"
    )


def check_decode_workspace_growth(dtype):
    from aiter.ops.flydsl import unified_attention_kernels as kernels

    buffers = ("work_info", "reduce_info", "exp_sums", "max_logits", "temporary_output")

    def pointers(workspace):
        return tuple(workspace[name].data_ptr() for name in buffers)

    def prepare(batch, depth=64):
        lengths = [depth] * batch
        linear = make_case([1] * batch, lengths, dtype)
        case = dict(linear)
        case["k"], case["v"] = shuffle_kv_cache(case["k"], case["v"])
        case["shuffled_kv_cache"] = True
        call = partial(ua.unified_attention, **case, backend="flydsl")
        return linear, call

    def check(case, label):
        lengths = case["seqused_k"].tolist()
        want = reference(case, [1] * len(lengths), lengths)
        compare(
            want,
            case["out"],
            row_atol(want, dtype),
            label,
        )

    def key_for(stream):
        return (torch.cuda.current_device(), stream.cuda_stream, HKV, H, D, dtype)

    eager_stream = torch.cuda.Stream()
    eager_stream.wait_stream(torch.cuda.current_stream())
    key = key_for(eager_stream)
    assert key not in kernels._PA_DECODE_WORKSPACES
    with torch.cuda.stream(eager_stream):
        high_water = 0
        # Cross each power-of-two boundary, then revisit smaller logical views.
        for batch in list(range(1, 34, 2)) + list(range(32, 0, -2)):
            case, call = prepare(batch)
            call()
            high_water = max(high_water, batch)
            state = kernels._PA_DECODE_WORKSPACES[key]
            assert sum(k == key for k in kernels._PA_DECODE_WORKSPACES) == 1
            assert state["current"]["captured"] is False
            assert state["pinned"] == []
            assert state["current"]["capacity"] == 1 << (high_water - 1).bit_length()
            check(case, f"eager workspace batch {batch}")
        workspace = state["current"]
        for depth in (513, 1024):
            case, call = prepare(3, depth)
            assert (
                kernels._pa_decode_num_partitions(
                    3, HKV, depth, kernels._num_cu(case["q"].device)
                )
                > 1
            )
            call()
            assert state["current"] is workspace and state["pinned"] == []
            check(case, f"partitioned workspace depth {depth}")
    eager_stream.synchronize()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    key = key_for(stream)
    assert key not in kernels._PA_DECODE_WORKSPACES
    with torch.cuda.stream(stream):
        small, small_call = prepare(3)
        small_call()
        state = kernels._PA_DECODE_WORKSPACES[key]
        first = state["current"]
        assert first["capacity"] == 4
        first_pointers = pointers(first)
        small_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(small_graph, stream=stream):
            small_call()
        assert first["captured"] is True and state["current"] is first

        medium, medium_call = prepare(17)
        medium_call()
        shared = state["current"]
        assert shared["capacity"] == 32
        assert len(state["pinned"]) == 1 and state["pinned"][0] is first
        assert pointers(first) == first_pointers
        small["seqused_k"].copy_(
            torch.tensor([0, 1, 63], device="cuda", dtype=torch.int32)
        )
        small_graph.replay()
        check(small, "small graph after growth")

        middle, middle_call = prepare(5)
        middle_call()
        medium_call()
        shared_pointers = pointers(shared)
        graphs = [(small_graph, small)]
        for case, call in ((middle, middle_call), (medium, medium_call)):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                call()
            graphs.append((graph, case))
            assert state["current"] is shared and pointers(shared) == shared_pointers
            assert shared["captured"] is True and len(state["pinned"]) == 1
        for iteration in range(2):
            for graph, case in reversed(graphs):
                batch = case["q"].shape[0]
                lengths = [(i * 17 + iteration * 7) % 65 for i in range(batch)]
                case["seqused_k"].copy_(
                    torch.tensor(lengths, device="cuda", dtype=torch.int32)
                )
                case["out"].fill_(float("nan"))
                graph.replay()
                check(case, f"shared workspace replay {batch}/{iteration}")

        large, large_call = prepare(33)
        large_call()
        current = state["current"]
        assert current["capacity"] == 64 and current["captured"] is False
        assert len(state["pinned"]) == 2
        assert state["pinned"][0] is first and state["pinned"][1] is shared
        assert pointers(first) == first_pointers and pointers(shared) == shared_pointers
        check(large, "eager growth to 64")
        for graph, case in graphs:
            case["seqused_k"].zero_()
            case["seqused_k"][-1] = 64
            case["out"].fill_(float("nan"))
            graph.replay()
            check(case, "older graph after second growth")

        # Explicit FlyDSL declines before any planner or workspace allocation.
        _cold, cold_call = prepare(65)
        current_pointers = pointers(current)
        cold_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cold_graph, stream=stream):
            try:
                cold_call()
            except RuntimeError as error:
                assert "does not support this configuration" in str(error)
            else:
                raise AssertionError("insufficient captured workspace did not decline")
        assert state["current"] is current and pointers(current) == current_pointers
        assert current["capacity"] == 64 and current["captured"] is False
        assert len(state["pinned"]) == 2
        assert key in kernels._PA_DECODE_COLD_CAPTURE_WARNED
    stream.synchronize()
    aiter.logger.info("PASS: decode workspace growth and retained graphs (%s)", dtype)


@benchmark()
def test_paged_addressing(pool_blocks, layout, page=PAGE):
    # Shuffling or packing temporarily holds both linear pools and their rewrite.
    required_bytes = (2 if layout == "linear" else 4) * pool_blocks * page * HKV * D
    free_bytes, _ = torch.cuda.mem_get_info()
    if required_bytes + 256 * 1024**2 > free_bytes:
        aiter.logger.warning(
            "paged addressing skipped: pool_blocks=%s layout=%s requires %s bytes plus 256 MiB; free=%s",
            pool_blocks,
            layout,
            required_bytes,
            free_bytes,
        )
        return {"gfx": get_gfx_runtime(), "skipped": "insufficient device memory"}
    # Sub-64 pages run on the packed body only (group 8); 250 ends mid-page.
    query_lens, kv_lens = [128], [256 if page == PAGE else 250]
    group = H // HKV if page == PAGE else 8
    original = make_case(query_lens, kv_lens, dtypes.bf16, group=group, page=page)
    want = reference(original, query_lens, kv_lens)
    count = original["k"].shape[0]
    case = dict(original, out=torch.empty_like(original["out"]))
    ids = [pool_blocks - 1 - i for i in range(count)]
    for key in ("k", "v"):
        pool = torch.zeros(
            pool_blocks, page, HKV, D, device="cuda", dtype=original[key].dtype
        )
        for logical, pid in enumerate(ids):
            pool[pid] = original[key][int(original["block_table"][0, logical])]
        case[key] = pool
    case["block_table"] = torch.tensor([ids], device="cuda", dtype=torch.int32)
    apply_layout(case, layout)
    candidates = {"reversed": partial(ua.unified_attention, **case, backend="flydsl")}
    ret = measure(candidates, case, want, query_lens, kv_lens, atol=0.055)
    return ret


def _make_hip_paged_inputs(seqs, num_heads, page, layout, q_dtype, kv_dtype, seed=0):
    torch.manual_seed(seed)
    hq, hkv = num_heads
    qlens = [a for a, _ in seqs]
    klens = [b for _, b in seqs]
    pages = [math.ceil(k / page) for k in klens]
    total = sum(pages) + 2
    perm = torch.randperm(total, device="cuda").int()
    table = torch.zeros(len(seqs), max(pages), dtype=torch.int32, device="cuda")
    start = 0
    for s, n in enumerate(pages):
        table[s, :n] = perm[start : start + n]
        start += n

    def cache():
        if kv_dtype == torch.int8:
            x = torch.randint(
                -32, 32, (total, hkv, page, D), device="cuda", dtype=torch.int8
            )
        else:
            x = torch.randn(total, hkv, page, D, device="cuda", dtype=torch.bfloat16)
        if layout == "nhd":
            x = x.transpose(1, 2).contiguous().transpose(1, 2)
        return x.transpose(1, 2)  # [blocks, page, kv_heads, 128] view

    k, v = cache(), cache()
    if q_dtype == torch.int8:
        q = torch.randint(-32, 32, (sum(qlens), hq, D), device="cuda", dtype=torch.int8)
    else:
        q = torch.randn(sum(qlens), hq, D, device="cuda", dtype=torch.bfloat16)
    cu = torch.tensor([0] + qlens, dtype=torch.int32, device="cuda").cumsum(
        0, dtype=torch.int32
    )
    lens = torch.tensor(klens, dtype=torch.int32, device="cuda")
    return q, k, v, cu, lens, table, qlens, klens


@pytest.mark.skipif(
    torch.version.hip is None
    or not torch.cuda.is_available()
    or get_gfx_runtime_for_device() != "gfx1201",
    reason="gfx1201 HIP kernel",
)
class TestGfx1201PagedPrefill:
    @pytest.fixture
    def hip_call(self):
        q, k, v, cu, lens, table, qlens, klens = _make_hip_paged_inputs(
            [(3, 7)], (8, 2), 64, "nhd", torch.bfloat16, torch.bfloat16
        )
        return {
            "q": q,
            "k": k,
            "v": v,
            "out": torch.full_like(q, float("nan")),
            "cu_seqlens_q": cu,
            "max_seqlen_q": max(qlens),
            "seqused_k": lens,
            "max_seqlen_k": max(klens),
            "softmax_scale": D**-0.5,
            "causal": True,
            "window_size": (-1, -1),
            "block_table": table,
            "softcap": 0.0,
            "q_descale": None,
            "k_descale": None,
            "v_descale": None,
        }

    def test_positive_scale_forwarded(self, hip_call):
        hip_call["softmax_scale"] = 0.25
        q = hip_call["q"]
        hip_call["out"] = q.new_full(
            (q.size(1), q.size(0), D + 8), float("nan")
        ).transpose(0, 1)[..., :D]
        actual = ua.unified_attention(**hip_call, backend="hip")
        expected = ref_paged_attn(
            hip_call["q"],
            hip_call["k"],
            hip_call["v"],
            [3],
            [7],
            hip_call["block_table"],
            0.25,
            out_dtype=torch.bfloat16,
        )
        assert actual is hip_call["out"]
        torch.testing.assert_close(
            actual.float(), expected.float(), atol=1.5e-2, rtol=1e-2
        )

    @pytest.mark.parametrize(
        "name",
        [
            "q_scales",
            "alibi_slopes",
            "output_scale",
            "qq_bias",
            "sinks",
            "q_descale",
            "k_descale",
            "v_descale",
            "shuffled_kv_cache",
            "skip_reduce",
            "force_fp8_pv_on_fp4_kv_cache",
            "output_gate",
            "output_rows",
            "causal",
            "softcap",
            "int8_query",
            "int8_cache",
        ],
    )
    def test_explicit_hip_declines_extra(self, hip_call, name):
        if name in ("shuffled_kv_cache", "skip_reduce", "force_fp8_pv_on_fp4_kv_cache"):
            hip_call[name] = True
        elif name == "causal":
            hip_call[name] = False
        elif name == "softcap":
            hip_call[name] = 1.0
        elif name == "int8_query":
            hip_call["q"] = hip_call["q"].to(torch.int8)
        elif name == "int8_cache":
            hip_call["k"], hip_call["v"] = (
                hip_call[t].to(torch.int8) for t in ("k", "v")
            )
        else:
            hip_call[name] = hip_call["q"].new_ones(1)
        with mock.patch(
            "aiter.ops.paged_prefill_gfx1201._paged_prefill_gfx1201_fwd"
        ) as launch:
            with pytest.raises(RuntimeError, match="HIP"):
                ua.unified_attention(**hip_call, backend="hip")
            launch.assert_not_called()

    @pytest.mark.parametrize("backend", [None, "hip"])
    @pytest.mark.parametrize("name", ["output_gate_norm_eps", "segments", "partials"])
    def test_public_validation_before_dispatch(self, hip_call, name, backend):
        value = {
            "output_gate_norm_eps": 1e-5,
            "segments": 2,
            "partials": (None, None, None, 2),
        }
        hip_call[name] = value[name]
        with pytest.raises(
            ValueError, match="requires output_gate|only supported for FlyDSL Muse"
        ):
            ua.unified_attention(**hip_call, backend=backend)

    @pytest.mark.parametrize(
        "qd, kvd, qs, ks, vs, error",
        [
            (torch.int8, torch.bfloat16, None, False, False, "needs q_scale"),
            (
                torch.bfloat16,
                torch.bfloat16,
                1.0,
                False,
                False,
                "only applies to an INT8 q",
            ),
            (torch.bfloat16, torch.int8, None, True, False, "need k_scale and v_scale"),
            (torch.bfloat16, torch.int8, None, False, True, "need k_scale and v_scale"),
            (
                torch.bfloat16,
                torch.bfloat16,
                None,
                True,
                False,
                "only apply to INT8 caches",
            ),
            (
                torch.bfloat16,
                torch.bfloat16,
                None,
                False,
                True,
                "only apply to INT8 caches",
            ),
        ],
    )
    def test_scale_contract(self, qd, kvd, qs, ks, vs, error):
        q, k, v, cu, lens, table, _, _ = _make_hip_paged_inputs(
            [(2, 2)], (4, 2), 64, "nhd", qd, kvd
        )
        scale = torch.ones(2, D, device=q.device)
        with pytest.raises(ValueError, match=error):
            paged_prefill_gfx1201(
                q,
                k,
                v,
                cu,
                lens,
                table,
                q_scale=qs,
                k_scale=scale if ks else None,
                v_scale=scale if vs else None,
            )

    def test_empty_heads(self):
        q, k, v, cu, lens, table, _, _ = _make_hip_paged_inputs(
            [(4, 4)], (0, 2), 64, "nhd", torch.bfloat16, torch.bfloat16
        )
        result = paged_prefill_gfx1201(q, k, v, cu, lens, table)
        assert result.shape == q.shape and result.dtype == torch.bfloat16
        torch.cuda.synchronize(q.device)

    def test_empty_kv_row(self):
        q, k, v, cu, lens, table, qlens, klens = _make_hip_paged_inputs(
            [(3, 0), (2, 5)], (8, 2), 64, "nhd", torch.bfloat16, torch.bfloat16
        )
        out = torch.full_like(q, float("nan"))
        paged_prefill_gfx1201(q, k, v, cu, lens, table, out)
        expected = ref_paged_attn(
            q, k, v, qlens, klens, table, D**-0.5, out_dtype=torch.bfloat16
        )
        assert torch.count_nonzero(out[:3]) == 0
        torch.testing.assert_close(
            out.float(), expected.float(), atol=1.5e-2, rtol=1e-2
        )

    def test_empty_physical_cache(self, hip_call):
        q, k, v = hip_call["q"], hip_call["k"][:0], hip_call["v"][:0]
        assert not paged_prefill_gfx1201_supported(q, k, v)
        with mock.patch(
            "aiter.ops.paged_prefill_gfx1201._paged_prefill_gfx1201_fwd"
        ) as launch:
            with pytest.raises(ValueError, match="unsupported"):
                paged_prefill_gfx1201(
                    q,
                    k,
                    v,
                    hip_call["cu_seqlens_q"],
                    hip_call["seqused_k"],
                    hip_call["block_table"],
                )
            launch.assert_not_called()

    def test_empty_sequence_metadata(self, hip_call):
        q, k, v = (hip_call[t] for t in ("q", "k", "v"))
        cu, lens, table = (
            hip_call["cu_seqlens_q"][:1],
            hip_call["seqused_k"][:0],
            hip_call["block_table"][:0],
        )
        empty = paged_prefill_gfx1201(q[:0], k[:0], v[:0], cu, lens, table)
        assert empty.shape == q[:0].shape
        with pytest.raises(ValueError, match="seqused_k"):
            paged_prefill_gfx1201(q, k, v, cu, lens, table)

    @pytest.mark.parametrize("token_stride", [0, 8])
    def test_overlapping_out(self, hip_call, token_stride):
        q = hip_call["q"]
        hip_call["out"] = q.new_empty_strided(q.shape, (token_stride, D, 1))
        assert not paged_prefill_gfx1201_supported(
            q, hip_call["k"], hip_call["v"], out=hip_call["out"]
        )
        with mock.patch(
            "aiter.ops.paged_prefill_gfx1201._paged_prefill_gfx1201_fwd"
        ) as launch:
            with pytest.raises(RuntimeError, match="HIP"):
                ua.unified_attention(**hip_call, backend="hip")
            launch.assert_not_called()

    @pytest.mark.parametrize(
        "seqs",
        [
            [(300, 500)],
            [(128, 128)],
            [(1, 700)],
            [(200, 1000), (77, 77), (513, 2048)],
            [(1000, 1000)],
        ],
    )
    @pytest.mark.parametrize("num_heads", [(80, 8), (16, 16)])
    @pytest.mark.parametrize("page", [32, 64, 512])
    @pytest.mark.parametrize("layout", ["hnd", "nhd"])
    @torch.inference_mode()
    def test_bf16(self, seqs, num_heads, page, layout):
        q, k, v, cu, lens, table, qlens, klens = _make_hip_paged_inputs(
            seqs, num_heads, page, layout, torch.bfloat16, torch.bfloat16
        )
        scale = D**-0.5
        out = torch.full_like(q, float("nan"))
        paged_prefill_gfx1201(q, k, v, cu, lens, table, out)
        ref = ref_paged_attn(
            q, k, v, qlens, klens, table, scale, out_dtype=torch.bfloat16
        )
        torch.testing.assert_close(out.float(), ref.float(), atol=1.5e-2, rtol=1e-2)
        # the router's hip backend runs the same kernel
        out2 = torch.empty_like(q)
        ua.unified_attention(
            q,
            k,
            v,
            out2,
            cu,
            max(qlens),
            lens,
            max(klens),
            scale,
            True,
            (-1, -1),
            table,
            0.0,
            None,
            None,
            None,
            backend="hip",
        )
        assert torch.equal(out, out2)

    @pytest.mark.parametrize("q_dtype", [torch.bfloat16, torch.int8])
    @pytest.mark.parametrize(
        "seqs", [[(300, 500)], [(129, 4000)], [(77, 77), (333, 1000)]]
    )
    @pytest.mark.parametrize("page", [32, 512])
    @torch.inference_mode()
    def test_int8(self, q_dtype, seqs, page):
        q, k, v, cu, lens, table, qlens, klens = _make_hip_paged_inputs(
            seqs, (80, 8), page, "hnd", q_dtype, torch.int8
        )
        k_scale = torch.rand(8, D, device="cuda") + 0.5
        v_scale = torch.rand(8, D, device="cuda") + 0.5
        q_scale = 0.035 if q_dtype == torch.int8 else None
        out = paged_prefill_gfx1201(
            q, k, v, cu, lens, table, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale
        )
        # the adapter's conversion: bf16(x * scale), q: bf16(q * q_scale)
        kb = (k * k_scale[None, None]).bfloat16()
        vb = (v * v_scale[None, None]).bfloat16()
        qb = (q * q_scale).bfloat16() if q_dtype == torch.int8 else q
        ref = ref_paged_attn(
            qb, kb, vb, qlens, klens, table, D**-0.5, out_dtype=torch.bfloat16
        )
        # 1-byte inputs: the tolerance branch of test_unified_attention for 1-byte q/kv
        torch.testing.assert_close(out.float(), ref.float(), atol=1.5e-1, rtol=1.5e-1)
        out_bf16 = paged_prefill_gfx1201(qb, kb, vb, cu, lens, table)
        assert torch.equal(out, out_bf16)

    @pytest.mark.parametrize(
        "layout", ["nhd", "mixed", "gapped", "different_gaps", "padded"]
    )
    @torch.inference_mode()
    def test_int8_layout(self, layout):
        query, key, value, cu, lens, table, _, _ = _make_hip_paged_inputs(
            [(17, 130), (3, 65)], (8, 2), 64, "hnd", torch.bfloat16, torch.int8
        )
        if layout == "nhd":
            key, value = key.contiguous(), value.contiguous()
        elif layout == "mixed":
            key = key.contiguous()
        elif layout in ("gapped", "different_gaps"):
            key = key.repeat_interleave(2, dim=0)[::2]
            step = 2 if layout == "gapped" else 3
            value = value.repeat_interleave(step, dim=0)[1::step]
        else:
            value = torch.nn.functional.pad(value, (1, 2))[..., 1:-2]
        k_scale = torch.rand(2, D, device="cuda") + 0.5
        v_scale = torch.rand_like(k_scale) + 0.5
        assert paged_prefill_gfx1201_supported(query, key, value)
        actual = paged_prefill_gfx1201(
            query, key, value, cu, lens, table, k_scale=k_scale, v_scale=v_scale
        )
        expected = paged_prefill_gfx1201(
            query,
            (key * k_scale).bfloat16(),
            (value * v_scale).bfloat16(),
            cu,
            lens,
            table,
        )
        assert torch.equal(actual, expected)

    @pytest.mark.parametrize("misaligned", ["key", "value"])
    def test_page_alignment(self, misaligned):
        query, key, value, cu, lens, table, _, _ = _make_hip_paged_inputs(
            [(2, 65)], (8, 1), 64, "nhd", torch.bfloat16, torch.bfloat16
        )
        page = key.stride(0)
        aligned = key.new_empty_strided(key.shape, (page + 8, *key.stride()[1:]))
        assert paged_prefill_gfx1201_supported(query, aligned, value)
        odd = key.new_empty_strided(key.shape, (page + 1, *key.stride()[1:]))
        if misaligned == "key":
            key = odd
        else:
            value = odd
        assert not paged_prefill_gfx1201_supported(query, key, value)
        with pytest.raises(ValueError, match="layout"):
            paged_prefill_gfx1201(query, key, value, cu, lens, table)
        args = (query, key, value, torch.empty_like(query), cu, 2, lens, 65)
        with mock.patch(
            "aiter.ops.triton.attention.unified_attention.unified_attention"
        ) as fallback:
            result = ua.unified_attention(
                *args, D**-0.5, True, (-1, -1), table, 0.0, None, None, None
            )
            assert result is fallback.return_value
            fallback.assert_called_once()

    @pytest.mark.parametrize("index", range(4), ids=["q", "k", "v", "out"])
    @pytest.mark.parametrize(
        "width,offset,step", [(136, 0, 1), (129, 0, 1), (136, 1, 1), (256, 0, 2)]
    )
    def test_layout_routing(self, index, width, offset, step, monkeypatch):
        query, key, value, cu, lens, table, _, _ = _make_hip_paged_inputs(
            [(1, 1)], (8, 8), 64, "nhd", torch.bfloat16, torch.bfloat16
        )
        tensors = [query, key, value, torch.empty_like(query)]
        original = tensors[index]
        padded = original.new_empty((*original.shape[:-1], width))
        tensors[index] = padded[..., offset : offset + D * step : step]
        query, key, value, out = tensors
        args = (*tensors, cu, 1, lens, 1, D**-0.5, True, (-1, -1), table)
        monkeypatch.setenv("AITER_UNIFIED_ATTN_PA_DECODE", "0")
        supported = paged_prefill_gfx1201_supported(query, key, value, out=out)
        module = "aiter.ops.paged_prefill_gfx1201"
        with (
            mock.patch(f"{module}._paged_prefill_gfx1201_fwd") as launch,
            mock.patch(
                "aiter.ops.triton.attention.unified_attention.unified_attention"
            ) as fallback,
        ):
            result = ua.unified_attention(*args, 0.0, None, None, None)
            assert result is fallback.return_value
            fallback.assert_called_once()
            launch.assert_not_called()
            if (width, offset, step) == (136, 0, 1):
                assert supported
                assert (
                    ua.unified_attention(*args, 0.0, None, None, None, backend="hip")
                    is out
                )
                launch.assert_called_once()
            else:
                assert not supported
                with pytest.raises(RuntimeError, match="HIP"):
                    ua.unified_attention(*args, 0.0, None, None, None, backend="hip")
                with pytest.raises(ValueError, match="layout"):
                    paged_prefill_gfx1201(query, key, value, cu, lens, table, out)
                launch.assert_not_called()

    def test_bidirectional_query_block(self):
        query, key, value, cu, lens, table, _, _ = _make_hip_paged_inputs(
            [(2, 2)], (8, 8), 64, "nhd", torch.bfloat16, torch.bfloat16
        )
        query.zero_()
        key.zero_()
        value.zero_()
        value[:, 1] = 2
        out = torch.empty_like(query)
        scale = D**-0.5
        args = (query, key, value, out, cu, 2, lens, 2, scale, True, (-1, -1), table)
        ua.unified_attention(
            *args, 0.0, None, None, None, bidirectional_query_block=True
        )
        assert torch.equal(out, torch.ones_like(out))
        with pytest.raises(RuntimeError, match="HIP"):
            ua.unified_attention(
                *args,
                0.0,
                None,
                None,
                None,
                backend="hip",
                bidirectional_query_block=True,
            )

    @pytest.mark.parametrize("scale", [0.0, -1.0, math.nan, math.inf, -math.inf])
    def test_invalid_scale(self, scale, monkeypatch):
        q, k, v, cu, lens, table, _, _ = _make_hip_paged_inputs(
            [(1, 1)], (8, 8), 64, "hnd", torch.bfloat16, torch.bfloat16
        )
        assert paged_prefill_gfx1201_supported(q, k, v)
        with pytest.raises(ValueError, match="scale"):
            paged_prefill_gfx1201(q, k, v, cu, lens, table, softmax_scale=scale)
        assert not paged_prefill_gfx1201_supported(q, k, v, softmax_scale=scale)

        options = {
            "softmax_scale": scale,
            "causal": True,
            "window_size": (-1, -1),
            "block_table": table,
            "softcap": 0.0,
            "q_descale": None,
            "k_descale": None,
            "v_descale": None,
        }
        args = (q, k, v, torch.empty_like(q), cu, 1, lens, 1)
        with pytest.raises(RuntimeError, match="softmax_scale"):
            ua.unified_attention(*args, backend="hip", **options)

        monkeypatch.setenv("AITER_UNIFIED_ATTN_PA_DECODE", "0")
        with mock.patch(
            "aiter.ops.triton.attention.unified_attention.unified_attention"
        ) as fallback:
            assert ua.unified_attention(*args, **options) is fallback.return_value
            fallback.assert_called_once()

    @pytest.mark.parametrize(
        "name",
        [
            "cu_seqlens_q",
            "seqused_k",
            "block_table",
            "out",
            "k_cache",
            "v_cache",
            "k_scale",
            "v_scale",
        ],
    )
    @pytest.mark.parametrize("other_gpu", [False, True], ids=["cpu", "other_gpu"])
    def test_wrong_device(self, name, other_gpu):
        if other_gpu and torch.cuda.device_count() < 2:
            pytest.skip("requires a second GPU")
        q, k, v, cu, lens, table, _, _ = _make_hip_paged_inputs(
            [(1, 1)], (8, 8), 64, "hnd", torch.bfloat16, torch.int8
        )
        tensors = {
            "k_cache": k,
            "v_cache": v,
            "cu_seqlens_q": cu,
            "seqused_k": lens,
            "block_table": table,
            "out": torch.empty_like(q),
            "k_scale": torch.ones(8, D, device=q.device),
            "v_scale": torch.ones(8, D, device=q.device),
        }
        device = (
            torch.device("cuda", 1 if q.device.index == 0 else 0)
            if other_gpu
            else "cpu"
        )
        tensors[name] = tensors[name].to(device)
        if name in ("k_cache", "v_cache"):
            assert not paged_prefill_gfx1201_supported(
                q, tensors["k_cache"], tensors["v_cache"]
            )
        module = "aiter.ops.paged_prefill_gfx1201"
        with (
            mock.patch(f"{module}._paged_prefill_gfx1201_dequant_kv") as dequant,
            mock.patch(f"{module}._paged_prefill_gfx1201_fwd") as forward,
        ):
            with pytest.raises(ValueError, match="device"):
                paged_prefill_gfx1201(q, **tensors)
            dequant.assert_not_called()
            forward.assert_not_called()

    @pytest.mark.parametrize("q_dtype", [torch.bfloat16, torch.int8])
    def test_int64_offsets(self, q_dtype):
        query, key, value, cu, lens, table, qlens, klens = _make_hip_paged_inputs(
            [(129, 201), (3, 130), (129, 180)],
            (8, 2),
            64,
            "hnd",
            q_dtype,
            torch.bfloat16,
        )
        options = {"q_scale": 0.035} if q_dtype == torch.int8 else {}
        expected = paged_prefill_gfx1201(query, key, value, cu, lens, table, **options)
        padded = torch.nn.functional.pad(table, (0, 1))[:, :-1]
        wide = cu.long()
        actual = paged_prefill_gfx1201(query, key, value, wide, lens, padded, **options)
        assert torch.equal(actual, expected)
        if q_dtype == torch.bfloat16:
            out = torch.full_like(query, float("nan"))
            args = (query, key, value, out, wide, max(qlens), lens, max(klens))
            with mock.patch(
                "aiter.ops.triton.attention.unified_attention.unified_attention"
            ) as fallback:
                result = ua.unified_attention(
                    *args,
                    D**-0.5,
                    True,
                    (-1, -1),
                    padded,
                    0.0,
                    None,
                    None,
                    None,
                    backend="hip",
                )
                assert result is out and torch.equal(out, expected)
                fallback.assert_not_called()

    @pytest.mark.parametrize(
        "name,layout",
        [
            ("cu_seqlens_q", "strided"),
            ("seqused_k", "strided"),
            ("cu_seqlens_q", "rank2"),
            ("seqused_k", "rank2"),
            ("cu_seqlens_q", "short"),
            ("cu_seqlens_q", "float"),
            ("cu_seqlens_q", "cpu"),
            ("seqused_k", "int64"),
            ("block_table", "int64"),
            ("block_table", "rank1"),
            ("block_table", "short"),
            ("block_table", "strided"),
        ],
    )
    def test_invalid_metadata(self, name, layout):
        q, k, v, cu, lens, table, _, _ = _make_hip_paged_inputs(
            [(3, 130), (2, 100)], (8, 8), 64, "hnd", torch.bfloat16, torch.int8
        )
        metadata = {"cu_seqlens_q": cu, "seqused_k": lens, "block_table": table}
        tensor = metadata[name]
        if layout == "strided":
            metadata[name] = torch.stack((tensor, tensor), dim=-1)[..., 0]
            assert not metadata[name].is_contiguous()
        elif layout == "rank2":
            metadata[name] = tensor.unsqueeze(1)
        elif layout == "rank1":
            metadata[name] = tensor.flatten()
        elif layout == "float":
            metadata[name] = tensor.float()
        elif layout == "int64":
            metadata[name] = tensor.long()
        elif layout == "cpu":
            metadata[name] = tensor.cpu()
        else:
            metadata[name] = tensor[:-1]
        scale = torch.ones(8, D, device=q.device)
        module = "aiter.ops.paged_prefill_gfx1201"
        with (
            mock.patch(f"{module}._paged_prefill_gfx1201_dequant_kv") as dequant,
            mock.patch(f"{module}._paged_prefill_gfx1201_fwd") as forward,
        ):
            with pytest.raises(ValueError, match=name):
                paged_prefill_gfx1201(q, k, v, **metadata, k_scale=scale, v_scale=scale)
            args = (q, k.bfloat16(), v.bfloat16(), torch.empty_like(q))
            lengths = (metadata["cu_seqlens_q"], 3, metadata["seqused_k"], 130)
            mask = (D**-0.5, True, (-1, -1), metadata["block_table"])
            with mock.patch(
                "aiter.ops.triton.attention.unified_attention.unified_attention"
            ) as fallback:
                result = ua.unified_attention(
                    *args, *lengths, *mask, 0.0, None, None, None
                )
                assert result is fallback.return_value
                with pytest.raises(RuntimeError, match="HIP"):
                    ua.unified_attention(
                        *args, *lengths, *mask, 0.0, None, None, None, backend="hip"
                    )
                fallback.assert_called_once()
            dequant.assert_not_called()
            forward.assert_not_called()

    def test_rejects_unsupported(self):
        q = torch.randn(4, 8, 64, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(2, 64, 8, 64, device="cuda", dtype=torch.bfloat16)
        assert not paged_prefill_gfx1201_supported(q, k, k)
        q = torch.randn(4, 8, D, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(2, 48, 8, D, device="cuda", dtype=torch.bfloat16)
        assert not paged_prefill_gfx1201_supported(q, k, k)
        assert not paged_prefill_gfx1201_supported(q, k[:, :16], k[:, :16])
        assert not paged_prefill_gfx1201_supported(q, k, k, window_size=(16, 0))


def main():
    arch = get_gfx_runtime()
    if arch == "gfx1201":
        sys.exit(
            pytest.main([f"{__file__}::TestGfx1201PagedPrefill", "-q", *sys.argv[1:]])
        )
    if get_gfx() != "gfx950" or arch != "gfx950":
        aiter.logger.warning(
            "FlyDSL unified attention requires gfx950; skipping (build=%s, attached=%s)",
            get_gfx(),
            arch,
        )
        return
    from aiter.ops.flydsl.unified_attention_kernels import is_flydsl_available

    if not is_flydsl_available(torch.cuda.current_device()):
        aiter.logger.warning(
            "FlyDSL unified attention requires FlyDSL on gfx950; skipping"
        )
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="FP8 unified attention correctness and warm-buffer timing sweep",
    )
    parser.add_argument(
        "-d",
        "--dtype",
        type=dtypes.str2Dtype,
        nargs="+",
        default=[dtypes.bf16, dtypes.fp16],
        choices=[dtypes.bf16, dtypes.fp16],
    )
    parser.add_argument("--causal", type=int, choices=[0, 1], nargs="+", default=[0, 1])
    parser.add_argument("--decode-depth", type=int, nargs="+", default=[64, 8192])
    parser.add_argument(
        "--layout",
        choices=list(LAYOUTS),
        nargs="+",
        default=list(LAYOUTS),
    )
    args = parser.parse_args()
    sweeps = [
        (
            "prefill",
            test_prefill,
            [
                (d, c, k, lay)
                for d, c, k, lay in itertools.product(
                    args.dtype, args.causal, list(PREFILL_CASES), args.layout
                )
                # These ragged query lengths do not satisfy the host-only no-decode
                # proof; exercise them noncausally on FlyDSL.
                if not (c and k.startswith("ragged"))
            ],
        ),
        (
            "geometry",
            test_geometry,
            [
                (d, c, p, k, lay)
                for d, c, p, k, lay in itertools.product(
                    args.dtype,
                    args.causal,
                    (16, 32, 64),
                    list(GEOMETRY_CASES),
                    ("linear", "packed"),
                )
                if not (c and k == "empty_row")
            ],
        ),
        ("fp8_extend", test_fp8_extend, fp8_extend_sweep()),
        (
            "fp8_extend exp-free",
            test_fp8_extend_exp_free,
            fp8_extend_exp_free_sweep(),
        ),
        (
            "decode",
            test_decode,
            itertools.product(args.dtype, args.decode_depth, args.layout),
        ),
        # The last of 2**31 / (page * HKV * D) + 1 pages starts at byte offset 2**31;
        # vLLM's per-layer pools are larger still.
        (
            "paged addressing",
            test_paged_addressing,
            [
                (n, lay, PAGE)
                for n, lay in itertools.product([65535, 65537], args.layout)
            ]
            + [
                (2**31 // (page * HKV * D) + extra, lay, page)
                for page, extra, lay in itertools.product(
                    (16, 32), (-1, 1), ("linear", "packed")
                )
            ],
        ),
    ]
    for name, fn, parameters in sweeps:
        rows = [fn(*values) for values in parameters]
        df = pd.DataFrame(rows)
        aiter.logger.info(
            "%s summary (markdown):\n%s", name, df.to_markdown(index=False)
        )
    for dtype in args.dtype:
        check_triton_only_arg_routing(dtype)
        check_noncausal_decline(dtype)
        check_batch_limits(dtype)
        check_strided_kv_gate(dtype)
        check_subpage_gate(dtype)
        check_auto_occupancy_guard(dtype)
        check_auto_precheck(dtype)
        check_bucket_crossings(dtype)
        check_uniform_capture_ragged_replay(dtype)
        check_uniform_capture_ragged_replay(dtype, kv_lens=(300, 777, 100, 8192))
    # None of these depends on the sweep dtype (fp8_extend serves bf16 out only).
    # Run them all before failing, so one defect does not hide the others.
    failures = []
    for check in (
        check_split_workspace_per_stream,
        check_fp8_extend_declines,
        check_fp8_extend_empty_query,
        check_fp8_extend_loose_k_bound,
        check_fp8_extend_odd_subpages,
        check_fp8_extend_causal_split_keyless,
        check_fp8_extend_auto_route,
        check_fp8_extend_d128_window_auto_route,
        check_fp8_extend_graph_capture,
    ):
        try:
            check()
        except AssertionError as error:
            failures.append(f"{check.__name__}: {error}")
            aiter.logger.error("FAIL %s: %s", check.__name__, error)
    assert not failures, "\n".join(failures)
    aiter.logger.info(
        "PASS: all unified-attention test groups; all candidate timings non-zero"
    )


if __name__ == "__main__":
    main()
