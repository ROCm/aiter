# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FP8 unified attention: public dispatch.

Timings use warm, fixed buffers; TB/s is logical traffic, not measured HBM bandwidth.
"""

import argparse
import itertools
import os
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from functools import partial
from types import ModuleType
from unittest import mock

import pandas as pd
import torch

# Plain-script CI invocation must select this checkout, not another editable install.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import aiter
import aiter.ops.unified_attention as ua
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx, get_gfx_runtime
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
        k = key_cache[block_indices].view(-1, num_kv_heads, head_size)[:kv_len]
        v = value_cache[block_indices].view(-1, num_kv_heads, v_head_size)[:kv_len]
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
    kv = torch.cat((key_cache.view(torch.uint8), value_cache.view(torch.uint8)), -1)
    kv = kv.transpose(1, 2).contiguous().view(key_cache.dtype)
    return kv[..., :D].transpose(1, 2), kv[..., D:].transpose(1, 2)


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
    head=D,
    hkv=HKV,
):
    D, HKV = head, hkv  # shadow the module defaults for this builder
    heads = HKV * group
    g = torch.Generator(device="cuda").manual_seed(seed)
    pages = [max(0, (n + page - 1) // page) for n in kv_lens]
    n_pages = max(1, sum(pages))
    q, qs = q8(
        torch.randn(
            sum(query_lens), heads, D, device="cuda", dtype=dtypes.bf16, generator=g
        )
    )
    k, ks = q8(
        torch.randn(
            n_pages, page, HKV, D, device="cuda", dtype=dtypes.bf16, generator=g
        )
    )
    v, vs = q8(
        torch.randn(
            n_pages, page, HKV, D, device="cuda", dtype=dtypes.bf16, generator=g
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
        "softmax_scale": D**-0.5,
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


def compare(want, got, atol, name):
    want, got = want.float(), got.float()
    err = checkAllclose(want, got, rtol=0, atol=atol, tol_err_ratio=0, msg=name)
    assert err == 0, f"{name}: {err:.3%} elements exceed atol={atol}"
    return err


def measure(candidates, case, want, query_lens, kv_lens, atol=None):
    # Output-dtype bound on the global max rather than an element-relative rtol.
    if atol is None:
        atol = FP8_REL_ERR[case["out"].dtype] * want.abs().max().item()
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
    # Vectorized K is [blocks, Hkv, D/k_width, block, k_width]: Hkv sits on axis 1, not 2.
    d = case["q"].shape[2]
    hkv = case["k"].shape[1 if case.get("shuffled_kv_cache") else 2]
    flops = 4 * heads * d * pairs
    nbytes = sum(query_lens) * heads * d * (1 + case["out"].element_size())
    nbytes += 2 * sum(kv_lens) * hkv * d
    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates.items():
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
    # Ragged pure prefill: no row has query length 1.
    "varlen": ([320, 300, 200, 150], [2048, 5000, 8192, 3000], 16),
    # Ragged causal prefill with partial KV pages.
    "varlen_causal": ([93, 80, 71, 60], [157, 100, 90, 70], 4),
    # Long group-2 paged prefill: 4096 KV tokens = 64 tiles > 48 selects the BM256
    # tile; group 2 is not a packed-BN64 group.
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
            FP8_REL_ERR[case["out"].dtype] * want.abs().max().item(),
            "small-Sq graph",
        )
    return ret


# FlyDSL-only paths the default sweep misses. Each case forces backend="flydsl"
# because auto routing sends low-occupancy D128 G3/6 to Triton. Fields:
# (head, group, hkv, query_lens, kv_lens, page, splits, s_cap). splits forces the packed
# split-KV count (0 = the shipped rule); s_cap > splits runs the grid wider than the live
# splits so the marker path and the NaN-filled workspace are exercised.
FLYDSL_PATH_CASES = {
    "d256_g3_prefill": (256, 3, 1, [256], [1024], 64, 0, 0),
    "d256_g4_prefill": (256, 4, 2, [512], [512], 16, 0, 0),
    "d256_g6_prefill": (256, 6, 2, [256], [1024], 64, 0, 0),
    "d256_g6_split2_subpage": (256, 6, 1, [512], [3512], 16, 2, 0),
    "d256_g16_extend": (256, 16, 1, [256], [4096], 64, 0, 0),
    # Query blocks straddle a 64-token tile boundary, so rows see no key in the last split.
    "d256_g8_split4_keyless": (256, 8, 1, [512], [3512], 16, 4, 0),
    "d256_g8_split2_ragged": (256, 8, 2, [333, 1777], [340, 5874], 16, 2, 0),
    "d256_g8_split4_marker": (256, 8, 1, [512], [3512], 16, 4, 16),
    "d128_g3_prefill": (128, 3, 2, [256], [1024], 64, 0, 0),
    "d128_g6_split2": (128, 6, 2, [512], [3512], 64, 2, 0),
    # Past the 131072-token block-table cap of the default body.
    "d256_g16_ctx160k": (256, 16, 1, [64], [160000], 64, 0, 0),
    "d256_g16_ctx131136": (256, 16, 1, [64], [131136], 64, 0, 0),
    "d256_g16_ctx262144": (256, 16, 1, [64], [262144], 64, 0, 0),
}


@benchmark()
def test_flydsl_paths(dtype, kind):
    from aiter.ops.flydsl import unified_attention_kernels as kernels

    head, group, hkv, query_lens, kv_lens, page, splits, s_cap = FLYDSL_PATH_CASES[kind]
    case = make_case(
        query_lens, kv_lens, dtype, True, group=group, page=page, head=head, hkv=hkv
    )
    want = reference(case, query_lens, kv_lens)
    call = partial(ua.unified_attention, **case, backend="flydsl")
    with ExitStack() as stack:
        if splits:
            stack.enter_context(
                mock.patch.object(kernels, "_packed_kv_splits", lambda *a, **k: splits)
            )
        if s_cap:
            stack.enter_context(mock.patch.object(kernels, "_SPLIT_SCAP_FORCE", s_cap))
            stack.enter_context(mock.patch.object(kernels, "_WS_NAN_FILL", True))
        ret = measure({"flydsl": call}, case, want, query_lens, kv_lens)
    assert not torch.isnan(case["out"].float()).any(), kind
    return ret


# 16- and 32-token pages (vLLM ROCM_AITER_FA's cache) run on the packed body only,
# so these cases use group 8; 64 is the same body's control. Causal batches are
# uniform in query length; KV tails end mid-page. The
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
            FP8_REL_ERR[case["out"].dtype] * want.abs().max().item(),
            "decode graph",
        )
    return ret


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
            compare(
                want, case["out"], FP8_REL_ERR[dtype] * want.abs().max().item(), label
            )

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
            FP8_REL_ERR[dtype] * want.abs().max().item(),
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
                    FP8_REL_ERR[dtype] * want.abs().max().item(),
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
        FP8_REL_ERR[dtype] * want.abs().max().item(),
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
            FP8_REL_ERR[dtype] * want.abs().max().item(),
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
    atol = FP8_REL_ERR[dtype] * want.abs().max().item()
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
    compare(one_want, one["out"], atol, "broadcast descales, one sequence")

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
    atol = FP8_REL_ERR[dtype] * want.abs().max().item()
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
    # D256 never takes the occupancy decline: an under-filled device still runs FlyDSL.
    case = make_case([512], [512], dtype, True, group=4, page=16, head=256, hkv=1)
    want = reference(case, [512], [512])
    with (
        mock.patch.object(ua, "_device_info", return_value=("gfx950", 256)),
        spy_backends() as spies,
    ):
        ua.unified_attention(**case, backend=None)
    assert called(spies) == {"fmha"}, f"D256 occupancy: ran {called(spies)}"
    compare(want, case["out"], FP8_REL_ERR[dtype] * want.abs().max().item(), "D256 G4")
    # D128 G3 and G6 are exempt too (forced FlyDSL measured 0.30-0.65x Triton time
    # there). The CU count is far above the launched grid, so G4 would decline.
    for group in (3, 6):
        case = make_case([512], [512], dtype, True, group=group, page=16, hkv=2)
        want = reference(case, [512], [512])
        with (
            mock.patch.object(ua, "_device_info", return_value=("gfx950", 4096)),
            spy_backends() as spies,
        ):
            ua.unified_attention(**case, backend=None)
        assert called(spies) == {
            "fmha"
        }, f"D128 G{group} occupancy: ran {called(spies)}"
        compare(
            want,
            case["out"],
            FP8_REL_ERR[dtype] * want.abs().max().item(),
            f"D128 G{group}",
        )


def check_split_count_rule():
    """CPU spot values of the packed split-KV count and the workspace cap. Hand-computed
    from the rule, not fitted: a change to its constants must update them deliberately.
    No kernel launches."""
    kernels = _kernels()
    # (num_wgs, max_k, max_q, splits); decode rows are single-pass.
    for args, want in (
        ((48, 50000, 1), 1),
        # tiles 78.1: x = min(10.67, 6.51) = 6.51, log2 2.70 + 0.35 floors to 3
        ((48, 5000, 512), 8),
        # tiles 187.5: x = min(32, 15.6) = 15.6, log2 3.97 + 0.35 floors to 4
        ((16, 12000, 2048), 16),
        # tiles 750: x = min(5.33, 62.5) = 5.33 (fill target binds), floors to 2
        ((96, 48000, 2048), 4),
        # tiles 46.9: x = min(2.56, 3.91) = 2.56, log2 1.36 + 0.35 floors to 1
        ((200, 3000, 1024), 2),
        # tiles 1094: x = min(64, 91.1) = 64 -> 2**6, clamped to the S max
        ((8, 70000, 8192), 16),
        # tiles 31.25: x = min(1.28, 2.60) = 1.28, log2 0.36 + 0.35 floors to 0
        ((400, 2000, 512), 1),
        # prefill, tiles 78.1: x = min(4.27, 6.51) = 4.27, log2 2.09 + 0.35 floors to 2
        ((120, 5000, 5000), 4),
    ):
        got = kernels._packed_kv_splits(*args)
        assert got == want, f"_packed_kv_splits{args} = {got}, expected {want}"
    # _split_plan args (Hkv, Hq, D, total_q, max_q, max_k) at D256: R1 split, then the long-KV
    # override to 2 when R1 gave 1, max_q > 1, num_wgs < 512 and max_k >= 8192.
    for args, want in (
        ((1, 3, 256, 12288, 12288, 12288), 2),  # wgs 293; R1 already 2
        ((1, 6, 256, 8192, 8192, 8192), 2),  # wgs 391; R1 1, override
        ((1, 8, 256, 8192, 8192, 8192), 1),  # wgs 512: a full round, no tail
        ((1, 8, 256, 6144, 6144, 6144), 1),  # wgs 384, kv below 8192
        ((1, 3, 256, 12288, 1, 12288), 1),  # decode
    ):
        got = kernels._split_plan(*args)[0]
        assert got == want, f"_split_plan{args}[0] = {got}, expected {want}"
    # 528 B rows at head_dim 256: limit is 2**32 // 528 = 8,134,407 rows.
    for args, want in (
        ((16, 24000, 24, 256), 8),  # s=16: 9.22M rows over; s=8: 4.61M
        ((16, 48000, 24, 256), 4),  # s=8: 9.22M rows over; s=4: 4.61M
        ((16, 48000, 16, 256), 8),  # s=8: 6.14M rows
        ((8, 512, 24, 256), 8),  # 98K rows, no cap
        ((2, 10**7, 64, 256), 1),  # s=2: 1.28e9 rows over
    ):
        got = kernels._cap_splits_for_workspace(*args)
        assert got == want, f"_cap_splits_for_workspace{args} = {got}, expected {want}"


# sha256 of the sorted, newline-joined D128 AOT job names at 4c5ef7180e (520 jobs, before
# split-grid coverage and the D256 shapes). Existing artifacts are matched by name, so
# these must not change.
_D128_AOT_NAMES_SHA = "b35a75dc92bcb6d1aeaf3b92374581d83c24c5ced8c00aa0b278b722c435abf0"


def check_aot_key_parity():
    """CPU check that the AOT enrollment and the run-only gate agree: job names are
    unique, the original D128 names are unchanged, every Qwen3.8 D256 shape is built
    at every page, every split-KV key the router reaches is enrolled, and D128 groups
    3 and 6 are not. No kernel launches."""
    import hashlib

    from aiter.aot.flydsl import unified_attention as aot
    from aiter.ops.flydsl.kernels.flash_attn_func_fp8_gfx950 import (
        _fp8_rescale_threshold,
    )

    kernels = _kernels()
    jobs = aot.default_jobs(256)
    names = [j["kernel_name"] for j in jobs]
    assert len(names) == len(set(names)), "duplicate AOT job names"
    # The original set is the two-length sample of the D128 shapes; D256 names carry _d256.
    sample = sorted(
        j["kernel_name"]
        for j in aot.default_jobs(256, all_splits=False)
        if j["head_dim"] == 128
    )
    assert len(sample) == 520
    digest = hashlib.sha256("\n".join(sample).encode()).hexdigest()
    assert digest == _D128_AOT_NAMES_SHA, "D128 AOT job names changed"
    assert set(sample) <= set(names)
    assert all("_d256" in j["kernel_name"] for j in jobs if j["head_dim"] == 256)

    def strides_of(layout, hkv, page):
        return None if layout == "dense" else kernels._packed_kv_strides(hkv, 256, page)

    # Every enrolled D256 job is one the gate serves.
    for j in jobs:
        if j["head_dim"] == 256:
            hkv, page = j["num_kv_heads"], j["page"]
            strides = strides_of(j["kv_layout"], hkv, page)
            assert kernels._aot_built(
                256, hkv, j["group"], page, strides, True, False
            ), j["kernel_name"]
    # And every call of a Qwen3.8 shape the gate serves has jobs: each page and layout,
    # decode included (it reuses the single-pass keys).
    pages = [(64, "dense"), (64, "packed"), (32, "packed"), (16, "packed")]
    for (hkv, group), (page, layout) in itertools.product(
        kernels._AOT_D256_HEADS, pages
    ):
        strides = strides_of(layout, hkv, page)
        for decode in (False, True):
            assert kernels._aot_built(256, hkv, group, page, strides, True, decode)
        assert not kernels._aot_built(256, hkv, group, page, strides, False, False)
        assert any(
            j["head_dim"] == 256
            and (j["num_kv_heads"], j["group"], j["page"], j["kv_layout"])
            == (hkv, group, page, layout)
            for j in jobs
        ), (hkv, group, page, layout)
    assert not kernels._aot_built(256, 1, 6, 16, None, True, False)  # dense sub-page
    assert not kernels._aot_built(
        256, 8, 6, 64, None, True, False
    )  # not a Qwen3.8 shape
    # D128 groups 3 and 6 stay un-enrolled; the Qwen3-VL shapes stay served.
    for hkv, group in itertools.product((1, 4), (3, 6)):
        for strides in (None, kernels._packed_kv_strides(hkv, 128, 64)):
            for decode in (False, True):
                assert not kernels._aot_built(
                    128, hkv, group, 64, strides, True, decode
                )
    assert kernels._aot_built(128, 4, 8, 64, None, True, True)
    assert kernels._aot_built(
        128, 1, 8, 16, kernels._packed_kv_strides(1, 128, 16), True, False
    )

    # Every split-KV key the router reaches (max_seqlen_k up to 262144, max_seqlen_q
    # from 2 up) has a job of the same shape and bucket.
    built = {
        (
            j["head_dim"],
            j["num_kv_heads"],
            j["group"],
            j["batch_chunks"],
            j["threshold"],
            j["interleaved"],
            j["s_cap"],
        )
        for j in jobs
        if j["out_dtype_str"] == "bf16" and j["causal"]
    }
    shapes = [(256, h, g) for h, g in kernels._AOT_D256_HEADS]
    shapes += [(128, 4, g) for g in kernels._AOT_D128_GROUPS]
    shapes += [(128, h, g) for h, g in kernels._AOT_SUBPAGE_HEADS]
    for hd, hkv, group in shapes:
        for chunks in kernels._buckets_for(True):
            reach = aot._reachable_splits(hkv, group, hd, True, chunks)
            for (thr, il, s_cap), (mq, tq, kv, _) in reach.items():
                assert kernels._split_plan(hkv, hkv * group, hd, tq, mq, kv)[1] == s_cap
                assert _fp8_rescale_threshold(kv) == thr
                assert (hd, hkv, group, chunks, thr, il, s_cap) in built, (
                    hd,
                    hkv,
                    group,
                    chunks,
                    thr,
                    il,
                    s_cap,
                )


def check_empty_shard():
    """A shard with no query rows (total_q == 0) while max_seqlen_q > 1 returns
    without error: the split rule must not divide by its zero workgroup count."""
    case = make_case([1], [512], dtypes.bf16, True, group=8, head=256, hkv=1)
    case["q"] = case["q"][:0]
    case["out"] = case["out"][:0]
    case["cu_seqlens_q"] = torch.zeros(2, device="cuda", dtype=torch.int32)
    case["max_seqlen_q"] = 512
    ua.unified_attention(**case, backend="flydsl")
    torch.cuda.synchronize()
    assert case["out"].shape == (0, 8, 256), case["out"].shape


def check_auto_precheck(dtype):
    """Auto routing skips FlyDSL's entry point on another arch. A causal batch that
    may hold a length-1 query row runs FlyDSL, auto and forced."""
    from aiter.ops.flydsl import unified_attention as flydsl_entry

    # One CU: the occupancy rule cannot decline, so only the pre-check decides.
    for label, query_lens, arch, backend, ran in (
        ("gfx942 prefill", [256, 256], "gfx942", None, "triton"),
        # 256 rows over 2 sequences of at most 255 may be 255 + 1.
        ("possible decode row", [255, 1], "gfx950", None, "fmha"),
        ("forced possible decode row", [255, 1], "gfx950", "flydsl", "fmha"),
    ):
        kv_lens = [1024] * len(query_lens)
        case, want = decode_case(query_lens, kv_lens, dtype, True, "packed")
        case["out"].fill_(float("nan"))
        with (
            mock.patch.object(ua, "_device_info", return_value=(arch, 1)),
            mock.patch.object(
                flydsl_entry,
                "unified_attention_flydsl",
                wraps=flydsl_entry.unified_attention_flydsl,
            ) as entry,
            spy_backends() as spies,
        ):
            ua.unified_attention(**case, backend=backend)
        if ran == "triton":
            assert not entry.called, f"{label}: reached the FlyDSL entry point"
        else:
            assert entry.call_count == 1, f"{label}: entry called {entry.call_count}x"
        assert called(spies) == {ran}, f"{label}: ran {called(spies)}, expected {ran}"
        compare(want, case["out"], FP8_REL_ERR[dtype] * want.abs().max().item(), label)


def check_bucket_crossings(dtype):
    """Prefill at batch sizes on both sides of each batch_chunks bucket edge. Causal
    batches are uniform; non-causal ones are ragged with zero-length query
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
            atol = FP8_REL_ERR[dtype] * want.abs().max().item()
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


def check_uniform_capture_ragged_replay(dtype):
    """A graph captured on a uniform batch compiles the interleaved (rank-major)
    q-block order. The kernel re-checks uniformity on the device, so replaying the
    graph with a ragged cu_seqlens_q of the same total must stay correct."""
    kv_lens = [300, 777, 100, 2048]
    capture_lens, replay_lens = [32] * 4, [64, 16, 32, 16]
    for layout in LAYOUTS:
        case = make_case(capture_lens, kv_lens, dtype, causal=True)
        linear = dict(case)  # the reference reads the linear pools
        apply_layout(case, layout)
        call = partial(ua.unified_attention, **case, backend="flydsl")
        call()  # warm the kernel outside capture
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call()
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
                FP8_REL_ERR[dtype] * want.abs().max().item(),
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
                FP8_REL_ERR[case["out"].dtype] * want.abs().max().item(),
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
            FP8_REL_ERR[dtype] * want.abs().max().item(),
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


def main():
    arch = get_gfx_runtime()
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
        (
            "decode",
            test_decode,
            itertools.product(args.dtype, args.decode_depth, args.layout),
        ),
        (
            "flydsl paths",
            test_flydsl_paths,
            itertools.product(args.dtype, list(FLYDSL_PATH_CASES)),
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
    check_aot_key_parity()
    check_empty_shard()
    for dtype in args.dtype:
        check_triton_only_arg_routing(dtype)
        check_noncausal_decline(dtype)
        check_batch_limits(dtype)
        check_strided_kv_gate(dtype)
        check_subpage_gate(dtype)
        check_auto_occupancy_guard(dtype)
        check_auto_precheck(dtype)
        check_split_count_rule()
        check_bucket_crossings(dtype)
        check_uniform_capture_ragged_replay(dtype)
    aiter.logger.info(
        "PASS: all unified-attention test groups; all candidate timings non-zero"
    )


if __name__ == "__main__":
    main()
