# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FP8 unified attention: public dispatch and focused direct-launch regressions.

On gfx950 this covers the FlyDSL fmha backend; on gfx942, the FlyDSL gfx942
backend on Gemma-4's two layer shapes against the Triton suite's fp32
paged-attention oracle. The gfx942 routing and support-gate checks run on every
architecture with stubbed kernels and CPU tensors. The gfx942 AOT matrix runs
first: it prebuilds ``aiter.aot.flydsl.unified_attention_gfx942`` into an empty
cache, then loads every kernel from it with JIT disabled in a new process.
Timings use warm, fixed buffers; TB/s is logical traffic, not measured HBM
bandwidth. Performance of the gfx942 backend against Triton is
op_tests/op_benchmarks/flydsl/bench_unified_attention.py.
"""

import argparse
import importlib
import itertools
import os
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from functools import partial
from types import ModuleType, SimpleNamespace
from unittest import mock

import pandas as pd
import torch

# Plain-script CI invocation must select this checkout, not another editable install.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import aiter
import aiter.ops.unified_attention as ua
from aiter import dtypes
from aiter.aot.flydsl.common import run_only_env
from aiter.jit.utils import chip_info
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


def make_case(query_lens, kv_lens, dtype, causal=True, seed=3, group=H // HKV):
    heads = HKV * group
    g = torch.Generator(device="cuda").manual_seed(seed)
    pages = [max(0, (n + PAGE - 1) // PAGE) for n in kv_lens]
    n_pages = max(1, sum(pages))
    q, qs = q8(
        torch.randn(
            sum(query_lens), heads, D, device="cuda", dtype=dtypes.bf16, generator=g
        )
    )
    k, ks = q8(
        torch.randn(
            n_pages, PAGE, HKV, D, device="cuda", dtype=dtypes.bf16, generator=g
        )
    )
    v, vs = q8(
        torch.randn(
            n_pages, PAGE, HKV, D, device="cuda", dtype=dtypes.bf16, generator=g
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
    flops = 4 * heads * D * pairs
    nbytes = sum(query_lens) * heads * D * (1 + case["out"].element_size())
    nbytes += 2 * sum(kv_lens) * HKV * D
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
            FP8_REL_ERR[case["out"].dtype] * want.abs().max().item(),
            "small-Sq graph",
        )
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
        compare(want, case["out"], FP8_REL_ERR[dtype] * want.abs().max().item(), label)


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
def test_paged_addressing(pool_blocks, layout):
    # Shuffling or packing temporarily holds both linear pools and their rewrite.
    required_bytes = (2 if layout == "linear" else 4) * pool_blocks * PAGE * HKV * D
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
    query_lens, kv_lens = [128], [256]
    original = make_case(query_lens, kv_lens, dtypes.bf16)
    want = reference(original, query_lens, kv_lens)
    count = original["k"].shape[0]
    case = dict(original, out=torch.empty_like(original["out"]))
    ids = [pool_blocks - 1 - i for i in range(count)]
    for key in ("k", "v"):
        pool = torch.zeros(
            pool_blocks, PAGE, HKV, D, device="cuda", dtype=original[key].dtype
        )
        for logical, pid in enumerate(ids):
            pool[pid] = original[key][int(original["block_table"][0, logical])]
        case[key] = pool
    case["block_table"] = torch.tensor([ids], device="cuda", dtype=torch.int32)
    apply_layout(case, layout)
    candidates = {"reversed": partial(ua.unified_attention, **case, backend="flydsl")}
    ret = measure(candidates, case, want, query_lens, kv_lens, atol=0.055)
    return ret


# Gemma-4-31B layers: (head dim, query heads, KV heads, sliding window in keys).
SHAPES = {"full": (512, 32, 4, None), "sliding": (256, 32, 16, 1024)}
# Max |err| against the oracle: TOLERANCE of the batch's max |ref|, and
# ROW_TOLERANCE of the max |ref| of the element's own sequence and head, so a
# row of small outputs, such as a long-context average, cannot drift or vanish.
# Rounding P to FNUZ (half-step 2**-4 relative) costs a single row about 5%.
TOLERANCE = 0.04
ROW_TOLERANCE = 0.1
# One-token sequences at the decode boundaries and one without keys, plus a
# (0, 0) padding entry.
DECODE_QUERY_LENS = [1] * 9 + [0]
DECODE_KV_LENS = [1, 65, 1023, 1024, 1025, 2047, 4097, 8192, 0, 0]


def q8_gfx942(x):
    dtype = dtypes.get_dtype_fp8()
    s = x.abs().amax().clamp(min=1e-4) / torch.finfo(dtype).max
    return (x / s).to(dtype), s.reshape(1).float().to(x.device)


def make_case_gfx942(query_lens, kv_lens, shape, page=PAGE, seed=3):
    head_dim, num_heads, num_kv_heads, window = SHAPES[shape]
    g = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*size):
        return torch.randn(*size, device="cuda", dtype=dtypes.bf16, generator=g)

    pages = [(n + page - 1) // page for n in kv_lens]
    n_pages = max(1, sum(pages))
    q, qs = q8_gfx942(randn(sum(query_lens), num_heads, head_dim))
    k, ks = q8_gfx942(randn(n_pages, page, num_kv_heads, head_dim))
    v, vs = q8_gfx942(randn(n_pages, page, num_kv_heads, head_dim))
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
    # Slots past a sequence's last key hold FNUZ NaN: reading one poisons the output.
    for i, kv_len in enumerate(kv_lens):
        if kv_len % page:
            last = int(bt[i, pages[i] - 1])
            k.view(torch.uint8)[last, kv_len % page :] = 0x80
            v.view(torch.uint8)[last, kv_len % page :] = 0x80
    cu_q = torch.tensor(
        [0] + list(itertools.accumulate(query_lens)), device="cuda", dtype=torch.int32
    )
    return {
        "q": q,
        "k": k,
        "v": v,
        "out": torch.full(q.shape, float("nan"), device="cuda", dtype=dtypes.bf16),
        "cu_seqlens_q": cu_q,
        "max_seqlen_q": max(query_lens),
        "seqused_k": torch.tensor(kv_lens, device="cuda", dtype=torch.int32),
        "max_seqlen_k": max(kv_lens),
        "softmax_scale": head_dim**-0.5,
        "causal": True,
        "window_size": (-1, -1) if window is None else (window - 1, 0),
        "block_table": bt,
        "softcap": 0,
        "q_descale": qs,
        "k_descale": ks,
        "v_descale": vs,
    }


def window_of(case):
    return None if case["window_size"][0] < 0 else case["window_size"][0] + 1


def reference_gfx942(case, query_lens, kv_lens):
    """The Triton suite's fp32 oracle. A query whose position is below 0 sees
    no key; the oracle leaves its row NaN and the kernel writes zeros."""
    # Imported here: the Triton suite reads the GPU architecture at import.
    from op_tests.triton_tests.attention.test_unified_attention import (
        ref_paged_attn,
    )

    want = ref_paged_attn(
        case["q"],
        case["k"],
        case["v"],
        query_lens,
        kv_lens,
        case["block_table"],
        case["softmax_scale"],
        torch.float32,
        sliding_window=window_of(case),
        soft_cap=case["softcap"],
        q_descale=case["q_descale"],
        k_descale=case["k_descale"],
        v_descale=case["v_descale"],
        causal=case["causal"],
    )
    start = 0
    for q_len, kv_len in zip(query_lens, kv_lens):
        want[start : start + max(0, q_len - kv_len)] = 0
        start += q_len
    return want


def interleave_kv(k, v):
    """K and V as views of one [blocks, kv_heads, page, 2 * head_dim] cache,
    the layout vLLM's ROCm attention backends split into K and V."""
    num_blocks, page, num_kv_heads, head_dim = k.shape
    cache = torch.empty(
        num_blocks, num_kv_heads, page, 2 * head_dim, device=k.device, dtype=k.dtype
    )
    cache[..., :head_dim] = k.transpose(1, 2)
    cache[..., head_dim:] = v.transpose(1, 2)
    kv = cache.transpose(1, 2)
    return kv[..., :head_dim], kv[..., head_dim:]


def direct_candidate(case, kv_lens, splits=None, prefill_splits=None):
    """Launch past the support gate and dispatch policy; splits forces the
    decode split count, prefill_splits a lone sequence's KV split count."""
    from aiter.ops.flydsl import unified_attention_kernels_gfx942 as adapter

    def launch():
        return adapter._launch(
            case["q"],
            case["k"],
            case["v"],
            case["out"],
            case["cu_seqlens_q"],
            case["max_seqlen_q"],
            case["seqused_k"],
            case["max_seqlen_k"],
            case["softmax_scale"],
            window_of(case),
            case["block_table"],
            case["q_descale"],
            case["k_descale"],
            case["v_descale"],
            num_kv_heads=case["k"].shape[2],
            block_size=case["k"].shape[1],
            num_seqs=len(kv_lens),
            num_kv_splits=splits,
            num_prefill_splits=prefill_splits,
        )

    return launch


def flydsl_candidate(case, kv_lens):
    """The public wrapper, or a direct launch where dispatch cedes to Triton."""
    from aiter.ops.flydsl import unified_attention_kernels_gfx942 as adapter

    if adapter._cede_to_triton(
        case["q"].shape[-1],
        case["max_seqlen_q"],
        len(kv_lens),
        case["max_seqlen_k"],
        case["k"].shape[1],
        window_of(case),
    ):
        return direct_candidate(case, kv_lens)
    return partial(ua.unified_attention, **case, backend="flydsl")


def attended_pairs(query_lens, kv_lens, window):
    pairs = 0
    for q_len, kv_len in zip(query_lens, kv_lens):
        for pos in range(max(0, kv_len - q_len), kv_len):
            pairs += pos + 1 if window is None else min(pos + 1, window)
    return pairs


def row_max(ref, query_lens):
    """Each element's (sequence, head) max |ref|."""
    ref = ref.float().abs()
    peak = torch.zeros_like(ref)
    start = 0
    for q_len in query_lens:
        if q_len:
            rows = ref[start : start + q_len]
            peak[start : start + q_len] = rows.amax(dim=(0, 2), keepdim=True)
        start += q_len
    return peak


def zero_rows(ref):
    """(token, head) rows whose reference is zero, such as a query that sees
    no key."""
    return ref.float().abs().amax(dim=2) == 0


def allowed_err(want, query_lens):
    """The largest error allowed at each element; none in a zero row."""
    cap = TOLERANCE * want.float().abs().max().item()
    allowed = (ROW_TOLERANCE * row_max(want, query_lens)).clamp(max=cap)
    allowed[zero_rows(want)] = 0
    return allowed.clamp(min=torch.finfo(torch.float32).tiny)


def err_ratio(want, got, query_lens):
    """max |got - want| as a fraction of the error allowed there."""
    allowed = allowed_err(want, query_lens)
    return ((got.float() - want.float()).abs() / allowed).max().item()


def compare_gfx942(want, got, query_lens, name, log=True):
    """A query row whose reference is zero must be exactly zero, and every
    other element within allowed_err."""
    assert (got[zero_rows(want)] == 0).all(), f"{name}: a zero row is not zero"
    allowed = allowed_err(want, query_lens)
    err = checkAllclose(
        want.float() / allowed,
        got.float() / allowed,
        rtol=0,
        atol=1,
        tol_err_ratio=0,
        msg=name,
        printLog=log,
    )
    assert err == 0, f"{name}: {err:.3%} elements exceed the allowed error"
    return err


def assert_rejected(want, got, query_lens, name):
    """A deliberately corrupted output must fail `compare_gfx942`."""
    try:
        compare_gfx942(want, got, query_lens, name, log=False)
    except AssertionError:
        return
    raise AssertionError(f"the comparison accepted {name}")


def assert_same(a, b, name):
    err = checkAllclose(a.float(), b.float(), rtol=0, atol=0, tol_err_ratio=0, msg=name)
    assert err == 0, f"{name}: {err:.3%} elements differ"


def measure_gfx942(candidates, case, want, query_lens, kv_lens):
    _, num_heads, head_dim = case["q"].shape
    num_kv_heads = case["k"].shape[2]
    window = window_of(case)
    flops = 4 * num_heads * head_dim * attended_pairs(query_lens, kv_lens, window)
    keys_read = sum(
        kv if window is None else min(kv, q + window - 1)
        for q, kv in zip(query_lens, kv_lens)
    )
    nbytes = sum(query_lens) * num_heads * head_dim * (1 + case["out"].element_size())
    nbytes += 2 * keys_read * num_kv_heads * head_dim
    ret = {"gfx": get_gfx()}
    for name, fn in candidates.items():
        got = fn()
        err = compare_gfx942(want, got, query_lens, name)
        ret[f"{name} max err / allowed"] = err_ratio(want, got, query_lens)
        _, us = run_perftest(fn, num_rotate_args=1)
        assert us > 0, f"{name}: empty timing"
        compare_gfx942(want, got, query_lens, f"{name} after timing")
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


@benchmark()
def test_aot_matrix(shape, page, layout, path):
    """Every prebuilt attention and combine kernel loads with JIT disabled.

    Runs in the process check_aot_matrix starts in run-only mode: a launcher a
    process already compiled returns before FlyDSL's run-only cache check.
    """
    from aiter.aot.flydsl.unified_attention_gfx942 import CALLS
    from aiter.ops.flydsl import unified_attention_kernels_gfx942 as adapter

    assert adapter._run_only(), "the AOT matrix needs FLYDSL_RUNTIME_RUN_ONLY=1"
    # The AOT module's calls: a prefix chunk reaches the unified build and its
    # KV splits' combine, a decode batch the decode-only build and its combine.
    query_lens, kv_lens = CALLS["unified" if path == "prefill" else "decode"]
    case = make_case_gfx942(query_lens, kv_lens, shape, page=page, seed=23)
    want = reference_gfx942(case, query_lens, kv_lens)
    if layout == "vllm":
        case["k"], case["v"] = interleave_kv(case["k"], case["v"])
    call = direct_candidate(case, kv_lens)
    return measure_gfx942({"aot_run_only": call}, case, want, query_lens, kv_lens)


def run_aot_matrix(shapes, pages, layouts):
    rows = [
        test_aot_matrix(*values)
        for values in itertools.product(shapes, pages, layouts, ["prefill", "decode"])
    ]
    aiter.logger.info(
        "TP1 AOT matrix, run-only summary (markdown):\n%s",
        pd.DataFrame(rows).to_markdown(index=False, missingval=""),
    )


def check_aot_matrix(shapes, pages, layouts):
    """Prebuild the AOT module into an empty cache, as no aiter build does, then
    run the AOT matrix from it in a new process started in run-only mode."""
    here = os.path.dirname(os.path.abspath(__file__))
    child = (
        f"import sys; sys.path.insert(0, {here!r}); import test_unified_attention; "
        f"test_unified_attention.run_aot_matrix({list(shapes)!r}, {list(pages)!r}, "
        f"{list(layouts)!r})"
    )
    cu_num = chip_info.get_cu_num_device(torch.cuda.current_device())
    with tempfile.TemporaryDirectory() as cache:
        env = dict(os.environ, FLYDSL_RUNTIME_CACHE_DIR=cache)
        subprocess.run(
            [sys.executable, "-m", "aiter.aot.flydsl.unified_attention_gfx942"]
            + ["--cu-num", str(cu_num)],
            env=dict(env, GPU_ARCHS="gfx942"),
            check=True,
        )
        subprocess.run(
            [sys.executable, "-c", child],
            env=dict(env, FLYDSL_RUNTIME_RUN_ONLY="1"),
            check=True,
        )


@benchmark()
def test_prefill_gfx942(shape, page):
    query_lens, kv_lens = [1024, 77], [1024, 77]
    case = make_case_gfx942(query_lens, kv_lens, shape, page)
    want = reference_gfx942(case, query_lens, kv_lens)
    candidates = {"flydsl": flydsl_candidate(case, kv_lens)}
    return measure_gfx942(candidates, case, want, query_lens, kv_lens)


@benchmark()
def test_decode_gfx942(shape, page, layout):
    case = make_case_gfx942(DECODE_QUERY_LENS, DECODE_KV_LENS, shape, page)
    want = reference_gfx942(case, DECODE_QUERY_LENS, DECODE_KV_LENS)
    if layout == "vllm":
        case["k"], case["v"] = interleave_kv(case["k"], case["v"])
    candidates = {"flydsl": flydsl_candidate(case, DECODE_KV_LENS)}
    ret = measure_gfx942(candidates, case, want, DECODE_QUERY_LENS, DECODE_KV_LENS)
    # The 4097- and 8192-key rows are small next to the one-key rows; losing
    # them must still fail the comparison.
    lost = case["out"].clone()
    lost[6:8] = 0
    assert_rejected(want, lost, DECODE_QUERY_LENS, "zeroed long-context rows")
    return ret


@benchmark()
def test_mixed_batch(shape, page, scale):
    query_lens = [1000, 37, 513, 1, 1, 1, 1, 1]
    kv_lens = [1000, 4000, 1213, 1500, 3000, 64, 4097, 9]
    case = make_case_gfx942(query_lens, kv_lens, shape, page)
    if scale == "1 (Gemma-4)":
        case["softmax_scale"] = 1.0
    want = reference_gfx942(case, query_lens, kv_lens)
    _, num_heads, head_dim = case["q"].shape
    storage = torch.full(
        (sum(query_lens) + 64, num_heads, head_dim),
        float("nan"),
        device="cuda",
        dtype=dtypes.bf16,
    )
    case["out"] = storage[: sum(query_lens)]
    candidates = {"flydsl": flydsl_candidate(case, kv_lens)}
    ret = measure_gfx942(candidates, case, want, query_lens, kv_lens)
    assert torch.isnan(
        storage[sum(query_lens) :]
    ).all(), "kernel wrote beyond packed output"
    return ret


@benchmark()
def test_no_visible_key(shape, path):
    """Queries at positions below 0 see no key and write zeros: a prefill
    longer than its KV, or a decode with no KV. The blind sequence comes
    first, behind a block-table entry and unused entries that name an
    out-of-range page, so K/V loaded through column -1 faults."""
    if path == "prefill":
        query_lens, kv_lens = [64, 64], [1, 1024]
    else:
        query_lens, kv_lens = [1, 1], [0, 77]
    case = make_case_gfx942(query_lens, kv_lens, shape)
    want = reference_gfx942(case, query_lens, kv_lens)
    table = case["block_table"]
    storage = torch.full(
        (table.numel() + 1,), 1 << 30, device=table.device, dtype=table.dtype
    )
    case["block_table"] = storage[1:].view(table.shape)
    page = case["k"].shape[1]
    for i, kv_len in enumerate(kv_lens):
        used = -(-kv_len // page)
        case["block_table"][i, :used] = table[i, :used]
    candidates = {"flydsl": flydsl_candidate(case, kv_lens)}
    ret = measure_gfx942(candidates, case, want, query_lens, kv_lens)
    leaked = case["out"].clone()
    leaked[0, 0, 0] = 0.01
    assert_rejected(want, leaked, query_lens, "0.01 in a row that sees no key")
    return ret


@benchmark()
def test_overestimated_max_seqlen_q(shape):
    """A graph-capture upper bound must not misclassify a lone decode as a
    prefill and leave its output row unwritten."""
    query_lens, kv_lens = [1], [4096]
    case = make_case_gfx942(query_lens, kv_lens, shape)
    case["max_seqlen_q"] = 16
    # Singleton rank is not part of the public per-tensor descale contract.
    for name in ("q_descale", "k_descale", "v_descale"):
        case[name] = case[name].reshape(1, 1)
    want = reference_gfx942(case, query_lens, kv_lens)
    candidates = {
        "flydsl_overestimated_q": partial(
            ua.unified_attention, **case, backend="flydsl"
        )
    }
    ret = measure_gfx942(candidates, case, want, query_lens, kv_lens)

    # Exercise _launch's unified-build fallback too. Public vLLM calls slice Q
    # to real tokens, but padded storage must not resurrect the unwritten-row
    # bug for another caller.
    padding = torch.zeros(
        (3,) + tuple(case["q"].shape[1:]),
        device=case["q"].device,
        dtype=case["q"].dtype,
    )
    case["q"] = torch.cat((case["q"], padding))
    case["out"] = torch.full(
        case["q"].shape, float("nan"), device="cuda", dtype=dtypes.bf16
    )
    got = direct_candidate(case, kv_lens)()
    compare_gfx942(want, got[:1], query_lens, "padded direct launch")
    assert torch.isnan(got[1:]).all(), "padded query rows were written"
    ret["padded direct max err / allowed"] = err_ratio(want, got[:1], query_lens)
    return ret


def nan_workspace(device, numel):
    """Split partials pre-filled with NaN: one the kernel never writes poisons
    the combine."""
    return torch.full((numel,), float("nan"), device=device, dtype=torch.float32)


def check_on_nan_workspace(launch, case, want, query_lens, name):
    """Every split must write its partial before a combine reads it."""
    from aiter.ops.flydsl import unified_attention_kernels_gfx942 as adapter

    with mock.patch.object(adapter, "_workspace", nan_workspace):
        compare_gfx942(want, launch(), query_lens, name)
    case["out"].fill_(float("nan"))


@benchmark()
def test_splitk_combine(shape, splits):
    case = make_case_gfx942(DECODE_QUERY_LENS, DECODE_KV_LENS, shape)
    want = reference_gfx942(case, DECODE_QUERY_LENS, DECODE_KV_LENS)
    launch = direct_candidate(case, DECODE_KV_LENS, splits)
    check_on_nan_workspace(
        launch, case, want, DECODE_QUERY_LENS, f"{splits} splits on a NaN workspace"
    )
    ret = measure_gfx942(
        {"splitk": launch}, case, want, DECODE_QUERY_LENS, DECODE_KV_LENS
    )
    ret["splits run"] = splits
    return ret


@benchmark()
def test_prefill_splits(shape, page, chunk, splits):
    """A lone chunk whose KV range splits across workgroups, merged by the
    prefill combine; None takes the planner's count. A chunk with more queries
    than keys leaves its first rows with no key in any split."""
    query_lens, kv_lens = [chunk[0]], [chunk[1]]
    case = make_case_gfx942(query_lens, kv_lens, shape, page)
    case["softmax_scale"] = 1.0
    want = reference_gfx942(case, query_lens, kv_lens)
    case["k"], case["v"] = interleave_kv(case["k"], case["v"])
    launch = direct_candidate(case, kv_lens, prefill_splits=splits)
    check_on_nan_workspace(
        launch, case, want, query_lens, "prefill splits on a NaN workspace"
    )
    ret = measure_gfx942({"prefill_splits": launch}, case, want, query_lens, kv_lens)
    ret["splits run"] = splits or "planned"
    return ret


@benchmark()
def test_paged_addressing_gfx942(shape, boundary_gib, layout):
    query_lens, kv_lens = [1, 33], [65, 1057]
    original = make_case_gfx942(query_lens, kv_lens, shape)
    want = reference_gfx942(original, query_lens, kv_lens)
    count = original["k"].shape[0]
    first = (boundary_gib << 30) // original["k"][0].numel() + 1
    candidates, cases = {}, {}
    for name, ids in (
        ("identity", list(range(count))),
        ("reversed", list(reversed(range(count)))),
    ):
        # Pages sit above the byte boundary; the pages below them are NaN, so
        # an offset that wraps at the boundary reads poison.
        case = dict(original, out=torch.full_like(original["out"], float("nan")))
        for key in ("k", "v"):
            pool = torch.empty(
                (first + count,) + tuple(original[key].shape[1:]),
                device="cuda",
                dtype=original[key].dtype,
            )
            pool[: count + 1].view(torch.uint8).fill_(0x80)
            pool[first + torch.tensor(ids, device="cuda")] = original[key]
            case[key] = pool
        remap = first + torch.tensor(ids, device="cuda", dtype=torch.int32)
        case["block_table"] = remap[original["block_table"].long()]
        if layout == "vllm":
            case["k"], case["v"] = interleave_kv(case["k"], case["v"])
        cases[name] = case
        candidates[name] = direct_candidate(case, kv_lens)
    ret = measure_gfx942(candidates, cases["identity"], want, query_lens, kv_lens)
    assert_same(
        cases["identity"]["out"],
        cases["reversed"]["out"],
        "page permutation invariance",
    )
    ret["K pool GiB"] = cases["identity"]["k"].numel() / 2**30
    return ret


def cache_with_token_stride(dense, token_stride):
    """Same logical cache, with `token_stride` between tokens.

    A 2 GiB poison prefix sits in front of the view. An i32 product that
    sign-extends negative lands there (FNUZ NaN) instead of faulting.
    """
    blocks, page, heads, dim = dense.shape
    guard = 1 << 31
    stride = (token_stride, token_stride, dim, 1)
    span = (blocks - 1) * stride[0] + (page - 1) * stride[1] + heads * dim
    storage = torch.empty(guard + span, device=dense.device, dtype=dense.dtype)
    storage.view(torch.uint8).fill_(0x80)
    view = torch.as_strided(storage, dense.shape, stride, storage_offset=guard)
    for token in range(page):
        view[:, token].copy_(dense[:, token])
    return view


@benchmark()
def test_token_stride_overflow(shape, path):
    """Token stride 2**27 at page 32. Decode key 16 sits 2**31 into the page,
    and prefill's 32-bit offsets within the page reach 31 * 2**27, just under
    the gate's 4 GiB page limit."""
    token_stride = 1 << 27
    assert 16 * token_stride == 1 << 31
    query_lens, kv_lens = [1 if path == "decode" else 32], [32]
    case = make_case_gfx942(query_lens, kv_lens, shape, page=32)
    want = reference_gfx942(case, query_lens, kv_lens)
    dense_k, dense_v = case["k"], case["v"]
    case["k"] = cache_with_token_stride(dense_k, token_stride)
    case["v"] = cache_with_token_stride(dense_v, token_stride)
    assert torch.equal(case["k"], dense_k) and torch.equal(case["v"], dense_v)
    from aiter.ops.flydsl import unified_attention_kernels_gfx942 as adapter

    assert adapter._strides_ok(
        case["q"],
        case["k"],
        case["v"],
        case["out"],
        case["cu_seqlens_q"],
        case["seqused_k"],
        case["block_table"],
    ), "stride 2**27 passes the alignment gate"
    ret = measure_gfx942(
        {"token_stride": flydsl_candidate(case, kv_lens)},
        case,
        want,
        query_lens,
        kv_lens,
    )
    ret["token stride"] = token_stride
    return ret


def check_window_boundary():
    """The key at pos - window is excluded and pos - window + 1 included, in
    decode and through prefill KV splits."""
    for name, key, expected in (
        ("excluded", 0, 0.0),
        ("included", 1, 1.0),
    ):
        query_lens, kv_lens = [1], [1025]
        case = make_case_gfx942(query_lens, kv_lens, "sliding")
        case["q"].fill_(4)
        case["k"].zero_()
        case["v"].zero_()
        case["q_descale"].fill_(1)
        case["k_descale"].fill_(1)
        case["v_descale"].fill_(1)
        case["softmax_scale"] = 1.0
        page = case["k"].shape[1]
        physical_page = int(case["block_table"][0, key // page])
        case["k"][physical_page, key % page].fill_(4)
        case["v"][physical_page, key % page].fill_(1)
        want = reference_gfx942(case, query_lens, kv_lens)
        got = ua.unified_attention(**case, backend="flydsl")
        compare_gfx942(want, got, query_lens, f"window boundary {name}")
        observed = got.float().mean().item()
        assert abs(observed - expected) < 0.01, (name, observed)

    # Prefill positions 1024..1027 have left edges 1..4. A dominant key at 1
    # must affect only the first query, including through prefill KV splits.
    query_lens, kv_lens = [4], [1028]
    case = make_case_gfx942(query_lens, kv_lens, "sliding")
    case["q"].fill_(4)
    case["k"].zero_()
    case["v"].zero_()
    case["q_descale"].fill_(1)
    case["k_descale"].fill_(1)
    case["v_descale"].fill_(1)
    case["softmax_scale"] = 1.0
    page = case["k"].shape[1]
    physical_page = int(case["block_table"][0, 1 // page])
    case["k"][physical_page, 1 % page].fill_(4)
    case["v"][physical_page, 1 % page].fill_(1)
    want = reference_gfx942(case, query_lens, kv_lens)
    got = ua.unified_attention(**case, backend="flydsl")
    compare_gfx942(want, got, query_lens, "window boundary prefill")
    first = got[0].float().mean().item()
    rest = got[1:].float().abs().max().item()
    assert abs(first - 1.0) < 0.01 and rest < 0.01, (first, rest)
    aiter.logger.info("window boundary checks: passed")


def check_singleton_strides():
    """A size-1 dimension may have any stride, while FlyDSL keys a kernel on each
    tensor's first unit-stride dimension: a lone decode whose q and out have
    stride 1 on the token dimension, whose seqused_k is a step-2 slice and whose
    descales are expanded scalars writes what new tensors give."""
    query_lens, kv_lens = [1], [4096]
    for shape in SHAPES:
        case = make_case_gfx942(query_lens, kv_lens, shape, seed=29)
        want = ua.unified_attention(**case, backend="flydsl").clone()
        reference = reference_gfx942(case, query_lens, kv_lens)
        compare_gfx942(reference, want, query_lens, f"{shape}: new tensors")
        views = dict(case, out=torch.full_like(case["out"], float("nan")))
        for name in ("q", "out"):
            views[name] = views[name].as_strided(
                views[name].shape, (1,) + views[name].stride()[1:]
            )
        seqused_k = torch.zeros(2, device="cuda", dtype=torch.int32)
        seqused_k[0] = case["seqused_k"][0]
        views["seqused_k"] = seqused_k[::2]
        for name in ("q_descale", "k_descale", "v_descale"):
            views[name] = case[name].reshape(()).expand(1)
        got = ua.unified_attention(**views, backend="flydsl")
        assert_same(want, got, f"{shape}: singleton strides")
    aiter.logger.info("singleton-stride checks: passed")


def router_case(
    shape="full", page=PAGE, query_lens=(1, 1), kv_lens=(4096, 4096), **overrides
):
    """A supported call on CPU tensors; only the gate and the cede policy read it."""
    head_dim, num_heads, num_kv_heads, window = SHAPES[shape]
    tokens, blocks, fp8 = sum(query_lens), 4, torch.float8_e4m3fnuz
    case = {
        "q": torch.zeros(tokens, num_heads, head_dim, dtype=fp8),
        "k": torch.zeros(blocks, page, num_kv_heads, head_dim, dtype=fp8),
        "v": torch.zeros(blocks, page, num_kv_heads, head_dim, dtype=fp8),
        "out": torch.zeros(tokens, num_heads, head_dim, dtype=torch.bfloat16),
        "cu_seqlens_q": torch.tensor(
            [0, *itertools.accumulate(query_lens)], dtype=torch.int32
        ),
        "max_seqlen_q": max(query_lens),
        "seqused_k": torch.tensor(kv_lens, dtype=torch.int32),
        "max_seqlen_k": max(kv_lens),
        "softmax_scale": 1.0,
        "causal": True,
        "window_size": (-1, -1) if window is None else (window - 1, 0),
        "block_table": torch.zeros(len(query_lens), blocks, dtype=torch.int32),
        "softcap": 0,
        "q_descale": torch.ones(1),
        "k_descale": torch.ones(1),
        "v_descale": torch.ones(1),
    }
    case.update(overrides)
    return case


def check_routing():
    """Backend precedence, and the gfx942 backend's support gate, cede policy
    and AOT coverage, with stubbed kernels and CPU tensors: no GPU is needed."""
    from aiter.aot.flydsl.replay import DEVICE_PARTS
    from aiter.aot.flydsl.unified_attention_gfx942 import (
        CALLS,
        DEFAULT_SHAPES,
        _fake_kv,
        collect_jobs,
    )
    from aiter.ops.flydsl import unified_attention as entry
    from aiter.ops.flydsl import unified_attention_kernels_gfx942 as adapter
    from aiter.ops.flydsl.kernels.unified_attention_fp8_gfx942 import (
        plan_num_kv_splits,
        plan_prefill_splits,
    )

    calls = []

    def stub(name):
        def run(q, k, v, out, *args, **kwargs):
            calls.append(name)
            return out

        return run

    @contextmanager
    def host_gpu(arch):
        """get_gfx_runtime, the host's first GPU, reports ``arch``."""
        chip_info.get_gfx_runtime.cache_clear()
        try:
            with mock.patch.object(chip_info, "_detect_native", return_value=[arch]):
                yield
        finally:
            chip_info.get_gfx_runtime.cache_clear()

    def routed(arch="gfx942", env="auto", cus=304, target=None, **overrides):
        """The backends one call reaches on an ``arch`` GPU with ``cus`` CUs, for
        which FlyDSL compiles ``target`` (default ``arch``), on a host whose first
        GPU is the other arch."""
        calls.clear()
        with (
            mock.patch.object(ua, "_arch_of", return_value=arch),
            mock.patch.object(ua, "_device_of", return_value=(arch, cus)),
            mock.patch.object(entry, "_device_arch", return_value=arch),
            mock.patch.object(adapter, "_device_index", return_value=0),
            mock.patch.object(adapter, "_device_arch", return_value=arch),
            mock.patch.object(adapter, "_compile_target", return_value=target or arch),
            host_gpu("gfx950" if arch == "gfx942" else "gfx942"),
            mock.patch.object(ua, "_BACKEND_OVERRIDE", env),
        ):
            ua.unified_attention(**router_case(**overrides))
        return calls

    def raises(error, **kwargs):
        try:
            routed(**kwargs)
        except error:
            return True
        return False

    def kv(layout="plain", page=PAGE, pad=0):
        """Full-layer K and V in a cache layout; pad widens each plain row."""
        head_dim, _, num_kv_heads, _ = SHAPES["full"]
        fp8 = torch.float8_e4m3fnuz
        if layout == "plain":
            cache = torch.zeros(4, page, num_kv_heads, head_dim + pad, dtype=fp8)
            return {"k": cache[..., :head_dim], "v": cache[..., :head_dim]}
        cache = torch.zeros(4, num_kv_heads, page, 2 * head_dim, dtype=fp8)
        cache = cache.transpose(1, 2)
        return {"k": cache[..., :head_dim], "v": cache[..., head_dim:]}

    def strided_kv(token_stride, page=32):
        """Full-layer K and V with `token_stride` between tokens, on the meta
        device: a page past 4 GiB needs no storage."""
        head_dim, _, num_kv_heads, _ = SHAPES["full"]
        cache = torch.empty_strided(
            (4, page, num_kv_heads, head_dim),
            (page * token_stride, token_stride, head_dim, 1),
            dtype=torch.float8_e4m3fnuz,
            device="meta",
        )
        return {"k": cache, "v": cache}

    cpu = router_case()
    assert not adapter._devices_ok(cpu["q"], cpu["k"]), "CPU tensors are served"
    triton = SimpleNamespace(unified_attention=stub("triton"))
    fp8 = torch.float8_e4m3fnuz
    misaligned = torch.zeros(2 * 32 * 512 + 4, dtype=torch.bfloat16)[4:]
    declined = {
        "bf16 query": {"q": torch.zeros(2, 32, 512, dtype=torch.bfloat16)},
        "per-token query descale": {"q_descale": torch.ones(2)},
        "fp16 key descale": {"k_descale": torch.ones(1, dtype=torch.float16)},
        "non-unit head-dim stride": {
            "k": torch.zeros(4, PAGE, 4, 1024, dtype=fp8)[..., ::2]
        },
        "shuffled cache": {"shuffled_kv_cache": True},
        "softcap": {"softcap": 30.0},
        "sinks": {"sinks": torch.zeros(32)},
        "8-byte aligned output": {"out": misaligned.view(2, 32, 512)},
        "empty block table": {"block_table": torch.zeros(2, 0, dtype=torch.int32)},
        "page past 4 GiB": strided_kv(1 << 28),
    }
    with (
        mock.patch.dict(
            sys.modules, {"aiter.ops.triton.attention.unified_attention": triton}
        ),
        mock.patch.object(adapter, "_devices_ok", return_value=True),
        mock.patch.object(adapter, "_launch", side_effect=stub("flydsl")),
    ):
        # An explicit backend beats the environment, and only a call that
        # reads an invalid environment value raises: importing does not.
        with mock.patch.dict(os.environ, {"AITER_UNIFIED_ATTENTION_BACKEND": "bogus"}):
            importlib.reload(ua)
        importlib.reload(ua)
        assert routed() == ["flydsl"]
        assert routed(env="triton") == ["triton"]
        assert routed(env="flydsl", backend="triton") == ["triton"]
        assert routed(env="bogus", backend="gluon") == ["triton"]
        assert raises(ValueError, env="bogus")
        assert raises(ValueError, backend="bogus")
        # Other archs never launch the gfx942 kernel.
        assert routed(arch="gfx950") == ["triton"]
        assert raises(RuntimeError, arch="gfx950", backend="flydsl")
        # The query's GPU decides, not the host's first GPU, and FlyDSL must
        # compile for it.
        assert routed(target="gfx950") == ["triton"]
        assert raises(RuntimeError, target="gfx950", backend="flydsl")
        # Auto routing tries the kernel on 304-CU parts only.
        assert routed(cus=228) == ["triton"]
        assert routed(cus=228, backend="flydsl") == ["flydsl"]
        # A call with no query token has nothing to write or launch.
        empty = {"query_lens": (0,), "kv_lens": (16384,), "max_seqlen_q": 256}
        assert routed(**empty) == []
        assert routed(**empty, backend="flydsl") == []
        for name, overrides in declined.items():
            assert routed(**overrides) == ["triton"], name
            assert raises(RuntimeError, backend="flydsl", **overrides), name
        # Page 32 at token stride 2**27 spans just under 4 GiB.
        assert routed(**strided_kv(1 << 27)) == ["flydsl"]
        # Run-only mode serves only the prebuilt layouts; a padded cache
        # (strides 67584, 2112, 528 at page 32) would miss the cache.
        padded = kv(page=32, pad=16)
        assert routed(**padded) == ["flydsl"]
        with run_only_env():
            assert routed(**padded) == ["triton"]
            assert routed(**kv(page=32)) == ["flydsl"]
            assert routed(**kv("vllm", page=32)) == ["flydsl"]
        # So would a block table with row stride 1, such as a one-column
        # table allocated on its own: FlyDSL keys a tensor on its first
        # unit-stride dimension. One column of a wider table is prebuilt.
        one_page = {"shape": "sliding", "page": 32, "kv_lens": (20, 20)}
        alone = torch.zeros(2, 1, dtype=torch.int32)
        column = torch.zeros(2, 4, dtype=torch.int32)[:, :1]
        assert routed(**one_page, block_table=alone) == ["flydsl"]
        with run_only_env():
            assert routed(**one_page, block_table=alone) == ["triton"]
            assert routed(**one_page, block_table=column) == ["flydsl"]
            # A one-row table's row stride is free: it launches as the width.
            row = torch.zeros(4, dtype=torch.int32).as_strided((1, 4), (1, 1))
            lone = {"query_lens": (1,), "kv_lens": (4096,)}
            assert routed(**lone, block_table=row) == ["flydsl"]
        # One boundary per cede rule: tiny head-512 decode, sliding decode past
        # 47 sequences at page 32 and 57 at page 64, a short fresh prefill, and
        # a mixed batch's short chunk.
        assert routed(kv_lens=(1024, 1024)) == ["triton"]
        for page, served in ((32, 47), (64, 57)):
            for seqs, backend in ((served, "flydsl"), (served + 1, "triton")):
                lens = {"query_lens": (1,) * seqs, "kv_lens": (1024,) * seqs}
                assert routed(shape="sliding", page=page, **lens) == [backend], (
                    page,
                    seqs,
                )
        assert routed(query_lens=(256,), kv_lens=(256,)) == ["triton"]
        assert routed(query_lens=(384,), kv_lens=(384,)) == ["flydsl"]
        assert routed(query_lens=(128, 1), kv_lens=(16384, 4096)) == ["triton"]
        assert routed(query_lens=(256, 1), kv_lens=(16384, 4096)) == ["flydsl"]
    # A fresh prefill never splits its KV range; a short chunk over a long
    # prefix does.
    assert plan_prefill_splits(4096, 4096, 4096, 32, 4, None, 512, 304) == 1
    assert plan_prefill_splits(16, 4096, 16, 32, 4, None, 512, 304) > 1
    # The AOT module makes its jobs for the CU count it is given, and each of
    # its calls plans more than one split on every gfx942 part and partition
    # mode, so its replay reaches both combines there.
    (_, decode_kv), (chunk_q, chunk_kv) = CALLS["decode"], CALLS["unified"]
    parts = {cus for _, cus in DEVICE_PARTS["gfx942"]} | {304 // n for n in (2, 4, 8)}
    for cus in sorted(parts):
        jobs = collect_jobs([], SimpleNamespace(cu_num=cus))
        assert {job["cu_num"] for job in jobs} == {cus}, cus
        for head_dim, num_heads, num_kv_heads, window in SHAPES.values():
            decode = plan_num_kv_splits(
                len(decode_kv),
                max(decode_kv),
                num_kv_heads,
                window,
                head_dim,
                decode_only=True,
                num_cus=cus,
            )
            chunk = plan_prefill_splits(
                max(chunk_q),
                max(chunk_kv),
                sum(chunk_q),
                num_heads,
                num_kv_heads,
                window,
                head_dim,
                cus,
            )
            assert decode > 1 and chunk > 1, (cus, head_dim, decode, chunk)
    # The gate's prebuilt strides are the layouts AOT compiles.
    for entries in DEFAULT_SHAPES.values():
        for _, num_kv_heads, head_dim, _ in entries:
            for page in adapter._PAGE_SIZES:
                for layout in adapter.KV_LAYOUTS:
                    k, v = _fake_kv(layout, page, num_kv_heads, head_dim)
                    want = adapter.kv_layout_strides(
                        layout, page, num_kv_heads, head_dim
                    )
                    assert k.stride()[:3] == v.stride()[:3] == want, (layout, page)
    aiter.logger.info("routing and support-gate checks: passed")


def main_gfx942():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="FP8 unified attention correctness and warm-buffer timing sweep",
    )
    parser.add_argument(
        "--shape", choices=list(SHAPES), nargs="+", default=list(SHAPES)
    )
    parser.add_argument(
        "--page", type=int, choices=[32, 64], nargs="+", default=[32, 64]
    )
    parser.add_argument(
        "--layout", choices=["plain", "vllm"], nargs="+", default=["plain", "vllm"]
    )
    parser.add_argument("--splits", type=int, nargs="+", default=[1, 5, 16, 64])
    parser.add_argument("--boundary-gib", type=int, nargs="+", default=[2, 4])
    args = parser.parse_args()
    check_aot_matrix(args.shape, args.page, args.layout)
    sweeps = [
        ("prefill", test_prefill_gfx942, itertools.product(args.shape, args.page)),
        (
            "decode",
            test_decode_gfx942,
            itertools.product(args.shape, args.page, args.layout),
        ),
        (
            "mixed batch",
            test_mixed_batch,
            itertools.product(args.shape, args.page, ["1/sqrt(d)", "1 (Gemma-4)"]),
        ),
        (
            "no visible key",
            test_no_visible_key,
            itertools.product(args.shape, ["prefill", "decode"]),
        ),
        (
            "overestimated max query length",
            test_overestimated_max_seqlen_q,
            itertools.product(args.shape),
        ),
        (
            "split-K combine",
            test_splitk_combine,
            itertools.product(args.shape, args.splits),
        ),
        (
            "prefill KV splits",
            test_prefill_splits,
            itertools.product(
                args.shape,
                args.page,
                [(16, 1500), (37, 4096), (300, 3000), (320, 1024), (64, 20)],
                [None, 3, 8],
            ),
        ),
        (
            "paged addressing",
            test_paged_addressing_gfx942,
            itertools.product(args.shape, args.boundary_gib, args.layout),
        ),
        (
            "token stride overflow",
            test_token_stride_overflow,
            itertools.product(args.shape, ["prefill", "decode"]),
        ),
    ]
    for name, fn, parameters in sweeps:
        rows = [fn(*values) for values in parameters]
        df = pd.DataFrame(rows)
        aiter.logger.info(
            "%s summary (markdown):\n%s",
            name,
            df.to_markdown(index=False, missingval=""),
        )
    check_window_boundary()
    check_singleton_strides()
    aiter.logger.info(
        "PASS: all unified-attention test groups; all candidate timings non-zero"
    )


def main():
    check_routing()
    arch = get_gfx_runtime()
    if get_gfx() == "gfx942" and arch == "gfx942":
        main_gfx942()
        return
    if get_gfx() != "gfx950" or arch != "gfx950":
        aiter.logger.warning(
            "FlyDSL unified attention requires gfx942 or gfx950; skipping "
            "(build=%s, attached=%s)",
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
            "decode",
            test_decode,
            itertools.product(args.dtype, args.decode_depth, args.layout),
        ),
        # The 65537-page pool puts page 65536 at byte offset 2**31.
        (
            "paged addressing",
            test_paged_addressing,
            itertools.product([65535, 65537], args.layout),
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
        check_auto_occupancy_guard(dtype)
        check_auto_precheck(dtype)
        check_bucket_crossings(dtype)
        check_uniform_capture_ragged_replay(dtype)
    aiter.logger.info(
        "PASS: all unified-attention test groups; all candidate timings non-zero"
    )


if __name__ == "__main__":
    main()
