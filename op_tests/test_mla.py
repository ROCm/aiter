# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import itertools
import os
import random

import numpy as np
import pandas as pd
import pytest
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx, get_gfx_runtime, get_num_xcds
from aiter.ops.triton.utils.device_info import get_num_sms
from aiter.test_common import benchmark, checkAllclose, run_perftest

torch.set_default_device("cuda")
torch.set_printoptions(sci_mode=False)

# current supported case in decode MLA: mtp == 0, 1, 2, 3 (decode_qlen = 1, 2, 3, 4)
# qdtype bf16, kdtype bf16: nhead16, nhead128
# qdtype fp8, kdtype fp8: nhead16, nhead128


def check_support(dtype, kv_dtype, nhead):
    return not (dtype == dtypes.fp8 and kv_dtype == dtypes.bf16)


def check_asm_decode_rejects_unsupported_widths():
    """The gfx942/gfx950 decode kernels take no row width: they assume 576-wide
    rows (656 bytes per packed byte-KV token, dense within a page) and 512-wide
    outputs."""
    batch_size, nhead, ctx_lens = 4, 16, 300
    qo_indptr = torch.arange(batch_size + 1, dtype=torch.int)
    kv_indptr = qo_indptr * ctx_lens
    kv_indices = torch.arange(batch_size * ctx_lens, dtype=torch.int)
    kv_last_page_lens = torch.ones(batch_size, dtype=torch.int)
    scale = torch.ones(1, dtype=torch.float)

    def decode(q, kv_buffer, v_head_dim=512):
        out = torch.empty((batch_size, nhead, v_head_dim), dtype=torch.bfloat16)
        aiter.mla.mla_decode_fwd(
            q,
            kv_buffer,
            out,
            qo_indptr,
            kv_indptr,
            kv_indices,
            kv_last_page_lens,
            1,
            q_scale=scale,
            kv_scale=scale,
        )

    for dtype, kvtype in [
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, dtypes.fp8),
        (dtypes.fp8, dtypes.fp8),
    ]:
        q = torch.randn((batch_size, nhead, 512)).to(dtype)
        kv_buffer = torch.randn((batch_size * ctx_lens, 1, 1, 512)).to(kvtype)
        with pytest.raises(RuntimeError, match="576-element MLA rows"):
            decode(q, kv_buffer)

    q = torch.randn((batch_size, nhead, 576), dtype=torch.bfloat16)
    kv_buffer = torch.randn((batch_size * ctx_lens, 1, 1, 576), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="only support v_head_dim 512"):
        decode(q, kv_buffer, v_head_dim=256)
    # 512 fp8 latent + 4 fp32 scales per token, without the 64 bf16 RoPE elements.
    with pytest.raises(RuntimeError, match="byte KV must be"):
        decode(q, torch.zeros((batch_size * ctx_lens, 528), dtype=torch.uint8))
    # The right shape, but every page aliases a single byte.
    with pytest.raises(RuntimeError, match=r"byte KV must be.*stride\(1\) 0 "):
        decode(q, torch.zeros(1, dtype=torch.uint8).expand(batch_size * ctx_lens, 656))

    # mla_decode_fwd sizes splitData from the output, so only a direct call can
    # pair a 512-wide output with a narrower splitData.
    num_kv_splits, num_kv_splits_indptr = aiter.mla.get_meta_param(
        None, batch_size, batch_size * ctx_lens, nhead, 1, torch.bfloat16
    )
    with pytest.raises(RuntimeError, match="splitData with v_head_dim 512"):
        aiter.mla_decode_stage1_asm_fwd(
            q,
            kv_buffer,
            qo_indptr,
            kv_indptr,
            kv_indices,
            kv_last_page_lens,
            num_kv_splits_indptr=num_kv_splits_indptr,
            work_meta_data=None,
            work_indptr=None,
            work_info_set=None,
            max_seqlen_q=1,
            page_size=1,
            nhead_kv=1,
            softmax_scale=1.0 / 576**0.5,
            splitData=torch.empty(
                (batch_size, num_kv_splits, nhead, 256), dtype=torch.float
            ),
            splitLse=torch.empty(
                (batch_size, num_kv_splits, nhead, 1), dtype=torch.float
            ),
            output=torch.empty((batch_size, nhead, 512), dtype=torch.bfloat16),
        )


def check_merges_only_written_splits(
    dtype, nhead: int, tile: int, qlen: int = 1, causal: bool = True
) -> None:
    """Decode with more KV splits than a row's KV fills: stage 2 must merge only
    the splits stage 1 wrote. Stage 1 deals `tile`-token KV tiles to the splits.
    The split buffers come from torch.empty, so they are pre-filled with NaN to
    make an unwritten split visible."""
    batch_size, num_kv_splits = 260, 5
    kv_lora_rank, qk_rope_head_dim = 512, 64
    qk_head_dim = kv_lora_rank + qk_rope_head_dim
    # One or two tiles per row, never all 5 splits.
    kv_lens = torch.randint(tile // 2 + 1, 2 * tile, (batch_size,), dtype=torch.int)
    qo_indptr = torch.arange(batch_size + 1, dtype=torch.int) * qlen
    kv_indptr = torch.zeros(batch_size + 1, dtype=torch.int)
    kv_indptr[1:] = torch.cumsum(kv_lens, dim=0)
    total_kv = int(kv_indptr[-1])
    kv_indices = torch.randperm(total_kv, dtype=torch.int)
    kv_last_page_lens = torch.ones(batch_size, dtype=torch.int)
    q = torch.randn((batch_size * qlen, nhead, qk_head_dim)).to(dtype)
    kv_buffer = torch.randn((total_kv, 1, 1, qk_head_dim)).to(dtype)
    sm_scale = 1.0 / qk_head_dim**0.5
    scale = torch.ones(1, dtype=torch.float) if dtype == dtypes.fp8 else None

    ref, ref_lse = torch_mla_extend(
        q,
        kv_buffer.view(total_kv, 1, qk_head_dim),
        qo_indptr,
        kv_indptr,
        kv_indices,
        sm_scale,
        kv_lora_rank,
        qk_rope_head_dim,
        torch.bfloat16,
        is_causal=causal,
        q_scale=scale,
        kv_scale=scale,
    )

    for shape in (
        (batch_size * qlen, num_kv_splits, nhead, kv_lora_rank),
        (batch_size * qlen, num_kv_splits, nhead, 1),
    ):
        torch.full(shape, float("nan"), dtype=torch.float)
    out = torch.empty((batch_size * qlen, nhead, kv_lora_rank), dtype=torch.bfloat16)
    _, lse = aiter.mla.mla_decode_fwd(
        q,
        kv_buffer,
        out,
        qo_indptr,
        kv_indptr,
        kv_indices,
        kv_last_page_lens,
        qlen,
        sm_scale=sm_scale,
        num_kv_splits=num_kv_splits,
        q_scale=scale,
        kv_scale=scale,
        return_lse=True,
        causal=causal,
    )
    msg = f"{dtype} gqa{nhead} qlen{qlen} causal={causal} short-KV multi-split"
    assert torch.isfinite(out).all(), f"{msg}: merged a split stage 1 never wrote"
    assert torch.isfinite(lse).all(), f"{msg}: merged a split stage 1 never wrote"
    tol = 5e-2 if dtype == dtypes.fp8 else 1e-2
    checkAllclose(ref.float(), out.float(), rtol=tol, atol=tol, msg=msg)
    checkAllclose(ref_lse, lse, msg=f"{msg} lse")
    cal_diff(ref, out, msg, use_fp8=dtype == dtypes.fp8)
    cal_diff(ref_lse, lse, f"{msg} lse")


def check_fp8_gqa16_multi_tile_output() -> None:
    """gfx950 fp8 gqa16 decode, one row with 3 KV tiles, after a cache flush.
    A wave must not refill an LDS KV slot while another wave still reads V
    from it. A cache flush before each call makes this race likely."""
    nhead, kv_lora_rank, qk_head_dim, num_kv = 16, 512, 576, 65536
    sm_scale = 1.0 / 16
    one = torch.ones(1, dtype=torch.float)
    q = (torch.randn((1, nhead, qk_head_dim)) * 3).to(dtypes.fp8)
    kv_buffer = torch.randn((num_kv, qk_head_dim)).to(dtypes.fp8)
    flush = torch.zeros(64 << 20)
    out = torch.empty((1, nhead, kv_lora_rank), dtype=torch.bfloat16)
    num_bad = 0
    for kv_len in range(257, 385):
        kv_indices = torch.randperm(num_kv)[:kv_len].int()
        flush.sum()
        aiter.mla.mla_decode_fwd(
            q,
            kv_buffer.view(-1, 1, 1, qk_head_dim),
            out,
            torch.arange(2, dtype=torch.int),
            torch.tensor([0, kv_len], dtype=torch.int),
            kv_indices,
            torch.ones(1, dtype=torch.int),
            1,
            sm_scale=sm_scale,
            q_scale=one,
            kv_scale=one,
            num_kv_splits=1,
            num_kv_splits_indptr=torch.tensor([0, 1], dtype=torch.int),
        )
        k = kv_buffer[kv_indices.long()].float()
        ref = torch.softmax(q[0].float() @ k.T * sm_scale, -1) @ k[:, :kv_lora_rank]
        err = (out[0].float() - ref).abs().max() / ref.abs().max()
        num_bad += int(err > 0.05)
    assert num_bad == 0, f"{num_bad} of 128 rows wrong after a cache flush"


PS16_CASES = [
    ("B1 8K", [8192], {}, True),
    ("B16 2K", [2048] * 16, {}, True),
    ("B16 8K", [8192] * 16, {}, True),
    ("B32 8K causal", [8192] * 32, {"causal": True}, True),
    ("B64 64", [64] * 64, {}, True),
    ("B64 1000", [1000] * 64, {}, True),
    ("B64 8K", [8192] * 64, {}, True),
    ("B128 mixed", [1, 17, 300, 2048, 5000, 9000, 31, 4096] * 16, {}, True),
    ("B256 2K", [2048] * 256, {}, True),
    ("B16 32K", [32768] * 16, {}, True),
    ("B16 2K, metadata for 1024 requests", [2048] * 16, {"max_bs": 1024}, True),
    ("B16 32K, metadata for 1024 requests", [32768] * 16, {"max_bs": 1024}, True),
    ("B16 2K q/kv scale", [2048] * 16, {"q_scale": 0.5, "kv_scale": 0.37}, True),
    ("B16 2K KV rows past 4 GiB", [2048] * 16, {"pool": 4_200_000}, True),
    ("B16 2K return_lse", [2048] * 16, {"return_lse": True}, False),
    ("B16 2K 32 heads", [2048] * 16, {"nhead": 32}, False),
]


def check_ps16_two_streams():
    """Fused-reduce decode on two streams at once gives the bits of the serial runs."""
    nhead, d, dv, bs = 16, 576, 512, 16
    kv_lens = [2048] * bs
    total = sum(kv_lens)

    def make(seed):
        torch.manual_seed(seed)
        q = (torch.randn(bs, nhead, d) * 0.5).to(torch.bfloat16)
        kv = (torch.randn(total, d) * 0.5).to(torch.bfloat16)
        qo = torch.arange(bs + 1, dtype=torch.int32)
        kvp = torch.tensor([0] + kv_lens, dtype=torch.int32).cumsum(0).to(torch.int32)
        kvi = torch.randperm(total).to(torch.int32)
        lpl = torch.ones(bs, dtype=torch.int32)
        info = aiter.get_mla_metadata_info_v1(
            1024,
            1,
            nhead,
            torch.bfloat16,
            torch.bfloat16,
            is_sparse=False,
            fast_mode=True,
        )
        work = [torch.empty(sz, dtype=dt) for sz, dt in info]
        aiter.get_mla_metadata_v1(
            qo,
            kvp,
            lpl,
            nhead,
            1,
            False,
            *[work[i] for i in (0, 2, 1, 3, 4, 5)],
            page_size=1,
            kv_granularity=16,
            max_seqlen_qo=1,
            uni_seqlen_qo=1,
            fast_mode=True,
            dtype_q=torch.bfloat16,
            dtype_kv=torch.bfloat16,
        )
        o = torch.empty(bs, nhead, dv, dtype=torch.bfloat16)

        def call():
            aiter.mla.mla_decode_fwd(
                q,
                kv.view(-1, 1, 1, d),
                o,
                qo,
                kvp,
                kvi,
                lpl,
                1,
                sm_scale=d**-0.5,
                work_meta_data=work[0],
                work_indptr=work[1],
                work_info_set=work[2],
                reduce_indptr=work[3],
                reduce_final_map=work[4],
                reduce_partial_map=work[5],
            )

        return call, o

    def ndiff(outs, ref):
        return sum(
            int((o.view(torch.int16) != r.view(torch.int16)).sum())
            for o, r in zip(outs, ref)
        )

    saved = os.environ.get("AITER_MLA_DECODE_PS16")
    os.environ["AITER_MLA_DECODE_PS16"] = "1"
    try:
        (c0, o0), (c1, o1) = make(51), make(52)
        calls, outs = (c0, c1), (o0, o1)
        st = [torch.cuda.Stream(), torch.cuda.Stream()]
        ref = []
        for k in (0, 1):
            with torch.cuda.stream(st[k]):
                calls[k]()
                ref.append(outs[k].clone())
            st[k].synchronize()
        diff = 0
        for _ in range(3):
            for k in (0, 1):
                with torch.cuda.stream(st[k]):
                    calls[k]()
            torch.cuda.synchronize()
            diff += ndiff(outs, ref)
        n = 20
        graphs = [torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()]
        slots = [torch.empty((n,) + o0.shape, dtype=o0.dtype) for _ in (0, 1)]
        for k in (0, 1):
            with (
                torch.cuda.stream(st[k]),
                torch.cuda.graph(graphs[k], stream=st[k]),
            ):
                for i in range(n):
                    calls[k]()
                    slots[k][i].copy_(outs[k])
        torch.cuda.synchronize()
        for _ in range(5):
            for k in (0, 1):
                with torch.cuda.stream(st[k]):
                    graphs[k].replay()
            torch.cuda.synchronize()
            diff += ndiff(slots, [r.expand_as(s) for r, s in zip(ref, slots)])
    finally:
        if saved is None:
            os.environ.pop("AITER_MLA_DECODE_PS16", None)
        else:
            os.environ["AITER_MLA_DECODE_PS16"] = saved
    print(
        f"[ps16 two streams] differing values {diff}: {'pass' if diff == 0 else 'FAIL'}"
    )
    return diff == 0


def check_ps16_prebuilt_decode(name, kv_lens, kw, expect_used):
    """AITER_MLA_DECODE_PS16=1 vs =0 through mla_decode_fwd, bit for bit; changing one KV row must change the output."""
    nhead, d, dv = kw.get("nhead", 16), 576, 512
    bs, total = len(kv_lens), sum(kv_lens)
    pool = max(kw.get("pool", total), total)
    torch.manual_seed(bs)
    q = (torch.randn(bs, nhead, d) * 0.5).to(torch.bfloat16)
    kv = (torch.randn(pool, d) * 0.5).to(torch.bfloat16)
    qo = torch.arange(bs + 1, dtype=torch.int32)
    kvp = torch.tensor([0] + kv_lens, dtype=torch.int32).cumsum(0).to(torch.int32)
    kvi = (pool - total + torch.randperm(total)).to(torch.int32)
    lpl = torch.ones(bs, dtype=torch.int32)
    q_scale = torch.full((1,), kw.get("q_scale", 1.0))
    kv_scale = torch.full((1,), kw.get("kv_scale", 1.0))
    work = [
        torch.empty(sz, dtype=dt)
        for sz, dt in aiter.get_mla_metadata_info_v1(
            max(bs, kw.get("max_bs", bs)),
            1,
            nhead,
            torch.bfloat16,
            torch.bfloat16,
            is_sparse=False,
            fast_mode=True,
        )
    ]
    aiter.get_mla_metadata_v1(
        qo,
        kvp,
        lpl,
        nhead,
        1,
        False,
        *[work[i] for i in (0, 2, 1, 3, 4, 5)],
        page_size=1,
        kv_granularity=16,
        max_seqlen_qo=1,
        uni_seqlen_qo=1,
        fast_mode=True,
        dtype_q=torch.bfloat16,
        dtype_kv=torch.bfloat16,
    )
    stage1, reduce = aiter.mla_decode_stage1_asm_fwd, aiter.mla_reduce_v1
    calls, reduces = [], []

    def spy(*a, **k):
        calls.append(1)
        return stage1(*a, **k)

    def spy_reduce(*a, **k):
        reduces.append(1)
        return reduce(*a, **k)

    def run(flag, kv_):
        os.environ["AITER_MLA_DECODE_PS16"] = flag
        o = torch.full((bs, nhead, dv), 7.0, dtype=torch.bfloat16)
        ret = aiter.mla.mla_decode_fwd(
            q,
            kv_.view(-1, 1, 1, d),
            o,
            qo,
            kvp,
            kvi,
            lpl,
            1,
            sm_scale=d**-0.5,
            q_scale=q_scale,
            kv_scale=kv_scale,
            causal=kw.get("causal", False),
            work_meta_data=work[0],
            work_indptr=work[1],
            work_info_set=work[2],
            reduce_indptr=work[3],
            reduce_final_map=work[4],
            reduce_partial_map=work[5],
            return_lse=kw.get("return_lse", False),
        )
        torch.cuda.synchronize()
        lse = ret[1] if kw.get("return_lse") else torch.zeros(1)
        return o.view(torch.int16).clone(), lse.view(torch.int32).clone()

    saved = os.environ.get("AITER_MLA_DECODE_PS16")
    aiter.mla_decode_stage1_asm_fwd = spy
    aiter.mla_reduce_v1 = spy_reduce
    try:
        ref_o, ref_l = run("0", kv)
        n0, r0 = len(calls), len(reduces)
        new_o, new_l = run("1", kv)
        used, merged = len(calls) == n0, len(reduces) == r0
        again_o, _ = run("1", kv)
        kv_bad = kv.clone()
        kv_bad[kvi[0]] += 1.0
        bad_o, _ = run("1", kv_bad)
    finally:
        aiter.mla_decode_stage1_asm_fwd = stage1
        aiter.mla_reduce_v1 = reduce
        if saved is None:
            os.environ.pop("AITER_MLA_DECODE_PS16", None)
        else:
            os.environ["AITER_MLA_DECODE_PS16"] = saved
    nd_o, nd_l = int((ref_o != new_o).sum()), int((ref_l != new_l).sum())
    nd_o += int((ref_o != again_o).sum())
    nd_bad = int((ref_o[0] != bad_o[0]).sum())
    ok = nd_o == 0 and nd_l == 0 and nd_bad > 0 and used == expect_used
    # The merged kernel follows kn_mla_reduce_v1, taken when the metadata is sized for many requests.
    ok = ok and merged == (used and bs == 16 and "max_bs" in kw)
    print(
        f"[ps16 {name}] prebuilt kernel {'used' if used else 'not used'}"
        f"{', reduce merged' if merged else ''}: output diff {nd_o}, "
        f"lse diff {nd_l}, changed-KV-row diff {nd_bad}: {'pass' if ok else 'FAIL'}"
    )
    return ok


def cal_diff(
    x: torch.Tensor, y: torch.Tensor, name: str, use_fp8: bool = False
) -> None:
    x, y = x.double(), y.double()
    ((x - y) * (x - y)).mean().sqrt().item()
    cos_diff = 1 - 2 * (x * y).sum().item() / max((x * x + y * y).sum().item(), 1e-12)
    (x - y).abs().max().item()
    # print(f"{name}: {cos_diff=}, {RMSE=}, {amax_diff=}")
    if use_fp8:
        assert cos_diff < 3e-2
    else:
        assert cos_diff < 1e-5


def ref_masked_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
    dtype,
    is_causal=True,
    q_scale=None,
    kv_scale=None,
    fp8_p_scale=None,
) -> torch.Tensor:
    if q_scale is not None:
        scale = scale * q_scale
    if kv_scale is not None:
        scale = scale * kv_scale
    attn_weights = torch.einsum("qhd,khd->hqk", query.float(), key.float()) * scale
    if is_causal:
        s_q = query.shape[0]
        s_k = key.shape[0]
        # Float like attn_weights: fp8 has no masked_fill_.
        attn_bias = torch.zeros(s_q, s_k, dtype=torch.float)
        temp_mask = torch.ones(s_q, s_k, dtype=torch.bool).tril(diagonal=s_k - s_q)
        attn_bias.masked_fill_(temp_mask.logical_not(), float("-inf"))
        attn_weights += attn_bias
    lse = attn_weights.logsumexp(dim=-1)
    m = attn_weights.max(-1).values
    attn_weights_exp = torch.exp(attn_weights - m.unsqueeze(-1))
    denom = attn_weights_exp.sum(-1)
    if fp8_p_scale is not None:
        attn_weights_exp = (attn_weights_exp * fp8_p_scale).to(dtypes.fp8).float()

    out = torch.einsum("hqk,khd->qhd", attn_weights_exp, value.float())
    out = out / denom.transpose(0, 1).unsqueeze(-1)
    if fp8_p_scale is not None:
        out = out / fp8_p_scale
    if kv_scale is not None:
        out = out * kv_scale
    return out.to(dtype), lse


def torch_mha_extend(
    q,  # [total_q, nheads, headdim_q]
    k,  # [num_page * page_size, nhead_kv, qk_head_dim]
    v,  # [num_page * page_size, nhead_kv, qk_head_dim]
    qo_indptr,
    kv_indptr,
    kv_indices,
    sm_scale,
    dtype,
):
    qs = torch.tensor_split(q, qo_indptr.tolist()[1:])
    ks = torch.tensor_split(k, kv_indptr.tolist()[1:])
    vs = torch.tensor_split(v, kv_indptr.tolist()[1:])
    bs = qo_indptr.shape[0] - 1

    os = []
    for i in range(bs):
        q = qs[i]
        k = ks[i]
        v = vs[i]
        o, _ = ref_masked_attention(q, k, v, sm_scale, dtype)
        os.append(o)
    o = torch.concat(os)
    return o


def torch_mla_extend(
    q,  # [total_q, nheads, headdim_q]
    kvc_cache,  # [num_page * page_size, nhead_kv, qk_head_dim]
    qo_indptr,
    kv_indptr,
    kv_indices,
    sm_scale,
    kv_lora_rank,
    qk_rope_head_dim,
    dtype,
    is_causal=True,
    q_scale=None,
    kv_scale=None,
):
    fp8_p_scale = 1.0 if q.dtype == dtypes.fp8 else None
    qs = torch.tensor_split(q, qo_indptr.tolist()[1:])
    kvc = torch.index_select(kvc_cache, 0, kv_indices)
    kvs = torch.tensor_split(kvc, kv_indptr.tolist()[1:])
    bs = qo_indptr.shape[0] - 1

    os = []
    lses = []
    for i in range(bs):
        kvc = kvs[i]
        q = qs[i]
        k = kvc
        v, _ = torch.split(kvc, [kv_lora_rank, qk_rope_head_dim], dim=-1)
        o, lse = ref_masked_attention(
            q,
            k,
            v,
            sm_scale,
            dtype,
            is_causal=is_causal,
            q_scale=q_scale,
            kv_scale=kv_scale,
            fp8_p_scale=fp8_p_scale,
        )
        os.append(o)
        lses.append(lse)
    o = torch.concat(os)
    lse = torch.concat(lses, dim=1).transpose(0, 1)
    return o, lse


@benchmark()
def test_mla(
    ctx_lens,
    batch_size,
    nhead,
    kv_lora_rank,
    qk_nope_head_dim,
    qk_rope_head_dim,
    v_head_dim,
    dtype,
    kvtype,
    page_size,
    varlen,
    decode_qlen,
    split_per_batch=None,
    return_lse=False,
    is_causal=True,
    sequential_page_indices=False,
):
    ret = {}

    kv_max_sz = (
        65536 * 32
    )  # calculated by rest of mem after weight loaded in frameworks
    num_page = (kv_max_sz + page_size - 1) // page_size

    qo_indptr = torch.zeros(batch_size + 1, dtype=torch.int)
    kv_indptr = torch.zeros(batch_size + 1, dtype=torch.int)
    seq_lens_qo = torch.empty(batch_size, dtype=torch.int)
    seq_lens_kv = torch.empty(batch_size, dtype=torch.int)
    kv_last_page_lens = torch.ones(batch_size, dtype=torch.int)
    if varlen:
        for i in range(batch_size):
            seq_lens_kv[i] = max(random.normalvariate(ctx_lens, ctx_lens / 2), ctx_lens)
            seq_lens_qo[i] = max(
                min(random.normalvariate(ctx_lens, ctx_lens / 2), ctx_lens), 1
            )
    else:
        seq_lens_kv.fill_(ctx_lens)
        seq_lens_qo.fill_(ctx_lens)
    kv_indptr[1 : batch_size + 1] = torch.cumsum(seq_lens_kv, dim=0)
    if sequential_page_indices:
        # page_id == logical token index; needs pool >= ctx and byte offset can exceed 2^32
        num_page = max(num_page, kv_indptr[-1].item() + 10000)
    n_kv_idx = kv_indptr[-1].item() + 10000
    if sequential_page_indices:
        kv_indices = torch.arange(n_kv_idx, dtype=torch.int)
    else:
        kv_indices = torch.randint(0, num_page, (n_kv_idx,), dtype=torch.int)
    qo_indptr[1 : batch_size + 1] = torch.cumsum(seq_lens_qo, dim=0)
    max_seqlen_qo = seq_lens_qo.max().item()
    max_seqlen_kv = seq_lens_kv.max().item()
    total_qo = qo_indptr[-1].item()
    total_kv = kv_indptr[-1].item()
    kv_buffer = torch.randn(
        (num_page * page_size, 1, kv_lora_rank + qk_rope_head_dim),
        dtype=torch.bfloat16,
    )

    # for none absorb (mha)
    qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
    sm_scale = 1.0 / (qk_head_dim**0.5)

    # ############################## normal: prefill
    def test_normal_prefill():
        q = torch.randn((total_qo, nhead, qk_head_dim), dtype=torch.bfloat16)
        k = torch.randn((total_kv, nhead, qk_head_dim), dtype=torch.bfloat16)
        v = torch.randn((total_kv, nhead, v_head_dim), dtype=torch.bfloat16)

        out_ref = torch_mha_extend(
            q,
            k,
            v,
            qo_indptr,
            kv_indptr,
            kv_indices,
            sm_scale,
            dtype=dtype,
        )

        out_aiter, us_aiter = run_perftest(
            aiter.flash_attn_varlen_func,
            q,
            k,
            v,
            qo_indptr,
            kv_indptr,
            max_seqlen_qo,
            max_seqlen_kv,
            softmax_scale=sm_scale,
            causal=True,
        )

        flop = (
            batch_size
            * nhead
            * 2
            * (ctx_lens * qk_head_dim * ctx_lens + ctx_lens * ctx_lens * v_head_dim)
        )
        checkAllclose(
            out_ref.to(torch.float),
            out_aiter.to(torch.float),
            msg=f"mla_prefill-normal    [torch vs  aiter_ck]: {us_aiter:>8.2f} us...... {flop/us_aiter/1000/1000:>8.2f} TFlops",
        )
        return us_aiter

    out_dtype = torch.bfloat16

    us_aiter = None
    prefill_ref_token_cap = 512 * 1024
    # Prefill ref builds [nhead, (batch*ctx)^2] fp32 attn weights; bound both
    # the lazy "tile area" gate and the per-call ctx so decode-scale ctx_lens
    # (1M+) never trigger the O(N^2) ref.
    if (
        (dtype == torch.bfloat16 and kvtype == torch.bfloat16)
        and batch_size * ctx_lens * nhead < 256 * 8192 * 16
        and ctx_lens <= 16384
        and total_qo <= prefill_ref_token_cap
    ):
        us_aiter = test_normal_prefill()
        ret["prefill:ck_192"] = us_aiter

    torch.cuda.empty_cache()
    # absorb init
    qk_head_dim = kv_lora_rank + qk_rope_head_dim
    nhead_kv = 1
    v_head_dim = kv_lora_rank
    sm_scale = 1.0 / (qk_head_dim**0.5)

    # test prefill
    # ############################## absorb: prefill
    def test_absorb_prefill():
        q = torch.randn((total_qo, nhead, qk_head_dim), dtype=torch.bfloat16)

        out_ref, _ = torch_mla_extend(
            q,
            kv_buffer,
            qo_indptr,
            kv_indptr,
            kv_indices,
            sm_scale,
            kv_lora_rank,
            qk_rope_head_dim,
            dtype=out_dtype,
        )

        out_asm = torch.empty((total_qo, nhead, v_head_dim), dtype=out_dtype).fill_(-1)
        (_attn_logits, _attn_lse), us_asm = run_perftest(
            aiter.mla.mla_prefill_fwd,
            q,
            kv_buffer.view(num_page, page_size, nhead_kv, qk_head_dim),
            out_asm,
            qo_indptr,
            kv_indptr,
            kv_indices,
            kv_last_page_lens,
            max_seqlen_qo,
            sm_scale,
        )

        checkAllclose(
            out_ref,
            out_asm,
            msg=f"mla_prefill-absorb    [torch vs aiter_asm]: {us_asm:>8.2f} us......",
        )
        return us_asm

    us_asm = None
    # Absorb-prefill ref (mla_torch) builds [nhead, (batch*ctx_kv)^2] fp32 attn
    # weights -- O(N^2) memory. Tile-area gate alone is not enough: bh16 CI
    # sweeps run with decode-scale ctx_lens (-c 49152, -c 98304, -c 10000000)
    # and would OOM the host. Mirror the normal-prefill gate's explicit
    # ctx_lens <= 16384 cap to skip the ref for those configs.
    if (
        (dtype == torch.bfloat16 and kvtype == torch.bfloat16 and nhead in [16, 128])
        and batch_size * ctx_lens * nhead < 32 * 8192 * 16
        and ctx_lens <= 16384
        and total_qo <= prefill_ref_token_cap
    ):
        us_asm = test_absorb_prefill()
        ret["prefill:asm_576"] = us_asm

    torch.cuda.empty_cache()

    # ############################## absorb: decode
    # seq_lens_qo = torch.randint(1, 5, (batch_size,), dtype=torch.int)
    # if nhead == 16 and decode_qlen != 1:
    #     return
    seq_lens_qo.fill_(decode_qlen)

    max_seqlen_qo = seq_lens_qo.max().item()
    qo_indptr[1 : batch_size + 1] = torch.cumsum(seq_lens_qo, dim=0)
    total_q = qo_indptr[-1].item()
    q = torch.randn((total_q, nhead, qk_head_dim), dtype=torch.bfloat16)

    # troch implementation
    out_ref, lse_ref = torch_mla_extend(
        q,
        kv_buffer,
        qo_indptr,
        kv_indptr,
        kv_indices,
        sm_scale,
        kv_lora_rank,
        qk_rope_head_dim,
        is_causal=is_causal,
        dtype=out_dtype,
    )

    def test_absorb_decode_bf16():
        kv_last_page_lens = torch.ones(batch_size, dtype=torch.int)
        out_asm = torch.empty((total_q, nhead, v_head_dim), dtype=out_dtype).fill_(-1)
        (_attn_logits, attn_lse), us_asm_decode = run_perftest(
            aiter.mla.mla_decode_fwd,
            q,
            kv_buffer.view(num_page, page_size, nhead_kv, qk_head_dim),
            out_asm,
            qo_indptr,
            kv_indptr,
            kv_indices,
            kv_last_page_lens,
            max_seqlen_qo,
            page_size,
            nhead_kv,
            sm_scale,
            num_kv_splits=split_per_batch,
            return_lse=return_lse,
            causal=is_causal,
        )

        err = checkAllclose(
            out_ref,
            out_asm,
            msg=f"mla_decode-absorb    [golden vs aiter_asm]: {us_asm_decode:>8.2f} us......",
        )
        if return_lse and attn_lse is not None:
            checkAllclose(
                lse_ref,
                attn_lse.reshape(total_q, nhead),
                msg=f"mla_decode-absorb    [lse_ref vs attn_lse]: {us_asm_decode:>8.2f} us......",
            )
        return err, us_asm_decode

    def test_absorb_decode_fp8():
        if dtype != dtypes.fp8 and nhead == 128:
            aiter.logger.info("don't support this case:\n")
            return None, 1e12
        kv_last_page_lens = torch.ones(batch_size, dtype=torch.int)
        out_asm = torch.empty((total_q, nhead, v_head_dim), dtype=out_dtype).fill_(-1)

        if dtype != dtypes.fp8:
            aiter.logger.info("don't support this case.")
            return None, 1e12

        # Pass distinct q and kv scales to catch mishandling. Quantizing KV
        # against half the FP8 range keeps q_scale / kv_scale <= ~0.6 even when
        # Q has the larger amax.
        q_fp8, q_scale = aiter.per_tensor_quant(q, quant_dtype=dtypes.fp8)
        kv_buffer_fp8, kv_scale = aiter.per_tensor_quant(
            kv_buffer,
            quant_dtype=kvtype,
            dtypeMax=0.5 * torch.finfo(kvtype).max,
        )

        # Reference: dequantize the same fp8 tensors with the same scales.
        out_ref_fp8, _lse_ref_fp8 = torch_mla_extend(
            q_fp8,
            kv_buffer_fp8,
            qo_indptr,
            kv_indptr,
            kv_indices,
            sm_scale,
            kv_lora_rank,
            qk_rope_head_dim,
            is_causal=is_causal,
            dtype=out_dtype,
            q_scale=q_scale,
            kv_scale=kv_scale,
        )

        (_attn_logits, _attn_lse), us_asm_decode = run_perftest(
            aiter.mla.mla_decode_fwd,
            q_fp8,
            kv_buffer_fp8.view(num_page, page_size, nhead_kv, qk_head_dim),
            out_asm,
            qo_indptr,
            kv_indptr,
            kv_indices,
            kv_last_page_lens,
            max_seqlen_qo,
            page_size,
            nhead_kv,
            sm_scale,
            q_scale=q_scale,
            kv_scale=kv_scale,
            num_kv_splits=split_per_batch,
            causal=is_causal,
        )

        err = checkAllclose(
            out_ref_fp8,
            out_asm,
            msg=f"mla_decode-absorb_fp8    [golden fp8 vs aiter_asm]: {us_asm_decode:>8.2f} us......",
        )

        cal_diff(out_ref_fp8, out_asm, "out", True)
        return err, us_asm_decode

    def test_absorb_decode_gluon():
        from aiter.ops.triton.gluon.mla_gluon import mla_gluon

        out_gluon = torch.empty((total_q, nhead, v_head_dim), dtype=out_dtype).fill_(-1)

        q_nope = q[:, :, :v_head_dim].view(batch_size, nhead, v_head_dim)
        q_pe = q[:, :, v_head_dim:].view(batch_size, nhead, qk_head_dim - v_head_dim)

        # KV: flat [N, 576] buffer; the kernel uses KV_PE_OFFSET (default 512)
        # to reach k_pe columns and picks buffer_load vs global_load internally.
        kv_c = kv_buffer.view(-1, qk_head_dim)

        # Varlen=False: reshape kv_indices as block_table [batch, ctx_lens]
        # Varlen=True : pass kv_indices + kv_indptr
        if not varlen:
            page_table = kv_indices[:total_kv].view(batch_size, ctx_lens)
            seq_info = seq_lens_kv
            use_2d_view = True
        else:
            page_table = kv_indices
            seq_info = kv_indptr
            use_2d_view = False

        (_attn_logits, attn_lse), us_gluon_decode = run_perftest(
            mla_gluon,
            q_nope,
            q_pe,
            kv_c,
            out_gluon.view(batch_size, nhead, v_head_dim),
            page_table,
            seq_info,
            sm_scale,
            use_2d_view=use_2d_view,
            min_kv_seq_len=ctx_lens,
            return_lse=return_lse,
        )

        err = checkAllclose(
            out_ref,
            out_gluon,
            msg=f"mla_decode-absorb    [golden vs gluon_mla]: {us_gluon_decode:>8.2f} us......",
        )
        if return_lse and attn_lse is not None:
            checkAllclose(
                lse_ref,
                attn_lse.reshape(total_q, nhead),
                msg=f"mla_decode-absorb    [lse_ref vs gluon_mla_lse]: {us_gluon_decode:>8.2f} us......",
            )
        return err, us_gluon_decode

    def test_absorb_decode_gluon_bh16(name):
        # Shared bh16bn{64,128} runner. The wrapper dispatches on
        # (nhead, kv dtype): name='bh16bn128' -> cast kv to fp8;
        # name='bh16bn64' -> keep bf16. -lse also validates the returned lse.
        from aiter.ops.triton.gluon.mla_gluon import mla_gluon

        out_gluon = torch.empty((total_q, nhead, v_head_dim), dtype=out_dtype).fill_(-1)
        # MTP (decode_qlen>1): q is [total_q=batch*qlen, nhead, qk]; reshape to
        # 4-D [batch, qlen, nhead, dim] so the kernel runs its causal tail path.
        if decode_qlen > 1:
            q4 = q.view(batch_size, decode_qlen, nhead, qk_head_dim)
            q_nope = q4[..., :v_head_dim]
            q_pe = q4[..., v_head_dim:]
            o_arg = out_gluon.view(batch_size, decode_qlen, nhead, v_head_dim)
        else:
            q_nope = q[:, :, :v_head_dim].view(batch_size, nhead, v_head_dim)
            q_pe = q[:, :, v_head_dim:].view(
                batch_size, nhead, qk_head_dim - v_head_dim
            )
            o_arg = out_gluon.view(batch_size, nhead, v_head_dim)

        if name == "bh16bn128":
            # Make KV scale distinct from q to catch scaling errors
            kv_fp8, kv_scale_t = aiter.per_tensor_quant(
                kv_buffer,
                quant_dtype=dtypes.fp8,
                dtypeMax=0.75 * torch.finfo(dtypes.fp8).max,
            )
            kv_c = kv_fp8.view(-1, qk_head_dim)
            kv_scale = kv_scale_t.item()
            out_ref_g, lse_ref_g = torch_mla_extend(
                q,
                kv_fp8,
                qo_indptr,
                kv_indptr,
                kv_indices,
                sm_scale,
                kv_lora_rank,
                qk_rope_head_dim,
                is_causal=is_causal,
                dtype=out_dtype,
                kv_scale=kv_scale_t,
            )
        else:
            kv_c = kv_buffer.view(-1, qk_head_dim)
            kv_scale = 1.0
            out_ref_g, lse_ref_g = out_ref, lse_ref

        if not varlen:
            page_table = kv_indices[:total_kv].view(batch_size, ctx_lens)
            seq_info = seq_lens_kv
            use_2d_view = True
        else:
            page_table = kv_indices
            seq_info = kv_indptr
            use_2d_view = False

        (_, lse), us_decode = run_perftest(
            mla_gluon,
            q_nope,
            q_pe,
            kv_c,
            o_arg,
            page_table,
            seq_info,
            sm_scale,
            use_2d_view=use_2d_view,
            kv_scale=kv_scale,
            min_kv_seq_len=ctx_lens,
            return_lse=return_lse,
        )

        err = checkAllclose(
            out_ref_g,
            out_gluon,
            msg=f"mla_decode-absorb    [golden vs gluon_{name}]: {us_decode:>8.2f} us......",
        )
        cal_diff(
            out_ref_g, out_gluon, f"out_gluon_{name}", use_fp8=(name == "bh16bn128")
        )
        if return_lse and lse is not None:
            checkAllclose(
                lse_ref_g,
                lse.reshape(total_q, nhead),
                msg=f"mla_decode-absorb    [lse_ref vs gluon_{name}_lse]: {us_decode:>8.2f} us......",
            )
        return err, us_decode

    err = None
    us_asm_decode = 1e12
    # ASM/CK decode baseline only supports MTP up to qlen=4; skip it beyond that
    # (gluon still validates against the torch reference).
    asm_supports_mtp = decode_qlen <= 4
    # --no-causal needs a non-masked (msk0) kernel. decode_qlen==1 always works:
    # a single query token makes the mask a no-op, so the dispatch reuses the
    # masked kernel. For longer queries, gfx950 ships a non-causal BF16 kernel
    # for nhead=8 qlen=2, plus fp8/fp8 msk0 builds for nhead=128 (any qlen) and
    # nhead=16 qlen 3/4 -- see the ps=0, causal=0 rows of
    # hsa/gfx950/mla/mla_asm.csv. Everything else would abort in
    # get_heuristic_kernel_mla, so skip it instead of killing the sweep.
    asm_supports_non_causal = (
        is_causal
        or decode_qlen == 1
        or (
            get_gfx() == "gfx950"
            and dtype == dtypes.bf16
            and kvtype == dtypes.bf16
            and nhead == 8
            and decode_qlen == 2
        )
        or (
            dtype == dtypes.fp8
            and kvtype == dtypes.fp8
            and (nhead == 128 or (nhead == 16 and decode_qlen in (3, 4)))
        )
    )
    # The ASM decode baseline aborts for these MLA configs when lse is requested
    if return_lse or not asm_supports_mtp or not asm_supports_non_causal:
        pass
    elif (
        (dtype == torch.bfloat16 and kvtype == torch.bfloat16)
        and nhead in [8, 16, 32, 64, 128]
        # ASM decode faults on nhead=64 with qlen>1; skip that combo.
        and not (nhead == 64 and decode_qlen > 1)
    ):
        err, us_asm_decode = test_absorb_decode_bf16()
    elif kvtype == dtypes.fp8 and (
        nhead in [8, 16, 32, 128]
        # non-persistent qt64 kernel: gfx950 fp8/fp8 nhead=64 qlen=1 only
        or (
            nhead == 64
            and dtype == dtypes.fp8
            and decode_qlen == 1
            and get_gfx() == "gfx950"
        )
    ):
        err, us_asm_decode = test_absorb_decode_fp8()

    ret["decode:err"] = err
    ret["decode:asm_576"] = us_asm_decode

    flops = decode_qlen * total_kv * nhead * (qk_head_dim + v_head_dim) * 2
    bytes = (
        total_kv * nhead_kv * qk_head_dim * (torch.finfo(kvtype).bits // 8)
        + total_q * nhead * qk_head_dim * (torch.finfo(dtype).bits // 8)
        + total_q * nhead * v_head_dim * (torch.finfo(out_dtype).bits // 8)
    )

    ret["decode:flops"] = flops
    ret["decode:bytes"] = bytes
    ret["decode:TFLOPS"] = flops / us_asm_decode / 1e6
    ret["decode:TB/s"] = bytes / us_asm_decode / 1e6
    # Per-token throughput (Mtok/s = total_q / us, total_q = batch*qlen): the MTP
    # figure-of-merit, implementation-agnostic unlike TB/s (under-counts qlen KV
    # re-reads) and TFLOPS (over-counts via the decode_qlen factor).
    ret["decode:Mtok/s"] = total_q / us_asm_decode

    # Gluon MLA decode test
    # Example: -c 16384 -b 64 128 -n 64,1 128,1 -d bf16 -kvd bf16
    BLOCK_H_GLUON = 64
    if (
        get_gfx() == "gfx950"
        and dtype == torch.bfloat16
        and kvtype == torch.bfloat16
        and nhead in (64, 128)
        and decode_qlen == 1
        and v_head_dim == 512
        and (qk_head_dim - v_head_dim) == 64
        and batch_size in (64, 128, 256)
        and page_size == 1
    ):
        # Match the wrapper's device-dependent split count.
        num_xcds = get_num_xcds()
        base_grid = (
            num_xcds
            * ((nhead + BLOCK_H_GLUON - 1) // BLOCK_H_GLUON)
            * (batch_size // num_xcds)
        )
        splits_needed = max(1, (get_num_sms() + base_grid - 1) // base_grid)
        # Round up to a power of two: 1 << (n - 1).bit_length() for n >= 1.
        num_kv_splits = 1 << (splits_needed - 1).bit_length()
        # PIPELINE_STAGES=3, BLOCK_N=64 -> 192; mirror wrapper's bound.
        min_ctx_required = num_kv_splits * (192 + num_kv_splits)
        if ctx_lens > min_ctx_required:
            err_gluon, us_gluon_decode = test_absorb_decode_gluon()
            ret["decode:gluon_err"] = err_gluon
            ret["decode:gluon_576"] = us_gluon_decode
            ret["decode:gluon_TFLOPS"] = flops / us_gluon_decode / 1e6
            ret["decode:gluon_TB/s"] = bytes / us_gluon_decode / 1e6
            # Mtok/s: MTP figure-of-merit (see decode:Mtok/s above).
            ret["decode:gluon_Mtok/s"] = total_q / us_gluon_decode

    # Gluon MLA bh16bn128 decode test
    # Example: -c 10000000 -b 1 3 4 -n 16,1 -d bf16 -kvd fp8
    if (
        get_gfx() == "gfx950"
        and dtype == torch.bfloat16
        and kvtype == dtypes.fp8
        and nhead <= 16
        and decode_qlen == 1
        and 1 <= batch_size <= 256
        and v_head_dim == 512
        and (qk_head_dim - v_head_dim) == 64
        and page_size == 1
        and ctx_lens >= 1
    ):
        err_gluon, us_gluon_decode = test_absorb_decode_gluon_bh16("bh16bn128")
        ret["decode:gluon_err"] = err_gluon
        ret["decode:gluon_576"] = us_gluon_decode
        ret["decode:gluon_TFLOPS"] = flops / us_gluon_decode / 1e6
        ret["decode:gluon_TB/s"] = bytes / us_gluon_decode / 1e6
        # Mtok/s: MTP figure-of-merit (see decode:Mtok/s above).
        ret["decode:gluon_Mtok/s"] = total_q / us_gluon_decode

    # Gluon MLA bh16bn64 decode test
    # Example: -c 10000 -b 1 3 4 -n 16,1 -d bf16 -kvd bf16 [-lse]
    if (
        get_gfx() == "gfx950"
        and dtype == torch.bfloat16
        and kvtype == torch.bfloat16
        and nhead <= 96
        and 1 <= decode_qlen <= 17  # MTP: qlen>1 uses the causal tail path
        # mla_gluon has no causal switch and its MTP path is always the causal
        # tail, so a non-causal golden would never match it for qlen>1.
        and (is_causal or decode_qlen == 1)
        and v_head_dim == 512
        and (qk_head_dim - v_head_dim) == 64
        and page_size == 1
        and 1 <= batch_size <= 256
        and ctx_lens >= 1
    ):
        err_gluon, us_gluon_decode = test_absorb_decode_gluon_bh16("bh16bn64")
        ret["decode:gluon_err"] = err_gluon
        ret["decode:gluon_576"] = us_gluon_decode
        ret["decode:gluon_TFLOPS"] = flops / us_gluon_decode / 1e6
        ret["decode:gluon_TB/s"] = bytes / us_gluon_decode / 1e6
        # Mtok/s: MTP figure-of-merit (see decode:Mtok/s above).
        ret["decode:gluon_Mtok/s"] = total_q / us_gluon_decode

    return ret


# ---- OpusMlaFlatDecode: host planner, 32mx4 stage 1, bf16 merge (gfx950) ----
_OF_KV_LORA_RANK = 512
_OF_DIM = _OF_KV_LORA_RANK + 64
_OF_SLOT = 128
_OF_KV_TILE = 32
_OF_CP_WORLD = 8
_OF_RANK = 3
_OF_Q_SCALE, _OF_KV_SCALE = 0.75, 1.25


def _of_decoder(max_batch=64):
    from aiter.ops.opus.mla_flat import OpusMlaFlatDecode

    return OpusMlaFlatDecode(max_batch=max_batch)


def _of_ctxs(kind, seed, bs=24):
    """Global context lengths."""
    rng = np.random.default_rng(seed)
    if kind == "short":
        # a few KV tiles per request
        return [_OF_CP_WORLD * int(x) for x in rng.integers(40, 600, size=bs)]
    if kind == "tail":
        # local lengths of 1-5 past a whole KV tile: a last tile shorter than the query
        return [
            _OF_CP_WORLD * (_OF_KV_TILE * int(rng.integers(4, 64)) + 1 + i % 5)
            for i in range(bs)
        ]
    # log-uniform between 8k and 256k global tokens
    return [int(8192 * 32 ** rng.random()) for _ in range(bs)]


def _of_local_lens(ctxs, cp_rr):
    if cp_rr:
        return [(c - _OF_RANK + _OF_CP_WORLD - 1) // _OF_CP_WORLD for c in ctxs]
    return [c // _OF_CP_WORLD for c in ctxs]


def _of_indptr(lens):
    out = np.zeros(len(lens) + 1, dtype=np.int32)
    out[1:] = np.cumsum(lens)
    return out


def _of_check_plan(dec, kvp, q_lens, nhead, balance):
    """Plan invariants on the host copy of the last plan."""
    plan = dec._host[(dec._step - 1) & 1].numpy()
    nwg, cap = dec.num_workers, dec.item_cap
    wip = plan[: nwg + 1]
    items = plan[nwg + 1 : nwg + 1 + cap * 8].reshape(cap, 8)
    units = plan[nwg + 1 + cap * 8 :].reshape(-1, 4)
    n_items, n_units = dec.last["items"], dec.last["units"]
    # a request's rows are its own query tokens x heads, based at its first flat row
    nrows = [q * nhead for q in q_lens]
    nch = [-(-n // _OF_SLOT) for n in nrows]
    base = (_of_indptr(q_lens) * nhead).tolist()
    assert wip[0] == 0 and (np.diff(wip) >= 0).all() and wip[-1] == n_items
    it = items[:n_items]
    assert not items[n_items:].any() and not units[n_units:].any()
    pieces = {}
    for b, slot, q0, q1, k0, k1, _, _ in it.tolist():
        chunk = (q0 - base[b]) // _OF_SLOT
        assert 0 <= chunk < nch[b], "a piece is outside the request's chunks"
        assert q0 == base[b] + chunk * _OF_SLOT and q1 == q0 + min(
            _OF_SLOT, nrows[b] - chunk * _OF_SLOT
        )
        assert kvp[b] <= k0 < k1 <= kvp[b + 1]
        if balance and k1 == kvp[b + 1]:
            # the query's first token sees kv_end - q_len + 1 keys of the request
            assert k0 <= kvp[b + 1] - q_lens[b], "a piece has rows that see no key"
        pieces.setdefault((b, chunk), []).append((k0, k1, slot))
    assert len(pieces) == sum(nch)
    merged = {}
    for (b, chunk), ps in pieces.items():
        ps.sort()
        assert ps[0][0] == kvp[b] and ps[-1][1] == kvp[b + 1]
        assert all(
            ps[i][1] == ps[i + 1][0] for i in range(len(ps) - 1)
        ), "KV gap or overlap"
        slots = sorted(p[2] for p in ps)
        if len(ps) == 1:
            assert slots == [-1], "an unsplit unit writes its output directly"
        else:
            assert slots == list(range(slots[0], slots[0] + len(ps)))
            merged[(b, chunk)] = (slots[0], slots[-1] + 1)
    assert n_units == len(merged)
    got = {}
    for s0, s1, row0, rows in units[:n_units].tolist():
        b = int(np.searchsorted(base, row0, side="right")) - 1
        chunk = (row0 - base[b]) // _OF_SLOT
        assert rows == min(_OF_SLOT, nrows[b] - chunk * _OF_SLOT)
        got[(b, chunk)] = (s0, s1)
    assert got == merged
    used = [s for ps in pieces.values() for _, _, s in ps if s >= 0]
    assert len(set(used)) == len(used), "two pieces share a partial slot"
    assert all(s < n_items for s in used), "a partial slot is out of range"


def _of_reference(q, kv, q_lens, lens, ctxs, cp_rr):
    """fp32 causal attention over each request's local KV, on global positions with CP."""
    outs, lses = [], []
    kv_at, q_at = 0, 0
    for b, n in enumerate(lens):
        q_len = q_lens[b]
        qb = q[q_at : q_at + q_len].float() * _OF_Q_SCALE
        q_at += q_len
        k = kv[kv_at : kv_at + n].float() * _OF_KV_SCALE
        kv_at += n
        s = torch.einsum("thd,ld->thl", qb, k) * _OF_DIM**-0.5
        j = torch.arange(n, device="cuda")
        t = torch.arange(q_len, device="cuda")
        if cp_rr:
            vis = (j[None, :] * _OF_CP_WORLD + _OF_RANK) <= (
                ctxs[b] - q_len + t[:, None]
            )
        else:
            vis = j[None, :] <= (n - q_len + t[:, None])
        s = s.masked_fill(~vis[:, None, :], float("-inf"))
        lses.append(s.logsumexp(-1))
        outs.append(torch.einsum("thl,ld->thd", s.softmax(-1), k[:, :_OF_KV_LORA_RANK]))
    return torch.cat(outs), torch.cat(lses)


class _OfCase:
    def __init__(self, nhead, q_len, ctxs, cp_rr, seed=7, bucketed=True):
        self.nhead, self.ctxs, self.cp_rr, self.bucketed = nhead, ctxs, cp_rr, bucketed
        # q_len is one token count for the batch or one per request
        self.q_lens = (
            [int(q_len)] * len(ctxs)
            if isinstance(q_len, int)
            else [int(x) for x in q_len]
        )
        self.q_len = q_len
        self.lens = _of_local_lens(ctxs, cp_rr)
        total = sum(self.lens)
        total_q = sum(self.q_lens)
        g = torch.Generator(device="cuda").manual_seed(seed)
        self.q = torch.randn((total_q, nhead, _OF_DIM), generator=g, device="cuda").to(
            dtypes.fp8
        )
        self.kv = torch.randn((total, _OF_DIM), generator=g, device="cuda").to(
            dtypes.fp8
        )
        # the requests' cache rows, scattered over a larger cache
        self.slots = torch.randperm(total + 4096, generator=g, device="cuda")[
            :total
        ].int()
        self.cache = torch.zeros((total + 4096, _OF_DIM), device="cuda").to(dtypes.fp8)
        self.cache[self.slots.long()] = self.kv
        self.kvp = _of_indptr(self.lens)
        self.out = torch.full(
            (total_q, nhead, _OF_KV_LORA_RANK), float("nan"), device="cuda"
        ).to(torch.bfloat16)
        self.qo_indptr = torch.from_numpy(_of_indptr(self.q_lens)).cuda()
        self.kv_indptr = torch.from_numpy(self.kvp).cuda()
        self.g_kv_indptr = torch.from_numpy(_of_indptr(ctxs)).cuda() if cp_rr else None
        self.cp = _OF_CP_WORLD if cp_rr else 1
        self.q_scale = torch.tensor([_OF_Q_SCALE], device="cuda")
        self.kv_scale = torch.tensor([_OF_KV_SCALE], device="cuda")

    def plan(self, dec):
        return dec.plan(self.kvp, self.q_len, self.nhead, self.cp, self.bucketed)

    def run(self, dec, lse=None):
        return dec(
            self.q,
            self.cache.view(-1, 1, 1, _OF_DIM),
            self.out,
            self.qo_indptr,
            self.kv_indptr,
            self.slots,
            _OF_DIM**-0.5,
            self.q_scale,
            self.kv_scale,
            self.g_kv_indptr,
            self.cp,
            _OF_RANK if self.cp_rr else 0,
            lse=lse,
        )

    def check(self, lse):
        torch.cuda.synchronize()
        o_ref, lse_ref = _of_reference(
            self.q, self.kv, self.q_lens, self.lens, self.ctxs, self.cp_rr
        )
        o32 = self.out.float()
        assert not o32.isnan().any(), "some output row is NaN or was never written"
        err = ((o32 - o_ref).abs().max() / o_ref.abs().max()).item()
        # P is rounded to fp8 for P*V and the partials to bf16
        assert err < 5e-2, f"O max error {err:.3e} of the reference's max"
        lerr = (lse.float() - lse_ref).abs().max().item()
        assert lerr < 1e-2, f"LSE max abs error {lerr:.3e}"


_OF_SHAPES = [
    # (heads, cp round-robin, qlen): 96 heads gathered under 8-way CP, 12 / 16 per rank without
    *[(96, True, q) for q in (2, 4, 5, 6, 8)],
    *[(96, False, q) for q in (4, 6)],
    *[(h, False, q) for h in (12, 16) for q in (2, 4, 6, 8)],
    # one token per request, where min_batch takes it
    (96, True, 1),
    (128, True, 1),
    (48, False, 1),
    (96, False, 1),
]


def _of_qlens(kind, bs, seed, hi=8):
    """Per-request query token counts."""
    rng = np.random.default_rng(seed)
    if kind == "spread":
        return [int(x) for x in rng.integers(1, hi + 1, size=bs)]
    if kind == "deep-few":
        # the bucketing's target: a few requests carry the depth, the rest are one token
        return [hi if i % 8 == 0 else 1 for i in range(bs)]
    # one request out of step with the rest
    return [hi if i == bs // 2 else 2 for i in range(bs)]


_OF_RAGGED = [(96, True, 8), (96, False, 8), (16, False, 8), (12, False, 6)]


def check_opus_flat_supports():
    """supports / min_batch / unsupported_reason, and a decoder sized from its widest request
    planning every batch up to max_batch. gfx950 only."""
    from aiter.ops.opus.mla_flat import (
        KV_BYTES_LIMIT,
        OpusMlaFlatDecode,
        item_cap_for,
        min_batch,
        supports,
        unsupported_reason,
    )

    fp8 = dtypes.fp8
    for (nhead, q_len, cp), least in {
        # one token per request: from batch 8 at 96+ heads with CP, 48+ without
        (96, 1, 8): 8,
        (128, 1, 8): 8,
        (48, 1, 8): None,
        (48, 1, 1): 8,
        (96, 1, 1): 8,
        (16, 1, 1): None,
        (96, 0, 8): None,
        (96, 2, 8): 1,
        (128, 4, 8): 1,
        (32, 4, 8): 1,
        (16, 6, 8): 1,
        (16, 5, 8): None,
        (12, 8, 8): 1,
        (96, 4, 1): 1,
        (48, 2, 1): 1,
        (16, 2, 1): 4,
        (16, 3, 1): 8,
        (16, 4, 1): 8,
        (16, 5, 1): 4,
        (12, 4, 1): 4,
        (12, 6, 1): 4,
        (32, 6, 1): None,
        (128, 6, 1): None,
        (96, 2, 2): 1,
        (96, 6, 4): 1,
        # outside the measured grid (MEASURED_HEADS, up to 8 tokens): mla_decode_fwd
        (48, 2, 8): None,
        (64, 1, 1): None,
        (128, 1, 1): None,
        (48, 2, 2): None,
        (96, 2, 16): None,
        (96, 9, 8): None,
        (96, 9, 1): None,
    }.items():
        assert min_batch(nhead, q_len, cp) == least, (nhead, q_len, cp)
        for bs in (1, 3, 4, 7, 8, 128):
            want = least is not None and bs >= least
            assert supports(nhead, q_len, cp, bs, kv_dtype=fp8) == want
    assert unsupported_reason(96, 6, kv_dtype=fp8, kv_bytes=KV_BYTES_LIMIT - 1) is None
    for kwargs in (
        {"kv_dtype": torch.bfloat16},
        {"kv_dtype": fp8, "q_dtype": torch.bfloat16},
        {"kv_dtype": fp8, "kv_dim": 512},
        {"kv_dtype": fp8, "page_size": 16},
        {"kv_dtype": fp8, "kv_bytes": KV_BYTES_LIMIT},
    ):
        assert unsupported_reason(96, 6, **kwargs) is not None, kwargs
        assert not supports(96, 6, 8, 32, **kwargs), kwargs
    assert unsupported_reason(128, 9, kv_dtype=fp8) is not None
    # 6 tokens x 96 heads fits the default 8 chunks, not a decoder of 4
    assert supports(96, 6, 8, 32, kv_dtype=fp8)
    assert not supports(96, 6, 8, 32, kv_dtype=fp8, max_chunks=4)
    for kwargs, what in (
        ({"max_q_len": 9, "num_heads": 128}, "a decoder past 1024 rows per request"),
        ({"max_q_len": 6}, "max_q_len without num_heads"),
        ({"num_heads": 96}, "num_heads without max_q_len"),
    ):
        try:
            OpusMlaFlatDecode(max_batch=8, **kwargs)
            raise AssertionError(what)
        except ValueError:
            pass

    rng = np.random.default_rng(0)
    rank = 3
    for nhead, cp, max_q in (
        (96, 8, 8),
        (128, 8, 8),
        (16, 1, 8),
        (12, 1, 6),
        (48, 1, 4),
    ):
        dec = OpusMlaFlatDecode(max_batch=256, max_q_len=max_q, num_heads=nhead)
        assert dec.item_cap == item_cap_for(256, max_q, nhead, dec.num_workers)
        for bs, kind, ragged in itertools.product(
            (1, 4, 31, 128, 256),
            ("equal8k", "equal131k", "lognormal", "one_long", "tiny"),
            (False, True),
        ):
            if kind.startswith("equal"):
                ctx = np.full(bs, 8192 if kind == "equal8k" else 131072)
            elif kind == "lognormal":
                ctx = np.exp(rng.normal(np.log(16000), 0.9, bs)).astype(np.int64)
            elif kind == "one_long":
                ctx = rng.integers(max_q, 400, bs)
                ctx[rng.integers(bs)] = 131072
            else:
                ctx = rng.integers(max_q, max_q + 40, bs)
            ctx = np.clip(ctx, max_q, 131072)
            lens = (ctx - rank % cp + cp - 1) // cp
            q = rng.integers(1, max_q + 1, bs) if ragged else np.full(bs, max_q)
            if cp == 1:
                q = np.minimum(q, lens)
            dec.plan(_of_indptr(lens), q, nhead, cp)
            assert dec.last["items"] <= dec.item_cap
    torch.cuda.synchronize()


def check_opus_flat_decode():
    """Host planner, opus fp8 32mx4 stage 1 and bf16-partial merge. gfx950 only."""

    def run_case(dec, case, balance):
        case.plan(dec)
        _of_check_plan(dec, case.kvp, case.q_lens, case.nhead, balance)
        case.check(case.run(dec))

    for nhead, cp_rr, q_len in _OF_SHAPES:
        for kind in ("mixed", "short", "tail"):
            run_case(
                _of_decoder(),
                _OfCase(nhead, q_len, _of_ctxs(kind, seed=5), cp_rr),
                not cp_rr,
            )

    for cp_rr in (True, False):
        nhead, q_len = (96, 4) if cp_rr else (12, 6)
        for bs in (1, 2, 3, 4, 11, 32, 64):
            run_case(
                _of_decoder(),
                _OfCase(nhead, q_len, _of_ctxs("mixed", seed=bs, bs=bs), cp_rr),
                not cp_rr,
            )

    for cp_rr in (True, False):
        nhead, q_len, bs = (96, 5, 16) if cp_rr else (16, 6, 16)
        dec = _of_decoder()
        cases = [
            _OfCase(nhead, q_len, _of_ctxs(kind, seed=s, bs=bs), cp_rr, seed=s)
            for s, kind in ((1, "mixed"), (2, "tail"), (3, "short"))
        ]
        rows = max(c.cache.shape[0] for c in cases)
        g = _OfCase(nhead, q_len, cases[0].ctxs, cp_rr, seed=1)
        g.cache = torch.zeros((rows, _OF_DIM), device="cuda").to(dtypes.fp8)
        g.slots = torch.zeros(
            max(c.slots.numel() for c in cases), dtype=torch.int32, device="cuda"
        )
        g.g_kv_indptr = (
            torch.zeros(bs + 1, dtype=torch.int32, device="cuda") if cp_rr else None
        )
        lse = torch.empty(bs * q_len, nhead, dtype=torch.float32, device="cuda")
        dec.clear()
        g.run(dec, lse)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g.run(dec, lse)
        for case in cases:
            case.plan(dec)
            g.q.copy_(case.q)
            g.cache.zero_()
            g.cache[: case.cache.shape[0]] = case.cache
            g.slots.zero_()
            g.slots[: case.slots.numel()] = case.slots
            g.kv_indptr.copy_(case.kv_indptr)
            if cp_rr:
                g.g_kv_indptr.copy_(case.g_kv_indptr)
            g.out.fill_(float("nan"))
            graph.replay()
            case.out.copy_(g.out)
            case.check(lse.clone())

    for nhead, cp_rr, hi in _OF_RAGGED:
        for kind in ("spread", "deep-few", "odd-one"):
            for bucketed in (True, False):
                run_case(
                    _of_decoder(),
                    _OfCase(
                        nhead,
                        _of_qlens(kind, 24, seed=4, hi=hi),
                        _of_ctxs("mixed", seed=5, bs=24),
                        cp_rr,
                        bucketed=bucketed,
                    ),
                    not cp_rr,
                )

    for bucketed in (True, False):
        for bs in (1, 2, 3, 7, 32, 64):
            run_case(
                _of_decoder(),
                _OfCase(
                    96,
                    _of_qlens("spread", bs, seed=bs),
                    _of_ctxs("tail", seed=bs, bs=bs),
                    True,
                    bucketed=bucketed,
                ),
                False,
            )
        q_lens = [4, 0, 6, 0, 2, 5]
        run_case(
            _of_decoder(),
            _OfCase(
                16,
                q_lens,
                _of_ctxs("short", seed=2, bs=len(q_lens)),
                False,
                bucketed=bucketed,
            ),
            True,
        )

    for q_len in (1, 4, 8):
        kvp = _of_indptr(_of_local_lens(_of_ctxs("mixed", seed=6, bs=32), True))
        plans = []
        for q, bucketed in ((q_len, True), ([q_len] * 32, True), ([q_len] * 32, False)):
            dec = _of_decoder()
            dec.plan(kvp, q, 96, _OF_CP_WORLD, bucketed)
            plans.append(
                (dec.last["items"], dec.last["units"], dec._host[0].numpy().copy())
            )
        for items, units, plan in plans[1:]:
            assert (items, units) == plans[0][:2]
            assert (
                plan == plans[0][2]
            ).all(), "the same batch planned two different ways"

    nhead, bs, total_q = 96, 16, 64
    dec = _of_decoder()
    splits = [[4] * 16, [8] * 7 + [1] * 8 + [0], [2] * 12 + [10] * 4]
    assert all(len(s) == bs and sum(s) == total_q for s in splits)
    cases = [
        _OfCase(nhead, s, _of_ctxs("mixed", seed=i + 1, bs=bs), True, seed=i + 1)
        for i, s in enumerate(splits)
    ]
    rows = max(c.cache.shape[0] for c in cases)
    g = _OfCase(nhead, splits[0], cases[0].ctxs, True, seed=1)
    g.cache = torch.zeros((rows, _OF_DIM), device="cuda").to(dtypes.fp8)
    g.slots = torch.zeros(
        max(c.slots.numel() for c in cases), dtype=torch.int32, device="cuda"
    )
    lse = torch.empty(total_q, nhead, dtype=torch.float32, device="cuda")
    dec.clear()
    g.run(dec, lse)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g.run(dec, lse)
    for case in cases:
        case.plan(dec)
        g.q.copy_(case.q)
        g.cache.zero_()
        g.cache[: case.cache.shape[0]] = case.cache
        g.slots.zero_()
        g.slots[: case.slots.numel()] = case.slots
        g.kv_indptr.copy_(case.kv_indptr)
        g.qo_indptr.copy_(case.qo_indptr)
        g.g_kv_indptr.copy_(case.g_kv_indptr)
        g.out.fill_(float("nan"))
        graph.replay()
        case.out.copy_(g.out)
        case.check(lse.clone())

    dec = _of_decoder()
    with pytest.raises(ValueError, match="rows"):
        dec.plan(_of_indptr([100, 200]), 9, 128)
    with pytest.raises(ValueError, match="rows"):
        dec.plan(_of_indptr([100, 200]), [2, 9], 128)
    with pytest.raises(ValueError, match="max_batch"):
        dec.plan(_of_indptr([100] * 65), 4, 96, _OF_CP_WORLD)
    with pytest.raises(ValueError, match="entries"):
        dec.plan(_of_indptr([100, 200]), [4, 4, 4], 96)
    with pytest.raises(ValueError, match="negative"):
        dec.plan(_of_indptr([100, 200]), [4, -1], 96)
    case = _OfCase(16, 4, _of_ctxs("short", seed=3, bs=2), False)
    case.plan(dec)
    case.q = case.q.to(torch.bfloat16)
    with pytest.raises(RuntimeError, match="fp8"):
        case.run(dec)

    # A plan past item_cap names the cap and leaves an empty plan published.
    dec = _of_decoder(max_batch=128)
    kvp = _of_indptr(_of_local_lens(_of_ctxs("mixed", seed=9, bs=128), True))
    with pytest.raises(ValueError, match="item_cap is 1024"):
        dec.plan(kvp, 8, 128, _OF_CP_WORLD)
    assert dec.last == {"bs": 128, "items": 0, "units": 0}
    assert not dec._host[(dec._step - 1) & 1].any()

    # A small batch is not cut into more pieces than its merge pays for: one request of one
    # chunk used to take a piece on nearly every workgroup.
    for cp_rr, nhead, q_len, most in ((True, 96, 1, 48), (False, 12, 6, 200)):
        lens = _of_local_lens([131072 if cp_rr else 131072 * _OF_CP_WORLD], cp_rr)
        dec = _of_decoder()
        dec.plan(_of_indptr(lens), q_len, nhead, _OF_CP_WORLD if cp_rr else 1)
        assert 8 <= dec.last["items"] <= most, dec.last


parser = argparse.ArgumentParser(
    formatter_class=argparse.RawTextHelpFormatter,
    description="config input of test",
)
parser.add_argument(
    "-k",
    "--kv_lora_rank",
    type=int,
    default=512,
    help="""kv lora rank.
    e.g.: -k 512""",
)
parser.add_argument(
    "-qn",
    "--qk_nope_head_dim",
    type=int,
    default=128,
    help="""qk nope head dim.
    e.g.: -qn 128""",
)
parser.add_argument(
    "-qr",
    "--qk_rope_head_dim",
    type=int,
    default=64,
    help="""qk rope head dim.
    e.g.: -qr 64""",
)
parser.add_argument(
    "-vh",
    "--v_head_dim",
    type=int,
    default=128,
    help="""v head dim.
    e.g.: -vh 128""",
)
parser.add_argument(
    "-blk",
    "--block_size",
    type=int,
    default=1,
    help="""Block size.
    e.g.: -blk 1""",
)
parser.add_argument(
    "-d",
    "--dtype",
    type=dtypes.str2Dtype,
    nargs="*",
    default="bf16,",
    choices=[dtypes.d_dtypes["bf16"], dtypes.d_dtypes["fp8"]],
    metavar="{bf16, fp8}",
    help="""Data type of Q.
    e.g.: -d bf16""",
)
parser.add_argument(
    "-kvd",
    "--kv_dtype",
    nargs="*",
    type=dtypes.str2Dtype,
    default="bf16,",
    choices=[dtypes.d_dtypes["bf16"], dtypes.d_dtypes["fp8"]],
    metavar="{bf16, fp8}",
    help="""Data type of KV.
    e.g.: -kvd bf16""",
)
parser.add_argument(
    "-c",
    "--ctxLen",
    type=int,
    nargs="*",
    default=[21, 64, 256, 512, 1200, 3200, 5200, 8192],
    help="""Context length.
    e.g.: -c 21""",
)
parser.add_argument(
    "-b",
    "--batchSize",
    type=int,
    nargs="*",
    default=[1, 3, 5, 16, 32, 64, 128, 256],
    help="""Batch size.
    e.g.: -b 16""",
)
parser.add_argument(
    "-n",
    "--nhead",
    type=dtypes.str2tuple,
    choices=(
        [(nh, q) for nh in (4, 8, 12, 16, 96) for q in range(1, 18)]
        + [
            (32, 1),
            (32, 2),
            (32, 4),
            (64, 1),
            (128, 1),
            (128, 2),
            (128, 4),
        ]
    ),
    nargs="*",
    const=None,
    default=[(16, 1), (16, 2), (16, 4), (128, 1), (128, 2)],
    help="""Number of nhead and decode_qlen.
    e.g.: -n 16,1""",
)
parser.add_argument(
    "-splits",
    "--split_per_batch",
    type=int,
    nargs="*",
    default=[None],
    help="""kv seqlens split num for per batch.
    e.g.: -ms 32""",
)
parser.add_argument(
    "--varlen",
    action="store_true",
    help="""variable kv seqlens per batch. Default: False.
    --varlen # True""",
)
parser.add_argument(
    "-lse",
    "--return_lse",
    action="store_true",
    help="""return lse. Default: False.
    --lse # True""",
)
parser.add_argument(
    "--sequential-page-indices",
    action="store_true",
    help="""Use kv_indices[i]=i (sequential physical page id) instead of random pages.
    Expands KV pool to cover ctx length (tests 64-bit page_idx * stride).""",
)
parser.add_argument(
    "--causal",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="""Enable/disable causal masking. Default: True.
    --causal / --no-causal""",
)


parser.add_argument(
    "--softmax-underflow",
    action="store_true",
    help="Run gfx950 FP8 non-persistent uniform/long-tail checks (KV=2048, split=1).",
)


def main():
    args = parser.parse_args()
    if args.softmax_underflow:
        from op_tests.test_mla_persistent import test_mla_fp8_softmax_underflow

        if not args.nhead or any(
            nhead != 16 or q_len not in (1, 4) for nhead, q_len in args.nhead
        ):
            parser.error("For non-persistent underflow, specify -n 16,1 and/or 16,4")
        if args.return_lse:
            parser.error(
                "Non-persistent single-split underflow checks do not return LSE"
            )
        for nhead, q_len in args.nhead:
            test_mla_fp8_softmax_underflow(
                nhead=nhead,
                q_len=q_len,
                persistent=False,
                return_lse=False,
                cp_world_size=1,
            )
        return

    if get_gfx() in ("gfx942", "gfx950"):
        check_asm_decode_rejects_unsupported_widths()
        aiter.logger.info("mla_decode_stage1_asm_fwd width checks: passed")
        check_merges_only_written_splits(torch.bfloat16, nhead=32, tile=32)
        aiter.logger.info("bf16 gqa32 short-KV multi-split merge: passed")
    if get_gfx_runtime() == "gfx942":
        ps16 = [check_ps16_prebuilt_decode(*c) for c in PS16_CASES]
        assert all(ps16), "gfx942 prebuilt MLA decode stage 1 failed"
        assert (
            check_ps16_two_streams()
        ), "gfx942 prebuilt MLA decode on two streams failed"
        aiter.logger.info("gfx942 prebuilt MLA decode stage 1: passed")
    # Stage 1 picks the gqa128 kernel from the live device, whatever GPU_ARCHS says.
    if get_gfx_runtime() == "gfx950":
        check_merges_only_written_splits(torch.bfloat16, nhead=128, tile=32)
        # msk0 build of the same 32-token-tile kernel.
        check_merges_only_written_splits(
            torch.bfloat16, nhead=128, tile=32, qlen=4, causal=False
        )
        # Masked subQ128 prefill build, 16-token tiles.
        check_merges_only_written_splits(
            torch.bfloat16, nhead=128, tile=16, qlen=4, causal=True
        )
        aiter.logger.info("bf16 gqa128 short-KV multi-split merge: passed")
    if get_gfx() == "gfx950":
        check_fp8_gqa16_multi_tile_output()
        aiter.logger.info("fp8 gqa16 multi-tile decode: passed")
        check_merges_only_written_splits(dtypes.fp8, nhead=16, tile=128)
        aiter.logger.info("fp8 gqa16 short-KV multi-split merge: passed")
        check_opus_flat_decode()
        aiter.logger.info("opus flat-row decode: passed")
        check_opus_flat_supports()
        aiter.logger.info("opus flat-row supports and sizing: passed")

    for nhead, decode_qlen in args.nhead:
        df = []
        for dtype, kvtype, ctx_len, batch_size, split_per_batch in itertools.product(
            args.dtype, args.kv_dtype, args.ctxLen, args.batchSize, args.split_per_batch
        ):
            if check_support(dtype, kvtype, nhead):
                ret = test_mla(
                    ctx_len,
                    batch_size,
                    nhead,
                    args.kv_lora_rank,
                    args.qk_nope_head_dim,
                    args.qk_rope_head_dim,
                    args.v_head_dim,
                    dtype,
                    kvtype,
                    args.block_size,
                    varlen=args.varlen,
                    decode_qlen=decode_qlen,
                    split_per_batch=split_per_batch,
                    return_lse=args.return_lse,
                    is_causal=args.causal,
                    sequential_page_indices=args.sequential_page_indices,
                )
                df.append(ret)
        df = pd.DataFrame(df)
        df_md = df.to_markdown(index=False)
        aiter.logger.info("mla summary (markdown):\n%s", df_md)
    return df if args.nhead else None


if __name__ == "__main__":
    df = main()
