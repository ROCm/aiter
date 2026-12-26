# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import itertools

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl import (
    flydsl_pa_decode_sparse,
    flydsl_pa_decode_sparse_supported,
)
from aiter.ops.triton.attention.pa_decode_sparse import pa_decode_sparse
from aiter.test_common import benchmark, checkAllclose, run_perftest

SUPPORTED_GFX = ["gfx950"]
HEADS = 32
HEAD_DIM = 512
NOPE_DIM = 448
ROPE_DIM = 64
PACKED_ROW_BYTES = 584


def make_fp8_dsv4_cache(num_tokens: int, block_size: int, device: torch.device):
    """Build a packed ``[nb, block_size, 584]`` uint8 cache and its fp32 decode."""
    num_blocks = (num_tokens + block_size - 1) // block_size
    padded = num_blocks * block_size
    nope = torch.randn((padded, NOPE_DIM), dtype=torch.bfloat16, device=device) * 0.25
    rope = torch.randn((padded, ROPE_DIM), dtype=torch.bfloat16, device=device) * 0.25

    groups = nope.float().view(padded, NOPE_DIM // 64, 64)
    amax = groups.abs().amax(dim=-1).clamp(min=1.1754943508222875e-38)
    exp_bits = (torch.ceil(torch.log2(amax / 448.0)) + 127.0).clamp(0.0, 254.0)
    scale = torch.exp2(exp_bits - 127.0)
    q_fp8 = (groups / scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
    nope_deq = (q_fp8.float() * scale.unsqueeze(-1)).view(padded, NOPE_DIM)
    deq = torch.cat([nope_deq, rope.float()], dim=-1)

    cache = torch.empty(
        (num_blocks, block_size, PACKED_ROW_BYTES), dtype=torch.uint8, device=device
    )
    flat = cache.view(num_blocks, block_size * PACKED_ROW_BYTES)
    rows_bytes = flat[:, : block_size * 576].view(num_blocks, block_size, 576)
    rows_bytes[:, :, :NOPE_DIM] = q_fp8.view(torch.uint8).view(
        num_blocks, block_size, NOPE_DIM
    )
    rows_bytes[:, :, NOPE_DIM:] = rope.view(torch.uint8).view(
        num_blocks, block_size, ROPE_DIM * 2
    )
    trailer = flat[:, block_size * 576 :].view(num_blocks, block_size, 8)
    trailer[:, :, :7] = exp_bits.to(torch.uint8).view(num_blocks, block_size, 7)
    trailer[:, :, 7] = 0
    return cache, deq


def _apply_inv_rope(
    x: torch.Tensor, positions: torch.Tensor, cos_sin: torch.Tensor
) -> torch.Tensor:
    out = x.clone()
    cs = cos_sin[positions.long()]
    cos = cs[:, None, : ROPE_DIM // 2]
    sin = cs[:, None, ROPE_DIM // 2 :]
    tail = out[:, :, NOPE_DIM:]
    even = tail[:, :, 0::2].clone()
    odd = tail[:, :, 1::2].clone()
    out[:, :, NOPE_DIM::2] = even * cos + odd * sin
    out[:, :, NOPE_DIM + 1 :: 2] = odd * cos - even * sin
    return out


def run_torch(
    q: torch.Tensor,
    main_deq: torch.Tensor,
    main_indices: torch.Tensor,
    main_indptr: torch.Tensor,
    attn_sink: torch.Tensor | None,
    softmax_scale: float,
    *,
    extra_deq: torch.Tensor | None = None,
    extra_indices: torch.Tensor | None = None,
    extra_indptr: torch.Tensor | None = None,
    inv_rope_positions: torch.Tensor | None = None,
    inv_rope_cos_sin_cache: torch.Tensor | None = None,
) -> torch.Tensor:
    """FP32 reference for two-segment sparse MLA with sink and inverse RoPE."""
    num_rows, num_heads, head_dim = q.shape
    out = torch.zeros(
        (num_rows, num_heads, head_dim), dtype=torch.float32, device=q.device
    )
    qf = q.float()
    for r in range(num_rows):
        segs = []
        s0, e0 = int(main_indptr[r]), int(main_indptr[r + 1])
        if e0 > s0:
            idx = main_indices[s0:e0]
            valid = idx[idx >= 0]
            if valid.numel() > 0:
                segs.append(main_deq[valid.long()])
        if extra_deq is not None:
            s1, e1 = int(extra_indptr[r]), int(extra_indptr[r + 1])
            if e1 > s1:
                idx = extra_indices[s1:e1]
                valid = idx[idx >= 0]
                if valid.numel() > 0:
                    segs.append(extra_deq[valid.long()])
        if not segs:
            continue
        kv = torch.cat(segs, dim=0)
        scores = (qf[r] @ kv.T) * softmax_scale
        if attn_sink is not None:
            sink = attn_sink.float().unsqueeze(-1)
            scores_full = torch.cat([scores, sink], dim=-1)
            probs = torch.softmax(scores_full, dim=-1)[:, :-1]
        else:
            probs = torch.softmax(scores, dim=-1)
        out[r] = probs @ kv
    if inv_rope_positions is not None:
        out = _apply_inv_rope(out, inv_rope_positions, inv_rope_cos_sin_cache)
    return out


def _dequant_mxfp8(
    data: torch.Tensor, scale: torch.Tensor, rows: int, heads: int, dim: int
) -> torch.Tensor:
    step = torch.exp2(scale.float() - 127.0).view(rows, heads * dim // 32, 1)
    return (data.float().view(rows, heads * dim // 32, 32) * step).view(
        rows, heads, dim
    )


@benchmark()
def test_pa_decode_sparse(
    rows: int,
    main_len: int,
    extra_len: int,
    inv_rope: bool,
    out_mxfp8: bool,
    has_sink: bool,
):
    device = torch.device("cuda")
    torch.manual_seed(0)
    q = (
        torch.randn((rows, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device)
        * 0.125
    )
    attn_sink = (
        torch.randn((HEADS,), dtype=torch.float32, device=device) * 0.1
        if has_sink
        else None
    )
    softmax_scale = float(HEAD_DIM) ** -0.5

    pool_main = max(rows * main_len, 256)
    main_cache, main_deq = make_fp8_dsv4_cache(pool_main, 32, device)
    main_idx = torch.randint(
        0, pool_main, (rows * main_len,), dtype=torch.int32, device=device
    )
    if main_len > 0:
        main_idx[::7] = -1
    main_indptr = torch.arange(
        0, rows * main_len + 1, main_len, dtype=torch.int32, device=device
    )

    extra_kw = {}
    extra_ref_kw = {}
    if extra_len > 0:
        pool_extra = max(rows * extra_len, 512)
        extra_cache, extra_deq = make_fp8_dsv4_cache(pool_extra, 64, device)
        extra_idx = torch.randint(
            0, pool_extra, (rows * extra_len,), dtype=torch.int32, device=device
        )
        extra_idx[::5] = -1
        extra_indptr = torch.arange(
            0, rows * extra_len + 1, extra_len, dtype=torch.int32, device=device
        )
        extra_kw = {
            "extra_cache": extra_cache,
            "extra_indices": extra_idx,
            "extra_indptr": extra_indptr,
        }
        extra_ref_kw = {
            "extra_deq": extra_deq,
            "extra_indices": extra_idx,
            "extra_indptr": extra_indptr,
        }

    rope_kw = {}
    if inv_rope:
        ang = (
            torch.rand((4096, ROPE_DIM // 2), dtype=torch.float32, device=device)
            * 6.2831853
        )
        cos_sin = torch.cat([ang.cos(), ang.sin()], dim=1).contiguous()
        pos = torch.randint(0, 4096, (rows,), dtype=torch.int64, device=device)
        rope_kw = {
            "inv_rope_positions": pos,
            "inv_rope_cos_sin_cache": cos_sin,
        }

    ref = run_torch(
        q,
        main_deq,
        main_idx,
        main_indptr,
        attn_sink,
        softmax_scale,
        **extra_ref_kw,
        **rope_kw,
    )

    def _run_candidate(fn):
        if out_mxfp8:
            data = torch.empty(
                (rows, HEADS * HEAD_DIM), dtype=torch.float8_e4m3fn, device=device
            )
            scale = torch.empty(
                (rows, HEADS * HEAD_DIM // 32), dtype=torch.uint8, device=device
            )
            out = fn(
                q,
                main_cache,
                main_idx,
                main_indptr,
                attn_sink,
                softmax_scale,
                out_mxfp8=(data, scale),
                **extra_kw,
                **rope_kw,
            )
            assert out.data_ptr() == data.data_ptr()
            assert out.shape == (rows, HEADS, HEAD_DIM)
            return data, scale
        return fn(
            q,
            main_cache,
            main_idx,
            main_indptr,
            attn_sink,
            softmax_scale,
            **extra_kw,
            **rope_kw,
        )

    assert flydsl_pa_decode_sparse_supported(
        q,
        main_cache,
        main_idx,
        main_indptr,
        attn_sink,
        **extra_kw,
        **rope_kw,
    )

    candidates = {
        "gluon": lambda: _run_candidate(pa_decode_sparse),
        "flydsl": lambda: _run_candidate(flydsl_pa_decode_sparse),
    }

    total_keys = main_len + extra_len
    flops = 4 * rows * HEADS * total_keys * HEAD_DIM
    out_bytes = (
        rows * HEADS * HEAD_DIM * (1 + 1 / 32)
        if out_mxfp8
        else rows * HEADS * HEAD_DIM * 2
    )
    nbytes = (
        rows * HEADS * HEAD_DIM * 2 + rows * total_keys * PACKED_ROW_BYTES + out_bytes
    )

    rtol = 0.07 if out_mxfp8 else 1e-2
    atol = 1e-2
    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates.items():
        res, us = run_perftest(fn)
        if out_mxfp8:
            out_fp32 = _dequant_mxfp8(res[0], res[1], rows, HEADS, HEAD_DIM)
        else:
            out_fp32 = res.to(dtypes.fp32)
        err = checkAllclose(
            ref.to(dtypes.fp32),
            out_fp32,
            rtol=rtol,
            atol=atol,
            msg=f"{name}: pa_decode_sparse",
        )
        assert err == 0, f"{name}: {err:.2%} of elements outside rtol/atol"
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


def test_edge_cases():
    """Verify empty batch, empty token rows, and int32 inv_rope_positions."""
    device = torch.device("cuda")
    torch.manual_seed(1)
    softmax_scale = float(HEAD_DIM) ** -0.5

    # Empty batch (rows == 0)
    q0 = torch.empty((0, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device)
    kv0, _ = make_fp8_dsv4_cache(32, 32, device)
    idx0 = torch.empty((0,), dtype=torch.int32, device=device)
    ptr0 = torch.zeros((1,), dtype=torch.int32, device=device)
    out0 = flydsl_pa_decode_sparse(q0, kv0, idx0, ptr0, None, softmax_scale)
    assert out0.shape == (0, HEADS, HEAD_DIM)

    # Empty rows (zero keys) with pre-filled NaN output buffer (split=1 and split>1)
    for rows, splits in ((4, 4), (300, 1)):
        q = torch.randn((rows, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device)
        kv, _ = make_fp8_dsv4_cache(64, 32, device)
        idx = torch.empty((0,), dtype=torch.int32, device=device)
        ptr = torch.zeros((rows + 1,), dtype=torch.int32, device=device)
        out = torch.full_like(q, float("nan"))
        res = flydsl_pa_decode_sparse(
            q, kv, idx, ptr, None, softmax_scale, kv_splits=splits, out=out
        )
        assert torch.all(res == 0), (
            f"empty row not zeroed for rows={rows}, splits={splits}"
        )

    # int32 inv_rope_positions with out_mxfp8
    rows = 32
    q = (
        torch.randn((rows, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device)
        * 0.125
    )
    kv, deq = make_fp8_dsv4_cache(rows * 64, 32, device)
    idx = torch.arange(rows * 64, dtype=torch.int32, device=device)
    ptr = torch.arange(0, rows * 64 + 1, 64, dtype=torch.int32, device=device)
    sink = torch.randn((HEADS,), dtype=torch.bfloat16, device=device) * 0.1
    ang = (
        torch.rand((1024, ROPE_DIM // 2), dtype=torch.float32, device=device)
        * 6.2831853
    )
    cos_sin = torch.cat([ang.cos(), ang.sin()], dim=1).contiguous()
    pos32 = torch.randint(0, 1024, (rows,), dtype=torch.int32, device=device)
    ref = run_torch(
        q,
        deq,
        idx,
        ptr,
        sink,
        softmax_scale,
        inv_rope_positions=pos32,
        inv_rope_cos_sin_cache=cos_sin,
    )
    data = torch.empty(
        (rows, HEADS * HEAD_DIM), dtype=torch.float8_e4m3fn, device=device
    )
    scale = torch.empty(
        (rows, HEADS * HEAD_DIM // 32), dtype=torch.uint8, device=device
    )
    flydsl_pa_decode_sparse(
        q,
        kv,
        idx,
        ptr,
        sink,
        softmax_scale,
        inv_rope_positions=pos32,
        inv_rope_cos_sin_cache=cos_sin,
        out_mxfp8=(data, scale),
    )
    deq_out = _dequant_mxfp8(data, scale, rows, HEADS, HEAD_DIM)
    err = checkAllclose(ref, deq_out, rtol=0.07, atol=1e-2, msg="int32 pos + out_mxfp8")
    assert err == 0, f"int32 pos + out_mxfp8 failed: {err:.2%}"

    # Ragged non-multiple-of-32 lengths, all-(-1) non-empty row, and no sink / no inv_rope.
    rag_lens = [0, 17, 35, 99, 13]
    rag_rows = len(rag_lens)
    q_rag = (
        torch.randn((rag_rows, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device)
        * 0.125
    )
    kv_rag, deq_rag = make_fp8_dsv4_cache(256, 32, device)
    ptr_rag = torch.tensor(
        [0, 0, 17, 52, 151, 164], dtype=torch.int32, device=device
    )
    idx_rag = torch.randint(0, 256, (164,), dtype=torch.int32, device=device)
    idx_rag[151:164] = -1  # non-empty row with all -1 sentinels
    ref_rag = run_torch(q_rag, deq_rag, idx_rag, ptr_rag, None, softmax_scale)
    out_rag = flydsl_pa_decode_sparse(q_rag, kv_rag, idx_rag, ptr_rag, None, softmax_scale)
    err_rag = checkAllclose(
        ref_rag,
        out_rag.float(),
        rtol=1e-2,
        atol=1e-2,
        msg="ragged + all-(-1) + no-sink",
    )
    assert err_rag == 0, f"ragged + all-(-1) + no-sink failed: {err_rag:.2%}"

    # Gate checks: reject >4 GiB cache span, 0-block cache, bad cos_sin dtype, and mismatched shapes
    big_cache = torch.empty(
        (230000, 32, PACKED_ROW_BYTES), dtype=torch.uint8, device=device
    )
    assert not flydsl_pa_decode_sparse_supported(q, big_cache, idx, ptr)
    del big_cache
    zero_cache = torch.empty((0, 32, PACKED_ROW_BYTES), dtype=torch.uint8, device=device)
    assert not flydsl_pa_decode_sparse_supported(q, zero_cache, idx, ptr)
    assert not flydsl_pa_decode_sparse_supported(
        q,
        kv,
        idx,
        ptr,
        inv_rope_positions=pos32,
        inv_rope_cos_sin_cache=cos_sin.to(torch.bfloat16),
    )
    bad_ptr = torch.zeros((rows,), dtype=torch.int32, device=device)
    assert not flydsl_pa_decode_sparse_supported(q, kv, idx, bad_ptr)
    bad_out = torch.empty(
        (rows + 1, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device
    )
    assert not flydsl_pa_decode_sparse_supported(q, kv, idx, ptr, out=bad_out)


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "flydsl_pa_decode_sparse unsupported on %s; skipping", get_gfx_runtime()
        )
        return

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-r",
        "--rows",
        type=int,
        nargs="+",
        default=[4, 64, 128, 384, 2048],
        help="Query row counts to test.",
    )
    parser.add_argument(
        "--extra_lens",
        type=int,
        nargs="+",
        default=[0, 512],
        help="Extra (top-k) segment lengths.",
    )
    parser.add_argument(
        "--out_mxfp8",
        type=int,
        nargs="+",
        default=[0, 1],
        help="0 for bf16 output, 1 for MXFP8 output.",
    )
    args = parser.parse_args()

    test_edge_cases()

    results = []
    for rows, extra_len, mxfp8 in itertools.product(
        args.rows, args.extra_lens, args.out_mxfp8
    ):
        results.append(
            test_pa_decode_sparse(
                rows=rows,
                main_len=128,
                extra_len=extra_len,
                inv_rope=True,
                out_mxfp8=bool(mxfp8),
                has_sink=True,
            )
        )
    df = pd.DataFrame(results)
    try:
        table = df.to_markdown(index=False)
    except ImportError:
        table = df.to_string(index=False)
    aiter.logger.info("flydsl_pa_decode_sparse summary:\n%s", table)


if __name__ == "__main__":
    main()
