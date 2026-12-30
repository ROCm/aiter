"""Optimized Gluon combine (reduce_grouped_v2) + 0-LDS BF16->MXFP4 input quantizer for MI455X gfx1250."""

from __future__ import annotations

import torch
import triton
import triton.experimental.gluon.language as gl
from triton.experimental import gluon
from aiter.ops.triton._triton_kernels.quant.quant import _mxfp4_ceil_scale_from_amax
from aiter.ops.triton.fusions import attn_res as _ar


@gluon.jit
def reduce_grouped_v2_gluon(
    X,  # [M, N] bf16 (contiguous)
    Out,  # [num_groups, N] bf16
    InIndx,  # [num_groups, K] uint16 or int32
    stride_xm,
    stride_om,
    N: gl.constexpr,
    NPAD: gl.constexpr,
    K: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    N_SPLIT: gl.constexpr,
    CACHE_MOD: gl.constexpr,  # "" (L2 cached), ".cg", ".cv"
    UNROLL_BATCH: gl.constexpr,  # 1 (serial), 4 (batch 4 loads), 8 (batch 8 loads), 16 (all 16 loads in flight)
):
    """Pipelined scatter-combine: preloads expert row indices upfront and batches buffer_loads."""
    group = gl.program_id(0) // N_SPLIT
    NCHUNK: gl.constexpr = NPAD // N_SPLIT
    VEC: gl.constexpr = max(1, min(8, NCHUNK // (NUM_WARPS * 32)))
    BLKN: gl.constexpr = gl.BlockedLayout([1, VEC], [1, 32], [1, NUM_WARPS], [1, 0])
    offs_n = (gl.program_id(0) % N_SPLIT) * NCHUNK + gl.arange(
        0, NCHUNK, layout=gl.SliceLayout(0, BLKN)
    )[None, :]
    n_mask = offs_n < N

    idx_base = InIndx + group * K
    acc = gl.zeros([1, NCHUNK], dtype=gl.float32, layout=BLKN)

    if UNROLL_BATCH == 4:
        gl.static_assert(K == 16)
        for grp in gl.static_range(4):
            b0 = grp * 4
            i0 = gl.load(idx_base + b0 + 0).to(gl.int64)
            i1 = gl.load(idx_base + b0 + 1).to(gl.int64)
            i2 = gl.load(idx_base + b0 + 2).to(gl.int64)
            i3 = gl.load(idx_base + b0 + 3).to(gl.int64)
            x0 = gl.amd.gfx1250.buffer_load(
                X + i0 * stride_xm, offs_n, mask=n_mask, other=0.0, cache=CACHE_MOD
            )
            x1 = gl.amd.gfx1250.buffer_load(
                X + i1 * stride_xm, offs_n, mask=n_mask, other=0.0, cache=CACHE_MOD
            )
            x2 = gl.amd.gfx1250.buffer_load(
                X + i2 * stride_xm, offs_n, mask=n_mask, other=0.0, cache=CACHE_MOD
            )
            x3 = gl.amd.gfx1250.buffer_load(
                X + i3 * stride_xm, offs_n, mask=n_mask, other=0.0, cache=CACHE_MOD
            )
            # Exact left-to-right accumulation order matching reduce_grouped_gluon!
            acc = acc + x0.to(gl.float32)
            acc = acc + x1.to(gl.float32)
            acc = acc + x2.to(gl.float32)
            acc = acc + x3.to(gl.float32)
    elif UNROLL_BATCH == 8:
        gl.static_assert(K == 16)
        for grp in gl.static_range(2):
            b0 = grp * 8
            i0 = gl.load(idx_base + b0 + 0).to(gl.int64)
            i1 = gl.load(idx_base + b0 + 1).to(gl.int64)
            i2 = gl.load(idx_base + b0 + 2).to(gl.int64)
            i3 = gl.load(idx_base + b0 + 3).to(gl.int64)
            i4 = gl.load(idx_base + b0 + 4).to(gl.int64)
            i5 = gl.load(idx_base + b0 + 5).to(gl.int64)
            i6 = gl.load(idx_base + b0 + 6).to(gl.int64)
            i7 = gl.load(idx_base + b0 + 7).to(gl.int64)
            x0 = gl.amd.gfx1250.buffer_load(
                X + i0 * stride_xm, offs_n, mask=n_mask, other=0.0, cache=CACHE_MOD
            )
            x1 = gl.amd.gfx1250.buffer_load(
                X + i1 * stride_xm, offs_n, mask=n_mask, other=0.0, cache=CACHE_MOD
            )
            x2 = gl.amd.gfx1250.buffer_load(
                X + i2 * stride_xm, offs_n, mask=n_mask, other=0.0, cache=CACHE_MOD
            )
            x3 = gl.amd.gfx1250.buffer_load(
                X + i3 * stride_xm, offs_n, mask=n_mask, other=0.0, cache=CACHE_MOD
            )
            x4 = gl.amd.gfx1250.buffer_load(
                X + i4 * stride_xm, offs_n, mask=n_mask, other=0.0, cache=CACHE_MOD
            )
            x5 = gl.amd.gfx1250.buffer_load(
                X + i5 * stride_xm, offs_n, mask=n_mask, other=0.0, cache=CACHE_MOD
            )
            x6 = gl.amd.gfx1250.buffer_load(
                X + i6 * stride_xm, offs_n, mask=n_mask, other=0.0, cache=CACHE_MOD
            )
            x7 = gl.amd.gfx1250.buffer_load(
                X + i7 * stride_xm, offs_n, mask=n_mask, other=0.0, cache=CACHE_MOD
            )
            acc = acc + x0.to(gl.float32)
            acc = acc + x1.to(gl.float32)
            acc = acc + x2.to(gl.float32)
            acc = acc + x3.to(gl.float32)
            acc = acc + x4.to(gl.float32)
            acc = acc + x5.to(gl.float32)
            acc = acc + x6.to(gl.float32)
            acc = acc + x7.to(gl.float32)
    else:
        for i in gl.static_range(K):
            idx_i = gl.load(idx_base + i).to(gl.int64)
            x = gl.amd.gfx1250.buffer_load(
                X + idx_i * stride_xm, offs_n, mask=n_mask, other=0.0, cache=CACHE_MOD
            )
            acc = acc + x.to(gl.float32)

    gl.amd.gfx1250.buffer_store(
        acc.to(Out.dtype.element_ty),
        Out + group.to(gl.int64) * stride_om,
        offs_n,
        mask=n_mask,
    )


def launch_reduce_v2(
    y_mat, scatter_indx, *, num_warps=4, n_split=1, cache_mod=".cv", unroll_batch=4
):
    if y_mat.ndim == 3:
        y_mat = y_mat.squeeze(0)
    idx = scatter_indx.view(-1, 16)
    num_groups, K = idx.shape
    N = y_mat.shape[-1]
    npad = triton.next_power_of_2(N)
    out = torch.empty((num_groups, N), dtype=y_mat.dtype, device=y_mat.device)
    reduce_grouped_v2_gluon[(num_groups * n_split,)](
        y_mat,
        out,
        idx,
        y_mat.stride(0),
        out.stride(0),
        N=N,
        NPAD=npad,
        K=K,
        NUM_WARPS=num_warps,
        N_SPLIT=n_split,
        CACHE_MOD=cache_mod,
        UNROLL_BATCH=unroll_batch,
        num_warps=num_warps,
    )
    return out


@gluon.jit
def quant_mxfp4_fast_gluon(
    X,  # [T, D] bf16
    stride_x,
    OutQ,  # [T, D // 2] uint8
    OutS,  # [T, D // 32] uint8
    T,
    D: gl.constexpr,
    ROWS_PER_WG: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """0-LDS, coalesced BF16 -> MXFP4 (roundup 1e-10 floor + v_cvt_scalef32_pk8_fp4_f32) quantizer.
    Each thread owns a full 32-element quant group -> ZERO cross-lane reduction, ZERO LDS, 16B stores!
    """
    QG: gl.constexpr = D // 32  # 112 for D=3584
    QGP: gl.constexpr = 1 << (QG - 1).bit_length()  # 128
    # Layout: [ROWS_PER_WG, QGP, 32] -> each thread owns [1, 1, 32] (1 entire quant group!)
    # 32 lanes along QGP -> 4 iterations per lane for QGP=128; warps along ROWS_PER_WG!
    LQ3: gl.constexpr = gl.BlockedLayout(
        [1, 1, 32], [1, 32, 1], [NUM_WARPS, 1, 1], [2, 1, 0]
    )
    R3: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, LQ3))
    G3: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(2, LQ3))
    C3: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(1, LQ3))

    r0 = gl.program_id(0) * ROWS_PER_WG
    rel_r = gl.arange(0, ROWS_PER_WG, layout=R3)[:, None, None]
    rows = r0 + rel_r
    grps = gl.arange(0, QGP, layout=G3)[None, :, None]
    cols = gl.arange(0, 32, layout=C3)[None, None, :]
    rmask = rows < T
    gmask = grps < QG

    x_offs = rel_r * stride_x + (grps * 32 + cols)
    xf = gl.amd.gfx1250.buffer_load(
        X + r0.to(gl.int64) * stride_x, x_offs, mask=rmask & gmask, other=0.0
    ).to(gl.float32)

    amax = gl.max(gl.abs(xf), axis=2, keep_dims=True)
    e8, _ = _mxfp4_ceil_scale_from_amax(amax, 254, 1e-10)
    xf2 = gl.reshape(xf, [ROWS_PER_WG, QGP * 32])
    e8_2 = gl.reshape(e8, [ROWS_PER_WG, QGP])
    packed = gl.amd.gfx1250.scaled_downcast(xf2, e8_2, "e2m1", axis=1)

    # Store packed [ROWS_PER_WG, QGP * 16] uint8 via coalesced buffer_store
    LP2: gl.constexpr = gl.BlockedLayout([1, 16], [1, 32], [NUM_WARPS, 1], [1, 0])
    packed2 = gl.convert_layout(packed, LP2)
    rel_rp = gl.arange(0, ROWS_PER_WG, layout=gl.SliceLayout(1, LP2))[:, None]
    cp = gl.arange(0, QGP * 16, layout=gl.SliceLayout(0, LP2))[None, :]
    gl.amd.gfx1250.buffer_store(
        packed2,
        OutQ + r0.to(gl.int64) * (D // 2),
        rel_rp * (D // 2) + cp,
        mask=((r0 + rel_rp) < T) & (cp < (D // 2)),
    )

    # Store scales [ROWS_PER_WG, QGP] uint8
    LS2: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [NUM_WARPS, 1], [1, 0])
    e8_st = gl.convert_layout(e8_2, LS2)
    rel_rs = gl.arange(0, ROWS_PER_WG, layout=gl.SliceLayout(1, LS2))[:, None]
    cs = gl.arange(0, QGP, layout=gl.SliceLayout(0, LS2))[None, :]
    gl.amd.gfx1250.buffer_store(
        e8_st,
        OutS + r0.to(gl.int64) * QG,
        rel_rs * QG + cs,
        mask=((r0 + rel_rs) < T) & (cs < QG),
    )


def launch_quant_fast(x, *, rows_per_wg=8, num_warps=4):
    T, D = x.shape
    q = torch.empty((T, D // 2), dtype=torch.uint8, device=x.device)
    s = torch.empty((T, D // 32), dtype=torch.uint8, device=x.device)
    grid = (triton.cdiv(T, rows_per_wg),)
    quant_mxfp4_fast_gluon[grid](
        x,
        x.stride(0),
        q,
        s,
        T,
        D=D,
        ROWS_PER_WG=rows_per_wg,
        NUM_WARPS=num_warps,
        num_warps=num_warps,
    )
    return q, s


@gluon.jit
def reduce_grouped_exact_split_gluon(
    X,  # [M, N] bf16
    Out,  # [num_groups, N] bf16
    InIndx,  # [num_groups, K] uint16 or int32
    stride_xm,
    stride_om,
    NCHUNK: gl.constexpr,  # e.g., 256 (N=3584 = 14 * 256 -> exact, zero mask!) or 512 (7 * 512)
    N_SPLIT: gl.constexpr,  # 14 or 7
    K: gl.constexpr,  # 16
    NUM_WARPS: gl.constexpr,  # 1 or 2
    CACHE_MOD: gl.constexpr,  # "", ".cg", ".cv"
):
    """High-occupancy decode combine: N_SPLIT exact chunks of 256 (1x b128 load per expert per lane!),
    launching num_groups*14 WGs (1,344 WGs @ M=96, 3,360 WGs @ M=240) with 2x8 batched loads + exact FP32 sum!
    """
    pid = gl.program_id(0)
    group = pid // N_SPLIT
    chunk = pid % N_SPLIT
    VEC: gl.constexpr = NCHUNK // (NUM_WARPS * 32)
    BLKN: gl.constexpr = gl.BlockedLayout([1, VEC], [1, 32], [1, NUM_WARPS], [1, 0])
    offs_n = (
        chunk * NCHUNK + gl.arange(0, NCHUNK, layout=gl.SliceLayout(0, BLKN))[None, :]
    )
    idx_base = InIndx + group * K
    acc = gl.zeros([1, NCHUNK], dtype=gl.float32, layout=BLKN)

    # Batch 8 indices + 8 buffer_loads at a time, exact left-to-right FP32 sum!
    for grp in gl.static_range(2):
        b0 = grp * 8
        i0 = gl.load(idx_base + b0 + 0).to(gl.int64)
        i1 = gl.load(idx_base + b0 + 1).to(gl.int64)
        i2 = gl.load(idx_base + b0 + 2).to(gl.int64)
        i3 = gl.load(idx_base + b0 + 3).to(gl.int64)
        i4 = gl.load(idx_base + b0 + 4).to(gl.int64)
        i5 = gl.load(idx_base + b0 + 5).to(gl.int64)
        i6 = gl.load(idx_base + b0 + 6).to(gl.int64)
        i7 = gl.load(idx_base + b0 + 7).to(gl.int64)
        x0 = gl.amd.gfx1250.buffer_load(X + i0 * stride_xm, offs_n, cache=CACHE_MOD)
        x1 = gl.amd.gfx1250.buffer_load(X + i1 * stride_xm, offs_n, cache=CACHE_MOD)
        x2 = gl.amd.gfx1250.buffer_load(X + i2 * stride_xm, offs_n, cache=CACHE_MOD)
        x3 = gl.amd.gfx1250.buffer_load(X + i3 * stride_xm, offs_n, cache=CACHE_MOD)
        x4 = gl.amd.gfx1250.buffer_load(X + i4 * stride_xm, offs_n, cache=CACHE_MOD)
        x5 = gl.amd.gfx1250.buffer_load(X + i5 * stride_xm, offs_n, cache=CACHE_MOD)
        x6 = gl.amd.gfx1250.buffer_load(X + i6 * stride_xm, offs_n, cache=CACHE_MOD)
        x7 = gl.amd.gfx1250.buffer_load(X + i7 * stride_xm, offs_n, cache=CACHE_MOD)
        acc = acc + x0.to(gl.float32)
        acc = acc + x1.to(gl.float32)
        acc = acc + x2.to(gl.float32)
        acc = acc + x3.to(gl.float32)
        acc = acc + x4.to(gl.float32)
        acc = acc + x5.to(gl.float32)
        acc = acc + x6.to(gl.float32)
        acc = acc + x7.to(gl.float32)

    gl.amd.gfx1250.buffer_store(
        acc.to(Out.dtype.element_ty),
        Out + group.to(gl.int64) * stride_om,
        offs_n,
    )


def launch_reduce_exact_split(
    y_mat, scatter_indx, *, n_split=14, num_warps=1, cache_mod=".cv", out=None
):
    if y_mat.ndim == 3:
        y_mat = y_mat.squeeze(0)
    idx = scatter_indx.view(-1, 16)
    num_groups, K = idx.shape
    N = y_mat.shape[-1]
    assert N % n_split == 0
    if out is None:
        out = torch.empty((num_groups, N), dtype=y_mat.dtype, device=y_mat.device)
    kernel = reduce_grouped_exact_split_gluon
    argv = (
        y_mat,
        out,
        idx,
        y_mat.stride(0),
        out.stride(0),
        N // n_split,
        n_split,
        K,
        num_warps,
        cache_mod,
    )
    key = None
    if _ar._LAUNCH_CACHE_ENABLED:
        # what Triton specializes on; the strides by value
        key = (kernel, *map(_ar._tensor_spec, argv[:3]), *argv[3:])
    _ar._launch_attn_res(
        key,
        num_groups * n_split,
        argv,
        {"num_warps": num_warps},
        kernel,
        kernel.arg_names,
    )
    return out
