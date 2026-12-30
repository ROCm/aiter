# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250 grouped (MoE) mxfp8_32 GEMM: FP8 activations x FP8 weights.

Operands:

- ``XQ``: ``[M, K]`` fp8. The rows of an expert are contiguous.
- ``WQ``: ``[E, N, K]`` fp8, 16x16 preshuffled for each expert.
- ``x_scale``: ``[M, K//32]`` e8m0, row-major, or the M16K4 layout
  ``[M//16, K128, 16, 4]`` of the MoE quant kernels.
- ``w_scale``: ``[E, N, 4*K128]`` e8m0, n32k4 shuffled for each expert, or
  ``[E, N//32, K//32]`` row-major 32x32 blocks.
- ``Out``: ``[M, N]`` bf16/fp16, or fp8 with a row-major ``[M, N//32]`` e8m0
  scale.

K is a multiple of 32. ``K128 = ceil(K / 128)``: the M16K4 and n32k4 scales hold
whole groups of 128, and the generic kernel reads zeros past K.
"""

from __future__ import annotations

import torch
from torch import Tensor

from . import mxfp8_bpreshuffle_gemm_gfx1250 as _g

MX32_BLOCK_K = 32
TILE_K = 128
_OUT_IS_F16 = {torch.bfloat16: 0, torch.float16: 1}


_HAS_BIAS = {torch.bfloat16: 1, torch.float32: 2, torch.float16: 3}


def scale_k_blocks(k: int) -> int:
    """e8m0 bytes for each row of an M16K4 or n32k4 scale: whole groups of 128."""
    return -(-k // 128) * 4


def m16k4_scale_to_row_major(scale: Tensor, rows: int, k: int) -> Tensor:
    """Copy an M16K4 e8m0 scale ``[rows//16, K128, 16, 4]`` to row-major rows of
    ``scale_k_blocks(k)`` bytes."""
    s = scale.view(rows // 16, -(-k // 128), 16, 4).permute(0, 2, 1, 3)
    return s.reshape(rows, -1).contiguous()


def grouped_a8w8_fuses_quant(
    tile_m: int, m_warp: int, n_warp: int, tile_n: int, swiglu: bool
) -> bool:
    """True if the kernel of this tile quantizes its output to MXFP8."""
    return tile_n % (64 if swiglu else 32) == 0


def grouped_a8w8_num_buffers(num_buffers: int, K: int, tile_k: int = TILE_K) -> int:
    """Largest buffer count, at most ``num_buffers``, that the generic kernel
    can run on the K tiles of ``K``. The last K tile can be in part past ``K``."""
    return max(2, min(int(num_buffers), -(-K // tile_k)))


def grouped_a8w8_compute_bound(
    tile_m: int, tile_n: int, m_warp: int, n_warp: int, num_buffers: int, K: int
) -> bool:
    """True if the compute-bound kernel runs this tile. Only the profiles of
    ``_COMPUTE_PROFILES`` have a K tail."""
    return (m_warp, n_warp) == (2, 2) and (
        K % TILE_K == 0 or (tile_m, tile_n, num_buffers) in _COMPUTE_PROFILES
    )


def _check_operands(
    XQ,
    WQ,
    x_scale,
    w_scale,
    Out,
    psum,
    bias,
    tile_n,
    cluster_n,
    w_scale_32x32,
    swiglu,
    scale_out=None,
    k_tail_ok=False,
    x_scale_m16k4=False,
):
    M, K = XQ.shape
    E, N, _ = WQ.shape
    k_blocks = K // MX32_BLOCK_K
    sb_shape = (E, N // 32, k_blocks) if w_scale_32x32 else (E, N, scale_k_blocks(K))
    sa_shape = (M, scale_k_blocks(K) if x_scale_m16k4 else k_blocks)
    if k_tail_ok and x_scale.dim() == 2 and x_scale.shape[1] == scale_k_blocks(K):
        # A row-major scale can also hold whole groups of 128.
        sa_shape = (M, scale_k_blocks(K))
    if (
        tuple(WQ.shape) != (E, N, K)
        or K % (MX32_BLOCK_K if k_tail_ok else TILE_K)
        or N % (tile_n * cluster_n)
        or tuple(x_scale.shape) != sa_shape
        or tuple(w_scale.shape) != sb_shape
        or tuple(Out.shape) != (M, N // 2 if swiglu else N)
        or (scale_out is None and Out.dtype not in _OUT_IS_F16)
        or (
            scale_out is not None
            and (
                Out.element_size() != 1
                or tuple(scale_out.shape)
                not in (
                    (M, Out.shape[1] // MX32_BLOCK_K),
                    (M, scale_k_blocks(Out.shape[1])),
                )
                or not scale_out.is_contiguous()
            )
        )
        or psum.dtype != torch.int32
        or tuple(psum.shape) != (E,)
        or (
            bias is not None
            and (
                tuple(bias.shape) != (E, N)
                or bias.dtype not in _HAS_BIAS
                or not bias.is_contiguous()
            )
        )
        or not all(t.is_contiguous() for t in (XQ, WQ, x_scale, w_scale, Out, psum))
    ):
        raise RuntimeError(
            "[FlyDSL gfx1250 grouped mxfp8_32] unsupported operands: "
            f"XQ {tuple(XQ.shape)}, WQ {tuple(WQ.shape)}, x_scale "
            f"{tuple(x_scale.shape)}, w_scale {tuple(w_scale.shape)}, Out "
            f"{tuple(Out.shape)} {Out.dtype}, psum {tuple(psum.shape)}, bias "
            f"{None if bias is None else (tuple(bias.shape), bias.dtype)}, "
            f"tile_n {tile_n}, cluster_n {cluster_n}"
        )


def run_grouped_gemm_a8w8_mxfp8_32_generic_gfx1250(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Out: Tensor,
    psum: Tensor,
    *,
    bias: Tensor | None = None,
    m_align: int = 0,
    tile_m: int = 16,
    tile_n: int = 1024,
    tile_k: int = 128,
    m_warp: int = 1,
    n_warp: int = 4,
    num_buffers: int = 2,
    cluster_n: int = 1,
    w_scale_32x32: bool = False,
    swiglu: bool = False,
    swiglu_limit: float = 7.0,
    x_scale_m16k4: bool = False,
    scale_out: Tensor | None = None,
    persistent_programs: int = 0,
) -> Tensor:
    """Run the generic (memory-bound) mxfp8_32 kernel on the contiguous psum layout.

    ``XQ``, ``x_scale`` and ``Out`` have the fixed worst-case row count; ``psum``
    is int32 ``[E]`` with the end row of each expert, and each expert starts on
    a multiple of ``m_align`` (``tile_m`` when 0). ``bias`` is ``[E, N]``.
    ``x_scale_m16k4`` reads ``x_scale`` in the M16K4 layout. With ``scale_out``
    the kernel writes ``Out`` as fp8 and its row-major e8m0 scale to ``scale_out``.
    K is a multiple of 32: the kernel reads zeros past it in the last K tile.
    """
    M, K = XQ.shape
    E, N, _ = WQ.shape
    _check_operands(
        XQ,
        WQ,
        x_scale,
        w_scale,
        Out,
        psum,
        bias,
        tile_n,
        cluster_n,
        w_scale_32x32,
        swiglu,
        scale_out,
        k_tail_ok=True,
        x_scale_m16k4=x_scale_m16k4,
    )
    if x_scale_m16k4 and (M % 16 or tile_m % 16):
        raise RuntimeError("[FlyDSL gfx1250 grouped mxfp8_32] M16K4 scale needs M % 16")
    # The kernel rounds the K tiles up: the last one is in part past K.
    k_tail = K % tile_k != 0
    k_tiles = -(-K // tile_k)
    min_k_tiles = 1 if num_buffers == 2 else num_buffers
    if k_tiles < min_k_tiles:
        raise RuntimeError(
            f"[FlyDSL gfx1250 grouped mxfp8_32] {num_buffers} buffers need "
            f"{min_k_tiles} or more K tiles, got {k_tiles}"
        )
    if not k_tail and persistent_programs and k_tiles % num_buffers:
        raise RuntimeError(
            "[FlyDSL gfx1250 grouped mxfp8_32] persistent programs need a whole "
            f"number of ring turns: K tiles {k_tiles}, buffers {num_buffers}"
        )
    _g._lazy_import()
    stream = _g._fx.Stream(torch.cuda.current_stream(device=XQ.device))
    constexpr = (
        tile_m,
        tile_n,
        tile_k,
        m_warp,
        n_warp,
        _OUT_IS_F16.get(Out.dtype, 0),
        int(num_buffers),
        1,
        int(cluster_n),
        True,
    )
    x_scale_m16k4 = bool(x_scale_m16k4)
    fuse_quant = scale_out is not None
    so_k128 = fuse_quant and scale_out.shape[1] != Out.shape[1] // MX32_BLOCK_K
    specialization = constexpr + (MX32_BLOCK_K, 1, False, 0, False, x_scale_m16k4)
    swiglu = bool(swiglu)
    swiglu_limit = float(swiglu_limit)
    has_bias = _HAS_BIAS[bias.dtype] if bias is not None else 0
    m_align = 0 if m_align == tile_m else int(m_align)
    specialization += (
        bool(w_scale_32x32),
        False,
        fuse_quant,
        0,  # k_pipe
        False,  # b_nt
        E,
        swiglu,
        swiglu_limit,
        m_align,
        has_bias,
        x_scale_m16k4,
        int(persistent_programs),
        k_tail,
        so_k128,
    )
    _g._run_compiled(
        _g.gemm_a8w8_launcher.lazy(),
        _g._ptr_arg(Out),
        _g._ptr_arg(XQ),
        _g._ptr_arg(WQ),
        _g._ptr_arg(x_scale),
        _g._ptr_arg(w_scale),
        M,
        stream,
        N,
        K,
        x_scale.shape[1],
        K,
        Out.stride(0),
        *constexpr,
        MX32_BLOCK_K,
        1,
        False,  # batched
        0,  # preload_ks
        1,  # batch
        False,  # a_preshuffle
        x_scale_m16k4,  # a_scale_preshuffled
        bool(w_scale_32x32),
        k_tail,
        _g._ptr_arg(scale_out if fuse_quant else Out),
        _g._ptr_arg(psum),
        _g._ptr_arg(bias if bias is not None else psum),
        fuse_quant,
        0,  # k_pipe
        False,  # b_nt
        False,  # gate_up
        swiglu_limit,
        False,  # swiglu_oai
        False,  # fuse_act_mul
        0.0,  # act_limit
        0,  # pipelined
        E,  # grouped
        swiglu,
        m_align,
        has_bias,
        x_scale_m16k4,  # a_scale_m16
        int(persistent_programs),
        so_k128,
        specialization_key=specialization,
    )
    return Out


def run_grouped_gemm_a8w8_mxfp8_32_gfx1250(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Out: Tensor,
    psum: Tensor,
    *,
    bias: Tensor | None = None,
    m_align: int = 0,
    tile_m: int = 256,
    tile_n: int = 256,
    num_buffers: int = 4,
    cluster_n: int = 4,
    w_scale_32x32: bool = False,
    swiglu: bool = False,
    swiglu_limit: float = 7.0,
    scale_out: Tensor | None = None,
) -> Tensor:
    """Run the compute-bound mxfp8_32 kernel on the contiguous psum layout.

    ``XQ``, ``x_scale`` and ``Out`` have the fixed worst-case row count; ``psum``
    is int32 ``[E]`` with the end row of each expert, and each expert starts on
    a multiple of ``m_align`` (``tile_m`` when 0). ``bias`` is ``[E, N]``.
    """
    M, K = XQ.shape
    E, N, _ = WQ.shape
    k_tail = K % TILE_K != 0
    k_pair = _g.compute_kernel_k_pair(num_buffers, tile_n, tile_m)
    num_k_tiles = -(-K // (TILE_K * k_pair)) * k_pair if k_tail else K // TILE_K
    so_k128 = (
        scale_out is not None and scale_out.shape[1] != Out.shape[1] // MX32_BLOCK_K
    )
    _check_operands(
        XQ,
        WQ,
        x_scale,
        w_scale,
        Out,
        psum,
        bias,
        tile_n,
        cluster_n,
        w_scale_32x32,
        swiglu,
        scale_out,
        k_tail_ok=not w_scale_32x32,
    )
    if K < 512 or num_k_tiles % k_pair:
        raise RuntimeError(
            f"[FlyDSL gfx1250 grouped mxfp8_32] K {K} needs 512 or more and whole "
            f"groups of {k_pair} K tiles"
        )
    has_bias = _HAS_BIAS[bias.dtype] if bias is not None else 0
    m_align = 0 if m_align == tile_m else int(m_align)
    _g._lazy_import()
    stream = _g._fx.Stream(torch.cuda.current_stream(device=XQ.device))
    use_cluster = cluster_n > 1
    specialization = (
        tile_m,
        tile_n,
        TILE_K,
        2,
        2,
        _OUT_IS_F16.get(Out.dtype, 0),
        int(num_buffers),
        use_cluster,
        int(cluster_n),
        MX32_BLOCK_K,
        1,
        False,
        1,
        False,
        False,
        _g.compute_kernel_k_tiles_class(num_k_tiles),
        bool(w_scale_32x32),
        False,
    )
    # fuse_quant_out, m_run_cap, c_vmem_store, xcd_swizzle, rotate_n, n_major,
    # fuse_act_mul, act_limit, l2_prefetch, then the grouped options.
    tail = (scale_out is not None, 32, False, 0, False, False, False, 0.0, False)
    tail += (E, bool(swiglu), float(swiglu_limit), m_align, has_bias, k_tail, so_k128)
    _g._run_compiled(
        _g._gemm_a8w8_compute_bound_launcher.lazy(),
        _g._ptr_arg(Out),
        _g._ptr_arg(XQ),
        _g._ptr_arg(WQ),
        _g._ptr_arg(x_scale),
        _g._ptr_arg(w_scale),
        M,
        stream,
        N,
        K,
        x_scale.shape[1],
        K,
        Out.stride(0),
        _g._ptr_arg(Out if scale_out is None else scale_out),  # arg_out
        1,
        _g._ptr_arg(psum),
        _g._ptr_arg(bias if bias is not None else psum),
        *specialization,
        1,  # batch
        *tail,
        specialization_key=specialization + tail,
    )
    return Out


# (tile_m, tile_n, num_buffers) that the compute-bound kernel has, with 2x2 waves.
_COMPUTE_PROFILES = {
    (256, 256, 4),
    (256, 256, 2),
    (128, 128, 4),
    (128, 256, 4),
    (192, 320, 4),
}


def flydsl_grouped_gemm_a8w8_masked(
    out: Tensor,
    a: Tensor,
    w: Tensor,
    a_scale: Tensor,
    w_scale: Tensor,
    psum: Tensor,
    *,
    n_experts: int,
    contiguous_m: int,
    N: int,
    K: int,
    tile_m: int,
    tile_n: int,
    tile_k: int = 128,
    m_warp: int = 1,
    n_warp: int = 4,
    num_buffers: int = 2,
    cluster_n: int = 1,
    swiglu: bool = False,
    swiglu_limit: float = 7.0,
    bias: Tensor | None = None,
    m_align: int = 0,
    a_scale_m16k4: bool = False,
    scale_out: Tensor | None = None,
    persistent_workers: int = 0,
) -> Tensor:
    """One GEMM of the grouped MoE with FP8 activations and MXFP8 weights.

    The operands are those of the grouped MoE pipeline: ``a`` is ``contiguous_m``
    rows of K fp8 bytes with a ``[contiguous_m, K // 32]`` e8m0 scale (row-major,
    or the layout of the MoE quant kernels with ``a_scale_m16k4``), ``w`` is
    ``[n_experts, N, K]`` fp8 from ``moe_shuffle_weight``, ``w_scale`` its
    ``moe_shuffle_scale`` bytes, ``psum`` the end row of each expert. With
    ``swiglu`` the output has ``N // 2`` columns. With ``scale_out`` the output
    is fp8 and ``scale_out`` gets its row-major e8m0 scale; only the tiles of
    ``grouped_a8w8_fuses_quant`` have this. 2x2 waves select the compute-bound
    kernel, other wave grids the generic kernel. With ``persistent_workers`` the
    generic kernel runs that many programs, each over a share of the tiles.
    K is a multiple of 32; the M16K4 ``a_scale`` and ``w_scale`` hold whole
    groups of 128 (``scale_k_blocks``); a row-major ``a_scale`` or ``scale_out``
    can have either width. With a K that is not a multiple of 128, the generic
    kernel takes the 2x2 tiles that the compute-bound kernel does not have.
    """
    out2 = out.view(contiguous_m, -1)
    XQ = a.view(contiguous_m, K)
    WQ = w.view(n_experts, N, K)
    compute = grouped_a8w8_compute_bound(tile_m, tile_n, m_warp, n_warp, num_buffers, K)
    if a_scale_m16k4 and compute:
        a_scale = m16k4_scale_to_row_major(a_scale, contiguous_m, K)
        a_scale_m16k4 = False
    x_scale = a_scale.view(contiguous_m, -1)
    ws = w_scale.view(n_experts, N, scale_k_blocks(K))
    cluster_n = max(1, int(cluster_n))
    kw = {
        "bias": bias,
        "m_align": m_align,
        "swiglu": swiglu,
        "swiglu_limit": swiglu_limit,
    }
    if compute:
        if (tile_m, tile_n, num_buffers) not in _COMPUTE_PROFILES or tile_k != TILE_K:
            raise ValueError(
                f"[FlyDSL gfx1250 grouped mxfp8_32] no compute-bound kernel for tile "
                f"{tile_m}x{tile_n}x{tile_k} with {num_buffers} buffers"
            )
        run_grouped_gemm_a8w8_mxfp8_32_gfx1250(
            XQ,
            WQ,
            x_scale,
            ws,
            out2,
            psum,
            tile_m=tile_m,
            tile_n=tile_n,
            num_buffers=num_buffers,
            cluster_n=cluster_n,
            scale_out=(None if scale_out is None else scale_out.view(contiguous_m, -1)),
            **kw,
        )
    else:
        run_grouped_gemm_a8w8_mxfp8_32_generic_gfx1250(
            XQ,
            WQ,
            x_scale,
            ws,
            out2,
            psum,
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            m_warp=m_warp,
            n_warp=n_warp,
            num_buffers=num_buffers,
            cluster_n=cluster_n,
            x_scale_m16k4=a_scale_m16k4,
            scale_out=(None if scale_out is None else scale_out.view(contiguous_m, -1)),
            persistent_programs=int(persistent_workers),
            **kw,
        )
    return out
