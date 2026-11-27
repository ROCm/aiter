# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from dataclasses import dataclass
from typing import Any

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.runtime.device import get_rocm_arch

from aiter.ops.flydsl.aot_cache import FlyDSLAotCache
from aiter.ops.flydsl.aot_launch import bind_aot
from aiter.utility.graph_alloc import capture_scoped_cache, persistent_alloc

from .gemm_a16w16_gfx950_utils import (
    GFX950_DMA_BYTES,
    GFX950_WAVE_SIZE,
    SPLIT_K_SEMAPHORE_MAX_LEN,
    BlockSwizzle,
    SplitKProtocol,
    get_wave_lds_offset,
    make_lds_layout,
    make_transposed_lds_layout,
    swizzled_col_idx,
    transposed_contiguous_idx,
    wait_vmcnt_and_barrier,
)
from .kernels_common import set_slp_vectorize_once_used
from .tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
    _run_compiled,
)

GEMM_A16W16_DTYPE_FP32 = 1
GEMM_A16W16_DTYPE_BF16 = 2
GEMM_A16W16_DTYPE_FP16 = 3
SPLIT_K_WORKSPACE_MAX_ELEMS = 7 * 386 * 6288


def split_k_workspace_supported(m, n, split_k, out_dtype_id, has_bias):
    """Whether a split-K launch may reduce BF16 partials through the workspace."""
    return (
        out_dtype_id == GEMM_A16W16_DTYPE_BF16
        and split_k > 1
        and not has_bias
        and split_k * m * n <= SPLIT_K_WORKSPACE_MAX_ELEMS
    )


@fx.struct
class GemmA16W16Gfx950Param:
    in_dtype_id: fx.Constexpr[int]
    out_dtype_id: fx.Constexpr[int]
    block_m: fx.Constexpr[int]
    block_n: fx.Constexpr[int]
    block_k: fx.Constexpr[int]
    stages: fx.Constexpr[int]
    is_split_k: fx.Constexpr[bool]
    m_waves: fx.Constexpr[int]
    n_waves: fx.Constexpr[int]
    k_waves: fx.Constexpr[int]
    group_m: fx.Constexpr[int]
    k_stagger: fx.Constexpr[int]
    b_non_temporal: fx.Constexpr[bool]
    bpreshuffle: fx.Constexpr[bool]
    use_half_tile_interleaved: fx.Constexpr[bool]
    use_split_k_workspace: fx.Constexpr[bool]
    a_is_transposed: fx.Constexpr[bool]
    b_is_transposed: fx.Constexpr[bool]
    has_bias: fx.Constexpr[bool]
    mma_m: fx.Constexpr[int]
    mma_n: fx.Constexpr[int]
    mma_k: fx.Constexpr[int]
    # derived params
    async_load_bytes: fx.Constexpr[int]
    in_data_bytes: fx.Constexpr[int]
    out_data_bytes: fx.Constexpr[int]
    cshuffle_r2g_vec_size: fx.Constexpr[int]
    ldg_x_threads: fx.Constexpr[int]
    block_threads: fx.Constexpr[int]
    ldg_a_iters: fx.Constexpr[int]
    ldg_b_iters: fx.Constexpr[int]
    b_stages: fx.Constexpr[int]
    residual_m_tile: fx.Constexpr[bool]


@dataclass(slots=True, kw_only=True, eq=False)
class GemmABLoadContext:
    wave_offset: Any
    tid: Any
    ks_begin: Any
    param: GemmA16W16Gfx950Param
    async_g2s_copy_atom: Any
    a_s2r_copy_atom: Any
    b_s2r_copy_atom: Any
    a_tiled_copy_atom: Any
    b_tiled_copy_atom: Any


@dataclass(slots=True, kw_only=True, eq=False)
class AsyncLoadTile:
    lds_base: Any
    src_base: Any
    lds_layout: Any
    outer_tile_size: Any
    outer_bound: Any
    global_outer_offset: Any
    leading_stride: Any
    k_tile: Any
    non_temporal: bool = False
    bpreshuffle: bool = False


def make_gemm_a16w16_gfx950_param(
    in_dtype_id: int,
    out_dtype_id: int,
    block_m: int = 256,
    block_n: int = 256,
    block_k: int = 64,
    stages: int = 2,
    split_k: int = 1,
    m_waves: int = 2,
    n_waves: int = 4,
    k_waves: int = 1,
    group_m: int = 0,
    use_half_tile_interleaved: bool = False,
    use_split_k_workspace: bool = False,
    a_is_transposed: bool = False,
    b_is_transposed: bool = True,
    has_bias: bool = False,
    mma_m: int = 16,
    mma_n: int = 16,
    mma_k: int = 32,
    k_stagger: int = 0,
    b_non_temporal: bool = False,
    bpreshuffle: bool = False,
) -> GemmA16W16Gfx950Param:
    if bpreshuffle and (not b_is_transposed or in_dtype_id != GEMM_A16W16_DTYPE_BF16):
        raise ValueError("AITER preshuffle requires transposed BF16 B")
    if bpreshuffle and (use_half_tile_interleaved or split_k != 1 or k_waves != 1):
        raise ValueError("AITER preshuffle currently requires unsplit full-tile GEMM")
    if in_dtype_id not in (GEMM_A16W16_DTYPE_BF16, GEMM_A16W16_DTYPE_FP16):
        raise ValueError(f"unsupported in_dtype_id={in_dtype_id}")
    if out_dtype_id not in (in_dtype_id, GEMM_A16W16_DTYPE_FP32):
        raise ValueError(
            f"unsupported out_dtype_id={out_dtype_id} for in_dtype_id={in_dtype_id}"
        )
    if block_m <= 0 or block_n <= 0 or block_k <= 0 or stages <= 0 or split_k <= 0:
        raise ValueError(
            "block_m, block_n, block_k, stages, and split_k must be positive"
        )
    if (mma_m, mma_n, mma_k) != (16, 16, 32):
        raise ValueError("the gfx950 layout kernel currently requires mma=16x16x32")
    if stages < 2:
        raise ValueError("stages must be at least 2 for the staged LDS pipeline")
    if m_waves <= 0 or n_waves <= 0 or k_waves <= 0:
        raise ValueError("m_waves, n_waves, and k_waves must be positive")
    if m_waves * n_waves * k_waves > 16:
        raise ValueError("the workgroup cannot contain more than 16 waves")
    if not isinstance(k_stagger, int) or isinstance(k_stagger, bool) or k_stagger < 0:
        raise ValueError("k_stagger must be a non-negative integer")
    if not isinstance(b_non_temporal, bool):
        raise TypeError("b_non_temporal must be a bool")
    if group_m < 0:
        raise ValueError("group_m must be non-negative")
    residual_m_tile = (
        in_dtype_id == GEMM_A16W16_DTYPE_BF16
        and out_dtype_id == GEMM_A16W16_DTYPE_BF16
        and (block_m, block_n, block_k, stages) == (208, 256, 64, 2)
        and split_k == 1
        and (m_waves, n_waves, k_waves) == (2, 4, 1)
        and not use_half_tile_interleaved
        and not a_is_transposed
        and b_is_transposed
        and not has_bias
    )
    in_dbytes = 2
    # Shared C uses the output dtype: fp32 output is never rounded to 16 bits.
    out_dbytes = 4 if out_dtype_id == GEMM_A16W16_DTYPE_FP32 else 2
    block_threads = m_waves * n_waves * k_waves * GFX950_WAVE_SIZE
    max_cshuffle_r2g_vec_size = 16 // out_dbytes
    if use_half_tile_interleaved:
        if k_waves != 1:
            raise ValueError("half-tile interleaved does not support slice-K")
        half_block_m = block_m // 2
        half_block_n = block_n // 2
        assert stages == 2
        assert m_waves == 2 and n_waves >= 2
        assert half_block_m * 2 == block_m
        assert half_block_n * 2 == block_n
        mma_m_half_repeat = half_block_m // m_waves // mma_m
        mma_n_half_repeat = half_block_n // n_waves // mma_n
        assert mma_m_half_repeat * m_waves * mma_m == half_block_m
        assert mma_n_half_repeat * n_waves * mma_n == half_block_n
        stg_size_per_m_step = m_waves * mma_m * half_block_n
        assert stg_size_per_m_step % block_threads == 0
        stg_work_size_per_m_step = stg_size_per_m_step // block_threads
        cshuffle_r2g_vec_size = min(max_cshuffle_r2g_vec_size, stg_work_size_per_m_step)
        assert cshuffle_r2g_vec_size in (4, 8)
        assert stg_work_size_per_m_step % cshuffle_r2g_vec_size == 0
        assert half_block_n % cshuffle_r2g_vec_size == 0
    else:
        cshuffle_r2g_vec_size = (
            min(max_cshuffle_r2g_vec_size, 4)
            if split_k > 1
            else max_cshuffle_r2g_vec_size
        )
        assert block_n % cshuffle_r2g_vec_size == 0
    b_prefetch = (
        stages == 2
        and split_k == 1
        and k_waves == 1
        and not use_half_tile_interleaved
        and not residual_m_tile
        and not a_is_transposed
        and b_is_transposed
        and block_n in (192, 224)
        and (block_m, block_n) != (256, 192)
        and (2 * block_m + 3 * block_n) * block_k * in_dbytes <= 163840
    )
    max_b_stages = (
        (163840 // (block_k * in_dbytes) - 2 * block_m) // block_n
        if b_prefetch
        else stages
    )
    b_stages = min(4, max_b_stages) if b_prefetch else stages
    smem_bytes = (stages * block_m + b_stages * block_n) * block_k * in_dbytes
    smem_bytes = max(smem_bytes, k_waves * block_m * block_n * out_dbytes)
    arch = get_rocm_arch()
    SMEM_CAPACITY_MAP = {
        "gfx942": 65536,
        "gfx950": 163840,
    }
    smem_capacity = SMEM_CAPACITY_MAP[arch]
    if smem_bytes > smem_capacity:
        raise ValueError(
            "staged LDS buffers exceed the device shared-memory capacity: "
            f"stages={stages}, block_m={block_m}, block_n={block_n}, "
            f"block_k={block_k}, smem_bytes={smem_bytes}, "
            f"capacity={smem_capacity} for arch={arch}"
        )
    # async load check
    async_load_vec_size = GFX950_DMA_BYTES // in_dbytes
    ldg_x_threads = block_k // async_load_vec_size
    if ldg_x_threads * async_load_vec_size != block_k:
        raise ValueError(
            "block_k must be divisible by the async load vector size: "
            f"block_k={block_k}, async_load_vec_size={async_load_vec_size}, "
            f"covered_k={ldg_x_threads * async_load_vec_size}"
        )
    ldg_y_threads = block_threads // ldg_x_threads
    if ldg_y_threads * ldg_x_threads != block_threads:
        raise ValueError(
            "ldg thread layout must exactly cover the workgroup: "
            f"ldg_y_threads={ldg_y_threads}, ldg_x_threads={ldg_x_threads}, "
            f"block_threads={block_threads}"
        )
    load_elems_per_iter = block_threads * async_load_vec_size
    ldg_a_iters = (block_m * block_k + load_elems_per_iter - 1) // load_elems_per_iter
    ldg_b_iters = (block_n * block_k + load_elems_per_iter - 1) // load_elems_per_iter
    if use_half_tile_interleaved:
        half_ldg_a_iters = ((block_m // 2) * block_k) // (
            block_threads * async_load_vec_size
        )
        half_ldg_b_iters = ((block_n // 2) * block_k) // (
            block_threads * async_load_vec_size
        )
        if (
            half_ldg_a_iters * block_threads * async_load_vec_size
            != (block_m // 2) * block_k
        ):
            raise ValueError(
                "Half-tile A async load tile must be exactly covered by whole-thread vector loads: "
                f"half_block_m={block_m // 2}, block_k={block_k}, "
                f"block_threads={block_threads}, async_load_vec_size={async_load_vec_size}, "
                f"half_ldg_a_iters={half_ldg_a_iters}"
            )
        if (
            half_ldg_b_iters * block_threads * async_load_vec_size
            != (block_n // 2) * block_k
        ):
            raise ValueError(
                "Half-tile B async load tile must be exactly covered by whole-thread vector loads: "
                f"half_block_n={block_n // 2}, block_k={block_k}, "
                f"block_threads={block_threads}, async_load_vec_size={async_load_vec_size}, "
                f"half_ldg_b_iters={half_ldg_b_iters}"
            )
    if ldg_a_iters * load_elems_per_iter < block_m * block_k:
        raise ValueError(
            "A async load tile is not covered by whole-thread vector loads: "
            f"block_m={block_m}, block_k={block_k}, "
            f"block_threads={block_threads}, async_load_vec_size={async_load_vec_size}, "
            f"ldg_a_iters={ldg_a_iters}, "
            f"covered={ldg_a_iters * load_elems_per_iter}, "
            f"required={block_m * block_k}"
        )
    if ldg_b_iters * load_elems_per_iter < block_n * block_k:
        raise ValueError(
            "B async load tile is not covered by whole-thread vector loads: "
            f"block_n={block_n}, block_k={block_k}, "
            f"block_threads={block_threads}, async_load_vec_size={async_load_vec_size}, "
            f"ldg_b_iters={ldg_b_iters}, "
            f"covered={ldg_b_iters * load_elems_per_iter}, "
            f"required={block_n * block_k}"
        )
    assert (stages - 2) * (ldg_a_iters + ldg_b_iters) < 63
    mma_m_repeat = block_m // m_waves // mma_m
    mma_n_repeat = block_n // n_waves // mma_n
    mma_k_repeat = block_k // k_waves // mma_k
    if mma_m_repeat * m_waves * mma_m != block_m and not residual_m_tile:
        raise ValueError(
            "block_m must be divisible by m_waves * mma_m: "
            f"block_m={block_m}, m_waves={m_waves}, mma_m={mma_m}, "
            f"mma_m_repeat={mma_m_repeat}, covered_m={mma_m_repeat * m_waves * mma_m}"
        )
    if mma_n_repeat * n_waves * mma_n != block_n:
        raise ValueError(
            "block_n must be divisible by n_waves * mma_n: "
            f"block_n={block_n}, n_waves={n_waves}, mma_n={mma_n}, "
            f"mma_n_repeat={mma_n_repeat}, covered_n={mma_n_repeat * n_waves * mma_n}"
        )
    if mma_k_repeat * k_waves * mma_k != block_k:
        raise ValueError(
            "block_k must be divisible by k_waves * mma_k: "
            f"block_k={block_k}, k_waves={k_waves}, mma_k={mma_k}, "
            f"mma_k_repeat={mma_k_repeat}, "
            f"covered_k={mma_k_repeat * k_waves * mma_k}"
        )
    return GemmA16W16Gfx950Param(
        in_dtype_id=in_dtype_id,
        out_dtype_id=out_dtype_id,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        stages=stages,
        is_split_k=split_k > 1,
        m_waves=m_waves,
        n_waves=n_waves,
        k_waves=k_waves,
        group_m=group_m,
        k_stagger=k_stagger,
        b_non_temporal=b_non_temporal,
        bpreshuffle=bpreshuffle,
        use_half_tile_interleaved=use_half_tile_interleaved,
        use_split_k_workspace=use_split_k_workspace,
        a_is_transposed=a_is_transposed,
        b_is_transposed=b_is_transposed,
        has_bias=has_bias,
        async_load_bytes=GFX950_DMA_BYTES,
        in_data_bytes=in_dbytes,
        out_data_bytes=out_dbytes,
        cshuffle_r2g_vec_size=cshuffle_r2g_vec_size,
        ldg_x_threads=ldg_x_threads,
        block_threads=block_threads,
        ldg_a_iters=ldg_a_iters,
        ldg_b_iters=ldg_b_iters,
        b_stages=b_stages,
        residual_m_tile=residual_m_tile,
        mma_m=mma_m,
        mma_n=mma_n,
        mma_k=mma_k,
    )


def make_gemm_a16w16_gfx950_kernel_name(param: GemmA16W16Gfx950Param):
    dtype_str = "fp16" if param.in_dtype_id == GEMM_A16W16_DTYPE_FP16 else "bf16"
    # "_fp32c" (fp32 C shuffle) changes FlyDSL's disk-cache key, which ignores
    # @flyc.kernel bodies, so old bf16-rounding fp32 binaries are never reused.
    out_suffix = "_fp32c" if param.out_dtype_id == GEMM_A16W16_DTYPE_FP32 else ""
    name = f"hgemm_{dtype_str}{out_suffix}_t{param.block_m}x{param.block_n}x{param.block_k}x{param.stages}"
    if param.is_split_k:
        name += "_kst4" if param.use_half_tile_interleaved else "_kst5"
    else:
        name += "_ks1"
    name += "_skws" if param.use_split_k_workspace else ""
    name += f"_w{param.m_waves}x{param.n_waves}x{param.k_waves}"
    name += f"_gm{param.group_m}"
    name += f"_stg{param.k_stagger}" if param.k_stagger else ""
    name += "_bnt" if param.b_non_temporal else ""
    name += "_bshuffle" if param.bpreshuffle else ""
    name += f"_bias{int(param.has_bias)}"
    a_layout = "t" if param.a_is_transposed else "n"
    b_layout = "t" if param.b_is_transposed else "n"
    name += f"_l{a_layout}{b_layout}"
    name += f"_bpgr{param.b_stages - 1}" if param.b_stages > param.stages else ""
    # The suffix invalidates native FlyDSL artifacts of an older HTI body.
    name += "_phti_lds3" if param.use_half_tile_interleaved else "_pft"
    return name


def make_gemm_ab_lds_layouts(
    rows_a, rows_b, block_k, a_is_transposed, b_is_transposed, bpreshuffle=False
):
    a_lds_layout = (
        make_transposed_lds_layout(rows_a, block_k)
        if const_expr(a_is_transposed)
        else make_lds_layout(rows_a, block_k)
    )
    b_lds_layout = (
        make_transposed_lds_layout(rows_b, block_k)
        if const_expr(not b_is_transposed)
        else make_lds_layout(rows_b, block_k)
    )
    if const_expr(bpreshuffle):
        # Keep each shuffled 16x32 MFMA tile contiguous through the DMA and LDS.
        b_lds_layout = fx.make_layout(
            ((16, rows_b // 16), (8, 4, block_k // 32)),
            ((8, block_k * 16), (1, 128, 512)),
        )
    return a_lds_layout, b_lds_layout


def make_gemm_ab_load_context(
    elem_dtype,
    load_tid,
    ks_begin,
    param: GemmA16W16Gfx950Param,
):
    uni_copy_atom = fx.make_copy_atom(fx.UniversalCopy128b(), elem_dtype)
    buffer_copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), elem_dtype)
    async_g2s_copy_atom = fx.make_copy_atom(
        fx.rocdl.cdna4.BufferLoadAsyncLDS128b(), 128
    )

    if const_expr(param.a_is_transposed):
        a_s2r_copy_atom = fx.make_copy_atom(
            fx.rocdl.cdna4.LDSReadTrans16_64b(), elem_dtype
        )
        a_tiled_copy_atom = a_s2r_copy_atom
    else:
        a_s2r_copy_atom = uni_copy_atom
        a_tiled_copy_atom = buffer_copy_atom
    if const_expr(not param.b_is_transposed):
        b_s2r_copy_atom = fx.make_copy_atom(
            fx.rocdl.cdna4.LDSReadTrans16_64b(), elem_dtype
        )
        b_tiled_copy_atom = b_s2r_copy_atom
    else:
        b_s2r_copy_atom = uni_copy_atom
        b_tiled_copy_atom = buffer_copy_atom

    return GemmABLoadContext(
        wave_offset=get_wave_lds_offset(load_tid, param.async_load_bytes),
        tid=load_tid,
        ks_begin=ks_begin,
        param=param,
        async_g2s_copy_atom=async_g2s_copy_atom,
        a_s2r_copy_atom=a_s2r_copy_atom,
        b_s2r_copy_atom=b_s2r_copy_atom,
        a_tiled_copy_atom=a_tiled_copy_atom,
        b_tiled_copy_atom=b_tiled_copy_atom,
    )


@flyc.jit
def async_load_to_lds(
    tile: AsyncLoadTile,
    context: GemmABLoadContext,
    load_iters,
    is_k_major,
):
    param = context.param
    tid = context.tid
    block_threads = param.block_threads
    async_load_vec_size = param.async_load_bytes // param.in_data_bytes
    ldg_x_threads = param.ldg_x_threads
    block_k = param.block_k
    elem_bytes = tile.src_base.dtype.width // 8
    lds_ptr = tile.lds_base + fx.Int32(context.wave_offset) // elem_bytes
    g2s_copy_layout = fx.make_layout(async_load_vec_size, 1)
    tile_elems = tile.outer_tile_size * block_k

    def emit_load(lds_ptr, global_offset):
        src = fx.make_view(tile.src_base + global_offset, g2s_copy_layout)
        dst = fx.make_view(lds_ptr, g2s_copy_layout)
        rocdl.sched_barrier(0)
        if const_expr(tile.non_temporal):
            # The async copy atom has no cache-policy operand. Keep the raw
            # load async too, so the existing asyncmark/wait_asyncmark groups
            # still track its completion. src_base is the buffer origin;
            # lds_ptr is wave-uniform and hardware adds the lane offset.
            rocdl.raw_ptr_buffer_load_async_lds(
                fx.rocdl.get_buffer_rsrc(tile.src_base),
                fx.to_llvm_ptr(lds_ptr),
                fx.Int32(GFX950_DMA_BYTES).ir_value(),
                fx.Int32(global_offset * elem_bytes).ir_value(),
                fx.Int32(0).ir_value(),
                fx.Int32(0).ir_value(),
                aux=ir.IntegerAttr.get(ir.IntegerType.get_signless(32), 2),
            )
        else:
            fx.copy_atom_call(context.async_g2s_copy_atom, src, dst)
        rocdl.sched_barrier(0)

    for i in range_constexpr(load_iters):
        global_tid = block_threads * i + tid
        # Only an iteration that reaches past the tile needs the per-thread check.
        all_threads_load = block_threads * (i + 1) * async_load_vec_size <= tile_elems
        if const_expr(tile.bpreshuffle):
            outer_local_idx = global_tid % 16 + global_tid // (block_k * 2) * 16
            k_local_idx = (
                global_tid // 16 % 4 * 8 + global_tid // 64 % (block_k // 32) * 32
            )
            global_k_idx = context.ks_begin + tile.k_tile * block_k + k_local_idx
        elif const_expr(is_k_major):
            outer_x_threads = tile.outer_tile_size // async_load_vec_size
            outer_lds_idx = global_tid % outer_x_threads * async_load_vec_size
            k_local_idx = global_tid // outer_x_threads
            outer_local_idx = transposed_contiguous_idx(
                outer_lds_idx,
                k_local_idx,
                tile.lds_layout,
                tile.outer_tile_size,
            )
            global_k_idx = context.ks_begin + tile.k_tile * block_k + k_local_idx
        else:
            outer_local_idx = global_tid // ldg_x_threads
            k_local_idx = global_tid % ldg_x_threads * async_load_vec_size
            global_k_idx = (
                context.ks_begin
                + tile.k_tile * block_k
                + swizzled_col_idx(
                    outer_local_idx,
                    k_local_idx,
                    tile.lds_layout,
                    block_k,
                )
            )
        global_outer_idx = tile.global_outer_offset + outer_local_idx
        safe_global_outer_idx = (global_outer_idx < tile.outer_bound).select(
            global_outer_idx, 0
        )
        if const_expr(is_k_major):
            global_offset = global_k_idx * tile.leading_stride + safe_global_outer_idx
        else:
            global_offset = safe_global_outer_idx * tile.leading_stride + global_k_idx
        if const_expr(tile.bpreshuffle):
            row, col = safe_global_outer_idx, global_k_idx
            global_offset = (
                (row // 16 * (tile.leading_stride // 32) + col // 32) * 512
                + col % 32 // 8 * 128
                + row % 16 * 8
                + col % 8
            )
        if const_expr(all_threads_load):  # noqa: SIM114
            emit_load(lds_ptr, global_offset)
        elif global_tid * async_load_vec_size < tile_elems:
            emit_load(lds_ptr, global_offset)
        if i < load_iters - 1:
            lds_ptr = lds_ptr + block_threads * async_load_vec_size


@flyc.jit
def write_cshuffle_vec_to_global(
    out,
    out_buf,
    global_offset,
    c_vec,
    is_split_k,
    is_fp32_output,
):
    vec_size = c_vec.numel
    elem_dtype = c_vec.dtype
    if const_expr(is_fp32_output):
        c_vec_global = c_vec.to(fx.Float32)
        if const_expr(is_split_k):
            atomic_atom = fx.make_copy_atom(
                fx.rocdl.BufferAtomicAdd(fx.Float32), fx.Float32
            )
            scalar_layout = fx.make_layout(1, 1)
            scalar_frag = fx.make_rmem_tensor(scalar_layout, fx.Float32)
            for elem_idx in range_constexpr(vec_size):
                scalar_frag.store(
                    fx.Vector.from_elements(
                        [c_vec_global[elem_idx]],
                        fx.Float32,
                    )
                )
                scalar_dst = fx.make_view(
                    fx.get_iter(out_buf) + global_offset + elem_idx,
                    scalar_layout,
                )
                fx.copy_atom_call(atomic_atom, scalar_frag, scalar_dst)
        else:
            fx.ptr_store(c_vec_global, fx.get_iter(out) + global_offset)
    elif const_expr(is_split_k):
        atomic_atom = fx.make_copy_atom(
            fx.rocdl.BufferAtomicPkAdd(elem_dtype), elem_dtype
        )
        pair_layout = fx.make_layout(2, 1)
        pair_frag = fx.make_rmem_tensor(pair_layout, elem_dtype)
        for pair_idx in range_constexpr(vec_size // 2):
            pair = fx.Vector.from_elements(
                [
                    c_vec[pair_idx * 2],
                    c_vec[pair_idx * 2 + 1],
                ],
                elem_dtype,
            )
            pair_frag.store(pair)
            pair_dst = fx.make_view(
                fx.get_iter(out_buf) + global_offset + pair_idx * 2,
                pair_layout,
            )
            fx.copy_atom_call(atomic_atom, pair_frag, pair_dst)
    else:
        fx.ptr_store(c_vec, fx.get_iter(out) + global_offset)


@flyc.kernel
def gemm_a16w16_gfx950_kernel(
    out: fx.Tensor,
    a: fx.Tensor,
    b: fx.Tensor,
    bias: fx.Tensor,
    semaphore: fx.Tensor,
    signal: fx.Tensor,
    m: fx.Int32,
    n: fx.Int32,
    k: fx.Int32,
    split_k: fx.Int32,
    working_k: fx.Int32,
    a_leading_stride: fx.Int32,
    b_leading_stride: fx.Int32,
    tiled_mma: fx.TiledMma,
    tail_tiled_mma: fx.TiledMma,
    param: GemmA16W16Gfx950Param,
):
    is_split_k = param.is_split_k
    atomic_split_k = is_split_k and not param.use_split_k_workspace
    is_slice_k = param.k_waves > 1
    block_m = param.block_m
    main_block_m = 192 if const_expr(param.residual_m_tile) else block_m
    tail_block_m = block_m - main_block_m
    block_n = param.block_n
    block_k = param.block_k
    k_waves = param.k_waves
    k_mma_iters_per_wave = block_k // (k_waves * param.mma_k)
    stages = param.stages
    b_stages = param.b_stages
    block_threads = param.block_threads
    ldg_a_iters = param.ldg_a_iters
    ldg_b_iters = param.ldg_b_iters
    cshuffle_r2g_vec_size = param.cshuffle_r2g_vec_size
    elem_dtype = (
        fx.Float16
        if const_expr(param.in_dtype_id == GEMM_A16W16_DTYPE_FP16)
        else fx.BFloat16
    )
    global_output_dtype = (
        fx.Float32
        if const_expr(param.out_dtype_id == GEMM_A16W16_DTYPE_FP32)
        else elem_dtype
    )
    if const_expr(atomic_split_k):
        splitk_protocol = SplitKProtocol(
            block_m,
            block_n,
            cshuffle_r2g_vec_size,
            param.out_data_bytes,
            block_threads,
            param.has_bias,
        )

    tid = fx.thread_idx.x
    threads_per_k_slice = param.m_waves * param.n_waves * GFX950_WAVE_SIZE
    tid_in_k_slice = tid % threads_per_k_slice
    k_wave_idx = tid // threads_per_k_slice
    num_pid_m = (m + block_m - 1) // block_m
    num_pid_n = (n + block_n - 1) // block_n
    block_swizzle = BlockSwizzle(
        NUM_XCDS=8,
        NUM_PIDS_THRESHOLD=256,
        GROUP_M=param.group_m,
        GROUP_M_ON_ALL_GRIDS=True,
    )
    bid_m, bid_n = block_swizzle.swizzle(num_pid_m, num_pid_n, fx.block_idx.x)
    ks_idx = fx.block_idx.y
    ks_begin = ks_idx * working_k
    ks_end = ks_begin + working_k
    ks_end = (ks_end < k).select(ks_end, k)
    k_tiles = (ks_end - ks_begin) // block_k
    if working_k % block_k != 0:
        # Previously unsupported FT splits distribute whole K tiles. Preserve
        # the existing partition boundaries for every already-valid config.
        total_tiles = k // block_k
        tiles = total_tiles // split_k
        extra = total_tiles % split_k
        prefix = (ks_idx < extra).select(ks_idx, extra)
        ks_begin = (ks_idx * tiles + prefix) * block_k
        k_tiles = tiles + (ks_idx < extra).select(fx.Int32(1), fx.Int32(0))
    if const_expr(param.k_stagger > 0):
        # Rotate only the global K loads, never the LDS ring index. The
        # actual partition length also handles a shorter final split.
        k_start = (fx.block_idx.x * param.k_stagger) % k_tiles
    block_m_offset = bid_m * block_m
    block_n_offset = bid_n * block_n

    @fx.struct
    class SharedABStorage:
        a: fx.Array[elem_dtype, stages * block_m * block_k, 16]
        b: fx.Array[elem_dtype, b_stages * block_n * block_k, 16]

    @fx.union
    class SharedStorage:
        ab: SharedABStorage
        c: fx.Array[global_output_dtype, k_waves * block_m * block_n, 16]

    storage = fx.SharedAllocator().allocate(SharedStorage)
    smem_a = storage.ab.a.peek().ptr
    smem_b = storage.ab.b.peek().ptr
    smem_c = storage.c.peek().ptr

    a_buf = fx.rocdl.make_buffer_tensor(a, max_size=True)
    b_buf = fx.rocdl.make_buffer_tensor(b, max_size=True)
    out_buf = fx.rocdl.make_buffer_tensor(out, max_size=True)
    if const_expr(param.use_split_k_workspace):
        # A workspace launch has no bias: its bias slot is the workspace.
        workspace_buf = fx.rocdl.make_buffer_tensor(bias, max_size=True)
    if const_expr(param.has_bias):
        bias_buf = fx.rocdl.make_buffer_tensor(bias, max_size=True)
    else:
        bias_buf = None

    if const_expr(atomic_split_k):
        splitk_protocol.init(
            semaphore,
            signal,
            out,
            bias,
            tid,
            ks_idx,
            m,
            n,
            block_m_offset,
            block_n_offset,
            global_output_dtype,
            fx.block_idx.x,
            n,
        )

    ab_load_context = make_gemm_ab_load_context(
        elem_dtype,
        load_tid=tid,
        ks_begin=ks_begin,
        param=param,
    )
    a_s2r_copy_atom = ab_load_context.a_s2r_copy_atom
    b_s2r_copy_atom = ab_load_context.b_s2r_copy_atom
    a_tiled_copy_atom = ab_load_context.a_tiled_copy_atom
    b_tiled_copy_atom = ab_load_context.b_tiled_copy_atom

    if const_expr(param.residual_m_tile):
        main_c_layout = fx.make_layout(
            (main_block_m, block_n),
            (block_n, 1),
        )
        gC = fx.make_view(
            smem_c,
            main_c_layout,
        )
    else:
        gC = fx.flat_divide(out_buf, (block_m, block_n))[None, None, bid_m, bid_n]

    thr_mma = tiled_mma.thr_slice(tid_in_k_slice)
    thr_copy_A = fx.make_tiled_copy_A(a_tiled_copy_atom, tiled_mma).get_slice(
        tid_in_k_slice
    )
    thr_copy_B = fx.make_tiled_copy_B(b_tiled_copy_atom, tiled_mma).get_slice(
        tid_in_k_slice
    )

    a_load_lds_layout, b_lds_layout = make_gemm_ab_lds_layouts(
        block_m,
        block_n,
        block_k,
        param.a_is_transposed,
        param.b_is_transposed,
        param.bpreshuffle,
    )
    a_lds_layout, _ = make_gemm_ab_lds_layouts(
        main_block_m,
        block_n,
        block_k,
        param.a_is_transposed,
        param.b_is_transposed,
    )
    c_lds_layout = fx.make_layout((block_m, block_n), (block_n, 1))

    sA = fx.make_view(smem_a, a_lds_layout)
    sB = fx.make_view(smem_b, b_lds_layout)
    sC_write = fx.make_view(smem_c + k_wave_idx * block_m * block_n, c_lds_layout)

    frag_A = thr_mma.make_fragment_A(sA)
    frag_B = thr_mma.make_fragment_B(sB)
    frag_C = thr_mma.make_fragment_C(gC)
    # `retile` does not allocate new data; it reinterprets the MMA register
    # fragments with the tiled-copy layout so LDS-to-register `fx.copy` can fill them.
    frag_A_retile = thr_copy_A.retile(frag_A)
    frag_B_retile = thr_copy_B.retile(frag_B)

    row_coords = fx.make_view(0, fx.make_layout((main_block_m, block_n), (1, 0)))
    col_coords = fx.make_view(0, fx.make_layout((main_block_m, block_n), (0, 1)))
    thr_mma_cRow = thr_mma.partition_C(row_coords)
    thr_mma_cCol = thr_mma.partition_C(col_coords)

    if const_expr(is_split_k):
        frag_C.fill(0.0)
    elif const_expr(param.has_bias):
        for i in range_constexpr(fx.size(frag_C.shape).unpack()):
            col_idx = fx.get_scalar(thr_mma_cCol[i])
            global_n_idx = block_n_offset + col_idx
            safe_global_n_idx = (global_n_idx < n).select(global_n_idx, 0)
            bias_val = bias_buf[safe_global_n_idx].to(fx.Float32)
            if const_expr(is_slice_k):
                is_first_k_slice = k_wave_idx == 0
                bias_val = is_first_k_slice.select(bias_val, fx.Float32(0.0))
            frag_C[i] = bias_val
    else:
        frag_C.fill(0.0)

    if const_expr(param.residual_m_tile):
        tail_threads = param.n_waves * 2 * GFX950_WAVE_SIZE
        tail_tid = tid % tail_threads
        tail_thr_mma = tail_tiled_mma.thr_slice(tail_tid)
        tail_copy_A = fx.make_tiled_copy_A(a_tiled_copy_atom, tail_tiled_mma).get_slice(
            tail_tid
        )
        tail_copy_B = fx.make_tiled_copy_B(b_tiled_copy_atom, tail_tiled_mma).get_slice(
            tail_tid
        )
        tail_a_layout, _ = make_gemm_ab_lds_layouts(
            tail_block_m,
            block_n,
            block_k,
            param.a_is_transposed,
            param.b_is_transposed,
        )
        tail_c_layout = fx.make_layout((tail_block_m, block_n), (block_n, 1))
        tail_sA = fx.make_view(smem_a + main_block_m * block_k, tail_a_layout)
        tail_sC = fx.make_view(smem_c + main_block_m * block_n, tail_c_layout)
        tail_frag_A = tail_thr_mma.make_fragment_A(tail_sA)
        tail_frag_B = tail_thr_mma.make_fragment_B(sB)
        tail_frag_C = tail_thr_mma.make_fragment_C(tail_sC)
        tail_frag_A_retile = tail_copy_A.retile(tail_frag_A)
        tail_frag_B_retile = tail_copy_B.retile(tail_frag_B)
        tail_rows = fx.make_view(
            0,
            fx.make_layout(
                (tail_block_m, block_n),
                (1, 0),
            ),
        )
        tail_cols = fx.make_view(
            0,
            fx.make_layout(
                (tail_block_m, block_n),
                (0, 1),
            ),
        )
        tail_c_row = tail_thr_mma.partition_C(tail_rows)
        tail_c_col = tail_thr_mma.partition_C(tail_cols)
        tail_frag_C.fill(0.0)

    def async_load_a_to_lds(k_tile, stage):
        if const_expr(param.k_stagger > 0):
            shifted = k_tile + k_start
            k_tile = (shifted < k_tiles).select(shifted, shifted - k_tiles)
        async_load_to_lds(
            tile=AsyncLoadTile(
                lds_base=smem_a + stage * block_m * block_k,
                src_base=fx.get_iter(a_buf),
                lds_layout=a_load_lds_layout,
                outer_tile_size=block_m,
                outer_bound=m,
                global_outer_offset=block_m_offset,
                leading_stride=a_leading_stride,
                k_tile=k_tile,
            ),
            context=ab_load_context,
            load_iters=ldg_a_iters,
            is_k_major=param.a_is_transposed,
        )

    def async_load_b_to_lds(k_tile, stage):
        if const_expr(param.k_stagger > 0):
            shifted = k_tile + k_start
            k_tile = (shifted < k_tiles).select(shifted, shifted - k_tiles)
        async_load_to_lds(
            tile=AsyncLoadTile(
                lds_base=smem_b + stage * block_n * block_k,
                src_base=fx.get_iter(b_buf),
                non_temporal=param.b_non_temporal,
                bpreshuffle=param.bpreshuffle,
                lds_layout=b_lds_layout,
                outer_tile_size=block_n,
                outer_bound=n,
                global_outer_offset=block_n_offset,
                leading_stride=b_leading_stride,
                k_tile=k_tile,
            ),
            context=ab_load_context,
            load_iters=ldg_b_iters,
            is_k_major=not param.b_is_transposed,
        )

    def compute_stage(a_read_stage, b_read_stage, k_tile):
        thr_sA_s2r = thr_copy_A.partition_S(
            fx.make_view(smem_a + a_read_stage * block_m * block_k, a_lds_layout)
        )
        thr_sB_s2r = thr_copy_B.partition_S(
            fx.make_view(smem_b + b_read_stage * block_n * block_k, b_lds_layout)
        )
        if const_expr(param.residual_m_tile):
            tail_sA_stage = fx.make_view(
                smem_a + a_read_stage * block_m * block_k + main_block_m * block_k,
                tail_a_layout,
            )
            tail_sA_s2r = tail_copy_A.partition_S(tail_sA_stage)
            tail_sB_stage = fx.make_view(
                smem_b + b_read_stage * block_n * block_k,
                b_lds_layout,
            )
            tail_sB_s2r = tail_copy_B.partition_S(tail_sB_stage)

        def compute_k_chunk(block_k_iter):
            frag_A_chunk = frag_A[None, None, block_k_iter]
            fx.copy(
                b_s2r_copy_atom,
                thr_sB_s2r[None, None, block_k_iter],
                frag_B_retile[None, None, block_k_iter],
            )
            fx.copy(
                a_s2r_copy_atom,
                thr_sA_s2r[None, None, block_k_iter],
                frag_A_retile[None, None, block_k_iter],
            )
            if const_expr(
                (block_m, block_n) in ((224, 192), (192, 224)) and not param.is_split_k
            ):
                fx.gemm(
                    tiled_mma,
                    frag_C,
                    frag_A_chunk,
                    frag_B[None, None, block_k_iter],
                    frag_C,
                    traversal_order=fx.GemmTraversalOrder.NMK,
                )
            elif const_expr((block_m, block_n) == (160, 192) and not param.is_split_k):
                fx.gemm(
                    tiled_mma,
                    frag_C,
                    frag_A_chunk,
                    frag_B[None, None, block_k_iter],
                    frag_C,
                    traversal_order=fx.GemmTraversalOrder.NKM,
                )
            elif const_expr(
                (block_n == 192 or block_n == 224) and not param.is_split_k
            ):
                fx.gemm(
                    tiled_mma,
                    frag_C,
                    frag_A_chunk,
                    frag_B[None, None, block_k_iter],
                    frag_C,
                    traversal_order=fx.GemmTraversalOrder.MKN,
                )
            else:
                fx.gemm(
                    tiled_mma,
                    frag_C,
                    frag_A_chunk,
                    frag_B[None, None, block_k_iter],
                    frag_C,
                    traversal_order=fx.GemmTraversalOrder.KNM,
                )
            if const_expr(param.residual_m_tile):  # noqa: SIM102
                if tid < tail_threads:
                    fx.copy(
                        b_s2r_copy_atom,
                        tail_sB_s2r[None, None, block_k_iter],
                        tail_frag_B_retile[None, None, block_k_iter],
                    )
                    fx.copy(
                        a_s2r_copy_atom,
                        tail_sA_s2r[None, None, block_k_iter],
                        tail_frag_A_retile[None, None, block_k_iter],
                    )
                    fx.gemm(
                        tail_tiled_mma,
                        tail_frag_C,
                        tail_frag_A[None, None, block_k_iter],
                        tail_frag_B[None, None, block_k_iter],
                        tail_frag_C,
                        traversal_order=fx.GemmTraversalOrder.KNM,
                    )

        for k_slice in range_constexpr(k_waves):
            if k_wave_idx == k_slice:
                for block_k_iter in range_constexpr(k_mma_iters_per_wave):
                    k_iter = k_slice * k_mma_iters_per_wave + block_k_iter
                    compute_k_chunk(k_iter)
        # A 256-wide tile with two stages keeps the default schedule: these
        # hints change its time by -8% to +8%, by shape.
        if const_expr(
            (block_n in (192, 224, 320) or (block_n == 256 and stages >= 3))
            and block_k == 64
            and k_waves == 1
            and not is_split_k
            and not param.residual_m_tile
        ):
            mma_m_repeat = block_m // param.m_waves // param.mma_m
            mma_n_repeat = block_n // param.n_waves // param.mma_n
            ds_reads_per_k = mma_m_repeat + mma_n_repeat
            mfmas_per_k = mma_m_repeat * mma_n_repeat
            mfmas_per_read = mfmas_per_k // ds_reads_per_k
            mfma_remainder = mfmas_per_k - mfmas_per_read * ds_reads_per_k
            rocdl.sched_dsrd(ds_reads_per_k)
            if const_expr(mfma_remainder > 0):
                rocdl.sched_mfma(mfma_remainder)
            for _ in range_constexpr(ds_reads_per_k):
                rocdl.sched_dsrd(1)
                rocdl.sched_mfma(mfmas_per_read)
            rocdl.sched_mfma(mfmas_per_k)
            rocdl.sched_barrier(0)

    if const_expr(b_stages > stages):
        async_load_b_to_lds(0, 0)
        async_load_a_to_lds(0, 0)
        rocdl.asyncmark()
        if k_tiles > 1:
            for b_stage in range_constexpr(1, b_stages - 1):
                async_load_b_to_lds(b_stage, b_stage)
                rocdl.asyncmark()
            rocdl.wait_asyncmark(b_stages - 2)
        else:
            rocdl.wait_asyncmark(0)
        rocdl.s_barrier()
        for k_tile in range(0, k_tiles, 1):
            if k_tile < k_tiles - 1:
                next_a = k_tile + 1
                async_load_a_to_lds(next_a, next_a % stages)
                next_b = k_tile + (b_stages - 1)
                if next_b < k_tiles:
                    async_load_b_to_lds(next_b, next_b % b_stages)
                rocdl.asyncmark()
            compute_stage(k_tile % stages, k_tile % b_stages, k_tile)
            rocdl.sched_barrier(0)
            if k_tile < k_tiles - 1:
                rocdl.wait_asyncmark(0)
                rocdl.s_barrier()
    else:
        # Prime the staged LDS pipeline: preload the first `stages - 1` K tiles
        # before entering the main loop that overlaps async loads with compute.
        for stage in range_constexpr(stages - 1):
            async_load_b_to_lds(stage, stage)
            async_load_a_to_lds(stage, stage)
            rocdl.asyncmark()
        if const_expr(atomic_split_k):
            splitk_protocol.zero_c()
            expected_signal = splitk_protocol.take_ticket(split_k)
            splitk_protocol.publish(expected_signal)
        rocdl.sched_barrier(0)

        main_loop_end = k_tiles - (stages - 1)
        for k_tile in range(0, main_loop_end, 1):
            current_stage = k_tile % stages
            write_stage = (current_stage + stages - 1) % stages
            rocdl.wait_asyncmark(stages - 2)
            rocdl.s_barrier()
            async_load_b_to_lds(k_tile + (stages - 1), write_stage)
            async_load_a_to_lds(k_tile + (stages - 1), write_stage)
            rocdl.asyncmark()
            compute_stage(current_stage, current_stage, k_tile)
            rocdl.sched_barrier(0)

        current_stage = main_loop_end % stages
        for s in range_constexpr(0, stages - 1):
            rocdl.wait_asyncmark(stages - 2 - s)
            rocdl.s_barrier()
            compute_stage(current_stage, current_stage, main_loop_end + s)
            current_stage = (current_stage + 1) % stages

    frag_C_out = fx.make_fragment_like(frag_C, global_output_dtype)
    frag_C_out.store(frag_C.load().to(global_output_dtype))
    if const_expr(param.residual_m_tile):
        tail_frag_C_out = fx.make_fragment_like(tail_frag_C, global_output_dtype)
        tail_frag_C_out.store(tail_frag_C.load().to(global_output_dtype))

    gpu.barrier()
    for i in range_constexpr(fx.size(frag_C_out.shape).unpack()):
        row = fx.get_scalar(thr_mma_cRow[i])
        col = fx.get_scalar(thr_mma_cCol[i])
        sC_write[row, col] = frag_C_out[i]
    if const_expr(param.residual_m_tile):  # noqa: SIM102
        if tid < tail_threads:
            for i in range_constexpr(fx.size(tail_frag_C_out.shape).unpack()):
                row = fx.get_scalar(tail_c_row[i])
                col = fx.get_scalar(tail_c_col[i])
                tail_sC[row, col] = tail_frag_C_out[i]

    if const_expr(atomic_split_k):
        splitk_protocol.wait_until_initialized(expected_signal)
    else:
        gpu.barrier()

    cshuffle_r2g_x_threads = block_n // cshuffle_r2g_vec_size
    cshuffle_vectors = block_m * block_n // cshuffle_r2g_vec_size
    cshuffle_iters = (cshuffle_vectors + block_threads - 1) // block_threads
    lane_contig_atomics = atomic_split_k
    if const_expr(lane_contig_atomics):
        # Split-K: lanes walk consecutive output elements (one fp32, or one bf16/fp16
        # pair for the packed atomics), so each wave-level atomic covers whole 64 B
        # lines (16 lanes per line) and the memory-side read-modify-write runs once per
        # line per instruction. The vec-per-lane mapping below would touch 16 lines with
        # 4 lanes each and pay four passes per line.
        atom_elems = 1 if param.out_dtype_id == GEMM_A16W16_DTYPE_FP32 else 2
        wave_idx = tid // GFX950_WAVE_SIZE
        lane_idx = tid % GFX950_WAVE_SIZE
        tile_elems = block_m * block_n
        for i in range_constexpr(cshuffle_iters):
            chunk = (
                block_threads * i + wave_idx * GFX950_WAVE_SIZE
            ) * cshuffle_r2g_vec_size
            for j in range_constexpr(cshuffle_r2g_vec_size // atom_elems):
                elem_idx = chunk + (j * GFX950_WAVE_SIZE + lane_idx) * atom_elems
                if elem_idx < tile_elems:
                    local_row = elem_idx // block_n
                    local_col = elem_idx % block_n
                    global_row = block_m_offset + local_row
                    global_col = block_n_offset + local_col
                    if (global_row < m) and (global_col < n):
                        c_val = fx.ptr_load(
                            smem_c + elem_idx,
                            result_type=fx.Vector.make_type(
                                atom_elems, global_output_dtype
                            ),
                        )
                        for k_slice in range_constexpr(1, k_waves):
                            c_val = c_val + fx.ptr_load(
                                smem_c + k_slice * tile_elems + elem_idx,
                                result_type=fx.Vector.make_type(
                                    atom_elems, global_output_dtype
                                ),
                            )
                        write_cshuffle_vec_to_global(
                            out,
                            out_buf,
                            global_row * n + global_col,
                            c_val,
                            is_split_k,
                            param.out_dtype_id == GEMM_A16W16_DTYPE_FP32,
                        )
    for i in range_constexpr(0 if lane_contig_atomics else cshuffle_iters):
        vector_idx = block_threads * i + tid
        if vector_idx < cshuffle_vectors:
            local_row = vector_idx // cshuffle_r2g_x_threads
            local_col = vector_idx % cshuffle_r2g_x_threads * cshuffle_r2g_vec_size
            global_row = block_m_offset + local_row
            global_col = block_n_offset + local_col
            if (global_row < m) and (global_col < n):
                c_vec = fx.ptr_load(
                    smem_c + local_row * block_n + local_col,
                    result_type=fx.Vector.make_type(
                        cshuffle_r2g_vec_size, global_output_dtype
                    ),
                )
                for k_slice in range_constexpr(1, k_waves):
                    peer_c_vec = fx.ptr_load(
                        smem_c
                        + k_slice * block_m * block_n
                        + local_row * block_n
                        + local_col,
                        result_type=fx.Vector.make_type(
                            cshuffle_r2g_vec_size, global_output_dtype
                        ),
                    )
                    c_vec = c_vec + peer_c_vec
                # A contiguous output can exceed 2^31 elements.
                global_offset = fx.Int64(global_row) * n + global_col
                if const_expr(param.use_split_k_workspace):
                    partial_offset = fx.Int64(ks_idx) * m * n + global_offset
                    fx.ptr_store(
                        c_vec,
                        fx.get_iter(workspace_buf) + partial_offset,
                    )
                else:
                    write_cshuffle_vec_to_global(
                        out,
                        out_buf,
                        global_offset,
                        c_vec,
                        is_split_k,
                        param.out_dtype_id == GEMM_A16W16_DTYPE_FP32,
                    )


@flyc.kernel
def gemm_a16w16_hti_gfx950_kernel(
    out: fx.Tensor,
    a: fx.Tensor,
    b: fx.Tensor,
    bias: fx.Tensor,
    semaphore: fx.Tensor,
    signal: fx.Tensor,
    m: fx.Int32,
    n: fx.Int32,
    k: fx.Int32,
    split_k: fx.Int32,
    working_k: fx.Int32,
    a_leading_stride: fx.Int32,
    b_leading_stride: fx.Int32,
    tiled_mma: fx.TiledMma,
    tail_tiled_mma: fx.TiledMma,
    param: GemmA16W16Gfx950Param,
):
    is_split_k = param.is_split_k
    atomic_split_k = is_split_k and not param.use_split_k_workspace
    block_m = param.block_m
    block_n = param.block_n
    block_k = param.block_k
    half_block_m = block_m // 2
    half_block_n = block_n // 2
    stages = param.stages
    block_threads = param.block_threads
    n_waves = param.n_waves
    half_ldg_a_iters = param.ldg_a_iters // 2
    half_ldg_b_iters = param.ldg_b_iters // 2
    cshuffle_r2g_vec_size = param.cshuffle_r2g_vec_size
    # One C vector for each thread in an M step of the MMA: each wave group stores
    # only the C rows that it wrote to LDS.
    c_store_is_group_local = (
        param.m_waves * param.mma_m * half_block_n
        == block_threads * cshuffle_r2g_vec_size
    )
    elem_dtype = (
        fx.Float16
        if const_expr(param.in_dtype_id == GEMM_A16W16_DTYPE_FP16)
        else fx.BFloat16
    )
    global_output_dtype = (
        fx.Float32
        if const_expr(param.out_dtype_id == GEMM_A16W16_DTYPE_FP32)
        else elem_dtype
    )
    if const_expr(atomic_split_k):
        splitk_protocol = SplitKProtocol(
            block_m,
            block_n,
            cshuffle_r2g_vec_size,
            param.out_data_bytes,
            block_threads,
            param.has_bias,
        )

    tid = fx.thread_idx.x
    wid = tid // GFX950_WAVE_SIZE
    num_pid_m = (m + block_m - 1) // block_m
    num_pid_n = (n + block_n - 1) // block_n
    block_swizzle = BlockSwizzle(
        NUM_XCDS=8,
        NUM_PIDS_THRESHOLD=256,
        GROUP_M=param.group_m,
        GROUP_M_ON_ALL_GRIDS=True,
    )
    bid_m, bid_n = block_swizzle.swizzle(num_pid_m, num_pid_n, fx.block_idx.x)
    ks_idx = fx.block_idx.y
    ks_begin = ks_idx * working_k
    ks_end = ks_begin + working_k
    ks_end = (ks_end < k).select(ks_end, k)
    k_tiles = (ks_end - ks_begin) // block_k
    if const_expr(param.k_stagger > 0):
        # Rotate only the global K loads, never the LDS ring index. The
        # actual partition length also handles a shorter final split.
        k_start = (fx.block_idx.x * param.k_stagger) % k_tiles
    block_m_offset = bid_m * block_m
    block_n_offset = bid_n * block_n

    @fx.struct
    class SharedABStorage:
        a: fx.Array[elem_dtype, stages * block_m * block_k, 16]
        b: fx.Array[elem_dtype, stages * block_n * block_k, 16]

    @fx.union
    class SharedStorage:
        ab: SharedABStorage
        c: fx.Array[global_output_dtype, block_m * block_n, 16]

    storage = fx.SharedAllocator().allocate(SharedStorage)
    smem_a = storage.ab.a.peek().ptr
    smem_b = storage.ab.b.peek().ptr
    smem_c = storage.c.peek().ptr

    a_buf = fx.rocdl.make_buffer_tensor(a, max_size=True)
    b_buf = fx.rocdl.make_buffer_tensor(b, max_size=True)
    out_buf = fx.rocdl.make_buffer_tensor(out, max_size=True)
    if const_expr(param.use_split_k_workspace):
        # A workspace launch has no bias: its bias slot is the workspace.
        workspace_buf = fx.rocdl.make_buffer_tensor(bias, max_size=True)
    if const_expr(param.has_bias):
        bias_buf = fx.rocdl.make_buffer_tensor(bias, max_size=True)
    else:
        bias_buf = None

    if const_expr(atomic_split_k):
        splitk_protocol.init(
            semaphore,
            signal,
            out,
            bias,
            tid,
            ks_idx,
            m,
            n,
            block_m_offset,
            block_n_offset,
            global_output_dtype,
            fx.block_idx.x,
            n,
        )

    ab_load_context = make_gemm_ab_load_context(
        elem_dtype,
        load_tid=tid,
        ks_begin=ks_begin,
        param=param,
    )
    a_s2r_copy_atom = ab_load_context.a_s2r_copy_atom
    b_s2r_copy_atom = ab_load_context.b_s2r_copy_atom
    a_tiled_copy_atom = ab_load_context.a_tiled_copy_atom
    b_tiled_copy_atom = ab_load_context.b_tiled_copy_atom

    thr_mma = tiled_mma.thr_slice(tid)
    thr_copy_A = fx.make_tiled_copy_A(a_tiled_copy_atom, tiled_mma).get_slice(tid)
    thr_copy_B = fx.make_tiled_copy_B(b_tiled_copy_atom, tiled_mma).get_slice(tid)

    a_lds_layout, b_lds_layout = make_gemm_ab_lds_layouts(
        half_block_m,
        half_block_n,
        block_k,
        param.a_is_transposed,
        param.b_is_transposed,
        param.bpreshuffle,
    )
    c_lds_layout = fx.make_layout((half_block_m, half_block_n), (half_block_n, 1))

    def half_a_base(stage, m_part):
        return smem_a + (stage * block_m + m_part * half_block_m) * block_k

    def half_b_base(stage, n_part):
        return smem_b + (stage * block_n + n_part * half_block_n) * block_k

    def async_load_a_to_lds(m_part, k_tile, stage):
        if const_expr(param.k_stagger > 0):
            shifted = k_tile + k_start
            k_tile = (shifted < k_tiles).select(shifted, shifted - k_tiles)
        async_load_to_lds(
            tile=AsyncLoadTile(
                lds_base=half_a_base(stage, m_part),
                src_base=fx.get_iter(a_buf),
                lds_layout=a_lds_layout,
                outer_tile_size=half_block_m,
                outer_bound=m,
                global_outer_offset=block_m_offset + m_part * half_block_m,
                leading_stride=a_leading_stride,
                k_tile=k_tile,
            ),
            context=ab_load_context,
            load_iters=half_ldg_a_iters,
            is_k_major=param.a_is_transposed,
        )

    def async_load_b_to_lds(n_part, k_tile, stage):
        if const_expr(param.k_stagger > 0):
            shifted = k_tile + k_start
            k_tile = (shifted < k_tiles).select(shifted, shifted - k_tiles)
        async_load_to_lds(
            tile=AsyncLoadTile(
                lds_base=half_b_base(stage, n_part),
                src_base=fx.get_iter(b_buf),
                non_temporal=param.b_non_temporal,
                bpreshuffle=param.bpreshuffle,
                lds_layout=b_lds_layout,
                outer_tile_size=half_block_n,
                outer_bound=n,
                global_outer_offset=block_n_offset + n_part * half_block_n,
                leading_stride=b_leading_stride,
                k_tile=k_tile,
            ),
            context=ab_load_context,
            load_iters=half_ldg_b_iters,
            is_k_major=not param.b_is_transposed,
        )

    def make_gC(m_part, n_part):
        return fx.flat_divide(out_buf, (half_block_m, half_block_n))[
            None, None, bid_m * 2 + m_part, bid_n * 2 + n_part
        ]

    row_coords = fx.make_view(0, fx.make_layout((half_block_m, half_block_n), (1, 0)))
    col_coords = fx.make_view(0, fx.make_layout((half_block_m, half_block_n), (0, 1)))
    thr_mma_cRow = thr_mma.partition_C(row_coords)
    thr_mma_cCol = thr_mma.partition_C(col_coords)

    def make_c_fragment(m_part, n_part):
        gC = make_gC(m_part, n_part)
        return thr_mma.make_fragment_C(gC)

    def load_a_fragment(m_part, read_stage):
        sA = fx.make_view(half_a_base(read_stage, m_part), a_lds_layout)
        frag_A = thr_mma.make_fragment_A(sA)
        frag_A_retile = thr_copy_A.retile(frag_A)
        thr_sA_s2r = thr_copy_A.partition_S(sA)
        for block_k_iter in range_constexpr(block_k // param.mma_k):
            fx.copy(
                a_s2r_copy_atom,
                thr_sA_s2r[None, None, block_k_iter],
                frag_A_retile[None, None, block_k_iter],
            )
        return frag_A

    def load_b_fragment(n_part, read_stage):
        sB = fx.make_view(half_b_base(read_stage, n_part), b_lds_layout)
        frag_B = thr_mma.make_fragment_B(sB)
        frag_B_retile = thr_copy_B.retile(frag_B)
        thr_sB_s2r = thr_copy_B.partition_S(sB)
        for block_k_iter in range_constexpr(block_k // param.mma_k):
            fx.copy(
                b_s2r_copy_atom,
                thr_sB_s2r[None, None, block_k_iter],
                frag_B_retile[None, None, block_k_iter],
            )
        return frag_B

    def consume(frag_C, frag_A, frag_B, emit_sched_barrier):
        if const_expr(emit_sched_barrier):
            rocdl.sched_barrier(0)
        for block_k_iter in range_constexpr(block_k // param.mma_k):
            fx.gemm(
                tiled_mma,
                frag_C,
                frag_A[None, None, block_k_iter],
                frag_B[None, None, block_k_iter],
                frag_C,
                traversal_order=fx.GemmTraversalOrder.KNM,
            )
        if const_expr(emit_sched_barrier):
            rocdl.sched_barrier(0)

    def half_c_base(m_part, n_part):
        tile_idx = m_part * 2 + n_part
        return smem_c + tile_idx * half_block_m * half_block_n

    def store_half_tile_to_lds(m_part, n_part, frag_C):
        sC = fx.make_view(half_c_base(m_part, n_part), c_lds_layout)
        frag_C_out = fx.make_fragment_like(frag_C, global_output_dtype)
        frag_C_out.store(frag_C.load().to(global_output_dtype))

        for i in range_constexpr(fx.size(frag_C_out.shape).unpack()):
            row = fx.get_scalar(thr_mma_cRow[i])
            col = fx.get_scalar(thr_mma_cCol[i])
            sC[row, col] = frag_C_out[i]

    def store_half_tile_to_global(m_part, n_part):
        sC_base = half_c_base(m_part, n_part)
        cshuffle_r2g_x_threads = half_block_n // cshuffle_r2g_vec_size
        cshuffle_vectors = half_block_m * half_block_n // cshuffle_r2g_vec_size
        cshuffle_iters = (cshuffle_vectors + block_threads - 1) // block_threads
        for i in range_constexpr(cshuffle_iters):
            vector_idx = block_threads * i + tid
            if vector_idx < cshuffle_vectors:
                local_row = vector_idx // cshuffle_r2g_x_threads
                local_col = vector_idx % cshuffle_r2g_x_threads * cshuffle_r2g_vec_size
                global_row = block_m_offset + m_part * half_block_m + local_row
                global_col = block_n_offset + n_part * half_block_n + local_col
                if (global_row < m) and (global_col < n):
                    c_vec = fx.ptr_load(
                        sC_base + local_row * half_block_n + local_col,
                        result_type=fx.Vector.make_type(
                            cshuffle_r2g_vec_size, global_output_dtype
                        ),
                    )
                    global_offset = fx.Int64(global_row) * n + global_col
                    if const_expr(param.use_split_k_workspace):
                        partial_offset = fx.Int64(ks_idx) * m * n + global_offset
                        fx.ptr_store(
                            c_vec,
                            fx.get_iter(workspace_buf) + partial_offset,
                        )
                    else:
                        write_cshuffle_vec_to_global(
                            out,
                            out_buf,
                            global_offset,
                            c_vec,
                            is_split_k,
                            param.out_dtype_id == GEMM_A16W16_DTYPE_FP32,
                        )

    c00 = make_c_fragment(0, 0)
    c01 = make_c_fragment(0, 1)
    c10 = make_c_fragment(1, 0)
    c11 = make_c_fragment(1, 1)

    if const_expr(is_split_k):
        c00.fill(0.0)
        c01.fill(0.0)
        c10.fill(0.0)
        c11.fill(0.0)
    elif const_expr(param.has_bias):
        for i in range_constexpr(fx.size(c00.shape).unpack()):
            col_idx = fx.get_scalar(thr_mma_cCol[i])
            global_n0_idx = block_n_offset + col_idx
            global_n1_idx = global_n0_idx + half_block_n
            safe_global_n0_idx = (global_n0_idx < n).select(global_n0_idx, 0)
            safe_global_n1_idx = (global_n1_idx < n).select(global_n1_idx, 0)
            bias0 = bias_buf[safe_global_n0_idx].to(fx.Float32)
            bias1 = bias_buf[safe_global_n1_idx].to(fx.Float32)
            c00[i] = bias0
            c01[i] = bias1
            c10[i] = bias0
            c11[i] = bias1
    else:
        c00.fill(0.0)
        c01.fill(0.0)
        c10.fill(0.0)
        c11.fill(0.0)

    async_load_b_to_lds(0, 0, 0)
    async_load_a_to_lds(0, 0, 0)
    async_load_b_to_lds(1, 0, 0)
    async_load_a_to_lds(1, 0, 0)
    if const_expr(atomic_split_k):
        splitk_protocol.zero_c()
        expected_signal = splitk_protocol.take_ticket(split_k)
        splitk_protocol.publish(expected_signal)
    rocdl.sched_barrier(0)
    if wid // n_waves == 1:
        rocdl.s_barrier()
        # One barrier ahead, this group's next barrier releases the first group to
        # read stage 0: retire its copies.
        rocdl.s_waitcnt(vmcnt=0)
    rocdl.sched_barrier(0)
    rocdl.s_barrier()
    rocdl.sched_barrier(0)
    async_load_b_to_lds(0, 1, 1)
    async_load_a_to_lds(0, 1, 1)
    async_load_b_to_lds(1, 1, 1)
    rocdl.sched_barrier(0)
    wait_vmcnt_and_barrier(half_ldg_b_iters + half_ldg_a_iters)

    main_loop_end = k_tiles - 2
    for k_tile in range(0, main_loop_end, 2):
        next_k_tile = k_tile + 2
        # 0
        b0 = load_b_fragment(0, 0)
        a0 = load_a_fragment(0, 0)
        async_load_a_to_lds(1, k_tile + 1, 1)
        # The other wave group can refill B after this barrier.
        rocdl.s_waitcnt(lgkmcnt=0)
        rocdl.s_barrier()
        consume(c00, a0, b0, True)
        rocdl.s_barrier()
        b1 = load_b_fragment(1, 0)
        async_load_b_to_lds(0, next_k_tile, 0)
        rocdl.s_barrier()
        consume(c01, a0, b1, True)
        rocdl.s_barrier()
        a1 = load_a_fragment(1, 0)
        async_load_a_to_lds(0, next_k_tile, 0)
        rocdl.s_barrier()
        consume(c10, a1, b0, True)
        rocdl.s_barrier()
        b0 = load_b_fragment(0, 1)
        async_load_b_to_lds(1, next_k_tile, 0)
        wait_vmcnt_and_barrier(2 * half_ldg_b_iters + half_ldg_a_iters)
        consume(c11, a1, b1, True)
        rocdl.s_waitcnt(lgkmcnt=0)
        rocdl.s_barrier()
        # 1
        a0 = load_a_fragment(0, 1)
        async_load_a_to_lds(1, next_k_tile, 0)
        rocdl.s_barrier()
        consume(c00, a0, b0, True)
        rocdl.s_barrier()
        b1 = load_b_fragment(1, 1)
        async_load_b_to_lds(0, next_k_tile + 1, 1)
        rocdl.s_barrier()
        consume(c01, a0, b1, True)
        rocdl.s_barrier()
        a1 = load_a_fragment(1, 1)
        async_load_a_to_lds(0, next_k_tile + 1, 1)
        rocdl.s_barrier()
        consume(c10, a1, b0, True)
        rocdl.s_barrier()
        async_load_b_to_lds(1, next_k_tile + 1, 1)
        wait_vmcnt_and_barrier(half_ldg_b_iters + half_ldg_a_iters)
        consume(c11, a1, b1, True)
        rocdl.s_barrier()

    k_tile = main_loop_end
    # 0
    if const_expr(is_split_k):
        wait_vmcnt_and_barrier(0)
    b0 = load_b_fragment(0, 0)
    a0 = load_a_fragment(0, 0)
    async_load_a_to_lds(1, k_tile + 1, 1)
    rocdl.s_barrier()
    consume(c00, a0, b0, True)
    rocdl.s_barrier()
    b1 = load_b_fragment(1, 0)
    rocdl.s_barrier()
    consume(c01, a0, b1, True)
    rocdl.s_barrier()
    a1 = load_a_fragment(1, 0)
    rocdl.s_barrier()
    consume(c10, a1, b0, True)
    rocdl.s_barrier()
    b0 = load_b_fragment(0, 1)
    if wid // n_waves == 1:
        # As in the prologue: the next barrier releases the first group to read the
        # stage 1 A half 0. The newer B half 1 and A half 1 copies may stay in flight.
        rocdl.s_waitcnt(vmcnt=half_ldg_b_iters + half_ldg_a_iters)
    rocdl.s_barrier()
    consume(c11, a1, b1, True)
    wait_vmcnt_and_barrier(0)
    # 1
    a0 = load_a_fragment(0, 1)
    rocdl.s_barrier()
    consume(c00, a0, b0, True)
    rocdl.s_barrier()
    b1 = load_b_fragment(1, 1)
    rocdl.s_barrier()
    consume(c01, a0, b1, True)
    rocdl.s_barrier()
    a1 = load_a_fragment(1, 1)
    # Complete the A read before C reuses this LDS region.
    rocdl.s_waitcnt(lgkmcnt=0)
    rocdl.s_barrier()
    rocdl.sched_barrier(0)
    store_half_tile_to_lds(0, 0, c00)
    consume(c10, a1, b0, False)
    rocdl.sched_barrier(0)
    rocdl.s_barrier()
    rocdl.sched_barrier(0)
    store_half_tile_to_lds(0, 1, c01)
    consume(c11, a1, b1, False)
    rocdl.sched_barrier(0)
    if const_expr(is_split_k):
        if wid // n_waves == 0:
            rocdl.s_barrier()
        rocdl.s_barrier()
        store_half_tile_to_lds(1, 0, c10)
        store_half_tile_to_lds(1, 1, c11)
        if const_expr(atomic_split_k):
            splitk_protocol.wait_until_initialized(expected_signal)
        else:
            # The signal wait holds the barrier that orders these LDS reads.
            rocdl.sched_barrier(0)
            gpu.barrier()
        store_half_tile_to_global(0, 0)
        store_half_tile_to_global(0, 1)
        store_half_tile_to_global(1, 0)
        store_half_tile_to_global(1, 1)
    else:
        if const_expr(not c_store_is_group_local):  # noqa: SIM102
            # A group also stores C rows of the other group: align the two groups.
            if wid // n_waves == 0:
                rocdl.s_barrier()
        rocdl.s_waitcnt(lgkmcnt=0)
        wait_vmcnt_and_barrier(0)
        store_half_tile_to_global(0, 0)
        store_half_tile_to_global(0, 1)
        wait_vmcnt_and_barrier(0)
        store_half_tile_to_lds(1, 0, c10)
        store_half_tile_to_lds(1, 1, c11)
        rocdl.s_waitcnt(lgkmcnt=0)
        wait_vmcnt_and_barrier(0)
        store_half_tile_to_global(1, 0)
        store_half_tile_to_global(1, 1)


@flyc.jit
def gemm_a16w16_gfx950(
    out: fx.Tensor,
    a: fx.Tensor,
    b: fx.Tensor,
    bias: fx.Tensor,
    semaphore: fx.Tensor,
    signal: fx.Tensor,
    split_k: fx.Int32,
    param: GemmA16W16Gfx950Param,
    stream: fx.Stream = fx.Stream(None),  # noqa: B008
):
    m = fx.Int32(fx.get_scalar(a.shape[0]))
    n = fx.Int32(fx.get_scalar(b.shape[1]))
    k = fx.Int32(fx.get_scalar(a.shape[1]))
    a_leading_stride = fx.Int32(
        fx.get_scalar(a.stride[1] if const_expr(param.a_is_transposed) else a.stride[0])
    )
    b_leading_stride = fx.Int32(
        fx.get_scalar(b.stride[1] if const_expr(param.b_is_transposed) else b.stride[0])
    )
    elem_dtype = (
        fx.Float16
        if const_expr(param.in_dtype_id == GEMM_A16W16_DTYPE_FP16)
        else fx.BFloat16
    )
    mma_atom = fx.make_mma_atom(
        fx.rocdl.MFMA(param.mma_m, param.mma_n, param.mma_k, elem_dtype)
    )
    k_per_mfma_group = param.mma_k // 4
    tiled_mma = fx.make_tiled_mma(
        mma_atom,
        fx.make_layout(
            (param.m_waves, param.n_waves, 1),
            (param.n_waves, 1, 0),
        ),
        fx.make_tile(
            None,
            None,
            fx.make_layout(
                (k_per_mfma_group, 4),
                (1, k_per_mfma_group),
            ),
        ),
    )
    tail_n_waves = (
        param.n_waves * 2 if const_expr(param.residual_m_tile) else param.n_waves
    )
    tail_tiled_mma = fx.make_tiled_mma(
        mma_atom,
        fx.make_layout(
            (1, tail_n_waves, 1),
            (tail_n_waves, 1, 0),
        ),
        fx.make_tile(
            None,
            None,
            fx.make_layout(
                (k_per_mfma_group, 4),
                (1, k_per_mfma_group),
            ),
        ),
    )
    split_alignment = GFX950_DMA_BYTES // param.in_data_bytes
    working_k = (k + split_k - 1) // split_k
    working_k = (working_k + split_alignment - 1) // split_alignment * split_alignment
    num_pid_m = (m + param.block_m - 1) // param.block_m
    num_pid_n = (n + param.block_n - 1) // param.block_n
    gemm_a16w16_kernel_impl = (
        gemm_a16w16_hti_gfx950_kernel
        if param.use_half_tile_interleaved
        else gemm_a16w16_gfx950_kernel
    )
    gemm_a16w16_kernel_impl._known_block_size = [param.block_threads, 1, 1]
    gemm_a16w16_kernel_impl._func.__name__ = make_gemm_a16w16_gfx950_kernel_name(param)
    kernel_call = gemm_a16w16_kernel_impl(
        out,
        a,
        b,
        bias,
        semaphore,
        signal,
        m,
        n,
        k,
        split_k,
        working_k,
        a_leading_stride,
        b_leading_stride,
        tiled_mma,
        tail_tiled_mma,
        param,
    )
    if const_expr(param.block_n in (192, 224, 320) and not param.is_split_k):
        waves_per_eu = (
            1
            if const_expr(param.block_m >= 288)
            else (
                2
                if const_expr(param.block_n == 320)
                else (
                    4
                    if const_expr(
                        (param.block_m, param.block_n) in ((192, 192), (224, 192))
                    )
                    else 3
                )
            )
        )
        kernel_call.launch(
            grid=(num_pid_m * num_pid_n, split_k, 1),
            block=(param.block_threads, 1, 1),
            stream=stream,
            value_attrs={"rocdl.waves_per_eu": waves_per_eu},
        )
    else:
        kernel_call.launch(
            grid=(num_pid_m * num_pid_n, split_k, 1),
            block=(param.block_threads, 1, 1),
            stream=stream,
        )


gemm_a16w16_gfx950.compile_hints = {
    "llvm_options": {
        "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
        "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
    },
}
set_slp_vectorize_once_used(gemm_a16w16_gfx950, False)
# One launcher for every config: each launch passes its config, the sorted
# items its constexpr param is made from, and its device as the
# specialization key. The device keeps the JIT path's handles apart (a handle
# launches only on the device it was compiled on); entries on disk are shared.
bind_aot(
    gemm_a16w16_gfx950,
    FlyDSLAotCache("gemm_a16w16_gfx950"),
    (),
)
_PARAM_ITEMS = {}


@functools.cache
def _gemm_a16w16_gfx950_param_for(items):
    # Building the param struct coerces every field through FlyDSL's typing
    # layer, which costs more host time than the launch itself; it depends
    # only on the config, so one struct per config serves every M.
    param = make_gemm_a16w16_gfx950_param(**dict(items))
    # Kept alive by this cache, so its id stays its own.
    _PARAM_ITEMS[id(param)] = items
    return param


def make_gemm_a16w16_param_and_validate(m, n, k, kwargs):
    result = None
    try:
        result = _gemm_a16w16_gfx950_param_for(tuple(sorted(kwargs.items())))
    except Exception:  # noqa: BLE001 - invalid policies are filtered here
        return None
    split_k = kwargs.get("split_k", 1)
    if result.bpreshuffle and (n % 16 or k % 32):
        return None
    if kwargs.get("use_split_k_workspace") and not split_k_workspace_supported(
        m, n, split_k, kwargs.get("out_dtype_id"), kwargs.get("has_bias", False)
    ):
        return None
    try:
        assert_no_k_tail(k, kwargs)
    except AssertionError:
        return None
    working_k = (k + split_k - 1) // split_k
    last_working_k = k - (split_k - 1) * working_k
    if (
        result.b_stages > result.stages
        and min(
            working_k // result.block_k,
            last_working_k // result.block_k,
        )
        < result.b_stages - 1
    ):
        return None
    cshuffle_r2g_vec_size = result.cshuffle_r2g_vec_size
    if n % cshuffle_r2g_vec_size != 0:
        return None
    async_load_vec_size = GFX950_DMA_BYTES // result.in_data_bytes
    if result.a_is_transposed and m % async_load_vec_size != 0:
        return None
    if not result.b_is_transposed and n % async_load_vec_size != 0:
        return None
    if result.b_is_transposed and k % async_load_vec_size != 0:
        return None
    num_pid_m = (m + result.block_m - 1) // result.block_m
    num_pid_n = (n + result.block_n - 1) // result.block_n
    if split_k > 1:
        c_elements_per_iteration = result.block_threads * cshuffle_r2g_vec_size
        if (
            num_pid_m * num_pid_n > SPLIT_K_SEMAPHORE_MAX_LEN
            or result.block_m * result.block_n % c_elements_per_iteration != 0
        ):
            return None
    return result


def validate_gemm_a16w16_candidate(m, n, k, kwargs):
    """Return a launchable and catalog-safe gfx950 A16W16 configuration."""
    result = make_gemm_a16w16_param_and_validate(m, n, k, kwargs)
    if result is None:
        return None

    # HTI packed atomics lose partial updates on large grids. Workspace
    # reduction uses a separate FP32 path and remains safe.
    if (
        result.use_half_tile_interleaved
        and result.is_split_k
        and not result.use_split_k_workspace
    ):
        return None

    # The small-M HTI load layout does not mask a ragged second N half.
    if result.use_half_tile_interleaved and result.block_m < 128 and n % result.block_n:
        return None

    # HTI BN256 needs four N waves to cover both halves safely.
    if (
        result.use_half_tile_interleaved
        and result.block_n == 256
        and result.n_waves < 4
    ):
        return None

    # Larger per-wave accumulator grids spill heavily and include configurations
    # that fail LLVM machine verification before launch.
    mma_m_steps = result.block_m // (result.m_waves * result.mma_m)
    mma_n_steps = result.block_n // (result.n_waves * result.mma_n)
    if mma_m_steps * mma_n_steps > 64:
        return None
    return result


def assert_no_k_tail(k: int, kwargs: dict):
    split_k = kwargs["split_k"]
    block_k = kwargs["block_k"]
    stages = kwargs["stages"]
    use_half_tile_interleaved = kwargs["use_half_tile_interleaved"]
    async_load_vec_size = GFX950_DMA_BYTES // 2
    working_k = (k + split_k - 1) // split_k
    working_k = (
        (working_k + async_load_vec_size - 1)
        // async_load_vec_size
        * async_load_vec_size
    )
    if not use_half_tile_interleaved and working_k % block_k != 0:
        assert k % block_k == 0, "FT balanced splits require complete K tiles"
        assert (
            k // block_k // split_k >= stages - 1
        ), "FT balanced splits need at least stages-1 tiles per partition"
        return
    last_working_k = k - (split_k - 1) * working_k
    assert working_k % block_k == 0, (
        "K-tail is unsupported: aligned split-K partition size "
        f"{working_k} is not divisible by block_k={block_k}"
    )
    assert last_working_k > 0 and last_working_k % block_k == 0, (
        "K-tail is unsupported: final split-K partition size "
        f"{last_working_k} must be positive and divisible by block_k={block_k}"
    )
    working_k_tiles = working_k // block_k
    last_working_k_tiles = last_working_k // block_k
    min_k_tiles = stages - 1
    assert working_k_tiles >= min_k_tiles, (
        f"split-K partitions require at least {min_k_tiles} K tiles, "
        f"got {working_k_tiles}"
    )
    assert last_working_k_tiles >= min_k_tiles, (
        f"the final split-K partition requires at least {min_k_tiles} K tiles, "
        f"got {last_working_k_tiles}"
    )
    if use_half_tile_interleaved:
        assert working_k_tiles >= 2 and working_k_tiles % 2 == 0, (
            "HTI requires at least two and an even number of K tiles "
            "per split-K partition, "
            f"got {working_k_tiles}"
        )
        assert last_working_k_tiles >= 2 and last_working_k_tiles % 2 == 0, (
            "HTI requires at least two and an even number of K tiles "
            "in the final split-K partition, "
            f"got {last_working_k_tiles}"
        )


@capture_scoped_cache
def get_split_k_buffers(stream, device, split_k):
    # Keyed by split_k: a semaphore word only ever advances by split_k per launch,
    # which is what lets the kernel derive the launch index from its ticket.
    with persistent_alloc(torch.device(device)):
        semaphore = torch.zeros(
            (SPLIT_K_SEMAPHORE_MAX_LEN,), dtype=torch.int64, device=device
        )
        signal = torch.zeros(
            (SPLIT_K_SEMAPHORE_MAX_LEN,), dtype=torch.int32, device=device
        )
    return semaphore, signal


@functools.cache
def get_split_k_workspace(stream, device):
    with persistent_alloc(torch.device(device)):
        return torch.empty(
            SPLIT_K_WORKSPACE_MAX_ELEMS,
            dtype=torch.bfloat16,
            device=device,
        )


def _dynamic_tensor_arg(tensor, leading_dim):
    tensor = tensor.detach()
    arg = flyc.from_dlpack(tensor).mark_layout_dynamic(leading_dim=leading_dim)
    # The launch-argument fills of an object loaded by flyc.load_module read
    # the address, shape and strides from this attribute when it is there, as
    # for FlyDSL's TorchTensorJitArg. Without it each fill makes a DLPack view
    # of the tensor again, about 6 us per tensor (MI308X, FlyDSL 0.5.3).
    arg.torch_tensor = tensor
    return arg


def gemm_a16w16(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    user_kwargs: dict | None = None,
    stream: torch.cuda.Stream | None = None,
    layout: str = "nt",
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compute C[M, N] = A[M, K] @ B[K, N].

    Each layout character controls only the corresponding tensor stride:
    N is row-major and T is column-major. Logical tensor shapes never change.
    Inputs that violate the selected layout or DMA alignment are rejected.
    Set ``user_kwargs["split_k"]`` above 1 to atomically reduce K partitions.
    Set ``user_kwargs["k_waves"]`` above 1 for full-tile workgroup-local slice-K.
    ``out_dtype`` may be the input dtype or ``torch.float32``.
    """
    if stream is None:
        stream = torch.cuda.current_stream()
    layout = layout.lower()
    if layout not in ("nn", "nt", "tn", "tt"):
        raise ValueError(
            f"unsupported GEMM layout: {layout!r}; expected 'nn', 'nt', 'tn', or 'tt'"
        )
    a_is_transposed = layout[0] == "t"
    b_is_transposed = layout[1] == "t"
    device = a.device
    assert a.device == b.device
    assert a.ndim == 2 and b.ndim == 2
    m, k = a.shape
    assert b.shape[0] == k
    n = b.shape[1]
    assert a.dtype == b.dtype
    assert a.dtype in (torch.float16, torch.bfloat16)
    if a_is_transposed:
        a_vec_size = GFX950_DMA_BYTES // a.element_size()
        if (
            a.stride(0) != 1
            or a.data_ptr() % GFX950_DMA_BYTES != 0
            or a.stride(1) * a.element_size() % GFX950_DMA_BYTES != 0
            or m % a_vec_size != 0
        ):
            raise ValueError(
                "A does not satisfy the GFX950 DMA requirements for a "
                "column-major input: expected stride(0) == 1, a "
                f"{GFX950_DMA_BYTES}-byte-aligned data pointer and leading "
                f"stride, and M divisible by {a_vec_size}; got "
                f"shape={tuple(a.shape)} and stride={a.stride()}"
            )
    else:
        if (
            a.stride(1) != 1
            or a.data_ptr() % GFX950_DMA_BYTES != 0
            or a.stride(0) * a.element_size() % GFX950_DMA_BYTES != 0
        ):
            raise ValueError(
                "A does not satisfy the GFX950 DMA requirements for a "
                "row-major input: expected stride(1) == 1 and a "
                f"{GFX950_DMA_BYTES}-byte-aligned data pointer and leading "
                f"stride; got shape={tuple(a.shape)} and stride={a.stride()}"
            )
    if b_is_transposed:
        if (
            b.stride(0) != 1
            or b.data_ptr() % GFX950_DMA_BYTES != 0
            or b.stride(1) * b.element_size() % GFX950_DMA_BYTES != 0
        ):
            raise ValueError(
                "B does not satisfy the GFX950 DMA requirements for a "
                "column-major input: expected stride(0) == 1 and a "
                f"{GFX950_DMA_BYTES}-byte-aligned data pointer and leading "
                f"stride; got shape={tuple(b.shape)} and stride={b.stride()}"
            )
    else:
        if (
            b.stride(1) != 1
            or b.data_ptr() % GFX950_DMA_BYTES != 0
            or b.stride(0) * b.element_size() % GFX950_DMA_BYTES != 0
        ):
            raise ValueError(
                "B does not satisfy the GFX950 DMA requirements for a "
                "row-major input: expected stride(1) == 1 and a "
                f"{GFX950_DMA_BYTES}-byte-aligned data pointer and leading "
                f"stride; got shape={tuple(b.shape)} and stride={b.stride()}"
            )
    if out_dtype is None:
        out_dtype = a.dtype if out is None else out.dtype
    if out_dtype not in (a.dtype, torch.float32):
        raise ValueError(
            f"unsupported output dtype {out_dtype}; expected {a.dtype} or torch.float32"
        )
    if out is None:
        out = torch.empty((m, n), dtype=out_dtype, device=a.device)
    else:
        assert out.dtype == out_dtype
        assert out.device == device
        assert out.is_contiguous()
    out = out.view(-1, n)
    assert out.shape[0] == m
    assert out.dtype == out_dtype

    if bias is not None and not bias.is_contiguous():
        bias = bias.contiguous()

    kwargs = {
        "block_m": 256,
        "block_n": 256,
        "block_k": 64,
        "stages": 2,
        "split_k": 1,
        "m_waves": 2,
        "n_waves": 4,
        "k_waves": 1,
        "group_m": 0,
        "use_half_tile_interleaved": True,
    }

    kwargs.update(user_kwargs or {})
    kwargs["a_is_transposed"] = a_is_transposed
    kwargs["b_is_transposed"] = b_is_transposed
    kwargs["in_dtype_id"] = (
        GEMM_A16W16_DTYPE_FP16 if a.dtype is torch.float16 else GEMM_A16W16_DTYPE_BF16
    )
    kwargs["out_dtype_id"] = (
        GEMM_A16W16_DTYPE_FP32 if out.dtype is torch.float32 else kwargs["in_dtype_id"]
    )
    kwargs["has_bias"] = bias is not None
    split_k = kwargs["split_k"]
    use_split_k_workspace = bool(kwargs.get("use_split_k_workspace", False))
    if use_split_k_workspace and not split_k_workspace_supported(
        m, n, split_k, kwargs["out_dtype_id"], bias is not None
    ):
        raise ValueError(
            "split-K workspace needs BF16 output, no bias, split_k > 1 and "
            f"split_k * M * N <= {SPLIT_K_WORKSPACE_MAX_ELEMS}"
        )
    kwargs["use_split_k_workspace"] = use_split_k_workspace
    assert_no_k_tail(k, kwargs)

    if bias is not None:
        assert bias.shape[0] == n
        assert bias.dtype == a.dtype

    param = make_gemm_a16w16_param_and_validate(m, n, k, kwargs)
    assert param is not None, "unsupported gemm_a16w16_gfx950 shape/config"
    semaphore, signal = get_split_k_buffers(stream, device, split_k)
    workspace = get_split_k_workspace(stream, device) if use_split_k_workspace else out
    a_arg = _dynamic_tensor_arg(a, 0 if a_is_transposed else 1)
    b_arg = _dynamic_tensor_arg(b, 0 if b_is_transposed else 1)
    out_arg = _dynamic_tensor_arg(out, 1)
    if use_split_k_workspace:
        # No bias with a workspace: the bias slot passes the workspace.
        bias_arg = _dynamic_tensor_arg(workspace, 0)
    else:
        bias_arg = a_arg if bias is None else _dynamic_tensor_arg(bias, 0)
    _run_compiled(
        gemm_a16w16_gfx950,
        out_arg,
        a_arg,
        b_arg,
        bias_arg,
        semaphore,
        signal,
        split_k,
        param,
        stream,
        specialization_key=(_PARAM_ITEMS[id(param)], device),
    )
    if use_split_k_workspace:
        from .gemm_a8w8_splitk_reduce_gfx1250 import (
            compile_gemm_a8w8_splitk_reduce,
        )
        from .tensor_shim import ptr_arg

        _run_compiled(
            compile_gemm_a8w8_splitk_reduce(
                split_k=split_k,
                out_dtype_str="bf16",
                partial_dtype_str="bf16",
                unroll=1,
            ),
            ptr_arg(workspace),
            ptr_arg(out),
            m * n,
            1,
            n,
            m * n * 2,
            fx.Stream(stream),
        )
    return out
