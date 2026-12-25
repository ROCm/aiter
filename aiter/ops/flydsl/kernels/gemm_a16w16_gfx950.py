# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from dataclasses import dataclass
from typing import Any

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.runtime.device import get_rocm_arch

from aiter.aot.flydsl.aot_cache import FlyDSLAotCache
from aiter.aot.flydsl.aot_launch import aot_factory, bind_aot
from aiter.jit.utils.chip_info import get_cu_num, get_num_xcds
from aiter.utility.graph_alloc import (
    capture_scoped_cache,
    is_capturing,
    persistent_alloc,
)

from .gemm_a16w16_gfx950_utils import (
    GFX950_DMA_BYTES,
    GFX950_WAVE_SIZE,
    SPLIT_K_COUNTER_STRIDE,
    SPLIT_K_SEMAPHORE_MAX_LEN,
    BlockSwizzle,
    SplitKReduction,
    get_wave_lds_offset,
    make_lds_layout,
    make_transposed_lds_layout,
    swizzled_col_idx,
    transposed_contiguous_idx,
    wait_lds_and_barrier,
    wait_vmcnt_and_barrier,
)
from .kernels_common import set_slp_vectorize_once_used
from .tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
    _run_compiled,
    buf_base_i64,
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


# Split-K tiles with fragment partials at least this large keep their own partial
# in registers and skip rows past M in the partial traffic; smaller ones gain
# nothing from it.
SPLIT_K_TRIM_MIN_TILE_ELEMS = 1024


def load_kernargs_up_front(tensors, scalars):
    """Load the tensors' base addresses and the Int32 scalar arguments together.

    The scalars pass through an empty asm that also uses the base addresses, so
    every later use of them waits for all of these kernarg loads at once: one
    scalar round trip before the first global load instead of two. Returns the
    scalars.
    """
    n = len(scalars)
    ptrs = [fx.as_ir_value(buf_base_i64(t)) for t in tensors]
    struct = ir.Type.parse("!llvm.struct<(" + ", ".join(["i32"] * n) + ")>")
    op = llvm.InlineAsmOp(
        struct,
        [fx.as_ir_value(v) for v in scalars] + ptrs,
        "",
        ",".join(["=s"] * n + [str(i) for i in range(n)] + ["s"] * len(ptrs)),
        has_side_effects=True,
    )
    i32 = ir.IntegerType.get_signless(32)
    return tuple(fx.Int32(llvm.extractvalue(i32, op.res, [i])) for i in range(n))


# fp32 elements of padding per row of an LDS slice-K tile: the 16-row groups of an
# MFMA accumulator then write to distinct banks.
SLICE_K_ROW_PAD = 4
GFX950_LDS_BYTES = 163840


def device_cu_num():
    """CUs of the device (what the tuned tables are keyed on); 256 without one."""
    try:
        return get_cu_num()
    except Exception:  # noqa: BLE001 - compile-only hosts have no GPU to query
        return 256


def slice_k_tile_elems(block_m, block_n):
    return block_m * (block_n + SLICE_K_ROW_PAD)


# Split-K tiles of at least this many elements are reduced by all of their
# splits, a share each; smaller tiles by the last split to arrive, whose single
# reducer is cheaper than waiting for every split.
SPLIT_K_SHARED_MIN_TILE = 4096
# Without slice-K, sharing costs a round trip of the fp32 tile through LDS that
# partials stored straight from the MMA fragments do not: it pays off only once
# the last split would read at least this many partial elements of a tile.
SPLIT_K_SHARED_MIN_PARTIALS = 16384


def split_k_shared(block_m, block_n, k_waves, split_k, hti=False):
    """Whether every split of a tile reduces a share of it (the shared
    reduction of SplitKReduction) rather than the last arrival all of it."""
    return (
        not hti
        # one promise bit per split
        and 1 < split_k <= 16
        and block_m * block_n >= SPLIT_K_SHARED_MIN_TILE
        and (k_waves > 1 or split_k * block_m * block_n >= SPLIT_K_SHARED_MIN_PARTIALS)
        and k_waves * slice_k_tile_elems(block_m, block_n) * 4 + 16 <= GFX950_LDS_BYTES
    )


def slice_k_lds_combine(block_m, block_n, k_waves, split_k, hti, shared):
    """Whether the tile goes through LDS as fp32, row-major, once per k-wave, so
    the whole workgroup adds the k-waves in one pass and stores C or row-major
    split-K partials (else k-waves 1.. add into k-wave 0 one at a time and
    split-K partials are stored straight from the MMA fragments)."""
    return (
        not hti
        and (k_waves > 1 or shared)
        and k_waves * slice_k_tile_elems(block_m, block_n) * 4
        + (16 if split_k > 1 else 0)
        <= GFX950_LDS_BYTES
    )


def c_lds_elems(block_m, block_n, k_waves, out_data_bytes, split_k, lds_combine):
    """Shared C elements (output dtype): the C tile, the fp32 slice-K exchange
    tile or every k-wave's fp32 tile, plus 16 bytes for the split-K arrival flag."""
    if lds_combine:
        tile_bytes = k_waves * slice_k_tile_elems(block_m, block_n) * 4
    else:
        tile_bytes = block_m * block_n * (4 if k_waves > 1 else out_data_bytes)
    return (tile_bytes + (16 if split_k > 1 else 0)) // out_data_bytes


@fx.struct
class GemmA16W16Gfx950Param:
    in_dtype_id: fx.Constexpr[int]
    out_dtype_id: fx.Constexpr[int]
    block_m: fx.Constexpr[int]
    block_n: fx.Constexpr[int]
    block_k: fx.Constexpr[int]
    stages: fx.Constexpr[int]
    split_k: fx.Constexpr[int]
    m_waves: fx.Constexpr[int]
    n_waves: fx.Constexpr[int]
    k_waves: fx.Constexpr[int]
    group_m: fx.Constexpr[int]
    num_xcds: fx.Constexpr[int]
    k_stagger: fx.Constexpr[int]
    b_non_temporal: fx.Constexpr[bool]
    bpreshuffle: fx.Constexpr[bool]
    use_half_tile_interleaved: fx.Constexpr[bool]
    use_split_k_workspace: fx.Constexpr[bool]
    a_is_transposed: fx.Constexpr[bool]
    b_is_transposed: fx.Constexpr[bool]
    has_bias: fx.Constexpr[bool]
    lds_combine: fx.Constexpr[bool]
    split_k_shared: fx.Constexpr[bool]
    split_k_row_mask: fx.Constexpr[bool]
    split_k_help_polls: fx.Constexpr[int]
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
    num_xcds: int = 8,
    use_half_tile_interleaved: bool = False,
    use_split_k_workspace: bool = False,
    a_is_transposed: bool = False,
    b_is_transposed: bool = True,
    has_bias: bool = False,
    split_k_resident: bool = True,
    m_tail: bool = True,
    split_k_help_polls: int = SplitKReduction.HELP_POLLS,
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
    # The shared reduction waits for the other splits of a tile, so it needs
    # them all resident; otherwise partials go straight from the MMA fragments.
    shared = (
        split_k_resident
        and not use_split_k_workspace
        and split_k_shared(
            block_m, block_n, k_waves, split_k, use_half_tile_interleaved
        )
    )
    lds_combine = slice_k_lds_combine(
        block_m, block_n, k_waves, split_k, use_half_tile_interleaved, shared
    )
    smem_bytes = stages * (block_m + block_n) * block_k * in_dbytes
    smem_bytes = max(
        smem_bytes,
        c_lds_elems(block_m, block_n, k_waves, out_dbytes, split_k, lds_combine)
        * out_dbytes,
    )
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
    if mma_m_repeat * m_waves * mma_m != block_m:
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
        split_k=split_k,
        m_waves=m_waves,
        n_waves=n_waves,
        k_waves=k_waves,
        group_m=group_m,
        num_xcds=num_xcds,
        k_stagger=k_stagger,
        b_non_temporal=b_non_temporal,
        bpreshuffle=bpreshuffle,
        use_half_tile_interleaved=use_half_tile_interleaved,
        use_split_k_workspace=use_split_k_workspace,
        a_is_transposed=a_is_transposed,
        b_is_transposed=b_is_transposed,
        has_bias=has_bias,
        lds_combine=lds_combine,
        split_k_shared=shared,
        # Fragment partials of the rows below M only, when the tiles cross M.
        split_k_row_mask=(
            m_tail
            and split_k > 1
            and not use_split_k_workspace
            and not lds_combine
            and not use_half_tile_interleaved
            and block_m * block_n >= SPLIT_K_TRIM_MIN_TILE_ELEMS
        ),
        split_k_help_polls=split_k_help_polls,
        async_load_bytes=GFX950_DMA_BYTES,
        in_data_bytes=in_dbytes,
        out_data_bytes=out_dbytes,
        cshuffle_r2g_vec_size=cshuffle_r2g_vec_size,
        ldg_x_threads=ldg_x_threads,
        block_threads=block_threads,
        ldg_a_iters=ldg_a_iters,
        ldg_b_iters=ldg_b_iters,
        mma_m=mma_m,
        mma_n=mma_n,
        mma_k=mma_k,
    )


def tile_grid(param: GemmA16W16Gfx950Param):
    """Whether the grid is (n tiles, m tiles, splits) instead of (tiles, splits):
    split-K and slice-K kernels without group_m."""
    return param.group_m <= 0 and (param.split_k > 1 or param.k_waves > 1)


def make_gemm_a16w16_gfx950_kernel_name(param: GemmA16W16Gfx950Param):
    dtype_str = "fp16" if param.in_dtype_id == GEMM_A16W16_DTYPE_FP16 else "bf16"
    # "_fp32c" (fp32 C shuffle) changes FlyDSL's disk-cache key, which ignores
    # @flyc.kernel bodies, so old bf16-rounding fp32 binaries are never reused.
    out_suffix = "_fp32c" if param.out_dtype_id == GEMM_A16W16_DTYPE_FP32 else ""
    name = f"hgemm_{dtype_str}{out_suffix}_t{param.block_m}x{param.block_n}x{param.block_k}x{param.stages}"
    # "fp32" and "f32" mark the fp32 split-K and slice-K reductions (cache key).
    name += f"_ks{param.split_k}"
    if param.split_k > 1:
        name += "_skws" if param.use_split_k_workspace else "fp32"
    name += f"_w{param.m_waves}x{param.n_waves}x{param.k_waves}"
    name += "f32" if param.k_waves > 1 else ""
    combine = param.lds_combine
    name += "c" if combine else ""
    name += "s" if param.split_k_shared else ""
    # "m": split-K partials of the rows below M only
    name += "m" if param.split_k_row_mask else ""
    if param.split_k_help_polls != SplitKReduction.HELP_POLLS:
        name += f"_polls{param.split_k_help_polls}"
    name += f"_gm{param.group_m}"
    if param.num_xcds != 8:
        name += f"_nxcd{param.num_xcds}"
    name += f"_stg{param.k_stagger}" if param.k_stagger else ""
    name += "_bnt" if param.b_non_temporal else ""
    name += "_bshuffle" if param.bpreshuffle else ""
    name += f"_bias{int(param.has_bias)}"
    a_layout = "t" if param.a_is_transposed else "n"
    b_layout = "t" if param.b_is_transposed else "n"
    name += f"_l{a_layout}{b_layout}"
    name += "_phti" if param.use_half_tile_interleaved else "_pft"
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
def write_cshuffle_vec_to_global(out, global_offset, c_vec, is_fp32_output):
    if const_expr(is_fp32_output):
        c_vec = c_vec.to(fx.Float32)
    fx.ptr_store(c_vec, fx.get_iter(out) + global_offset)


@flyc.kernel
def gemm_a16w16_gfx950_kernel(
    out: fx.Tensor,
    a: fx.Tensor,
    b: fx.Tensor,
    bias: fx.Tensor,
    semaphore: fx.Tensor,
    workspace: fx.Tensor,
    m: fx.Int32,
    n: fx.Int32,
    k: fx.Int32,
    split_k: fx.Int32,
    working_k: fx.Int32,
    a_leading_stride: fx.Int32,
    b_leading_stride: fx.Int32,
    tiled_mma: fx.TiledMma,
    param: GemmA16W16Gfx950Param,
):
    is_split_k = param.split_k > 1
    fp32_split_k = is_split_k and not param.use_split_k_workspace
    is_slice_k = param.k_waves > 1
    block_m = param.block_m
    block_n = param.block_n
    block_k = param.block_k
    k_waves = param.k_waves
    k_mma_iters_per_wave = block_k // (k_waves * param.mma_k)
    stages = param.stages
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
    if const_expr(is_split_k or is_slice_k):
        m, n, k, working_k = load_kernargs_up_front(
            (a, b, out)
            + ((semaphore, workspace) if const_expr(is_split_k) else ())
            + ((bias,) if const_expr(param.has_bias) else ()),
            (m, n, k, working_k),
        )
    tid = fx.thread_idx.x
    threads_per_k_slice = param.m_waves * param.n_waves * GFX950_WAVE_SIZE
    tid_in_k_slice = tid % threads_per_k_slice
    k_wave_idx = tid // threads_per_k_slice
    num_pid_m = (m + block_m - 1) // block_m
    num_pid_n = (n + block_n - 1) // block_n
    block_swizzle = BlockSwizzle(
        NUM_XCDS=param.num_xcds,
        NUM_PIDS_THRESHOLD=256,
        GROUP_M=param.group_m,
        GROUP_M_ON_ALL_GRIDS=True,
    )
    if const_expr(tile_grid(param)):
        # Grid (n tiles, m tiles, splits): the same dispatch order as the linear
        # tile id, without dividing it by num_pid_n.
        bid_n = fx.block_idx.x
        bid_m = fx.block_idx.y
        ks_idx = fx.block_idx.z
        tile_idx = bid_m * num_pid_n + bid_n
    else:
        bid_m, bid_n = block_swizzle.swizzle(num_pid_m, num_pid_n, fx.block_idx.x)
        ks_idx = fx.block_idx.y
        tile_idx = fx.block_idx.x
    ks_begin = ks_idx * working_k
    ks_end = ks_begin + working_k
    ks_end = (ks_end < k).select(ks_end, k)
    k_tiles = (ks_end - ks_begin) // block_k
    if const_expr(not (is_split_k or is_slice_k)):  # noqa: SIM102
        # Never taken (working_k is whole K tiles). It stays so that kernels
        # without split-K and slice-K keep the code their tuned rows were timed with.
        if working_k % block_k != 0:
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
        b: fx.Array[elem_dtype, stages * block_n * block_k, 16]

    @fx.union
    class SharedStorage:
        ab: SharedABStorage
        c: fx.Array[
            global_output_dtype,
            c_lds_elems(
                block_m,
                block_n,
                k_waves,
                param.out_data_bytes,
                param.split_k,
                param.lds_combine,
            ),
            16,
        ]

    storage = fx.SharedAllocator().allocate(SharedStorage)
    smem_a = storage.ab.a.peek().ptr
    smem_b = storage.ab.b.peek().ptr
    smem_c = storage.c.peek().ptr

    a_buf = fx.rocdl.make_buffer_tensor(a, max_size=True)
    b_buf = fx.rocdl.make_buffer_tensor(b, max_size=True)
    out_buf = fx.rocdl.make_buffer_tensor(out, max_size=True)
    if const_expr(param.has_bias):
        bias_buf = fx.rocdl.make_buffer_tensor(bias, max_size=True)
    else:
        bias_buf = None

    lds_combine = param.lds_combine
    smem_x = fx.recast_iter(fx.Float32, smem_c)
    x_ld = block_n + SLICE_K_ROW_PAD
    x_tile = slice_k_tile_elems(block_m, block_n)
    if const_expr(lds_combine):
        smem_k_tiles = smem_x + k_wave_idx * x_tile
        flag_ptr = fx.recast_iter(fx.Int32, smem_x + k_waves * x_tile)
    else:
        flag_ptr = fx.recast_iter(fx.Int32, smem_c + block_m * block_n)

    if const_expr(fp32_split_k):
        splitk_reduction = SplitKReduction(
            param.split_k,
            block_m * block_n,
            block_threads if const_expr(lds_combine) else threads_per_k_slice,
            param.split_k_help_polls,
        )
        splitk_reduction.init(
            semaphore,
            workspace,
            flag_ptr,
            tid if const_expr(lds_combine) else tid_in_k_slice,
            tile_idx,
            ks_idx,
        )
        shared_reduce = param.split_k_shared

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

    gC = fx.flat_divide(out_buf, (block_m, block_n))[None, None, bid_m, bid_n]

    thr_mma = tiled_mma.thr_slice(tid_in_k_slice)
    thr_copy_A = fx.make_tiled_copy_A(a_tiled_copy_atom, tiled_mma).get_slice(
        tid_in_k_slice
    )
    thr_copy_B = fx.make_tiled_copy_B(b_tiled_copy_atom, tiled_mma).get_slice(
        tid_in_k_slice
    )

    a_lds_layout, b_lds_layout = make_gemm_ab_lds_layouts(
        block_m,
        block_n,
        block_k,
        param.a_is_transposed,
        param.b_is_transposed,
        param.bpreshuffle,
    )
    c_lds_layout = fx.make_layout((block_m, block_n), (block_n, 1))

    sA = fx.make_view(smem_a, a_lds_layout)
    sB = fx.make_view(smem_b, b_lds_layout)
    sC_write = fx.make_view(smem_c, c_lds_layout)

    frag_A = thr_mma.make_fragment_A(sA)
    frag_B = thr_mma.make_fragment_B(sB)
    frag_C = thr_mma.make_fragment_C(gC)

    # `retile` does not allocate new data; it reinterprets the MMA register
    # fragments with the tiled-copy layout so LDS-to-register `fx.copy` can fill them.
    frag_A_retile = thr_copy_A.retile(frag_A)
    frag_B_retile = thr_copy_B.retile(frag_B)

    row_coords = fx.make_view(0, fx.make_layout((block_m, block_n), (1, 0)))
    col_coords = fx.make_view(0, fx.make_layout((block_m, block_n), (0, 1)))
    thr_mma_cRow = thr_mma.partition_C(row_coords)
    thr_mma_cCol = thr_mma.partition_C(col_coords)

    def init_frag_C():
        if const_expr(param.has_bias):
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

    if const_expr(is_split_k):
        frag_C.fill(0.0)
    else:
        init_frag_C()

    def async_load_a_to_lds(k_tile, stage):
        if const_expr(param.k_stagger > 0):
            shifted = k_tile + k_start
            k_tile = (shifted < k_tiles).select(shifted, shifted - k_tiles)
        async_load_to_lds(
            tile=AsyncLoadTile(
                lds_base=smem_a + stage * block_m * block_k,
                src_base=fx.get_iter(a_buf),
                lds_layout=a_lds_layout,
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

    def compute_stage(read_stage, k_tile):
        thr_sA_s2r = thr_copy_A.partition_S(
            fx.make_view(smem_a + read_stage * block_m * block_k, a_lds_layout)
        )
        thr_sB_s2r = thr_copy_B.partition_S(
            fx.make_view(smem_b + read_stage * block_n * block_k, b_lds_layout)
        )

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
            # Each call selects one K chunk. KNM is N-fast for these fragments.
            m_fast = (
                block_n in (192, 224)
                and (block_m, block_n)
                not in ((160, 192), (192, 192), (192, 224), (224, 192))
                and not is_split_k
            )
            fx.gemm(
                tiled_mma,
                frag_C,
                frag_A_chunk,
                frag_B[None, None, block_k_iter],
                frag_C,
                traversal_order=(
                    fx.GemmTraversalOrder.MKN if m_fast else fx.GemmTraversalOrder.KNM
                ),
            )

        for k_slice in range_constexpr(k_waves):
            if k_wave_idx == k_slice:
                for block_k_iter in range_constexpr(k_mma_iters_per_wave):
                    k_iter = k_slice * k_mma_iters_per_wave + block_k_iter
                    compute_k_chunk(k_iter)
        # Keep the default schedule for existing 256-wide kernels.
        if const_expr(
            block_n in (192, 224, 320)
            and block_k == 64
            and k_waves == 1
            and not is_split_k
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

    # Prime the staged LDS pipeline: preload the first `stages - 1` K tiles
    # before entering the main loop that overlaps async loads with compute.
    for stage in range_constexpr(stages - 1):
        async_load_b_to_lds(stage, stage)
        async_load_a_to_lds(stage, stage)
        rocdl.asyncmark()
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
        compute_stage(current_stage, k_tile)
        rocdl.sched_barrier(0)

    current_stage = main_loop_end % stages
    for s in range_constexpr(0, stages - 1):
        rocdl.wait_asyncmark(stages - 2 - s)
        rocdl.s_barrier()
        compute_stage(current_stage, main_loop_end + s)
        current_stage = (current_stage + 1) % stages

    if const_expr(lds_combine):
        gpu.barrier()
        # Every k-wave stores its fp32 tile row-major; the whole workgroup then
        # adds the k-waves in order and writes C (or the split's partial).
        for i in range_constexpr(fx.size(frag_C.shape).unpack()):
            row = fx.get_scalar(thr_mma_cRow[i])
            col = fx.get_scalar(thr_mma_cCol[i])
            fx.ptr_store(frag_C[i], smem_k_tiles + row * x_ld + col)
        gpu.barrier()
    elif const_expr(is_slice_k):
        gpu.barrier()
        # Add the k-wave partials into k-wave 0 in fp32 and in k-wave order, one
        # k-wave at a time through LDS, so C is rounded to the output dtype once.
        smem_x = fx.recast_iter(fx.Float32, smem_c)
        frag_C_groups = fx.size(frag_C.shape).unpack() // 4

        def store_k_slice_partial():
            for g in range_constexpr(frag_C_groups):
                x_vec = fx.Vector.from_elements(
                    [frag_C[g * 4 + e] for e in range_constexpr(4)], fx.Float32
                )
                fx.ptr_store(
                    x_vec, smem_x + (g * threads_per_k_slice + tid_in_k_slice) * 4
                )

        def add_k_slice_partial():
            for g in range_constexpr(frag_C_groups):
                x_vec = fx.ptr_load(
                    smem_x + (g * threads_per_k_slice + tid_in_k_slice) * 4,
                    result_type=fx.Vector.make_type(4, fx.Float32),
                )
                for e in range_constexpr(4):
                    frag_C[g * 4 + e] = frag_C[g * 4 + e] + x_vec[e]

        for k_slice in range_constexpr(1, k_waves):
            if k_wave_idx == k_slice:
                store_k_slice_partial()
            gpu.barrier()
            if k_wave_idx == 0:
                add_k_slice_partial()
            gpu.barrier()

    def store_c_tile_to_lds(barrier=False):
        frag_C_out = fx.make_fragment_like(frag_C, global_output_dtype)
        frag_C_out.store(frag_C.load().to(global_output_dtype))
        if const_expr(barrier):
            gpu.barrier()
        for i in range_constexpr(fx.size(frag_C_out.shape).unpack()):
            row = fx.get_scalar(thr_mma_cRow[i])
            col = fx.get_scalar(thr_mma_cCol[i])
            sC_write[row, col] = frag_C_out[i]

    def store_c_tile_to_global(barrier=False):
        if const_expr(is_slice_k):
            if k_wave_idx == 0:
                store_c_tile_to_lds()
        else:
            store_c_tile_to_lds(barrier)
        gpu.barrier()
        cshuffle_r2g_x_threads = block_n // cshuffle_r2g_vec_size
        cshuffle_vectors = block_m * block_n // cshuffle_r2g_vec_size
        cshuffle_iters = (cshuffle_vectors + block_threads - 1) // block_threads
        for i in range_constexpr(cshuffle_iters):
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
                    global_offset = fx.Int64(global_row) * n + global_col
                    if const_expr(param.use_split_k_workspace):
                        global_offset = fx.Int64(ks_idx) * m * n + global_offset
                    write_cshuffle_vec_to_global(
                        workspace if const_expr(param.use_split_k_workspace) else out,
                        global_offset,
                        c_vec,
                        param.out_dtype_id == GEMM_A16W16_DTYPE_FP32,
                    )

    def combine_k_tiles(local_row, local_col, width):
        """Sum of the k-waves' fp32 tiles at one row and ``width`` columns."""
        acc = None
        for w in range_constexpr(k_waves):
            parts = [
                fx.ptr_load(
                    smem_x + w * x_tile + local_row * x_ld + local_col + q * 4,
                    result_type=fx.Vector.make_type(4, fx.Float32),
                )
                for q in range_constexpr(width // 4)
            ]
            vals = [part[e] for part in parts for e in range_constexpr(4)]
            acc = vals if acc is None else [x + y for x, y in zip(acc, vals)]
        return acc

    def store_c_vec(local_row, local_col, vals):
        global_row = block_m_offset + local_row
        global_col = block_n_offset + local_col
        if (global_row < m) and (global_col < n):
            global_offset = fx.Int64(global_row) * n + global_col
            if const_expr(param.use_split_k_workspace):
                global_offset = fx.Int64(ks_idx) * m * n + global_offset
            write_cshuffle_vec_to_global(
                workspace if const_expr(param.use_split_k_workspace) else out,
                global_offset,
                fx.Vector.from_elements(vals, fx.Float32).to(global_output_dtype),
                False,
            )

    if const_expr(lds_combine and fp32_split_k):
        # Row-major float4 partials: every thread of the workgroup stores and
        # reduces whole vectors, and the reducer writes C straight from its sums.
        store_partial_vec = splitk_reduction.store_partial_vec
        load_partial_vec = splitk_reduction.load_partial_vec
        vec_x_threads = block_n // 4
        vecs = block_m * block_n // 4
        vec_iters = (vecs + block_threads - 1) // block_threads

        def bias_vec(local_col):
            if const_expr(param.has_bias):
                acc = []
                for e in range_constexpr(4):
                    global_n_idx = block_n_offset + local_col + e
                    safe_n_idx = (global_n_idx < n).select(global_n_idx, 0)
                    acc.append(bias_buf[safe_n_idx].to(fx.Float32))
                return acc
            return [fx.Float32(0.0) for _ in range_constexpr(4)]

        if const_expr(shared_reduce):
            # Shared reduction. The vectors of the tile's valid rows are cut into
            # split_k contiguous ranges; range c is reduced by split c if it
            # promised to and saw every split arrive, else by the last arrival.
            # A split does not store its own range (it adds it from LDS) unless
            # its wait times out: then it stores the range before withdrawing
            # the promise.
            m_rem = m - block_m_offset
            valid_vecs = (m_rem < block_m).select(m_rem, block_m) * vec_x_threads
            per_range = (valid_vecs + (param.split_k - 1)) // param.split_k
            range_iters = (
                (vecs + param.split_k - 1) // param.split_k + block_threads - 1
            ) // block_threads
            own_lo = ks_idx * per_range
            own_hi = own_lo + per_range

            def own_vec(j):
                return combine_k_tiles(j // vec_x_threads, j % vec_x_threads * 4, 4)

            def vec_ok(j):
                col_ok = block_n_offset + j % vec_x_threads * 4 < n
                return (j < valid_vecs) & col_ok

            for i in range_constexpr(vec_iters):
                j = block_threads * i + tid
                if (j < vecs) & vec_ok(j) & ((j < own_lo) | (j >= own_hi)):
                    store_partial_vec(j, own_vec(j), j >= 0)

            def store_own():
                for i in range_constexpr(range_iters):
                    j = own_lo + block_threads * i + tid
                    if (j < own_hi) & vec_ok(j):
                        store_partial_vec(j, own_vec(j), j >= 0)

            def reduce_range(c):
                # Issue every load before the first add; the own split's share
                # comes from LDS, and its load (possibly never stored) reads nothing.
                lo = c * per_range
                hi = lo + per_range
                loads = []
                for i in range_constexpr(range_iters):
                    j = lo + block_threads * i + tid
                    ok = (j < hi) & vec_ok(j)
                    safe_j = ok.select(j, 0)
                    parts = []
                    for ks in range_constexpr(param.split_k):
                        parts.append(load_partial_vec(ks, safe_j, ok & (ks_idx != ks)))
                    loads.append((safe_j, ok, parts))
                for safe_j, ok, parts in loads:
                    if ok:
                        local_row = safe_j // vec_x_threads
                        local_col = safe_j % vec_x_threads * 4
                        acc = bias_vec(local_col)
                        own = own_vec(safe_j)
                        for ks in range_constexpr(param.split_k):
                            is_own = ks_idx == ks
                            acc = [
                                acc[e] + is_own.select(own[e], parts[ks][e])
                                for e in range_constexpr(4)
                            ]
                        store_c_vec(local_row, local_col, acc)

            def reduce_unpromised(old):
                for range_idx in range(0, param.split_k, 1, unroll=1):
                    promised = (old >> (range_idx + splitk_reduction.PROMISE_SHIFT)) & 1
                    if (range_idx != ks_idx) & (promised == 0):
                        reduce_range(range_idx)

            arrive_poll = splitk_reduction.arrive_poll
            arrived = splitk_reduction.arrived
            withdraw = splitk_reduction.withdraw
            old = arrive_poll()
            is_last = (old & 0xFF) == param.split_k - 1
            keep = arrived()
            if keep == 0:
                # Timed out: hand the own range to the last arrival, unless it
                # has already arrived (the withdrawal fails then).
                store_own()
                keep = 1 - withdraw()
            if keep != 0:
                reduce_range(ks_idx)
            # The last arrival also reduces the ranges of the splits whose
            # promise is missing from the word it saw.
            missing = (
                (((1 << param.split_k) - 1) << splitk_reduction.PROMISE_SHIFT)
                - (fx.Int32(1) << (ks_idx + splitk_reduction.PROMISE_SHIFT))
            ) & (old ^ fx.Int32(-1))
            if is_last & (missing != 0):
                reduce_unpromised(old)
        else:
            for i in range_constexpr(vec_iters):
                vector_idx = block_threads * i + tid
                if vector_idx < vecs:
                    local_row = vector_idx // vec_x_threads
                    local_col = vector_idx % vec_x_threads * 4
                    store_partial_vec(
                        vector_idx,
                        combine_k_tiles(local_row, local_col, 4),
                        (block_m_offset + local_row < m)
                        & (block_n_offset + local_col < n),
                    )
            arrive = splitk_reduction.arrive
            if arrive():
                for i in range_constexpr(vec_iters):
                    vector_idx = block_threads * i + tid
                    if vector_idx < vecs:
                        local_row = vector_idx // vec_x_threads
                        local_col = vector_idx % vec_x_threads * 4
                        row_ok = (block_m_offset + local_row < m) & (
                            block_n_offset + local_col < n
                        )
                        acc = bias_vec(local_col)
                        for ks in range_constexpr(param.split_k):
                            part = load_partial_vec(ks, vector_idx, row_ok)
                            acc = [acc[e] + part[e] for e in range_constexpr(4)]
                        store_c_vec(local_row, local_col, acc)
    elif const_expr(lds_combine):
        vec_x_threads = block_n // cshuffle_r2g_vec_size
        vecs = block_m * block_n // cshuffle_r2g_vec_size
        for i in range_constexpr((vecs + block_threads - 1) // block_threads):
            vector_idx = block_threads * i + tid
            if vector_idx < vecs:
                local_row = vector_idx // vec_x_threads
                local_col = vector_idx % vec_x_threads * cshuffle_r2g_vec_size
                store_c_vec(
                    local_row,
                    local_col,
                    combine_k_tiles(local_row, local_col, cshuffle_r2g_vec_size),
                )
    elif const_expr(fp32_split_k):
        # Calls through plain names: a dynamic `if` treats `obj.method()` as
        # state that must be yielded.
        store_partial = splitk_reduction.store_partial
        accumulate = splitk_reduction.accumulate

        def group_live(group):
            # Groups are 4 rows of one column; skip the ones entirely past M.
            return block_m_offset + fx.get_scalar(thr_mma_cRow[group * 4]) < m

        live = group_live if const_expr(param.split_k_row_mask) else None

        def reduce_tile():
            if const_expr(block_m * block_n >= SPLIT_K_TRIM_MIN_TILE_ELEMS):
                # One copy per split index, so this split's partial comes from
                # registers and is added in its place without per-element selects.
                for own_split in range_constexpr(param.split_k):
                    if ks_idx == own_split:
                        accumulate(frag_C, 0, init_frag_C, own_split, live)
            else:
                accumulate(frag_C, 0, init_frag_C, None, live)

        if const_expr(is_slice_k):
            if k_wave_idx == 0:
                store_partial((frag_C,), live)
        else:
            store_partial((frag_C,), live)
        if splitk_reduction.arrive():
            if const_expr(is_slice_k):
                if k_wave_idx == 0:
                    reduce_tile()
            else:
                reduce_tile()
            store_c_tile_to_global()
    else:
        store_c_tile_to_global(barrier=not is_slice_k)


@flyc.kernel
def gemm_a16w16_hti_gfx950_kernel(
    out: fx.Tensor,
    a: fx.Tensor,
    b: fx.Tensor,
    bias: fx.Tensor,
    semaphore: fx.Tensor,
    workspace: fx.Tensor,
    m: fx.Int32,
    n: fx.Int32,
    k: fx.Int32,
    split_k: fx.Int32,
    working_k: fx.Int32,
    a_leading_stride: fx.Int32,
    b_leading_stride: fx.Int32,
    tiled_mma: fx.TiledMma,
    param: GemmA16W16Gfx950Param,
):
    is_split_k = param.split_k > 1
    fp32_split_k = is_split_k and not param.use_split_k_workspace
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
    if const_expr(is_split_k):
        m, n, k, working_k = load_kernargs_up_front(
            (a, b, out, semaphore, workspace)
            + ((bias,) if const_expr(param.has_bias) else ()),
            (m, n, k, working_k),
        )
    tid = fx.thread_idx.x
    wid = tid // GFX950_WAVE_SIZE
    num_pid_m = (m + block_m - 1) // block_m
    num_pid_n = (n + block_n - 1) // block_n
    block_swizzle = BlockSwizzle(
        NUM_XCDS=param.num_xcds, NUM_PIDS_THRESHOLD=256, GROUP_M=param.group_m
    )
    if const_expr(tile_grid(param)):
        # Grid (n tiles, m tiles, splits): the same dispatch order as the linear
        # tile id, without dividing it by num_pid_n.
        bid_n = fx.block_idx.x
        bid_m = fx.block_idx.y
        ks_idx = fx.block_idx.z
        tile_idx = bid_m * num_pid_n + bid_n
    else:
        bid_m, bid_n = block_swizzle.swizzle(num_pid_m, num_pid_n, fx.block_idx.x)
        ks_idx = fx.block_idx.y
        tile_idx = fx.block_idx.x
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
        c: fx.Array[
            global_output_dtype,
            c_lds_elems(
                block_m, block_n, 1, param.out_data_bytes, param.split_k, False
            ),
            16,
        ]

    storage = fx.SharedAllocator().allocate(SharedStorage)
    smem_a = storage.ab.a.peek().ptr
    smem_b = storage.ab.b.peek().ptr
    smem_c = storage.c.peek().ptr

    a_buf = fx.rocdl.make_buffer_tensor(a, max_size=True)
    b_buf = fx.rocdl.make_buffer_tensor(b, max_size=True)
    out_buf = fx.rocdl.make_buffer_tensor(out, max_size=True)
    if const_expr(param.has_bias):
        bias_buf = fx.rocdl.make_buffer_tensor(bias, max_size=True)
    else:
        bias_buf = None

    if const_expr(fp32_split_k):
        splitk_reduction = SplitKReduction(
            param.split_k, block_m * block_n, block_threads
        )
        splitk_reduction.init(
            semaphore,
            workspace,
            fx.recast_iter(fx.Int32, smem_c + block_m * block_n),
            tid,
            tile_idx,
            ks_idx,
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
        # The M wave groups run one barrier apart, so a group stores only the rows
        # that its own waves wrote to LDS.
        group_threads = block_threads // param.m_waves
        group = tid // group_threads
        cshuffle_vectors = (
            half_block_m // param.m_waves * half_block_n // cshuffle_r2g_vec_size
        )
        cshuffle_iters = (cshuffle_vectors + group_threads - 1) // group_threads
        for i in range_constexpr(cshuffle_iters):
            vector_idx = group_threads * i + tid % group_threads
            if vector_idx < cshuffle_vectors:
                group_row = vector_idx // cshuffle_r2g_x_threads
                local_row = (
                    group_row // param.mma_m * param.m_waves + group
                ) * param.mma_m + group_row % param.mma_m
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
                        global_offset = fx.Int64(ks_idx) * m * n + global_offset
                    write_cshuffle_vec_to_global(
                        workspace if const_expr(param.use_split_k_workspace) else out,
                        global_offset,
                        c_vec,
                        param.out_dtype_id == GEMM_A16W16_DTYPE_FP32,
                    )

    c00 = make_c_fragment(0, 0)
    c01 = make_c_fragment(0, 1)
    c10 = make_c_fragment(1, 0)
    c11 = make_c_fragment(1, 1)

    def init_c_fragment(frag, n_part):
        if const_expr(param.has_bias):
            for i in range_constexpr(fx.size(frag.shape).unpack()):
                col_idx = fx.get_scalar(thr_mma_cCol[i])
                global_n_idx = block_n_offset + n_part * half_block_n + col_idx
                safe_global_n_idx = (global_n_idx < n).select(global_n_idx, 0)
                frag[i] = bias_buf[safe_global_n_idx].to(fx.Float32)
        else:
            frag.fill(0.0)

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
        # After this barrier the other group starts the next load to the LDS bytes
        # of the stage 0 B half 0, so the reads of this wave must be complete.
        wait_lds_and_barrier()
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
        if const_expr(param.use_split_k_workspace):
            # Finish the B read before the next load reuses its LDS slot.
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
    if const_expr(param.use_split_k_workspace):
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
    if const_expr(param.use_split_k_workspace):
        # Finish the A read before C reuses its LDS slot.
        rocdl.s_waitcnt(lgkmcnt=0)
    rocdl.s_barrier()
    rocdl.sched_barrier(0)
    if const_expr(not fp32_split_k):
        store_half_tile_to_lds(0, 0, c00)
    consume(c10, a1, b0, False)
    rocdl.sched_barrier(0)
    rocdl.s_barrier()
    rocdl.sched_barrier(0)
    if const_expr(not fp32_split_k):
        store_half_tile_to_lds(0, 1, c01)
    consume(c11, a1, b1, False)
    rocdl.sched_barrier(0)
    if const_expr(is_split_k):
        if wid // n_waves == 0:
            rocdl.s_barrier()
        rocdl.s_barrier()
        if const_expr(fp32_split_k):
            store_partial = splitk_reduction.store_partial
            accumulate = splitk_reduction.accumulate
            group = fx.size(c00.shape).unpack() // 4
            store_partial((c00, c01, c10, c11))
            if splitk_reduction.arrive():
                accumulate(c00, 0, lambda: init_c_fragment(c00, 0))
                accumulate(c01, group, lambda: init_c_fragment(c01, 1))
                accumulate(c10, 2 * group, lambda: init_c_fragment(c10, 0))
                accumulate(c11, 3 * group, lambda: init_c_fragment(c11, 1))
                store_half_tile_to_lds(0, 0, c00)
                store_half_tile_to_lds(0, 1, c01)
                store_half_tile_to_lds(1, 0, c10)
                store_half_tile_to_lds(1, 1, c11)
                gpu.barrier()
                store_half_tile_to_global(0, 0)
                store_half_tile_to_global(0, 1)
                store_half_tile_to_global(1, 0)
                store_half_tile_to_global(1, 1)
        else:
            store_half_tile_to_lds(1, 0, c10)
            store_half_tile_to_lds(1, 1, c11)
            # Finish all LDS stores before peers read the C tiles.
            rocdl.sched_barrier(0)
            wait_lds_and_barrier()
            store_half_tile_to_global(0, 0)
            store_half_tile_to_global(0, 1)
            store_half_tile_to_global(1, 0)
            store_half_tile_to_global(1, 1)
    else:
        wait_vmcnt_and_barrier(0)
        store_half_tile_to_global(0, 0)
        store_half_tile_to_global(0, 1)
        wait_vmcnt_and_barrier(0)
        store_half_tile_to_lds(1, 0, c10)
        store_half_tile_to_lds(1, 1, c11)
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
    workspace: fx.Tensor,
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
    # Whole K tiles per split; the last split takes the remainder.
    working_k = (k + split_k - 1) // split_k
    working_k = (working_k + param.block_k - 1) // param.block_k * param.block_k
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
        workspace,
        m,
        n,
        k,
        split_k,
        working_k,
        a_leading_stride,
        b_leading_stride,
        tiled_mma,
        param,
    )
    kernel_call.launch(
        grid=(
            (num_pid_n, num_pid_m, split_k)
            if const_expr(tile_grid(param))
            else (num_pid_m * num_pid_n, split_k, 1)
        ),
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
def _gemm_a16w16_gfx950_param_for(items, split_k_resident, m_tail):
    # Building the param struct coerces every field through FlyDSL's typing
    # layer, which costs more host time than the launch itself; it depends
    # only on the config and two facts about the grid, so a few structs per
    # config serve every M.
    param = make_gemm_a16w16_gfx950_param(
        **dict(items), split_k_resident=split_k_resident, m_tail=m_tail
    )
    # Kept alive by this cache, so its id stays its own. Keyed by the
    # reduction the facts pick, so that a kernel has one key.
    _PARAM_ITEMS[id(param)] = (
        items,
        param.split_k_shared,
        param.lds_combine,
        param.split_k_row_mask,
    )
    return param


def make_gemm_a16w16_param_and_validate(m, n, k, kwargs):
    result = None
    split_k = kwargs.get("split_k", 1)
    block_m = kwargs.get("block_m", 256)
    tiles = -(-m // block_m) * -(-n // kwargs.get("block_n", 256))
    try:
        result = _gemm_a16w16_gfx950_param_for(
            tuple(sorted(kwargs.items())),
            tiles * split_k <= device_cu_num(),
            m % block_m != 0,
        )
    except Exception:  # noqa: BLE001 - invalid policies are filtered here
        return None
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
        workspace_bytes = (
            num_pid_m * num_pid_n * split_k * result.block_m * result.block_n * 4
        )
        # The one-pass slice-K combine guards its partial vectors per thread.
        lds_combine = result.lds_combine
        if (
            num_pid_m * num_pid_n > SPLIT_K_SEMAPHORE_MAX_LEN
            or (
                not lds_combine
                and result.block_m * result.block_n % c_elements_per_iteration != 0
            )
            or workspace_bytes >= 2**31
        ):
            return None
    return result


def validate_gemm_a16w16_candidate(m, n, k, kwargs):
    """Return a launchable and catalog-safe gfx950 A16W16 configuration."""
    result = make_gemm_a16w16_param_and_validate(m, n, k, kwargs)
    if result is None:
        return None

    # K-contiguous LDS copies must keep the swizzle within each row.
    if (
        result.use_split_k_workspace
        and result.block_k % 64
        and (not result.a_is_transposed or result.b_is_transposed)
    ):
        return None

    # Do not generate HTI atomic split-K candidates.
    if (
        result.use_half_tile_interleaved
        and result.split_k > 1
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
    working_k = (k + split_k - 1) // split_k
    working_k = (working_k + block_k - 1) // block_k * block_k
    last_working_k = k - (split_k - 1) * working_k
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
def get_split_k_buffers(stream, device):
    # One arrival counter per output tile, which the last split to arrive resets.
    with persistent_alloc(torch.device(device)):
        return torch.zeros(
            (SPLIT_K_SEMAPHORE_MAX_LEN * SPLIT_K_COUNTER_STRIDE,),
            dtype=torch.int32,
            device=device,
        )


@aot_factory("gemm_a16w16_splitk_reduce_gfx950")
@functools.cache
def _split_k_reduce_launcher(split_k: int):
    """The launcher that adds the BF16 partials of a workspace launch."""
    from .gemm_a8w8_splitk_reduce_gfx1250 import compile_gemm_a8w8_splitk_reduce

    return compile_gemm_a8w8_splitk_reduce(
        split_k=split_k,
        out_dtype_str="bf16",
        partial_dtype_str="bf16",
        unroll=1,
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


# Largest cached split-K workspace bucket, in fp32 elements (1 GiB). It keeps
# SplitKReduction.SKIP, the offset of the groups past M, outside the buffer.
SPLIT_K_WORKSPACE_MAX_BUCKET = 2**28


@capture_scoped_cache
def _split_k_workspace(stream, device, numel):
    # fp32 partials of the split-K reduction. They need no initial value: every
    # split stores its slots before it counts in, and the reducer reads them
    # only after every split arrived. One buffer per (stream, device, size)
    # serves every launch on that stream, since a launch finishes before the
    # next one starts. It is never freed: a captured graph keeps its address.
    with persistent_alloc(torch.device(device)):
        workspace = torch.empty((numel,), dtype=torch.float32, device=device)
    return workspace, _dynamic_tensor_arg(workspace, 0)


def get_split_k_workspace(stream, device, numel):
    """Cached fp32 workspace of at least ``numel`` elements and its launch
    argument. Sizes round up to a power of two, so a stream keeps less than four
    times its largest workspace. None when ``stream`` is capturing and has no
    buffer of that size from an eager launch: one cached there would outlive
    its graph, so that launch takes its workspace from the graph's pool."""
    bucket = 1 << (numel - 1).bit_length()
    if bucket > SPLIT_K_WORKSPACE_MAX_BUCKET:
        bucket = numel
    cached = _split_k_workspace.eager_cached(stream, device, bucket)
    if cached is None and not is_capturing(stream):
        cached = _split_k_workspace(stream, device, bucket)
    return cached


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
    Set ``user_kwargs["split_k"]`` above 1 to reduce K partitions in fp32.
    Set ``user_kwargs["use_split_k_workspace"]`` to reduce BF16 partials in
    a second launch. This mode requires BF16 output and no bias.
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

    if "num_xcds" not in kwargs:
        kwargs["num_xcds"] = get_num_xcds(device_index=a.device.index)
    if use_split_k_workspace:
        param = validate_gemm_a16w16_candidate(m, n, k, kwargs)
        if param is None:
            raise ValueError("unsupported gemm_a16w16_gfx950 workspace shape/config")
    else:
        param = make_gemm_a16w16_param_and_validate(m, n, k, kwargs)
        assert param is not None, "unsupported gemm_a16w16_gfx950 shape/config"
    semaphore = get_split_k_buffers(stream, device)
    a_arg = _dynamic_tensor_arg(a, 0 if a_is_transposed else 1)
    b_arg = _dynamic_tensor_arg(b, 0 if b_is_transposed else 1)
    out_arg = _dynamic_tensor_arg(out, 1)
    bias_arg = a_arg if bias is None else _dynamic_tensor_arg(bias, 0)
    if use_split_k_workspace:
        # Allocate on the launch stream so each captured graph owns its partials.
        with torch.cuda.stream(stream):
            workspace = torch.empty(
                split_k * m * n, dtype=torch.bfloat16, device=device
            )
        workspace_arg = _dynamic_tensor_arg(workspace, 0)
    elif split_k > 1:
        # One fp32 partial tile per (output tile, split), reduced by the last split.
        tiles = -(-m // param.block_m) * -(-n // param.block_n)
        numel = split_k * tiles * param.block_m * param.block_n
        cached = get_split_k_workspace(stream, device, numel)
        if cached is None:
            workspace = torch.empty((numel,), dtype=torch.float32, device=device)
            workspace_arg = _dynamic_tensor_arg(workspace, 0)
        else:
            workspace_arg = cached[1]
    else:
        # Unused without split-K. Slice-K kernels load their arguments up front,
        # aligned by a tensor view here.
        workspace_arg = out_arg if param.k_waves > 1 else semaphore
    _run_compiled(
        gemm_a16w16_gfx950,
        out_arg,
        a_arg,
        b_arg,
        bias_arg,
        semaphore,
        workspace_arg,
        split_k,
        param,
        stream,
        specialization_key=(_PARAM_ITEMS[id(param)], device),
    )
    if use_split_k_workspace:
        from .tensor_shim import ptr_arg

        # The device in the key: a JIT handle launches only on its device.
        _run_compiled(
            _split_k_reduce_launcher.lazy(split_k),
            ptr_arg(workspace),
            ptr_arg(out),
            m * n,
            1,
            n,
            m * n * 2,
            fx.Stream(stream),
            specialization_key=(device,),
        )
    return out
