# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Preshuffle GEMM (layout API): f16/bf16/fp8/int8, ping-pong scf.for loop with scheduler hints."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.experimental import register_allocation as reg
from flydsl.expr import const_expr, gpu, math, range_constexpr, rocdl
from flydsl.expr.typing import (
    BFloat16,
    Float8E4M3FN,
    Float8E4M3FNUZ,
    Float16,
    Float32,
    Int8,
    Int32,
)
from flydsl.expr.typing import Vector as Vec
from flydsl.runtime.device import get_rocm_arch

from .kernels_common import set_slp_vectorize_once_used
from .mfma_preshuffle_pipeline import xcd_remap_bx_by
from .splitk_epilogue import CPOL_COHERENT, splitk_reduce_epilogue

# (dsrd_preload, dvmem_preload) per (tile_m, tile_n, tile_k).
_TILE_PRELOAD_TABLE = {
    # ── 2-wave tile_n = 32 ──
    (16, 32, 512): (4, 4),
    (16, 32, 1024): (4, 4),
    (32, 32, 512): (4, 4),
    (32, 32, 1024): (4, 4),
    # ── tile_m = 16 ──
    (16, 64, 256): (2, 2),
    (16, 64, 512): (4, 4),
    (16, 128, 256): (2, 2),
    (16, 128, 512): (2, 2),
    (16, 192, 256): (2, 2),
    (16, 256, 256): (2, 2),
    (16, 256, 512): (2, 2),
    (16, 512, 256): (2, 2),
    # ── tile_m = 32 ──
    (32, 64, 128): (6, 6),
    (32, 64, 256): (6, 6),
    (32, 64, 512): (2, 2),
    (32, 128, 128): (6, 6),
    (32, 128, 256): (6, 6),
    (32, 192, 128): (6, 6),
    (32, 192, 256): (6, 6),
    (32, 256, 128): (6, 6),
    (32, 256, 256): (6, 6),
    # ── tile_m = 48 ──
    (48, 64, 128): (8, 8),
    (48, 64, 256): (2, 2),
    (48, 128, 256): (6, 6),
    (48, 192, 256): (6, 6),
    (48, 256, 256): (6, 6),
    # ── tile_m = 64 ──
    (64, 64, 128): (4, 4),
    (64, 64, 256): (4, 4),
    (64, 128, 128): (8, 8),
    (64, 128, 256): (8, 8),
    (64, 192, 128): (8, 8),
    (64, 192, 256): (8, 8),
    (64, 256, 64): (8, 8),
    (64, 256, 128): (8, 8),
    (64, 256, 256): (8, 8),
    # ── tile_m = 80 ──
    (80, 64, 256): (4, 4),
    (80, 128, 256): (8, 8),
    (80, 192, 256): (8, 8),
    (80, 256, 256): (8, 8),
    # ── tile_m = 96 ──
    (96, 64, 128): (6, 6),
    (96, 64, 256): (6, 6),
    (96, 128, 128): (8, 8),
    (96, 128, 256): (6, 6),
    (96, 192, 128): (8, 8),
    (96, 192, 256): (8, 8),
    (96, 256, 128): (8, 8),
    (96, 256, 256): (8, 8),
    # ── tile_m = 112 ──
    (112, 64, 256): (8, 8),
    (112, 128, 256): (4, 4),
    (112, 192, 256): (8, 8),
    (112, 256, 256): (8, 8),
    # ── tile_m = 128 ──
    (128, 64, 128): (6, 6),
    (128, 64, 256): (8, 8),
    (128, 128, 64): (4, 4),
    (128, 128, 128): (8, 8),
    (128, 128, 256): (4, 4),
    (128, 192, 128): (8, 8),
    (128, 192, 256): (8, 8),
    (128, 256, 128): (6, 6),
    (128, 256, 256): (4, 4),
    # ── tile_m = 160 ──
    (160, 192, 128): (8, 8),
    # ── tile_m = 192 ──
    (192, 64, 128): (6, 6),
    (192, 128, 128): (6, 6),
    # ── tile_m = 224 ──
    (224, 64, 128): (4, 4),
    (224, 128, 128): (6, 6),
    (224, 192, 128): (6, 6),
    # ── tile_m = 256 ──
    (256, 64, 128): (4, 4),
    (256, 128, 128): (6, 6),
    (256, 192, 128): (6, 6),
    (256, 256, 128): (4, 4),
}

_TILE_PRELOAD_DEFAULT = (0, 0)


def _get_preload(tile_m, tile_n, tile_k):
    """Look up (dsrd_preload, dvmem_preload) from the tile table."""
    return _TILE_PRELOAD_TABLE.get(
        (int(tile_m), int(tile_n), int(tile_k)), _TILE_PRELOAD_DEFAULT
    )


# Row bound of the A/C layout views; gemm_kernels mirrors it to guard on the host.
PRESHUFFLE_M_MAX = 65536


@functools.lru_cache(maxsize=1024)
def compile_preshuffle_gemm(
    *,
    N: int,
    K: int,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    in_dtype: str = "fp8",
    out_dtype: str = "bf16",
    epilogue: str = "none",  # "none", "bias", "bias_relu", "bias_silu", "bias_gelu"
    waves_per_eu: int | None = None,
    enable_scheduler: bool = True,
    use_async_copy: bool = False,
    xcd_swizzle: int = 0,
    num_xcds: int = 8,
    lds_stage: int = 2,
    split_k: int = 1,
    xtile_prefetch: int = 0,
    xtile_tail: int = 0,
):
    """Compile preshuffle GEMM (fp8/int8/fp16/bf16).
    Signature: fn(C, out, semaphore, A, B, scale_a, scale_b, bias, M, N, stream).
    For split_k > 1, C is an fp32 partial workspace and the last arriving split
    performs the reduction and final conversion inside the same kernel launch.

    xtile_prefetch > 0 (gfx950 FP8, async A copy, lds_stage=2, tile_k=128)
    overlaps each K tile's A reads from LDS with the previous tile: before
    the last ``xtile_tail`` MFMAs of a tile, the next tile's A DMA is waited
    on and fenced, and the first ``xtile_prefetch`` 16-row blocks of its A
    are read into a second A fragment, so the next tile's MFMAs start on
    data already in VGPRs instead of waiting out an LDS read after the barrier.
    """
    if in_dtype not in ("fp8", "int8", "fp16", "bf16"):
        raise ValueError(f"in_dtype must be fp8/int8/fp16/bf16, got {in_dtype!r}")
    if split_k < 1 or K % split_k != 0:
        raise ValueError(f"split_k must divide K; got split_k={split_k}, K={K}")
    split_k_extent = K // split_k
    if tile_k <= 0 or split_k_extent % tile_k != 0:
        raise ValueError(
            "tile_k must be a positive divisor of K/split_k; "
            f"got tile_k={tile_k}, K={K}, split_k={split_k}"
        )
    if epilogue not in ("none", "bias", "bias_relu", "bias_silu", "bias_gelu"):
        raise ValueError(
            f"epilogue must be none/bias/bias_relu/bias_silu/bias_gelu, got {epilogue!r}"
        )
    if lds_stage not in (1, 2):
        raise ValueError(f"lds_stage must be 1 or 2, got {lds_stage}")
    if N % 16 != 0:
        raise ValueError(f"N must be a multiple of 16 for preshuffled B, got N={N}")
    if tile_n != 32 and tile_n % 64 != 0:
        raise ValueError(f"tile_n must be 32 or a multiple of 64, got tile_n={tile_n}")
    n_padded = ((N + tile_n - 1) // tile_n) * tile_n
    n_ragged = n_padded != N
    is_two_wave = tile_n == 32
    if n_ragged and split_k > 1:
        raise ValueError("ragged N does not support split_k > 1")
    _has_epilogue = epilogue != "none"
    _has_bias = epilogue in ("bias", "bias_relu", "bias_silu", "bias_gelu")
    _has_relu = epilogue == "bias_relu"
    _has_silu = epilogue == "bias_silu"
    _has_gelu = epilogue == "bias_gelu"
    if split_k > 1 and _has_epilogue:
        raise ValueError("split_k > 1 does not support fused bias or activation")

    is_fp8 = in_dtype == "fp8"
    is_int8 = in_dtype == "int8"
    is_f16 = in_dtype == "fp16"
    is_bf16 = in_dtype == "bf16"
    is_f16_or_bf16 = is_f16 or is_bf16
    is_8bit = is_fp8 or is_int8
    elem_bytes = 1 if is_8bit else 2

    # The async gmem->LDS DMA (buffer_load_lds 128b) only lowers for 8-bit inputs.
    if use_async_copy and not is_8bit:
        raise ValueError("use_async_copy is only supported for 8-bit inputs (fp8/int8)")

    gpu_arch = get_rocm_arch()
    is_gfx942 = str(gpu_arch).startswith("gfx942")
    is_gfx950 = str(gpu_arch).startswith("gfx950")
    use_mfma_scale_128 = is_fp8 and is_gfx950 and (tile_k % 128 == 0)
    use_mfma_k32 = is_f16_or_bf16 and is_gfx950

    if is_f16_or_bf16:
        layout_elem = Float16 if is_f16 else BFloat16
    elif is_int8:
        layout_elem = Int8
    else:
        layout_elem = Float8E4M3FN if is_gfx950 else Float8E4M3FNUZ
    final_out_elem_cls = BFloat16 if out_dtype == "bf16" else Float16
    out_elem_cls = Float32 if split_k > 1 else final_out_elem_cls
    out_elem_bytes = 4 if split_k > 1 else 2

    # Tile geometry (tile_K_perm = K-elements grouped per MMA k-step)
    tile_K_perm = 128 if use_mfma_scale_128 else (64 if is_8bit else 32)
    k_iters = tile_k // tile_K_perm
    num_tiles = split_k_extent // tile_k
    m_repeat = tile_m // 16
    # The standard path maps four waves along N. A 32-column tile needs two
    # waves so each wave still owns one full 16-column MFMA atom.
    num_waves = 2 if is_two_wave else 4
    n_per_wave = tile_n // num_waves
    num_acc_n = n_per_wave // 16
    acc_size = m_repeat * num_acc_n * 4

    total_threads = num_waves * 64
    a_load_bytes = 16
    bytes_per_thread_a = (tile_m * tile_k * elem_bytes) // total_threads
    num_a_loads = bytes_per_thread_a // a_load_bytes
    num_b_loads = (tile_n * tile_k * elem_bytes) // total_threads // 16
    num_ds_load = (tile_m * tile_k * elem_bytes) // 64 // 16  # A LDS reads per wave
    num_gmem_loads = num_a_loads + num_b_loads

    use_xtile_prefetch = xtile_prefetch > 0
    if use_xtile_prefetch:
        # One 128-deep scaled-MFMA K step per tile, A through the async DMA into
        # two LDS stages: the pipeline fences the next stage mid-tile.
        if not (use_mfma_scale_128 and k_iters in (1, 2)):
            raise ValueError(
                "xtile_prefetch needs gfx950 FP8 with tile_k 128 or 256, got "
                f"in_dtype={in_dtype}, tile_k={tile_k}"
            )
        if not (use_async_copy and lds_stage == 2):
            raise ValueError("xtile_prefetch needs use_async_copy and lds_stage=2")
        if not (
            xtile_prefetch <= m_repeat
            and 0 < xtile_tail <= m_repeat * num_acc_n * k_iters
        ):
            raise ValueError(
                f"xtile_prefetch={xtile_prefetch} must be at most tile_m/16="
                f"{m_repeat} and xtile_tail={xtile_tail} in "
                f"(0, {m_repeat * num_acc_n * k_iters}]"
            )
    if is_8bit and is_gfx950:
        dsrd_preload, dvmem_preload = _get_preload(tile_m, tile_n, tile_k)
    else:
        dsrd_preload, dvmem_preload = (0, 0)

    a_lds_elems = tile_m * tile_k
    c_shuf_vec = 8
    c_lds_bytes = lds_stage * tile_m * tile_k * elem_bytes
    c_m_group = min(m_repeat, c_lds_bytes // (16 * tile_n * 2))
    while c_m_group > 1 and m_repeat % c_m_group != 0:
        c_m_group -= 1
    use_lds_cshuffle = (
        not n_ragged
        and split_k == 1
        and out_elem_bytes == 2
        and c_m_group >= 1
        and (tile_n % c_shuf_vec == 0)
        and (tile_n % 32 == 0)
        and ((c_m_group * 16 * tile_n // c_shuf_vec) % total_threads == 0)
    )
    use_agpr_acc = is_gfx950 and acc_size >= 64 and acc_size <= 128
    use_cdna4_asyncmark = is_gfx950 and use_async_copy

    @fx.struct
    class SharedStorage:
        a0: fx.Array[layout_elem, a_lds_elems, 16]
        if lds_stage == 2:
            a1: fx.Array[layout_elem, a_lds_elems, 16]
        if split_k > 1:
            split_flag: fx.Array[Int32, 1, 4]

    # ── Kernel ────────────────────────────────────────────────────────
    @flyc.kernel
    def kernel_gemm(
        arg_c: fx.Tensor,
        arg_out: fx.Tensor,
        arg_semaphore: fx.Tensor,
        arg_a: fx.Tensor,
        arg_b: fx.Tensor,
        arg_scale_a: fx.Tensor,
        arg_scale_b: fx.Tensor,
        arg_bias: fx.Tensor,
        i32_m: fx.Int32,
        i32_n: fx.Int32,
        tiled_mma_arg: fx.TiledMma,
        tiled_copy_g2s: fx.TiledCopy,
    ):
        tid = fx.thread_idx.x
        bid_x, bid_y, bid_z = fx.block_idx
        k_off = fx.Int32(bid_z) * num_tiles

        if const_expr(xcd_swizzle > 0):
            _bx, _by = xcd_remap_bx_by(
                gpu.block_id("x"),
                gpu.block_id("y"),
                fx.Index(i32_m),
                tile_m=tile_m,
                tile_n=tile_n,
                N=N,
                xcd_swizzle=xcd_swizzle,
                num_xcds=num_xcds,
            )
            bid_x, bid_y = Int32(_bx), Int32(_by)

        if const_expr(use_mfma_scale_128):
            _scale_atom = fx.make_mma_atom(
                fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, layout_elem)
            )
            if const_expr(is_two_wave):
                wave_layout = fx.make_layout((1, 2, 1), (0, 1, 0))
            else:
                wave_layout = fx.make_layout((1, 4, 1), (0, 1, 0))
            tiled_mma = fx.make_tiled_mma(
                _scale_atom,
                wave_layout,
                fx.make_tile(None, None, fx.make_layout((32, 4), (1, 32))),
            )
        else:
            tiled_mma = tiled_mma_arg

        # Bound A (read) and C (store) to the actual M extent so blocks covering
        # rows past M (ragged M) drop their OOB loads/stores at the descriptor
        # instead of faulting / writing past the allocation. B and scale_b/bias
        # are per-N (exact multiple) and stay max_size; scale_a is per-row (M) and
        # is bounded the same way below (see its epilogue load).
        gA = fx.rocdl.make_buffer_tensor(
            arg_a,
            max_size=False,
            num_records_bytes=fx.Int64(i32_m) * fx.Int64(K) * fx.Int64(elem_bytes),
        )
        if const_expr(n_ragged):
            gB = fx.rocdl.make_buffer_tensor(
                arg_b,
                max_size=False,
                num_records_bytes=fx.Int64(N) * fx.Int64(K * elem_bytes),
            )
        else:
            gB = fx.rocdl.make_buffer_tensor(arg_b)
        c_tensor = arg_c
        if const_expr(split_k > 1):
            c_split_offset = fx.Int64(bid_z) * fx.Int64(i32_m) * fx.Int64(N)
            c_tensor = fx.Tensor(
                fx.make_view(
                    fx.add_offset(fx.get_iter(arg_c), c_split_offset),
                    fx.make_layout((PRESHUFFLE_M_MAX, N), (N, 1)),
                )
            )
        gC = fx.rocdl.make_buffer_tensor(
            c_tensor,
            max_size=False,
            num_records_bytes=fx.Int64(i32_m) * fx.Int64(N) * fx.Int64(out_elem_bytes),
        )

        tA = fx.flat_divide(gA, fx.make_tile(tile_m, tile_k))[None, None, bid_x, None]
        tB = fx.flat_divide(gB, fx.make_tile(tile_n, tile_k))[None, None, bid_y, None]
        tC = fx.flat_divide(gC, fx.make_tile(tile_m, tile_n))[None, None, bid_x, bid_y]

        buf_copy = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), layout_elem)
        uni_copy = fx.make_copy_atom(fx.UniversalCopy128b(), layout_elem)

        # Per-thread slices
        thr_mma = tiled_mma.thr_slice(tid)
        thr_g2s = tiled_copy_g2s.get_slice(tid)
        thr_s2r = fx.make_tiled_copy_A(buf_copy, tiled_mma).get_slice(tid)
        thr_g2r_B = fx.make_tiled_copy_B(buf_copy, tiled_mma).get_slice(tid)

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        if const_expr(is_8bit):
            k_blocks16 = (tile_k * elem_bytes) // 16
            if k_blocks16 <= 0 or (k_blocks16 & (k_blocks16 - 1)) != 0:
                raise ValueError(
                    f"Unsupported tile_k for 8-bit LDS swizzle: tile_k={tile_k}, elem_bytes={elem_bytes} (k_blocks16={k_blocks16}); "
                    "expected tile_k*elem_bytes to be a positive multiple of 16 with (tile_k*elem_bytes/16) a power of two."
                )
            swz_bits = k_blocks16.bit_length() - 1  # log2
            swz = fx.SwizzleType.get(swz_bits, 4, swz_bits)
        else:
            swz = fx.SwizzleType.get(3, 3, 3)

        def _make_sA(arr):
            return fx.make_view(
                arr.ptr,
                fx.make_composed_layout(
                    fx.static(swz),
                    fx.make_ordered_layout((tile_m, tile_k), (1, 0)),
                ),
            )

        if const_expr(lds_stage == 1):
            sA_stages = [_make_sA(lds.a0)]
        else:
            sA_stages = [_make_sA(lds.a0), _make_sA(lds.a1)]

        # Partitions
        pA_g = thr_g2s.partition_S(tA)
        pA_s_stages = [thr_g2s.partition_D(s) for s in sA_stages]
        pA_s2r_stages = [thr_s2r.partition_S(s) for s in sA_stages]
        pB_g = thr_g2r_B.partition_S(tB)

        # Fragments — 2 separate B fragments (split double buffer for VGPR lifetime)
        frag_copy_A = fx.make_fragment_like(pA_s_stages[0][None, None, None])
        frag_A = thr_mma.make_fragment_A(sA_stages[0])
        frag_B_single_layout = thr_mma.partition_B(tB).layout(None, None, None, 0)
        frag_B_stages = [
            fx.make_fragment_like(frag_B_single_layout, layout_elem.ir_type)
            for _ in range(2)
        ]
        frag_C = thr_mma.make_fragment_C(tC)
        if const_expr(use_agpr_acc):
            reg.register_place(frag_C, reg.rocdl.AGPR32, start_idx=0)
        frag_A_retile = thr_s2r.retile(frag_A)
        if const_expr(use_xtile_prefetch):
            # Two A fragments, alternating per K tile: one holds the tile being
            # multiplied, the other receives the next tile's prefetched rows.
            frag_A_x = [frag_A, thr_mma.make_fragment_A(sA_stages[0])]
            frag_A_x_rt = [frag_A_retile, thr_s2r.retile(frag_A_x[1])]
        frag_B_retile_stages = [thr_g2r_B.retile(b) for b in frag_B_stages]
        out_cpol = CPOL_COHERENT if split_k > 1 else 0
        if const_expr(not use_lds_cshuffle):
            copy_op = fx.rocdl.BufferCopy32b if split_k > 1 else fx.rocdl.BufferCopy16b
            buf_copy_out = fx.make_copy_atom(copy_op(out_cpol), out_elem_cls)
            thr_r2g_C = fx.make_tiled_copy_C(buf_copy_out, tiled_mma).get_slice(tid)
            pC_g = thr_r2g_C.partition_S(tC)
            frag_C_out = fx.make_fragment_like(frag_C, out_elem_cls.ir_type)
            frag_C_retile = thr_r2g_C.retile(frag_C_out)

        # ── Async gmem->LDS DMA (buffer_load_lds) for the A tile ──
        if const_expr(use_async_copy):
            dma_atom = fx.make_copy_atom(
                (
                    fx.rocdl.cdna4.BufferLoadAsyncLDS128b()
                    if const_expr(use_cdna4_asyncmark)
                    else fx.rocdl.BufferCopyLDS128b()
                ),
                128,
            )
            # Bound to the real M extent (like the sync gA) so ragged-M blocks DMA-read
            # OOB rows as 0 instead of faulting past the allocation.
            gA_flat = fx.rocdl.make_buffer_tensor(
                fx.Tensor(
                    fx.make_view(
                        fx.get_iter(arg_a), fx.make_layout(PRESHUFFLE_M_MAX * K, 1)
                    )
                ),
                max_size=False,
                num_records_bytes=fx.Int64(i32_m) * fx.Int64(K) * fx.Int64(elem_bytes),
            )
            gA_div = fx.logical_divide(gA_flat, fx.make_layout(1, 1))
            sA_i8_ptr = [fx.recast_iter(Int8, lds.a0.ptr)]
            if const_expr(lds_stage == 2):
                sA_i8_ptr.append(fx.recast_iter(Int8, lds.a1.ptr))
            bx_m = bid_x * tile_m
            wave_id = tid // 64
            step_bytes = total_threads * a_load_bytes
            wave_stride_bytes = 64 * a_load_bytes
            k_blocks16_dma = (tile_k * elem_bytes) // 16
            elems_per_16b = 16 // elem_bytes

            def dma_a_to_lds(k_tile_val, stage):
                wave_off = rocdl.readfirstlane(
                    fx.Int32.ir_type, wave_id * wave_stride_bytes
                )
                lds_ptr = fx.add_offset(sA_i8_ptr[stage], wave_off)
                base_k = (k_off + k_tile_val) * tile_k
                for i in range_constexpr(num_a_loads):
                    if const_expr(i > 0):
                        lds_ptr = fx.add_offset(lds_ptr, step_bytes)
                    pos_bytes = i * total_threads * a_load_bytes + tid * a_load_bytes
                    elem_idx = pos_bytes // elem_bytes
                    m = elem_idx // tile_k
                    k = elem_idx % tile_k
                    k_swz = k ^ ((m % k_blocks16_dma) * elems_per_16b)
                    gmem_byte = ((bx_m + m) * K + base_k + k_swz) * elem_bytes
                    dst = fx.make_view(lds_ptr, fx.make_layout(1, 1))
                    src = fx.slice(gA_div, (None, fx.Int32(gmem_byte)))
                    fx.copy(dma_atom, src, dst)

        # ── Scheduling hints (ported from old pipeline) ───────────
        def build_scheduler(numer: int, denom: int):
            if const_expr(denom <= 0):
                return []
            if const_expr(numer <= 0):
                return [0] * denom
            out = []
            prev = 0
            for i in range_constexpr(denom):
                cur = ((i + 1) * numer + (denom - 1)) // denom
                out.append(cur - prev)
                prev = cur
            return out

        def hot_loop_scheduler(a_dma_fenced=False):
            mfma_group = num_acc_n

            if const_expr(is_gfx942):
                mfma_total = (k_iters * 2) * m_repeat * mfma_group
                mfma_per_iter = 2 * mfma_group
                sche_iters = 0 if mfma_per_iter == 0 else (mfma_total // mfma_per_iter)

                rocdl.sched_dsrd(2)
                rocdl.sched_mfma(1)
                if const_expr(tile_m == 16):
                    rocdl.sched_vmem(1)
                rocdl.sched_mfma(1)
                if const_expr(tile_m == 16):
                    rocdl.sched_vmem(1)

                if const_expr(num_acc_n < 4):
                    rocdl.sched_dsrd(1)
                    rocdl.sched_mfma(1)
                    if const_expr(tile_m == 16):
                        rocdl.sched_vmem(1)
                    rocdl.sched_dsrd(1)
                    rocdl.sched_mfma(1)
                    if const_expr(tile_m == 16):
                        rocdl.sched_vmem(1)
                    rocdl.sched_mfma(1)

                dswr_tail = num_a_loads
                dstr_advance = 2
                if const_expr(dswr_tail > sche_iters):
                    dswr_tail = sche_iters
                dswr_start = max(sche_iters - dswr_tail - dstr_advance, 0)

                for sche_i in range_constexpr(sche_iters):
                    rocdl.sched_vmem(1)
                    rocdl.sched_mfma(mfma_group)
                    rocdl.sched_dsrd(1)
                    rocdl.sched_mfma(mfma_group)
                    if const_expr(sche_i >= dswr_start - 1):
                        rocdl.sched_dswr(1)
            else:
                if const_expr(use_mfma_scale_128):
                    element_k_per_mfma = 128
                else:
                    element_k_per_mfma = 32
                num_mfma_per_tile_k = tile_k // element_k_per_mfma
                mfma_total = num_mfma_per_tile_k * m_repeat * mfma_group
                dswr_tail = num_a_loads
                dstr_advance = 2
                if const_expr(dswr_tail > mfma_total):
                    dswr_tail = mfma_total
                # A fenced A DMA is issued before this region, so only the B loads
                # are left to place here: budget them alone and take the DMA's share
                # out of the VMEM preload. Counting the DMA would put every B load in
                # the preload group, ahead of the first MFMA. When dvmem_preload >=
                # num_a_loads this is the unfenced schedule; with a smaller preload
                # the B loads start at the first MFMA.
                region_gmem_loads = num_gmem_loads
                region_vmem_preload = int(dvmem_preload)
                if const_expr(a_dma_fenced):
                    region_gmem_loads = num_b_loads
                    region_vmem_preload = max(region_vmem_preload - num_a_loads, 0)
                dsrd_preload_eff = min(int(dsrd_preload), num_ds_load)
                dvmem_preload_eff = min(region_vmem_preload, region_gmem_loads)
                vmem_remaining = region_gmem_loads - dvmem_preload_eff
                dsrd_remaining = num_ds_load - dsrd_preload_eff
                if const_expr(vmem_remaining > 0 and vmem_remaining < mfma_total):
                    vmem_schedule = build_scheduler(vmem_remaining, vmem_remaining) + [
                        0
                    ] * (mfma_total - vmem_remaining)
                else:
                    vmem_schedule = build_scheduler(vmem_remaining, mfma_total)
                dsrd_schedule = build_scheduler(dsrd_remaining, mfma_total)
                dswr_start = max(mfma_total - dswr_tail - dstr_advance, 0)
                last_dsrd_mfma_idx = -1
                for sched_idx in range_constexpr(mfma_total):
                    if const_expr(dsrd_schedule[sched_idx]):
                        last_dsrd_mfma_idx = sched_idx
                dswr_start = max(dswr_start, last_dsrd_mfma_idx + 1)
                idx_ds_read = dsrd_preload_eff
                idx_gmem_load = dvmem_preload_eff
                idx_ds_write = 0
                if const_expr(dvmem_preload_eff):
                    rocdl.sched_vmem(dvmem_preload_eff)
                if const_expr(dsrd_preload_eff):
                    rocdl.sched_dsrd(dsrd_preload_eff)
                for mfma_idx in range_constexpr(mfma_total):
                    rocdl.sched_mfma(1)
                    n_dsrd = dsrd_schedule[mfma_idx]
                    if const_expr(n_dsrd and (idx_ds_read < num_ds_load)):
                        if const_expr(idx_ds_read + n_dsrd > num_ds_load):
                            n_dsrd = num_ds_load - idx_ds_read
                        if const_expr(n_dsrd):
                            rocdl.sched_dsrd(n_dsrd)
                            idx_ds_read += n_dsrd
                    n_vmem = vmem_schedule[mfma_idx]
                    if const_expr(n_vmem and (idx_gmem_load < region_gmem_loads)):
                        if const_expr(idx_gmem_load + n_vmem > region_gmem_loads):
                            n_vmem = region_gmem_loads - idx_gmem_load
                        if const_expr(n_vmem):
                            rocdl.sched_vmem(n_vmem)
                            idx_gmem_load += n_vmem
                    if const_expr(
                        (not use_async_copy)
                        and (idx_ds_write < dswr_tail)
                        and (mfma_idx >= dswr_start)
                    ):
                        rocdl.sched_dswr(1)
                        idx_ds_write += 1
                if const_expr((not use_async_copy) and idx_ds_write < num_a_loads):
                    rocdl.sched_dswr(num_a_loads - idx_ds_write)

            rocdl.sched_barrier(0)

        # ── Pipeline stage (double-buffered B via split fragments) ─
        def mma_kloop(a_stage, cur_frag_B):
            for ki in range_constexpr(k_iters):
                fx.copy(
                    uni_copy,
                    pA_s2r_stages[a_stage][None, None, ki],
                    frag_A_retile[None, None, ki],
                )
                k_coord = ki if (use_mfma_scale_128 or use_mfma_k32) else (None, ki)
                fx.gemm(
                    tiled_mma,
                    frag_C,
                    frag_A[None, None, k_coord],
                    cur_frag_B[None, None, k_coord],
                    frag_C,
                )

        def pipeline_2stage(read_stage, next_k_val=None, read_next=True):
            write_stage = read_stage ^ 1
            a_read = read_stage
            a_write = write_stage
            cur_frag_B = frag_B_stages[read_stage]
            do_next = read_next and next_k_val is not None
            if const_expr(use_async_copy):
                if const_expr(do_next):
                    dma_a_to_lds(next_k_val, a_write)
                    if const_expr(use_cdna4_asyncmark):
                        rocdl.asyncmark()
                    # Keep the A DMA group ahead of the B loads so wait_asyncmark(0) /
                    # vmcnt(num_b_loads) retires only the A DMA and leaves B loads in flight.
                    rocdl.sched_barrier(0)
                    fx.copy(
                        buf_copy,
                        pB_g[None, None, None, k_off + next_k_val],
                        frag_B_retile_stages[write_stage],
                    )
                mma_kloop(a_read, cur_frag_B)
                if const_expr(enable_scheduler):
                    hot_loop_scheduler(a_dma_fenced=do_next)
                if const_expr(do_next):
                    if const_expr(use_cdna4_asyncmark):
                        rocdl.wait_asyncmark(0)
                    else:
                        rocdl.s_waitcnt(vmcnt=min(num_b_loads, 63), lgkmcnt=0)
                gpu.barrier()
                return
            if const_expr(do_next):
                global_k_next = k_off + next_k_val
                fx.copy(buf_copy, pA_g[None, None, None, global_k_next], frag_copy_A)
                fx.copy(
                    buf_copy,
                    pB_g[None, None, None, global_k_next],
                    frag_B_retile_stages[write_stage],
                )
            mma_kloop(a_read, cur_frag_B)
            if const_expr(do_next):
                fx.copy(uni_copy, frag_copy_A, pA_s_stages[a_write][None, None, None])
            if const_expr(enable_scheduler):
                hot_loop_scheduler()
            if const_expr(do_next):
                gpu.barrier()

        # ── Cross-tile A prefetch pipeline (xtile_prefetch > 0) ───────────
        def _flat1(t):
            return fx.make_view(fx.get_iter(t), fx.coalesce(t.layout))

        def _mma1(fa, cur_B, ki, mi, ni):
            # One MFMA: K step ki of the (mi, ni) accumulator tile.
            c = _flat1(frag_C[None, mi, ni])
            fx.gemm(
                tiled_mma, c, _flat1(fa[None, mi, ki]), _flat1(cur_B[None, ni, ki]), c
            )

        def pipeline_xtile(t, read_stage, next_k_val):
            """K tile ``t`` from ``read_stage``; ``next_k_val`` None on the last."""
            write_stage = read_stage ^ 1
            fa, fa_rt = frag_A_x[t % 2], frag_A_x_rt[t % 2]
            fn_rt = frag_A_x_rt[(t + 1) % 2]
            cur_B = frag_B_stages[read_stage]
            do_next = next_k_val is not None
            if const_expr(do_next):
                dma_a_to_lds(next_k_val, write_stage)
                if const_expr(use_cdna4_asyncmark):
                    rocdl.asyncmark()
                rocdl.sched_barrier(0)
                fx.copy(
                    buf_copy,
                    pB_g[None, None, None, k_off + next_k_val],
                    frag_B_retile_stages[write_stage],
                )
            # Rows of K step 0 the previous tile already prefetched are not
            # read again.
            start = xtile_prefetch if t > 0 else 0
            reads = [
                (ki, mi)
                for ki in range_constexpr(k_iters)
                for mi in range_constexpr(m_repeat)
                if ki > 0 or mi >= start
            ]
            for ki, mi in reads:
                fx.copy(
                    uni_copy,
                    pA_s2r_stages[read_stage][None, mi, ki],
                    fa_rt[None, mi, ki],
                )
            order = [
                (ki, mi, ni)
                for ki in range_constexpr(k_iters)
                for mi in range_constexpr(m_repeat)
                for ni in range_constexpr(num_acc_n)
            ]
            split = len(order) - xtile_tail if do_next else len(order)
            for ki, mi, ni in order[:split]:
                _mma1(fa, cur_B, ki, mi, ni)
            if const_expr(enable_scheduler):
                # Spread this tile's remaining A reads and the next tile's B
                # loads over the MFMAs ahead of the fence.
                n_rd = len(reads) * 2
                n_vm = num_b_loads if do_next else 0
                rd_pre = min(2, n_rd)
                if const_expr(rd_pre):
                    rocdl.sched_dsrd(rd_pre)
                rd_s = build_scheduler(n_rd - rd_pre, split)
                vm_s = build_scheduler(n_vm, split)
                for i in range_constexpr(split):
                    rocdl.sched_mfma(1)
                    if const_expr(rd_s[i]):
                        rocdl.sched_dsrd(rd_s[i])
                    if const_expr(vm_s[i]):
                        rocdl.sched_vmem(vm_s[i])
                rocdl.sched_barrier(0)
            if const_expr(do_next):
                # Drain the A DMA issued before B loads and this wave's LDS reads of
                # read_stage before the barrier lets a DMA overwrite it.
                if const_expr(use_cdna4_asyncmark):
                    rocdl.wait_asyncmark(0)
                    rocdl.s_waitcnt(lgkmcnt=0)
                else:
                    rocdl.s_waitcnt(vmcnt=min(num_b_loads, 63), lgkmcnt=0)
                gpu.barrier()
                for mi in range_constexpr(xtile_prefetch):
                    fx.copy(
                        uni_copy,
                        pA_s2r_stages[write_stage][None, mi, 0],
                        fn_rt[None, mi, 0],
                    )
                for ki, mi, ni in order[split:]:
                    _mma1(fa, cur_B, ki, mi, ni)
                if const_expr(enable_scheduler):
                    # The next tile's prefix reads go out under the tail MFMAs.
                    rocdl.sched_dsrd(xtile_prefetch * 2)
                    rocdl.sched_mfma(len(order) - split)
                    rocdl.sched_barrier(0)

        # ── Prologue ──────────────────────────────────────────────
        acc_zero = (
            fx.full(acc_size, 0, Int32)
            if const_expr(is_int8)
            else fx.full(acc_size, 0.0, Float32)
        )
        if const_expr(use_async_copy):
            dma_a_to_lds(fx.Int32(0), 0)
            if const_expr(use_cdna4_asyncmark):
                rocdl.asyncmark()
                rocdl.sched_barrier(0)
            fx.copy(buf_copy, pB_g[None, None, None, k_off], frag_B_retile_stages[0])
            frag_C.store(acc_zero)
            if const_expr(use_cdna4_asyncmark):
                rocdl.wait_asyncmark(0)
            else:
                rocdl.s_waitcnt(vmcnt=min(num_b_loads, 63), lgkmcnt=0)
            gpu.barrier()
        else:
            fx.copy(buf_copy, pA_g[None, None, None, k_off], frag_copy_A)
            fx.copy(buf_copy, pB_g[None, None, None, k_off], frag_B_retile_stages[0])
            frag_C.store(acc_zero)
            fx.copy(uni_copy, frag_copy_A, pA_s_stages[0][None, None, None])
            gpu.barrier()
        rocdl.sched_barrier(0)

        # ── Main tile loop ────────────────────────────────────────────
        if const_expr(lds_stage == 1 and num_tiles > 1):
            frag_Bc = frag_B_stages[0]
            frag_Bc_retile = frag_B_retile_stages[0]
            for iv, state in range(0, num_tiles - 1, 1, init=[frag_C.load()]):
                frag_C.store(state[0])
                k_next = fx.Int32(iv + 1)
                mma_kloop(0, frag_Bc)
                if const_expr(not use_async_copy):
                    fx.copy(
                        buf_copy, pA_g[None, None, None, k_off + k_next], frag_copy_A
                    )
                fx.copy(
                    buf_copy,
                    pB_g[None, None, None, k_off + k_next],
                    frag_Bc_retile,
                )
                gpu.barrier()  # single buffer: all reads done before overwrite
                if const_expr(use_async_copy):
                    dma_a_to_lds(k_next, 0)
                    if const_expr(use_cdna4_asyncmark):
                        rocdl.asyncmark()
                else:
                    fx.copy(uni_copy, frag_copy_A, pA_s_stages[0][None, None, None])
                if const_expr(enable_scheduler):
                    hot_loop_scheduler()
                if const_expr(use_async_copy):
                    if const_expr(use_cdna4_asyncmark):
                        rocdl.wait_asyncmark(0)
                    else:
                        rocdl.s_waitcnt(vmcnt=min(num_b_loads, 63), lgkmcnt=0)
                gpu.barrier()
                results = yield [frag_C.load()]
            frag_C.store(results)
        elif const_expr(use_xtile_prefetch):
            # The last tile runs in the final MMA stage below.
            for t in range_constexpr(num_tiles - 1):
                pipeline_xtile(t, t % 2, fx.Int32(t + 1))
        elif const_expr(lds_stage == 2):
            # 2-tile/iter ping-pong: middle loop runs 2 tiles/iter
            is_odd_tiles = (num_tiles % 2) == 1
            tail = 1 if is_odd_tiles else 2
            loop_end = (num_tiles - tail) // 2

            def two_tiles(k_base):
                pipeline_2stage(read_stage=0, next_k_val=k_base + fx.Int32(1))
                pipeline_2stage(read_stage=1, next_k_val=k_base + fx.Int32(2))

            if const_expr(loop_end > 0 and use_async_copy):
                for iv in range(0, loop_end, 1):
                    two_tiles(fx.Int32(iv * 2))
            elif const_expr(loop_end > 0):
                for iv, state in range(0, loop_end, 1, init=[frag_C.load()]):
                    frag_C.store(state[0])
                    two_tiles(fx.Int32(iv * 2))
                    results = yield [frag_C.load()]
                frag_C.store(results)
            k_tail0 = num_tiles - tail  # first tile handled by the peeled tail
            for j in range_constexpr(tail - 1):
                pipeline_2stage(
                    read_stage=(k_tail0 + j) % 2, next_k_val=fx.Int32(k_tail0 + j + 1)
                )

        # ── Epilogue-operand preloads (scale_a / scale_b / bias) ─────────
        bx_m = bid_x * tile_m
        by_n = bid_y * tile_n
        wave_id = gpu.thread_id("x") // 64
        lane_id = gpu.thread_id("x") % 64
        lane_div_16 = lane_id // 16
        lane_mod_16 = lane_id % 16

        def _epi_tiles(arg, tile_elems, *, max_size=True, num_records_bytes=None):
            # buffer-resource view of a 1D epilogue operand, split into `tile_elems`
            # tiles so the tile index == element_offset // tile_elems (BufferCopy
            # soffset is an element count). OOB-clamped by the descriptor.
            view = fx.rocdl.make_buffer_tensor(
                arg, max_size=max_size, num_records_bytes=num_records_bytes
            )
            return fx.logical_divide(view, fx.make_layout(tile_elems, 1))

        def _epi_read1(tiles, idx, elem_ty, atom):
            r = fx.make_rmem_tensor(fx.make_layout(1, 1), elem_ty)
            fx.copy(atom, fx.slice(tiles, (None, fx.Int32(idx))), r)
            return fx.memref_load_vec(r)[0]

        def load_epi_operands():
            s_a = s_b = bias = None
            if const_expr(is_8bit):
                # Per-row(scale_a) × per-col(scale_b) scaling, applied in the epilogue.
                if const_expr(n_ragged):
                    sb_tiles = _epi_tiles(
                        arg_scale_b,
                        1,
                        max_size=False,
                        num_records_bytes=N * 4,
                    )
                else:
                    sb_tiles = _epi_tiles(arg_scale_b, 1)
                sb_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(0), fx.Float32)
                s_b = [
                    _epi_read1(
                        sb_tiles,
                        by_n + (ni * num_waves + wave_id) * 16 + lane_mod_16,
                        fx.Float32,
                        sb_atom,
                    )
                    for ni in range_constexpr(num_acc_n)
                ]
                # scale_a: real byte bounds (runtime i32_m) so OOB rows clamp to 0.
                # dwordx4 (128b) load; the element base is a multiple of 4, so the
                # tile index (1 tile == 4 f32) is base // 4.
                sa_tiles = _epi_tiles(
                    arg_scale_a,
                    4,
                    max_size=False,
                    num_records_bytes=fx.Int64(i32_m) * 4,
                )
                sa_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.Float32)
                s_a = []
                for mi in range_constexpr(m_repeat):
                    r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32)
                    idx = fx.Int32(bx_m + mi * 16 + lane_div_16 * 4) // 4
                    fx.copy(sa_atom, fx.slice(sa_tiles, (None, idx)), r)
                    s_a.append(fx.memref_load_vec(r).bitcast(fx.Float32))
            if const_expr(_has_bias):
                # Per-column bias (out_dtype), one scalar per N-block, shared across rows.
                bias_elem_ty = fx.BFloat16 if out_dtype == "bf16" else fx.Float16
                if const_expr(n_ragged):
                    bias_tiles = _epi_tiles(
                        arg_bias,
                        1,
                        max_size=False,
                        num_records_bytes=N * 2,
                    )
                else:
                    bias_tiles = _epi_tiles(arg_bias, 1)
                bias_atom = fx.make_copy_atom(fx.rocdl.BufferCopy16b(0), bias_elem_ty)
                bias = [
                    fx.Float32(
                        _epi_read1(
                            bias_tiles,
                            by_n + (ni * num_waves + wave_id) * 16 + lane_mod_16,
                            bias_elem_ty,
                            bias_atom,
                        )
                    )
                    for ni in range_constexpr(num_acc_n)
                ]
            return s_a, s_b, bias

        overlap_epi_load = (
            acc_size <= 64
        )  # small enough accumulator to keep operands live over the MMA
        s_a_vals = s_b_vals = bias_vals = None
        if const_expr(overlap_epi_load):
            s_a_vals, s_b_vals, bias_vals = load_epi_operands()

        # Final MMA stage — overlaps the epilogue-operand loads when issued above.
        if const_expr(lds_stage == 1):
            mma_kloop(0, frag_B_stages[0])
        elif const_expr(use_xtile_prefetch):
            pipeline_xtile(num_tiles - 1, (num_tiles - 1) % 2, None)
        else:
            pipeline_2stage(read_stage=(num_tiles - 1) % 2, read_next=False)

        # ── Epilogue ─────────────────────────────────────────────
        def apply_activation(val_s):
            # ReLU/SiLU/GeLU : maximumf for relu; exp+rcp for silu;
            # tanh-approx gelu expanded through a non-positive exponent (no overflow).
            if const_expr(_has_relu):
                return fx.Float32(val_s).maximumf(fx.Float32(0.0))
            if const_expr(_has_silu):
                exp_neg = math.exp(val_s * fx.Float32(-1.0))
                return val_s * (fx.Float32(1.0) / (fx.Float32(1.0) + exp_neg))
            if const_expr(_has_gelu):
                half_f32 = fx.Float32(0.5)
                one_f32 = fx.Float32(1.0)
                zero_f32 = fx.Float32(0.0)
                two_f32 = fx.Float32(2.0)
                x3 = val_s * val_s * val_s
                y = fx.Float32(0.7978845608) * (val_s + fx.Float32(0.044715) * x3)
                abs_y = fx.Float32(y).maximumf(zero_f32 - y)
                e_neg2abs = math.exp(fx.Float32(-2.0) * abs_y)
                denom = one_f32 + e_neg2abs
                numerator = (y > zero_f32).select(two_f32, two_f32 * e_neg2abs)
                return half_f32 * val_s * (numerator * (one_f32 / denom))
            return val_s

        if const_expr(use_lds_cshuffle):
            if const_expr((is_8bit or _has_epilogue) and not overlap_epi_load):
                s_a_vals, s_b_vals, bias_vals = load_epi_operands()
            acc_vec = Vec(frag_C.load())
            sC_ptr = fx.recast_iter(out_elem_cls, lds.a0.ptr)
            sC_buf = fx.make_view(sC_ptr, fx.make_layout(c_m_group * 16 * tile_n, 1))
            sC_read_atom = fx.make_copy_atom(fx.UniversalCopy128b(), out_elem_cls)
            buf_store_128b_nt = fx.make_copy_atom(
                fx.rocdl.BufferCopy128b(cache_modifier=2), out_elem_cls
            )
            gC_flat = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(
                    fx.Tensor(
                        fx.make_view(
                            fx.get_iter(arg_c), fx.make_layout(PRESHUFFLE_M_MAX * N, 1)
                        )
                    ),
                    max_size=False,
                    num_records_bytes=fx.Int64(i32_m) * fx.Int64(N) * 2,
                ),
                fx.make_layout(c_shuf_vec, 1),
            )
            vecs_per_row = tile_n // c_shuf_vec
            c_store_iters = (c_m_group * 16 * vecs_per_row) // total_threads
            gpu.barrier()

            for mg in range_constexpr(m_repeat // c_m_group):
                if const_expr(mg > 0):
                    gpu.barrier()
                mi_base = mg * c_m_group
                for mi_loc in range_constexpr(c_m_group):
                    mi = mi_base + mi_loc
                    for ni in range_constexpr(num_acc_n):
                        col = (ni * num_waves + wave_id) * 16 + lane_mod_16
                        for ii in range_constexpr(4):
                            p = ni * (m_repeat * 4) + mi * 4 + ii
                            val = acc_vec[p]
                            if const_expr(is_int8):
                                val = val.to(Float32)
                            if const_expr(is_8bit):
                                val_s = (val * s_a_vals[mi][ii]) * s_b_vals[ni]
                            else:
                                val_s = val
                            if const_expr(_has_bias):
                                val_s = val_s + bias_vals[ni]
                            val_s = apply_activation(val_s)
                            r_loc = mi_loc * 16 + lane_div_16 * 4 + ii
                            col_swz = col ^ (((r_loc // 4) % 4) * c_shuf_vec)
                            sC_buf[r_loc * tile_n + col_swz] = val_s.to(out_elem_cls)
                gpu.barrier()
                for it in range_constexpr(c_store_iters):
                    vec_idx = it * total_threads + tid
                    r_loc = vec_idx // vecs_per_row
                    c_chunk = vec_idx % vecs_per_row
                    c_chunk_swz = c_chunk ^ ((r_loc // 4) % 4)
                    lds_vec_view = fx.make_view(
                        sC_ptr + (r_loc * tile_n + c_chunk_swz * c_shuf_vec),
                        fx.make_layout(c_shuf_vec, 1),
                    )
                    rmem_c = fx.make_rmem_tensor(c_shuf_vec, out_elem_cls)
                    fx.copy(sC_read_atom, lds_vec_view, rmem_c)
                    g_row = bx_m + mi_base * 16 + r_loc
                    g_col = by_n + c_chunk * c_shuf_vec
                    g_vec_idx = (g_row * N + g_col) // c_shuf_vec
                    fx.copy(
                        buf_store_128b_nt, rmem_c, gC_flat[None, fx.Int32(g_vec_idx)]
                    )
        else:
            if const_expr(not is_8bit and not _has_epilogue):
                frag_C_out.store(Vec(frag_C.load()).to(out_elem_cls))
            else:
                if const_expr(not overlap_epi_load):
                    s_a_vals, s_b_vals, bias_vals = load_epi_operands()

                acc_vec = Vec(frag_C.load())
                out_elems = []
                for p in range_constexpr(acc_size):
                    ni = p // (m_repeat * 4)
                    mi = (p // 4) % m_repeat
                    ii = p % 4
                    val = acc_vec[p]
                    if const_expr(is_int8):
                        val = val.to(Float32)
                    if const_expr(is_8bit):
                        val_s = (val * s_a_vals[mi][ii]) * s_b_vals[ni]
                    else:
                        val_s = val
                    if const_expr(_has_bias):
                        val_s = val_s + bias_vals[ni]
                    val_s = apply_activation(val_s)
                    out_elems.append(val_s.to(out_elem_cls))

                out_vec = fx.Vector.from_elements(out_elems, out_elem_cls)
                frag_C_out.store(out_vec)

            if const_expr(n_ragged):
                # pC_g uses a padded-N tile layout to form the accumulator fragment,
                # but the real output is row-major with runtime stride i32_n. Store
                # each lane explicitly and redirect tail columns to the descriptor's
                # one-past-end element so the hardware drops them.
                c_tiles = _epi_tiles(
                    arg_out,
                    1,
                    max_size=False,
                    num_records_bytes=(
                        fx.Int64(i32_m) * fx.Int64(i32_n) * fx.Int64(out_elem_bytes)
                    ),
                )
                scalar_out = fx.make_rmem_tensor(fx.make_layout(1, 1), out_elem_cls)
                scalar_atom = fx.make_copy_atom(
                    (
                        fx.rocdl.BufferCopy32b(out_cpol)
                        if split_k > 1
                        else fx.rocdl.BufferCopy16b(out_cpol)
                    ),
                    out_elem_cls,
                )
                final_values = Vec(frag_C_out.load())
                oob = i32_m * i32_n
                for p in range_constexpr(acc_size):
                    ni = p // (m_repeat * 4)
                    mi = (p // 4) % m_repeat
                    ii = p % 4
                    row = bx_m + mi * 16 + lane_div_16 * 4 + ii
                    col = by_n + (ni * num_waves + wave_id) * 16 + lane_mod_16
                    c_index = fx.Int32(row * i32_n + col)
                    in_bounds = (row < i32_m) & (col < i32_n)
                    safe_index = in_bounds.select(c_index, oob)
                    fx.memref_store_vec(
                        fx.full(1, final_values[p], out_elem_cls), scalar_out
                    )
                    fx.copy(
                        scalar_atom,
                        scalar_out,
                        fx.slice(c_tiles, (None, safe_index)),
                    )
            else:
                fx.copy(buf_copy_out, frag_C_retile, pC_g)
        if const_expr(split_k > 1):
            # The store carries sc0|sc1, so waiting on it is the whole release.
            rocdl.s_waitcnt(0)
            gpu.barrier()
            splitk_reduce_epilogue(
                arg_c,
                fx.Tensor(
                    fx.make_view(
                        fx.get_iter(arg_out),
                        fx.make_layout((PRESHUFFLE_M_MAX, N), (N, 1)),
                    )
                ),
                arg_semaphore,
                lds.split_flag.ptr,
                tile_m,
                tile_n,
                total_threads,
                final_out_elem_cls,
                tid,
                bid_x,
                bid_y,
                i32_m,
                N,
                split_k,
            )

    # ── Host launcher ─────────────────────────────────────────────
    @flyc.jit
    def launch_gemm(
        arg_c: fx.Tensor,
        arg_out: fx.Tensor,
        arg_semaphore: fx.Tensor,
        arg_a: fx.Tensor,
        arg_b: fx.Tensor,
        arg_scale_a: fx.Tensor,
        arg_scale_b: fx.Tensor,
        arg_bias: fx.Tensor,
        i32_m: fx.Int32,
        i32_n: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()

        # MMA atom — layout_elem carries the dtype (Float16/BFloat16/Float8E4M3FN/etc)
        if const_expr(use_mfma_k32):
            mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, layout_elem))
            k_perm = fx.make_layout((8, 4), (1, 8))
        elif const_expr(is_f16_or_bf16):
            mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 16, layout_elem))
            k_perm = fx.make_layout((4, 4, 2), (1, 8, 4))
        elif const_expr(is_int8):
            mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, layout_elem, Int32))
            k_perm = fx.make_layout((8, 4, 2), (1, 16, 8))
        else:
            # fp8: narrow atom here; the scale (16x16x128) tiled_mma is rebuilt in-kernel
            mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, layout_elem))
            k_perm = fx.make_layout((8, 4, 2), (1, 16, 8))

        if const_expr(is_two_wave):
            wave_layout = fx.make_layout((1, 2, 1), (0, 1, 0))
        else:
            wave_layout = fx.make_layout((1, 4, 1), (0, 1, 0))
        tiled_mma = fx.make_tiled_mma(
            mma_atom, wave_layout, fx.make_tile(None, None, k_perm)
        )

        # G2S tiled copy
        val_per_thr = a_load_bytes // elem_bytes
        thrs_k = tile_k // val_per_thr
        thrs_m = total_threads // thrs_k
        tiled_copy_g2s = fx.make_tiled_copy(
            fx.make_copy_atom(fx.UniversalCopy128b(), layout_elem),
            fx.make_layout(
                ((thrs_k, thrs_m), (1, val_per_thr)),
                ((thrs_m * val_per_thr, 1), (1, thrs_m)),
            ),
            fx.make_tile(thrs_m, tile_k),
        )

        # Preshuffle B layout (2D hierarchical)
        kp_bytes = 16
        kp_elems = kp_bytes if elem_bytes == 1 else kp_bytes // elem_bytes
        k_bytes_b = K * elem_bytes
        n0 = n_padded // 16
        k0 = k_bytes_b // 64
        s_nlane = kp_elems
        s_klane = 16 * s_nlane
        s_k0 = 4 * s_klane
        s_n0 = k0 * s_k0
        preshuffle_B = fx.Tensor(
            fx.make_view(
                fx.get_iter(arg_b),
                fx.make_layout(
                    ((16, n0), (kp_elems, 4, k0)), ((s_nlane, s_n0), (1, s_klane, s_k0))
                ),
            )
        )

        # Reshape A and C to 2D
        M_max = PRESHUFFLE_M_MAX
        arg_a_2d = fx.Tensor(
            fx.make_view(fx.get_iter(arg_a), fx.make_layout((M_max, K), (K, 1)))
        )
        arg_c_2d = fx.Tensor(
            fx.make_view(
                fx.get_iter(arg_c),
                fx.make_layout((M_max, n_padded), (n_padded, 1)),
            )
        )

        gx = (i32_m + (tile_m - 1)) // tile_m
        gy = (
            (i32_n + (tile_n - 1)) // tile_n
            if const_expr(n_ragged)
            else i32_n // tile_n
        )

        kernel_gemm(
            arg_c_2d,
            arg_out,
            arg_semaphore,
            arg_a_2d,
            preshuffle_B,
            arg_scale_a,
            arg_scale_b,
            arg_bias,
            i32_m,
            i32_n,
            tiled_mma,
            tiled_copy_g2s,
            value_attrs={"rocdl.waves_per_eu": waves_per_eu},
        ).launch(
            grid=(gx, gy, split_k),
            block=(total_threads, 1, 1),
            stream=stream,
        )

    if const_expr(is_f16_or_bf16 and num_acc_n <= 2):
        launch_gemm.compile_hints["llvm_options"] = {"enable-post-misched": False}

    # After the f16 assignment above: that one replaces llvm_options outright.
    set_slp_vectorize_once_used(launch_gemm, False)
    return launch_gemm
