# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Preshuffle GEMM (layout API): f16/bf16/fp8/int8, ping-pong scf.for loop with scheduler hints."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.kernel_function import CompilationContext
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
from .preshuffle_gemm_support import (
    async_a_copy_is_partial,
    async_copy_supported_on_arch,
)
from .splitk_epilogue import CPOL_COHERENT, splitk_reduce_epilogue

# K elements covered by one blockscale scale value.
BLOCKSCALE_K = 128

# (dsrd_preload, dvmem_preload) per (tile_m, tile_n, tile_k).
_TILE_PRELOAD_TABLE = {
    # ── 2-wave tile_n = 32 ──
    (16, 32, 512): (4, 4),
    (16, 32, 1024): (4, 4),
    (32, 32, 512): (4, 4),
    (32, 32, 1024): (4, 4),
    # ── tile_m = 16 ──
    (16, 16, 256): (4, 8),
    (16, 16, 512): (8, 16),
    (16, 32, 256): (4, 6),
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
    lds_stage: int = 2,
    split_k: int = 1,
    scale_mode: str = "epilogue",
    x_scale_scalar: bool = False,
    w_scale_scalar: bool = False,
):
    """Compile preshuffle GEMM (fp8/int8/fp16/bf16).
    Signature: fn(C, out, semaphore, A, B, scale_a, scale_b, bias, M, N, stream).
    x_scale_scalar / w_scale_scalar select a broadcast one-element scale_a /
    scale_b in epilogue scale mode; scale tensors have dynamic layouts, so the
    kernel cannot infer this from their extent.
    For split_k > 1, C is an fp32 partial workspace and the last arriving split
    performs the reduction and final conversion inside the same kernel launch.
    """
    if in_dtype not in ("fp8", "int8", "fp16", "bf16"):
        raise ValueError(f"in_dtype must be fp8/int8/fp16/bf16, got {in_dtype!r}")
    if split_k < 1:
        raise ValueError(f"split_k must be positive; got split_k={split_k}")
    if tile_n not in (16, 32) and (tile_n < 64 or tile_n % 64 != 0):
        raise ValueError(
            f"tile_n must be 16, 32, or a positive multiple of 64; got tile_n={tile_n}"
        )
    if tile_k <= 0 or K % tile_k != 0:
        raise ValueError(
            "tile_k must be a positive divisor of K; "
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
    n_padded = ((N + tile_n - 1) // tile_n) * tile_n
    n_ragged = n_padded != N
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
    if scale_mode not in ("epilogue", "blockscale"):
        raise ValueError(f"scale_mode must be epilogue/blockscale, got {scale_mode!r}")
    is_blockscale = scale_mode == "blockscale"
    if is_blockscale and (
        not is_fp8 or not (is_gfx942 or is_gfx950) or tile_k % BLOCKSCALE_K != 0
    ):
        raise ValueError(
            "blockscale requires FP8 inputs, gfx942 or gfx950, "
            "and tile_k divisible by 128"
        )
    scale_k = K // BLOCKSCALE_K
    blocks_per_tile = tile_k // BLOCKSCALE_K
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
    num_k_tiles = K // tile_k
    num_tiles = (num_k_tiles + split_k - 1) // split_k
    is_ragged = num_k_tiles % split_k != 0
    m_repeat = tile_m // 16
    # tile_n < 64 needs fewer waves so num_acc_n stays >= 1; clamp at 4 to keep
    # large tiles at the historical 256-thread block.
    num_waves = 4 if tile_n >= 64 else tile_n // 16
    n_per_wave = tile_n // num_waves
    num_acc_n = n_per_wave // 16
    if num_acc_n * num_waves * 16 != tile_n:
        raise ValueError(
            f"tile_n={tile_n} is not fully covered by the MMA loop "
            f"({num_acc_n * num_waves * 16} columns)"
        )
    acc_size = m_repeat * num_acc_n * 4

    total_threads = num_waves * 64
    a_load_bytes = 16
    bytes_per_thread_a = (tile_m * tile_k * elem_bytes) // total_threads
    num_a_loads = bytes_per_thread_a // a_load_bytes
    num_b_loads = (tile_n * tile_k * elem_bytes) // total_threads // 16
    # Async copy issues only whole 16-byte-per-thread rounds; a remainder leaves A unwritten.
    if use_async_copy and async_a_copy_is_partial(tile_m, tile_n, tile_k, elem_bytes):
        raise ValueError(
            f"use_async_copy requires tile_m*tile_k*elem_bytes to be a multiple of "
            f"{total_threads * a_load_bytes} (threads*{a_load_bytes}B); got "
            f"tile_m={tile_m}, tile_n={tile_n}, tile_k={tile_k}, "
            f"A bytes={tile_m * tile_k * elem_bytes}. Use use_async_copy=0."
        )
    if use_async_copy and not async_copy_supported_on_arch(gpu_arch):
        raise ValueError(
            "use_async_copy=1 requires 128-bit LDS-direct loads available only on gfx950; "
            "use use_async_copy=0."
        )
    num_ds_load = (tile_m * tile_k * elem_bytes) // 64 // 16  # A LDS reads per wave
    num_gmem_loads = num_a_loads + num_b_loads
    if is_8bit and is_gfx950:
        dsrd_preload, dvmem_preload = _get_preload(tile_m, tile_n, tile_k)
    else:
        dsrd_preload, dvmem_preload = (0, 0)

    a_lds_elems = tile_m * tile_k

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
            )
            bid_x, bid_y = Int32(_bx), Int32(_by)

        if const_expr(use_mfma_scale_128):
            _scale_atom = fx.make_mma_atom(
                fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, layout_elem)
            )
            tiled_mma = fx.make_tiled_mma(
                _scale_atom,
                fx.make_layout((1, num_waves, 1), (0, 1, 0)),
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
        frag_A_retile = thr_s2r.retile(frag_A)
        frag_B_retile_stages = [thr_g2r_B.retile(b) for b in frag_B_stages]
        out_cpol = CPOL_COHERENT if split_k > 1 else 0
        copy_op = fx.rocdl.BufferCopy32b if split_k > 1 else fx.rocdl.BufferCopy16b
        buf_copy_out = fx.make_copy_atom(copy_op(out_cpol), out_elem_cls)
        thr_r2g_C = fx.make_tiled_copy_C(buf_copy_out, tiled_mma).get_slice(tid)
        pC_g = thr_r2g_C.partition_S(tC)
        frag_C_out = fx.make_fragment_like(frag_C, out_elem_cls.ir_type)
        frag_C_retile = thr_r2g_C.retile(frag_C_out)

        # ── Async gmem->LDS DMA (buffer_load_lds) for the A tile ──
        if const_expr(use_async_copy):
            dma_atom = fx.make_copy_atom(fx.rocdl.BufferCopyLDS128b(), 128)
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
                    if const_expr(is_ragged):
                        # A padded K tile must not read the next row (which may be NaN).
                        gmem_byte = (fx.Int32(k_off + k_tile_val) < num_k_tiles).select(
                            fx.Int32(gmem_byte), fx.Int32(i32_m * K * elem_bytes)
                        )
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

        def zero_padding(fragment, k_global):
            if const_expr(is_ragged):
                bits = Vec(fragment.load()).bitcast(fx.Int32)
                keep = (fx.Int32(k_global) < num_k_tiles).select(
                    fx.Int32(-1), fx.Int32(0)
                )
                fragment.store(
                    (bits & Vec.filled(bits.shape, keep, fx.Int32)).bitcast(layout_elem)
                )

        def load_A(k_global):
            safe_k = k_global
            if const_expr(is_ragged):
                safe_k = (fx.Int32(k_global) < num_k_tiles).select(
                    fx.Int32(k_global), fx.Int32(0)
                )
            fx.copy(buf_copy, pA_g[None, None, None, safe_k], frag_copy_A)
            zero_padding(frag_copy_A, k_global)

        @flyc.jit
        def copy_A_round(src, dst, row):
            if row < fx.Int32(tile_m):
                fx.copy(uni_copy, src, dst)

        def store_A(stage):
            if const_expr(
                (tile_m * tile_k * elem_bytes) % (total_threads * a_load_bytes) == 0
            ):
                fx.copy(uni_copy, frag_copy_A, pA_s_stages[stage][None, None, None])
            else:
                # Partial copy rounds must not overwrite the neighbouring LDS stage.
                thrs_k = tile_k * elem_bytes // a_load_bytes
                thrs_m = total_threads // thrs_k
                for i in range_constexpr((tile_m + thrs_m - 1) // thrs_m):
                    src = frag_copy_A[None, i, None]
                    dst = pA_s_stages[stage][None, i, None]
                    if const_expr((i + 1) * thrs_m <= tile_m):
                        fx.copy(uni_copy, src, dst)
                    else:
                        row = fx.Int32(tid) // fx.Int32(thrs_k) + fx.Int32(i * thrs_m)
                        copy_A_round(src, dst, row)

        def load_B(stage, k_global):
            safe_k = k_global
            if const_expr(is_ragged):
                # Clamp before loading: preshuffle groups otherwise wrap into neighbouring data.
                safe_k = (fx.Int32(k_global) < num_k_tiles).select(
                    fx.Int32(k_global), fx.Int32(0)
                )
            fx.copy(
                buf_copy, pB_g[None, None, None, safe_k], frag_B_retile_stages[stage]
            )
            zero_padding(frag_B_stages[stage], k_global)

        def _epi_read1(tiles, idx, elem_ty, atom):
            r = fx.make_rmem_tensor(fx.make_layout(1, 1), elem_ty)
            fx.copy(atom, fx.slice(tiles, (None, fx.Int32(idx))), r)
            return fx.memref_load_vec(r)[0]

        if const_expr(is_blockscale):
            frag_blk = thr_mma.make_fragment_C(tC)
            bs_rows = thr_mma.partition_C(
                fx.make_view(0, fx.make_layout((tile_m, tile_n), (1, 0)))
            )
            bs_cols = thr_mma.partition_C(
                fx.make_view(0, fx.make_layout((tile_m, tile_n), (0, 1)))
            )
            bs_a_elems = fx.Int32(i32_m) * scale_k
            bs_b_elems = ((N + BLOCKSCALE_K - 1) // BLOCKSCALE_K) * scale_k
            bs_a = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(
                    arg_scale_a,
                    max_size=False,
                    num_records_bytes=fx.Int64(i32_m) * fx.Int64(scale_k * 4),
                ),
                fx.make_layout(1, 1),
            )
            bs_b = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(
                    arg_scale_b, max_size=False, num_records_bytes=bs_b_elems * 4
                ),
                fx.make_layout(1, 1),
            )
            bs_copy = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)

            def block_scale_vec(kb):
                safe_kb = kb
                if const_expr(is_ragged):
                    safe_kb = (kb < scale_k).select(kb, fx.Int32(0))
                elems = []
                coord_order = fx.make_ordered_layout(bs_rows.shape, 0)
                for p in range_constexpr(acc_size):
                    coord = fx.idx2crd(p, coord_order)
                    row = bid_x * tile_m + fx.Int32(
                        fx.get_scalar(fx.get_iter(bs_rows))
                        + fx.get_scalar(fx.crd2idx(coord, bs_rows.layout))
                    )
                    col = bid_y * tile_n + fx.Int32(
                        fx.get_scalar(fx.get_iter(bs_cols))
                        + fx.get_scalar(fx.crd2idx(coord, bs_cols.layout))
                    )
                    # Each K block starts at kb*M, including ragged M.
                    a_idx = safe_kb * i32_m + row
                    a_idx = (row < i32_m).select(a_idx, bs_a_elems)
                    b_idx = (col // BLOCKSCALE_K) * scale_k + safe_kb
                    b_idx = (col < N).select(b_idx, fx.Int32(bs_b_elems))
                    scale = _epi_read1(bs_a, a_idx, fx.Float32, bs_copy) * _epi_read1(
                        bs_b, b_idx, fx.Float32, bs_copy
                    )
                    if const_expr(is_ragged):
                        scale = (kb < scale_k).select(scale, fx.Float32(0.0))
                    elems.append(scale)
                return Vec.from_elements(elems, fx.Float32)

        # ── Pipeline stage (double-buffered B via split fragments) ─
        def mma_kloop(a_stage, cur_frag_B, k_tile=None):
            for ki in range_constexpr(k_iters):
                fx.copy(
                    uni_copy,
                    pA_s2r_stages[a_stage][None, None, ki],
                    frag_A_retile[None, None, ki],
                )
                k_coord = ki if (use_mfma_scale_128 or use_mfma_k32) else (None, ki)
                if const_expr(is_blockscale and is_gfx942):
                    # Two K64 steps share one per-128-K scale block.
                    if const_expr(ki % 2 == 0):
                        frag_blk.store(acc_zero)
                    fx.gemm(
                        tiled_mma,
                        frag_blk,
                        frag_A[None, None, k_coord],
                        cur_frag_B[None, None, k_coord],
                        frag_blk,
                    )
                    if const_expr(ki % 2 == 1):
                        sc = block_scale_vec(
                            k_tile * fx.Int32(blocks_per_tile) + fx.Int32(ki // 2)
                        )
                        frag_C.store(math.fma(frag_blk.load(), sc, frag_C.load()))
                elif const_expr(is_blockscale):
                    sc = block_scale_vec(
                        k_tile * fx.Int32(blocks_per_tile) + fx.Int32(ki)
                    )
                    frag_blk.store(acc_zero)
                    fx.gemm(
                        tiled_mma,
                        frag_blk,
                        frag_A[None, None, k_coord],
                        cur_frag_B[None, None, k_coord],
                        frag_blk,
                    )
                    frag_C.store(math.fma(frag_blk.load(), sc, frag_C.load()))
                else:
                    fx.gemm(
                        tiled_mma,
                        frag_C,
                        frag_A[None, None, k_coord],
                        cur_frag_B[None, None, k_coord],
                        frag_C,
                    )

        def pipeline_2stage(read_stage, next_k_val=None, read_next=True, k_tile=None):
            write_stage = read_stage ^ 1
            a_read = read_stage
            a_write = write_stage
            cur_frag_B = frag_B_stages[read_stage]
            do_next = read_next and next_k_val is not None
            if const_expr(use_async_copy):
                if const_expr(do_next):
                    dma_a_to_lds(next_k_val, a_write)
                    # The s_waitcnt(num_b_loads) below relies on the A DMA issuing before
                    # the B loads; without this fence the scheduler hoists B above the DMA
                    # and the wait degrades to vmcnt(0). Ported from FlyDSL #1431.
                    rocdl.sched_barrier(0)
                    load_B(write_stage, k_off + next_k_val)
                mma_kloop(a_read, cur_frag_B, k_tile)
                if const_expr(enable_scheduler):
                    hot_loop_scheduler(a_dma_fenced=do_next)
                if const_expr(do_next):
                    rocdl.s_waitcnt(num_b_loads)
                gpu.barrier()
                return
            if const_expr(do_next):
                global_k_next = k_off + next_k_val
                load_A(global_k_next)
                load_B(write_stage, global_k_next)
            mma_kloop(a_read, cur_frag_B, k_tile)
            if const_expr(do_next):
                store_A(a_write)
            if const_expr(enable_scheduler):
                hot_loop_scheduler()
            if const_expr(do_next):
                gpu.barrier()

        # ── Prologue ──────────────────────────────────────────────
        acc_zero = (
            fx.full(acc_size, 0, Int32)
            if const_expr(is_int8)
            else fx.full(acc_size, 0.0, Float32)
        )
        if const_expr(use_async_copy):
            dma_a_to_lds(fx.Int32(0), 0)
            load_B(0, k_off)
            frag_C.store(acc_zero)
            rocdl.s_waitcnt(num_b_loads)
            gpu.barrier()
        else:
            load_A(k_off)
            load_B(0, k_off)
            frag_C.store(acc_zero)
            store_A(0)
            gpu.barrier()
        rocdl.sched_barrier(0)

        # ── Main tile loop ────────────────────────────────────────────
        if const_expr(lds_stage == 1 and num_tiles > 1):
            frag_Bc = frag_B_stages[0]
            for iv, state in range(0, num_tiles - 1, 1, init=[frag_C.load()]):
                frag_C.store(state[0])
                k_next = fx.Int32(iv + 1)
                mma_kloop(0, frag_Bc, k_off + fx.Int32(iv))
                if const_expr(not use_async_copy):
                    load_A(k_off + k_next)
                load_B(0, k_off + k_next)
                gpu.barrier()  # single buffer: all reads done before overwrite
                if const_expr(use_async_copy):
                    dma_a_to_lds(k_next, 0)
                else:
                    store_A(0)
                if const_expr(enable_scheduler):
                    hot_loop_scheduler()
                if const_expr(use_async_copy):
                    rocdl.s_waitcnt(num_b_loads)
                gpu.barrier()
                results = yield [frag_C.load()]
            frag_C.store(results)
        elif const_expr(lds_stage == 2):
            # 2-tile/iter ping-pong: middle loop runs 2 tiles/iter
            is_odd_tiles = (num_tiles % 2) == 1
            tail = 1 if is_odd_tiles else 2
            loop_end = (num_tiles - tail) // 2

            def two_tiles(k_base):
                pipeline_2stage(
                    read_stage=0, next_k_val=k_base + fx.Int32(1), k_tile=k_off + k_base
                )
                pipeline_2stage(
                    read_stage=1,
                    next_k_val=k_base + fx.Int32(2),
                    k_tile=k_off + k_base + fx.Int32(1),
                )

            if const_expr(loop_end > 0 and use_async_copy):
                for iv in range_constexpr(loop_end):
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
                    read_stage=(k_tail0 + j) % 2,
                    next_k_val=fx.Int32(k_tail0 + j + 1),
                    k_tile=k_off + fx.Int32(k_tail0 + j),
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

        def load_epi_operands():
            s_a = s_b = bias = None
            if const_expr(is_8bit and not is_blockscale):
                # Per-row(scale_a) × per-col(scale_b) scaling, applied in the epilogue.
                if const_expr(w_scale_scalar):
                    sb_tiles = _epi_tiles(arg_scale_b, 1)
                elif const_expr(n_ragged):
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
                        (
                            fx.Int32(0)
                            if const_expr(w_scale_scalar)
                            else by_n + (ni * num_waves + wave_id) * 16 + lane_mod_16
                        ),
                        fx.Float32,
                        sb_atom,
                    )
                    for ni in range_constexpr(num_acc_n)
                ]
                if const_expr(is_ragged):
                    s_b = [
                        (k_off < num_k_tiles).select(fx.Float32(v), fx.Float32(0.0))
                        for v in s_b
                    ]
                scalar_a = fx.Float32(0.0)
                if const_expr(x_scale_scalar):
                    scalar_tiles = _epi_tiles(arg_scale_a, 1)
                    scalar_atom = fx.make_copy_atom(
                        fx.rocdl.BufferCopy32b(0), fx.Float32
                    )
                    scalar_a = _epi_read1(scalar_tiles, 0, fx.Float32, scalar_atom)
                else:
                    # Bound per-row dwordx4 loads by runtime M so OOB rows clamp to 0.
                    sa_tiles = _epi_tiles(
                        arg_scale_a,
                        4,
                        max_size=False,
                        num_records_bytes=fx.Int64(i32_m) * 4,
                    )
                    sa_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.Float32)
                s_a = []
                for mi in range_constexpr(m_repeat):
                    if const_expr(x_scale_scalar):
                        scale = Vec.filled(4, scalar_a, fx.Float32)
                    else:
                        r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32)
                        idx = fx.Int32(bx_m + mi * 16 + lane_div_16 * 4) // 4
                        fx.copy(sa_atom, fx.slice(sa_tiles, (None, idx)), r)
                        scale = fx.memref_load_vec(r).bitcast(fx.Float32)
                    if const_expr(is_ragged):
                        keep = (k_off < num_k_tiles).select(fx.Int32(-1), fx.Int32(0))
                        scale = (
                            scale.bitcast(fx.Int32) & Vec.filled(4, keep, fx.Int32)
                        ).bitcast(fx.Float32)
                    s_a.append(scale)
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
            mma_kloop(0, frag_B_stages[0], k_off + fx.Int32(num_tiles - 1))
        else:
            pipeline_2stage(
                read_stage=(num_tiles - 1) % 2,
                read_next=False,
                k_tile=k_off + fx.Int32(num_tiles - 1),
            )

        # ── Epilogue ─────────────────────────────────────────────
        if const_expr((not is_8bit or is_blockscale) and not _has_epilogue):
            frag_C_out.store(Vec(frag_C.load()).to(out_elem_cls))
        else:
            if const_expr(not overlap_epi_load):
                s_a_vals, s_b_vals, bias_vals = load_epi_operands()

            def apply_activation(val_s):
                # ReLU/SiLU/GeLU : fx.max for relu; exp+rcp for silu;
                # tanh-approx gelu expanded through a non-positive exponent (no overflow).
                if const_expr(_has_relu):
                    return fx.max(fx.Float32(val_s), fx.Float32(0.0))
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
                    abs_y = fx.max(fx.Float32(y), zero_f32 - y)
                    e_neg2abs = math.exp(fx.Float32(-2.0) * abs_y)
                    denom = one_f32 + e_neg2abs
                    numerator = (y > zero_f32).select(two_f32, two_f32 * e_neg2abs)
                    return half_f32 * val_s * (numerator * (one_f32 / denom))
                return val_s

            acc_vec = Vec(frag_C.load())
            out_elems = []
            for p in range_constexpr(acc_size):
                ni = p // (m_repeat * 4)
                mi = (p // 4) % m_repeat
                ii = p % 4
                val = acc_vec[p]
                if const_expr(is_int8):
                    val = val.to(Float32)
                if const_expr(is_8bit and not is_blockscale):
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

        tiled_mma = fx.make_tiled_mma(
            mma_atom,
            fx.make_layout((1, num_waves, 1), (0, 1, 0)),
            fx.make_tile(None, None, k_perm),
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
