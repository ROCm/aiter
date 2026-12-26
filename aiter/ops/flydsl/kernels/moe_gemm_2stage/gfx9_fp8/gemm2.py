# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Baseline Down kernels for split-K, batch1, and prefill."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Vector as Vec

from . import common as fxh
from .common import (
    _f32_to_bf16,
    make_gemm_helpers,
    validate_gemm_options,
)

_K_OUTER_MAX_TILES = 4


def uses_k_outer(alg, block_m, weight_quant_type, K, N, down_n_split) -> bool:
    """A block-scale Down with a long K whose workgroup owns at most
    _K_OUTER_MAX_TILES 64-column tiles loops over K outside its columns and holds
    the activations and weights of one 128-wide K block at a time (otherwise every
    weight of a 64-column tile is loaded ahead of its MFMAs and the activations of
    the whole K stay in registers). On gfx950 so does a per-token Down of 32 to
    128 rows, whose whole-K activations would not fit in LDS."""
    return (
        alg == "prefill_1x4"
        and (
            (
                weight_quant_type == "per_1x128"
                and (
                    block_m == 16
                    or (block_m in (32, 64) and fxh.get_gfx_runtime() == "gfx950")
                )
            )
            or (
                weight_quant_type == "ptpc"
                and block_m in (32, 64, 128)
                and fxh.get_gfx_runtime() == "gfx950"
            )
        )
        and K > 512
        and K % 512 == 0
        and (N // 64) // down_n_split <= _K_OUTER_MAX_TILES
    )


def compile_moe_gemm2(
    *,
    N,
    K,
    weight_dtype,
    weight_quant_type,
    TOPK,
    BLOCK_TILE_SIZE_M,
    BLOCK_TILE_SIZE_N,
    alg="splitk",
    E=None,
    USE_ATOMIC_WRITE=True,
    act_quant_type=None,
    tile_k=None,
    activation="silu",
    swiglu_limit=None,
    down_path="default",
    down_output_padding_bytes=0,
    has_num_local_tokens=False,
    down_n_split=1,
    atomic_output=False,
    atomic_after_loads=False,
    weight_nt=False,
    batch1_splitk_down=False,
    wide_output_offsets=False,
    mfma_k128=False,
):
    TILE_K = 64
    act_quant_type, swiglu_limit = validate_gemm_options(
        weight_dtype,
        weight_quant_type,
        act_quant_type,
        BLOCK_TILE_SIZE_M,
        alg,
        activation,
        swiglu_limit,
    )
    if alg == "batch1":
        assert K % TILE_K == 0, "batch1 Down requires K divisible by 64"
    # The sorted algorithms bound the rows in moe_sorting.
    assert not has_num_local_tokens or alg == "batch1"
    if alg == "prefill_1x4":
        assert K % 64 == 0, f"down prefill requires K to be divisible by 64, got K={K}"
        assert N % 256 == 0, (
            f"down prefill requires N to be divisible by 256 for paired "
            f"128-wide tiles, got N={N}"
        )
    assert down_n_split == 1 or (
        alg == "prefill_1x4"
        and down_path == "default"
        and (N // 64) % (2 * down_n_split) == 0
    ), f"Down N split {down_n_split} needs an even count of 64-wide tiles per part"
    # The prefill Down can add each route's weighted rows straight into the
    # [M, N] output (zeroed by the sort), like CK stage 2, with no routing sum.
    assert not atomic_output or (
        alg == "prefill_1x4" and down_path == "default"
    ), "atomic output is an option of the default prefill Down"
    # wide_output_offsets: the atomic output's element offsets are 64-bit, for
    # an [M, N] output of 2^31 elements or more (the 32-bit ones save registers).
    assert (
        not wide_output_offsets or atomic_output
    ), "wide_output_offsets is an atomic-output option"
    if weight_quant_type == "per_1x128":
        assert down_path == "default", "per_1x128 uses the default Down path"
        assert K % 128 == 0, f"per_1x128 Down requires K divisible by 128, got K={K}"
    if down_path != "default":
        assert alg == "prefill_1x4" and BLOCK_TILE_SIZE_M == 64
        assert weight_dtype == "fp8"
        options = {
            "N": N,
            "K": K,
            "weight_quant_type": weight_quant_type,
            "act_quant_type": act_quant_type,
            "TOPK": TOPK,
            "padding": down_output_padding_bytes,
        }
        if down_path == "1x4_64x256":
            from .gemm2_1x4 import _build_moe_gemm2_1x4_n256

            return _build_moe_gemm2_1x4_n256(**options)
        if down_path == "8x1_compact":
            from .gemm2_8x1_compact import _build_moe_gemm2_8x1_compact

            return _build_moe_gemm2_8x1_compact(E=E, **options)
        raise ValueError(f"Unsupported Down path: {down_path}")
    if down_output_padding_bytes != 0:
        raise ValueError("The default Down path does not support output padding")
    # weight_nt: each expert's weights are read once per call (few rows per
    # expert), so the prefill Down loads them non-temporally (cache_modifier 2)
    # and leaves the caches to the activations; so does the split-K batch-1
    # Down (batch1_splitk_down), whose routes each read their expert once.
    assert (
        not weight_nt or alg == "prefill_1x4" or batch1_splitk_down
    ), "weight_nt is a prefill or split-K batch-1 Down option"
    w_cache_modifier = fxh.STREAM_LOAD_CACHE_MODIFIER if weight_nt else 0

    if alg == "splitk":
        assert (
            K % TILE_K == 0
        ), f"down split-K requires K to be divisible by {TILE_K}, got K={K}"

        @fx.struct
        class SharedStorage:
            sorted_lds: fx.Array[fx.Int32, 256, 16]

    if alg == "batch1" and weight_quant_type == "per_1x128":
        assert N % 128 == 0, "block-scaled Down requires model_dim divisible by 128"
        assert BLOCK_TILE_SIZE_N == 64 and N % BLOCK_TILE_SIZE_N == 0
        # One wave per route of a token: each keeps its a2 row in LDS.
        a_scale_lds_size, a_lds_size = fxh.block_scale_lds_sizes(K, 64, TILE_K)
        block_scale_lds_bytes = TOPK * (4 * a_scale_lds_size + 2 * a_lds_size + 4 * 64)
        assert block_scale_lds_bytes <= 64 * 1024, (
            f"block-scaled batch1 Down needs {block_scale_lds_bytes} B of LDS "
            f"(K={K}, TOPK={TOPK})"
        )

        @fx.struct
        class BlockScaleStorage:
            a_scale_lds: fx.Array[fx.Float32, TOPK * a_scale_lds_size, 16]
            a_lds: fx.Array[fx.BFloat16, TOPK * a_lds_size, 16]
            c_reduce_lds: fx.Array[fx.Float32, TOPK * 64, 16]

        # Split-K variant: one workgroup per route and 64 output channels, its
        # four waves split K and meet in LDS; the routes add up in the output
        # with BF16 atomics (as CK stage 2), so the output starts cleared.
        sk_scale_lds_size, sk_a_lds_size = fxh.block_scale_lds_sizes(K, 256)

        @fx.struct
        class SplitKBuffers:
            a_scale_lds: fx.Array[fx.Float32, sk_scale_lds_size, 16]
            a_lds: fx.Array[fx.BFloat16, sk_a_lds_size, 16]

        @fx.union
        class SplitKStorage:
            c_reduce_lds: fx.Array[fx.Float32, 16 * 64 * 4, 16]
            a: SplitKBuffers

    assert not batch1_splitk_down or (
        alg == "batch1" and weight_quant_type == "per_1x128" and K % 256 == 0
    ), "the split-K batch1 Down is a per_1x128 option and needs K divisible by 256"

    if weight_dtype == "bf16":
        weight_dtype = fx.BFloat16
    elif weight_dtype == "fp8":
        weight_dtype = fx.Float8E4M3FNUZ

    k_outer = uses_k_outer(
        alg, BLOCK_TILE_SIZE_M, weight_quant_type, K, N, down_n_split
    )
    # mfma_k128: one K=128 F8F6F4 MFMA per K block in place of four K=32 FP8 ones.
    assert not mfma_k128 or (
        k_outer and weight_quant_type == "ptpc" and fxh.get_gfx_runtime() == "gfx950"
    ), "mfma_k128 is an option of the gfx950 per-token K-outer Down"

    TensorWithIndex, _read_sorted_index, gemm_splitk = make_gemm_helpers(
        K, weight_dtype, BLOCK_TILE_SIZE_M, TOPK
    )

    def _apply_down_scale(c_frag, tid, expert_id, blk_n, p_w_scale):
        if const_expr(weight_dtype != fx.BFloat16):
            if const_expr(weight_quant_type == "ptpc"):
                arg_p_scale = fx.make_view(
                    fxh._as_ptr(p_w_scale) + expert_id * N, fx.make_layout(N, 1)
                )
                scale_tile = fx.flat_divide(
                    arg_p_scale, fx.make_tile(BLOCK_TILE_SIZE_N)
                )[None, blk_n]
                cp_atom_scale = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
                tiled_copy_scale = fx.make_tiled_copy(
                    cp_atom_scale,
                    fx.make_layout(((16, 4), 4), ((0, 4), 1)),
                    fx.make_tile(16),
                )
                scale_frag_tensor = tiled_copy_scale.get_slice(tid).partition_S(
                    scale_tile
                )
                scale_frag = fx.make_fragment_like(scale_frag_tensor)
                fx.copy(cp_atom_scale, scale_frag_tensor, scale_frag)
                m_reps = fx.size(fx.get_shape(c_frag)[1]).to_py_value()
                n_reps = fx.size(fx.get_shape(c_frag)[2]).to_py_value()
                for n in range_constexpr(n_reps):
                    scale_vec = scale_frag[None, n].load()
                    for m in range_constexpr(m_reps):
                        c_vec = c_frag[None, m, n].load()
                        vec = c_vec * scale_vec
                        c_frag[None, m, n].store(vec)
            elif const_expr(weight_quant_type == "per_tensor"):
                arg_p_scale = fx.make_view(
                    fxh._as_ptr(p_w_scale) + expert_id, fx.make_layout(1, 1)
                )
                scale = arg_p_scale[0]
                c_frag.store(c_frag.load() * scale)

    def _cvt_f32_to_bf16(c_frag, c_frag_bf16=None):
        if c_frag_bf16 is None:
            c_frag_bf16 = fx.make_fragment_like(c_frag, dtype=fx.BFloat16)
        c_frag_bf16.store(_f32_to_bf16(c_frag.load()))
        return c_frag_bf16

    def _make_down_weight_view(p_weight, expert_id):
        element_num = 16 // (p_weight.dtype.width // 8)
        return fx.make_view(
            p_weight + fx.Int64(expert_id) * N * K,
            fx.make_layout(
                ((16, N // 16), (element_num, K // element_num)),
                ((element_num, 16 * K), (1, 16 * element_num)),
            ),
        )

    _route_expert = fxh.make_route_expert(has_num_local_tokens, E)

    def _down_block_scale(a_lds, a_scale_lds, p_w_scale, expert_id, blk_n):
        return fxh.BlockScale(
            a_lds,
            a_scale_lds,
            fxh.expert_block_scales(p_w_scale, expert_id, N, K),
            lambda atom: (fx.Int32(blk_n) * BLOCK_TILE_SIZE_N + 16 * atom)
            // fxh.BLOCK_SCALE_K,
        )

    @flyc.kernel
    def moe_2stage_down_splitk(
        p_input: fx.Pointer,
        p_weight: fx.Pointer,
        p_output: fx.Pointer,
        p_sorted_ids: fx.Pointer,
        p_sorted_weights: fx.Pointer,
        p_sorted_expert_ids: fx.Pointer,
        p_num_valid_ids: fx.Pointer,
        p_w_scale: fx.Pointer,
        M: fx.Int32,
    ):
        tid = gpu.thread_idx.x
        blk_n = gpu.block_idx.x
        e_idx = gpu.block_idx.y

        arg_p_input = fx.make_view(
            fxh._as_ptr(p_input), fx.make_layout((M, TOPK, K), (TOPK * K, K, 1))
        )
        num_valid_buf = fx.make_view(
            fx.recast_iter(fx.Int32, fxh._as_ptr(p_num_valid_ids)), fx.make_layout(1, 1)
        )
        max_valid_id = num_valid_buf[0]
        if const_expr(weight_dtype != fx.BFloat16):
            p_weight = fx.recast_iter(fx.Uint8, fxh._as_ptr(p_weight))
        if e_idx * BLOCK_TILE_SIZE_M < max_valid_id:
            lds = fx.SharedAllocator().allocate(SharedStorage).peek()
            arg_p_sorted_ids = fx.make_view(
                fx.recast_iter(
                    fx.Int32, fxh._as_ptr(p_sorted_ids) + e_idx * BLOCK_TILE_SIZE_M
                ),
                fx.make_layout(BLOCK_TILE_SIZE_M, 1),
            )
            arg_p_sorted_expert_ids = fx.recast_iter(
                fx.Int32, fxh._as_ptr(p_sorted_expert_ids)
            )
            expert_id = arg_p_sorted_expert_ids[e_idx]
            arg_p_weight = _make_down_weight_view(p_weight, expert_id)

            sorted_ids_buf = fx.rocdl.make_buffer_tensor(
                arg_p_sorted_ids, max_size=False
            )
            lds_view = fx.make_view(
                lds.sorted_lds.ptr, fx.make_layout(BLOCK_TILE_SIZE_M, 1)
            )
            for idx in range(tid, BLOCK_TILE_SIZE_M, 64):
                lds_view[idx] = sorted_ids_buf[idx]
            gpu.barrier()

            cp_atom_weight = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
            arg_p_sorted_weights = fx.make_view(
                fx.recast_iter(
                    fx.Float32,
                    fxh._as_ptr(p_sorted_weights) + e_idx * BLOCK_TILE_SIZE_M,
                ),
                fx.make_layout(BLOCK_TILE_SIZE_M, 1),
            )
            sorted_weights_buf = fx.rocdl.make_buffer_tensor(
                arg_p_sorted_weights, max_size=False
            )
            cp_atom_lds = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32)
            tiled_copy_sortid_lds = fx.make_tiled_copy(
                cp_atom_lds, fx.make_layout(((16, 4), 1), ((1, 0), 0)), fx.make_tile(16)
            )
            sorted_weights_tensor = tiled_copy_sortid_lds.get_slice(tid).partition_S(
                sorted_weights_buf
            )
            sorted_weight_frag = fx.make_fragment_like(
                sorted_weights_tensor, fx.Float32
            )
            fx.copy(cp_atom_weight, sorted_weights_tensor, sorted_weight_frag)

            c_frag = gemm_splitk(
                BLOCK_TILE_SIZE_M,
                BLOCK_TILE_SIZE_N,
                TILE_K,
                blk_n,
                arg_p_input,
                arg_p_weight,
                lds,
                splitk_waves=1,
            )

            _apply_down_scale(c_frag, tid, expert_id, blk_n, p_w_scale)

            sorted_weight_frag_vec = sorted_weight_frag.load()
            for m in range_constexpr(BLOCK_TILE_SIZE_M // 16):
                w = sorted_weight_frag_vec[m]
                v = c_frag[None, m, None].load()
                v *= w
                c_frag[None, m, None].store(v)

            c_frag_bf16 = _cvt_f32_to_bf16(c_frag)

            if const_expr(not USE_ATOMIC_WRITE):
                arg_p_output = fx.make_view(
                    fxh._as_ptr(p_output),
                    fx.make_layout((M, TOPK, N), (TOPK * N, N, 1)),
                )
                arg_p_output = fx.rocdl.make_buffer_tensor(
                    arg_p_output,
                    max_size=False,
                    num_records_bytes=fx.Int64(M) * (TOPK * N * fx.BFloat16.width // 8),
                )
                cp_atom_w = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.BFloat16)
                is_atomic_write = False
            else:
                arg_p_output = fx.make_view(
                    fxh._as_ptr(p_output), fx.make_layout((M, N), (N, 1))
                )
                cp_atom_w = fx.make_copy_atom(
                    fx.UniversalAtomic(fx.AtomicOp.Add, fx.BFloat16), fx.BFloat16
                )
                is_atomic_write = True
            c_tiled_g = fx.make_tiled_copy(
                cp_atom_w,
                fx.make_layout(((16, 4), 4), ((1, 64), 16)),
                fx.make_tile(16, 16),
            )
            c_index_frag = _read_sorted_index(
                tiled_copy_sortid_lds, tid, lds.sorted_lds
            )
            c_tensor = TensorWithIndex(
                arg_p_output,
                BLOCK_TILE_SIZE_M,
                BLOCK_TILE_SIZE_N,
                c_index_frag,
                c_tiled_g,
                tid,
                is_read_from_mem=False,
                TOPK=TOPK,
                is_atomic_write=is_atomic_write,
            )
            c_tensor.copy(
                cp_atom_w, blk_n, c_tiled_g.get_slice(tid).retile(c_frag_bf16)
            )

    @flyc.kernel
    def moe_2stage_down_batch1(
        p_input: fx.Pointer,
        p_weight: fx.Pointer,
        p_output: fx.Pointer,
        p_topk_ids: fx.Pointer,
        p_topk_weights: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_num_local_tokens: fx.Pointer,
    ):
        tid = gpu.thread_idx.x
        blk_n = gpu.block_idx.x
        e_idx = gpu.block_idx.y
        batch_idx = gpu.block_idx.z
        route_idx = batch_idx * TOPK + e_idx

        arg_p_input = fx.make_view(
            fxh._as_ptr(p_input) + fx.Int64(route_idx) * K,
            fx.make_layout((BLOCK_TILE_SIZE_M, K), (0, 1)),
        )
        if const_expr(weight_dtype != fx.BFloat16):
            p_weight = fx.recast_iter(fx.Uint8, fxh._as_ptr(p_weight))
        arg_p_topk_ids = fx.recast_iter(fx.Int32, fxh._as_ptr(p_topk_ids))
        arg_p_topk_weights = fx.recast_iter(fx.Float32, fxh._as_ptr(p_topk_weights))
        expert_id = _route_expert(
            arg_p_topk_ids[route_idx], batch_idx, p_num_local_tokens
        )
        topk_weight = arg_p_topk_weights[route_idx]
        # Routing gives pad rows expert -1, which sorting would drop.
        if expert_id >= 0:
            arg_p_weight = _make_down_weight_view(p_weight, expert_id)

            c_frag = gemm_splitk(
                BLOCK_TILE_SIZE_M,
                BLOCK_TILE_SIZE_N,
                TILE_K,
                blk_n,
                arg_p_input,
                arg_p_weight,
                None,
                splitk_waves=1,
                a_with_index=False,
            )

            _apply_down_scale(c_frag, tid, expert_id, blk_n, p_w_scale)

            c_frag.store(c_frag.load() * topk_weight)

            c_frag_bf16 = _cvt_f32_to_bf16(c_frag)

            arg_p_output = fx.make_view(
                fxh._as_ptr(p_output) + fx.Int64(batch_idx) * N,
                fx.make_layout((1, N), (N, 1)),
            )
            cp_atom_w = fx.make_copy_atom(
                fx.UniversalAtomic(fx.AtomicOp.Add, fx.BFloat16), fx.BFloat16
            )
            c_tiled_g = fx.make_tiled_copy(
                cp_atom_w,
                fx.make_layout(((16, 4), 4), ((1, 64), 16)),
                fx.make_tile(16, 16),
            )
            c_tile = fx.flat_divide(
                arg_p_output, fx.make_tile(BLOCK_TILE_SIZE_M, BLOCK_TILE_SIZE_N)
            )[None, None, None, blk_n]
            c_dst = c_tiled_g.get_slice(tid).partition_S(c_tile)
            c_src = c_tiled_g.get_slice(tid).retile(c_frag_bf16)
            rep_m = fx.size(fx.get_shape(c_src)[1]).to_py_value()
            rep_n = fx.size(fx.get_shape(c_src)[2]).to_py_value()
            if tid % 16 == 0:
                for m in range_constexpr(rep_m):
                    for n in range_constexpr(rep_n):
                        reg_vec = c_src[None, m, n].load()
                        ptr_base = fx.get_iter(c_dst[None, m, n, 0])
                        fxh.atomic_add_bf16(ptr_base, reg_vec)

    @flyc.kernel
    def moe_2stage_down_batch1_blockscale(
        p_input: fx.Pointer,
        p_weight: fx.Pointer,
        p_output: fx.Pointer,
        p_topk_ids: fx.Pointer,
        p_topk_weights: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_num_local_tokens: fx.Pointer,
    ):
        # One workgroup per token and 64 output channels, one wave per route:
        # the routes meet in FP32 and the output is stored once, without
        # atomics, so the caller need not clear it.
        tid = gpu.thread_idx.x
        lane = tid % 64
        slot = fx.Int32(tid) // 64
        blk_n = gpu.block_idx.x
        batch_idx = gpu.block_idx.z
        route_idx = batch_idx * TOPK + slot

        arg_p_input = fx.make_view(
            fxh._as_ptr(p_input) + fx.Int64(route_idx) * K,
            fx.make_layout((BLOCK_TILE_SIZE_M, K), (0, 1)),
        )
        p_weight = fx.recast_iter(fx.Uint8, fxh._as_ptr(p_weight))
        arg_p_topk_ids = fx.recast_iter(fx.Int32, fxh._as_ptr(p_topk_ids))
        arg_p_topk_weights = fx.recast_iter(fx.Float32, fxh._as_ptr(p_topk_weights))
        expert_id = _route_expert(
            arg_p_topk_ids[route_idx], batch_idx, p_num_local_tokens
        )
        # A pad route (expert -1) runs expert 0 and adds zeros: every wave
        # must reach the barriers.
        is_route = expert_id >= 0
        topk_weight = fx.Float32(arg_p_topk_weights[route_idx])
        expert_id = is_route.select(expert_id, fx.Int32(0))
        arg_p_weight = _make_down_weight_view(p_weight, expert_id)

        lds = fx.SharedAllocator().allocate(BlockScaleStorage).peek()
        a_scale_lds = lds.a_scale_lds.ptr + slot * a_scale_lds_size
        a_lds = lds.a_lds.ptr + slot * a_lds_size
        # a2 takes its per-1x128 e4m3 rounding here, not in a quant launch.
        fxh.block_quant_to_lds(arg_p_input, K, a_scale_lds, a_lds, lane, 64)
        block_scale = _down_block_scale(a_lds, a_scale_lds, p_w_scale, expert_id, blk_n)
        c_frag = gemm_splitk(
            BLOCK_TILE_SIZE_M,
            BLOCK_TILE_SIZE_N,
            TILE_K,
            blk_n,
            arg_p_input,
            arg_p_weight,
            None,
            splitk_waves=1,
            a_with_index=False,
            block_scale=block_scale,
            tid=lane,
        )
        # Lanes 0, 16, 32, 48 hold tile row 0: channels 16 n + 4 (lane // 16) + v.
        quad = fx.Int32(lane) // 16
        cp_atom_lds = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
        c_lds = fx.logical_divide(
            fx.make_view(lds.c_reduce_lds.ptr, fx.make_layout(TOPK * 64, 1)),
            fx.make_layout(4, 1),
        )
        if lane % 16 == 0:
            for n in range_constexpr(BLOCK_TILE_SIZE_N // 16):
                dst = c_lds[None, slot * 16 + n * 4 + quad]
                part = fx.make_fragment_like(dst)
                weighted = c_frag[None, 0, n].load() * topk_weight
                # A select, not a zero weight: a pad row may hold NaN.
                part.store(
                    Vec.from_elements(
                        [
                            is_route.select(weighted[i], fx.Float32(0.0))
                            for i in range_constexpr(weighted.numel)
                        ],
                        fx.Float32,
                    )
                )
                fx.copy(cp_atom_lds, part, dst)
        gpu.barrier()
        if (fx.Int32(tid) & (0x3FF & ~0x30)) == 0:
            # Wave 0's four row-0 lanes add the routes up.
            arg_p_output = fx.make_view(
                fxh._as_ptr(p_output)
                + (fx.Int64(batch_idx) * N + fx.Int64(blk_n) * BLOCK_TILE_SIZE_N),
                fx.make_layout(BLOCK_TILE_SIZE_N, 1),
            )
            out_quads = fx.logical_divide(arg_p_output, fx.make_layout(4, 1))
            cp_atom_w = fx.make_copy_atom(fx.UniversalCopy64b(), fx.BFloat16)
            for n in range_constexpr(BLOCK_TILE_SIZE_N // 16):
                src = c_lds[None, n * 4 + quad]
                part = fx.make_fragment_like(src)
                fx.copy(cp_atom_lds, src, part)
                acc = part.load()
                for route in range_constexpr(1, TOPK):
                    src = c_lds[None, route * 16 + n * 4 + quad]
                    part = fx.make_fragment_like(src)
                    fx.copy(cp_atom_lds, src, part)
                    acc += part.load()
                dst = out_quads[None, n * 4 + quad]
                out_frag = fx.make_fragment_like(dst)
                out_frag.store(_f32_to_bf16(acc))
                fx.copy(cp_atom_w, out_frag, dst)

    @flyc.kernel
    def moe_2stage_down_batch1_blockscale_splitk(
        p_input: fx.Pointer,
        p_weight: fx.Pointer,
        p_output: fx.Pointer,
        p_topk_ids: fx.Pointer,
        p_topk_weights: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_num_local_tokens: fx.Pointer,
    ):
        tid = gpu.thread_idx.x
        blk_n = gpu.block_idx.x
        e_idx = gpu.block_idx.y
        batch_idx = gpu.block_idx.z
        route_idx = batch_idx * TOPK + e_idx

        arg_p_input = fx.make_view(
            fxh._as_ptr(p_input) + fx.Int64(route_idx) * K,
            fx.make_layout((BLOCK_TILE_SIZE_M, K), (0, 1)),
        )
        p_weight = fx.recast_iter(fx.Uint8, fxh._as_ptr(p_weight))
        arg_p_topk_ids = fx.recast_iter(fx.Int32, fxh._as_ptr(p_topk_ids))
        arg_p_topk_weights = fx.recast_iter(fx.Float32, fxh._as_ptr(p_topk_weights))
        expert_id = _route_expert(
            arg_p_topk_ids[route_idx], batch_idx, p_num_local_tokens
        )
        lds = fx.SharedAllocator().allocate(SplitKStorage)
        lds.c_reduce_lds = lds.c_reduce_lds.peek()
        lds.a = lds.a.peek()
        # Routing gives pad rows expert -1, which sorting would drop.
        if expert_id >= 0:
            topk_weight = fx.Float32(arg_p_topk_weights[route_idx])
            arg_p_weight = _make_down_weight_view(p_weight, expert_id)
            # a2 takes its per-1x128 e4m3 rounding here, not in a quant launch.
            fxh.block_quant_to_lds(
                arg_p_input, K, lds.a.a_scale_lds.ptr, lds.a.a_lds.ptr, tid, 256
            )
            block_scale = _down_block_scale(
                lds.a.a_lds.ptr, lds.a.a_scale_lds.ptr, p_w_scale, expert_id, blk_n
            )
            c_frag = gemm_splitk(
                BLOCK_TILE_SIZE_M,
                BLOCK_TILE_SIZE_N,
                TILE_K,
                blk_n,
                arg_p_input,
                arg_p_weight,
                lds,
                splitk_waves=4,
                a_with_index=False,
                block_scale=block_scale,
                weight_nt=weight_nt,
            )
            # After the reduction thread t < 16 holds tile row 0, channels
            # 32 s + 2 t + v (v, s in {0, 1}) at element v + 2 s.
            if tid < 16:
                vals = c_frag.load() * topk_weight
                out_bf16 = _f32_to_bf16(vals)
                for sub in range_constexpr(BLOCK_TILE_SIZE_N // 32):
                    pair = Vec.from_elements(
                        [out_bf16[2 * sub], out_bf16[2 * sub + 1]], fx.BFloat16
                    )
                    ptr = (
                        fxh._as_ptr(p_output)
                        + fx.Int64(batch_idx) * N
                        + fx.Int64(blk_n) * BLOCK_TILE_SIZE_N
                        + sub * 32
                        + fx.Int32(tid) * 2
                    )
                    fxh.atomic_add_bf16(ptr, pair)

    flyobj = fxh.FlyObjCache()

    @flyc.kernel
    def moe_2stage_down_prefill_1x4(
        p_input: fx.Pointer,
        p_weight: fx.Pointer,
        p_output: fx.Pointer,
        p_sorted_ids: fx.Pointer,
        p_sorted_weights: fx.Pointer,
        p_sorted_expert_ids: fx.Pointer,
        p_num_valid_ids: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_a_scale: fx.Pointer,
        M: fx.Int32,
    ):
        # The cache holds IR of one trace, and a launcher can be traced again.
        flyobj.clear_all()
        e_idx = fx.gpu.block_idx.y

        flyobj.bid = e_idx

        max_valid_id = fxh.view_as_torch_tensor(p_num_valid_ids, (1,), fx.Int32)[0]

        if e_idx * BLOCK_TILE_SIZE_M < max_valid_id:
            arg_p_input = fxh.view_as_torch_tensor(p_input, (M, TOPK, K), weight_dtype)
            arg_p_output = fxh.view_as_torch_tensor(
                fxh._as_ptr(p_output, fx.BFloat16)
                + fx.Int64(e_idx) * (BLOCK_TILE_SIZE_M * N),
                (BLOCK_TILE_SIZE_M, N),
            )
            arg_p_sorted_ids = fxh.view_as_torch_tensor(
                fxh._as_ptr(p_sorted_ids) + e_idx * BLOCK_TILE_SIZE_M,
                (BLOCK_TILE_SIZE_M,),
                fx.Int32,
            )
            arg_p_sorted_weights = fxh.view_as_torch_tensor(
                fxh._as_ptr(p_sorted_weights) + e_idx * BLOCK_TILE_SIZE_M,
                (BLOCK_TILE_SIZE_M,),
                fx.Float32,
            )
            expert_id = fxh.view_as_torch_tensor(p_sorted_expert_ids, (1,), fx.Int32)[
                e_idx
            ]

            element_num = 16 // (weight_dtype.width // 8)
            arg_p_weight = fx.make_view(
                fxh._as_ptr(p_weight, weight_dtype) + fx.Int64(expert_id) * N * K,
                fx.make_layout(
                    ((16, N // 16), (element_num, K // element_num)),
                    ((element_num, 16 * K), (1, 16 * element_num)),
                ),
            )

            arg_p_weight = fx.rocdl.make_buffer_tensor(arg_p_weight, max_size=False)
            arg_p_output = fx.rocdl.make_buffer_tensor(arg_p_output, max_size=False)
            if fx.const_expr(BLOCK_TILE_SIZE_M == 16 and not atomic_output):
                # sorted_sum reads only routed rows, and at 16 rows most of a
                # block is padding: a thread whose row is padding stores out of
                # the buffer's range, which drops the store. (The coalesced
                # 16-row copy gives each thread one row, tid >> 4.)
                row_id = arg_p_sorted_ids[fx.gpu.thread_idx.x >> 4]
                pad_shift = ((row_id & 0xFFFFFF) < M).select(
                    (((row_id >> 24) & 0xFF) < TOPK).select(
                        fx.Int32(0), fx.Int32(1 << 30)
                    ),
                    fx.Int32(1 << 30),
                )
                arg_p_output = fx.make_view(
                    fx.get_iter(arg_p_output) + pad_shift,
                    fxh.torch_layout(BLOCK_TILE_SIZE_M, N),
                )

            fx.rocdl.make_buffer_tensor(arg_p_sorted_ids, max_size=False)

            BLOCK_M = BLOCK_TILE_SIZE_M
            BLOCK_N = 64
            BLOCK_K = 64 // (weight_dtype.width // 8)

            swz_base = ((128 // weight_dtype.width) - 1).bit_length()
            swz = fx.SwizzleType.get(3, swz_base, 3)

            act_dtype = weight_dtype

            if fx.const_expr(k_outer):
                # Two buffers of one K block of the row block, and the C staging.
                @fx.struct
                class SharedStorage:
                    A0: fx.Array[act_dtype, BLOCK_M * 128, 16]
                    A1: fx.Array[act_dtype, BLOCK_M * 128, 16]
                    C: fx.Array[fx.BFloat16, 2 * BLOCK_M * BLOCK_N, 16]

                lds = fx.SharedAllocator().allocate(SharedStorage).peek()
                lds_a_blocks = [
                    fx.make_view(
                        a_ptr,
                        fx.make_composed_layout(
                            fx.static(swz), fxh.torch_layout(BLOCK_M, 128)
                        ),
                    )
                    for a_ptr in (lds.A0.ptr, lds.A1.ptr)
                ]
                lds_c_ptr = lds.C.ptr
            else:

                @fx.union
                class SharedStorage:
                    A: fx.Array[act_dtype, BLOCK_M * K]
                    C: fx.Array[fx.BFloat16, 2 * BLOCK_M * BLOCK_N]

                lds = fx.SharedAllocator().allocate(SharedStorage)
                ldsA0 = lds.A.peek().view(
                    fx.make_composed_layout(
                        fx.static(swz), fxh.torch_layout(BLOCK_M, K)
                    )
                )
            layoutC = fx.make_composed_layout(
                fx.static(swz),
                fx.make_ordered_layout((BLOCK_M, BLOCK_N, 2), (1, 0, 2)),
            )
            layoutCt = fx.make_composed_layout(
                fx.static(swz), fx.make_ordered_layout((BLOCK_N, BLOCK_M, 2), (0, 1, 2))
            )
            if fx.const_expr(k_outer):
                ldsC = fx.make_view(lds_c_ptr, layoutC)
                ldsCt = fx.make_view(lds_c_ptr, layoutCt)
            else:
                ldsC = lds.C.peek().view(layoutC)
                ldsCt = lds.C.peek().view(layoutCt)

            arg_p_input = fx.rocdl.make_buffer_tensor(
                arg_p_input,
                max_size=False,
                num_records_bytes=fx.Int64(M)
                * (TOPK * K)
                * (arg_p_input.dtype.width // 8),
            )

            def flatten_A(x):
                x = fx.select(x, [1, 0])
                return fx.group(x, 0, -1)

            if fx.const_expr(k_outer):
                # A 128-wide K block takes one 64-bit copy per thread at M16,
                # one 128-bit copy at M32, two at M64 and four at M128.
                atom_k = 8 if BLOCK_M == 16 else 16
                rounds = BLOCK_M * 128 // (256 * atom_k)
                a_in_atom = flyobj.get_buffer_copy_atom(arg_p_input.dtype, 8 * atom_k)
                a_lds_atom = flyobj.get_universal_copy_atom(act_dtype, 8 * atom_k)
                # With streamed weights (weight_nt) the activations and weights
                # are fetched two K blocks ahead: two register stages for the
                # activations and three weight buffers.
                k_ahead = 2 if weight_nt else 1
                a_stages = [
                    fx.make_rmem_tensor(fx.make_layout(atom_k, 1), act_dtype)
                    for _ in range(k_ahead * rounds)
                ]
                a_lds_dst = []
                a_coords = []
                for a_block in lds_a_blocks:
                    for dst, row, col in fxh.all_copy_atoms(
                        flatten_A(a_block),
                        flatten_A(
                            fxh.make_1d_coord_tensor(
                                a_block, 0, fx.get_iter(arg_p_sorted_ids)
                            )
                        ),
                        flatten_A(
                            fxh.make_1d_coord_tensor(a_block, 1, fx.make_int_tuple(0))
                        ),
                        atom_bits=8 * atom_k,
                        num_threads=256,
                    ):
                        a_lds_dst.append(dst)
                        a_coords.append((row[0].bitcast(fx.Uint32), col[0]))

                def fetch_a_block(kb):
                    for r in fx.range_constexpr(rounds):
                        row_id, col = a_coords[r]
                        atom_ptr = (
                            fx.get_iter(arg_p_input)
                            + arg_p_input.layout(row_id & 0xFFFFFF, row_id >> 24, col)
                            + kb * 128
                        )
                        fx.copy(
                            a_in_atom,
                            fx.make_view(atom_ptr, fx.make_layout(atom_k, 1)),
                            a_stages[(kb % k_ahead) * rounds + r],
                        )

                def publish_a_block(kb):
                    for r in fx.range_constexpr(rounds):
                        fx.copy(
                            a_lds_atom,
                            a_stages[(kb % k_ahead) * rounds + r],
                            a_lds_dst[(kb % 2) * rounds + r],
                        )

                lds_a_tiles = [
                    fx.flat_divide(a_block, (BLOCK_M, BLOCK_K))
                    for a_block in lds_a_blocks
                ]
            else:
                # An odd count of 128-wide FP8 blocks in 16 rows leaves 2 KiB,
                # exactly one 64-bit copy per thread instead of a partial round.
                copy_bits = (
                    64
                    if BLOCK_M == 16
                    and K % 256 == 128
                    and weight_quant_type == "per_1x128"
                    else 128
                )
                cp_atom = flyobj.get_buffer_copy_atom(arg_p_input.dtype, copy_bits)

                cp_ldsA0 = flatten_A(ldsA0)
                cp_rows = flatten_A(
                    fxh.make_1d_coord_tensor(ldsA0, 0, fx.get_iter(arg_p_sorted_ids))
                )
                cp_cols = flatten_A(
                    fxh.make_1d_coord_tensor(ldsA0, 1, fx.make_int_tuple(0))
                )
                for dst, row, col in fxh.all_copy_atoms(
                    cp_ldsA0, cp_rows, cp_cols, atom_bits=copy_bits, num_threads=256
                ):
                    sorted_id = row[0].bitcast(fx.Uint32)
                    atom_A = fxh.atom_tensor(
                        arg_p_input,
                        (sorted_id & 0xFFFFFF, sorted_id >> 24, col[0]),
                        copy_bits,
                    )
                    fx.copy(cp_atom, atom_A, dst)
                fx.gpu.barrier()

                ldsA = fx.flat_divide(ldsA0, (BLOCK_M, BLOCK_K))
            weight = fx.flat_divide(arg_p_weight, (BLOCK_N, BLOCK_K))

            # Each workgroup of a block's row runs one part of the N tiles.
            nBN = fxh.div_up(N, BLOCK_N) // down_n_split
            nBK = fxh.div_up(K, BLOCK_K)
            if fx.const_expr(down_n_split > 1):
                n_base = fx.gpu.block_idx.x * nBN

                def n_tile(i):
                    return n_base + i

            else:

                def n_tile(i):
                    return i

            mm = flyobj.create_thr_mma(weight_dtype, (4, 1, 1))

            c_fake_tensor = fx.make_view(
                fx.get_iter(arg_p_input),
                fx.make_ordered_layout((BLOCK_N, BLOCK_M), (0, 1)),
            )
            fragC = [
                mm.make_fragment_C(c_fake_tensor)
                for _ in fx.range_constexpr(nBN if k_outer else 2)
            ]
            fragC_bf16 = fx.make_fragment_like(fragC[0], fx.BFloat16)

            if fx.const_expr(not k_outer):
                frag_act = flyobj.load_tiled_mma_fragB(mm, ldsA, copy_atom_bits=128)
                fx.gpu.barrier()  # Finish reading ldsA before ldsC reuses its storage.

            # The second mode (tokens, the MMA's N) broadcasts the per-channel scale
            # with stride 0 and spans one whole N tile (16): FlyDSL >= 0.5.1 rejects
            # a fragment view whose extent is not a multiple of the tile.
            arg_w_scale = None
            if const_expr(weight_quant_type == "per_tensor"):
                arg_w_scale = fx.make_view(
                    fxh._as_ptr(p_w_scale) + expert_id, fx.make_layout((N, 16), (0, 0))
                )
                arg_w_scale = fx.flat_divide(arg_w_scale, (BLOCK_N, 16))
            if const_expr(weight_quant_type == "ptpc"):
                arg_w_scale = fx.make_view(
                    fxh._as_ptr(p_w_scale) + expert_id * N,
                    fx.make_layout((N, 16), (1, 0)),
                )
                arg_w_scale = fx.flat_divide(arg_w_scale, (BLOCK_N, 16))

            arg_a_scale = None
            if const_expr(act_quant_type == "per_tensor"):
                arg_a_scale = fx.make_view(
                    fx.recast_iter(fx.Float32, fxh._as_ptr(p_a_scale)),
                    fx.make_layout((M, TOPK), (0, 0)),
                )
                arg_a_scale = fx.rocdl.make_buffer_tensor(
                    arg_a_scale,
                    max_size=False,
                    num_records_bytes=fx.Int64(1) * (arg_a_scale.dtype.width // 8),
                )
            if const_expr(act_quant_type == "ptpc"):
                arg_a_scale = fx.make_view(
                    fx.recast_iter(fx.Float32, fxh._as_ptr(p_a_scale)),
                    fx.make_layout((M, TOPK), (TOPK, 1)),
                )
                arg_a_scale = fx.rocdl.make_buffer_tensor(
                    arg_a_scale,
                    max_size=False,
                    num_records_bytes=fx.Int64(M)
                    * TOPK
                    * (arg_a_scale.dtype.width // 8),
                )

            sorted_weights = fx.make_view(
                fx.get_iter(arg_p_sorted_weights),
                fx.make_layout((BLOCK_N, BLOCK_M), (0, 1)),
            )
            frag_sorted_weight = flyobj.load_tiled_mma_fragC(
                mm, sorted_weights, copy_atom_bits=32
            )

            if fx.const_expr(arg_a_scale is not None):
                cp_atom = flyobj.get_buffer_copy_atom(p_a_scale.dtype, 32)
                coord_tensor = fx.make_view(
                    fx.get_iter(arg_p_sorted_ids),
                    fx.make_layout((BLOCK_N, BLOCK_M), (0, 1)),
                )
                frag_coord = flyobj.load_tiled_mma_fragC(
                    mm, coord_tensor, copy_atom_bits=32
                )
                frag_pt_scales = mm.make_fragment_C(coord_tensor)
                frag_pt_scalesr = flyobj.get_tiled_mma_retile(
                    mm, frag_pt_scales, "C", copy_atom=cp_atom
                )

                for dst, coord in fxh.all_elements(frag_pt_scalesr, frag_coord):
                    sorted_id = coord[0].bitcast(fx.Uint32)
                    atom_A = fxh.atom_tensor(
                        arg_a_scale,
                        (sorted_id & 0xFFFFFF, sorted_id >> 24),
                        32,
                    )
                    fx.copy(cp_atom, atom_A, dst)

                for frag_pt, frag_sw in fxh.all_elements(
                    frag_pt_scales, frag_sorted_weight
                ):
                    frag_pt.store(frag_pt.load() * frag_sw.load())

                frag_sorted_weight = frag_pt_scales

            block_scale = weight_quant_type == "per_1x128"
            if fx.const_expr(block_scale):
                # per_1x128: activation scales are [M * TOPK, K/128] and weight
                # scales [E, N/128, K/128], so each 128-wide K block is summed
                # from zero and folded into the output by one fma. The routing
                # weight rides on the per-token scale, unless Gate/Up applied it.
                k_blocks = K // 128
                a_scale_buf = fx.rocdl.make_buffer_tensor(
                    fx.make_view(
                        fx.recast_iter(fx.Float32, fxh._as_ptr(p_a_scale)),
                        fx.make_layout(M * (TOPK * k_blocks), 1),
                    ),
                    max_size=False,
                    num_records_bytes=fx.Int64(M) * (TOPK * k_blocks * 4),
                )
                coord_tensor = fx.make_view(
                    fx.get_iter(arg_p_sorted_ids),
                    fx.make_layout((BLOCK_N, BLOCK_M), (0, 1)),
                )
                frag_coord = flyobj.load_tiled_mma_fragC(
                    mm, coord_tensor, copy_atom_bits=32
                )
                bs_m_reps = fx.size(fx.get_shape(fragC[0])[1]).to_py_value()
                bs_n_reps = fx.size(fx.get_shape(fragC[0])[2]).to_py_value()
                token_scales = []
                for n in fx.range_constexpr(bs_n_reps):
                    sorted_id = frag_coord[None, 0, n].load()[0].bitcast(fx.Int32)
                    route_weight = frag_sorted_weight[None, 0, n].load()[0]
                    scale_base = (
                        (sorted_id & 0xFFFFFF) * TOPK + ((sorted_id >> 24) & 0xFF)
                    ) * k_blocks
                    route_scales = [
                        a_scale_buf[scale_base + kb]
                        for kb in fx.range_constexpr(k_blocks)
                    ]
                    route_scales = [sc * route_weight for sc in route_scales]
                    token_scales.append(route_scales)
                w_scale_ptr = fxh.expert_block_scales(p_w_scale, expert_id, N, K)
                w_scale_layout = fx.make_layout(max(k_blocks, 2), 1)
                frag_block_scales = [
                    fx.make_rmem_tensor(w_scale_layout, fx.Float32),
                    fx.make_rmem_tensor(w_scale_layout, fx.Float32),
                ]
                fragP = mm.make_fragment_C(c_fake_tensor)

                def load_block_scales(n_tile, dst):
                    # A 64-wide output tile lies in the 128-row scale block n_tile // 2.
                    view = fx.make_view(
                        w_scale_ptr + (n_tile >> 1) * k_blocks,
                        fx.make_layout(k_blocks, 1),
                    )
                    items = [view[kb] for kb in fx.range_constexpr(k_blocks)]
                    if fx.const_expr(k_blocks == 1):
                        items.append(items[0])
                    dst.store(Vec.from_elements(items, fx.Float32))

                def fold_block(fragC, kb, scales, w_scales=None):
                    # fragP, K block kb summed from zero, folded into fragC at
                    # scales[n][kb] (times w_scales[kb]): one fma per value.
                    for n in fx.range_constexpr(bs_n_reps):
                        sc = scales[n][kb]
                        if fx.const_expr(w_scales is not None):
                            sc = sc * w_scales[kb]
                        for m in fx.range_constexpr(bs_m_reps):
                            part_v = fragP[None, m, n].load()
                            if fx.const_expr(kb == 0):
                                fragC[None, m, n].store(part_v * sc)
                            else:
                                acc_v = fragC[None, m, n].load()
                                fragC[None, m, n].store(
                                    Vec.from_elements(
                                        [
                                            fx.Float32(fx.fma(part_v[v], sc, acc_v[v]))
                                            for v in fx.range_constexpr(4)
                                        ],
                                        fx.Float32,
                                    )
                                )

            def gemm_compute(fragW, fragPCS, fragC):
                if fx.const_expr(block_scale):
                    w_scales = fragPCS.load()
                    for kb in fx.range_constexpr(k_blocks):
                        fragP.fill(0)
                        for k in fx.range_constexpr(128 // BLOCK_K):
                            k_tile = kb * (128 // BLOCK_K) + k
                            fx.gemm(
                                mm,
                                fragP,
                                fragW[None, None, None, k_tile],
                                frag_act[None, None, None, 0, k_tile],
                                fragP,
                            )
                        fold_block(fragC, kb, token_scales, w_scales)
                    return
                fragC.fill(0)
                for k in fx.range_constexpr(nBK):
                    fx.gemm(
                        mm,
                        fragC,
                        fragW[None, None, None, k],
                        frag_act[None, None, None, 0, k],
                        fragC,
                    )
                if fx.const_expr(fragPCS is not None):
                    for fc, fpc in fxh.all_elements(fragC, fragPCS):
                        fc.store(fc.load() * fpc.load())

            fx.make_view(
                fx.get_iter(arg_p_sorted_ids),
                fx.make_layout((BLOCK_M, BLOCK_N), (1, 0)),
            )
            col_tensor = fx.make_view(
                fx.make_int_tuple(0), fx.make_layout((BLOCK_M, N), (0, 1))
            )
            col_tensor = fx.flat_divide(col_tensor, (BLOCK_M, BLOCK_N))

            # 256 threads cover a 16-row tile with 64-bit atoms (32 rows with 128-bit).
            out_atom_bits = 64 if BLOCK_M == 16 else 128
            tcopyLDS, cp_ldsc = flyobj.get_tiled_copy_coalesced_mn(
                ldsC[None, None, 0], copy_atom_bits=out_atom_bits, num_threads=256
            )

            thrv_ldsC = tcopyLDS.partition_S(ldsC)

            copy_atom_ = flyobj.get_universal_copy_atom(fragC_bf16.dtype, 64)
            tcopy = flyobj.get_tiled_mma_copy(copy_atom_, mm, "C")
            fragC_bf16r = flyobj.get_retile(tcopy, fragC_bf16)

            thrv_ldsCt = flyobj.get_partition_D(tcopy, ldsCt)

            def postprocess_store2lds(fragC, ldsc_idx):
                if fx.const_expr(not block_scale):
                    for fc, fsw in fxh.all_elements(fragC, frag_sorted_weight):
                        fc.store(fc.load() * fsw.load())
                _cvt_f32_to_bf16(fragC, fragC_bf16)
                fx.copy(copy_atom_, fragC_bf16r, thrv_ldsCt[None, None, None, ldsc_idx])

            arg_p_output = fx.flat_divide(arg_p_output, (BLOCK_M, BLOCK_N))
            cp_atom_out_128b = flyobj.get_buffer_copy_atom(fx.BFloat16, out_atom_bits)
            thrv_out = tcopyLDS.partition_D(arg_p_output)
            fragOut = fx.make_fragment_like(thrv_ldsC[None, None, None, 0])

            if fx.const_expr(atomic_output):
                # The output is [M, N]: each thread adds its atoms of the
                # coalesced copy to its routes' token rows. A thread's atoms
                # share one column and step over rows; its offset in a fake
                # column-major (BLOCK_M, BLOCK_N) tile gives both.
                fake_tile = fx.make_view(
                    fx.inttoptr(
                        fx.PointerType.get(fx.Int8.ir_type, 1, 512), fx.Int32(0)
                    ),
                    fx.make_layout((BLOCK_M, BLOCK_N), (1, BLOCK_M)),
                )
                # 32-bit atoms: a wave's lanes add to consecutive words, two
                # whole 128-byte output rows per atomic instruction.
                tcopy_atomic, cp_ldsc_atomic = flyobj.get_tiled_copy_coalesced_mn(
                    ldsC[None, None, 0], copy_atom_bits=32, num_threads=256
                )
                thrv_ldsC_atomic = tcopy_atomic.partition_S(ldsC)
                frag_atomic = fx.make_fragment_like(
                    thrv_ldsC_atomic[None, None, None, 0]
                )
                fake_thr = tcopy_atomic.partition_S(fake_tile)
                thr_offset = fx.Int32(fx.ptrtoint(fx.get_iter(fake_thr)))
                out_rep_m = fx.size(fx.get_shape(frag_atomic)[1]).to_py_value()
                assert fx.size(fx.get_shape(frag_atomic)[2]).to_py_value() == 1
                out_bf16 = fxh._as_ptr(p_output, fx.BFloat16)
                # Element offset of each atom's output row and column, or -1
                # for a padding route (past M, or a slot past TOPK), which
                # adds nothing. 32-bit (fewer registers) unless the host says
                # M * N reaches 2^31 elements (wide_output_offsets).
                out_offsets = []
                for m in fx.range_constexpr(out_rep_m):
                    offset = (
                        thr_offset
                        + fx.crd2idx((0, m, 0), fx.get_layout(fake_thr)).to_py_value()
                    )
                    route = arg_p_sorted_ids[offset % BLOCK_M]
                    token = route & 0xFFFFFF
                    if fx.const_expr(wide_output_offsets):
                        out_offsets.append(
                            (token < M).select(
                                (((route >> 24) & 0xFF) < TOPK).select(
                                    fx.Int64(token) * N + fx.Int64(offset // BLOCK_M),
                                    fx.Int64(-1),
                                ),
                                fx.Int64(-1),
                            )
                        )
                    else:
                        out_offsets.append(
                            (token < M).select(
                                (((route >> 24) & 0xFF) < TOPK).select(
                                    token * N + offset // BLOCK_M, fx.Int32(-1)
                                ),
                                fx.Int32(-1),
                            )
                        )

            def postprocess_store2vmem(n, ldsc_idx):
                if fx.const_expr(atomic_output):
                    fx.copy(
                        cp_ldsc_atomic,
                        thrv_ldsC_atomic[None, None, None, ldsc_idx],
                        frag_atomic,
                    )
                    for m in fx.range_constexpr(out_rep_m):
                        out_offset = out_offsets[m]
                        if out_offset >= 0:
                            fxh.atomic_add_bf16(
                                out_bf16 + (out_offset + n * BLOCK_N),
                                frag_atomic[None, m, 0].load(),
                            )
                else:
                    fx.copy(cp_ldsc, thrv_ldsC[None, None, None, ldsc_idx], fragOut)
                    fx.copy(cp_atom_out_128b, fragOut, thrv_out[None, None, None, 0, n])

            def hot_loop_scheduler():
                num_mfma_inst = (BLOCK_M // 16) * (
                    K // (16 if weight_dtype.width == 16 else 32)
                )
                num_stores = max(1, BLOCK_M // (256 // (BLOCK_N // 8)))
                num_loads = K // ((4 * 8) if weight_dtype.width == 16 else (4 * 16))

                nloads = num_loads
                nstores = num_stores
                mfma_step = num_mfma_inst // (nloads + nstores)

                nmfma = num_mfma_inst - mfma_step * (nloads + nstores)
                if nmfma > 0:
                    fx.rocdl.sched_mfma(nmfma)

                for _ in fx.range_constexpr(nloads):
                    fx.rocdl.sched_mfma(mfma_step)
                    fx.rocdl.sched_group_barrier(0x10, 1, 0)

                for _ in fx.range_constexpr(nstores):
                    fx.rocdl.sched_mfma(mfma_step)
                    fx.rocdl.sched_group_barrier(0x10, 1, 0)

                fx.rocdl.sched_barrier(0)

            if fx.const_expr(k_outer):
                # Long K, few columns per workgroup: K is the outer loop. Each
                # step takes one 128-wide K block: its activations come through
                # LDS and its weights from memory, both fetched one step ahead,
                # and every 64-column tile sums the block from zero and folds
                # it into its accumulator (same order per element as above).
                # Two tiles that share a 128-column scale block share its factors.
                # Per-token scales do not depend on K: the MFMAs add every block
                # straight into the accumulator, scaled once after the last one.
                k_blocks = K // 128
                assert nBN % 2 == 0, "a workgroup owns whole 128-column scale blocks"
                frag_w = [
                    [
                        [
                            mm.make_fragment_A(
                                weight[None, None, n_tile(fx.Int32(t)), 0]
                            )
                            for _ in fx.range_constexpr(128 // BLOCK_K)
                        ]
                        for t in fx.range_constexpr(nBN)
                    ]
                    for _ in fx.range_constexpr(k_ahead + 1)
                ]

                def fetch_w_block(kb, buf):
                    for t in fx.range_constexpr(nBN):
                        for k in fx.range_constexpr(128 // BLOCK_K):
                            flyobj.load_tiled_mma_fragA(
                                mm,
                                weight,
                                [
                                    None,
                                    None,
                                    n_tile(fx.Int32(t)),
                                    kb * (128 // BLOCK_K) + k,
                                ],
                                frag_w[buf][t][k],
                                cache_modifier=w_cache_modifier,
                            )

                def mma_block_k128(acc, w_tiles, act):
                    ks = [
                        (k, j)
                        for k in fx.range_constexpr(128 // BLOCK_K)
                        for j in fx.range_constexpr(BLOCK_K // 32)
                    ]
                    shape = fx.get_shape(acc)
                    m_reps = fx.size(shape[1]).to_py_value()
                    n_reps = fx.size(shape[2]).to_py_value()
                    op_w = [
                        fxh.join_k128([w_tiles[k][None, m, j] for k, j in ks])
                        for m in fx.range_constexpr(m_reps)
                    ]
                    op_a = [
                        fxh.join_k128(
                            [act[None, None, None, 0, k][None, n, j] for k, j in ks]
                        )
                        for n in fx.range_constexpr(n_reps)
                    ]
                    for m in fx.range_constexpr(m_reps):
                        for n in fx.range_constexpr(n_reps):
                            fxh.gemm_k128(acc[None, m, n], op_w[m], op_a[n])

                if fx.const_expr(block_scale):
                    folded_scales = []
                    for b in fx.range_constexpr(nBN // 2):
                        load_block_scales(n_tile(fx.Int32(2 * b)), frag_block_scales[0])
                        w_scales = frag_block_scales[0].load()
                        folded_scales.append(
                            [
                                [
                                    token_scales[n][kb] * w_scales[kb]
                                    for kb in fx.range_constexpr(k_blocks)
                                ]
                                for n in fx.range_constexpr(bs_n_reps)
                            ]
                        )
                else:
                    channel_scales = []
                    for t in fx.range_constexpr(nBN):
                        fragC[t].fill(0)
                        channel_scales.append(
                            flyobj.load_tiled_mma_fragC(
                                mm,
                                arg_w_scale,
                                [None, None, n_tile(fx.Int32(t)), 0],
                                copy_atom_bits=128,
                            )
                        )

                w_bufs = k_ahead + 1
                fetch_a_block(0)
                fetch_w_block(0, 0)
                if fx.const_expr(k_ahead == 2 and k_blocks > 1):
                    fetch_a_block(1)
                    fetch_w_block(1, 1)
                publish_a_block(0)
                fx.gpu.barrier()
                frag_act = mm.make_fragment_B(lds_a_tiles[0])
                for kb in fx.range_constexpr(k_blocks):
                    buf = kb % 2
                    if fx.const_expr(kb + k_ahead < k_blocks):
                        fetch_a_block(kb + k_ahead)
                        fetch_w_block(kb + k_ahead, (kb + k_ahead) % w_bufs)
                    flyobj.load_tiled_mma_fragB(
                        mm, lds_a_tiles[buf], None, frag_act, copy_atom_bits=128
                    )
                    for t in fx.range_constexpr(nBN):
                        if fx.const_expr(block_scale):
                            fragP.fill(0)
                        frag_acc = fragP if block_scale else fragC[t]
                        if fx.const_expr(mfma_k128):
                            mma_block_k128(frag_acc, frag_w[kb % w_bufs][t], frag_act)
                        for k in fx.range_constexpr(0 if mfma_k128 else 128 // BLOCK_K):
                            fx.gemm(
                                mm,
                                frag_acc,
                                frag_w[kb % w_bufs][t][k],
                                frag_act[None, None, None, 0, k],
                                frag_acc,
                            )
                        if fx.const_expr(block_scale):
                            fold_block(fragC[t], kb, folded_scales[t // 2])
                    if fx.const_expr(kb + 1 < k_blocks):
                        publish_a_block(kb + 1)
                        fx.rocdl.sched_barrier(0)
                        fx.gpu.barrier()

                if fx.const_expr(not block_scale):
                    for t in fx.range_constexpr(nBN):
                        for fc, fpc in fxh.all_elements(fragC[t], channel_scales[t]):
                            fc.store(fc.load() * fpc.load())
                for t in fx.range_constexpr(0, nBN, 2):
                    if fx.const_expr(t > 0):
                        fx.gpu.barrier()  # The previous pair has left the staging.
                    postprocess_store2lds(fragC[t], 0)
                    postprocess_store2lds(fragC[t + 1], 1)
                    fx.gpu.barrier()
                    postprocess_store2vmem(n_tile(fx.Int32(t)), 0)
                    postprocess_store2vmem(n_tile(fx.Int32(t + 1)), 1)

            if fx.const_expr(not k_outer):
                frag_weights = [None, None]
                frag_pc_scales = [None, None]
                frag_weights[0] = flyobj.load_tiled_mma_fragA(
                    mm,
                    weight,
                    [None, None, n_tile(0), None],
                    cache_modifier=w_cache_modifier,
                )
                if fx.const_expr(arg_w_scale is not None):
                    frag_pc_scales[0] = flyobj.load_tiled_mma_fragC(
                        mm,
                        arg_w_scale,
                        [None, None, n_tile(0), 0],
                        copy_atom_bits=32 if weight_quant_type == "per_tensor" else 128,
                    )

                if fx.const_expr(block_scale):
                    frag_pc_scales = frag_block_scales
                    load_block_scales(n_tile(fx.Int32(0)), frag_pc_scales[0])
                    load_block_scales(n_tile(fx.Int32(1)), frag_pc_scales[1])

                gemm_compute(frag_weights[0], frag_pc_scales[0], fragC[0])
                frag_weights[1] = flyobj.load_tiled_mma_fragA(
                    mm,
                    weight,
                    [None, None, n_tile(1), None],
                    cache_modifier=w_cache_modifier,
                )
                if fx.const_expr(arg_w_scale is not None):
                    frag_pc_scales[1] = flyobj.load_tiled_mma_fragC(
                        mm,
                        arg_w_scale,
                        [None, None, n_tile(1), 0],
                        copy_atom_bits=32 if weight_quant_type == "per_tensor" else 128,
                    )

                postprocess_store2lds(fragC[0], 0)
                fx.gpu.barrier()
                for n_local, state in range(0, nBN - 2, 2, init=[]):
                    n = n_tile(n_local)
                    fxh.asm_mark("aaa")
                    if fx.const_expr(not (atomic_output and atomic_after_loads)):
                        postprocess_store2vmem(n, 0)
                    flyobj.load_tiled_mma_fragA(
                        mm,
                        weight,
                        [None, None, n + 2, None],
                        frag_weights[0],
                        cache_modifier=w_cache_modifier,
                    )
                    if fx.const_expr(
                        arg_w_scale is not None and weight_quant_type != "per_tensor"
                    ):
                        flyobj.load_tiled_mma_fragC(
                            mm, arg_w_scale, [None, None, n + 2, 0], frag_pc_scales[0]
                        )
                    if fx.const_expr(block_scale):
                        load_block_scales(n + 2, frag_pc_scales[0])
                    if fx.const_expr(atomic_output and atomic_after_loads):
                        # The atomics follow the next tile's loads, so waiting
                        # on those loads does not wait on the atomics (the
                        # host picks the order; see _atomic_after_loads).
                        postprocess_store2vmem(n, 0)
                    gemm_compute(frag_weights[1], frag_pc_scales[1], fragC[1])
                    postprocess_store2lds(fragC[1], 1)

                    hot_loop_scheduler()
                    fx.gpu.barrier()

                    fxh.asm_mark("bbb")

                    if fx.const_expr(not (atomic_output and atomic_after_loads)):
                        postprocess_store2vmem(n + 1, 1)
                    flyobj.load_tiled_mma_fragA(
                        mm,
                        weight,
                        [None, None, n + 3, None],
                        frag_weights[1],
                        cache_modifier=w_cache_modifier,
                    )

                    if fx.const_expr(
                        arg_w_scale is not None and weight_quant_type != "per_tensor"
                    ):
                        flyobj.load_tiled_mma_fragC(
                            mm, arg_w_scale, [None, None, n + 3, 0], frag_pc_scales[1]
                        )
                    if fx.const_expr(block_scale):
                        load_block_scales(n + 3, frag_pc_scales[1])
                    if fx.const_expr(atomic_output and atomic_after_loads):
                        postprocess_store2vmem(n + 1, 1)
                    gemm_compute(frag_weights[0], frag_pc_scales[0], fragC[0])
                    postprocess_store2lds(fragC[0], 0)

                    hot_loop_scheduler()
                    fx.gpu.barrier()

                postprocess_store2vmem(n_tile(nBN - 2), 0)
                gemm_compute(frag_weights[1], frag_pc_scales[1], fragC[1])
                postprocess_store2lds(fragC[1], 1)
                fx.gpu.barrier()
                postprocess_store2vmem(n_tile(nBN - 1), 1)

    @flyc.jit
    def launch_splitk(
        p_input: fx.Pointer,
        p_weight: fx.Pointer,
        p_output: fx.Pointer,
        p_sorted_ids: fx.Pointer,
        p_sorted_weights: fx.Pointer,
        p_sorted_expert_ids: fx.Pointer,
        p_num_valid_ids: fx.Pointer,
        p_w_scale: fx.Pointer,
        M: fx.Int32,
        task_num: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        num_n_blocks = fxh.div_up(N, BLOCK_TILE_SIZE_N)
        if const_expr(E is not None) and M * TOPK <= E:
            task_num = M * TOPK
        moe_2stage_down_splitk(
            p_input,
            p_weight,
            p_output,
            p_sorted_ids,
            p_sorted_weights,
            p_sorted_expert_ids,
            p_num_valid_ids,
            p_w_scale,
            M,
        ).launch(
            grid=(num_n_blocks, task_num, 1),
            block=(64, 1, 1),
            stream=stream,
        )

    @flyc.jit
    def launch_batch1(
        p_input: fx.Pointer,
        p_weight: fx.Pointer,
        p_output: fx.Pointer,
        p_topk_ids: fx.Pointer,
        p_topk_weights: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_num_local_tokens: fx.Pointer,
        task_num: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        num_n_blocks = fxh.div_up(N, BLOCK_TILE_SIZE_N)
        batch_size = task_num // TOPK
        if const_expr(batch1_splitk_down):
            moe_2stage_down_batch1_blockscale_splitk(
                p_input,
                p_weight,
                p_output,
                p_topk_ids,
                p_topk_weights,
                p_w_scale,
                p_num_local_tokens,
            ).launch(
                grid=(num_n_blocks, TOPK, batch_size),
                block=(256, 1, 1),
                stream=stream,
            )
            return
        if const_expr(weight_quant_type == "per_1x128"):
            moe_2stage_down_batch1_blockscale(
                p_input,
                p_weight,
                p_output,
                p_topk_ids,
                p_topk_weights,
                p_w_scale,
                p_num_local_tokens,
            ).launch(
                grid=(num_n_blocks, 1, batch_size),
                block=(64 * TOPK, 1, 1),
                stream=stream,
            )
            return
        moe_2stage_down_batch1(
            p_input,
            p_weight,
            p_output,
            p_topk_ids,
            p_topk_weights,
            p_w_scale,
            p_num_local_tokens,
        ).launch(
            grid=(num_n_blocks, TOPK, batch_size),
            block=(64, 1, 1),
            stream=stream,
        )

    @flyc.jit
    def launch_prefill_1x4(
        p_input: fx.Pointer,
        p_weight: fx.Pointer,
        p_output: fx.Pointer,
        p_sorted_ids: fx.Pointer,
        p_sorted_weights: fx.Pointer,
        p_sorted_expert_ids: fx.Pointer,
        p_num_valid_ids: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_a_scale: fx.Pointer,
        M: fx.Int32,
        task_num: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        if const_expr(E is not None) and M * TOPK <= E:
            task_num = M * TOPK
        moe_2stage_down_prefill_1x4(
            p_input,
            p_weight,
            p_output,
            p_sorted_ids,
            p_sorted_weights,
            p_sorted_expert_ids,
            p_num_valid_ids,
            p_w_scale,
            p_a_scale,
            M,
        ).launch(
            grid=(down_n_split, task_num, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    if const_expr(alg == "prefill_1x4"):
        return launch_prefill_1x4
    if const_expr(alg == "batch1"):
        return launch_batch1
    return launch_splitk
