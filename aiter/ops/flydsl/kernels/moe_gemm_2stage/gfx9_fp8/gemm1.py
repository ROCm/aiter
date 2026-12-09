# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Baseline Gate/Up kernels for split-K, batch1, and prefill."""

from math import gcd

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as _raw

from aiter.ops.flydsl.kernels.act import sigmoid_f32

from . import common as fxh
from .common import (
    _f32_to_bf16,
    make_gemm_helpers,
    validate_gemm_options,
)


def compile_moe_gemm1(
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
    act_quant_type=None,
    tile_k=None,
    activation="silu",
    swiglu_limit=None,
    fused_down_clear=False,
    has_num_local_tokens=False,
    mul_routed_weight=False,
    fuse_quant=False,
    weight_nt=False,
    checkpoint_block=None,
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
        checkpoint_block=checkpoint_block,
    )
    checkpoint = checkpoint_block is not None
    aligned_blocks = weight_quant_type == "per_1x128" and not checkpoint
    if checkpoint:
        scale_k = gcd(K, checkpoint_block)
        assert K % 64 == 0 and N % BLOCK_TILE_SIZE_N == 0
        assert (
            not fuse_quant
        ), "checkpoint Gate/Up writes BF16 for the separate Down quant"
        gate_blocks = fxh.div_up(N // 2, checkpoint_block)
        k_blocks_w = fxh.div_up(K, checkpoint_block)
    if alg == "batch1":
        assert K % 256 == 0, "batch1 Gate/Up requires K divisible by 256"
    if fused_down_clear:
        assert alg == "batch1" and K % 8 == 0
    # The sorted algorithms bound the rows in moe_sorting.
    assert not has_num_local_tokens or alg == "batch1"
    # batch1 takes the routing weights where it otherwise takes the output to clear.
    assert not (mul_routed_weight and fused_down_clear)
    # weight_nt: each expert's weights are read once per call (few rows per
    # expert), so the prefill Gate/Up loads them non-temporally (cache_modifier
    # 2) and issues its first weight tile before it reads the routing and the
    # block scales; the block-scaled batch-1 Gate/Up loads them non-temporally.
    assert (
        not weight_nt
        or alg == "prefill_1x4"
        or (alg == "batch1" and weight_quant_type == "per_1x128")
    ), "weight_nt is a prefill or block-scaled batch-1 option"
    w_cache_modifier = 2 if weight_nt else 0

    if alg == "splitk":
        assert (
            BLOCK_TILE_SIZE_N % 64 == 0
        ), "For split-k, BLOCK_TILE_SIZE_N needs to be multiple of 64 due to reduce layout."
        assert (
            K % (TILE_K * 4) == 0
        ), f"gateup split-K requires K to be divisible by {TILE_K * 4}, got K={K}"
        c_reduce_lds_size = 16 * 64 * 4

        @fx.union
        class SharedStorage:
            sorted_lds: fx.Array[fx.Int32, 256, 16]
            c_reduce_lds: fx.Array[fx.Float32, c_reduce_lds_size, 16]

    elif alg == "batch1" and aligned_blocks:
        c_reduce_lds_size = 16 * 64 * 4
        assert N % 256 == 0, "block-scaled Gate/Up requires inter_dim divisible by 128"
        a_scale_lds_size, a_lds_size = fxh.block_scale_lds_sizes(K, 256)

        @fx.struct
        class BlockScaleBuffers:
            a_scale_lds: fx.Array[fx.Float32, a_scale_lds_size, 16]
            a_lds: fx.Array[fx.BFloat16, a_lds_size, 16]

        # The K loop reads the rounded row; the split-K reduction follows it.
        @fx.union
        class SharedStorage:
            c_reduce_lds: fx.Array[fx.Float32, c_reduce_lds_size, 16]
            a: BlockScaleBuffers

    elif alg == "batch1":
        c_reduce_lds_size = 16 * 64 * 4

        @fx.struct
        class SharedStorage:
            c_reduce_lds: fx.Array[fx.Float32, c_reduce_lds_size, 16]

    elif alg == "prefill_1x4":
        assert 128 <= BLOCK_TILE_SIZE_N <= 256 and BLOCK_TILE_SIZE_N % 128 == 0, (
            "For prefill_1x4 alg, BLOCK_TILE_SIZE_N must be in [128, 256] and a multiple of 128 "
            "(each wave owns contiguous_n//4 = BN//8 output channels, a multiple of 16)"
        )
        TILE_K = (
            tile_k if tile_k is not None else (128 if weight_dtype == "fp8" else 64)
        )
        if weight_dtype == "fp8":
            assert TILE_K in (
                128,
                256,
            ), f"prefill_1x4 fp8 TILE_K must be 128 or 256, got {TILE_K}"
        else:
            assert TILE_K in (
                64,
                128,
            ), f"prefill_1x4 bf16 TILE_K must be 64 or 128, got {TILE_K}"
        assert (
            K % TILE_K == 0
        ), f"prefill_1x4 K={K} must be a multiple of TILE_K={TILE_K}"
        assert (K // TILE_K) % 2 == 0, (
            f"prefill_1x4 needs an even K-tile count for the 2-stage pipeline, got "
            f"K//TILE_K={K // TILE_K} (K={K}, TILE_K={TILE_K})"
        )
        _val_per_thr = 16 if weight_dtype == "fp8" else 8
        _thrs_m_aload = 256 // (TILE_K // _val_per_thr)
        # 16 rows: one 128-bit A atom per thread spans TILE_K=256, and the 256
        # threads of the CShuffle read cover a 16x128 tile (BLOCK_N=256).
        _is_m16 = (
            BLOCK_TILE_SIZE_M == 16
            and weight_dtype == "fp8"
            and TILE_K == 256
            and BLOCK_TILE_SIZE_N == 256
        )
        assert _is_m16 or (
            32 <= BLOCK_TILE_SIZE_M <= 256 and BLOCK_TILE_SIZE_M % 32 == 0
        ), (
            f"For prefill_1x4 alg, BLOCK_TILE_SIZE_M must be a multiple of 32 in [32, 256] "
            f"(A g2r load needs BM >= {_thrs_m_aload}; the CShuffle 32-token read tile forces a "
            f"32-multiple), or 16 with fp8 weights, TILE_K=256 and BLOCK_TILE_SIZE_N=256. "
            f"got BM={BLOCK_TILE_SIZE_M}"
        )
        if checkpoint:
            assert TILE_K % scale_k == 0
        if aligned_blocks:
            # One pipeline stage is one 128-wide scale block of K (two with
            # the 16-row tile's TILE_K=256), and each wave's gate (or up) rows
            # lie in one 128-row scale block of N.
            assert weight_dtype == "fp8" and TILE_K == (256 if _is_m16 else 128), (
                f"per_1x128 Gate/Up requires FP8 weights and TILE_K=128 (256 "
                f"with 16 rows), got TILE_K={TILE_K}"
            )
            assert (N // 2) % 128 == 0, (
                f"per_1x128 Gate/Up requires inter_dim divisible by 128, got " f"N={N}"
            )
            assert not fuse_quant or (_is_m16 and (N // 2) % 128 == 0)
            assert BLOCK_TILE_SIZE_M in (16, 32, 64, 128, 256) and K // 128 <= 256, (
                f"per_1x128 Gate/Up requires a power-of-two BLOCK_M and K <= 32768, "
                f"got BM={BLOCK_TILE_SIZE_M}, K={K}"
            )
        a_lds_size = BLOCK_TILE_SIZE_M * TILE_K
        lds_elem = fx.Float8E4M3FNUZ if weight_dtype == "fp8" else fx.BFloat16
        # per_1x128 scale tables, filled once per workgroup: one row of per-token
        # activation factors per K block plus a last row, then gate and up
        # weight factors per K block. K blocks are split over 256 // BM threads
        # per token, so the row count is padded to that.
        bs_fill_split = 256 // BLOCK_TILE_SIZE_M
        bs_rows = -(-(K // 128) // bs_fill_split) * bs_fill_split
        bs_a_elems = (bs_rows + 1) * BLOCK_TILE_SIZE_M
        bs_elems = bs_a_elems + 2 * (bs_rows + 1)

        if aligned_blocks:

            @fx.struct
            class GemmBuffers:
                a_ping: fx.Array[lds_elem, a_lds_size, 16]
                a_pong: fx.Array[lds_elem, a_lds_size, 16]
                scales: fx.Array[fx.Float32, bs_elems, 16]

        else:
            bs_elems = 0

            @fx.struct
            class GemmBuffers:
                a_ping: fx.Array[lds_elem, a_lds_size, 16]
                a_pong: fx.Array[lds_elem, a_lds_size, 16]

        @fx.union
        class SharedStorage:
            sorted_lds: fx.Array[fx.Int32, 256, 16]
            gemm: GemmBuffers

        _cshuffle_elem_bytes = 1 if weight_dtype == "fp8" else 2
        _gemm_lds_bytes = 2 * a_lds_size * _cshuffle_elem_bytes
        _lds_bytes = _gemm_lds_bytes + 4 * bs_elems
        _cshuffle_bytes = BLOCK_TILE_SIZE_M * (BLOCK_TILE_SIZE_N // 2) * 2
        assert _cshuffle_bytes <= _gemm_lds_bytes, (
            f"CShuffle needs {_cshuffle_bytes} B of LDS but GemmBuffers only allocates "
            f"{_gemm_lds_bytes} B (BM={BLOCK_TILE_SIZE_M}, BN={BLOCK_TILE_SIZE_N})"
        )
        assert _lds_bytes <= 64 * 1024, (
            f"prefill_1x4 A ping-pong needs {_lds_bytes} B of LDS but gfx942 allows "
            f"{64 * 1024} B (BM={BLOCK_TILE_SIZE_M}, TILE_K={TILE_K}, "
            f"dtype={'fp8' if weight_dtype == 'fp8' else 'bf16'})"
        )

    if weight_dtype == "bf16":
        weight_dtype = fx.BFloat16
    elif weight_dtype == "fp8":
        weight_dtype = fx.Float8E4M3FNUZ

    TensorWithIndex, _read_sorted_index, gemm_splitk = make_gemm_helpers(
        K, weight_dtype, BLOCK_TILE_SIZE_M, TOPK
    )

    def _checkpoint_scale_row(p_w_scale, expert_id, column):
        # Gate and up each start a new scale row, even when inter_dim ends mid-block.
        return (
            fxh._as_ptr(p_w_scale)
            + (expert_id * (2 * gate_blocks) + column // checkpoint_block) * k_blocks_w
        )

    def _splitk_scale(tid, p_w_scale, expert_id, blk_n, contiguous_n):
        if const_expr(not checkpoint):
            return None
        # Each contiguous_n slice (<= 64 channels) lies in one checkpoint block.
        pairs = BLOCK_TILE_SIZE_N // (2 * contiguous_n)
        rows = [
            _checkpoint_scale_row(
                p_w_scale, expert_id, (blk_n * pairs + i) * contiguous_n
            )
            for i in range_constexpr(pairs)
        ]
        wave = tid // 64

        def issue(k_idx):
            k_block = (k_idx * 4 + wave) * TILE_K // checkpoint_block
            scales = [
                fxh.load_f32(row + half * (gate_blocks * k_blocks_w) + k_block)
                for row in rows
                for half in range_constexpr(2)
            ]
            return [
                scales[m * 16 // contiguous_n]
                for m in range_constexpr(BLOCK_TILE_SIZE_N // 16)
            ]

        return issue

    def _clamp_gateup(gate, up):
        neg_limit = fx.Float32(-swiglu_limit)
        gate = -((-gate).maximumf(neg_limit))
        up = (-((-up).maximumf(neg_limit))).maximumf(neg_limit)
        return gate, up

    def _swiglu_oai(gate, up):
        gate, up = _clamp_gateup(gate, up)
        neg_alpha_log2e = -1.702 * 1.4426950408889634
        tmp = rocdl.exp2(T.f32, _raw(gate * neg_alpha_log2e))
        return (gate * rocdl.rcp(T.f32, 1.0 + tmp)) * (up + 1.0)

    def _swiglu_step(gate, up):
        gate, up = _clamp_gateup(gate * sigmoid_f32(gate), up)
        return gate * up

    def _gelu(gate):
        # gate * Phi(gate) with Phi from erfc(|gate| / sqrt(2)), so the negative
        # tail has no 1 + erf cancellation. erfc is Abramowitz & Stegun 7.1.26
        # (absolute error <= 1.5e-7).
        z = gate.maximumf(-gate) * 0.7071067811865476
        t = rocdl.rcp(T.f32, 1.0 + z * 0.3275911)
        poly = t * 1.061405429 - 1.453152027
        poly = poly * t + 1.421413741
        poly = poly * t - 0.284496736
        poly = poly * t + 0.254829592
        tail = (poly * t) * rocdl.exp2(T.f32, _raw((z * z) * -1.4426950408889634))
        half_erfc = tail * 0.5
        return gate * (gate < 0.0).select(half_erfc, 1.0 - half_erfc)

    def _load_route_weights(p_sorted_weights, e_idx, tid, tiled_copy_index):
        """Routing weights of this block's rows, as ``tiled_copy_index`` lays
        out its sorted ids."""
        weights = fx.make_view(
            fx.recast_iter(
                fx.Float32,
                fxh._as_ptr(p_sorted_weights) + e_idx * BLOCK_TILE_SIZE_M,
            ),
            fx.make_layout(BLOCK_TILE_SIZE_M, 1),
        )
        weights_thr = tiled_copy_index.get_slice(tid).partition_S(weights)
        weight_frag = fx.make_fragment_like(weights_thr, fx.Float32)
        fx.copy(
            fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32),
            weights_thr,
            weight_frag,
        )
        return weight_frag

    def _apply_scale_gateup_bf16(
        c_frag, tid, expert_id, blk_n, contiguous_n, p_w_scale, route_weight=None
    ):
        v_reps = fx.size(fx.get_shape(c_frag)[0]).to_py_value()
        m_reps = fx.size(fx.get_shape(c_frag)[1]).to_py_value()
        n_reps = fx.size(fx.get_shape(c_frag)[2]).to_py_value()

        if const_expr(weight_dtype != fx.BFloat16):
            if const_expr(weight_quant_type == "ptpc"):
                group_layout_silu = fx.make_layout(
                    ((contiguous_n, 2, N // (2 * contiguous_n)), 1),
                    ((1, N // 2, contiguous_n), 0),
                )
                arg_p_scale = fx.make_view(
                    fxh._as_ptr(p_w_scale) + expert_id * N,
                    fx.composition(fx.make_layout(N, 1), group_layout_silu),
                )
                scale_tile = fx.flat_divide(
                    arg_p_scale, fx.make_tile(BLOCK_TILE_SIZE_N, 1)
                )[None, None, blk_n, 0]
                cp_atom_scale = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
                tiled_copy_scale = fx.make_tiled_copy(
                    cp_atom_scale,
                    fx.make_layout(
                        ((16, 4, 4), contiguous_n // 16),
                        ((contiguous_n // 16, 0, 0), 1),
                    ),
                    fx.make_tile(contiguous_n, 1),
                )
                scale_frag_tensor = tiled_copy_scale.get_slice(tid).partition_S(
                    scale_tile
                )
                scale_frag = fx.make_fragment_like(scale_frag_tensor)
                fx.copy(cp_atom_scale, scale_frag_tensor, scale_frag)
                for n in range_constexpr(n_reps):
                    scale_vec = scale_frag[None, n, 0].load()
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

        if const_expr(route_weight is not None):
            # A lane holds one route per 16-row group.
            for m in range_constexpr(m_reps):
                c_vec = c_frag[None, m, None].load()
                c_frag[None, m, None].store(c_vec * route_weight[m])

        n_half = n_reps // 2
        if const_expr(v_reps == 1):
            c_frag_bf16 = fx.make_rmem_tensor(
                fx.make_layout((1, m_reps, n_half), (0, n_half, 1)), fx.BFloat16
            )
        else:
            c_frag_bf16 = fx.make_rmem_tensor(
                fx.make_layout(
                    ((v_reps, 1), m_reps, n_half), ((1, 0), n_half * v_reps, v_reps)
                ),
                fx.BFloat16,
            )

        for i in range_constexpr(n_reps // 2):
            gate = c_frag[None, None, 2 * i + 0].load()
            up = c_frag[None, None, 2 * i + 1].load()
            acc = []
            if const_expr(activation == "swiglu"):
                for j in range_constexpr(gate.numel):
                    acc.append(_swiglu_oai(gate[j], up[j]))
            elif const_expr(activation == "swiglustep"):
                for j in range_constexpr(gate.numel):
                    acc.append(_swiglu_step(gate[j], up[j]))
            elif const_expr(activation == "gelu"):
                for j in range_constexpr(gate.numel):
                    acc.append(_gelu(gate[j]) * up[j])
            else:
                log2_exp1 = -1.4426950408889634
                for j in range_constexpr(gate.numel):
                    g, u = gate[j], up[j]
                    if const_expr(bool(swiglu_limit)):
                        g, u = _clamp_gateup(g, u)
                    tmp = rocdl.exp2(T.f32, _raw(g * log2_exp1))
                    acc.append((g * rocdl.rcp(T.f32, 1.0 + tmp)) * u)
            acc = Vec.from_elements(acc, fx.Float32)
            c_frag_bf16[None, None, i].store(_f32_to_bf16(acc))

        return c_frag_bf16

    def _gateup_pair_bf16(
        gate_frag, up_frag, gate_scale=None, up_scale=None, a_scale=None
    ):
        log2_exp1 = -1.4426950408889634
        out_bf16 = fx.make_fragment_like(gate_frag, dtype=fx.BFloat16)
        m_reps = fx.size(fx.get_shape(gate_frag)[1]).to_py_value()
        n_reps = fx.size(fx.get_shape(gate_frag)[2]).to_py_value()
        for m in range_constexpr(m_reps):
            if const_expr(a_scale is not None):
                a_sc = a_scale[m]
            for n in range_constexpr(n_reps):
                gate = gate_frag[None, m, n].load()
                up = up_frag[None, m, n].load()
                if const_expr(gate_scale is not None):
                    sc_g = gate_scale[None, n].load()
                    sc_u = up_scale[None, n].load()
                acc = []
                for j in range_constexpr(gate.numel):
                    g = gate[j]
                    u = up[j]
                    if const_expr(gate_scale is not None):
                        g = g * sc_g[j]
                        u = u * sc_u[j]
                    if const_expr(a_scale is not None):
                        g = g * a_sc
                        u = u * a_sc
                    if const_expr(activation == "swiglu"):
                        acc.append(_swiglu_oai(g, u))
                    elif const_expr(activation == "swiglustep"):
                        acc.append(_swiglu_step(g, u))
                    elif const_expr(activation == "gelu"):
                        acc.append(_gelu(g) * u)
                    else:
                        if const_expr(bool(swiglu_limit)):
                            g, u = _clamp_gateup(g, u)
                        tmp = rocdl.exp2(T.f32, _raw(g * log2_exp1))
                        acc.append((g * rocdl.rcp(T.f32, 1.0 + tmp)) * u)
                acc = Vec.from_elements(acc, fx.Float32)
                out_bf16[None, m, n].store(_f32_to_bf16(acc))
        return out_bf16

    def _make_gateup_weight_view(p_weight, expert_id, contiguous_n):
        group_layout_silu = fx.make_layout(
            ((contiguous_n, 2, N // (contiguous_n * 2)), K),
            ((1, N // 2, contiguous_n), N),
        )
        element_num = 16 // (p_weight.dtype.width // 8)
        return fx.make_view(
            p_weight + fx.Int64(expert_id) * N * K,
            fx.composition(
                fx.make_layout(
                    ((16, N // 16), (element_num, K // element_num)),
                    ((element_num, 16 * K), (1, 16 * element_num)),
                ),
                group_layout_silu,
            ),
        )

    def _make_1x4_tiled_mma():
        if weight_dtype == fx.BFloat16:
            mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 16, fx.BFloat16))
            k_perm = fx.make_layout((4, 4, 2), (1, 8, 4))
        else:
            mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, weight_dtype))
            k_perm = fx.make_layout((8, 4, 2), (1, 16, 8))
        tiled_mma = fx.make_tiled_mma(
            mma_atom,
            fx.make_layout((4, 1, 1), (1, 0, 0)),
            fx.make_tile(None, None, k_perm),
        )
        return mma_atom, tiled_mma

    def gemm_1x4_weights(
        TILE_N,
        TILE_K,
        blk_n,
        arg_p_weight,
        tid,
        issue=False,
        b_tensor=None,
        tiled_mma=None,
        buf_cp_atom_r=None,
    ):
        """gemm_1x4's weight views and register buffers. With ``issue`` the
        first weight tile is loaded here, ahead of the caller's other loads.
        gemm_1x4 passes its own buffer tensor, MMA and copy atom, so a config
        without weight_nt builds the same IR in the same order as before."""
        contiguous_n = TILE_N // 2
        if b_tensor is None:
            b_tensor = fx.rocdl.make_buffer_tensor(arg_p_weight, max_size=False)
        if tiled_mma is None:
            _, tiled_mma = _make_1x4_tiled_mma()
        if buf_cp_atom_r is None:
            buf_cp_atom_r = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), weight_dtype)
        bl_tile = fx.flat_divide(b_tensor, fx.make_tile(contiguous_n, TILE_K))[
            None, None, blk_n * 2 + 0, None
        ]
        br_tile = fx.flat_divide(b_tensor, fx.make_tile(contiguous_n, TILE_K))[
            None, None, blk_n * 2 + 1, None
        ]
        b_g2r = fx.make_tiled_copy_A(buf_cp_atom_r, tiled_mma).get_slice(tid)
        bl_g2r = b_g2r.partition_S(bl_tile)
        br_g2r = b_g2r.partition_S(br_tile)
        bl_frag_st = [
            tiled_mma.make_fragment_A(bl_tile[None, None, 0]),
            tiled_mma.make_fragment_A(bl_tile[None, None, 0]),
        ]
        br_frag_st = [
            tiled_mma.make_fragment_A(br_tile[None, None, 0]),
            tiled_mma.make_fragment_A(br_tile[None, None, 0]),
        ]
        bl_ret_st = [b_g2r.retile(bl_frag_st[0]), b_g2r.retile(bl_frag_st[1])]
        br_ret_st = [b_g2r.retile(br_frag_st[0]), b_g2r.retile(br_frag_st[1])]
        if issue:
            buf_cp_atom_b = fx.make_copy_atom(
                fx.rocdl.BufferCopy128b(w_cache_modifier), weight_dtype
            )
            fx.copy(buf_cp_atom_b, bl_g2r[None, None, None, fx.Int32(0)], bl_ret_st[0])
            fx.copy(buf_cp_atom_b, br_g2r[None, None, None, fx.Int32(0)], br_ret_st[0])
        return bl_g2r, br_g2r, bl_frag_st, br_frag_st, bl_ret_st, br_ret_st

    @flyc.jit
    def gemm_1x4(
        TILE_M,
        TILE_N,
        TILE_K,
        blk_n: int,
        arg_p_input: fx.Tensor,
        arg_p_weight: fx.Tensor,
        lds,
        block_scales=None,
        weights=None,
        k_scale=None,
    ):
        tid = gpu.thread_idx.x
        contiguous_n = TILE_N // 2

        a_tensor = fx.rocdl.make_buffer_tensor(arg_p_input, max_size=False)
        # The caller may have loaded the first weight tile already.
        weights_issued = weights is not None
        if const_expr(not weights_issued):
            b_tensor = fx.rocdl.make_buffer_tensor(arg_p_weight, max_size=False)

        mma_atom, tiled_mma = _make_1x4_tiled_mma()

        a_size_buf = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.get_iter(arg_p_input), fx.make_layout((TILE_M, K), (K, 1))),
            max_size=False,
        )
        a_tile = fx.flat_divide(a_size_buf, fx.make_tile(TILE_M, TILE_K))[
            None, None, 0, None
        ]
        buf_cp_atom_r = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), weight_dtype)
        buf_cp_atom_b = (
            fx.make_copy_atom(fx.rocdl.BufferCopy128b(w_cache_modifier), weight_dtype)
            if const_expr(weight_nt)
            else buf_cp_atom_r
        )
        _val_per_thr = 8 if const_expr(weight_dtype == fx.BFloat16) else 16
        _thrs_k = TILE_K // _val_per_thr
        _thrs_m = 256 // _thrs_k
        g2r_tv_layout = fx.make_layout(
            ((_thrs_k, _thrs_m), (1, _val_per_thr)),
            ((_thrs_m * _val_per_thr, 1), (1, _thrs_m)),
        )
        a_mem_cp_g2r = fx.make_tiled_copy(
            buf_cp_atom_r, g2r_tv_layout, fx.make_tile(_thrs_m, TILE_K)
        )
        _m_per_wave = _thrs_m // 4
        cp_atom_sortid_a = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32)
        tiled_copy_sortid_a = fx.make_tiled_copy(
            cp_atom_sortid_a,
            fx.make_layout(((_thrs_k, _m_per_wave, 4), 1), ((0, 1, _m_per_wave), 0)),
            fx.make_tile(_thrs_m),
        )
        a_index_frag = _read_sorted_index(
            tiled_copy_sortid_a, tid, lds.sorted_lds, index_size=TILE_M
        )
        a_idx = TensorWithIndex(
            a_tensor,
            TILE_M,
            TILE_K,
            a_index_frag,
            a_mem_cp_g2r,
            tid,
        )
        a_mem_thr = a_mem_cp_g2r.get_slice(tid).partition_S(a_tile)
        a_cp_frag = fx.make_fragment_like(a_mem_thr[None, None, None, 0])

        # All indices must be captured before a_ping reuses sorted_lds.
        gpu.barrier()

        if const_expr(weight_dtype == fx.BFloat16):
            swz = fx.SwizzleType.get(3, 3, 3)
        else:
            swz = fx.SwizzleType.get(3, 4, 3)
        a_ping = fx.make_view(
            lds.gemm.a_ping.ptr,
            fx.make_composed_layout(
                fx.static(swz), fx.make_ordered_layout((TILE_M, TILE_K), order=(1, 0))
            ),
        )
        a_pong = fx.make_view(
            lds.gemm.a_pong.ptr,
            fx.make_composed_layout(
                fx.static(swz), fx.make_ordered_layout((TILE_M, TILE_K), order=(1, 0))
            ),
        )

        uni_cp_atom = fx.make_copy_atom(fx.UniversalCopy128b(), weight_dtype)
        a_r2s = fx.make_tiled_copy(
            uni_cp_atom, g2r_tv_layout, fx.make_tile(_thrs_m, TILE_K)
        )
        a_lds_w = [
            a_r2s.get_slice(tid).partition_D(a_ping),
            a_r2s.get_slice(tid).partition_D(a_pong),
        ]
        a_cp_frag_retile = a_r2s.get_slice(tid).retile(a_cp_frag)
        a_lds_r = [
            fx.make_tiled_copy_B(uni_cp_atom, tiled_mma)
            .get_slice(tid)
            .partition_S(a_ping),
            fx.make_tiled_copy_B(uni_cp_atom, tiled_mma)
            .get_slice(tid)
            .partition_S(a_pong),
        ]
        a_frag = tiled_mma.make_fragment_B(a_ping)
        a_frag_retile = (
            fx.make_tiled_copy_B(uni_cp_atom, tiled_mma).get_slice(tid).retile(a_frag)
        )

        if const_expr(not weights_issued):
            weights = gemm_1x4_weights(
                TILE_N,
                TILE_K,
                blk_n,
                arg_p_weight,
                tid,
                b_tensor=b_tensor,
                tiled_mma=tiled_mma,
                buf_cp_atom_r=buf_cp_atom_r,
            )
        bl_g2r, br_g2r, bl_frag_st, br_frag_st, bl_ret_st, br_ret_st = weights

        c_fake_buf = fx.rocdl.make_buffer_tensor(
            fx.make_view(
                fx.get_iter(arg_p_input),
                fx.make_layout((contiguous_n, TILE_M), (TILE_M, 1)),
            ),
            max_size=False,
        )
        c_fake = fx.flat_divide(c_fake_buf, fx.make_tile(contiguous_n, TILE_M))[
            None, None, 0, 0
        ]
        c_gate = tiled_mma.make_fragment_C(c_fake)
        c_up = tiled_mma.make_fragment_C(c_fake)
        c_gate.fill(0)
        c_up.fill(0)

        num_tiles = K // TILE_K

        k_per_mma = 16 if const_expr(weight_dtype == fx.BFloat16) else 32
        _m_reps = fx.size(fx.get_shape(c_gate)[1]).to_py_value()
        _n_reps = fx.size(fx.get_shape(c_gate)[2]).to_py_value()
        mfma_per_gemm = _m_reps * _n_reps * (TILE_K // k_per_mma)
        mem_a_cnt = a_cp_frag.load().numel * weight_dtype.width // 8 // 16
        mem_b_cnt = bl_frag_st[0].load().numel * weight_dtype.width // 8 // 16
        k_iters = TILE_K // (2 * k_per_mma)
        lds_a_cnt = a_frag.load().numel * weight_dtype.width // 8 // 16

        if const_expr(k_scale is not None):
            acc_gate = tiled_mma.make_fragment_C(c_fake)
            acc_up = tiled_mma.make_fragment_C(c_fake)
            ki_per_group = scale_k // (2 * k_per_mma)
        else:
            acc_gate, acc_up = c_gate, c_up

        if const_expr(block_scales is not None):
            # per_1x128: every 128-wide K block has its own scale per token
            # (activations) and per 128 rows (weights). The accumulators hold the
            # running sum divided by the current block's scale, so the MFMAs add
            # each block in place: entering a block the sum is multiplied by
            # scale[previous] / scale[current], and the last block's scale is
            # applied after the loop. The factors come from the LDS tables the
            # kernel filled, one 128-bit and two 32-bit reads per block, so the
            # K loop has no scale load from memory.
            scale_tab_a, scale_tab_w, scale_lane_slot = block_scales
            n_scales = _n_reps + 2
            # Scale blocks per pipeline stage: 2 with the 16-row tile.
            stage_blocks = TILE_K // 128
            scale_st = [
                fx.make_rmem_tensor(
                    fx.make_layout(n_scales * stage_blocks, 1), fx.Float32
                ),
                fx.make_rmem_tensor(
                    fx.make_layout(n_scales * stage_blocks, 1), fx.Float32
                ),
            ]
            scale_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)

            def load_block_factors(k_tile, dst, last=False):
                items = []
                if const_expr(last):
                    # The row after the last block: its plain scales.
                    block_factors(k_tile, items)
                    for _ in range_constexpr(n_scales * (stage_blocks - 1)):
                        items.append(items[0])
                else:
                    for b in range_constexpr(stage_blocks):
                        block_factors(k_tile * stage_blocks + b, items)
                dst.store(Vec.from_elements(items, fx.Float32))

            def block_factors(k_blk, items):
                a_idx0 = k_blk * TILE_M + scale_lane_slot
                if const_expr(_n_reps % 4 == 0):
                    for c in range_constexpr(_n_reps // 4):
                        quad = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32)
                        fx.copy(
                            scale_atom,
                            fx.make_view(
                                fx.get_iter(scale_tab_a) + (a_idx0 + 4 * c),
                                fx.make_layout(4, 1),
                            ),
                            quad,
                        )
                        quad_v = quad.load()
                        for i in range_constexpr(4):
                            items.append(quad_v[i])
                else:
                    for n in range_constexpr(_n_reps):
                        items.append(scale_tab_a[a_idx0 + n])
                items.append(scale_tab_w[k_blk * 2])
                items.append(scale_tab_w[k_blk * 2 + 1])

            def scale_accumulators(read_i, blk=0):
                # Factors: one per token group, then gate and up.
                factors = scale_st[read_i].load()
                base = blk * n_scales
                for n in range_constexpr(_n_reps):
                    for j, acc in ((0, c_gate), (1, c_up)):
                        factor = factors[base + n] * factors[base + _n_reps + j]
                        for m in range_constexpr(_m_reps):
                            acc[None, m, n].store(acc[None, m, n].load() * factor)

        def hot_loop_scheduler():
            mfma_cnt = 2 * mfma_per_gemm
            n_vmem = mem_a_cnt + 2 * mem_b_cnt
            n_dswr = mem_a_cnt
            n_dsrd = lds_a_cnt
            used = 0
            rocdl.sched_dsrd(2)
            for _ in range_constexpr(n_vmem):
                rocdl.sched_dsrd(1)
                rocdl.sched_vmem(1)
                rocdl.sched_mfma(2)
                rocdl.sched_dsrd(1)
                rocdl.sched_mfma(2)
                used += 4
            for _ in range_constexpr(n_dsrd - 2 * n_vmem - 2):
                rocdl.sched_dsrd(1)
                rocdl.sched_mfma(1)
                used += 1
            if const_expr(mfma_cnt - n_dswr * 2 - used > 0):
                rocdl.sched_mfma(mfma_cnt - n_dswr * 2 - used)
            for _ in range_constexpr(n_dswr):
                rocdl.sched_dswr(1)
                rocdl.sched_mfma(2)
                used += 2
            if const_expr(mfma_cnt - used > 0):
                rocdl.sched_mfma(mfma_cnt - used)

        def fold_group(total, partial, w_scales, token_scales):
            fxh.scaled_accumulate(
                total, partial, lambda v, m, n: w_scales[m] * token_scales[n]
            )

        def pipeline_stage(read_i, k_next, do_prefetch):
            write_i = read_i ^ 1
            if const_expr(k_scale is not None):
                k_cur = (
                    k_next - 1 if const_expr(do_prefetch) else fx.Int32(num_tiles - 1)
                )
                tile_scales = k_scale(k_cur)
            if const_expr(block_scales is not None):
                scale_accumulators(read_i)
            if const_expr(do_prefetch):
                if const_expr(block_scales is not None):
                    load_block_factors(k_next, scale_st[write_i])
                a_idx.copy(buf_cp_atom_r, k_next, a_cp_frag)
                fx.copy(
                    buf_cp_atom_b, bl_g2r[None, None, None, k_next], bl_ret_st[write_i]
                )
                fx.copy(
                    buf_cp_atom_b, br_g2r[None, None, None, k_next], br_ret_st[write_i]
                )
            for ki in range_constexpr(k_iters):
                if const_expr(
                    block_scales is not None
                    and ki > 0
                    and (ki * 2 * k_per_mma) % 128 == 0
                ):
                    scale_accumulators(read_i, ki * 2 * k_per_mma // 128)
                fx.copy(
                    uni_cp_atom,
                    a_lds_r[read_i][None, None, ki],
                    a_frag_retile[None, None, ki],
                )
                if const_expr(k_scale is not None and ki % ki_per_group == 0):
                    acc_gate.fill(0)
                    acc_up.fill(0)
                for n in range_constexpr(_n_reps):
                    for m in range_constexpr(_m_reps):
                        for k in range_constexpr(2):
                            fx.mma_atom_call(
                                mma_atom,
                                acc_gate[None, m, n],
                                bl_frag_st[read_i][None, m, (k, ki)],
                                a_frag[None, n, (k, ki)],
                                acc_gate[None, m, n],
                            )
                            fx.mma_atom_call(
                                mma_atom,
                                acc_up[None, m, n],
                                br_frag_st[read_i][None, m, (k, ki)],
                                a_frag[None, n, (k, ki)],
                                acc_up[None, m, n],
                            )
                if const_expr(k_scale is not None and (ki + 1) % ki_per_group == 0):
                    gate_sc, up_sc, tok_sc = tile_scales[ki // ki_per_group]
                    fold_group(c_gate, acc_gate, gate_sc, tok_sc)
                    fold_group(c_up, acc_up, up_sc, tok_sc)
            if const_expr(do_prefetch):
                fx.copy(uni_cp_atom, a_cp_frag_retile, a_lds_w[write_i])
                hot_loop_scheduler()
            rocdl.sched_barrier(0)
            gpu.barrier()

        a_idx.copy(buf_cp_atom_r, fx.Int32(0), a_cp_frag)
        if const_expr(not weights_issued):
            fx.copy(buf_cp_atom_b, bl_g2r[None, None, None, fx.Int32(0)], bl_ret_st[0])
            fx.copy(buf_cp_atom_b, br_g2r[None, None, None, fx.Int32(0)], br_ret_st[0])
        rocdl.s_waitcnt(vmcnt=0)
        fx.copy(uni_cp_atom, a_cp_frag_retile, a_lds_w[0])
        gpu.barrier()
        if const_expr(block_scales is not None):
            # Block 0's factors are 1.
            load_block_factors(fx.Int32(0), scale_st[0])

        acc_init = [c_gate.load(), c_up.load()]
        results = acc_init
        for iv, state in range(0, num_tiles // 2 - 1, 1, init=acc_init):
            c_gate.store(state[0])
            c_up.store(state[1])
            kb = fx.Int32(iv * 2)
            pipeline_stage(0, kb + 1, True)
            pipeline_stage(1, kb + 2, True)
            results = yield [c_gate.load(), c_up.load()]
        c_gate.store(results[0])
        c_up.store(results[1])
        kb = fx.Int32(num_tiles - 2)
        pipeline_stage(0, kb + 1, True)
        pipeline_stage(1, fx.Int32(0), False)
        if const_expr(block_scales is not None):
            load_block_factors(fx.Int32(bs_rows), scale_st[0], last=True)
            scale_accumulators(0)
        return c_gate, c_up

    def _apply_1x4_fp8_dequant(
        c_gate_frag,
        c_up_frag,
        tid,
        expert_id,
        blk_n,
        contiguous_n,
        asc_idx,
        M,
        p_w_scale,
        p_a_scale,
    ):
        if const_expr(act_quant_type == "ptpc"):
            m_reps = fx.size(fx.get_shape(c_gate_frag)[1]).to_py_value()
            n_reps = fx.size(fx.get_shape(c_gate_frag)[2]).to_py_value()
            if const_expr(weight_quant_type == "ptpc"):
                scale_gate = fx.make_view(
                    fxh._as_ptr(p_w_scale) + expert_id * N + blk_n * contiguous_n,
                    fx.make_layout(contiguous_n, 1),
                )
                scale_up = fx.make_view(
                    fxh._as_ptr(p_w_scale)
                    + expert_id * N
                    + N // 2
                    + blk_n * contiguous_n,
                    fx.make_layout(contiguous_n, 1),
                )
                cp_atom_scale = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
                scale_copy = fx.make_tiled_copy(
                    cp_atom_scale,
                    fx.make_layout(((16, 4, 4), 4), ((0, 4, 16), 1)),
                    fx.make_tile(64),
                )
                sg_thr = scale_copy.get_slice(tid).partition_S(scale_gate)
                su_thr = scale_copy.get_slice(tid).partition_S(scale_up)
                gate_scale = fx.make_fragment_like(sg_thr)
                up_scale = fx.make_fragment_like(su_thr)
                fx.copy(cp_atom_scale, sg_thr, gate_scale)
                fx.copy(cp_atom_scale, su_thr, up_scale)
            else:
                b_scalar = fx.make_view(
                    fxh._as_ptr(p_w_scale) + expert_id, fx.make_layout(1, 1)
                )[0]

            a_scale_tensor = fx.rocdl.make_buffer_tensor(
                fx.make_view(
                    fx.recast_iter(fx.Float32, fxh._as_ptr(p_a_scale)),
                    fx.make_layout(M, 1),
                ),
                max_size=False,
            )
            a_sc_n = [
                a_scale_tensor[asc_idx[0, n] & 0xFFFFFF]
                for n in range_constexpr(n_reps)
            ]
            for m in range_constexpr(m_reps):
                if const_expr(weight_quant_type == "ptpc"):
                    sg_v = gate_scale[None, m].load()
                    su_v = up_scale[None, m].load()
                for n in range_constexpr(n_reps):
                    a_sc = a_sc_n[n]
                    cg = c_gate_frag[None, m, n].load()
                    cu = c_up_frag[None, m, n].load()
                    cg_items = []
                    cu_items = []
                    for v in range_constexpr(4):
                        if const_expr(weight_quant_type == "ptpc"):
                            sg = sg_v[v]
                            su = su_v[v]
                        else:
                            sg = b_scalar
                            su = b_scalar
                        cg_items.append(cg[v] * sg * a_sc)
                        cu_items.append(cu[v] * su * a_sc)
                    c_gate_frag[None, m, n].store(
                        Vec.from_elements(cg_items, fx.Float32)
                    )
                    c_up_frag[None, m, n].store(Vec.from_elements(cu_items, fx.Float32))
        elif const_expr(act_quant_type == "per_tensor"):
            b_scale = fx.make_view(
                fxh._as_ptr(p_w_scale) + expert_id, fx.make_layout(1, 1)
            )[0]
            a_scale0 = fx.make_view(
                fx.recast_iter(fx.Float32, fxh._as_ptr(p_a_scale)), fx.make_layout(1, 1)
            )[0]
            scale = b_scale * a_scale0
            c_gate_frag.store(c_gate_frag.load() * scale)
            c_up_frag.store(c_up_frag.load() * scale)

    @flyc.kernel
    def moe_2stage_gateup_splitk(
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

        arg_p_input = fx.make_view(fxh._as_ptr(p_input), fx.make_layout((M, K), (K, 1)))
        num_valid_buf = fx.make_view(
            fx.recast_iter(fx.Int32, fxh._as_ptr(p_num_valid_ids)), fx.make_layout(1, 1)
        )
        max_valid_id = num_valid_buf[0]
        if const_expr(weight_dtype != fx.BFloat16):
            p_weight = fx.recast_iter(fx.Uint8, fxh._as_ptr(p_weight))
        if e_idx * BLOCK_TILE_SIZE_M < max_valid_id:
            lds = fx.SharedAllocator().allocate(SharedStorage)
            lds.sorted_lds = lds.sorted_lds.peek()
            lds.c_reduce_lds = lds.c_reduce_lds.peek()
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
            contiguous_n = 64 if const_expr(BLOCK_TILE_SIZE_N % 128 == 0) else 32

            arg_p_weight = _make_gateup_weight_view(p_weight, expert_id, contiguous_n)

            sorted_ids_buf = fx.rocdl.make_buffer_tensor(
                arg_p_sorted_ids, max_size=False
            )
            if tid < BLOCK_TILE_SIZE_M:
                lds_view = fx.make_view(
                    lds.sorted_lds.ptr, fx.make_layout(BLOCK_TILE_SIZE_M, 1)
                )
                lds_view[tid] = sorted_ids_buf[tid]
            gpu.barrier()

            cp_atom_w = fx.make_copy_atom(
                (
                    fx.rocdl.BufferCopy64b()
                    if const_expr(BLOCK_TILE_SIZE_N % 128 == 0)
                    else fx.rocdl.BufferCopy32b()
                ),
                fx.BFloat16,
            )
            c_tiled_g = fx.make_tiled_copy(
                cp_atom_w,
                fx.make_layout(
                    ((16, 4, 4), contiguous_n // 16), ((contiguous_n, 1, 4), 16)
                ),
                fx.make_tile(16, contiguous_n),
            )
            arg_p_output = fx.make_view(
                fxh._as_ptr(p_output),
                fx.make_layout((M, TOPK, N // 2), (TOPK * N // 2, N // 2, 1)),
            )
            out_tensor = fx.rocdl.make_buffer_tensor(
                arg_p_output,
                max_size=False,
                num_records_bytes=fx.Int64(M)
                * (TOPK * N // 2 * fx.BFloat16.width // 8),
            )
            tiled_copy_sortid_lds = fx.make_tiled_copy(
                fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32),
                fx.make_layout(((16, 16), 1), ((0, 1), 0)),
                fx.make_tile(16),
            )
            c_index_frag = _read_sorted_index(
                tiled_copy_sortid_lds, tid, lds.sorted_lds
            )
            c_tensor = TensorWithIndex(
                out_tensor,
                BLOCK_TILE_SIZE_M,
                BLOCK_TILE_SIZE_N // 2,
                c_index_frag,
                c_tiled_g,
                tid,
                is_read_from_mem=False,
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
                k_scale=_splitk_scale(tid, p_w_scale, expert_id, blk_n, contiguous_n),
            )

            route_weight = None
            if const_expr(mul_routed_weight):
                route_weight = _load_route_weights(
                    p_sorted_weights, e_idx, tid, tiled_copy_sortid_lds
                ).load()
            c_frag_bf16 = _apply_scale_gateup_bf16(
                c_frag, tid, expert_id, blk_n, contiguous_n, p_w_scale, route_weight
            )

            c_tensor.copy(
                cp_atom_w, blk_n, c_tiled_g.get_slice(tid).retile(c_frag_bf16)
            )

    @flyc.kernel
    def moe_2stage_gateup_batch1(
        p_input: fx.Pointer,
        p_weight: fx.Pointer,
        p_output: fx.Pointer,
        p_topk_ids: fx.Pointer,
        p_clear_output: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_num_local_tokens: fx.Pointer,
    ):
        tid = gpu.thread_idx.x
        blk_n = gpu.block_idx.x
        e_idx = gpu.block_idx.y
        batch_idx = gpu.block_idx.z
        route_idx = batch_idx * TOPK + e_idx

        arg_p_input = fx.make_view(
            fxh._as_ptr(p_input) + fx.Int64(batch_idx) * K,
            fx.make_layout((1, K), (K, 1)),
        )
        if const_expr(weight_dtype != fx.BFloat16):
            p_weight = fx.recast_iter(fx.Uint8, fxh._as_ptr(p_weight))
        arg_p_expert_ids = fx.recast_iter(fx.Int32, fxh._as_ptr(p_topk_ids))
        expert_id = arg_p_expert_ids[route_idx]
        if const_expr(has_num_local_tokens):
            # Rows at and past the count (CUDA-graph padding) run no route.
            num_rows = fx.recast_iter(fx.Int32, fxh._as_ptr(p_num_local_tokens))[0]
            expert_id = (fx.Int32(batch_idx) < num_rows).select(expert_id, fx.Int32(-1))
        if const_expr(E is not None):
            # An id at or past the expert count is no route, as sorting drops it.
            expert_id = (expert_id < E).select(expert_id, fx.Int32(-1))
        if const_expr(aligned_blocks):
            lds = fx.SharedAllocator().allocate(SharedStorage)
            lds.c_reduce_lds = lds.c_reduce_lds.peek()
            lds.a = lds.a.peek()
        else:
            lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        contiguous_n = min(64, BLOCK_TILE_SIZE_N // 2)

        # Routing gives pad rows expert -1, which sorting would drop.
        if expert_id >= 0:
            arg_p_weight = _make_gateup_weight_view(p_weight, expert_id, contiguous_n)

            block_scale = None
            if const_expr(aligned_blocks):
                # a1 takes its per-1x128 e4m3 rounding here, not in a quant launch.
                fxh.block_quant_to_lds(
                    arg_p_input, K, lds.a.a_scale_lds.ptr, lds.a.a_lds.ptr, tid, 256
                )

                def _gateup_scale_row(atom):
                    # Tile columns: contiguous_n gate channels, then their up ones.
                    is_up = (16 * atom) // contiguous_n
                    column = fx.Int32(blk_n) * contiguous_n + (16 * atom) % contiguous_n
                    return column // fxh.BLOCK_SCALE_K + is_up * (N // 256)

                block_scale = fxh.BlockScale(
                    lds.a.a_lds.ptr,
                    lds.a.a_scale_lds.ptr,
                    fx.recast_iter(fx.Float32, fxh._as_ptr(p_w_scale))
                    + expert_id * ((N // 128) * (K // 128)),
                    _gateup_scale_row,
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
                k_scale=_splitk_scale(tid, p_w_scale, expert_id, blk_n, contiguous_n),
            )

            route_weight = None
            if const_expr(mul_routed_weight):
                # p_clear_output holds topk_weight here, one f32 per route.
                route_weight = [
                    fx.recast_iter(fx.Float32, fxh._as_ptr(p_clear_output))[route_idx]
                ]
            c_frag_bf16 = _apply_scale_gateup_bf16(
                c_frag, tid, expert_id, blk_n, contiguous_n, p_w_scale, route_weight
            )

            arg_p_output = fx.make_view(
                fxh._as_ptr(p_output) + fx.Int64(batch_idx) * TOPK * (N // 2),
                fx.make_layout((1, TOPK, N // 2), (TOPK * N // 2, N // 2, 1)),
            )
            out_tensor = fx.rocdl.make_buffer_tensor(
                arg_p_output,
                max_size=False,
                num_records_bytes=1 * TOPK * N // 2 * fx.BFloat16.width // 8,
            )
            cp_atom_w = fx.make_copy_atom(
                (
                    fx.rocdl.BufferCopy64b()
                    if const_expr(BLOCK_TILE_SIZE_N % 128 == 0)
                    else (
                        fx.rocdl.BufferCopy32b()
                        if const_expr(BLOCK_TILE_SIZE_N >= 64)
                        else fx.rocdl.BufferCopy16b()
                    )
                ),
                fx.BFloat16,
            )
            c_tiled_g = fx.make_tiled_copy(
                cp_atom_w,
                fx.make_layout(
                    ((16, 4, 4), max(1, contiguous_n // 16)),
                    ((max(1, contiguous_n), 1, 4), 16),
                ),
                fx.make_tile(16, max(16, contiguous_n)),
            )
            c_tile = fx.flat_divide(
                out_tensor[None, e_idx, None],
                fx.make_tile(BLOCK_TILE_SIZE_M, BLOCK_TILE_SIZE_N // 2),
            )[None, None, None, blk_n]
            c_dst = c_tiled_g.get_slice(tid).partition_S(c_tile)
            c_src = c_tiled_g.get_slice(tid).retile(c_frag_bf16)

            fx.copy(cp_atom_w, c_src, c_dst[None, None, None, 0])

        if const_expr(fused_down_clear):
            clear_blocks = (N + BLOCK_TILE_SIZE_N - 1) // BLOCK_TILE_SIZE_N
            clear_threads = clear_blocks * 256
            clear_rounds = (K // 8 + clear_threads - 1) // clear_threads
            for clear_round in range_constexpr(clear_rounds):
                clear_idx = blk_n * 256 + tid + clear_round * clear_threads
                if e_idx == 0 and clear_idx < K // 8:
                    clear_output = fx.make_view(
                        fxh._as_ptr(p_clear_output)
                        + fx.Int64(batch_idx) * K
                        + fx.Int64(clear_idx) * 8,
                        fx.make_layout(8, 1),
                    )
                    clear_frag = fx.make_fragment_like(clear_output)
                    clear_frag.fill(0)
                    fx.copy(
                        fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16),
                        clear_frag,
                        clear_output,
                    )

    @flyc.kernel
    def moe_2stage_gateup_prefill_1x4(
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
        tid = gpu.thread_idx.x
        blk_n = gpu.block_idx.x
        e_idx = gpu.block_idx.y

        if const_expr(weight_dtype != fx.BFloat16):
            in_ptr = fx.recast_iter(weight_dtype, fxh._as_ptr(p_input))
        else:
            in_ptr = fxh._as_ptr(p_input)
        arg_p_input = fx.make_view(in_ptr, fx.make_layout((M, K), (K, 1)))
        num_valid_buf = fx.make_view(
            fx.recast_iter(fx.Int32, fxh._as_ptr(p_num_valid_ids)), fx.make_layout(1, 1)
        )
        max_valid_id = num_valid_buf[0]
        if const_expr(weight_dtype != fx.BFloat16):
            p_weight = fx.recast_iter(weight_dtype, fxh._as_ptr(p_weight))
        if e_idx * BLOCK_TILE_SIZE_M < max_valid_id:
            lds = fx.SharedAllocator().allocate(SharedStorage)
            lds.sorted_lds = lds.sorted_lds.peek()
            lds.gemm = lds.gemm.peek()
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

            contiguous_n = BLOCK_TILE_SIZE_N // 2
            arg_p_weight = _make_gateup_weight_view(p_weight, expert_id, contiguous_n)
            weights = None
            if const_expr(weight_nt):
                # The first weight tile needs the expert only: load it while
                # the routing and the block scales are read.
                weights = gemm_1x4_weights(
                    BLOCK_TILE_SIZE_N, TILE_K, blk_n, arg_p_weight, tid, issue=True
                )

            sorted_ids_buf = fx.rocdl.make_buffer_tensor(
                arg_p_sorted_ids, max_size=False
            )
            if tid < BLOCK_TILE_SIZE_M:
                lds_view = fx.make_view(
                    lds.sorted_lds.ptr, fx.make_layout(BLOCK_TILE_SIZE_M, 1)
                )
                lds_view[tid] = sorted_ids_buf[tid]
            gpu.barrier()

            # Capture scatter indices before a_ping reuses sorted_lds.
            arg_p_output = fx.make_view(
                fxh._as_ptr(p_output),
                fx.make_layout((M, TOPK, N // 2), (TOPK * N // 2, N // 2, 1)),
            )
            out_tensor = fx.rocdl.make_buffer_tensor(
                arg_p_output,
                max_size=False,
                num_records_bytes=fx.Int64(M)
                * (TOPK * N // 2 * fx.BFloat16.width // 8),
            )
            buf_atom_w128 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.BFloat16)
            if const_expr(BLOCK_TILE_SIZE_M == 16):
                # One wave per 32 output channels; every wave reads all 16 rows.
                c_rw_copy = fx.make_tiled_copy(
                    buf_atom_w128,
                    fx.make_layout(((4, 16, 4), 8), ((128, 1, 512), 16)),
                    fx.make_tile(16, 128),
                )
                c_index_copy = fx.make_tiled_copy(
                    fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32),
                    fx.make_layout(((4, 16, 4), 1), ((0, 1, 0), 0)),
                    fx.make_tile(16),
                )
            else:
                c_rw_copy = fx.make_tiled_copy(
                    buf_atom_w128,
                    fx.make_layout(((4, 16, 2, 2), 8), ((256, 1, 16, 1024), 32)),
                    fx.make_tile(32, 64),
                )
                c_index_copy = fx.make_tiled_copy(
                    fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32),
                    fx.make_layout(((4, 16, 2, 2), 1), ((0, 1, 16, 0), 0)),
                    fx.make_tile(32),
                )
            c_out_index_frag = _read_sorted_index(c_index_copy, tid, lds.sorted_lds)
            if const_expr(fuse_quant):
                # The output is the Down's input: FP8 [M, TOPK, N/2], then its
                # Float32 per-1x128 scales [M * TOPK, N/2/128] in the same buffer.
                q_blocks = (N // 2) // 128
                q_words = fx.rocdl.make_buffer_tensor(
                    fx.make_view(
                        fx.recast_iter(fx.Int32, fxh._as_ptr(p_output)),
                        fx.make_layout(M * (TOPK * (N // 8)), 1),
                    ),
                    max_size=False,
                    num_records_bytes=fx.Int64(M) * (TOPK * (N // 2)),
                )
                q_scales = fx.rocdl.make_buffer_tensor(
                    fx.make_view(
                        fx.recast_iter(fx.Float32, fxh._as_ptr(p_output))
                        + fx.Int64(M) * (TOPK * (N // 8)),
                        fx.make_layout(M * (TOPK * q_blocks), 1),
                    ),
                    max_size=False,
                    num_records_bytes=fx.Int64(M) * (TOPK * q_blocks * 4),
                )
            c_out = TensorWithIndex(
                out_tensor,
                BLOCK_TILE_SIZE_M,
                contiguous_n,
                c_out_index_frag,
                c_rw_copy,
                tid,
                is_read_from_mem=False,
                TOPK=TOPK,
            )

            asc_idx = None
            if const_expr(
                weight_dtype != fx.BFloat16 and (act_quant_type == "ptpc" or checkpoint)
            ):
                asc_index_copy = fx.make_tiled_copy(
                    fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32),
                    fx.make_layout(((16, 4, 4), 1), ((1, 0, 0), 0)),
                    fx.make_tile(16),
                )
                cp_atom_idx = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32)
                asc_lds = fx.make_view(
                    lds.sorted_lds.ptr, fx.make_layout(BLOCK_TILE_SIZE_M, 1)
                )
                asc_thr = asc_index_copy.get_slice(tid).partition_S(asc_lds)
                asc_idx = fx.make_fragment_like(asc_thr)
                fx.copy(cp_atom_idx, asc_thr, asc_idx)

            block_scales = None
            k_scale = None
            if const_expr(checkpoint):
                k_groups = K // scale_k
                groups_per_tile = TILE_K // scale_k
                a_scales = fx.rocdl.make_buffer_tensor(
                    fx.make_view(
                        fxh._as_ptr(p_a_scale, fx.Float32),
                        fx.make_layout(M * k_groups, 1),
                    ),
                    max_size=False,
                )
                tokens = [
                    (asc_idx[0, n] & 0xFFFFFF) * k_groups
                    for n in range_constexpr(BLOCK_TILE_SIZE_M // 16)
                ]
                rows = [
                    _checkpoint_scale_row(
                        p_w_scale, expert_id, blk_n * contiguous_n + m * 64
                    )
                    for m in range_constexpr(contiguous_n // 64)
                ]

                def k_scale(k_tile):
                    scales = []
                    for j in range_constexpr(groups_per_tile):
                        group = k_tile * groups_per_tile + j
                        k_block = group * scale_k // checkpoint_block
                        gate = [fxh.load_f32(row + k_block) for row in rows]
                        up = [
                            fxh.load_f32(row + gate_blocks * k_blocks_w + k_block)
                            for row in rows
                        ]
                        scales.append((gate, up, [a_scales[t + group] for t in tokens]))
                    return scales

            if const_expr(aligned_blocks):
                # Activation scales are [M, K/128]; weight scales are
                # [E, N/128, K/128] over the unshuffled gate-then-up rows.
                k_blocks = K // 128
                n_blocks = N // 128
                bm_shift = BLOCK_TILE_SIZE_M.bit_length() - 1
                a_scale_tensor = fx.rocdl.make_buffer_tensor(
                    fx.make_view(
                        fx.recast_iter(fx.Float32, fxh._as_ptr(p_a_scale)),
                        fx.make_layout(M * k_blocks, 1),
                    ),
                    max_size=False,
                )
                gate_blk = blk_n if const_expr(contiguous_n == 128) else blk_n >> 1
                w_scale = fx.make_view(
                    fx.recast_iter(fx.Float32, fxh._as_ptr(p_w_scale))
                    + expert_id * (n_blocks * k_blocks),
                    fx.make_layout(n_blocks * k_blocks, 1),
                )
                scale_tab_a = fx.make_view(
                    lds.gemm.scales.ptr, fx.make_layout(bs_a_elems, 1)
                )
                scale_tab_w = fx.make_view(
                    lds.gemm.scales.ptr + bs_a_elems,
                    fx.make_layout(2 * (bs_rows + 1), 1),
                )
                # Floors keep the factors finite for a zero scale (an all-zero
                # weight block, a pad row), whose products are zero. The floor
                # is below every scale a quantizer writes (absmax floored at
                # 1e-10, over 240: 4.17e-13), so a scale of a tiny nonzero
                # group is used as it is; sum / (floor * floor) stays inside
                # fp32.
                scale_floor = fx.Float32(4e-13)

                def floored(value):
                    # maxnumf is one v_max_f32; maximumf adds a NaN compare.
                    return fx.Float32(fx.arith.maxnumf(value, scale_floor))

                def table_slot(token):
                    # Each lane reads its token groups' factors as one row chunk.
                    return (token & 15) * (BLOCK_TILE_SIZE_M // 16) + (token >> 4)

                sorted_view = fx.make_view(
                    lds.sorted_lds.ptr, fx.make_layout(BLOCK_TILE_SIZE_M, 1)
                )
                fill_token = tid & (BLOCK_TILE_SIZE_M - 1)
                fill_base = (sorted_view[fill_token] & 0xFFFFFF) * k_blocks
                fill_slot = table_slot(fill_token)
                fill_first = tid >> bm_shift
                # Block 0 has no previous block: its factor is 1 (the sums are
                # zero there). Rows past K/128 are padding and never read.
                for i in range_constexpr(bs_rows // bs_fill_split):
                    k_blk = fill_first + bs_fill_split * i
                    prev_blk = (k_blk > 0).select(k_blk - 1, k_blk)
                    cur = floored(a_scale_tensor[fill_base + k_blk])
                    prev = floored(a_scale_tensor[fill_base + prev_blk])
                    scale_tab_a[k_blk * BLOCK_TILE_SIZE_M + fill_slot] = (
                        prev * rocdl.rcp(T.f32, _raw(cur))
                    )
                if tid < BLOCK_TILE_SIZE_M:
                    last_scale = floored(a_scale_tensor[fill_base + (k_blocks - 1)])
                    scale_tab_a[bs_rows * BLOCK_TILE_SIZE_M + fill_slot] = last_scale
                if tid < k_blocks:
                    w_prev_blk = (tid > 0).select(tid - 1, 0)
                    for j in range_constexpr(2):
                        row = (gate_blk + j * (n_blocks // 2)) * k_blocks
                        scale_tab_w[tid * 2 + j] = floored(
                            w_scale[row + w_prev_blk]
                        ) * rocdl.rcp(T.f32, _raw(floored(w_scale[row + tid])))
                if tid < 2:
                    scale_tab_w[tid + 2 * bs_rows] = floored(
                        w_scale[
                            (gate_blk + tid * (n_blocks // 2)) * k_blocks
                            + (k_blocks - 1)
                        ]
                    )
                block_scales = (scale_tab_a, scale_tab_w, table_slot(tid & 15))

            c_gate_frag, c_up_frag = gemm_1x4(
                BLOCK_TILE_SIZE_M,
                BLOCK_TILE_SIZE_N,
                TILE_K,
                blk_n,
                arg_p_input,
                arg_p_weight,
                lds,
                block_scales=block_scales,
                weights=weights,
                k_scale=k_scale,
            )

            if const_expr(weight_dtype != fx.BFloat16):
                _apply_1x4_fp8_dequant(
                    c_gate_frag,
                    c_up_frag,
                    tid,
                    expert_id,
                    blk_n,
                    contiguous_n,
                    asc_idx,
                    M,
                    p_w_scale,
                    p_a_scale,
                )

            if const_expr(mul_routed_weight):
                route_weight = _load_route_weights(
                    p_sorted_weights,
                    e_idx,
                    tid,
                    fx.make_tiled_copy(
                        fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32),
                        fx.make_layout(((16, 4, 4), 1), ((1, 0, 0), 0)),
                        fx.make_tile(16),
                    ),
                )
                # A lane holds one route per 16-row group.
                n_reps = fx.size(fx.get_shape(c_gate_frag)[2]).to_py_value()
                for n in range_constexpr(n_reps):
                    weight = route_weight[0, n]
                    for frag in (c_gate_frag, c_up_frag):
                        frag[None, None, n].store(frag[None, None, n].load() * weight)

            c_out_bf16 = _gateup_pair_bf16(c_gate_frag, c_up_frag)

            _, _tiled_mma = _make_1x4_tiled_mma()
            cshuf_atom_w = fx.make_copy_atom(fx.UniversalCopy64b(), fx.BFloat16)
            cshuf_atom_r = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
            cshuf_ptr = fx.recast_iter(fx.BFloat16, lds.gemm.a_ping.ptr)
            # Aliased transpose views require the same BF16 swizzle.
            swz_c = fx.SwizzleType.get(3, 3, 3)
            lds_c_store = fx.make_view(
                cshuf_ptr,
                fx.make_composed_layout(
                    fx.static(swz_c),
                    fx.make_ordered_layout(
                        (contiguous_n, BLOCK_TILE_SIZE_M), order=(0, 1)
                    ),
                ),
            )
            lds_c = fx.make_view(
                cshuf_ptr,
                fx.make_composed_layout(
                    fx.static(swz_c),
                    fx.make_ordered_layout(
                        (BLOCK_TILE_SIZE_M, contiguous_n), order=(1, 0)
                    ),
                ),
            )

            gpu.barrier()  # Finish gemm_1x4's LDS reads before reusing GemmBuffers.
            store_c = fx.make_tiled_copy_C(cshuf_atom_w, _tiled_mma).get_slice(tid)
            fx.copy(
                cshuf_atom_w,
                store_c.retile(c_out_bf16),
                store_c.partition_D(lds_c_store),
            )
            gpu.barrier()
            rd = fx.make_fragment_like(c_rw_copy.get_slice(tid).partition_S(lds_c))
            fx.copy(cshuf_atom_r, c_rw_copy.get_slice(tid).partition_S(lds_c), rd)
            if const_expr(fuse_quant):
                # Per-1x128 FP8 quantization of this tile's 16 x 128 BF16 values,
                # as the HIP per-group quant does it: scale = max(amax, floor) /
                # 240 and an exact reciprocal. A row's 128 values are held by 16
                # threads (4 lanes in each wave), 8 values each.
                rd_layout = fx.get_layout(rd)
                rd_vals = [
                    rd[fx.idx2crd(i, rd_layout)].to(fx.Float32)
                    for i in range_constexpr(8)
                ]
                q_row = (tid >> 2) & 15
                chunk_max = fx.Float32(0.0)
                for i in range_constexpr(8):
                    chunk_max = chunk_max.maximumf(rd_vals[i]).maximumf(-rd_vals[i])
                # a_pong is free: the K loop is done and the CShuffle uses a_ping.
                # (The array is 16-byte aligned, whatever its FP8 pointer says.)
                q_lds = lds.gemm.a_pong.ptr
                q_maxima = fx.make_view(
                    fx.recast_iter(
                        fx.PointerType.get(fx.Float32.ir_type, q_lds.memspace, 16),
                        q_lds,
                    ),
                    fx.make_layout(256, 1),
                )
                q_maxima[q_row * 16 + (tid >> 6) * 4 + (tid & 3)] = chunk_max
                gpu.barrier()
                q_amax = fx.Float32(q_maxima[q_row * 16])
                for i in range_constexpr(1, 16):
                    q_amax = q_amax.maximumf(fx.Float32(q_maxima[q_row * 16 + i]))
                q_scale = fxh.block_scale_of(q_amax)
                # v_rcp_f32 is 1 ulp off, enough to move a value on a rounding tie.
                q_inv = fx.Float32(1.0) / q_scale
                q_packed = [
                    fx.Int32(fxh.pack_e4m3(rd_vals[4 * half : 4 * half + 4], q_inv))
                    for half in range_constexpr(2)
                ]
                q_frag = fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Int32)
                q_frag.store(Vec.from_elements(q_packed, fx.Int32))
                q_sid = c_out_index_frag[0, 0]
                q_out_row = (q_sid & 0xFFFFFF) * TOPK + (q_sid >> 24)
                q_word = (
                    q_out_row * (N // 8)
                    + blk_n * (contiguous_n // 4)
                    + ((tid >> 6) * 8 + (tid & 3) * 2)
                )
                fx.copy(
                    fx.make_copy_atom(fx.rocdl.BufferCopy(64), fx.Int32),
                    q_frag,
                    fx.make_view(fx.get_iter(q_words) + q_word, fx.make_layout(2, 1)),
                )
                if (tid & 0xC3) == 0:
                    q_scale_frag = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Float32)
                    q_scale_frag.store(Vec.from_elements([q_scale], fx.Float32))
                    fx.copy(
                        fx.make_copy_atom(fx.rocdl.BufferCopy(32), fx.Float32),
                        q_scale_frag,
                        fx.make_view(
                            fx.get_iter(q_scales) + (q_out_row * q_blocks + blk_n),
                            fx.make_layout(1, 1),
                        ),
                    )
            else:
                c_out.copy(buf_atom_w128, blk_n, rd)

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
        moe_2stage_gateup_splitk(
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
            block=(256, 1, 1),
            stream=stream,
        )

    @flyc.jit
    def launch_batch1(
        p_input: fx.Pointer,
        p_weight: fx.Pointer,
        p_output: fx.Pointer,
        p_topk_ids: fx.Pointer,
        p_clear_output: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_num_local_tokens: fx.Pointer,
        task_num: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        num_n_blocks = fxh.div_up(N, BLOCK_TILE_SIZE_N)
        batch_size = task_num // TOPK
        # Other launchers take the routing weights in the p_clear_output position,
        # and so does this one when mul_routed_weight is set.
        moe_2stage_gateup_batch1(
            p_input,
            p_weight,
            p_output,
            p_topk_ids,
            p_clear_output,
            p_w_scale,
            p_num_local_tokens,
        ).launch(
            grid=(num_n_blocks, TOPK, batch_size),
            block=(256, 1, 1),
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
        num_n_blocks = fxh.div_up(N, BLOCK_TILE_SIZE_N)
        if const_expr(E is not None) and M * TOPK <= E:
            task_num = M * TOPK
        moe_2stage_gateup_prefill_1x4(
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
            grid=(num_n_blocks, task_num, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    if const_expr(alg == "prefill_1x4"):
        return launch_prefill_1x4
    if const_expr(alg == "batch1"):
        return launch_batch1
    return launch_splitk
