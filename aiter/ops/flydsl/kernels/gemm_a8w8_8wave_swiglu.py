# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
# Modifications Copyright (C) 2026 Advanced Micro Devices, Inc.

"""The 8-wave a8w8 ptpc GEMM (gfx950) with a SwiGLU epilogue.

The gate-up GEMM of a SwiGLU feed-forward, with silu(gate) * up applied to the
fp32 accumulators and written as bf16. The kernel runs the stock kernel's
_Pipeline8w with the second B half reading the up rows of the same output
columns.

The epilogue computes SiLU on the hardware exp2 and reciprocal and writes the
bf16 values that g / (1 + exp(-g)) * u rounds to (swiglu_bf16_pair).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import scf
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels.gemm_a8w8_8wave import (
    _make_lds_storage,
    _Pipeline8w,
    _wave_row_barrier,
)
from aiter.ops.flydsl.kernels.kernels_common import (
    LOG2E,
    ceildiv,
    set_slp_vectorize_once_used,
)

# For every fp32 g above SILU_G_FLUSH, silu_mul_fast and silu_mul_exact at
# u = 1 give bitwise equal quotients, or quotients within the bound below. The
# bound covers their gap plus one rounding of each line's multiply by u, as a
# fraction of the fast quotient:
#   b(g) = SILU_BOUND_A + SILU_BOUND_B * max(-g, 0).
#
# SILU_BOUND_B covers the rounding of g * -log2 e before v_exp_f32,
# SILU_BOUND_A the other roundings and the exp and reciprocal errors. The op
# test checks the bound at every such g (run_fp8_8wave_swiglu_silu_checks in
# op_tests/test_gemm_a8w8.py).
#
# From about g = -87.34 down, 1 + exp2(g * -log2 e) exceeds 2^126 and
# v_rcp_f32 flushes its result to zero. SILU_G_FLUSH, -87, flags values from a
# little above that point.
SILU_BOUND_A = 2e-6
SILU_BOUND_B = 1.6e-7
SILU_G_FLUSH = -87.0
# llvm.is.fpclass test bits: NaN, +-inf, +-subnormal.
_FPCLASS_NAN_INF_SUBNORMAL = 0x3 | 0x4 | 0x200 | 0x10 | 0x80


def silu_mul_exact(g, u):
    """silu(g) * u as the epilogue defines it: g / (1 + exp(-g)) * u on expf
    and the IEEE divide, no fast-math flags."""
    return g / (fx.Float32(1.0) + fx.exp(fx.Float32(0.0) - g)) * u


def silu_mul_fast(g, u):
    """silu(g) * u on v_exp_f32 and v_rcp_f32, the sigmoid of kernels/act.py.
    Not shared with act.py: SILU_BOUND_A and SILU_BOUND_B hold for this
    sequence only."""
    e = fx.exp2(g * fx.Float32(-LOG2E), fastmath="afn")
    r = fx.Float32(rocdl.rcp(T.f32, as_ir_value(fx.Float32(1.0) + e)))
    return g * r * u


def pack_bf16_pair(a, b):
    """bf16(a) in the low half of an i32, bf16(b) in the high half."""
    pair = Vec.from_elements([a, b], dtype=fx.Float32).to(fx.BFloat16)
    return pair.bitcast(fx.Int32)[0]


def swiglu_bf16_pair(g0, u0, g1, u1):
    """silu(g) * u of two values of a lane in bf16, packed by pack_bf16_pair
    and equal bit for bit to the rounding of silu_mul_exact; and whether the
    wave took silu_mul_exact for them.

    Each y = silu_mul_fast(g, u) is bracketed by y (1 -+ b(g)), each end
    rounded once by an fma. Rounding to bf16 is monotonic, so where both ends
    round to the same bf16, the exact value, which lies between them, rounds
    to it too; the upper end also keeps a zero's sign.

    A value is flagged when its ends round apart (a zero's sign aside), when
    g <= SILU_G_FLUSH, or when y is NaN, infinite or subnormal, where the bound
    does not hold.

    If any lane of the wave flags a value, the wave computes its pair by
    silu_mul_exact in one wave-uniform branch.
    """
    gs, us = (g0, g1), (u0, u1)
    ys = [silu_mul_fast(g, u) for g, u in zip(gs, us)]
    los, his, bad = [], [], None
    for y, g in zip(ys, gs):
        b = fx.math.fma(
            fx.max(-g, fx.Float32(0.0), propagate_nan=False),
            fx.Float32(SILU_BOUND_B),
            fx.Float32(SILU_BOUND_A),
        )
        los.append(fx.math.fma(y, -b, y))
        his.append(fx.math.fma(y, b, y))
        odd = fx.Boolean(
            _llvm.intr_is_fpclass(
                fx.Boolean.ir_type, as_ir_value(y), _FPCLASS_NAN_INF_SUBNORMAL
            )
        )
        flag = odd | (g <= fx.Float32(SILU_G_FLUSH))
        bad = flag if bad is None else bad | flag
    lo = pack_bf16_pair(*los)
    hi = pack_bf16_pair(*his)
    bad = bad | (((lo ^ hi) & 0x7FFF7FFF) != 0)
    take_exact = fx.Int64(rocdl.ballot(T.i64, bad)) != 0
    op = scf.IfOp(as_ir_value(take_exact), [T.i32], has_else=True)
    with ir.InsertionPoint(op.then_block):
        exact = pack_bf16_pair(silu_mul_exact(g0, u0), silu_mul_exact(g1, u1))
        scf.YieldOp([as_ir_value(exact)])
    with ir.InsertionPoint(op.else_block):
        scf.YieldOp([as_ir_value(hi)])
    return fx.Int32(op.results[0]), take_exact


class StoreSwiGLU:
    """Epilogue of compile_fp8_gemm_8w_swiglu, called once per M half.

    ``c_gate`` and ``c_up`` hold the same output elements: B half 0 loads the
    gate rows [n0, n0 + 128) of the weight and B half 1 the up rows c_n
    further.

    So out[m, n] = silu(g) * u, with g = acc_g * (sa[m] * sb[n]) and
    u = acc_u * (sa[m] * sb[c_n + n]). It is the bf16 rounding of
    silu_mul_exact, computed two values at a time by swiglu_bf16_pair.
    """

    def __init__(
        self,
        A_scale,
        B_scale,
        C,
        c_rows,
        c_cols,
        n_tiles_a,
        n_tiles_b,
        c_idx_fn,
    ):
        self.c_rows = c_rows
        self.c_cols = c_cols
        self.lane_id = fx.thread_idx.x % 64
        self.c_idx_fn = c_idx_fn
        self.n_tiles_a = n_tiles_a
        self.n_tiles_b = n_tiles_b
        gC = fx.rocdl.make_buffer_tensor(
            C, max_size=False, num_records_bytes=c_rows * c_cols * 2
        )
        gSA = fx.rocdl.make_buffer_tensor(
            A_scale, max_size=False, num_records_bytes=c_rows * 4
        )
        # gate and up scales: 2 * c_cols fp32
        gSB = fx.rocdl.make_buffer_tensor(
            B_scale, max_size=False, num_records_bytes=c_cols * 8
        )
        self.c_div = fx.logical_divide(gC, fx.make_layout(1, 1))
        self.sa_div = fx.logical_divide(gSA, fx.make_layout(1, 1))
        self.sb_div = fx.logical_divide(gSB, fx.make_layout(1, 1))
        self.scale_atom_4 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Float32)
        self.scale_atom_1 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
        self.reg_f32_4 = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32)
        self.reg_f32_1 = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Float32)
        self.out_atom = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.BFloat16)
        self.reg_out = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.BFloat16)

    def _load_sa4(self, row):
        fx.copy(
            self.scale_atom_4,
            fx.slice(self.sa_div, (None, fx.Int32(row))),
            self.reg_f32_4,
        )
        return Vec(fx.memref_load_vec(self.reg_f32_4))

    def _load_sb(self, col):
        fx.copy(
            self.scale_atom_1,
            fx.slice(self.sb_div, (None, fx.Int32(col))),
            self.reg_f32_1,
        )
        return Vec(fx.memref_load_vec(self.reg_f32_1))[0]

    def _store(self, value, index):
        fx.memref_store_vec(fx.full(1, value, fx.BFloat16), self.reg_out)
        fx.copy(
            self.out_atom, self.reg_out, fx.slice(self.c_div, (None, fx.Int32(index)))
        )

    def store(self, c_gate, c_up, base_row, base_col):
        """Writes one M half."""
        lane = self.lane_id
        a_scales = [
            self._load_sa4(base_row + ti * 16 + (lane // 16) * 4)
            for ti in range_constexpr(self.n_tiles_a)
        ]
        cols = [
            base_col + tj * 16 + lane % 16 for tj in range_constexpr(self.n_tiles_b)
        ]
        b_gate = [self._load_sb(cols[tj]) for tj in range_constexpr(self.n_tiles_b)]
        b_up = [
            self._load_sb(self.c_cols + cols[tj])
            for tj in range_constexpr(self.n_tiles_b)
        ]
        oob = fx.Int32(self.c_rows * self.c_cols)
        for ti in range_constexpr(self.n_tiles_a):
            row0 = base_row + ti * 16 + (lane // 16) * 4
            for tj in range_constexpr(self.n_tiles_b):
                g_vec = Vec(c_gate[self.c_idx_fn(ti, tj)])
                u_vec = Vec(c_up[self.c_idx_fn(ti, tj)])
                col_valid = cols[tj] < self.c_cols
                for r in range_constexpr(0, 4, 2):
                    gu = []
                    for i in range_constexpr(r, r + 2):
                        gu.append(g_vec[i] * (a_scales[ti][i] * b_gate[tj]))
                        gu.append(u_vec[i] * (a_scales[ti][i] * b_up[tj]))
                    bits, _ = swiglu_bf16_pair(*gu)
                    halves = Vec.from_elements([bits], dtype=fx.Int32)
                    halves = halves.bitcast(fx.BFloat16)
                    for i in range_constexpr(2):
                        index = (row0 + r + i) * self.c_cols + cols[tj]
                        self._store(halves[i], col_valid.select(index, oob))


def compile_fp8_gemm_8w_swiglu(
    *,
    K: int,
    BLOCK_M: int = 256,
    BLOCK_N: int = 256,
    b_preshuffled: bool = True,
    waves_per_eu: int = 2,
    xcd_swizzle: int = 0,
):
    """The 8-wave a8w8 ptpc GEMM with a SwiGLU epilogue (StoreSwiGLU).

    B_T is the (N, K) gate-up weight, gate rows first (AITER silu_and_mul's
    order); C is the (M, c_n) bf16 output with c_n = N / 2 columns; a
    workgroup computes 128 output columns from 128 gate and 128 up rows.
    A_scale per-token (M,) fp32, B_scale per-channel (N,) fp32.
    Launcher: (A, B_T, C, A_scale, B_scale, c_m, c_n, stream).
    """
    BLOCK_K = 128

    assert BLOCK_M >= 128 and BLOCK_M % 128 == 0 and BLOCK_N == 256
    assert K % BLOCK_K == 0 and K >= 2 * BLOCK_K

    N_TILES_A = BLOCK_M // 64
    N_TILES_B = BLOCK_N // 128

    LDS_BLOCK_M = BLOCK_M // 2
    LDS_BLOCK_N = BLOCK_N // 2

    _layout_tag = "bpreshuffle" if b_preshuffled else "rowmajor"
    _kname = (
        f"flydsl_{_layout_tag}_8w_{BLOCK_M}x{BLOCK_N}x{BLOCK_K}_F8_F8_SWIGLU_B16_"
        f"{waves_per_eu}x{xcd_swizzle}_k{K}"
    )

    SharedStorage = _make_lds_storage(LDS_BLOCK_M * BLOCK_K, LDS_BLOCK_N * BLOCK_K)

    @flyc.kernel(name=_kname, known_block_size=[512, 1, 1])
    def kernel_gemm_swiglu(
        A: fx.Tensor,
        B_T: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        c_m: fx.Int32,
        c_n: fx.Int32,
    ):
        # 128 output columns (one B half each of gate and up) per workgroup
        n_blocks = ceildiv(c_n, LDS_BLOCK_N)

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()

        def b_offsets(block_n):
            # B half 0: gate rows; B half 1: the up rows of the same columns,
            # c_n further
            B0_gl_offset = (block_n * LDS_BLOCK_N) * K
            B1_gl_offset = (c_n + block_n * LDS_BLOCK_N) * K
            return B0_gl_offset, B1_gl_offset

        pipe = _Pipeline8w(
            A,
            B_T,
            lds,
            c_m,
            n_blocks,
            K=K,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            b_preshuffled=b_preshuffled,
            xcd_swizzle=xcd_swizzle,
            b_offsets=b_offsets,
            make_store=lambda mfma: StoreSwiGLU(
                A_scale,
                B_scale,
                C,
                c_m,
                c_n,
                N_TILES_A,
                N_TILES_B,
                mfma.idx,
            ),
        )
        wave_m = pipe.wave_m

        if wave_m == 1:
            _wave_row_barrier()

        c00_frag, c01_frag, c10_frag, c11_frag = pipe.run()

        if wave_m == 0:
            _wave_row_barrier()

        # SwiGLU, scale and store: quadrant (i, 0) is gate, (i, 1) up
        wave_n_offset = pipe.wave_n * (N_TILES_B * 16)
        wave_m_offset = wave_m * (N_TILES_A * 16)
        base_row = pipe.block_m * BLOCK_M + wave_m_offset
        base_col = pipe.block_n * LDS_BLOCK_N + wave_n_offset

        store_s = pipe.store
        store_s.store(c00_frag, c01_frag, base_row, base_col)
        store_s.store(c10_frag, c11_frag, base_row + LDS_BLOCK_M, base_col)

    @flyc.jit
    def launch_gemm_swiglu(
        A: fx.Tensor,
        B_T: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        c_m: fx.Int32,
        c_n: fx.Int32,
        stream: fx.Stream,
    ):
        grid_x = ceildiv(c_m, BLOCK_M) * ceildiv(c_n, LDS_BLOCK_N)
        kernel_gemm_swiglu(
            A,
            B_T,
            C,
            A_scale,
            B_scale,
            c_m,
            c_n,
            value_attrs={
                "rocdl.waves_per_eu": waves_per_eu,
                "rocdl.flat_work_group_size": "512,512",
            },
        ).launch(grid=(grid_x, 1, 1), block=(512, 1, 1), stream=stream)

    return set_slp_vectorize_once_used(launch_gemm_swiglu, False)
