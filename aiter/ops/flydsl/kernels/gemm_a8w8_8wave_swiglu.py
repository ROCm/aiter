# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
# Modifications Copyright (C) 2026 Advanced Micro Devices, Inc.

"""The 8-wave a8w8 ptpc GEMM (gfx950) with a SwiGLU epilogue.

The gate-up GEMM of a SwiGLU feed-forward, with silu(gate) * up applied to the
fp32 accumulators and written as bf16. The kernel runs the stock kernel's
_Pipeline8w with the second B half reading the up rows of the same output
columns.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import range_constexpr
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels.gemm_a8w8_8wave import (
    _make_lds_storage,
    _Pipeline8w,
    _wave_row_barrier,
)
from aiter.ops.flydsl.kernels.kernels_common import (
    ceildiv,
    set_slp_vectorize_once_used,
)


class StoreSwiGLU:
    """Epilogue of compile_fp8_gemm_8w_swiglu, called once per M half.

    ``c_gate`` and ``c_up`` hold the same output elements: B half 0 loads the
    gate rows [n0, n0 + 128) of the weight and B half 1 the up rows c_n
    further, so out[m, n] = silu(g) * u with g = acc_g * (sa[m] * sb[n]) and
    u = acc_u * (sa[m] * sb[c_n + n]); silu(g) = g / (1 + exp(-g)), no
    fast-math flags, and one rounding of the fp32 result to bf16.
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
        one = fx.Float32(1.0)
        zero = fx.Float32(0.0)
        oob = fx.Int32(self.c_rows * self.c_cols)
        for ti in range_constexpr(self.n_tiles_a):
            row0 = base_row + ti * 16 + (lane // 16) * 4
            for tj in range_constexpr(self.n_tiles_b):
                g_vec = Vec(c_gate[self.c_idx_fn(ti, tj)])
                u_vec = Vec(c_up[self.c_idx_fn(ti, tj)])
                col_valid = cols[tj] < self.c_cols
                for r in range_constexpr(4):
                    g = g_vec[r] * (a_scales[ti][r] * b_gate[tj])
                    u = u_vec[r] * (a_scales[ti][r] * b_up[tj])
                    y = g / (one + fx.exp(zero - g)) * u
                    index = (row0 + r) * self.c_cols + cols[tj]
                    self._store(y.to(fx.BFloat16), col_valid.select(index, oob))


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
