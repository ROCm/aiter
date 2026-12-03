# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""LayerNorm forward kernel builder.

LayerNorm(x) = (x - mean) / sqrt(var + eps) * gamma + beta

From FlyDSL ``kernels/norm/layernorm_kernel.py`` (commit e19823b8, unchanged
up to v0.5.5), with the imports and ``_ELEM_TYPES`` adapted and one addition
that FlyDSL does not have: ``x_bias``. With ``x_bias=True`` the kernel adds
the ``[N]`` vector ``XBias`` to every row in fp32 before the statistics, as
the CK kernel does; with ``x_bias=False`` it computes what FlyDSL's does and
only carries an unused ``XBias`` pointer.

The kernel takes contiguous ``[M, N]`` rows and contiguous ``[N]`` affine
parameters as bare pointers, one block per row; ``N``, the dtype and ``eps``
are compile-time constants.

Two paths:
  - Vector path (16-bit dtype, N % VEC_WIDTH == 0): buffer-backed tiled copy
    over N / VEC_WIDTH tiles, input cached in registers across both passes.
  - Scalar path (fp32, or N not divisible by VEC_WIDTH): 2-pass scalar
    implementation.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import arith, const_expr, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr.typing import ReductionOp
from flydsl.runtime.device import get_rocm_arch

EPS = 1e-5

BLOCK_THREADS = 256
VEC_WIDTH = 8

# aiter's kernels_common.dtype_to_elem_type returns MLIR types; this kernel
# needs the fx numeric types.
_ELEM_TYPES = {"f32": fx.Float32, "f16": fx.Float16, "bf16": fx.BFloat16}


def dtype_to_elem_type(dtype_str: str):
    return _ELEM_TYPES[dtype_str]


def _load_vec(copy_atom, vec_width, elem_dtype, div_tensor, idx):
    r = fx.make_rmem_tensor(vec_width, elem_dtype)
    fx.copy(copy_atom, fx.slice(div_tensor, (None, idx)), r)
    return fx.memref_load_vec(r)


def _store_vec(copy_atom, vec_width, elem_dtype, val, div_tensor, idx):
    r = fx.make_rmem_tensor(vec_width, elem_dtype)
    fx.memref_store_vec(val, r)
    fx.copy(copy_atom, r, fx.slice(div_tensor, (None, idx)))


def _to_elem_scalar(dtype_str: str, elem_dtype, y):
    if const_expr(dtype_str == "f32"):
        return y
    return y.to(elem_dtype)


def _to_elem_vec(dtype_str: str, elem_dtype, use_hw_cvt_bf16: bool, y):
    if const_expr(dtype_str == "bf16"):
        if const_expr(use_hw_cvt_bf16):
            return y.to(elem_dtype)
        u = y.bitcast(fx.Uint32)
        upper = u >> 16
        lsb = upper & 1
        bias = lsb + 0x7FFF
        u_round = y.bitcast(fx.Uint32) + bias
        bf16_bits = u_round >> 16
        even = bf16_bits.shuffle(bf16_bits, [0, 2, 4, 6])
        odd = bf16_bits.shuffle(bf16_bits, [1, 3, 5, 7])
        odd_sh = odd << 16
        packed = even | odd_sh
        return packed.bitcast(elem_dtype)
    if const_expr(dtype_str == "f32"):
        return y
    return y.to(elem_dtype)


def build_layernorm_module(
    N: int,
    dtype_str: str,
    store_stats: bool = False,
    eps: float = EPS,
    x_bias: bool = False,
):
    if store_stats and x_bias:
        raise ValueError("store_stats with x_bias has no launcher")
    arch = get_rocm_arch()
    USE_HW_CVT_PK_BF16_F32 = (arch == "gfx950") or str(arch).startswith("gfx95")

    elem_bits = 32 if dtype_str == "f32" else 16
    USE_VEC_N = elem_bits <= 16 and N % VEC_WIDTH == 0
    VEC_TILES = N // VEC_WIDTH if USE_VEC_N else 0
    NUM_VEC_ITERS = (VEC_TILES + BLOCK_THREADS - 1) // BLOCK_THREADS if USE_VEC_N else 0

    BlockReduce = fx.coop.BlockReduce[fx.Float32x2, BLOCK_THREADS]
    SharedStorage = BlockReduce.SharedStorage

    # ── GPU kernel ────────────────────────────────────────────────────────
    @flyc.kernel
    def layernorm_kernel(
        Input: fx.Pointer,
        Gamma: fx.Pointer,
        Beta: fx.Pointer,
        Output: fx.Pointer,
        Mean: fx.Pointer,
        Rstd: fx.Pointer,
        XBias: fx.Pointer,
    ):
        bid = fx.block_idx.x
        tid = fx.thread_idx.x

        elem_dtype = dtype_to_elem_type(dtype_str)
        fm_fast = arith.FastMathFlags.fast
        eps_c = eps

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()

        # The wrapper guarantees contiguous [M, N] rows and contiguous [N]
        # affine parameters. Reconstruct only this block's static views so the
        # kernel ABI carries one address per argument, without shape/stride
        # metadata for layouts already fixed by the contract.
        row_layout = fx.make_layout(N, 1)
        scalar_layout = fx.make_layout(1, 1)
        bid_i64 = fx.Int64(bid)
        row_offset = bid_i64 * N
        Input_buf = fx.rocdl.make_buffer_tensor((Input + row_offset).view(row_layout))
        Gamma_buf = fx.rocdl.make_buffer_tensor(Gamma.view(row_layout))
        Beta_buf = fx.rocdl.make_buffer_tensor(Beta.view(row_layout))
        if const_expr(x_bias):
            XBias_buf = fx.rocdl.make_buffer_tensor(XBias.view(row_layout))
        Output_buf = fx.rocdl.make_buffer_tensor((Output + row_offset).view(row_layout))

        if const_expr(store_stats):
            mean_row = fx.rocdl.make_buffer_tensor((Mean + bid_i64).view(scalar_layout))
            rstd_row = fx.rocdl.make_buffer_tensor((Rstd + bid_i64).view(scalar_layout))

        # ── helpers: wave / block reduction ───────────────────────────────

        def block_reduce_add2(val0, val1):
            with fx.fastmath(fm_fast):
                values = fx.Vector.from_elements([val0, val1], fx.Float32)
                total = BlockReduce(values, fx.ReductionOp.ADD, storage=lds)
            return total[0], total[1]

        def compute_mean_rstd(sum_val, sumsq_val):
            inv_n = 1.0 / float(N)
            mean = sum_val * inv_n
            mean_sq = sumsq_val * inv_n
            mean2 = mean * mean
            var = mean_sq - mean2
            is_neg = var < 0.0
            var = is_neg.select(0.0, var)
            var_eps = var + eps_c
            rstd = fmath.rsqrt(var_eps, fastmath=fm_fast)
            return mean, rstd

        # ==================================================================
        # Vector path for every complete f16/bf16 vec8 row.
        # ==================================================================
        if const_expr(USE_VEC_N):
            c_zero_f = fx.Float32(0.0)
            thread_sum = c_zero_f
            thread_sumsq = c_zero_f
            in_local = []

            # ── Layout API: buffer-backed tensors + tiled access ─────
            in_div = fx.logical_divide(Input_buf, fx.make_layout(VEC_WIDTH, 1))
            out_div = fx.logical_divide(Output_buf, fx.make_layout(VEC_WIDTH, 1))
            gamma_div = fx.logical_divide(Gamma_buf, fx.make_layout(VEC_WIDTH, 1))
            beta_div = fx.logical_divide(Beta_buf, fx.make_layout(VEC_WIDTH, 1))
            if const_expr(x_bias):
                xb_div = fx.logical_divide(XBias_buf, fx.make_layout(VEC_WIDTH, 1))

            copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), elem_bits)

            # ── Pass 1: load input, accumulate sum / sumsq ───────────────
            for tile_i in range_constexpr(NUM_VEC_ITERS):
                idx = tid + tile_i * BLOCK_THREADS
                is_valid = idx < VEC_TILES
                idx_safe = is_valid.select(idx, 0)
                vec = _load_vec(copy_atom, VEC_WIDTH, elem_dtype, in_div, idx_safe)
                in_local.append(vec)
                x = vec.to(fx.Float32)
                if const_expr(x_bias):
                    x = x + _load_vec(
                        copy_atom, VEC_WIDTH, elem_dtype, xb_div, idx_safe
                    ).to(fx.Float32)

                x2 = x * x
                red = x.reduce(ReductionOp.ADD, fastmath=fm_fast)
                red2 = x2.reduce(ReductionOp.ADD, fastmath=fm_fast)
                thread_sum = thread_sum + is_valid.select(red, c_zero_f)
                thread_sumsq = thread_sumsq + is_valid.select(red2, c_zero_f)

            sum_val, sumsq_val = block_reduce_add2(thread_sum, thread_sumsq)
            mean, rstd = compute_mean_rstd(sum_val, sumsq_val)

            if const_expr(store_stats):  # noqa: SIM102  trace-time flag, runtime lane
                if tid == 0:
                    mean_row[0] = mean
                    rstd_row[0] = rstd

            # ── Pass 2: normalize + affine + store ───────────────────────
            for tile_i in range_constexpr(NUM_VEC_ITERS):
                idx = tid + tile_i * BLOCK_THREADS
                if idx < VEC_TILES:
                    g = _load_vec(copy_atom, VEC_WIDTH, elem_dtype, gamma_div, idx).to(
                        fx.Float32
                    )
                    b = _load_vec(copy_atom, VEC_WIDTH, elem_dtype, beta_div, idx).to(
                        fx.Float32
                    )
                    x = in_local[tile_i].to(fx.Float32)
                    if const_expr(x_bias):
                        # Loaded again rather than kept: the cached input
                        # stays one 128-bit vector per tile.
                        x = x + _load_vec(
                            copy_atom, VEC_WIDTH, elem_dtype, xb_div, idx
                        ).to(fx.Float32)
                    y = (x - mean) * rstd
                    y = y * g + b
                    out_e = _to_elem_vec(
                        dtype_str, elem_dtype, USE_HW_CVT_PK_BF16_F32, y
                    )
                    _store_vec(copy_atom, VEC_WIDTH, elem_dtype, out_e, out_div, idx)

        else:
            # ==============================================================
            # Generic path: 2-pass scalar implementation for arbitrary N
            # ==============================================================
            c_zero_f = fx.Float32(0.0)
            thread_sum = c_zero_f
            thread_sumsq = c_zero_f

            # ── Pass 1: sum + sumsq ──────────────────────────────────────
            for base_idx_int in range_constexpr(0, N, BLOCK_THREADS):
                idx = tid + base_idx_int
                is_valid = idx < N
                idx_safe = is_valid.select(idx, 0)
                x_e = Input_buf[idx_safe]
                x = x_e if dtype_str == "f32" else x_e.to(fx.Float32)
                if const_expr(x_bias):
                    xb_e = XBias_buf[idx_safe]
                    x = x + (xb_e if dtype_str == "f32" else xb_e.to(fx.Float32))
                x2 = x * x
                x_safe = is_valid.select(x, c_zero_f)
                x2_safe = is_valid.select(x2, c_zero_f)
                thread_sum = thread_sum + x_safe
                thread_sumsq = thread_sumsq + x2_safe

            sum_val, sumsq_val = block_reduce_add2(thread_sum, thread_sumsq)
            mean, rstd = compute_mean_rstd(sum_val, sumsq_val)

            if const_expr(store_stats):  # noqa: SIM102  trace-time flag, runtime lane
                if tid == 0:
                    mean_row[0] = mean
                    rstd_row[0] = rstd

            # ── Pass 2: normalize + affine + store ───────────────────────
            for base_idx_int in range_constexpr(0, N, BLOCK_THREADS):
                idx = tid + base_idx_int
                if idx < N:
                    x_e = Input_buf[idx]
                    g_e = Gamma_buf[idx]
                    b_e = Beta_buf[idx]
                    x = x_e if dtype_str == "f32" else x_e.to(fx.Float32)
                    g = g_e if dtype_str == "f32" else g_e.to(fx.Float32)
                    b = b_e if dtype_str == "f32" else b_e.to(fx.Float32)
                    if const_expr(x_bias):
                        xb_e = XBias_buf[idx]
                        x = x + (xb_e if dtype_str == "f32" else xb_e.to(fx.Float32))
                    diff = x - mean
                    norm = diff * rstd
                    scaled = norm * g
                    y = scaled + b
                    y_e = _to_elem_scalar(dtype_str, elem_dtype, y)
                    Output_buf[idx] = y_e

    # ── JIT host launcher ─────────────────────────────────────────────────
    if store_stats:

        @flyc.jit
        def launch_layernorm(
            Input: fx.Pointer,
            Gamma: fx.Pointer,
            Beta: fx.Pointer,
            Output: fx.Pointer,
            Mean: fx.Pointer,
            Rstd: fx.Pointer,
            m_in: fx.Int32,
            stream: fx.Stream = fx.Stream(None),  # noqa: B008
        ):
            launcher = layernorm_kernel(Input, Gamma, Beta, Output, Mean, Rstd, Gamma)
            launcher.launch(
                grid=(m_in, 1, 1),
                block=(BLOCK_THREADS, 1, 1),
                stream=stream,
            )

        return launch_layernorm

    if x_bias:

        @flyc.jit
        def launch_layernorm_x_bias(
            Input: fx.Pointer,
            Gamma: fx.Pointer,
            Beta: fx.Pointer,
            Output: fx.Pointer,
            XBias: fx.Pointer,
            m_in: fx.Int32,
            stream: fx.Stream = fx.Stream(None),  # noqa: B008
        ):
            launcher = layernorm_kernel(Input, Gamma, Beta, Output, Gamma, Gamma, XBias)
            launcher.launch(
                grid=(m_in, 1, 1),
                block=(BLOCK_THREADS, 1, 1),
                stream=stream,
            )

        return launch_layernorm_x_bias

    @flyc.jit
    def launch_layernorm(
        Input: fx.Pointer,
        Gamma: fx.Pointer,
        Beta: fx.Pointer,
        Output: fx.Pointer,
        m_in: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        launcher = layernorm_kernel(Input, Gamma, Beta, Output, Gamma, Gamma, Gamma)
        launcher.launch(
            grid=(m_in, 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
        )

    return launch_layernorm
