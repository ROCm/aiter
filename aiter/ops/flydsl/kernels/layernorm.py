# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""LayerNorm forward kernel builders.

LayerNorm(x) = (x - mean) / sqrt(var + eps) * gamma + beta

  - ``build_layernorm_module``: the plain kernel.
  - ``build_fused_add_layernorm_module``: adds a residual first and also
    writes the sum.
  - ``build_layernorm_smoothquant_module`` and
    ``build_fused_add_layernorm_smoothquant_module``: multiply the result by
    a per-column scale and quantize it with one scale per row.

From FlyDSL ``kernels/norm/layernorm_kernel.py`` (commit e19823b8, unchanged
up to v0.5.5), with the imports and ``_ELEM_TYPES`` adapted, without the
backward and dynamic-quant builders, and with three additions that FlyDSL
does not have, each computing what the CK kernels these replaced computed:

  - ``x_bias``: with ``x_bias=True`` a kernel adds the ``[N]`` vector
    ``XBias`` to every row in fp32 before anything else; with
    ``x_bias=False`` it computes what FlyDSL's does and only carries an
    unused ``XBias`` operand.
  - The quant kernels read ``XScale`` as fp32, not as the input dtype.
  - The quant kernels can write fp8 as well as int8.

FlyDSL's launchers validate the operand dtypes; here the launch wrappers in
``aiter/ops/flydsl/layernorm.py`` do.

The plain kernel takes contiguous ``[M, N]`` rows and contiguous ``[N]``
affine parameters as bare pointers, the others take them as tensors; one
block per row; ``N``, the dtype and ``eps`` are compile-time constants.

Two paths:
  - Vector path (16-bit dtype, N % VEC_WIDTH == 0): buffer-backed tiled copy
    over N / VEC_WIDTH tiles, input cached in registers across the passes.
  - Scalar path (fp32, or N not divisible by VEC_WIDTH): scalar
    implementation, one pass per reduction.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import arith, const_expr, gpu, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr.typing import ReductionOp, T, full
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


def build_fused_add_layernorm_module(
    N: int, dtype_str: str, eps: float = EPS, x_bias: bool = False
):
    """``ResidualOut = Input + XBias + ResidualIn``, summed in fp32 and rounded
    to the dtype, and ``Output`` the layer norm of that rounded sum. The
    operands are tensors: contiguous ``[M, N]`` rows and contiguous ``[N]``
    parameters; without ``x_bias``, ``XBias`` is not read."""
    arch = get_rocm_arch()
    USE_HW_CVT_PK_BF16_F32 = (arch == "gfx950") or str(arch).startswith("gfx95")

    elem_bits = 32 if dtype_str == "f32" else 16
    USE_VEC_N = elem_bits <= 16 and N % VEC_WIDTH == 0
    VEC_TILES = N // VEC_WIDTH if USE_VEC_N else 0
    NUM_VEC_ITERS = (VEC_TILES + BLOCK_THREADS - 1) // BLOCK_THREADS if USE_VEC_N else 0

    BlockReduce = fx.coop.BlockReduce[fx.Float32x2, BLOCK_THREADS]
    SharedStorage = BlockReduce.SharedStorage

    @flyc.kernel
    def fused_add_layernorm_kernel(
        Input: fx.Tensor,
        ResidualIn: fx.Tensor,
        Gamma: fx.Tensor,
        Beta: fx.Tensor,
        Output: fx.Tensor,
        ResidualOut: fx.Tensor,
        XBias: fx.Tensor,
    ):
        bid = fx.block_idx.x
        tid = fx.thread_idx.x

        elem_dtype = dtype_to_elem_type(dtype_str)
        fm_fast = arith.FastMathFlags.fast
        eps_c = eps

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()

        def block_reduce_add2(val0, val1):
            with fx.fastmath(fm_fast):
                values = fx.Vector.from_elements([val0, val1], fx.Float32)
                total = BlockReduce(values, fx.ReductionOp.ADD, storage=lds)
            return total[0], total[1]

        def compute_mean_rstd(sum_val, sumsq_val):
            inv_n = 1.0 / float(N)
            mean = sum_val * inv_n
            mean_sq = sumsq_val * inv_n
            var = mean_sq - mean * mean
            var = (var < 0.0).select(0.0, var)
            return mean, fmath.rsqrt(var + eps_c, fastmath=fm_fast)

        # ==================================================================
        # Vector path for every complete f16/bf16 vec8 row.
        # ==================================================================
        if const_expr(USE_VEC_N):
            c_zero_f = fx.Float32(0.0)
            thread_sum = c_zero_f
            thread_sumsq = c_zero_f
            added_local = []

            Input_buf = fx.rocdl.make_buffer_tensor(Input)
            ResidualIn_buf = fx.rocdl.make_buffer_tensor(ResidualIn)
            Gamma_buf = fx.rocdl.make_buffer_tensor(Gamma)
            Beta_buf = fx.rocdl.make_buffer_tensor(Beta)
            if const_expr(x_bias):
                XBias_buf = fx.rocdl.make_buffer_tensor(XBias)
            Output_buf = fx.rocdl.make_buffer_tensor(Output)
            ResidualOut_buf = fx.rocdl.make_buffer_tensor(ResidualOut)

            row_in = fx.slice(Input_buf, (bid, None))
            row_residual_in = fx.slice(ResidualIn_buf, (bid, None))
            row_out = fx.slice(Output_buf, (bid, None))
            row_residual_out = fx.slice(ResidualOut_buf, (bid, None))

            in_div = fx.logical_divide(row_in, fx.make_layout(VEC_WIDTH, 1))
            residual_in_div = fx.logical_divide(
                row_residual_in, fx.make_layout(VEC_WIDTH, 1)
            )
            gamma_div = fx.logical_divide(Gamma_buf, fx.make_layout(VEC_WIDTH, 1))
            beta_div = fx.logical_divide(Beta_buf, fx.make_layout(VEC_WIDTH, 1))
            if const_expr(x_bias):
                xb_div = fx.logical_divide(XBias_buf, fx.make_layout(VEC_WIDTH, 1))
            out_div = fx.logical_divide(row_out, fx.make_layout(VEC_WIDTH, 1))
            residual_out_div = fx.logical_divide(
                row_residual_out, fx.make_layout(VEC_WIDTH, 1)
            )

            copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), elem_bits)

            # Pass 1: add residual, cache/store it, and accumulate sum/sumsq.
            for tile_i in range_constexpr(NUM_VEC_ITERS):
                idx = tid + tile_i * BLOCK_THREADS
                is_valid = idx < VEC_TILES
                idx_safe = is_valid.select(idx, 0)
                x = _load_vec(copy_atom, VEC_WIDTH, elem_dtype, in_div, idx_safe).to(
                    fx.Float32
                )
                if const_expr(x_bias):
                    # As the CK kernel did: x_bias first, then the residual.
                    x = x + _load_vec(
                        copy_atom, VEC_WIDTH, elem_dtype, xb_div, idx_safe
                    ).to(fx.Float32)
                residual = _load_vec(
                    copy_atom, VEC_WIDTH, elem_dtype, residual_in_div, idx_safe
                ).to(fx.Float32)
                added_e = _to_elem_vec(
                    dtype_str, elem_dtype, USE_HW_CVT_PK_BF16_F32, x + residual
                )
                added_local.append(added_e)
                added = added_e.to(fx.Float32)
                added2 = added * added
                sum_val = added.reduce(ReductionOp.ADD, fastmath=fm_fast)
                sumsq_val = added2.reduce(ReductionOp.ADD, fastmath=fm_fast)
                thread_sum = thread_sum + is_valid.select(sum_val, c_zero_f)
                thread_sumsq = thread_sumsq + is_valid.select(sumsq_val, c_zero_f)
                if idx < VEC_TILES:
                    _store_vec(
                        copy_atom, VEC_WIDTH, elem_dtype, added_e, residual_out_div, idx
                    )

            sum_val, sumsq_val = block_reduce_add2(thread_sum, thread_sumsq)
            mean, rstd = compute_mean_rstd(sum_val, sumsq_val)

            # Pass 2: normalize + affine + store, reusing cached added values.
            for tile_i in range_constexpr(NUM_VEC_ITERS):
                idx = tid + tile_i * BLOCK_THREADS
                if idx < VEC_TILES:
                    added = added_local[tile_i].to(fx.Float32)
                    g = _load_vec(copy_atom, VEC_WIDTH, elem_dtype, gamma_div, idx).to(
                        fx.Float32
                    )
                    b = _load_vec(copy_atom, VEC_WIDTH, elem_dtype, beta_div, idx).to(
                        fx.Float32
                    )
                    y = (added - mean) * rstd
                    y = y * g + b
                    y_e = _to_elem_vec(dtype_str, elem_dtype, USE_HW_CVT_PK_BF16_F32, y)
                    _store_vec(copy_atom, VEC_WIDTH, elem_dtype, y_e, out_div, idx)

        else:
            # ==============================================================
            # Generic path: scalar 2-pass implementation for arbitrary N
            # ==============================================================
            Input_buf = fx.rocdl.make_buffer_tensor(Input)
            ResidualIn_buf = fx.rocdl.make_buffer_tensor(ResidualIn)
            Gamma_buf = fx.rocdl.make_buffer_tensor(Gamma)
            Beta_buf = fx.rocdl.make_buffer_tensor(Beta)
            if const_expr(x_bias):
                XBias_buf = fx.rocdl.make_buffer_tensor(XBias)
            Output_buf = fx.rocdl.make_buffer_tensor(Output)
            ResidualOut_buf = fx.rocdl.make_buffer_tensor(ResidualOut)

            row_in = fx.slice(Input_buf, (bid, None))
            row_residual_in = fx.slice(ResidualIn_buf, (bid, None))
            row_out = fx.slice(Output_buf, (bid, None))
            row_residual_out = fx.slice(ResidualOut_buf, (bid, None))

            c_zero_f = fx.Float32(0.0)
            thread_sum = c_zero_f
            thread_sumsq = c_zero_f

            for base_idx_int in range_constexpr(0, N, BLOCK_THREADS):
                idx = tid + base_idx_int
                is_valid = idx < N
                idx_safe = is_valid.select(idx, 0)
                x_e = row_in[idx_safe]
                r_e = row_residual_in[idx_safe]
                x = x_e if dtype_str == "f32" else x_e.to(fx.Float32)
                if const_expr(x_bias):
                    xb_e = XBias_buf[idx_safe]
                    x = x + (xb_e if dtype_str == "f32" else xb_e.to(fx.Float32))
                residual = r_e if dtype_str == "f32" else r_e.to(fx.Float32)
                added_e = _to_elem_scalar(dtype_str, elem_dtype, x + residual)
                added = added_e if dtype_str == "f32" else added_e.to(fx.Float32)
                added_safe = is_valid.select(added, c_zero_f)
                thread_sum = thread_sum + added_safe
                thread_sumsq = thread_sumsq + is_valid.select(added * added, c_zero_f)
                if idx < N:
                    row_residual_out[idx] = added_e

            sum_val, sumsq_val = block_reduce_add2(thread_sum, thread_sumsq)
            mean, rstd = compute_mean_rstd(sum_val, sumsq_val)

            for base_idx_int in range_constexpr(0, N, BLOCK_THREADS):
                idx = tid + base_idx_int
                if idx < N:
                    added_e = row_residual_out[idx]
                    g_e = Gamma_buf[idx]
                    b_e = Beta_buf[idx]
                    added = added_e if dtype_str == "f32" else added_e.to(fx.Float32)
                    g = g_e if dtype_str == "f32" else g_e.to(fx.Float32)
                    b = b_e if dtype_str == "f32" else b_e.to(fx.Float32)
                    y = (added - mean) * rstd
                    y = y * g + b
                    y_e = _to_elem_scalar(dtype_str, elem_dtype, y)
                    row_out[idx] = y_e

    @flyc.jit
    def launch_fused_add_layernorm(
        Input: fx.Tensor,
        ResidualIn: fx.Tensor,
        Gamma: fx.Tensor,
        Beta: fx.Tensor,
        Output: fx.Tensor,
        ResidualOut: fx.Tensor,
        XBias: fx.Tensor,
        m_in: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        launcher = fused_add_layernorm_kernel(
            Input, ResidualIn, Gamma, Beta, Output, ResidualOut, XBias
        )
        launcher.launch(
            grid=(m_in, 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
        )

    return launch_fused_add_layernorm


# Largest magnitude of the fp8 format each architecture's conversion
# instruction writes: e4m3fnuz on gfx942, OCP e4m3fn on gfx950.
_FP8_MAX = {"gfx942": 240.0, "gfx950": 448.0}


def _quant_dtype_max(dtype_str: str) -> float:
    if dtype_str == "i8":
        return 127.0
    if dtype_str == "fp8":
        arch = str(get_rocm_arch())
        if arch not in _FP8_MAX:
            raise ValueError(f"no fp8 output for {arch} (supported: {list(_FP8_MAX)})")
        return _FP8_MAX[arch]
    raise ValueError(f"unsupported quant dtype: {dtype_str!r} (expected i8 or fp8)")


def _f32x4_to_fp8(a, b, c, d):
    """Four fp32 values as the four fp8 bytes of one dword, rounded to nearest
    even and saturated."""
    # Raw op: FlyDSL 0.5.5 has no typed fp32 -> fp8 conversion; this is the
    # architecture's v_cvt_pk_fp8_f32, two values per call.
    lo = fx.rocdl.cvt_pk_fp8_f32(T.i32, a, b, fx.Int32(0), 0)
    return fx.Int32(fx.rocdl.cvt_pk_fp8_f32(T.i32, c, d, lo, 1))


def _quantize_vec(quant_dtype_str: str, q):
    """Eight scaled fp32 values as eight output bytes: truncated to int8, or
    converted to fp8."""
    if const_expr(quant_dtype_str == "fp8"):
        words = [
            _f32x4_to_fp8(q[i], q[i + 1], q[i + 2], q[i + 3])
            for i in range(0, VEC_WIDTH, 4)
        ]
        return fx.Vector.from_elements(words, fx.Int32).bitcast(fx.Int8)
    return q.to(fx.Int8)


def _quantize_scalar(quant_dtype_str: str, q):
    if const_expr(quant_dtype_str == "fp8"):
        return _f32x4_to_fp8(q, q, q, q).to(fx.Int8)
    return q.to(fx.Int8)


def _load_xscale_vec(copy_atom, div_tensor, idx):
    """Eight fp32 smooth scales, as two 128-bit loads of four."""
    half = VEC_WIDTH // 2
    lo = _load_vec(copy_atom, half, fx.Float32, div_tensor, idx * 2)
    hi = _load_vec(copy_atom, half, fx.Float32, div_tensor, idx * 2 + 1)
    return fx.Vector.from_elements(
        [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]], fx.Float32
    )


def build_layernorm_smoothquant_module(
    N: int,
    dtype_str: str,
    quant_dtype_str: str = "i8",
    eps: float = EPS,
    x_bias: bool = False,
):
    """``Output = quant(layer_norm(Input + XBias) * XScale)`` with one scale per
    row, ``YScale[i] = max|row i| / quant max``. ``quant_dtype_str`` is "i8"
    (the quotient truncated) or "fp8" (the architecture's format, rounded).
    The operands are tensors: contiguous ``[M, N]`` rows, contiguous ``[N]``
    parameters of the input dtype, an fp32 ``[N]`` ``XScale``, an fp32
    ``[M]`` ``YScale`` and an int8 ``Output`` that holds the quantized
    bytes; without ``x_bias``, ``XBias`` is not read."""
    elem_bits = 32 if dtype_str == "f32" else 16
    USE_VEC_N = elem_bits <= 16 and N % VEC_WIDTH == 0
    VEC_TILES = N // VEC_WIDTH if USE_VEC_N else 0
    NUM_VEC_ITERS = (VEC_TILES + BLOCK_THREADS - 1) // BLOCK_THREADS if USE_VEC_N else 0
    quant_dtype_max = _quant_dtype_max(quant_dtype_str)

    BlockReduce = fx.coop.BlockReduce[fx.Float32x2, BLOCK_THREADS]
    SharedStorage = BlockReduce.SharedStorage

    @flyc.kernel
    def layernorm_quant_kernel(
        Input: fx.Tensor,
        Gamma: fx.Tensor,
        Beta: fx.Tensor,
        XScale: fx.Tensor,
        YScale: fx.Tensor,
        Output: fx.Tensor,
        XBias: fx.Tensor,
    ):
        bid = fx.block_idx.x
        tid = fx.thread_idx.x

        elem_dtype = dtype_to_elem_type(dtype_str)
        # Output holds the quantized bytes: int8, or fp8 bit patterns.
        quant_dtype = fx.Int8

        fm_fast = arith.FastMathFlags.fast
        eps_c = eps
        n_float = float(N)
        c_zero_f = fx.Float32(0.0)
        c_one_f = fx.Float32(1.0)
        c_dtype_max = fx.Float32(quant_dtype_max)

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        YScale_buf = fx.rocdl.make_buffer_tensor(YScale)

        def block_reduce_add2(val0, val1):
            with fx.fastmath(fm_fast):
                values = fx.Vector.from_elements([val0, val1], fx.Float32)
                total = BlockReduce(values, fx.ReductionOp.ADD, storage=lds)
            return total[0], total[1]

        def block_reduce_max(val):
            # Finish readers of the previous sum before reusing its shared slots.
            gpu.barrier()
            values = fx.full(2, val, fx.Float32)
            return BlockReduce(values, fx.ReductionOp.MAX, storage=lds)[0]

        # ==================================================================
        # Vector path for every complete f16/bf16 vec8 row.
        # ==================================================================
        if const_expr(USE_VEC_N):
            quant_half_width = VEC_WIDTH // 2
            abs_mask = full(VEC_WIDTH, fx.Uint32(0x7FFFFFFF), fx.Uint32)

            Input_buf = fx.rocdl.make_buffer_tensor(Input)
            Gamma_buf = fx.rocdl.make_buffer_tensor(Gamma)
            Beta_buf = fx.rocdl.make_buffer_tensor(Beta)
            if const_expr(x_bias):
                XBias_buf = fx.rocdl.make_buffer_tensor(XBias)
            Output_buf = fx.rocdl.make_buffer_tensor(Output)
            XScale_buf = fx.rocdl.make_buffer_tensor(XScale)

            row_in = fx.slice(Input_buf, (bid, None))
            row_out = fx.slice(Output_buf, (bid, None))

            in_div = fx.logical_divide(row_in, fx.make_layout(VEC_WIDTH, 1))
            gamma_div = fx.logical_divide(Gamma_buf, fx.make_layout(VEC_WIDTH, 1))
            beta_div = fx.logical_divide(Beta_buf, fx.make_layout(VEC_WIDTH, 1))
            if const_expr(x_bias):
                xb_div = fx.logical_divide(XBias_buf, fx.make_layout(VEC_WIDTH, 1))
            out_div_q = fx.logical_divide(row_out, fx.make_layout(quant_half_width, 1))
            # XScale is fp32: four per 128-bit load.
            xscale_div = fx.logical_divide(
                XScale_buf, fx.make_layout(VEC_WIDTH // 2, 1)
            )

            copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), elem_bits)
            copy_atom_q = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), 8)
            copy_atom_xs = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), 32)

            thread_sum = c_zero_f
            thread_sumsq = c_zero_f
            norm_input_local = []

            # Pass 1: prepare normalization input and accumulate sum/sumsq.
            for tile_i in range_constexpr(NUM_VEC_ITERS):
                idx = tid + tile_i * BLOCK_THREADS
                is_valid = idx < VEC_TILES
                idx_safe = is_valid.select(idx, 0)
                x_e = _load_vec(copy_atom, VEC_WIDTH, elem_dtype, in_div, idx_safe)
                norm_input_local.append(x_e)
                x_norm = x_e.to(fx.Float32)
                if const_expr(x_bias):
                    x_norm = x_norm + _load_vec(
                        copy_atom, VEC_WIDTH, elem_dtype, xb_div, idx_safe
                    ).to(fx.Float32)
                x2 = x_norm * x_norm
                red = x_norm.reduce(ReductionOp.ADD, fastmath=fm_fast)
                red2 = x2.reduce(ReductionOp.ADD, fastmath=fm_fast)
                thread_sum = thread_sum + is_valid.select(red, c_zero_f)
                thread_sumsq = thread_sumsq + is_valid.select(red2, c_zero_f)

            sum_val, sumsq_val = block_reduce_add2(thread_sum, thread_sumsq)
            mean = sum_val / n_float
            var = sumsq_val / n_float - mean * mean
            var = (var < c_zero_f).select(c_zero_f, var)
            rstd = fmath.rsqrt(var + eps_c, fastmath=fm_fast)

            thread_row_max = c_zero_f
            y_local = []

            # Pass 2: affine (+ optional smooth scale), cache y, accumulate row max.
            for tile_i in range_constexpr(NUM_VEC_ITERS):
                idx = tid + tile_i * BLOCK_THREADS
                is_valid = idx < VEC_TILES
                idx_safe = is_valid.select(idx, 0)
                x = norm_input_local[tile_i].to(fx.Float32)
                if const_expr(x_bias):
                    # Loaded again rather than kept, as in the plain kernel.
                    x = x + _load_vec(
                        copy_atom, VEC_WIDTH, elem_dtype, xb_div, idx_safe
                    ).to(fx.Float32)
                g = _load_vec(copy_atom, VEC_WIDTH, elem_dtype, gamma_div, idx_safe).to(
                    fx.Float32
                )
                b = _load_vec(copy_atom, VEC_WIDTH, elem_dtype, beta_div, idx_safe).to(
                    fx.Float32
                )
                y = (x - mean) * rstd
                y = y * g + b
                s = _load_xscale_vec(copy_atom_xs, xscale_div, idx_safe)
                y = y * s
                y_local.append(y)
                y_abs = (y.bitcast(fx.Uint32) & abs_mask).bitcast(fx.Float32)
                tile_max = y_abs.reduce(ReductionOp.MAX)
                thread_row_max = fx.max(
                    thread_row_max, is_valid.select(tile_max, c_zero_f)
                )

            row_max = block_reduce_max(thread_row_max)
            scale = row_max / c_dtype_max
            final_scale = (scale == c_zero_f).select(c_one_f, scale)

            if tid == 0:
                YScale_buf[bid] = final_scale

            inv_scale = c_one_f / final_scale

            # Pass 3: quantize + store using per-row scale.
            for tile_i in range_constexpr(NUM_VEC_ITERS):
                idx = tid + tile_i * BLOCK_THREADS
                if idx < VEC_TILES:
                    q = y_local[tile_i] * inv_scale
                    q_i8 = _quantize_vec(quant_dtype_str, q)
                    q_lo = q_i8.shuffle(q_i8, [0, 1, 2, 3])
                    q_hi = q_i8.shuffle(q_i8, [4, 5, 6, 7])
                    out_idx = idx * 2
                    _store_vec(
                        copy_atom_q,
                        quant_half_width,
                        quant_dtype,
                        q_lo,
                        out_div_q,
                        out_idx,
                    )
                    _store_vec(
                        copy_atom_q,
                        quant_half_width,
                        quant_dtype,
                        q_hi,
                        out_div_q,
                        out_idx + 1,
                    )

        else:
            # ==============================================================
            # Generic path: scalar 3-pass implementation for arbitrary N
            # ==============================================================
            Input_buf = fx.rocdl.make_buffer_tensor(Input)
            Gamma_buf = fx.rocdl.make_buffer_tensor(Gamma)
            Beta_buf = fx.rocdl.make_buffer_tensor(Beta)
            if const_expr(x_bias):
                XBias_buf = fx.rocdl.make_buffer_tensor(XBias)
            Output_buf = fx.rocdl.make_buffer_tensor(Output)
            XScale_buf = fx.rocdl.make_buffer_tensor(XScale)

            row_in = fx.slice(Input_buf, (bid, None))
            row_out = fx.slice(Output_buf, (bid, None))

            def _abs_scalar(val):
                is_neg = val < c_zero_f
                neg_val = c_zero_f - val
                return is_neg.select(neg_val, val)

            thread_sum = c_zero_f
            thread_sumsq = c_zero_f

            for base_idx_int in range_constexpr(0, N, BLOCK_THREADS):
                idx = tid + base_idx_int
                is_valid = idx < N
                idx_safe = is_valid.select(idx, 0)
                x_e = row_in[idx_safe]
                x = x_e if dtype_str == "f32" else x_e.to(fx.Float32)
                if const_expr(x_bias):
                    xb_e = XBias_buf[idx_safe]
                    x = x + (xb_e if dtype_str == "f32" else xb_e.to(fx.Float32))
                x2 = x * x
                thread_sum = thread_sum + is_valid.select(x, c_zero_f)
                thread_sumsq = thread_sumsq + is_valid.select(x2, c_zero_f)

            sum_val, sumsq_val = block_reduce_add2(thread_sum, thread_sumsq)
            mean = sum_val / n_float
            var = sumsq_val / n_float - mean * mean
            var = (var < c_zero_f).select(c_zero_f, var)
            rstd = fmath.rsqrt(var + eps_c, fastmath=fm_fast)

            thread_row_max = c_zero_f
            for base_idx_int in range_constexpr(0, N, BLOCK_THREADS):
                idx = tid + base_idx_int
                is_valid = idx < N
                idx_safe = is_valid.select(idx, 0)
                x_e = row_in[idx_safe]
                g_e = Gamma_buf[idx_safe]
                b_e = Beta_buf[idx_safe]
                x = x_e if dtype_str == "f32" else x_e.to(fx.Float32)
                g = g_e if dtype_str == "f32" else g_e.to(fx.Float32)
                b = b_e if dtype_str == "f32" else b_e.to(fx.Float32)
                if const_expr(x_bias):
                    xb_e = XBias_buf[idx_safe]
                    x = x + (xb_e if dtype_str == "f32" else xb_e.to(fx.Float32))
                y = (x - mean) * rstd
                y = y * g + b
                s_e = XScale_buf[idx_safe]
                y = y * s_e
                y_abs = _abs_scalar(y)
                thread_row_max = fx.max(
                    thread_row_max, is_valid.select(y_abs, c_zero_f)
                )

            row_max = block_reduce_max(thread_row_max)
            scale = row_max / c_dtype_max
            final_scale = (scale == c_zero_f).select(c_one_f, scale)

            if tid == 0:
                YScale_buf[bid] = final_scale

            inv_scale = c_one_f / final_scale

            for base_idx_int in range_constexpr(0, N, BLOCK_THREADS):
                idx = tid + base_idx_int
                if idx < N:
                    x_e = row_in[idx]
                    g_e = Gamma_buf[idx]
                    b_e = Beta_buf[idx]
                    x = x_e if dtype_str == "f32" else x_e.to(fx.Float32)
                    g = g_e if dtype_str == "f32" else g_e.to(fx.Float32)
                    b = b_e if dtype_str == "f32" else b_e.to(fx.Float32)
                    if const_expr(x_bias):
                        xb_e = XBias_buf[idx]
                        x = x + (xb_e if dtype_str == "f32" else xb_e.to(fx.Float32))
                    y = (x - mean) * rstd
                    y = y * g + b
                    s_e = XScale_buf[idx]
                    y = y * s_e
                    q = y * inv_scale
                    q_i8 = _quantize_scalar(quant_dtype_str, q)
                    row_out[idx] = q_i8

    @flyc.jit
    def launch_layernorm_smoothquant(
        Input: fx.Tensor,
        Gamma: fx.Tensor,
        Beta: fx.Tensor,
        XScale: fx.Tensor,
        Output: fx.Tensor,
        YScale: fx.Tensor,
        XBias: fx.Tensor,
        m_in: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        launcher = layernorm_quant_kernel(
            Input, Gamma, Beta, XScale, YScale, Output, XBias
        )
        launcher.launch(
            grid=(m_in, 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
        )

    return launch_layernorm_smoothquant


def build_fused_add_layernorm_smoothquant_module(
    N: int,
    dtype_str: str,
    quant_dtype_str: str = "i8",
    eps: float = EPS,
    x_bias: bool = False,
):
    """``build_fused_add_layernorm_module`` with the output of
    ``build_layernorm_smoothquant_module``: ``ResidualOut = Input + XBias +
    ResidualIn`` rounded to the dtype, ``Output`` the quantized, smooth-scaled
    layer norm of it."""
    arch = get_rocm_arch()
    USE_HW_CVT_PK_BF16_F32 = (arch == "gfx950") or str(arch).startswith("gfx95")

    elem_bits = 32 if dtype_str == "f32" else 16
    USE_VEC_N = elem_bits <= 16 and N % VEC_WIDTH == 0
    VEC_TILES = N // VEC_WIDTH if USE_VEC_N else 0
    NUM_VEC_ITERS = (VEC_TILES + BLOCK_THREADS - 1) // BLOCK_THREADS if USE_VEC_N else 0
    quant_dtype_max = _quant_dtype_max(quant_dtype_str)

    BlockReduce = fx.coop.BlockReduce[fx.Float32x2, BLOCK_THREADS]
    SharedStorage = BlockReduce.SharedStorage

    @flyc.kernel
    def fused_add_layernorm_quant_kernel(
        Input: fx.Tensor,
        ResidualIn: fx.Tensor,
        Gamma: fx.Tensor,
        Beta: fx.Tensor,
        XScale: fx.Tensor,
        YScale: fx.Tensor,
        Output: fx.Tensor,
        ResidualOut: fx.Tensor,
        XBias: fx.Tensor,
    ):
        bid = fx.block_idx.x
        tid = fx.thread_idx.x

        elem_dtype = dtype_to_elem_type(dtype_str)
        # Output holds the quantized bytes: int8, or fp8 bit patterns.
        quant_dtype = fx.Int8

        fm_fast = arith.FastMathFlags.fast
        eps_c = eps
        n_float = float(N)
        c_zero_f = fx.Float32(0.0)
        c_one_f = fx.Float32(1.0)
        c_dtype_max = fx.Float32(quant_dtype_max)

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()

        YScale_buf = fx.rocdl.make_buffer_tensor(YScale)

        def block_reduce_add2(val0, val1):
            with fx.fastmath(fm_fast):
                values = fx.Vector.from_elements([val0, val1], fx.Float32)
                total = BlockReduce(values, fx.ReductionOp.ADD, storage=lds)
            return total[0], total[1]

        def block_reduce_max(val):
            # Finish readers of the previous sum before reusing its shared slots.
            gpu.barrier()
            values = fx.full(2, val, fx.Float32)
            return BlockReduce(values, fx.ReductionOp.MAX, storage=lds)[0]

        # ==================================================================
        # Vector path for every complete f16/bf16 vec8 row.
        # ==================================================================
        if const_expr(USE_VEC_N):
            quant_half_width = VEC_WIDTH // 2
            abs_mask = full(VEC_WIDTH, fx.Uint32(0x7FFFFFFF), fx.Uint32)

            Input_buf = fx.rocdl.make_buffer_tensor(Input)
            ResidualIn_buf = fx.rocdl.make_buffer_tensor(ResidualIn)
            Gamma_buf = fx.rocdl.make_buffer_tensor(Gamma)
            Beta_buf = fx.rocdl.make_buffer_tensor(Beta)
            if const_expr(x_bias):
                XBias_buf = fx.rocdl.make_buffer_tensor(XBias)
            Output_buf = fx.rocdl.make_buffer_tensor(Output)
            ResidualOut_buf = fx.rocdl.make_buffer_tensor(ResidualOut)
            XScale_buf = fx.rocdl.make_buffer_tensor(XScale)

            row_in = fx.slice(Input_buf, (bid, None))
            row_residual_in = fx.slice(ResidualIn_buf, (bid, None))
            row_out = fx.slice(Output_buf, (bid, None))
            row_residual_out = fx.slice(ResidualOut_buf, (bid, None))

            in_div = fx.logical_divide(row_in, fx.make_layout(VEC_WIDTH, 1))
            residual_in_div = fx.logical_divide(
                row_residual_in, fx.make_layout(VEC_WIDTH, 1)
            )
            gamma_div = fx.logical_divide(Gamma_buf, fx.make_layout(VEC_WIDTH, 1))
            beta_div = fx.logical_divide(Beta_buf, fx.make_layout(VEC_WIDTH, 1))
            if const_expr(x_bias):
                xb_div = fx.logical_divide(XBias_buf, fx.make_layout(VEC_WIDTH, 1))
            out_div_q = fx.logical_divide(row_out, fx.make_layout(quant_half_width, 1))
            residual_out_div = fx.logical_divide(
                row_residual_out, fx.make_layout(VEC_WIDTH, 1)
            )
            # XScale is fp32: four per 128-bit load.
            xscale_div = fx.logical_divide(
                XScale_buf, fx.make_layout(VEC_WIDTH // 2, 1)
            )

            copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), elem_bits)
            copy_atom_q = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), 8)
            copy_atom_xs = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), 32)

            thread_sum = c_zero_f
            thread_sumsq = c_zero_f
            norm_input_local = []

            # Pass 1: add residual, store residual_out, and accumulate sum/sumsq.
            for tile_i in range_constexpr(NUM_VEC_ITERS):
                idx = tid + tile_i * BLOCK_THREADS
                is_valid = idx < VEC_TILES
                idx_safe = is_valid.select(idx, 0)
                x = _load_vec(copy_atom, VEC_WIDTH, elem_dtype, in_div, idx_safe).to(
                    fx.Float32
                )
                if const_expr(x_bias):
                    # As the CK kernel did: x_bias first, then the residual.
                    x = x + _load_vec(
                        copy_atom, VEC_WIDTH, elem_dtype, xb_div, idx_safe
                    ).to(fx.Float32)
                residual = _load_vec(
                    copy_atom, VEC_WIDTH, elem_dtype, residual_in_div, idx_safe
                ).to(fx.Float32)
                added_e = _to_elem_vec(
                    dtype_str, elem_dtype, USE_HW_CVT_PK_BF16_F32, x + residual
                )
                norm_input_local.append(added_e)
                x_norm = added_e.to(fx.Float32)
                if idx < VEC_TILES:
                    _store_vec(
                        copy_atom, VEC_WIDTH, elem_dtype, added_e, residual_out_div, idx
                    )
                x2 = x_norm * x_norm
                red = x_norm.reduce(ReductionOp.ADD, fastmath=fm_fast)
                red2 = x2.reduce(ReductionOp.ADD, fastmath=fm_fast)
                thread_sum = thread_sum + is_valid.select(red, c_zero_f)
                thread_sumsq = thread_sumsq + is_valid.select(red2, c_zero_f)

            sum_val, sumsq_val = block_reduce_add2(thread_sum, thread_sumsq)
            mean = sum_val / n_float
            var = sumsq_val / n_float - mean * mean
            var = (var < c_zero_f).select(c_zero_f, var)
            rstd = fmath.rsqrt(var + eps_c, fastmath=fm_fast)

            thread_row_max = c_zero_f
            y_local = []

            # Pass 2: affine (+ optional smooth scale), cache y, accumulate row max.
            for tile_i in range_constexpr(NUM_VEC_ITERS):
                idx = tid + tile_i * BLOCK_THREADS
                is_valid = idx < VEC_TILES
                idx_safe = is_valid.select(idx, 0)
                x = norm_input_local[tile_i].to(fx.Float32)
                g = _load_vec(copy_atom, VEC_WIDTH, elem_dtype, gamma_div, idx_safe).to(
                    fx.Float32
                )
                b = _load_vec(copy_atom, VEC_WIDTH, elem_dtype, beta_div, idx_safe).to(
                    fx.Float32
                )
                y = (x - mean) * rstd
                y = y * g + b
                s = _load_xscale_vec(copy_atom_xs, xscale_div, idx_safe)
                y = y * s
                y_local.append(y)
                y_abs = (y.bitcast(fx.Uint32) & abs_mask).bitcast(fx.Float32)
                tile_max = y_abs.reduce(ReductionOp.MAX)
                thread_row_max = fx.max(
                    thread_row_max, is_valid.select(tile_max, c_zero_f)
                )

            row_max = block_reduce_max(thread_row_max)
            scale = row_max / c_dtype_max
            final_scale = (scale == c_zero_f).select(c_one_f, scale)

            if tid == 0:
                YScale_buf[bid] = final_scale

            inv_scale = c_one_f / final_scale

            # Pass 3: quantize + store using per-row scale.
            for tile_i in range_constexpr(NUM_VEC_ITERS):
                idx = tid + tile_i * BLOCK_THREADS
                if idx < VEC_TILES:
                    q = y_local[tile_i] * inv_scale
                    q_i8 = _quantize_vec(quant_dtype_str, q)
                    q_lo = q_i8.shuffle(q_i8, [0, 1, 2, 3])
                    q_hi = q_i8.shuffle(q_i8, [4, 5, 6, 7])
                    out_idx = idx * 2
                    _store_vec(
                        copy_atom_q,
                        quant_half_width,
                        quant_dtype,
                        q_lo,
                        out_div_q,
                        out_idx,
                    )
                    _store_vec(
                        copy_atom_q,
                        quant_half_width,
                        quant_dtype,
                        q_hi,
                        out_div_q,
                        out_idx + 1,
                    )

        else:
            # ==============================================================
            # Generic path: scalar 3-pass implementation for arbitrary N
            # ==============================================================
            Input_buf = fx.rocdl.make_buffer_tensor(Input)
            ResidualIn_buf = fx.rocdl.make_buffer_tensor(ResidualIn)
            Gamma_buf = fx.rocdl.make_buffer_tensor(Gamma)
            Beta_buf = fx.rocdl.make_buffer_tensor(Beta)
            if const_expr(x_bias):
                XBias_buf = fx.rocdl.make_buffer_tensor(XBias)
            Output_buf = fx.rocdl.make_buffer_tensor(Output)
            ResidualOut_buf = fx.rocdl.make_buffer_tensor(ResidualOut)
            XScale_buf = fx.rocdl.make_buffer_tensor(XScale)

            row_in = fx.slice(Input_buf, (bid, None))
            row_residual_in = fx.slice(ResidualIn_buf, (bid, None))
            row_out = fx.slice(Output_buf, (bid, None))
            row_residual_out = fx.slice(ResidualOut_buf, (bid, None))

            def _abs_scalar(val):
                is_neg = val < c_zero_f
                neg_val = c_zero_f - val
                return is_neg.select(neg_val, val)

            thread_sum = c_zero_f
            thread_sumsq = c_zero_f

            for base_idx_int in range_constexpr(0, N, BLOCK_THREADS):
                idx = tid + base_idx_int
                is_valid = idx < N
                idx_safe = is_valid.select(idx, 0)
                x_e = row_in[idx_safe]
                r_e = row_residual_in[idx_safe]
                x = x_e if dtype_str == "f32" else x_e.to(fx.Float32)
                if const_expr(x_bias):
                    xb_e = XBias_buf[idx_safe]
                    x = x + (xb_e if dtype_str == "f32" else xb_e.to(fx.Float32))
                residual = r_e if dtype_str == "f32" else r_e.to(fx.Float32)
                added_e = _to_elem_scalar(dtype_str, elem_dtype, x + residual)
                if idx < N:
                    row_residual_out[idx] = added_e
                x = added_e if dtype_str == "f32" else added_e.to(fx.Float32)
                x2 = x * x
                thread_sum = thread_sum + is_valid.select(x, c_zero_f)
                thread_sumsq = thread_sumsq + is_valid.select(x2, c_zero_f)

            sum_val, sumsq_val = block_reduce_add2(thread_sum, thread_sumsq)
            mean = sum_val / n_float
            var = sumsq_val / n_float - mean * mean
            var = (var < c_zero_f).select(c_zero_f, var)
            rstd = fmath.rsqrt(var + eps_c, fastmath=fm_fast)
            thread_row_max = c_zero_f
            for base_idx_int in range_constexpr(0, N, BLOCK_THREADS):
                idx = tid + base_idx_int
                is_valid = idx < N
                idx_safe = is_valid.select(idx, 0)
                x_e = row_residual_out[idx_safe]
                g_e = Gamma_buf[idx_safe]
                b_e = Beta_buf[idx_safe]
                x = x_e if dtype_str == "f32" else x_e.to(fx.Float32)
                g = g_e if dtype_str == "f32" else g_e.to(fx.Float32)
                b = b_e if dtype_str == "f32" else b_e.to(fx.Float32)
                y = (x - mean) * rstd
                y = y * g + b
                s_e = XScale_buf[idx_safe]
                y = y * s_e
                y_abs = _abs_scalar(y)
                thread_row_max = fx.max(
                    thread_row_max, is_valid.select(y_abs, c_zero_f)
                )

            row_max = block_reduce_max(thread_row_max)
            scale = row_max / c_dtype_max
            final_scale = (scale == c_zero_f).select(c_one_f, scale)

            if tid == 0:
                YScale_buf[bid] = final_scale

            inv_scale = c_one_f / final_scale

            for base_idx_int in range_constexpr(0, N, BLOCK_THREADS):
                idx = tid + base_idx_int
                if idx < N:
                    x_e = row_residual_out[idx]
                    g_e = Gamma_buf[idx]
                    b_e = Beta_buf[idx]
                    x = x_e if dtype_str == "f32" else x_e.to(fx.Float32)
                    g = g_e if dtype_str == "f32" else g_e.to(fx.Float32)
                    b = b_e if dtype_str == "f32" else b_e.to(fx.Float32)
                    y = (x - mean) * rstd
                    y = y * g + b
                    s_e = XScale_buf[idx]
                    y = y * s_e
                    q = y * inv_scale
                    q_i8 = _quantize_scalar(quant_dtype_str, q)
                    row_out[idx] = q_i8

    @flyc.jit
    def launch_fused_add_layernorm_smoothquant(
        Input: fx.Tensor,
        ResidualIn: fx.Tensor,
        Gamma: fx.Tensor,
        Beta: fx.Tensor,
        XScale: fx.Tensor,
        Output: fx.Tensor,
        ResidualOut: fx.Tensor,
        YScale: fx.Tensor,
        XBias: fx.Tensor,
        m_in: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        launcher = fused_add_layernorm_quant_kernel(
            Input, ResidualIn, Gamma, Beta, XScale, YScale, Output, ResidualOut, XBias
        )
        launcher.launch(
            grid=(m_in, 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
        )

    return launch_fused_add_layernorm_smoothquant
