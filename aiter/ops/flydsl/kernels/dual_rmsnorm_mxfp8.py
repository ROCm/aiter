# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Fused dual RMSNorm + Q MXFP8 quant (FlyDSL, gfx950).

FlyDSL port of the Triton ``_fused_dual_rmsnorm_mxfp8_quant_kernel``
(``aiter.ops.triton.quant.fused_mxfp8_quant``) for the DeepSeek-V4.1 attention
``qk_norm``: Q (``[T, 1280]``) is RMS-normed and quantized to MXFP8 (e4m3fn
values + e8m0 1x32 scales), K (``[T, 512]``) is RMS-normed back to bf16. Both
are usually strided column slices of one ``[T, 1792]`` projection.

One 256-thread CTA per row. Q: a thread owns 8 contiguous columns (one 16 B
load), the 4 lanes of a 32-column group form a DPP quad for the group amax.
K: a thread owns ``KK / 256`` columns (rounded up to a power of two). Every
access goes through a V# narrowed to its row, so lanes past ``KQ`` / ``KK``
load zeros and K stores past ``KK`` are dropped without a branch (only the
lanes owning Q columns run the quant), and row offsets are 64-bit (any ``T``).

The reduction order (per-thread sum of squares, the DPP row tree read at lane
63, then waves (0 + 2) + (1 + 3)), v_rsq and the scale recipe are the Triton
kernel's, so for the DSV4.1 shapes the outputs are bit-identical to it.
"""

# Do not add `from __future__ import annotations`: flydsl detects runtime
# parameters from the annotation objects (see rot_quant.py).

from functools import cache, lru_cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T

from aiter.jit.utils.chip_info import get_gfx_runtime_for_device
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32

from .tensor_shim import (
    _run_compiled,
    buf_base_i64,
    buf_copy_load,
    buf_copy_store,
    current_raw_stream,
    ptr_arg,
    ptr_buf_tensor,
)

MX_GROUP = 32  # elements per e8m0 scale
BLOCK = 256  # 4 waves; the row tree below is written for exactly 4
WAVE = 64
VQ = 8  # Q columns per thread: one 16 B bf16 load, 8 B of fp8 out
MAX_COLS = BLOCK * VQ

# DPP controls (CDNA): row_shr:n is 0x110 + n; row_bcast:15 / :31; quad_perm.
_DPP_ROW_SHR = 0x110
_DPP_ROW_BCAST15 = 0x142
_DPP_ROW_BCAST31 = 0x143
_DPP_QUAD_XOR2 = 78  # quad_perm [2, 3, 0, 1]
_DPP_QUAD_XOR1 = 177  # quad_perm [1, 0, 3, 2]


def _hw(op, x):
    """v_rsq / v_log / v_exp: what Triton emits for tl.math.rsqrt, tl.log2 and
    tl.exp2. fx.rsqrt (even with afn) lowers to v_sqrt + v_rcp, which rounds
    differently (outputs off by an ulp), and fx.log2 / fx.exp2 add denormal
    range reduction that the power-of-two operands here never need."""
    return fx.Float32(op(T.f32, fx.Float32(x).ir_value()))


def _k_vec(KK: int) -> int:
    """K columns per thread: the narrowest power-of-two access covering KK."""
    v = 1
    while v * BLOCK < KK:
        v *= 2
    return v


def _sum_squares(vals):
    """A thread's sum of squares in the order Triton's tl.sum(x * x) compiles to
    on gfx950 (read from its ISA for 2 and 8 elements per thread): two elements
    as a packed multiply and an add, more as a serial FMA chain from x1 * x1
    with x0 fused in first."""
    if len(vals) == 1:
        return vals[0] * vals[0]
    if len(vals) == 2:
        return vals[0] * vals[0] + vals[1] * vals[1]
    acc = vals[1] * vals[1]
    for i in [0] + list(range(2, len(vals))):
        acc = fx.fma(vals[i], vals[i], acc)
    return acc


def _dpp_f32(x, ctrl, row_mask=0xF, bank_mask=0xF):
    xi = fx.Float32(x).bitcast(fx.Int32)
    out = update_dpp_i32(fx.Int32(0), xi, ctrl, row_mask, bank_mask, True)
    return fx.Int32(out).bitcast(fx.Float32)


def _wave_sum_lane63(x):
    """Wave sum, valid in lane 63: row_shr 8/4/2/1, then row_bcast 15/31."""
    for s in (8, 4, 2, 1):
        x = x + _dpp_f32(x, _DPP_ROW_SHR + s)
    x = x + _dpp_f32(x, _DPP_ROW_BCAST15, row_mask=0xA)
    x = x + _dpp_f32(x, _DPP_ROW_BCAST31, row_mask=0xC)
    # No typed fx cross-lane read exists for a fixed lane; v_readlane is the
    # instruction Triton's reduction ends with too.
    raw = rocdl.readlane(T.i32, x.bitcast(fx.Int32).ir_value(), fx.Int32(63).ir_value())
    return fx.Int32(raw).bitcast(fx.Float32)


@cache
def _build_dual_rmsnorm_mxfp8(KQ: int, KK: int):
    VK = _k_vec(KK)
    NG = KQ // MX_GROUP

    @fx.struct
    class Partials:
        q: fx.Array[fx.Float32, 4]
        k: fx.Array[fx.Float32, 4]

    @flyc.kernel(known_block_size=[BLOCK, 1, 1])
    def dual_rmsnorm_mxfp8_kernel(
        q: fx.Pointer,
        k: fx.Pointer,
        wq: fx.Pointer,
        wk: fx.Pointer,
        yq: fx.Pointer,
        sq: fx.Pointer,
        yk: fx.Pointer,
        q_row_bytes: fx.Int32,
        k_row_bytes: fx.Int32,
        yq_row_bytes: fx.Int32,
        sq_row_bytes: fx.Int32,
        yk_row_bytes: fx.Int32,
        eps_q: fx.Float32,
        eps_k: fx.Float32,
        amax_floor: fx.Float32,
    ):
        tid = fx.thread_idx.x
        lane = tid % WAVE
        wave = tid // WAVE
        row = fx.Int64(fx.block_idx.x)

        def row_view(ptr, row_bytes, elem, unit, cols):
            # V# of this row only: lanes past `cols` load zeros, store nothing.
            base = buf_base_i64(ptr) + row * fx.Int64(row_bytes)
            return ptr_buf_tensor(
                base, elem, unit_elems=unit, num_records_bytes=cols * elem.width // 8
            )

        q_t = row_view(q, q_row_bytes, fx.BFloat16, VQ, KQ)
        k_t = row_view(k, k_row_bytes, fx.BFloat16, VK, KK)
        wq_t = ptr_buf_tensor(wq, fx.BFloat16, unit_elems=VQ, num_records_bytes=KQ * 2)
        wk_t = ptr_buf_tensor(wk, fx.BFloat16, unit_elems=VK, num_records_bytes=KK * 2)

        def load_f32(t, unit):
            v = buf_copy_load(t, tid, fx.BFloat16, unit)
            if const_expr(unit == 1):
                return [fx.BFloat16(v).to(fx.Float32)]
            v = v.to(fx.Float32)
            return [v[i] for i in range_constexpr(unit)]

        xk = load_f32(k_t, VK)
        xq = load_f32(q_t, VQ)
        gk = load_f32(wk_t, VK)
        gq = load_f32(wq_t, VQ)

        # Two independent DPP chains: the scheduler interleaves their stalls.
        sum_q = _wave_sum_lane63(_sum_squares(xq))
        sum_k = _wave_sum_lane63(_sum_squares(xk))
        part = fx.SharedAllocator().allocate(Partials).peek()
        part_q = part.q.view(fx.make_layout(4, 1))
        part_k = part.k.view(fx.make_layout(4, 1))
        if lane == 0:
            part_q[wave] = sum_q
            part_k[wave] = sum_k
        fx.gpu.barrier()
        sum_q = (part_q[0] + part_q[2]) + (part_q[1] + part_q[3])
        sum_k = (part_k[0] + part_k[2]) + (part_k[1] + part_k[3])
        inv_q = _hw(rocdl.rsq, sum_q / fx.Float32(float(KQ)) + eps_q)
        inv_k = _hw(rocdl.rsq, sum_k / fx.Float32(float(KK)) + eps_k)

        # K: normed bf16 out.
        yk_vals = [(xk[i] * inv_k) * gk[i] for i in range_constexpr(VK)]
        yk_t = row_view(yk, yk_row_bytes, fx.BFloat16, VK, KK)
        if const_expr(VK == 1):
            buf_copy_store(yk_t, tid, yk_vals[0].to(fx.BFloat16), fx.BFloat16, 1)
        else:
            yk_vec = fx.Vector.from_elements(yk_vals, fx.Float32).to(fx.BFloat16)
            buf_copy_store(yk_t, tid, yk_vec, fx.BFloat16, VK)

        # Q: normed fp32 -> group amax over the lane quad -> e8m0 -> fp8, in
        # the lanes that own columns (lanes from KQ // 8 on skip it).
        if tid < KQ // VQ:
            yq_vals = [(xq[i] * inv_q) * gq[i] for i in range_constexpr(VQ)]
            amax = amax_floor
            for i in range_constexpr(VQ):
                amax = fx.maxnumf(amax, fx.absf(yq_vals[i]))
            amax = fx.maxnumf(amax, _dpp_f32(amax, _DPP_QUAD_XOR2))
            amax = fx.maxnumf(amax, _dpp_f32(amax, _DPP_QUAD_XOR1))
            # Triton _mxfp8_quant_op: round amax to a power of two at mantissa bit
            # 21, then e = clamp(floor(log2) - 8, -127, 127).
            p2 = ((amax.bitcast(fx.Int32) + 0x200000) & -8388608).bitcast(fx.Float32)
            e = fx.floor(_hw(rocdl.log, p2)) - fx.Float32(8.0)
            e = fx.maxnumf(fx.Float32(-127.0), fx.minnumf(fx.Float32(127.0), e))
            scale = _hw(rocdl.exp2, fx.Float32(0.0) - e)
            # v_cvt_pk_fp8_f32 (RNE, OCP e4m3fn): the conversion Triton's
            # .to(float8e4nv) emits on gfx950; fx has no packed fp8 convert.
            words = []
            for w in range_constexpr(VQ // 4):
                v = [yq_vals[4 * w + j] * scale for j in range_constexpr(4)]
                lo = rocdl.cvt_pk_fp8_f32(T.i32, v[0], v[1], fx.Int32(0), False)
                words.append(
                    fx.Int32(rocdl.cvt_pk_fp8_f32(T.i32, v[2], v[3], lo, True))
                )
            yq_t = row_view(yq, yq_row_bytes, fx.Int32, VQ // 4, KQ // 4)
            buf_copy_store(
                yq_t, tid, fx.Vector.from_elements(words, fx.Int32), fx.Int32, 2
            )
            if tid % 4 == 0:
                sq_t = row_view(sq, sq_row_bytes, fx.Int8, 1, NG)
                e8m0 = (e.to(fx.Int32) + 127).to(fx.Int8)
                buf_copy_store(sq_t, tid // 4, e8m0, fx.Int8, 1)

    @flyc.jit
    def launch(
        q: fx.Pointer,
        k: fx.Pointer,
        wq: fx.Pointer,
        wk: fx.Pointer,
        yq: fx.Pointer,
        sq: fx.Pointer,
        yk: fx.Pointer,
        q_row_bytes: fx.Int32,
        k_row_bytes: fx.Int32,
        yq_row_bytes: fx.Int32,
        sq_row_bytes: fx.Int32,
        yk_row_bytes: fx.Int32,
        eps_q: fx.Float32,
        eps_k: fx.Float32,
        amax_floor: fx.Float32,
        rows: fx.Int32,
        stream: fx.Stream,
    ):
        dual_rmsnorm_mxfp8_kernel(
            q,
            k,
            wq,
            wk,
            yq,
            sq,
            yk,
            q_row_bytes,
            k_row_bytes,
            yq_row_bytes,
            sq_row_bytes,
            yk_row_bytes,
            eps_q,
            eps_k,
            amax_floor,
        ).launch(grid=(rows, 1, 1), block=(BLOCK, 1, 1), stream=stream)

    return launch


@lru_cache(maxsize=16)
def _gfx_of(index: int) -> str:
    """Arch of the device the operands live on (not the current device)."""
    return get_gfx_runtime_for_device(index)


def _row_bytes(t: torch.Tensor) -> int:
    """Byte distance between rows; 0 for a single row, whose stride is moot."""
    return t.stride(0) * t.element_size() if t.shape[0] > 1 else 0


def _aligned(t: torch.Tensor, nbytes: int) -> bool:
    """Every row of `t` starts on an `nbytes` boundary (stride(0) is moot for
    one row) and its byte stride fits the kernel's i32 argument."""
    if t.data_ptr() % nbytes:
        return False
    if t.shape[0] <= 1:
        return True
    return _row_bytes(t) % nbytes == 0 and 0 <= _row_bytes(t) < 2**31


def flydsl_dual_rmsnorm_mxfp8_quant_supported(
    q, k, q_weight, k_weight, yq=None, sq=None, yk=None
) -> bool:
    """Whether :func:`flydsl_dual_rmsnorm_mxfp8_quant` serves these operands.

    bf16 2-D ``q [M, KQ]`` / ``k [M, KK]`` with unit column stride (any row
    stride, e.g. slices of one projection), ``KQ`` a multiple of 32 and at most
    2048, ``KK`` at most 2048 (a multiple of its per-thread width), contiguous
    bf16 weights, rows aligned to the vector accesses, optional output buffers
    of the Triton shapes and dtypes with unit column stride, all on one gfx950
    device.
    """
    if q.dim() != 2 or k.dim() != 2 or q.shape[0] != k.shape[0]:
        return False
    M, KQ = q.shape
    KK = k.shape[1]
    if not (0 < KQ <= MAX_COLS and KQ % MX_GROUP == 0 and 0 < KK <= MAX_COLS):
        return False
    vk = _k_vec(KK)
    if KK % vk:
        return False
    if any(t.dtype != torch.bfloat16 for t in (q, k, q_weight, k_weight)):
        return False
    if q_weight.shape != (KQ,) or k_weight.shape != (KK,):
        return False
    if not (q_weight.is_contiguous() and k_weight.is_contiguous()):
        return False
    if q.stride(1) != 1 or k.stride(1) != 1:
        return False
    if not (_aligned(q, VQ * 2) and q_weight.data_ptr() % (VQ * 2) == 0):
        return False
    if not (_aligned(k, vk * 2) and k_weight.data_ptr() % (vk * 2) == 0):
        return False
    for t, cols, dtypes, align in (
        (yq, KQ, (torch.float8_e4m3fn,), VQ),
        (sq, KQ // MX_GROUP, (torch.uint8,), 1),
        (yk, KK, (torch.bfloat16,), vk * 2),
    ):
        if t is None:
            continue
        if t.shape != (M, cols) or t.dtype not in dtypes or t.device != q.device:
            return False
        if t.stride(1) != 1 or not _aligned(t, align):
            return False
    if not q.is_cuda or any(t.device != q.device for t in (k, q_weight, k_weight)):
        return False
    return _gfx_of(q.device.index) == "gfx950"


def flydsl_dual_rmsnorm_mxfp8_quant(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps_q: float,
    eps_k: float | None = None,
    yq: torch.Tensor | None = None,
    sq: torch.Tensor | None = None,
    yk: torch.Tensor | None = None,
    amax_floor: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FlyDSL ``fused_dual_rmsnorm_mxfp8_quant``: same arguments and outputs.

    The operands must pass :func:`flydsl_dual_rmsnorm_mxfp8_quant_supported`.
    Compiled on the JIT path at the first call per (KQ, KK, device): warm it up
    before CUDA-graph capture, as the model runner's warm-up pass does. With
    NaN/inf inputs the outputs are unspecified (as with Triton) and may differ
    from Triton's bytes.
    Returns ``yq [M, KQ]`` fp8 e4m3fn, ``sq [M, KQ // 32]`` e8m0 bytes (uint8)
    and ``yk [M, KK]`` bf16, allocating the ones not given.
    """
    M, KQ = q.shape
    KK = k.shape[1]
    if eps_k is None:
        eps_k = eps_q
    dev = q.device
    if yq is None:
        yq = torch.empty((M, KQ), dtype=torch.float8_e4m3fn, device=dev)
    if sq is None:
        sq = torch.empty((M, KQ // MX_GROUP), dtype=torch.uint8, device=dev)
    if yk is None:
        yk = torch.empty((M, KK), dtype=k.dtype, device=dev)
    if M == 0:
        return yq, sq, yk
    if dev.index != torch.cuda.current_device():
        with torch.cuda.device(dev):
            _launch(q, k, q_weight, k_weight, eps_q, eps_k, yq, sq, yk, amax_floor)
    else:
        _launch(q, k, q_weight, k_weight, eps_q, eps_k, yq, sq, yk, amax_floor)
    return yq, sq, yk


def _launch(q, k, q_weight, k_weight, eps_q, eps_k, yq, sq, yk, amax_floor):
    dev = q.device
    _run_compiled(
        _build_dual_rmsnorm_mxfp8(q.shape[1], k.shape[1]),
        ptr_arg(q, fx.BFloat16),
        ptr_arg(k, fx.BFloat16),
        ptr_arg(q_weight, fx.BFloat16),
        ptr_arg(k_weight, fx.BFloat16),
        ptr_arg(yq, fx.Int32),
        ptr_arg(sq, fx.Int8),
        ptr_arg(yk, fx.BFloat16),
        _row_bytes(q),
        _row_bytes(k),
        _row_bytes(yq),
        _row_bytes(sq),
        _row_bytes(yk),
        float(eps_q),
        float(eps_k),
        max(float(amax_floor), 0.0),  # Triton floors only with a positive one
        q.shape[0],
        fx.Stream(current_raw_stream(dev)),
        specialization_key=dev.index,
    )
