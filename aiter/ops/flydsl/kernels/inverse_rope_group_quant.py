# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Inverse RoPE fused with MXFP8 group-32 quant (FlyDSL, gfx950).

FlyDSL twin of the HIP ``aiter.ops.inverse_rope_group_quant`` on the one
configuration DeepSeek-V4.1 runs on gfx950: ``o`` bf16 ``[S, H, 512]`` whose
last 64 columns of every head carry interleaved RoPE, quantized to e4m3 in
groups of 32 with row-major e8m0 scales (``quant_group_size=32``,
``scale_layout="row"``). With contiguous outputs ``x_fp8 [S, G, D]`` and
``x_scale [S, G, D // 32]`` are the flat ``[S, H * 512]`` and
``[S, H * 16]`` rows whatever ``G`` is, so the kernel never sees ``G``.

Bit-identical to the HIP kernel: the rotation is the same fp32 FMA pair, the
amax is floored at 1e-10, the scale is the RoundUp ``ceil_pow2(amax / 448)``
and the conversion is the same ``v_cvt_scalef32_pk_fp8_f32``. Like the HIP
module (``-fgpu-flush-denormals-to-zero``) the kernel runs with fp32
denormals flushed.

One lane owns 16 consecutive values, half a quant group; the two lanes of a
group exchange their amax with one DPP move. A head is 32 lanes and its RoPE
tail is lanes 28..31 of them.
"""

# Do not add `from __future__ import annotations`: flydsl detects runtime
# parameters from the annotation objects.

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm as llvm_dialect
from flydsl._mlir.dialects import rocdl as rocdl_dialect
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T

from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.utility.mx_types import MxDtypeInt, MxScaleRoundModeInt

from . import buffer_ops
from .quant_utils import emit_mx_e8m0_scale
from .tensor_shim import _run_compiled

HEAD_DIM = 512
ROPE_DIM = 64
ROPE_START = HEAD_DIM - ROPE_DIM
GROUP = 32
VEC = 16  # values per lane: two 16 B bf16 loads, one 16 B fp8 store
# 256 lanes cover 4096 values, an eighth of a V4.1 row. Measured on MI355X:
# 128 and 512 lanes, or two or four slices per lane, were no faster at any S.
THREADS = 256
LANES_PER_HEAD = HEAD_DIM // VEC
ROPE_LANE0 = ROPE_START // VEC
AMAX_FLOOR = 1e-10


def _quad_swap(x):
    """``x`` of the other lane of this lane's pair (DPP quad_perm [1,0,3,2])."""
    peer = fx.rocdl.update_dpp(
        T.i32,
        fx.Int32(0).ir_value(),
        x.bitcast(fx.Int32).ir_value(),
        0xB1,
        15,
        15,
        True,
    )
    return fx.Int32(peer).bitcast(fx.Float32)


def _quant_words(vals, scale):
    """16 f32 values -> four dwords of e4m3 via the scaled hardware convert."""
    words = []
    for w in range_constexpr(VEC // 4):
        packed = fx.Vector.filled(2, 0, fx.Int16).ir_value()
        for half in range_constexpr(2):
            packed = rocdl_dialect.cvt_scalef32_pk_fp8_f32(
                T.vec(2, T.i16),
                packed,
                vals[4 * w + 2 * half].ir_value(),
                vals[4 * w + 2 * half + 1].ir_value(),
                scale.ir_value(),
                bool(half),
            )
        words.append(fx.Vector(packed).bitcast(fx.Int32)[0])
    return words


@cache
def _build(heads: int, cos_f32: bool):
    row = heads * HEAD_DIM
    span = THREADS * VEC
    assert row % span == 0, (row, span)
    chunks = row // span
    cos_bytes = 4 if cos_f32 else 2

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def inverse_rope_group_quant_kernel(
        o: fx.Tensor,
        positions: fx.Tensor,
        cos_cache: fx.Tensor,
        sin_cache: fx.Tensor,
        x_fp8: fx.Tensor,
        x_scale: fx.Tensor,
        num_rows: fx.Int32,
        max_position: fx.Int32,
    ):
        # The HIP module is built with -fgpu-flush-denormals-to-zero: flush
        # fp32 denormals (MODE.FP_DENORM, single precision) the same way.
        llvm_dialect.inline_asm(
            None,
            [],
            "s_setreg_imm32_b32 hwreg(HW_REG_MODE, 4, 2), 0",
            "",
            has_side_effects=True,
        )
        tid = fx.thread_idx.x
        token = fx.block_idx.x // chunks
        off = token * row + (fx.block_idx.x % chunks) * span + tid * VEC

        o_rsrc = buffer_ops.create_buffer_resource(
            o, max_size=False, num_records_bytes=num_rows * (row * 2)
        )
        q_rsrc = buffer_ops.create_buffer_resource(
            x_fp8, max_size=False, num_records_bytes=num_rows * row
        )
        s_rsrc = buffer_ops.create_buffer_resource(
            x_scale, max_size=False, num_records_bytes=num_rows * (row // GROUP)
        )

        raw = [
            buffer_ops.buffer_load(
                o_rsrc, off // 2 + 4 * h, vec_width=4, dtype=fx.Int32
            )
            for h in range_constexpr(2)
        ]

        # Every lane reads a cos/sin slice -- lanes off the RoPE tail read the
        # token's first one and discard it -- so the rotation is a select rather
        # than a branch: a wave always spans both kinds of lane anyway.
        lane_in_head = tid % LANES_PER_HEAD
        is_rope = lane_in_head >= ROPE_LANE0
        pair = is_rope.select(lane_in_head - ROPE_LANE0, 0) * (VEC // 2)
        p_rsrc = buffer_ops.create_buffer_resource(
            positions, max_size=False, num_records_bytes=num_rows * 8
        )
        pos = fx.Vector(
            buffer_ops.buffer_load(p_rsrc, token * 2, vec_width=2, dtype=fx.Int32)
        ).bitcast(fx.Int64)[0]
        pos = fx.max(pos, fx.Int64(0))
        pos = fx.Int32(fx.min(pos, fx.Int64(max_position - 1)))
        pair0 = pos * (ROPE_DIM // 2) + pair
        cs_bytes = max_position * (ROPE_DIM // 2 * cos_bytes)
        c_rsrc = buffer_ops.create_buffer_resource(
            cos_cache, max_size=False, num_records_bytes=cs_bytes
        )
        sn_rsrc = buffer_ops.create_buffer_resource(
            sin_cache, max_size=False, num_records_bytes=cs_bytes
        )

        def load_cs(rsrc):
            if const_expr(cos_f32):
                parts = [
                    fx.Vector(
                        buffer_ops.buffer_load(
                            rsrc, pair0 + 4 * i, vec_width=4, dtype=fx.Float32
                        )
                    )
                    for i in range_constexpr(2)
                ]
                return [parts[i // 4][i % 4] for i in range_constexpr(8)]
            bf = fx.Vector(
                buffer_ops.buffer_load(rsrc, pair0 // 2, vec_width=4, dtype=fx.Int32)
            ).bitcast(fx.BFloat16)
            return [bf[i].to(fx.Float32) for i in range_constexpr(8)]

        cos_v = load_cs(c_rsrc)
        sin_v = load_cs(sn_rsrc)

        vals = []
        for h in range_constexpr(2):
            bf = fx.Vector(raw[h]).bitcast(fx.BFloat16)
            vals += [bf[i].to(fx.Float32) for i in range_constexpr(8)]
        # (even, odd) -> (even*c + odd*s, odd*c - even*s), contracted as the
        # HIP kernel's f32x2 expression is.
        for i in range_constexpr(VEC // 2):
            e, d = vals[2 * i], vals[2 * i + 1]
            c, s = cos_v[i], sin_v[i]
            vals[2 * i] = is_rope.select(fx.fma(e, c, d * s), e)
            vals[2 * i + 1] = is_rope.select(fx.fma(d, c, e * (-s)), d)
        amax = fx.Float32(AMAX_FLOOR)
        for v in vals:
            amax = fx.maxnumf(amax, fx.absf(v))
        amax = fx.maxnumf(amax, _quad_swap(amax))
        e8 = fx.Int32(
            emit_mx_e8m0_scale(
                amax, mode=MxScaleRoundModeInt.RoundUp, dtype=MxDtypeInt.FP8_E4M3
            )
        )
        scale = (e8 << 23).bitcast(fx.Float32)
        # One scale byte per group, from its even lane.
        buffer_ops.buffer_store(
            e8.to(fx.Int8), s_rsrc, off // GROUP, mask=(tid % 2) == 0
        )
        buffer_ops.buffer_store(
            fx.Vector.from_elements(_quant_words(vals, scale), fx.Int32),
            q_rsrc,
            off // 4,
        )

    @flyc.jit
    def launch(
        o: fx.Tensor,
        positions: fx.Tensor,
        cos_cache: fx.Tensor,
        sin_cache: fx.Tensor,
        x_fp8: fx.Tensor,
        x_scale: fx.Tensor,
        num_rows: fx.Int32,
        max_position: fx.Int32,
        stream: fx.Stream,
    ):
        inverse_rope_group_quant_kernel(
            o, positions, cos_cache, sin_cache, x_fp8, x_scale, num_rows, max_position
        ).launch(grid=(num_rows * chunks, 1, 1), block=(THREADS, 1, 1), stream=stream)

    return launch


def flydsl_inverse_rope_group_quant_supported(
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    num_groups: int,
    quant_group_size: int,
    scale_layout: str,
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
) -> bool:
    """Whether :func:`flydsl_inverse_rope_group_quant` serves this call.

    Restates every check the HIP host function makes on this configuration,
    so a call the HIP op would refuse is left to it and raises there.
    """
    if quant_group_size != GROUP or scale_layout != "row":
        return False
    if o.dtype != torch.bfloat16 or o.dim() != 3 or o.shape[2] != HEAD_DIM:
        return False
    s, h, _ = o.shape
    if num_groups <= 0 or (h * HEAD_DIM) % num_groups:
        return False
    if (h * HEAD_DIM) % (THREADS * VEC):
        return False
    d = h * HEAD_DIM // num_groups
    if d % GROUP:
        return False
    if cos_cache.dtype not in (torch.bfloat16, torch.float32):
        return False
    if sin_cache.dtype != cos_cache.dtype or cos_cache.dim() != 2:
        return False
    if cos_cache.shape[1] != ROPE_DIM // 2:
        return False
    if sin_cache.shape != cos_cache.shape or cos_cache.shape[0] == 0:
        return False
    if positions.dtype != torch.int64 or positions.dim() != 1:
        return False
    if positions.shape[0] < s:
        return False
    if x_fp8.dtype != dtypes.fp8 or x_fp8.shape != (s, num_groups, d):
        return False
    if x_scale.dtype not in (dtypes.fp8_e8m0, dtypes.u8):
        return False
    if x_scale.shape != (s, num_groups, d // GROUP):
        return False
    tensors = (o, positions, cos_cache, sin_cache, x_fp8, x_scale)
    if not all(t.is_contiguous() and t.device == o.device for t in tensors):
        return False
    # Buffer descriptors carry 32-bit byte extents and offsets.
    if o.numel() * o.element_size() >= 2**31:
        return False
    if cos_cache.numel() * cos_cache.element_size() >= 2**31:
        return False
    return o.is_cuda and get_gfx_runtime() == "gfx950"


# Dynamo must not trace into the launcher: a compiled caller passing its own
# output buffers reaches here outside the routed custom op.
@torch.compiler.disable
def flydsl_inverse_rope_group_quant(
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
) -> None:
    """Write ``x_fp8`` / ``x_scale`` (row-major e8m0) for ``o``. Only for a call
    :func:`flydsl_inverse_rope_group_quant_supported` accepted."""
    s, h, _ = o.shape
    if s == 0:
        return
    with torch.cuda.device(o.device):
        _run_compiled(
            _build(h, cos_cache.dtype == torch.float32),
            o.view(-1),
            positions.view(-1),
            cos_cache.view(-1),
            sin_cache.view(-1),
            x_fp8.view(dtypes.u8).view(-1),
            x_scale.view(dtypes.u8).view(-1),
            s,
            cos_cache.shape[0],
            torch.cuda.current_stream(o.device),
        )
