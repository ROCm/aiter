# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Local FP8 shared-expert tiles reused by grouped GEMM and S1F."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr

from aiter.ops.flydsl.kernels.gemm_a8w8_gfx1250 import build_gemm_a8w8_task


def shared_occupancy_for_routed(lds_bytes, kernel_attrs):
    """Conservative tier from routed LDS and explicit register placement.

    Registers may reduce residency further; choosing a smaller shared tile
    remains safe. Round a three-CTA LDS budget up to the four-CTA tier.
    """
    if kernel_attrs.get("rocdl.waves_per_eu") == "1":
        return 1
    resident = 327680 // ((lds_bytes + 2047) // 2048 * 2048)
    return 1 if resident <= 1 else (2 if resident == 2 else 4)


def build_shared_task(
    spec,
    *,
    m_warp,
    n_warp,
    lds_base,
    gate_up=False,
    occupancy=None,
    swiglu_limit=0.0,
    swiglu_oai=False,
):
    """Build the supplied (M,N,K,tile_m,tile_n,tile_k,nb[,experts]) spec.

    Occupancy validates the LDS budget; it does not change the supplied tile.
    A positive ``swiglu_limit`` makes the gate/up epilogue upper-clamp gate and
    symmetrically clamp up before SiLU (compile-time; ignored by down).
    ``swiglu_oai`` (needs a positive limit) swaps that SiLU for SwiGLU-OAI,
    ``gate * sigmoid(1.702 * gate) * (up + 1)``: MiniMax-M3.1's activation.
    Gate/up weights interleave gate and up columns. All shared experts read
    the same local input in original token order, bypassing dispatch.
    SiLU-times-up and MXFP8 quantization produce separate per-expert activations. Down reads these activations and writes BF16.
    M=0 denotes a runtime row count. Task indexing and expert strides always
    use the supplied runtime rows. Returns (task, block, name, layout,
    tiles_per_m_tile); multiply the last value by ceil(rows / tile_m).
    """
    if len(spec) not in (7, 8, 9):
        raise ValueError("shared task needs (M,N,K,tile_m,tile_n,tile_k,nb[,experts])")
    m, n, k, tm, tn, tk, nb = spec[:7]
    experts = spec[7] if len(spec) >= 8 else 1
    # spec[8]: the weight scale is the 1x32 n32k4 one, not raw 32x32 blocks
    b_1x32 = len(spec) == 9 and bool(spec[8])
    if b_1x32 and spec[2] % spec[5]:
        raise ValueError("a 1x32 weight scale needs K divisible by tile_k")
    if experts < 1:
        raise ValueError("shared tasks require a positive expert count")
    if swiglu_limit < 0:
        raise ValueError("shared swiglu_limit must be >= 0")
    limit = float(swiglu_limit) if gate_up else 0.0
    oai = bool(swiglu_oai) and gate_up
    if oai and limit <= 0:
        raise ValueError("shared swiglu_oai needs a positive swiglu_limit")
    if (
        m < 0
        or min(n, k, tm, tn, tk) <= 0
        or not all(
            (
                nb >= 2,
                tm % (16 * m_warp) == 0,
                tn % (16 * n_warp) == 0,
                tn % (64 if gate_up else 32) == 0,
                n % tn == 0,
                tk % 128 == 0,
                k % 32 == 0,
                (k + tk - 1) // tk >= nb - 1,
            )
        )
    ):
        raise ValueError("Invalid shared task shape or pipeline configuration")
    gemm, block, name, layout = build_gemm_a8w8_task(
        tile_m=tm,
        tile_n=tn,
        tile_k=tk,
        m_warp=m_warp,
        n_warp=n_warp,
        out_is_f16=0,
        num_buffers=nb,
        cluster_m=1,
        cluster_n=1,
        is_mxscale=True,
        block_size=32,
        b_scale_32x32=not b_1x32,
        k_tail=bool(k % tk),
        fuse_quant_out=gate_up,
        gate_up=gate_up,
        inline_task=True,
        lds_base=lds_base,
        swiglu_limit=limit,
        swiglu_oai=oai,
    )
    if occupancy is not None:
        lds_bytes = layout["arena"] + (256 if gate_up else 0)
        if occupancy * ((lds_bytes + 2047) // 2048 * 2048) > 327680:
            raise ValueError("shared spec exceeds the routed occupancy LDS budget")
    nt = n // tn
    width = n // 2 if gate_up else n
    output_bytes = 1 if gate_up else 2

    @flyc.jit
    def task(
        arg_out: fx.Pointer,
        arg_a: fx.Pointer,
        arg_b: fx.Pointer,
        arg_sa: fx.Pointer,
        arg_sb: fx.Pointer,
        arg_sc: fx.Pointer,
        rows: fx.Int32,
        columns: fx.Int32,
        inner: fx.Int32,
        task_id: fx.Int32,
    ):
        mt = (rows + tm - 1) // tm
        expert = (
            fx.Int64(0) if const_expr(experts == 1) else fx.Int64(task_id // (mt * nt))
        )
        tile = task_id if const_expr(experts == 1) else task_id % (mt * nt)
        row_count = fx.Int64(rows)
        out = fx.recast_iter(fx.Int8, arg_out) + expert * (
            row_count * width * output_bytes
        )
        a = fx.recast_iter(fx.Int8, arg_a)
        sa = fx.recast_iter(fx.Int8, arg_sa)
        if const_expr(not gate_up):
            a = a + expert * (row_count * k)
            sa = sa + expert * (row_count * (k // 32))
        b = fx.recast_iter(fx.Int8, arg_b) + expert * (n * k)
        sb = fx.recast_iter(fx.Int8, arg_sb) + expert * (n * k // 1024)
        sc = fx.recast_iter(fx.Int8, arg_sc)
        if const_expr(gate_up):
            sc = sc + expert * (row_count * (width // 32))
        gemm(
            out,
            a,
            b,
            sa,
            sb,
            rows,
            columns,
            inner,
            inner // 32,
            inner,
            columns // 2 if gate_up else columns,
            sc,
            tile // nt,
            tile % nt,
            fx.Int32(0),
        )

    sfx = f"_cl{limit:g}" if limit > 0 else ""
    return task, block, f"shared_e{experts}_{name}{sfx}", layout, experts * nt
