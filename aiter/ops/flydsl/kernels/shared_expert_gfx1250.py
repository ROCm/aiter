# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Local FP8 shared-expert tiles reused by grouped GEMM and S1F."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr

from aiter.ops.flydsl.kernels.gemm_a8w8_gfx1250 import build_gemm_a8w8_task

# (tile_m, tile_n, tile_k) by resident four-wave CTAs/CU.
_TILES = {1: (128, 256, 256), 2: (128, 256, 128), 4: (64, 128, 128)}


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
    occupancy,
    gate_up=False,
    swiglu_limit=0.0,
    swiglu_oai=False,
):
    """Fit one prepared shared projection into the routed CTA's LDS budget."""
    experts, n, k, b_1x32 = spec
    tm, tn, tk = _TILES[occupancy]
    # 1x32 scales need whole K tiles. Down can have an odd number of K128s.
    if b_1x32 and k % tk:
        tk = 128
    nb = min(3, (k + tk - 1) // tk + 1)
    if swiglu_limit < 0:
        raise ValueError("shared swiglu_limit must be >= 0")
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
        swiglu_limit=swiglu_limit,
        swiglu_oai=swiglu_oai,
    )
    lds_bytes = layout["arena"] + (256 if gate_up else 0)
    if occupancy * ((lds_bytes + 2047) // 2048 * 2048) > 327680:
        raise ValueError("shared spec exceeds the routed occupancy LDS budget")
    nt = n // tn
    width = n // 2 if gate_up else n
    output_bytes = 1 if gate_up else 2
    scale_bytes = n * k // (32 if b_1x32 else 1024)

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
        sb = fx.recast_iter(fx.Int8, arg_sb) + expert * scale_bytes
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

    sfx = f"_cl{swiglu_limit:g}" if swiglu_limit > 0 else ""
    return task, block, f"shared_e{experts}_{name}{sfx}", layout, tm, experts * nt
