# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Local FP8 shared-expert tiles for S1F, grouped GEMM and the megakernel."""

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


def build_shared_projection(
    n,
    k,
    *,
    tile,
    m_warp,
    n_warp,
    lds_base,
    w_scale_1x32,
    gate_up,
    swiglu_limit=0.0,
    swiglu_oai=False,
    c_cache_modifier=0,
):
    """Build one (expert, m-tile, n-tile) task, independent of queue order."""
    tm, tn, tk, nb = tile
    if w_scale_1x32 and k % tk:
        raise ValueError("1x32 shared weight scales need K divisible by tile_k")
    if swiglu_limit < 0:
        raise ValueError("shared swiglu_limit must be >= 0")
    gemm, block, name, layout = build_gemm_a8w8_task(
        tile_m=tm,
        tile_n=tn,
        tile_k=tk,
        m_warp=m_warp,
        n_warp=n_warp,
        out_is_f16=0,
        num_buffers=min(nb, (k + tk - 1) // tk + 1),
        cluster_m=1,
        cluster_n=1,
        is_mxscale=True,
        block_size=32,
        b_scale_32x32=not w_scale_1x32,
        k_tail=bool(k % tk),
        fuse_quant_out=gate_up,
        gate_up=gate_up,
        inline_task=True,
        lds_base=lds_base,
        c_cache_modifier=c_cache_modifier,
        swiglu_limit=float(swiglu_limit) if gate_up else 0.0,
        swiglu_oai=bool(swiglu_oai) and gate_up,
    )
    width = n // 2 if gate_up else n
    output_bytes = 1 if gate_up else 2
    scale_bytes = n * k // (32 if w_scale_1x32 else 1024)

    def project(buffers, rows, columns, inner, expert, m_tile, n_tile):
        out, a, b, sa, sb, sc = buffers
        e = fx.Int64(expert)
        row = e * fx.Int64(rows)
        out = fx.recast_iter(fx.Int8, out) + row * (width * output_bytes)
        a = fx.recast_iter(fx.Int8, a)
        sa = fx.recast_iter(fx.Int8, sa)
        # Gate/up reads the same local input for every expert. Down reads
        # that expert's quantized intermediate and writes BF16, without scales.
        if gate_up:
            sc = fx.recast_iter(fx.Int8, sc) + row * (width // 32)
        else:
            a = a + row * k
            sa = sa + row * (k // 32)
            sc = out
        gemm(
            out,
            a,
            fx.recast_iter(fx.Int8, b) + e * (n * k),
            sa,
            fx.recast_iter(fx.Int8, sb) + e * scale_bytes,
            rows,
            columns,
            inner,
            inner // 32,
            inner,
            columns // 2 if gate_up else columns,
            sc,
            m_tile,
            n_tile,
            fx.Int32(0),
        )

    return project, block, name, layout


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
    """Adapt the projection to the flat task IDs of S1F and grouped GEMM2."""
    experts, n, k, w_scale_1x32 = spec
    tm, tn, tk = _TILES[occupancy]
    if w_scale_1x32 and k % tk:
        tk = 128
    project, block, name, layout = build_shared_projection(
        n,
        k,
        tile=(tm, tn, tk, 3),
        m_warp=m_warp,
        n_warp=n_warp,
        lds_base=lds_base,
        w_scale_1x32=w_scale_1x32,
        gate_up=gate_up,
        swiglu_limit=swiglu_limit,
        swiglu_oai=swiglu_oai,
    )
    lds_bytes = layout["arena"] + (256 if gate_up else 0)
    if occupancy * ((lds_bytes + 2047) // 2048 * 2048) > 327680:
        raise ValueError("shared spec exceeds the routed occupancy LDS budget")
    nt = n // tn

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
        expert = fx.Int32(0) if const_expr(experts == 1) else task_id // (mt * nt)
        tile = task_id if const_expr(experts == 1) else task_id % (mt * nt)
        buffers = (arg_out, arg_a, arg_b, arg_sa, arg_sb, arg_sc)
        project(buffers, rows, columns, inner, expert, tile // nt, tile % nt)

    sfx = f"_cl{swiglu_limit:g}" if swiglu_limit > 0 else ""
    return task, block, f"shared_e{experts}_{name}{sfx}", layout, tm, experts * nt
