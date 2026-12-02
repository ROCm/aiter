# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Local FP8 shared-expert tiles reused by grouped GEMM and S1F."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr

from aiter.ops.flydsl.kernels.gemm_a8w8_gfx1250 import build_gemm_a8w8_task

# (tile_m, tile_n, tile_k, buffers), keyed by resident four-wave CTAs/CU.
# Their input arenas are 300, 150 and 78 KiB respectively. Output staging
# aliases the inputs. Keep the four-CTA configuration used by decode GEMM2.
SHARED_TILES = {
    1: (128, 256, 256, 3),
    2: (64, 128, 256, 3),
    4: (64, 128, 128, 3),
}


def shared_spec_for_occupancy(spec, occupancy):
    """Select a shared tile within the routed kernel's residency budget."""
    m, n, k = spec[:3]
    tm, tn, tk, nb = SHARED_TILES[occupancy]
    # Shared weights require N divisible by 128, not necessarily by 256.
    tn = min(tn, n & -n)
    nb = min(nb, (k + tk - 1) // tk + 1)
    return (m, n, k, tm, tn, tk, nb, spec[7] if len(spec) == 8 else 1)


def shared_occupancy_for_routed(lds_bytes, kernel_attrs):
    """Conservative tier from routed LDS and explicit register placement.

    Registers may reduce residency further; choosing a smaller shared tile
    remains safe. Round a three-CTA LDS budget up to the four-CTA tier.
    """
    if kernel_attrs.get("rocdl.waves_per_eu") == "1":
        return 1
    resident = 327680 // ((lds_bytes + 2047) // 2048 * 2048)
    return 1 if resident <= 1 else (2 if resident == 2 else 4)


def build_shared_task(spec, *, m_warp, n_warp, lds_base, gate_up=False, occupancy=None):
    """Build tiles for (M,N,K,tile_m,tile_n,tile_k,nb[,experts]).

    Gate/up weights interleave gate and up columns. All shared experts read
    the same local input in original token order, bypassing dispatch.
    SiLU-times-up and MXFP8 quantization produce separate per-expert activations. Down reads these activations and writes BF16.
    Returns (task, block, name, layout, number_of_tiles).
    """
    if len(spec) not in (7, 8):
        raise ValueError("shared task needs (M,N,K,tile_m,tile_n,tile_k,nb[,experts])")
    if occupancy is not None:
        spec = shared_spec_for_occupancy(spec, occupancy)
    m, n, k, tm, tn, tk, nb = spec[:7]
    experts = spec[7] if len(spec) == 8 else 1
    if experts < 1:
        raise ValueError("shared tasks require a positive expert count")
    if min(m, n, k, tm, tn, tk) <= 0 or not all(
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
        b_scale_32x32=True,
        k_tail=bool(k % tk),
        fuse_quant_out=gate_up,
        gate_up=gate_up,
        inline_task=True,
        lds_base=lds_base,
    )
    mt, nt = (m + tm - 1) // tm, n // tn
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
        expert = fx.Int64(task_id // (mt * nt))
        tile = task_id % (mt * nt)
        out = fx.recast_iter(fx.Int8, arg_out) + expert * (m * width * output_bytes)
        a = fx.recast_iter(fx.Int8, arg_a)
        sa = fx.recast_iter(fx.Int8, arg_sa)
        if const_expr(not gate_up):
            a = a + expert * (m * k)
            sa = sa + expert * (m * k // 32)
        b = fx.recast_iter(fx.Int8, arg_b) + expert * (n * k)
        sb = fx.recast_iter(fx.Int8, arg_sb) + expert * (n * k // 1024)
        sc = fx.recast_iter(fx.Int8, arg_sc)
        if const_expr(gate_up):
            sc = sc + expert * (m * width // 32)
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

    return task, block, f"shared_e{experts}_m{m}_{name}", layout, experts * mt * nt
