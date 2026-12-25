# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Local FP8 shared-expert tiles reused by grouped GEMM and S1F."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr

from aiter.jit.utils.chip_info import gfx1250_lds_residency
from aiter.ops.flydsl.kernels.gemm_a8w8_gfx1250 import build_gemm_a8w8_task

from .gemm_common_gfx1250 import shared_buffer_limit


def shared_occupancy_for_routed(lds_bytes, kernel_attrs):
    """Conservative tier from routed LDS and explicit register placement.

    Registers may reduce residency further; choosing a smaller shared tile
    remains safe. Round a three-CTA LDS budget up to the four-CTA tier.
    """
    if kernel_attrs.get("rocdl.waves_per_eu") == "1":
        return 1
    resident = gfx1250_lds_residency(lds_bytes)
    return 1 if resident <= 1 else (2 if resident == 2 else 4)


def build_shared_task(
    spec, *, m_warp, n_warp, lds_base, occupancy, gate_up=False, activation="silu"
):
    """Build the supplied (M,N,K,tile_m,tile_n,tile_k,nb,experts) spec.

    Occupancy validates the LDS budget; it does not change the supplied tile.
    Gate/up weights interleave gate and up columns. All shared experts read
    the same local input in original token order, bypassing dispatch.
    The gate/up activation and MXFP8 quantization produce separate per-expert
    activations. Down reads these activations and writes BF16.
    M=0 denotes a runtime row count. Task indexing and expert strides always
    use the supplied runtime rows. Returns (task, block, name, layout,
    tiles_per_m_tile); multiply the last value by ceil(rows / tile_m).
    """
    if len(spec) not in (8, 9):
        raise ValueError(
            "shared task needs (M,N,K,tile_m,tile_n,tile_k,nb,experts[,gate_block])"
        )
    m, n, k, tm, tn, tk, nb, experts = spec[:8]
    gate_block = spec[8] if len(spec) == 9 else 1
    if gate_block not in (1, 32) or (gate_block == 32 and not gate_up):
        raise ValueError("Invalid gate/up interleave")
    if tm == tn:
        m_warp = n_warp = 2
    if activation not in ("silu", "swiglu"):
        raise ValueError("inline shared tasks support only SiLU and SwiGLU")
    if experts < 1:
        raise ValueError("shared tasks require a positive expert count")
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
                nb <= shared_buffer_limit(k, tk, inline=True),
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
        b_scale_32x32=True,
        k_tail=bool(k % tk),
        fuse_quant_out=gate_up,
        gate_up=gate_up,
        activation=activation,
        inline_task=True,
        gate_block=gate_block,
        lds_base=lds_base,
    )
    lds_bytes = layout["arena"] + (256 if gate_up else 0)
    if occupancy > gfx1250_lds_residency(lds_bytes):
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
        swiglu_limit: fx.Float32 = float("inf"),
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
            sa = sa + expert * ((row_count * (k // 32) + 7) // 8 * 8)
        b = fx.recast_iter(fx.Int8, arg_b) + expert * (n * k)
        sb = fx.recast_iter(fx.Int8, arg_sb) + expert * (n * k // 1024)
        sc = fx.recast_iter(fx.Int8, arg_sc)
        if const_expr(gate_up):
            sc = sc + expert * ((row_count * (width // 32) + 7) // 8 * 8)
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
            swiglu_limit if gate_up else 0.0,
            0.0,
            0.0,
        )

    suffix = "_gu32" if gate_block == 32 else ""
    return task, block, f"shared_e{experts}_{name}{suffix}", layout, experts * nt


@functools.cache
def launch_shared_gemm2_ep():
    """EP embeds a process-local window handle, so this launcher stays on JIT."""
    from .mxfp4_preshuffle_gfx1250_tdm import launch_gemm_a8w4_tdm, make_gemm2_launcher

    def sync(*args):
        # Import mori only when tracing the fused synchronization path.
        from .mega_moe_gfx1250.combine import combine_sync

        combine_sync(*args)

    exe = make_gemm2_launcher(
        build_shared_task=build_shared_task,
        shared_occupancy_for_routed=shared_occupancy_for_routed,
        combine_sync=sync,
    )
    exe.compile_hints = dict(launch_gemm_a8w4_tdm.compile_hints)
    return exe
