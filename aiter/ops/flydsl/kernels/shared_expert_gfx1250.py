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


def build_shared_projection(
    spec, *, m_warp, n_warp, lds_base, gate_up, activation, c_cache_modifier=0
):
    """Build a single (expert, M tile, N tile) projection for either scheduler."""
    n, k, tm, tn, tk, nb, scale_rows, experts = spec
    if tm == tn:
        m_warp = n_warp = 2
    if activation not in ("silu", "swiglu"):
        raise ValueError("inline shared tasks support only SiLU and SwiGLU")
    if experts < 1:
        raise ValueError("shared tasks require a positive expert count")
    if min(n, k, tm, tn, tk) <= 0 or not all(
        (
            scale_rows in (1, 32),
            nb >= 2,
            tm % (16 * m_warp) == 0,
            tn % (16 * n_warp) == 0,
            tn % (64 if gate_up else 32) == 0,
            n % tn == 0,
            tk % 128 == 0,
            k % 32 == 0,
            nb <= shared_buffer_limit(k, tk, inline=True),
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
        b_scale_32x32=scale_rows == 32,
        k_tail=bool(k % tk),
        fuse_quant_out=gate_up,
        gu_interleaved=gate_up,
        fuse_act_mul=gate_up,
        activation=activation,
        inline_task=True,
        c_cache_modifier=c_cache_modifier,
        lds_base=lds_base,
    )
    width = n // 2 if gate_up else n
    output_bytes = 1 if gate_up else 2

    def project(buffers, rows, columns, inner, expert, m_tile, n_tile, swiglu_limit):
        arg_out, arg_a, arg_b, arg_sa, arg_sb, arg_sc = buffers
        expert = fx.Int64(expert)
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
        sb = fx.recast_iter(fx.Int8, arg_sb) + expert * (n * k // (scale_rows * 32))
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
            m_tile,
            n_tile,
            fx.Int32(0),
            swiglu_limit if gate_up else 0.0,
            0.0,
            0.0,
        )

    return project, block, name, layout


def build_shared_task(
    spec, *, m_warp, n_warp, lds_base, occupancy, gate_up=False, activation="silu"
):
    """Map a staged flat task ID to one shared projection tile."""
    n, _, tm, tn, _, _, _, experts = spec
    project, block, name, layout = build_shared_projection(
        spec,
        m_warp=m_warp,
        n_warp=n_warp,
        lds_base=lds_base,
        gate_up=gate_up,
        activation=activation,
    )
    lds_bytes = layout["arena"] + (256 if gate_up else 0)
    if occupancy > gfx1250_lds_residency(lds_bytes):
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
        swiglu_limit: fx.Float32 = float("inf"),
    ):
        mt = (rows + tm - 1) // tm
        expert = (
            fx.Int64(0) if const_expr(experts == 1) else fx.Int64(task_id // (mt * nt))
        )
        tile = task_id if const_expr(experts == 1) else task_id % (mt * nt)
        project(
            (arg_out, arg_a, arg_b, arg_sa, arg_sb, arg_sc),
            rows,
            columns,
            inner,
            expert,
            tile // nt,
            tile % nt,
            swiglu_limit,
        )

    return task, block, f"shared_e{experts}_{name}", layout, experts * nt


@functools.cache
def launch_shared_gemm2_ep():
    """EP embeds a process-local window handle, so this launcher stays on JIT."""
    from .mxfp4_preshuffle_gfx1250_tdm import _launch_gemm_a8w4_tdm
    from .tensor_shim import bind_jit_args

    def sync(*args):
        # Import mori only when tracing the fused synchronization path.
        from .mega_moe_gfx1250.combine_sync import combine_sync

        combine_sync(*args)

    return bind_jit_args(
        _launch_gemm_a8w4_tdm,
        build_shared_task=build_shared_task,
        shared_occupancy_for_routed=shared_occupancy_for_routed,
        combine_sync=sync,
    )
