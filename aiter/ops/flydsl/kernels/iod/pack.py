# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""GPU packer of the IOD-placed MoE weight (``aiter.ops.flydsl.iod_locality``).

One workgroup per unit (expert e, column c, k-block a): it reads the unit's
256 rows x 128 k of the raw weight ([E, N, K/2] bytes) in the 16x16-shuffled
order and its 256 rows' 4 scale bytes ([E, N, K/32]), and writes them to the
unit's granule and scale slot (``compact_math``, the arithmetic the GEMMs
read the layout with). ``interleave`` takes GGUU stage-1 rows as GUGU.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr

from aiter.aot.flydsl.aot_launch import aot_factory

BLOCK = 256


@aot_factory("iod_pack_gfx1250")
@functools.cache
def build_pack(k4=False):
    """One launcher per layout. Grid axes index k-block, column and
    expert directly, avoiding division by runtime dimensions."""

    from ..tensor_shim import buf_copy_load, buf_copy_store, ptr_buf_tensor
    from .compact_math import column_plan, compact_units, k4_units, origin_half
    from .device import loc_sel

    @flyc.kernel(name="iod_loc_pack", known_block_size=[BLOCK, 1, 1])
    def kernel(
        src_b: fx.Int64,
        src_s: fx.Int64,
        dst_b: fx.Int64,
        dst_s: fx.Int64,
        nc: fx.Int32,
        ka: fx.Int32,
        interleave: fx.Int32,
    ):
        a = fx.Int32(fx.block_idx.x)
        c = fx.Int32(fx.block_idx.y)
        e = fx.Int32(fx.block_idx.z)
        tid = fx.Int32(fx.thread_idx.x)
        half = nc << 7
        row_vec = ka << 2
        expert_s = (fx.Int64(nc) * fx.Int64(ka)) << 10
        expert_b = expert_s << 4
        if const_expr(k4):
            d, q, u = k4_units(e, c, a, nc, ka, loc_sel)
            # Scales immediately follow B in the same allocation. Count
            # 32-KiB granule pairs from the allocation's physical origin.
            scale_base = (fx.Int32(fx.grid_dim.z) * nc * ka) >> 1
        else:
            d, q, u = compact_units(column_plan(e, c, nc, ka, loc_sel), a, ka, loc_sel)
            scale_base = 0
        qs = u >> 4
        gran = (q << 1) + origin_half(q, d)
        slot = (((qs << 1) + origin_half(qs + scale_base, d)) << 4) + (u & 15)

        # B: 16-byte vector v of the unit = row group v / 64, k vector
        # (v / 16) % 4, row v % 16.
        sb = ptr_buf_tensor(src_b + fx.Int64(e) * expert_b, fx.Int32, unit_elems=4)
        db = ptr_buf_tensor(dst_b + (fx.Int64(gran) << 14), fx.Int32, unit_elems=4)
        for i in range_constexpr(1024 // BLOCK):
            v = tid + i * BLOCK
            r = c * 256 + (v >> 6) * 16 + (v & 15)
            r = loc_sel(interleave != 0, (r >> 1) + (r & 1) * half, r)
            src = r * row_vec + a * 4 + ((v >> 4) & 3)
            buf_copy_store(db, v, buf_copy_load(sb, src, fx.Int32, 4), fx.Int32, 4)

        # Scales: row tid's 4 bytes of k-block a, rows in order.
        ss = ptr_buf_tensor(src_s + fx.Int64(e) * expert_s, fx.Int32)
        ds = ptr_buf_tensor(dst_s + (fx.Int64(slot) << 10), fx.Int32)
        sr = c * 256 + tid
        sr = loc_sel(interleave != 0, (sr >> 1) + (sr & 1) * half, sr)
        buf_copy_store(ds, tid, buf_copy_load(ss, sr * ka + a))

    @flyc.jit
    def launch(
        src_b: fx.Int64,
        src_s: fx.Int64,
        dst_b: fx.Int64,
        dst_s: fx.Int64,
        experts: fx.Int32,
        nc: fx.Int32,
        ka: fx.Int32,
        interleave: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(src_b, src_s, dst_b, dst_s, nc, ka, interleave).launch(
            grid=(ka, nc, experts), block=(BLOCK, 1, 1), stream=stream
        )

    return launch


def preload_iod_pack(device, *, k4=False):
    """Build or load the shape-independent packer without launching it."""
    from ..tensor_shim import _preload_compiled

    return _preload_compiled(
        build_pack.lazy(k4=k4),
        0,
        0,
        0,
        0,  # weight, scale and their destinations (raw addresses)
        1,
        8,
        4,
        0,  # experts, columns, k-blocks, interleave
        fx.Stream(None),
        specialization_key=device,
    )
