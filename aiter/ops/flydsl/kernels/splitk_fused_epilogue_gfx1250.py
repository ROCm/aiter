# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Fused split-K reduction shared by the K-split workgroups in one cluster."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.rocdl import cluster
from flydsl.expr.typing import T

from .gemm_common_gfx1250 import workgroup_barrier
from .tensor_shim import buf_copy_load, buf_copy_store, ptr_buf_tensor

CPOL_DEVICE = 16
CPOL_STORE_DEVICE = CPOL_DEVICE | 3
# Device scope, non-temporal: the peer stripes are read once.
CPOL_LOAD_NT = CPOL_DEVICE | 1
UNROLL = 32
MAX_PARTIAL_VECTORS = 128  # 512 dwords per load batch, including split-K 8.


@flyc.jit
def emit_fused_splitk_epilogue(
    *,
    elem,
    tid,
    block,
    tile_m,
    tile_n,
    lds_base_ptr,
    partials,
    out,
    c_off,
    ldc64,
    c_lds_row,
    split_k,
    split_idx,
    mn_oob,
    flat_tile,
    n_oob=None,
    nt_loads=False,
):
    """Reduce disjoint row ranges using all of a tile's split-K workgroups.

    The launch clusters every K split of a tile together in grid.z, so the
    cluster barrier alone orders the exchange: no flags, no spinning, and no
    resident-grid precondition.  Each workgroup owns ``tile_m // split_k``
    rows, keeps its own stripe in LDS, and publishes only the peer rows --
    the caller has already rotated its LDS rows so those are contiguous.
    At ``split_k == 2`` the reduced stripe goes straight to global and the
    scratch holds peer rows only; deeper splits keep the padded plane and a
    final LDS + TDM store.  The sum stays in FP32 and in split order.
    A row of ``tile_n // 4`` vectors that does not split evenly over the block
    (``tile_n`` 192: 48 vectors, 128 threads) is reduced in column chunks of the
    largest power-of-two vector count dividing it; every chunk's loads issue
    before the first sum. ``nt_loads`` reads the peer stripes non-temporally.
    """
    cpol_load = CPOL_LOAD_NT if nt_loads else CPOL_DEVICE
    partial_elem = fx.Float32
    partial_bytes = 4
    vec = 4
    reduce_m = tile_m // split_k
    reduce_row = split_idx * reduce_m
    peer_m = tile_m - reduce_m
    lean = split_k == 2
    lanes_per_row = tile_n // vec
    chunk_lanes = (
        lanes_per_row if block % lanes_per_row == 0 else lanes_per_row & -lanes_per_row
    )
    assert block % chunk_lanes == 0, "a fused split-K row chunk must fit the block"
    n_chunks = lanes_per_row // chunk_lanes
    rows_per_iter = block // chunk_lanes
    partial_vectors = MAX_PARTIAL_VECTORS // (block // 128)
    # Rows a thread reduces per batch: as many as fit the load cap (every chunk's
    # loads of a batch issue together) and divide the stripe.
    assert (
        reduce_m % rows_per_iter == 0
    ), "the fused split-K stripe must be whole row batches"
    stripe_iters = reduce_m // rows_per_iter
    cap = min(UNROLL, partial_vectors // (split_k * n_chunks), stripe_iters)
    unroll = max(u for u in range(1, cap + 1) if stripe_iters % u == 0)
    row0 = tid // chunk_lanes
    col0 = (tid % chunk_lanes) * vec
    # Vector index of this thread's first element in a stripe of tile_n columns.
    vec0 = row0 * lanes_per_row + tid % chunk_lanes if n_chunks > 1 else tid
    plane = fx.Int64((peer_m if lean else tile_m) * tile_n)
    partial_base = (
        fx.recast_iter(
            fx.PointerType.get(partial_elem.ir_type, partials.address_space), partials
        )
        + fx.Int64(flat_tile) * split_k * plane
    )
    lds_partial = fx.recast_iter(partial_elem, lds_base_ptr)
    lds_out = fx.recast_iter(elem, lds_base_ptr)

    # Each scratch plane holds only the rotated peer rows, including on an M
    # tail; the output descriptor discards the invalid logical rows.
    partial_out = partial_base + fx.Int64(split_idx) * plane
    out_tile = (peer_m, c_lds_row)
    dst = fx.Tensor(
        fx.make_view(
            partial_out, fx.make_layout((peer_m, tile_n), (fx.Int64(tile_n), 1))
        )
    )
    store, out_coord = fx.rocdl.cdna5.make_tiled_tdm_atom(
        fx.rocdl.TensorStore(cache_modifier=CPOL_STORE_DEVICE),
        dst,
        fx.make_layout(out_tile, (c_lds_row, 1)),
        out_tile,
        num_warps=block // 32,
    )
    out_blk = fx.zipped_divide(out_coord, out_tile)[None, (0, None)]
    lds_box = fx.Tensor(
        fx.make_view(
            lds_partial,
            fx.make_layout((out_tile, 1), ((c_lds_row, 1), peer_m * c_lds_row)),
        )
    )
    tOs, tOg = fx.rocdl.cdna5.tdm_partition(
        store, fx.rocdl.wave_id(), fx.make_layout(block // 32, 1), lds_box, out_blk
    )
    fx.copy(store, tOs[None, 0], tOg[None, 0])
    fx.rocdl.tdm_ops.tensor_wait(0)
    cluster.cluster_barrier()

    output_base = (
        fx.recast_iter(fx.PointerType.get(elem.ir_type, out.address_space), out)
        + c_off
        + fx.Int64(reduce_row) * ldc64
    )
    remaining = mn_oob - reduce_row
    valid_rows = (remaining > 0).select(remaining, fx.Int32(0))
    if const_expr(lean and n_oob is None):
        # The descriptor's record count drops the stores of rows past M, tail tile or not.
        # Cap it at this stripe's reduce_m rows: the rows left to M can exceed 4 GiB.
        stripe_rows = (valid_rows < reduce_m).select(valid_rows, fx.Int32(reduce_m))
        output_buffer = ptr_buf_tensor(
            output_base,
            elem,
            unit_elems=vec,
            num_records_bytes=fx.Int64(stripe_rows) * ldc64 * 2,
        )
    if const_expr(lean):
        # Both peer stripes start at offset zero, so the descriptor needs no
        # split-index term.
        peer_buffer = ptr_buf_tensor(
            partial_base + fx.Int64(1 - split_idx) * plane,
            partial_elem,
            unit_elems=vec,
            num_records_bytes=fx.Int64(reduce_m * tile_n * partial_bytes),
        )
    else:
        # Select the cyclic peer stripe in each uniform buffer base. Keeping
        # that offset out of the per-vector indices avoids vector arithmetic.
        buffers = [
            ptr_buf_tensor(
                partial_base
                + fx.Int64(s) * plane
                + fx.Int64((split_idx + split_k - s - 1) & (split_k - 1))
                * (reduce_m * tile_n),
                partial_elem,
                unit_elems=vec,
                num_records_bytes=fx.Int64(reduce_m * tile_n * partial_bytes),
            )
            for s in range_constexpr(split_k)
        ]

    def _local(batch, u, col):
        return fx.ptr_load(
            lds_partial
            + (peer_m + row0 + (batch * unroll + u) * rows_per_iter) * c_lds_row
            + col,
            result_type=T.vec(vec, partial_elem.ir_type),
        )

    for batch in range(reduce_m // (rows_per_iter * unroll)):
        cols = [
            col0 + chunk * chunk_lanes * vec if chunk else col0
            for chunk in range_constexpr(n_chunks)
        ]
        partial_indices = [
            [
                (
                    vec0
                    + chunk * chunk_lanes
                    + (batch * unroll + u) * rows_per_iter * lanes_per_row
                    if const_expr(n_chunks > 1)
                    else tid + (batch * unroll + u) * block
                )
                for u in range_constexpr(unroll)
            ]
            for chunk in range_constexpr(n_chunks)
        ]
        if const_expr(lean):
            # A two-term FP32 sum is commutative, so local-then-peer matches
            # split order bit for bit and needs no branch.
            peer_parts = [
                [
                    buf_copy_load(
                        peer_buffer, idx, partial_elem, vec, cache_modifier=cpol_load
                    )
                    for idx in partial_indices[chunk]
                ]
                for chunk in range_constexpr(n_chunks)
            ]
            values = [
                [
                    [_local(batch, u, cols[chunk]), peer_parts[chunk][u]]
                    for u in range_constexpr(unroll)
                ]
                for chunk in range_constexpr(n_chunks)
            ]
        else:
            local_parts = [
                [_local(batch, u, cols[chunk]) for u in range_constexpr(unroll)]
                for chunk in range_constexpr(n_chunks)
            ]
            parts = [
                [
                    [
                        fx.make_rmem_tensor(vec, partial_elem)
                        for s in range_constexpr(split_k)
                    ]
                    for u in range_constexpr(unroll)
                ]
                for chunk in range_constexpr(n_chunks)
            ]
            # Uniform branches skip the unpublished local stripe completely.
            # Stage all peer loads before converting or summing the fragments.
            for s in range_constexpr(split_k):
                for chunk in range_constexpr(n_chunks):
                    for u in range_constexpr(unroll):
                        parts[chunk][u][s].store(local_parts[chunk][u])
                if split_idx != fx.Int32(s):
                    for chunk in range_constexpr(n_chunks):
                        for u in range_constexpr(unroll):
                            parts[chunk][u][s].store(
                                buf_copy_load(
                                    buffers[s],
                                    partial_indices[chunk][u],
                                    partial_elem,
                                    vec,
                                    cache_modifier=cpol_load,
                                )
                            )
            values = [
                [
                    [parts[chunk][u][s].load() for s in range_constexpr(split_k)]
                    for u in range_constexpr(unroll)
                ]
                for chunk in range_constexpr(n_chunks)
            ]
        for chunk in range_constexpr(n_chunks):
            col = cols[chunk]
            for u in range_constexpr(unroll):
                acc = values[chunk][u][0]
                for s in range_constexpr(1, split_k):
                    acc = acc + values[chunk][u][s]
                row = row0 + (batch * unroll + u) * rows_per_iter
                if const_expr(not lean):
                    fx.ptr_store(acc.to(elem), lds_out + row * c_lds_row + col)
                elif const_expr(n_oob is not None):
                    if row < valid_rows:
                        if col + vec <= n_oob:
                            fx.ptr_store(acc.to(elem), output_base + row * ldc64 + col)
                        else:
                            for j in range_constexpr(vec):
                                if col + j < n_oob:
                                    fx.ptr_store(
                                        acc[j].to(elem),
                                        output_base + row * ldc64 + col + j,
                                    )
                else:
                    buf_copy_store(
                        output_buffer,
                        row * fx.Int32(ldc64 // vec) + col // vec,
                        acc.to(elem),
                        elem,
                        vec,
                    )

    if const_expr(not lean):
        workgroup_barrier(use_cluster=False)
        out_tile2 = (reduce_m, c_lds_row)
        # The view carries the store's bounds, so the N clamp has to live here.
        out_n = tile_n if n_oob is None else fx.max(0, fx.min(n_oob, tile_n))
        tile_out = fx.Tensor(
            fx.make_view(output_base, fx.make_layout((valid_rows, out_n), (ldc64, 1)))
        )
        store_atom, out_coord2 = fx.rocdl.cdna5.make_tiled_tdm_atom(
            fx.rocdl.TensorStore(),
            tile_out,
            fx.make_layout(out_tile2, (c_lds_row, 1)),
            out_tile2,
            num_warps=block // 32,
        )
        out_blk2 = fx.zipped_divide(out_coord2, out_tile2)[None, (0, None)]
        lds_box2 = fx.Tensor(
            fx.make_view(
                lds_out,
                fx.make_layout((out_tile2, 1), ((c_lds_row, 1), reduce_m * c_lds_row)),
            )
        )
        tO2s, tO2g = fx.rocdl.cdna5.tdm_partition(
            store_atom,
            fx.rocdl.wave_id(),
            fx.make_layout(block // 32, 1),
            lds_box2,
            out_blk2,
        )
        fx.copy(store_atom, tO2s[None, 0], tO2g[None, 0])
        fx.rocdl.tdm_ops.tensor_wait(0)
