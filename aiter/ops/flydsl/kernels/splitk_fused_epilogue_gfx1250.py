# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Fused split-K reduction shared by the K-split workgroups in one cluster."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.rocdl import cluster
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .gemm_common_gfx1250 import flush_lds_store, workgroup_barrier
from .tensor_shim import buf_copy_load, buf_copy_store, ptr_buf_tensor

CPOL_DEVICE = 16
CPOL_STORE_DEVICE = CPOL_DEVICE | 3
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
    flush_addr=None,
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
    """
    partial_elem = fx.Float32
    partial_bytes = 4
    vec = 4
    reduce_m = tile_m // split_k
    reduce_row = split_idx * reduce_m
    peer_m = tile_m - reduce_m
    lean = split_k == 2
    lanes_per_row = tile_n // vec
    rows_per_iter = block // lanes_per_row
    partial_vectors = MAX_PARTIAL_VECTORS // (block // 128)
    # Fewer rows than one pass of the block: the surplus threads sit idle.
    idle = rows_per_iter > reduce_m
    unroll = max(1, min(UNROLL, partial_vectors // split_k, reduce_m // rows_per_iter))
    row0 = tid // lanes_per_row
    col = (tid % lanes_per_row) * vec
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

    def _local(batch, u):
        if const_expr(idle):
            row = peer_m + fx.min(row0, reduce_m - 1)
        else:
            row = peer_m + row0 + (batch * unroll + u) * rows_per_iter
        return fx.ptr_load(
            lds_partial + row * c_lds_row + col,
            result_type=T.vec(vec, partial_elem.ir_type),
        )

    def _store(row, acc):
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
                                acc[j].to(elem), output_base + row * ldc64 + col + j
                            )
        else:
            buf_copy_store(
                output_buffer,
                row * fx.Int32(ldc64 // vec) + col // vec,
                acc.to(elem),
                elem,
                vec,
            )

    for batch in range(max(1, reduce_m // (rows_per_iter * unroll))):
        partial_indices = [
            tid + (batch * unroll + u) * block for u in range_constexpr(unroll)
        ]
        if const_expr(lean):
            # A two-term FP32 sum is commutative, so local-then-peer matches
            # split order bit for bit and needs no branch.
            peer_parts = [
                buf_copy_load(
                    peer_buffer, idx, partial_elem, vec, cache_modifier=CPOL_DEVICE
                )
                for idx in partial_indices
            ]
            values = [
                [_local(batch, u), peer_parts[u]] for u in range_constexpr(unroll)
            ]
        else:
            local_parts = [_local(batch, u) for u in range_constexpr(unroll)]
            parts = [
                [
                    fx.make_rmem_tensor(vec, partial_elem)
                    for s in range_constexpr(split_k)
                ]
                for u in range_constexpr(unroll)
            ]
            # Uniform branches skip the unpublished local stripe completely.
            # Stage all peer loads before converting or summing the fragments.
            for s in range_constexpr(split_k):
                for u in range_constexpr(unroll):
                    parts[u][s].store(local_parts[u])
                if split_idx != fx.Int32(s):
                    for u in range_constexpr(unroll):
                        parts[u][s].store(
                            buf_copy_load(
                                buffers[s],
                                partial_indices[u],
                                partial_elem,
                                vec,
                                cache_modifier=CPOL_DEVICE,
                            )
                        )
            values = [
                [parts[u][s].load() for s in range_constexpr(split_k)]
                for u in range_constexpr(unroll)
            ]
        for u in range_constexpr(unroll):
            acc = values[u][0]
            for s in range_constexpr(1, split_k):
                acc = acc + values[u][s]
            row = row0 + (batch * unroll + u) * rows_per_iter
            if const_expr(idle):
                if row < reduce_m:
                    _store(row, acc)
            else:
                _store(row, acc)

    if const_expr(not lean):
        if const_expr(flush_addr is not None):
            # The reduced rows go LDS -> TDM: flush them first (see flush_lds_store).
            flush_lds_store(flush_addr)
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


# Stores and loads of the register exchange at the cluster's coherence scope:
# SCOPE_SE, what LLVM emits for a gfx1250 syncscope("cluster") release / acquire.
CPOL_CLUSTER = 8


def register_splitk_plane_vec4(tile_m, tile_n, split_k):
    """dwordx4 units one split publishes: the (split_k - 1) / split_k of a tile it does not own."""
    return tile_m * tile_n // 4 * (split_k - 1) // split_k


# Plain Python, not @flyc.jit: every branch below is on trace-time constants or a
# select, so there is no control flow for the AST rewriter to turn into scf.
def emit_register_splitk_epilogue(
    *,
    elem,
    accs,
    wmma_n_rep,
    tid,
    block,
    tile_m,
    tile_n,
    wmb,
    wnb,
    lane16,
    kgrp,
    partials,
    out,
    c_off,
    ldc64,
    mn_oob,
    split_k,
    split_idx,
    flat_tile,
):
    """Split-K reduction straight from the accumulator registers.

    Accumulator fragment ``f`` (``accs[f]``: 8 FP32 of one output row per lane,
    columns ``kgrp * 8`` on) is owned by split ``f % split_k``. Each split
    stores the fragments it does not own in accumulator order (lane-contiguous
    dwordx4 pairs) to its plane of the tile's FP32 scratch and, after one
    cluster barrier, every split loads the peer copies of the fragments it owns,
    sums the split_k parts in split order (the order the row-stripe epilogue
    sums them) and stores them as ``elem``. Unlike that epilogue nothing goes
    through LDS or TDM, so the K splits need no other cluster barrier; the
    launch must not multicast (cluster = the K splits of one tile).
    """
    S = split_k
    n_acc = len(accs)
    groups = n_acc // S
    vec = 4
    plane = register_splitk_plane_vec4(tile_m, tile_n, S)
    z = fx.Int32(split_idx)
    scratch = ptr_buf_tensor(
        fx.recast_iter(
            fx.PointerType.get(fx.Float32.ir_type, partials.address_space), partials
        )
        + fx.Int64(flat_tile) * (S * plane * vec),
        fx.Float32,
        unit_elems=vec,
        num_records_bytes=fx.Int64(S * plane * vec * 4),
    )

    def _half(v, h):
        return Vec.from_elements(
            [v[h * vec + j] for j in range_constexpr(vec)], fx.Float32
        )

    def _by_split(values):
        # values[r] for r == z; z is uniform, so these are scalar-condition selects.
        v = values[0]
        for r in range_constexpr(1, S):
            v = (z == r).select(values[r], v)
        return v

    def _slot(g, k):
        # dwordx4 index of half 0 of the k-th published fragment of group g
        return (g * (S - 1) + k) * 2 * block + tid

    # Publish: in group g, slot k holds fragment g * S + (k if k < z else k + 1),
    # the k-th of the group's fragments this split does not own.
    for g in range_constexpr(groups):
        for k in range_constexpr(S - 1):
            v = _by_split(
                [
                    Vec(accs[g * S + (k if k < zz else k + 1)])
                    for zz in range_constexpr(S)
                ]
            )
            for h in range_constexpr(2):
                buf_copy_store(
                    scratch,
                    z * plane + _slot(g, k) + h * block,
                    _half(v, h),
                    fx.Float32,
                    vec,
                    cache_modifier=CPOL_CLUSTER,
                )
    # No stable FlyDSL call retires this wave's stores; a retired store is visible
    # to every workgroup of the cluster.
    fx.rocdl.s_wait_storecnt(0)
    cluster.cluster_barrier()

    # Gather every peer copy of the owned fragments before summing any of them.
    peers = []
    for g in range_constexpr(groups):
        row = []
        for p in range_constexpr(S - 1):
            src = (z > p).select(fx.Int32(p), fx.Int32(p + 1))
            k_src = (z < src).select(z, z - 1)  # src's slot for fragment g * S + z
            row.append(
                [
                    buf_copy_load(
                        scratch,
                        src * plane + _slot(g, k_src) + h * block,
                        fx.Float32,
                        vec,
                        cache_modifier=CPOL_CLUSTER,
                    )
                    for h in range_constexpr(2)
                ]
            )
        peers.append(row)

    # Rows past M fall outside the descriptor and are dropped; a tile has at most
    # tile_m rows, so the record count cannot overflow.
    rows = fx.max(0, fx.min(mn_oob, tile_m))
    output = ptr_buf_tensor(
        fx.recast_iter(fx.PointerType.get(elem.ir_type, out.address_space), out)
        + c_off,
        elem,
        unit_elems=8,
        num_records_bytes=fx.Int64(rows) * ldc64 * (elem.width // 8),
    )
    ldc8 = fx.Int32(ldc64 // 8)
    for g in range_constexpr(groups):
        own = _by_split([Vec(accs[g * S + zz]) for zz in range_constexpr(S)])
        total = []
        for h in range_constexpr(2):
            mine = _half(own, h)
            src = [peers[g][p][h] for p in range_constexpr(S - 1)]
            acc = None
            for s in range_constexpr(S):
                # Split s's part: its loaded copy, or this split's own at s == z.
                if s == 0:
                    part = (z == 0).select(mine, src[0])
                elif s == S - 1:
                    part = (z == S - 1).select(mine, src[S - 2])
                else:
                    part = (z < s).select(src[s - 1], (z == s).select(mine, src[s]))
                acc = part if acc is None else acc + part
            total.append(acc)
        value = Vec.from_elements(
            [total[h][j] for h in range_constexpr(2) for j in range_constexpr(vec)],
            fx.Float32,
        )
        # 8-element unit of this lane's row piece of fragment g * S + z
        unit = []
        for zz in range_constexpr(S):
            wm, wn = (g * S + zz) // wmma_n_rep, (g * S + zz) % wmma_n_rep
            unit.append(
                (wmb + wm * 16 + lane16) * ldc8 + (wnb + wn * 16 + kgrp * 8) // 8
            )
        buf_copy_store(output, _by_split(unit), value.to(elem), elem, 8)
