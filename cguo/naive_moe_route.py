# SPDX-License-Identifier: MIT
"""Naive MegaMoE route map + A gather on gfx1250: three FlyDSL launches.

Input: mori's token-major recv rows (fp4 payload, e8m0 rows, global topk ids,
``num_valid`` live rows). Output: the contiguous-M layout the naive GEMM reads.

    1. route   grid over routes. Every live route on one of this rank's experts
               takes a slot in its expert: a workgroup-scope LDS atomic ranks it
               inside the workgroup, then one device atomic per (workgroup,
               expert) on ``counts`` reserves the workgroup's run of slots.
               Every other route gets DROPPED_ROUTE_ROW.
    2. psum    one workgroup. starts[e] = sum_{i<e} round_up(counts[i], align),
               psum[e] = starts[e] + counts[e], then ``counts`` back to zero for
               the next call (this is its only reader, so no extra launch).
    3. gather  one wave per route. row = starts[e] + slot goes to route_rows,
               the payload row to a[row], and its e8m0 scales straight into
               GEMM1's [M/tile_m][K/tile_k][tile_m][tile_k/32] layout. With
               ``scatter`` it also fills GEMM2's row map: row_map[row] = (the
               TDM row of route (s, t, k)'s comb slot on its source rank s, the
               route's weight), production's interleaved (dst, weight) row map.

Slots inside an expert come out in atomic order. Each GEMM row is computed on
its own and lands in its route's own comb slot, which the combine sums in k
order, so the result does not depend on it. Padding rows of ``a`` / ``a_scale`` are left as they are:
the GEMMs never store those rows.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels.moe_route_maps import DROPPED_ROUTE_ROW, _i32_ptr
from aiter.ops.flydsl.kernels.tensor_shim import (
    _run_compiled,
    buf_copy_atom,
    current_stream_arg,
    ptr_arg,
    ptr_buf_tensor,
)
from flydsl.expr import const_expr, gpu, range_constexpr

WAVE = 32
BLOCK = 256  # route / gather workgroup
MAX_EXPERTS = BLOCK  # one LDS counter and one scan lane per expert


def ceildiv(a, b):
    return (a + b - 1) // b


@fx.struct
class _RouteLds:
    cnt: fx.Array[fx.Int32, MAX_EXPERTS, 16]


@fx.struct
class _ScanLds:
    lds0: fx.Array[fx.Int32, MAX_EXPERTS, 16]
    lds1: fx.Array[fx.Int32, MAX_EXPERTS, 16]


@functools.cache
def build_route(experts):
    assert experts <= MAX_EXPERTS

    @flyc.kernel(name=f"naive_moe_route_e{experts}", known_block_size=[BLOCK, 1, 1])
    def kernel(
        topk_ids: fx.Pointer,  # [routes] int32 global expert ids
        num_valid: fx.Pointer,  # [1] int32 live recv rows
        counts: fx.Pointer,  # [experts] int32, zero on entry
        route_slot: fx.Pointer,  # [routes] int32 out: slot in its expert
        routes: fx.Int32,
        topk: fx.Int32,
        first_expert: fx.Int32,
    ):
        tid = fx.Uint32(fx.thread_idx.x)
        route = fx.Uint32(fx.block_idx.x) * BLOCK + tid
        cnt = fx.SharedAllocator().allocate(_RouteLds).peek().cnt.ptr
        if tid < experts:
            cnt[tid] = fx.Int32(0)
        gpu.barrier()

        live = route < fx.Uint32(ptr_buf_tensor(num_valid)[fx.Uint32(0)] * topk)
        local = fx.Int32(-1)
        if live:
            local = fx.Int32(ptr_buf_tensor(topk_ids)[route]) - first_expert
        kept = (local >= 0) & (local < experts)
        rank = fx.Int32(0)
        if kept:
            rank = fx.Int32(
                fx.atomic_add(
                    cnt + fx.Uint32(local), fx.Int32(1), syncscope="workgroup"
                )
            )
        gpu.barrier()

        # One device atomic per expert this workgroup hit; its count becomes its base.
        if tid < experts:
            n = cnt[tid]
            base = fx.Int32(0)
            if n != 0:
                base = fx.Int32(
                    fx.atomic_add(_i32_ptr(counts) + tid, n, syncscope="agent")
                )
            cnt[tid] = base
        gpu.barrier()

        if route < fx.Uint32(routes):
            slot = fx.Int32(DROPPED_ROUTE_ROW)
            if kept:
                slot = cnt[fx.Uint32(local)] + rank
            ptr_buf_tensor(route_slot)[route] = slot

    @flyc.jit
    def launch(
        topk_ids: fx.Pointer,
        num_valid: fx.Pointer,
        counts: fx.Pointer,
        route_slot: fx.Pointer,
        routes: fx.Int32,
        topk: fx.Int32,
        first_expert: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(
            topk_ids, num_valid, counts, route_slot, routes, topk, first_expert
        ).launch(
            grid=((routes + BLOCK - 1) // BLOCK, 1, 1),
            block=(BLOCK, 1, 1),
            stream=stream,
        )

    return launch


@functools.cache
def build_psum(experts, align):
    assert experts <= MAX_EXPERTS
    lanes = max(WAVE, 1 << (experts - 1).bit_length())  # one scan lane per expert

    @flyc.kernel(
        name=f"naive_moe_psum_e{experts}_a{align}", known_block_size=[lanes, 1, 1]
    )
    def kernel(
        counts: fx.Pointer,  # [experts] int32 in, zeroed on the way out
        starts: fx.Pointer,  # [experts] int32 out
        psum: fx.Pointer,  # [experts] int32 out
    ):
        tid = fx.Uint32(fx.thread_idx.x)
        lds = fx.SharedAllocator().allocate(_ScanLds).peek()
        src, dst = lds.lds0.ptr, lds.lds1.ptr
        in_expert = tid < experts
        n = fx.Uint32(0)
        if in_expert:
            n = fx.Uint32(ptr_buf_tensor(counts)[tid])
        src[tid] = fx.Int32((n + (align - 1)) // align * align)
        gpu.barrier()

        # Inclusive Hillis-Steele scan of the tile-padded counts.
        for i in range_constexpr(lanes.bit_length() - 1):
            prev = fx.Int32(0)
            if tid >= (1 << i):
                prev = src[tid - (1 << i)]
            dst[tid] = src[tid] + prev
            gpu.barrier()
            src, dst = dst, src

        if in_expert:
            start = fx.Int32(0)
            if tid != 0:
                start = src[tid - 1]
            ptr_buf_tensor(starts)[tid] = start
            ptr_buf_tensor(psum)[tid] = start + fx.Int32(n)
            ptr_buf_tensor(counts)[tid] = fx.Int32(0)

    @flyc.jit
    def launch(
        counts: fx.Pointer,
        starts: fx.Pointer,
        psum: fx.Pointer,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(counts, starts, psum).launch(
            grid=(1, 1, 1), block=(lanes, 1, 1), stream=stream
        )

    return launch


@functools.cache
def build_gather(hidden, tile_m, tile_k, scatter=None):
    """scatter: None, or (max_tokens, row_units): recv row r is source rank
    r // max_tokens's token r % max_tokens, and one comb slot spans row_units TDM
    rows (see naive_moe_p2p.CombScatter)."""
    PAY_UNITS = hidden // 2 // 16  # 16-byte buffer ops per payload row
    assert (
        PAY_UNITS % WAVE == 0
    ), f"hidden={hidden}: payload row is not whole waves of 16 B"
    assert (
        hidden % tile_k == 0
    ), f"hidden={hidden} must be a multiple of tile_k={tile_k}"
    SC_DW = hidden // 32 // 4  # e8m0 dwords per row
    K_TILES = hidden // tile_k
    CHUNK_DW = tile_k // 32 // 4  # dwords of one (row, K tile) scale chunk
    BLOCK_DW = tile_m * CHUNK_DW  # dwords of one (M tile, K tile) scale block
    ROUTES = BLOCK // WAVE  # routes per workgroup
    MAX_TOKENS, ROW_UNITS = scatter if scatter is not None else (0, 0)

    @flyc.kernel(
        name=f"naive_moe_gather_h{hidden}_m{tile_m}_k{tile_k}"
        + ("" if scatter is None else "_rowmap"),
        known_block_size=[BLOCK, 1, 1],
    )
    def kernel(
        x: fx.Pointer,  # [R, hidden/2] fp4 payload rows, x_row_units * 16 B apart
        x_scale: fx.Pointer,  # [R, >= hidden/32] e8m0 rows, x_scale_row_dwords * 4 B apart
        topk_ids: fx.Pointer,  # [routes] int32 global expert ids
        starts: fx.Pointer,  # [experts] int32
        route_rows: fx.Pointer,  # [routes] int32: slot in, contiguous row out
        a: fx.Pointer,  # [M, hidden/2] out
        a_scale: fx.Pointer,  # [M/tile_m, K_TILES, tile_m, tile_k/32] e8m0 out
        topk_weights: fx.Pointer,  # scatter: [routes] fp32
        comb_row0: fx.Pointer,  # scatter: [world] int32, rank s's first comb TDM row
        row_map: fx.Pointer,  # scatter: [M, 2] int32 out, (TDM row, weight bits)
        routes: fx.Int32,
        topk: fx.Int32,
        first_expert: fx.Int32,
        x_row_units: fx.Int32,
        x_scale_row_dwords: fx.Int32,
    ):
        tid = fx.Uint32(fx.thread_idx.x)
        lane = tid % WAVE
        route = fx.Uint32(fx.block_idx.x) * ROUTES + tid // WAVE
        rows_t = ptr_buf_tensor(route_rows)
        slot = fx.Int32(DROPPED_ROUTE_ROW)
        if route < fx.Uint32(routes):
            slot = fx.Int32(rows_t[route])
        if slot >= 0:
            expert = fx.Uint32(fx.Int32(ptr_buf_tensor(topk_ids)[route]) - first_expert)
            row = fx.Uint32(ptr_buf_tensor(starts)[expert]) + fx.Uint32(slot)
            token = route // fx.Uint32(topk)
            if lane == 0:
                rows_t[route] = fx.Int32(row)
                if const_expr(scatter is not None):
                    # recv row `token` is (source rank s, token t); the route's comb
                    # slot on s is t * topk + k, ROW_UNITS TDM rows each.
                    src = token // fx.Uint32(MAX_TOKENS)
                    cslot = (token % fx.Uint32(MAX_TOKENS)) * fx.Uint32(topk) + (
                        route % fx.Uint32(topk)
                    )
                    dst = fx.Int32(ptr_buf_tensor(comb_row0)[src]) + fx.Int32(
                        cslot * ROW_UNITS
                    )
                    ptr_buf_tensor(row_map)[row * 2] = dst
                    ptr_buf_tensor(row_map, fx.Float32)[row * 2 + 1] = ptr_buf_tensor(
                        topk_weights, fx.Float32
                    )[route]

            # Payload: every lane moves 16 B per step, all loads before the stores.
            x_t = ptr_buf_tensor(x, fx.Int32, unit_elems=4)
            a_t = ptr_buf_tensor(a, fx.Int32, unit_elems=4)
            atom = buf_copy_atom(16, fx.Int32)
            src_u = token * fx.Uint32(x_row_units) + lane
            dst_u = row * PAY_UNITS + lane
            frags = []
            for i in range_constexpr(PAY_UNITS // WAVE):
                frags.append(fx.make_fragment_like(fx.slice(x_t, (0, None))))
                fx.copy(atom, fx.slice(x_t, (src_u + i * WAVE, None)), frags[i])
            for i in range_constexpr(PAY_UNITS // WAVE):
                fx.copy(atom, frags[i], fx.slice(a_t, (dst_u + i * WAVE, None)))

            # Scales: one dword per lane; dword d belongs to K tile d // CHUNK_DW.
            xs_t = ptr_buf_tensor(x_scale)
            as_t = ptr_buf_tensor(a_scale)
            src_d = token * fx.Uint32(x_scale_row_dwords)
            dst_d = (row // tile_m) * (K_TILES * BLOCK_DW) + (row % tile_m) * CHUNK_DW
            for i in range_constexpr(ceildiv(SC_DW, WAVE)):
                d = lane + i * WAVE
                if const_expr((i + 1) * WAVE <= SC_DW):
                    as_t[dst_d + d // CHUNK_DW * BLOCK_DW + d % CHUNK_DW] = xs_t[
                        src_d + d
                    ]
                else:
                    if d < SC_DW:
                        as_t[dst_d + d // CHUNK_DW * BLOCK_DW + d % CHUNK_DW] = xs_t[
                            src_d + d
                        ]

    @flyc.jit
    def launch(
        x: fx.Pointer,
        x_scale: fx.Pointer,
        topk_ids: fx.Pointer,
        starts: fx.Pointer,
        route_rows: fx.Pointer,
        a: fx.Pointer,
        a_scale: fx.Pointer,
        topk_weights: fx.Pointer,
        comb_row0: fx.Pointer,
        row_map: fx.Pointer,
        routes: fx.Int32,
        topk: fx.Int32,
        first_expert: fx.Int32,
        x_row_units: fx.Int32,
        x_scale_row_dwords: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(
            x, x_scale, topk_ids, starts, route_rows, a, a_scale, topk_weights,
            comb_row0, row_map, routes, topk, first_expert, x_row_units,
            x_scale_row_dwords,
        ).launch(
            grid=((routes + ROUTES - 1) // ROUTES, 1, 1), block=(BLOCK, 1, 1), stream=stream
        )  # fmt: skip

    return launch


_COUNTS = {}


def _counts(experts, device):
    """Per-expert slot counters: zeroed once here, then by every psum launch."""
    key = (experts, str(device))
    if key not in _COUNTS:
        _COUNTS[key] = torch.zeros(experts, dtype=torch.int32, device=device)
    return _COUNTS[key]


def naive_route_gather(
    x,
    x_scale,
    topk_ids,
    num_valid,
    *,
    first_expert,
    experts,
    align,
    m_rows,
    tile_m,
    tile_k,
    scatter=None,
):
    """Route map and GEMM1's A operand, from token-major recv rows.

    x          [R, hidden/2] fp4 payload, x_scale [R, >= hidden/32] e8m0 rows
               (row strides may be the wire's)
    topk_ids   [R, K] int32 global ids; experts [first_expert, first_expert + experts)
    num_valid  [1] int32, rows past it are dead
    align      expert starts are multiples of it; m_rows (a multiple of align)
               bounds the contiguous rows, tile_m / tile_k are GEMM1's tile
    Returns
      route_rows [R, K] int32 contiguous row of each route, DROPPED_ROUTE_ROW
                 for routes on other ranks and dead rows
      psum       [experts] int32, expert e owns rows [start[e], psum[e])
      a          [m_rows, hidden/2] uint8
      a_scale    [m_rows/tile_m, hidden/tile_k, tile_m, tile_k/32] uint8
      row_map    only with scatter: [m_rows, 2] int32, GEMM2's per-row (TDM row
                 of the route's comb slot, fp32 weight bits); padding rows unset

    scatter    None, or (topk_weights [R, K] fp32, comb_row0 [world] int32,
               max_tokens, row_units): fill row_map for GEMM2's scatter epilogue
               (naive_moe_p2p.CombScatter holds the last three)
    """
    x, x_scale = x.view(torch.uint8), x_scale.view(torch.uint8)
    R, K = topk_ids.shape
    hidden = 2 * x.shape[1]
    assert m_rows % align == 0 and align % tile_m == 0
    if x.stride(1) != 1 or x.stride(0) % 16 or x.data_ptr() % 16:
        x = x.contiguous()
    if x_scale.stride(1) != 1 or x_scale.stride(0) % 4 or x_scale.data_ptr() % 4:
        x_scale = x_scale[:, : hidden // 32].contiguous()
    topk_ids = topk_ids.to(torch.int32).contiguous()
    num_valid = num_valid.reshape(-1)[:1].to(torch.int32)
    dev = x.device

    counts = _counts(experts, dev)
    route_rows = torch.empty((R, K), dtype=torch.int32, device=dev)
    starts = torch.empty(experts, dtype=torch.int32, device=dev)
    psum = torch.empty(experts, dtype=torch.int32, device=dev)
    a = torch.empty((m_rows, hidden // 2), dtype=torch.uint8, device=dev)
    a_scale = torch.empty(
        (m_rows // tile_m, hidden // tile_k, tile_m, tile_k // 32),
        dtype=torch.uint8,
        device=dev,
    )
    if scatter is None:
        geom, weights, comb_row0, row_map = None, a, a, a  # unused pointers
    else:
        weights, comb_row0, max_tokens, row_units = scatter
        geom = (max_tokens, row_units)
        weights = weights.to(torch.float32).contiguous()
        assert weights.shape == topk_ids.shape and comb_row0.dtype == torch.int32
        row_map = torch.empty((m_rows, 2), dtype=torch.int32, device=dev)
    stream = current_stream_arg()
    _run_compiled(
        build_route(experts), ptr_arg(topk_ids), ptr_arg(num_valid), ptr_arg(counts),
        ptr_arg(route_rows), R * K, K, first_expert, stream,
    )  # fmt: skip
    _run_compiled(
        build_psum(experts, align),
        ptr_arg(counts),
        ptr_arg(starts),
        ptr_arg(psum),
        stream,
    )
    _run_compiled(
        build_gather(hidden, tile_m, tile_k, geom), ptr_arg(x), ptr_arg(x_scale),
        ptr_arg(topk_ids), ptr_arg(starts), ptr_arg(route_rows), ptr_arg(a), ptr_arg(a_scale),
        ptr_arg(weights), ptr_arg(comb_row0), ptr_arg(row_map),
        R * K, K, first_expert, x.stride(0) // 16, x_scale.stride(0) // 4, stream,
    )  # fmt: skip
    if scatter is None:
        return route_rows, psum, a, a_scale
    return route_rows, psum, a, a_scale, row_map
