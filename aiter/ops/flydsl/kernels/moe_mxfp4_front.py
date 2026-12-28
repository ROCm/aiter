# SPDX-License-Identifier: MIT
"""Quantize inputs and build compact expert blocks on the same grid."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr

from aiter.aot.flydsl.aot_launch import aot_factory

from .moe_mxfp4_qrow import _quant_row
from .moe_sorting_kernel import (
    _allwave_inclusive_prefix_sum,
    _lds_load_raw,
    _lds_store_raw,
)
from .tensor_shim import buf_copy_load, buf_copy_store, ptr_buf_tensor


@aot_factory("moe_mxfp4_front")
@cache
def build_front(masked, bm, parts, direct=False, hidden=5120, ne=384, topk=6):
    """One thread per expert in the sort block, one Q1/clear block per token."""
    threads = max(384, (ne + 63) // 64 * 64)
    waves = threads // 64
    # 9216 routes and 896 experts bound even a BM16 scan by
    # floor((9216 + 15 * 896) / 16) = 1416 blocks. Keep the
    # block count in the low 11 bits, and the route count above it.
    stride = 2048

    width = 8 if direct else 4
    active = next(n for n in range(384, 0, -64) if hidden % (width * n) == 0)
    vectors = hidden // 8

    @fx.struct
    class Shared:
        hist: fx.Array[fx.Int32, threads, 16]
        scratch: fx.Array[fx.Int32, waves, 16]

    @flyc.kernel(known_block_size=[threads, 1, 1])
    def front(
        x: fx.Int64,
        q: fx.Int64,
        scales: fx.Int64,
        ids: fx.Int64,
        w: fx.Int64,
        mask: fx.Int64,
        sids: fx.Int64,
        sw: fx.Int64,
        se: fx.Int64,
        nd: fx.Int64,
        y: fx.Int64,
        m: fx.Int32,
    ):
        block = fx.Int32(fx.block_idx.x)
        t = fx.Int32(fx.thread_idx.x)
        lane = t % 64
        wave = t // 64
        lds = fx.SharedAllocator().allocate(Shared).peek()
        if block == 0:
            # Each route owns a distinct output row, also for a hot expert.
            hist = lds.hist.ptr
            _lds_store_raw(hist, fx.Int32(0), t)
            gpu.barrier()
            routes = []
            for part in range_constexpr(parts):
                index = t + part * threads
                valid = index < m * topk
                safe = valid.select(index, fx.Int32(0))
                eid = fx.Int32(buf_copy_load(ptr_buf_tensor(ids), safe))
                weight = fx.Int32(buf_copy_load(ptr_buf_tensor(w), safe))
                rank = fx.Int32(-1)
                if valid & (eid >= 0) & (eid < ne):
                    rank = fx.atomic_add(
                        hist + fx.Int64(eid), fx.Int32(1), syncscope="workgroup"
                    )
                routes.append((eid, rank, weight))
            gpu.barrier()
            live = (t < ne).select(fx.Int32(1), fx.Int32(0))
            if const_expr(masked):
                mask_idx = (t < ne).select(t, fx.Int32(0))
                live = live * fx.Int32(buf_copy_load(ptr_buf_tensor(mask), mask_idx))
            count = fx.Int32(_lds_load_raw(hist, t))
            blocks = ((count + bm - 1) // bm) * live
            val = live * count * stride + blocks
            _, prefix = _allwave_inclusive_prefix_sum(
                val, lane, wave, lds.scratch.ptr, waves, 64
            )
            nblocks = prefix % stride
            through = prefix // stride
            if const_expr(masked):
                # Finish the block scan before reusing the LDS partial sums.
                gpu.barrier()
                _, ordinal = _allwave_inclusive_prefix_sum(
                    live, lane, wave, lds.scratch.ptr, waves, 64
                )
                expert = ordinal - 1
            else:
                expert = t
            if t == threads - 1:
                counts = ptr_buf_tensor(nd)
                buf_copy_store(counts, fx.Int32(0), nblocks * bm)
                buf_copy_store(counts, fx.Int32(1), m)
                buf_copy_store(counts, fx.Int32(2), through)
            base = (nblocks - blocks) * bm
            _lds_store_raw(hist, (live > 0).select(base, fx.Int32(-1)), t)
            dst_t, dst_w = ptr_buf_tensor(sids), ptr_buf_tensor(sw)
            if blocks > 0:
                for k in range(nblocks - blocks, nblocks, fx.Int32(1)):
                    # W13 and W2 use the same dense row range. Only the
                    # route IDs and weights retain padding between experts.
                    first_row = through - count + (k + blocks - nblocks) * bm
                    # 10-bit expert, 14-bit row, 6-bit live count minus one.
                    code = expert + first_row * 1024
                    rows = fx.min(through - first_row, fx.Int32(bm))
                    code = code + (rows - 1) * 16777216
                    buf_copy_store(ptr_buf_tensor(se), k, code)
                # Keep the first partial vector disjoint from the live slots.
                first = base + count
                aligned = (first + 3) // 4
                sentinel = m + topk * (1 << 24)
                for row in range(first, aligned * 4, fx.Int32(1)):
                    buf_copy_store(dst_t, row, sentinel)
                    buf_copy_store(dst_w, row, fx.Int32(0))
                fill_t = fx.Vector.from_elements([sentinel.ir_value()] * 4, fx.Int32)
                fill_w = fx.Vector.from_elements([fx.Int32(0).ir_value()] * 4, fx.Int32)
                for idx in range(aligned, nblocks * (bm // 4), fx.Int32(1)):
                    buf_copy_store(
                        ptr_buf_tensor(sids, unit_elems=4), idx, fill_t, unit_elems=4
                    )
                    buf_copy_store(
                        ptr_buf_tensor(sw, unit_elems=4), idx, fill_w, unit_elems=4
                    )
            gpu.barrier()
            for part in range_constexpr(parts):
                e, rank, weight = routes[part]
                if rank >= 0:
                    offset = fx.Int32(_lds_load_raw(hist, e))
                    if offset >= 0:
                        index = t + part * threads
                        code = index // topk + (index % topk) * fx.Int32(1 << 24)
                        buf_copy_store(dst_t, offset + rank, code)
                        buf_copy_store(dst_w, offset + rank, weight)
        else:
            row = block - 1
            buf = ptr_buf_tensor(y, unit_elems=4)
            zeros = fx.Vector.from_elements([fx.Int32(0).ir_value()] * 4, fx.Int32)
            for step in range_constexpr(vectors // threads):
                buf_copy_store(
                    buf, row * vectors + t + step * threads, zeros, unit_elems=4
                )
            if t < vectors % threads:
                buf_copy_store(
                    buf,
                    row * vectors + t + (vectors // threads) * threads,
                    zeros,
                    unit_elems=4,
                )
            # For short BM16 grids spread each Q1 row across the block.
            if const_expr(bm == 16):
                block_scale = _quant_row(
                    x,
                    q,
                    row,
                    t,
                    hidden,
                    scratch=lds.scratch.ptr,
                    direct=direct,
                    active=active,
                )
                if t == 0:
                    buf_copy_store(
                        ptr_buf_tensor(scales, fx.Float32),
                        row,
                        block_scale,
                        elem=fx.Float32,
                    )
            elif wave == 0:
                scale = _quant_row(x, q, row, lane, hidden)
                if lane == 0:
                    buf_copy_store(
                        ptr_buf_tensor(scales, fx.Float32), row, scale, elem=fx.Float32
                    )

    @flyc.jit
    def launch(
        x: fx.Int64,
        q: fx.Int64,
        scales: fx.Int64,
        ids: fx.Int64,
        w: fx.Int64,
        mask: fx.Int64,
        sids: fx.Int64,
        sw: fx.Int64,
        se: fx.Int64,
        nd: fx.Int64,
        y: fx.Int64,
        m: fx.Int32,
        stream: fx.Stream,
    ):
        front(x, q, scales, ids, w, mask, sids, sw, se, nd, y, m).launch(
            grid=(fx.Int64(m + 1), 1, 1), block=(threads, 1, 1), stream=stream
        )

    return launch
