# SPDX-License-Identifier: MIT
"""Build rail_soa send records directly from 1x32 MXFP4 quantization.

Each token has a contiguous REC-byte record in dispatch_staging's parity-0 plane:
    [q H/2 B | scale H/32 B | topk_ids TOPK*4 B | route_weights TOPK*4 B | pad]
k1 T0 partitions tokens by QP and sends one PUT per segment, avoiding separate
scale/ID/weight PUTs. Posting each WQE costs about 15 microseconds regardless
of payload size. Quantization matches the fp4 path in mega_moe/quant.py
instruction for instruction; q and scale are bitwise identical.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import ReductionOp, T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels.mega_moe.quant import (
    _FP4_INV_MAX_POS_BITS,
    _FP8_E4M3_INV_MAX_POS_BITS,
    BLOCK,
    GROUP,
)
from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_load, buf_copy_store, ptr_buf_tensor

from . import communication as comm


def rail_record_layout(hidden: int, topk: int, activation_dtype: str = "fp4"):
    """Return (REC_BYTES, off_q, off_scale, off_ids, off_weights), all 16B-aligned."""
    if activation_dtype not in ("fp4", "fp8"):
        raise ValueError("activation_dtype must be fp4 or fp8")
    off_q = 0
    off_s = off_q + hidden // (1 if activation_dtype == "fp8" else 2)
    off_i = off_s + hidden // 32
    # Pad IDs to 16B so weights stay aligned even when topk*4 is not a multiple of 16.
    # For example, topk=6 still gives an aligned weights offset.
    off_w = off_i + (topk * 4 + 15) // 16 * 16
    end = off_w + topk * 4
    rec = (end + 255) // 256 * 256
    for v in (off_s, off_i, off_w, rec):
        assert v % 16 == 0, (hidden, topk, v)
    return rec, off_q, off_s, off_i, off_w


def _prequant_group_loader(activation_dtype: str):
    """prequant records: group ``g``'s already-quantized payload (16 B fp4 /
    32 B fp8 at ``xq + g * that``) and its E8M0 byte (``xs[g]``, read as the
    byte of its aligned dword), returned as (e8m0 i32, q vector(s))."""

    @flyc.jit
    def load(xq, xs, group_id):
        xs_buf = ptr_buf_tensor(xs, fx.Int32)
        word = fx.Int32(xs_buf[group_id // fx.Int32(4)])
        e8m0 = (word >> ((group_id % fx.Int32(4)) * fx.Int32(8))) & fx.Int32(0xFF)
        xq_buf = ptr_buf_tensor(xq, fx.Int32, unit_elems=4)
        if const_expr(activation_dtype == "fp4"):
            return e8m0, fx.Vector(buf_copy_load(xq_buf, group_id, fx.Int32, unit_elems=4))
        base = group_id * fx.Int32(2)
        return (e8m0, fx.Vector(buf_copy_load(xq_buf, base, fx.Int32, unit_elems=4)),
                fx.Vector(buf_copy_load(xq_buf, base + fx.Int32(1), fx.Int32, unit_elems=4)))

    return load


def build_rail_record_quant(
    hidden: int, topk: int, activation_dtype: str = "fp4", pad_tokens: int = 0,
    replica: int = 0, epr: int = 0, prequant: bool = False,
):
    """``replica`` > 0 (fused shared experts, ATOM LOCAL_REPLICA input): the
    caller's ids / weights have ``topk + replica`` columns, routed ids numbered
    with ``epr + replica`` experts per rank. The record gets the first ``topk``
    columns with ids renumbered to ``epr`` per rank, and the last ``replica``
    weights go to ``shared_wts`` [m, replica] (an extra kernel argument).

    ``prequant``: the input is already quantized (``x`` = the payload
    [m, H or H/2], plus an ``xs`` E8M0 [m, H/32] argument after it); the
    records get those bytes instead of quantizing BF16 x."""
    if hidden % GROUP:
        raise ValueError(f"hidden must be a multiple of {GROUP}")
    if pad_tokens < 0:
        raise ValueError("pad_tokens must be nonnegative")
    replica, epr = int(replica), int(epr)
    if replica < 0 or (replica and epr <= 0):
        raise ValueError("replica needs a positive epr")
    scale_n = hidden // GROUP
    if scale_n < 2 * topk + replica:
        # The first 2*topk (+replica) group threads of each token also write its
        # ids and weights (and shared weights).
        raise ValueError(f"hidden / {GROUP} must be at least 2 * topk + replica")
    rec, off_q, off_s, off_i, off_w = rail_record_layout(hidden, topk, activation_dtype)
    in_k = topk + replica
    slots = epr + replica

    inv_max_bits = (
        _FP8_E4M3_INV_MAX_POS_BITS
        if activation_dtype == "fp8"
        else _FP4_INV_MAX_POS_BITS
    )

    load_prequant = _prequant_group_loader(activation_dtype)

    @flyc.jit
    def rec_quant_body(x, topk_ids, route_weights, out, m, shared_wts=None, xs=None):
        group_id = fx.Int32(fx.block_idx.x) * fx.Int32(BLOCK) + fx.Int32(
            fx.thread_idx.x
        )
        rows = fx.Int32(pad_tokens) if const_expr(pad_tokens > 0) else m
        if group_id < rows * fx.Int32(scale_n):
            token = group_id // fx.Int32(scale_n)
            gi = group_id % fx.Int32(scale_n)

            @flyc.jit
            def write_prequant_record():
                # The caller's quantized bytes, then the same ids / weights as
                # write_live_record.
                out_q = ptr_buf_tensor(out, fx.Int32, unit_elems=4)
                out_scale = ptr_buf_tensor(out, fx.Uint8)
                out_meta = ptr_buf_tensor(out, fx.Int32)
                rec_base = token * fx.Int32(rec)
                if const_expr(activation_dtype == "fp4"):
                    e8m0, q0 = load_prequant(x, xs, group_id)
                    out_scale[rec_base + fx.Int32(off_s) + gi] = e8m0.to(fx.Uint8)
                    buf_copy_store(out_q, (rec_base + fx.Int32(off_q)) // fx.Int32(16) + gi,
                                   q0, fx.Int32, unit_elems=4)
                else:
                    e8m0, q0, q1 = load_prequant(x, xs, group_id)
                    out_scale[rec_base + fx.Int32(off_s) + gi] = e8m0.to(fx.Uint8)
                    out_vec = (rec_base + fx.Int32(off_q)) // fx.Int32(16) + gi * fx.Int32(2)
                    buf_copy_store(out_q, out_vec, q0, fx.Int32, unit_elems=4)
                    buf_copy_store(out_q, out_vec + fx.Int32(1), q1, fx.Int32, unit_elems=4)
                if gi < fx.Int32(topk):
                    ids_buf = ptr_buf_tensor(topk_ids, fx.Int32)
                    eid = ids_buf[token * fx.Int32(in_k) + gi]
                    if const_expr(replica > 0):
                        eid = fx.Int32(eid)
                        q = eid // fx.Int32(slots)
                        eid = (eid < fx.Int32(0)).select(
                            eid, q * fx.Int32(epr) + (eid - q * fx.Int32(slots)))
                    out_meta[(rec_base + fx.Int32(off_i)) // fx.Int32(4) + gi] = eid
                if (gi >= fx.Int32(topk)) & (gi < fx.Int32(2 * topk)):
                    weights_buf = ptr_buf_tensor(route_weights, fx.Int32)
                    weight_slot = gi - fx.Int32(topk)
                    out_meta[
                        (rec_base + fx.Int32(off_w)) // fx.Int32(4) + weight_slot
                    ] = weights_buf[token * fx.Int32(in_k) + weight_slot]
                if const_expr(replica > 0):
                    if (gi >= fx.Int32(2 * topk)) & (gi < fx.Int32(2 * topk + replica)):
                        weights_buf = ptr_buf_tensor(route_weights, fx.Int32)
                        sh_buf = ptr_buf_tensor(shared_wts, fx.Int32)
                        sj = gi - fx.Int32(2 * topk)
                        sh_buf[token * fx.Int32(replica) + sj] = (
                            weights_buf[token * fx.Int32(in_k) + fx.Int32(topk) + sj])

            @flyc.jit
            def write_live_record():
                x_buf = ptr_buf_tensor(x, fx.Int32, unit_elems=4)
                out_q = ptr_buf_tensor(out, fx.Int32, unit_elems=4)
                out_scale = ptr_buf_tensor(out, fx.Uint8)
                out_meta = ptr_buf_tensor(out, fx.Int32)
                # Use the same arithmetic as quant.py's fp4 path.
                in_vec = group_id * fx.Int32(GROUP * 2 // 16)
                act = []
                local_max = fx.Float32(1e-10)
                for chunk in range_constexpr(GROUP // 8):
                    raw = buf_copy_load(
                        x_buf, in_vec + fx.Int32(chunk), fx.Int32, unit_elems=4
                    )
                    values = fx.Vector(raw).bitcast(fx.BFloat16).to(fx.Float32)
                    local_max = local_max.maximumf(
                        fmath.absf(values).reduce(ReductionOp.MAX)
                    )
                    for elem in range_constexpr(8):
                        act.append(values[elem])
                working = (
                    local_max * fx.Int32(inv_max_bits).bitcast(fx.Float32)
                ).bitcast(fx.Int32)
                mantissa = working & fx.Int32(0x7FFFFF)
                biased_exp = (working >> fx.Int32(23)) & fx.Int32(0xFF)
                e8m0 = (mantissa != fx.Int32(0)).select(
                    biased_exp + fx.Int32(1), biased_exp
                )
                e8m0 = (e8m0 > fx.Int32(255)).select(fx.Int32(255), e8m0)
                rec_base = token * fx.Int32(rec)
                out_scale[rec_base + fx.Int32(off_s) + gi] = e8m0.to(fx.Uint8)
                if const_expr(activation_dtype == "fp4"):
                    dequant_scale = (e8m0 << fx.Int32(23)).bitcast(fx.Float32)
                    words = []
                    for word in range_constexpr(GROUP // 8):
                        packed = fx.Int32(0)
                        for pair in range_constexpr(4):
                            idx = word * 8 + pair * 2
                            packed = rocdl.cvt_scalef32_pk_fp4_f32(
                                T.i32,
                                packed,
                                act[idx],
                                act[idx + 1],
                                dequant_scale,
                                pair,
                            )
                        words.append(packed)
                    buf_copy_store(
                        out_q,
                        (rec_base + fx.Int32(off_q)) // fx.Int32(16) + gi,
                        fx.Vector.from_elements(words, fx.Int32),
                        fx.Int32,
                        unit_elems=4,
                    )
                else:
                    # Match the shared BF16 -> MXFP8 converter, including reciprocal scale.
                    quant_scale = ((fx.Int32(254) - e8m0) << fx.Int32(23)).bitcast(
                        fx.Float32
                    )
                    scaled = [v * quant_scale for v in act]
                    out_vec = (rec_base + fx.Int32(off_q)) // fx.Int32(
                        16
                    ) + gi * fx.Int32(2)
                    for half in range_constexpr(2):
                        words = []
                        for word in range_constexpr(4):
                            idx = (half * 4 + word) * 4
                            packed = rocdl.cvt_pk_fp8_f32(
                                T.i32, scaled[idx], scaled[idx + 1], fx.Int32(0), 0
                            )
                            packed = rocdl.cvt_pk_fp8_f32(
                                T.i32, scaled[idx + 2], scaled[idx + 3], packed, 1
                            )
                            words.append(packed)
                        buf_copy_store(
                            out_q,
                            out_vec + fx.Int32(half),
                            fx.Vector.from_elements(words, fx.Int32),
                            fx.Int32,
                            unit_elems=4,
                        )
                # The first 2*topk group threads per token also write IDs and weights into the record.
                if gi < fx.Int32(topk):
                    ids_buf = ptr_buf_tensor(topk_ids, fx.Int32)
                    eid = ids_buf[token * fx.Int32(in_k) + gi]
                    if const_expr(replica > 0):
                        # LOCAL_REPLICA r*(epr+N)+x -> r*epr+x; -1 stays.
                        eid = fx.Int32(eid)
                        q = eid // fx.Int32(slots)
                        eid = (eid < fx.Int32(0)).select(
                            eid, q * fx.Int32(epr) + (eid - q * fx.Int32(slots)))
                    out_meta[(rec_base + fx.Int32(off_i)) // fx.Int32(4) + gi] = eid
                if (gi >= fx.Int32(topk)) & (gi < fx.Int32(2 * topk)):
                    weights_buf = ptr_buf_tensor(route_weights, fx.Int32)
                    weight_slot = gi - fx.Int32(topk)
                    out_meta[
                        (rec_base + fx.Int32(off_w)) // fx.Int32(4) + weight_slot
                    ] = weights_buf[token * fx.Int32(in_k) + weight_slot]
                if const_expr(replica > 0):
                    if (gi >= fx.Int32(2 * topk)) & (gi < fx.Int32(2 * topk + replica)):
                        weights_buf = ptr_buf_tensor(route_weights, fx.Int32)
                        sh_buf = ptr_buf_tensor(shared_wts, fx.Int32)
                        sj = gi - fx.Int32(2 * topk)
                        sh_buf[token * fx.Int32(replica) + sj] = (
                            weights_buf[token * fx.Int32(in_k) + fx.Int32(topk) + sj])

            live_record = write_prequant_record if prequant else write_live_record
            if const_expr(pad_tokens > 0):
                if token < m:
                    live_record()
                else:
                    # Empty routes keep the fixed-capacity rail protocol intact.
                    out_q = ptr_buf_tensor(out, fx.Int32, unit_elems=4)
                    out_scale = ptr_buf_tensor(out, fx.Uint8)
                    out_meta = ptr_buf_tensor(out, fx.Int32)
                    rec_base = token * fx.Int32(rec)
                    out_scale[rec_base + fx.Int32(off_s) + gi] = fx.Uint8(127)
                    qvecs = 2 if activation_dtype == "fp8" else 1
                    for half in range_constexpr(qvecs):
                        buf_copy_store(
                            out_q,
                            rec_base // fx.Int32(16)
                            + gi * fx.Int32(qvecs)
                            + fx.Int32(half),
                            fx.Vector.filled(4, 0, fx.Int32),
                            fx.Int32,
                            unit_elems=4,
                        )
                    if gi < fx.Int32(topk):
                        out_meta[
                            rec_base // fx.Int32(4) + fx.Int32(off_i // 4) + gi
                        ] = fx.Int32(-1)
                    if (gi >= fx.Int32(topk)) & (gi < fx.Int32(2 * topk)):
                        out_meta[
                            rec_base // fx.Int32(4)
                            + fx.Int32(off_w // 4)
                            + gi
                            - fx.Int32(topk)
                        ] = fx.Int32(0)
            else:
                live_record()

    name = (
        f"megamoe_internode_quant_{activation_dtype}_n{hidden}_k{topk}_r{rec}"
        + (f"_pad{pad_tokens}" if pad_tokens else "")
        + (f"_rep{replica}e{epr}" if replica else "")
        + ("_pq" if prequant else "")
    )

    @flyc.kernel(name=name)
    def rec_quant_kernel(
        x: fx.Int64,
        topk_ids: fx.Int64,
        route_weights: fx.Int64,
        out: fx.Int64,
        m: fx.Int32,
    ):
        rec_quant_body(x, topk_ids, route_weights, out, m)

    @flyc.kernel(name=name)
    def rec_quant_rep_kernel(
        x: fx.Int64,
        topk_ids: fx.Int64,
        route_weights: fx.Int64,
        out: fx.Int64,
        m: fx.Int32,
        shared_wts: fx.Int64,
    ):
        rec_quant_body(x, topk_ids, route_weights, out, m, shared_wts)

    @flyc.jit
    def launch(
        x: fx.Int64,
        topk_ids: fx.Int64,
        route_weights: fx.Int64,
        out: fx.Int64,
        m: fx.Int32,
        grid_blocks: fx.Int32,
        stream: fx.Stream,
    ):
        rec_quant_kernel(x, topk_ids, route_weights, out, m).launch(
            grid=(fx.Int64(grid_blocks), 1, 1), block=(BLOCK, 1, 1), stream=stream
        )

    @flyc.jit
    def launch_rep(
        x: fx.Int64,
        topk_ids: fx.Int64,
        route_weights: fx.Int64,
        out: fx.Int64,
        m: fx.Int32,
        grid_blocks: fx.Int32,
        shared_wts: fx.Int64,
        stream: fx.Stream,
    ):
        rec_quant_rep_kernel(x, topk_ids, route_weights, out, m, shared_wts).launch(
            grid=(fx.Int64(grid_blocks), 1, 1), block=(BLOCK, 1, 1), stream=stream
        )

    @flyc.kernel(name=name)
    def rec_pack_kernel(
        x: fx.Int64, xs: fx.Int64, topk_ids: fx.Int64, route_weights: fx.Int64,
        out: fx.Int64, m: fx.Int32,
    ):
        rec_quant_body(x, topk_ids, route_weights, out, m, None, xs)

    @flyc.kernel(name=name)
    def rec_pack_rep_kernel(
        x: fx.Int64, xs: fx.Int64, topk_ids: fx.Int64, route_weights: fx.Int64,
        out: fx.Int64, m: fx.Int32, shared_wts: fx.Int64,
    ):
        rec_quant_body(x, topk_ids, route_weights, out, m, shared_wts, xs)

    @flyc.jit
    def launch_pack(
        x: fx.Int64, xs: fx.Int64, topk_ids: fx.Int64, route_weights: fx.Int64,
        out: fx.Int64, m: fx.Int32, grid_blocks: fx.Int32, stream: fx.Stream,
    ):
        rec_pack_kernel(x, xs, topk_ids, route_weights, out, m).launch(
            grid=(fx.Int64(grid_blocks), 1, 1), block=(BLOCK, 1, 1), stream=stream
        )

    @flyc.jit
    def launch_pack_rep(
        x: fx.Int64, xs: fx.Int64, topk_ids: fx.Int64, route_weights: fx.Int64,
        out: fx.Int64, m: fx.Int32, grid_blocks: fx.Int32, shared_wts: fx.Int64,
        stream: fx.Stream,
    ):
        rec_pack_rep_kernel(x, xs, topk_ids, route_weights, out, m, shared_wts).launch(
            grid=(fx.Int64(grid_blocks), 1, 1), block=(BLOCK, 1, 1), stream=stream
        )

    if prequant:
        result = launch_pack_rep if replica else launch_pack
    else:
        result = launch_rep if replica else launch
    result.layout = (rec, off_q, off_s, off_i, off_w)
    return result


# internode_only: records of the tokens with a routed expert off this rank's node
# come first (rows [0, n_x)), the node-local ones follow ([n_x, m)), pad rows
# stay at their own index; see build_rail_record_quant_internode_only.
INTERNODE_ONLY_TOKENS_PER_CTA = 1  # one CTA per record row, one thread per 32-element group
INTERNODE_ONLY_TOKEN_SHIFT = 16  # ids word 0 = token << 16 | (expert id & 0xFFFF)


def build_rail_record_quant_internode_only(
    hidden: int, topk: int, activation_dtype: str, pad_tokens: int,
    replica: int, epr: int, experts: int, route_epr: int, gpus_per_node: int,
    prequant: bool = False,
):
    """``build_rail_record_quant`` with the records split by destination node
    (``prequant``: as there, an ``xs`` argument after ``x``).

    One CTA per row, one thread per 32-element group (all groups in flight, as
    the plain kernel; wave 0 classifies the row). Lanes < topk read its routed ids (renumbered as in
    the plain kernel; an id outside [0, experts) is stored as -1, which every
    reader already drops). A token with a valid id owned by another node
    (owner rank ``id // route_epr``, node ``rank // gpus_per_node``) is a
    cross-node token. Rows follow token order without atomics: wave 0 counts
    the cross-node tokens below its own (``below``, one ballot per 64-token
    chunk of the L2-resident ids); a cross-node token takes row ``below``, a
    node-local one row ``m - 1 - (token - below)``, so rows [0, n_x) are the
    tokens the rail sends (ascending), rows [n_x, m) the node-local ones, and
    pad rows t >= m stay at t. The CTA of token m - 1 stores n_x in ctr[0]
    (the main kernel's initializer reads it and rewinds the counters; the
    kernel boundary orders both). The token index rides in the high half of
    ids word 0 (``token << 16 | (id & 0xFFFF)``; ids and tokens are below
    2**15). Rows, records and outputs are deterministic.
    q / scale / weights are the plain kernel's bits, written at the row."""
    if hidden % GROUP:
        raise ValueError(f"hidden must be a multiple of {GROUP}")
    replica, epr = int(replica), int(epr)
    if replica < 0 or (replica and epr <= 0):
        raise ValueError("replica needs a positive epr")
    if not 0 < experts < 1 << 15 or route_epr <= 0 or gpus_per_node <= 0:
        raise ValueError("internode_only: experts must be in (0, 2**15)")
    scale_n = hidden // GROUP
    if scale_n < 2 * topk + replica:
        raise ValueError(f"hidden / {GROUP} must be at least 2 * topk + replica")
    if topk > 64:
        raise ValueError("internode_only: topk must be <= 64 (one lane per id)")
    rec, off_q, off_s, off_i, off_w = rail_record_layout(hidden, topk, activation_dtype)
    in_k = topk + replica
    slots = epr + replica
    rm_block = max((scale_n + 63) // 64 * 64, 256)
    nw = rm_block // 64
    tsh = INTERNODE_ONLY_TOKEN_SHIFT
    inv_max_bits = (
        _FP8_E4M3_INV_MAX_POS_BITS
        if activation_dtype == "fp8"
        else _FP4_INV_MAX_POS_BITS
    )

    @flyc.jit
    def _route_id(topk_ids, token, gi):
        ids_buf = ptr_buf_tensor(topk_ids, fx.Int32)
        eid = fx.Int32(ids_buf[token * fx.Int32(in_k) + gi])
        if const_expr(replica > 0):
            # LOCAL_REPLICA r*(epr+N)+x -> r*epr+x; -1 stays.
            q = eid // fx.Int32(slots)
            eid = (eid < fx.Int32(0)).select(
                eid, q * fx.Int32(epr) + (eid - q * fx.Int32(slots)))
        ok = (eid >= fx.Int32(0)) & (eid < fx.Int32(experts))
        return ok.select(eid, fx.Int32(-1))

    @flyc.jit
    def _off_node(topk_ids, token, gi, my_node):
        eid = _route_id(topk_ids, token, gi)
        return (eid >= fx.Int32(0)) & (
            ((eid // fx.Int32(route_epr)) // fx.Int32(gpus_per_node)) != my_node)

    @flyc.jit
    def _quant_group_compute(x, group_id):
        x_buf = ptr_buf_tensor(x, fx.Int32, unit_elems=4)
        # Same arithmetic as build_rail_record_quant (quant.py's fp4 / fp8 path).
        in_vec = group_id * fx.Int32(GROUP * 2 // 16)
        act = []
        local_max = fx.Float32(1e-10)
        for chunk in range_constexpr(GROUP // 8):
            raw = buf_copy_load(x_buf, in_vec + fx.Int32(chunk), fx.Int32, unit_elems=4)
            values = fx.Vector(raw).bitcast(fx.BFloat16).to(fx.Float32)
            local_max = local_max.maximumf(fmath.absf(values).reduce(ReductionOp.MAX))
            for elem in range_constexpr(8):
                act.append(values[elem])
        working = (local_max * fx.Int32(inv_max_bits).bitcast(fx.Float32)).bitcast(fx.Int32)
        mantissa = working & fx.Int32(0x7FFFFF)
        biased_exp = (working >> fx.Int32(23)) & fx.Int32(0xFF)
        e8m0 = (mantissa != fx.Int32(0)).select(biased_exp + fx.Int32(1), biased_exp)
        e8m0 = (e8m0 > fx.Int32(255)).select(fx.Int32(255), e8m0)
        if const_expr(activation_dtype == "fp4"):
            dequant_scale = (e8m0 << fx.Int32(23)).bitcast(fx.Float32)
            words = []
            for word in range_constexpr(GROUP // 8):
                packed = fx.Int32(0)
                for pair in range_constexpr(4):
                    idx = word * 8 + pair * 2
                    packed = rocdl.cvt_scalef32_pk_fp4_f32(
                        T.i32, packed, act[idx], act[idx + 1], dequant_scale, pair)
                words.append(packed)
            return e8m0, fx.Vector.from_elements(words, fx.Int32)
        else:
            quant_scale = ((fx.Int32(254) - e8m0) << fx.Int32(23)).bitcast(fx.Float32)
            scaled = [v * quant_scale for v in act]
            halves = []
            for half in range_constexpr(2):
                words = []
                for word in range_constexpr(4):
                    idx = (half * 4 + word) * 4
                    packed = rocdl.cvt_pk_fp8_f32(
                        T.i32, scaled[idx], scaled[idx + 1], fx.Int32(0), 0)
                    packed = rocdl.cvt_pk_fp8_f32(
                        T.i32, scaled[idx + 2], scaled[idx + 3], packed, 1)
                    words.append(packed)
                halves.append(fx.Vector.from_elements(words, fx.Int32))
            return e8m0, halves[0], halves[1]

    @flyc.jit
    def _pad_group(out, rec_base, gi):
        # Empty routes, as the plain kernel's pad rows (ids written by the caller).
        out_q = ptr_buf_tensor(out, fx.Int32, unit_elems=4)
        out_scale = ptr_buf_tensor(out, fx.Uint8)
        out_meta = ptr_buf_tensor(out, fx.Int32)
        out_scale[rec_base + fx.Int32(off_s) + gi] = fx.Uint8(127)
        qvecs = 2 if activation_dtype == "fp8" else 1
        for half in range_constexpr(qvecs):
            buf_copy_store(
                out_q, rec_base // fx.Int32(16) + gi * fx.Int32(qvecs) + fx.Int32(half),
                fx.Vector.filled(4, 0, fx.Int32), fx.Int32, unit_elems=4)
        if (gi >= fx.Int32(topk)) & (gi < fx.Int32(2 * topk)):
            out_meta[rec_base // fx.Int32(4) + fx.Int32(off_w // 4) + gi - fx.Int32(topk)] = (
                fx.Int32(0))

    _load_prequant = _prequant_group_loader(activation_dtype)
    lds_bytes = ((nw + 1) * 4 + 15) // 16 * 16

    @fx.struct
    class RmShared:
        raw: fx.Array[fx.Uint8, lds_bytes, 16]

    @flyc.jit
    def rec_quant_rm_body(x, topk_ids, route_weights, out, m, ctr, my_node, shared_wts=None,
                          xs=None):
        # One CTA per token row, one thread per 32-element group.
        # Overlap x load + quantization with a multi-wave parallel prefix scan
        # of [0, token) before the single barrier; then store to pos.
        tx = fx.Int32(fx.thread_idx.x)
        lane = tx & fx.Int32(63)
        wave = fx.Int32(rocdl.readfirstlane(T.i32, (tx // fx.Int32(64)).ir_value()))
        token = fx.Int32(fx.block_idx.x)
        rows = fx.Int32(pad_tokens) if const_expr(pad_tokens > 0) else m
        if token < rows:
            live = token < m
            if (m == fx.Int32(0)) & (token == fx.Int32(0)) & (tx == fx.Int32(0)):
                comm.store_i32_global_system_relaxed(ctr, fx.Int32(0))
            gi = tx
            out_meta = ptr_buf_tensor(out, fx.Int32)
            # Pad rows (token >= m) read nothing: with m == 0 the caller's
            # topk_ids may be an empty tensor at address 0.
            if live:
                lds_ptr = fx.recast_iter(
                    fx.Int32, fx.SharedAllocator().allocate(RmShared).peek().raw.ptr)
                # 1) Pre-load & quantize x[token, gi] and metadata into registers
                #    before waiting on the prefix scan.
                e8m0 = fx.Int32(0)
                q_vec0 = fx.Vector.filled(4, 0, fx.Int32)
                q_vec1 = fx.Vector.filled(4, 0, fx.Int32)
                meta_val = fx.Int32(0)
                if gi < fx.Int32(scale_n):
                    group = _load_prequant if prequant else _quant_group_compute
                    group_args = (x, xs) if prequant else (x,)
                    if const_expr(activation_dtype == "fp4"):
                        e8m0, q_vec0 = group(*group_args, token * fx.Int32(scale_n) + gi)
                    else:
                        e8m0, q_vec0, q_vec1 = group(
                            *group_args, token * fx.Int32(scale_n) + gi)
                    if gi < fx.Int32(topk):
                        eid = _route_id(topk_ids, token, gi)
                        meta_val = (eid & fx.Int32(0xFFFF)) | (token << fx.Int32(tsh))
                    if (gi >= fx.Int32(topk)) & (gi < fx.Int32(2 * topk)):
                        weights_buf = ptr_buf_tensor(route_weights, fx.Int32)
                        weight_slot = gi - fx.Int32(topk)
                        meta_val = fx.Int32(weights_buf[token * fx.Int32(in_k) + weight_slot])
                    if const_expr(replica > 0):
                        if (gi >= fx.Int32(2 * topk)) & (gi < fx.Int32(2 * topk + replica)):
                            weights_buf = ptr_buf_tensor(route_weights, fx.Int32)
                            sh_buf = ptr_buf_tensor(shared_wts, fx.Int32)
                            sj = gi - fx.Int32(2 * topk)
                            sh_buf[token * fx.Int32(replica) + sj] = (
                                weights_buf[token * fx.Int32(in_k) + fx.Int32(topk) + sj])

                # 2) Multi-wave parallel prefix scan of [0, token).
                w_below = fx.Int32(0)
                base = wave * fx.Int32(64)
                while base < token:
                    u = base + lane
                    in_u = u < token
                    uc = in_u.select(u, fx.Int32(0))
                    any_u = _off_node(topk_ids, uc, fx.Int32(0), my_node)
                    for s in range_constexpr(1, topk):
                        any_u = any_u | _off_node(topk_ids, uc, fx.Int32(s), my_node)
                    bal = fx.Int64(rocdl.ballot(T.i64, (in_u & any_u).ir_value()))
                    w_below = w_below + fx.Int32(fx.ctpop(bal))
                    base = base + fx.Int32(nw * 64)
                if lane == fx.Int32(0):
                    fx.ptr_store(Vec.from_elements([w_below], fx.Int32), lds_ptr + wave)

                # Wave 0 also classifies this token's destination class.
                if wave == fx.Int32(0):
                    slot_l = (lane < fx.Int32(topk)).select(lane, fx.Int32(0))
                    cross_l = (lane < fx.Int32(topk)) & _off_node(topk_ids, token, slot_l, my_node)
                    cross_i32 = (
                        fx.Int64(rocdl.ballot(T.i64, cross_l.ir_value())) != fx.Int64(0)
                    ).select(fx.Int32(1), fx.Int32(0))
                    if lane == fx.Int32(0):
                        fx.ptr_store(
                            Vec.from_elements([cross_i32], fx.Int32), lds_ptr + fx.Int32(nw))

                # 3) Single barrier: LDS stores complete before readers sum wave counts.
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                gpu.barrier()
                below = fx.Int32(0)
                for w in range_constexpr(nw):
                    below = below + fx.Int32(
                        Vec(fx.make_view(lds_ptr + fx.Int32(w), fx.make_layout(1, 1)).load())[0])
                cross_i32 = fx.Int32(
                    Vec(fx.make_view(lds_ptr + fx.Int32(nw), fx.make_layout(1, 1)).load())[0])
                pos_raw = (cross_i32 != fx.Int32(0)).select(
                    below, m - fx.Int32(1) - (token - below))
                pos = fx.Int32(rocdl.readfirstlane(T.i32, pos_raw.ir_value()))
                if tx == fx.Int32(0):
                    comm.store_i32_global_system_relaxed(
                        fx.Int64(ctr) + fx.Int64(16) + fx.Int64(token) * fx.Int64(4), below)
                    if token == m - fx.Int32(1):
                        # n_x for Stage1/Stage2 and sentinel rm_prefix[m] = n_x.
                        _nx = below + cross_i32
                        comm.store_i32_global_system_relaxed(fx.Int64(ctr), _nx)
                        comm.store_i32_global_system_relaxed(
                            fx.Int64(ctr) + fx.Int64(16) + fx.Int64(m) * fx.Int64(4), _nx)

                # 4) Store pre-computed quantized record to out[pos].
                rec_base = pos * fx.Int32(rec)
                if gi < fx.Int32(scale_n):
                    out_q = ptr_buf_tensor(out, fx.Int32, unit_elems=4)
                    out_scale = ptr_buf_tensor(out, fx.Uint8)
                    out_scale[rec_base + fx.Int32(off_s) + gi] = e8m0.to(fx.Uint8)
                    if const_expr(activation_dtype == "fp4"):
                        buf_copy_store(
                            out_q, (rec_base + fx.Int32(off_q)) // fx.Int32(16) + gi,
                            q_vec0, fx.Int32, unit_elems=4)
                    else:
                        out_vec = (rec_base + fx.Int32(off_q)) // fx.Int32(16) + gi * fx.Int32(2)
                        buf_copy_store(out_q, out_vec, q_vec0, fx.Int32, unit_elems=4)
                        buf_copy_store(
                            out_q, out_vec + fx.Int32(1), q_vec1, fx.Int32, unit_elems=4)
                    if gi < fx.Int32(topk):
                        out_meta[(rec_base + fx.Int32(off_i)) // fx.Int32(4) + gi] = meta_val
                    if (gi >= fx.Int32(topk)) & (gi < fx.Int32(2 * topk)):
                        weight_slot = gi - fx.Int32(topk)
                        out_meta[(rec_base + fx.Int32(off_w)) // fx.Int32(4) + weight_slot] = (
                            meta_val)
            else:
                if (m == fx.Int32(0)) & (token == fx.Int32(0)) & (tx == fx.Int32(0)):
                    comm.store_i32_global_system_relaxed(fx.Int64(ctr), fx.Int32(0))
                    comm.store_i32_global_system_relaxed(fx.Int64(ctr) + fx.Int64(16), fx.Int32(0))
                rec_base = token * fx.Int32(rec)
                if gi < fx.Int32(scale_n):
                    _pad_group(out, rec_base, gi)
                    if gi < fx.Int32(topk):
                        out_meta[(rec_base + fx.Int32(off_i)) // fx.Int32(4) + gi] = (
                            fx.Int32(0xFFFF) | (token << fx.Int32(tsh)))

    name = (
        f"megamoe_internode_quant_{activation_dtype}_n{hidden}_k{topk}_r{rec}_io"
        f"_e{experts}l{route_epr}g{gpus_per_node}"
        + (f"_pad{pad_tokens}" if pad_tokens else "")
        + (f"_rep{replica}e{epr}" if replica else "")
        + ("_pq" if prequant else "")
    )

    @flyc.kernel(name=name)
    def rec_quant_rm_kernel(
        x: fx.Int64, topk_ids: fx.Int64, route_weights: fx.Int64, out: fx.Int64,
        m: fx.Int32, ctr: fx.Int64, my_node: fx.Int32,
    ):
        rec_quant_rm_body(x, topk_ids, route_weights, out, m, ctr, my_node)

    @flyc.kernel(name=name)
    def rec_quant_rm_rep_kernel(
        x: fx.Int64, topk_ids: fx.Int64, route_weights: fx.Int64, out: fx.Int64,
        m: fx.Int32, ctr: fx.Int64, my_node: fx.Int32, shared_wts: fx.Int64,
    ):
        rec_quant_rm_body(x, topk_ids, route_weights, out, m, ctr, my_node, shared_wts)

    @flyc.jit
    def launch(
        x: fx.Int64, topk_ids: fx.Int64, route_weights: fx.Int64, out: fx.Int64,
        m: fx.Int32, grid_blocks: fx.Int32, ctr: fx.Int64, my_node: fx.Int32,
        stream: fx.Stream,
    ):
        rec_quant_rm_kernel(x, topk_ids, route_weights, out, m, ctr, my_node).launch(
            grid=(fx.Int64(grid_blocks), 1, 1), block=(rm_block, 1, 1), stream=stream)

    @flyc.jit
    def launch_rep(
        x: fx.Int64, topk_ids: fx.Int64, route_weights: fx.Int64, out: fx.Int64,
        m: fx.Int32, grid_blocks: fx.Int32, ctr: fx.Int64, my_node: fx.Int32,
        shared_wts: fx.Int64, stream: fx.Stream,
    ):
        rec_quant_rm_rep_kernel(
            x, topk_ids, route_weights, out, m, ctr, my_node, shared_wts).launch(
            grid=(fx.Int64(grid_blocks), 1, 1), block=(rm_block, 1, 1), stream=stream)

    @flyc.kernel(name=name)
    def rec_pack_rm_kernel(
        x: fx.Int64, xs: fx.Int64, topk_ids: fx.Int64, route_weights: fx.Int64,
        out: fx.Int64, m: fx.Int32, ctr: fx.Int64, my_node: fx.Int32,
    ):
        rec_quant_rm_body(x, topk_ids, route_weights, out, m, ctr, my_node, None, xs)

    @flyc.kernel(name=name)
    def rec_pack_rm_rep_kernel(
        x: fx.Int64, xs: fx.Int64, topk_ids: fx.Int64, route_weights: fx.Int64,
        out: fx.Int64, m: fx.Int32, ctr: fx.Int64, my_node: fx.Int32, shared_wts: fx.Int64,
    ):
        rec_quant_rm_body(x, topk_ids, route_weights, out, m, ctr, my_node, shared_wts, xs)

    @flyc.jit
    def launch_pack(
        x: fx.Int64, xs: fx.Int64, topk_ids: fx.Int64, route_weights: fx.Int64,
        out: fx.Int64, m: fx.Int32, grid_blocks: fx.Int32, ctr: fx.Int64,
        my_node: fx.Int32, stream: fx.Stream,
    ):
        rec_pack_rm_kernel(x, xs, topk_ids, route_weights, out, m, ctr, my_node).launch(
            grid=(fx.Int64(grid_blocks), 1, 1), block=(rm_block, 1, 1), stream=stream)

    @flyc.jit
    def launch_pack_rep(
        x: fx.Int64, xs: fx.Int64, topk_ids: fx.Int64, route_weights: fx.Int64,
        out: fx.Int64, m: fx.Int32, grid_blocks: fx.Int32, ctr: fx.Int64,
        my_node: fx.Int32, shared_wts: fx.Int64, stream: fx.Stream,
    ):
        rec_pack_rm_rep_kernel(
            x, xs, topk_ids, route_weights, out, m, ctr, my_node, shared_wts).launch(
            grid=(fx.Int64(grid_blocks), 1, 1), block=(rm_block, 1, 1), stream=stream)

    if prequant:
        result = launch_pack_rep if replica else launch_pack
    else:
        result = launch_rep if replica else launch
    result.layout = (rec, off_q, off_s, off_i, off_w)
    return result


_CACHE = {}


def get_rail_record_quant(
    hidden: int, topk: int, activation_dtype: str = "fp4", pad_tokens: int = 0,
    replica: int = 0, epr: int = 0, internode_only: tuple | None = None, prequant: bool = False,
):
    """``internode_only`` = (experts, route_epr, gpus_per_node): the node-split records
    (build_rail_record_quant_internode_only); None: the plain token-order records.
    ``prequant``: pack already-quantized input (forward_prequant) instead."""
    key = (int(hidden), int(topk), activation_dtype, int(pad_tokens), int(replica),
           int(epr) if replica else 0)
    if internode_only is not None:
        key = key + tuple(int(v) for v in internode_only)
    ckey = key + (bool(prequant),)
    if ckey not in _CACHE:
        _CACHE[ckey] = (build_rail_record_quant_internode_only(*key, prequant=bool(prequant))
                        if internode_only is not None
                        else build_rail_record_quant(*key, prequant=bool(prequant)))
    return _CACHE[ckey]
