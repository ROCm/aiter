# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2025-2026 FlyDSL Project Contributors

"""Partitioned-softmax reduction kernel for FlyDSL paged attention."""

from functools import cache, lru_cache

import flydsl.compiler as flyc
import flydsl.expr as fx

from aiter.aot.flydsl.aot_launch import aot_factory
from aiter.jit.utils.chip_info import get_gfx_runtime

from .dpp_utils import dpp_xor_f32
from .pa_decode.op_mxfp8 import GROUP, MxFp8Groups, lane_masks
from .tensor_shim import (
    _FX_ELEM,
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
    buf_base_i64,
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
)
from .utils import rcp_f32, udiv_const, urem_const

WAVE = 64
# Above this partition bound the CTA reduces in LDS; at most DUAL_REGISTER
# live partitions still take its register branch.
REGISTER_PARTITIONS = 64
DUAL_REGISTER_PARTITIONS = 32
MAX_CTA_WAVES = 16
# gfx1250 rungs of more than SPLIT_PARTITIONS partitions spread their loads
# over up to SPLIT_GROUPS groups: a wave issuing 32 partial loads took 0.6 us
# longer than one issuing 16, more than the split's barrier costs.
SPLIT_PARTITIONS = 16
SPLIT_GROUPS = 4


def _shuffle_offsets(parts):
    width = 1 if parts == 1 else 1 << (parts - 1).bit_length()
    return tuple(o for o in (32, 16, 8, 4, 2, 1) if o < width)


def _fast_div(value, magic):
    """floor(value / d) for magic = ceil(2**30 / d), exact while value * d <= 2**30."""
    return fx.Int32((fx.Int64(value) * fx.Int64(magic)) >> 30)


@lru_cache(maxsize=256)
def compile_pa_decode_ps_reduce(
    *,
    architecture: str | None = None,
    max_context_partition_num: int,
    head_size: int,
    output_dtype_str: str,
    logits_dtype_str: str,
    sink_dtype_str: str,
    use_sinks: bool,
    query_group_size: int,
    pairs: bool = False,
    parallel_groups: int = 1,
    num_xcds: int = 0,
    query_map: bool = False,
    quant_dtype: str | None = None,
    store_output: bool = True,
    query_offsets: bool = False,
):
    """Build PA decode's partitioned-softmax reducer.

    One CTA reduces one (sequence, KV head, query row). Logits are packed
    [KV heads, capacity, rows, D] rows whose span of NP partitions per sequence
    is at most INT32_MAX bytes: a per-sequence buffer bound zero-fills
    inactive partitions without reading adjacent sequences or NaN padding.

    NP up to the wave size builds a register-only CTA: lane p owns partition
    p's statistics and a CTA-uniform count branch selects one unrolled rung.
    Larger bounds build a dual-mode CTA of ``parallel_groups`` partition groups.
    Up to 32 live partitions, group 0 runs the register ladder; above, wave 0
    publishes the softmax weights to LDS, each group sums a contiguous chunk
    and group 0 adds the partials.

    gfx950 replaces the ladder with one 32-partition rung whose loads issue
    together, and above 32 live partitions issues each group's loads before
    the weight barrier, as gfx1250 does.

    On gfx1250, rungs of more than 16 partitions split their loads across up
    to four groups: ``parallel_groups`` of them for register-only CTAs. Group 0
    still adds every weighted partial in partition order, so the result
    matches the single-group ladder bit for bit.

    ``pairs`` gives each lane two adjacent bf16/f16 elements (D % 128 == 0, a
    four-byte aligned base and even strides); output stores stay scalar.
    ``num_xcds`` > 0 launches a 1-D grid that gives each XCD a contiguous run
    of CTAs; the launch then needs ``rows_magic`` and ``seq_magic`` =
    ceil(2**30 / d) for d = rows and rows * KV heads, valid while
    batch * (rows * KV heads)**2 <= 2**30.
    Sinks are per-head zero-value logits: include them in the shared maximum
    and add their denominator mass once.

    ``query_map`` builds ``launch_varlen``, which takes an int32 [batch, 4] map
    of (first output row, table row, valid queries, unused) per sequence:
    query q of a sequence is output row first + q, and rows q >= valid are not
    stored. ``stride_output_bs`` is then unused. With ``query_offsets`` the
    map is instead int32 [batch + 1] query offsets (``cu_seqlens_q``):
    sequence b's valid queries are output rows [map[b], map[b + 1]).

    ``quant_dtype="mxfp8"`` (gfx1250) also writes the MXFP8 output
    (``pa_decode.op_mxfp8``) of the rows it reduces, from the values it stores,
    to the launch's ``quantized`` and ``scales`` (output, FP8 output and scales
    contiguous); ``store_output=False`` then skips the BF16/FP16 store.
    """
    architecture = (architecture or get_gfx_runtime()).split(":", 1)[0]
    if architecture not in ("gfx942", "gfx950", "gfx1250", "gfx1250-strict"):
        raise NotImplementedError(f"PA decode reducer does not support {architecture}")
    wave = 32 if architecture in ("gfx1250", "gfx1250-strict") else WAVE
    register_partitions = min(REGISTER_PARTITIONS, wave)
    max_cta_waves = MAX_CTA_WAVES * WAVE // wave
    partitions = max_context_partition_num
    if partitions < 1:
        raise ValueError(
            f"max_context_partition_num must be positive, got {partitions}"
        )
    if head_size <= 0 or head_size > 1024 or head_size % 64:
        raise ValueError(
            f"head_size must be a multiple of 64 in [64, 1024], got {head_size}"
        )
    for dtype_str in (output_dtype_str, logits_dtype_str, sink_dtype_str):
        if dtype_str not in ("f32", "f16", "bf16"):
            raise ValueError(f"Unsupported FlyDSL dtype: {dtype_str!r}")
    if query_group_size <= 0:
        raise ValueError(f"query_group_size must be positive, got {query_group_size}")
    if pairs and (head_size % 128 or logits_dtype_str not in ("bf16", "f16")):
        raise ValueError("pairs requires D % 128 == 0 and bf16/f16 logits")
    elems = 2 if pairs else 1
    group_waves = head_size // elems // wave
    dual = partitions > register_partitions
    groups = parallel_groups
    if groups < 1 or groups & (groups - 1):
        raise ValueError(f"parallel_groups must be a power of two, got {groups}")
    if groups > 1 and not dual and architecture not in ("gfx1250", "gfx1250-strict"):
        raise ValueError(f"parallel_groups > 1 requires NP > {register_partitions}")
    if groups * group_waves > max_cta_waves:
        raise ValueError(f"{groups} groups of {group_waves} waves exceed the CTA")
    if num_xcds < 0:
        raise ValueError(f"num_xcds must be nonnegative, got {num_xcds}")
    quant_mx = quant_dtype == "mxfp8"
    if quant_dtype is not None and not (
        quant_mx and architecture in ("gfx1250", "gfx1250-strict")
    ):
        raise NotImplementedError(
            "The reducer's only quantized output is mxfp8, on gfx1250: got "
            f"{quant_dtype!r} on {architecture}"
        )
    if not (store_output or quant_mx):
        raise ValueError("store_output=False requires quant_dtype")
    if query_map and quant_mx:
        raise NotImplementedError("query_map does not take the MXFP8 output")
    if query_offsets and not query_map:
        raise ValueError("query_offsets requires query_map")

    output_dtype = _FX_ELEM[output_dtype_str]
    logits_dtype = _FX_ELEM[logits_dtype_str]
    sink_dtype = _FX_ELEM[sink_dtype_str]
    log2e = 1.4426950408889634

    low_rungs = high_rungs = dual_rungs = lds_rungs = ()
    if not dual:
        block = (
            [wave, group_waves * groups, 1]
            if groups > 1
            else [head_size // elems, 1, 1]
        )
        # NP <= 8 is one rung; above, test c > 8 first, then the largest rung
        # in each half.
        low_rungs = (1, 2, 4, 8)
        high_rungs = tuple(r for r in (16, 32) if r < partitions) + (partitions,)
    else:
        block = [wave, group_waves * groups, 1]
        dual_rungs = (1, 2, 4, 8, 16, DUAL_REGISTER_PARTITIONS)
        if architecture == "gfx950":
            # LLVM hoists a ladder's shared leading loads above the rung
            # branch and waits on them there, then trickles the rest in small
            # batches: 32 live partitions took several serial L2 round trips.
            # One rung issues every load at once; partitions past the count
            # read zeros from the per-sequence buffer bound.
            dual_rungs = (DUAL_REGISTER_PARTITIONS,)
        # Group g owns partitions [g * R, (g + 1) * R) for the selected rung R.
        # Above 32 live partitions the first rung covers up to 64.
        per_group = -(-partitions // groups)
        rung = max(1, 2 * DUAL_REGISTER_PARTITIONS // groups)
        while rung < per_group:
            lds_rungs += (rung,)
            rung *= 2
        lds_rungs += (per_group,)
    # Bounds above 32 leave 1-2 live partitions in rungs whose first load LLVM
    # would otherwise hoist above the count branch; issuing rung 2's loads in
    # reverse keeps them inside it.
    reverse_pair = not dual and partitions > 32
    # Groups tile whole wave-sized weight chunks, so their slots stay in range.
    weight_chunks = -(-partitions // wave)
    split = (
        min(groups, SPLIT_GROUPS)
        if architecture in ("gfx1250", "gfx1250-strict")
        else 1
    )
    split_rows = 1
    for rung in high_rungs + dual_rungs:
        per = -(-rung // split)
        if split > 1 and rung > SPLIT_PARTITIONS:
            split_rows = max(split_rows, (-(-rung // per) - 1) * per)

    @fx.struct
    class SharedStorage:
        weights: fx.Array[fx.Float32, weight_chunks * wave, 16]
        partials: fx.Array[fx.Float32, max(1, (groups - 1) * head_size), 16]
        if split > 1:
            products: fx.Array[fx.Float32, split_rows * head_size, 16]

    kernel_name = (
        f"pa_decode_reduce_kernel_o{output_dtype_str}_d{head_size}"
        f"_np{partitions}_gqa{query_group_size}"
    )
    if use_sinks:
        kernel_name += "_sinks"
    if pairs:
        kernel_name += "_pairs"
    if groups > 1:
        kernel_name += f"_g{groups}"
    if num_xcds:
        kernel_name += f"_xcd{num_xcds}"
    if query_map:
        kernel_name += "_qcu" if query_offsets else "_qmap"
    if quant_mx:
        kernel_name += "_mxfp8" if store_output else "_mxfp8only"
    out_bytes = output_dtype.width // 8

    @flyc.jit
    def _pa_decode_reduce_body(
        output_ptr: fx.Pointer,
        exp_sums_ptr: fx.Pointer,
        max_logits_ptr: fx.Pointer,
        logits_ptr: fx.Pointer,
        # With quant_mx the FP8 output and its scales: see the launch.
        sink_token_ptr,
        stride_output_bs: fx.Int32,
        stride_output_len: fx.Int32,
        stride_output_kv_head: fx.Int32,
        stride_output_group_size: fx.Int32,
        stride_exp_sums_head: fx.Int32,
        stride_exp_sums_part: fx.Int32,
        stride_logits_head: fx.Int32,
        stride_logits_part: fx.Int32,
        stride_logits_group: fx.Int32,
        reduce_info_ptr: fx.Pointer,
        query_rows: fx.Int32,
        num_kv_heads: fx.Int32,
        num_ctas: fx.Int32,
        rows_magic: fx.Int32,
        seq_magic: fx.Int32,
        query_map_ptr: fx.Pointer,
        # The sink pointer of a quant_mx kernel.
        mx_sink_ptr=(),
    ):
        if fx.const_expr(quant_mx):
            mxfp8_ptrs, sink_token_ptr = sink_token_ptr, mx_sink_ptr
        if fx.const_expr(num_xcds > 0):
            # Hardware deals linear workgroup ids round-robin over XCDs. Give
            # each XCD a contiguous run of (sequence, KV head, row) so rows
            # whose statistics share cache lines share an L2.
            linear = fx.block_idx.x
            xcd = urem_const(linear, num_xcds)
            per_xcd = udiv_const(num_ctas, num_xcds)
            extra = urem_const(num_ctas, num_xcds)
            logical = (
                xcd * per_xcd
                + (xcd < extra).select(xcd, extra)
                + udiv_const(linear, num_xcds)
            )
            batch_idx = _fast_div(logical, seq_magic)
            inner = logical - batch_idx * (query_rows * num_kv_heads)
            kv_head_idx = _fast_div(inner, rows_magic)
            row_idx = inner - kv_head_idx * query_rows
        else:
            batch_idx = fx.block_idx.x
            kv_head_idx = fx.block_idx.y
            row_idx = fx.block_idx.z

        output = fx.recast_iter(output_dtype, output_ptr)
        exp_sums = fx.recast_iter(fx.Float32, exp_sums_ptr)
        max_logits = fx.recast_iter(fx.Float32, max_logits_ptr)
        reduce_info = fx.recast_iter(fx.Int32, reduce_info_ptr)

        zero_f = fx.Float32(0.0)
        one_f = fx.Float32(1.0)
        neg_inf = fx.Float32(float("-inf"))
        c_log2e = fx.Float32(log2e)
        zero_i = fx.Int32(0)
        c_wave = fx.Int32(wave)
        lane = fx.thread_idx.x & fx.Int32(wave - 1)
        group_idx = urem_const(row_idx, query_group_size)
        query_idx = udiv_const(row_idx, query_group_size)
        if fx.const_expr(query_map):
            qmap = fx.recast_iter(fx.Int32, query_map_ptr)
            if fx.const_expr(query_offsets):
                first_row = fx.Int32(qmap[batch_idx])
                valid_rows = fx.Int32(qmap[batch_idx + 1]) - first_row
            else:
                first_row = fx.Int32(qmap[batch_idx * 4])
                valid_rows = fx.Int32(qmap[batch_idx * 4 + 2])
            row_elem = (
                (first_row + query_idx) * stride_output_len
                + kv_head_idx * stride_output_kv_head
                + group_idx * stride_output_group_size
            )
            # Padded query rows get an empty resource: their stores are dropped.
            output_rows = ptr_buf_tensor(
                buf_base_i64(output_ptr) + fx.Int64(row_elem) * out_bytes,
                output_dtype,
                unit_elems=elems,
                num_records_bytes=fx.Int64(
                    (query_idx < valid_rows).select(
                        fx.Int32(head_size * out_bytes), zero_i
                    )
                ),
            )
            output_base = zero_i
        else:
            output_base = (
                batch_idx * stride_output_bs
                + query_idx * stride_output_len
                + kv_head_idx * stride_output_kv_head
                + group_idx * stride_output_group_size
            )
        if fx.const_expr(use_sinks):
            sink_token = fx.recast_iter(sink_dtype, sink_token_ptr)
            sink_value = fx.Float32(
                sink_token[kv_head_idx * fx.Int32(query_group_size) + group_idx]
            )

        first_part = fx.Int32(reduce_info[batch_idx * 2])
        part_count = fx.Int32(reduce_info[batch_idx * 2 + 1])
        if fx.const_expr(query_map):
            # Padded query rows store nothing, so reduce no partitions for them.
            part_count = (query_idx < valid_rows).select(part_count, zero_i)
        # Empty sequences may point past packed storage; clamped loads need
        # slot 0. Every inactive value is masked before arithmetic.
        first_part = (part_count > zero_i).select(first_part, zero_i)
        stats_seq_offset = first_part * stride_exp_sums_part
        # Rebase in i64 before narrowing: packed storage can exceed 2 GiB. A
        # count of 0 gives a zero-sized descriptor that returns zeros.
        logits_item_bytes = logits_dtype.width // 8
        logits_buffer = ptr_buf_tensor(
            buf_base_i64(logits_ptr)
            + (
                fx.Int64(first_part) * fx.Int64(stride_logits_part)
                + fx.Int64(kv_head_idx) * fx.Int64(stride_logits_head)
            )
            * logits_item_bytes,
            logits_dtype,
            unit_elems=elems,
            unit_stride=1,
            num_records_bytes=fx.Int64(part_count)
            * fx.Int64(stride_logits_part)
            * logits_item_bytes,
        )

        if fx.const_expr(dual or groups > 1):
            worker = fx.thread_idx.y
            partition_group = udiv_const(worker, group_waves)
            unit = urem_const(worker, group_waves) * c_wave + lane
        else:
            unit = fx.thread_idx.x
        if fx.const_expr(
            architecture in ("gfx1250", "gfx1250-strict", "gfx950")
            and (dual or groups > 1)
        ):
            storage = fx.SharedAllocator().allocate(SharedStorage).peek()

        def _zero():
            if fx.const_expr(pairs):
                return fx.full(2, 0.0, fx.Float32)
            return zero_f

        def _load_logits(part, unit):
            return buf_copy_load(
                logits_buffer,
                part * stride_logits_part
                + row_idx * stride_logits_group
                + unit * fx.Int32(elems),
                logits_dtype,
                unit_elems=elems,
            )

        def _to_f32(value):
            if fx.const_expr(pairs):
                return value.to(fx.Float32)
            return fx.Float32(value)

        def _store(acc, unit):
            if fx.const_expr(query_map):
                buf_copy_store(
                    output_rows,
                    unit,
                    acc.to(output_dtype),
                    output_dtype,
                    unit_elems=elems,
                )
                return
            # Output rows need only element alignment, so pairs store scalars.
            offset = output_base + unit * fx.Int32(elems)
            if fx.const_expr(store_output):
                if fx.const_expr(pairs):
                    output[offset] = acc[0].to(output_dtype)
                    output[offset + fx.Int32(1)] = acc[1].to(output_dtype)
                else:
                    output[offset] = acc.to(output_dtype)
            if fx.const_expr(quant_mx):
                # A group is GROUP / elems adjacent lanes of one wave; callers
                # store whole waves.
                MxFp8Groups(*mxfp8_ptrs).store(
                    [acc.to(output_dtype)], [offset], lane_masks(GROUP // elems), wave
                )

        def _lane_stats(chunk):
            # Lane l owns partition l + wave * chunk; part_count <= NP.
            part = lane + fx.Int32(chunk * wave)
            live = part < part_count
            offset = (
                stats_seq_offset
                + kv_head_idx * stride_exp_sums_head
                + live.select(part, zero_i) * stride_exp_sums_part
                + row_idx
            )
            part_sum = live.select(fx.Float32(exp_sums[offset]), zero_f)
            part_max = live.select(fx.Float32(max_logits[offset]), neg_inf)
            return part_sum, part_max

        def _xor_lane(value, offset):
            # gfx950: DPP reaches lanes within 16 without the LDS crossbar
            # round trip of ds_swizzle; wider offsets keep the shuffle.
            if fx.const_expr(architecture == "gfx950" and offset <= 8):
                return fx.Float32(dpp_xor_f32(value, offset))
            return value.shuffle_xor(fx.Int32(offset), c_wave)

        def _softmax_weights(sums, maxes, offsets):
            lane_max = maxes[0]
            for part_max in maxes[1:]:
                lane_max = lane_max.maximumf(part_max)
            for offset in offsets:
                lane_max = lane_max.maximumf(_xor_lane(lane_max, offset))
            if fx.const_expr(use_sinks):
                lane_max = lane_max.maximumf(sink_value)
            safe_max = (lane_max > neg_inf).select(lane_max, zero_f)
            scaled = []
            for part_sum, part_max in zip(sums, maxes):
                scale = (part_max > neg_inf).select(
                    fx.exp2((part_max - safe_max) * c_log2e, fastmath="fast"), zero_f
                )
                scaled.append(part_sum * scale)
            exp_sum = scaled[0]
            for value in scaled[1:]:
                exp_sum = exp_sum + value
            for offset in offsets:
                exp_sum = fx.Float32(
                    exp_sum.addf(_xor_lane(exp_sum, offset), fastmath="fast")
                )
            if fx.const_expr(use_sinks):
                # +inf sinks have unit mass at the shared max and suppress KV;
                # -inf contributes zero, including for an empty request.
                shift = (sink_value == safe_max).select(zero_f, sink_value - safe_max)
                exp_sum = exp_sum + fx.exp2(shift * c_log2e, fastmath="fast")
            inv_exp_sum = fx.Float32(rcp_f32((exp_sum > zero_f).select(exp_sum, one_f)))
            return [value * inv_exp_sum for value in scaled]

        def _reduce_register(rung, unit):
            part_sum, part_max = _lane_stats(0)
            order = range(rung)
            if fx.const_expr(reverse_pair and rung == 2):
                order = (1, 0)
            # Loads stay in the logits dtype until accumulation, so a rung
            # holds half the registers of its FP32 values.
            logits = [None] * rung
            for part in order:
                logits[part] = _load_logits(fx.Int32(part), unit)
            if fx.const_expr(architecture == "gfx950" and dual):
                # Keep every statistics and partial load ahead of the waits.
                fx.rocdl.sched_barrier(0)
            # Wave32 reductions broadcast statistics to every output lane,
            # including lanes without a live partition.
            offsets = _shuffle_offsets(
                wave if architecture in ("gfx1250", "gfx1250-strict") else rung
            )
            (weight,) = _softmax_weights([part_sum], [part_max], offsets)
            acc = _zero()
            for part in fx.range_constexpr(rung):
                part_weight = fx.gpu.shuffle_idx(weight, part, wave)
                # Preserve increasing-part order and separate multiply/add rounding.
                acc = acc + _to_f32(logits[part]) * part_weight
            return acc

        def _reduce_split(rung, unit):
            # Group g loads and weights partitions [g * per, (g + 1) * per);
            # group 0 then adds every product in partition order.
            per = -(-rung // split)
            products = storage.products.view(
                fx.make_layout((split_rows, head_size), (head_size, 1))
            )
            part_sum, part_max = _lane_stats(0)
            begin = partition_group * fx.Int32(per)
            logits = [
                _load_logits(begin + fx.Int32(j), unit) for j in fx.range_constexpr(per)
            ]
            (weight,) = _softmax_weights([part_sum], [part_max], _shuffle_offsets(wave))
            weighted = [
                _to_f32(logits[j])
                * fx.gpu.shuffle_idx(weight, begin + fx.Int32(j), wave)
                for j in fx.range_constexpr(per)
            ]
            if (partition_group > zero_i) & (
                partition_group < fx.Int32(-(-rung // per))
            ):
                for j in fx.range_constexpr(per):
                    row = begin - fx.Int32(per - j)
                    if fx.const_expr(pairs):
                        products[row, unit * 2] = weighted[j][0]
                        products[row, unit * 2 + 1] = weighted[j][1]
                    else:
                        products[row, unit] = weighted[j]
            fx.gpu.barrier()
            acc = _zero()
            if partition_group == zero_i:
                for part in fx.range_constexpr(rung):
                    if fx.const_expr(part < per):
                        acc = acc + weighted[part]
                    elif fx.const_expr(pairs):
                        acc = acc + fx.Vector.from_elements(
                            [
                                products[part - per, unit * 2],
                                products[part - per, unit * 2 + 1],
                            ],
                            dtype=fx.Float32,
                        )
                    else:
                        acc = acc + fx.Float32(products[part - per, unit])
            return acc

        def _reduce_rung(rung, unit):
            # Every group enters each rung: split rungs hold a CTA barrier.
            acc = _zero()
            if fx.const_expr(split > 1 and rung > SPLIT_PARTITIONS):
                acc = _reduce_split(rung, unit)
            elif fx.const_expr(dual or groups > 1):
                if partition_group == zero_i:
                    acc = _reduce_register(rung, unit)
            else:
                acc = _reduce_register(rung, unit)
            return acc

        def _top_first(rungs, reduce, unit, scale=1):
            # CTA-uniform count: the largest rung is the first test and the
            # smallest the fall-through. Branches carry the same acc type.
            acc = _zero()
            if fx.const_expr(len(rungs) == 1):
                acc = reduce(rungs[0], unit)
            else:
                if part_count > fx.Int32(rungs[-2] * scale):
                    acc = reduce(rungs[-1], unit)
                else:
                    acc = _top_first(rungs[:-1], reduce, unit, scale)
            return acc

        def _bottom_first(rungs, reduce, unit):
            acc = _zero()
            if fx.const_expr(len(rungs) == 1):
                acc = reduce(rungs[0], unit)
            else:
                if part_count <= fx.Int32(rungs[0]):
                    acc = reduce(rungs[0], unit)
                else:
                    acc = _bottom_first(rungs[1:], reduce, unit)
            return acc

        if fx.const_expr(not dual):
            # Select one unrolled rung, so loads past it are skipped rather
            # than masked.
            acc = _zero()
            if fx.const_expr(partitions <= 8):
                acc = _reduce_rung(partitions, unit)
            else:
                if part_count > 8:
                    acc = _top_first(high_rungs, _reduce_rung, unit)
                else:
                    acc = _top_first(low_rungs, _reduce_rung, unit)
            if fx.const_expr(groups > 1):
                if partition_group == zero_i:
                    _store(acc, unit)
            else:
                _store(acc, unit)
        else:

            def _publish_weights(weights):
                # Every thread reaches each barrier; the count is CTA-uniform.
                if worker == zero_i:
                    sums, maxes = [], []
                    for chunk in fx.range_constexpr(weight_chunks):
                        part_sum, part_max = _lane_stats(chunk)
                        sums.append(part_sum)
                        maxes.append(part_max)
                    chunk_weights = _softmax_weights(
                        sums, maxes, _shuffle_offsets(wave)
                    )
                    for chunk in fx.range_constexpr(weight_chunks):
                        weights[lane + fx.Int32(chunk * wave)] = chunk_weights[chunk]
                fx.gpu.barrier()

            def _group_sum(rung, unit, weights, values=None):
                # Inactive slots have zero weight and load zero past the
                # sequence bound, so they add exactly +0.
                group_acc = _zero()
                begin = partition_group * fx.Int32(rung)
                if begin < part_count:
                    for local in fx.range_constexpr(rung):
                        part = begin + fx.Int32(local)
                        weight = fx.Float32(weights[part])
                        value = (
                            _load_logits(part, unit)
                            if values is None
                            else values[local]
                        )
                        group_acc = group_acc + _to_f32(value) * weight
                return group_acc

            def _combine(acc, partials):
                if fx.const_expr(groups > 1):
                    # Idle groups publish +0, so the combine needs no range checks.
                    if partition_group > zero_i:
                        if fx.const_expr(pairs):
                            partials[partition_group - 1, unit * 2] = acc[0]
                            partials[partition_group - 1, unit * 2 + 1] = acc[1]
                        else:
                            partials[partition_group - 1, unit] = acc
                    fx.gpu.barrier()
                    if partition_group == zero_i:
                        for other in fx.range_constexpr(1, groups):
                            if fx.const_expr(pairs):
                                acc = acc + fx.Vector.from_elements(
                                    [
                                        partials[other - 1, unit * 2],
                                        partials[other - 1, unit * 2 + 1],
                                    ],
                                    dtype=fx.Float32,
                                )
                            else:
                                acc = acc + fx.Float32(partials[other - 1, unit])
                return acc

            def _partials(storage):
                return storage.partials.view(
                    fx.make_layout((max(1, groups - 1), head_size), (head_size, 1))
                )

            def _reduce_lds():
                # gfx950 dual CTAs allocate LDS once, up front.
                lds = (
                    storage
                    if fx.const_expr(architecture == "gfx950")
                    else fx.SharedAllocator().allocate(SharedStorage).peek()
                )
                weights = lds.weights
                partials = _partials(lds)
                _publish_weights(weights)

                def _sum(rung, unit):
                    return _group_sum(rung, unit, weights)

                return _combine(_top_first(lds_rungs, _sum, unit, groups), partials)

            def _reduce_lds_rung(rung, unit):
                # Group loads overlap the statistics loads that the weight
                # barrier waits for.
                begin = partition_group * fx.Int32(rung)
                values = [
                    _load_logits(begin + fx.Int32(local), unit)
                    for local in fx.range_constexpr(rung)
                ]
                weights = storage.weights
                partials = _partials(storage)
                _publish_weights(weights)
                return _combine(_group_sum(rung, unit, weights, values), partials)

            if part_count <= fx.Int32(DUAL_REGISTER_PARTITIONS):
                # Few live partitions skip the weight exchange.
                if fx.const_expr(split > 1):
                    register_acc = _bottom_first(dual_rungs, _reduce_rung, unit)
                    if partition_group == zero_i:
                        _store(register_acc, unit)
                else:
                    if partition_group == zero_i:
                        ladder_acc = _bottom_first(dual_rungs, _reduce_register, unit)
                        _store(ladder_acc, unit)
            else:
                # gfx950's LDS path otherwise loads partials only after the
                # weight barrier, a second serial round trip. A group holds its
                # whole rung in registers until then, so a single group of up
                # to 256 partitions keeps the old order: its rung would raise
                # the kernel to one wave per SIMD for every partition count.
                if fx.const_expr(
                    architecture in ("gfx1250", "gfx1250-strict")
                    or (
                        architecture == "gfx950"
                        and per_group <= 2 * DUAL_REGISTER_PARTITIONS
                    )
                ):
                    lds_acc = _top_first(lds_rungs, _reduce_lds_rung, unit, groups)
                else:
                    lds_acc = _reduce_lds()
                if partition_group == zero_i:
                    _store(lds_acc, unit)

    if architecture == "gfx950":
        # Lead with what the first loads need, so it fits the 14 dwords that
        # preload into user SGPRs: reduce_info, then the statistics and
        # partials pointers and their strides.
        if query_map:

            @flyc.kernel(name=kernel_name, known_block_size=block)
            def pa_decode_reduce_kernel(
                reduce_info_ptr: fx.Pointer,
                exp_sums_ptr: fx.Pointer,
                max_logits_ptr: fx.Pointer,
                logits_ptr: fx.Pointer,
                stride_exp_sums_head: fx.Int32,
                stride_exp_sums_part: fx.Int32,
                stride_logits_head: fx.Int32,
                stride_logits_part: fx.Int32,
                query_rows: fx.Int32,
                num_kv_heads: fx.Int32,
                output_ptr: fx.Pointer,
                sink_token_ptr: fx.Pointer,
                stride_output_bs: fx.Int32,
                stride_output_len: fx.Int32,
                stride_output_kv_head: fx.Int32,
                stride_output_group_size: fx.Int32,
                stride_logits_group: fx.Int32,
                num_ctas: fx.Int32,
                rows_magic: fx.Int32,
                seq_magic: fx.Int32,
                query_map_ptr: fx.Pointer,
            ):
                _pa_decode_reduce_body(
                    output_ptr,
                    exp_sums_ptr,
                    max_logits_ptr,
                    logits_ptr,
                    sink_token_ptr,
                    stride_output_bs,
                    stride_output_len,
                    stride_output_kv_head,
                    stride_output_group_size,
                    stride_exp_sums_head,
                    stride_exp_sums_part,
                    stride_logits_head,
                    stride_logits_part,
                    stride_logits_group,
                    reduce_info_ptr,
                    query_rows,
                    num_kv_heads,
                    num_ctas,
                    rows_magic,
                    seq_magic,
                    query_map_ptr,
                )

        else:

            @flyc.kernel(name=kernel_name, known_block_size=block)
            def pa_decode_reduce_kernel(
                reduce_info_ptr: fx.Pointer,
                exp_sums_ptr: fx.Pointer,
                max_logits_ptr: fx.Pointer,
                logits_ptr: fx.Pointer,
                stride_exp_sums_head: fx.Int32,
                stride_exp_sums_part: fx.Int32,
                stride_logits_head: fx.Int32,
                stride_logits_part: fx.Int32,
                query_rows: fx.Int32,
                num_kv_heads: fx.Int32,
                output_ptr: fx.Pointer,
                sink_token_ptr: fx.Pointer,
                stride_output_bs: fx.Int32,
                stride_output_len: fx.Int32,
                stride_output_kv_head: fx.Int32,
                stride_output_group_size: fx.Int32,
                stride_logits_group: fx.Int32,
                num_ctas: fx.Int32,
                rows_magic: fx.Int32,
                seq_magic: fx.Int32,
            ):
                _pa_decode_reduce_body(
                    output_ptr,
                    exp_sums_ptr,
                    max_logits_ptr,
                    logits_ptr,
                    sink_token_ptr,
                    stride_output_bs,
                    stride_output_len,
                    stride_output_kv_head,
                    stride_output_group_size,
                    stride_exp_sums_head,
                    stride_exp_sums_part,
                    stride_logits_head,
                    stride_logits_part,
                    stride_logits_group,
                    reduce_info_ptr,
                    query_rows,
                    num_kv_heads,
                    num_ctas,
                    rows_magic,
                    seq_magic,
                    reduce_info_ptr,
                )

        def _reduce_args(
            output,
            exp_sums,
            max_logits,
            logits,
            sink_token,
            stride_output_bs,
            stride_output_len,
            stride_output_kv_head,
            stride_output_group_size,
            stride_exp_sums_head,
            stride_exp_sums_part,
            stride_logits_head,
            stride_logits_part,
            stride_logits_group,
            reduce_info,
            query_rows,
            num_kv_heads,
            num_ctas,
            rows_magic,
            seq_magic,
            query_map_ptr,
        ):
            args = (
                reduce_info,
                exp_sums,
                max_logits,
                logits,
                stride_exp_sums_head,
                stride_exp_sums_part,
                stride_logits_head,
                stride_logits_part,
                query_rows,
                num_kv_heads,
                output,
                sink_token,
                stride_output_bs,
                stride_output_len,
                stride_output_kv_head,
                stride_output_group_size,
                stride_logits_group,
                num_ctas,
                rows_magic,
                seq_magic,
            )
            return (*args, query_map_ptr) if query_map else args

    else:

        if query_map:

            @flyc.kernel(name=kernel_name, known_block_size=block)
            def pa_decode_reduce_kernel(
                output_ptr: fx.Pointer,
                exp_sums_ptr: fx.Pointer,
                max_logits_ptr: fx.Pointer,
                logits_ptr: fx.Pointer,
                sink_token_ptr,  # as in _pa_decode_reduce_body
                stride_output_bs: fx.Int32,
                stride_output_len: fx.Int32,
                stride_output_kv_head: fx.Int32,
                stride_output_group_size: fx.Int32,
                stride_exp_sums_head: fx.Int32,
                stride_exp_sums_part: fx.Int32,
                stride_logits_head: fx.Int32,
                stride_logits_part: fx.Int32,
                stride_logits_group: fx.Int32,
                reduce_info_ptr: fx.Pointer,
                query_rows: fx.Int32,
                num_kv_heads: fx.Int32,
                num_ctas: fx.Int32,
                rows_magic: fx.Int32,
                seq_magic: fx.Int32,
                query_map_ptr: fx.Pointer,
                mx_sink_ptr=(),
            ):
                _pa_decode_reduce_body(
                    output_ptr,
                    exp_sums_ptr,
                    max_logits_ptr,
                    logits_ptr,
                    sink_token_ptr,
                    stride_output_bs,
                    stride_output_len,
                    stride_output_kv_head,
                    stride_output_group_size,
                    stride_exp_sums_head,
                    stride_exp_sums_part,
                    stride_logits_head,
                    stride_logits_part,
                    stride_logits_group,
                    reduce_info_ptr,
                    query_rows,
                    num_kv_heads,
                    num_ctas,
                    rows_magic,
                    seq_magic,
                    query_map_ptr,
                    mx_sink_ptr,
                )

        else:

            @flyc.kernel(name=kernel_name, known_block_size=block)
            def pa_decode_reduce_kernel(
                output_ptr: fx.Pointer,
                exp_sums_ptr: fx.Pointer,
                max_logits_ptr: fx.Pointer,
                logits_ptr: fx.Pointer,
                sink_token_ptr,  # as in _pa_decode_reduce_body
                stride_output_bs: fx.Int32,
                stride_output_len: fx.Int32,
                stride_output_kv_head: fx.Int32,
                stride_output_group_size: fx.Int32,
                stride_exp_sums_head: fx.Int32,
                stride_exp_sums_part: fx.Int32,
                stride_logits_head: fx.Int32,
                stride_logits_part: fx.Int32,
                stride_logits_group: fx.Int32,
                reduce_info_ptr: fx.Pointer,
                query_rows: fx.Int32,
                num_kv_heads: fx.Int32,
                num_ctas: fx.Int32,
                rows_magic: fx.Int32,
                seq_magic: fx.Int32,
                mx_sink_ptr=(),
            ):
                _pa_decode_reduce_body(
                    output_ptr,
                    exp_sums_ptr,
                    max_logits_ptr,
                    logits_ptr,
                    sink_token_ptr,
                    stride_output_bs,
                    stride_output_len,
                    stride_output_kv_head,
                    stride_output_group_size,
                    stride_exp_sums_head,
                    stride_exp_sums_part,
                    stride_logits_head,
                    stride_logits_part,
                    stride_logits_group,
                    reduce_info_ptr,
                    query_rows,
                    num_kv_heads,
                    num_ctas,
                    rows_magic,
                    seq_magic,
                    reduce_info_ptr,
                    mx_sink_ptr,
                )

        def _reduce_args(*args):
            return args if query_map else args[:-1]

    def _launch(
        output,
        exp_sums,
        max_logits,
        logits,
        sink_token,
        stride_output_bs,
        stride_output_len,
        stride_output_kv_head,
        stride_output_group_size,
        stride_exp_sums_head,
        stride_exp_sums_part,
        stride_logits_head,
        stride_logits_part,
        stride_logits_group,
        query_seq_len,
        batch_size,
        num_kv_heads,
        reduce_info,
        rows_magic,
        seq_magic,
        query_map_ptr,
        quantized,
        scales,
        stream,
    ):
        query_rows = query_seq_len * fx.Int32(query_group_size)
        num_ctas = batch_size * num_kv_heads * query_rows
        mx_sink = ()
        if fx.const_expr(quant_mx):
            # The FP8 output and its scales take the sink pointer's kernel
            # argument, so that every argument still preloads (a scale pointer
            # past 120 bytes cost an s_load before the last store). A kernel
            # with sinks takes its sink pointer last, past those bytes: that
            # load overlaps the XCD remap, where seq_magic's would precede it.
            mx_sink = (sink_token,) if use_sinks else ()
            sink_token = (quantized, scales)
        pa_decode_reduce_kernel(
            *_reduce_args(
                output,
                exp_sums,
                max_logits,
                logits,
                sink_token,
                stride_output_bs,
                stride_output_len,
                stride_output_kv_head,
                stride_output_group_size,
                stride_exp_sums_head,
                stride_exp_sums_part,
                stride_logits_head,
                stride_logits_part,
                stride_logits_group,
                reduce_info,
                query_rows,
                num_kv_heads,
                num_ctas,
                rows_magic,
                seq_magic,
                query_map_ptr,
            ),
            *mx_sink,
        ).launch(
            grid=(
                (num_ctas, 1, 1)
                if num_xcds > 0
                else (batch_size, num_kv_heads, query_rows)
            ),
            block=tuple(block),
            stream=stream,
        )

    @flyc.jit
    def launch_pa_decode_ps_reduce_kernel(
        output: fx.Pointer,
        exp_sums: fx.Pointer,
        max_logits: fx.Pointer,
        logits: fx.Pointer,
        sink_token: fx.Pointer,
        stride_output_bs: fx.Int32,
        stride_output_len: fx.Int32,
        stride_output_kv_head: fx.Int32,
        stride_output_group_size: fx.Int32,
        stride_exp_sums_head: fx.Int32,
        stride_exp_sums_part: fx.Int32,
        stride_logits_head: fx.Int32,
        stride_logits_part: fx.Int32,
        stride_logits_group: fx.Int32,
        query_seq_len: fx.Int32,
        batch_size: fx.Int32,
        num_kv_heads: fx.Int32,
        reduce_info: fx.Pointer,
        rows_magic: fx.Int32,
        seq_magic: fx.Int32,
        quantized: fx.Pointer,
        scales: fx.Pointer,
        stream: fx.Stream,
    ):
        _launch(
            output,
            exp_sums,
            max_logits,
            logits,
            sink_token,
            stride_output_bs,
            stride_output_len,
            stride_output_kv_head,
            stride_output_group_size,
            stride_exp_sums_head,
            stride_exp_sums_part,
            stride_logits_head,
            stride_logits_part,
            stride_logits_group,
            query_seq_len,
            batch_size,
            num_kv_heads,
            reduce_info,
            rows_magic,
            seq_magic,
            reduce_info,
            quantized,
            scales,
            stream,
        )

    @flyc.jit
    def launch_pa_decode_ps_reduce_varlen(
        output: fx.Pointer,
        exp_sums: fx.Pointer,
        max_logits: fx.Pointer,
        logits: fx.Pointer,
        sink_token: fx.Pointer,
        stride_output_bs: fx.Int32,
        stride_output_len: fx.Int32,
        stride_output_kv_head: fx.Int32,
        stride_output_group_size: fx.Int32,
        stride_exp_sums_head: fx.Int32,
        stride_exp_sums_part: fx.Int32,
        stride_logits_head: fx.Int32,
        stride_logits_part: fx.Int32,
        stride_logits_group: fx.Int32,
        query_seq_len: fx.Int32,
        batch_size: fx.Int32,
        num_kv_heads: fx.Int32,
        reduce_info: fx.Pointer,
        rows_magic: fx.Int32,
        seq_magic: fx.Int32,
        query_map_ptr: fx.Pointer,
        quantized: fx.Pointer,
        scales: fx.Pointer,
        stream: fx.Stream,
    ):
        _launch(
            output,
            exp_sums,
            max_logits,
            logits,
            sink_token,
            stride_output_bs,
            stride_output_len,
            stride_output_kv_head,
            stride_output_group_size,
            stride_exp_sums_head,
            stride_exp_sums_part,
            stride_logits_head,
            stride_logits_part,
            stride_logits_group,
            query_seq_len,
            batch_size,
            num_kv_heads,
            reduce_info,
            rows_magic,
            seq_magic,
            query_map_ptr,
            quantized,
            scales,
            stream,
        )

    if architecture == "gfx950":
        # The leading arguments preload into the free user SGPRs (14 dwords on
        # gfx950), so the first loads skip a kernarg round trip.
        for launch in (
            launch_pa_decode_ps_reduce_kernel,
            launch_pa_decode_ps_reduce_varlen,
        ):
            launch.compile_hints["llvm_options"] = {
                "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
                "amdgpu-kernarg-preload-count": min(
                    16, AITER_FLYDSL_KERNARG_PRELOAD_COUNT
                ),
            }
    if architecture in ("gfx1250", "gfx1250-strict"):
        # All argument bytes preload into user SGPRs (108, or 116 with the
        # MXFP8 output), so the first load is reduce_info; only the sink
        # pointer of an MXFP8 kernel with sinks lies past them.
        launch_pa_decode_ps_reduce_kernel.compile_hints["llvm_options"] = {
            "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
            "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        }
    return {
        "launch": launch_pa_decode_ps_reduce_kernel,
        "launch_varlen": launch_pa_decode_ps_reduce_varlen,
        "kernel": pa_decode_reduce_kernel,
    }


@aot_factory("pa_decode_ps_reduce")
@cache
def pa_decode_ps_reduce_launcher(
    *,
    architecture: str | None = None,
    max_context_partition_num: int,
    head_size: int,
    output_dtype_str: str,
    logits_dtype_str: str,
    sink_dtype_str: str,
    use_sinks: bool,
    query_group_size: int,
    pairs: bool = False,
    parallel_groups: int = 1,
    num_xcds: int = 0,
    query_map: bool = False,
    query_offsets: bool = False,
):
    """The launch ``compile_pa_decode_ps_reduce`` builds for these arguments:
    its varlen launch (which takes the query map) when ``query_map``. The AOT
    cache binds one launcher per key, not the factory's dict."""
    compiled = compile_pa_decode_ps_reduce(
        architecture=architecture,
        max_context_partition_num=max_context_partition_num,
        head_size=head_size,
        output_dtype_str=output_dtype_str,
        logits_dtype_str=logits_dtype_str,
        sink_dtype_str=sink_dtype_str,
        use_sinks=use_sinks,
        query_group_size=query_group_size,
        pairs=pairs,
        parallel_groups=parallel_groups,
        num_xcds=num_xcds,
        query_map=query_map,
        query_offsets=query_offsets,
    )
    return compiled["launch_varlen" if query_map else "launch"]
