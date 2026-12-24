# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Complete raw17 consumer of the native normalized FP32 split buffers.

The input ABI is pa_decode_ps_reduce_hip_kernel's five pointers, eleven i32
strides, and query_start_loc pointer. Only the output is written. A split's
sink never belongs in its producer; this consumer adds the sink once.
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx


@cache
def build_sparse_mla_reduce17(device, splits, query_group_size=1,
                             use_sinks=True, has_sink=True, is_varlen=False):
    if not 1 <= splits <= 32:
        raise ValueError("gfx1250 reduce17 requires 1 <= splits <= 32")
    if query_group_size < 1:
        raise ValueError("query_group_size must be positive")

    @flyc.kernel(known_block_size=(512, 1, 1))
    def sparse_mla_reduce17(
        output_ptr: fx.Pointer,
        exp_sums_ptr: fx.Pointer,
        max_logits_ptr: fx.Pointer,
        logits_ptr: fx.Pointer,
        sink_token_ptr: fx.Pointer,
        stride_output_bs: fx.Int32,
        stride_output_len: fx.Int32,
        stride_output_kv_head: fx.Int32,
        stride_output_group_size: fx.Int32,
        stride_exp_sums_seq: fx.Int32,
        stride_exp_sums_head: fx.Int32,
        stride_exp_sums_part: fx.Int32,
        stride_logits_seq: fx.Int32,
        stride_logits_head: fx.Int32,
        stride_logits_part: fx.Int32,
        stride_logits_group: fx.Int32,
        query_start_loc_ptr: fx.Pointer,
    ):
        tid = fx.thread_idx.x
        batch = fx.block_idx.x
        head = fx.block_idx.y
        eqgs = fx.block_idx.z
        query = eqgs // query_group_size
        group = eqgs % query_group_size
        lane = tid % 32
        output_row = batch * stride_output_bs + query * stride_output_len
        active = fx.Boolean(True)
        if fx.const_expr(is_varlen):
            row_base = query_start_loc_ptr[batch]
            active = query < query_start_loc_ptr[batch + 1] - row_base
            output_row = (row_base + query) * stride_output_len

        if active:
            in_range = lane < splits
            part = in_range.select(lane, fx.Int32(0))
            stats_offset = (batch * stride_exp_sums_seq + head * stride_exp_sums_head
                            + part * stride_exp_sums_part + eqgs)
            part_sum = in_range.select(exp_sums_ptr[stats_offset], fx.Float32(0.0))
            part_max = in_range.select(max_logits_ptr[stats_offset], fx.Float32(float("-inf")))
            global_max = part_max
            # gfx1250 is wave32 (CDNA5 ISA, Chapter 1). Padding with zero
            # weights preserves the native next-power-of-two reduction.
            for offset in (16, 8, 4, 2, 1):
                global_max = fx.maxnumf(global_max, global_max.shuffle_xor(offset, 32))
            has_finite = global_max > fx.Float32(-3.4028234663852886e38)
            safe_max = has_finite.select(global_max, fx.Float32(0.0))
            valid = in_range & (part_max > fx.Float32(-3.4028234663852886e38))
            part_scale = valid.select(fx.exp(part_max - safe_max), fx.Float32(0.0))
            scaled_sum = part_sum * part_scale
            denominator = scaled_sum
            for offset in (16, 8, 4, 2, 1):
                denominator = denominator + denominator.shuffle_xor(offset, 32)
            if fx.const_expr(use_sinks and has_sink):
                # has_sink is a pointer-presence specialization in the host
                # factory; the raw17 pointer is still passed, including null.
                sink_value = sink_token_ptr[head * query_group_size + group]
                sink_weight = has_finite.select(fx.exp(sink_value - safe_max), fx.Float32(0.0))
                denominator = denominator + sink_weight
            safe_denominator = (denominator > fx.Float32(0.0)).select(denominator, fx.Float32(1.0))
            weight = scaled_sum / safe_denominator
            value = fx.Float32(0.0)
            for partition in fx.range_constexpr(splits):
                factor = fx.Float32(fx.gpu.shuffle_idx(weight, partition, 32))
                logits_offset = (batch * stride_logits_seq + head * stride_logits_head
                                 + partition * stride_logits_part
                                 + eqgs * stride_logits_group + tid)
                value = fx.fma(logits_ptr[logits_offset], factor, value)
            output_offset = (output_row + head * stride_output_kv_head
                             + group * stride_output_group_size + tid)
            output_ptr[output_offset] = value.to(fx.BFloat16)

    @flyc.jit
    def launch(
        output_ptr: fx.Pointer, exp_sums_ptr: fx.Pointer,
        max_logits_ptr: fx.Pointer, logits_ptr: fx.Pointer, sink_token_ptr: fx.Pointer,
        stride_output_bs: fx.Int32, stride_output_len: fx.Int32,
        stride_output_kv_head: fx.Int32, stride_output_group_size: fx.Int32,
        stride_exp_sums_seq: fx.Int32, stride_exp_sums_head: fx.Int32, stride_exp_sums_part: fx.Int32,
        stride_logits_seq: fx.Int32, stride_logits_head: fx.Int32,
        stride_logits_part: fx.Int32, stride_logits_group: fx.Int32, query_start_loc_ptr: fx.Pointer,
        batch_size: fx.Int32, kv_heads: fx.Int32, max_queries: fx.Int32, stream: fx.Stream,
    ):
        sparse_mla_reduce17(
            output_ptr, exp_sums_ptr, max_logits_ptr, logits_ptr, sink_token_ptr,
            stride_output_bs, stride_output_len, stride_output_kv_head, stride_output_group_size,
            stride_exp_sums_seq, stride_exp_sums_head, stride_exp_sums_part,
            stride_logits_seq, stride_logits_head, stride_logits_part, stride_logits_group,
            query_start_loc_ptr,
        ).launch(grid=(batch_size, kv_heads, max_queries * query_group_size),
                 block=(512, 1, 1), stream=stream)

    return launch
