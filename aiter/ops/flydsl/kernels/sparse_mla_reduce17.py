# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Complete raw17 consumer of the native normalized FP32 split buffers.

The input ABI is pa_decode_ps_reduce_hip_kernel's five pointers, eleven i32
strides, and query_start_loc pointer. Only the output is written. A split's
sink never belongs in its producer; this consumer adds the sink once.
"""

from functools import cache
import re

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr.typing import T

from .sparse_mla_reduce17_native_asm import ASM_BY_SPLITS


def _native_exp2(value):
    # Match the native consumer's approximate exp2 intrinsic. Its finite/empty
    # slot guards remain at the call site, as in pa_ps.cuh.
    return fx.Float32(fx.rocdl.exp2(T.f32, value.ir_value()))


def _native_reciprocal(value):
    # Native fast-math division is one reciprocal followed by a multiply.
    return fx.Float32(fx.rocdl.rcp(T.f32, value.ir_value()))


def _native_function_attributes(native_schedule=False):
    # Preserve the public raw17 signature and request its complete 24-DWORD
    # preload envelope, as recorded in the native descriptor. LLVM emits the
    # hardware preloading; no code-object or descriptor patching is involved.
    owner = ir.InsertionPoint.current.block.owner
    assert owner.operation.name == "gpu.func", owner.operation.name
    assert len(owner.regions[0].blocks[0].arguments) == 17
    owner.attributes["arg_attrs"] = ir.ArrayAttr.get([
        ir.DictAttr.get({"llvm.inreg": ir.UnitAttr.get()}) for _ in range(17)])
    if native_schedule:
        # The terminal assembly consumes the native grid live-ins directly.
        # Preserve their initialization and the original FP32 denormal mode.
        owner.attributes["llvm.passthrough"] = ir.ArrayAttr.get([
            ir.ArrayAttr.get([ir.StringAttr.get(key), ir.StringAttr.get(value)])
            for key, value in (
                ("denormal-fp-math-f32", "preserve-sign,preserve-sign"),
            )
        ])


def _kernarg_pointer():
    pointer = llvm.call_intrinsic(ir.Type.parse("!llvm.ptr<4>"),
                                  "llvm.amdgcn.kernarg.segment.ptr", [], [], [])
    return llvm.PtrToIntOp(T.i64, pointer).result


def _emit_native_schedule(assembly, pointers, strides, query_start_loc_ptr):
    # These are authentic raw17 hardware live-ins, not a repacked aggregate.
    # Every mutable fixed-register live-in is a tied early-clobber output.
    # The complete native body terminates the wave; no SSA value follows it.
    registers = ["s[0:1]", "v0", "s[2:3]", "s[4:5]", "s[6:7]", "s[8:9]", "s[10:11]",
                 *["s%d" % index for index in range(12, 23)], "s[24:25]"]
    values = [_kernarg_pointer(), fx.Int32(fx.thread_idx.x).ir_value(),
              *[fx.Int64(fx.ptrtoint(pointer)).ir_value() for pointer in pointers],
              *[value.ir_value() for value in strides],
              fx.Int64(fx.ptrtoint(query_start_loc_ptr)).ir_value()]
    assert len(values) == len(registers) == 19
    # Keep both native grid dimensions observable to LLVM. Merely reading
    # TTMP7 in mnemonic assembly does not request their hardware live-ins.
    # These dependencies add no public arguments and are not read by the
    # copied body, which computes the complete native cluster-aware indices.
    values += [fx.Int32(fx.block_idx.y).ir_value(), fx.Int32(fx.block_idx.z).ir_value()]
    scalar_numbers = [int(value) for value in re.findall(r"\bs(\d+)\b", assembly)]
    for low, high in re.findall(r"\bs\[(\d+):(\d+)\]", assembly):
        scalar_numbers.extend((int(low), int(high)))
    vector_numbers = [int(value) for value in re.findall(r"\bv(\d+)\b", assembly)]
    for low, high in re.findall(r"\bv\[(\d+):(\d+)\]", assembly):
        vector_numbers.extend((int(low), int(high)))
    fixed_scalars = {*range(23), 24, 25}
    constraints = ["=&{%s}" % register for register in registers]
    constraints += [str(index) for index in range(len(registers))]
    constraints += ["s", "s"]
    constraints += ["~{s%d}" % index for index in range(max(scalar_numbers) + 1)
                    if index not in fixed_scalars]
    constraints += ["~{v%d}" % index for index in range(1, max(vector_numbers) + 1)]
    constraints += ["~{scc}", "~{vcc}", "~{exec}", "~{memory}"]
    result = "!llvm.struct<(i64, i32, " + ", ".join(["i64"] * 5 + ["i32"] * 11 + ["i64"]) + ")>"
    # Preserve native FP32 flush behavior independently of LLVM's default
    # descriptor mode. Double/half denormals retain the native mode of 3.
    llvm.inline_asm(ir.Type.parse(result), values, "s_denorm_mode 0xc\n" + assembly, ",".join(constraints),
                    has_side_effects=True)


@cache
def build_sparse_mla_reduce17(device, splits, query_group_size=1,
                             use_sinks=True, has_sink=True, is_varlen=False):
    if not 1 <= splits <= 32:
        raise ValueError("gfx1250 reduce17 requires 1 <= splits <= 32")
    if query_group_size < 1:
        raise ValueError("query_group_size must be positive")
    # Match the native next-power-of-two subgroup. Weights are subsequently
    # broadcast from its first subgroup to all 512 output threads.
    reduction_offsets = tuple(1 << bit for bit in reversed(range((splits - 1).bit_length())))
    native_schedule = (splits in ASM_BY_SPLITS and query_group_size == 1
                       and use_sinks and not is_varlen)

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
        _native_function_attributes(native_schedule)
        if fx.const_expr(native_schedule):
            _emit_native_schedule(
                ASM_BY_SPLITS[splits],
                (output_ptr, exp_sums_ptr, max_logits_ptr, logits_ptr, sink_token_ptr),
                (stride_output_bs, stride_output_len, stride_output_kv_head, stride_output_group_size,
                 stride_exp_sums_seq, stride_exp_sums_head, stride_exp_sums_part,
                 stride_logits_seq, stride_logits_head, stride_logits_part, stride_logits_group),
                query_start_loc_ptr,
            )
        else:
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
                output_buffer = fx.rocdl.make_buffer_ptr(output_ptr)
                sums_buffer = fx.rocdl.make_buffer_ptr(exp_sums_ptr)
                maxima_buffer = fx.rocdl.make_buffer_ptr(max_logits_ptr)
                logits_buffer = fx.rocdl.make_buffer_ptr(logits_ptr)
                in_range = lane < splits
                part = in_range.select(lane, fx.Int32(0))
                stats_offset = (batch * stride_exp_sums_seq + head * stride_exp_sums_head
                                + part * stride_exp_sums_part + eqgs)
                part_sum = fx.Float32(0.0)
                part_max = fx.Float32(float("-inf"))
                # Preserve the native lane predicate instead of loading slot zero
                # in every inactive lane of all sixteen waves.
                if in_range:
                    part_sum = sums_buffer[stats_offset]
                    part_max = maxima_buffer[stats_offset]
                global_max = part_max
                # CDNA5 ISA 11.2.3: lane permutes operate within a wave32.
                # The native reduction uses only the populated subgroup.
                for offset in reduction_offsets:
                    global_max = fx.maxnumf(global_max, global_max.shuffle_xor(offset, 32))
                has_finite = global_max > fx.Float32(-3.4028234663852886e38)
                safe_max = has_finite.select(global_max, fx.Float32(0.0))
                valid = in_range & (part_max > fx.Float32(-3.4028234663852886e38))
                part_scale = valid.select(
                    _native_exp2((part_max - safe_max) * fx.Float32(1.4426950408889634)),
                    fx.Float32(0.0))
                scaled_sum = part_sum * part_scale
                denominator = scaled_sum
                for offset in reduction_offsets:
                    denominator = denominator + denominator.shuffle_xor(offset, 32)
                if fx.const_expr(use_sinks and has_sink):
                    # has_sink is a pointer-presence specialization in the host
                    # factory; the raw17 pointer is still passed, including null.
                    sink_value = sink_token_ptr[head * query_group_size + group]
                    sink_weight = has_finite.select(
                        _native_exp2((sink_value - safe_max) * fx.Float32(1.4426950408889634)),
                        fx.Float32(0.0))
                    denominator = denominator + sink_weight
                safe_denominator = (denominator > fx.Float32(0.0)).select(denominator, fx.Float32(1.0))
                weight = scaled_sum * _native_reciprocal(safe_denominator)
                value = fx.Float32(0.0)
                for partition in fx.range_constexpr(splits):
                    factor = fx.Float32(fx.gpu.shuffle_idx(weight, partition, 32))
                    logits_offset = (batch * stride_logits_seq + head * stride_logits_head
                                     + partition * stride_logits_part
                                     + eqgs * stride_logits_group + tid)
                    value = fx.fma(logits_buffer[logits_offset], factor, value)
                output_offset = (output_row + head * stride_output_kv_head
                                 + group * stride_output_group_size + tid)
                output_buffer[output_offset] = value.to(fx.BFloat16)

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
