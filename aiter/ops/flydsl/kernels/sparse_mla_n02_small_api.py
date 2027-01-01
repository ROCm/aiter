# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Complete H64/D512 OPUS primary computation expressed through FlyDSL APIs.

One or two workgroups own a query and one contiguous split of the
prefix-then-extend CSR stream. Each wave32 wave owns sixteen disjoint heads. The
split primary publishes three normalized FP32 partial arrays without a sink;
the unsplit primary applies the optional sink and writes BF16 output in place.
There are no copied instruction strings, native code objects or external GPU
launchers in this module.
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.experimental import register_allocation as reg
from flydsl.expr import gpu, range_constexpr
from flydsl.expr.rocdl import tdm_ops
from flydsl.expr.typing import Constexpr, T

from .buffer_ops import _ptr8_to_v4i32, buffer_load
from .mega_moe_gfx1250.tdm_gather_shim import (
    TDMGatherDescriptor,
    make_tensor_gather_descriptor,
)
from .mega_moe_gfx1250.tdm_prims import tdm_group0
from .sparse_mla_primary_args import MainPrimaryArguments, MainSplitArguments


def _registers(value, count, dtype, vgpr_start=None):
    result = fx.make_rmem_tensor(count, dtype)
    if vgpr_start is not None:
        reg.register_place(result, reg.rocdl.VGPR32, start_idx=vgpr_start)
    result.store(value)
    return result


def _pin_lagged_probability_words(value, vgpr_start):
    # Preserve the real converted probability bits and its native phase range.
    words = fx.Vector(llvm.bitcast(T.vec(8, T.i32), value.ir_value()))
    placed = reg.register_value(words, reg.rocdl.VGPR32, start_idx=vgpr_start)
    return fx.Vector(llvm.bitcast(T.vec(16, T.bf16), placed.ir_value()))


def _pin_lagged_v_words(value, slot):
    # Native pin_ops places these real DS-loaded bf16 bits as eight DWORDs.
    words = fx.Vector(llvm.bitcast(T.vec(8, T.i32), value.ir_value()))
    placed = reg.register_value(words, reg.rocdl.VGPR32, start_idx=768 + slot * 8)
    return fx.Vector(llvm.bitcast(T.vec(16, T.bf16), placed.ir_value()))


def _pair(tensor, offset, vgpr_start=None, query_storage_start=None):
    first = fx.add_offset(fx.get_iter(tensor), offset).load(T.vec(8, T.bf16))
    second = fx.add_offset(fx.get_iter(tensor), offset + 16).load(T.vec(8, T.bf16))
    loaded = first.shuffle(second, list(range(16)))
    if vgpr_start is not None:
        # Native pin_ops places the same real operand as eight DWORDs.
        words = fx.Vector(llvm.bitcast(T.vec(8, T.i32), loaded.ir_value()))
        placed = reg.register_value(words, reg.rocdl.VGPR32, start_idx=vgpr_start)
        loaded = fx.Vector(llvm.bitcast(T.vec(16, T.bf16), placed.ir_value()))
    return _registers(loaded, 16, fx.BFloat16, vgpr_start=query_storage_start)


def _exp2(value):
    # Match the native approximate exp2 numerical rule. fx.exp2 adds a generic
    # range-repair sequence; the ROCDL wrapper is a FlyDSL API, not inline ISA.
    return fx.Float32(fx.rocdl.exp2(T.f32, value.ir_value()))


def _positive_reciprocal(total):
    # Stock 0.5.5 lacks a typed fx reciprocal-refinement helper. Its ROCDL RCP
    # API avoids the generic division repair seen in the r58 split epilogue.
    # Two typed FMA operations refine the estimate (MI450 ISA V_RCP_F32 notes).
    live = total > 0.0
    denominator = live.select(total, fx.Float32(1.0))
    estimate = fx.Float32(fx.rocdl.rcp(T.f32, denominator.ir_value()))
    error = fx.fma(-denominator, estimate, fx.Float32(1.0))
    refined = fx.fma(error, estimate, estimate)
    return live.select(refined, fx.Float32(0.0))


@flyc.jit
def _positive_unsplit_wave_quotient(numerator: fx.Float32, denominator: fx.Float32):
    # Typed form of LLVM AMDGPU LowerFDIV32 and CDNA5 division semantics.
    # No normal-domain shortcut, wave fallback or instruction string is used.
    scaled_type = ir.Type.parse("!llvm.struct<(f32, i1)>")
    scaled_denominator = llvm.CallIntrinsicOp(
        scaled_type,
        "llvm.amdgcn.div.scale.f32",
        [numerator.ir_value(), denominator.ir_value(), fx.Boolean(False).ir_value()],
        [],
        [],
    )
    scaled_numerator = llvm.CallIntrinsicOp(
        scaled_type,
        "llvm.amdgcn.div.scale.f32",
        [numerator.ir_value(), denominator.ir_value(), fx.Boolean(True).ir_value()],
        [],
        [],
    )
    d = fx.Float32(llvm.extractvalue(T.f32, scaled_denominator.result, [0]))
    n = fx.Float32(llvm.extractvalue(T.f32, scaled_numerator.result, [0]))
    scale = llvm.extractvalue(
        ir.IntegerType.get_signless(1), scaled_numerator.result, [1]
    )
    estimate = fx.Float32(fx.rocdl.rcp(T.f32, d.ir_value()))
    error = fx.fma(-d, estimate, fx.Float32(1.0))
    reciprocal = fx.fma(error, estimate, estimate)
    product = n * reciprocal
    residual = fx.fma(-d, product, n)
    refined = fx.fma(residual, reciprocal, product)
    residual = fx.fma(-d, refined, n)
    scaled_quotient = llvm.CallIntrinsicOp(
        T.f32,
        "llvm.amdgcn.div.fmas.f32",
        [residual.ir_value(), reciprocal.ir_value(), refined.ir_value(), scale],
        [],
        [],
    )
    quotient = fx.Float32(
        llvm.CallIntrinsicOp(
            T.f32,
            "llvm.amdgcn.div.fixup.f32",
            [scaled_quotient.result, denominator.ir_value(), numerator.ir_value()],
            [],
            [],
        ).result
    )
    return (denominator > fx.Float32(0.0)).select(quotient, fx.Float32(0.0))


def _enable_xdl_coexecution():
    """Expose the one scheduling operation absent from the ROCDL API in 0.5.5.

    This typed LLVM intrinsic changes only SCHED_MODE.DISABLE_XDL_ARB_STALL.
    It does not contain an instruction string or implement any attention math.
    The stock FlyDSL backend supports this intrinsic (CPU probe r0). The field
    encoding is hardware-register index26, offset2, width1; bits[1:0] survive.
    """
    llvm.CallIntrinsicOp(
        None,
        "llvm.amdgcn.s.setreg",
        [fx.Int32(154).ir_value(), fx.Int32(1).ir_value()],
        [],
        [],
    )


def _qo_descriptor(
    tensor,
    offset,
    tile,
    lds_offset,
    stride,
    padded=False,
    tile_width=512,
    data_log2=1,
    tensor_rows=16,
    tensor_outer_stride=16,
):
    """The native 16-head/D512 2D transfer through the supported TDM API.

    Query scratch uses the same 512+8 pitch as native QK loads. Stores
    use a 520-element tile against tensor_dim0=512, dropping the overhang
    owns sixteen complete rows. The global row stride remains a live argument.
    tensor_rows is the remaining tensor extent, independent of tile_dim1=16.
    Two-dimensional S1 transfers leave native's outer stride unused and zero.
    The existing descriptor
    helper handles a fly shared view without changing stock FlyDSL 0.5.5.
    """
    global_pointer = fx.to_llvm_ptr(fx.add_offset(fx.get_iter(tensor), offset))
    lds_pointer = fx.to_llvm_ptr(fx.add_offset(fx.get_iter(tile), lds_offset))
    group0 = tdm_group0(
        fx.Int32(llvm.ptrtoint(T.i32, lds_pointer)),
        fx.Int64(llvm.ptrtoint(T.i64, global_pointer)),
    )
    config = (data_log2 << 16) | ((1 << 20) | (7 << 22) | (3 << 25) if padded else 0)
    group1 = fx.Vector.from_elements(
        [
            fx.Int32(config),
            fx.Int32(512 << 16),
            fx.Int32((tensor_rows & 0xFFFF) << 16),
            fx.Int32((tensor_rows >> 16) | (tile_width << 16)),
            fx.Int32(16),
            fx.Int32(stride),
            fx.Int32(tensor_outer_stride << 16),
            fx.Int32(0),
        ],
        fx.Int32,
    ).ir_value()
    return tdm_ops.TDMDescriptor2D(group0, group1)


def _interleave_native_ds_wmma(ds_ops, wmmas):
    # Supported scheduling-group API with native's bounded group intent.
    # Physical operand allocation and dependency waits belong to the compiler.
    per_wmma = (ds_ops - 1 + wmmas - 1) // wmmas
    fx.rocdl.sched_group_barrier(0x080, 1, 0)
    for _ in range((ds_ops - 1 + per_wmma - 1) // per_wmma):
        fx.rocdl.sched_group_barrier(0x008, 1, 0)
        fx.rocdl.sched_group_barrier(0x002 | 0x400, 2, 0)
        fx.rocdl.sched_group_barrier(0x080, per_wmma, 0)


def _interleave_native_qk_tail_head(current_ds_reads=2):
    # Main: two WMMA, four tail DWORD reads, then fourteen WMMA/read pairs.
    # These are compiler groups, not new hardware waits or computations.
    # The same region first contains two real current-K tail reads.
    fx.rocdl.sched_group_barrier(0x080, current_ds_reads, 17)
    fx.rocdl.sched_group_barrier(0x008, 2, 17)
    fx.rocdl.sched_group_barrier(0x002 | 0x400, 4, 17)
    fx.rocdl.sched_group_barrier(0x080, 4, 17)
    for _ in range(14):
        fx.rocdl.sched_group_barrier(0x008, 1, 17)
        fx.rocdl.sched_group_barrier(0x002 | 0x400, 2, 17)
        fx.rocdl.sched_group_barrier(0x080, 2, 17)


def _interleave_natural_qk_successor(leading_ds_reads=2):
    # Native's later destinations issue each useful K pair after one WMMA.
    # The leading group retains current-K tail reads and, for destination2,
    # the first DWORD4 read of successor pair0. Hardware waits are unchanged.
    fx.rocdl.sched_group_barrier(0x080, leading_ds_reads, 18)
    for step in range(16):
        fx.rocdl.sched_group_barrier(0x008, 1, 18)
        fx.rocdl.sched_group_barrier(0x002 | 0x400, 2, 18)
        reads = 1 if leading_ds_reads == 1 and step == 15 else 2
        fx.rocdl.sched_group_barrier(0x080, reads, 18)


@cache
def build_primary_api(
    device,
    split_output,
    has_sink=True,
    kv_tile=64,
    split_head_groups=1,
    tdm_partial_output=False,
):
    """Build a shared computation template with distinct complete GPU ABIs."""
    if kv_tile not in (32, 64):
        raise ValueError("The primary template supports KV32 or KV64")
    if split_head_groups not in (1, 2):
        raise ValueError("The split primary supports one or two disjoint head groups")
    width, heads, waves = 512, 64, (4 // split_head_groups if split_output else 4)
    group_heads = heads // split_head_groups
    pitch = width + 8
    qo_outer_stride = 16 if split_output else 0
    # Both paths use their selected main's native LDS row halves and
    # per-wave Q/O scratch. These are compile-time decisions and
    # add no runtime scalar or branch to either natural main GPU ABI.
    segment_rows = kv_tile // 2
    # The S1 half-major layout exchanges only the slot/row-half axes.
    # Split retains its independently validated native-style geometry.
    tile_size = segment_rows * pitch
    segment_stride = (160 * 1024) // 2
    qo_wave_stride = (64 * 1024) // 2
    elements = (
        max(segment_stride + 2 * tile_size, (waves - 1) * qo_wave_stride + 16 * pitch)
        if split_output
        else max(
            segment_stride + 4 * tile_size, (waves - 1) * qo_wave_stride + 16 * pitch
        )
    )

    def kv_row_offset(row):
        return (row // segment_rows) * segment_stride + (row % segment_rows) * pitch

    def pv_column_offset(part, lane_group):
        # == native make_layout_v and make_layout_o for the unsplit KV64 path.
        # Other complete specializations retain their original fragment layout.
        if split_output or kv_tile != 64:
            return part * 16 + lane_group * 8
        return (
            (part // 16) * 256
            + ((part % 16) // 8) * 128
            + (part % 8) * 8
            + lane_group * 64
        )

    chunks = width // 16
    score_blocks = kv_tile // 16
    probability_blocks = kv_tile // 32
    reduce_levels = (kv_tile // 2).bit_length() - 1

    @fx.struct
    class Scratch:
        values: fx.Array[fx.BFloat16, elements, 16]

    @flyc.jit
    def gather(pool, pool_rows, indices, position, stop, tile, tile_base, wave):
        """Gather a full KV tile with legal tail masks and the captured stride."""
        lane = fx.Int32(gpu.thread_id("x")) % 32
        masks = []
        if fx.const_expr(split_output):
            for phase in range_constexpr(probability_blocks):
                index = position + phase * 32 + lane
                row = indices[(index < stop).select(index, position)]
                # Native attn_mask_oob_score masks the CSR segment tail only.
                # TDM zero-fills an out-of-domain row, which still contributes a
                # zero-key score to the denominator. Do not drop -1 sentinels.
                live = index < stop
                # FlyDSL 0.5.5 has no typed gpu.ballot; use its ROCDL API wrapper.
                masks.append(fx.Int32(fx.rocdl.ballot(T.i32, live)))
        else:
            # One uniform CSR bound replaces the per-lane ballots.
            # The second zero keeps the unchanged template result shape.
            masks = [stop - position, fx.Int32(0)]
        first_row = wave * (kv_tile // waves)
        if fx.const_expr(not split_output):
            # Keep the hardware byte bound even though a full wave uses its
            # raw IDs directly. Partial SMEM loads return zero per DWORD.
            scalar_ids = fx.get_iter(
                fx.rocdl.make_buffer_tensor(
                    indices, num_records_bytes=fx.Int64(stop) * 4
                )
            )
            wave_offset = fx.Int32(
                fx.rocdl.readfirstlane(T.i32, (position + first_row).ir_value())
            )
            # The vendored FlyDSL buffer API supports a uniform 16-DWORD
            # intrinsic. Keep the complete source helper pinned in this packet.
            wave_ids = fx.Vector(
                buffer_load(
                    fx.rocdl.get_buffer_rsrc(scalar_ids),
                    wave_offset,
                    vec_width=kv_tile // waves,
                    is_scalar=True,
                )
            )
            fixed_ids = [wave_ids[i] for i in range_constexpr(kv_tile // waves)]
            # Match the main's one uniform tail branch. Raw out-of-domain IDs
            # are zero-filled by tensor_dim1 and still contribute zero scores.
            if wave_offset + kv_tile // waves > stop:
                fixed_ids = [
                    (wave_offset + i < stop).select(fixed_ids[i], pool_rows)
                    for i in range_constexpr(kv_tile // waves)
                ]
        else:
            index = position + (first_row // 32) * 32 + lane
            row = indices[(index < stop).select(index, position)]
            in_pool = (row >= 0) & (row < pool_rows)
            safe = ((index < stop) & in_pool).select(row, pool_rows)
        for phase in range_constexpr(kv_tile // (8 * waves)):
            if fx.const_expr(not split_output):
                rows = fixed_ids[phase * 8 : (phase + 1) * 8]
            else:
                rows = [
                    fx.Int32(
                        fx.rocdl.readlane(
                            T.i32,
                            safe.ir_value(),
                            fx.Int32(first_row % 32 + phase * 8 + i).ir_value(),
                        )
                    )
                    for i in range_constexpr(8)
                ]
            # The stock 0.5.5 gather descriptor rejects a fly shared view at
            # memref.extract_aligned_pointer_as_index (CPU verification r1).
            # Reuse aiter's API compatibility shim without patching FlyDSL.
            descriptor = make_tensor_gather_descriptor(
                global_ptr=pool,
                lds_memref=tile,
                row_indices=rows,
                row_width=width,
                tensor_dim0=width,
                tensor_dim1=pool_rows,
                stride=width,
                elem_bytes=2,
                pad_interval=width,
                pad_amount=8,
                index_size=32,
                gather_tile_dim1=8,
                lds_byte_offset=fx.Int64(
                    (tile_base + kv_row_offset(first_row + phase * 8)) * 2
                ),
            )
            tdm_ops.tensor_load_gather(descriptor)
        return masks

    @flyc.jit
    def prefetch_s1_ids(indices, position, stop, wave):
        scalar_ids = fx.get_iter(
            fx.rocdl.make_buffer_tensor(indices, num_records_bytes=fx.Int64(stop) * 4)
        )
        wave_offset = fx.Int32(
            fx.rocdl.readfirstlane(
                T.i32, (position + wave * (kv_tile // waves)).ir_value()
            )
        )
        return fx.Vector(
            buffer_load(
                fx.rocdl.get_buffer_rsrc(scalar_ids),
                wave_offset,
                vec_width=kv_tile // waves,
                is_scalar=True,
            )
        )

    @flyc.jit
    def prefetch_s1_selected_ids(
        pre_indices,
        pre_stop,
        ext_indices,
        ext_stop,
        pre_position,
        ext_position,
        from_prefix,
        wave,
        successor_operands: Constexpr = False,
        initial_resource: Constexpr = False,
    ):
        # Native constructs both bounded resources once before the stream.
        pre_scalar = fx.get_iter(pre_indices)
        ext_scalar = fx.get_iter(ext_indices)
        selected = llvm.select(
            from_prefix.ir_value(),
            fx.rocdl.get_buffer_rsrc(pre_scalar),
            fx.rocdl.get_buffer_rsrc(ext_scalar),
        )
        position = from_prefix.select(pre_position, ext_position)
        wave_offset = fx.Int32(
            fx.rocdl.readfirstlane(
                T.i32,
                (position + wave * (kv_tile // waves)).ir_value(),
            )
        )
        if fx.const_expr(successor_operands and kv_tile == 64):
            # The original scalar i32 load multiplies its element offset by four.
            byte_offset = wave_offset * fx.Int32(4)
            cache_policy = fx.Int32(0).ir_value()
            # gfx1250: base[56:0], byte extent[101:57], stride[121:108].
            # Decode the same selected stride-zero resource; never reinterpret
            # the whole lower 64 bits as a pointer, which would include extent.
            i128 = ir.IntegerType.get_signless(128)
            resource_bits = llvm.ptrtoint(i128, selected)
            base = fx.Int64(
                llvm.trunc(
                    T.i64,
                    resource_bits,
                    llvm.IntegerOverflowFlags(0),
                )
            ) & fx.Int64((1 << 57) - 1)
            # Both internal resources were made from Int64(stop) * 4.
            # Reuse those same extent bits, including truncation and alignment.
            selected_stop = from_prefix.select(pre_stop, ext_stop)
            extent = (fx.Int64(selected_stop) * fx.Int64(4)) & fx.Int64(
                ((1 << 45) - 1) & ~3,
            )
            # For nonnegative i32 stop, this internal resource's byte count
            # is below 2**33. Stock make_buffer_ptr supplies stride zero and
            # gfx1250 flags with no swizzle. Preserve the original fallback
            # for negative stop and every incomplete or unsupported address.
            unsigned_offset = fx.Int64(llvm.zext(T.i64, byte_offset.ir_value()))
            full_window = (
                (wave_offset >= 0)
                & (selected_stop >= 0)
                & (unsigned_offset <= (1 << 32) - 4 * (kv_tile // waves))
                & (unsigned_offset + 4 * (kv_tile // waves) <= extent)
                & (base < (1 << 56))
            )
            loaded = fx.Vector.filled(kv_tile // waves, 0, fx.Int32)
            if full_window:
                address = (base & fx.Int64(-4)) + unsigned_offset
                address_words = reg.register_value(
                    fx.Vector(llvm.bitcast(T.vec(2, T.i32), address.ir_value())),
                    reg.rocdl.SGPR32,
                    start_idx=64,
                )
                # The address is already bounded by the original full_window.
                # Its exact bits replace the now-dead selected resource here.
                pointer = llvm.inttoptr(
                    ir.Type.parse("!llvm.ptr<4>"),
                    llvm.bitcast(T.i64, address_words.ir_value()),
                )
                loaded = fx.Vector(
                    llvm.load(
                        T.vec(kv_tile // waves, T.i32),
                        pointer,
                        alignment=4,
                        volatile_=True,
                    )
                )
            else:
                # Keep the original per-DWORD OOB, offset and cache behavior.
                # Only this original scalar-buffer branch consumes the
                # placed resource. The typed-address branch keeps its own
                # exact SGPR64-65 address and all full-window checks.
                resource_words = reg.register_value(
                    fx.Vector(_ptr8_to_v4i32(selected)),
                    reg.rocdl.SGPR32,
                    start_idx=64,
                )
                byte_offset = reg.register_value(
                    byte_offset,
                    reg.rocdl.SGPR32,
                    start_idx=4,
                )
                loaded = fx.Vector(
                    llvm.call_intrinsic(
                        T.vec(kv_tile // waves, T.i32),
                        f"llvm.amdgcn.s.buffer.load.v{kv_tile // waves}i32",
                        [
                            resource_words.ir_value(),
                            byte_offset.ir_value(),
                            cache_policy,
                        ],
                        [],
                        [],
                    )
                )
            return loaded
        if fx.const_expr(initial_resource):
            # Stock 0.5.5 register allocation accepts a typed real value.
            # Preserve all 128 resource bits and the original buffer_load;
            # only its physical placement hint moves away from the ID result.
            resource_words = reg.register_value(
                fx.Vector(_ptr8_to_v4i32(selected)),
                reg.rocdl.SGPR32,
                start_idx=64,
            )
            selected = llvm.inttoptr(
                selected.type,
                llvm.bitcast(
                    ir.IntegerType.get_signless(128), resource_words.ir_value()
                ),
            )
        return fx.Vector(
            buffer_load(
                selected,
                wave_offset,
                vec_width=kv_tile // waves,
                is_scalar=True,
            )
        )

    @flyc.jit
    def gather_s1_prefetched(
        pool, pool_rows, indices, position, stop, tile, tile_base, wave, prefetched
    ):
        """Gather a full KV tile with legal tail masks and the captured stride."""
        lane = fx.Int32(gpu.thread_id("x")) % 32
        masks = []
        if fx.const_expr(split_output):
            for phase in range_constexpr(probability_blocks):
                index = position + phase * 32 + lane
                row = indices[(index < stop).select(index, position)]
                # Native attn_mask_oob_score masks the CSR segment tail only.
                # TDM zero-fills an out-of-domain row, which still contributes a
                # zero-key score to the denominator. Do not drop -1 sentinels.
                live = index < stop
                # FlyDSL 0.5.5 has no typed gpu.ballot; use its ROCDL API wrapper.
                masks.append(fx.Int32(fx.rocdl.ballot(T.i32, live)))
        else:
            # One uniform CSR bound replaces the per-lane ballots.
            # The second zero keeps the unchanged template result shape.
            masks = [stop - position, fx.Int32(0)]
        first_row = wave * (kv_tile // waves)
        if fx.const_expr(not split_output):
            # Keep the hardware byte bound even though a full wave uses its
            # raw IDs directly. Partial SMEM loads return zero per DWORD.
            wave_offset = fx.Int32(
                fx.rocdl.readfirstlane(T.i32, (position + first_row).ir_value())
            )
            wave_ids = fx.Vector(prefetched)
            fixed_ids = [wave_ids[i] for i in range_constexpr(kv_tile // waves)]
            # Match the main's one uniform tail branch. Raw out-of-domain IDs
            # are zero-filled by tensor_dim1 and still contribute zero scores.
            if wave_offset + kv_tile // waves > stop:
                fixed_ids = [
                    (wave_offset + i < stop).select(fixed_ids[i], pool_rows)
                    for i in range_constexpr(kv_tile // waves)
                ]
        else:
            index = position + (first_row // 32) * 32 + lane
            row = indices[(index < stop).select(index, position)]
            in_pool = (row >= 0) & (row < pool_rows)
            safe = ((index < stop) & in_pool).select(row, pool_rows)
        for phase in range_constexpr(kv_tile // (8 * waves)):
            if fx.const_expr(not split_output):
                rows = fixed_ids[phase * 8 : (phase + 1) * 8]
            else:
                rows = [
                    fx.Int32(
                        fx.rocdl.readlane(
                            T.i32,
                            safe.ir_value(),
                            fx.Int32(first_row % 32 + phase * 8 + i).ir_value(),
                        )
                    )
                    for i in range_constexpr(8)
                ]
            # The stock 0.5.5 gather descriptor rejects a fly shared view at
            # memref.extract_aligned_pointer_as_index (CPU verification r1).
            # Reuse aiter's API compatibility shim without patching FlyDSL.
            descriptor = make_tensor_gather_descriptor(
                global_ptr=pool,
                lds_memref=tile,
                row_indices=rows,
                row_width=width,
                tensor_dim0=width,
                tensor_dim1=pool_rows,
                stride=width,
                elem_bytes=2,
                pad_interval=width,
                pad_amount=8,
                index_size=32,
                gather_tile_dim1=8,
                lds_byte_offset=fx.Int64(
                    (tile_base + kv_row_offset(first_row + phase * 8)) * 2
                ),
            )
            tdm_ops.tensor_load_gather(descriptor)
        return masks

    @flyc.jit
    def source_ranges(
        pre_indptr: fx.Pointer,
        ext_indptr: fx.Pointer,
        tokens: fx.Int32,
        num_splits: fx.Int32,
    ):
        token = fx.Int32(gpu.block_id("x"))
        split = fx.Int32(gpu.block_id("z"))
        pre_pointers = fx.make_view(pre_indptr, fx.make_layout(tokens + 1, 1))
        ext_pointers = fx.make_view(ext_indptr, fx.make_layout(tokens + 1, 1))
        if fx.const_expr(not split_output):
            # Main reads each contiguous int32 [begin, end] pair together.
            # token+1 is within both tokens+1 CSR arrays, including the last WG.
            pre_bounds = fx.add_offset(fx.get_iter(pre_pointers), token).load(
                T.vec(2, T.i32)
            )
            ext_bounds = fx.add_offset(fx.get_iter(ext_pointers), token).load(
                T.vec(2, T.i32)
            )
            pre_begin, ext_begin = pre_bounds[0], ext_bounds[0]
            pre_length = pre_bounds[1] - pre_begin
            ext_length = ext_bounds[1] - ext_begin
        else:
            pre_begin, ext_begin = pre_pointers[token], ext_pointers[token]
            pre_length = pre_pointers[token + 1] - pre_begin
            ext_length = ext_pointers[token + 1] - ext_begin
        pre_start, ext_start = pre_begin, ext_begin
        pre_stop, ext_stop = pre_begin + pre_length, ext_begin + ext_length
        if fx.const_expr(split_output):
            chunk = fx.ceildiv(fx.ceildiv(pre_length + ext_length, num_splits), 64) * 64
            lo, hi = split * chunk, (split + 1) * chunk
            pre_start = pre_begin + fx.min(lo, pre_length)
            pre_stop = pre_begin + fx.min(hi, pre_length)
            ext_start = ext_begin + fx.min(
                fx.max(lo - pre_length, fx.Int32(0)), ext_length
            )
            ext_stop = ext_begin + fx.min(
                fx.max(hi - pre_length, fx.Int32(0)), ext_length
            )
        return pre_start, pre_stop, ext_start, ext_stop

    @flyc.jit
    def publish_empty(
        output_ptr: fx.Pointer,
        partial_o_ptr: fx.Pointer,
        partial_max_ptr: fx.Pointer,
        partial_sum_ptr: fx.Pointer,
        tokens: fx.Int32,
        runtime_heads: fx.Int32,
        qo_n: fx.Int32,
        qo_h: fx.Int32,
        num_splits: fx.Int32,
    ):
        token = fx.Int32(gpu.block_id("x"))
        split = fx.Int32(gpu.block_id("z"))
        thread = fx.Int32(gpu.thread_id("x"))
        lane = thread % 32
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, (thread // 32).ir_value()))
        head_origin = (
            fx.Int32(gpu.block_id("y")) * group_heads if split_output else fx.Int32(0)
        )
        half, head = lane // 16, head_origin + wave * 16 + lane % 16
        if fx.const_expr(split_output):
            record = (fx.Int64(token) * num_splits + split) * runtime_heads + head
            partial_o = fx.make_view(
                partial_o_ptr,
                fx.make_layout(
                    fx.Int64(tokens) * num_splits * runtime_heads * width, 1
                ),
            )
            partial_max = fx.make_view(
                partial_max_ptr,
                fx.make_layout(fx.Int64(tokens) * num_splits * runtime_heads, 1),
            )
            partial_sum = fx.make_view(
                partial_sum_ptr,
                fx.make_layout(fx.Int64(tokens) * num_splits * runtime_heads, 1),
            )
            for empty_chunk in range_constexpr(chunks):
                fx.add_offset(
                    fx.get_iter(partial_o), record * width + half * 8 + empty_chunk * 16
                ).store(fx.Vector.filled(8, 0.0, fx.Float32))
            if half == 0:
                partial_max[record] = fx.Float32(-3.4028234663852886e38)
                partial_sum[record] = fx.Float32(0.0)
        else:
            output = fx.make_view(
                output_ptr, fx.make_layout(fx.Int64(tokens) * qo_n, 1)
            )
            base = fx.Int64(token) * qo_n + fx.Int64(head) * qo_h + half * 8
            for empty_chunk in range_constexpr(chunks):
                fx.add_offset(fx.get_iter(output), base + empty_chunk * 16).store(
                    fx.Vector.filled(8, 0.0, fx.BFloat16)
                )

    @flyc.jit
    def s1_active_descriptor(pool, pool_rows, tile, wave):
        descriptor = make_tensor_gather_descriptor(
            global_ptr=pool,
            lds_memref=tile,
            row_indices=[fx.Int32(0) for _ in range_constexpr(8)],
            row_width=width,
            tensor_dim0=width,
            tensor_dim1=pool_rows,
            stride=width,
            elem_bytes=2,
            pad_interval=width,
            pad_amount=8,
            index_size=32,
            gather_tile_dim1=8,
            lds_byte_offset=fx.Int64(kv_row_offset(wave * (kv_tile // waves)) * 2),
        )
        return fx.Vector(descriptor.dgroup0), fx.Vector(descriptor.dgroup1)

    @flyc.jit
    def gather_s1_active(
        prefetched,
        position,
        stop,
        pool_rows,
        tile_base,
        wave,
        group0,
        group1,
        segment_boundary,
        extend,
        extend_rows,
        tile,
        switch_allowed,
        pin_initial_address: Constexpr[bool] = False,
        initial_full_prefix: Constexpr[bool] = False,
        reuse_hot_address: Constexpr[bool] = False,
        defer_hot_phase1: Constexpr[bool] = False,
    ):
        wave_offset = fx.Int32(
            fx.rocdl.readfirstlane(
                T.i32, (position + wave * (kv_tile // waves)).ir_value()
            )
        )
        ids = fx.Vector(prefetched)
        rows = [ids[i] for i in range_constexpr(kv_tile // waves)]
        wave_valid = stop - wave_offset
        if fx.const_expr(not initial_full_prefix):
            # Match native fix_ids' expected-false tail or segment-boundary branch.
            # A complete vector needs no repair at a disabled pool switch.
            # Keep every tail replacement and every active descriptor switch.
            needs_fix = (wave_valid < kv_tile // waves) | (
                segment_boundary & switch_allowed
            )
            if fx.Boolean(
                llvm.intr_expect(needs_fix.ir_value(), fx.Boolean(False).ir_value())
            ):
                if segment_boundary & switch_allowed:
                    active_descriptor_pair = s1_active_descriptor(
                        extend, extend_rows, tile, wave
                    )
                    group0 = active_descriptor_pair[0]
                    group1 = active_descriptor_pair[1]
                    pool_rows = extend_rows
                rows = [
                    (fx.Int32(i) < wave_valid).select(rows[i], pool_rows)
                    for i in range_constexpr(kv_tile // waves)
                ]
        address_group = group0.ir_value()
        deferred_phase1 = []
        for phase in range_constexpr(kv_tile // (8 * waves)):
            current = rows[phase * 8 : (phase + 1) * 8]
            if fx.const_expr(reuse_hot_address):
                # Both original transfers keep the same three address words.
                # Update only the real LDS offset through the typed vector API.
                lds_address = group0[1] + (tile_base + phase * 8 * pitch) * 2
                address_group = llvm.insertelement(
                    address_group,
                    lds_address.ir_value(),
                    fx.Int32(1).ir_value(),
                )
            else:
                address_group = fx.Vector.from_elements(
                    [
                        group0[0],
                        group0[1] + (tile_base + phase * 8 * pitch) * 2,
                        group0[2],
                        group0[3],
                    ],
                    fx.Int32,
                ).ir_value()
            if fx.const_expr(pin_initial_address):
                # The real initial TDM address cannot occupy successor s[0:15].
                # The returned vector is passed directly to the original load.
                address_group = reg.register_value(
                    fx.Vector(address_group),
                    reg.rocdl.SGPR32,
                    start_idx=36 + phase * 12,
                ).ir_value()
            descriptor = TDMGatherDescriptor(
                dgroup0=address_group,
                dgroup1=group1.ir_value(),
                dgroup2=fx.Vector.from_elements(current[:4], fx.Int32).ir_value(),
                dgroup3=fx.Vector.from_elements(current[4:], fx.Int32).ir_value(),
            )
            if fx.const_expr(defer_hot_phase1 and phase == 1):
                # Keep the real, fixed second-half descriptor as SSA.
                deferred_phase1 = [
                    descriptor.dgroup0,
                    descriptor.dgroup1,
                    descriptor.dgroup2,
                    descriptor.dgroup3,
                ]
            else:
                tdm_ops.tensor_load_gather(descriptor)
                if fx.const_expr(defer_hot_phase1 and phase == 0):
                    # Keep only this hot first issue before QK.
                    fx.rocdl.sched_barrier(0)
        return [
            stop - position,
            fx.Int32(0),
            group0.ir_value(),
            group1.ir_value(),
            pool_rows.ir_value(),
        ] + deferred_phase1

    @flyc.jit
    def s1_lagged_pair_tile(
        prefix,
        prefix_rows,
        pre_ids,
        pre_start,
        pre_stop,
        extend,
        extend_rows,
        ext_ids,
        ext_start,
        ext_stop,
        tile,
        prefix_tiles,
        tile_count,
        queries,
        tile_index,
        state,
        wave,
        lane,
        half,
        rotation,
        temperature,
        lowest,
        phase1_vgpr_start: Constexpr[int],
        terminal_score: Constexpr[bool],
    ):
        tile_base = (fx.Int32(tile_index) & 3) * tile_size
        previous_base = ((fx.Int32(tile_index) - 1) & 3) * tile_size
        old_logits = [fx.Float32(state[chunks + 2 + i]) for i in range_constexpr(32)]
        valid_rows = fx.Int32(state[chunks + 34])
        previous = fx.Float32(state[chunks])
        previous_total = fx.Float32(state[chunks + 1])
        current_o = state[:chunks]
        total = previous_total
        values = [
            _registers(
                fx.Vector.filled(16, 0, fx.BFloat16),
                16,
                fx.BFloat16,
                vgpr_start=768 + slot * 8,
            )
            for slot in range_constexpr(2 * 16)
        ]
        requested = fx.Int32(tile_index) + 2
        successor_masks = [fx.Int32(0) for _ in range_constexpr(probability_blocks)]
        keys = [
            fx.Vector(state[chunks + 34 + 2 * probability_blocks + i])
            for i in range_constexpr(width // 32)
        ]
        prefetched = fx.Vector(
            state[chunks + 34 + 2 * probability_blocks + width // 32]
        )
        next_prefetched = fx.Vector.filled(kv_tile // waves, 0, fx.Int32)
        active_group0 = fx.Vector(
            state[chunks + 35 + 2 * probability_blocks + width // 32]
        )
        active_group1 = fx.Vector(
            state[chunks + 36 + 2 * probability_blocks + width // 32]
        )
        active_rows = fx.Int32(
            state[chunks + 37 + 2 * probability_blocks + width // 32]
        )
        # Main always issues the lookahead gather; beyond the last tile
        # gather_s1_active replaces every ID with the active pool's OOB row.
        # Keep the prefix descriptor when extend is empty, as main fix_ids does.
        # Native hot lookahead descriptor switching now belongs to fix_ids.
        # Native compute_qk calls issue_tile before fixing lookahead IDs.
        # Preserve explicit completion for each lagged S1 call.
        llvm.CallIntrinsicOp(
            None,
            "llvm.amdgcn.s.wait.kmcnt",
            [fx.Int16(0).ir_value()],
            [],
            [],
        )
        from_prefix = requested < prefix_tiles
        gather_position = from_prefix.select(
            pre_start + requested * kv_tile,
            ext_start + (requested - prefix_tiles) * kv_tile,
        )
        gather_stop = from_prefix.select(pre_stop, ext_stop)
        # The active sentinel is carried with the descriptor, as native kv_rows.
        successor_masks = gather_s1_active(
            prefetched,
            gather_position,
            gather_stop,
            active_rows,
            (requested & 3) * tile_size,
            wave,
            active_group0,
            active_group1,
            requested == prefix_tiles,
            extend,
            extend_rows,
            tile,
            (prefix_tiles > 0) & (ext_stop > ext_start),
            reuse_hot_address=True,
            defer_hot_phase1=True,
        )
        pending_phase1 = TDMGatherDescriptor(
            dgroup0=successor_masks[5],
            dgroup1=successor_masks[6],
            dgroup2=successor_masks[7],
            dgroup3=successor_masks[8],
        )
        active_group0 = fx.Vector(successor_masks[2])
        active_group1 = fx.Vector(successor_masks[3])
        active_rows = fx.Int32(successor_masks[4])
        successor_masks = successor_masks[:2]
        # Place each consumed score at its observed native phase range.
        # Keep creation at the K32 chain and its literal-zero first WMMA seed.
        if fx.const_expr(terminal_score):
            score_vgpr_bases = (292, 300, 308, 438)
        elif fx.const_expr(phase1_vgpr_start == 466):
            score_vgpr_bases = (292, 300, 308, 316)
        else:
            score_vgpr_bases = (226, 292, 300, 308)
        scores = []
        for destination in range_constexpr(score_blocks):
            scores.append(
                _registers(
                    fx.Vector.filled(8, 0.0, fx.Float32),
                    8,
                    fx.Float32,
                    vgpr_start=score_vgpr_bases[destination],
                )
            )
            for step in range_constexpr(width // 32):
                if fx.const_expr(step == 0):
                    score_input = fx.Vector.filled(8, 0.0, fx.Float32)
                else:
                    score_input = fx.Vector(scores[destination].load())
                result = fx.rocdl.wmma_f32_16x16x32_bf16(
                    T.vec(8, T.f32),
                    keys[step].ir_value(),
                    queries[step].load().ir_value(),
                    score_input.ir_value(),
                    reuseA=False,
                    reuseB=False,
                )
                scores[destination].store(fx.Vector(result.result))
                if fx.const_expr(destination == 0 and step == 0):
                    # Both gathers target the lookahead slot, distinct from
                    # current/previous/next-K slots throughout this QK chain.
                    # Bound compiler movement across the completed
                    # source WMMA issue; this is not a hardware wait.
                    fx.rocdl.sched_barrier(0)
                    tdm_ops.tensor_load_gather(pending_phase1)
                    # Keep the original single bounded successor-ID load
                    # after the complete two-instruction gather issue.
                    next_prefetched = prefetch_s1_selected_ids(
                        pre_ids,
                        pre_stop,
                        ext_ids,
                        ext_stop,
                        pre_start + (requested + 1) * kv_tile,
                        ext_start + ((requested + 1) - prefix_tiles) * kv_tile,
                        requested + 1 < prefix_tiles,
                        wave,
                        True,
                    )
                    if fx.const_expr(kv_tile == 64):
                        # Place this consumed ID vector separately from its resource.
                        next_prefetched = reg.register_value(
                            next_prefetched,
                            reg.rocdl.SGPR32,
                            start_idx=48,
                        )
            if fx.const_expr(destination + 1 < score_blocks):
                keys = [None for _ in range_constexpr(width // 32)]
                for issue_index in range_constexpr(width // 32):
                    if fx.const_expr(
                        destination == 0
                        and (
                            phase1_vgpr_start == 442
                            or (phase1_vgpr_start == 466 and not terminal_score)
                        )
                    ):
                        step = (14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13)[
                            issue_index
                        ]
                    else:
                        step = issue_index
                    keys[step] = fx.Vector(
                        _pair(
                            tile,
                            (tile_base)
                            + kv_row_offset(
                                (lane % 16 + (destination + 1) * 16 + rotation)
                                % kv_tile
                            )
                            + half * 8
                            + step * 32,
                            vgpr_start=(
                                (512 + ((destination + 1) % 2) * 128 + step * 8)
                                if destination < 2 or step < 16
                                else None
                            ),
                        ).load()
                    )
                    # Preserve the observed native order of real K pair producers.
                    # The original keys[step] WMMA consumers do not change.
                    if fx.const_expr(
                        (
                            phase1_vgpr_start == 442
                            or (phase1_vgpr_start == 466 and not terminal_score)
                        )
                        and issue_index + 1 < width // 32
                    ):
                        fx.rocdl.sched_barrier(0x002 | 0x004 | 0x008 | 0x010 | 0x400)
            if fx.const_expr(destination == 0):
                if fx.const_expr(kv_tile == 64 and phase1_vgpr_start == 442):
                    # The preceding odd call carries raw scores and its same peak.
                    # Keep each FMA/EXP value; place the real head at this even QK.
                    old_logits = [
                        fx.fma(value, temperature, -previous) for value in old_logits
                    ]
                    old_logits = [
                        _exp2(value) for value in old_logits[:16]
                    ] + old_logits[16:]
                old_logits = old_logits[:16] + [
                    _exp2(value) for value in old_logits[16:]
                ]
            if fx.const_expr(destination == 1):
                sums = old_logits
                for level in range_constexpr(reduce_levels):
                    sums = [
                        sums[2 * i] + sums[2 * i + 1]
                        for i in range_constexpr((kv_tile // 2) >> (level + 1))
                    ]
                total = sums[0] + sums[0].shuffle_xor(16, 32) + previous_total
            if fx.const_expr(
                (destination == 2 and not terminal_score)
                or (destination == 3 and terminal_score)
            ):
                # The complete native probability producer is a real SSA value.
                complete_probability = fx.Vector.from_elements(
                    [p.to(fx.BFloat16) for p in old_logits],
                    fx.BFloat16,
                )
            if fx.const_expr(destination == 3):
                for part in range_constexpr(16):
                    chunk = (0) * 16 + part
                    transposed = []
                    for value_half in range_constexpr(2):
                        row = (
                            (0) * 32 + value_half * 16 + half * 8 + lane % 8 + rotation
                        ) % kv_tile
                        address = (
                            (previous_base)
                            + kv_row_offset(row)
                            + pv_column_offset(chunk, lane % 16 // 8)
                        )
                        pointer = fx.to_llvm_ptr(
                            fx.add_offset(fx.get_iter(tile), address)
                        )
                        transposed.append(
                            fx.Vector(
                                fx.rocdl.ds_load_tr16_b128(T.vec(8, T.bf16), pointer)
                            )
                        )
                    values[part].store(
                        _pin_lagged_v_words(
                            transposed[0].shuffle(transposed[1], list(range(16))), part
                        )
                    )
            if fx.const_expr(destination + 1 < score_blocks or destination == 3):
                if fx.const_expr(
                    phase1_vgpr_start == 442 and destination + 1 < score_blocks
                ):
                    if fx.const_expr(destination == 0):
                        _interleave_native_qk_tail_head()
                    else:
                        _interleave_natural_qk_successor(1 if destination == 2 else 2)
                elif fx.const_expr(
                    phase1_vgpr_start == 466
                    and not terminal_score
                    and destination + 1 < score_blocks
                ):
                    if fx.const_expr(destination == 0):
                        # The first group consumes all 32 real carried-K reads.
                        _interleave_native_qk_tail_head(32)
                    else:
                        _interleave_natural_qk_successor(1 if destination == 2 else 2)
                else:
                    _interleave_native_ds_wmma(32, 16)
            fx.rocdl.sched_barrier(0)
        logits = []
        for destination in range_constexpr(score_blocks):
            score = fx.Vector(scores[destination].load())
            for component in range_constexpr(8):
                logits.append(score[component])
        # Match main's uniform full-KV64 return; retain each tail predicate and value.
        if fx.Boolean(
            llvm.intr_expect(
                (valid_rows < kv_tile).ir_value(), fx.Boolean(False).ir_value()
            )
        ):
            # Match native rel_base/rel; keep the same tail branch and values.
            relative_base = valid_rows - 1 - half * 8
            for destination in range_constexpr(score_blocks):
                relative = relative_base - (
                    (destination * 16 + rotation) & (kv_tile - 1)
                )
                for component in range_constexpr(8):
                    position = destination * 8 + component
                    masked = fx.Int32(component) > relative
                    logits[position] = masked.select(
                        fx.Float32(float("-inf")), logits[position]
                    )
        # Native mask closes before the first PV scheduling region.
        fx.rocdl.sched_barrier(0)
        # Place the real carried output; consume the returned SSA value.
        accumulated = [
            reg.register_value(
                fx.Vector(value),
                reg.rocdl.VGPR32,
                start_idx=(
                    162,
                    170,
                    178,
                    186,
                    258,
                    266,
                    274,
                    282,
                    194,
                    202,
                    210,
                    218,
                    130,
                    138,
                    146,
                    154,
                    98,
                    106,
                    114,
                    122,
                    34,
                    42,
                    50,
                    58,
                    2,
                    10,
                    18,
                    26,
                    66,
                    74,
                    82,
                    90,
                )[chunk],
            )
            for chunk, value in enumerate(current_o)
        ]
        early_second_phase_v = [None for _ in range_constexpr(32)]
        for pv_stage in range_constexpr(probability_blocks * (chunks // 16)):
            phase = pv_stage // (chunks // 16)
            group = pv_stage % (chunks // 16)
            if fx.const_expr(kv_tile == 64 and pv_stage == 0):
                # All levels of the same balanced binary max tree.
                max_levels = [
                    [None for _ in range_constexpr((kv_tile // 4) >> level)]
                    for level in range_constexpr(reduce_levels)
                ]
            if fx.const_expr(kv_tile != 64 and pv_stage == 0):
                maxima = logits
                for level in range_constexpr(reduce_levels):
                    maxima = [
                        fx.maxnumf(maxima[2 * i], maxima[2 * i + 1])
                        for i in range_constexpr((kv_tile // 2) >> (level + 1))
                    ]
                row_max = fx.maxnumf(lowest, maxima[0])
                row_max = fx.maxnumf(row_max, row_max.shuffle_xor(16, 32))
                row_max = row_max * temperature
                # A true ballot gives active lanes without a register read.
                active_lanes = fx.Int32(fx.rocdl.ballot(T.i32, fx.Boolean(True)))
                needs_rescale = (
                    fx.Int32(fx.rocdl.ballot(T.i32, row_max - previous <= 8.0))
                    != active_lanes
                )
                peak = needs_rescale.select(fx.maxnumf(previous, row_max), previous)
            if fx.const_expr(
                pv_stage == 1
                and not (
                    kv_tile == 64 and phase1_vgpr_start == 466 and not terminal_score
                )
            ):
                logits = [fx.fma(value, temperature, -peak) for value in logits]
            if fx.const_expr(
                pv_stage == 2
                and not (
                    kv_tile == 64 and phase1_vgpr_start == 466 and not terminal_score
                )
            ):
                logits = [_exp2(value) for value in logits[:16]] + logits[16:]
            if fx.const_expr(pv_stage + 1 == probability_blocks * (chunks // 16)):
                # Keep the original KV32 placement. KV64's first current PV
                # uses registers only; its original completion moves below.
                if fx.const_expr(kv_tile != 64):
                    fx.rocdl.s_wait_dscnt(0)
                    tdm_ops.tensor_wait(kv_tile // (8 * waves))
                    gpu.barrier()
                keys = [None for _ in range_constexpr(width // 32)]
            # Phase-specific real DWORD pins remain at consumption.
            # The last stage's completed next-K reads share its PV region.
            # Other PV stages retain their independently qualified fences.
            whole_probability = fx.Vector(complete_probability.ir_value())
            probability = fx.Vector.from_elements(
                [whole_probability[phase * 16 + i] for i in range_constexpr(16)],
                fx.BFloat16,
            )
            probability = _pin_lagged_probability_words(
                probability,
                (
                    (236 if terminal_score else 466)
                    if phase == 0
                    else (
                        466
                        if phase1_vgpr_start == 466 and not terminal_score
                        else (226 if terminal_score else phase1_vgpr_start)
                    )
                ),
            )
            # Native s_pv chooses one rotated half; make_layout_v supplies
            # one lane base shared by all genuine successor transpose loads.
            if fx.const_expr(
                kv_tile == 64 and pv_stage + 1 < probability_blocks * (chunks // 16)
            ):
                next_v_segment = (wave % 2) ^ ((pv_stage + 1) // (chunks // 16))
                next_value_base = (
                    previous_base
                    + next_v_segment * segment_stride
                    + (half * 8 + lane % 8) * pitch
                    + pv_column_offset(0, lane % 16 // 8)
                )
            if fx.const_expr(kv_tile == 64 and (pv_stage == 0 or pv_stage == 2)):
                if fx.const_expr(pv_stage == 0):
                    # Keep the independently measured first-phase head unchanged.
                    head_next_v = [None for _ in range_constexpr(32)]
                    head_parts = (0, 3, 4, 4, 5, 5, 6, 6, 7)
                    head_halves = (1, 1, 0, 1, 0, 1, 0, 1, 0)
                    for head_index in range_constexpr(len(head_parts)):
                        value_part = head_parts[head_index]
                        value_half = head_halves[head_index]
                        value_chunk = 16 + value_part
                        address = (
                            next_value_base
                            + value_half * 16 * pitch
                            + pv_column_offset(value_chunk, 0)
                        )
                        pointer = fx.to_llvm_ptr(
                            fx.add_offset(fx.get_iter(tile), address)
                        )
                        loaded = fx.Vector(
                            fx.rocdl.ds_load_tr16_b128(T.vec(8, T.bf16), pointer)
                        )
                        words = fx.Vector(
                            llvm.bitcast(T.vec(4, T.i32), loaded.ir_value())
                        )
                        placed = reg.register_value(
                            words,
                            reg.rocdl.VGPR32,
                            start_idx=896 + value_part * 8 + value_half * 4,
                        )
                        head_next_v[2 * value_part + value_half] = fx.Vector(
                            llvm.bitcast(T.vec(8, T.bf16), placed.ir_value())
                        )
                else:
                    # The same eight values were issued after the previous bank's last use.
                    head_next_v = early_second_phase_v
                # Compiler-only issue boundary; no new hardware wait.
                fx.rocdl.sched_barrier(0x002 | 0x004 | 0x010 | 0x400)
            # Preserve each output's phase order while arranging independent fragments.
            for scheduled_part in range_constexpr(16):
                if fx.const_expr(group == 0 and phase == 0):
                    part = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 1, 0)[
                        scheduled_part
                    ]
                elif fx.const_expr(group == 0 and phase == 1):
                    part = (15, 14, 13, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)[
                        scheduled_part
                    ]
                else:
                    part = scheduled_part
                chunk = group * 16 + part
                result = fx.rocdl.wmma_f32_16x16x32_bf16(
                    T.vec(8, T.f32),
                    values[(pv_stage % 2) * 16 + part].load().ir_value(),
                    probability.ir_value(),
                    accumulated[chunk].ir_value(),
                    reuseA=False,
                    reuseB=False,
                )
                # Keep the real WMMA result as the next phase's SSA operand.
                accumulated[chunk] = fx.Vector(result.result)
                if fx.const_expr(
                    kv_tile == 64
                    and scheduled_part == 0
                    and pv_stage + 1 == probability_blocks * (chunks // 16)
                ):
                    # The first current PV is register-only. Complete all
                    # original reads/transfers before any next-K LDS producer.
                    fx.rocdl.sched_barrier(0)
                    fx.rocdl.s_wait_dscnt(0)
                    tdm_ops.tensor_wait(kv_tile // (8 * waves))
                    gpu.barrier()
                if fx.const_expr(
                    kv_tile == 64 and pv_stage == 0 and scheduled_part < 8
                ):
                    # Two independent leaf pairs per current PV WMMA. Keep every
                    # binary node and operand order; publish a parent only once
                    # both of its genuine child nodes are available.
                    # Mark only the actual first hot PV WMMA as a scheduling
                    # group member. Existing per-frontier compiler barriers and
                    # every genuine max-tree consumer remain in place.
                    if fx.const_expr(scheduled_part == 0):
                        fx.rocdl.sched_group_barrier(0x008, 1, 71)
                    # These are compiler boundaries, not hardware waits.
                    fx.rocdl.sched_barrier(0x004 | 0x010 | 0x400)
                    for leaf_offset in range_constexpr(2):
                        leaf = 2 * scheduled_part + leaf_offset
                        max_levels[0][leaf] = fx.maxnumf(
                            logits[2 * leaf], logits[2 * leaf + 1]
                        )
                        for level in range_constexpr(1, reduce_levels):
                            if fx.const_expr((leaf + 1) % (1 << level) == 0):
                                node = leaf >> level
                                max_levels[level][node] = fx.maxnumf(
                                    max_levels[level - 1][2 * node],
                                    max_levels[level - 1][2 * node + 1],
                                )
                    if fx.const_expr(scheduled_part == 7):
                        row_max = fx.maxnumf(lowest, max_levels[reduce_levels - 1][0])
                        row_max = fx.maxnumf(row_max, row_max.shuffle_xor(16, 32))
                        row_max = row_max * temperature
                        active_lanes = fx.Int32(
                            fx.rocdl.ballot(T.i32, fx.Boolean(True))
                        )
                        needs_rescale = (
                            fx.Int32(fx.rocdl.ballot(T.i32, row_max - previous <= 8.0))
                            != active_lanes
                        )
                        peak = needs_rescale.select(
                            fx.maxnumf(previous, row_max), previous
                        )
                    fx.rocdl.sched_barrier(0x004 | 0x010 | 0x400)
                # Issue this real WMMA before its successor DS pair.
                # VALU/SALU/VMEM/TRANS may fill the pipeline across this boundary.
                # Each current WMMA precedes its real successor V or K pair.
                fx.rocdl.sched_barrier(0x002 | 0x004 | 0x010 | 0x400)
                # The complete native DS/WMMA compiler group closes below.
                if fx.const_expr(pv_stage + 1 < probability_blocks * (chunks // 16)):
                    # Native tr_load_v is independent of the current WMMA fragment.
                    # Publish all sixteen genuine successors in their own natural order.
                    value_part = scheduled_part
                    value_chunk = ((pv_stage + 1) % (chunks // 16)) * 16 + value_part
                    transposed = []
                    for value_half in range_constexpr(2):
                        if fx.const_expr(kv_tile == 64):
                            address = (
                                next_value_base
                                + value_half * 16 * pitch
                                + pv_column_offset(value_chunk, 0)
                            )
                        else:
                            row = (
                                (((pv_stage + 1) // (chunks // 16))) * 32
                                + value_half * 16
                                + half * 8
                                + lane % 8
                                + rotation
                            ) % kv_tile
                            address = (
                                (previous_base)
                                + kv_row_offset(row)
                                + pv_column_offset(value_chunk, lane % 16 // 8)
                            )
                        if fx.const_expr(
                            kv_tile == 64
                            and (
                                (
                                    pv_stage == 0
                                    and (value_part, value_half)
                                    in (
                                        (0, 1),
                                        (3, 1),
                                        (4, 0),
                                        (4, 1),
                                        (5, 0),
                                        (5, 1),
                                        (6, 0),
                                        (6, 1),
                                        (7, 0),
                                    )
                                )
                                or pv_stage == 2
                            )
                        ):
                            transposed.append(head_next_v[2 * value_part + value_half])
                        else:
                            pointer = fx.to_llvm_ptr(
                                fx.add_offset(fx.get_iter(tile), address)
                            )
                            transposed.append(
                                fx.Vector(
                                    fx.rocdl.ds_load_tr16_b128(
                                        T.vec(8, T.bf16), pointer
                                    )
                                )
                            )
                    values[((pv_stage + 1) % 2) * 16 + value_part].store(
                        _pin_lagged_v_words(
                            transposed[0].shuffle(transposed[1], list(range(16))),
                            ((pv_stage + 1) % 2) * 16 + value_part,
                        )
                    )
                    # Keep this genuine next-V pair before the next current WMMA.
                    fx.rocdl.sched_barrier(0x002 | 0x004 | 0x010 | 0x400)
                else:
                    # The last PV has no V successor; load its next tile's K32.
                    # K[512:640] is dead after QK; PV operands occupy other banks.
                    keys[scheduled_part] = fx.Vector(
                        _pair(
                            tile,
                            (((fx.Int32(tile_index) + 1) & 3) * tile_size)
                            + kv_row_offset((lane % 16 + (0) * 16 + rotation) % kv_tile)
                            + half * 8
                            + scheduled_part * 32,
                            vgpr_start=512 + scheduled_part * 8,
                        ).load()
                    )
                    fx.rocdl.sched_barrier(0x002 | 0x004 | 0x010 | 0x400)
            if fx.const_expr(kv_tile == 64 and pv_stage == 1):
                # Every current bank1 V operand has now been consumed by its WMMA.
                # These eight next values use that same bank; phase2 uses bank0.
                # Preserve each original address, pin and source-bound half order.
                fx.rocdl.sched_barrier(0)
                head_parts = (
                    0,
                    15,
                    14,
                    15,
                    13,
                    14,
                    0,
                    1,
                    1,
                    2,
                    2,
                    3,
                    3,
                    4,
                    4,
                    5,
                    5,
                    6,
                    6,
                    7,
                    7,
                    8,
                    8,
                    9,
                    9,
                    10,
                    10,
                    11,
                    11,
                    12,
                    12,
                    13,
                )
                head_halves = (
                    1,
                    1,
                    1,
                    0,
                    1,
                    0,
                    0,
                    0,
                    1,
                    0,
                    1,
                    0,
                    1,
                    0,
                    1,
                    0,
                    1,
                    0,
                    1,
                    0,
                    1,
                    0,
                    1,
                    0,
                    1,
                    0,
                    1,
                    0,
                    1,
                    0,
                    1,
                    0,
                )
                for head_index in range_constexpr(len(head_parts)):
                    value_part = head_parts[head_index]
                    value_half = head_halves[head_index]
                    value_chunk = 16 + value_part
                    address = (
                        next_value_base
                        + value_half * 16 * pitch
                        + pv_column_offset(value_chunk, 0)
                    )
                    pointer = fx.to_llvm_ptr(fx.add_offset(fx.get_iter(tile), address))
                    loaded = fx.Vector(
                        fx.rocdl.ds_load_tr16_b128(T.vec(8, T.bf16), pointer)
                    )
                    words = fx.Vector(llvm.bitcast(T.vec(4, T.i32), loaded.ir_value()))
                    placed = reg.register_value(
                        words,
                        reg.rocdl.VGPR32,
                        start_idx=896 + value_part * 8 + value_half * 4,
                    )
                    early_second_phase_v[2 * value_part + value_half] = fx.Vector(
                        llvm.bitcast(T.vec(8, T.bf16), placed.ir_value())
                    )
                    fx.rocdl.sched_barrier(0)
            # Per-pair compiler constraints replace only the last coarse group.
            # Original DS/TDM/WG completion and full stage closure stay intact.
            fx.rocdl.sched_barrier(0)
        if fx.Boolean(
            llvm.intr_expect(needs_rescale.ir_value(), fx.Boolean(False).ir_value())
        ):
            factor = _exp2(previous - peak)
            accumulated = [value * factor for value in accumulated]
            total = total * factor
        current_o = [value.ir_value() for value in accumulated]
        next_state = (
            current_o
            + [peak.ir_value(), total.ir_value()]
            + [value.ir_value() for value in logits]
            + [
                state[chunks + 34 + probability_blocks + i]
                for i in range_constexpr(probability_blocks)
            ]
            + [value.ir_value() for value in successor_masks]
        )
        next_state += [value.ir_value() for value in keys]
        next_state += [
            next_prefetched.ir_value(),
            active_group0.ir_value(),
            active_group1.ir_value(),
            active_rows.ir_value(),
        ]
        return next_state

    @flyc.jit
    def prepare_s1_query(
        query_ptr,
        tokens,
        runtime_heads,
        qo_n,
        qo_h,
        pre_indptr,
        ext_indptr,
        prefix_data,
        extend_data,
        pre_indices,
        ext_indices,
        prefix_rows,
        extend_rows,
        kv_stride,
    ):
        # Main's query prelude precedes its CSR range and empty-stream check.
        # Every query input is valid even when both CSR segments are empty.
        _enable_xdl_coexecution()
        token = fx.Int32(gpu.block_id("x"))
        thread = fx.Int32(gpu.thread_id("x"))
        lane = thread % 32
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, (thread // 32).ir_value()))
        half = lane // 16
        _head_origin = fx.Int32(0)
        query = fx.make_view(query_ptr, fx.make_layout(fx.Int64(tokens) * qo_n, 1))
        shared = fx.SharedAllocator().allocate(Scratch)
        tile = shared.values.peek().view(fx.make_layout(elements, 1))
        qo_offset = fx.Int64(token) * qo_n + fx.Int64(wave * 16) * qo_h
        # The startup KV tiles never write slot3 before query consumption.
        query_scratch = (
            (3 * tile_size + (wave // 2) * segment_stride + (wave % 2) * 16 * pitch)
            if not split_output
            else wave * qo_wave_stride
        )
        qo_tensor_rows = fx.max(runtime_heads - wave * 16, fx.Int32(0))
        tdm_ops.tensor_load_2d(
            _qo_descriptor(
                query,
                qo_offset,
                tile,
                query_scratch,
                qo_h,
                padded=True,
                tensor_rows=qo_tensor_rows,
                tensor_outer_stride=qo_outer_stride,
            ),
            cache_policy=16,
        )
        # These original CSR arrays are read-only. Their independent
        # bounds loads may overlap the already-issued query transfer.
        # All query reads and the original completion precede any KV
        # scratch reuse or output write, including the empty-CSR path.
        pre_start, pre_stop, ext_start, ext_stop = source_ranges(
            pre_indptr, ext_indptr, tokens, fx.Int32(1)
        )
        second_ids = fx.Vector.filled(kv_tile // waves, 0, fx.Int32)
        active_group0 = fx.Vector.filled(4, 0, fx.Int32)
        active_group1 = fx.Vector.filled(8, 0, fx.Int32)
        active_rows = fx.Int32(0)
        masks = [fx.Int32(0), fx.Int32(0)]
        next_masks = [fx.Int32(0), fx.Int32(0)]
        if (pre_stop - pre_start > kv_tile) | (
            (pre_stop == pre_start) & (ext_stop - ext_start > kv_tile)
        ):
            # These are the same query-local resources and complete tile0.
            _prefix = fx.make_view(
                prefix_data, fx.make_layout(fx.Int64(prefix_rows) * kv_stride, 1)
            )
            extend = fx.make_view(
                extend_data, fx.make_layout(fx.Int64(extend_rows) * kv_stride, 1)
            )
            pre_ids = fx.make_view(pre_indices, fx.make_layout(fx.Int32(1), 1))
            ext_ids = fx.make_view(ext_indices, fx.make_layout(fx.Int32(1), 1))
            pre_ids = fx.make_view(
                fx.add_offset(fx.get_iter(pre_ids), pre_start),
                fx.make_layout(fx.Int32(1), 1),
            )
            ext_ids = fx.make_view(
                fx.add_offset(fx.get_iter(ext_ids), ext_start),
                fx.make_layout(fx.Int32(1), 1),
            )
            early_pre_start, early_ext_start = fx.Int32(0), fx.Int32(0)
            early_pre_stop, early_ext_stop = pre_stop - pre_start, ext_stop - ext_start
            pre_ids = fx.rocdl.make_buffer_tensor(
                pre_ids, num_records_bytes=fx.Int64(early_pre_stop) * 4
            )
            ext_ids = fx.rocdl.make_buffer_tensor(
                ext_ids, num_records_bytes=fx.Int64(early_ext_stop) * 4
            )
            prefix_tiles = fx.ceildiv(early_pre_stop, kv_tile)
            tile_base = fx.Int32(0)
            initial_from_prefix = prefix_tiles > 0
            active_rows = initial_from_prefix.select(prefix_rows, extend_rows)
            initial_address = initial_from_prefix.select(
                fx.Int64(fx.ptrtoint(prefix_data)),
                fx.Int64(fx.ptrtoint(extend_data)),
            )
            initial_pool = fx.make_view(
                fx.inttoptr(prefix_data.type, initial_address),
                fx.make_layout(fx.Int64(active_rows) * kv_stride, 1),
            )
            active_descriptor_pair = s1_active_descriptor(
                initial_pool, active_rows, tile, wave
            )
            active_group0 = active_descriptor_pair[0]
            active_group1 = active_descriptor_pair[1]
            initial_ids = prefetch_s1_selected_ids(
                pre_ids,
                early_pre_stop,
                ext_ids,
                early_ext_stop,
                early_pre_start,
                early_ext_start - prefix_tiles * kv_tile,
                initial_from_prefix,
                wave,
                initial_resource=True,
            )
            initial_ids = reg.register_value(
                initial_ids, reg.rocdl.SGPR32, start_idx=16
            )
            second_ids = prefetch_s1_selected_ids(
                pre_ids,
                early_pre_stop,
                ext_ids,
                early_ext_stop,
                early_pre_start + fx.Int32(1) * kv_tile,
                early_ext_start + (fx.Int32(1) - prefix_tiles) * kv_tile,
                initial_from_prefix,
                wave,
                initial_resource=True,
            )
            second_ids = reg.register_value(second_ids, reg.rocdl.SGPR32, start_idx=0)
            # The two read-only initial ID loads use disjoint s[16:31]
            # and s[0:15]. Complete both before either genuine gather use.
            # SMEM can return out of order: keep the typed threshold at zero.
            fx.rocdl.sched_barrier(0)
            llvm.CallIntrinsicOp(
                None,
                "llvm.amdgcn.s.wait.kmcnt",
                [fx.Int16(0).ir_value()],
                [],
                [],
            )
            fx.rocdl.sched_barrier(0)
            masks = gather_s1_active(
                initial_ids,
                initial_from_prefix.select(early_pre_start, early_ext_start),
                initial_from_prefix.select(early_pre_stop, early_ext_stop),
                active_rows,
                tile_base,
                wave,
                active_group0,
                active_group1,
                fx.Boolean(False),
                extend,
                extend_rows,
                tile,
                (prefix_tiles > 0) & (early_ext_stop > early_ext_start),
                True,
                True,
            )
            active_group0 = fx.Vector(masks[2])
            active_group1 = fx.Vector(masks[3])
            active_rows = fx.Int32(masks[4])
            masks = masks[:2]
            next_masks = gather_s1_active(
                second_ids,
                initial_from_prefix.select(
                    early_pre_start + kv_tile, early_ext_start + kv_tile
                ),
                initial_from_prefix.select(early_pre_stop, early_ext_stop),
                active_rows,
                fx.Int32(tile_size),
                wave,
                active_group0,
                active_group1,
                fx.Int32(1) == prefix_tiles,
                extend,
                extend_rows,
                tile,
                (prefix_tiles > 0) & (early_ext_stop > early_ext_start),
            )
            active_group0 = fx.Vector(next_masks[2])
            active_group1 = fx.Vector(next_masks[3])
            active_rows = fx.Int32(next_masks[4])
            next_masks = next_masks[:2]
            # Four useful gathers may remain, while the older query completes.
            tdm_ops.tensor_wait(2 * kv_tile // (8 * waves))
        else:
            tdm_ops.tensor_wait(0)
        # Query TDM and the following LDS reads belong to the same wave.
        # Disjoint wave segments need no workgroup rendezvous before the reads.
        queries = [
            _pair(
                tile,
                query_scratch + (lane % 16) * pitch + half * 8 + step * 32,
                query_storage_start=(
                    (
                        430,
                        422,
                        414,
                        406,
                        398,
                        390,
                        382,
                        374,
                        366,
                        358,
                        350,
                        342,
                        334,
                        326,
                        244,
                        236,
                    )[step]
                    if not split_output
                    else None
                ),
            )
            for step in range_constexpr(width // 32)
        ]
        # Complete the query LDS reads before a KV transfer reuses the scratch.
        fx.rocdl.s_wait_dscnt(0)
        gpu.barrier()
        return (
            tile,
            queries,
            pre_start,
            pre_stop,
            ext_start,
            ext_stop,
            second_ids,
            active_group0,
            active_group1,
            active_rows,
            masks[0],
            masks[1],
            next_masks[0],
            next_masks[1],
        )

    @flyc.jit
    def attention(
        query_ptr: fx.Pointer,
        prefix_ptr: fx.Pointer,
        extend_ptr: fx.Pointer,
        sink_ptr: fx.Pointer,
        output_ptr: fx.Pointer,
        pre_indptr: fx.Pointer,
        pre_indices: fx.Pointer,
        ext_indptr: fx.Pointer,
        ext_indices: fx.Pointer,
        tokens: fx.Int32,
        runtime_heads: fx.Int32,
        runtime_width: fx.Int32,
        prefix_rows: fx.Int32,
        extend_rows: fx.Int32,
        qo_n: fx.Int32,
        qo_h: fx.Int32,
        kv_stride: fx.Int32,
        scale: fx.Float32,
        partial_o_ptr: fx.Pointer,
        partial_max_ptr: fx.Pointer,
        partial_sum_ptr: fx.Pointer,
        num_splits: fx.Int32,
        pre_start: fx.Int32,
        pre_stop: fx.Int32,
        ext_start: fx.Int32,
        ext_stop: fx.Int32,
        query_prepared: Constexpr[bool] = False,
        query_tile=None,
        query_fragments=None,
        prepared_initial=None,
    ):
        if fx.const_expr(not query_prepared):
            _enable_xdl_coexecution()
        token = fx.Int32(gpu.block_id("x"))
        split = fx.Int32(gpu.block_id("z"))
        thread = fx.Int32(gpu.thread_id("x"))
        lane = thread % 32
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, (thread // 32).ir_value()))
        half = lane // 16
        head_origin = (
            fx.Int32(gpu.block_id("y")) * group_heads if split_output else fx.Int32(0)
        )
        head = head_origin + wave * 16 + lane % 16
        query = fx.make_view(query_ptr, fx.make_layout(fx.Int64(tokens) * qo_n, 1))
        prefix = fx.make_view(
            prefix_ptr, fx.make_layout(fx.Int64(prefix_rows) * kv_stride, 1)
        )
        extend = fx.make_view(
            extend_ptr, fx.make_layout(fx.Int64(extend_rows) * kv_stride, 1)
        )
        pre_ids = fx.make_view(pre_indices, fx.make_layout(fx.Int32(1), 1))
        ext_ids = fx.make_view(ext_indices, fx.make_layout(fx.Int32(1), 1))
        if fx.const_expr(not split_output):
            # Native buffers start at each query segment and bound its length.
            pre_length, ext_length = pre_stop - pre_start, ext_stop - ext_start
            pre_ids = fx.make_view(
                fx.add_offset(fx.get_iter(pre_ids), pre_start),
                fx.make_layout(fx.Int32(1), 1),
            )
            ext_ids = fx.make_view(
                fx.add_offset(fx.get_iter(ext_ids), ext_start),
                fx.make_layout(fx.Int32(1), 1),
            )
            pre_start, pre_stop = fx.Int32(0), pre_length
            ext_start, ext_stop = fx.Int32(0), ext_length

        if fx.const_expr(query_prepared):
            tile = query_tile
        else:
            shared = fx.SharedAllocator().allocate(Scratch)
            tile = shared.values.peek().view(fx.make_layout(elements, 1))
        atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
        qo_offset = fx.Int64(token) * qo_n + fx.Int64(head_origin + wave * 16) * qo_h
        # The startup KV tiles never write slot3 before query consumption.
        query_scratch = (
            (3 * tile_size + (wave // 2) * segment_stride + (wave % 2) * 16 * pitch)
            if not split_output
            else wave * qo_wave_stride
        )
        # Native make_tdm clamps the whole tensor at this wave's origin.
        # A sixteen-row tile is distinct from the remaining tensor extent.
        qo_tensor_rows = fx.max(runtime_heads - (head_origin + wave * 16), fx.Int32(0))
        if fx.const_expr(split_output):
            qo_tensor_rows = fx.Int32(16)
        if fx.const_expr(query_prepared):
            queries = query_fragments
        else:
            tdm_ops.tensor_load_2d(
                _qo_descriptor(
                    query,
                    qo_offset,
                    tile,
                    query_scratch,
                    qo_h,
                    padded=True,
                    tensor_rows=qo_tensor_rows,
                    tensor_outer_stride=qo_outer_stride,
                ),
                cache_policy=16,
            )
            tdm_ops.tensor_wait(0)
            # Query TDM and the following LDS reads belong to the same wave.
            # Disjoint wave segments need no workgroup rendezvous before the reads.
            queries = [
                _pair(
                    tile,
                    query_scratch + (lane % 16) * pitch + half * 8 + step * 32,
                    query_storage_start=(
                        (
                            430,
                            422,
                            414,
                            406,
                            398,
                            390,
                            382,
                            374,
                            366,
                            358,
                            350,
                            342,
                            334,
                            326,
                            244,
                            236,
                        )[step]
                        if not split_output
                        else None
                    ),
                )
                for step in range_constexpr(width // 32)
            ]
            # Complete the query LDS reads before a KV transfer reuses the scratch.
            fx.rocdl.s_wait_dscnt(0)
            gpu.barrier()
        log2e = fx.Float32(1.4426950408889634)
        temperature = scale * log2e
        if fx.const_expr(not split_output):
            # The by-value scale and original FP32 multiply are wave-uniform.
            # Expose those exact bits as a scalar; all original users remain.
            temperature = fx.Float32(
                llvm.bitcast(
                    T.f32,
                    fx.rocdl.readfirstlane(
                        T.i32,
                        llvm.bitcast(T.i32, temperature.ir_value()),
                    ),
                )
            )
        rotation = (wave % 2) * 32 if kv_tile == 64 else fx.Int32(0)
        lowest = fx.Float32(-3.4028234663852886e38)
        results = [
            fx.Vector.filled(8, 0.0, fx.Float32).ir_value()
            for _ in range_constexpr(chunks)
        ]
        results += [lowest.ir_value(), fx.Float32(0.0).ir_value()]
        if fx.const_expr(not split_output):
            # Keep native query-local ID resources invariant across all tiles.
            pre_ids = fx.rocdl.make_buffer_tensor(
                pre_ids,
                num_records_bytes=fx.Int64(pre_stop) * 4,
            )
            ext_ids = fx.rocdl.make_buffer_tensor(
                ext_ids,
                num_records_bytes=fx.Int64(ext_stop) * 4,
            )
            prefix_tiles = fx.ceildiv(pre_stop - pre_start, kv_tile)
            extend_tiles = fx.ceildiv(ext_stop - ext_start, kv_tile)
            tile_count = prefix_tiles + extend_tiles
            tile_base = fx.Int32(0)
            masks = [fx.Int32(0) for _ in range_constexpr(probability_blocks)]
            next_masks = [fx.Int32(0) for _ in range_constexpr(probability_blocks)]
            future_masks = [fx.Int32(0) for _ in range_constexpr(probability_blocks)]
            # The first prefix tile is complete and tile1 uses prefix IDs.
            # Specialize that proven domain; other lengths keep the parent path.
            # Initialize carried SSA values before the runtime branch, as
            # required by the stock FlyDSL AST rewriter. Both paths overwrite.
            second_ids = fx.Vector.filled(kv_tile // waves, 0, fx.Int32)
            active_group0 = fx.Vector.filled(4, 0, fx.Int32)
            active_group1 = fx.Vector.filled(8, 0, fx.Int32)
            active_rows = fx.Int32(0)
            if fx.Boolean(
                llvm.intr_expect(
                    (
                        (prefix_tiles > 1)
                        | ((prefix_tiles == 0) & (ext_stop - ext_start > kv_tile))
                    ).ir_value(),
                    fx.Boolean(True).ir_value(),
                )
            ):
                if fx.const_expr(query_prepared):
                    second_ids = prepared_initial[0]
                    active_group0 = prepared_initial[1]
                    active_group1 = prepared_initial[2]
                    active_rows = prepared_initial[3]
                    masks = [prepared_initial[4], prepared_initial[5]]
                else:
                    initial_from_prefix = prefix_tiles > 0
                    active_rows = initial_from_prefix.select(prefix_rows, extend_rows)
                    initial_address = initial_from_prefix.select(
                        fx.Int64(fx.ptrtoint(prefix_ptr)),
                        fx.Int64(fx.ptrtoint(extend_ptr)),
                    )
                    initial_pool = fx.make_view(
                        fx.inttoptr(prefix_ptr.type, initial_address),
                        fx.make_layout(fx.Int64(active_rows) * kv_stride, 1),
                    )
                    active_descriptor_pair = s1_active_descriptor(
                        initial_pool, active_rows, tile, wave
                    )
                    active_group0 = active_descriptor_pair[0]
                    active_group1 = active_descriptor_pair[1]
                    initial_ids = prefetch_s1_selected_ids(
                        pre_ids,
                        pre_stop,
                        ext_ids,
                        ext_stop,
                        pre_start,
                        ext_start - prefix_tiles * kv_tile,
                        initial_from_prefix,
                        wave,
                    )
                    initial_ids = reg.register_value(
                        initial_ids, reg.rocdl.SGPR32, start_idx=16
                    )
                    llvm.CallIntrinsicOp(
                        None,
                        "llvm.amdgcn.s.wait.kmcnt",
                        [fx.Int16(0).ir_value()],
                        [],
                        [],
                    )
                    # Complete the real head IDs before issuing successor IDs.
                    # This boundary preserves the existing typed hardware wait.
                    fx.rocdl.sched_barrier(0)
                    second_ids = prefetch_s1_selected_ids(
                        pre_ids,
                        pre_stop,
                        ext_ids,
                        ext_stop,
                        pre_start + fx.Int32(1) * kv_tile,
                        ext_start + (fx.Int32(1) - prefix_tiles) * kv_tile,
                        initial_from_prefix,
                        wave,
                    )
                    second_ids = reg.register_value(
                        second_ids, reg.rocdl.SGPR32, start_idx=0
                    )
                    # Keep the real second SMEM ID load before the first TDM.
                    # This API boundary adds no hardware wait or computation.
                    fx.rocdl.sched_barrier(0)
                    masks = gather_s1_active(
                        initial_ids,
                        initial_from_prefix.select(pre_start, ext_start),
                        initial_from_prefix.select(pre_stop, ext_stop),
                        active_rows,
                        tile_base,
                        wave,
                        active_group0,
                        active_group1,
                        fx.Boolean(False),
                        extend,
                        extend_rows,
                        tile,
                        (prefix_tiles > 0) & (ext_stop > ext_start),
                        True,
                        True,
                    )
                    active_group0 = fx.Vector(masks[2])
                    active_group1 = fx.Vector(masks[3])
                    active_rows = fx.Int32(masks[4])
                    masks = masks[:2]
            else:
                # Native selects the first KV segment before one descriptor call.
                initial_from_prefix = prefix_tiles > 0
                initial_address = initial_from_prefix.select(
                    fx.Int64(fx.ptrtoint(prefix_ptr)),
                    fx.Int64(fx.ptrtoint(extend_ptr)),
                )
                active_rows = initial_from_prefix.select(prefix_rows, extend_rows)
                initial_pool = fx.make_view(
                    fx.inttoptr(prefix_ptr.type, initial_address),
                    fx.make_layout(fx.Int64(active_rows) * kv_stride, 1),
                )
                active_descriptor_pair = s1_active_descriptor(
                    initial_pool, active_rows, tile, wave
                )
                active_group0 = active_descriptor_pair[0]
                active_group1 = active_descriptor_pair[1]
                # Native chooses a bounded descriptor before each head load.
                initial_ids = prefetch_s1_selected_ids(
                    pre_ids,
                    pre_stop,
                    ext_ids,
                    ext_stop,
                    pre_start,
                    ext_start - prefix_tiles * kv_tile,
                    fx.Int32(0) < prefix_tiles,
                    wave,
                )
                # Keep the real initial IDs live in their own scalar range.
                # This returned value supplies the unchanged first gather.
                initial_ids = reg.register_value(
                    initial_ids, reg.rocdl.SGPR32, start_idx=16
                )
                # Match native head-ID completion through the typed LLVM API.
                # Count zero waits for prior scalar loads; emitted order is audited.
                llvm.CallIntrinsicOp(
                    None,
                    "llvm.amdgcn.s.wait.kmcnt",
                    [fx.Int16(0).ir_value()],
                    [],
                    [],
                )
                # Select the actual initial successor source in uniform API
                # control flow. Keep both original bounded ID address expressions.
                second_ids = fx.Vector.filled(kv_tile // waves, 0, fx.Int32)
                if fx.Int32(1) < prefix_tiles:
                    second_ids = prefetch_s1_selected_ids(
                        pre_ids,
                        pre_stop,
                        ext_ids,
                        ext_stop,
                        pre_start + fx.Int32(1) * kv_tile,
                        ext_start + (fx.Int32(1) - prefix_tiles) * kv_tile,
                        fx.Boolean(True),
                        wave,
                    )
                else:
                    second_ids = prefetch_s1_selected_ids(
                        pre_ids,
                        pre_stop,
                        ext_ids,
                        ext_stop,
                        pre_start + fx.Int32(1) * kv_tile,
                        ext_start + (fx.Int32(1) - prefix_tiles) * kv_tile,
                        fx.Boolean(False),
                        wave,
                    )
                # Place the real successor separately from initial s[16:31].
                # This returned vector supplies the unchanged tile1 gather.
                second_ids = reg.register_value(
                    second_ids, reg.rocdl.SGPR32, start_idx=0
                )
                warmup_from_prefix = fx.Int32(0) < prefix_tiles
                masks = gather_s1_active(
                    initial_ids,
                    warmup_from_prefix.select(
                        pre_start + (fx.Int32(0)) * kv_tile,
                        ext_start + ((fx.Int32(0)) - prefix_tiles) * kv_tile,
                    ),
                    warmup_from_prefix.select(pre_stop, ext_stop),
                    active_rows,
                    tile_base,
                    wave,
                    active_group0,
                    active_group1,
                    fx.Int32(0) == prefix_tiles,
                    extend,
                    extend_rows,
                    tile,
                    (prefix_tiles > 0) & (ext_stop > ext_start),
                    True,
                )
                active_group0 = fx.Vector(masks[2])
                active_group1 = fx.Vector(masks[3])
                active_rows = fx.Int32(masks[4])
                masks = masks[:2]
            if fx.const_expr(query_prepared):
                if (prefix_tiles > 1) | (
                    (prefix_tiles == 0) & (ext_stop - ext_start > kv_tile)
                ):
                    next_masks = [prepared_initial[6], prepared_initial[7]]
                else:
                    # Main establishes tile1 even if it is entirely OOB.
                    # Native tile1 warmup descriptor switching now belongs to fix_ids.
                    warmup_from_prefix = fx.Int32(1) < prefix_tiles
                    initial_ids = second_ids
                    # Native issue_tile(1) completes its prefetched row IDs.
                    # Use the typed counter API; inspect the actual emitted order.
                    llvm.CallIntrinsicOp(
                        None,
                        "llvm.amdgcn.s.wait.kmcnt",
                        [fx.Int16(0).ir_value()],
                        [],
                        [],
                    )
                    # With more than two prefix tiles, tile1 is a complete prefix tile.
                    # Its original tail/segment fix branch is provably inactive.
                    if fx.Boolean(
                        llvm.intr_expect(
                            (prefix_tiles > 2).ir_value(),
                            fx.Boolean(True).ir_value(),
                        )
                    ):
                        next_masks = gather_s1_active(
                            initial_ids,
                            pre_start + fx.Int32(1) * kv_tile,
                            pre_stop,
                            prefix_rows,
                            fx.Int32(tile_size),
                            wave,
                            active_group0,
                            active_group1,
                            fx.Boolean(False),
                            extend,
                            extend_rows,
                            tile,
                            (prefix_tiles > 0) & (ext_stop > ext_start),
                            False,
                            True,
                        )
                        active_group0 = fx.Vector(next_masks[2])
                        active_group1 = fx.Vector(next_masks[3])
                        active_rows = fx.Int32(next_masks[4])
                        next_masks = next_masks[:2]
                    else:
                        next_masks = gather_s1_active(
                            initial_ids,
                            warmup_from_prefix.select(
                                pre_start + fx.Int32(1) * kv_tile,
                                ext_start + (fx.Int32(1) - prefix_tiles) * kv_tile,
                            ),
                            warmup_from_prefix.select(pre_stop, ext_stop),
                            active_rows,
                            fx.Int32(tile_size),
                            wave,
                            active_group0,
                            active_group1,
                            fx.Int32(1) == prefix_tiles,
                            extend,
                            extend_rows,
                            tile,
                            (prefix_tiles > 0) & (ext_stop > ext_start),
                        )
                        active_group0 = fx.Vector(next_masks[2])
                        active_group1 = fx.Vector(next_masks[3])
                        active_rows = fx.Int32(next_masks[4])
                        next_masks = next_masks[:2]
            else:
                # Main establishes tile1 even if it is entirely OOB.
                # Native tile1 warmup descriptor switching now belongs to fix_ids.
                warmup_from_prefix = fx.Int32(1) < prefix_tiles
                initial_ids = second_ids
                # Native issue_tile(1) completes its prefetched row IDs.
                # Use the typed counter API; inspect the actual emitted order.
                llvm.CallIntrinsicOp(
                    None,
                    "llvm.amdgcn.s.wait.kmcnt",
                    [fx.Int16(0).ir_value()],
                    [],
                    [],
                )
                # With more than two prefix tiles, tile1 is a complete prefix tile.
                # Its original tail/segment fix branch is provably inactive.
                if fx.Boolean(
                    llvm.intr_expect(
                        (prefix_tiles > 2).ir_value(),
                        fx.Boolean(True).ir_value(),
                    )
                ):
                    next_masks = gather_s1_active(
                        initial_ids,
                        pre_start + fx.Int32(1) * kv_tile,
                        pre_stop,
                        prefix_rows,
                        fx.Int32(tile_size),
                        wave,
                        active_group0,
                        active_group1,
                        fx.Boolean(False),
                        extend,
                        extend_rows,
                        tile,
                        (prefix_tiles > 0) & (ext_stop > ext_start),
                        False,
                        True,
                    )
                    active_group0 = fx.Vector(next_masks[2])
                    active_group1 = fx.Vector(next_masks[3])
                    active_rows = fx.Int32(next_masks[4])
                    next_masks = next_masks[:2]
                else:
                    next_masks = gather_s1_active(
                        initial_ids,
                        warmup_from_prefix.select(
                            pre_start + fx.Int32(1) * kv_tile,
                            ext_start + (fx.Int32(1) - prefix_tiles) * kv_tile,
                        ),
                        warmup_from_prefix.select(pre_stop, ext_stop),
                        active_rows,
                        fx.Int32(tile_size),
                        wave,
                        active_group0,
                        active_group1,
                        fx.Int32(1) == prefix_tiles,
                        extend,
                        extend_rows,
                        tile,
                        (prefix_tiles > 0) & (ext_stop > ext_start),
                    )
                    active_group0 = fx.Vector(next_masks[2])
                    active_group1 = fx.Vector(next_masks[3])
                    active_rows = fx.Int32(next_masks[4])
                    next_masks = next_masks[:2]
            # Bounded SMEM IDs for tile2 overlap tile0's TDM completion.
            future_ids = fx.Vector.filled(kv_tile // waves, 0, fx.Int32)
            future_ids = prefetch_s1_selected_ids(
                pre_ids,
                pre_stop,
                ext_ids,
                ext_stop,
                pre_start + fx.Int32(2) * kv_tile,
                ext_start + (fx.Int32(2) - prefix_tiles) * kv_tile,
                fx.Int32(2) < prefix_tiles,
                wave,
                True,
            )
            if fx.const_expr(kv_tile == 64):
                # Place this consumed ID vector separately from its resource.
                future_ids = reg.register_value(
                    future_ids,
                    reg.rocdl.SGPR32,
                    start_idx=48,
                )
            # Tile0 and tile1 each issued exactly two instructions per wave.
            tdm_ops.tensor_wait(kv_tile // (8 * waves))
            # Complete prior LDS reads before the next ring slot can be reused.
            fx.rocdl.s_wait_dscnt(0)
            gpu.barrier()
            keys = [
                fx.Vector(
                    _pair(
                        tile,
                        (tile_base)
                        + kv_row_offset((lane % 16 + (0) * 16 + rotation) % kv_tile)
                        + half * 8
                        + step * 32,
                        vgpr_start=512 + step * 8,
                    ).load()
                )
                for step in range_constexpr(width // 32)
            ]
            # Tile2 completes the lookahead queue even for a one-tile input.
            # Native tile2 warmup descriptor switching now belongs to fix_ids.
            warmup_from_prefix = fx.Int32(2) < prefix_tiles
            # Native compute_qk's first issue_tile(2) completes its IDs.
            # Keep the typed wait independent of actual issue-order proof.
            llvm.CallIntrinsicOp(
                None,
                "llvm.amdgcn.s.wait.kmcnt",
                [fx.Int16(0).ir_value()],
                [],
                [],
            )
            future_masks = gather_s1_active(
                future_ids,
                warmup_from_prefix.select(
                    pre_start + fx.Int32(2) * kv_tile,
                    ext_start + (fx.Int32(2) - prefix_tiles) * kv_tile,
                ),
                warmup_from_prefix.select(pre_stop, ext_stop),
                active_rows,
                fx.Int32(2 * tile_size),
                wave,
                active_group0,
                active_group1,
                fx.Int32(2) == prefix_tiles,
                extend,
                extend_rows,
                tile,
                (prefix_tiles > 0) & (ext_stop > ext_start),
                defer_hot_phase1=(kv_tile == 64),
            )
            if fx.const_expr(kv_tile == 64):
                # Retain the original phase1 descriptor, including all eight fixed row IDs.
                initial_pending_phase1 = TDMGatherDescriptor(
                    dgroup0=future_masks[5],
                    dgroup1=future_masks[6],
                    dgroup2=future_masks[7],
                    dgroup3=future_masks[8],
                )
            active_group0 = fx.Vector(future_masks[2])
            active_group1 = fx.Vector(future_masks[3])
            active_rows = fx.Int32(future_masks[4])
            future_masks = future_masks[:2]
            # The same bounded load supplies tile3 or an all-OOB successor.
            next_ids = fx.Vector.filled(kv_tile // waves, 0, fx.Int32)
            if fx.const_expr(kv_tile != 64):
                next_ids = prefetch_s1_selected_ids(
                    pre_ids,
                    pre_stop,
                    ext_ids,
                    ext_stop,
                    pre_start + fx.Int32(3) * kv_tile,
                    ext_start + (fx.Int32(3) - prefix_tiles) * kv_tile,
                    fx.Int32(3) < prefix_tiles,
                    wave,
                    True,
                )
                if fx.const_expr(kv_tile == 64):
                    # Place this consumed ID vector separately from its resource.
                    next_ids = reg.register_value(
                        next_ids,
                        reg.rocdl.SGPR32,
                        start_idx=48,
                    )
            valid_rows = masks[0]
            scores = [
                _registers(
                    fx.Vector.filled(8, 0.0, fx.Float32),
                    8,
                    fx.Float32,
                    vgpr_start=18 + destination * 8,
                )
                for destination in range_constexpr(score_blocks)
            ]
            for destination in range_constexpr(score_blocks):
                if fx.const_expr(destination + 1 < score_blocks):
                    next_keys = [None for _ in range_constexpr(width // 32)]
                for step in range_constexpr(width // 32):
                    if fx.const_expr(step == 0):
                        score_input = fx.Vector.filled(8, 0.0, fx.Float32)
                    else:
                        score_input = fx.Vector(scores[destination].load())
                    result = fx.rocdl.wmma_f32_16x16x32_bf16(
                        T.vec(8, T.f32),
                        keys[step].ir_value(),
                        queries[step].load().ir_value(),
                        score_input.ir_value(),
                        reuseA=False,
                        reuseB=False,
                    )
                    scores[destination].store(fx.Vector(result.result))
                    if fx.const_expr(kv_tile == 64 and destination == 0 and step == 0):
                        # Both original transfers use tile2; current QK reads tile0.
                        fx.rocdl.sched_barrier(0)
                        tdm_ops.tensor_load_gather(initial_pending_phase1)
                        next_ids = prefetch_s1_selected_ids(
                            pre_ids,
                            pre_stop,
                            ext_ids,
                            ext_stop,
                            pre_start + fx.Int32(3) * kv_tile,
                            ext_start + (fx.Int32(3) - prefix_tiles) * kv_tile,
                            fx.Int32(3) < prefix_tiles,
                            wave,
                            True,
                        )
                        if fx.const_expr(kv_tile == 64):
                            # Place this consumed ID vector separately from its resource.
                            next_ids = reg.register_value(
                                next_ids,
                                reg.rocdl.SGPR32,
                                start_idx=48,
                            )
                        fx.rocdl.sched_barrier(0)
                    if fx.const_expr(destination + 1 < score_blocks):
                        # Native's real successor order remains independent of the K32 chain.
                        fx.rocdl.sched_barrier(0x002 | 0x004 | 0x010 | 0x400)
                        if fx.const_expr(destination == 0):
                            successor_step = (
                                0,
                                14,
                                1,
                                2,
                                3,
                                4,
                                5,
                                6,
                                7,
                                8,
                                9,
                                10,
                                11,
                                12,
                                13,
                                15,
                            )[step]
                        else:
                            # Main's later initial destinations use natural K32 order.
                            successor_step = step
                        next_keys[successor_step] = fx.Vector(
                            _pair(
                                tile,
                                (tile_base)
                                + kv_row_offset(
                                    (lane % 16 + (destination + 1) * 16 + rotation)
                                    % kv_tile
                                )
                                + half * 8
                                + successor_step * 32,
                                vgpr_start=512
                                + ((destination + 1) % 2) * 128
                                + successor_step * 8,
                            ).load()
                        )
                        fx.rocdl.sched_barrier(0x002 | 0x004 | 0x010 | 0x400)
                if fx.const_expr(destination + 1 < score_blocks):
                    keys = next_keys
                fx.rocdl.sched_barrier(0)
            logits = []
            for destination in range_constexpr(score_blocks):
                score = fx.Vector(scores[destination].load())
                for component in range_constexpr(8):
                    logits.append(score[component])
            # Match main's uniform full-KV64 return; retain each tail predicate and value.
            if fx.Boolean(
                llvm.intr_expect(
                    (valid_rows < kv_tile).ir_value(), fx.Boolean(False).ir_value()
                )
            ):
                # Match native rel_base/rel; keep the same tail branch and values.
                relative_base = valid_rows - 1 - half * 8
                for destination in range_constexpr(score_blocks):
                    relative = relative_base - (
                        (destination * 16 + rotation) & (kv_tile - 1)
                    )
                    for component in range_constexpr(8):
                        position = destination * 8 + component
                        masked = fx.Int32(component) > relative
                        logits[position] = masked.select(
                            fx.Float32(float("-inf")), logits[position]
                        )
            fx.rocdl.sched_barrier(0)
            # The last two instructions belong to tile2, never tile1.
            tdm_ops.tensor_wait(kv_tile // (8 * waves))
            # Complete prior LDS reads before the next ring slot can be reused.
            fx.rocdl.s_wait_dscnt(0)
            gpu.barrier()
            # Keep completion before the native K/softmax scheduling region.
            fx.rocdl.sched_barrier(0)
            # Dummy tile1 is completed and zero-filled before this read too.
            # Retain the first K operand before the shared load/softmax region.
            keys = [
                fx.Vector(
                    _pair(
                        tile,
                        fx.Int32(tile_size)
                        + kv_row_offset((lane % 16 + (0) * 16 + rotation) % kv_tile)
                        + half * 8
                        + 0 * 32,
                    ).load()
                )
            ]
            fx.rocdl.sched_barrier(0)
            keys += [
                fx.Vector(
                    _pair(
                        tile,
                        fx.Int32(tile_size)
                        + kv_row_offset((lane % 16 + (0) * 16 + rotation) % kv_tile)
                        + half * 8
                        + step * 32,
                    ).load()
                )
                for step in range_constexpr(1, width // 32)
            ]
            previous = fx.Float32(results[chunks])
            maxima = logits
            for level in range_constexpr(reduce_levels):
                maxima = [
                    fx.maxnumf(maxima[2 * i], maxima[2 * i + 1])
                    for i in range_constexpr((kv_tile // 2) >> (level + 1))
                ]
            row_max = fx.maxnumf(lowest, maxima[0])
            row_max = fx.maxnumf(row_max, row_max.shuffle_xor(16, 32))
            row_max = row_max * temperature
            # A true ballot gives active lanes without a register read.
            active_lanes = fx.Int32(fx.rocdl.ballot(T.i32, fx.Boolean(True)))
            needs_rescale = (
                fx.Int32(fx.rocdl.ballot(T.i32, row_max - previous <= 8.0))
                != active_lanes
            )
            peak = needs_rescale.select(fx.maxnumf(previous, row_max), previous)
            logits = [fx.fma(value, temperature, -peak) for value in logits]
            logits = [_exp2(value) for value in logits[:16]] + logits[16:]
            current_o = results[:chunks]
            previous_total = fx.Float32(results[chunks + 1])
            if needs_rescale:
                factor = _exp2(previous - peak)
                current_o = [
                    (fx.Vector(value) * factor).ir_value() for value in current_o
                ]
                previous_total = previous_total * factor
            carried = (
                current_o
                + [peak.ir_value(), previous_total.ir_value()]
                + [value.ir_value() for value in logits]
                + [value.ir_value() for value in next_masks + future_masks]
            )
            carried += [value.ir_value() for value in keys]
            carried += [
                next_ids.ir_value(),
                active_group0.ir_value(),
                active_group1.ir_value(),
                active_rows.ir_value(),
            ]
            # Native processes complete pairs, then a separate final tile.
            for pair_index, state in range(
                fx.Int32(1), tile_count - 1, fx.Int32(2), init=carried
            ):
                tile_index = fx.Int32(pair_index)
                paired = s1_lagged_pair_tile(
                    prefix,
                    prefix_rows,
                    pre_ids,
                    pre_start,
                    pre_stop,
                    extend,
                    extend_rows,
                    ext_ids,
                    ext_start,
                    ext_stop,
                    tile,
                    prefix_tiles,
                    tile_count,
                    queries,
                    tile_index,
                    state,
                    wave,
                    lane,
                    half,
                    rotation,
                    temperature,
                    lowest,
                    466,
                    False,
                )
                tile_index = fx.Int32(pair_index) + 1
                state = paired
                paired = s1_lagged_pair_tile(
                    prefix,
                    prefix_rows,
                    pre_ids,
                    pre_start,
                    pre_stop,
                    extend,
                    extend_rows,
                    ext_ids,
                    ext_start,
                    ext_stop,
                    tile,
                    prefix_tiles,
                    tile_count,
                    queries,
                    tile_index,
                    state,
                    wave,
                    lane,
                    half,
                    rotation,
                    temperature,
                    lowest,
                    442,
                    False,
                )
                carried = yield paired
            if (tile_count > 1) & (tile_count % 2 == 0):
                tile_index = tile_count - 1
                state = carried
                carried = s1_lagged_pair_tile(
                    prefix,
                    prefix_rows,
                    pre_ids,
                    pre_start,
                    pre_stop,
                    extend,
                    extend_rows,
                    ext_ids,
                    ext_start,
                    ext_stop,
                    tile,
                    prefix_tiles,
                    tile_count,
                    queries,
                    tile_index,
                    state,
                    wave,
                    lane,
                    half,
                    rotation,
                    temperature,
                    lowest,
                    466,
                    True,
                )
            current_o = carried[:chunks]
            peak = fx.Float32(carried[chunks])
            previous_total = fx.Float32(carried[chunks + 1])
            old_logits = [
                fx.Float32(carried[chunks + 2 + i]) for i in range_constexpr(32)
            ]
            old_logits = old_logits[:16] + [_exp2(value) for value in old_logits[16:]]
            tile_base = ((tile_count - 1) % 4) * tile_size
            sums = old_logits
            for level in range_constexpr(reduce_levels):
                sums = [
                    sums[2 * i] + sums[2 * i + 1]
                    for i in range_constexpr((kv_tile // 2) >> (level + 1))
                ]
            total = sums[0] + sums[0].shuffle_xor(16, 32) + previous_total
            # Final peak/total are fixed; terminal PV does not modify them.
            # Keep the original selected expression before O accumulation.
            if fx.const_expr(has_sink):
                sink = fx.make_view(sink_ptr, fx.make_layout(runtime_heads, 1))
                # Match native's FP32 buffer load and live H * sizeof(float)
                # bound. Preserve the head index and original sink arithmetic.
                sink_buffer = fx.rocdl.make_buffer_tensor(
                    sink, num_records_bytes=fx.Int64(runtime_heads) * 4
                )
                sink_value = fx.Float32(
                    buffer_load(
                        fx.rocdl.get_buffer_rsrc(fx.get_iter(sink_buffer)),
                        head,
                        vec_width=1,
                    )
                )
                sink_peak = sink_value * log2e
                maximum = fx.maxnumf(peak, sink_peak)
                alpha = _exp2(peak - maximum)
                denominator = fx.fma(total, alpha, _exp2(sink_peak - maximum))
                inverse = _positive_unsplit_wave_quotient(alpha, denominator)
            else:
                inverse = _positive_unsplit_wave_quotient(fx.Float32(1.0), total)
            # Native's terminal P0 is consumed before P1 replaces overlapping registers.
            terminal_probability = _registers(
                fx.Vector.from_elements(
                    [p.to(fx.BFloat16) for p in old_logits[:16]],
                    fx.BFloat16,
                ),
                16,
                fx.BFloat16,
                vgpr_start=230,
            )
            accumulated = [fx.Vector(value) for value in current_o]
            # Natural V double buffers; only the successor slot is written.
            values = [
                _registers(
                    fx.Vector.filled(16, 0, fx.BFloat16),
                    16,
                    fx.BFloat16,
                    vgpr_start=768 + slot * 8,
                )
                for slot in range_constexpr(2 * 16)
            ]
            for pv_stage in range_constexpr(probability_blocks * (chunks // 16)):
                phase = pv_stage // (chunks // 16)
                group = pv_stage % (chunks // 16)
                if fx.const_expr(pv_stage == 0):
                    for part in range_constexpr(16):
                        chunk = (0) * 16 + part
                        transposed = []
                        for value_half in range_constexpr(2):
                            row = (
                                (0) * 32
                                + value_half * 16
                                + half * 8
                                + lane % 8
                                + rotation
                            ) % kv_tile
                            address = (
                                (tile_base)
                                + kv_row_offset(row)
                                + pv_column_offset(chunk, lane % 16 // 8)
                            )
                            pointer = fx.to_llvm_ptr(
                                fx.add_offset(fx.get_iter(tile), address)
                            )
                            transposed.append(
                                fx.Vector(
                                    fx.rocdl.ds_load_tr16_b128(
                                        T.vec(8, T.bf16), pointer
                                    )
                                )
                            )
                        values[part].store(
                            transposed[0].shuffle(transposed[1], list(range(16)))
                        )
                # All phase-zero WMMA consumers have finished before this real producer.
                if fx.const_expr(pv_stage == chunks // 16):
                    terminal_probability = _registers(
                        fx.Vector.from_elements(
                            [p.to(fx.BFloat16) for p in old_logits[16:32]],
                            fx.BFloat16,
                        ),
                        16,
                        fx.BFloat16,
                        vgpr_start=226,
                    )
                # Preserve each output's two terms while following native PV order.
                for scheduled_part in range_constexpr(16):
                    if fx.const_expr(group == 0 and phase == 0):
                        part = (5, 4, 3, 2, 14, 0, 15, 1, 6, 7, 8, 9, 10, 11, 12, 13)[
                            scheduled_part
                        ]
                    elif fx.const_expr(group == 0 and phase == 1):
                        part = (15, 14, 13, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)[
                            scheduled_part
                        ]
                    else:
                        part = scheduled_part
                    chunk = group * 16 + part
                    result = fx.rocdl.wmma_f32_16x16x32_bf16(
                        T.vec(8, T.f32),
                        values[(pv_stage % 2) * 16 + part].load().ir_value(),
                        terminal_probability.load().ir_value(),
                        accumulated[chunk].ir_value(),
                        reuseA=False,
                        reuseB=False,
                    )
                    accumulated[chunk] = fx.Vector(result.result)
                    if fx.const_expr(
                        pv_stage + 1 < probability_blocks * (chunks // 16)
                        or scheduled_part + 1 < 16
                    ):
                        # Genuine WMMA/DS issue pair; other instruction classes may cross.
                        fx.rocdl.sched_barrier(0x002 | 0x004 | 0x010 | 0x400)
                    if fx.const_expr(
                        pv_stage + 1 < probability_blocks * (chunks // 16)
                    ):
                        # Current output order does not change the next V fragment index.
                        value_part = scheduled_part
                        value_chunk = (
                            (pv_stage + 1) % (chunks // 16)
                        ) * 16 + value_part
                        transposed = []
                        for value_half in range_constexpr(2):
                            row = (
                                (((pv_stage + 1) // (chunks // 16))) * 32
                                + value_half * 16
                                + half * 8
                                + lane % 8
                                + rotation
                            ) % kv_tile
                            address = (
                                (tile_base)
                                + kv_row_offset(row)
                                + pv_column_offset(value_chunk, lane % 16 // 8)
                            )
                            pointer = fx.to_llvm_ptr(
                                fx.add_offset(fx.get_iter(tile), address)
                            )
                            transposed.append(
                                fx.Vector(
                                    fx.rocdl.ds_load_tr16_b128(
                                        T.vec(8, T.bf16), pointer
                                    )
                                )
                            )
                        values[((pv_stage + 1) % 2) * 16 + value_part].store(
                            transposed[0].shuffle(transposed[1], list(range(16)))
                        )
                        fx.rocdl.sched_barrier(0x002 | 0x004 | 0x010 | 0x400)
                if fx.const_expr(pv_stage + 1 < probability_blocks * (chunks // 16)):
                    fx.rocdl.sched_barrier(0)
            current_o = [value.ir_value() for value in accumulated]
            results = current_o + [peak.ir_value(), total.ir_value()]
        else:
            for source in range_constexpr(2):
                pool = (prefix, extend)[source]
                pool_rows = (prefix_rows, extend_rows)[source]
                indices = (pre_ids, ext_ids)[source]
                start, stop = (pre_start, ext_start)[source], (pre_stop, ext_stop)[
                    source
                ]
                masks = [fx.Int32(0) for _ in range_constexpr(probability_blocks)]
                gpu.barrier()
                if start < stop:
                    masks = gather(
                        pool, pool_rows, indices, start, stop, tile, fx.Int32(0), wave
                    )
                carried = results + [x.ir_value() for x in masks]
                for position, state in range(
                    start, stop, fx.Int32(kv_tile), init=carried
                ):
                    tile_base = (
                        (fx.Int32(position) - start) // kv_tile % 2
                    ) * tile_size
                    live_masks = [
                        fx.Int32(state[chunks + 2 + i])
                        for i in range_constexpr(probability_blocks)
                    ]
                    next_masks = [
                        fx.Int32(0) for _ in range_constexpr(probability_blocks)
                    ]
                    tdm_ops.tensor_wait(0)
                    gpu.barrier()
                    following = fx.Int32(position) + kv_tile
                    if following < stop:
                        next_masks = gather(
                            pool,
                            pool_rows,
                            indices,
                            following,
                            stop,
                            tile,
                            tile_size - tile_base,
                            wave,
                        )
                    # Rotate odd waves by one LDS half, as in the main template.
                    # Native masking applies to the CSR tail, not invalid row IDs.
                    scores = [
                        _registers(fx.Vector.filled(8, 0.0, fx.Float32), 8, fx.Float32)
                        for _ in range_constexpr(score_blocks)
                    ]
                    # Four independent QK accumulators are visited before returning
                    # to one destination. Each block keeps the original K32 sum
                    # order; only the independent block scheduling changes.
                    for step in range_constexpr(width // 32):
                        keys = [
                            _pair(
                                tile,
                                tile_base
                                + kv_row_offset(
                                    (lane % 16 + block * 16 + rotation) % kv_tile
                                )
                                + half * 8
                                + step * 32,
                            )
                            for block in range_constexpr(score_blocks)
                        ]
                        for block in range_constexpr(score_blocks):
                            fx.gemm(
                                atom,
                                scores[block],
                                keys[block],
                                queries[step],
                                scores[block],
                            )
                    logits = []
                    for block in range_constexpr(score_blocks):
                        score = fx.Vector(scores[block].load())
                        mask = live_masks[block // 2]
                        if fx.const_expr(kv_tile == 64):
                            mask = (wave % 2 == 0).select(
                                mask, live_masks[1 - block // 2]
                            )
                        for i in range_constexpr(8):
                            live = (
                                (mask >> ((block % 2) * 16 + half * 8 + i)) & 1
                            ) != 0
                            logits.append(live.select(score[i], lowest))
                    maxima = logits
                    for level in range_constexpr(reduce_levels):
                        maxima = [
                            fx.maxnumf(maxima[2 * i], maxima[2 * i + 1])
                            for i in range_constexpr((kv_tile // 2) >> (level + 1))
                        ]
                    previous = fx.Float32(state[chunks])
                    peak = fx.maxnumf(previous, maxima[0] * temperature)
                    peak = fx.maxnumf(peak, peak.shuffle_xor(16, 32))
                    needs_rescale = (
                        fx.Int32(fx.rocdl.ballot(T.i32, peak - previous > 8.0)) != 0
                    )
                    peak = needs_rescale.select(peak, previous)
                    accumulators = [
                        fx.Vector(state[chunk]) for chunk in range_constexpr(chunks)
                    ]
                    previous_total = fx.Float32(state[chunks + 1])
                    # The main kernel rescales only when a wave advances its max
                    # by more than eight. Avoid multiplying the complete O tile
                    # by one at every KV iteration.
                    if needs_rescale:
                        factor = _exp2(previous - peak)
                        accumulators = [value * factor for value in accumulators]
                        previous_total = previous_total * factor
                    probabilities = [
                        _exp2(fx.fma(x, temperature, -peak)) for x in logits
                    ]
                    sums = probabilities
                    for level in range_constexpr(reduce_levels):
                        sums = [
                            sums[2 * i] + sums[2 * i + 1]
                            for i in range_constexpr((kv_tile // 2) >> (level + 1))
                        ]
                    total = sums[0] + sums[0].shuffle_xor(16, 32) + previous_total
                    weights = [
                        _registers(
                            fx.Vector.from_elements(
                                [
                                    p.to(fx.BFloat16)
                                    for p in probabilities[b * 16 : (b + 1) * 16]
                                ],
                                fx.BFloat16,
                            ),
                            16,
                            fx.BFloat16,
                        )
                        for b in range_constexpr(probability_blocks)
                    ]
                    updated = []
                    for chunk in range_constexpr(chunks):
                        accum = _registers(accumulators[chunk], 8, fx.Float32)
                        for phase in range_constexpr(probability_blocks):
                            transposed = []
                            for block in range_constexpr(2):
                                row = (
                                    phase * 32
                                    + block * 16
                                    + half * 8
                                    + lane % 8
                                    + rotation
                                ) % kv_tile
                                address = (
                                    tile_base
                                    + kv_row_offset(row)
                                    + pv_column_offset(chunk, lane % 16 // 8)
                                )
                                pointer = fx.to_llvm_ptr(
                                    fx.add_offset(fx.get_iter(tile), address)
                                )
                                # No fx.copy transpose atom for this WMMA fragment
                                # exists in 0.5.5; use the supported ROCDL API.
                                transposed.append(
                                    fx.Vector(
                                        fx.rocdl.ds_load_tr16_b128(
                                            T.vec(8, T.bf16), pointer
                                        )
                                    )
                                )
                            value = _registers(
                                transposed[0].shuffle(transposed[1], list(range(16))),
                                16,
                                fx.BFloat16,
                            )
                            fx.gemm(atom, accum, value, weights[phase], accum)
                        updated.append(accum.load().ir_value())
                    carried = (
                        yield updated
                        + [peak.ir_value(), total.ir_value()]
                        + [x.ir_value() for x in next_masks]
                    )
                results = carried[: chunks + 2]

        total, peak = fx.Float32(results[chunks + 1]), fx.Float32(results[chunks])
        if fx.const_expr(split_output):
            inverse = _positive_reciprocal(total)
            record = (fx.Int64(token) * num_splits + split) * runtime_heads + head
            partial_o = fx.make_view(
                partial_o_ptr,
                fx.make_layout(
                    fx.Int64(tokens) * num_splits * runtime_heads * width, 1
                ),
            )
            partial_max = fx.make_view(
                partial_max_ptr,
                fx.make_layout(fx.Int64(tokens) * num_splits * runtime_heads, 1),
            )
            partial_sum = fx.make_view(
                partial_sum_ptr,
                fx.make_layout(fx.Int64(tokens) * num_splits * runtime_heads, 1),
            )
            if fx.const_expr(tdm_partial_output):
                partial_pitch = width + 4
                partial_scratch = wave * 16 * partial_pitch * 2
                first_record = (
                    (fx.Int64(token) * num_splits + split) * runtime_heads
                    + head_origin
                    + wave * 16
                )
                tdm_ops.tensor_wait(0)
                # The entire WG completes its KV readers before reusing LDS.
                gpu.barrier()
                for chunk in range_constexpr(chunks):
                    normalized = fx.Vector(results[chunk]) * inverse
                    fx.add_offset(
                        fx.get_iter(tile),
                        partial_scratch
                        + (lane % 16) * partial_pitch * 2
                        + half * 16
                        + chunk * 32,
                    ).store(normalized.bitcast(fx.BFloat16))
                # Stock 0.5.5 has no fx DS-store completion primitive. Its
                # typed ROCDL wait completes this wave's private output rows.
                fx.rocdl.s_wait_dscnt(0)
                tdm_ops.tensor_store_2d(
                    _qo_descriptor(
                        partial_o,
                        first_record * width,
                        tile,
                        partial_scratch,
                        fx.Int32(width),
                        tile_width=partial_pitch,
                        data_log2=2,
                    )
                )
                tdm_ops.tensor_wait(0)
            else:
                for chunk in range_constexpr(chunks):
                    fx.add_offset(
                        fx.get_iter(partial_o), record * width + half * 8 + chunk * 16
                    ).store(fx.Vector(results[chunk]) * inverse)
            if half == 0:
                partial_max[record] = (total > 0.0).select(
                    peak * fx.Float32(0.69314718056), lowest
                )
                partial_sum[record] = total
        else:
            output = fx.make_view(
                output_ptr, fx.make_layout(fx.Int64(tokens) * qo_n, 1)
            )
            output_scratch = wave * qo_wave_stride
            # Complete the native FP32 output-normalization phase before
            # the unchanged BF16 conversion and LDS store groups.
            if fx.const_expr(kv_tile == 64):
                # Pin real normalized values to the existing native accumulator
                # fragment map. Every value is consumed by the original store.
                output_vgprs = (
                    162,
                    170,
                    178,
                    186,
                    258,
                    266,
                    274,
                    282,
                    194,
                    202,
                    210,
                    218,
                    130,
                    138,
                    146,
                    154,
                    98,
                    106,
                    114,
                    122,
                    34,
                    42,
                    50,
                    58,
                    2,
                    10,
                    18,
                    26,
                    66,
                    74,
                    82,
                    90,
                )
                normalized_output = [
                    reg.register_value(
                        fx.Vector(results[chunk]) * inverse,
                        reg.rocdl.VGPR32,
                        start_idx=output_vgprs[chunk],
                    )
                    for chunk in range_constexpr(chunks)
                ]
            else:
                normalized_output = [
                    fx.Vector(results[chunk]) * inverse
                    for chunk in range_constexpr(chunks)
                ]
            # Close all terminal work before the original publication WG wait.
            fx.rocdl.sched_barrier(0)
            tdm_ops.tensor_wait(0)
            gpu.barrier()
            # Keep output arithmetic/stores in their own compiler region.
            fx.rocdl.sched_barrier(0)
            # Stage complete rows before the native-style 2D output transfer.
            # Query registers are already live; exact query/output alias holds.
            for chunk in range_constexpr(chunks):
                fx.add_offset(
                    fx.get_iter(tile),
                    output_scratch
                    + (lane % 16) * pitch
                    + pv_column_offset(chunk, half),
                ).store(normalized_output[chunk].to(fx.BFloat16))
            # Only this wave consumes its completed LDS output rows.
            fx.rocdl.s_wait_dscnt(0)
            tdm_ops.tensor_store_2d(
                _qo_descriptor(
                    output,
                    qo_offset,
                    tile,
                    output_scratch,
                    qo_h,
                    tile_width=pitch,
                    tensor_rows=qo_tensor_rows,
                    tensor_outer_stride=qo_outer_stride,
                ),
                cache_policy=16,
            )
            tdm_ops.tensor_wait(0)

    @flyc.kernel(known_block_size=(128, 1, 1))
    def sparse_mla_main112_api(arguments: MainPrimaryArguments):
        (
            query,
            prefix,
            extend,
            sink,
            output,
            prefix_ptr,
            prefix_ids,
            extend_ptr,
            extend_ids,
            tokens,
            runtime_heads,
            runtime_width,
            prefix_rows,
            extend_rows,
            qo_n,
            qo_h,
            kv_stride,
            scale,
        ) = arguments.values()
        (
            query_tile,
            query_fragments,
            pre_start,
            pre_stop,
            ext_start,
            ext_stop,
            second_ids,
            active_group0,
            active_group1,
            active_rows,
            mask0,
            mask1,
            next_mask0,
            next_mask1,
        ) = prepare_s1_query(
            query,
            tokens,
            runtime_heads,
            qo_n,
            qo_h,
            prefix_ptr,
            extend_ptr,
            prefix,
            extend,
            prefix_ids,
            extend_ids,
            prefix_rows,
            extend_rows,
            kv_stride,
        )
        if (pre_start < pre_stop) | (ext_start < ext_stop):
            attention(
                query,
                prefix,
                extend,
                sink,
                output,
                prefix_ptr,
                prefix_ids,
                extend_ptr,
                extend_ids,
                tokens,
                runtime_heads,
                runtime_width,
                prefix_rows,
                extend_rows,
                qo_n,
                qo_h,
                kv_stride,
                scale,
                query,
                query,
                query,
                fx.Int32(1),
                pre_start,
                pre_stop,
                ext_start,
                ext_stop,
                True,
                query_tile,
                query_fragments,
                (
                    second_ids,
                    active_group0,
                    active_group1,
                    active_rows,
                    mask0,
                    mask1,
                    next_mask0,
                    next_mask1,
                ),
            )
        else:
            publish_empty(
                output,
                query,
                query,
                query,
                tokens,
                runtime_heads,
                qo_n,
                qo_h,
                fx.Int32(1),
            )

    @flyc.kernel(known_block_size=(128 // split_head_groups, 1, 1))
    def sparse_mla_main144_api(arguments: MainSplitArguments):
        (
            query,
            prefix,
            extend,
            sink,
            output,
            prefix_ptr,
            prefix_ids,
            extend_ptr,
            extend_ids,
            tokens,
            runtime_heads,
            runtime_width,
            prefix_rows,
            extend_rows,
            qo_n,
            qo_h,
            kv_stride,
            scale,
        ) = arguments.base().values()
        partial_o, partial_max, partial_sum, num_splits = arguments.split_values()
        pre_start, pre_stop, ext_start, ext_stop = source_ranges(
            prefix_ptr, extend_ptr, tokens, num_splits
        )
        if (pre_start < pre_stop) | (ext_start < ext_stop):
            attention(
                query,
                prefix,
                extend,
                sink,
                output,
                prefix_ptr,
                prefix_ids,
                extend_ptr,
                extend_ids,
                tokens,
                runtime_heads,
                runtime_width,
                prefix_rows,
                extend_rows,
                qo_n,
                qo_h,
                kv_stride,
                scale,
                partial_o,
                partial_max,
                partial_sum,
                num_splits,
                pre_start,
                pre_stop,
                ext_start,
                ext_stop,
            )
        else:
            publish_empty(
                output,
                partial_o,
                partial_max,
                partial_sum,
                tokens,
                runtime_heads,
                qo_n,
                qo_h,
                num_splits,
            )

    return sparse_mla_main144_api if split_output else sparse_mla_main112_api
