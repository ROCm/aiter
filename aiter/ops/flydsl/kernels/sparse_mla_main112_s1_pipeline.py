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
from flydsl.expr import gpu, range_constexpr
from flydsl.expr.rocdl import tdm_ops
from flydsl.expr.rocdl.experimental import sched_vgpr as _sched_vgpr
from flydsl.expr.typing import T

from .buffer_ops import buffer_load
from .mega_moe_gfx1250.tdm_gather_shim import make_tensor_gather_descriptor
from .mega_moe_gfx1250.tdm_prims import tdm_group0
from .sparse_mla_primary_args import MainPrimaryArguments, MainSplitArguments


def _registers(value, count, dtype):
    result = fx.make_rmem_tensor(count, dtype)
    result.store(value)
    return result


def _pin_bf16_operand(value, regnum):
    # Main pins one 256-bit BF16 operand as eight dwords, avoiding 16-bit moves.
    words = value.bitcast(fx.Int32)
    pinned = fx.Vector(_sched_vgpr(words.ir_value(), regnum=regnum, soft=False))
    return pinned.bitcast(fx.BFloat16)


def _pack_bf16_probability_pairs(
    values,
    regnum,
    producer_regnums=None,
    pair_order=tuple(range(8)),
    ds_pair_schedule=False,
):
    # Preserve adjacent pairs and output indices while requesting main's order.
    # The compiler barrier allows DS/WMMA/SALU to cross, not VALU conversions.
    # It is a scheduling intrinsic, not a hardware completion wait.
    pinned = [None] * 8
    for position, index in enumerate(pair_order):
        pair = [
            (
                values[index * 2 + element]
                if (
                    producer_regnums is None
                    or producer_regnums[index * 2 + element] is None
                )
                else _pin_f32_probability(
                    values[index * 2 + element], producer_regnums[index * 2 + element]
                )
            ).to(fx.BFloat16)
            for element in range(2)
        ]
        word = fx.Vector.from_elements(pair, fx.BFloat16).bitcast(fx.Int32)[0]
        pinned[index] = fx.Int32(
            _sched_vgpr(word.ir_value(), regnum=regnum + index, soft=False)
        )
        fx.rocdl.sched_barrier(0x08C)
        if ds_pair_schedule and position % 2 == 1:
            # Request two conversion-class VALU operations followed by two DS.
            # Use QK/PV's existing ID zero for the principal conversion/DS groups.
            fx.rocdl.sched_group_barrier(0x402, 2, 0)
            fx.rocdl.sched_group_barrier(0x080, 2, 0)
    # Reestablish the complete eight-dword window at its vector consumer.
    return _pin_bf16_operand(
        fx.Vector.from_elements(pinned, fx.Int32).bitcast(fx.BFloat16), regnum
    )


def _pin_f32_operand(value, regnum):
    # Preserve all FP32 bits while requesting the observed eight-dword window.
    words = value.bitcast(fx.Int32)
    pinned = fx.Vector(_sched_vgpr(words.ir_value(), regnum=regnum, soft=False))
    return pinned.bitcast(fx.Float32)


def _pin_f32_probability(value, regnum):
    # This scalar identity keeps every FP32 bit and requests the main producer.
    words = value.bitcast(fx.Int32)
    pinned = fx.Int32(_sched_vgpr(words.ir_value(), regnum=regnum, soft=False))
    return pinned.bitcast(fx.Float32)


def _pair(tensor, offset, regnum=None):
    first = fx.add_offset(fx.get_iter(tensor), offset).load(T.vec(8, T.bf16))
    second = fx.add_offset(fx.get_iter(tensor), offset + 16).load(T.vec(8, T.bf16))
    value = first.shuffle(second, list(range(16)))
    if regnum is not None:
        value = _pin_bf16_operand(value, regnum)
    return _registers(value, 16, fx.BFloat16)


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
    tensor, offset, tile, lds_offset, stride, padded=False, tile_width=512, data_log2=1
):
    """The native 16-head/D512 2D transfer through the supported TDM API.

    Query scratch uses the same 512+8 pitch as native QK loads. Stores
    use a 520-element tile against tensor_dim0=512, dropping the overhang
    owns sixteen complete rows. The global row stride remains a live argument.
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
            fx.Int32(16 << 16),
            fx.Int32(tile_width << 16),
            fx.Int32(16),
            fx.Int32(stride),
            fx.Int32(16 << 16),
            fx.Int32(0),
        ],
        fx.Int32,
    ).ir_value()
    return tdm_ops.TDMDescriptor2D(group0, group1)


@cache
def build_primary_api(
    device,
    split_output,
    has_sink=True,
    kv_tile=64,
    split_head_groups=1,
    tdm_partial_output=False,
    s1_tail_fastpath=False,
    s1_qk_pair_preload=False,
    s1_ring_slots=2,
    s1_gather_ahead2=False,
    s1_qk_n16_major=False,
    s1_pv_next_preload=False,
    s1_lagged_pipeline=False,
):
    """Build a shared computation template with distinct complete GPU ABIs."""
    if kv_tile not in (32, 64):
        raise ValueError("The primary template supports KV32 or KV64")
    if split_head_groups not in (1, 2):
        raise ValueError("The split primary supports one or two disjoint head groups")
    if s1_gather_ahead2 and s1_ring_slots != 4:
        raise ValueError("Two-tile lookahead requires four independent KV slots")
    if s1_ring_slots not in (2, 4):
        raise ValueError("The S1 ring supports two or four KV slots")
    width, heads, waves = 512, 64, (4 // split_head_groups if split_output else 4)
    group_heads = heads // split_head_groups
    pitch = width + 8
    # The paired S1 pipeline uses the actual native half-major LDS geometry.
    # Independent raw/split factories retain their previous geometry.
    # These are compile-time choices, with no added GPU ABI parameter.
    segment_rows = kv_tile // 2
    # The S1 half-major layout exchanges only the slot/row-half axes.
    # Split retains its independently validated native-style geometry.
    tile_size = segment_rows * pitch
    segment_stride = (
        (160 * 1024) // 2
        if (split_output or s1_lagged_pipeline)
        else s1_ring_slots * tile_size
    )
    qo_wave_stride = (
        (64 * 1024) // 2 if (split_output or s1_lagged_pipeline) else 16 * pitch
    )
    elements = (
        max(segment_stride + 2 * tile_size, (waves - 1) * qo_wave_stride + 16 * pitch)
        if split_output
        else (
            max(segment_stride + s1_ring_slots * tile_size, waves * qo_wave_stride)
            if s1_lagged_pipeline
            else 2 * s1_ring_slots * tile_size
        )
    )

    def kv_row_offset(row):
        return (row // segment_rows) * segment_stride + (row % segment_rows) * pitch

    chunks = width // 16
    score_blocks = kv_tile // 16
    probability_blocks = kv_tile // 32
    reduce_levels = (kv_tile // 2).bit_length() - 1

    def s1_pv_values(tile, tile_base, lane, half, rotation, stage):
        phase = stage // (chunks // 4)
        group = stage % (chunks // 4)
        values = []
        for part in range(4):
            chunk = group * 4 + part
            transposed = []
            for block in range(2):
                row = (
                    phase * 32 + block * 16 + half * 8 + lane % 8 + rotation
                ) % kv_tile
                address = (
                    tile_base + kv_row_offset(row) + chunk * 16 + (lane % 16 // 8) * 8
                )
                pointer = fx.to_llvm_ptr(fx.add_offset(fx.get_iter(tile), address))
                transposed.append(
                    fx.Vector(fx.rocdl.ds_load_tr16_b128(T.vec(8, T.bf16), pointer))
                )
            values.append(transposed[0].shuffle(transposed[1], list(range(16))))
        return values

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
            tdm_ops.tensor_load_gather(
                descriptor,
                cache_policy=0 if (split_output or s1_lagged_pipeline) else 2,
            )
        return masks

    @flyc.jit
    def prefetch_s1_ids(ids_resource, position, wave):
        wave_offset = fx.Int32(
            fx.rocdl.readfirstlane(
                T.i32, (position + wave * (kv_tile // waves)).ir_value()
            )
        )
        # Preserve the independent raw and split factories exactly.
        if fx.const_expr(s1_lagged_pipeline and not split_output):
            # Decode the same stride-zero resource produced by make_buffer_tensor.
            # An interior window can use a typed constant-space volatile load.
            # A boundary window retains the original per-DWORD hardware OOB rule.
            i128 = ir.IntegerType.get_signless(128)
            bits = llvm.ptrtoint(i128, ids_resource)
            base = fx.Int64(llvm.trunc(T.i64, bits, llvm.IntegerOverflowFlags(0)))
            upper = llvm.lshr(bits, llvm.zext(i128, fx.Int64(64).ir_value()))
            bound_bytes = fx.Int32(
                llvm.trunc(T.i32, upper, llvm.IntegerOverflowFlags(0))
            )
            loaded = fx.Vector.filled(kv_tile // waves, 0, fx.Int32)
            if (wave_offset >= 0) & (
                wave_offset + kv_tile // waves <= bound_bytes // 4
            ):
                pointer = llvm.inttoptr(
                    ir.Type.parse("!llvm.ptr<4>"),
                    (base + fx.Int64(wave_offset) * 4).ir_value(),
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
                loaded = fx.Vector(
                    buffer_load(
                        ids_resource,
                        wave_offset,
                        vec_width=kv_tile // waves,
                        is_scalar=True,
                    )
                )
        else:
            loaded = fx.Vector(
                buffer_load(
                    ids_resource,
                    wave_offset,
                    vec_width=kv_tile // waves,
                    is_scalar=True,
                )
            )
        return loaded

    @flyc.jit
    def prefetch_s1_segment_ids(
        pre_resource,
        ext_resource,
        tile_index,
        prefix_tiles,
        pre_start,
        ext_start,
        wave,
        pre_pointer,
        ext_pointer,
        pre_stop,
        ext_stop,
    ):
        # == main_opus_primary.hpp:load_row_ids. Select the same segment.
        # Keep its buffer resource for the original partial-window OOB path.
        in_prefix = tile_index < prefix_tiles
        selected_resource = llvm.select(
            in_prefix.ir_value(), pre_resource, ext_resource
        )
        selected_position = in_prefix.select(
            pre_start + tile_index * kv_tile,
            ext_start + (tile_index - prefix_tiles) * kv_tile,
        )
        if fx.const_expr(s1_lagged_pipeline and not split_output):
            # make_buffer_tensor uses stride zero and the low 32 bits of
            # Int64(stop)*4 for this resource's byte bound. Preserve those
            # signed bits and the same complete-window guard as r133.
            selected_pointer = llvm.select(
                in_prefix.ir_value(),
                fx.to_llvm_ptr(pre_pointer),
                fx.to_llvm_ptr(ext_pointer),
            )
            stop = in_prefix.select(pre_stop, ext_stop)
            bound_bytes = fx.Int32(
                llvm.trunc(
                    T.i32, (fx.Int64(stop) * 4).ir_value(), llvm.IntegerOverflowFlags(0)
                )
            )
            wave_offset = fx.Int32(
                fx.rocdl.readfirstlane(
                    T.i32, (selected_position + wave * (kv_tile // waves)).ir_value()
                )
            )
            loaded = fx.Vector.filled(kv_tile // waves, 0, fx.Int32)
            if (wave_offset >= 0) & (
                wave_offset + kv_tile // waves <= bound_bytes // 4
            ):
                base = fx.Int64(llvm.ptrtoint(T.i64, selected_pointer))
                pointer = llvm.inttoptr(
                    ir.Type.parse("!llvm.ptr<4>"),
                    (base + fx.Int64(wave_offset) * 4).ir_value(),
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
                loaded = fx.Vector(
                    buffer_load(
                        selected_resource,
                        wave_offset,
                        vec_width=kv_tile // waves,
                        is_scalar=True,
                    )
                )
            return loaded
        else:
            # Preserve independent raw/split memory behavior exactly.
            return prefetch_s1_ids(selected_resource, selected_position, wave)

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
            tdm_ops.tensor_load_gather(
                descriptor,
                cache_policy=0 if (split_output or s1_lagged_pipeline) else 2,
            )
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
        if fx.const_expr(s1_lagged_pipeline and not split_output):
            # == main_opus_primary.hpp:615-618. The block-uniform CSR pairs
            # use typed global-space loads; natural ISA must verify VMEM.
            # token is block_id.x in the exact N-block main112 launch. Thus
            # token and token+1 are both within the original N+1 CSR arrays.
            # Two typed global vector loads preserve every int32 bit. Their
            # original readfirstlane consumers and all completion remain.
            # == CDNA5 ISA 15.14: same column in the opposite 16-lane row.
            # The complete wave32 is active at this entry. Identity selectors
            # are {src2,src1}; perm(token+column)-column preserves token.
            # Use stock ROCDL VALU permutation, keeping the VGPR32 request.
            csr_lane = fx.Int32(gpu.thread_id("x")) % 16
            csr_lane_token = token + csr_lane
            csr_permuted_token = fx.Int32(
                fx.rocdl.permlanex16(
                    T.i32,
                    csr_lane_token.ir_value(),
                    csr_lane_token.ir_value(),
                    fx.Int32(0x76543210).ir_value(),
                    fx.Int32(-19088744).ir_value(),
                    fi=False,
                    bound_control=True,
                )
            )
            csr_uniform_token = csr_permuted_token - csr_lane
            csr_token = fx.Int32(
                _sched_vgpr(csr_uniform_token.ir_value(), regnum=32, soft=False)
            )
            pair_type = ir.VectorType.get([2], ir.IntegerType.get_signless(32))
            pre_address = fx.to_llvm_ptr(fx.add_offset(pre_indptr, csr_token))
            pre_address = llvm.inttoptr(
                ir.Type.parse("!llvm.ptr<1>"), llvm.ptrtoint(T.i64, pre_address)
            )
            ext_address = fx.to_llvm_ptr(fx.add_offset(ext_indptr, csr_token))
            ext_address = llvm.inttoptr(
                ir.Type.parse("!llvm.ptr<1>"), llvm.ptrtoint(T.i64, ext_address)
            )
            pre_pair = fx.Vector(
                llvm.LoadOp(pair_type, pre_address, alignment=4, volatile_=False).res
            )
            ext_pair = fx.Vector(
                llvm.LoadOp(pair_type, ext_address, alignment=4, volatile_=False).res
            )
            pre_begin = fx.Int32(fx.rocdl.readfirstlane(T.i32, pre_pair[0].ir_value()))
            pre_stop = fx.Int32(fx.rocdl.readfirstlane(T.i32, pre_pair[1].ir_value()))
            ext_begin = fx.Int32(fx.rocdl.readfirstlane(T.i32, ext_pair[0].ir_value()))
            ext_stop = fx.Int32(fx.rocdl.readfirstlane(T.i32, ext_pair[1].ir_value()))
            pre_length, ext_length = pre_stop - pre_begin, ext_stop - ext_begin
            pre_start, ext_start = pre_begin, ext_begin
        else:
            pre_pointers = fx.make_view(pre_indptr, fx.make_layout(tokens + 1, 1))
            ext_pointers = fx.make_view(ext_indptr, fx.make_layout(tokens + 1, 1))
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

    def pipeline_advance_offset(offset):
        # Native QK/PV pointers advance by a byte delta at each tile boundary.
        # Keep the scalar carry in byte units; typed LDS views use halfwords.
        following = offset + fx.Int32(tile_size * 2)
        return (following == fx.Int32(s1_ring_slots * tile_size * 2)).select(
            fx.Int32(0), following
        )

    def pipeline_first_k(tile, tile_base, lane, rotation):
        # Main load_k(0) covers N16 at all sixteen K32 slices of D512.
        fragments = [
            fx.Vector(
                _pair(
                    tile,
                    tile_base
                    + kv_row_offset((lane % 16 + rotation) % kv_tile)
                    + (lane // 16) * 8
                    + step * 32,
                    regnum=512 + step * 8,
                ).load()
            )
            for step in range(width // 32)
        ]
        # Carry vector SSA values; no register-memory pointer crosses a loop.
        return fx.Vector.from_elements(
            [
                fragments[step][element]
                for step in range(width // 32)
                for element in range(16)
            ],
            fx.BFloat16,
        )

    def pipeline_k(tile, tile_base, lane, rotation, block):
        keys = []
        for step in range(width // 32):
            keys.append(
                _registers(
                    fx.Vector(
                        _pair(
                            tile,
                            tile_base
                            + kv_row_offset(
                                (lane % 16 + block * 16 + rotation) % kv_tile
                            )
                            + (lane // 16) * 8
                            + step * 32,
                            regnum=512 + (block % 2) * 128 + step * 8,
                        ).load()
                    ),
                    16,
                    fx.BFloat16,
                )
            )
            # Bound K DS issue order by small groups, without a hardware wait.
            if (step + 1) % 4 == 0:
                fx.rocdl.sched_barrier(0x40E)
        return keys

    def pipeline_v(tile, tile_base, lane, rotation, phase, group):
        values = []
        for part in range(4):
            chunk = group * 4 + part
            transposed = []
            for block in range(2):
                row = (
                    phase * 32 + block * 16 + (lane // 16) * 8 + lane % 8 + rotation
                ) % kv_tile
                address = (
                    tile_base
                    + kv_row_offset(row)
                    + (chunk // 8) * 128
                    + (chunk % 8) * 8
                    + (lane % 16 // 8) * 64
                )
                pointer = fx.to_llvm_ptr(fx.add_offset(fx.get_iter(tile), address))
                transposed.append(
                    fx.Vector(fx.rocdl.ds_load_tr16_b128(T.vec(8, T.bf16), pointer))
                )
                # Keep the two reads in the same order as the main operand.
                # VALU/SALU/WMMA/TRANS may cross; DS may not. No hardware wait.
                fx.rocdl.sched_barrier(0x40E)
            values.append(transposed[0].shuffle(transposed[1], list(range(16))))
        return values

    def pipeline_v_stage(tile, tile_base, lane, rotation, phase, stage):
        # Native GEMM1_STAGE_N=2: each stage contains four D64 quartets.
        values = [
            value
            for quartet in range(4)
            for value in pipeline_v(
                tile, tile_base, lane, rotation, phase, stage * 4 + quartet
            )
        ]
        # Match main tr_load_v: carry the typed operands into the existing
        # interleave region. LLVM derives each consumer's DS completion wait
        # from the actual load sequence; do not guess a partial wait count.
        # Slot-reuse, tensor and output completion boundaries are unchanged.
        return [
            _pin_bf16_operand(value, 768 + (stage % 2) * 128 + i * 8)
            for i, value in enumerate(values)
        ]

    def pipeline_qk_interleave():
        # Main K_OP_READS=32 and GEMM0_E_K=16: one DS, then sixteen
        # WMMA/VALU_TRANS/two-DS groups in the same scheduling region.
        fx.rocdl.sched_group_barrier(0x080, 1, 0)
        for schedule_group in range(16):
            fx.rocdl.sched_group_barrier(0x008, 1, 0)
            fx.rocdl.sched_group_barrier(0x402, 2, 0)
            fx.rocdl.sched_group_barrier(0x080, 2, 0)

    def pipeline_pv_interleave():
        # Native V_OP_READS=32 and GEMM1_E_N*GEMM1_E_K=16, with two
        # VALU_TRANS slots per WMMA, use the same stock scheduling groups.
        pipeline_qk_interleave()

    def pipeline_pv_nextbank_interleave():
        # Match the observed main lookahead seed, using compiler groups only.
        # The 32 actual DS reads and all completion dependencies are unchanged.
        next_bank_ds_budgets = (2, 2, 2, 2, 2, 2, 2, 2, 1, 2, 2, 2, 0, 0, 0, 0)
        fx.rocdl.sched_group_barrier(0x080, 9, 0)
        for schedule_group in range(16):
            fx.rocdl.sched_group_barrier(0x008, 1, 0)
            fx.rocdl.sched_group_barrier(0x402, 2, 0)
            if next_bank_ds_budgets[schedule_group]:
                fx.rocdl.sched_group_barrier(
                    0x080, next_bank_ds_budgets[schedule_group], 0
                )

    def pipeline_pv_thirdbank_zero_seed():
        # Eight reads can already precede the third-stage WMMA groups.
        # Add no DS seed here; retain all actual loads and completion waits.
        for schedule_group in range(16):
            fx.rocdl.sched_group_barrier(0x008, 1, 0)
            fx.rocdl.sched_group_barrier(0x402, 2, 0)
            fx.rocdl.sched_group_barrier(0x080, 2, 0)

    output_pin_regs = (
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

    normalization_writeback_regs = (
        (
            292,
            293,
            294,
            295,
            296,
            297,
            298,
            299,
            300,
            301,
            302,
            303,
            304,
            305,
            306,
            307,
            308,
            309,
            310,
            311,
            312,
            313,
            314,
            315,
            316,
            317,
            318,
            319,
            320,
            321,
            322,
            323,
        ),
        (
            226,
            227,
            228,
            229,
            230,
            231,
            232,
            233,
            292,
            293,
            294,
            295,
            296,
            297,
            298,
            299,
            300,
            301,
            302,
            303,
            304,
            305,
            306,
            307,
            308,
            309,
            310,
            311,
            312,
            313,
            314,
            315,
        ),
    )
    score_pin_regs = ((292, 300, 308, 316), (226, 292, 300, 308))
    probability_pair_orders = (
        (2, 1, 0, 7, 6, 5, 4, 3),
        (7, 6, 5, 4, 3, 2, 1, 0),
        (2, 1, 0, 7, 6, 5, 4, 3),
        (7, 6, 5, 4, 3, 2, 1, 0),
    )
    probability_producer_regs = (
        (
            254,
            438,
            439,
            255,
            None,
            None,
            None,
            None,
            228,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        ),
        (
            232,
            233,
            456,
            457,
            454,
            455,
            452,
            453,
            450,
            451,
            448,
            449,
            446,
            447,
            444,
            445,
        ),
        (
            441,
            442,
            443,
            444,
            445,
            447,
            446,
            448,
            449,
            450,
            451,
            452,
            453,
            454,
            455,
            456,
        ),
        (
            252,
            254,
            255,
            323,
            324,
            325,
            438,
            316,
            439,
            317,
            318,
            319,
            320,
            321,
            322,
            235,
        ),
    )

    def pipeline_qk(
        tile,
        tile_base,
        queries,
        lane,
        rotation,
        previous=None,
        previous_tile_base=None,
        first_key=None,
        score_regnums=None,
        defer_probability_packing=False,
        probability_producer_regnums=None,
        probability_pair_order=None,
    ):
        # Each N16 stage owns one FP32 score fragment and visits K32 in order.
        # Match main: finish this N16 WMMA stage, materialize the next K,
        # then execute the predecessor softmax step. K32 order is unchanged.
        scores = [
            _registers(fx.Vector.filled(8, 0.0, fx.Float32), 8, fx.Float32)
            for _ in range(score_blocks)
        ]
        current_keys = [
            (
                _registers(
                    fx.Vector.from_elements(
                        [first_key[step * 16 + element] for element in range(16)],
                        fx.BFloat16,
                    ),
                    16,
                    fx.BFloat16,
                )
                if first_key is not None
                else _pair(
                    tile,
                    tile_base
                    + kv_row_offset((lane % 16 + rotation) % kv_tile)
                    + (lane // 16) * 8
                    + step * 32,
                )
            )
            for step in range(width // 32)
        ]
        probabilities = list(previous) if previous is not None else []
        previous_sum = fx.Float32(0.0)
        packed = []
        first_values = []
        for block in range(score_blocks):
            for step in range(width // 32):
                # Reestablish main's K window at the consumer after loop SSA carries.
                key_operand = _pin_bf16_operand(
                    fx.Vector(current_keys[step].load()),
                    512 + (block % 2) * 128 + step * 8,
                )
                result = fx.rocdl.wmma_f32_16x16x32_bf16(
                    T.vec(8, T.f32),
                    key_operand.ir_value(),
                    queries[step].load().ir_value(),
                    scores[block].load().ir_value(),
                    reuseA=False,
                    reuseB=False,
                )
                score_result = fx.Vector(result.result)
                if score_regnums is not None:
                    score_result = _pin_f32_operand(score_result, score_regnums[block])
                scores[block].store(score_result)
            following_keys = (
                pipeline_k(tile, tile_base, lane, rotation, block + 1)
                if block + 1 < score_blocks
                else []
            )
            if previous is not None:
                if block == 0:
                    probabilities = probabilities[:16] + [
                        _exp2(value) for value in probabilities[16:]
                    ]
                elif block == 1:
                    sums = probabilities
                    for level in range(reduce_levels):
                        sums = [
                            sums[2 * i] + sums[2 * i + 1]
                            for i in range((kv_tile // 2) >> (level + 1))
                        ]
                    previous_sum = sums[0] + sums[0].shuffle_xor(16, 32)
                elif block == 2:
                    if defer_probability_packing:
                        # Main packs the first P half during this QK softmax
                        # block. The second half stays FP32 until its own PV
                        # phase; only one BF16 P window is live at a time.
                        first_p = _pack_bf16_probability_pairs(
                            probabilities[:16],
                            466,
                            probability_producer_regnums,
                            probability_pair_order,
                            ds_pair_schedule=True,
                        )
                        packed = [
                            first_p,
                            fx.Vector.from_elements(probabilities[16:], fx.Float32),
                        ]
                    else:
                        packed = [
                            _pin_bf16_operand(
                                fx.Vector.from_elements(
                                    [
                                        x.to(fx.BFloat16)
                                        for x in probabilities[p * 16 : (p + 1) * 16]
                                    ],
                                    fx.BFloat16,
                                ),
                                (466, 442)[p],
                            )
                            for p in range(probability_blocks)
                        ]
                elif block == 3:
                    first_values = pipeline_v_stage(
                        tile, previous_tile_base, lane, rotation, 0, 0
                    )
            if block + 1 < score_blocks or (previous is not None and block == 3):
                pipeline_qk_interleave()
            # Restore main's full compiler boundary after QK block two.
            # Keep the existing PV-entry region open; hardware waits are unchanged.
            if not (previous is not None and defer_probability_packing and block == 3):
                fx.rocdl.sched_barrier(0)
            current_keys = following_keys
        return (
            [fx.Vector(value.load()) for value in scores],
            packed,
            previous_sum,
            first_values,
        )

    def pipeline_logits(scores, mask_count, lane, rotation):
        # Native attn_mask_oob_score first forms one relative bound per N16
        # stage, then compares the immediate element index against that bound.
        # mask_count already subtracts the current segment's KV64 tile offset.
        # Preserve signed comparisons, the rotated row ownership and -inf.
        relative_base = mask_count - fx.Int32(1) - (lane // 16) * 8
        logits = []
        for block in range(score_blocks):
            relative = relative_base - ((block * 16 + rotation) & (kv_tile - 1))
            for i in range(8):
                logits.append(
                    (fx.Int32(i) > relative).select(
                        fx.Float32(float("-inf")), scores[block][i]
                    )
                )
        return logits

    def pipeline_peak(logits, previous_max, temperature):
        maxima = logits
        for level in range(reduce_levels):
            maxima = [
                fx.maxnumf(maxima[2 * i], maxima[2 * i + 1])
                for i in range((kv_tile // 2) >> (level + 1))
            ]
        # Match main attn_row_max before applying temperature_scale.
        row_max = fx.maxnumf(fx.Float32(-3.4028234663852886e38), maxima[0])
        row_max = fx.maxnumf(row_max, row_max.shuffle_xor(16, 32))
        row_max = row_max * temperature
        # ballot(true) equals the current EXEC_LO on wave32.  Keep the
        # native <= predicate, including its behavior for unordered values.
        active_mask = fx.Int32(fx.rocdl.ballot(T.i32, fx.Int32(1) == fx.Int32(1)))
        below_mask = fx.Int32(fx.rocdl.ballot(T.i32, row_max - previous_max <= 8.0))
        needs_rescale = below_mask != active_mask
        peak = needs_rescale.select(fx.maxnumf(previous_max, row_max), previous_max)
        return peak, needs_rescale

    def pipeline_head(scores, mask_count, lane, rotation, previous_max, temperature):
        logits = []
        for block in range(score_blocks):
            for i in range(8):
                row = (block * 16 + (lane // 16) * 8 + i + rotation) % kv_tile
                logits.append(
                    (row < mask_count).select(
                        scores[block][i], fx.Float32(-3.4028234663852886e38)
                    )
                )
        maxima = logits
        for level in range(reduce_levels):
            maxima = [
                fx.maxnumf(maxima[2 * i], maxima[2 * i + 1])
                for i in range((kv_tile // 2) >> (level + 1))
            ]
        peak = fx.maxnumf(previous_max, maxima[0] * temperature)
        peak = fx.maxnumf(peak, peak.shuffle_xor(16, 32))
        needs_rescale = fx.Int32(fx.rocdl.ballot(T.i32, peak - previous_max > 8.0)) != 0
        peak = needs_rescale.select(peak, previous_max)
        normalized = [fx.fma(value, temperature, -peak) for value in logits]
        return normalized, peak, needs_rescale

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
    ):
        if fx.const_expr(split_output or not s1_lagged_pipeline):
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

        shared = fx.SharedAllocator().allocate(Scratch)
        tile = shared.values.peek().view(fx.make_layout(elements, 1))
        atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
        qo_offset = fx.Int64(token) * qo_n + fx.Int64(head_origin + wave * 16) * qo_h
        query_scratch = wave * qo_wave_stride
        if fx.const_expr(not split_output and s1_lagged_pipeline):
            # == main112: the XDL setting follows descriptor preparation
            # and precedes the first Q TDM. This compiler issue boundary
            # does not replace any hardware memory completion operation.
            query_descriptor = _qo_descriptor(
                query, qo_offset, tile, query_scratch, qo_h, padded=True
            )
            fx.rocdl.sched_barrier(0)
            _enable_xdl_coexecution()
            tdm_ops.tensor_load_2d(query_descriptor, cache_policy=16)
        else:
            tdm_ops.tensor_load_2d(
                _qo_descriptor(
                    query, qo_offset, tile, query_scratch, qo_h, padded=True
                ),
                cache_policy=16 if (not split_output and s1_lagged_pipeline) else 0,
            )
        if fx.const_expr(not split_output and s1_lagged_pipeline):
            # Issue the same bounded CSR pairs after independent Q TDM issue.
            # No output write precedes either input read. The existing tensor,
            # LDS and WG completion operations remain at their consumers.
            # These are compiler issue boundaries, not hardware waits.
            fx.rocdl.sched_barrier(0)
            pre_start, pre_stop, ext_start, ext_stop = source_ranges(
                pre_indptr, ext_indptr, tokens, num_splits
            )
            # The same read-only ID0 window overlaps the issued Q transfer.
            # Keep the same nonempty guard and byte-bound resources. Its gather
            # consumer remains after Q's original tensor/LDS/WG completion.
            pre_ids_resource = fx.rocdl.get_buffer_rsrc(
                fx.get_iter(
                    fx.rocdl.make_buffer_tensor(
                        pre_ids, num_records_bytes=fx.Int64(pre_stop) * 4
                    )
                )
            )
            ext_ids_resource = fx.rocdl.get_buffer_rsrc(
                fx.get_iter(
                    fx.rocdl.make_buffer_tensor(
                        ext_ids, num_records_bytes=fx.Int64(ext_stop) * 4
                    )
                )
            )
            prefix_tiles = fx.ceildiv(pre_stop - pre_start, kv_tile)
            extend_tiles = fx.ceildiv(ext_stop - ext_start, kv_tile)
            tile_count = prefix_tiles + extend_tiles
            ids0 = fx.Vector.filled(kv_tile // waves, 0, fx.Int32)
            if tile_count > 0:
                ids0 = prefetch_s1_segment_ids(
                    pre_ids_resource,
                    ext_ids_resource,
                    fx.Int32(0),
                    prefix_tiles,
                    pre_start,
                    ext_start,
                    wave,
                    pre_indices,
                    ext_indices,
                    pre_stop,
                    ext_stop,
                )
            # Compiler issue order is not hardware memory completion.
            fx.rocdl.sched_barrier(0)
        tdm_ops.tensor_wait(0)
        # Each wave reads only its own completed Q transfer. The normal
        # paired path publishes completed Q reads at the barrier below.
        # Keep every independent raw/split query boundary unchanged.
        if fx.const_expr(not split_output and not s1_lagged_pipeline):
            gpu.barrier()
        if fx.const_expr(not split_output and s1_lagged_pipeline):
            # Preserve each K32 fragment's Q address and lifetime. Only normal
            # S1 uses the observed native query operand VGPR ownership.
            query_pin_regs = (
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
            )
            queries = [
                _pair(
                    tile,
                    query_scratch + (lane % 16) * pitch + half * 8 + step * 32,
                    regnum=query_pin_regs[step],
                )
                for step in range_constexpr(width // 32)
            ]
        else:
            queries = [
                _pair(tile, query_scratch + (lane % 16) * pitch + half * 8 + step * 32)
                for step in range_constexpr(width // 32)
            ]
        # Native query prologue: tensor_wait0, own-wave LDS reads,
        # dscnt0, then one WG barrier before cooperative scratch reuse.
        if fx.const_expr(not split_output and s1_lagged_pipeline):
            fx.rocdl.s_wait_dscnt(0)
        gpu.barrier()
        # Normal S1 has already read the same bounded CSR pairs above.
        # Q's tensor/LDS/WG completion and all later CSR consumers are intact.
        log2e = fx.Float32(1.4426950408889634)
        temperature = scale * log2e
        rotation = (wave % 2) * 32 if kv_tile == 64 else fx.Int32(0)
        lowest = fx.Float32(-3.4028234663852886e38)
        results = [
            fx.Vector.filled(8, 0.0, fx.Float32).ir_value()
            for _ in range_constexpr(chunks)
        ]
        results += [lowest.ir_value(), fx.Float32(0.0).ir_value()]
        if fx.const_expr(not split_output):
            # A segment's pointer and stop bound are invariant in this loop.
            # Preserve the exact SMEM byte bounds; this API creates no load.
            if fx.const_expr(not s1_lagged_pipeline):
                pre_ids_resource = fx.rocdl.get_buffer_rsrc(
                    fx.get_iter(
                        fx.rocdl.make_buffer_tensor(
                            pre_ids, num_records_bytes=fx.Int64(pre_stop) * 4
                        )
                    )
                )
                ext_ids_resource = fx.rocdl.get_buffer_rsrc(
                    fx.get_iter(
                        fx.rocdl.make_buffer_tensor(
                            ext_ids, num_records_bytes=fx.Int64(ext_stop) * 4
                        )
                    )
                )
            if fx.const_expr(s1_lagged_pipeline):
                # Four native-style KV slots separate QK(t), PV(t-1) and gather(t+2).
                # Two lagged tiles form each principal turn, with a typed odd tail.
                # Effective per-tile arithmetic and segment-tail rules are unchanged.
                # The same tile counts were computed before Q completion.
                if tile_count > 0:
                    # == main_opus_primary.hpp:mla_v4_prefill_accum_pipelined,
                    # Consume ID0 in gather(0), then start the bounded ID1 load.
                    # Both loads retain their original bounded resource and tail.
                    # This boundary requests issue order, not memory completion.
                    # Consume the same ID0 prefetched before Q completion.
                    fx.rocdl.sched_barrier(0)
                    if prefix_tiles > 0:
                        gather_s1_prefetched(
                            prefix,
                            prefix_rows,
                            pre_ids,
                            pre_start,
                            pre_stop,
                            tile,
                            fx.Int32(0),
                            wave,
                            ids0.ir_value(),
                        )
                    else:
                        gather_s1_prefetched(
                            extend,
                            extend_rows,
                            ext_ids,
                            ext_start,
                            ext_stop,
                            tile,
                            fx.Int32(0),
                            wave,
                            ids0.ir_value(),
                        )
                    # == main_opus_primary.hpp:501-506. The unchanged gather
                    # consumer completes ID0 before the next SMEM issue window.
                    # This is a compiler boundary, not a hardware KM wait.
                    fx.rocdl.sched_barrier(0)
                    ids1 = prefetch_s1_segment_ids(
                        pre_ids_resource,
                        ext_ids_resource,
                        fx.Int32(1),
                        prefix_tiles,
                        pre_start,
                        ext_start,
                        wave,
                        pre_indices,
                        ext_indices,
                        pre_stop,
                        ext_stop,
                    )
                    fx.rocdl.sched_barrier(0)
                    if fx.Int32(1) < prefix_tiles:
                        gather_s1_prefetched(
                            prefix,
                            prefix_rows,
                            pre_ids,
                            pre_start + kv_tile,
                            pre_stop,
                            tile,
                            fx.Int32(tile_size),
                            wave,
                            ids1.ir_value(),
                        )
                    else:
                        gather_s1_prefetched(
                            extend,
                            extend_rows,
                            ext_ids,
                            ext_start + (fx.Int32(1) - prefix_tiles) * kv_tile,
                            ext_stop,
                            tile,
                            fx.Int32(tile_size),
                            wave,
                            ids1.ir_value(),
                        )
                    # == main_opus_primary.hpp:370-376,506-509.
                    # issue_tile(1) starts the ID2 load before tensor_wait and K0.
                    # This preserves the same bounded future ID2 values and
                    # consumes them only at the original gather(2) boundary.
                    ids2 = prefetch_s1_segment_ids(
                        pre_ids_resource,
                        ext_ids_resource,
                        fx.Int32(2),
                        prefix_tiles,
                        pre_start,
                        ext_start,
                        wave,
                        pre_indices,
                        ext_indices,
                        pre_stop,
                        ext_stop,
                    )
                    # Compiler ordering is independent of hardware completion.
                    fx.rocdl.sched_barrier(0)
                    tdm_ops.tensor_wait(2)
                    gpu.barrier()
                    # Main loads initial K before issue_tile(2). Carry the same
                    # typed operands across this compiler-only boundary.
                    initial_key = pipeline_first_k(tile, fx.Int32(0), lane, rotation)
                    fx.rocdl.sched_barrier(0)
                    # QK(0) has no predecessor PV. Gather(2) and prefetch(3) start the
                    # lagged chain without any out-of-range transfer past the final tile.
                    if fx.Int32(2) < prefix_tiles:
                        gather_s1_prefetched(
                            prefix,
                            prefix_rows,
                            pre_ids,
                            pre_start + 2 * kv_tile,
                            pre_stop,
                            tile,
                            fx.Int32(2 * tile_size),
                            wave,
                            ids2.ir_value(),
                        )
                    else:
                        gather_s1_prefetched(
                            extend,
                            extend_rows,
                            ext_ids,
                            ext_start + (fx.Int32(2) - prefix_tiles) * kv_tile,
                            ext_stop,
                            tile,
                            fx.Int32(2 * tile_size),
                            wave,
                            ids2.ir_value(),
                        )
                    prefetched_ids = fx.Vector.filled(kv_tile // waves, 0, fx.Int32)
                    prefetched_ids = prefetch_s1_segment_ids(
                        pre_ids_resource,
                        ext_ids_resource,
                        fx.Int32(3),
                        prefix_tiles,
                        pre_start,
                        ext_start,
                        wave,
                        pre_indices,
                        ext_indices,
                        pre_stop,
                        ext_stop,
                    )
                    first_scores, unused_weights, unused_sum, unused_values = (
                        pipeline_qk(
                            tile,
                            fx.Int32(0),
                            queries,
                            lane,
                            rotation,
                            first_key=initial_key,
                        )
                    )
                    first_mask = (prefix_tiles > 0).select(
                        pre_stop - pre_start, ext_stop - ext_start
                    )
                    # Main skips every per-row mask operation for a complete KV64 tile.
                    first_logits_mask_values = fx.Vector.from_elements(
                        [
                            first_scores[block][element]
                            for block in range_constexpr(score_blocks)
                            for element in range_constexpr(8)
                        ],
                        fx.Float32,
                    )
                    if first_mask < kv_tile:
                        first_logits_mask_values = fx.Vector.from_elements(
                            pipeline_logits(first_scores, first_mask, lane, rotation),
                            fx.Float32,
                        )
                    first_logits = [
                        first_logits_mask_values[element]
                        for element in range_constexpr(kv_tile // 2)
                    ]
                    # Match main mask()'s compiler boundary; no hardware wait is removed.
                    fx.rocdl.sched_barrier(0)
                    # Main: mask(0), complete KV1, load_k(0), then softmax head(0).
                    # Main keeps one padded future transfer outstanding, including the drain.
                    tdm_ops.tensor_wait(2)
                    gpu.barrier()
                    first_key = pipeline_first_k(
                        tile, fx.Int32(tile_size), lane, rotation
                    )
                    fx.rocdl.sched_barrier(0)
                    peak, first_rescale = pipeline_peak(
                        first_logits, lowest, temperature
                    )
                    normalized = [
                        fx.fma(value, temperature, -peak) for value in first_logits
                    ]
                    partial_probabilities = [
                        _exp2(x) for x in normalized[:16]
                    ] + normalized[16:]
                    pending = fx.Vector.from_elements(partial_probabilities, fx.Float32)
                    carried = results[:chunks] + [
                        peak.ir_value(),
                        fx.Float32(0.0).ir_value(),
                        pending.ir_value(),
                        prefetched_ids.ir_value(),
                    ]
                    carried += [
                        first_key.ir_value(),
                        fx.Int32(tile_size * 2).ir_value(),
                        fx.Int32(0).ir_value(),
                        fx.Int32(3).ir_value(),
                    ]
                    # Two ordered tiles per principal turn, then a typed zero-or-one tail.
                    for pair_index, state in range(
                        fx.Int32(1), tile_count - fx.Int32(1), fx.Int32(2), init=carried
                    ):
                        for pair_offset in range_constexpr(2):
                            tile_index = fx.Int32(pair_index) + pair_offset
                            qk_offset = fx.Int32(state[chunks + 5])
                            pv_offset = fx.Int32(state[chunks + 6])
                            gather_slot = fx.Int32(state[chunks + 7])
                            tile_base = qk_offset >> 1
                            previous_base = pv_offset >> 1
                            gather_base = gather_slot * tile_size
                            requested = fx.Int32(tile_index) + 2
                            if requested < prefix_tiles:
                                gather_s1_prefetched(
                                    prefix,
                                    prefix_rows,
                                    pre_ids,
                                    pre_start + requested * kv_tile,
                                    pre_stop,
                                    tile,
                                    gather_base,
                                    wave,
                                    state[chunks + 3],
                                )
                            else:
                                gather_s1_prefetched(
                                    extend,
                                    extend_rows,
                                    ext_ids,
                                    ext_start + (requested - prefix_tiles) * kv_tile,
                                    ext_stop,
                                    tile,
                                    gather_base,
                                    wave,
                                    state[chunks + 3],
                                )
                            next_gather_slot = (gather_slot + fx.Int32(1)) & (
                                s1_ring_slots - 1
                            )
                            prefetched_ids = fx.Vector.filled(
                                kv_tile // waves, 0, fx.Int32
                            )
                            future = fx.Int32(tile_index) + 3
                            prefetched_ids = prefetch_s1_segment_ids(
                                pre_ids_resource,
                                ext_ids_resource,
                                future,
                                prefix_tiles,
                                pre_start,
                                ext_start,
                                wave,
                                pre_indices,
                                ext_indices,
                                pre_stop,
                                ext_stop,
                            )
                            previous = fx.Vector(state[chunks + 2])
                            scores, weights, previous_sum, values = pipeline_qk(
                                tile,
                                tile_base,
                                queries,
                                lane,
                                rotation,
                                [previous[i] for i in range_constexpr(kv_tile // 2)],
                                previous_base,
                                fx.Vector(state[chunks + 4]),
                                score_regnums=score_pin_regs[pair_offset],
                                defer_probability_packing=True,
                                probability_producer_regnums=probability_producer_regs[
                                    pair_offset * probability_blocks
                                ],
                                probability_pair_order=probability_pair_orders[
                                    pair_offset * probability_blocks
                                ],
                            )
                            next_qk_offset = pipeline_advance_offset(qk_offset)
                            mask_count = (fx.Int32(tile_index) < prefix_tiles).select(
                                pre_stop - pre_start - fx.Int32(tile_index) * kv_tile,
                                ext_stop
                                - ext_start
                                - (fx.Int32(tile_index) - prefix_tiles) * kv_tile,
                            )
                            previous_max = fx.Float32(state[chunks])
                            # Main skips every per-row mask operation for a complete KV64 tile.
                            logits_mask_values = fx.Vector.from_elements(
                                [
                                    scores[block][element]
                                    for block in range_constexpr(score_blocks)
                                    for element in range_constexpr(8)
                                ],
                                fx.Float32,
                            )
                            if mask_count < kv_tile:
                                logits_mask_values = fx.Vector.from_elements(
                                    pipeline_logits(scores, mask_count, lane, rotation),
                                    fx.Float32,
                                )
                            logits = [
                                logits_mask_values[element]
                                for element in range_constexpr(kv_tile // 2)
                            ]
                            # Match main mask()'s compiler boundary; no hardware wait is removed.
                            fx.rocdl.sched_barrier(0)
                            peak = previous_max
                            needs_rescale = fx.Int32(0) != 0
                            normalized = list(logits)
                            partial_probabilities = normalized
                            total = fx.Float32(state[chunks + 1]) + previous_sum
                            accumulated = [
                                fx.Vector(state[i]) for i in range_constexpr(chunks)
                            ]
                            next_first_key = fx.Vector.filled(
                                (width // 32) * 16, 0.0, fx.BFloat16
                            )
                            for phase in range_constexpr(probability_blocks):
                                if fx.const_expr(phase == 0):
                                    weight = weights[0]
                                else:
                                    weight = _pack_bf16_probability_pairs(
                                        [
                                            weights[1][element]
                                            for element in range_constexpr(16)
                                        ],
                                        466 if pair_offset == 0 else 442,
                                        probability_producer_regs[
                                            pair_offset * probability_blocks + phase
                                        ],
                                        probability_pair_orders[
                                            pair_offset * probability_blocks + phase
                                        ],
                                        ds_pair_schedule=True,
                                    )
                                for value_stage in range_constexpr(chunks // 16):
                                    if fx.const_expr(phase == 0 and value_stage == 0):
                                        peak, needs_rescale = pipeline_peak(
                                            logits, previous_max, temperature
                                        )
                                    if fx.const_expr(
                                        phase == probability_blocks - 1
                                        and value_stage == chunks // 16 - 1
                                    ):
                                        # Native fused last stage completes this wave's LDS readers
                                        # before the tensor completion and cooperative slot boundary.
                                        fx.rocdl.s_wait_dscnt(0)
                                        tdm_ops.tensor_wait(2)
                                        gpu.barrier()
                                        next_first_key = pipeline_first_k(
                                            tile, next_qk_offset >> 1, lane, rotation
                                        )
                                    for quartet in range_constexpr(4):
                                        for part in range_constexpr(4):
                                            chunk = (
                                                value_stage * 16 + quartet * 4 + part
                                            )
                                            result = fx.rocdl.wmma_f32_16x16x32_bf16(
                                                T.vec(8, T.f32),
                                                values[quartet * 4 + part].ir_value(),
                                                weight.ir_value(),
                                                accumulated[chunk].ir_value(),
                                                reuseA=False,
                                                reuseB=False,
                                            )
                                            accumulated[chunk] = fx.Vector(
                                                result.result
                                            )
                                            if fx.const_expr(
                                                phase == probability_blocks - 1
                                            ):
                                                accumulated[chunk] = _pin_f32_operand(
                                                    accumulated[chunk],
                                                    output_pin_regs[chunk],
                                                )
                                    if fx.const_expr(
                                        phase == probability_blocks - 1
                                        and value_stage == chunks // 16 - 1
                                    ):
                                        pipeline_pv_interleave()
                                        fx.rocdl.sched_barrier(0)
                                    if fx.const_expr(
                                        phase * (chunks // 16) + value_stage + 1
                                        < probability_blocks * (chunks // 16)
                                    ):
                                        next_phase = (
                                            phase * (chunks // 16) + value_stage + 1
                                        ) // (chunks // 16)
                                        next_stage = (
                                            phase * (chunks // 16) + value_stage + 1
                                        ) % (chunks // 16)
                                        values = pipeline_v_stage(
                                            tile,
                                            previous_base,
                                            lane,
                                            rotation,
                                            next_phase,
                                            next_stage,
                                        )
                                        if fx.const_expr(
                                            phase == 0 and value_stage == 0
                                        ):
                                            pipeline_pv_nextbank_interleave()
                                        elif fx.const_expr(
                                            phase == 1 and value_stage == 0
                                        ):
                                            pipeline_pv_thirdbank_zero_seed()
                                        else:
                                            pipeline_pv_interleave()
                                        fx.rocdl.sched_barrier(0)
                            # Finish the current head after complete PV(t-1). All logits,
                            # temperature and peak refer to the same tile as before.
                            partial_probabilities = [None] * (kv_tile // 2)
                            normalization_order = (
                                (
                                    0,
                                    19,
                                    18,
                                    31,
                                    1,
                                    2,
                                    20,
                                    21,
                                    3,
                                    4,
                                    5,
                                    6,
                                    22,
                                    7,
                                    8,
                                    9,
                                    10,
                                    23,
                                    24,
                                    11,
                                    12,
                                    13,
                                    14,
                                    25,
                                    26,
                                    15,
                                    16,
                                    27,
                                    28,
                                    17,
                                    29,
                                    30,
                                )
                                if pair_offset == 0
                                else tuple(range(kv_tile // 2))
                            )
                            for group_index in range_constexpr(kv_tile // 8):
                                normalized_group = [None] * 4
                                for position in range_constexpr(4):
                                    element = normalization_order[
                                        group_index * 4 + position
                                    ]
                                    normalized_value = fx.fma(
                                        logits[element], temperature, -peak
                                    )
                                    normalized_value = _pin_f32_probability(
                                        normalized_value,
                                        normalization_writeback_regs[pair_offset][
                                            element
                                        ],
                                    )
                                    normalized_group[position] = normalized_value
                                # Compile-time expansion avoids carrying partly filled Python lists.
                                # The original QK/PV group zero remains independent.
                                fx.rocdl.sched_group_barrier(0x002, 4, 1)
                                trans_count = sum(
                                    normalization_order[group_index * 4 + p] < 16
                                    for p in range(4)
                                )
                                for position in range_constexpr(4):
                                    element = normalization_order[
                                        group_index * 4 + position
                                    ]
                                    if fx.const_expr(element < 16):
                                        partial_probabilities[element] = _exp2(
                                            normalized_group[position]
                                        )
                                    else:
                                        partial_probabilities[element] = (
                                            normalized_group[position]
                                        )
                                if fx.const_expr(trans_count > 0):
                                    fx.rocdl.sched_group_barrier(0x400, trans_count, 1)
                            # Rescale after PV(t-1), so the complete output through t-1 changes
                            # to the current max exactly at the native pipeline boundary.
                            if needs_rescale:
                                factor = _exp2(previous_max - peak)
                                accumulated = [value * factor for value in accumulated]
                                total = total * factor
                            next_pv_offset = pipeline_advance_offset(pv_offset)
                            pending = fx.Vector.from_elements(
                                partial_probabilities, fx.Float32
                            )
                            state = [value.ir_value() for value in accumulated] + [
                                peak.ir_value(),
                                total.ir_value(),
                                pending.ir_value(),
                                prefetched_ids.ir_value(),
                                next_first_key.ir_value(),
                                next_qk_offset.ir_value(),
                                next_pv_offset.ir_value(),
                                next_gather_slot.ir_value(),
                            ]
                        carried = yield state
                    tail_start = tile_count - (tile_count - fx.Int32(1)) % fx.Int32(2)
                    for tile_index, state in range(
                        tail_start, tile_count, fx.Int32(1), init=carried
                    ):
                        qk_offset = fx.Int32(state[chunks + 5])
                        pv_offset = fx.Int32(state[chunks + 6])
                        gather_slot = fx.Int32(state[chunks + 7])
                        tile_base = qk_offset >> 1
                        previous_base = pv_offset >> 1
                        gather_base = gather_slot * tile_size
                        requested = fx.Int32(tile_index) + 2
                        if requested < prefix_tiles:
                            gather_s1_prefetched(
                                prefix,
                                prefix_rows,
                                pre_ids,
                                pre_start + requested * kv_tile,
                                pre_stop,
                                tile,
                                gather_base,
                                wave,
                                state[chunks + 3],
                            )
                        else:
                            gather_s1_prefetched(
                                extend,
                                extend_rows,
                                ext_ids,
                                ext_start + (requested - prefix_tiles) * kv_tile,
                                ext_stop,
                                tile,
                                gather_base,
                                wave,
                                state[chunks + 3],
                            )
                        next_gather_slot = (gather_slot + fx.Int32(1)) & (
                            s1_ring_slots - 1
                        )
                        prefetched_ids = fx.Vector.filled(kv_tile // waves, 0, fx.Int32)
                        future = fx.Int32(tile_index) + 3
                        prefetched_ids = prefetch_s1_segment_ids(
                            pre_ids_resource,
                            ext_ids_resource,
                            future,
                            prefix_tiles,
                            pre_start,
                            ext_start,
                            wave,
                            pre_indices,
                            ext_indices,
                            pre_stop,
                            ext_stop,
                        )
                        previous = fx.Vector(state[chunks + 2])
                        scores, weights, previous_sum, values = pipeline_qk(
                            tile,
                            tile_base,
                            queries,
                            lane,
                            rotation,
                            [previous[i] for i in range_constexpr(kv_tile // 2)],
                            previous_base,
                            fx.Vector(state[chunks + 4]),
                        )
                        next_qk_offset = pipeline_advance_offset(qk_offset)
                        mask_count = (fx.Int32(tile_index) < prefix_tiles).select(
                            pre_stop - pre_start - fx.Int32(tile_index) * kv_tile,
                            ext_stop
                            - ext_start
                            - (fx.Int32(tile_index) - prefix_tiles) * kv_tile,
                        )
                        previous_max = fx.Float32(state[chunks])
                        # Main skips every per-row mask operation for a complete KV64 tile.
                        logits_mask_values = fx.Vector.from_elements(
                            [
                                scores[block][element]
                                for block in range_constexpr(score_blocks)
                                for element in range_constexpr(8)
                            ],
                            fx.Float32,
                        )
                        if mask_count < kv_tile:
                            logits_mask_values = fx.Vector.from_elements(
                                pipeline_logits(scores, mask_count, lane, rotation),
                                fx.Float32,
                            )
                        logits = [
                            logits_mask_values[element]
                            for element in range_constexpr(kv_tile // 2)
                        ]
                        # Match main mask()'s compiler boundary; no hardware wait is removed.
                        fx.rocdl.sched_barrier(0)
                        peak = previous_max
                        needs_rescale = fx.Int32(0) != 0
                        normalized = list(logits)
                        partial_probabilities = normalized
                        total = fx.Float32(state[chunks + 1]) + previous_sum
                        accumulated = [
                            fx.Vector(state[i]) for i in range_constexpr(chunks)
                        ]
                        next_first_key = fx.Vector.filled(
                            (width // 32) * 16, 0.0, fx.BFloat16
                        )
                        for phase in range_constexpr(probability_blocks):
                            for value_stage in range_constexpr(chunks // 16):
                                if fx.const_expr(phase == 0 and value_stage == 0):
                                    peak, needs_rescale = pipeline_peak(
                                        logits, previous_max, temperature
                                    )
                                if fx.const_expr(phase == 0 and value_stage == 1):
                                    normalized = [
                                        fx.fma(value, temperature, -peak)
                                        for value in logits
                                    ]
                                if fx.const_expr(phase == 1 and value_stage == 0):
                                    partial_probabilities = [
                                        _exp2(x) for x in normalized[:16]
                                    ] + normalized[16:]
                                if fx.const_expr(
                                    phase == probability_blocks - 1
                                    and value_stage == chunks // 16 - 1
                                ):
                                    # Native fused last stage completes this wave's LDS readers
                                    # before the tensor completion and cooperative slot boundary.
                                    fx.rocdl.s_wait_dscnt(0)
                                    tdm_ops.tensor_wait(2)
                                    gpu.barrier()
                                    next_first_key = pipeline_first_k(
                                        tile, next_qk_offset >> 1, lane, rotation
                                    )
                                for quartet in range_constexpr(4):
                                    for part in range_constexpr(4):
                                        chunk = value_stage * 16 + quartet * 4 + part
                                        result = fx.rocdl.wmma_f32_16x16x32_bf16(
                                            T.vec(8, T.f32),
                                            values[quartet * 4 + part].ir_value(),
                                            weights[phase].ir_value(),
                                            accumulated[chunk].ir_value(),
                                            reuseA=False,
                                            reuseB=False,
                                        )
                                        accumulated[chunk] = fx.Vector(result.result)
                                if fx.const_expr(
                                    phase == probability_blocks - 1
                                    and value_stage == chunks // 16 - 1
                                ):
                                    pipeline_pv_interleave()
                                    fx.rocdl.sched_barrier(0)
                                if fx.const_expr(
                                    phase * (chunks // 16) + value_stage + 1
                                    < probability_blocks * (chunks // 16)
                                ):
                                    next_phase = (
                                        phase * (chunks // 16) + value_stage + 1
                                    ) // (chunks // 16)
                                    next_stage = (
                                        phase * (chunks // 16) + value_stage + 1
                                    ) % (chunks // 16)
                                    values = pipeline_v_stage(
                                        tile,
                                        previous_base,
                                        lane,
                                        rotation,
                                        next_phase,
                                        next_stage,
                                    )
                                    pipeline_pv_interleave()
                                    fx.rocdl.sched_barrier(0)
                        # Rescale after PV(t-1), so the complete output through t-1 changes
                        # to the current max exactly at the native pipeline boundary.
                        if needs_rescale:
                            factor = _exp2(previous_max - peak)
                            accumulated = [value * factor for value in accumulated]
                            total = total * factor
                        next_pv_offset = pipeline_advance_offset(pv_offset)
                        pending = fx.Vector.from_elements(
                            partial_probabilities, fx.Float32
                        )
                        carried = yield [value.ir_value() for value in accumulated] + [
                            peak.ir_value(),
                            total.ir_value(),
                            pending.ir_value(),
                            prefetched_ids.ir_value(),
                            next_first_key.ir_value(),
                            next_qk_offset.ir_value(),
                            next_pv_offset.ir_value(),
                            next_gather_slot.ir_value(),
                        ]
                    # Drain the last probability tail and PV; no extra GPU launch.
                    pending = fx.Vector(carried[chunks + 2])
                    probabilities = [pending[i] for i in range_constexpr(16)] + [
                        _exp2(pending[i]) for i in range_constexpr(16, kv_tile // 2)
                    ]
                    sums = probabilities
                    for level in range_constexpr(reduce_levels):
                        sums = [
                            sums[2 * i] + sums[2 * i + 1]
                            for i in range_constexpr((kv_tile // 2) >> (level + 1))
                        ]
                    # Main attn_row_sum finishes the cross-lane sum before
                    # adding it to l_row; retain the FP32 grouping explicitly.
                    tail_sum = sums[0] + sums[0].shuffle_xor(16, 32)
                    total = fx.Float32(carried[chunks + 1]) + tail_sum
                    weights = [
                        _pin_bf16_operand(
                            fx.Vector.from_elements(
                                [
                                    x.to(fx.BFloat16)
                                    for x in probabilities[p * 16 : (p + 1) * 16]
                                ],
                                fx.BFloat16,
                            ),
                            (466, 442)[p],
                        )
                        for p in range_constexpr(probability_blocks)
                    ]
                    accumulated = [
                        fx.Vector(carried[i]) for i in range_constexpr(chunks)
                    ]
                    last_base = fx.Int32(carried[chunks + 6]) >> 1
                    values = pipeline_v_stage(tile, last_base, lane, rotation, 0, 0)
                    for phase in range_constexpr(probability_blocks):
                        for value_stage in range_constexpr(chunks // 16):
                            for quartet in range_constexpr(4):
                                for part in range_constexpr(4):
                                    chunk = value_stage * 16 + quartet * 4 + part
                                    result = fx.rocdl.wmma_f32_16x16x32_bf16(
                                        T.vec(8, T.f32),
                                        values[quartet * 4 + part].ir_value(),
                                        weights[phase].ir_value(),
                                        accumulated[chunk].ir_value(),
                                        reuseA=False,
                                        reuseB=False,
                                    )
                                    accumulated[chunk] = fx.Vector(result.result)
                            if fx.const_expr(
                                phase * (chunks // 16) + value_stage + 1
                                < probability_blocks * (chunks // 16)
                            ):
                                next_phase = (
                                    phase * (chunks // 16) + value_stage + 1
                                ) // (chunks // 16)
                                next_stage = (
                                    phase * (chunks // 16) + value_stage + 1
                                ) % (chunks // 16)
                                values = pipeline_v_stage(
                                    tile,
                                    last_base,
                                    lane,
                                    rotation,
                                    next_phase,
                                    next_stage,
                                )
                                pipeline_pv_interleave()
                                fx.rocdl.sched_barrier(0)
                    results = [value.ir_value() for value in accumulated] + [
                        carried[chunks],
                        total.ir_value(),
                    ]
            else:
                # Keep each CSR segment's native KV64 padding boundary. One common
                # math loop avoids duplicating QK, softmax and PV instructions.
                prefix_tiles = fx.ceildiv(pre_stop - pre_start, kv_tile)
                extend_tiles = fx.ceildiv(ext_stop - ext_start, kv_tile)
                tile_count = prefix_tiles + extend_tiles
                masks = [fx.Int32(0) for _ in range_constexpr(probability_blocks)]
                gpu.barrier()
                if prefix_tiles > 0:
                    masks = gather(
                        prefix,
                        prefix_rows,
                        pre_ids,
                        pre_start,
                        pre_stop,
                        tile,
                        fx.Int32(0),
                        wave,
                    )
                else:
                    masks = gather(
                        extend,
                        extend_rows,
                        ext_ids,
                        ext_start,
                        ext_stop,
                        tile,
                        fx.Int32(0),
                        wave,
                    )
                if fx.const_expr(s1_gather_ahead2):
                    # The complete tile-zero gather is above. Stage tile one now.
                    if tile_count > 1:
                        if fx.Int32(1) < prefix_tiles:
                            gather(
                                prefix,
                                prefix_rows,
                                pre_ids,
                                pre_start + kv_tile,
                                pre_stop,
                                tile,
                                tile_size,
                                wave,
                            )
                        else:
                            gather(
                                extend,
                                extend_rows,
                                ext_ids,
                                ext_start + (fx.Int32(1) - prefix_tiles) * kv_tile,
                                ext_stop,
                                tile,
                                tile_size,
                                wave,
                            )
                    prefetched_ids = fx.Vector.filled(kv_tile // waves, 0, fx.Int32)
                    if tile_count > 2:
                        if fx.Int32(2) < prefix_tiles:
                            prefetched_ids = prefetch_s1_ids(
                                pre_ids_resource,
                                pre_start + fx.Int32(2) * kv_tile,
                                wave,
                            )
                        else:
                            prefetched_ids = prefetch_s1_ids(
                                ext_ids_resource,
                                ext_start + (fx.Int32(2) - prefix_tiles) * kv_tile,
                                wave,
                            )
                else:
                    prefetched_ids = fx.Vector.filled(kv_tile // waves, 0, fx.Int32)
                    if tile_count > 1:
                        if fx.Int32(1) < prefix_tiles:
                            prefetched_ids = prefetch_s1_ids(
                                pre_ids_resource,
                                pre_start + fx.Int32(1) * kv_tile,
                                wave,
                            )
                        else:
                            prefetched_ids = prefetch_s1_ids(
                                ext_ids_resource,
                                ext_start + (fx.Int32(1) - prefix_tiles) * kv_tile,
                                wave,
                            )
                carried = (
                    results
                    + [x.ir_value() for x in masks]
                    + [prefetched_ids.ir_value()]
                )
                for tile_index, state in range(
                    fx.Int32(0), tile_count, fx.Int32(1), init=carried
                ):
                    tile_base = (fx.Int32(tile_index) % s1_ring_slots) * tile_size
                    live_masks = [
                        fx.Int32(state[chunks + 2 + i])
                        for i in range_constexpr(probability_blocks)
                    ]
                    next_masks = [
                        fx.Int32(0) for _ in range_constexpr(probability_blocks)
                    ]
                    if fx.const_expr(s1_gather_ahead2):
                        # Each wave issues two tensor loads per KV64 tile. Preserve
                        # the WG visibility barrier while keeping only tile t+1
                        # outstanding. The last iteration drains every tensor load.
                        if fx.Int32(tile_index) + 1 < tile_count:
                            tdm_ops.tensor_wait(2)
                        else:
                            tdm_ops.tensor_wait(0)
                        gpu.barrier()
                        following = fx.Int32(tile_index) + 2
                        if following < tile_count:
                            future_base = (following % s1_ring_slots) * tile_size
                            if following < prefix_tiles:
                                gather_s1_prefetched(
                                    prefix,
                                    prefix_rows,
                                    pre_ids,
                                    pre_start + following * kv_tile,
                                    pre_stop,
                                    tile,
                                    future_base,
                                    wave,
                                    state[chunks + 2 + probability_blocks],
                                )
                            else:
                                gather_s1_prefetched(
                                    extend,
                                    extend_rows,
                                    ext_ids,
                                    ext_start + (following - prefix_tiles) * kv_tile,
                                    ext_stop,
                                    tile,
                                    future_base,
                                    wave,
                                    state[chunks + 2 + probability_blocks],
                                )
                        # Carry the next tile's CSR tail, not the farther gather's
                        # tail. Invalid pool IDs retain their zero-key score.
                        next_tile = fx.Int32(tile_index) + 1
                        if next_tile < tile_count:
                            if next_tile < prefix_tiles:
                                next_masks = [
                                    pre_stop - pre_start - next_tile * kv_tile,
                                    fx.Int32(0),
                                ]
                            else:
                                next_masks = [
                                    ext_stop
                                    - ext_start
                                    - (next_tile - prefix_tiles) * kv_tile,
                                    fx.Int32(0),
                                ]
                        prefetched_ids = fx.Vector.filled(kv_tile // waves, 0, fx.Int32)
                        requested = fx.Int32(tile_index) + 3
                        if requested < tile_count:
                            if requested < prefix_tiles:
                                prefetched_ids = prefetch_s1_ids(
                                    pre_ids_resource,
                                    pre_start + requested * kv_tile,
                                    wave,
                                )
                            else:
                                prefetched_ids = prefetch_s1_ids(
                                    ext_ids_resource,
                                    ext_start + (requested - prefix_tiles) * kv_tile,
                                    wave,
                                )
                    else:
                        tdm_ops.tensor_wait(0)
                        gpu.barrier()
                        following = fx.Int32(tile_index) + 1
                        if following < tile_count:
                            if following < prefix_tiles:
                                next_masks = gather_s1_prefetched(
                                    prefix,
                                    prefix_rows,
                                    pre_ids,
                                    pre_start + following * kv_tile,
                                    pre_stop,
                                    tile,
                                    (following % s1_ring_slots) * tile_size,
                                    wave,
                                    state[chunks + 2 + probability_blocks],
                                )
                            else:
                                next_masks = gather_s1_prefetched(
                                    extend,
                                    extend_rows,
                                    ext_ids,
                                    ext_start + (following - prefix_tiles) * kv_tile,
                                    ext_stop,
                                    tile,
                                    (following % s1_ring_slots) * tile_size,
                                    wave,
                                    state[chunks + 2 + probability_blocks],
                                )
                        prefetched_ids = fx.Vector.filled(kv_tile // waves, 0, fx.Int32)
                        requested = fx.Int32(tile_index) + 2
                        if requested < tile_count:
                            if requested < prefix_tiles:
                                prefetched_ids = prefetch_s1_ids(
                                    pre_ids_resource,
                                    pre_start + requested * kv_tile,
                                    wave,
                                )
                            else:
                                prefetched_ids = prefetch_s1_ids(
                                    ext_ids_resource,
                                    ext_start + (requested - prefix_tiles) * kv_tile,
                                    wave,
                                )
                    # Rotate odd waves by one LDS half, as in the main template.
                    # Native masking applies to the CSR tail, not invalid row IDs.
                    scores = [
                        _registers(fx.Vector.filled(8, 0.0, fx.Float32), 8, fx.Float32)
                        for _ in range_constexpr(score_blocks)
                    ]
                    if fx.const_expr(s1_qk_n16_major):
                        # Match main's N16-stage outer/K32 inner accumulation.
                        # Each score sees exactly the original ordered K32 terms.
                        current_keys = [
                            _pair(
                                tile,
                                tile_base
                                + kv_row_offset((lane % 16 + rotation) % kv_tile)
                                + half * 8
                                + step * 32,
                            )
                            for step in range_constexpr(width // 32)
                        ]
                        for block in range_constexpr(score_blocks):
                            for step in range_constexpr(width // 32):
                                result = fx.rocdl.wmma_f32_16x16x32_bf16(
                                    T.vec(8, T.f32),
                                    current_keys[step].load().ir_value(),
                                    queries[step].load().ir_value(),
                                    scores[block].load().ir_value(),
                                    reuseA=False,
                                    reuseB=False,
                                )
                                scores[block].store(fx.Vector(result.result))
                            if fx.const_expr(block + 1 < score_blocks):
                                # Issue the following N16 fragment in this scheduling
                                # region, after the current stage in source order.
                                current_keys = [
                                    _pair(
                                        tile,
                                        tile_base
                                        + kv_row_offset(
                                            (lane % 16 + (block + 1) * 16 + rotation)
                                            % kv_tile
                                        )
                                        + half * 8
                                        + step * 32,
                                    )
                                    for step in range_constexpr(width // 32)
                                ]
                                # main interleave_ds_wmma: 32 DS reads, 16 WMMAs,
                                # one initial DS then 16 groups of WMMA/VALU/DS.
                                # This is a compiler schedule request; no WG sync
                                # or co-execution hazard rule is removed here.
                                fx.rocdl.sched_group_barrier(0x080, 1, 0)
                                for scheduling_step in range_constexpr(width // 32):
                                    fx.rocdl.sched_group_barrier(0x008, 1, 0)
                                    fx.rocdl.sched_group_barrier(0x402, 2, 0)
                                    fx.rocdl.sched_group_barrier(0x080, 2, 0)
                            fx.rocdl.sched_barrier(0)
                    else:
                        # Four independent QK accumulators are visited before returning
                        # to one destination. Each block keeps the original K32 sum
                        # order; only the independent block scheduling changes.
                        if fx.const_expr(s1_qk_pair_preload):
                            for step_pair in range_constexpr(width // 64):
                                staged_keys = []
                                for pair_offset in range_constexpr(2):
                                    step = step_pair * 2 + pair_offset
                                    keys = [
                                        _pair(
                                            tile,
                                            tile_base
                                            + kv_row_offset(
                                                (lane % 16 + block * 16 + rotation)
                                                % kv_tile
                                            )
                                            + half * 8
                                            + step * 32,
                                        )
                                        for block in range_constexpr(score_blocks)
                                    ]
                                    staged_keys.append(keys)
                                for pair_offset in range_constexpr(2):
                                    step = step_pair * 2 + pair_offset
                                    keys = staged_keys[pair_offset]
                                    if fx.const_expr(s1_tail_fastpath):
                                        # Compiler ordering only; retain all hardware waits.
                                        fx.rocdl.sched_barrier(0)
                                    for block in range_constexpr(score_blocks):
                                        # Interior destinations have the same previous
                                        # and following query operand. Actual ISA must retain
                                        # that adjacency before this hint is GPU-qualified.
                                        result = fx.rocdl.wmma_f32_16x16x32_bf16(
                                            T.vec(8, T.f32),
                                            keys[block].load().ir_value(),
                                            queries[step].load().ir_value(),
                                            scores[block].load().ir_value(),
                                            reuseA=False,
                                            reuseB=(0 < block < score_blocks - 1)
                                            and step + 1 < width // 32,
                                        )
                                        scores[block].store(fx.Vector(result.result))
                                    if fx.const_expr(s1_tail_fastpath):
                                        fx.rocdl.sched_barrier(0)
                        else:
                            for step in range_constexpr(width // 32):
                                keys = [
                                    _pair(
                                        tile,
                                        tile_base
                                        + kv_row_offset(
                                            (lane % 16 + block * 16 + rotation)
                                            % kv_tile
                                        )
                                        + half * 8
                                        + step * 32,
                                    )
                                    for block in range_constexpr(score_blocks)
                                ]
                                if fx.const_expr(s1_tail_fastpath):
                                    # Compiler ordering only; retain all hardware waits.
                                    fx.rocdl.sched_barrier(0)
                                for block in range_constexpr(score_blocks):
                                    # Interior destinations have the same previous
                                    # and following query operand. Actual ISA must retain
                                    # that adjacency before this hint is GPU-qualified.
                                    result = fx.rocdl.wmma_f32_16x16x32_bf16(
                                        T.vec(8, T.f32),
                                        keys[block].load().ir_value(),
                                        queries[step].load().ir_value(),
                                        scores[block].load().ir_value(),
                                        reuseA=False,
                                        reuseB=(0 < block < score_blocks - 1)
                                        and step + 1 < width // 32,
                                    )
                                    scores[block].store(fx.Vector(result.result))
                                if fx.const_expr(s1_tail_fastpath):
                                    fx.rocdl.sched_barrier(0)
                    logits = [
                        fx.Vector(scores[block].load())[i]
                        for block in range_constexpr(score_blocks)
                        for i in range_constexpr(8)
                    ]
                    if fx.const_expr(s1_tail_fastpath):
                        # Main applies its CSR score mask only to a short tile.
                        # Out-of-domain pool IDs still have zero-key scores.
                        if live_masks[0] < kv_tile:
                            logits = []
                            for block in range_constexpr(score_blocks):
                                score = fx.Vector(scores[block].load())
                                for i in range_constexpr(8):
                                    row = (
                                        block * 16 + half * 8 + i + rotation
                                    ) % kv_tile
                                    live = row < live_masks[0]
                                    logits.append(live.select(score[i], lowest))
                    else:
                        logits = []
                        for block in range_constexpr(score_blocks):
                            score = fx.Vector(scores[block].load())
                            for i in range_constexpr(8):
                                row = (block * 16 + half * 8 + i + rotation) % kv_tile
                                live = row < live_masks[0]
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
                    accumulated = [value for value in accumulators]
                    if fx.const_expr(s1_pv_next_preload):
                        # Match main's ordered KV32/N64 stages and next-V prefetch.
                        # Keep every destination's phase-zero then phase-one sum.
                        current_values = s1_pv_values(
                            tile, tile_base, lane, half, rotation, 0
                        )
                        # Complete the compiler's first V-load region before
                        # its reuse-marked quartet. This is not a HW wait.
                        fx.rocdl.sched_barrier(0)
                        for pv_stage in range_constexpr(
                            probability_blocks * (chunks // 4)
                        ):
                            phase = pv_stage // (chunks // 4)
                            group = pv_stage % (chunks // 4)
                            for part in range_constexpr(4):
                                chunk = group * 4 + part
                                result = fx.rocdl.wmma_f32_16x16x32_bf16(
                                    T.vec(8, T.f32),
                                    current_values[part].ir_value(),
                                    weights[phase].load().ir_value(),
                                    accumulated[chunk].ir_value(),
                                    reuseA=False,
                                    reuseB=0 < part < 3,
                                )
                                accumulated[chunk] = fx.Vector(result.result)
                            # Keep the next fragment's DS/VALU outside the
                            # preceding four independent WMMA destinations.
                            fx.rocdl.sched_barrier(0)
                            if fx.const_expr(
                                pv_stage + 1 < probability_blocks * (chunks // 4)
                            ):
                                current_values = s1_pv_values(
                                    tile, tile_base, lane, half, rotation, pv_stage + 1
                                )
                                # V(t+1) is issued at the stage boundary.
                                # Preserve compiler and HW synchronization as
                                # separate mechanisms; no wait is removed.
                            fx.rocdl.sched_barrier(0)
                    else:
                        for phase in range_constexpr(probability_blocks):
                            for pv_group in range_constexpr(chunks // 4):
                                values = []
                                for part in range_constexpr(4):
                                    chunk = pv_group * 4 + part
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
                                            + chunk * 16
                                            + (lane % 16 // 8) * 8
                                        )
                                        pointer = fx.to_llvm_ptr(
                                            fx.add_offset(fx.get_iter(tile), address)
                                        )
                                        # No transpose-copy atom for this fragment is
                                        # available in the pinned FlyDSL 0.5.5 API.
                                        transposed.append(
                                            fx.Vector(
                                                fx.rocdl.ds_load_tr16_b128(
                                                    T.vec(8, T.bf16), pointer
                                                )
                                            )
                                        )
                                    values.append(
                                        transposed[0].shuffle(
                                            transposed[1], list(range(16))
                                        )
                                    )
                                # Keep each same-probability WMMA group adjacent for
                                # the independently checked matrix reuse contract.
                                fx.rocdl.sched_barrier(0)
                                for part in range_constexpr(4):
                                    chunk = pv_group * 4 + part
                                    result = fx.rocdl.wmma_f32_16x16x32_bf16(
                                        T.vec(8, T.f32),
                                        values[part].ir_value(),
                                        weights[phase].load().ir_value(),
                                        accumulated[chunk].ir_value(),
                                        reuseA=False,
                                        reuseB=0 < part < 3,
                                    )
                                    accumulated[chunk] = fx.Vector(result.result)
                                fx.rocdl.sched_barrier(0)
                    updated = [value.ir_value() for value in accumulated]
                    carried = (
                        yield updated
                        + [peak.ir_value(), total.ir_value()]
                        + [x.ir_value() for x in next_masks]
                        + [prefetched_ids.ir_value()]
                    )
                results = carried[: chunks + 2]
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
                                    + chunk * 16
                                    + (lane % 16 // 8) * 8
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
            inverse = (total > 0.0).select(fx.Float32(1.0) / total, fx.Float32(0.0))
            if fx.const_expr(has_sink):
                sink = fx.make_view(sink_ptr, fx.make_layout(runtime_heads, 1))
                sink_peak = sink[head] * log2e
                maximum = fx.maxnumf(peak, sink_peak)
                alpha = _exp2(peak - maximum)
                if fx.const_expr(s1_lagged_pipeline):
                    # Main uses one fused FP32 update for l_final.
                    denominator = fx.fma(total, alpha, _exp2(sink_peak - maximum))
                else:
                    # Keep the independent raw factory's numerical rule.
                    denominator = total * alpha + _exp2(sink_peak - maximum)
                inverse = (denominator > 0.0).select(
                    alpha / denominator, fx.Float32(0.0)
                )
            output = fx.make_view(
                output_ptr, fx.make_layout(fx.Int64(tokens) * qo_n, 1)
            )
            output_scratch = wave * qo_wave_stride
            tdm_ops.tensor_wait(0)
            if fx.const_expr(s1_lagged_pipeline):
                # Complete own-wave KV readers before every wave reuses the scratch.
                fx.rocdl.s_wait_dscnt(0)
            gpu.barrier()
            # Stage complete rows before the native-style 2D output transfer.
            # Query registers are already live; exact query/output alias holds.
            for chunk in range_constexpr(chunks):
                if fx.const_expr(s1_lagged_pipeline):
                    # Match make_layout_v/make_layout_o: each lane half owns
                    # 64 columns in each 128-column group, in eight-column chunks.
                    output_column = (chunk // 8) * 128 + (chunk % 8) * 8 + half * 64
                else:
                    output_column = half * 8 + chunk * 16
                fx.add_offset(
                    fx.get_iter(tile),
                    output_scratch + (lane % 16) * pitch + output_column,
                ).store((fx.Vector(results[chunk]) * inverse).to(fx.BFloat16))
            if fx.const_expr(s1_lagged_pipeline):
                # The tensor store reads only this wave's complete output rows.
                fx.rocdl.s_wait_dscnt(0)
            else:
                # Preserve the independent raw/non-lagged publication boundary.
                gpu.barrier()
            tdm_ops.tensor_store_2d(
                _qo_descriptor(
                    output, qo_offset, tile, output_scratch, qo_h, tile_width=pitch
                ),
                cache_policy=16 if (not split_output and s1_lagged_pipeline) else 0,
            )
            tdm_ops.tensor_wait(0)

    @flyc.kernel(known_block_size=(128, 1, 1))
    def sparse_mla_main112_api(arguments: MainPrimaryArguments):
        if fx.const_expr(s1_lagged_pipeline):
            # == main112: one by-value 112-byte structure, unchanged field order.
            # Only the normal lagged entry requests bounded kernarg groups.
            values = arguments.grouped_kernarg_values()
        else:
            values = arguments.values()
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
        ) = values
        if fx.const_expr(s1_lagged_pipeline):
            # Same main112 contract: Q is consumed before reading CSR.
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
                fx.Int32(0),
                fx.Int32(0),
                fx.Int32(0),
                fx.Int32(0),
            )
        else:
            pre_start, pre_stop, ext_start, ext_stop = source_ranges(
                prefix_ptr, extend_ptr, tokens, fx.Int32(1)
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
