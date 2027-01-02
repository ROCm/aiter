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
from flydsl._mlir.dialects import llvm
from flydsl.expr import gpu, range_constexpr
from flydsl.expr.rocdl import tdm_ops
from flydsl.expr.typing import T

from .buffer_ops import buffer_load
from .mega_moe_gfx1250.tdm_gather_shim import make_tensor_gather_descriptor
from .mega_moe_gfx1250.tdm_prims import tdm_group0
from .sparse_mla_primary_args import MainPrimaryArguments, MainSplitArguments


def _registers(value, count, dtype):
    result = fx.make_rmem_tensor(count, dtype)
    result.store(value)
    return result


def _pair(tensor, offset):
    first = fx.add_offset(fx.get_iter(tensor), offset).load(T.vec(8, T.bf16))
    second = fx.add_offset(fx.get_iter(tensor), offset + 16).load(T.vec(8, T.bf16))
    return _registers(first.shuffle(second, list(range(16))), 16, fx.BFloat16)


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
    split_prefetch_two=False,
    split_uniform_csr=False,
    fixed_split_count=0,
    split_skip_setup_barrier=False,
):
    """Build a shared computation template with distinct complete GPU ABIs."""
    if kv_tile not in (32, 64):
        raise ValueError("The primary template supports KV32 or KV64")
    if split_head_groups not in (1, 2):
        raise ValueError("The split primary supports one or two disjoint head groups")
    width, heads, waves = 512, 64, (4 // split_head_groups if split_output else 4)
    group_heads = heads // split_head_groups
    if fixed_split_count < 0 or (fixed_split_count and not split_output):
        raise ValueError("A fixed split count requires the split specialization")
    if split_prefetch_two and not split_output:
        raise ValueError("The two-pending ring is a split specialization")
    ring_slots = 3 if split_prefetch_two else 2
    prefetch_depth = 2 if split_prefetch_two else 1
    pitch = width + 8
    # The independent split main uses native-style LDS row halves; S1
    # retains the compact r22 layout. These are compile-time decisions and
    # add no runtime scalar or branch to either natural main GPU ABI.
    segment_rows = kv_tile // 2
    segment_stride = (160 * 1024) // 2
    tile_size = segment_rows * pitch if split_output else kv_tile * pitch
    qo_wave_stride = (64 * 1024) // 2 if split_output else 16 * pitch
    elements = (
        max(
            segment_stride + ring_slots * tile_size,
            (waves - 1) * qo_wave_stride + 16 * pitch,
        )
        if split_output
        else 2 * tile_size
    )

    def kv_row_offset(row):
        if split_output:
            return (row // segment_rows) * segment_stride + (row % segment_rows) * pitch
        return row * pitch

    chunks = width // 16
    score_blocks = kv_tile // 16
    probability_blocks = kv_tile // 32
    pending_mask_count = probability_blocks if split_prefetch_two else 0
    reduce_levels = (kv_tile // 2).bit_length() - 1

    @fx.struct
    class Scratch:
        values: fx.Array[fx.BFloat16, elements, 16]

    @flyc.jit
    def gather(pool, pool_rows, indices, position, stop, tile, tile_base, wave):
        """Gather a full KV tile with legal tail masks and the captured stride."""
        lane = fx.Int32(gpu.thread_id("x")) % 32
        masks = []
        if fx.const_expr(split_output and split_uniform_csr):
            # The ballot predicate is a contiguous CSR tail. Construct its
            # identical 32-bit mask from the uniform count, including 0/32.
            # The shift is always 0..31; no undefined shift-by-32 is used.
            for phase in range_constexpr(probability_blocks):
                remaining = stop - position - phase * 32
                count = (remaining < 0).select(0, (remaining > 32).select(32, remaining))
                shift = (fx.Int32(32) - count) & 31
                bits = fx.Uint32(0xFFFFFFFF) >> shift
                masks.append((count > 0).select(bits.bitcast(fx.Int32), fx.Int32(0)))
        elif fx.const_expr(split_output):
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
        if fx.const_expr(not split_output or split_uniform_csr):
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
            if fx.const_expr(split_uniform_csr and kv_tile // waves == 32):
                first_ids = fx.Vector(buffer_load(
                    fx.rocdl.get_buffer_rsrc(scalar_ids), wave_offset,
                    vec_width=16, is_scalar=True,
                ))
                second_ids = fx.Vector(buffer_load(
                    fx.rocdl.get_buffer_rsrc(scalar_ids), wave_offset + 16,
                    vec_width=16, is_scalar=True,
                ))
                fixed_ids = [first_ids[i] for i in range_constexpr(16)]
                fixed_ids += [second_ids[i] for i in range_constexpr(16)]
            else:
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
            if fx.const_expr(not split_output or split_uniform_csr):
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
        token = fx.Int32(gpu.block_id("z" if split_output else "x"))
        split = fx.Int32(gpu.block_id("x" if split_output else "z"))
        pre_pointers = fx.make_view(pre_indptr, fx.make_layout(tokens + 1, 1))
        ext_pointers = fx.make_view(ext_indptr, fx.make_layout(tokens + 1, 1))
        pre_begin, ext_begin = pre_pointers[token], ext_pointers[token]
        pre_length = pre_pointers[token + 1] - pre_begin
        ext_length = ext_pointers[token + 1] - ext_begin
        pre_start, ext_start = pre_begin, ext_begin
        pre_stop, ext_stop = pre_begin + pre_length, ext_begin + ext_length
        if fx.const_expr(split_output):
            # The normal host factory owns the specialization's split count.
            # Keep the runtime field and all partial-output addressing live.
            # Only partition division uses the already-known constant.
            divisor = (
                fx.Int32(fixed_split_count)
                if fx.const_expr(fixed_split_count > 0)
                else num_splits
            )
            chunk = fx.ceildiv(fx.ceildiv(pre_length + ext_length, divisor), 64) * 64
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
        token = fx.Int32(gpu.block_id("z" if split_output else "x"))
        split = fx.Int32(gpu.block_id("x" if split_output else "z"))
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
        _enable_xdl_coexecution()
        token = fx.Int32(gpu.block_id("z" if split_output else "x"))
        split = fx.Int32(gpu.block_id("x" if split_output else "z"))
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
        tdm_ops.tensor_load_2d(
            _qo_descriptor(query, qo_offset, tile, query_scratch, qo_h, padded=True)
        )
        tdm_ops.tensor_wait(0)
        # Each split wave consumes only its own completed query transfer.
        # All waves still synchronize before cooperative KV scratch reuse.
        if fx.const_expr(not split_output):
            gpu.barrier()
        queries = [
            _pair(tile, query_scratch + (lane % 16) * pitch + half * 8 + step * 32)
            for step in range_constexpr(width // 32)
        ]
        # Complete the query LDS reads before a KV transfer reuses the scratch.
        gpu.barrier()
        log2e = fx.Float32(1.4426950408889634)
        temperature = scale * log2e
        rotation = (wave % 2) * 32 if kv_tile == 64 else fx.Int32(0)
        lowest = fx.Float32(-3.4028234663852886e38)
        results = [
            fx.Vector.filled(8, 0.0, fx.Float32).ir_value()
            for _ in range_constexpr(chunks)
        ]
        results += [lowest.ir_value(), fx.Float32(0.0).ir_value()]
        # Each segment keeps its independent KV64 padding boundary.
        # Keep each CSR segment's native KV64 padding boundary. One common
        # math loop avoids duplicating QK, softmax and PV instructions.
        prefix_tiles = fx.ceildiv(pre_stop - pre_start, kv_tile)
        extend_tiles = fx.ceildiv(ext_stop - ext_start, kv_tile)
        tile_count = prefix_tiles + extend_tiles
        masks = [fx.Int32(0) for _ in range_constexpr(probability_blocks)]
        # The preceding WG barrier completes all query LDS readers.
        # No LDS/TDM operation occurs before this second rendezvous.
        # Only the N8/S5 specialization elides the redundant setup pair.
        if fx.const_expr(not (split_output and split_skip_setup_barrier)):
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
        pending_masks = [fx.Int32(0) for _ in range_constexpr(pending_mask_count)]
        # Keep the compile-time specialization separate from its runtime guard.
        if fx.const_expr(split_prefetch_two):  # noqa: SIM102
            if tile_count > 1:
                if fx.Int32(1) < prefix_tiles:
                    pending_masks = gather(
                        prefix,
                        prefix_rows,
                        pre_ids,
                        pre_start + kv_tile,
                        pre_stop,
                        tile,
                        fx.Int32(tile_size),
                        wave,
                    )
                else:
                    pending_masks = gather(
                        extend,
                        extend_rows,
                        ext_ids,
                        ext_start + (fx.Int32(1) - prefix_tiles) * kv_tile,
                        ext_stop,
                        tile,
                        fx.Int32(tile_size),
                        wave,
                    )
        carried = results + [x.ir_value() for x in masks]
        carried += [x.ir_value() for x in pending_masks]
        for tile_index, state in range(
            fx.Int32(0), tile_count, fx.Int32(1), init=carried
        ):
            tile_base = (fx.Int32(tile_index) % ring_slots) * tile_size
            live_masks = [
                fx.Int32(state[chunks + 2 + i])
                for i in range_constexpr(probability_blocks)
            ]
            next_masks = [fx.Int32(0) for _ in range_constexpr(probability_blocks)]
            if fx.const_expr(split_prefetch_two):
                if fx.Int32(tile_index) + 1 < tile_count:
                    tdm_ops.tensor_wait(kv_tile // (8 * waves))
                else:
                    tdm_ops.tensor_wait(0)
            else:
                tdm_ops.tensor_wait(0)
            gpu.barrier()
            following = fx.Int32(tile_index) + prefetch_depth
            if following < tile_count:
                if following < prefix_tiles:
                    next_masks = gather(
                        prefix,
                        prefix_rows,
                        pre_ids,
                        pre_start + following * kv_tile,
                        pre_stop,
                        tile,
                        (
                            (following % ring_slots) * tile_size
                            if split_prefetch_two
                            else tile_size - tile_base
                        ),
                        wave,
                    )
                else:
                    next_masks = gather(
                        extend,
                        extend_rows,
                        ext_ids,
                        ext_start + (following - prefix_tiles) * kv_tile,
                        ext_stop,
                        tile,
                        (
                            (following % ring_slots) * tile_size
                            if split_prefetch_two
                            else tile_size - tile_base
                        ),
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
                        + kv_row_offset((lane % 16 + block * 16 + rotation) % kv_tile)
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
            if fx.const_expr(not split_output):
                for block in range_constexpr(score_blocks):
                    score = fx.Vector(scores[block].load())
                    for i in range_constexpr(8):
                        row = (block * 16 + half * 8 + i + rotation) % kv_tile
                        live = row < live_masks[0]
                        logits.append(live.select(score[i], lowest))
            else:
                # Preserve split's original rotated ballot mask and QK order.
                for block in range_constexpr(score_blocks):
                    score = fx.Vector(scores[block].load())
                    mask = live_masks[block // 2]
                    if fx.const_expr(kv_tile == 64):
                        mask = (wave % 2 == 0).select(mask, live_masks[1 - block // 2])
                    for i in range_constexpr(8):
                        live = ((mask >> ((block % 2) * 16 + half * 8 + i)) & 1) != 0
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
            needs_rescale = fx.Int32(fx.rocdl.ballot(T.i32, peak - previous > 8.0)) != 0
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
            probabilities = [_exp2(fx.fma(x, temperature, -peak)) for x in logits]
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
                            phase * 32 + block * 16 + half * 8 + lane % 8 + rotation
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
                                fx.rocdl.ds_load_tr16_b128(T.vec(8, T.bf16), pointer)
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
                + [
                    state[chunks + 2 + probability_blocks + i]
                    for i in range_constexpr(pending_mask_count)
                ]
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
                denominator = total * alpha + _exp2(sink_peak - maximum)
                inverse = (denominator > 0.0).select(
                    alpha / denominator, fx.Float32(0.0)
                )
            output = fx.make_view(
                output_ptr, fx.make_layout(fx.Int64(tokens) * qo_n, 1)
            )
            output_scratch = wave * qo_wave_stride
            tdm_ops.tensor_wait(0)
            gpu.barrier()
            # Stage complete rows before the native-style 2D output transfer.
            # Query registers are already live; exact query/output alias holds.
            for chunk in range_constexpr(chunks):
                fx.add_offset(
                    fx.get_iter(tile),
                    output_scratch + (lane % 16) * pitch + half * 8 + chunk * 16,
                ).store((fx.Vector(results[chunk]) * inverse).to(fx.BFloat16))
            gpu.barrier()
            tdm_ops.tensor_store_2d(
                _qo_descriptor(
                    output, qo_offset, tile, output_scratch, qo_h, tile_width=pitch
                )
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
