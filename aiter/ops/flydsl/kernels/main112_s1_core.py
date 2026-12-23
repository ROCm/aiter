# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Private main112 S1 port. Main physical ABI is represented by one LLVM aggregate. The fused r9 mathematical body is preserved; correctness and performance require independent gates."""
from .packed_primary import PackedMainPrimary, pack_main_primary
from functools import cache
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import range_constexpr
from flydsl.expr.rocdl import tdm_ops, experimental
from flydsl.expr.rocdl.universal import get_buffer_rsrc, make_buffer_ptr
from flydsl.expr.typing import T, Constexpr
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.tdm_gather_shim import make_tensor_gather_descriptor
from aiter.ops.flydsl.kernels.sparse_mla_csr_wmma import _exp2, _pair, _registers, _wait_ids512
from aiter.ops.flydsl.kernels.sparse_mla_tile_oneshot import stage_output_tdm, stage_query_tdm

def _window(memory, index, size):
    return fx.make_view(fx.add_offset(fx.get_iter(memory), index * size), fx.make_layout(size, 1))

def _native_bank_operand(value, register):
    dwords = value.bitcast(fx.Int32)
    placed = fx.Vector(experimental.sched_vgpr(dwords, register, soft=False))
    return placed.bitcast(fx.BFloat16)

def _scalar(memory, index=0):
    return memory.load()[index]

def _load_native_ids(resource, offset, final_prefetch):
    assembly = 's_buffer_load_b512 $0, $1, $2 offset:0x0 nv'
    if final_prefetch:
        assembly += '\ns_wait_kmcnt 0'
    result = _llvm.inline_asm(T.vec(16, T.i32), [resource, fx.Int32(offset * 4).ir_value()], assembly, '=&s,s,s', has_side_effects=True)
    return fx.Vector(result)

def _native_raw_resource(resource):
    """Match native's raw u32x4 memcpy and per-word readfirstlane."""
    raw_bits = _llvm.PtrToIntOp(_ir.IntegerType.get_signless(128), resource).result
    raw = fx.Vector(_llvm.BitcastOp(T.vec(4, T.i32), raw_bits).result)
    return fx.Vector.from_elements([fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int32(raw[word]))) for word in range_constexpr(4)], fx.Int32)

def _native_exec_lo():
    return fx.Int32(_llvm.inline_asm(T.i32, [], 's_mov_b32 $0, exec_lo', '=s', has_side_effects=True))

def _main_global_view(raw, dtype, shape, stride, alignment):
    address = _llvm.PtrToIntOp(T.i64, raw).result
    pointer = fx.inttoptr(fx.PointerType.get(dtype.ir_type, fx.AddressSpace.Global, alignment), fx.Int64(address))
    return fx.make_view(pointer, fx.make_layout(shape, stride))

@cache
def build_native_h64_main_s1(device, width=512, heads=64):
    """Main112 S1: one fused primary with the frozen r9 mathematical pipeline."""
    assert width == 512 and heads == 64
    waves, blocks, chunks, slots = (4, 4, 32, 4)
    pitch = width + 8
    slot_pitch = 32 * pitch
    segment_pitch = 160 * 1024 // 2
    query_sector = 64 * 1024 // 2
    elements = segment_pitch + slots * slot_pitch
    assert elements * 2 == 296960

    @fx.struct
    class Scratch:
        values: fx.Array[fx.BFloat16, elements, 16]

    def uniform(value):
        return fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int32(value)))

    def close_stage(ds_ops, wmma_ops):
        per_wmma = (ds_ops - 1 + wmma_ops - 1) // wmma_ops
        fx.rocdl.sched_group_barrier(128, 1, 0)
        for _ in range_constexpr((ds_ops - 1 + per_wmma - 1) // per_wmma):
            fx.rocdl.sched_group_barrier(8, 1, 0)
            fx.rocdl.sched_group_barrier(1026, 2, 0)
            fx.rocdl.sched_group_barrier(128, per_wmma, 0)

    def row_max(scores):
        values = [scores.load()[item] for item in range_constexpr(32)]
        for level in range_constexpr(5):
            values = [fx.maxnumf(values[2 * item], values[2 * item + 1]) for item in range_constexpr(32 >> level + 1)]
        maximum = fx.maxnumf(fx.Float32(-3.4028234663852886e+38), values[0])
        return fx.maxnumf(maximum, maximum.shuffle_xor(16, 32))

    def row_sum(scores):
        values = [scores.load()[item] for item in range_constexpr(32)]
        for level in range_constexpr(5):
            values = [values[2 * item] + values[2 * item + 1] for item in range_constexpr(32 >> level + 1)]
        return values[0] + values[0].shuffle_xor(16, 32)

    def exp_slice(scores, start, end):
        for block in range_constexpr(start, end):
            score = _window(scores, block, 8).load()
            _window(scores, block, 8).store(fx.Vector.from_elements([_exp2(score[item]) for item in range_constexpr(8)], fx.Float32))

    def scale_sub(scores, scale, maximum):
        scale_vector = fx.Vector.filled(8, scale, fx.Float32).ir_value()
        offset_vector = fx.Vector.filled(8, -maximum, fx.Float32).ir_value()
        for block in range_constexpr(4):
            score = _window(scores, block, 8)
            score.store(fx.Vector(_llvm.call_intrinsic(T.vec(8, T.f32), 'llvm.fma', [score.load().ir_value(), scale_vector, offset_vector], [], [])))

    def load_k_stage(tile, sequence, rotation, block):
        lane, half = (fx.thread_idx.x % 32, fx.thread_idx.x % 32 // 16)
        base = sequence % slots * slot_pitch
        return [_pair(tile, base + (block // 2 + rotation) % 2 * segment_pitch + (lane % 16 + block % 2 * 16) * pitch + half * 8 + step * 32) for step in range_constexpr(width // 32)]

    def load_v_stage(tile, sequence, rotation, stage):
        lane, half = (fx.thread_idx.x % 32, fx.thread_idx.x % 32 // 16)
        base = sequence % slots * slot_pitch
        phase, first_chunk = (stage // 2, stage % 2 * 16)
        result = []
        for item in range_constexpr(16):
            parts = []
            for part in range_constexpr(2):
                address = base + (phase + rotation) % 2 * segment_pitch
                address += (part * 16 + half * 8 + lane % 8) * pitch
                address += first_chunk * 16 + item // 8 * 128 + item % 8 * 8 + lane % 16 // 8 * 64
                pointer = fx.to_llvm_ptr(fx.add_offset(fx.get_iter(tile), address))
                parts.append(fx.Vector(fx.rocdl.ds_load_tr16_b128(T.vec(8, T.bf16), pointer)))
            result.append(parts[0].shuffle(parts[1], list(range(16))))
        return result

    @flyc.jit
    def _issue_ready(tile: fx.Tensor, fixed_ids: fx.Tensor, descriptor0: fx.Tensor, descriptor1: fx.Tensor, current_rows: fx.Tensor, extend0: fx.Tensor, extend1: fx.Tensor, prefix_length: fx.Int32, extend_length: fx.Int32, prefix_tiles: fx.Int32, extend_rows: fx.Int32, wave: fx.Int32, tile_index: fx.Int32):
        is_prefix = tile_index < prefix_tiles
        relative_tile = is_prefix.select(tile_index, tile_index - prefix_tiles)
        valid_rows = is_prefix.select(prefix_length, extend_length) - (relative_tile * 64 + wave * 16)
        if (valid_rows < 16) | (tile_index == prefix_tiles):
            if (tile_index == prefix_tiles) & (prefix_tiles > 0) & (extend_length > 0):
                descriptor0.store(extend0.load())
                descriptor1.store(extend1.load())
                current_rows.store(fx.Vector.from_elements([extend_rows], fx.Int32))
            ids = fixed_ids.load()
            fixed_ids.store(fx.Vector.from_elements([(fx.Int32(item) < valid_rows).select(ids[item], _scalar(current_rows)) for item in range_constexpr(16)], fx.Int32))
        for phase in range_constexpr(2):
            ids = fixed_ids.load()
            base = descriptor0.load()
            offset = (tile_index % slots * slot_pitch + phase * 8 * pitch) * 2
            dgroup0 = fx.Vector.from_elements([base[0], base[1] + offset, base[2], base[3]], fx.Int32).ir_value()
            dgroup2 = fx.Vector.from_elements([ids[phase * 8 + item] for item in range_constexpr(4)], fx.Int32).ir_value()
            dgroup3 = fx.Vector.from_elements([ids[phase * 8 + 4 + item] for item in range_constexpr(4)], fx.Int32).ir_value()
            descriptor = tdm_ops.TDMGatherDescriptor(dgroup0, descriptor1.load().ir_value(), dgroup2, dgroup3)
            tdm_ops.tensor_load_gather(descriptor, cache_policy=0)

    @flyc.jit
    def _mask_score(scores: fx.Tensor, prefix_length: fx.Int32, extend_length: fx.Int32, prefix_tiles: fx.Int32, rotation: fx.Int32, half: fx.Int32, sequence: fx.Int32):
        is_prefix = sequence < prefix_tiles
        valid_length = is_prefix.select(prefix_length, extend_length)
        relative_tile = is_prefix.select(sequence, sequence - prefix_tiles)
        if (relative_tile + 1) * 64 > valid_length:
            relative_base = valid_length - 1 - relative_tile * 64 - half * 8
            values = scores.load()
            scores.store(fx.Vector.from_elements([(fx.Int32(item % 8) > relative_base - (item // 8 * 16 + rotation * 32) % 64).select(fx.Float32(float('-inf')), values[item]) for item in range_constexpr(32)], fx.Float32))
        fx.rocdl.sched_barrier(0)

    @flyc.jit
    def _rescale(output: fx.Tensor, maximum: fx.Tensor, summed: fx.Tensor, head_maximum: fx.Tensor, below: fx.Tensor):
        if _scalar(below) == 0:
            factor = _exp2(_scalar(maximum) - _scalar(head_maximum))
            maximum.store(head_maximum.load())
            summed.store(summed.load() * factor)
            output.store(output.load() * factor)

    @flyc.kernel(known_block_size=(128, 1, 1))
    def native_opus_h64_primary_main112_s1_r2_tailrawselect_r1(args: PackedMainPrimary):
        tokens = fx.Int32(args.field('N'))
        prefix_rows = fx.Int32(args.field('total_pages'))
        extend_rows = fx.Int32(args.field('total_tokens'))
        scale = fx.Float32(args.field('softmax_scale'))
        qo_n = fx.Int32(args.field('stride_qo_n'))
        qo_h = fx.Int32(args.field('stride_qo_h'))
        kv_stride = fx.Int32(args.field('stride_kv_page'))
        query = _main_global_view(args.field('q_ptr'), fx.BFloat16, (tokens, heads, width), (qo_n, qo_h, 1), 2)
        prefix = _main_global_view(args.field('unified_kv_ptr'), fx.BFloat16, (prefix_rows, width), (kv_stride, 1), 2)
        extend = _main_global_view(args.field('kv_ptr'), fx.BFloat16, (extend_rows, width), (kv_stride, 1), 2)
        sink = _main_global_view(args.field('attn_sink_ptr'), fx.Float32, heads, 1, 4)
        output = _main_global_view(args.field('out_ptr'), fx.BFloat16, (tokens, heads, width), (qo_n, qo_h, 1), 2)
        prefix_ids = _main_global_view(args.field('kv_indices_prefix'), fx.Int32, 2147483647, 1, 4)
        prefix_ptr = _main_global_view(args.field('kv_indptr_prefix'), fx.Int32, tokens + 1, 1, 4)
        extend_ids = _main_global_view(args.field('kv_indices_extend'), fx.Int32, 2147483647, 1, 4)
        extend_ptr = _main_global_view(args.field('kv_indptr_extend'), fx.Int32, tokens + 1, 1, 4)
        _llvm.inline_asm(T.i32, [], 's_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 2, 1), 1\ns_mov_b32 $0, 0', '=s', has_side_effects=True)
        token, split, thread = (fx.block_idx.x, fx.block_idx.z, fx.thread_idx.x)
        lane, wave = (thread % 32, uniform(thread // 32))
        half, rotation = (lane // 16, wave % 2)
        head = wave * 16 + lane % 16
        shared = fx.SharedAllocator().allocate(Scratch)
        tile = shared.values.peek().view(fx.make_layout(elements, 1))
        atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
        stage_query_tdm(query, tile, token * heads + wave * 16, wave * query_sector, tokens * heads)
        tdm_ops.tensor_wait(0)
        queries = _registers(fx.Vector.filled(256, 0.0, fx.BFloat16), 256, fx.BFloat16)
        for item in range_constexpr(16):
            operand = _pair(tile, wave * query_sector + lane % 16 * pitch + half * 8 + item * 32)
            _window(queries, item, 16).store(operand.load())
        fx.rocdl.s_wait_dscnt(0)
        fx.gpu.barrier()
        output_regs = _registers(fx.Vector.filled(256, 0.0, fx.Float32), 256, fx.Float32)
        score_regs = [_registers(fx.Vector.filled(32, 0.0, fx.Float32), 32, fx.Float32) for _ in range_constexpr(2)]
        key_regs = [_registers(fx.Vector.filled(256, 0.0, fx.BFloat16), 256, fx.BFloat16) for _ in range_constexpr(2)]
        value_regs = [_registers(fx.Vector.filled(256, 0.0, fx.BFloat16), 256, fx.BFloat16) for _ in range_constexpr(2)]
        probability_regs = _registers(fx.Vector.filled(32, 0.0, fx.BFloat16), 32, fx.BFloat16)
        maximum_state = _registers(fx.Vector.from_elements([fx.Float32(-3.4028234663852886e+38)], fx.Float32), 1, fx.Float32)
        sum_state = _registers(fx.Vector.filled(1, 0.0, fx.Float32), 1, fx.Float32)
        head_maximum = _registers(fx.Vector.filled(1, 0.0, fx.Float32), 1, fx.Float32)
        below_state = _registers(fx.Vector.filled(1, 0, fx.Int32), 1, fx.Int32)
        temperature_scale = scale * fx.Float32(1.44269504089)
        prefix_begin, prefix_end = (uniform(prefix_ptr[token]), uniform(prefix_ptr[token + 1]))
        extend_begin, extend_end = (uniform(extend_ptr[token]), uniform(extend_ptr[token + 1]))
        prefix_length, extend_length = (prefix_end - prefix_begin, extend_end - extend_begin)
        prefix_tiles = uniform(fx.ceildiv(prefix_length, 64))
        total_tiles = prefix_tiles + uniform(fx.ceildiv(extend_length, 64))
        prefix_index_resource = _native_raw_resource(get_buffer_rsrc(make_buffer_ptr(fx.add_offset(fx.get_iter(prefix_ids), prefix_begin), num_records_bytes=fx.Int64(prefix_length) * 4)))
        extend_index_resource = _native_raw_resource(get_buffer_rsrc(make_buffer_ptr(fx.add_offset(fx.get_iter(extend_ids), extend_begin), num_records_bytes=fx.Int64(extend_length) * 4)))
        prefix_template = make_tensor_gather_descriptor(global_ptr=prefix, lds_memref=tile, row_indices=[fx.Int32(0) for _ in range_constexpr(8)], row_width=512, tensor_dim0=512, tensor_dim1=prefix_rows, stride=512, elem_bytes=2, pad_interval=512, pad_amount=8, index_size=32, gather_tile_dim1=8, lds_byte_offset=fx.Index((wave // 2 * segment_pitch + wave % 2 * 16 * pitch) * 2))
        extend_template = make_tensor_gather_descriptor(global_ptr=extend, lds_memref=tile, row_indices=[fx.Int32(0) for _ in range_constexpr(8)], row_width=512, tensor_dim0=512, tensor_dim1=extend_rows, stride=512, elem_bytes=2, pad_interval=512, pad_amount=8, index_size=32, gather_tile_dim1=8, lds_byte_offset=fx.Index((wave // 2 * segment_pitch + wave % 2 * 16 * pitch) * 2))
        descriptor0 = _registers(fx.Vector(prefix_template.dgroup0), 4, fx.Int32)
        descriptor1 = _registers(fx.Vector(prefix_template.dgroup1), 8, fx.Int32)
        current_rows = _registers(fx.Vector.from_elements([prefix_rows], fx.Int32), 1, fx.Int32)
        row_ids = _registers(fx.Vector.filled(16, 0, fx.Int32), 16, fx.Int32)
        fixed_ids = _registers(fx.Vector.filled(16, 0, fx.Int32), 16, fx.Int32)
        extend_descriptor0 = _registers(fx.Vector(extend_template.dgroup0), 4, fx.Int32)
        extend_descriptor1 = _registers(fx.Vector(extend_template.dgroup1), 8, fx.Int32)

        def load_ids(tile_index, final_prefetch=False):
            is_prefix = tile_index < prefix_tiles
            resource = _llvm.SelectOp(fx.Boolean(is_prefix).ir_value(), prefix_index_resource.ir_value(), extend_index_resource.ir_value()).result
            relative_tile = is_prefix.select(tile_index, tile_index - prefix_tiles)
            row_ids.store(_load_native_ids(resource, relative_tile * 64 + wave * 16, final_prefetch))

        def issue_ready(tile_index):
            _issue_ready(tile, fixed_ids, descriptor0, descriptor1, current_rows, extend_descriptor0, extend_descriptor1, prefix_length, extend_length, prefix_tiles, extend_rows, wave, tile_index)

        def mask_score(bank, sequence):
            _mask_score(score_regs[bank], prefix_length, extend_length, prefix_tiles, rotation, half, sequence)

        def rescale():
            _rescale(output_regs, maximum_state, sum_state, head_maximum, below_state)

        def load_k(block, bank, sequence):
            operands = load_k_stage(tile, sequence, rotation, block)
            for item in range_constexpr(16):
                operand = _native_bank_operand(operands[item].load(), 512 + bank * 128 + item * 8)
                _window(key_regs[bank], item, 16).store(operand)

        def load_v(stage, bank, sequence):
            operands = load_v_stage(tile, sequence, rotation, stage)
            for item in range_constexpr(16):
                operand = _native_bank_operand(operands[item], 768 + bank * 128 + item * 8)
                _window(value_regs[bank], item, 16).store(operand)

        def cast_probability(bank):
            probability_regs.store(score_regs[bank].load().to(fx.BFloat16))

        def softmax_head(bank):
            candidate = row_max(score_regs[bank]) * temperature_scale
            previous = _scalar(maximum_state)
            below = fx.Int32(fx.rocdl.ballot(T.i32, candidate - previous <= 8.0)) == _native_exec_lo()
            below_state.store(fx.Vector.from_elements([below.select(fx.Int32(1), fx.Int32(0))], fx.Int32))
            head_maximum.store(fx.Vector.from_elements([below.select(previous, fx.maxnumf(previous, candidate))], fx.Float32))

        def compute_qk(destination, previous, fused, sequence, prefetch_sequence, sum_state, final_prefetch=False):
            fixed_ids.store(_wait_ids512(row_ids.load()))
            issue_ready(prefetch_sequence)
            load_ids(prefetch_sequence + 1, final_prefetch)
            for stage in range_constexpr(4):
                bank = stage % 2
                _window(score_regs[destination], stage, 8).store(fx.Vector.filled(8, 0.0, fx.Float32))
                for item in range_constexpr(16):
                    fx.gemm(atom, _window(score_regs[destination], stage, 8), _window(key_regs[bank], item, 16), _window(queries, item, 16), _window(score_regs[destination], stage, 8))
                if stage + 1 < 4:
                    load_k(stage + 1, (stage + 1) % 2, sequence)
                if fused:
                    if stage == 0:
                        exp_slice(score_regs[previous], 2, 4)
                    if stage == 1:
                        sum_state.store(fx.Vector.from_elements([_scalar(sum_state) + row_sum(score_regs[previous])], fx.Float32))
                    if stage == 2:
                        cast_probability(previous)
                    if stage == 3:
                        load_v(0, 0, sequence - 1)
                if stage + 1 < 4 or (fused and stage == 3):
                    close_stage(32, 16)
                fx.rocdl.sched_barrier(0)

        def compute_pv(current, fused, previous_sequence):
            for stage in range_constexpr(4):
                bank, stage_n, stage_k = (stage % 2, stage % 2, stage // 2)
                if fused and stage == 3:
                    fx.rocdl.s_wait_dscnt(0)
                    tdm_ops.tensor_wait(2)
                    fx.gpu.barrier()
                    load_k(0, 0, previous_sequence + 2)
                if fused and stage == 0:
                    softmax_head(current)
                if fused and stage == 1:
                    scale_sub(score_regs[current], temperature_scale, _scalar(head_maximum))
                if fused and stage == 2:
                    exp_slice(score_regs[current], 0, 2)
                for item in range_constexpr(16):
                    destination = stage_n * 16 + item
                    fx.gemm(atom, _window(output_regs, destination, 8), _window(value_regs[bank], item, 16), _window(probability_regs, stage_k, 16), _window(output_regs, destination, 8))
                if fused and stage == 3:
                    close_stage(32, 16)
                    fx.rocdl.sched_barrier(0)
                if stage + 1 < 4:
                    load_v(stage + 1, (stage + 1) % 2, previous_sequence)
                    close_stage(32, 16)
                    fx.rocdl.sched_barrier(0)
            if fused:
                rescale()
        if total_tiles > 0:
            if prefix_tiles == 0:
                descriptor0.store(fx.Vector(extend_template.dgroup0))
                descriptor1.store(fx.Vector(extend_template.dgroup1))
                current_rows.store(fx.Vector.from_elements([extend_rows], fx.Int32))
            load_ids(fx.Int32(0))
            fixed_ids.store(_wait_ids512(row_ids.load()))
            load_ids(fx.Int32(1))
            issue_ready(fx.Int32(0))
            fixed_ids.store(_wait_ids512(row_ids.load()))
            issue_ready(fx.Int32(1))
            load_ids(fx.Int32(2))
            tdm_ops.tensor_wait(2)
            fx.gpu.barrier()
            load_k(0, 0, fx.Int32(0))
            compute_qk(0, 0, False, fx.Int32(0), fx.Int32(2), sum_state)
            mask_score(0, fx.Int32(0))
            tdm_ops.tensor_wait(2)
            fx.gpu.barrier()
            load_k(0, 0, fx.Int32(1))
            softmax_head(0)
            scale_sub(score_regs[0], temperature_scale, _scalar(head_maximum))
            exp_slice(score_regs[0], 0, 2)
            rescale()
            for sequence in range(fx.Int32(1), total_tiles - 1, fx.Int32(2)):
                compute_qk(1, 0, True, sequence, sequence + 2, sum_state)
                mask_score(1, sequence)
                compute_pv(1, True, sequence - 1)
                compute_qk(0, 1, True, sequence + 1, sequence + 3, sum_state)
                mask_score(0, sequence + 1)
                compute_pv(0, True, sequence)
            tail_sequence = fx.Int32(1) + (total_tiles - 1) // 2 * 2
            if tail_sequence < total_tiles:
                compute_qk(1, 0, True, tail_sequence, tail_sequence + 2, sum_state, True)
                mask_score(1, tail_sequence)
                compute_pv(1, True, tail_sequence - 1)
                for item in range_constexpr(4):
                    _window(score_regs[0], item, 8).store(_window(score_regs[1], item, 8).load())
            exp_slice(score_regs[0], 2, 4)
            sum_state.store(fx.Vector.from_elements([_scalar(sum_state) + row_sum(score_regs[0])], fx.Float32))
            cast_probability(0)
            load_v(0, 0, total_tiles - 1)
            compute_pv(0, False, total_tiles - 1)
        maximum, summed = (_scalar(maximum_state), _scalar(sum_state))
        sink_log2 = fx.Float32(sink[head]) * fx.Float32(1.44269504089)
        final_maximum = fx.maxnumf(maximum, sink_log2)
        alpha = _exp2(maximum - final_maximum)
        final_sum = summed * alpha + _exp2(sink_log2 - final_maximum)
        inverse = (final_sum > 0.0).select(alpha / final_sum, fx.Float32(0.0))
        tdm_ops.tensor_wait(0)
        fx.rocdl.s_wait_dscnt(0)
        fx.gpu.barrier()
        for chunk in range_constexpr(chunks):
            offset = wave * query_sector + lane % 16 * pitch + half * 64 + chunk // 8 * 128 + chunk % 8 * 8
            fx.add_offset(fx.get_iter(tile), offset).store((_window(output_regs, chunk, 8).load() * inverse).to(fx.BFloat16))
        fx.rocdl.s_wait_dscnt(0)
        stage_output_tdm(output, tile, token * heads + wave * 16, wave * query_sector)

    @flyc.jit
    def launch(query: fx.Pointer, prefix: fx.Pointer, extend: fx.Pointer, sink: fx.Pointer, output: fx.Pointer, prefix_ptr: fx.Pointer, prefix_ids: fx.Pointer, extend_ptr: fx.Pointer, extend_ids: fx.Pointer, tokens: fx.Int32, runtime_heads: fx.Int32, runtime_width: fx.Int32, prefix_rows: fx.Int32, extend_rows: fx.Int32, qo_n: fx.Int32, qo_h: fx.Int32, kv_stride: fx.Int32, scale: fx.Float32, stream: fx.Stream):
        args = pack_main_primary((query, prefix, extend, sink, output, prefix_ptr, prefix_ids, extend_ptr, extend_ids), (tokens, runtime_heads, runtime_width, prefix_rows, extend_rows, qo_n, qo_h, kv_stride, scale))
        native_opus_h64_primary_main112_s1_r2_tailrawselect_r1(args).launch(grid=(tokens, 1, 1), block=(128, 1, 1), stream=stream)
    return flyc.compile[{'llvm_options': {'amdgpu-expert-scheduling-mode': True, 'amdgpu-sched-strategy': 'coexec'}}](launch)
