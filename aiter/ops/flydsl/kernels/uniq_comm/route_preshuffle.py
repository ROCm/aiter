# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Two-kernel receive routing and M16/M128 FP4 input preshuffle."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl._mlir import ir
from flydsl.expr.rocdl.tdm_ops import tensor_load_gather
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.tdm_gather_shim import make_tensor_gather_descriptor
from aiter.ops.flydsl.kernels import communication_ops_utils as comm
from flydsl.expr import const_expr, range_constexpr

from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_base_i64,
    buf_copy_load as load,
    buf_copy_store as store,
    buf_scalar_load,
    ptr_buf_tensor as view,
)


@flyc.jit
def _copy_row(payload: fx.Pointer, scales: fx.Pointer, output: fx.Pointer,
              output_scales: fx.Pointer, source: fx.Int32, destination: fx.Int32,
              hidden: fx.Constexpr[int], threads: fx.Constexpr[int],
              padding: fx.Constexpr[bool]):
    tid = fx.thread_idx.x
    groups = threads // 16
    payload_vectors, scale_dwords = hidden // 32, hidden // 128
    qb = view(payload, fx.Int32, unit_elems=4, unit_stride=1)
    sb = view(scales)
    ob = view(output, fx.Int32, unit_elems=4, unit_stride=1)
    os = view(output_scales)
    for part in range_constexpr((payload_vectors + groups - 1) // groups):
        k32 = part * groups + tid // 16
        if k32 < payload_vectors:
            if const_expr(padding):
                value = fx.Vector.filled(4, 0, fx.Int32)
            else:
                value = load(qb, source * (hidden // 8) + k32 * 4, fx.Int32, 4)
            offset = ((destination // 16 * payload_vectors + k32) * 16
                      + destination % 16) * 4
            store(ob, offset, value, fx.Int32, 4)
    for part in range_constexpr((scale_dwords + groups - 1) // groups):
        k128 = part * groups + tid // 16
        if k128 < scale_dwords:
            if const_expr(padding):
                value = fx.Int32(0x7F7F7F7F)
            else:
                value = load(sb, source * scale_dwords + k128)
            # Eight M16 tiles share each scale group in the frozen GEMM ABI.
            offset = ((destination // 128 * scale_dwords + k128) * 128
                      + destination % 128)
            store(os, offset, value)


@flyc.jit
def _copy_tile_coalesced(payload: fx.Pointer, scales: fx.Pointer,
                         output: fx.Pointer, output_scales: fx.Pointer,
                         staging: fx.Pointer, source: fx.Int32,
                         valid: fx.Boolean, destination: fx.Int32,
                         hidden: fx.Constexpr[int], threads: fx.Constexpr[int]):
    """Read complete row segments, then transpose the M16 tile through LDS.

    Every wave has the same sixteen source indices in its first sixteen lanes.
    A wave reads consecutive K values for one source row at a time. After the
    WG barrier, the existing output-aligned mapping writes the frozen M16/M128
    ABI. Padding participates in both barriers and never reads its source.
    """
    tid = fx.thread_idx.x
    wave, lane = tid // 32, tid % 32
    wave_count, groups = threads // 32, threads // 16
    payload_dwords, scale_dwords = hidden // 8, hidden // 128
    payload_vectors = payload_dwords // 4
    scale_base = 16 * payload_dwords
    qb = view(payload, fx.Int32, unit_elems=4, unit_stride=1)
    sb = view(scales)
    ob = view(output, fx.Int32, unit_elems=4, unit_stride=1)
    os = view(output_scales)
    units = fx.make_view(staging, fx.make_layout((scale_base + 16 * scale_dwords, 4), (1, 1)))
    scalar_units = fx.make_view(staging, fx.make_layout((scale_base + 16 * scale_dwords, 1), (1, 1)))
    copy128 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
    copy32 = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32)
    for row_part in range_constexpr(16 // wave_count):
        local_row = row_part * wave_count + wave
        row_source = fx.gpu.shuffle_idx(source, local_row, 32)
        row_valid = fx.gpu.shuffle_idx(fx.Int32(valid), local_row, 32) != 0
        for part in range_constexpr((payload_vectors + 31) // 32):
            vector = part * 32 + lane
            if vector < payload_vectors:
                value = fx.Vector.filled(4, 0, fx.Int32)
                if row_valid:
                    value = load(qb, row_source * payload_dwords + vector * 4, fx.Int32, 4)
                fragment = fx.make_rmem_tensor(4, fx.Int32)
                fragment.store(value)
                fx.copy(copy128, fragment,
                        fx.slice(units, (local_row * payload_dwords + vector * 4, None)))
        for part in range_constexpr((scale_dwords + 31) // 32):
            column = part * 32 + lane
            if column < scale_dwords:
                value = fx.Int32(0x7F7F7F7F)
                if row_valid:
                    value = fx.Int32(load(sb, row_source * scale_dwords + column))
                fragment = fx.make_rmem_tensor(1, fx.Int32)
                fragment.store(fx.Vector.from_elements([value], fx.Int32))
                fx.copy(copy32, fragment,
                        fx.slice(scalar_units, (scale_base + local_row * scale_dwords + column, None)))
    fx.gpu.barrier()
    row = tid % 16
    for part in range_constexpr((payload_vectors + groups - 1) // groups):
        column = part * groups + tid // 16
        if column < payload_vectors:
            fragment = fx.make_rmem_tensor(4, fx.Int32)
            fx.copy(copy128, fx.slice(units, (row * payload_dwords + column * 4, None)), fragment)
            offset = ((destination // 16 * payload_vectors + column) * 16 + row) * 4
            store(ob, offset, fragment.load(), fx.Int32, 4)
    for part in range_constexpr((scale_dwords + groups - 1) // groups):
        column = part * groups + tid // 16
        if column < scale_dwords:
            value = fx.Int32(fx.ptr_load(staging + scale_base + row * scale_dwords + column))
            output_row = destination + row
            offset = (output_row // 128 * scale_dwords + column) * 128 + output_row % 128
            store(os, offset, value)
    # All LDS reads finish before the next M16 tile reuses this allocation.
    fx.gpu.barrier()


@flyc.jit
def _copy_tile_regtranspose(payload: fx.Pointer, scales: fx.Pointer,
                            output: fx.Pointer, output_scales: fx.Pointer,
                            source: fx.Int32, valid: fx.Boolean,
                            destination: fx.Int32, hidden: fx.Constexpr[int],
                            threads: fx.Constexpr[int], prefetch: fx.Constexpr[int]):
    # A wave reads eight source rows x four K32 vectors (64 bytes per row).
    # Four indexed wave shuffles transpose its 8x4 vector matrix into the
    # output M16 ABI. No LDS allocation or WG-wide copy barrier is needed.
    tid = fx.thread_idx.x
    wave, lane = tid // 32, tid % 32
    wave_count = threads // 32
    payload_vectors, scale_dwords = hidden // 32, hidden // 128
    qb = view(payload, fx.Int32, unit_elems=4, unit_stride=1)
    sb = view(scales)
    ob = view(output, fx.Int32, unit_elems=4, unit_stride=1)
    os = view(output_scales)
    input_row = wave % 2 * 8 + lane // 4
    source_row = fx.gpu.shuffle_idx(source, input_row, 32)
    source_valid = fx.gpu.shuffle_idx(fx.Int32(valid), input_row, 32) != 0
    output_row = wave % 2 * 8 + lane % 8
    transpose_lane = lane % 8 * 4 + lane // 8
    for batch in range_constexpr((payload_vectors + wave_count * 2 * prefetch - 1)
                                     // (wave_count * 2 * prefetch)):
        loaded = []
        for item in range_constexpr(prefetch):
            part = batch * prefetch + item
            first_k32 = (part * (wave_count // 2) + wave // 2) * 4
            input_k32 = first_k32 + lane % 4
            values = fx.Vector.filled(4, 0, fx.Int32)
            if source_valid & (input_k32 < payload_vectors):
                values = load(qb, source_row * (hidden // 8) + input_k32 * 4, fx.Int32, 4)
            loaded.append(values)
        # FlyDSL 0.5 exposes this compiler scheduling primitive through ROCDL.
        # Keep each load batch before the indexed permutes and output stores;
        # the prior candidate emitted one dependent load/transpose group at a time.
        fx.rocdl.sched_barrier(0)
        for item in range_constexpr(prefetch):
            part = batch * prefetch + item
            first_k32 = (part * (wave_count // 2) + wave // 2) * 4
            values = loaded[item]
            transposed = fx.Vector.from_elements(
                [fx.gpu.shuffle_idx(values[dword], transpose_lane, 32)
                 for dword in range_constexpr(4)], fx.Int32)
            output_k32 = first_k32 + lane // 8
            if output_k32 < payload_vectors:
                offset = ((destination // 16 * payload_vectors + output_k32) * 16 + output_row) * 4
                store(ob, offset, transposed, fx.Int32, 4)
    groups = threads // 16
    for part in range_constexpr((scale_dwords + groups - 1) // groups):
        k128 = part * groups + tid // 16
        if k128 < scale_dwords:
            value = fx.Int32(0x7F7F7F7F)
            if valid:
                value = fx.Int32(load(sb, source * scale_dwords + k128))
            row = destination + tid % 16
            offset = (row // 128 * scale_dwords + k128) * 128 + row % 128
            store(os, offset, value)


@flyc.jit
def _fill_padded_m16(output: fx.Pointer, output_scales: fx.Pointer,
                     destination: fx.Int32, hidden: fx.Constexpr[int],
                     threads: fx.Constexpr[int]):
    # A fully padded tile has no input row. Its ABI requires zero FP4
    # payload and E8M0 0x7F scales, not zero scale bytes. Global stores
    # consume only registers and do not overwrite a live ASYNC LDS source.
    tid = fx.thread_idx.x
    vectors, scale_dwords = hidden // 32, hidden // 128
    ob = view(output, fx.Int32, unit_elems=4, unit_stride=1)
    os = view(output_scales)
    zero = fx.Vector.filled(4, 0, fx.Int32)
    for part in range_constexpr((16 * vectors + threads - 1) // threads):
        unit = part * threads + tid
        if unit < 16 * vectors:
            store(ob, destination // 16 * vectors * 64 + unit * 4,
                  zero, fx.Int32, 4, cache_modifier=23)
    for part in range_constexpr((16 * scale_dwords + threads - 1) // threads):
        unit = part * threads + tid
        if unit < 16 * scale_dwords:
            row, column = unit % 16, unit // 16
            absolute = destination + row
            offset = (absolute // 128 * scale_dwords + column) * 128 + absolute % 128
            store(os, offset, fx.Int32(0x7F7F7F7F), cache_modifier=23)


@flyc.jit
def _store_apre_async_gvs(output: fx.Pointer, staging: fx.Pointer,
                          source_row: fx.Int32, destination: fx.Int32,
                          hidden: fx.Constexpr[int], threads: fx.Constexpr[int],
                          group: fx.Constexpr[int]):
    # The stable ASYNC intrinsic emits GV 64-bit VADDR pairs in cycle157 ISA.
    # CDNA5 ISA 10.8.1 allows a uniform SGPR base and unsigned VGPR offset.
    # Use the existing padded LDS layout and identical APRE output order.
    # Preserve address operands through XNACK translation/replay before
    # reusing them; ASYNC retirement remains at the caller's LDS boundary.
    tid = fx.thread_idx.x
    vectors, payload_dwords = hidden // 32, hidden // 8
    parts = 16 * vectors // threads
    base = fx.Int64(buf_base_i64(output)) + fx.Int64(destination) * (hidden // 2)
    local_base = fx.Int32(fx.ptrtoint(staging))
    offset = fx.Uint32(tid * 16)
    for batch in range_constexpr((parts + group - 1) // group):
        operands = [base.ir_value()]
        instructions = []
        count = min(group, parts - batch * group)
        for item in range_constexpr(count):
            unit = (batch * group + item) * threads + tid
            column = unit // 16
            word = source_row * payload_dwords + column * 4
            local = local_base + (word + word // 256 * 8) * 4
            # INST_OFFSET also applies to LDS; subtract it from the immutable local address.
            immediate = (batch * group + item) * threads * 16
            local = local - immediate
            operands.extend([offset.ir_value(), local.ir_value()])
            instructions.append(
                f"global_store_async_from_lds_b128 ${1 + item * 2}, ${2 + item * 2}, $0 offset:{immediate} "
                "th:TH_STORE_NT scope:SCOPE_DEV")
        instructions.append("s_wait_xcnt 0")
        llvm.InlineAsmOp(res=None, operands_=operands,
            asm_string="\n".join(instructions),
            constraints="s," + "v," * (2 * count) + "~{memory}",
            has_side_effects=True, is_align_stack=False)


@flyc.jit
def _copy_tile_tdm_reference(payload: fx.Pointer, scales: fx.Pointer,
                   output: fx.Pointer, output_scales: fx.Pointer,
                   staging: fx.Pointer, source: fx.Int32, valid: fx.Boolean,
                   destination: fx.Int32, hidden: fx.Constexpr[int],
                   rows: fx.Constexpr[int], capacity: fx.Constexpr[int],
                   threads: fx.Constexpr[int], tensor_output: fx.Constexpr[bool],
                   lds_pad: fx.Constexpr[int], payload_cpol: fx.Constexpr[int],
                   scale_cpol: fx.Constexpr[int]):
    # The input descriptor always names the entire receive tensor. Only its
    # coordinate changes per wave, avoiding a different descriptor base for
    # each source row. Each wave owns disjoint row-major LDS rows.
    tid = fx.thread_idx.x
    wave, lane = tid // 32, tid % 32
    waves = threads // 32
    payload_dwords, scale_dwords = hidden // 8, hidden // 128
    payload_vectors = hidden // 32
    q_pitch, s_pitch = payload_dwords + lds_pad, scale_dwords + lds_pad
    q_tile, s_tile = (1, payload_dwords), (1, scale_dwords)
    q_layout = fx.make_layout(q_tile, (q_pitch, 1))
    s_layout = fx.make_layout(s_tile, (s_pitch, 1))
    ptype = fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 16)
    gq = fx.make_view(fx.inttoptr(ptype, buf_base_i64(payload)),
                      fx.make_layout((rows, payload_dwords), (payload_dwords, 1)))
    gs = fx.make_view(fx.inttoptr(ptype, buf_base_i64(scales)),
                      fx.make_layout((rows, scale_dwords), (scale_dwords, 1)))
    q_atom, q_coordinates = fx.rocdl.cdna5.make_tiled_tdm_atom(
        fx.rocdl.TensorLoad(cache_modifier=payload_cpol), gq, q_layout, q_tile, num_warps=1)
    s_atom, s_coordinates = fx.rocdl.cdna5.make_tiled_tdm_atom(
        fx.rocdl.TensorLoad(cache_modifier=scale_cpol), gs, s_layout, s_tile, num_warps=1)
    copy128 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
    qp, sp = staging, staging + 16 * q_pitch
    q_units = fx.make_view(qp, fx.make_layout((16 * q_pitch, 4), (1, 1)))
    for part in range_constexpr(16 // waves):
        row = part * waves + wave
        row_source = fx.gpu.shuffle_idx(source, row, 32)
        row_valid = fx.gpu.shuffle_idx(fx.Int32(valid), row, 32) != 0
        if row_valid:
            q_box = fx.make_view(qp + row * q_pitch,
                                 fx.make_layout((q_tile, 1), ((q_pitch, 1), q_pitch)))
            s_box = fx.make_view(sp + row * s_pitch,
                                 fx.make_layout((s_tile, 1), ((s_pitch, 1), s_pitch)))
            qs, qg = fx.rocdl.cdna5.tdm_partition(q_atom, 0, fx.make_layout(1, 1), q_box,
                fx.zipped_divide(q_coordinates, q_tile)[None, (row_source, None)])
            ss, sg = fx.rocdl.cdna5.tdm_partition(s_atom, 0, fx.make_layout(1, 1), s_box,
                fx.zipped_divide(s_coordinates, s_tile)[None, (row_source, None)])
            fx.copy(q_atom, qg[None, 0], qs[None, 0])
            fx.copy(s_atom, sg[None, 0], ss[None, 0])
        else:
            for batch in range_constexpr((payload_vectors + 31) // 32):
                unit = batch * 32 + lane
                if unit < payload_vectors:
                    fragment = fx.make_rmem_tensor(4, fx.Int32)
                    fragment.store(fx.Vector.filled(4, 0, fx.Int32))
                    fx.copy(copy128, fragment,
                            fx.slice(q_units, (row * q_pitch + unit * 4, None)))
            for batch in range_constexpr((scale_dwords + 31) // 32):
                column = batch * 32 + lane
                if column < scale_dwords:
                    fx.ptr_store(fx.Int32(0x7F7F7F7F), sp + row * s_pitch + column)
    fx.rocdl.s_wait_tensorcnt(0)
    fx.gpu.barrier()
    if const_expr(tensor_output):
        # Each innermost global and LDS dimension is the same 16-byte vector.
        # Outer strides represent APRE's row/K32 ordering without new buffers.
        tile = (1, 16, payload_vectors, 4)
        layout = fx.make_layout(tile, (16 * q_pitch, q_pitch, 4, 1))
        output_view = fx.make_view(fx.inttoptr(ptype, buf_base_i64(output)),
            fx.make_layout((capacity // 16, 16, payload_vectors, 4),
                           (16 * payload_dwords, 4, 64, 1)))
        atom, coordinates = fx.rocdl.cdna5.make_tiled_tdm_atom(
            fx.rocdl.TensorStore(cache_modifier=23), output_view, layout, tile, num_warps=waves)
        box = fx.make_view(qp, fx.make_layout((tile, 1),
            ((16 * q_pitch, q_pitch, 4, 1), 16 * payload_dwords)))
        smem, gmem = fx.rocdl.cdna5.tdm_partition(atom, wave, fx.make_layout(waves, 1), box,
            fx.zipped_divide(coordinates, tile)[None, (destination // 16, 0, 0, None)])
        fx.copy(atom, smem[None, 0], gmem[None, 0])
    else:
        for part in range_constexpr((16 * payload_vectors + threads - 1) // threads):
            unit = part * threads + tid
            if unit < 16 * payload_vectors:
                row, column = unit % 16, unit // 16
                fragment = fx.make_rmem_tensor(4, fx.Int32)
                fx.copy(copy128, fx.slice(q_units, (row * q_pitch + column * 4, None)), fragment)
                offset = ((destination // 16 * payload_vectors + column) * 16 + row) * 4
                store(view(output, fx.Int32, unit_elems=4, unit_stride=1), offset,
                      fragment.load(), fx.Int32, 4, cache_modifier=23)
    for part in range_constexpr((16 * scale_dwords + threads - 1) // threads):
        unit = part * threads + tid
        if unit < 16 * scale_dwords:
            row, column = unit % 16, unit // 16
            value = fx.Int32(fx.ptr_load(sp + row * s_pitch + column))
            output_row = destination + row
            offset = (output_row // 128 * scale_dwords + column) * 128 + output_row % 128
            store(view(output_scales), offset, value, cache_modifier=23)
    fx.rocdl.s_wait_tensorcnt(0)
    fx.gpu.barrier()


@flyc.jit
def _lds_reuse_barrier():
    # The typed gpu.barrier emits a global-memory fence, visible as
    # s_wait_storecnt in the production ATT. These output stores target
    # disjoint global rows, consumed only after the kernel boundary. Keep
    # DS retirement and the stable wave-counted WG signal/wait for LDS reuse.
    fx.rocdl.s_wait_dscnt(0)
    fx.rocdl.s_barrier_signal(-1)
    fx.rocdl.s_barrier_wait(0xffff)




def _sort_dpp_min(value, control):
    value = fx.Int32(value)
    # FlyDSL 0.5 has no fused DPP unsigned-minimum shuffle atom.
    # Shader Guide 4.6.9/Table 56 permits these 32-bit VOP2 row/quad
    # permutations, preserving exact unsigned keys without DS traffic.
    return fx.Int32(llvm.inline_asm(fx.Int32.ir_type, [value.ir_value()],
        "v_min_u32 $0, $1, $1 " + control, "=v,v", has_side_effects=False))


def _sort_dpp_max(value, control):
    value = fx.Int32(value)
    return fx.Int32(llvm.inline_asm(fx.Int32.ir_type, [value.ir_value()],
        "v_max_u32 $0, $1, $1 " + control, "=v,v", has_side_effects=False))


def _sort_inverse_permute(identity, lane):
    # FlyDSL 0.5 exposes gather ds_bpermute, but not forward ds_permute.
    # CDNA5 ISA 11.2.3 and 15.15: byte indices scatter source lane IDs.
    # The two M16 halves use disjoint destinations; no collision is possible.
    index = fx.Int32((identity | (lane & fx.Int32(16))) << 2)
    value = fx.Int32(lane & fx.Int32(15))
    return fx.Int32(llvm.inline_asm(fx.Int32.ir_type,
        [index.ir_value(), value.ir_value()],
        "ds_permute_b32 $0, $1, $2\ns_wait_dscnt 0",
        "=&v,v,v", has_side_effects=True))


@flyc.jit
def _copy_tile_tdm_sorted(payload: fx.Pointer, scales: fx.Pointer,
                   output: fx.Pointer, output_scales: fx.Pointer,
                   staging: fx.Pointer, source: fx.Int32, valid: fx.Boolean,
                   destination: fx.Int32, hidden: fx.Constexpr[int],
                   rows: fx.Constexpr[int], capacity: fx.Constexpr[int],
                   threads: fx.Constexpr[int], tensor_output: fx.Constexpr[bool],
                   lds_pad: fx.Constexpr[int], payload_cpol: fx.Constexpr[int],
                   scale_cpol: fx.Constexpr[int]):
    # Shader Guide 4.10.3.2 requires strictly increasing gather indices.
    # Sort the 16 unique expert rows, retain their inverse permutation in LDS,
    # and use distinct OOB indices for padding. Duplicate real rows fall back.
    if const_expr(tensor_output):
        raise ValueError("Sorted receive gather uses exact vector APRE output")
    tid=fx.thread_idx.x
    wave,lane=tid//32,tid%32
    payload_dwords,scale_dwords=hidden//8,hidden//128
    payload_vectors=hidden//32
    stripe_dwords=7168//8
    stripe_vectors=7168//32
    padding_words=(16*stripe_dwords//256)*8
    q_size=16*stripe_dwords+padding_words
    qp,sp=staging,staging+q_size
    s_pitch=scale_dwords
    ptype=fx.PointerType.get(fx.Int32.ir_type,fx.AddressSpace.Global,16)
    q_global=fx.make_view(fx.inttoptr(ptype,buf_base_i64(payload)),
        fx.make_layout((rows,payload_dwords),(payload_dwords,1)))
    s_global=fx.make_view(fx.inttoptr(ptype,buf_base_i64(scales)),
        fx.make_layout((rows,scale_dwords),(scale_dwords,1)))
    # The audited receive indices fit 16 bits. Sort source and original
    # row identity as one exact unsigned key; duplicate source rows
    # remain adjacent and still trigger the original TDM fallback.
    # Every wave already has the same sixteen source/valid pairs.
    # Sorting locally removes the leader's LDS key publication barrier.
    key=(valid.select(source,fx.Int32(rows+lane%16)) << 4) | (lane%16)
    low=_sort_dpp_min(key,'quad_perm:[1,0,3,2]')
    high=_sort_dpp_max(key,'quad_perm:[1,0,3,2]')
    need_min=((lane&2)==0)==((lane&1)==0)
    key=need_min.select(low,high)
    low=_sort_dpp_min(key,'quad_perm:[2,3,0,1]')
    high=_sort_dpp_max(key,'quad_perm:[2,3,0,1]')
    need_min=((lane&4)==0)==((lane&2)==0)
    key=need_min.select(low,high)
    low=_sort_dpp_min(key,'quad_perm:[1,0,3,2]')
    high=_sort_dpp_max(key,'quad_perm:[1,0,3,2]')
    need_min=((lane&4)==0)==((lane&1)==0)
    key=need_min.select(low,high)
    low=_sort_dpp_min(key,'row_xmask:4')
    high=_sort_dpp_max(key,'row_xmask:4')
    need_min=((lane&8)==0)==((lane&4)==0)
    key=need_min.select(low,high)
    low=_sort_dpp_min(key,'quad_perm:[2,3,0,1]')
    high=_sort_dpp_max(key,'quad_perm:[2,3,0,1]')
    need_min=((lane&8)==0)==((lane&2)==0)
    key=need_min.select(low,high)
    low=_sort_dpp_min(key,'quad_perm:[1,0,3,2]')
    high=_sort_dpp_max(key,'quad_perm:[1,0,3,2]')
    need_min=((lane&8)==0)==((lane&1)==0)
    key=need_min.select(low,high)
    low=_sort_dpp_min(key,'row_xmask:8')
    high=_sort_dpp_max(key,'row_xmask:8')
    need_min=((lane&16)==0)==((lane&8)==0)
    key=need_min.select(low,high)
    low=_sort_dpp_min(key,'row_xmask:4')
    high=_sort_dpp_max(key,'row_xmask:4')
    need_min=((lane&16)==0)==((lane&4)==0)
    key=need_min.select(low,high)
    low=_sort_dpp_min(key,'quad_perm:[2,3,0,1]')
    high=_sort_dpp_max(key,'quad_perm:[2,3,0,1]')
    need_min=((lane&16)==0)==((lane&2)==0)
    key=need_min.select(low,high)
    low=_sort_dpp_min(key,'quad_perm:[1,0,3,2]')
    high=_sort_dpp_max(key,'quad_perm:[1,0,3,2]')
    need_min=((lane&16)==0)==((lane&1)==0)
    key=need_min.select(low,high)
    # The network sorts the first M16 half ascending and the second
    # descending. Replicate the first half before forward permutation,
    # so both halves produce the same original-row inverse mapping.
    key=fx.Int32(fx.gpu.shuffle_idx(fx.Int32(key),lane%16,32))
    identity=key & fx.Int32(15)
    key=key >> 4
    duplicate=(lane%16!=0)&(key==fx.gpu.shuffle_up(key,1,32))&(key<rows)
    duplicate_mask=comm.wave_uniform_i32(fx.Int32(fx.rocdl.ballot(fx.Int32.ir_type,duplicate)))
    if duplicate_mask!=0:
        # Duplicate rows cannot use sorted TDM gather. The existing register
        # fallback needs no full-H LDS allocation and preserves the same ABI.
        _copy_tile_regtranspose(payload,scales,output,output_scales,
            source,valid,destination,hidden,threads,1)
    else:
        # Source planning and exact sort may overlap prior ASYNC output.
        # Every wave retires its own LDS readers before the WG can
        # overwrite this buffer with the next tile's gather.
        fx.rocdl.s_wait_asynccnt(0)
        _lds_reuse_barrier()
        copy128=fx.make_copy_atom(fx.UniversalCopy128b(),fx.Int32)
        q_units=fx.make_view(qp,fx.make_layout((q_size,4),(1,1)))
        if wave==0:
            indices=[comm.wave_uniform_i32(fx.gpu.shuffle_idx(key,item,32))
                     for item in range_constexpr(16)]
            s_lds=fx.make_view(sp,fx.make_layout(1,1))
            s_desc=make_tensor_gather_descriptor(s_global,s_lds,indices,
                row_width=scale_dwords,tensor_dim0=scale_dwords,tensor_dim1=rows,
                stride=scale_dwords,elem_bytes=4,index_size=16)
            tensor_load_gather(s_desc,cache_policy=scale_cpol)
        inverse_row=_sort_inverse_permute(identity,lane)
        for stripe in range_constexpr(hidden//7168):
            for group in range_constexpr(2):
                if wave==group:
                    indices=[comm.wave_uniform_i32(fx.gpu.shuffle_idx(key,group*8+item,32))
                             for item in range_constexpr(8)]
                    q_base=group*8*stripe_dwords
                    q_base=q_base+q_base//256*8
                    q_lds=fx.make_view(qp+q_base,fx.make_layout(1,1))
                    # A stripe changes row_width and the byte origin, while the
                    # real receive row stride and full tensor extent stay intact.
                    q_desc=make_tensor_gather_descriptor(q_global,q_lds,indices,
                        row_width=stripe_dwords,tensor_dim0=payload_dwords,tensor_dim1=rows,
                        stride=payload_dwords,elem_bytes=4,index_size=32,
                        pad_interval=256,pad_amount=8,
                        global_byte_offset=stripe*stripe_dwords*4)
                    tensor_load_gather(q_desc,cache_policy=payload_cpol)
            fx.rocdl.s_wait_tensorcnt(0)
            _lds_reuse_barrier()
            lds_row=inverse_row*stripe_dwords
            if const_expr(stripe==0):
                for part in range_constexpr((16*scale_dwords+threads-1)//threads):
                    unit=part*threads+tid
                    if unit<16*scale_dwords:
                        row,column=unit%16,unit//16
                        value=fx.Int32(fx.ptr_load(sp+inverse_row*s_pitch+column))
                        row_valid=fx.gpu.shuffle_idx(fx.Int32(valid),row,32)!=0
                        value=row_valid.select(value,fx.Int32(0x7F7F7F7F))
                        output_row=destination+row
                        offset=(output_row//128*scale_dwords+column)*128+output_row%128
                        store(view(output_scales),offset,value,cache_modifier=17)
            _store_apre_async_gvs(output, qp, inverse_row, destination,
                                  hidden, threads, 1)
            # The accepted shape has one full-H stripe. Retirement
            # is deferred to the next gather or the kernel boundary.


@flyc.jit
def _copy_tile_tdm_inbounds(payload: fx.Pointer, scales: fx.Pointer,
                   output: fx.Pointer, output_scales: fx.Pointer,
                   staging: fx.Pointer, source: fx.Int32, valid: fx.Boolean,
                   destination: fx.Int32, hidden: fx.Constexpr[int],
                   rows: fx.Constexpr[int], capacity: fx.Constexpr[int],
                   threads: fx.Constexpr[int], tensor_output: fx.Constexpr[bool],
                   lds_pad: fx.Constexpr[int], payload_cpol: fx.Constexpr[int],
                   scale_cpol: fx.Constexpr[int], gather_rows: fx.Constexpr[int],
                   overlap_previous: fx.Boolean, bank_phase: fx.Int32):
    # The caller proves all sixteen rows are in bounds. Preserve their original
    # order and ABI. Disjoint issuer waves gather complete rows into one bank;
    # every issuer retires its TensorLoad before the common consumer barrier.
    tid = fx.thread_idx.x
    wave = comm.wave_uniform_i32(tid // 32)
    lane = tid % 32
    payload_dwords, scale_dwords = hidden // 8, hidden // 128
    payload_vectors = hidden // 32
    q_size = 16 * payload_dwords + (16 * payload_dwords // 256) * 8
    ptype = fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 16)
    q_global = fx.make_view(fx.inttoptr(ptype, buf_base_i64(payload)),
        fx.make_layout((rows, payload_dwords), (payload_dwords, 1)))
    s_global = fx.make_view(fx.inttoptr(ptype, buf_base_i64(scales)),
        fx.make_layout((rows, scale_dwords), (scale_dwords, 1)))
    fx.rocdl.s_wait_asynccnt(0)
    _lds_reuse_barrier()
    for group in range_constexpr(16 // 4):
        if wave == group:
            indices = [comm.wave_uniform_i32(fx.gpu.shuffle_idx(
                source, group * 4 + item, 32))
                for item in range_constexpr(4)]
            q_base = group * 4 * payload_dwords
            q_base = q_base + q_base // 256 * 8
            descriptor = make_tensor_gather_descriptor(q_global,
                fx.make_view(staging + q_base, fx.make_layout(1, 1)), indices,
                row_width=payload_dwords, tensor_dim0=payload_dwords,
                tensor_dim1=rows, stride=payload_dwords, elem_bytes=4,
                index_size=32, pad_interval=256, pad_amount=8)
            tensor_load_gather(descriptor, cache_policy=20)
    sp = staging + q_size
    if wave == 4:
        indices = [comm.wave_uniform_i32(fx.gpu.shuffle_idx(source, item, 32))
            for item in range_constexpr(16)]
        descriptor = make_tensor_gather_descriptor(s_global,
            fx.make_view(sp, fx.make_layout(1, 1)), indices,
            row_width=scale_dwords, tensor_dim0=scale_dwords, tensor_dim1=rows,
            stride=scale_dwords, elem_bytes=4, index_size=16)
        tensor_load_gather(descriptor, cache_policy=scale_cpol)
    fx.rocdl.s_wait_tensorcnt(0)
    _lds_reuse_barrier()
    for part in range_constexpr((16 * scale_dwords + threads - 1) // threads):
        unit = part * threads + tid
        if unit < 16 * scale_dwords:
            row, column = unit % 16, unit // 16
            value = fx.Int32(fx.ptr_load(sp + row * scale_dwords + column))
            output_row = destination + row
            offset = (output_row // 128 * scale_dwords + column) * 128 + output_row % 128
            store(view(output_scales), offset, value, cache_modifier=17)
    _store_apre_async_gvs(output, staging, tid % 16, destination,
                          hidden, threads, 1)
    # All readers retire at the next tile's reuse barrier or kernel boundary.


@flyc.jit
def _copy_tile_tdm(payload: fx.Pointer, scales: fx.Pointer,
                   output: fx.Pointer, output_scales: fx.Pointer,
                   staging: fx.Pointer, source: fx.Int32, valid: fx.Boolean,
                   destination: fx.Int32, hidden: fx.Constexpr[int],
                   rows: fx.Constexpr[int], capacity: fx.Constexpr[int],
                   threads: fx.Constexpr[int], tensor_output: fx.Constexpr[bool],
                   lds_pad: fx.Constexpr[int], payload_cpol: fx.Constexpr[int],
                   scale_cpol: fx.Constexpr[int], overlap_previous: fx.Boolean, bank_phase: fx.Int32):
    completed_full = fx.Boolean(False)
    # Sorted gather was accepted for this EP4 receive geometry only. The
    # original implementation retains all other shapes and TensorStore output.
    if const_expr(hidden == 7168 and rows == 32768 and threads == 256
                  and not tensor_output and lds_pad == 4):
        live = comm.wave_uniform_i32(fx.Int32(fx.rocdl.ballot(fx.Int32.ir_type,
            valid & (source >= 0) & (source < rows))))
        if live == fx.Int32(-1):
            completed_full = fx.Boolean(True)
            _copy_tile_tdm_inbounds(payload, scales, output, output_scales, staging,
                source, valid, destination, hidden, rows, capacity, threads,
                tensor_output, lds_pad, payload_cpol, scale_cpol, 8, overlap_previous, bank_phase)
        else:
            _copy_tile_tdm_sorted(payload, scales, output, output_scales, staging,
                source, valid, destination, hidden, rows, capacity, threads,
                tensor_output, lds_pad, payload_cpol, scale_cpol)
    else:
        _copy_tile_tdm_reference(payload, scales, output, output_scales, staging,
            source, valid, destination, hidden, rows, capacity, threads,
            tensor_output, lds_pad, payload_cpol, scale_cpol)
    return completed_full


@flyc.jit
def _scan_histogram_waves(histogram: fx.Pointer, chunks: fx.Constexpr[int],
                           threads: fx.Constexpr[int]):
    # Each lane scans its wave in registers. One additional wave scans the
    # wave totals; three WG barriers replace two per Hillis-Steele step.
    # Scratch follows the chunks and is allocated by the caller.
    tid, lane = fx.thread_idx.x, fx.thread_idx.x % 32
    wave_groups = (chunks + 31) // 32
    for part in range_constexpr((chunks + threads - 1) // threads):
        chunk = part * threads + tid
        value = fx.Int32(0)
        if chunk < chunks:
            value = fx.Int32(histogram[chunk])
        for shift in range_constexpr(5):
            previous = fx.gpu.shuffle_up(value, 1 << shift, 32)
            value = value + (lane >= 1 << shift).select(previous, 0)
        if chunk < chunks:
            fx.ptr_store(value, histogram + chunk)
    fx.gpu.barrier()
    subtotal = fx.Int32(0)
    if tid < wave_groups:
        subtotal = fx.Int32(histogram[fx.min((tid + 1) * 32, chunks) - 1])
    for shift in range_constexpr(5):
        previous = fx.gpu.shuffle_up(subtotal, 1 << shift, 32)
        subtotal = subtotal + (lane >= 1 << shift).select(previous, 0)
    if tid < wave_groups:
        fx.ptr_store(subtotal, histogram + chunks + tid)
    fx.gpu.barrier()
    for part in range_constexpr((chunks + threads - 1) // threads):
        chunk = part * threads + tid
        if chunk < chunks:
            value = fx.Int32(histogram[chunk])
            if chunk >= 32:
                value = value + fx.Int32(histogram[chunks + chunk // 32 - 1])
            fx.ptr_store(value, histogram + chunk)
    fx.gpu.barrier()


@flyc.jit
def _scan_histogram_register(histogram: fx.Pointer, chunks: fx.Constexpr[int],
                             threads: fx.Constexpr[int]):
    # Keep each lane's inclusive prefix live instead of round-tripping it
    # through LDS. Only wave totals cross a WG barrier. Scratch beyond chunks
    # is not overwritten while another wave reads its carry.
    tid, lane = fx.thread_idx.x, fx.thread_idx.x % 32
    wave = comm.wave_uniform_i32(tid // 32)
    value = fx.Int32(0)
    if tid < chunks:
        value = fx.Int32(histogram[tid])
    for shift in range_constexpr(5):
        previous = fx.gpu.shuffle_up(value, 1 << shift, 32)
        value = value + (lane >= 1 << shift).select(previous, 0)
    if (lane == 31) & (tid < chunks):
        fx.ptr_store(value, histogram + chunks + wave)
    fx.gpu.barrier()
    carry = fx.Int32(0)
    for previous_wave in range_constexpr(chunks // 32 - 1):
        if (wave > previous_wave) & (wave < chunks // 32):
            carry = carry + fx.Int32(histogram[chunks + previous_wave])
    if tid < chunks:
        fx.ptr_store(value + carry, histogram + tid)
    fx.gpu.barrier()


def build_route_preshuffle(*, rank, world, tokens, hidden, experts=64, route_k=8,
                          capacity, chunk_size=2048, histogram_threads=256,
                          pack_threads=128, pack_workers=512,
                          expert_partitions=0, proportional_workers=False,
                          adaptive_workers=False, coalesced_input=False, reg_transpose=False, reg_prefetch=1, tdm_input=False, tdm_output=False, tdm_pad=0, wave_scan=False, metadata_prefetch=None, masked_bucket=None, bucket_shard_threads=32, bucket_pad=0, metadata_vector4=None, atomic_live_only=None, store_live_only=None, payload_cpol=None, scale_cpol=22):
    """Bucket routes, then build prefix/maps/preshuffled input in one pass.

    A bucket has a conservative chunk_size slots per expert. Only histogram
    entries below each published count are read. This 64-MiB index workspace
    at EP4/T8192 is independent of the hidden dimension and accommodates skew.
    No host reads of dynamic expert counts or cross-WG spin barriers are used.
    """
    if experts != 64 or hidden % 256 or capacity % 256:
        raise ValueError("route-preshuffle requires E64, K256 and M256 alignment")
    entries = world * tokens * route_k
    if expert_partitions:
        chunk_size = ((entries + expert_partitions - 1) // expert_partitions
                      + histogram_threads - 1) // histogram_threads * histogram_threads
    if histogram_threads not in (128, 256, 512) or chunk_size % histogram_threads:
        raise ValueError("chunk_size must be divisible by 128/256/512 histogram threads")
    if pack_threads not in (128, 256, 512) or pack_workers < experts or pack_workers % experts:
        raise ValueError("pack requires 128/256 threads and an E64-multiple worker count")
    if adaptive_workers and not proportional_workers:
        raise ValueError("adaptive workers require proportional worker support")
    chunks = (entries + chunk_size - 1) // chunk_size
    # uc137/uc138: retain exact sharded bucket publication and vector4
    # histogram batches only within the accepted two-kernel production ABI.
    if metadata_vector4 is None:
        metadata_vector4 = (world == 4 and tokens == 8192 and hidden == 7168
            and experts == 64 and route_k == 8 and capacity == 278528
            and chunk_size in (512,1024,2048) and histogram_threads == 128
            and pack_threads == 256 and pack_workers == 1024
            and proportional_workers and adaptive_workers and tdm_input
            and tdm_pad == 4 and wave_scan and not expert_partitions)
    if histogram_threads % bucket_shard_threads or bucket_pad < 0:
        raise ValueError("Bucket shards must exactly divide the metadata workgroup")
    # uc117: retain the measured sixteen-load prefix batch only on the
    # accepted two-kernel profile; other layouts keep the original scalar loop.
    if metadata_prefetch is None:
        metadata_prefetch = (8 if metadata_vector4 else 16) if (world == 4 and tokens == 8192 and hidden == 7168
            and experts == 64 and route_k == 8 and chunk_size in (512,1024,2048)
            and histogram_threads == 128 and pack_threads == 256 and pack_workers == 1024
            and proportional_workers and adaptive_workers and tdm_input and tdm_pad == 4
            and wave_scan and not expert_partitions) else 1
    if metadata_prefetch not in (1, 4, 8, 16):
        raise ValueError("Prefix load batches must be one of the audited sizes")
    if tdm_pad not in (0, 4, 8, 16) or (wave_scan and chunks > 1024):
        raise ValueError("Padded TDM uses dword-aligned rows; wave scan supports at most 1024 chunks")
    # uc126: paired single-card acceptance retains vector4 initialization
    # and branch-free, bounded bucket stores on the chunk512 production ABI.
    # Other shapes and expert-partition layouts keep the existing bucket.
    if masked_bucket is None:
        masked_bucket = (world == 4 and tokens == 8192 and hidden == 7168
            and experts == 64 and route_k == 8 and capacity == 278528
            and chunk_size in (512,1024,2048) and histogram_threads == 128
            and pack_threads == 256 and pack_workers == 1024
            and proportional_workers and adaptive_workers and tdm_input
            and tdm_pad == 4 and wave_scan and not expert_partitions)
    if masked_bucket and (expert_partitions or chunk_size % (histogram_threads * 4)):
        raise ValueError("Masked bucket requires complete vector4 metadata groups")
    # uc139/uc140: paired isolated acceptance retains sparse bucket EXEC and
    # DEV NT payload retention on this exact two-kernel production profile.
    accepted_profile = (world == 4 and tokens == 8192 and hidden == 7168
        and experts == 64 and route_k == 8 and capacity == 278528
        and chunk_size in (512,1024,2048) and histogram_threads == 128
        and pack_threads == 256 and pack_workers == 1024
        and proportional_workers and adaptive_workers and tdm_input
        and tdm_pad == 4 and wave_scan and not expert_partitions)
    if atomic_live_only is None:
        atomic_live_only = accepted_profile
    if store_live_only is None:
        store_live_only = accepted_profile
    if payload_cpol is None:
        payload_cpol = 22
    if payload_cpol not in (17, 18, 22) or scale_cpol not in (18, 22):
        raise ValueError("Unknown DEV receive-payload retention hint")
    bucket_blocks = chunks * experts if expert_partitions else chunks
    epr = experts + 1
    count_groups = pack_threads * (4 if metadata_vector4 else 1) // experts
    worker_groups = pack_workers // experts
    # uc165: fold two wave-half histogram groups before vectorized LDS
    # reduction. Keep the metadata and expert-start scratch in disjoint slots.
    metadata_fold = bool(accepted_profile and metadata_vector4)
    metadata_transpose = metadata_fold
    metadata_groups = count_groups // 2 if metadata_fold else count_groups
    metadata_pitch = metadata_groups + 4
    metadata_slots = (experts * metadata_pitch if metadata_transpose
                      else experts * metadata_groups) if metadata_vector4 else count_groups * experts

    bucket_records_bytes = chunks * experts * chunk_size * 4
    use_wide_bucket = accepted_profile and masked_bucket
    if use_wide_bucket:
        actual_bucket_threads = 512
        bucket_vector = chunk_size//512
        shard_threads = 512
        shards = actual_bucket_threads // shard_threads
        stride = experts + bucket_pad
        hist_slots = shards * stride
        prefix_base = hist_slots
        prefix_slots = (shards - 1) * experts

        @flyc.kernel(name="uniq_bucket_c95_s512",known_block_size=(actual_bucket_threads,1,1))
        def bucket_kernel(ids:fx.Pointer,routes:fx.Pointer,inverse:fx.Pointer,
                          buckets:fx.Pointer,histogram:fx.Pointer):
            tid,block=fx.thread_idx.x,fx.block_idx.x
            shard=tid//shard_threads
            lds=fx.SharedAllocator().allocate(
                fx.Array[fx.Int32,hist_slots+prefix_slots]).peek()
            for part in range_constexpr((hist_slots+actual_bucket_threads-1)//actual_bucket_threads):
                position=part*actual_bucket_threads+tid
                if position<hist_slots:
                    fx.ptr_store(fx.Int32(0),lds.ptr+position)
            fx.gpu.barrier()
            ib=view(ids,fx.Int32,unit_elems=bucket_vector,unit_stride=1)
            rb=view(routes,fx.Int32,unit_elems=bucket_vector,unit_stride=1)
            bb=view(buckets,num_records_bytes=bucket_records_bytes)
            inverse4=view(inverse,fx.Int32,unit_elems=4,unit_stride=1)
            index=block*chunk_size+tid*bucket_vector
            if const_expr(bucket_vector==1):
                incoming=fx.Vector.from_elements([fx.Int32(load(ib,index))],fx.Int32)
                store(rb,index,fx.Int32(-1))
            else:
                incoming=load(ib,index,fx.Int32,bucket_vector)
                store(rb,index,fx.Vector.filled(bucket_vector,-1,fx.Int32),fx.Int32,bucket_vector)
            for row in range((block*actual_bucket_threads+tid)*4,capacity,
                             bucket_blocks*actual_bucket_threads*4):
                store(inverse4,row,fx.Vector.filled(4,-1,fx.Int32),fx.Int32,4)
            pending=[]
            for item in range_constexpr(bucket_vector):
                gid=incoming[item]
                hit=(gid>=rank*epr)&(gid<rank*epr+experts)
                expert=hit.select(gid-rank*epr,fx.Int32(0))
                slot=fx.Int32(0)
                if hit:
                    slot=fx.Int32(fx.atomic_add(lds.ptr+shard*stride+expert,
                                              fx.Int32(1),syncscope="workgroup"))
                pending.append((hit,expert,slot,index+item))
            fx.gpu.barrier()
            if tid<experts:
                prefix_values=[]
                running=fx.Int32(0)
                for prior in range_constexpr(shards):
                    prefix_values.append(running)
                    running=running+fx.Int32(lds.ptr[prior*stride+tid])
                store(view(histogram),block*experts+tid,running)
                for prior in range_constexpr(1,shards):
                    fx.ptr_store(prefix_values[prior],lds.ptr+prefix_base+(prior-1)*experts+tid)
            for item in range_constexpr(bucket_vector):
                hit,expert,slot,index=pending[item]
                if hit:
                    before=fx.Int32(0)
                    if shard>0:
                        before=fx.Int32(lds.ptr[prefix_base+(shard-1)*experts+expert])
                    store(bb,(block*experts+expert)*chunk_size+before+slot,index)

    elif masked_bucket:
        shards = histogram_threads // bucket_shard_threads
        stride = experts + bucket_pad
        hist_slots = shards * stride
        prefix_base = hist_slots + histogram_threads
        prefix_slots = (shards - 1) * experts

        @flyc.kernel(name=f"uniq_route_bucket_c91_prefix1_shards{shards}p{bucket_pad}_a{int(atomic_live_only)}s{int(store_live_only)}",
                     known_block_size=(histogram_threads,1,1))
        def bucket_kernel(ids:fx.Pointer,routes:fx.Pointer,inverse:fx.Pointer,
                          buckets:fx.Pointer,histogram:fx.Pointer):
            tid,block=fx.thread_idx.x,fx.block_idx.x
            shard=tid // bucket_shard_threads
            lds=fx.SharedAllocator().allocate(fx.Array[fx.Int32,hist_slots+histogram_threads+prefix_slots]).peek()
            for part in range_constexpr((hist_slots+histogram_threads-1)//histogram_threads):
                position=part*histogram_threads+tid
                if position<hist_slots:
                    fx.ptr_store(fx.Int32(0),lds.ptr+position)
            fx.ptr_store(fx.Int32(0),lds.ptr+hist_slots+tid)
            fx.gpu.barrier()
            ib=view(ids,fx.Int32,unit_elems=4,unit_stride=1)
            rb=view(routes,fx.Int32,unit_elems=4,unit_stride=1)
            bb=view(buckets,num_records_bytes=bucket_records_bytes)
            inverse4=view(inverse,fx.Int32,unit_elems=4,unit_stride=1)
            prefetched=[]
            for part in range_constexpr(chunk_size//(histogram_threads*4)):
                index=block*chunk_size+part*histogram_threads*4+tid*4
                prefetched.append(load(ib,index,fx.Int32,4))
                store(rb,index,fx.Vector.filled(4,-1,fx.Int32),fx.Int32,4)
            for row in range((block*histogram_threads+tid)*4,capacity,bucket_blocks*histogram_threads*4):
                store(inverse4,row,fx.Vector.filled(4,-1,fx.Int32),fx.Int32,4)
            pending=[]
            for part in range_constexpr(chunk_size//(histogram_threads*4)):
                index=block*chunk_size+part*histogram_threads*4+tid*4
                for item in range_constexpr(4):
                    gid=prefetched[part][item]
                    hit=(gid>=rank*epr)&(gid<rank*epr+experts)
                    expert=(hit).select(gid-rank*epr,fx.Int32(0))
                    address=hit.select(shard*stride+expert,hist_slots+tid)
                    if const_expr(atomic_live_only):
                        slot = fx.Int32(0)
                        if hit:
                            slot = fx.Int32(fx.atomic_add(lds.ptr + address, fx.Int32(1), syncscope="workgroup"))
                    else:
                        slot=fx.Int32(fx.atomic_add(lds.ptr+address,fx.Int32(hit),syncscope='workgroup'))
                    pending.append((hit,expert,slot,index+item))
            # Every shard is complete before its prefix offsets are consumed.
            # Slots are held in registers, so no large bucket LDS array is needed.
            fx.gpu.barrier()
            if tid < experts:
                prefix_values = []
                running = fx.Int32(0)
                for prior in range_constexpr(shards):
                    prefix_values.append(running)
                    running = running + fx.Int32(lds.ptr[prior * stride + tid])
                store(view(histogram), block * experts + tid, running)
                for prior in range_constexpr(1, shards):
                    fx.ptr_store(prefix_values[prior], lds.ptr + prefix_base + (prior - 1) * experts + tid)
            fx.gpu.barrier()
            # Every live route reads one precomputed exclusive shard prefix.
            for item in range_constexpr(len(pending)):
                hit, expert, slot, index = pending[item]
                if hit:
                    before = fx.Int32(0)
                    if shard > 0:
                        before = fx.Int32(lds.ptr[prefix_base + (shard - 1) * experts + expert])
                    store(bb, (block * experts + expert) * chunk_size + before + slot, index)
                else:
                    if const_expr(not store_live_only):
                        store(bb, bucket_records_bytes // 4, index)

    else:
        @flyc.kernel(name="uniq_route_expert_partition_bucket" if expert_partitions else "uniq_route_bucket",
                     known_block_size=(histogram_threads, 1, 1))
        def bucket_kernel(ids: fx.Pointer, routes: fx.Pointer, inverse: fx.Pointer,
                          buckets: fx.Pointer, histogram: fx.Pointer):
            tid, block = fx.thread_idx.x, fx.block_idx.x
            chunk = block // experts if const_expr(expert_partitions) else block
            assigned_expert = block % experts
            lds_counts = 1 if const_expr(expert_partitions) else experts
            lds = fx.SharedAllocator().allocate(fx.Array[fx.Int32, lds_counts]).peek()
            if tid < lds_counts:
                fx.ptr_store(fx.Int32(0), lds.ptr + tid)
            fx.gpu.barrier()
            ib, rb, bb = view(ids), view(routes), view(buckets)
            for part in range(chunk_size // histogram_threads):
                index = chunk * chunk_size + part * histogram_threads + tid
                if index < entries:
                    gid = fx.Int32(load(ib, index))
                    if const_expr(expert_partitions):
                        if assigned_expert == 0:
                            store(rb, index, fx.Int32(-1))
                        hit = (gid >= 0) & (gid // epr == rank) & (gid % epr == assigned_expert)
                    else:
                        store(rb, index, fx.Int32(-1))
                        hit = (gid >= 0) & (gid // epr == rank) & (gid % epr < experts)
                    if hit:
                        expert = gid % epr
                        slot = fx.Int32(fx.atomic_add(
                            lds.ptr + (0 if const_expr(expert_partitions) else expert),
                            fx.Int32(1), syncscope="workgroup"))
                        store(bb, (chunk * experts + expert) * chunk_size + slot, index)
            # Initialize padding metadata in the same launch; the second kernel
            # overwrites every valid inverse row after this stream dependency.
            for row in range(block * histogram_threads + tid, capacity,
                             bucket_blocks * histogram_threads):
                store(view(inverse), row, fx.Int32(-1))
            fx.gpu.barrier()
            if const_expr(expert_partitions):
                if tid == 0:
                    store(view(histogram), chunk * experts + assigned_expert,
                          fx.Int32(lds.ptr[0]))
            else:
                if tid < experts:
                    store(view(histogram), chunk * experts + tid, fx.Int32(lds.ptr[tid]))


    @flyc.jit
    def bucket(ids: fx.Pointer, routes: fx.Pointer, inverse: fx.Pointer,
               buckets: fx.Pointer, histogram: fx.Pointer, stream: fx.Stream):
        bucket_kernel(ids, routes, inverse, buckets, histogram).launch(
            grid=(bucket_blocks,), block=(actual_bucket_threads if use_wide_bucket else histogram_threads,), stream=stream)

    stripe_staging_slots = (16*(7168//8)+(16*(7168//8)//256)*8+16*(hidden//128) if hidden == 7168 and world * tokens == 32768 and pack_threads == 256 and tdm_input and not tdm_output and tdm_pad == 4 else (max(16 * (hidden // 8 + hidden // 128 + (2 * tdm_pad if tdm_input else 0)), 16 * (hidden // 8 + hidden // 128) + 16 + (16 * (hidden // 8) // 256) * 4) if hidden == 7168 and world * tokens == 32768 and pack_threads == 256 and tdm_input and not tdm_output and tdm_pad == 4 else 16 * (hidden // 8 + hidden // 128 + (2 * tdm_pad if tdm_input else 0))) + (17 if hidden == 7168 and world * tokens == 32768 and pack_threads == 256 and tdm_input and not tdm_output and tdm_pad == 4 else 0))

    if hidden == 7168 and world * tokens == 32768 and pack_threads == 256 and tdm_input and not tdm_output and tdm_pad == 4:
        stripe_staging_slots = max(stripe_staging_slots, 15680)

    reuse_metadata = (accepted_profile and tdm_input and not tdm_output and tdm_pad == 4
                      and metadata_vector4 and metadata_transpose and proportional_workers)

    native_profile = (accepted_profile and reuse_metadata and proportional_workers
                      and adaptive_workers and experts == 64 and chunks == 128
                      and pack_threads == 256)

    @flyc.kernel(name=f"uniq_route_uc369_constoffset_q{payload_cpol}s{scale_cpol}_meta{metadata_prefetch}_vec{int(metadata_vector4)}_pad{tdm_pad}_wavescan{int(wave_scan)}",
                 known_block_size=(pack_threads, 1, 1))
    def pack_kernel(payload: fx.Pointer, scales: fx.Pointer, weights: fx.Pointer,
                    buckets: fx.Pointer, histogram: fx.Pointer, counts: fx.Pointer,
                    starts: fx.Pointer, ends: fx.Pointer, cursors: fx.Pointer,
                    routes: fx.Pointer, inverse: fx.Pointer, row_weights: fx.Pointer,
                    output: fx.Pointer, output_scales: fx.Pointer):
        tid, worker = fx.thread_idx.x, fx.block_idx.x
        expert, worker_group = worker % experts, worker // experts
        tile_worker_groups = fx.Int32(worker_groups)
        n = fx.Int32(0)
        wave_count = pack_threads // 32
        # Adaptive maxima remain live until every wave has chosen its worker
        # mapping. Do not alias them with the later per-wave expert-start sums:
        # a faster wave may write its sum while another still reads a maximum.
        maximum_base = metadata_slots + wave_count
        if const_expr(reuse_metadata):
            maximum_base = experts + wave_count
        prefix_base = maximum_base + (2 if adaptive_workers else 0)
        histogram_base = prefix_base + (experts if proportional_workers else 0)
        allocator = fx.SharedAllocator()
        metadata_live_slots = histogram_base + chunks + ((chunks + 31) // 32 if wave_scan else 0)
        if const_expr(reuse_metadata):
            # Initial transposed count partials die at the existing barrier
            # before total counts replace them. Later phases keep only counts,
            # maxima, prefixes and this expert's histogram in the first region.
            # TDM payload staging starts after that live region and may reuse
            # the dead initial partials. Align its base to 256 bytes.
            compact_slots = (metadata_live_slots + 63) // 64 * 64
            lds = allocator.allocate(fx.Array[fx.Int32,
                max(metadata_slots, compact_slots + stripe_staging_slots)]).peek()
            staging_ptr = lds.ptr + compact_slots
        else:
            lds = allocator.allocate(fx.Array[fx.Int32, metadata_live_slots]).peek()
            if const_expr(coalesced_input or tdm_input):
                staging = allocator.allocate(fx.Array[fx.Int32, stripe_staging_slots]).peek()
                staging_ptr = staging.ptr
        if const_expr(metadata_vector4):
            # Four adjacent experts use one 128-bit buffer load. Each thread
            # retains four exact integer sums, with the existing LDS reduction
            # and all subsequent worker/prefix/payload work still timed here.
            hb4 = view(histogram, fx.Int32, unit_elems=4, unit_stride=1)
            count_expert = (tid % (experts // 4)) * 4
            count_group = tid // (experts // 4)
            amounts = [fx.Int32(0) for _ in range_constexpr(4)]
            for first_chunk in range(count_group, chunks, count_groups * metadata_prefetch):
                prefetched = []
                for part in range_constexpr(metadata_prefetch):
                    chunk = first_chunk + part * count_groups
                    value = fx.Vector.filled(4, 0, fx.Int32)
                    if const_expr(chunks % (count_groups * metadata_prefetch) == 0):
                        value = load(hb4, chunk * experts + count_expert, fx.Int32, 4)
                    else:
                        if chunk < chunks:
                            value = load(hb4, chunk * experts + count_expert, fx.Int32, 4)
                    prefetched.append(value)
                fx.rocdl.sched_barrier(0)
                for part in range_constexpr(metadata_prefetch):
                    for item in range_constexpr(4):
                        amounts[item] = amounts[item] + prefetched[part][item]
            if const_expr(metadata_fold):
                # Two count groups occupy the two halves of one wave. Fold
                # those exact integer totals before publishing the LDS groups.
                for item in range_constexpr(4):
                    amounts[item] = amounts[item] + amounts[item].shuffle_xor(16, 32)
            if const_expr(not metadata_fold) or tid % 32 < 16:
                group = count_group // 2 if const_expr(metadata_fold) else count_group
                for item in range_constexpr(4):
                    if const_expr(metadata_transpose):
                        fx.ptr_store(amounts[item], lds.ptr + (count_expert + item) * metadata_pitch + group)
                    else:
                        fx.ptr_store(amounts[item], lds.ptr + group * experts + count_expert + item)
        else:
            hb = view(histogram)
            count_expert, count_group = tid % experts, tid // experts
            amount = fx.Int32(0)
            # Integer counts are exact. Independent loads stay in flight before
            # this batch is reduced, instead of serializing every histogram access.
            for first_chunk in range(count_group,chunks,count_groups*metadata_prefetch):
                prefetched=[]
                for part in range_constexpr(metadata_prefetch):
                    chunk=first_chunk+part*count_groups
                    value=fx.Int32(0)
                    if const_expr(chunks % (count_groups*metadata_prefetch)==0):
                        value=fx.Int32(load(hb,chunk*experts+count_expert))
                    else:
                        if chunk<chunks:
                            value=fx.Int32(load(hb,chunk*experts+count_expert))
                    prefetched.append(value)
                fx.rocdl.sched_barrier(0)
                for part in range_constexpr(metadata_prefetch):
                    amount=amount+prefetched[part]
            fx.ptr_store(amount, lds.ptr + tid)
        fx.gpu.barrier()
        total = fx.Int32(0)
        if const_expr(metadata_vector4 and metadata_transpose):
            total = fx.Int32(0)
            if tid < experts:
                units = fx.make_view(lds.ptr, fx.make_layout((metadata_slots, 4), (1, 1)))
                copy128 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
                for part in range_constexpr(metadata_groups // 4):
                    fragment = fx.make_rmem_tensor(4, fx.Int32)
                    fx.copy(copy128, fx.slice(units, (tid * metadata_pitch + part * 4, None)), fragment)
                    values = fragment.load()
                    for item in range_constexpr(4):
                        total = total + values[item]
            # Transposed counts for one expert overlap other experts' old
            # total slots. Finish every read before overwriting those slots.
            fx.gpu.barrier()
            if tid < experts:
                fx.ptr_store(total, lds.ptr + tid)
        else:
            if tid < experts:
                total = fx.Int32(0)
                for group in range_constexpr(metadata_groups if metadata_vector4 else count_groups):
                    total = total + fx.Int32(lds.ptr[tid + group * experts])
                fx.ptr_store(total, lds.ptr + tid)
        fx.gpu.barrier()
        native_prefix = fx.Int32(0)
        native_total0 = fx.Int32(0)
        fixed_start = fx.Int32(0)
        use_proportional = fx.Boolean(False)
        if const_expr(native_profile):
            # Counts are already complete in the original LDS region. The
            # dead wave-sum slots hold two totals and this worker's prefix.
            # These slots never alias the full prefix used by the skew path.
            if const_expr(True):
                native_n = fx.Int32(lds.ptr[tid % experts])
                native_padded = ((native_n + 255) // 256) * 256
                native_prefix = native_padded
                native_maximum = native_padded
                for shift in range_constexpr(5):
                    previous = fx.gpu.shuffle_up(native_prefix, 1 << shift, 32)
                    native_prefix = native_prefix + (tid % 32 >= 1 << shift).select(previous, 0)
                    native_maximum = fx.max(native_maximum,
                        native_maximum.shuffle_xor(1 << shift, 32))
                if (tid < experts) & (tid % 32 == 31):
                    fx.ptr_store(native_prefix, lds.ptr + experts + tid // 32)
                if (tid < experts) & (tid % 32 == 0):
                    fx.ptr_store(native_maximum, lds.ptr + maximum_base + tid // 32)
                if tid == expert:
                    fx.ptr_store(native_prefix - native_padded, lds.ptr + experts + 2)
            _lds_reuse_barrier()
            native_total0 = comm.wave_uniform_i32(fx.Int32(lds.ptr[experts]))
            native_total1 = comm.wave_uniform_i32(fx.Int32(lds.ptr[experts + 1]))
            fixed_start = comm.wave_uniform_i32(fx.Int32(lds.ptr[experts + 2]))
            fixed_start = fixed_start + (expert >= 32).select(native_total0, 0)
            all_padded = fx.max(native_total0 + native_total1, 1)
            largest = fx.max(comm.wave_uniform_i32(fx.Int32(lds.ptr[maximum_base])),
                             comm.wave_uniform_i32(fx.Int32(lds.ptr[maximum_base + 1])))
            use_proportional = largest * experts > all_padded * 2
            if use_proportional:
                # Skewed counts retain the exact adaptive mapping. Only this
                # path needs all sixty-four prefixes available to each wave.
                if tid < experts:
                    carry = (tid >= 32).select(native_total0, 0)
                    fx.ptr_store(native_prefix + carry, lds.ptr + prefix_base + tid)
                fx.gpu.barrier()
            if use_proportional:
                worker_lo, worker_hi = fx.Int32(0), fx.Int32(experts)
                for _ in range_constexpr(experts.bit_length()):
                    worker_mid = (worker_lo + worker_hi) // 2
                    worker_cumulative = fx.Int32(lds.ptr[prefix_base + fx.min(worker_mid, experts - 1)])
                    worker_share = fx.Int32(fx.Int64(worker_cumulative) * (pack_workers - experts) // fx.Int64(all_padded))
                    worker_end = worker_mid + 1 + worker_share
                    worker_advance = (worker_mid < experts) & (worker_end <= worker)
                    worker_lo = worker_advance.select(worker_mid + 1, worker_lo)
                    worker_hi = worker_advance.select(worker_hi, worker_mid)
                expert = fx.min(worker_lo, experts - 1)
                expert_start = fx.Int32(0)
                if expert > 0:
                    expert_start = fx.Int32(lds.ptr[prefix_base + expert - 1])
                expert_end = fx.Int32(lds.ptr[prefix_base + expert])
                first_worker = expert + fx.Int32(fx.Int64(expert_start) * (pack_workers - experts) // fx.Int64(all_padded))
                last_worker = expert + 1 + fx.Int32(fx.Int64(expert_end) * (pack_workers - experts) // fx.Int64(all_padded))
                worker_group = worker - first_worker
                tile_worker_groups = fx.max(last_worker - first_worker, 1)
        else:
            if const_expr(proportional_workers):
                # Give every expert one worker and distribute the remaining
                # workers by its actual padded row count. This retains the
                # two-launch protocol and avoids a fixed E64 split under skew.
                n = fx.Int32(lds.ptr[tid % experts])
                prefix = ((n + 255) // 256) * 256
                maximum = prefix
                for shift in range_constexpr(5):
                    previous = fx.gpu.shuffle_up(prefix, 1 << shift, 32)
                    prefix = prefix + (tid % 32 >= 1 << shift).select(previous, 0)
                    if const_expr(adaptive_workers):
                        maximum = fx.max(maximum, maximum.shuffle_xor(1 << shift, 32))
                if tid < experts:
                    fx.ptr_store(prefix, lds.ptr + prefix_base + tid)
                if const_expr(adaptive_workers):
                    if (tid < experts) & (tid % 32 == 0):
                        fx.ptr_store(maximum, lds.ptr + maximum_base + tid // 32)
                fx.gpu.barrier()
                if (tid >= 32) & (tid < experts):
                    prior_wave = fx.Int32(lds.ptr[prefix_base + 31])
                    fx.ptr_store(prefix + prior_wave, lds.ptr + prefix_base + tid)
                fx.gpu.barrier()
                all_padded = fx.max(fx.Int32(lds.ptr[prefix_base + experts - 1]), 1)
                use_proportional = fx.Boolean(True)
                if const_expr(adaptive_workers):
                    largest = fx.max(fx.Int32(lds.ptr[maximum_base]),
                                     fx.Int32(lds.ptr[maximum_base + 1]))
                    # The decision is WG-uniform and uses device counts only.
                    # Near-uniform shards keep the cheaper fixed worker mapping.
                    use_proportional = largest * experts > all_padded * 2
                if use_proportional:
                    worker_lo, worker_hi = fx.Int32(0), fx.Int32(experts)
                    for _ in range_constexpr(experts.bit_length()):
                        worker_mid = (worker_lo + worker_hi) // 2
                        worker_cumulative = fx.Int32(lds.ptr[prefix_base + fx.min(worker_mid, experts - 1)])
                        worker_share = fx.Int32(fx.Int64(worker_cumulative) * (pack_workers - experts) // fx.Int64(all_padded))
                        worker_end = worker_mid + 1 + worker_share
                        worker_advance = (worker_mid < experts) & (worker_end <= worker)
                        worker_lo = worker_advance.select(worker_mid + 1, worker_lo)
                        worker_hi = worker_advance.select(worker_hi, worker_mid)
                    expert = fx.min(worker_lo, experts - 1)
                    expert_start = fx.Int32(0)
                    if expert > 0:
                        expert_start = fx.Int32(lds.ptr[prefix_base + expert - 1])
                    expert_end = fx.Int32(lds.ptr[prefix_base + expert])
                    first_worker = expert + fx.Int32(fx.Int64(expert_start) * (pack_workers - experts) // fx.Int64(all_padded))
                    last_worker = expert + 1 + fx.Int32(fx.Int64(expert_end) * (pack_workers - experts) // fx.Int64(all_padded))
                    worker_group = worker - first_worker
                    tile_worker_groups = fx.max(last_worker - first_worker, 1)
        if (worker == 0) & (tid < experts):
            end = fx.Int32(0)
            if const_expr(native_profile):
                end = native_prefix + (tid >= 32).select(native_total0, 0)
            else:
                if const_expr(proportional_workers):
                    end = fx.Int32(lds.ptr[prefix_base + tid])
                else:
                    for other in range_constexpr(experts):
                        n = fx.Int32(lds.ptr[other])
                        end = end + (tid >= other).select(((n + 255) // 256) * 256, 0)
            n = fx.Int32(lds.ptr[tid])
            store(view(counts), tid, n)
            store(view(cursors), tid, n)
            store(view(ends), tid, end)
            store(view(starts), tid, end - ((n + 255) // 256) * 256)
        start = fx.Int32(0)
        if const_expr(native_profile):
            start = fixed_start
            if use_proportional:
                start = fx.Int32(0)
                if expert > 0:
                    start = fx.Int32(lds.ptr[prefix_base + expert - 1])
        elif const_expr(accepted_profile and proportional_workers):
            # uc182: the accepted prefix already contains this exact start.
            if expert > 0:
                start = fx.Int32(lds.ptr[prefix_base + expert - 1])
        else:
            # Each worker needs only its expert's start, rather than all 64
            # inclusive prefixes. Reduce the preceding padded counts per wave.
            n = fx.Int32(lds.ptr[tid % experts])
            start_part = ((tid < experts) & (tid < expert)).select(
                ((n + 255) // 256) * 256, 0)
            for shift in range_constexpr(5):
                start_part = start_part + start_part.shuffle_xor(1 << shift, 32)
            if tid % 32 == 0:
                fx.ptr_store(start_part, lds.ptr + metadata_slots + tid // 32)
        # Cache this expert's bucket histogram, then scan it within the WG.
        hb = view(histogram)
        for part in range_constexpr((chunks + pack_threads - 1) // pack_threads):
            chunk = part * pack_threads + tid
            if chunk < chunks:
                fx.ptr_store(fx.Int32(load(hb, chunk * experts + expert)),
                             lds.ptr + histogram_base + chunk)
        fx.gpu.barrier()
        if const_expr(not (accepted_profile and proportional_workers)):
            for wave in range_constexpr(wave_count):
                start = start + fx.Int32(lds.ptr[metadata_slots + wave])
        total = fx.Int32(lds.ptr[expert])
        padded = ((total + 255) // 256) * 256
        if const_expr(wave_scan):
            # uc218: isolated acceptance covers the current EP4 profile.
            # The register-carry scan keeps one prefix per lane only
            # when all 128 chunks fit this 256-thread workgroup.
            if const_expr(accepted_profile and chunks == 128 and pack_threads == 256):
                _scan_histogram_register(lds.ptr + histogram_base, chunks, pack_threads)
            else:
                _scan_histogram_waves(lds.ptr + histogram_base, chunks, pack_threads)
        else:
            for shift in range_constexpr((chunks - 1).bit_length()):
                values = []
                for part in range_constexpr((chunks + pack_threads - 1) // pack_threads):
                    chunk = part * pack_threads + tid
                    value = fx.Int32(0)
                    if chunk < chunks:
                        value = fx.Int32(lds.ptr[histogram_base + chunk])
                        if chunk >= 1 << shift:
                            value = value + fx.Int32(lds.ptr[histogram_base + chunk - (1 << shift)])
                    values.append(value)
                fx.gpu.barrier()
                for part in range_constexpr((chunks + pack_threads - 1) // pack_threads):
                    chunk = part * pack_threads + tid
                    if chunk < chunks:
                        fx.ptr_store(values[part], lds.ptr + histogram_base + chunk)
                fx.gpu.barrier()
        # Output-aligned M16 tiles keep every payload store contiguous even
        # when a tile straddles metadata chunks or the final padding boundary.
        previous_complete = fx.Boolean(False)
        for logical_tile in range(worker_group, padded // 16, tile_worker_groups):
            tile = logical_tile
            if const_expr(native_profile and worker_groups == 16):
                if not use_proportional:
                    # The fixed path has sixteen workers and a 256-row padded
                    # expert. Reorder the same M16 tasks, not the output rows.
                    jobs = padded // 256
                    iteration = logical_tile // 16
                    tile = worker_group * jobs + iteration
            relative = tile * 16 + tid % 16
            destination = start + relative
            source = fx.Int32(0)
            if relative < total:
                lo, hi = fx.Int32(0), fx.Int32(chunks)
                for _ in range_constexpr(chunks.bit_length()):
                    mid = (lo + hi) // 2
                    limit = fx.Int32(lds.ptr[histogram_base + fx.min(mid, chunks - 1)])
                    advance = (mid < chunks) & (limit <= relative)
                    lo = advance.select(mid + 1, lo)
                    hi = advance.select(hi, mid)
                chunk = lo
                before = fx.Int32(0)
                if chunk > 0:
                    before = fx.Int32(lds.ptr[histogram_base + chunk - 1])
                index = fx.Int32(load(view(buckets),
                    (chunk * experts + expert) * chunk_size + relative - before))
                source = index // route_k
                if tid < 16:
                    store(view(routes), index, destination)
                    store(view(inverse), destination, source)
                    store(view(row_weights), destination * 2, destination)
                    bits = load(view(weights, fx.Float32), index, fx.Float32).bitcast(fx.Int32)
                    store(view(row_weights), destination * 2 + 1, bits)
                if const_expr(not coalesced_input and not reg_transpose and not tdm_input):
                    _copy_row(payload, scales, output, output_scales, source,
                              destination, hidden, pack_threads, False)
            else:
                if tid < 16:
                    store(view(row_weights), destination * 2, destination)
                    store(view(row_weights), destination * 2 + 1, fx.Int32(0))
                if const_expr(not coalesced_input and not reg_transpose and not tdm_input):
                    _copy_row(payload, scales, output, output_scales, fx.Int32(0),
                              destination, hidden, pack_threads, True)
            if const_expr(coalesced_input):
                _copy_tile_coalesced(payload, scales, output, output_scales,
                                     staging_ptr, source, relative < total,
                                     start + tile * 16, hidden, pack_threads)
            if const_expr(tdm_input):
                if const_expr(accepted_profile):
                    if tile * 16 >= total:
                        _fill_padded_m16(output, output_scales, start + tile * 16,
                                         hidden, pack_threads)
                    else:
                        previous_complete = _copy_tile_tdm(payload, scales, output, output_scales, staging_ptr,
                                       source, relative < total, start + tile * 16, hidden,
                                       world * tokens, capacity, pack_threads, tdm_output, tdm_pad, payload_cpol, scale_cpol, previous_complete,
                                       ((logical_tile - worker_group) // tile_worker_groups * 2) % 3)
                else:
                    previous_complete = _copy_tile_tdm(payload, scales, output, output_scales, staging_ptr,
                                   source, relative < total, start + tile * 16, hidden,
                                   world * tokens, capacity, pack_threads, tdm_output, tdm_pad, payload_cpol, scale_cpol, previous_complete,
                                   ((logical_tile - worker_group) // tile_worker_groups * 2) % 3)
            if const_expr(reg_transpose):
                _copy_tile_regtranspose(payload, scales, output, output_scales,
                                        source, relative < total,
                                        start + tile * 16, hidden, pack_threads, reg_prefetch)
        # The last tile still owns LDS until its ASYNC stores retire.
        if const_expr(hidden == 7168 and world * tokens == 32768
                and pack_threads == 256 and tdm_input and not tdm_output and tdm_pad == 4):
            fx.rocdl.s_wait_asynccnt(0)

    @flyc.jit
    def pack(payload: fx.Pointer, scales: fx.Pointer, weights: fx.Pointer,
             buckets: fx.Pointer, histogram: fx.Pointer, counts: fx.Pointer,
             starts: fx.Pointer, ends: fx.Pointer, cursors: fx.Pointer,
             routes: fx.Pointer, inverse: fx.Pointer, row_weights: fx.Pointer,
             output: fx.Pointer, output_scales: fx.Pointer, stream: fx.Stream):
        pack_kernel(payload, scales, weights, buckets, histogram, counts, starts,
                    ends, cursors, routes, inverse, row_weights, output,
                    output_scales).launch(grid=(pack_workers,),
                                          block=(pack_threads,), stream=stream)

    return {"bucket": bucket, "pack": pack, "chunks": chunks,
            "bucket_entries": chunks * experts * chunk_size}
