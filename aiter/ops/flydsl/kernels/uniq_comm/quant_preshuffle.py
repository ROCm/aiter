# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Quantize once into both the dispatch and shared-expert FP4 layouts."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import communication_ops_utils as comm
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr

from aiter.ops.flydsl.kernels.quant_utils import (
    emit_cvt_scalef32_pk8_fp4_bf16,
    emit_mx_e8m0_scale,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_base_i64,
    buf_copy_load as load,
    buf_copy_store as store,
    ptr_buf_tensor as view,
)
from aiter.utility.mx_types import MxDtypeInt



def _packed_amax_bf16(values):
    # FlyDSL 0.5 has no typed packed BF16 maxnum operation. CDNA5 ISA
    # section 15.10, p. 438 defines numeric-over-NaN V_PK_MAX_NUM_BF16.
    # Preserve BF16 values exactly; no arithmetic rounding occurs in amax.
    words = values.bitcast(fx.Int32)
    absolute = [words[i] & fx.Int32(0x7FFF7FFF) for i in range(4)]
    pairs = []
    for i in range(2):
        pairs.append(fx.Int32(llvm.inline_asm(
            fx.Int32.ir_type, [absolute[i * 2].ir_value(), absolute[i * 2 + 1].ir_value()],
            "v_pk_max_num_bf16 $0, $1, $2", "=v,v,v", has_side_effects=False)))
    maximum = fx.Int32(llvm.inline_asm(
        fx.Int32.ir_type, [pairs[0].ir_value(), pairs[1].ir_value()],
        "v_pk_max_num_bf16 $0, $1, $2", "=v,v,v", has_side_effects=False))
    halves = fx.Vector.from_elements([maximum], fx.Int32).bitcast(fx.BFloat16)
    return fx.maxnumf(halves[0].to(fx.Float32), halves[1].to(fx.Float32))

def _pk_max_raw(left, right, cross_halves=False):
    # FlyDSL 0.5 has no typed BF16 maximumNumber atom. CDNA5 ISA
    # section 15.10 p.438 defines numeric-over-NaN packed maximum;
    # VOP3P op_sel fields select both halves into the same maximum.
    opcode = "v_pk_max_num_bf16 $0, $1, $2"
    if cross_halves:
        opcode += " op_sel:[0,1] op_sel_hi:[0,1]"
    return fx.Int32(llvm.inline_asm(
        fx.Int32.ir_type, [left.ir_value(), right.ir_value()],
        opcode, "=v,v,v", has_side_effects=False))


@flyc.jit
def _raw_roundup_scale_reference(values, branchless: fx.Constexpr[bool] = False):
    words = values.bitcast(fx.Int32)
    absolute = [words[i] & fx.Int32(0x7FFF7FFF) for i in range(4)]
    first = _pk_max_raw(absolute[0], absolute[1])
    second = _pk_max_raw(absolute[2], absolute[3])
    maximum = _pk_max_raw(first, second)
    maximum = _pk_max_raw(maximum, maximum.shuffle_xor(1, 32))
    maximum = _pk_max_raw(maximum, maximum.shuffle_xor(2, 32))
    maximum = _pk_max_raw(maximum, maximum, True)
    biased = (maximum >> 23) & fx.Int32(255)
    fraction = maximum & fx.Int32(127)
    # For normal BF16 with exponent >= 4, ceil_pow2(amax / 6) is
    # exponent-2 plus one exactly when the 7-bit fraction exceeds 64.
    # The fraction==64 reciprocal product rounds to the exact power of two.
    exponent = biased - fx.Int32(2) + fx.Int32(fraction > fx.Int32(64))
    exact_f32 = (maximum & fx.Int32(0xFFFF0000)).bitcast(fx.Float32)
    if const_expr(branchless):
        # Preserve the existing FP32 denormal mode through the same reference
        # scale formula. A select trades the unrolled CFG for independent ALU.
        small = fx.Int32(emit_mx_e8m0_scale(exact_f32, dtype=MxDtypeInt.FP4_E2M1))
        exponent = (biased < fx.Int32(4)).select(small, exponent)
        exponent = (biased == fx.Int32(255)).select(255, exponent)
    else:
        if biased < fx.Int32(4):
            # Preserve the original FP32 denormal-mode behavior for tiny inputs.
            exponent = fx.Int32(emit_mx_e8m0_scale(exact_f32, dtype=MxDtypeInt.FP4_E2M1))
        if biased == fx.Int32(255):
            exponent = fx.Int32(255)
    return exponent



def _pk_uint_max(left, right, cross=False):
    # FlyDSL 0.5 has no packed U16 maximum atom. CDNA5 ISA 7.7 defines
    # V_PK_MAX_U16 and OPSEL. Positive finite BF16 bits are monotonic U16.
    opcode = "v_pk_max_u16 $0, $1, $2"
    if cross:
        opcode += " op_sel:[0,1] op_sel_hi:[0,1]"
    return fx.Int32(llvm.inline_asm(fx.Int32.ir_type,
        [left.ir_value(),right.ir_value()],opcode,"=v,v,v",has_side_effects=False))


def _pk_uint_max3(a,b,c):
    # CDNA5 ISA 7.7 has packed ternary U16 maximum; the typed DSL has no atom.
    return fx.Int32(llvm.inline_asm(fx.Int32.ir_type,
        [a.ir_value(),b.ir_value(),c.ir_value()],
        "v_pk_max3_u16 $0, $1, $2, $3","=v,v,v,v",has_side_effects=False))


def _uint_dpp1(value):
    # The stable shuffle lowers separately. ISA 7.9 permits the VOP2 U32
    # maximum to consume DPP quad operands in the same instruction.
    return fx.Int32(llvm.inline_asm(fx.Int32.ir_type,[value.ir_value()],
        "v_max_u32 $0, $1, $1 quad_perm:[1,0,3,2]","=v,v",has_side_effects=False))


def _uint_dpp2(value):
    return fx.Int32(llvm.inline_asm(fx.Int32.ir_type,[value.ir_value()],
        "v_max_u32 $0, $1, $1 quad_perm:[2,3,0,1]","=v,v",has_side_effects=False))


@flyc.jit
def _raw_roundup_scale(values, branchless: fx.Constexpr[bool] = False):
    words=values.bitcast(fx.Int32)
    absolute=[words[i]&fx.Int32(0x7FFF7FFF) for i in range(4)]
    maximum=_pk_uint_max(_pk_uint_max3(absolute[0],absolute[1],absolute[2]),absolute[3])
    maximum=_pk_uint_max(maximum,maximum,True)
    maximum=_uint_dpp2(_uint_dpp1(maximum))
    biased=(maximum>>23)&fx.Int32(255)
    fraction=maximum&fx.Int32(127)
    exponent=biased-fx.Int32(2)+fx.Int32(fraction>fx.Int32(64))
    exact_f32=(maximum&fx.Int32(0xFFFF0000)).bitcast(fx.Float32)
    if biased<fx.Int32(4):
        exponent=fx.Int32(emit_mx_e8m0_scale(exact_f32,dtype=MxDtypeInt.FP4_E2M1))
    if biased==fx.Int32(255):
        exponent=fx.Int32(255)
        if fraction!=fx.Int32(0):
            # Unsigned max makes any NaN visible. All four lanes in this
            # original MX32 quad take the fallback, preserving numeric-over-
            # NaN and all-NaN semantics of the frozen independent oracle.
            exponent=_raw_roundup_scale_reference(values,branchless)
    return exponent



# uc225: accepted only for the existing defer_scale_output profile.
@flyc.jit
def _raw_roundup_scale_accepted(values, branchless: fx.Constexpr[bool] = False):
    words=values.bitcast(fx.Int32)
    absolute=[words[i]&fx.Int32(0x7FFF7FFF) for i in range(4)]
    maximum=_pk_uint_max(_pk_uint_max3(absolute[0],absolute[1],absolute[2]),absolute[3])
    maximum=_pk_uint_max(maximum,maximum,True)
    maximum=_uint_dpp2(_uint_dpp1(maximum))
    # The maximum is duplicated into both BF16 halves. For finite
    # normal B, floor((B-193)/128) equals exponent-2+(fraction>64).
    # Subtracting only the high-half bias cannot borrow from the low half.
    exponent=(maximum-fx.Int32(0x00C10000))>>23
    exact_f32=(maximum&fx.Int32(0xFFFF0000)).bitcast(fx.Float32)
    # Normal finite MX32 groups avoid both exceptional subpaths.
    if (maximum<fx.Int32(0x02000000)) | (maximum>=fx.Int32(0x7F800000)):
        if maximum<fx.Int32(0x02000000):
            exponent=fx.Int32(emit_mx_e8m0_scale(exact_f32,dtype=MxDtypeInt.FP4_E2M1))
        if maximum>=fx.Int32(0x7F800000):
            fraction=maximum&fx.Int32(127)
            exponent=fx.Int32(255)
            if fraction!=fx.Int32(0):
                # Unsigned max makes any NaN visible. All four lanes in this
                # original MX32 quad take the fallback, preserving numeric-over-
                # NaN and all-NaN semantics of the frozen independent oracle.
                exponent=_raw_roundup_scale_reference(values,branchless)
    return exponent



def _pack_scale_quad(value):
    # The stable XOR shuffle followed by OR uses separate instructions.
    # CDNA5 Shader Guide 4.6.9 DPP_ROW_XMASK maps each 16-lane row by XOR.
    # All source lanes participate before the batched scale-store predicate.
    value = fx.Int32(llvm.inline_asm(fx.Int32.ir_type, [value.ir_value()],
        "v_or_b32 $0, $1, $1 row_xmask:4", "=v,v", has_side_effects=False))
    return fx.Int32(llvm.inline_asm(fx.Int32.ir_type, [value.ir_value()],
        "v_or_b32 $0, $1, $1 row_xmask:8", "=v,v", has_side_effects=False))



def build_quant_preshuffle(*, tokens, hidden, threads=256, unroll=False, tile_h=0, swizzle_lds=False, packed_amax=False, input_prefetch=0, tile_rows=16, raw_scale=False, data_cpol=False, input_tdm=False, scale_xor=False, q_vector=False, output_tdm=False, wave_input=False, input_fragment_h=0, input_fragment_buffers=1, input_reuse_wave_rows=False, branchless_scale=False, dispatch_system_stores=False, apre_scale_cpol=0, dispatch_store_cpol=0, reset_ready_chunks=0):
    """Write row-major dispatch rows and the frozen shared GEMM's M16/M128 ABI.

    Both outputs use the same quantized word and E8M0 exponent. There is no
    second load of the row-major payload, and no shared-FFN pack launch.
    The optional ready pointer belongs to the preceding dispatch completion
    boundary: the caller must finish the old dispatch before this quant runs.
    """
    if not isinstance(reset_ready_chunks, int) or not 0 <= reset_ready_chunks <= threads:
        raise ValueError("Ready reset must fit within the first quant workgroup")
    if tile_h:
        return build_tiled_quant_preshuffle(tokens=tokens, hidden=hidden, threads=threads,
                                            tile_h=tile_h, unroll=unroll, swizzle_lds=swizzle_lds, packed_amax=packed_amax, input_prefetch=input_prefetch, tile_rows=tile_rows, raw_scale=raw_scale, data_cpol=data_cpol, input_tdm=input_tdm, scale_xor=scale_xor, q_vector=q_vector, output_tdm=output_tdm, wave_input=wave_input, input_fragment_h=input_fragment_h, input_fragment_buffers=input_fragment_buffers, input_reuse_wave_rows=input_reuse_wave_rows, branchless_scale=branchless_scale, dispatch_system_stores=dispatch_system_stores, apre_scale_cpol=apre_scale_cpol, dispatch_store_cpol=dispatch_store_cpol, reset_ready_chunks=reset_ready_chunks)
    if tokens % 128 or hidden % 256 or threads not in (128, 256, 512, 1024):
        raise ValueError("dual-layout quant requires T128, H256 and 128/256/512 threads")
    waves = threads // 32
    payload_words, scale_bytes = hidden // 8, hidden // 32

    ready_tag = f"_resetready{reset_ready_chunks}" if reset_ready_chunks else ""
    @flyc.kernel(name="uniq_origin_quant_shared_preshuffle" + ready_tag,
                 known_block_size=(threads, 1, 1))
    def kernel(x: fx.Pointer, q: fx.Pointer, scales: fx.Pointer,
               shared_q: fx.Pointer, shared_scales: fx.Pointer, dispatch_ready: fx.Pointer):
        if const_expr(reset_ready_chunks):
            if (fx.block_idx.x == 0) & (fx.thread_idx.x < reset_ready_chunks):
                store(view(dispatch_ready, fx.Int64), fx.thread_idx.x, fx.Int64(0), fx.Int64)
        tid = fx.thread_idx.x
        row = fx.block_idx.x * waves + tid // 32
        lane = tid % 32
        xb = view(x, fx.BFloat16, unit_elems=8, unit_stride=1)
        qb, aq = view(q), view(shared_q)
        sb, asc = view(scales, fx.Uint8), view(shared_scales, fx.Uint8)
        if row < tokens:
            for chunk in (range_constexpr(hidden // 256) if const_expr(unroll)
                          else range(hidden // 256)):
                col = chunk * 256 + lane * 8
                values = load(xb, row * hidden + col, fx.BFloat16, 8)
                vals = values.to(fx.Float32)
                amax = abs(vals[0])
                for item in range_constexpr(1, 8):
                    amax = fx.maxnumf(amax, abs(vals[item]))
                amax = fx.maxnumf(amax, amax.shuffle_xor(1, 32))
                amax = fx.maxnumf(amax, amax.shuffle_xor(2, 32))
                exponent = fx.Int32(emit_mx_e8m0_scale(amax, dtype=MxDtypeInt.FP4_E2M1))
                forward = (exponent << 23).bitcast(fx.Float32)
                word = fx.Int32(emit_cvt_scalef32_pk8_fp4_bf16(
                    values, forward, i32_ty=fx.Int32.ir_type))
                store(qb, row * payload_words + col // 8, word)
                # APRE payload: [M16 group, K32 group, row, four dwords].
                apre_word = ((row // 16 * scale_bytes + col // 32) * 16
                             + row % 16) * 4 + (col % 32) // 8
                store(aq, apre_word, word)
                if lane % 4 == 0:
                    store(sb, row * scale_bytes + col // 32, fx.Uint8(exponent), fx.Uint8)
                    # APRE scales: [M128 group, K128 group, row, four bytes].
                    apre_scale = ((row // 128 * (hidden // 128) + col // 128) * 128
                                  + row % 128) * 4 + (col % 128) // 32
                    store(asc, apre_scale, fx.Uint8(exponent), fx.Uint8)

    if reset_ready_chunks:
        @flyc.jit
        def run(x: fx.Pointer, q: fx.Pointer, scales: fx.Pointer,
                shared_q: fx.Pointer, shared_scales: fx.Pointer,
                dispatch_ready: fx.Pointer, stream: fx.Stream):
            kernel(x, q, scales, shared_q, shared_scales, dispatch_ready).launch(
                grid=((tokens + waves - 1) // waves,), block=(threads,), stream=stream)
    else:
        @flyc.jit
        def run(x: fx.Pointer, q: fx.Pointer, scales: fx.Pointer,
                shared_q: fx.Pointer, shared_scales: fx.Pointer, stream: fx.Stream):
            # Keep the public legacy ABI. This constexpr variant never reads
            # the private placeholder argument as a ready pointer.
            kernel(x, q, scales, shared_q, shared_scales, q).launch(
                grid=((tokens + waves - 1) // waves,), block=(threads,), stream=stream)

    return run


@flyc.jit
def _store_quant_apre_async(staging: fx.Pointer, output: fx.Pointer,
        base_offset: fx.Int32, units: fx.Constexpr[int], threads: fx.Constexpr[int],
        group: fx.Constexpr[int]):
    # CDNA5 ISA 10.8.1 adds INST_OFFSET to both GVS and LDS addresses.
    # The swizzle repeats every 128 units, so a 512-unit step is affine
    # in both addresses. One immutable operand set avoids address ALU and
    # survives all XACKs without reusing any pending address register.
    base = fx.Int64(buf_base_i64(output)) + fx.Int64(base_offset) * 4
    tid = fx.thread_idx.x
    logical = tid * 4
    logical = logical ^ (((logical >> 6) & 7) << 2)
    local = fx.Int32(fx.ptrtoint(staging)) + logical * 4
    offset = fx.Uint32(tid * 16)
    instructions = ["global_store_async_from_lds_b128 $0, $1, $2 "
                    + f"offset:{part * threads * 16} th:TH_STORE_NT_WB scope:SCOPE_DEV"
                    for part in range_constexpr(units // threads)]
    instructions.append("s_wait_xcnt 0")
    llvm.InlineAsmOp(res=None, operands_=[offset.ir_value(), local.ir_value(), base.ir_value()],
        asm_string="\n".join(instructions), constraints="v,v,s,~{memory}",
        has_side_effects=True, is_align_stack=False)
    if const_expr(units % threads != 0):
        if tid < units % threads:
            llvm.InlineAsmOp(res=None, operands_=[offset.ir_value(), local.ir_value(), base.ir_value()],
                asm_string=f"global_store_async_from_lds_b128 $0, $1, $2 offset:{units // threads * threads * 16} "
                           + "th:TH_STORE_NT_WB scope:SCOPE_DEV\ns_wait_xcnt 0",
                constraints="v,v,s,~{memory}", has_side_effects=True, is_align_stack=False)


@flyc.jit
def _typed_quant_input(x: fx.Pointer, row: fx.Int32, column: fx.Int32,
                       hidden: fx.Constexpr[int]):
    # The fixed T8192/H7168 input fits below 2**32 bytes.
    # Zero-extend the uniform byte offset into the SGPR base;
    # only the small within-row column enters GVS VADDR.
    row_bytes = fx.Uint32(comm.wave_uniform_i32(row)) * (hidden * 2)
    base = fx.Int64(buf_base_i64(x)) + fx.Int64(row_bytes)
    ptype = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Global, 16)
    pointer = fx.inttoptr(ptype, base) + column
    return fx.generic_load(pointer, count=8, nontemporal=True)


def build_tiled_quant_preshuffle(*, tokens, hidden, threads=256, tile_h=1024, unroll=False, swizzle_lds=False, packed_amax=False, input_prefetch=0, tile_rows=16, raw_scale=False, data_cpol=False, input_tdm=False, scale_xor=False, q_vector=False, output_tdm=False, wave_input=False, input_fragment_h=0, input_fragment_buffers=1, input_reuse_wave_rows=False, branchless_scale=False, dispatch_system_stores=False, apre_scale_cpol=0, dispatch_store_cpol=0, reset_ready_chunks=0):
    """Use a small LDS transpose to coalesce the additional shared-APRE stores."""
    if not isinstance(reset_ready_chunks, int) or not 0 <= reset_ready_chunks <= threads:
        raise ValueError("Ready reset must fit within the first quant workgroup")
    if (tokens % 128 or hidden % tile_h or tile_h % 256
            or threads not in (128, 256, 512, 1024)):
        raise ValueError("tiled dual-layout quant requires T128 and aligned H256 tiles")
    if tile_rows not in (16, 32) or tile_h % (256 * max(input_prefetch, 1)):
        raise ValueError('Quant tile and prefetch must cover complete MX groups')
    if input_fragment_h and (not (input_tdm and wave_input) or tile_h % input_fragment_h
            or input_fragment_h != 256 * max(input_prefetch, 1)
            or input_fragment_buffers not in (1, 2)):
        raise ValueError("Fragmented input must match one complete private quant batch")
    if dispatch_store_cpol and dispatch_store_cpol not in (24, 25, 28, 30):
        raise ValueError('Direct-origin output hints must retain SYS scope')
    dispatch_cpol = dispatch_store_cpol or (25 if dispatch_system_stores else 23 if data_cpol else 0)
    input_row_pitch = (input_fragment_h or tile_h) * input_fragment_buffers
    waves, h_tiles = threads // 32, hidden // tile_h
    payload_words, scale_words = tile_rows * tile_h // 8, tile_rows * tile_h // 128

    # uc222: three paired isolated rounds accepted batched scale stores.
    # Keep all shuffles at full EXEC; only publication shares one predicate.
    defer_scale_output = (tokens == 8192 and hidden == 7168 and threads == 512
        and tile_h == 3584 and tile_rows == 16 and input_prefetch == 7
        and unroll and swizzle_lds and raw_scale and data_cpol and scale_xor
        and not input_tdm and not q_vector and not output_tdm
        and not branchless_scale and dispatch_system_stores
        and dispatch_store_cpol == 24 and apre_scale_cpol == 0)

    ready_tag = f"_resetready{reset_ready_chunks}" if reset_ready_chunks else ""
    quant_profile = "uc374_typed_gvs_nt" if defer_scale_output else "uc368_constoffset_scalefirst"
    @flyc.kernel(name=f"uniq_quant_{quant_profile}_h{tile_h}_m{tile_rows}p{input_prefetch}_tdmin{int(input_tdm)}" + ready_tag,
                 known_block_size=(threads, 1, 1))
    def kernel(x: fx.Pointer, q: fx.Pointer, scales: fx.Pointer,
               shared_q: fx.Pointer, shared_scales: fx.Pointer, dispatch_ready: fx.Pointer):
        tid = fx.thread_idx.x
        if const_expr(reset_ready_chunks):
            # Only this WG writes ready. Kernel completion and the existing
            # quant-done event precede every dispatch producer/comm role.
            # The common quant barriers remain outside this thread predicate.
            if (fx.block_idx.x == 0) & (tid < reset_ready_chunks):
                store(view(dispatch_ready, fx.Int64), tid, fx.Int64(0), fx.Int64)
        wave, lane = tid // 32, tid % 32
        m_group, h_tile = fx.block_idx.x // h_tiles, fx.block_idx.x % h_tiles
        xb = view(x, fx.BFloat16, unit_elems=8, unit_stride=1)
        qb, sb = view(q), view(scales)
        aq = view(shared_q, fx.Int32, unit_elems=4, unit_stride=1)
        asc = view(shared_scales)
        allocator = fx.SharedAllocator()
        qp = allocator.allocate(fx.Array[fx.Int32, payload_words]).peek()
        sp = allocator.allocate(fx.Array[fx.Int32, scale_words]).peek()
        if const_expr(input_tdm):
            # A whole row-major BF16 tile enters LDS before quantization.
            # CDNA5 TensorLoad carries TENSORcnt; the barrier makes every
            # wave's part visible before UniversalCopy128b reads the tile.
            input_storage = allocator.allocate(fx.Array[fx.BFloat16, (waves if input_reuse_wave_rows else tile_rows) * input_row_pitch]).peek()
            input_units = fx.make_view(input_storage.ptr,
                fx.make_layout(((waves if input_reuse_wave_rows else tile_rows) * input_row_pitch, 8), (1, 1)))
            input_copy = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
            tile = (tile_rows, tile_h)
            global_type = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Global, 16)
            global_input = fx.make_view(fx.inttoptr(global_type, buf_base_i64(x)),
                fx.make_layout((tokens, hidden), (hidden, 1)))
            if const_expr(not wave_input):
                input_atom, input_coords = fx.rocdl.cdna5.make_tiled_tdm_atom(
                    fx.rocdl.TensorLoad(cache_modifier=22), global_input,
                    fx.make_layout(tile, (tile_h, 1)), tile, num_warps=waves)
                input_box = fx.make_view(input_storage.ptr,
                    fx.make_layout((tile, 1), ((tile_h, 1), tile_rows * tile_h)))
                input_s, input_g = fx.rocdl.cdna5.tdm_partition(
                    input_atom, wave, fx.make_layout(waves, 1), input_box,
                    fx.zipped_divide(input_coords, tile)[None, (m_group, None)])
                fx.copy(input_atom, input_g[None, h_tile], input_s[None, 0])
                fx.rocdl.s_wait_tensorcnt(0)
                fx.gpu.barrier()
        for row_part in range_constexpr(tile_rows // waves):
            within_row = row_part * waves + wave
            row = m_group * tile_rows + within_row
            input_row = wave if const_expr(input_reuse_wave_rows) else within_row
            if const_expr(input_tdm and wave_input and not input_fragment_h):
                # Every wave writes and reads its own LDS row. CDNA5 ISA
                # 15.5: s_wait_tensorcnt 0 retires that wave's TensorLoad;
                # no other wave consumes these bytes before the output barrier.
                row_tile = (1, tile_h)
                row_atom, row_coords = fx.rocdl.cdna5.make_tiled_tdm_atom(
                    fx.rocdl.TensorLoad(cache_modifier=22), global_input,
                    fx.make_layout(row_tile, (tile_h, 1)), row_tile, num_warps=1)
                row_box = fx.make_view(input_storage.ptr + within_row * tile_h,
                    fx.make_layout((row_tile, 1), ((tile_h, 1), tile_h)))
                row_s, row_g = fx.rocdl.cdna5.tdm_partition(
                    row_atom, 0, fx.make_layout(1, 1), row_box,
                    fx.zipped_divide(row_coords, row_tile)[None, (row, None)])
                fx.copy(row_atom, row_g[None, h_tile], row_s[None, 0])
                fx.rocdl.s_wait_tensorcnt(0)
            if const_expr(input_fragment_h and input_fragment_buffers == 2):
                _quant_input_fragment(x, input_storage.ptr, row, h_tile * tile_h // input_fragment_h,
                    input_row, 0, tokens, hidden, input_fragment_h, input_fragment_buffers)
            # Independent BF16 loads precede conversion, amax and stores.
            # Each fragment remains exact and owns its original 32-value MX block.
            for group in (range_constexpr(tile_h // (256 * max(input_prefetch, 1)))
                          if const_expr(unroll) else range(tile_h // (256 * max(input_prefetch, 1)))):
                if const_expr(input_fragment_h):
                    if const_expr(input_fragment_buffers == 1):
                        _quant_input_fragment(x, input_storage.ptr, row,
                            h_tile * tile_h // input_fragment_h + group, input_row, 0,
                            tokens, hidden, input_fragment_h, input_fragment_buffers)
                    # ISA 10.11: only this wave produces and consumes its row.
                    # The next H tile uses a different LDS slot while current
                    # values are converted and written into the output transpose.
                    fx.rocdl.s_wait_tensorcnt(0)
                    if const_expr(input_fragment_buffers == 2):
                        if group + 1 < tile_h // input_fragment_h:
                            _quant_input_fragment(x, input_storage.ptr, row,
                                h_tile * tile_h // input_fragment_h + group + 1,
                                input_row, (group + 1) % 2, tokens, hidden,
                                input_fragment_h, input_fragment_buffers)
                fragments = []
                for part in range_constexpr(max(input_prefetch, 1)):
                    within = (group * max(input_prefetch, 1) + part) * 256 + lane * 8
                    if const_expr(input_tdm):
                        fragment = fx.make_rmem_tensor(8, fx.BFloat16)
                        input_offset = within_row * tile_h + within
                        if const_expr(input_fragment_h):
                            input_offset = (input_row * input_fragment_buffers +
                                group % input_fragment_buffers) * input_fragment_h + part * 256 + lane * 8
                        fx.copy(input_copy,
                            fx.slice(input_units, (input_offset, None)), fragment)
                        fragments.append(fragment.load())
                    else:
                        # Only the accepted T8192/H7168 geometry uses the
                        # uniform u32 row base and typed NT GVS loads.
                        if const_expr(defer_scale_output):
                            fragments.append(_typed_quant_input(x, row,
                                h_tile * tile_h + within, hidden))
                        else:
                            fragments.append(load(xb, row * hidden + h_tile * tile_h + within,
                                                  fx.BFloat16, 8, cache_modifier=22 if data_cpol else 0))
                if const_expr(defer_scale_output):
                    output_exponents = []
                    for part in range_constexpr(max(input_prefetch, 1)):
                        within_col = (group * max(input_prefetch, 1) + part) * 256 + lane * 8
                        col = h_tile * tile_h + within_col
                        values = fragments[part]
                        if const_expr(raw_scale):
                            exponent = _raw_roundup_scale_accepted(values, branchless_scale)
                        else:
                            if const_expr(packed_amax):
                                amax = _packed_amax_bf16(values)
                            else:
                                vals = values.to(fx.Float32)
                                amax = abs(vals[0])
                                for item in range_constexpr(1, 8):
                                    amax = fx.maxnumf(amax, abs(vals[item]))
                            amax = fx.maxnumf(amax, amax.shuffle_xor(1, 32))
                            amax = fx.maxnumf(amax, amax.shuffle_xor(2, 32))
                            exponent = fx.Int32(emit_mx_e8m0_scale(amax, dtype=MxDtypeInt.FP4_E2M1))
                        forward = (exponent << 23).bitcast(fx.Float32)
                        word = fx.Int32(emit_cvt_scalef32_pk8_fp4_bf16(
                            values, forward, i32_ty=fx.Int32.ir_type))
                        output_exponents.append(exponent)
                        if const_expr(q_vector):
                            words = fx.Vector.from_elements([
                                fx.Int32(fx.gpu.shuffle_idx(word, lane // 4 * 4 + i, 32))
                                for i in range_constexpr(4)], fx.Int32)
                            if lane % 4 == 0:
                                store(view(q, fx.Int32, unit_elems=4, unit_stride=1),
                                      row * (hidden // 8) + col // 8, words, fx.Int32, 4,
                                      cache_modifier=dispatch_cpol)
                        else:
                            store(qb, row * (hidden // 8) + col // 8, word, cache_modifier=dispatch_cpol)
                        lds_word = ((within_row // 16 * (tile_h // 32) + within_col // 32)
                                    * 16 + within_row % 16) * 4 + lane % 4
                        if const_expr(swizzle_lds):
                            # CDNA5 Shader Guide 4.7.1: 64 banks, four bytes each.
                            # Mix K32 into M16's low bits; keep each vector aligned.
                            lds_word = lds_word ^ (((lds_word >> 6) & 7) << 2)
                        fx.ptr_store(word, qp.ptr + lds_word)
                    output_scales = []
                    for part in range_constexpr(max(input_prefetch, 1)):
                        within_col = (group * max(input_prefetch, 1) + part) * 256 + lane * 8
                        col = h_tile * tile_h + within_col
                        exponent = output_exponents[part]
                        if const_expr(scale_xor):
                            packed_exponents = exponent << ((lane % 16 // 4) * 8)
                            packed_exponents = _pack_scale_quad(packed_exponents)
                        else:
                            packed_exponents = fx.Int32(0)
                            for byte in range_constexpr(4):
                                value = fx.gpu.shuffle_idx(exponent, lane // 16 * 16 + byte * 4, 32)
                                packed_exponents = packed_exponents | (value << (byte * 8))
                        output_scales.append(packed_exponents)
                    if lane % 16 == 0:
                        for part in range_constexpr(max(input_prefetch, 1)):
                            within_col = (group * max(input_prefetch, 1) + part) * 256 + lane * 8
                            col = h_tile * tile_h + within_col
                            packed_exponents = output_scales[part]
                            fx.ptr_store(packed_exponents,
                                         sp.ptr + within_col // 128 * tile_rows + within_row)
                else:
                    for part in range_constexpr(max(input_prefetch, 1)):
                        within_col = (group * max(input_prefetch, 1) + part) * 256 + lane * 8
                        col = h_tile * tile_h + within_col
                        values = fragments[part]
                        if const_expr(raw_scale):
                            exponent = _raw_roundup_scale(values, branchless_scale)
                        else:
                            if const_expr(packed_amax):
                                amax = _packed_amax_bf16(values)
                            else:
                                vals = values.to(fx.Float32)
                                amax = abs(vals[0])
                                for item in range_constexpr(1, 8):
                                    amax = fx.maxnumf(amax, abs(vals[item]))
                            amax = fx.maxnumf(amax, amax.shuffle_xor(1, 32))
                            amax = fx.maxnumf(amax, amax.shuffle_xor(2, 32))
                            exponent = fx.Int32(emit_mx_e8m0_scale(amax, dtype=MxDtypeInt.FP4_E2M1))
                        forward = (exponent << 23).bitcast(fx.Float32)
                        word = fx.Int32(emit_cvt_scalef32_pk8_fp4_bf16(
                            values, forward, i32_ty=fx.Int32.ir_type))
                        if const_expr(q_vector):
                            words = fx.Vector.from_elements([
                                fx.Int32(fx.gpu.shuffle_idx(word, lane // 4 * 4 + i, 32))
                                for i in range_constexpr(4)], fx.Int32)
                            if lane % 4 == 0:
                                store(view(q, fx.Int32, unit_elems=4, unit_stride=1),
                                      row * (hidden // 8) + col // 8, words, fx.Int32, 4,
                                      cache_modifier=dispatch_cpol)
                        else:
                            store(qb, row * (hidden // 8) + col // 8, word, cache_modifier=dispatch_cpol)
                        lds_word = ((within_row // 16 * (tile_h // 32) + within_col // 32)
                                    * 16 + within_row % 16) * 4 + lane % 4
                        if const_expr(swizzle_lds):
                            # CDNA5 Shader Guide 4.7.1: 64 banks, four bytes each.
                            # Mix K32 into M16's low bits; keep each vector aligned.
                            lds_word = lds_word ^ (((lds_word >> 6) & 7) << 2)
                        fx.ptr_store(word, qp.ptr + lds_word)
                        if const_expr(scale_xor):
                            packed_exponents = exponent << ((lane % 16 // 4) * 8)
                            packed_exponents = packed_exponents | packed_exponents.shuffle_xor(4, 32)
                            packed_exponents = packed_exponents | packed_exponents.shuffle_xor(8, 32)
                        else:
                            packed_exponents = fx.Int32(0)
                            for byte in range_constexpr(4):
                                value = fx.gpu.shuffle_idx(exponent, lane // 16 * 16 + byte * 4, 32)
                                packed_exponents = packed_exponents | (value << (byte * 8))
                        if lane % 16 == 0:
                            store(sb, row * (hidden // 128) + col // 128, packed_exponents, cache_modifier=dispatch_cpol)
                            fx.ptr_store(packed_exponents,
                                         sp.ptr + within_col // 128 * tile_rows + within_row)
        if const_expr(defer_scale_output):
            # The transpose reads only LDS; SYS dispatch stores are
            # disjoint and remain live until kernel retirement.
            fx.rocdl.s_wait_dscnt(0)
            fx.rocdl.s_barrier_signal(-1)
        else:
            fx.gpu.barrier()
        lds_units = fx.make_view(qp.ptr, fx.make_layout((payload_words, 4), (1, 1)))
        shared_copy = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
        apre_base = (m_group * (tile_rows // 16) * (hidden // 32)
                     + h_tile * (tile_h // 32)) * 16 * 4
        if const_expr(defer_scale_output):
            fx.rocdl.s_barrier_wait(0xffff)
        if const_expr(defer_scale_output):
            # Quantization already published each exact packed scale in LDS.
            # Reuse it for coalesced row-major dispatch output after the common
            # transpose barrier; no second scale computation or allocation exists.
            for scale_part in range_constexpr((scale_words + threads - 1) // threads):
                scale_unit = scale_part * threads + tid
                if scale_unit < scale_words:
                    scale_row = scale_unit // (tile_h // 128)
                    scale_column = scale_unit % (tile_h // 128)
                    scale_value = fx.Int32(sp.ptr[scale_column * tile_rows + scale_row])
                    scale_offset = (m_group * tile_rows + scale_row) * (hidden // 128) + h_tile * (tile_h // 128) + scale_column
                    store(sb, scale_offset, scale_value, cache_modifier=dispatch_cpol)
        for part in range_constexpr((scale_words + threads - 1) // threads):
            word_index = part * threads + tid
            if word_index < scale_words:
                k128, within_row = word_index // tile_rows, word_index % tile_rows
                row = m_group * tile_rows + within_row
                offset = ((row // 128 * (hidden // 128)
                           + h_tile * (tile_h // 128) + k128) * 128
                          + row % 128)
                store(asc, offset, fx.Int32(sp.ptr[word_index]), cache_modifier=apre_scale_cpol)
        if const_expr(output_tdm):
            if const_expr(swizzle_lds):
                raise ValueError("Tensor output requires the linear APRE LDS buffer")
            # APRE is contiguous within one M16 group / H slice. TensorStore
            # directly consumes this LDS allocation; typed TDM splits columns
            # between waves and preserves a larger global M16-group stride.
            out_tile = (tile_rows // 16, tile_h // 8 * 16)
            out_type = fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 16)
            out_global = fx.make_view(fx.inttoptr(out_type,
                buf_base_i64(shared_q) + fx.Int64(apre_base) * 4),
                fx.make_layout((tile_rows // 16, hidden // 8 * 16), (hidden // 8 * 16, 1)))
            out_atom, out_coords = fx.rocdl.cdna5.make_tiled_tdm_atom(
                fx.rocdl.TensorStore(cache_modifier=23), out_global,
                fx.make_layout(out_tile, (out_tile[1], 1)), out_tile, num_warps=waves)
            out_box = fx.make_view(qp.ptr,
                fx.make_layout((out_tile, 1), ((out_tile[1], 1), payload_words)))
            tensor_s, tensor_g = fx.rocdl.cdna5.tdm_partition(
                out_atom, wave, fx.make_layout(waves, 1), out_box,
                fx.zipped_divide(out_coords, out_tile)[None, (0, None)])
            fx.copy(out_atom, tensor_s[None, 0], tensor_g[None, 0])
            fx.rocdl.s_wait_tensorcnt(0)
        else:
            if const_expr(tokens == 8192 and hidden == 7168 and threads == 512 and tile_h == 3584 and tile_rows == 16 and swizzle_lds):
                _store_quant_apre_async(qp.ptr, shared_q, apre_base, payload_words // 4, threads, 1)
            else:
                for part in range_constexpr((payload_words // 4 + threads - 1) // threads):
                    unit = part * threads + tid
                    if unit < payload_words // 4:
                        fragment = fx.make_rmem_tensor(4, fx.Int32)
                        logical = unit * 4
                        if const_expr(swizzle_lds):
                            logical = logical ^ (((logical >> 6) & 7) << 2)
                        fx.copy(shared_copy, fx.slice(lds_units, (logical, None)), fragment)
                        m16, inner = unit // (tile_h // 32 * 16), unit % (tile_h // 32 * 16)
                        store(aq, apre_base + m16 * (hidden // 32) * 16 * 4 + inner * 4,
                              fragment.load(), fx.Int32, 4, cache_modifier=23 if data_cpol else 0)
        if const_expr(tokens == 8192 and hidden == 7168 and threads == 512 and tile_h == 3584 and tile_rows == 16 and swizzle_lds and not output_tdm):
            fx.rocdl.s_wait_asynccnt(0)

    if reset_ready_chunks:
        @flyc.jit
        def run(x: fx.Pointer, q: fx.Pointer, scales: fx.Pointer,
                shared_q: fx.Pointer, shared_scales: fx.Pointer,
                dispatch_ready: fx.Pointer, stream: fx.Stream):
            kernel(x, q, scales, shared_q, shared_scales, dispatch_ready).launch(
                grid=(tokens // tile_rows * h_tiles,), block=(threads,), stream=stream)
    else:
        @flyc.jit
        def run(x: fx.Pointer, q: fx.Pointer, scales: fx.Pointer,
                shared_q: fx.Pointer, shared_scales: fx.Pointer, stream: fx.Stream):
            kernel(x, q, scales, shared_q, shared_scales, q).launch(
                grid=(tokens // tile_rows * h_tiles,), block=(threads,), stream=stream)

    # uc116: three paired isolated rounds accepted direct VMEM input and
    # max-ilp for this exact dual-layout profile. Historical TDM configurations
    # and other shapes retain their existing compilation schedule.
    if (tokens == 8192 and hidden == 7168 and threads == 512 and tile_h == 3584
            and tile_rows == 16 and input_prefetch == 7 and not input_tdm
            and unroll and swizzle_lds and raw_scale and data_cpol and scale_xor
            and dispatch_system_stores and dispatch_store_cpol == 24):
        run.compile_hints["llvm_options"] = {"amdgpu-sched-strategy": "max-ilp"}
    return run


@flyc.jit
def _quant_input_fragment(x: fx.Pointer, staging: fx.Pointer, row: fx.Int32,
                          h_tile: fx.Int32, within_row: fx.Int32, slot: fx.Int32,
                          tokens: fx.Constexpr[int], hidden: fx.Constexpr[int],
                          fragment_h: fx.Constexpr[int], buffers: fx.Constexpr[int]):
    ptype = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Global, 16)
    source = fx.make_view(fx.inttoptr(ptype, buf_base_i64(x)),
                          fx.make_layout((tokens, hidden), (hidden, 1)))
    tile = (1, fragment_h)
    atom, coordinates = fx.rocdl.cdna5.make_tiled_tdm_atom(
        fx.rocdl.TensorLoad(cache_modifier=22), source,
        fx.make_layout(tile, (fragment_h, 1)), tile, num_warps=1)
    box = fx.make_view(staging + (within_row * buffers + slot) * fragment_h,
        fx.make_layout((tile, 1), ((fragment_h, 1), fragment_h)))
    tensor_s, tensor_g = fx.rocdl.cdna5.tdm_partition(
        atom, 0, fx.make_layout(1, 1), box,
        fx.zipped_divide(coordinates, tile)[None, (row, None)])
    fx.copy(atom, tensor_g[None, h_tile], tensor_s[None, 0])
