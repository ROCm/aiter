# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Quantize once into both the dispatch and shared-expert FP4 layouts."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr

from aiter.ops.flydsl.kernels import communication_ops_utils as comm
from aiter.ops.flydsl.kernels.quant_utils import (
    emit_cvt_scalef32_pk8_fp4_bf16,
    emit_mx_e8m0_scale,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_base_i64,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_store as store,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    ptr_buf_tensor as view,
)
from aiter.utility.mx_types import MxDtypeInt


def _pk_max_raw(left, right, cross_halves=False):
    # FlyDSL 0.5 has no typed BF16 maximumNumber atom. CDNA5 ISA
    # section 15.10 p.438 defines numeric-over-NaN packed maximum;
    # VOP3P op_sel fields select both halves into the same maximum.
    opcode = "v_pk_max_num_bf16 $0, $1, $2"
    if cross_halves:
        opcode += " op_sel:[0,1] op_sel_hi:[0,1]"
    return fx.Int32(
        llvm.inline_asm(
            fx.Int32.ir_type,
            [left.ir_value(), right.ir_value()],
            opcode,
            "=v,v,v",
            has_side_effects=False,
        )
    )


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
            exponent = fx.Int32(
                emit_mx_e8m0_scale(exact_f32, dtype=MxDtypeInt.FP4_E2M1)
            )
        if biased == fx.Int32(255):
            exponent = fx.Int32(255)
    return exponent


def _pk_uint_max(left, right, cross=False):
    # FlyDSL 0.5 has no packed U16 maximum atom. CDNA5 ISA 7.7 defines
    # V_PK_MAX_U16 and OPSEL. Positive finite BF16 bits are monotonic U16.
    opcode = "v_pk_max_u16 $0, $1, $2"
    if cross:
        opcode += " op_sel:[0,1] op_sel_hi:[0,1]"
    return fx.Int32(
        llvm.inline_asm(
            fx.Int32.ir_type,
            [left.ir_value(), right.ir_value()],
            opcode,
            "=v,v,v",
            has_side_effects=False,
        )
    )


def _pk_uint_max3(a, b, c):
    # CDNA5 ISA 7.7 has packed ternary U16 maximum; the typed DSL has no atom.
    return fx.Int32(
        llvm.inline_asm(
            fx.Int32.ir_type,
            [a.ir_value(), b.ir_value(), c.ir_value()],
            "v_pk_max3_u16 $0, $1, $2, $3",
            "=v,v,v,v",
            has_side_effects=False,
        )
    )


def _uint_dpp1(value):
    # The stable shuffle lowers separately. ISA 7.9 permits the VOP2 U32
    # maximum to consume DPP quad operands in the same instruction.
    return fx.Int32(
        llvm.inline_asm(
            fx.Int32.ir_type,
            [value.ir_value()],
            "v_max_u32 $0, $1, $1 quad_perm:[1,0,3,2]",
            "=v,v",
            has_side_effects=False,
        )
    )


def _uint_dpp2(value):
    return fx.Int32(
        llvm.inline_asm(
            fx.Int32.ir_type,
            [value.ir_value()],
            "v_max_u32 $0, $1, $1 quad_perm:[2,3,0,1]",
            "=v,v",
            has_side_effects=False,
        )
    )


# uc225: accepted only for the existing defer_scale_output profile.
@flyc.jit
def _raw_roundup_scale_accepted(values, branchless: fx.Constexpr[bool] = False):
    words = values.bitcast(fx.Int32)
    absolute = [words[i] & fx.Int32(0x7FFF7FFF) for i in range(4)]
    maximum = _pk_uint_max(
        _pk_uint_max3(absolute[0], absolute[1], absolute[2]), absolute[3]
    )
    maximum = _pk_uint_max(maximum, maximum, True)
    maximum = _uint_dpp2(_uint_dpp1(maximum))
    # The maximum is duplicated into both BF16 halves. For finite
    # normal B, floor((B-193)/128) equals exponent-2+(fraction>64).
    # Subtracting only the high-half bias cannot borrow from the low half.
    exponent = (maximum - fx.Int32(0x00C10000)) >> 23
    exact_f32 = (maximum & fx.Int32(0xFFFF0000)).bitcast(fx.Float32)
    # Normal finite MX32 groups avoid both exceptional subpaths.
    if (maximum < fx.Int32(0x02000000)) | (maximum >= fx.Int32(0x7F800000)):
        if maximum < fx.Int32(0x02000000):
            exponent = fx.Int32(
                emit_mx_e8m0_scale(exact_f32, dtype=MxDtypeInt.FP4_E2M1)
            )
        if maximum >= fx.Int32(0x7F800000):
            fraction = maximum & fx.Int32(127)
            exponent = fx.Int32(255)
            if fraction != fx.Int32(0):
                # Unsigned max makes any NaN visible. All four lanes in this
                # original MX32 quad take the fallback, preserving numeric-over-
                # NaN and all-NaN semantics of the frozen independent oracle.
                exponent = _raw_roundup_scale_reference(values, branchless)
    return exponent


def _pack_scale_quad(value):
    # The stable XOR shuffle followed by OR uses separate instructions.
    # CDNA5 Shader Guide 4.6.9 DPP_ROW_XMASK maps each 16-lane row by XOR.
    # All source lanes participate before the batched scale-store predicate.
    value = fx.Int32(
        llvm.inline_asm(
            fx.Int32.ir_type,
            [value.ir_value()],
            "v_or_b32 $0, $1, $1 row_xmask:4",
            "=v,v",
            has_side_effects=False,
        )
    )
    return fx.Int32(
        llvm.inline_asm(
            fx.Int32.ir_type,
            [value.ir_value()],
            "v_or_b32 $0, $1, $1 row_xmask:8",
            "=v,v",
            has_side_effects=False,
        )
    )


@flyc.jit
def _store_quant_apre_async(
    staging: fx.Pointer,
    output: fx.Pointer,
    base_offset: fx.Int32,
    units: fx.Constexpr[int],
    threads: fx.Constexpr[int],
    group: fx.Constexpr[int],
):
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
    instructions = [
        "global_store_async_from_lds_b128 $0, $1, $2 "
        + f"offset:{part * threads * 16} th:TH_STORE_NT_WB scope:SCOPE_DEV"
        for part in range_constexpr(units // threads)
    ]
    instructions.append("s_wait_xcnt 0")
    llvm.InlineAsmOp(
        res=None,
        operands_=[offset.ir_value(), local.ir_value(), base.ir_value()],
        asm_string="\n".join(instructions),
        constraints="v,v,s,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
    )
    # Keep the constexpr guard separate from the runtime predicate for tracing.
    if const_expr(units % threads != 0):  # noqa: SIM102
        if tid < units % threads:
            llvm.InlineAsmOp(
                res=None,
                operands_=[offset.ir_value(), local.ir_value(), base.ir_value()],
                asm_string=f"global_store_async_from_lds_b128 $0, $1, $2 offset:{units // threads * threads * 16} "
                + "th:TH_STORE_NT_WB scope:SCOPE_DEV\ns_wait_xcnt 0",
                constraints="v,v,s,~{memory}",
                has_side_effects=True,
                is_align_stack=False,
            )


@flyc.jit
def _typed_quant_input(
    x: fx.Pointer,
    row: fx.Int32,
    column: fx.Int32,
    hidden: fx.Constexpr[int],
    tokens: fx.Constexpr[int],
    valid_tokens: fx.Int32 = 0,
    runtime_extent: fx.Constexpr[bool] = False,
):
    # Preserve the accepted small-offset path and widen before multiplication
    # when the input crosses 4 GiB. Only the within-row column enters VADDR.
    if const_expr(tokens * hidden * 2 <= 0xFFFFFFFF):
        row_bytes = fx.Int64(fx.Uint32(comm.wave_uniform_i32(row)) * (hidden * 2))
    else:
        row_bytes = fx.Int64(comm.wave_uniform_i32(row)) * (hidden * 2)
    base = fx.Int64(buf_base_i64(x)) + row_bytes
    ptype = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Global, 16)
    pointer = fx.inttoptr(ptype, base) + column
    if const_expr(not runtime_extent and tokens > 0 and tokens % 256 == 0):
        return fx.generic_load(pointer, count=8, nontemporal=True)
    values = fx.Vector.filled(8, 0.0, fx.BFloat16)
    if row < (valid_tokens if const_expr(runtime_extent) else fx.Int32(tokens)):
        values = fx.generic_load(pointer, count=8, nontemporal=True)
    return values


def build_quant_preshuffle(*, tokens, hidden, token_capacity=None, runtime_extent=False):
    """Use a small LDS transpose to coalesce the additional shared-APRE stores."""
    from .ep4_quant_route_config import quant_profile
    profile = quant_profile(tokens, hidden)
    if profile is not None and profile[0] == "apre_wide":
        from .quant_ep4_tuned import build_quant_fp4_apre_wide
        return build_quant_fp4_apre_wide(tokens=tokens, hidden=hidden,
                                       threads=profile[1], tile_h=profile[2], prefetch=profile[3],
                                       token_capacity=token_capacity, runtime_extent=runtime_extent)
    if tokens < 0 or hidden not in (5120, 7168):
        raise ValueError("Unique quant requires nonnegative local width and H5120 or H7168")
    physical_tokens = tokens if token_capacity is None else token_capacity
    shared_tokens = max(256, (tokens + 255) // 256 * 256)
    threads = profile[1] if profile is not None and profile[0] == "apre" else 512
    small_tokens = hidden == 7168 and tokens in (4096, 6144)
    tile_h = (profile[2] if profile is not None and profile[0] == "apre"
              else 2560 if hidden == 5120 else 1792 if small_tokens else 3584)
    unroll = True
    swizzle_lds = True
    input_prefetch = 5 if hidden == 5120 else 7
    tile_rows = 16
    raw_scale = True
    data_cpol = True
    input_tdm = False
    scale_xor = True
    q_vector = False
    output_tdm = False
    input_reuse_wave_rows = False
    branchless_scale = False
    dispatch_system_stores = True
    apre_scale_cpol = 0
    dispatch_store_cpol = 24
    reset_ready_chunks = max(16, (tokens + 511) // 512)
    dispatch_cpol = dispatch_store_cpol or (
        25 if dispatch_system_stores else 23 if data_cpol else 0
    )
    waves, h_tiles = threads // 32, hidden // tile_h
    payload_words, scale_words = tile_rows * tile_h // 8, tile_rows * tile_h // 128

    # uc222: three paired isolated rounds accepted batched scale stores.
    # Keep all shuffles at full EXEC; only publication shares one predicate.
    defer_scale_output = (
        hidden == 7168
        and threads == 512
        and tile_h == (1792 if small_tokens else 3584)
        and tile_rows == 16
        and input_prefetch == 7
        and unroll
        and swizzle_lds
        and raw_scale
        and data_cpol
        and scale_xor
        and not input_tdm
        and not q_vector
        and not output_tdm
        and not branchless_scale
        and dispatch_system_stores
        and dispatch_store_cpol == 24
        and apre_scale_cpol == 0
    )

    ready_tag = f"_resetready{reset_ready_chunks}" if reset_ready_chunks else ""
    quant_profile = (
        "small_q512_h1792_typed_gvs_nt"
        if small_tokens
        else "uc374_typed_gvs_nt" if defer_scale_output
        else "uc368_constoffset_scalefirst"
    )

    @flyc.kernel(
        name=f"uniq_quant_{quant_profile}_h{tile_h}_m{tile_rows}p{input_prefetch}_tdmin{int(input_tdm)}"
        + ready_tag,
        known_block_size=(threads, 1, 1),
    )
    def kernel(
        x: fx.Pointer,
        q: fx.Pointer,
        scales: fx.Pointer,
        shared_q: fx.Pointer,
        shared_scales: fx.Pointer,
        dispatch_ready: fx.Pointer,
        execution_tokens: fx.Int32,
    ):
        tid = fx.thread_idx.x
        reset = fx.max(fx.Int32(16), (execution_tokens + 511) // 512) if const_expr(runtime_extent) else fx.Int32(reset_ready_chunks)
        if const_expr(reset_ready_chunks <= threads):
            if (fx.block_idx.x == 0) & (tid < reset):
                store(view(dispatch_ready, fx.Int64), tid, fx.Int64(0), fx.Int64)
        else:
            if fx.block_idx.x == 0:
                for part in range_constexpr(
                    (reset_ready_chunks + threads - 1) // threads
                ):
                    index = part * threads + tid
                    if index < reset_ready_chunks:
                        store(
                            view(dispatch_ready, fx.Int64), index, fx.Int64(0), fx.Int64
                        )
        wave, lane = tid // 32, tid % 32
        m_group, h_tile = fx.block_idx.x // h_tiles, fx.block_idx.x % h_tiles
        _xb = view(x, fx.BFloat16, unit_elems=8, unit_stride=1)
        qb, sb = view(q), view(scales)
        _aq = view(shared_q, fx.Int32, unit_elems=4, unit_stride=1)
        asc = view(shared_scales)
        allocator = fx.SharedAllocator()
        qp = allocator.allocate(fx.Array[fx.Int32, payload_words]).peek()
        sp = allocator.allocate(fx.Array[fx.Int32, scale_words]).peek()
        for row_part in range_constexpr(tile_rows // waves):
            within_row = row_part * waves + wave
            row = m_group * tile_rows + within_row
            _input_row = wave if const_expr(input_reuse_wave_rows) else within_row
            # Independent BF16 loads precede conversion, amax and stores.
            # Each fragment remains exact and owns its original 32-value MX block.
            for group in (
                range_constexpr(tile_h // (256 * max(input_prefetch, 1)))
                if const_expr(unroll)
                else range(tile_h // (256 * max(input_prefetch, 1)))
            ):
                fragments = []
                for part in range_constexpr(max(input_prefetch, 1)):
                    within = (group * max(input_prefetch, 1) + part) * 256 + lane * 8
                    fragments.append(
                        _typed_quant_input(
                            x, row, h_tile * tile_h + within, hidden, physical_tokens, execution_tokens, runtime_extent
                        )
                    )
                output_exponents = []
                for part in range_constexpr(max(input_prefetch, 1)):
                    within_col = (
                        group * max(input_prefetch, 1) + part
                    ) * 256 + lane * 8
                    col = h_tile * tile_h + within_col
                    values = fragments[part]
                    exponent = _raw_roundup_scale_accepted(values, branchless_scale)
                    forward = (exponent << 23).bitcast(fx.Float32)
                    word = fx.Int32(
                        emit_cvt_scalef32_pk8_fp4_bf16(
                            values, forward, i32_ty=fx.Int32.ir_type
                        )
                    )
                    output_exponents.append(exponent)
                    if const_expr(not runtime_extent and shared_tokens == tokens) or row < (execution_tokens if const_expr(runtime_extent) else fx.Int32(tokens)):
                        store(
                            qb,
                            row * (hidden // 8) + col // 8,
                            word,
                            cache_modifier=dispatch_cpol,
                        )
                    lds_word = (
                        (within_row // 16 * (tile_h // 32) + within_col // 32) * 16
                        + within_row % 16
                    ) * 4 + lane % 4
                    lds_word = lds_word ^ (((lds_word >> 6) & 7) << 2)
                    fx.ptr_store(word, qp.ptr + lds_word)
                output_scales = []
                for part in range_constexpr(max(input_prefetch, 1)):
                    within_col = (
                        group * max(input_prefetch, 1) + part
                    ) * 256 + lane * 8
                    col = h_tile * tile_h + within_col
                    exponent = output_exponents[part]
                    packed_exponents = exponent << ((lane % 16 // 4) * 8)
                    packed_exponents = _pack_scale_quad(packed_exponents)
                    output_scales.append(packed_exponents)
                if lane % 16 == 0:
                    for part in range_constexpr(max(input_prefetch, 1)):
                        within_col = (
                            group * max(input_prefetch, 1) + part
                        ) * 256 + lane * 8
                        col = h_tile * tile_h + within_col
                        packed_exponents = output_scales[part]
                        fx.ptr_store(
                            packed_exponents,
                            sp.ptr + within_col // 128 * tile_rows + within_row,
                        )
        fx.rocdl.s_wait_dscnt(0)
        fx.rocdl.s_barrier_signal(-1)
        _lds_units = fx.make_view(qp.ptr, fx.make_layout((payload_words, 4), (1, 1)))
        _shared_copy = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
        apre_base = (
            (m_group * (tile_rows // 16) * (hidden // 32) + h_tile * (tile_h // 32))
            * 16
            * 4
        )
        fx.rocdl.s_barrier_wait(0xFFFF)
        for scale_part in range_constexpr((scale_words + threads - 1) // threads):
            scale_unit = scale_part * threads + tid
            if scale_unit < scale_words:
                scale_row = scale_unit // (tile_h // 128)
                scale_column = scale_unit % (tile_h // 128)
                scale_value = fx.Int32(sp.ptr[scale_column * tile_rows + scale_row])
                scale_offset = (
                    (m_group * tile_rows + scale_row) * (hidden // 128)
                    + h_tile * (tile_h // 128)
                    + scale_column
                )
                if (
                    const_expr(not runtime_extent and shared_tokens == tokens)
                    or m_group * tile_rows + scale_row < (execution_tokens if const_expr(runtime_extent) else fx.Int32(tokens))
                ):
                    store(sb, scale_offset, scale_value, cache_modifier=dispatch_cpol)
        for part in range_constexpr((scale_words + threads - 1) // threads):
            word_index = part * threads + tid
            if word_index < scale_words:
                k128, within_row = word_index // tile_rows, word_index % tile_rows
                row = m_group * tile_rows + within_row
                offset = (
                    row // 128 * (hidden // 128) + h_tile * (tile_h // 128) + k128
                ) * 128 + row % 128
                store(
                    asc,
                    offset,
                    fx.Int32(sp.ptr[word_index]),
                    cache_modifier=apre_scale_cpol,
                )
        _store_quant_apre_async(
            qp.ptr, shared_q, apre_base, payload_words // 4, threads, 1
        )
        fx.rocdl.s_wait_asynccnt(0)

    @flyc.jit
    def run(
        x: fx.Pointer,
        q: fx.Pointer,
        scales: fx.Pointer,
        shared_q: fx.Pointer,
        shared_scales: fx.Pointer,
        dispatch_ready: fx.Pointer,
        stream: fx.Stream,
    ):
        kernel(x, q, scales, shared_q, shared_scales, dispatch_ready, fx.Int32(tokens)).launch(
            grid=(shared_tokens // tile_rows * h_tiles,),
            block=(threads,),
            stream=stream,
        )


    @flyc.jit
    def run_runtime(
        x: fx.Pointer,
        q: fx.Pointer,
        scales: fx.Pointer,
        shared_q: fx.Pointer,
        shared_scales: fx.Pointer,
        dispatch_ready: fx.Pointer,
        execution_tokens: fx.Int32, stream: fx.Stream,
    ):
        kernel(x, q, scales, shared_q, shared_scales, dispatch_ready, execution_tokens).launch(
            grid=(fx.max(fx.Int32(256), (execution_tokens + 255) // 256 * 256) // tile_rows * h_tiles,),
            block=(threads,),
            stream=stream,
        )

    run = run_runtime if runtime_extent else run

    # Keep the accepted algorithm's compiler strategy for the geometry sweep.
    # Each new workgroup geometry still requires independent measured acceptance.
    run.compile_hints["llvm_options"] = {"amdgpu-sched-strategy": "max-ilp"}
    return run
