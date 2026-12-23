# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Exact M4 Combine with cached metadata and bounded load/decode groups."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr

from aiter.ops.flydsl.kernels import communication_ops_utils as comm
from aiter.ops.flydsl.kernels.tensor_shim import buf_base_i64
from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_load as load
from aiter.ops.flydsl.kernels.tensor_shim import ptr_buf_tensor as view
from aiter.ops.flydsl.kernels.uniq_comm.combine_routed import (
    _mix_add_bf16,
    _mix_first_bf16,
)


@flyc.jit
def load_words(
    pointer: fx.Pointer,
    code: fx.Int32,
    block: fx.Int32,
    lane: fx.Int32,
    hidden: fx.Constexpr[int],
    local_raw: fx.Constexpr[bool],
    nt: fx.Constexpr[bool],
):
    result = fx.Vector.filled(4, 0, fx.Int32)
    position = fx.Int32(0)
    if const_expr(local_raw):
        position = (lane < 24).select(
            block * 96 + lane * 4, hidden * 3 // 8 + block * 32 + (lane - 24) * 4
        )
        result = fx.generic_load(pointer + position, count=4, nontemporal=nt)
    else:
        if (code & 256) != 0:
            position = (lane < 24).select(
                block * 96 + lane * 4, hidden * 3 // 8 + block * 32 + (lane - 24) * 4
            )
            result = fx.generic_load(pointer + position, count=4, nontemporal=nt)
        else:
            words = [
                fx.generic_load(
                    pointer + block * 96 + plane * 32 + lane, nontemporal=nt
                )
                for plane in range_constexpr(3)
            ]
            result = fx.Vector.from_elements([*words, fx.Int32(0)], fx.Int32)
    return result


@flyc.jit
def decode_words(
    words: fx.Vector,
    code: fx.Int32,
    local_raw: fx.Constexpr[bool],
    scalar_lut: fx.Constexpr[bool],
):
    result = words
    maximum = code & 255
    if const_expr(not local_raw):  # noqa: SIM102
        if (code & 256) == 0:
            common = maximum * 16843009
            # Valid nonzero deltas cannot exceed maximum-1. Any borrow only
            # changes later, invalid table entries; delta15 always maps to zero.
            low = fx.Vector.from_elements(
                [common - 0x03020100, common - 0x07060504], fx.Int32
            )
            high = fx.Vector.from_elements(
                [common - 0x0B0A0908, (common - 0x0F0E0D0C) & 0x00FFFFFF], fx.Int32
            )
            indices = fx.Vector.from_elements([words[2], fx.Int32(0)], fx.Int32)
            constraint = "=v,v,s,v" if const_expr(scalar_lut) else "=v,v,v,v"
            # FlyDSL 0.5.0 has no typed 128-bit exponent-table atom. Retain
            # the CDNA5 lookup instruction from the bit-validated M4 decoder.
            exponents = fx.Vector(
                llvm.inline_asm(
                    words.ir_value().type,
                    [high.ir_value(), low.ir_value(), indices.ir_value()],
                    "v_perm_pk16_b8_u4 $0, $1, $2, $3",
                    constraint,
                    has_side_effects=False,
                )
            )
            decoded = [None for _ in range_constexpr(4)]
            for pair in range_constexpr(4):
                selector = 0x08010A00 if const_expr(pair % 2 == 0) else 0x09030B02
                mantissa = fx.Int32(
                    fx.rocdl.perm_b32(
                        words[pair // 2] << 8, words[pair // 2], fx.Int32(selector)
                    )
                )
                expand = 0x0C010C00 if const_expr(pair % 2 == 0) else 0x0C030C02
                exponent = (
                    fx.Int32(
                        fx.rocdl.perm_b32(
                            fx.Int32(0), exponents[pair // 2], fx.Int32(expand)
                        )
                    )
                    << 7
                )
                # The retained V_BFI_B32 merges the exact BF16 sign/mantissa
                # with the table exponent without any floating-point rounding.
                decoded[pair] = fx.Int32(
                    llvm.inline_asm(
                        fx.Int32.ir_type,
                        [
                            fx.Int32(-2139127681).ir_value(),
                            mantissa.ir_value(),
                            exponent.ir_value(),
                        ],
                        "v_bfi_b32 $0, $1, $2, $3",
                        "=v,s,v,v",
                        has_side_effects=False,
                    )
                )
            result = fx.Vector.from_elements(decoded, fx.Int32)
    return result


def build_routed_combine(*, world, tokens, hidden, experts, route_k, local_rank, token_capacity=None, runtime_extent=False):
    """Use the accepted M4 decoder directly, including partial final token tiles."""
    if (
        (world, hidden, experts, route_k)
        not in (
            (4, 7168, 64, 8),
            (4, 5120, 96, 6),
        )
        or tokens < 0
        or not 0 <= local_rank < world
    ):
        raise ValueError("Unsupported EP4 lossless-combine profile")
    physical_tokens = tokens if token_capacity is None else token_capacity
    if not 0 <= tokens <= physical_tokens:
        raise ValueError("Combine exceeds the fixed peer-plane capacity")
    rows, chunk_h, prefetch_group = 4, hidden // 2, 2
    metadata_cache, local_raw, nt, scalar_lut = True, True, True, True
    if 4096 <= tokens < 6144:
        rows, chunk_h = 8, hidden // 4
        nt = hidden != 5120
    fragments, h_chunks = chunk_h // 256, hidden // chunk_h
    threads = rows * 32
    wide_shared = tokens * hidden * 2 > 0xFFFFFFFF
    tag = f"m{rows}h{chunk_h}_mc1lr1r{local_rank}_pg2_to0nt{int(nt)}"

    @flyc.kernel(
        name="uniq_combine_lookup_fixed_" + tag + "_sl1",
        known_block_size=(threads, 1, 1),
    )
    def kernel(
        partials: fx.Pointer,
        metadata: fx.Pointer,
        shared: fx.Pointer,
        out: fx.Pointer,
        counters: fx.Pointer,
        ids: fx.Pointer,
        execution_tokens: fx.Int32,
    ):
        wave, lane = fx.thread_idx.x // 32, fx.thread_idx.x % 32
        token = fx.block_idx.x // h_chunks * rows + wave
        h = fx.block_idx.x % h_chunks * chunk_h
        gid = fx.Int32(-1)
        if lane < route_k:  # noqa: SIM102
            if const_expr(not runtime_extent and tokens % rows == 0) or token < (execution_tokens if const_expr(runtime_extent) else fx.Int32(tokens)):
                gid = fx.Int32(load(view(ids), token * (route_k + 1) + lane))
        presents = [
            fx.Int32(
                fx.rocdl.ballot(
                    fx.Int32.ir_type,
                    (gid >= peer * (experts + 1))
                    & (gid < peer * (experts + 1) + experts),
                )
            )
            for peer in range_constexpr(world)
        ]
        pointers, cached = [], []
        ptype = fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 4)
        for peer in range_constexpr(world):
            row = fx.Int32(peer * physical_tokens) + token
            pointers.append(
                fx.inttoptr(ptype, buf_base_i64(partials) + fx.Int64(row) * hidden * 2)
            )
            code = fx.Int32(0)
            if const_expr(  # noqa: SIM102
                metadata_cache and not (local_raw and peer == local_rank)
            ):
                if presents[peer] != 0:
                    code = fx.Int32(load(view(metadata), row * 32 + lane))
            cached.append(code)
        destination = fx.inttoptr(ptype, buf_base_i64(out))
        shared_source = view(shared, fx.Int32, unit_elems=4, unit_stride=1)
        if const_expr(wide_shared):
            token64 = fx.Int64(fx.rocdl.readfirstlane(fx.Int32.ir_type, token))
            shared_source = view(
                buf_base_i64(shared) + token64 * hidden * 2,
                fx.Int32,
                unit_elems=4,
                unit_stride=1,
            )
        for begin in range_constexpr(0, fragments, prefetch_group):
            count = min(prefetch_group, fragments - begin)
            words = [[None for _ in range(count)] for _ in range(world)]
            codes = [[None for _ in range(count)] for _ in range(world)]
            # Load all rank planes of this group before decoding its words.
            for peer in range_constexpr(world):
                for index in range_constexpr(count):
                    block = comm.wave_uniform_i32(fx.Int32((h // 256) + begin + index))
                    code = fx.Int32(0)
                    value = fx.Vector.filled(4, 0, fx.Int32)
                    if presents[peer] != 0:
                        if const_expr(local_raw and peer == local_rank):
                            code = fx.Int32(256)
                        elif const_expr(metadata_cache):
                            code = fx.Int32(
                                fx.rocdl.readlane(fx.Int32.ir_type, cached[peer], block)
                            )
                        else:
                            row = fx.Int32(peer * physical_tokens) + token
                            code = comm.wave_uniform_i32(
                                fx.Int32(load(view(metadata), row * 32 + block))
                            )
                        value = load_words(
                            pointers[peer],
                            code,
                            block,
                            lane,
                            hidden,
                            local_raw and peer == local_rank,
                            nt,
                        )
                    words[peer][index], codes[peer][index] = value, code
            shared_words = []
            for index in range_constexpr(count):
                value = fx.Vector.filled(4, 0, fx.Int32)
                if const_expr(not runtime_extent and tokens % rows == 0) or token < (execution_tokens if const_expr(runtime_extent) else fx.Int32(tokens)):
                    shared_col = h + (begin + index) * 256 + lane * 8
                    if const_expr(not wide_shared):
                        shared_col = token * hidden + shared_col
                    value = load(
                        shared_source, shared_col // 2, fx.Int32, 4, cache_modifier=18
                    )
                shared_words.append(value)
            fx.rocdl.sched_barrier(0)
            for index in range_constexpr(count):
                first = decode_words(
                    words[0][index],
                    codes[0][index],
                    local_raw and local_rank == 0,
                    scalar_lut,
                )
                second = decode_words(
                    words[1][index],
                    codes[1][index],
                    local_raw and local_rank == 1,
                    scalar_lut,
                )
                total = _mix_first_bf16(first, second)
                for peer in range_constexpr(2, world):
                    value = decode_words(
                        words[peer][index],
                        codes[peer][index],
                        local_raw and peer == local_rank,
                        scalar_lut,
                    )
                    total = _mix_add_bf16(total, value)
                total = _mix_add_bf16(total, shared_words[index])
                if const_expr(not runtime_extent and tokens % rows == 0) or token < (execution_tokens if const_expr(runtime_extent) else fx.Int32(tokens)):
                    col = (
                        fx.Int64(token) * hidden + h + (begin + index) * 256 + lane * 8
                    )
                    fx.generic_store(
                        destination + col // 2, total.to(fx.BFloat16).bitcast(fx.Int32)
                    )
        fx.rocdl.s_wait_storecnt(0)

    @flyc.jit
    def run(
        partials: fx.Pointer,
        metadata: fx.Pointer,
        shared: fx.Pointer,
        out: fx.Pointer,
        counters: fx.Pointer,
        ids: fx.Pointer,
        stream: fx.Stream,
    ):
        if const_expr(tokens > 0):
            kernel(partials, metadata, shared, out, counters, ids, fx.Int32(tokens)).launch(
                grid=((tokens + rows - 1) // rows * h_chunks,),
                block=(threads,),
                stream=stream,
            )


    @flyc.jit
    def run_runtime(
        partials: fx.Pointer,
        metadata: fx.Pointer,
        shared: fx.Pointer,
        out: fx.Pointer,
        counters: fx.Pointer,
        ids: fx.Pointer,
        execution_tokens: fx.Int32, stream: fx.Stream,
    ):
        if execution_tokens > 0:
            kernel(partials, metadata, shared, out, counters, ids, execution_tokens).launch(
                grid=((execution_tokens + rows - 1) // rows * h_chunks,),
                block=(threads,),
                stream=stream,
            )

    run = run_runtime if runtime_extent else run


    return run
