# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""One local MXFP8 shared FFN, optionally beside unique-comm SDMA dispatch.

Each shared WG owns complete M16 tiles, including all GEMM1 N panels, the
SiLU/up and MXFP8 handoff, and all GEMM2 N panels. No inter-WG handoff is
needed. Routed experts and the dispatch payload retain their MXFP4 format.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels import communication_ops_utils as comm
from aiter.ops.flydsl.kernels.gemm_common_gfx1250 import fused_silu_swiglu_elem
from aiter.ops.flydsl.kernels.quant_utils import (
    emit_cvt_scalef32_pk8_fp8_f32,
    emit_mx_e8m0_scale,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_load as load,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    ptr_buf_tensor as view,
)
from aiter.utility.mx_types import MxDtypeInt, MxScaleRoundModeInt

from .shared_dispatch_communication import build_communication


def _quantize_group(values, output, scales, offset, scale_offset):
    """Write one row-major MXFP8 group with a RoundUp E8M0 scale."""
    amax = abs(values[0])
    for index in range_constexpr(1, 32):
        amax = fx.maxnumf(amax, abs(values[index]))
    amax = fx.maxnumf(amax, fx.Float32(1e-10))
    exponent = emit_mx_e8m0_scale(
        amax, mode=MxScaleRoundModeInt.RoundUp, dtype=MxDtypeInt.FP8_E4M3
    )
    scale = (fx.Int32(exponent) << 23).bitcast(fx.Float32)
    for pack in range_constexpr(4):
        values8 = fx.Vector.from_elements(values[pack * 8 : pack * 8 + 8], fx.Float32)
        packed = emit_cvt_scalef32_pk8_fp8_f32(
            values8.ir_value(),
            scale,
            v2i32_ty=T.vec(2, T.i32),
            rocdl=fx.rocdl,
        )
        fx.ptr_store(
            fx.Vector(packed).bitcast(fx.Int8),
            fx.recast_iter(fx.Int8, output) + offset + pack * 8,
        )
    fx.ptr_store(
        fx.Vector.from_elements([fx.Uint8(exponent)], fx.Uint8),
        fx.recast_iter(fx.Uint8, scales) + scale_offset,
    )


def build_shared_fp8_quant(*, tokens, hidden):
    padded = max(256, (tokens + 255) // 256 * 256)
    groups = hidden // 32
    threads = 128

    @flyc.kernel(
        name=f"uniq_shared_fp8_quant_t{tokens}_h{hidden}",
        known_block_size=(threads, 1, 1),
    )
    def kernel(x: fx.Pointer, output: fx.Pointer, scales: fx.Pointer):
        group = fx.block_idx.x * threads + fx.thread_idx.x
        if group < padded * groups:
            row, col = group // groups, group % groups * 32
            values = []
            for j in range_constexpr(32):
                value = fx.Float32(0)
                if row < tokens:
                    value = fx.Float32(
                        fx.ptr_load(
                            fx.recast_iter(fx.BFloat16, x) + row * hidden + col + j
                        )
                    )
                values.append(value)
            _quantize_group(values, output, scales, row * hidden + col, group)

    @flyc.jit
    def run(x: fx.Pointer, output: fx.Pointer, scales: fx.Pointer, stream: fx.Stream):
        kernel(x, output, scales).launch(
            grid=((padded * groups + threads - 1) // threads,),
            block=(threads,),
            stream=stream,
        )

    return run


def _fp8_operand(data, scales, row, kt, width):
    """Match the gfx1250 16x16x128 FP8 WMMA register mapping.

    ISA 7.12 / the existing gemm_a8w8_gfx1250 loader map lane%16 to a
    matrix row; the two lane halves own alternating 16-byte K segments.
    Row-major VMEM reads produce the same fragment as its preshuffled LDS B.
    """
    k_half = fx.thread_idx.x % 32 // 16
    # The buffer view indexes 16-byte units, not individual dwords.
    offset = row * (width // 16) + kt * 8 + k_half
    fragments = [
        load(
            view(data, fx.Int32, unit_elems=4),
            offset + j * 2,
            fx.Int32,
            4,
            cache_modifier=17,
        )
        for j in range_constexpr(4)
    ]
    value = (
        fragments[0]
        .shuffle(fragments[1], list(range(8)))
        .shuffle(fragments[2].shuffle(fragments[3], list(range(8))), list(range(16)))
    )
    operand = fx.make_rmem_tensor(16, fx.Int32)
    operand.store(value)
    scale = load(view(scales, fx.Int32), row * (width // 128) + kt, cache_modifier=17)
    return operand, scale


def build_shared8_fused(
    *, rank, world, tokens, hidden, inter, experts, route_k, offsets, role_mask=3,
    token_capacity=None, local_tokens=None
):
    dispatch_tokens = tokens
    tokens = tokens if local_tokens is None else local_tokens
    if (
        (world, hidden, inter, experts, route_k)
        not in ((4, 7168, 2048, 64, 8), (4, 5120, 2304, 96, 6))
        or dispatch_tokens < 4096 or not 0 <= tokens <= dispatch_tokens
        or not 0 <= rank < world
        or role_mask not in (1, 3)
    ):
        raise ValueError(
            "Unsupported EP4 MXFP8 shared/dispatch profile"
        )
    padded = max(256, (tokens + 255) // 256 * 256)
    threads, waves, tile_m = 128, 4, 16
    shared_workers = min(128, padded // tile_m)
    cn = 8 if tokens in (4096, 6144) else 4
    dispatch_workers = (
        ((tokens + 63) // 64 + world - 1 + cn - 1) // cn * cn
        if tokens in (4096, 6144)
        else 128
    )
    sdma, chunks = build_communication(
        rank=rank,
        world=world,
        tokens=dispatch_tokens,
        hidden=hidden,
        experts=experts,
        route_k=route_k,
        offsets=offsets,
        dispatch_workers=dispatch_workers,
        token_capacity=token_capacity, local_tokens=tokens,
    )
    grid_workers = shared_workers + (dispatch_workers if role_mask & 2 else 0)
    lds_bytes = tile_m * inter * 2
    name = f"uniq_shared8_dispatch_t{tokens}_h{hidden}_i{inter}_m16_s{shared_workers}_d{dispatch_workers}_roles{role_mask}"

    @flyc.jit
    def shared(
        a1: fx.Pointer,
        s1: fx.Pointer,
        w1: fx.Pointer,
        ws1: fx.Pointer,
        a2: fx.Pointer,
        s2: fx.Pointer,
        w2: fx.Pointer,
        ws2: fx.Pointer,
        output: fx.Pointer,
        staging: fx.Pointer,
        worker: fx.Int32,
    ):
        tid = fx.thread_idx.x
        wave, lane16, half = tid // 32, tid % 16, tid % 32 // 16
        atom = fx.make_mma_atom(
            fx.rocdl.WMMAScale(
                16, 16, 128, fx.Float8E4M3FN, fx.Float8E4M3FN, fx.Float32
            )
        )
        for tile in range(worker, padded // tile_m, shared_workers):
            row = tile * tile_m + lane16
            for panel in range(0, inter // 16, waves):
                col = (panel + wave) * 16
                gate = fx.make_rmem_tensor(8, fx.Float32)
                up = fx.make_rmem_tensor(8, fx.Float32)
                gate.store(fx.Vector.filled(8, 0, fx.Float32))
                up.store(fx.Vector.filled(8, 0, fx.Float32))
                for kt in range(hidden // 128):
                    act, sa = _fp8_operand(a1, s1, row, kt, hidden)
                    wg, sg = _fp8_operand(w1, ws1, col + lane16, kt, hidden)
                    wu, su = _fp8_operand(w1, ws1, inter + col + lane16, kt, hidden)
                    fx.gemm(atom, gate, wg, act, gate, scale_a=sg, scale_b=sa)
                    fx.gemm(atom, up, wu, act, up, scale_a=su, scale_b=sa)
                gv, uv = fx.Vector(gate.load()), fx.Vector(up.load())
                activated = fx.Vector.from_elements(
                    [
                        fused_silu_swiglu_elem(
                            gv[j],
                            uv[j],
                            swiglu=False,
                            limit_f32=fx.Float32(float("inf")),
                            neg_limit_f32=fx.Float32(float("-inf")),
                        )
                        for j in range_constexpr(8)
                    ],
                    fx.Float32,
                )
                fx.ptr_store(
                    activated.to(fx.BFloat16).bitcast(fx.Int8),
                    fx.recast_iter(fx.Int8, staging)
                    + (lane16 * inter + col + half * 8) * 2,
                )
            fx.rocdl.s_wait_dscnt(0)
            fx.gpu.barrier()
            for group in range_constexpr(tile_m * (inter // 32) // threads):
                index = group * threads + tid
                r, n = index // (inter // 32), index % (inter // 32) * 32
                values = [
                    fx.Float32(
                        fx.ptr_load(
                            fx.recast_iter(fx.BFloat16, staging) + r * inter + n + j
                        )
                    )
                    for j in range_constexpr(32)
                ]
                _quantize_group(
                    values,
                    a2,
                    s2,
                    (tile * tile_m + r) * inter + n,
                    (tile * tile_m + r) * (inter // 32) + n // 32,
                )
            # Each M16 tile is owned by this WG. Drain all global A2/scale stores
            # before any of its waves reads the GEMM2 input at DEV scope.
            comm.fence_agent_release()
            fx.rocdl.s_wait_storecnt(0)
            fx.gpu.barrier()
            comm.fence_agent_acquire()
            for panel in range(0, hidden // 16, waves):
                col = (panel + wave) * 16
                acc = fx.make_rmem_tensor(8, fx.Float32)
                acc.store(fx.Vector.filled(8, 0, fx.Float32))
                for kt in range(inter // 128):
                    act, sa = _fp8_operand(a2, s2, row, kt, inter)
                    weight, sb = _fp8_operand(w2, ws2, col + lane16, kt, inter)
                    fx.gemm(atom, acc, weight, act, acc, scale_a=sb, scale_b=sa)
                fx.ptr_store(
                    fx.Vector(acc.load()).to(fx.BFloat16).bitcast(fx.Int8),
                    fx.recast_iter(fx.Int8, output)
                    + (row * hidden + col + half * 8) * 2,
                )
            fx.gpu.barrier()

    @flyc.kernel(name=name, known_block_size=(threads, 1, 1))
    def kernel(
        a1: fx.Pointer,
        s1: fx.Pointer,
        w1: fx.Pointer,
        ws1: fx.Pointer,
        a2: fx.Pointer,
        s2: fx.Pointer,
        w2: fx.Pointer,
        ws2: fx.Pointer,
        output: fx.Pointer,
        ends: fx.Pointer,
        q: fx.Pointer,
        scales: fx.Pointer,
        ids: fx.Pointer,
        weights: fx.Pointer,
        arena: fx.Int64,
        counters: fx.Pointer,
        state: fx.Pointer,
        ready: fx.Pointer,
        dev_comm: fx.Int64,
        sdma_epoch: fx.Pointer,
    ):
        raw = fx.SharedAllocator(static=True).allocate(lds_bytes)._ptr
        worker = fx.block_idx.x
        if worker < shared_workers:
            shared(a1, s1, w1, ws1, a2, s2, w2, ws2, output, raw, worker)
        else:
            if const_expr(role_mask & 2):
                sdma(
                    ids,
                    weights,
                    arena,
                    counters,
                    ready,
                    dev_comm,
                    sdma_epoch,
                    state,
                    worker - shared_workers,
                    fx.recast_iter(fx.Int64, raw),
                )

    @flyc.jit
    def run(
        a1: fx.Pointer,
        s1: fx.Pointer,
        w1: fx.Pointer,
        ws1: fx.Pointer,
        a2: fx.Pointer,
        s2: fx.Pointer,
        w2: fx.Pointer,
        ws2: fx.Pointer,
        output: fx.Pointer,
        ends: fx.Pointer,
        q: fx.Pointer,
        scales: fx.Pointer,
        ids: fx.Pointer,
        weights: fx.Pointer,
        arena: fx.Int64,
        counters: fx.Pointer,
        state: fx.Pointer,
        ready: fx.Pointer,
        dev_comm: fx.Int64,
        sdma_epoch: fx.Pointer,
        stream: fx.Stream,
    ):
        kernel(
            a1,
            s1,
            w1,
            ws1,
            a2,
            s2,
            w2,
            ws2,
            output,
            ends,
            q,
            scales,
            ids,
            weights,
            arena,
            counters,
            state,
            ready,
            dev_comm,
            sdma_epoch,
        ).launch(grid=(grid_workers,), block=(threads,), stream=stream)

    run.compile_hints["llvm_options"] = {
        "amdgpu-expert-scheduling-mode": True,
        "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
        "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
    }
    run.fused_info = {
        "name": name,
        "shared_wg": shared_workers,
        "dispatch_wg": dispatch_workers if role_mask & 2 else 0,
        "grid_wg": grid_workers,
        "lds_bytes": lds_bytes,
        "role_mask": role_mask,
        "ready_reset_entries": chunks,
        "cluster": "1,1,1",
    }
    return run
