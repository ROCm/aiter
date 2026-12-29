# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2025-2026 FlyDSL Project Contributors


import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels.mxfp4_gemm_common import (
    global_typed_ptr,
    lds_typed_ptr,
)

from .utils import (
    _e8m0_byte_to_f32,
    _fp8_kperm_dwords,
    _global_i32_at,
    _mma_fp8,
    _raw,
    make_b_loader,
)


def compile_single_sum(ne, subnormals):
    """Fuse Q2, W2 and the ordered sum for one token with six distinct routes.

    Each live wave owns one local route and two N16 tiles. With only one
    token, the sorted block number is also the compact intermediate row.
    Round each weighted term to BF16 before the FP32 sum, as in the
    separate reduction. The slot index recovers the original top-k order.
    """
    from ..moe_mxfp4_qrow import _quant_row

    @fx.struct
    class Tile:
        raw: fx.Array[fx.Uint8, 6 * 2304 + 6 * 128, 16]

    @flyc.kernel(
        name=f"mxfp4_w2_sum_e{ne}_sub{int(subnormals)}", known_block_size=[384, 1, 1]
    )
    def w2_sum(
        a: fx.Int64,
        b: fx.Int64,
        base: fx.Int64,
        ref: fx.Int64,
        se: fx.Int64,
        nd: fx.Int64,
        ids: fx.Int64,
        weights: fx.Int64,
        y: fx.Int64,
    ):
        start = fx.Int32(
            fx.ptrtoint(fx.SharedAllocator().allocate(Tile).peek().raw.ptr)
        )
        tmp = lds_typed_ptr(start + fx.Int32(6 * 2304), T.f32)
        t = fx.Int32(gpu.thread_id("x"))
        by_n = fx.Int32(gpu.block_id("x")) * 32
        lane = t % 64
        # Scalarize the wave ID and its expert for the buffer descriptors.
        wave = rocdl.readfirstlane(T.i32, t // 64)
        div = lane // 16
        rem = lane % 16
        live = fx.Int32(_global_i32_at(nd, fx.Int32(0))) // 16
        if t < 192:
            tmp[t] = fx.Float32(0.0)
        gpu.barrier()
        if wave < live:
            # Match the scalar SGPR base used by the regular W2 path.
            code = fx.Int32(rocdl.readfirstlane(T.i32, _raw(_global_i32_at(se, wave))))
            w = make_b_loader(
                b,
                base,
                K=2304,
                NE=ne,
                N_OUT=5120,
                e=code & fx.Int32(1023),
                lane_div_16=div,
                lane_mod_16=rem,
                TILE_K=256,
                w_dtype="fp4",
                b_cache_mod=2,
                rocm_arch="gfx942",
                a_dtype="fp8",
                arg_sref=ref,
                fp8_subnormals=subnormals,
            )
            cols = [w.col(by_n, fx.Int32(j * 16)) for j in range_constexpr(2)]
            slot = fx.Int32(_global_i32_at(ids, wave * 16)) // fx.Int32(1 << 24)
            factor = fx.Float32(global_typed_ptr(weights, T.f32)[wave * 16])
            sr = [_e8m0_byte_to_f32(c.sref, fx.Int32(0)) for c in cols]
            acc = [
                fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32)
                for j in range_constexpr(2)
            ]
            for j in range_constexpr(2):
                acc[j].store(fx.full(4, 0.0, fx.Float32))
            mma = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, fx.Float8E4M3FNUZ))

            def prefetch(kt):
                k = fx.Int32(kt * 256)
                return (
                    k,
                    [w.load_raw(k, c) for c in cols],
                    [w.load_scale_raw(k, c) for c in cols],
                )

            pending = {}
            for kt in range_constexpr(3):
                pending[kt] = prefetch(kt)
            shared = start + wave * 2304
            words = lds_typed_ptr(shared, T.i32)
            # Each wave reads only its own row until the final reduction.
            sa = _quant_row(a, shared, wave, lane, 2304, True)
            for kt in range_constexpr(9):
                if const_expr(kt + 3 < 9):
                    pending[kt + 3] = prefetch(kt + 3)
                k, raw, sc = pending.pop(kt)
                tab = [w.convert_scale(k, c, v) for c, v in zip(cols, sc)]
                for ku in range_constexpr(8):
                    idx = div * fx.Int32(8) + fx.Int32(
                        kt * 64 + (ku // 4) * 32 + (ku % 4) * 2
                    )
                    u, v = _fp8_kperm_dwords(words[idx], words[idx + 1])
                    av = fx.Vector.from_elements([_raw(u), _raw(v)], fx.Int32).bitcast(
                        fx.Float8E4M3FNUZ
                    )
                    for j in range_constexpr(2):
                        bv = w.upconvert(raw[j], ku, tab[j][ku])
                        _mma_fp8(mma, acc[j], av, bv)
            if lane < 16:
                for j in range_constexpr(2):
                    result = Vec(fx.memref_load_vec(acc[j]))
                    value = fx.Float32(result[0]) * (sa * sr[j]) * factor
                    tmp[slot * 32 + lane + 16 * j] = value.to(fx.BFloat16).to(
                        fx.Float32
                    )
        gpu.barrier()
        if t < 32:
            out = fx.Float32(0.0)
            for k in range_constexpr(6):
                out = out + fx.Float32(tmp[t + k * 32])
            global_typed_ptr(y, T.bf16)[by_n + t] = out.to(fx.BFloat16)

    @flyc.jit
    def launch(
        a: fx.Int64,
        b: fx.Int64,
        base: fx.Int64,
        ref: fx.Int64,
        se: fx.Int64,
        nd: fx.Int64,
        ids: fx.Int64,
        weights: fx.Int64,
        y: fx.Int64,
        stream: fx.Stream,
    ):
        w2_sum(a, b, base, ref, se, nd, ids, weights, y).launch(
            grid=(160, 1, 1), block=(384, 1, 1), stream=stream
        )

    return launch
