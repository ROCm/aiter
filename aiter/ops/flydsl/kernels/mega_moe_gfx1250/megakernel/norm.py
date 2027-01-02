# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""slots' reduce with the next layer's residual add and RMSNorm behind it.

One CTA takes a whole token, a quarter of the row per wave, so the row's sum of
squares stays in its LDS. The bits are those of the reduce followed by
``rmsnorm2d_fwd_with_add`` (csrc/kernels/rmsnorm_quant_kernels.cu,
add_rmsnorm_quant_kernel): FP32 math on the unrounded sum with the residual, no
fused multiply-add, and that kernel's summation order. It spreads 6144 columns
over 256 threads, 24 each (three runs of 8, 256 columns apart), then sums the
threads as a balanced tree; a wave here holds two of its waves.

What runs after the last slot landed is the whole cost of a layer's tail, so the
rest is done by then: slots are summed in order as they come, and the residual
and weight are converted during the wait.
"""

from __future__ import annotations

import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as llvm_dialect
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.rocdl import ballot, readlane
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels import communication_ops_utils as comm_ops
from aiter.ops.flydsl.kernels.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
)
from aiter.ops.flydsl.kernels.dpp_utils import row16_sum_f32
from aiter.ops.flydsl.kernels.gemm_common_gfx1250 import (
    INST_PREFETCH,
    prefetch_code_ahead,
)

from ..config import _WAVE_SIZE as WAVE
from ..s1f_stage1 import SCOPE_DEV, SCOPE_SYS
from .protocol import FLAG_STRIDE, _load_i32_sys, _route_id, device_fn

#: The only row width served, and its 256-column runs per wave.
HIDDEN = 6144
RUNS = HIDDEN // 256 // 4
#: v_rcp_f32(6144.0), an ulp under the nearest FP32 to 1 / 6144: that kernel's
#: division by the row width.
RCP_HIDDEN = 0x392AAAAA
#: The CTA of token 0: the lower ones are the likelier to still hold a GEMM tile
#: when the last rows land.
FIRST_CTA = 192
#: The code from the wait to the kernel's end, past the 64 KB the cache holds.
TAIL_CHUNKS = 3
#: 1 / 448 (E4M3's largest magnitude), the FP32 above it.
RCP_448 = 0x3B124925


def _f32(raw):
    return fx.Vector(raw).bitcast(fx.BFloat16).to(fx.Float32)


def _pin(x):
    """Keep an FP32 vector's math here: LLVM sinks it to its use, past the wait.

    Emits no instruction.
    """
    v = fx.Vector(x).ir_value()
    return fx.Vector(
        llvm_dialect.InlineAsmOp(
            res=v.type,
            operands_=[v],
            asm_string="",
            constraints="=v,0",
            has_side_effects=True,
            is_align_stack=False,
        ).res
    )


def _wave_sum(x):
    """Sum over the wave as a balanced tree of its lanes."""
    bits = row16_sum_f32(x).bitcast(fx.Int32)
    lo, hi = (
        fx.Int32(readlane(T.i32, arith.unwrap(bits), arith.unwrap(fx.Int32(i))))
        for i in (0, 16)
    )
    return lo.bitcast(fx.Float32) + hi.bitcast(fx.Float32)


def _u16_max(a, b):
    """The larger of each pair of 16-bit magnitudes (sign bits clear)."""
    a, b = (fx.Vector.from_elements([v], fx.Int32).bitcast(fx.Int16) for v in (a, b))
    return fx.Int32(fx.Vector(fx.max(a, b)).bitcast(fx.Int32)[0])


def _store_mxfp8(ys, out, scales, t, lane, wave):
    """A wave's bf16 runs as E4M3, with a row-major E8M0 per 32 columns (four
    neighbouring lanes): the bits of quantizing the bf16 row."""
    width = fx.Int32(WAVE)
    tops = []
    for r in range_constexpr(0, RUNS, 2):
        # Two runs a dword: each one's largest magnitude in a half.
        two = []
        for y in ys[r : r + 2]:
            m = [fx.Int32(y[i]) & fx.Int32(0x7FFF7FFF) for i in range_constexpr(4)]
            two.append(_u16_max(_u16_max(m[0], m[1]), _u16_max(m[2], m[3])))
        lo, hi = fx.Int32(0xFFFF), fx.Int32(-65536)
        a = (two[0] & lo) | (two[1] << fx.Int32(16))
        b = ((two[0] >> fx.Int32(16)) & lo) | (two[1] & hi)
        m = _u16_max(a, b)
        for x in (1, 2):
            m = _u16_max(m, m.shuffle_xor(fx.Int32(x), width))
        tops += [m << fx.Int32(16), m & hi]
    picked = fx.Int32(0)
    for r in range_constexpr(RUNS):
        # The power of two from top / 448 up, in the exponent; the rest is noise
        # the convert does not read. maxnum: a NaN row's groups take the floor.
        top = fx.maxnumf(fx.Int32(tops[r]).bitcast(fx.Float32), fx.Float32(1e-10))
        code = (top * fx.Int32(RCP_448).bitcast(fx.Float32)).bitcast(fx.Int32)
        code = code + fx.Int32(0x7FFFFF)
        q = fx.rocdl.cvt_scalef32_pk8_fp8_bf16(
            T.vec(2, T.i32),
            arith.unwrap(fx.Vector(ys[r]).bitcast(fx.BFloat16)),
            arith.unwrap(code.bitcast(fx.Float32)),
        )
        buffer_store(
            fx.Vector(getattr(q, "result", q)),
            out,
            t * fx.Int32(HIDDEN // 4)
            + wave * fx.Int32(RUNS * 64)
            + lane * fx.Int32(2)
            + fx.Int32(r * 64),
        )
        # Lanes 0-15 and 16-31 each gather four groups' bytes to a dword.
        byte = ((code >> fx.Int32(23)) & fx.Int32(0xFF)) << (
            ((lane >> fx.Int32(2)) & fx.Int32(3)) << fx.Int32(3)
        )
        for x in (4, 8):
            byte = byte | byte.shuffle_xor(fx.Int32(x), width)
        picked = fx.Int32(((lane & fx.Int32(15)) == fx.Int32(r)).select(byte, picked))
    # One store a wave: 12 lanes, a dword each, 48 bytes in a row.
    buffer_store(
        picked,
        scales,
        t * fx.Int32(HIDDEN // 128)
        + wave * fx.Int32(RUNS * 2)
        + (lane & fx.Int32(15)) * fx.Int32(2)
        + (lane >> fx.Int32(4)),
        mask=(lane & fx.Int32(15)) < fx.Int32(RUNS),
    )


@device_fn
def reduce_norm(kc):
    """reduce_arrival's wait and sum over a token, then the residual and norm."""
    K, E, H = kc.K, kc.E, kc.H
    lane, wave, tok, gen, npes = kc.lane, kc.wave, kc.tok, kc.gen, kc.npes
    spin_end, alive, spin_fail = kc.spin_end, kc.alive, kc.spin_fail
    eps, gemma, mxfp8 = kc.NORM
    actl = kc.rsrc_actl
    stride = int(kc.comb_slot_stride)
    comb = create_buffer_resource_from_addr(
        kc.peer_va(kc.rank, kc.off_comb_inp), num_records_bytes=kc.DEST_STRIDE * stride
    )
    if const_expr(kc.SE):
        sh_wait_done = kc.sh_wait_done
    first = fx.Int32(FIRST_CTA % kc.G)
    t = fx.Int32((kc.bid < first).select(kc.bid + fx.Int32(kc.G), kc.bid)) - first
    if t < tok:
        out, weight, res_in, res_out = (
            create_buffer_resource_from_addr(a)
            for a in (kc.addr_out, *kc.addr_norm[:3])
        )
        if const_expr(mxfp8):
            # Sized: a masked store sends its idle lanes to offset 0x7FFFFFFF.
            scales = create_buffer_resource_from_addr(
                kc.addr_norm[3], num_records_bytes=kc.G * (H // 32)
            )
        # Run r of this wave, in dwords of a row.
        col = wave * fx.Int32(RUNS * 128) + lane * fx.Int32(4)
        row = t * fx.Int32(H // 2) + col

        def runs(rsrc, base, cm=0):
            return [
                buffer_load(
                    rsrc,
                    base + fx.Int32(r * 128),
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=cm,
                )
                for r in range_constexpr(RUNS)
            ]

        # All but the peers' rows is there already: read it during the wait.
        res_raw, w_raw = runs(res_in, row), runs(weight, col)
        sh_raw = []
        if const_expr(kc.SE):
            sh_wait_done()
        if const_expr(kc.RED_SHARED):
            shared = create_buffer_resource_from_addr(
                fx.Int64(fx.ptrtoint(fx.recast_iter(fx.Int8, kc.sh_args[8])))
            )
            sh_raw = [
                runs(shared, row + fx.Int32(e * H // 2) * tok, SCOPE_DEV)
                for e in range_constexpr(kc.RED_SHARED)
            ]
        use, keep = [], []
        for k in range_constexpr(K):
            gid = _route_id(kc, t * fx.Int32(K) + fx.Int32(k))
            ok = (gid >= fx.Int32(0)) & (gid < fx.Int32(E))
            use.append(ok)
            keep.append(fx.Int32(ok.select(fx.Int32(-1), fx.Int32(0))))
        base = t * fx.Int32(K * stride // 4) + col

        def at(k, r):
            return base + fx.Int32(k * (stride // 4) + r * 128)

        def fence():
            # See reduce_arrival: plain loads, kept in the loop by the fence.
            fx.memory_fence(syncscope="singlethread", ordering=fx.AtomicOrdering.AcqRel)

        def read(k):
            """This wave's part of slot k."""
            vs = [
                fx.Vector(
                    buffer_load(
                        comb,
                        at(k, r),
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=SCOPE_SYS,
                    )
                )
                for r in range_constexpr(RUNS)
            ]
            words = [fx.Int32(v[i]) for v in vs for i in range_constexpr(4)]
            return fx.Vector.from_elements(words, fx.Int32)

        def missing(k, v):
            """A word still idle (all ones) in a slot that is due?"""
            top = fx.Uint32(v[0])
            for i in range_constexpr(1, 4 * RUNS):
                top = fx.max(top, fx.Uint32(v[i]))
            hit = use[k] & (fx.Int32(top) == fx.Int32(-1))
            return fx.Int32(ballot(T.i32, hit))

        # Converted ahead of the last slot: what follows it is the whole tail.
        ress = [_pin(_f32(v)) for v in res_raw]
        ws = [_f32(v) for v in w_raw]
        if const_expr(gemma):
            ws = [w + fx.Float32(1.0) for w in ws]
        ws = [_pin(w) for w in ws]
        idle = fx.Vector.from_elements([fx.Int32(-1)] * 4, dtype=fx.Int32)

        cf_w = fx.Int32(kc.CF_OFF // 4) + fx.Int32(
            (lane < fx.Int32(npes)).select(lane, fx.Int32(0))
        ) * fx.Int32(FLAG_STRIDE // 4)
        if const_expr(INST_PREFETCH):
            prefetch_code_ahead(TAIL_CHUNKS)
        fence()
        g0, g1, g2, g3 = (read(k) for k in range(4))
        b0, b1, b2, b3 = (missing(k, g) for k, g in enumerate((g0, g1, g2, g3)))
        end = spin_end()
        n, shut = fx.Int32(0), fx.Int32(0)
        accs = None
        for k in range_constexpr(4):
            # Slot k's turn: the sum runs in k order, as far as the slots came.
            live = fx.Int32(1)
            bad = fx.Int32([b0, b1, b2, b3][k])
            while (bad != fx.Int32(0)) & (live != fx.Int32(0)) & (shut == fx.Int32(0)):
                fx.rocdl.s_sleep(4)
                n = n + fx.Int32(1)
                if (n & fx.Int32(255)) == fx.Int32(0):
                    cur = _load_i32_sys(actl, cf_w)
                    late = fx.Int32(
                        ballot(T.i32, (lane < fx.Int32(npes)) & (cur != gen))
                    )
                    shut = fx.Int32(
                        (late == fx.Int32(0)).select(fx.Int32(1), fx.Int32(0))
                    )
                # Only the slots still short of a word: the last one's round is quick.
                fence()
                if b0 != fx.Int32(0):
                    g0 = read(0)
                if b1 != fx.Int32(0):
                    g1 = read(1)
                if b2 != fx.Int32(0):
                    g2 = read(2)
                if b3 != fx.Int32(0):
                    g3 = read(3)
                if const_expr(k < 1):
                    b0 = missing(0, g0)
                if const_expr(k < 2):
                    b1 = missing(1, g1)
                if const_expr(k < 3):
                    b2 = missing(2, g2)
                b3 = missing(3, g3)
                bad = fx.Int32([b0, b1, b2, b3][k])
                live = alive(end)
            if (bad != fx.Int32(0)) & (shut == fx.Int32(0)):
                spin_fail(5)
            g = [g0, g1, g2, g3][k]
            new = []
            for r in range_constexpr(RUNS):
                buffer_store(
                    idle, comb, at(k, r), mask=use[k], cache_modifier=SCOPE_SYS
                )
                words = [fx.Int32(g[r * 4 + i]) & keep[k] for i in range_constexpr(4)]
                v = _f32(fx.Vector.from_elements(words, fx.Int32))
                new.append(
                    v + fx.full(8, 0.0, fx.Float32) if accs is None else accs[r] + v
                )
            accs = new if k == 3 else [_pin(v) for v in new]
        xs, halves = [], []
        for r in range_constexpr(RUNS):
            acc = accs[r]
            if const_expr(kc.RED_SCALE != 1.0):
                acc = acc * fx.Float32(kc.RED_SCALE)
            res = acc.to(fx.BFloat16)
            for e in range_constexpr(kc.RED_SHARED):
                res = (res.to(fx.Float32) + _f32(sh_raw[e][r])).to(fx.BFloat16)
            x = res.to(fx.Float32) + ress[r]
            buffer_store(
                x.to(fx.BFloat16).bitcast(fx.Int32),
                res_out,
                row + fx.Int32(r * 128),
            )
            xs.append(x)
        for h in range_constexpr(2):
            sq = None
            for r in range_constexpr(RUNS // 2):
                for i in range_constexpr(8):
                    v = fx.Float32(xs[h * (RUNS // 2) + r][i])
                    sq = v * v if sq is None else sq + v * v
            halves.append(_wave_sum(sq))
        part = halves[0] + halves[1]
        # The plan's counts are long read; the barrier orders the four parts.
        lds = kc.lds_cnt
        if lane == fx.Int32(0):
            comm_ops.store_i32_lds(
                fx.Int64(lds + wave * fx.Int32(4)), part.bitcast(fx.Int32)
            )
        rocdl.s_wait_dscnt(0)
        rocdl.s_barrier_signal(-1)
        rocdl.s_barrier_wait(-1)
        p = [
            fx.Int32(comm_ops.load_i32_lds(fx.Int64(lds + fx.Int32(i * 4)))).bitcast(
                fx.Float32
            )
            for i in range_constexpr(4)
        ]
        mean = ((p[0] + p[1]) + (p[2] + p[3])) * fx.Int32(RCP_HIDDEN).bitcast(
            fx.Float32
        )
        # epsilon is a C double there.
        var = (mean.to(fx.Float64) + fx.Float64(eps)).to(fx.Float32)
        scale = fx.Float32(fx.rocdl.rsq(T.f32, arith.unwrap(var)))
        ys = [
            ((xs[r] * scale) * ws[r]).to(fx.BFloat16).bitcast(fx.Int32)
            for r in range_constexpr(RUNS)
        ]
        if const_expr(mxfp8):
            _store_mxfp8(ys, out, scales, t, lane, wave)
        else:
            for r in range_constexpr(RUNS):
                buffer_store(ys[r], out, row + fx.Int32(r * 128))
