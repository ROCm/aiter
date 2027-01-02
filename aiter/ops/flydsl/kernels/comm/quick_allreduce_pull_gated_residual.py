# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project

"""Gated-residual epilogue of the ``pull`` all-reduce on registered inputs.

The pull handshake reduces the four ranks' bf16 inputs of rows of 8192 in the
fixed order rank 0, 1, 2, 3 and rounds once. Every rank then runs the weightless
RMSNorm of that sum, writes the fp32 residual gate ``alpha * residual + beta *
y`` and writes its weighted RMSNorm ``(s * rsqrt(mean(s^2) + eps2)) * w2`` as
bf16. One row per workgroup covers rows 1-192, two rows 193-512. The handshake
and row helpers are ``quick_allreduce_pull``'s.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .. import buffer_ops
from .quick_allreduce_fusions import LdsWindow, rms_rstd
from .quick_allreduce_pull import (
    PART_SIZE,
    PRELOAD_HINTS,
    SYS,
    WORLD,
    _arrive,
    _enter_fp32_ftz,
    _load_ptrs,
    _publish,
    _restore_fp32_denorm_mode,
    _row_loader,
    _Shared,
    _sum4_hardware_ftz,
    _unrotate,
    _wait_pullers,
    _wait_reduced,
    _xcd_grid,
    _xcd_row,
    sel4,
)
from .transport import atom_bf16_to_f32, atom_f32_to_bf16

# --- layout (per-rank buffer; the engine places it after its 6144 buffer) ----------------------------------------
# a 32-word flag line per row (ARR words, then RED), then the reducer's reduced rows of this rank's chunk
GATED_WAVE = 64
GATED_VEC = 8
GATED_H = 8192
GATED_NT = GATED_H // GATED_VEC // 2  # 512 threads, two 16 B packs per thread
GATED_VPT = GATED_H // GATED_VEC // GATED_NT  # 2 vectors of 8 columns per thread
GATED_REGIONS = 2  # two block sums per row: the weightless norm and the weighted norm
GATED_NW = PART_SIZE // GATED_REGIONS  # 8 waves per reduction region
GATED_ROWB = GATED_H * 2  # 16384
GATED_FROW = GATED_H * 4  # 32768
GATED_MAX_ROWS = 512
GATED_MAX_Q = GATED_MAX_ROWS // WORLD  # 128
GATED_FLAG_LINE = 32
GATED_FLAG_WORDS = GATED_MAX_ROWS * GATED_FLAG_LINE
GATED_RED_FLAG_WORD = GATED_FLAG_WORDS
GATED_RED_ROWS_OFF = 2 * GATED_FLAG_WORDS * 4
GATED_BYTES = GATED_RED_ROWS_OFF + GATED_MAX_Q * GATED_ROWB
GATED_WAVES_PER_EU = 2  # 8 waves over the 4 SIMDs: one workgroup per CU


def gated_chunk_rows(rows):
    """Rows of one rank's chunk of a gated-residual launch: ceil(rows / 4)."""
    return (rows + WORLD - 1) // WORLD


def gated_chunk_workgroups(q, rpw):
    """(row groups, XCD-aligned workgroups) of one rank chunk of ``q`` rows
    at ``rpw`` rows per workgroup."""
    qg = (q + rpw - 1) // rpw
    return qg, _xcd_grid(qg)


def gated_grid(rows, rpw):
    """Workgroups of a gated-residual launch: 4 rank chunks of ``rpw`` rows per workgroup, XCD-aligned."""
    return gated_chunk_workgroups(gated_chunk_rows(rows), rpw)[1] * WORLD


def _gate_vi(tx, j):
    return tx + fx.Int32(j * GATED_NT)


def _gate_ld_f32x8(rs, vi):
    off = vi * fx.Int32(GATED_VEC)
    v = [
        Vec(buffer_ops.buffer_load(rs, off + h * 4, vec_width=4, dtype=fx.Float32))
        for h in range(2)
    ]
    return Vec.from_elements(
        [v[0][i] for i in range(4)] + [v[1][i] for i in range(4)], fx.Float32
    )


def _gate_st_f32x8(v, rs, vi):
    off = vi * fx.Int32(GATED_VEC)
    for h in range(2):
        w = Vec.from_elements([v[4 * h + i] for i in range(4)], fx.Float32)
        buffer_ops.buffer_store(w, rs, off + h * 4)


def _gate_load_pre_s(base, rw, tx):
    rs = buffer_ops.create_buffer_resource_from_addr(
        base + fx.Int64(rw) * fx.Int64(GATED_FROW), num_records_bytes=GATED_FROW
    )
    return [_gate_ld_f32x8(rs, _gate_vi(tx, j)) for j in range_constexpr(GATED_VPT)]


def make_gated_residual_pull_kernel(rpw=1):
    """Gated-residual epilogue on registered inputs (H = 8192, TP4, gfx950):
    rows 1-192 one per workgroup (``rpw=1``), 193-512 two (``rpw=2``). The
    chunk owner sums the four ranks' inputs in the order rank 0, 1, 2, 3
    (peers rotated across waves over the three xGMI links) with hardware FP32
    FTZ, rounds once to bf16 and stores the reduced rows for the pullers; the
    reducer reads its own reduced packs from registers. Every rank then runs
    the weightless RMSNorm, the fp32 residual gate ``alpha * residual + beta *
    y`` and its weighted RMSNorm."""
    R = int(rpw)
    if R not in (1, 2):
        raise ValueError(f"gated-residual rows per workgroup is 1 or 2, got {rpw}")
    name = f"allreduce_pull_ranks4_gated_residual_h{GATED_H}_r{R}"

    @flyc.kernel(name=name, known_block_size=[GATED_NT, 1, 1])
    def kernel(
        i32_rows: fx.Int32,
        i32_me: fx.Int32,
        arg_x: fx.Int64,  # int64[4] registered input pointers of [rows, GATED_H] bf16
        arg_b0: fx.Int64,  # the ranks' gated-residual buffers
        arg_b1: fx.Int64,
        arg_b2: fx.Int64,
        arg_b3: fx.Int64,
        arg_residual: fx.Int64,  # [rows, GATED_H] fp32
        arg_alpha: fx.Int64,  # [GATED_H] fp32
        arg_beta: fx.Int64,  # [GATED_H] fp32
        arg_w2: fx.Int64,  # [GATED_H] bf16
        arg_out_residual: fx.Int64,  # [rows, GATED_H] fp32
        arg_out_norm: fx.Int64,  # [rows, GATED_H] bf16
        arg_cnt: fx.Int64,  # int32[GATED_MAX_ROWS] call counts
        i32_eps1: fx.Int32,  # fp32 bits
        i32_eps2: fx.Int32,  # fp32 bits
    ):
        tx, b = fx.thread_idx.x, fx.block_idx.x
        me = i32_me
        q = gated_chunk_rows(i32_rows)
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // GATED_WAVE))
        eps1 = i32_eps1.bitcast(fx.Float32)
        eps2 = i32_eps2.bitcast(fx.Float32)
        one, zero = fx.Int32(1), fx.Int32(0)
        qg, qp = gated_chunk_workgroups(q, R)
        grp = (
            (b >= qp).select(one, zero)
            + (b >= qp * fx.Int32(2)).select(one, zero)
            + (b >= qp * fx.Int32(3)).select(one, zero)
        )
        jg, inq = _xcd_row(b - grp * qp, qg)
        c = (me + grp) % fx.Int32(WORLD)
        j0 = jg * fx.Int32(R)
        rw0 = c * q + j0
        ok1 = (j0 + one < q) & (rw0 + one < i32_rows)
        live = inq & (j0 < q) & (rw0 < i32_rows)
        part = fx.SharedAllocator().allocate(_Shared).peek().part.ptr

        def tail_row(rw, xp, pre_s, pre_a, pre_b, pre_w2):
            so = buffer_ops.create_buffer_resource_from_addr(
                arg_out_residual + fx.Int64(rw) * fx.Int64(GATED_FROW),
                num_records_bytes=GATED_FROW,
            )
            o2 = buffer_ops.create_buffer_resource_from_addr(
                arg_out_norm + fx.Int64(rw) * fx.Int64(GATED_ROWB),
                num_records_bytes=GATED_ROWB,
            )
            xv = [atom_bf16_to_f32(p) for p in xp]
            inv1 = rms_rstd(
                [xv],
                eps1,
                GATED_H,
                tid=tx,
                block=GATED_NT,
                lds=LdsWindow(part, fx.Int32(0)),
            )[0]
            s2s = []
            for j in range_constexpr(GATED_VPT):
                s2 = pre_a[j] * pre_s[j] + pre_b[j] * (xv[j] * inv1)
                _gate_st_f32x8(s2, so, _gate_vi(tx, j))
                s2s.append(s2)
            inv2 = rms_rstd(
                [s2s],
                eps2,
                GATED_H,
                tid=tx,
                block=GATED_NT,
                lds=LdsWindow(part, fx.Int32(GATED_NW)),
            )[0]
            for j in range_constexpr(GATED_VPT):
                buffer_ops.buffer_store(
                    atom_f32_to_bf16((s2s[j] * inv2) * pre_w2[j]),
                    o2,
                    _gate_vi(tx, j) * fx.Int32(GATED_VEC // 2),
                )

        if live:
            off = tx * fx.Int32(4)
            bs = (arg_b0, arg_b1, arg_b2, arg_b3)
            mine = sel4(me, *bs)
            xs = _load_ptrs(arg_x)
            cr = buffer_ops.create_buffer_resource_from_addr(
                arg_cnt, num_records_bytes=GATED_MAX_ROWS * 4
            )
            e = (
                fx.Int32(
                    buffer_ops.buffer_load(
                        cr, rw0, vec_width=1, dtype=fx.Int32, is_scalar=True
                    )
                )
                + one
            )
            reducer, puller = grp == zero, grp != zero
            al = buffer_ops.create_buffer_resource_from_addr(
                arg_alpha, num_records_bytes=GATED_FROW
            )
            be = buffer_ops.create_buffer_resource_from_addr(
                arg_beta, num_records_bytes=GATED_FROW
            )
            w2 = buffer_ops.create_buffer_resource_from_addr(
                arg_w2, num_records_bytes=GATED_ROWB
            )
            pre_a, pre_b, pre_w2 = [], [], []
            for j in range_constexpr(GATED_VPT):
                vi = _gate_vi(tx, j)
                pre_a.append(_gate_ld_f32x8(al, vi))
                pre_b.append(_gate_ld_f32x8(be, vi))
                pre_w2.append(
                    atom_bf16_to_f32(
                        Vec(
                            buffer_ops.buffer_load(
                                w2,
                                vi * fx.Int32(GATED_VEC // 2),
                                vec_width=4,
                                dtype=fx.Int32,
                            )
                        )
                    )
                )
            pre_s0 = _gate_load_pre_s(arg_residual, rw0, tx)
            rot = wave % (WORLD - 1)

            def reduce_row(rw, ok):
                loc = _row_loader(off, GATED_ROWB, 2)(
                    sel4(me, *xs) + fx.Int64(rw) * fx.Int64(GATED_ROWB), 0, ok
                )
                peer = []
                for t in range_constexpr(WORLD - 1):
                    p = (me + 1 + (t + rot) % (WORLD - 1)) % WORLD
                    peer.append(
                        _row_loader(off, GATED_ROWB, 2)(
                            sel4(p, *xs) + fx.Int64(rw) * fx.Int64(GATED_ROWB),
                            SYS,
                            ok,
                        )
                    )
                cyc = [
                    [loc[h]] + _unrotate(rot, [v[h] for v in peer]) for h in range(2)
                ]
                o = [
                    [
                        sel4((r - me + WORLD) % WORLD, *cyc[h])
                        for r in range_constexpr(WORLD)
                    ]
                    for h in range(2)
                ]
                packs, mode = _enter_fp32_ftz(o[0] + o[1])
                red = [_sum4_hardware_ftz(packs[4 * h : 4 * h + 4]) for h in range(2)]
                return _restore_fp32_denorm_mode(red, mode)

            zero_pack = Vec.from_elements([zero, zero, zero, zero], fx.Int32)
            red_a = red_b = [zero_pack, zero_pack]
            _arrive(*bs, c, me, rw0, e, puller, line=GATED_FLAG_LINE)
            if reducer:
                _wait_pullers(mine, me, rw0, e, reducer, line=GATED_FLAG_LINE)
                red_a = reduce_row(rw0, None)
                if const_expr(R == 2):
                    red_b = reduce_row(rw0 + one, ok1)
                dst = (
                    mine
                    + fx.Int64(GATED_RED_ROWS_OFF)
                    + fx.Int64(j0) * fx.Int64(GATED_ROWB)
                )
                _row_loader(off, GATED_ROWB, 2).store(red_a, dst, SYS, None)
                if const_expr(R == 2):
                    _row_loader(off, GATED_ROWB, 2).store(
                        red_b, dst + fx.Int64(GATED_ROWB), SYS, ok1
                    )
                fx.rocdl.s_waitcnt(vmcnt=0)
                fx.gpu.barrier()
                _publish(
                    *bs,
                    me,
                    rw0,
                    e,
                    reducer,
                    line=GATED_FLAG_LINE,
                    red_off=GATED_RED_FLAG_WORD,
                )
            if puller:
                _wait_reduced(
                    mine, rw0, e, line=GATED_FLAG_LINE, red_off=GATED_RED_FLAG_WORD
                )
            owner = (
                sel4(c, *bs)
                + fx.Int64(GATED_RED_ROWS_OFF)
                + fx.Int64(j0) * fx.Int64(GATED_ROWB)
            )
            xp = red_a
            if puller:
                xp = _row_loader(off, GATED_ROWB, 2)(owner, SYS, None)
            tail_row(rw0, xp, pre_s0, pre_a, pre_b, pre_w2)
            if const_expr(R == 2) and ok1:
                pre_s1 = _gate_load_pre_s(arg_residual, rw0 + one, tx)
                xp1 = red_b
                if puller:
                    xp1 = _row_loader(off, GATED_ROWB, 2)(
                        owner + fx.Int64(GATED_ROWB), SYS, None
                    )
                tail_row(rw0 + one, xp1, pre_s1, pre_a, pre_b, pre_w2)
            if tx == 0:
                buffer_ops.buffer_store(e, cr, rw0)

    @flyc.jit
    def launch(
        i32_rows: fx.Int32,
        i32_me: fx.Int32,
        arg_x: fx.Int64,
        arg_b0: fx.Int64,
        arg_b1: fx.Int64,
        arg_b2: fx.Int64,
        arg_b3: fx.Int64,
        arg_residual: fx.Int64,
        arg_alpha: fx.Int64,
        arg_beta: fx.Int64,
        arg_w2: fx.Int64,
        arg_out_residual: fx.Int64,
        arg_out_norm: fx.Int64,
        arg_cnt: fx.Int64,
        i32_eps1: fx.Int32,
        i32_eps2: fx.Int32,
        stream: fx.Stream,
    ):
        grid = gated_grid(i32_rows, R)
        kernel(
            i32_rows,
            i32_me,
            arg_x,
            arg_b0,
            arg_b1,
            arg_b2,
            arg_b3,
            arg_residual,
            arg_alpha,
            arg_beta,
            arg_w2,
            arg_out_residual,
            arg_out_norm,
            arg_cnt,
            i32_eps1,
            i32_eps2,
        ).launch(grid=(fx.Int64(grid), 1, 1), block=(GATED_NT, 1, 1), stream=stream)

    launch.kernel_name = name
    launch.compile_hints = {**PRELOAD_HINTS, "waves_per_eu": GATED_WAVES_PER_EU}
    return launch
