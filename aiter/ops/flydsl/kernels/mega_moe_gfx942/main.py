# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The main path's tasks in the mega kernel (``mega.py``): GEMM1 and GEMM2 of 128-row
blocks on ``kloop._make_core``'s tiles (fd2 mxfp4 W streamed into VGPRs, fp8 A through
LDS, ``tasks.py``).

gemm1(b, n) waits until arrived[b] reaches the routes block b receives: 128 rows x 128
inter cols (gate + up: 256 W rows) of the received fp8 rows, SiLU(gate) (clamped with
the swiglu limit) * up as fp8 a2 with one f32 scale per (row, 128 cols), written through;
then done[b] += 1. gemm2(b, n) waits until done[b] = I / 128: 128 rows x 256 out cols of
a2, times the route weight, added with BF16 atomics into out[token] of the source rank.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .atomic import lane0_add, spin_ge
from .comm import SCHED_EXPECTED, layout
from .hw import LDS_BYTES_MAX, _u
from .mega import POINTERS, kernel_params, mega_kernel
from .mem import (
    _buffer_i32_scalar_read,
    _global_base_ptr1,
    _global_i32_at,
    _global_i32_buffer_tiles,
    get_element_ptr,
    global_typed_ptr,
    lds_vec_load,
)
from .tasks import NI, NW, gemm1_task, gemm2_task, task_context, task_thread

BLOCK_M = 128
ARB = 128  # A bytes per row per K tile (one 128-K group)
ROWV = (32, 64, 128)  # row variants of a task (the smallest one its rows fit)
NO = 256  # gemm2 out cols per task
PF = 2  # W prefetch depth (K tiles)
# The kernel's arguments: the W exponents (the tails of the scale tensors) last.
PARAMS = kernel_params(POINTERS + ["pW1Exp", "pW2Exp"])
# tasks.py's names of the arguments it reads (as i64 addresses)
_TASK_ARGS = {
    "w1": "pW1",
    "w1s": "pW1Scale",
    "w1e": "pW1Exp",
    "w2": "pW2",
    "w2s": "pW2Scale",
    "w2e": "pW2Exp",
    "a2": "pA2",
    "a2s": "pA2Scale",
}


def build_kernel(
    *,
    H,
    I,
    topk,
    e_local,
    token_shift,
    producers,
    lag,
    xcds,
    npes,
    swiglu_limit=0.0,
    wide=False,
    bcm1=2,
    bcm2=2,
):
    """The main path's mega kernel launcher for (H, I, top-k), ``e_local`` experts on
    each of ``npes`` ranks; ``token_shift``: bits of the source token in a row's down id
    (max tokens per rank <= 1 << token_shift); ``xcds``: XCDs of the GPU. ``bcm1`` /
    ``bcm2``: gemm1 / gemm2 W load cache modifier (2 = nt). ``wide``: receive rows or a2
    of 2 GiB or more: A of both GEMMs and the a2 stores from a 64-bit base per block."""
    BM = BLOCK_M
    NG, ND = I // NI, H // NO  # gemm1 / gemm2 tiles per block
    G1N, G2N = H // 128, I // 128  # 128-K scale groups of gemm1 / gemm2
    # bytes: f32 ratio tables [G][BM] + fin [BM] after the A buffers
    RATIO = 2 * BM * ARB
    LDS_BYTES = max(RATIO + (G1N + 1) * BM * 4, RATIO + (G2N + 1) * BM * 4, BM * NO * 2)
    RPS = 64 * NW // 32  # gemm2 scatter rows per pass (32 lanes x 2 cols per row)
    TOKEN_MASK = (1 << token_shift) - 1
    ARRIVED = layout(e_local, npes)["ARRIVED"]
    assert H % 1024 == 0 and I % NI == 0 and H % NO == 0
    assert LDS_BYTES <= LDS_BYTES_MAX, LDS_BYTES
    limit = float(swiglu_limit)

    @fx.struct
    class Shared:
        ab: fx.Array[fx.Int32, LDS_BYTES // 4, 16]

    def setup(lds):
        return task_context(
            lds.ab.ptr, H, I, e_local, BM, ARB, PF, NO, ROWV, limit, LDS_BYTES
        )

    def task(t, block):
        """(tasks.py's arguments, thread, valid rows, first row, rows_cap) of a task."""
        a = {k: fx.Int64(fx.ptrtoint(t.a[v])) for k, v in _TASK_ARGS.items()}
        n_valid = _u(_global_i32_at(t.sched, SCHED_EXPECTED + block))
        return a, task_thread(t.tid, t.lane, t.wave), n_valid, block * BM, t.rows_cap

    @flyc.jit
    def gemm1(t, block, nb, e):
        a, th, n_valid, bx_m, rows_cap = task(t, block)
        ra = fx.Int64(fx.ptrtoint(t.a["pRecvA"]))

        def row_base16(row):  # sorted rows of the block; padding: past the end
            if const_expr(wide):  # A's descriptor starts at the block
                return (row < n_valid).select(row * (H // 16), fx.Int32(BM * (H // 16)))
            return (row < n_valid).select(
                (bx_m + row) * (H // 16), rows_cap * (H // 16)
            )

        def srow_of(rr):  # a padding row's scales read past the end: 0
            return (rr < n_valid).select((bx_m + rr) * G1N, rows_cap * G1N)

        def wait():  # every route of the block arrived
            if t.wave == 0:
                ws = fx.Int64(fx.ptrtoint(t.a["pWs"]))
                spin_ge(ws + fx.Int64((ARRIVED + block) * 4), n_valid, "one-as")
            gpu.barrier()

        def done():
            done_at = (SCHED_EXPECTED + t.a["num_blocks"] + block) * 4
            lane0_add(t.lane, t.sched + fx.Int64(done_at), 1)

        gemm1_task(
            t.state,
            a,
            e,
            n_valid,
            nb,
            bx_m,
            th,
            bcm=bcm1,
            a_src=lambda: (
                (ra + fx.Int64(bx_m) * H if wide else ra),
                (fx.Int64(BM * H) if wide else fx.Int64(rows_cap) * H),
            ),
            row_base16=row_base16,
            scale_src=lambda: (
                fx.Int64(fx.ptrtoint(t.a["pRecvScale"])),
                fx.Int64(rows_cap) * (G1N * 4),
            ),
            srow_of=srow_of,
            wait=wait,
            split=False,
            done=done,
            wide=wide,
        )
        return fx.Int32(-1)

    @flyc.jit
    def gemm2(t, block, nb, e):
        a, th, n_valid, bx_m, rows_cap = task(t, block)
        tx = t.tid

        def row_base16(row):
            if const_expr(wide):  # A's descriptor starts at the block
                return row * (I // 16)
            return (bx_m + row) * (I // 16)

        def wait():  # every gemm1 task of the block done
            if t.wave == 0:
                done_at = (SCHED_EXPECTED + t.a["num_blocks"] + block) * 4
                spin_ge(t.sched + fx.Int64(done_at), NG, "agent-one-as")
            gpu.barrier()

        def weights(R, data, mi):
            """the route weights of this lane's rows (L//16)*4 + v of block mi."""
            rw = fx.Int64(fx.ptrtoint(t.a["pRecvW"]))
            tiles = _global_i32_buffer_tiles(rw, fx.Int64(rows_cap) * 4, 1)
            atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
            rows4 = fx.Int32(mi * 16) + th[3] * 4
            return [
                _buffer_i32_scalar_read(tiles, bx_m + rows4 + v, atom).bitcast(
                    fx.Float32
                )
                for v in range(4)
            ]

        def scatter(R, data):
            """rows of the bf16 LDS tile [R, NO] -> BF16x2 atomics into out[token] of
            the route's source rank (128 B per row per pass)."""
            tab = global_typed_ptr(fx.ptrtoint(t.a["pOutTable"]), T.i64, align=8)
            rid = global_typed_ptr(fx.ptrtoint(t.a["pDownIds"]), T.i32)
            cs = (tx % 32) * 2
            rows = []
            for p in range_constexpr(-(-R // RPS)):
                rib = p * RPS + tx // 32
                sid = fx.Int32(rid[bx_m + fx.min(rib, fx.Int32(R - 1))])
                ok = (rib < R) & (rib < n_valid) & (sid >= 0)
                rank = ok.select((sid >> token_shift) & (npes - 1), fx.Int32(0))
                row_addr = (
                    fx.Int64(tab[rank])
                    + fx.Int64(sid & TOKEN_MASK) * (H * 2)
                    + fx.Int64((nb * NO + cs) * 2)
                )
                rows.append((rib, row_addr, ok))
            for rib, row_addr, ok in rows:
                if ok:
                    for s in range_constexpr(NO // 64):
                        pk = lds_vec_load(
                            t.state.lds_i32,
                            (rib * NO + cs + s * 64) * 2,
                            Vec.make_type(2, fx.BFloat16),
                            fx.BFloat16,
                            align=4,
                        )
                        fx.atomic_add(
                            get_element_ptr(_global_base_ptr1(row_addr), s * 128),
                            pk,
                            syncscope="agent",
                        )

        gemm2_task(
            t.state,
            a,
            e,
            n_valid,
            nb,
            bx_m,
            th,
            bcm=bcm2,
            a_src=lambda: (
                (a["a2"] + fx.Int64(bx_m) * I if wide else a["a2"]),
                (fx.Int64(BM * I) if wide else fx.Int64(rows_cap) * I),
            ),
            row_base16=row_base16,
            a2s_bytes=lambda: fx.Int64(rows_cap) * (G2N * 4),
            before=lambda R: None,
            wait=wait,
            split=False,
            weights=weights,
            scatter=scatter,
            raw_scales=True,
        )
        return fx.Int32(-1)

    return mega_kernel(
        name=(
            f"a8w4_megamoe_ep_h{H}_i{I}_k{topk}_e{e_local}_t{token_shift}"
            f"_p{producers}_l{lag}_r{'x'.join(map(str, ROWV))}_ni{NI}_no{NO}_pf{PF}"
            + ("" if (bcm1, bcm2) == (2, 2) else f"_bcm{bcm1}{bcm2}")
            + (f"_lim{limit:g}".replace(".", "p") if limit else "")
            + f"_x{xcds}_n{npes}"
            + ("_wide" if wide else "")
        ),
        params=PARAMS,
        shared=Shared,
        block_m=BM,
        gate=gemm1,
        down=gemm2,
        gate_tiles=NG,
        down_tiles=ND,
        H=H,
        topk=topk,
        e_local=e_local,
        token_shift=token_shift,
        producers=producers,
        lag=lag,
        xcds=xcds,
        npes=npes,
        wide=wide,
        setup=setup,
        small_chunks=True,
    )
