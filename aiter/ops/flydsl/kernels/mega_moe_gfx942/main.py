# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The main path's tasks in the mega kernel: GEMM1 and GEMM2 of 128-row blocks on
``tasks.py`` (W streamed into VGPRs). gemm1(b, n) waits for arrived[b], writes a2
through and counts done[b]; gemm2(b, n) waits for done[b] = I / 128 and adds its rows
times the route weight into out[token] of the source rank with BF16 atomics
(``route_out``: stores each unweighted row to route row token * topk + slot of the
source rank, for the post-GEMM2 RMSNorm's combine)."""

from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .atomic import lane0_add, spin_ge
from .comm import SCHED_EXPECTED, layout
from .hw import LDS_BYTES_MAX, NO_PACKED_FP32, _u
from .mega import POINTERS, kernel_params, mega_kernel
from .mem import (
    _global_base_ptr1,
    _rsrc_of,
    get_element_ptr,
    global_typed_ptr,
    lds_vec_load,
    raw_load,
)
from .tasks import NI, NW, gemm1_task, gemm2_task, task_context, task_thread

BLOCK_M = 128
ARB = 128  # A bytes per row per K tile (one 128-K group)
# row variants of a task (the smallest one its rows fit): every 16 rows, so that a
# block's MFMA work follows its rows (DeepSeek-V4.1-Flash, uniform routing, 256 to 1024
# rows per rank on MI300X: 1-13% faster than 32 / 64 / 128 rows)
ROWV = (16, 32, 48, 64, 80, 96, 112, 128)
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


def tasks(
    *,
    I,
    swiglu_limit=0.0,
    wide=False,
    bcm1=2,
    bcm2=2,
    split=False,
    a1_token=False,
    fp8w=False,
    route_out=False,
    **shape,
):
    """The main path's GEMM tasks for inter dim I -> SimpleNamespace(name, shared,
    setup, gemm1, gemm2, gate_tiles, down_tiles) for ``mega_kernel``; ``shape``:
    ``mega_kernel``'s layer arguments (H, topk, e_local, token_shift, producers, lag,
    xcds, npes). ``bcm1`` / ``bcm2``: gemm1 / gemm2 W load cache modifier (2 = nt).
    ``wide``: receive rows or a2 of 2 GiB or more: A of both GEMMs and the a2 stores
    from a 64-bit base per block. ``split``: tasks.py's (the ratio tables' loads all
    before their stores). ``a1_token``: x has one scale per token (else per 128-K
    group). ``fp8w``: fp8 W with f32 per-channel scales (a8w8_ptpc) instead of fd2.
    ``route_out``: pOutTable holds the ranks' route rows [Tcap * topk, H] (module
    docstring)."""
    H, topk, e_local, npes = shape["H"], shape["topk"], shape["e_local"], shape["npes"]
    token_shift = shape["token_shift"]
    BM = BLOCK_M
    NG, ND = I // NI, H // NO  # gemm1 / gemm2 tiles per block
    G1N, G2N = H // 128, I // 128  # 128-K scale groups of gemm1 / gemm2
    G1X = 1 if a1_token else G1N  # x scales per row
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
        n_valid = _u(t.a["pSched"][SCHED_EXPECTED + block])
        return a, task_thread(t.tid, t.lane, t.wave), n_valid, block * BM, t.rows_cap

    def next_ticket(t):
        """(slot, after_k): ``after_k`` takes this workgroup's next ticket
        (``t.prefetch_hook``) once the K loop is done, so that its atomic's latency
        hides under the epilogue; the slot keeps it past the row variants."""
        slot = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Int32)
        slot.store(Vec.filled(1, -1, fx.Int32))
        hook, holder = t.prefetch_hook()

        def after_k():
            hook()
            slot.store(Vec.from_elements([holder[-1]], fx.Int32))

        return slot, after_k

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
            return (rr < n_valid).select((bx_m + rr) * G1X, rows_cap * G1X)

        def wait():  # every route of the block arrived
            if t.wave == 0:
                ws = fx.Int64(fx.ptrtoint(t.a["pWs"]))
                spin_ge(ws + fx.Int64((ARRIVED + block) * 4), n_valid, "one-as")
            gpu.barrier()

        def done():
            done_at = (SCHED_EXPECTED + t.a["num_blocks"] + block) * 4
            lane0_add(t.lane, t.sched + fx.Int64(done_at), 1)

        taken, after_k = next_ticket(t)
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
                fx.Int64(rows_cap) * (G1X * 4),
            ),
            srow_of=srow_of,
            wait=wait,
            split=split,
            done=done,
            wide=wide,
            after_k=after_k,
            per_row=a1_token,
            fp8w=fp8w,
        )
        return fx.Int32(taken.load()[0])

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
            if const_expr(route_out):
                return [fx.Float32(1.0)] * 4
            row = bx_m + fx.Int32(mi * 16) + th[3] * 4
            rsrc = _rsrc_of(t.a["pRecvW"], rows_cap * 4)
            w = Vec(raw_load(T.vec(4, T.f32), rsrc, row * 4))
            return [w[v] for v in range(4)]

        def scatter(R, data):
            """rows of the bf16 LDS tile [R, NO] -> BF16x2 atomics into out[token] of
            the route's source rank (128 B per row per pass)."""
            tab = global_typed_ptr(fx.ptrtoint(t.a["pOutTable"]), T.i64, align=8)
            rid = t.a["pDownIds"]
            cs = (tx % 32) * 2
            rows = []
            for p in range_constexpr(-(-R // RPS)):
                rib = p * RPS + tx // 32
                sid = fx.Int32(rid[bx_m + fx.min(rib, fx.Int32(R - 1))])
                ok = (rib < R) & (rib < n_valid) & (sid >= 0)
                rank = ok.select((sid >> token_shift) & (npes - 1), fx.Int32(0))
                out_row = sid & TOKEN_MASK
                if const_expr(route_out):
                    out_row = out_row * topk + ((sid >> 24) & 255)
                row_addr = (
                    fx.Int64(tab[rank])
                    + fx.Int64(out_row) * (H * 2)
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
                        if const_expr(route_out):
                            # a plain store (one writer per route row and column),
                            # system scope: the route rows may be another rank's
                            address = row_addr + fx.Int64(s * 128)
                            llvm.inline_asm(
                                None,
                                [
                                    address.ir_value(),
                                    pk.bitcast(fx.Int32)[0].ir_value(),
                                ],
                                "global_store_dword $0, $1, off sc0 sc1",
                                "v,v",
                                has_side_effects=True,
                            )
                        else:
                            # Agent scope though out may be another rank's: out is in
                            # the MORI heap, mapped uncached, so the add runs at the
                            # owning GPU's memory whatever the scope, and finish's flags
                            # (after this kernel completes) order it before out is
                            # read. At system scope LLVM expands this packed BF16 add
                            # into a compare-and-swap loop (gfx942, FlyDSL 0.5.5: 96
                            # atomics -> 116 cmpswap with waits, +8% instructions).
                            fx.atomic_add(
                                get_element_ptr(_global_base_ptr1(row_addr), s * 128),
                                pk,
                                syncscope="agent",
                            )

        taken, after_k = next_ticket(t)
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
            split=split,
            weights=weights,
            scatter=scatter,
            raw_scales=True,
            after_k=after_k,
            fp8w=fp8w,
        )
        return fx.Int32(taken.load()[0])

    quant = "a8w8c" if fp8w else "a8w4"
    return SimpleNamespace(
        name=(
            f"{quant}_megamoe_ep_h{H}_i{I}_k{topk}_e{e_local}_t{token_shift}"
            f"_p{shape['producers']}_l{shape['lag']}_r{'x'.join(map(str, ROWV))}"
            f"_ni{NI}_no{NO}_pf{PF}"
            + ("" if (bcm1, bcm2) == (2, 2) else f"_bcm{bcm1}{bcm2}")
            + (f"_lim{limit:g}".replace(".", "p") if limit else "")
            + f"_x{shape['xcds']}_n{npes}"
            + ("_wide" if wide else "")
            + ("_a1t" if a1_token else "")
            + ("_ro" if route_out else "")
        ),
        shared=Shared,
        setup=setup,
        gemm1=gemm1,
        gemm2=gemm2,
        gate_tiles=NG,
        down_tiles=ND,
    )


def build_kernel(
    *,
    I,
    swiglu_limit=0.0,
    wide=False,
    bcm1=2,
    bcm2=2,
    a1_token=False,
    fp8w=False,
    route_out=False,
    **shape,
):
    """The main path's mega kernel launcher (``tasks``' arguments)."""
    # split ratio loads: DeepSeek-V4.1-Flash, uniform routing, 256 to 1024 rows per
    # rank on MI300X, 0.2-1.5% faster (EP4 and EP8); the hybrid kernel's main tasks
    # keep them pass by pass (split: 2-3 VGPRs spilled).
    m = tasks(
        I=I,
        swiglu_limit=swiglu_limit,
        wide=wide,
        bcm1=bcm1,
        bcm2=bcm2,
        split=True,
        a1_token=a1_token,
        fp8w=fp8w,
        route_out=route_out,
        **shape,
    )
    return mega_kernel(
        name=m.name,
        params=PARAMS,
        shared=m.shared,
        block_m=BLOCK_M,
        gate=m.gemm1,
        down=m.gemm2,
        gate_tiles=m.gate_tiles,
        down_tiles=m.down_tiles,
        setup=m.setup,
        prefetch=True,
        small_chunks=True,
        attrs=NO_PACKED_FP32,
        wide=wide,
        a1_token=a1_token,
        **shape,
    )
