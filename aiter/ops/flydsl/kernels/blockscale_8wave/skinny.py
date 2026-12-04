# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
# ruff: noqa: B008
# The FlyDSL body uses a typed Stream default for its tracing semantics.
"""gfx950 FP8 blockscale GEMM for M <= 16: C = A @ B.T, FP32 accumulation.

Same contract as tile.py (ScaleA[KB, M], ScaleB[ceil(N/128), KB], KB = K/128,
plain or (16, 16)-preshuffled B, BF16/FP16 C). Each WG covers 16 C columns
with W waves; B streams global -> VGPR with no LDS ring and no barrier pairs.
Each wave takes KB / W K blocks, D of them in flight, one 16x16x128 scaled
MFMA per K block from a zero accumulator, scaled into the fp32 accumulator.
The W wave partials meet in LDS (one barrier) and wave 0 sums them in wave
order. plan.m_blocks runs the same body over every 16x16 C block of a small
square (M > 16), one wave a WG.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.gemm_tune.flydsl_gemm_a8w8_blockscale_common import TILE_K
from aiter.ops.flydsl.kernels.blockscale_8wave.plan import SkinnyPlan, skinny_plan_ok
from aiter.ops.flydsl.kernels.blockscale_8wave.tile import OOB_OFFSET
from aiter.ops.flydsl.kernels.kernels_common import ceildiv
from aiter.ops.flydsl.kernels.tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
)

# Low-level calls (unstable rocdl ops and upstream MLIR) kept because no
# stable FlyDSL API gives the same ISA:
# - rocdl.raw_ptr_buffer_load / raw_ptr_buffer_store, with an ir.IntegerAttr
#   cache-policy operand: per-lane voffset plus a constant soffset per K block
#   on one whole-matrix descriptor, and an out-of-range offset select for rows
#   past M. A copy atom over a layout view recomputes the address per load.
#   rocdl.make_buffer_ptr / get_buffer_rsrc build those descriptors, with a
#   row-offset base for the M-block plans.
# - rocdl.ds_bpermute: lane permutes of B / A fragments and ScaleA without an
#   LDS round trip; fx has no cross-lane permute by address.
# - rocdl.readlane / rocdl.readfirstlane: one ScaleB value per K block from a
#   VGPR (lane = K block), and the wave index as an SGPR.
# - rocdl.mfma_scale_f32_16x16x128_f8f6f4: each MFMA starts from a zero
#   accumulator so its K-block product can be scaled before accumulation.
# - rocdl.sched_barrier: keeps the scale and A-slice loads ahead of the B
#   loads, and each K block's loads behind its MFMA.
# - _llvm.inline_asm: the 4 KiB code alignment (FlyDSL sets no function
#   alignment).


def compile_gemm_fp8_skinny(N, K, preshuffle_b, plan: SkinnyPlan):
    """Compile the skinny kernel of plan.

    plan.waves (W): waves a WG; wave w takes KPW = KB / W K blocks.
    plan.depth (D): K blocks of A / B loads in flight per wave.
    plan.a_rows (1, 2 or 4, M <= a_rows): A through a wave-private LDS slice,
    ceil(a_rows * KPW / 8) loads instead of 2 * KPW; 0: A fragments straight
    from global.
    plan.m_blocks: one WG per 16x16 C block (M > 16), W = 1.
    """
    if not skinny_plan_ok(plan, N, K):
        raise ValueError(f"FlyDSL blockscale skinny kernel has no variant {plan}")
    W, D, A_ROWS, MBLK = plan.waves, plan.depth, plan.a_rows, plan.m_blocks
    KB = K // TILE_K
    A_PITCH = KB // W * TILE_K
    assert N * K < 2**31
    KPW = KB // W
    D = min(D, KPW)
    n_tiles = N // 16
    A_LDS = A_ROWS > 0
    A_NI = ceildiv(A_ROWS * A_PITCH, 1024) if A_LDS else 0
    # BPERM (plain B): lane L loads row L / 4, bytes h * 64 + (L % 4) * 16
    # (each 16-lane pass of a load: 4 rows x 64 B instead of 16 rows x 16 B),
    # and 8 ds_bpermute a K block (no LDS memory, no write-read round trip)
    # bring lane 4 r + g's data to MFMA lane (r, g). APERM: A from global in
    # the same layout (rows past M read zeros).
    BPERM = not preshuffle_b
    APERM = not A_LDS
    # KSTRIDE (A from global): K blocks strided over the waves and rotated by
    # tile (see kb_of).
    KSTRIDE = not A_LDS
    # B is read once: non-temporal loads on preshuffled B. Plain B is slower
    # with nt (each wave load reads half of a 128 B line).
    B_AUX = 2 if preshuffle_b else 0

    @fx.struct
    class SkLDS:
        red: fx.Array[fx.Float32, W * 256, 16]
        # A_LDS: per wave a 1 KB zero block, then its A slice (A_ROWS rows x
        # KPW K blocks, row pitch KPW * 128 B).
        asl: fx.Array[fx.Int32, max(W * (1 + A_NI) * 256, 4), 16]

    @flyc.kernel(known_block_size=[W * 64, 1, 1])
    def gemm_kernel(
        argA: fx.Pointer,
        argB: fx.Pointer,
        argScaleA: fx.Pointer,
        argScaleB: fx.Pointer,
        argC: fx.Pointer,
        M: fx.Int32,
    ):
        tid = fx.thread_idx.x
        lane = tid % 64
        r = lane % 16
        g = lane // 16
        wave = fx.Int32(rocdl.readfirstlane(T.i32, (tid // 64).ir_value()))
        pid = fx.Int32(fx.block_idx.x)
        tile_id = pid
        # MBLK: WG pid covers the 16 rows m0 = (pid / n_tiles) * 16 and N tile
        # pid % n_tiles; the A and C descriptors start at row m0, ScaleA is
        # indexed at m0 + row (fragments, scales and stores as for M <= 16).
        if const_expr(MBLK):
            tile_id = pid % n_tiles
            m0 = (pid // n_tiles) * 16
            m_left = M - m0
            Mloc = (m_left < 16).select(m_left, fx.Int32(16))
        else:
            m0 = fx.Int32(0)
            Mloc = M
        kb0 = wave * KPW
        if const_expr(KSTRIDE):
            # Step kk of wave w takes K block ((kk + tile_id) % KPW) * W + w: at
            # one step the W waves (and odd / even tiles) read different 128 B
            # columns of the 4 KB-strided rows, so their loads spread over the
            # L2 channels instead of all W waves of every WG hitting the same few.
            k_rot = tile_id % KPW

            def kb_of(kk):
                return ((kk + k_rot) % KPW) * W + wave

        else:

            def kb_of(kk):
                return kb0 + kk

        soff0 = fx.Int32(0).ir_value()
        OOB = fx.Int32(OOB_OFFSET)

        def rsrc(arg, nbytes):
            base = fx.recast_iter(fx.Uint8, arg)
            return rocdl.get_buffer_rsrc(
                rocdl.make_buffer_ptr(base, num_records_bytes=nbytes)
            )

        def rsrc_rows(arg, row0_bytes, nbytes):
            base = fx.add_offset(
                fx.recast_iter(fx.Uint8, arg), fx.Int64(fx.Uint32(row0_bytes))
            )
            return rocdl.get_buffer_rsrc(
                rocdl.make_buffer_ptr(base, num_records_bytes=nbytes)
            )

        if const_expr(MBLK):
            a_rsrc = rsrc_rows(argA, m0 * K, Mloc * K)
        else:
            a_rsrc = rsrc(argA, M * K)
        b_rsrc = rsrc(argB, N * K)
        sa_rsrc = rsrc(argScaleA, M * (KB * 4))
        sb_rsrc = rsrc(argScaleB, ceildiv(N, 128) * KB * 4)
        row_ok = r < Mloc
        # Lane part of an A / plain-B fragment: row r, K bytes g * 16 + [0, 16)
        # and 64 + g * 16 + [0, 16) (the MFMA's own K order; preshuffled B
        # holds that order in each 1 KB half of a 16-row K block).
        a_voff = (r * K + g * 16).ir_value()
        perm_voff = ((lane // 4) * K + (lane % 4) * 16).ir_value()
        a_ld_voff = perm_voff if const_expr(APERM) else a_voff
        if const_expr(preshuffle_b):
            b_voff = (lane * 16).ir_value()
        else:
            b_voff = perm_voff
        nb = tile_id

        # Scales of all KPW K blocks in ceil(KPW / SA_BLK) + 1 loads instead of
        # 2 * KPW: lane SA_ROWS * i + r of ScaleA load q holds
        # ScaleA[kb_of(SA_BLK * q + i), r] (one ds_bpermute per K block brings it
        # to lane r's four lanes); lane i of the ScaleB load holds
        # ScaleB[nb / 8, kb_of(i)] (one v_readlane per K block). SA_ROWS: rows of
        # ScaleA a K block per load lane group, 16 or A_ROWS on the A_LDS path.
        SA_ROWS = A_ROWS if A_LDS else 16
        SA_BLK = 64 // SA_ROWS
        sa_regs = []
        for q in range_constexpr((KPW + SA_BLK - 1) // SA_BLK):
            sk = lane // SA_ROWS + SA_BLK * q
            sr = lane % SA_ROWS
            sok = (sk < KPW) & (sr < Mloc)
            sa_regs.append(
                rocdl.raw_ptr_buffer_load(
                    T.i32,
                    sa_rsrc,
                    sok.select((kb_of(sk) * M + m0 + sr) * 4, OOB).ir_value(),
                    soff0,
                )
            )
        sb_reg = rocdl.raw_ptr_buffer_load(
            T.i32,
            sb_rsrc,
            (lane < KPW).select((nb // 8 * KB + kb_of(lane)) * 4, OOB).ir_value(),
            soff0,
        )

        def scales(kk):
            # Lanes r >= SA_ROWS (A rows past M: zero fragments) read a
            # neighbour's scale.
            sa_i = rocdl.ds_bpermute(
                T.i32,
                (((kk % SA_BLK) * SA_ROWS + r % SA_ROWS) * 4).ir_value(),
                sa_regs[kk // SA_BLK],
            )
            sa = Vec.from_elements([fx.Int32(sa_i)], fx.Int32).bitcast(fx.Float32)[0]
            sb_i = rocdl.readlane(T.i32, sb_reg, kk)
            sb = Vec.from_elements([fx.Int32(sb_i)], fx.Int32).bitcast(fx.Float32)[0]
            return sa, sb

        def load_halves(rs, voff, bases, aux=0):
            return [
                Vec(
                    rocdl.raw_ptr_buffer_load(
                        T.vec(4, T.i32), rs, voff, bases[h].ir_value(), aux=aux
                    )
                )
                for h in range_constexpr(2)
            ]

        def issue(kk):
            kb = kb_of(kk)
            fa = None
            if const_expr(not A_LDS):
                halves = load_halves(
                    a_rsrc, a_ld_voff, [kb * 128 + h * 64 for h in range_constexpr(2)]
                )
                fa = (
                    halves
                    if const_expr(APERM)
                    else halves[0].shuffle(halves[1], list(range(8)))
                )
            if const_expr(preshuffle_b):
                bases = [(nb * KB + kb) * 2048 + h * 1024 for h in range_constexpr(2)]
            else:
                bases = [nb * 16 * K + kb * 128 + h * 64 for h in range_constexpr(2)]
            fb = load_halves(b_rsrc, b_voff, bases, aux=B_AUX)
            if const_expr(not BPERM):
                fb = fb[0].shuffle(fb[1], list(range(8)))
            return fa, fb

        acc = Vec.filled(4, 0.0, fx.Float32)
        bp_addr = ((r * 4 + g) * 4).ir_value()

        def perm(halves):
            # Lane 4 r + g's two 16-byte units to MFMA lane (r, g).
            hv = []
            for h in range_constexpr(2):
                els = [
                    fx.Int32(
                        rocdl.ds_bpermute(
                            T.i32, bp_addr, fx.Int32(halves[h][e]).ir_value()
                        )
                    )
                    for e in range_constexpr(4)
                ]
                hv.append(Vec.from_elements(els, fx.Int32))
            return hv[0].shuffle(hv[1], list(range(8)))

        lds_all = None
        if const_expr(W > 1 or A_LDS):
            lds_all = fx.SharedAllocator().allocate(SkLDS)
        if const_expr(A_LDS):
            copyi = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
            asl_ptr = lds_all.asl.peek().ptr
            wave_base = wave * ((1 + A_NI) * 256)  # in dwords

            def asl_view(dw):
                return fx.make_view(fx.add_offset(asl_ptr, dw), fx.make_layout(4, 1))

            a_slice = []
            for i in range_constexpr(A_NI):
                u = (i * 64 + lane) * 16
                arow = u // A_PITCH
                acol = u % A_PITCH
                aok = (arow < A_ROWS) & (arow < M)
                aoff = aok.select(arow * K + kb0 * TILE_K + acol, OOB)
                a_slice.append(
                    Vec(
                        rocdl.raw_ptr_buffer_load(
                            T.vec(4, T.i32), a_rsrc, aoff.ir_value(), soff0
                        )
                    )
                )
        # The ScaleA / ScaleB / A-slice loads issue before the first D K blocks
        # of B: the scheduler had sunk them below the B loads, so the first
        # MFMA's wait for them drained all D blocks (vmcnt is in order).
        rocdl.sched_barrier(0)
        inflight = [issue(kk) for kk in range_constexpr(D)]
        if const_expr(A_LDS):
            zv = asl_view(wave_base + lane * 4)
            zf = fx.make_fragment_like(zv)
            zf.store(Vec.filled(4, 0, fx.Int32))
            fx.copy(copyi, zf, zv)
            for i in range_constexpr(A_NI):
                v = asl_view(wave_base + 256 + (i * 64 + lane) * 4)
                f = fx.make_fragment_like(v)
                f.store(a_slice[i])
                fx.copy(copyi, f, v)
            # Lane (r, g) reads row r of the slice, or the zero block for
            # r >= A_ROWS.
            a_rd_base = (r < A_ROWS).select(
                wave_base * 4 + 1024 + r * A_PITCH, wave_base * 4
            ) + g * 16

            def a_frag(kk):
                hv = []
                for h in range_constexpr(2):
                    v = asl_view((a_rd_base + kk * TILE_K + h * 64) // 4)
                    f = fx.make_fragment_like(v)
                    fx.copy(copyi, v, f)
                    hv.append(Vec(f.load()))
                return hv[0].shuffle(hv[1], list(range(8)))

        for kk in range_constexpr(KPW):
            rocdl.sched_barrier(0)
            fa, fb = inflight[0]
            inflight = inflight[1:]
            if const_expr(A_LDS):
                fa = a_frag(kk)
            if const_expr(BPERM):
                fb = perm(fb)
            if const_expr(APERM):
                fa = perm(fa)
            sa, sb = scales(kk)
            p = Vec(
                rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                    T.vec(4, T.f32),
                    [
                        fb,
                        fa,
                        Vec.filled(4, 0.0, fx.Float32),
                        0,
                        0,
                        0,
                        fx.Int32(0),
                        0,
                        fx.Int32(0),
                    ],
                )
            )
            sc = sa * sb
            acc = Vec.from_elements(
                [fx.fma(p[e], sc, acc[e]) for e in range_constexpr(4)], fx.Float32
            )
            if const_expr(kk + D < KPW):
                rocdl.sched_barrier(0)
                inflight.append(issue(kk + D))

        # Lane holds C[r, nb * 16 + 4 g + v], v = 0..3, of its wave's K range.
        out_dtype = argC.dtype
        if const_expr(MBLK):
            c_rsrc = rsrc_rows(argC, m0 * (N * 2), Mloc * (N * 2))
        else:
            c_rsrc = rsrc(argC, M * (N * 2))

        def store_c(vals):
            packed = Vec(vals).to(out_dtype).bitcast(fx.Int32)
            c_off = row_ok.select((r * N + nb * 16 + g * 4) * 2, OOB).ir_value()
            # Non-temporal C stores (aux 2), as the tile kernel's.
            rocdl.raw_ptr_buffer_store(
                packed.ir_value(),
                c_rsrc,
                c_off,
                soff0,
                aux=ir.IntegerAttr.get(ir.IntegerType.get_signless(32), 2),
            )

        copy128 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
        if const_expr(W > 1):
            red_ptr = lds_all.red.peek().ptr

            def red_view(w):
                return fx.make_view(
                    fx.add_offset(red_ptr, (w * 64 + lane) * 4), fx.make_layout(4, 1)
                )

            def red_sum():
                parts = []
                for w in range_constexpr(W):
                    rv = red_view(w)
                    rf = fx.make_fragment_like(rv)
                    fx.copy(copy128, rv, rf)
                    parts.append(Vec(rf.load()))
                tot = parts[0]
                for w in range_constexpr(1, W):
                    tot = tot + parts[w]
                return tot

            v = red_view(wave)
            frag = fx.make_fragment_like(v)
            frag.store(acc)
            fx.copy(copy128, frag, v)
            fx.barrier()
        if wave == 0:
            store_c(red_sum() if const_expr(W > 1) else acc)

        # 4 KiB-aligned kernel text (see the end of tile.py's gemm_body): an
        # s_endpgm no wave reaches, then the padding. Must stay the last thing
        # traced.
        rocdl.sched_barrier(0)
        _llvm.inline_asm(None, [], "s_endpgm\n.p2align 12", "", has_side_effects=True)

    value_attrs = {"llvm.passthrough": [["target-features", "-packed-fp32-ops"]]}

    @flyc.jit
    def launch_gemm(
        A: fx.Pointer,
        B: fx.Pointer,
        C: fx.Pointer,
        scaleA: fx.Pointer,
        scaleB: fx.Pointer,
        M: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        grid_x = n_tiles * ceildiv(M, 16) if const_expr(MBLK) else n_tiles
        gemm_kernel(A, B, scaleA, scaleB, C, M, value_attrs=value_attrs).launch(
            grid=(grid_x, 1, 1),
            block=(W * 64, 1, 1),
            stream=stream,
        )

    # The pointers and M preload into SGPRs at wave launch: no kernarg s_load
    # and lgkmcnt(0) round trip before the first B load.
    launch_gemm.compile_hints["llvm_options"] = {
        "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
        "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
    }
    return launch_gemm
