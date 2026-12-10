# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx950 FP8 / INT8 per-token / per-channel GEMM (gemm_a8w8, gemm_a8w8_bpreshuffle) for small and medium M: one
wave per workgroup, no LDS shared between waves.

    C[m, n] = ScaleA[m] * ScaleB[n] * sum_k A[m, k] * B[n, k]

A is ``[M, K]`` row-major. B is ``[N, K]`` row-major, or ``aiter.shuffle_weight(B, layout=(16, 16))`` with
``preshuffle_b`` (FP8 only). A workgroup is one wave over ``RT`` 16-row tiles and ``NI`` 16-column tiles, and
neither operand is staged in LDS: lane (q, r) reads 16 bytes of row r of its tile for K ``[16 q, +16)`` and for K
``[64 + 16 q, +16)`` of a 128-K step straight from global memory, for A and for B (a preshuffled B tile's 64-K block
is one contiguous 1 KB read). FP8: the two reads are one 8-VGPR operand of ``v_mfma_f32_16x16x128_f8f6f4``.
``int8``: each read is the operand of one ``v_mfma_i32_16x16x64_i8``, and the i32 sums are converted once, at the
store. Both operands use the same K order inside a step, so the dot product is unchanged. The scales (fp32, or of
the output's 16-bit type: ``s16``) are read under the last step's MFMAs and multiply the accumulators once, at the
store. This is ``gemm_a8w8_blockscale_1wave.py`` without the per-step scale FMAs.

The loads of ``LA`` steps are in flight ahead of the MFMAs, in a ring of ``LA + 1`` register slots. Long K runs as a
runtime loop over whole rings; the steps whose refill would pass K are emitted at trace time without it. Rows past M
and B rows past N read zeros through the buffer bound, and stores past M fall outside the output's bound; a column
group past N is masked at the store, so N needs only whole 4-column groups.

``stage`` (long K) keeps the operands' layout in the MFMAs and changes how they arrive: the tiles of a step are
copied from global memory to a wave-private LDS ring with row-contiguous lanes and read from there (see
``compile_gemm_a8w8_1wave``).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.kernels_common import ceildiv

NT_CACHE_MOD = 2  # non-temporal loads, for an operand the whole grid reads once
# VGPRs held at once before the register allocator starts parking 8-VGPR operands (see qkv_chain_cooperative.py)
VGPR_BUDGET = 192
LA_MAX = 8
# ``stage``: bytes of one operand tile of a 128-K step in LDS (16 rows x 128 B), the LDS of a CU, and the
# workgroups a CU runs at once on a grid of many rounds: the ring's LDS is what sets that number (a ring of a
# quarter of the CU's LDS was 5 % slower there on the 64x64, 32x64 and 16x64 tiles, a ring that leaves room for
# two workgroups 9 % slower overall). A CU ran four workgroups with rings of a fifth of its LDS, not five.
STAGE_TILE = 16 * 128
CU_LDS = 160 * 1024
STAGE_PER_CU = 3
STAGE_PER_CU_MAX = 4
STAGE_LA_MAX = 7  # 8 ring slots (a ninth did not pay on the 16x16 tile, the only one whose LDS has room for it)
# Loads in flight the ring aims at: the tiles ran best with 36-48 (32 on the 64x64 tile 3-10 % slower at up to two
# workgroups per CU; 48 on the 32x64 and 32x32 tiles 2-2.5 %, 54-60 on the 16x64 and 16x128 tiles up to 3.5 %)
STAGE_LOADS = 40


def default_lookahead(RT: int, NI: int) -> int:
    """Steps in flight ahead of the MFMAs: as many as fit next to the accumulators, the step in use and the
    per-tile offset vectors."""
    free = VGPR_BUDGET - 4 * RT * NI - 2 * (RT + NI) - 4
    return max(1, min(LA_MAX, free // (8 * (RT + NI)) - 1))


def staged_lookahead(RT: int, NI: int, per_cu: int = STAGE_PER_CU) -> int:
    """Steps in flight ahead of the MFMAs with ``stage`` when a CU is to run ``per_cu`` workgroups at once: as
    many as the workgroup's share of the CU's LDS holds next to the step whose operands are being read, no more
    than come nearest to ``STAGE_LOADS`` loads in flight, and at least two unless the CU is to run more
    workgroups than ``STAGE_PER_CU`` (with one, a step's copies have only the MFMAs of the step before to arrive
    under: 0.71 with B and A out of cache on the 16x128 tile; four workgroups on a CU are bound by the CU's
    loads, not by their own lead).
    """
    tiles = RT + NI
    la = CU_LDS // per_cu // (tiles * STAGE_TILE) - 1
    la = min(la, (STAGE_LOADS + tiles) // (2 * tiles), STAGE_LA_MAX)
    return max(2 if per_cu <= STAGE_PER_CU else 1, la)


def kernel_name(
    RT,
    NI,
    LA,
    N,
    K,
    out_bf16,
    w_nt,
    a_nt,
    int8=False,
    big_out=False,
    s16=False,
    preshuffle_b=False,
    fence=False,
    stage=False,
):
    family = "gemm_a8w8_ptpc_1w" if preshuffle_b else "gemm_a8w8_1w"
    return (
        f"{family}_{16 * RT}x{16 * NI}_la{LA}_n{N}_k{K}_{'bf16' if out_bf16 else 'f16'}"
        + ("_nt" if w_nt else "")
        + ("_ant" if a_nt else "")
        + ("_i8" if int8 else "")
        + ("_bo" if big_out else "")
        + ("_s16" if s16 else "")
        + ("_fn" if fence else "")
        + ("_st" if stage else "")
    )


def compile_gemm_a8w8_1wave(
    *,
    RT: int,
    NI: int,
    N: int,
    K: int,
    out_bf16: bool = True,
    w_nt: bool = False,
    a_nt: bool = False,
    LA: int | None = None,
    int8: bool = False,
    big_out: bool = False,
    s16: bool = False,
    preshuffle_b: bool = False,
    fence: bool = False,
    stage: bool = False,
):
    """Launcher of the ``16 RT x 16 NI`` tile for one (N, K). Grid = ``ceil(N / (16 NI)) x ceil(M / (16 RT))``
    one-wave workgroups; the launch takes device addresses (a tensor argument ends the kernarg preload).
    ``int8``: A and B are signed INT8, else FP8. ``big_out``: C may pass 2 GiB (32-bit buffer offsets): a
    workgroup then stores through a descriptor of its own rows. ``s16``: the scales have the output's 16-bit
    type, not fp32. ``preshuffle_b``: B is in the ``shuffle_weight`` (16, 16) layout. ``fence``: a scheduling
    barrier after the loads of each step and after its MFMAs, so the loads stay ``LA`` steps ahead of the MFMAs
    that read them (for a grid the wrapper judges small enough).
    ``stage`` (row-major B only): the operands pass through LDS. A 64-lane load in the MFMA layout takes 16 bytes
    of 16 different rows per quarter of the wave, four cache lines apart inside a row; staged, each operand tile
    of a step is two loads straight to LDS whose 8 adjacent lanes are the 128 bytes of one row, and the wave reads
    its MFMA operands from LDS (wave-private, no barrier). ``LA`` is then the steps in flight in a ring of
    ``LA + 1`` LDS slots, and one step is held in registers.
    """
    if K % 128 or K <= 0:
        raise ValueError("a8w8 1-wave: need K % 128 == 0")
    if N % (16 if preshuffle_b else 4) or N <= 0:
        raise ValueError("a8w8 1-wave: need N % 16 == 0 (preshuffled B) or N % 4 == 0")
    if preshuffle_b and int8:
        raise ValueError("a8w8 1-wave: a preshuffled B is FP8")
    if preshuffle_b and stage:
        raise ValueError("a8w8 1-wave: stage loads a row-major B")
    if N * K >= 2**31:
        raise ValueError("a8w8 1-wave: need N * K < 2**31")
    if LA is None:
        LA = staged_lookahead(RT, NI) if stage else default_lookahead(RT, NI)
    SW = K // 128  # 128-K steps
    fence = fence and SW > LA  # a K with no step to keep in flight has nothing to fence
    TILES = RT * NI
    U = LA + 1  # slots of the ring
    NBG = ceildiv(N, 16 * NI)
    n_tail = N % (16 * NI) != 0
    # B is read once when the grid has one m-block, A when it has one column block
    w_kw = {"cache_modifier": NT_CACHE_MOD} if w_nt else {}
    a_kw = {"cache_modifier": NT_CACHE_MOD} if a_nt else {}
    # B: bytes between two steps, and between the two 64-K halves of a step
    w_step, w_half = (2048, 1024) if preshuffle_b else (128, 64)
    name = kernel_name(
        RT,
        NI,
        LA,
        N,
        K,
        out_bf16,
        w_nt,
        a_nt,
        int8,
        big_out,
        s16,
        preshuffle_b,
        fence,
        stage,
    )
    s_bytes = 2 if s16 else 4
    s_fx = (fx.BFloat16 if out_bf16 else fx.Float16) if s16 else fx.Float32
    SLOT = NI + RT  # values of a slot
    if stage:
        if (LA - 1) * 2 * SLOT > 63:
            raise ValueError("a8w8 1-wave: stage keeps at most 63 loads in flight")

        # One field per ring slot: the compiler holds an LDS read only behind the copies into the read's own
        # field, so the later steps stay in flight across it.
        @fx.struct
        class Ring:
            __annotations__ = {
                f"slot{u}": fx.Array[fx.Int8, SLOT * STAGE_TILE, 16] for u in range(U)
            }

    @flyc.kernel(name=name, known_block_size=[64, 1, 1])
    def kernel(
        i32_m: fx.Int32,
        arg_a: fx.Int64,
        arg_w: fx.Int64,
        arg_sa: fx.Int64,
        arg_sw: fx.Int64,
        arg_out: fx.Int64,
    ):
        lane = fx.thread_idx.x
        nb, mb = fx.block_idx.x, fx.block_idx.y
        l16, q16 = lane % 16, lane // 16

        a_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_a, num_records_bytes=i32_m * K
        )
        w_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_w, num_records_bytes=N * K
        )
        sa_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_sa, num_records_bytes=i32_m * s_bytes
        )
        sw_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_sw, num_records_bytes=N * s_bytes
        )
        if const_expr(not big_out):
            out_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_out, num_records_bytes=i32_m * (N * 2)
            )
        n16 = [nb * NI + ni for ni in range_constexpr(NI)]
        rows = [(mb * RT + rt) * 16 + l16 for rt in range_constexpr(RT)]
        out_rows = rows
        if const_expr(big_out):
            row0 = mb * (16 * RT)
            left = i32_m - row0
            out_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_out + fx.Int64(row0) * (N * 2),
                num_records_bytes=(left < 16 * RT).select(left, fx.Int32(16 * RT))
                * (N * 2),
            )
            out_rows = [rt * 16 + l16 for rt in range_constexpr(RT)]

        # dword offsets of a lane's 16 bytes in step 0: row r of a tile, of A and of B alike. A B row past N
        # reads zeros through the buffer bound.
        if const_expr(preshuffle_b):
            w_dw = [
                n16[ni] * (4 * K) + q16 * 64 + l16 * 4 for ni in range_constexpr(NI)
            ]
        else:
            w_dw = [
                (n16[ni] * 16 + l16) * (K // 4) + q16 * 4 for ni in range_constexpr(NI)
            ]
        a_dw = [rows[rt] * (K // 4) + q16 * 4 for rt in range_constexpr(RT)]

        def load_pair(rsrc, dw, off, half, kw):
            h0 = Vec(
                buffer_ops.buffer_load(
                    rsrc, dw, vec_width=4, dtype=fx.Int32, soffset_bytes=off, **kw
                )
            )
            h1 = Vec(
                buffer_ops.buffer_load(
                    rsrc,
                    dw,
                    vec_width=4,
                    dtype=fx.Int32,
                    soffset_bytes=off + half,
                    **kw,
                )
            )
            return Vec.from_elements(
                [h0[i] for i in range(4)] + [h1[i] for i in range(4)], fx.Int32
            )

        def load_step(s):
            """Operands of step ``s`` (a trace-time int or an i32): NI B operands, then RT A operands."""
            w = [
                load_pair(w_rsrc, w_dw[ni], s * w_step, w_half, w_kw)
                for ni in range_constexpr(NI)
            ]
            a = [
                load_pair(a_rsrc, a_dw[rt], s * 128, 64, a_kw)
                for rt in range_constexpr(RT)
            ]
            return w + a

        def half(v, h):
            return Vec.from_elements([v[4 * h + i] for i in range(4)], fx.Int32)

        def compute_step(slot, acc):
            w, a = slot[:NI], slot[NI:]
            if const_expr(int8):
                # one v_mfma_i32_16x16x64_i8 per 64-K half
                for h in range_constexpr(2):
                    for rt in range_constexpr(RT):
                        for ni in range_constexpr(NI):
                            # FlyDSL 0.5.5 has the generated op only: no list wrapper, no K64 INT8 MMA atom
                            acc[rt * NI + ni] = rocdl.mfma_i32_16x16x64_i8(
                                T.vec(4, T.i32),
                                fx.as_ir_value(half(w[ni], h)),
                                fx.as_ir_value(half(a[rt], h)),
                                fx.as_ir_value(acc[rt * NI + ni]),
                                0,
                                0,
                                ir.Attribute.parse("#rocdl.mfma_perm_b<none>"),
                            ).result
                return
            for rt in range_constexpr(RT):
                for ni in range_constexpr(NI):
                    # scale operands 0: selects the unscaled v_mfma_f32_16x16x128_f8f6f4
                    acc[rt * NI + ni] = rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                        T.vec(4, T.f32),
                        [
                            w[ni],
                            a[rt],
                            acc[rt * NI + ni],
                            0,
                            0,
                            0,
                            fx.Int32(0),
                            0,
                            fx.Int32(0),
                        ],
                    )

        if const_expr(stage):
            ring = fx.SharedAllocator().allocate(Ring).peek()
            lds_i8 = fx.PointerType.get(fx.Int8.ir_type, fx.AddressSpace.Shared, 512)
            slot_ptr = [
                fx.recast_iter(lds_i8, getattr(ring, f"slot{u}").ptr)
                for u in range_constexpr(U)
            ]
            # A copy to LDS puts lane l at 16 l: 8 rows of 128 bytes per copy, two copies per tile. The 16-byte
            # column a lane takes is XOR-swizzled by its row pair (as in gemm_a8w8_rowmajor_8wave.py), so the
            # MFMA-layout read below (16 rows at one column) spreads over the LDS banks.
            st_row = [h * 8 + lane // 8 for h in range_constexpr(2)]
            st_col = [((lane % 8) ^ (st_row[h] // 2)) * 16 for h in range_constexpr(2)]
            w_st = [
                [(n16[ni] * 16 + st_row[h]) * K + st_col[h] for h in range_constexpr(2)]
                for ni in range_constexpr(NI)
            ]
            a_st = [
                [
                    ((mb * RT + rt) * 16 + st_row[h]) * K + st_col[h]
                    for h in range_constexpr(2)
                ]
                for rt in range_constexpr(RT)
            ]
            rd_off = [
                l16 * 128 + (((q16 + 4 * h) ^ (l16 // 2)) * 16)
                for h in range_constexpr(2)
            ]

            def stage_step(s, u):
                """Copy the operands of step ``s`` (a trace-time int or an i32) into ring slot ``u``."""
                for o in range_constexpr(SLOT):
                    rsrc, off, kw = (
                        (w_rsrc, w_st[o], w_kw)
                        if o < NI
                        else (a_rsrc, a_st[o - NI], a_kw)
                    )
                    for h in range_constexpr(2):
                        dst = fx.to_llvm_ptr(
                            fx.add_offset(
                                slot_ptr[u], fx.Int32(o * STAGE_TILE + h * 1024)
                            )
                        )
                        # The copy atoms (fx.rocdl.BufferCopyLDS128b) read a buffer tensor; this kernel's
                        # operands are device addresses behind descriptors of its own (the bound is M's).
                        rocdl.raw_ptr_buffer_load_lds(
                            rsrc,
                            dst,
                            16,
                            off[h],
                            fx.Int32(s * 128),
                            0,
                            kw.get("cache_modifier", 0),
                        )

            def read_step(u, newer):
                """Operands of the step in ring slot ``u``, once all but the ``newer`` copies issued after
                its own have landed."""
                # No stable API emits a partial s_waitcnt vmcnt(n) (as in gemm_a8w8_rowmajor_8wave.py)
                _llvm.inline_asm(
                    res=None,
                    operands_=[],
                    asm_string=f"s_waitcnt vmcnt({newer})",
                    constraints="",
                    has_side_effects=True,
                )
                vals = []
                for o in range_constexpr(SLOT):
                    hs = []
                    for h in range_constexpr(2):
                        ptr = fx.add_offset(
                            slot_ptr[u],
                            fx.make_int_tuple(rd_off[h] + o * STAGE_TILE),
                        )
                        view = fx.make_view(
                            fx.recast_iter(fx.Uint8, ptr), fx.make_layout(16, 1)
                        )
                        hs.append(Vec(view.load().bitcast(fx.Int32)))
                    vals.append(
                        Vec.from_elements(
                            [hs[0][i] for i in range(4)] + [hs[1][i] for i in range(4)],
                            fx.Int32,
                        )
                    )
                return vals

        # ---- state: accumulators and a ring of U = LA + 1 slots ----
        # Step s uses slot s % U. Before it is computed, the slot of step s - 1 (dead by then) is refilled with step
        # s + LA: LA steps are in flight, and a slot's next value is defined after its last use, so the runtime
        # loop's carried slots need no register copies at the back edge.
        if const_expr(int8):
            acc = [Vec.filled(4, 0, fx.Int32) for _ in range_constexpr(TILES)]
        else:
            acc = [Vec.filled(4, 0.0, fx.Float32) for _ in range_constexpr(TILES)]
        slots = [None] * U
        if const_expr(stage):
            # Step s lives in LDS slot s % U until it is read into registers, one step ahead of its MFMAs; the
            # slot of step s - 1 is refilled with step s + LA while step s is computed.
            P = 2 * SLOT  # copies of a step
            for s in range_constexpr(min(LA, SW)):
                stage_step(s, s)
                if const_expr(fence):
                    rocdl.sched_barrier(0)
            cur = read_step(0, P * (min(LA, SW) - 1))
        for s in range_constexpr(0 if stage else min(LA, SW)):
            slots[s] = load_step(s)
            if const_expr(fence):
                rocdl.sched_barrier(0)

        CARRY = 1 if stage else LA  # register slots a loop trip hands to the next

        def pack(acc, slots):
            flat = list(acc)
            for sl in slots[:CARRY]:
                flat += sl
            return [fx.as_ir_value(v) for v in flat]

        def unpack(st):
            acc = [Vec(v) for v in st[:TILES]]
            slots = [
                [Vec(v) for v in st[TILES + i * SLOT : TILES + (i + 1) * SLOT]]
                for i in range_constexpr(CARRY)
            ]
            return acc, slots + [None]

        # runtime loop over whole rings while every refill is inside K: trip c refills steps c U + LA .. c U + LA + U - 1
        LOOP = (SW - LA) // U
        if const_expr(LOOP < 2):
            LOOP = 0
        if const_expr(LOOP and stage):
            init = [fx.as_ir_value(fx.Int32(0))] + pack(acc, [cur])
            for _i, st in range(0, LOOP, 1, init=init):
                base = fx.Int32(st[0])
                acc, slots = unpack(st[1:])
                cur = slots[0]
                for j in range_constexpr(U):
                    stage_step(base + (j + LA), (j + LA) % U)
                    if const_expr(fence):
                        rocdl.sched_barrier(0)
                    compute_step(cur, acc)
                    if const_expr(fence):
                        rocdl.sched_barrier(0)
                    cur = read_step((j + 1) % U, P * (LA - 1))
                results = yield [fx.as_ir_value(base + U)] + pack(acc, [cur])
            acc, slots = unpack(results[1:])
            cur = slots[0]
        if const_expr(LOOP and not stage):
            init = [fx.as_ir_value(fx.Int32(0))] + pack(acc, slots)
            for _i, st in range(0, LOOP, 1, init=init):
                base = fx.Int32(st[0])
                acc, slots = unpack(st[1:])
                for j in range_constexpr(U):
                    slots[(j + LA) % U] = load_step(base + (j + LA))
                    if const_expr(fence):
                        # the scheduler would sink the lookahead loads next to the MFMAs that read them
                        rocdl.sched_barrier(0)
                    compute_step(slots[j], acc)
                    if const_expr(fence):
                        rocdl.sched_barrier(0)
                results = yield [fx.as_ir_value(base + U)] + pack(acc, slots)
            acc, slots = unpack(results[1:])
        cols = [n16[ni] * 16 + q16 * 4 for ni in range_constexpr(NI)]

        def load_scales():
            sa = [
                buffer_ops.buffer_load(sa_rsrc, rows[rt], vec_width=1, dtype=s_fx)
                for rt in range_constexpr(RT)
            ]
            sw = [
                Vec(buffer_ops.buffer_load(sw_rsrc, cols[ni], vec_width=4, dtype=s_fx))
                for ni in range_constexpr(NI)
            ]
            if const_expr(s16):
                sa = [s_fx(v).to(fx.Float32) for v in sa]
                sw = [v.to(fx.Float32) for v in sw]
            else:
                sa = [fx.Float32(v) for v in sa]
            return sa, sw

        for s in range_constexpr(LOOP * U if stage else SW, SW):
            if const_expr(s + LA < SW):
                stage_step(s + LA, (s + LA) % U)
                if const_expr(fence):
                    rocdl.sched_barrier(0)
            if const_expr(s == SW - 1):
                # the scales arrive under the last step's MFMAs
                sa, sw = load_scales()
            compute_step(cur, acc)
            if const_expr(s < SW - 1):
                if const_expr(fence):
                    rocdl.sched_barrier(0)
                cur = read_step((s + 1) % U, P * (min(s + LA, SW - 1) - (s + 1)))
        for s in range_constexpr(SW if stage else LOOP * U, SW):
            if const_expr(s + LA < SW):
                slots[(s + LA) % U] = load_step(s + LA)
                if const_expr(fence):
                    rocdl.sched_barrier(0)
            if const_expr(s == SW - 1):
                # the scales arrive under the last step's MFMAs
                sa, sw = load_scales()
            compute_step(slots[s % U], acc)
            if const_expr(fence and s < SW - 1):
                rocdl.sched_barrier(0)

        # ---- scale and store: lane (q, r) holds C[row r, columns 4 q .. 4 q + 3] of each tile ----
        for ni in range_constexpr(NI):
            for rt in range_constexpr(RT):
                c = Vec(acc[rt * NI + ni])
                if const_expr(int8):
                    c = c.to(fx.Float32)
                v = Vec.from_elements(
                    [c[e] * (sa[rt] * sw[ni][e]) for e in range(4)], fx.Float32
                )
                if const_expr(out_bf16):
                    packed = Vec.from_elements(
                        [
                            fx.Int32(rocdl.cvt_pk_bf16_f32(v[0], v[1])),
                            fx.Int32(rocdl.cvt_pk_bf16_f32(v[2], v[3])),
                        ],
                        fx.Int32,
                    )
                else:
                    packed = v.to(fx.Float16).bitcast(fx.Int32)
                buffer_ops.buffer_store(
                    packed,
                    out_rsrc,
                    (out_rows[rt] * N + cols[ni]) * 2,
                    offset_is_bytes=True,
                    mask=(cols[ni] < N) if n_tail else None,
                )

    @flyc.jit
    def launch(
        arg_a: fx.Int64,
        arg_w: fx.Int64,
        arg_sa: fx.Int64,
        arg_sw: fx.Int64,
        arg_out: fx.Int64,
        i32_m: fx.Int32,
        n_mb: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(i32_m, arg_a, arg_w, arg_sa, arg_sw, arg_out).launch(
            grid=(NBG, fx.Int64(n_mb), 1), block=(64, 1, 1), stream=stream
        )

    launch.kernel_name = name
    launch.compile_hints = {
        "opt_level": 2,
        "llvm_options": {
            "amdgpu-kernarg-preload": True,
            "amdgpu-kernarg-preload-count": 16,
        },
    }
    return launch
