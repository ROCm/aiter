# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FP8 GEMM with register-resident A and a pipelined sweep over N tiles."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import Constexpr, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.rocdl.tdm_ops import tensor_wait
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.jit.utils.lds_capacity import get_lds_capacity_bytes
from aiter.ops.flydsl.kernels.gemm_common_gfx1250 import (
    flush_lds_store,
    get_flush_lds_size,
    make_lds_copy_ops,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
)

TILE_N = 128


@flyc.jit
def launch_n_sweep(
    arg_c: fx.Pointer,
    arg_a: fx.Pointer,
    arg_b: fx.Pointer,
    arg_sa: fx.Pointer,
    arg_sb: fx.Pointer,
    m: fx.Int32,
    stream: fx.Stream,
    n: Constexpr[int],
    tile_m: Constexpr[int],
    m_warp: Constexpr[int],
    sweep: Constexpr[int],
    full_m_tiles: Constexpr[bool],
    k: Constexpr[int] = 128,
    scale_mode: Constexpr[str] = "mx128",
):
    assert scale_mode in ("ptpc", "mx128")
    ptpc = scale_mode == "ptpc"
    assert k > 0 and k % 128 == 0
    # The MX128 scale views below describe a single 128-wide K group.
    assert ptpc or k == 128
    k_fragments = k // 128
    tile_n = TILE_N
    n_tiles = n // tile_n
    sweep = min(sweep, n_tiles)
    complete_strips = n_tiles % sweep == 0
    rotate_within_strip = ptpc and sweep == 32 and complete_strips
    defer_even_store = (
        ptpc and full_m_tiles and complete_strips and sweep > 16 and sweep % 2 == 0
    )
    n_groups = (n_tiles + sweep - 1) // sweep
    last_group_steps = n_tiles - (n_groups - 1) * sweep
    packed_scale = not ptpc and 4 <= n_tiles <= 128 and n_tiles % 4 == 0
    WM = tile_m // m_warp
    RM, RN = WM // 16, tile_n // 16
    NS = min(sweep, 2)
    C_PAD = 8
    block = 32 * m_warp
    A_LDS_ROW = k + 16
    STAGE_A = tile_m * A_LDS_ROW
    STAGE_B = tile_n * k
    C_LDS_ROW = tile_n + C_PAD
    # WM is a multiple of 16, so each BF16 output slot is 128B-aligned.
    STAGE_C = WM * C_LDS_ROW * 2
    C_OFF = NS * STAGE_B
    C_END = C_OFF + m_warp * NS * STAGE_C
    # Persisting CTAs reuse C LDS for A/SA after the prologue barrier.
    A_OFF = C_OFF if NS == 2 else C_END
    SA_OFF = A_OFF + STAGE_A
    FLUSH_OFF = max(C_END, SA_OFF + (0 if ptpc else tile_m))
    ARENA = FLUSH_OFF + get_flush_lds_size(m_warp)
    lds_cap = get_lds_capacity_bytes("gfx1250")
    if ARENA > lds_cap:
        raise RuntimeError(f"LDS: {ARENA} bytes requested, {lds_cap} available")
    W_A, W_SA, W_B = 0, 1 % m_warp, 2 % m_warp

    name = f"gemm_a8w8_n_sweep_{scale_mode}_k{k}_ps{sweep}"

    @flyc.kernel(name=name, known_block_size=[block, 1, 1])
    def kernel(
        arg_c: fx.Pointer,
        arg_a: fx.Pointer,
        arg_b: fx.Pointer,
        arg_sa: fx.Pointer,
        arg_sb: fx.Pointer,
        i32_m: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        bid_x, bid_y, _bz = fx.block_idx
        # The per-wave TDM descriptors need a scalar wave index. The ordinary
        # thread ID quotient is initially in a VGPR.
        wave = rocdl.readfirstlane(T.i32, tid >> 5)
        lane = tid & 31
        lane16 = lane & 15
        kgrp = lane >> 4
        blk_m = bid_x * tile_m
        row_w = blk_m + wave * WM  # first row of this wave
        if const_expr(full_m_tiles):
            a_rows = fx.Int32(tile_m)
            c_rows = fx.Int32(WM)
        else:
            a_rows = fx.min(i32_m - blk_m, fx.Int32(tile_m))
            c_rows = fx.min(i32_m - row_w, fx.Int32(WM))
        active_wave = c_rows > 0
        blk_m64 = fx.Int64(blk_m)
        lda64 = fx.Int64(k)
        ldc64 = fx.Int64(n)

        arena = fx.SharedAllocator(static=False)
        arena.allocate(ARENA)
        base = arena.base_ptr
        base_i = fx.Int64(fx.ptrtoint(base))
        cwave = fx.add_offset(base, C_OFF + wave * (NS * STAGE_C))

        def tensor_view(ptr, shape, stride):
            return fx.Tensor(fx.make_view(ptr, fx.make_layout(shape, stride)))

        lds_load_b128, _ = make_lds_copy_ops(128)
        gA_base = fx.recast_iter(fx.Int8, arg_a)
        gB_base = fx.recast_iter(fx.Int8, arg_b)
        gC_base = fx.recast_iter(
            fx.PointerType.get(fx.BFloat16.ir_type, arg_c.address_space), arg_c
        )

        def tdm_load(w, gview, tile, box_stride, stage, ptr, keep=(0, None)):
            atom, coord = fx.rocdl.cdna5.make_tiled_tdm_atom(
                fx.rocdl.TensorLoad(),
                gview,
                fx.make_layout(tile, box_stride),
                tile,
                num_warps=1,
            )
            blk = fx.zipped_divide(coord, tile)[None, keep]
            ts, tg = fx.rocdl.cdna5.tdm_partition(
                atom,
                0,
                fx.make_layout(1, 1),
                tensor_view(ptr, (tile, 1), (box_stride, stage)),
                blk,
            )
            if wave == w:
                fx.copy(atom, tg[None, fx.Int32(0)], ts[None, 0])

        def issue_a():
            gA = tensor_view(
                fx.add_offset(gA_base, blk_m64 * lda64), (a_rows, k), (lda64, 1)
            )
            tdm_load(
                W_A,
                gA,
                (tile_m, k),
                (A_LDS_ROW, 1),
                STAGE_A,
                fx.add_offset(base, A_OFF),
            )
            if const_expr(not ptpc):
                gSA = tensor_view(
                    fx.add_offset(arg_sa, blk_m64), (1, a_rows), (tile_m, 1)
                )
                tdm_load(
                    W_SA,
                    gSA,
                    (1, tile_m),
                    (tile_m, 1),
                    tile_m,
                    fx.add_offset(base, SA_OFF),
                    keep=(None, 0),
                )

        # Stagger M tiles within each 32-tile N strip.
        if const_expr(rotate_within_strip):
            strip_begin = (bid_x * 5) % sweep

        def n_tile(s):
            if const_expr(rotate_within_strip):
                step = strip_begin + s
                return bid_y * sweep + (step >= sweep).select(step - sweep, step)
            # Stagger the N strips of concurrent M tiles across the output.
            return (bid_y * sweep + bid_x * 5 + s) % n_tiles

        def issue_b(s, slot):
            # B is preshuffled in 16-row panels. One N tile is RN panels.
            panel = (RN * k_fragments, 128 * 16)
            stride = (128 * 16, 1)
            gB = tensor_view(
                fx.add_offset(gB_base, fx.Int64(n_tile(s)) * STAGE_B), panel, stride
            )
            tdm_load(
                W_B, gB, panel, stride, STAGE_B, fx.add_offset(base, slot * STAGE_B)
            )

        def c_ptr(slot):
            return fx.add_offset(cwave, slot * STAGE_C)

        def issue_store(s, slot):
            col = fx.Int64(n_tile(s)) * tile_n
            C_TILE = (WM, C_LDS_ROW)
            # Bound both dimensions: the last wave can be partial and the
            # padded columns in the LDS row never reach global memory.
            gtC = tensor_view(
                fx.add_offset(gC_base, fx.Int64(row_w) * ldc64 + col),
                (c_rows, tile_n),
                (ldc64, 1),
            )
            atomC, coordC = fx.rocdl.cdna5.make_tiled_tdm_atom(
                fx.rocdl.TensorStore(cache_modifier=9),  # Non-temporal output store.
                gtC,
                fx.make_layout(C_TILE, (C_LDS_ROW, 1)),
                C_TILE,
                num_warps=1,
            )
            blkC = fx.zipped_divide(coordC, C_TILE)[None, (0, None)]
            sC = tensor_view(
                fx.recast_iter(
                    fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Shared, 2),
                    c_ptr(slot),
                ),
                (C_TILE, 1),
                ((C_LDS_ROW, 1), WM * C_LDS_ROW),
            )
            tCs, tCg = fx.rocdl.cdna5.tdm_partition(
                atomC, 0, fx.make_layout(1, 1), sC, blkC
            )
            fx.copy(atomC, tCs[None, 0], tCg[None, 0])

        def pack_operand(chunks):
            low = chunks[0].shuffle(chunks[1], list(range(8)))
            high = chunks[2].shuffle(chunks[3], list(range(8)))
            fragment = fx.make_rmem_tensor(16, fx.Int32)
            fragment.store(low.shuffle(high, list(range(16))))
            return fragment

        def broadcast_scale(byte):
            w = byte.to(fx.Int32)
            # Replicate the E8M0 byte for WMMAScale with one byte permute.
            return fx.Int32(rocdl.perm_b32(w, w, 0))

        wrow = wave * WM

        def load_a(wm, ks):
            b0 = (
                base_i
                + A_OFF
                + fx.Int64((wrow + wm * 16 + lane16) * A_LDS_ROW + ks * 128 + kgrp * 16)
            )
            return pack_operand(
                [Vec(lds_load_b128(b0, 32 * j)) for j in range_constexpr(4)]
            )

        def load_sa(wm):
            byte = fx.Uint8(fx.ptr_load(base + (SA_OFF + wrow + wm * 16 + lane16)))
            return broadcast_scale(byte)

        def load_b(slot, wn, ks):
            b0 = base_i + fx.Int64(
                slot * STAGE_B + wn * k * 16 + ks * 2048 + kgrp * 256 + lane16 * 16
            )
            return pack_operand(
                [Vec(lds_load_b128(b0, 512 * j)) for j in range_constexpr(4)]
            )

        def load_sb(idx):
            if const_expr(packed_scale):
                # Each lane holds a dword of the scale table. readlane selects
                # the dword using the wave-uniform N tile index.
                word = fx.Int32(rocdl.readlane(T.i32, packed_sb, idx >> 2))
                return broadcast_scale(fx.Uint8(word >> ((idx & 3) * 8)))
            return broadcast_scale(fx.Uint8(fx.ptr_load(arg_sb + idx)))

        if const_expr(ptpc):
            sa_ptr = fx.recast_iter(
                fx.PointerType.get(fx.Float32.ir_type, arg_sa.address_space), arg_sa
            )
            sb_ptr = fx.recast_iter(
                fx.PointerType.get(fx.Float32.ir_type, arg_sb.address_space), arg_sb
            )
            sb_view = tensor_view(sb_ptr, n, 1)
            sb_buf = fx.rocdl.make_buffer_tensor(
                sb_view, max_size=False, num_records_bytes=n * 4
            )
            sb_lay = fx.make_layout(4, 1)
            sb_tiles = fx.logical_divide(sb_buf, sb_lay)
            sb_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Float32)
            wmma_atom = fx.make_mma_atom(
                fx.rocdl.WMMA(16, 16, 128, fx.Float8E4M3FN, fx.Float32)
            )
        else:
            wmma_atom = fx.make_mma_atom(
                fx.rocdl.WMMAScale(
                    16, 16, k, fx.Float8E4M3FN, fx.Float8E4M3FN, fx.Float32
                )
            )

        def load_channels(idx):
            reg = fx.make_rmem_tensor(sb_lay, fx.Float32)
            fx.copy_atom_call(sb_atom, fx.slice(sb_tiles, (None, idx)), reg)
            return reg.load()

        def retire_c(s, slot):
            rocdl.s_wait_dscnt(0)
            flush_lds_store(fx.Int32(fx.ptrtoint(base)) + FLUSH_OFF + wave * 4)
            issue_store(s, slot)

        def compute(s, slot, a_ops, sa):
            cbase = c_ptr(slot)
            accumulators = []
            if const_expr(ptpc):
                col4 = n_tile(s) * (tile_n // 4) + kgrp * 2
                for wn in range_constexpr(RN):
                    if const_expr(defer_even_store and slot == 1 and wn == RN - 2):
                        # This wave owns both C slots. Submit slot 0 before the
                        # final two column fragments of the odd tile.
                        retire_c(s - 1, 0)
                    c_regs = [
                        fx.make_rmem_tensor(8, fx.Float32) for wm in range_constexpr(RM)
                    ]
                    for c in c_regs:
                        c.store(fx.full(8, 0.0, fx.Float32))
                    for ks in range_constexpr(k_fragments):
                        b_op = load_b(slot, wn, ks)
                        for wm in range_constexpr(RM):
                            c = c_regs[wm]
                            fx.gemm(wmma_atom, c, b_op, a_ops[wm * k_fragments + ks], c)
                    sb = load_channels(col4 + wn * 4).shuffle(
                        load_channels(col4 + wn * 4 + 1), list(range(8))
                    )
                    for wm in range_constexpr(RM):
                        accumulators.append((wm, wn, c_regs[wm].load() * sb * sa[wm]))
            else:
                sb = load_sb(n_tile(s))

                for wn in range_constexpr(RN):
                    b_op = load_b(slot, wn, 0)
                    for wm in range_constexpr(RM):
                        c = fx.make_rmem_tensor(8, fx.Float32)
                        c.store(fx.full(8, 0.0, fx.Float32))
                        fx.gemm(
                            wmma_atom, c, b_op, a_ops[wm], c, scale_a=sb, scale_b=sa[wm]
                        )
                        accumulators.append((wm, wn, c.load()))
            # Drain older C stores before reusing this slot. A next-B load or
            # the store from the other C slot can remain outstanding.
            if const_expr(NS == 2):
                tensor_wait(1)
            for wm, wn, c in accumulators:
                h = Vec(c).to(fx.BFloat16)
                fx.ptr_store(
                    h.bitcast(fx.Int8),
                    cbase + ((wm * 16 + lane16) * C_LDS_ROW + wn * 16 + kgrp * 8) * 2,
                )

        def sweep_step(s, slot, last):
            if const_expr(not last):
                issue_b(s + 1, (slot + 1) % NS)
            compute(s, slot, a_ops, sa)
            if const_expr(defer_even_store):
                if const_expr(slot == 0):
                    # Finish all B reads before releasing its LDS slot. The
                    # loader has issued the odd B load and no newer C store.
                    rocdl.s_wait_dscnt(0)
                    if wave == W_B:
                        tensor_wait(0)
                    gpu.barrier()
                else:
                    retire_c(s, slot)
                    if const_expr(not last):
                        # The next B load precedes both C stores in this wave.
                        # retire_c also drains all LDS reads before the barrier.
                        if wave == W_B:
                            tensor_wait(2)
                        gpu.barrier()
            else:
                if const_expr(full_m_tiles):
                    retire_c(s, slot)
                else:
                    if active_wave:
                        retire_c(s, slot)
                if const_expr(not last):
                    if wave == W_B:
                        # B was issued before C. An active loader can leave its
                        # newest C store pending when handing B to the workgroup.
                        if const_expr(full_m_tiles):
                            tensor_wait(1)
                        else:
                            if active_wave:
                                tensor_wait(1)
                            else:
                                # An inactive B-loader wave queued no C store.
                                tensor_wait(0)
                    # Even waves outside the logical M tile consume LDS B.
                    if const_expr(not full_m_tiles):
                        rocdl.s_wait_dscnt(0)
                    # Make the next B tile visible and release the current B slot.
                    gpu.barrier()

        def run_strip(steps):
            groups = (steps - 1) // NS
            for group in range(fx.Int32(groups)):
                for j in range_constexpr(NS):
                    sweep_step(group * NS + j, j, False)
            for j in range_constexpr(groups * NS, steps):
                sweep_step(j, j % NS, j == steps - 1)

        # A group of four scales forms one aligned dword per lane. Other
        # widths read individual bytes so the table never needs padding.
        packed_sb = fx.Int32(0)
        if const_expr(packed_scale):
            packed_sb = fx.Int32(
                fx.ptr_load(arg_sb + (lane % (n_tiles // 4)) * 4, result_type=T.i32)
            )
        issue_a()
        issue_b(0, 0)
        tensor_wait(0)
        gpu.barrier()
        a_ops = [
            load_a(wm, ks)
            for wm in range_constexpr(RM)
            for ks in range_constexpr(k_fragments)
        ]
        if const_expr(ptpc):
            sa = []
            for wm in range_constexpr(RM):
                row = row_w + wm * 16 + lane16
                if const_expr(not full_m_tiles):
                    # The bounded C store discards rows outside the last tile.
                    row = fx.min(row, i32_m - 1)
                sa.append(Vec.from_elements([fx.ptr_load(sa_ptr + row)] * 8))
        else:
            sa = [load_sa(wm) for wm in range_constexpr(RM)]
        if const_expr(NS == 2):
            rocdl.s_wait_dscnt(0)
            gpu.barrier()
        if const_expr(last_group_steps == sweep):
            run_strip(sweep)
        else:
            if bid_y == n_groups - 1:
                run_strip(last_group_steps)
            else:
                run_strip(sweep)
        tensor_wait(0)

    kernel(arg_c, arg_a, arg_b, arg_sa, arg_sb, m).launch(
        grid=((m - 1) // tile_m + 1, n_groups, 1),
        block=(block, 1, 1),
        stream=stream,
    )


launch_n_sweep.compile_hints["llvm_options"] = {
    "amdgpu-expert-scheduling-mode": True,
    "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
    "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
}
