# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx942 four-wave A8W4 Down for MoE prefill: FP8 activations x MXFP4 weights, one sorted block of BM routes by
the hidden dimension (1/NSPLIT of it) per workgroup, 64 hidden columns at a time.

Source: the default prefill Down kernel of ``gemm2.py`` with MXFP4 weights. The compute stage of a block, its
priority and its MFMA / VALU / VMEM interleave follow ``gemm2_8x1`` (``priority``, ``schedule_pack``).

Tile: the workgroup gathers its block's BM x K FP8 activation rows A (by sorted id) into LDS, in one pass, or in two
of whole 64-K blocks for K > 512 when the tile exceeds 32 KiB (K = 576: 5 + 4 blocks, 20 KiB instead of 36, so that
two workgroups fit per CU), and reads them into registers once (``frag_act``, the MMA's B operand, resident to the
end); the LDS then holds the output double buffer C[2] (bm x 64 BF16 each). The workgroup walks its part of the
hidden dimension in 64-column blocks n; wave w reads columns 16w .. 16w+15 of each block in the ``common_a8w4``
layout into one of two register slots (per lane KB = K/64 weight dwordx2 W(n, kb), KQ delta dwords D(n, q), one
dwordx4 of channel factors S(n)), decodes them to FP8 (``frag_w``, the A operand) and runs MFMA 16x16x32 FP8 into its
C fragment acc(n) (bm/16 tiles of 4 f32 per lane; two fragments, ``fragC[n % 2]``). Epilogue of a block: x channel
factor, x row scale (activation scale x routing weight, one VGPR per 16-row tile), RNE to BF16, through C[n % 2] to
the block's rows by sorted position (``sorted_sum`` adds a token's routes). Each workgroup also stores the sorted
row of every valid route of its block into ``loc`` [M, LOC_TOPK] (the sort's own inverse output costs more). When
row BM/2 of the block is padding the body runs on bm = BM/2 rows (a second specialization of the same schedule).
Packed FP32 VALU ops are disabled (``-packed-fp32-ops``, as in ``gemm2_8x1``): a v_pk_* op never issues beside an
MFMA (thread trace at K = 192: 0 of 169 140; with them the schedule below is 4% slower there), and the row scale takes
one VGPR per tile instead of a C fragment.

Schedule: grid (NSPLIT, sorted blocks): NSPLIT > 1 splits the hidden dimension over NSPLIT workgroups per sorted
block (each gathers the block's activations again), so few sorted blocks still fill the machine. XCD_CHUNK > 0: a
1-D grid ordered as in ``a8w4_gemm1`` (chunks of XCD_CHUNK consecutive sorted blocks, all their parts, dealt to the
XCDs in turn, so that blocks of one expert share its weights in L2).

K step: the compute stage of block n (weights in slot s = n % 2, s_setprio 3) is KB steps, each fenced by
sched_barrier, plus a head and a tail; sched_group_barrier issues each MFMA of a step, then one of the step's loads
(while any is left), late: in step WRITE_AT the LDS writes of the BF16 tile after the first MFMAs, then the MFMA's
share of the step's VALU::

    step   MFMA (bm/8)              VALU                                     VMEM -> slot 1 - s     LDS write
    head   -                        decode W(n, 0)                           -                      -
    k      acc(n) += W(n, k) A(k)   decode W(n, k+1); late: tiles EPI_AT[k]  LOAD_AT[k] of n+1      late, k = WRITE_AT:
                                    of the epilogue of acc(n-1)                                     acc(n-1) -> C[1-s]
    tail   -                        acc(n) x S(n)                            -                      -

then (s_setprio 0) without late epilogue the epilogue of acc(n) -> C[s]; s_barrier; store stage: C -> routes of
block n-1 (late) or n (ds_read_b128 + buffer_store_dwordx4 with the cache policy bits ``OUT_AUX``). Prologue: gather
A, all loads of block 0. Late epilogue (K >= 512, 10-12% faster there than right after the block): acc(n-1) lives one
block longer (+15-21 VGPRs); at K = 256 that costs a wave per SIMD (4 -> 3), at K = 320 it measured 1-1.5% slower and
at K = 192 the same, so smaller K keep the epilogue right after the block.

Naming: n = 64-column block of the hidden dimension (n0: the part's first), k / kb = 64-K step / block, s = slot;
``load_g2r`` (global -> VGPR), ``write_r2s`` (VGPR -> C), ``store_s2g`` (C -> routes); LOAD_ORDER / LOAD_AT,
EPI_AT and WRITE_AT are the trace-time tables of the loads, epilogue tiles and the BF16 tile's LDS write per step.

``TP`` (a ``mega_moe_tp_gfx942.down_tp.DownTP``, ``down_tp.compile_down_tp``): the streamed Down_tp of
``MegaMoeTPGfx942`` -- a 1-D grid that computes the ``NSPLIT`` column blocks one after the other (part-major) and runs
the cross-rank sum of the finished blocks in workgroups of the same launch inserted between the compute workgroups
(``DownTP.segments``, ``down_tp`` docstring); route and ``loc`` stores take its cache policy (``ROUTE_AUX``); its
``PRO`` / ``PG`` move loads ahead in the prologue and ``LAS`` (K < 512) puts block n-1's store stage after block n's
compute stage (the same results; ``DownTP`` docstring); with ``CW`` the column blocks have widths of their own (the
block loop's bound is then a run-time value); ``RTA`` / ``XS`` round the route rows to nearest, ties away / leave
their row scales to the reduce workgroups. ``CHUNKED``: the blocks of one token chunk. Without ``TP`` the kernel is
exactly the one above (the TP arguments are compile-time ``None``).

Pipeline rules, to keep when editing the kernel body:

1. Prefetch distance one block: block n+1's loads go into slot 1 - s during block n's steps, in LOAD_ORDER (each
   delta dword ahead of the weights it decodes, the channel factors last) spread over the KB steps, so the waits of
   block n+1 retire loads issued 0.7-1 block of MFMAs earlier. Issuing them batched at the stage head (all waves at
   once) brought the memory stalls back (thread trace at K = 576: 2.4% -> 12.8% of a wave's span).
2. The sched_barrier of every step keeps LLVM from hoisting the next block's decode and MFMAs across the stage and
   sinking its loads to the stage end (the tree before M20: waits 1-4 MFMAs after a load, VMEM stall 8.9%).
3. C[2]: a block's BF16 tile is written before an s_barrier and read (store stage) after it; C[b] is written again
   two blocks later, after the next s_barrier, when every wave has read it. The late write sits in step WRITE_AT (the
   step after the last epilogue tile, at most the last) so that its LDS writes retire under the remaining MFMAs
   instead of in the s_waitcnt lgkmcnt(0) ahead of the s_barrier (K >= 512: 2% faster than at the stage tail).
4. The schedule orders instructions only: each accumulator's MFMA chain and the epilogue's operations (x S, x row
   scale, RNE) keep their order by data dependence, so the output is bit-identical to any other order.
5. decode W(n, 0) stays in the stage head: moved into block n-1's last step (under its MFMAs) it shortens the
   distance of the loads it waits for by a step and measured 0.6-2.1% slower (K = 192 worst).
6. vmcnt counts loads and stores in issue order: a wait for block n+1's loads also waits for every store issued
   before them. With the late epilogue the store stage of block n-1 follows block n's compute stage (and its loads);
   without it TP's LAS moves it there too (block n-1's tile in C[1 - s] is read before the s_barrier that precedes
   its next write, rule 3), as the route stores of Down_tp are written through and slow to retire.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from . import common as fxh
from . import common_a8w4 as a8w4
from .quant_a8w4 import _buffer_rsrc, _store

# Larger K stages the activation tile in two passes when it exceeds 32 KiB (see compile_a8w4_gemm2).
A_TWO_PASS_MIN_K = 512


def compile_a8w4_gemm2(
    *,
    N,
    K,
    TOPK,
    BLOCK_TILE_SIZE_M=64,
    E=None,
    NSPLIT=1,
    TWO_PASS=True,
    XCD_CHUNK=0,
    LOC_TOPK=None,
    OUT_AUX=0,
    TP=None,
    CHUNKED=False,
):
    """Build the A8W4 Down launcher.

    ``N`` = hidden (``N % 256 == 0``), ``K`` = I (``K % 64 == 0``; pad I in the weights);
    ``BLOCK_TILE_SIZE_M * K`` must be a multiple of 4096 and at most 64 KiB.
    Launch arguments: x FP8 [M, TOPK, K], w and w_delta (``common_a8w4`` layout, uint8),
    out BF16 [task_num * BLOCK_TILE_SIZE_M, N] by sorted row, sorted_ids, sorted_weights,
    sorted_expert_ids, num_valid_ids, w_scale f32 [E, N], x_scale f32 [M, TOPK], loc int32 [M, TOPK]
    (receives the sorted row of each valid route; entries of routes the sort dropped keep their
    value), then M, task_num, stream. ``TWO_PASS=False`` keeps the one-pass activation staging for any K.
    ``XCD_CHUNK`` > 0: a 1-D grid ordered as in ``a8w4_gemm1`` (chunks of ``XCD_CHUNK`` consecutive sorted blocks,
    all their hidden-dimension parts, dealt to the XCDs in turn, so blocks of one expert share its weights in L2).
    ``LOC_TOPK`` (default ``TOPK``): the columns of ``loc``, [M, LOC_TOPK] (a fused shared expert's column after the
    routed ones, which this kernel leaves alone).
    ``OUT_AUX``: the cache policy bits of the BF16 output stores (0: the default policy; 2: non-temporal).
    ``TP``: the streamed Down (module docstring, ``TP.TOPK == LOC_TOPK``, ``OUT_AUX`` 0: the stores take
    ``TP.ROUTE_AUX``); the launcher then takes ``out``, ``ctr``, ``tab``, ``epoch``, ``err``, M, rank, tpq, limit,
    task_num, stream after ``loc`` (``down_tp.compile_down_tp``).
    ``CHUNKED`` (with ``TP``): ``num_valid_ids`` is a token chunk's descriptor row (``chunks_a8w4``) and the
    sorted-block positions are those of its block list (``common_a8w4.chunk_block``), task_num its bound
    (``chunks_a8w4.chunk_bound``); the TP roles take the chunk's tokens (``TPArgs.t_lo`` / ``t_hi`` / ``chunk``).
    Not cached here: ``aiter.ops.flydsl.moe_a8w4`` (``down_tp.compile_down_tp`` with ``TP``) caches the launcher.
    """
    BM = BLOCK_TILE_SIZE_M
    LOC_TOPK = TOPK if LOC_TOPK is None else LOC_TOPK
    assert LOC_TOPK >= TOPK
    assert TP is None or (TP.TOPK == LOC_TOPK and OUT_AUX == 0), (TP, LOC_TOPK, OUT_AUX)
    assert not CHUNKED or TP is not None, "CHUNKED is a TP hook"
    assert (N // 64) % (
        2 * NSPLIT
    ) == 0, f"Down N={N} must split into {NSPLIT} parts of an even number of 64 rows"
    assert K % 64 == 0, f"Down K={K} must be a multiple of 64"
    assert N % 256 == 0, f"Down N={N} must be a multiple of 256"
    assert 16 <= BM <= 256 and BM % 16 == 0
    assert BM * K <= 64 * 1024, f"Down A tile needs {BM * K} B of LDS"
    assert (
        BM * K % (256 * 16) == 0
    ), f"Down A gather needs BLOCK_TILE_SIZE_M * K={BM * K} % 4096 == 0"
    KB = K // 64
    # The BM x K activation tile goes through LDS in one pass, or for K > A_TWO_PASS_MIN_K with BM * K above 32 KiB in
    # two passes of whole 64-column blocks (K = 576: 5 + 4 blocks, 20 KiB of LDS instead of 36 KiB, two workgroups per
    # CU instead of one); each pass's fragments are read before the next pass overwrites the LDS.
    one_pass = not TWO_PASS or K <= A_TWO_PASS_MIN_K or BM * K <= 32 * 1024
    A_BLOCKS = [KB] if one_pass else [-(-KB // 2), KB // 2]
    A_COLS = [64 * b for b in A_BLOCKS]
    A_K0 = [64 * sum(A_BLOCKS[:p]) for p in range(len(A_BLOCKS))]
    A_PART = [p for p, b in enumerate(A_BLOCKS) for _ in range(b)]
    assert all(
        BM * c % (256 * 16) == 0 for c in A_COLS
    ), f"Down A gather passes {A_COLS} need BM * cols % 4096 == 0"
    KQ = a8w4.delta_dwords(K)
    W_BYTES = a8w4.weight_bytes(N, K)
    D_BYTES = a8w4.delta_bytes(N, K)
    fp8 = fx.Float8E4M3FNUZ
    flyobj = fxh.FlyObjCache()
    CHUNK = XCD_CHUNK * NSPLIT  # workgroups of one XCD chunk
    # TP hooks (module docstring): DownTP.PRO (EARLY) / PG reorder the prologue's loads; RTA / XS: the route rows
    # rounded to nearest, ties away / without the row scales (the reduce workgroups apply them).
    EARLY = TP is not None and TP.PRO
    PG = TP is not None and TP.PG
    assert not (EARLY and PG), TP
    RTA = TP is not None and TP.RTA
    XS = TP is not None and TP.XS
    # DownTP.LAS (K < 512, the epilogue right after the block): block n-1's store stage after block n's compute
    # stage, so that the loads of block n+1 there go out before the route stores (written through) and the decode of
    # block n+1 does not wait for them (vmcnt counts loads and stores in issue order).
    LAS = TP is not None and TP.LAS
    STORE_AUX = OUT_AUX if TP is None else TP.ROUTE_AUX
    # The TP arguments: kernel arguments with TP, else compile-time None (not in the kernel's signature).
    TPPtr = fx.Pointer if TP is not None else fx.Constexpr[int]
    TPInt = fx.Int32 if TP is not None else fx.Constexpr[int]
    # Loads of a block in issue order (each delta dword ahead of the weights it decodes, the channel factors last),
    # and the ones that step k of the previous block's compute stage issues.
    LOAD_ORDER = []
    for kb in range(KB):
        if kb % 4 == 0:
            LOAD_ORDER.append(("d", kb // 4))
        LOAD_ORDER.append(("w", kb))
    LOAD_ORDER.append(("s", 0))
    LOAD_AT = [
        LOAD_ORDER[k * len(LOAD_ORDER) // KB : (k + 1) * len(LOAD_ORDER) // KB]
        for k in range(KB)
    ]
    # Epilogue of block n-1 in the steps of block n from K = 512 on (see the module docstring), the 16-row tiles spread
    # evenly: EPI_AT[bm][k] = the tiles that step k computes; WRITE_AT[bm]: the step after the last tile (or the last
    # step), which writes the BF16 tile to C, so that its LDS writes retire before the stage's s_barrier.
    LATE_EPILOGUE = K >= 512
    EPI_AT = {
        bm: [
            [t for t in range(bm // 16) if t * KB // (bm // 16) == k] for k in range(KB)
        ]
        for bm in (BM, BM // 2)
    }
    WRITE_AT = {
        bm: min(KB - 1, 1 + max([k for k in range(KB) if at[k]], default=-1))
        for bm, at in EPI_AT.items()
    }
    # VALU ops of one 64-K decode and of one epilogue tile (4 x row scale, 4 x 2 RNE, 2 v_perm): the shares of the
    # sched_group_barrier pattern (TP: RTA 4 x 1 for the rounding, XS no row scale).
    DECODE_VALU = 20
    EPILOGUE_TILE_VALU = (0 if XS else 4) + (4 if RTA else 8) + 2

    def _part(part):
        """This workgroup's part of the hidden dimension (grid x without XCD_CHUNK and TP)."""
        return part if XCD_CHUNK > 0 or TP is not None else fx.Int32(fx.gpu.block_idx.x)

    def _chunk_tokens(p_desc):
        """TP roles of a ``CHUNKED`` launch: the chunk's tokens ``[desc[1], desc[2])`` and its index ``desc[3]``."""
        desc = fxh.view_as_torch_tensor(p_desc, (4,), fx.Int32)
        return {
            "t_lo": fx.Int32(desc[1]),
            "t_hi": fx.Int32(desc[2]),
            "chunk": fx.Int32(desc[3]),
        }

    def _rne_bits(value):
        bits = value.bitcast(fx.Uint32)
        return bits + ((bits >> 16) & fx.Uint32(1)) + fx.Uint32(0x7FFF)

    def _pack_bf16_rne(values):
        # Finite f32 -> BF16 round-to-nearest-even; one v_perm keeps the high halves of a pair.
        words = [
            a8w4._perm(
                _rne_bits(values[2 * i + 1]), _rne_bits(values[2 * i]), 0x07060302
            )
            for i in range_constexpr(values.numel // 2)
        ]
        return Vec.from_elements(words, fx.Uint32).bitcast(fx.BFloat16)

    def _pack_bf16_rta(values):
        # Finite f32 -> BF16 round to nearest, ties away from zero (DownTP.RTA): one add per value.
        words = [
            a8w4._perm(
                values[2 * i + 1].bitcast(fx.Uint32) + fx.Uint32(0x8000),
                values[2 * i].bitcast(fx.Uint32) + fx.Uint32(0x8000),
                0x07060302,
            )
            for i in range_constexpr(values.numel // 2)
        ]
        return Vec.from_elements(words, fx.Uint32).bitcast(fx.BFloat16)

    @(flyc.kernel if TP is None else flyc.kernel(name="a8w4_down_prefill_tp"))
    def a8w4_down_prefill(
        p_input: fx.Pointer,
        p_weight: fx.Pointer,
        p_w_delta: fx.Pointer,
        p_output: fx.Pointer,
        p_sorted_ids: fx.Pointer,
        p_sorted_weights: fx.Pointer,
        p_sorted_expert_ids: fx.Pointer,
        p_num_valid_ids: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_a_scale: fx.Pointer,
        p_loc: fx.Pointer,
        M: fx.Int32,
        p_out: TPPtr = None,
        p_ctr: TPPtr = None,
        p_tab: TPPtr = None,
        p_epoch: TPPtr = None,
        p_err: TPPtr = None,
        rank: TPInt = None,
        tpq: TPInt = None,
        limit: TPInt = None,
        task_pad: TPInt = None,
    ):
        # The cache holds IR of one trace, and a launcher can be traced again.
        flyobj.clear_all()
        tid = fx.gpu.thread_idx.x
        if const_expr(TP is not None):
            if const_expr(TP.TRACE):
                TP.trace(p_ctr, task_pad, 0)
            role, idx, part = TP.roles(fx.Int32(fx.gpu.block_idx.x), task_pad)
            if const_expr(XCD_CHUNK > 0):
                step = idx // a8w4.XCDS
                e_idx = (
                    (step // XCD_CHUNK) * a8w4.XCDS + idx % a8w4.XCDS
                ) * XCD_CHUNK + step % XCD_CHUNK
            else:
                e_idx = idx
        elif const_expr(XCD_CHUNK > 0):
            wg = fx.Int32(fx.gpu.block_idx.x)
            step = wg // a8w4.XCDS
            work = ((step // CHUNK) * a8w4.XCDS + wg % a8w4.XCDS) * CHUNK + step % CHUNK
            part = work % NSPLIT
            e_idx = work // NSPLIT
        else:
            e_idx = fx.gpu.block_idx.y
            part = e_idx  # unused: _part reads grid x
        if const_expr(CHUNKED):
            # The reduce / owner workgroups read position 0 (their idx may pass the chunk's bound).
            pos = (role == 0).select(e_idx, fx.Int32(0))
            active, e_idx = a8w4.chunk_block(p_num_valid_ids, pos)
        else:
            max_valid_id = fxh.view_as_torch_tensor(p_num_valid_ids, (1,), fx.Int32)[0]
            active = e_idx * BM < max_valid_id
        if const_expr(TP is not None):
            # Role 0: compute (down_tp.ROLE_COMPUTE).
            active = (role == 0) & active

        if active:
            arg_p_input = fxh.view_as_torch_tensor(p_input, (M, TOPK, K), fp8)
            arg_p_output = fxh.view_as_torch_tensor(
                fxh._as_ptr(p_output, fx.BFloat16) + fx.Int64(e_idx) * (BM * N), (BM, N)
            )
            arg_p_sorted_ids = fxh.view_as_torch_tensor(
                fxh._as_ptr(p_sorted_ids) + e_idx * BM, (BM,), fx.Int32
            )
            arg_p_sorted_weights = fxh.view_as_torch_tensor(
                fxh._as_ptr(p_sorted_weights) + e_idx * BM, (BM,), fx.Float32
            )
            expert_id = fxh.view_as_torch_tensor(p_sorted_expert_ids, (1,), fx.Int32)[
                e_idx
            ]
            w_buf = a8w4.expert_bytes(p_weight, expert_id, W_BYTES)
            d_buf = a8w4.expert_bytes(p_w_delta, expert_id, D_BYTES)
            arg_p_output = fx.rocdl.make_buffer_tensor(arg_p_output, max_size=False)

            BLOCK_N = 64
            BLOCK_K = 64
            swz = fx.SwizzleType.get(3, 4, 3)

            @fx.union
            class SharedStorage:
                A: fx.Array[fp8, BM * max(A_COLS)]
                C: fx.Array[fx.BFloat16, 2 * BM * BLOCK_N]

            lds = fx.SharedAllocator().allocate(SharedStorage)

            def lds_A(cols):
                return lds.A.peek().view(
                    fx.make_composed_layout(fx.static(swz), fxh.torch_layout(BM, cols))
                )

            ldsA0 = lds_A(A_COLS[0])

            arg_p_input = fx.rocdl.make_buffer_tensor(
                arg_p_input,
                max_size=False,
                num_records_bytes=fx.Int64(M) * (TOPK * K),
            )
            cp_atom = flyobj.get_buffer_copy_atom(arg_p_input.dtype, 128)

            def flatten_A(x):
                x = fx.select(x, [1, 0])
                return fx.group(x, 0, -1)

            def gather_A(part, k0):
                """Columns [k0, k0 + width of ``part``) of the block's BM activation rows -> ``part``, then a barrier."""
                cp_ldsA0 = flatten_A(part)
                cp_rows = flatten_A(
                    fxh.make_1d_coord_tensor(part, 0, fx.get_iter(arg_p_sorted_ids))
                )
                cp_cols = flatten_A(
                    fxh.make_1d_coord_tensor(part, 1, fx.make_int_tuple(k0))
                )
                for dst, row, col in fxh.all_copy_atoms(
                    cp_ldsA0, cp_rows, cp_cols, atom_bits=128, num_threads=256
                ):
                    sorted_id = row[0].bitcast(fx.Uint32)
                    atom_A = fxh.atom_tensor(
                        arg_p_input,
                        (sorted_id & 0xFFFFFF, sorted_id >> 24, col[0]),
                        128,
                    )
                    fx.copy(cp_atom, atom_A, dst)
                fx.gpu.barrier()

            def gather_issue(part, k0):
                """``gather_A``'s loads into registers (``PG``): [(LDS atom, registers)] for ``gather_store``."""
                cp_ldsA0 = flatten_A(part)
                cp_rows = flatten_A(
                    fxh.make_1d_coord_tensor(part, 0, fx.get_iter(arg_p_sorted_ids))
                )
                cp_cols = flatten_A(
                    fxh.make_1d_coord_tensor(part, 1, fx.make_int_tuple(k0))
                )
                staged = []
                for dst, row, col in fxh.all_copy_atoms(
                    cp_ldsA0, cp_rows, cp_cols, atom_bits=128, num_threads=256
                ):
                    sorted_id = row[0].bitcast(fx.Uint32)
                    atom_A = fxh.atom_tensor(
                        arg_p_input,
                        (sorted_id & 0xFFFFFF, sorted_id >> 24, col[0]),
                        128,
                    )
                    regs = fx.make_fragment_like(dst)
                    fx.copy(cp_atom, atom_A, regs)
                    staged.append((dst, regs))
                return staged

            def gather_store(staged):
                """The LDS stores of ``gather_issue``'s loads, then a barrier."""
                lds_atom = flyobj.get_universal_copy_atom(fp8, 128)
                for dst, regs in staged:
                    fx.copy(lds_atom, regs, dst)
                fx.gpu.barrier()

            if const_expr(PG):
                # The sorted id of row BM/2 (the half-block branch below) and both gather passes load at once.
                half_sid = arg_p_sorted_ids[BM // 2] if BM % 64 == 0 else None
                staged_A = [gather_issue(ldsA0, 0)] + [
                    gather_issue(lds_A(A_COLS[p]), A_K0[p])
                    for p in range(1, len(A_COLS))
                ]
                gather_store(staged_A[0])
            elif const_expr(not EARLY):
                gather_A(ldsA0, 0)

            if const_expr(TP is not None and TP.CW):
                # Column blocks of TP.CW widths (512 columns: 8 blocks of 64 rows); the block loop runs to a
                # run-time bound.
                nBN = TP._width_of(part) * (512 // BLOCK_N)
                n0 = TP._col0(part) // BLOCK_N
            else:
                nBN = N // BLOCK_N // NSPLIT
                # First 64-row block of this workgroup's part of the hidden dimension.
                n0 = _part(part) * nBN if NSPLIT > 1 else 0
            # The second mode (tokens, the MMA's N) broadcasts the per-channel scale with stride 0 and spans
            # one whole N tile (16): FlyDSL >= 0.5.1 rejects a fragment view whose extent is not a multiple
            # of the tile.
            arg_w_scale = fx.flat_divide(
                fx.make_view(
                    fxh._as_ptr(p_w_scale) + expert_id * N,
                    fx.make_layout((N, 16), (1, 0)),
                ),
                (BLOCK_N, 16),
            )
            # Activation scales by route (token * TOPK + slot); padding rows (token >= M) read 0 past the end.
            arg_a_scale_flat = fx.rocdl.make_buffer_tensor(
                fx.make_view(
                    fx.recast_iter(fx.Float32, fxh._as_ptr(p_a_scale)),
                    fx.make_layout(M * TOPK, 1),
                ),
                max_size=False,
                num_records_bytes=fx.Int64(M) * TOPK * 4,
            )

            def weight_state(ops, mm):
                """Registers of two weight blocks (slot = block parity) and their loader ``load_g2r``."""
                w_voff, d_voff = a8w4.lane_offsets(tid, K)
                w_regs = [
                    [
                        fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Uint32)
                        for _ in range(KB)
                    ]
                    for _ in range(2)
                ]
                d_regs = [
                    [
                        fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Uint32)
                        for _ in range(KQ)
                    ]
                    for _ in range(2)
                ]
                frag_pc_scales = [None, None]

                def load_g2r(n, slot, loads):
                    """VMEM loads of block n into ``slot``: ("d", q) delta dword q, ("w", kb) the weights of 64-K
                    block kb, ("s", 0) the channel factors."""
                    rb = (n0 + n) * (BLOCK_N // 16)
                    for i in range_constexpr(len(loads)):
                        kind, j = loads[i]
                        if const_expr(kind == "w"):
                            w_regs[slot][j].store(
                                a8w4.load_dwordx2(
                                    w_buf,
                                    w_voff,
                                    fx.Int32((rb * KB + j) * a8w4.W_BLOCK_BYTES),
                                )
                            )
                        elif const_expr(kind == "d"):
                            d_regs[slot][j].store(
                                a8w4.load_dword(
                                    d_buf,
                                    d_voff,
                                    fx.Int32((rb * KQ + j) * a8w4.D_BLOCK_BYTES),
                                )
                            )
                        elif const_expr(frag_pc_scales[slot] is None):
                            frag_pc_scales[slot] = ops.load_tiled_mma_fragC(
                                mm,
                                arg_w_scale,
                                [None, None, n0 + n, 0],
                                copy_atom_bits=128,
                            )
                        else:
                            ops.load_tiled_mma_fragC(
                                mm,
                                arg_w_scale,
                                [None, None, n0 + n, 0],
                                frag_pc_scales[slot],
                            )

                return w_regs, d_regs, frag_pc_scales, load_g2r

            if const_expr(EARLY):
                # PRO: all loads of the first two weight blocks and loc's sorted row go out before the activations
                # are gathered (they depend on the expert and the sorted ids only; live across the half-block
                # branch, so block 1's loads cannot ride in block 0's steps).
                mm_early = flyobj.create_thr_mma(fp8, (4, 1, 1))
                early_w = weight_state(flyobj, mm_early)
                early_w[3](0, 0, LOAD_ORDER)
                early_w[3](1, 1, LOAD_ORDER)
                loc_sid = arg_p_sorted_ids[fx.Int32(tid) % BM]
                gather_A(ldsA0, 0)

            def body(bm, ops):
                # Computes the first bm sorted rows; ops is a fresh builder cache per variant.
                ldsA = fx.flat_divide(ldsA0, (bm, BLOCK_K))
                layoutC = fx.make_composed_layout(
                    fx.static(swz), fx.make_ordered_layout((bm, BLOCK_N, 2), (1, 0, 2))
                )
                layoutCt = fx.make_composed_layout(
                    fx.static(swz), fx.make_ordered_layout((BLOCK_N, bm, 2), (0, 1, 2))
                )
                ldsC = lds.C.peek().view(layoutC)
                ldsCt = lds.C.peek().view(layoutCt)
                mm = mm_early if EARLY else ops.create_thr_mma(fp8, (4, 1, 1))

                c_fake_tensor = fx.make_view(
                    fx.get_iter(arg_p_input),
                    fx.make_ordered_layout((BLOCK_N, bm), (0, 1)),
                )
                fragC = [
                    mm.make_fragment_C(c_fake_tensor),
                    mm.make_fragment_C(c_fake_tensor),
                ]
                fragC_bf16 = fx.make_fragment_like(fragC[0], fx.BFloat16)

                def load_act():
                    """The activation fragments (B operand), the second gather pass between the two reads."""
                    frag_act = [
                        ops.load_tiled_mma_fragB(
                            mm, ldsA, [None, None, 0, None], copy_atom_bits=128
                        )
                    ]
                    for p in range_constexpr(1, len(A_COLS)):
                        fx.gpu.barrier()  # Every wave has read the previous part before it is overwritten.
                        part = lds_A(A_COLS[p])
                        if const_expr(PG):
                            gather_store(staged_A[p])
                        else:
                            gather_A(part, A_K0[p])
                        frag_act.append(
                            ops.load_tiled_mma_fragB(
                                mm,
                                fx.flat_divide(part, (bm, BLOCK_K)),
                                [None, None, 0, None],
                                copy_atom_bits=128,
                            )
                        )
                    fx.gpu.barrier()  # Finish reading ldsA before ldsC reuses its storage.
                    return frag_act

                def load_row_scales():
                    # One row scale (activation scale x routing weight) per 16-row MMA tile, as every value of a
                    # lane's C fragment in tile t belongs to token 16 t + lane % 16.
                    lane = fx.Int32(tid) % 64
                    row_scale = []
                    for t in range_constexpr(bm // 16):
                        row = lane % 16 + t * 16
                        sorted_id = arg_p_sorted_ids[row].bitcast(fx.Uint32)
                        a_sc = arg_a_scale_flat[
                            fx.Int32(sorted_id & 0xFFFFFF) * TOPK
                            + fx.Int32(sorted_id >> 24)
                        ]
                        row_scale.append(a_sc * arg_p_sorted_weights[row])
                    return row_scale

                row_scale = None
                if const_expr(PG):
                    # The row scales and block 0's loads go out before the activation fragments are read from LDS
                    # (inside the branch: nothing live across it but the second gather pass).
                    pg_w = weight_state(ops, mm)
                    if const_expr(not XS):
                        row_scale = load_row_scales()
                    pg_w[3](0, 0, LOAD_ORDER)
                    frag_act = load_act()
                elif const_expr(EARLY):
                    # The row scales' loads go out before the activation fragments are read from LDS.
                    if const_expr(not XS):
                        row_scale = load_row_scales()
                    frag_act = load_act()
                else:
                    frag_act = load_act()
                    if const_expr(not XS):
                        row_scale = load_row_scales()

                # Decoded FP8 weight operand of one 64-row block: (8, 1, 2, KB).
                w_fake = fx.make_view(
                    fx.get_iter(arg_p_input),
                    fx.make_layout((BLOCK_N, BLOCK_K, KB), (K, 1, BLOCK_K)),
                )
                frag_w = mm.make_fragment_A(w_fake)
                w_regs, d_regs, frag_pc_scales, load_g2r = (
                    early_w if EARLY else (pg_w if PG else weight_state(ops, mm))
                )

                def decode(slot, kb):
                    """FP4 -> FP8 of the weights of 64-K block kb in ``slot`` (DECODE_VALU ops)."""
                    lut = a8w4.fp8_lut(
                        d_regs[slot][kb // 4].load()[0],
                        fx.Uint32((kb % 4) * 0x01010101),
                    )
                    raw = w_regs[slot][kb].load()
                    for c in range_constexpr(2):
                        frag_w[None, 0, c, kb].store(a8w4.fp4x8_to_fp8(raw[c], lut))

                tcopyLDS, cp_ldsc = ops.get_tiled_copy_coalesced_mn(
                    ldsC[None, None, 0], copy_atom_bits=128, num_threads=256
                )
                thrv_ldsC = tcopyLDS.partition_S(ldsC)
                copy_atom_ = ops.get_universal_copy_atom(fragC_bf16.dtype, 64)
                tcopy = ops.get_tiled_mma_copy(copy_atom_, mm, "C")
                fragC_bf16r = ops.get_retile(tcopy, fragC_bf16)
                thrv_ldsCt = ops.get_partition_D(tcopy, ldsCt)

                def epilogue_tile(acc, t):
                    """Row scale and RNE BF16 of 16-row tile t of a C fragment (channel factor applied) into
                    fragC_bf16 (EPILOGUE_TILE_VALU ops; TP: RTA rounds ties away, XS keeps the row scale out).
                    """
                    vals = acc[None, 0, t].load()
                    pack = _pack_bf16_rta if RTA else _pack_bf16_rne
                    if const_expr(XS):
                        fragC_bf16[None, 0, t].store(pack(vals))
                    else:
                        fragC_bf16[None, 0, t].store(
                            pack(
                                Vec.from_elements(
                                    [
                                        vals[v] * row_scale[t]
                                        for v in range_constexpr(4)
                                    ],
                                    fx.Float32,
                                )
                            )
                        )

                def write_r2s(buf):
                    fx.copy(copy_atom_, fragC_bf16r, thrv_ldsCt[None, None, None, buf])

                out_tiles = fx.flat_divide(arg_p_output, (bm, BLOCK_N))
                cp_atom_out_128b = fx.make_copy_atom(
                    fx.rocdl.BufferCopy(128, STORE_AUX), fx.BFloat16
                )
                thrv_out = tcopyLDS.partition_D(out_tiles)
                fragOut = fx.make_fragment_like(thrv_ldsC[None, None, None, 0])

                def store_s2g(n, buf):
                    fx.copy(cp_ldsc, thrv_ldsC[None, None, None, buf], fragOut)
                    fx.copy(
                        cp_atom_out_128b, fragOut, thrv_out[None, None, None, 0, n0 + n]
                    )

                # MFMAs of one 64-K step: bm/16 tiles x two K halves.
                num_mfma = bm // 8
                epi_at = EPI_AT[bm]

                # LDS writes of one wave's BF16 C tile.
                num_c = bm // 32

                def interleave(num_valu, num_vmem, write=False):
                    """sched_group_barrier pattern of a 64-K step: each MFMA, one of its num_vmem loads while
                    any is left, then its share of its num_valu VALU ops; ``write``: the C tile's LDS writes
                    after the first MFMAs."""
                    for j in range_constexpr(num_mfma):
                        rocdl.sched_group_barrier(0x008, 1, 0)  # MFMA
                        if const_expr(j < num_vmem):
                            rocdl.sched_group_barrier(0x020, 1, 0)  # VMEM read
                        if const_expr(write and 1 <= j <= num_c):
                            rocdl.sched_group_barrier(0x200, 1, 0)  # DS write
                        share = (
                            num_valu * (j + 1) // num_mfma - num_valu * j // num_mfma
                        )
                        if const_expr(share > 0):
                            rocdl.sched_group_barrier(0x002, share, 0)  # VALU

                def compute_block(slot, load_n=None, prev=LATE_EPILOGUE):
                    """Compute stage of the block in ``slot`` into fragC[slot] (the K step table of the module
                    docstring): with ``load_n`` the loads of block load_n go into the other slot, with ``prev`` (late
                    epilogue) the epilogue of fragC[1 - slot] (the previous block) rides in the steps and its BF16 tile
                    goes to C[1 - slot] in step WRITE_AT."""
                    acc = fragC[slot]
                    rocdl.sched_barrier(0)
                    rocdl.s_setprio(3)
                    decode(slot, 0)
                    acc.fill(0)
                    for k in range_constexpr(KB):
                        rocdl.sched_barrier(0)
                        num_valu = 0
                        if const_expr(k + 1 < KB):
                            decode(slot, k + 1)
                            num_valu += DECODE_VALU
                        if const_expr(prev):
                            for i in range_constexpr(len(epi_at[k])):
                                epilogue_tile(fragC[1 - slot], epi_at[k][i])
                            num_valu += EPILOGUE_TILE_VALU * len(epi_at[k])
                        num_vmem = 0
                        if const_expr(load_n is not None):
                            # VMEM of block load_n
                            load_g2r(load_n, 1 - slot, LOAD_AT[k])
                            num_vmem = len(LOAD_AT[k])
                        act = frag_act[A_PART[k]][
                            None, None, None, k - A_K0[A_PART[k]] // BLOCK_K
                        ]
                        fx.gemm(mm, acc, frag_w[None, None, None, k], act, acc)
                        write = prev and k == WRITE_AT[bm]
                        if const_expr(write):
                            write_r2s(1 - slot)
                        interleave(num_valu, num_vmem, write)
                    rocdl.sched_barrier(0)
                    for fc, fpc in fxh.all_elements(acc, frag_pc_scales[slot]):
                        fc.store(fc.load() * fpc.load())
                    rocdl.s_setprio(0)
                    rocdl.sched_barrier(0)

                def epilogue(slot):
                    """Epilogue of the block in ``slot`` right after it: BF16 of fragC[slot] -> C[slot]."""
                    for t in range_constexpr(bm // 16):
                        epilogue_tile(fragC[slot], t)
                    write_r2s(slot)

                def block(n, slot, load_n=None):
                    """Block n >= 1 (weights in ``slot``) and the store stage of block n-1 (from C[1 - slot])."""
                    if const_expr(LATE_EPILOGUE):
                        compute_block(slot, load_n)
                        fx.gpu.barrier()
                        store_s2g(n - 1, 1 - slot)
                    elif const_expr(LAS):
                        compute_block(slot, load_n)
                        store_s2g(n - 1, 1 - slot)
                        epilogue(slot)
                        fx.gpu.barrier()
                    else:
                        store_s2g(n - 1, 1 - slot)
                        compute_block(slot, load_n)
                        epilogue(slot)
                        fx.gpu.barrier()

                # ======== Prologue: all loads of block 0, its compute stage ========
                if const_expr(TP is not None and TP.TRACE == 2):
                    TP.trace(p_ctr, task_pad, 16)
                if const_expr(not (EARLY or PG)):
                    load_g2r(0, 0, LOAD_ORDER)  # VMEM of block 0
                # PRO: block 1's loads went out with block 0's (before the gather).
                compute_block(0, None if EARLY else 1, prev=False)
                if const_expr(not LATE_EPILOGUE):
                    epilogue(0)
                    fx.gpu.barrier()
                # ======== Main loop: blocks 1 .. nBN - 2, two per iteration ========
                for n, state in range(1, nBN - 1, 2, init=[]):
                    block(n, 1, n + 1)
                    block(n + 1, 0, n + 2)
                # ======== Last block, then its store (late epilogue: its epilogue first) ========
                block(nBN - 1, 1)
                if const_expr(LATE_EPILOGUE):
                    rocdl.sched_barrier(0)
                    epilogue(1)
                    fx.gpu.barrier()
                store_s2g(nBN - 1, 1)
                if const_expr(TP is not None and TP.TRACE == 2):
                    TP.trace(p_ctr, task_pad, 20)

            if const_expr(BM % 64 == 0):
                # Valid rows lead a sorted block: when row BM/2 is padding, BM/2 rows suffice. Raw
                # readfirstlane: FlyDSL 0.5.3 has no typed wave-uniform broadcast (fx.gpu offers only the
                # shuffle family, whose result is a VGPR); a scalar condition keeps the branch uniform.
                half_id = fx.Int32(
                    rocdl.readfirstlane(
                        T.i32, half_sid if PG else arg_p_sorted_ids[BM // 2]
                    )
                )
                if (half_id & 0xFFFFFF) >= M:
                    body(BM // 2, fxh.FlyObjCache())
                else:
                    body(BM, fxh.FlyObjCache())
            else:
                body(BM, flyobj)

            # Sorted row of each valid route (padding rows store nothing). Stored after the main loop:
            # at the start the store made the whole kernel ~30% slower (Qwen TP2).
            row = fx.Int32(tid) % BM
            sid = (loc_sid if EARLY else arg_p_sorted_ids[row]).bitcast(fx.Uint32)
            token = fx.Int32(sid & fx.Uint32(0xFFFFFF))
            route = (token * LOC_TOPK + fx.Int32(sid >> 24)) * 4
            past = fx.Int32(0x7FFF0000)
            first = fx.Int32(tid) < BM
            if const_expr(NSPLIT > 1):
                first = (_part(part) == 0).select(fx.Int32(tid), fx.Int32(BM)) < BM
            _store(
                _buffer_rsrc(p_loc, fx.Int64(M) * (LOC_TOPK * 4)),
                fx.Int32(e_idx) * BM + row,
                first.select((token < M).select(route, past), past),
                0 if TP is None else TP.ROUTE_AUX,
            )

        if const_expr(TP is not None):
            TP.finish(
                role,
                idx,
                part,
                TP.args(
                    p_loc=p_loc,
                    p_routes=p_output,
                    p_out=p_out,
                    p_ctr=p_ctr,
                    p_tab=p_tab,
                    p_epoch=p_epoch,
                    p_err=p_err,
                    M=M,
                    rank=rank,
                    tpq=tpq,
                    limit=limit,
                    task_pad=task_pad,
                    **(_chunk_tokens(p_num_valid_ids) if CHUNKED else {}),
                    **(
                        {
                            "p_a_scale": p_a_scale,
                            "p_weights": p_sorted_weights,
                            "topk": TOPK,
                        }
                        if XS
                        else {}
                    ),
                ),
            )

    @flyc.jit
    def launch(
        p_input: fx.Pointer,
        p_weight: fx.Pointer,
        p_w_delta: fx.Pointer,
        p_output: fx.Pointer,
        p_sorted_ids: fx.Pointer,
        p_sorted_weights: fx.Pointer,
        p_sorted_expert_ids: fx.Pointer,
        p_num_valid_ids: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_a_scale: fx.Pointer,
        p_loc: fx.Pointer,
        M: fx.Int32,
        task_num: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        if const_expr(E is not None) and M * TOPK <= E:
            task_num = M * TOPK
        # FlyDSL 0.5.3 has no typed per-kernel target-feature option: the raw #llvm.target_features attribute
        # (plus the launcher's compile hint below) turns packed FP32 VALU ops off for this kernel only.
        features = ir.Attribute.parse('#llvm.target_features<["-packed-fp32-ops"]>')
        if const_expr(XCD_CHUNK > 0):
            per = a8w4.XCDS * XCD_CHUNK
            grid = ((task_num + (per - 1)) // per * (a8w4.XCDS * CHUNK), 1, 1)
        else:
            grid = (NSPLIT, task_num, 1)
        a8w4_down_prefill(
            p_input,
            p_weight,
            p_w_delta,
            p_output,
            p_sorted_ids,
            p_sorted_weights,
            p_sorted_expert_ids,
            p_num_valid_ids,
            p_w_scale,
            p_a_scale,
            p_loc,
            M,
            value_attrs={"llvm.target_features": features},
        ).launch(grid=grid, block=(256, 1, 1), stream=stream)

    launch.compile_hints["target_features"] = "-packed-fp32-ops"
    if TP is None:
        return launch

    @flyc.jit
    def launch_tp(
        p_input: fx.Pointer,
        p_weight: fx.Pointer,
        p_w_delta: fx.Pointer,
        p_output: fx.Pointer,
        p_sorted_ids: fx.Pointer,
        p_sorted_weights: fx.Pointer,
        p_sorted_expert_ids: fx.Pointer,
        p_num_valid_ids: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_a_scale: fx.Pointer,
        p_loc: fx.Pointer,
        p_out: fx.Pointer,
        p_ctr: fx.Pointer,
        p_tab: fx.Pointer,
        p_epoch: fx.Pointer,
        p_err: fx.Pointer,
        M: fx.Int32,
        rank: fx.Int32,
        tpq: fx.Int32,
        limit: fx.Int32,
        task_num: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        features = ir.Attribute.parse('#llvm.target_features<["-packed-fp32-ops"]>')
        # Compute workgroups per stage: whole XCD chunks (the stage bases stay multiples of the XCD count).
        per = a8w4.XCDS * max(XCD_CHUNK, 1)
        task_pad = (task_num + (per - 1)) // per * per
        a8w4_down_prefill(
            p_input,
            p_weight,
            p_w_delta,
            p_output,
            p_sorted_ids,
            p_sorted_weights,
            p_sorted_expert_ids,
            p_num_valid_ids,
            p_w_scale,
            p_a_scale,
            p_loc,
            M,
            p_out,
            p_ctr,
            p_tab,
            p_epoch,
            p_err,
            rank,
            tpq,
            limit,
            task_pad,
            value_attrs={"llvm.target_features": features},
        ).launch(grid=(TP.grid(task_pad), 1, 1), block=(256, 1, 1), stream=stream)

    launch_tp.compile_hints["target_features"] = "-packed-fp32-ops"
    if TP.WPE:
        launch_tp.compile_hints["waves_per_eu"] = TP.WPE
    return launch_tp
