# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A8W4 Gate/Up prefill kernel: the prefill_1x4 kernel of ``gemm1.py`` with MXFP4 weights.

FP8 activations are gathered by sorted id into double-buffered LDS exactly as in
``gemm1.py``; the weight operand is read from the ``common_a8w4`` layout 16 bytes per lane (two
adjacent rows of a 16-row block per load), decoded to FP8 in registers and fed to MFMA 16x16x32
FP8. The per-channel factor and the per-token activation scale are applied in the epilogue (then the
SwiGLU limit, if any), then SiLU(gate) * up is written as float32 by (token, slot): the intermediate is
quantized from f32 so its FP8 rounding matches the reference.

Tile: a CTA (4 waves) owns one sorted block: its valid rows lead the block, so it computes the
first TILE_M rows only (BM 64: the valid rows rounded up to 16; other multiples of 64: BM/2 when
row BM/2 is padding, else BM), still loading ``A`` in whole copy passes (32 rows at TILE_K 128).
It owns BN/2 gate + BN/2 up channels; wave w owns 16-row gate and up blocks w + 4m. MFMA M =
channels (operand ``W``, decoded weights), N = rows (operand ``A``, activations from LDS),
accumulators ``c_even`` / ``c_odd`` in VGPRs.

Weight lanes: lane (g, i) reads rows 2 * (i % 8) and + 1 of the wave's gate (i < 8) or up
(i >= 8) block, so lanes 0..7 / 8..15 of a lane group read 128 contiguous bytes each and one
16-byte load replaces a gate and an up 8-byte load. MFMA p takes row p of every lane's pair: its
row R is channel 2 * (R % 8) + p of the gate (R < 8) or up (R >= 8) block. The epilogue trades
accumulators between lanes l and l ^ 32 so each lane holds gate and up of 4 consecutive channels.

Occupancy: BN 128 / TILE_K 128 pins ``rocdl.waves_per_eu`` = 4 (128 VGPRs, a few spilled); left
alone the register allocator settles at 132 VGPRs and 3 waves per SIMD, which is slower.

K step (tile k of TILE_K = 64 * k_iters, ``buf = k % 2``; weights in VGPR slot ``k % 2``, staged
A in slot ``k % A_AHEAD``):

    region  MFMA            LDS -> VGPR   global -> VGPR    decode      VGPR -> LDS
    0       C += W A(k,0)   A(k,0..1)     A(k+A_AHEAD)      W(k,1)
    i       C += W A(k,i)   A(k,i+1)                        W(k,i+1)
    last    C += W A(k,l)                 W(k+2)            W(k+1,0)    A(k+1) -> buf^1

Pipeline rules:
1. ``W(k+2)`` reuses tile k's slot, so it is issued in the last region, after ``W(k,l)`` is
   decoded; the decode of ``W(k+1,0)`` then waits on loads issued a whole stage earlier.
2. ``A_AHEAD`` = 2 for K <= 2560 (at 4 waves per SIMD larger K spill and run 2-5% slower with the
   second slot): ``A(k+2)`` is issued first in stage k into A slot k % 2 (``A(k)`` left it for LDS
   at the end of stage k-1) and written to LDS at the end of stage k+1; otherwise one slot
   (``A(k+1)`` issued first and written at the end of the same stage). ``vmcnt`` leaves the younger
   loads in flight; the closing barrier orders that write before the next stage's reads of
   ``buf^1`` and this stage's reads of ``buf`` before their refill.
3. The prologue loads ``A(0)``, ``W(0)``, waits, then issues ``W(1)`` (and ``A(1)``); the last
   ``A_AHEAD`` stages issue no A, the last one writes none and the one before it no ``W(k+2)``.
4. With TILE_K 128 tiles 2j and 2j+1 share one 256-K delta dwordx2 (the lane's two rows): only
   even tiles load it, and issuing ``W(2j+1)`` (a stage after ``W(2j)``, before slot 0 is
   refilled) copies it from slot 0.

PERSIST (``PERSIST=1``; BM 64 / BN 128 / TILE_K 128, K % 512 == 0, K >= 2560): the persistent 8-wave ping-pong
Gate/Up (M26; the non-persistent ping-pong of M21 lost its gains to the prologues and tails of one CTA per CU). One
512-thread workgroup per CU (``PT_WGS``: the CUs rounded down to a multiple of the XCDs; ``CUS`` overrides the
device's count) of two 4-wave groups, each running its own stream of items, group 1 one stage behind: one group's
MFMA stage runs under the other group's memory stage. Bit-identical to the 4-wave kernel (the same channels per
wave, MFMA order and epilogue operations). 2 waves per SIMD (about 190 VGPRs, no spill), LDS 32 KiB (per group an A
ping and pong).

Tile: an item is the 64 rows of one sorted block (padding rows included: no TILE_M variants) by one N tile of 64
gate + 64 up channels; wave w of a group owns the 16-row gate and up blocks w, as gemm_1x4 at BN 128. The item's
accumulators ``c_even`` / ``c_odd`` (32 VGPRs) become ``c_prev`` when the next item starts, whose first stages run
their epilogue.

Schedule: the items of an XCD are its sorted blocks (chunks of ``PT_CHUNK`` consecutive blocks dealt to the XCDs in
turn: an expert's neighbouring blocks share an L2) times the N tiles, block-major; group stream
q = 2 * (wg // XCDS) + group of XCD wg % XCDS takes items q, q + PT_SPX, ... (PT_SPX = 2 * PT_WGS / XCDS streams
per XCD) of the blocks num_valid covers; a stream without items exits. An item takes K / TILE_K steps: PT_HEAD = 16
head steps H00-H15 (the previous item's epilogue, this item's metadata), body loop iterations of PT_UNROLL = 4 steps
B0-B3, and PT_UNROLL tail steps T0-T3 (the next item's descriptors and tiles 0 and 1, this item's channel factors).

K step k (two stages, each closed by an s_barrier; ``PT_AHEAD`` = 2):

    stage    s_setprio  LDS -> VGPR  global -> VGPR (SGPR soffset)        VGPR -> LDS  MFMA / VALU
    memory   0          A(k)         A(k+2), W(k+2) [metadata, stores]    A(k+1)       -
    compute  3          -            -                                    -            C += W(k) A(k); decode W(k,1),
                                                                                       W(k+1,0) [epilogue, metadata]

Item transitions: T2 / T3 load tiles 0 / 1 of the next item (``it["next"]``; 0-byte views after the stream's last
item). The head stages of the next item run the previous item's epilogue, row block n: send selects in compute stage
3n, the ds_bpermute swap in memory stage 3n + 1, pick and dequant in compute stages 3n + 1 .. 3n + 2, SiLU in
3n + 2 .. 3n + 3, the 16-byte store in memory stage 3n + 5 (``PT_EPI_*``). The last item's epilogue follows the item
loop.

Naming: ``group`` / ``gtid`` the 4-wave group and the thread in it; ``q`` / ``xcd`` the group stream and its XCD;
``lb`` a local block of the XCD (``_pt_block``: sorted block ``b``), ``n`` an N tile; ``it`` the item's buffers and
offsets, ``it["next"]`` the next item's; ``a_stage`` staged A (VGPR), ``w_regs`` / ``d_regs`` raw weight / delta
slots, ``w_frags`` decoded weights per set; ``c_prev`` / ``ep`` the previous item's accumulators / epilogue values,
``meta`` this item's metadata (ids, x_scale, expert ids, gather offsets).

Pipeline rules (PERSIST):
PT1. Memory stages issue no VALU: the gather (per item, computed in a compute stage), weight, delta and store
     voffsets and the LDS addresses are loop-invariant VGPRs; K tile, N tile, block and expert go in SGPR soffsets
     and buffer descriptors (SALU), and item coordinates advance without a division (``_pt_next``).
PT2. A / W of tile k + PT_AHEAD are issued in memory stage k into staged slot (k + PT_AHEAD) % 2 (its A went to LDS a
     stage earlier) and raw slot (k + PT_AHEAD) % 4; stage k waits ``vmcnt`` (``_pt_vmcnt``, one event per VMEM
     instruction) for A(k+1) and W(k+1) only (about 32 loads in flight per CU).
PT3. A group's A(k) is in its LDS buffer k % 2, written in memory stage k - 1 and read in memory stage k (two barriers
     apart); compute stages wait lgkmcnt(writes) for the reads and lgkmcnt(0) before the closing barrier.
PT4. Tiles 2j and 2j+1 share one delta dwordx2, loaded with W(2j) into its (even) slot.
PT5. Compute stages issue the 32 MFMAs with each accumulator's in gemm_1x4's order (64-K blocks, then K halves;
     across accumulators K halves outermost at K 2560, rows outermost otherwise: about 1% faster each) and the VALU
     units (FP4 decode, epilogue, metadata) between them in source order, evenly by VALU count (``_pt_slots``: 2-3
     VALU per MFMA; sched_group_barrier hints of VALU or TRANS with v_exp / v_rcp counted, else the SiLU stages
     clump), packed FP32 off (v_pk_* does not co-issue); W(k,1) is decoded into set 0 before block 1 reads it,
     W(k+1,0) into set (k+1) % 2. The stage end pins (``_pin``) the accumulators and the next stage's decoded
     weights: SelectionDAG otherwise sinks MFMA chains and decodes past the barriers (TP2: 6x the time, spills).
     MFMAs accumulate in place where the register allocator lets them: keeping each srcC alive past its MFMA (no
     VALU reuse of it, no hazard s_nop) makes every MFMA write a new register and is 4-5% slower.
PT6. The previous item's epilogue VALU stays in compute stages (in memory stages it contends with the other group's
     MFMA stage: 1.02-1.03x the time) and its stores follow the tile loads of memory stages.
PT7. Barriers: one in the prologue (+1 stagger in group 1), two per K step, +1 in group 0 after the item loop. The
     two streams of a workgroup may differ by an item: s_barrier then pairs other stages (each group's waves still
     meet each other) and an exited group's waves no longer count.
PT8. Metadata: at most two extra VMEM per memory stage, after the stage's tile loads (``PT_META_LATE``); one ids and
     one x_scale load per item (lane l: row l), broadcast to the epilogue rows lane % 16 + 16 n by ds_bpermute in
     tail memory stages (``PT_META_PRE``), their VALU in compute stages (``PT_META_COMP``). Extra VMEM events change
     the waits of the next two stages only: the body repeats every PT_UNROLL tiles (asserted).
PT9. Weight lanes as gemm_1x4 (lanes 0..7 / 8..15 of a lane group read 128 contiguous bytes of the gate / up block):
     lanes holding a channel's gate and up without the swap read two 64-byte segments per lane quad (1.05x).
PT10. The next item's buffers and N offsets are built in tail memory stage T0 through ``_sgpr_pin`` (LLVM would
     hoist them to the item start).
PT11. ``CHUNKED`` (``moe_a8w4._prefill_chunks``): the item positions are those of the token chunk's block list
     (``chunks_a8w4``; dealt to the XCDs and N tiles as the sorted blocks are, bounded by its length ``desc[4]``).
     The prologue looks up the sorted blocks of items 0 and 1; an item looks up the one two items ahead with one
     more metadata load in head memory stage 0 (``PT_META_LATE``) and reads it into an SGPR in compute stage 2: memory
     stage 2 already waited for tiles issued after that load (rule PT2), so neither costs a wait, and the expert id
     load of memory stage 3 takes the block.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as _raw

from . import common as fxh
from . import common_a8w4 as a8w4
from .chunks_a8w4 import DESC_WORDS
from .common import make_gemm_helpers

# Prefetch distance of the persistent Gate/Up in K tiles (rule PT2): A and W of tile k + PT_AHEAD are issued in
# memory stage k. 2 keeps a CU at about 32 loads in flight (ATT of M21's ping-pong: load latency 1120 cycles, VMEM
# issue blocked 7% of wave time); 3 doubles both (60 in flight, 2316 cycles) and was 0.5% slower.
PT_AHEAD = 2
# Sorted blocks per XCD chunk of the persistent Gate/Up (a power of 2). Measured in one process (Gate/Up time against
# the 4-wave kernel) with chunks of 1 / 2 / 4 / 8: DeepSeek TP4 layer M32768 0.971 / 0.971 / 0.963 / 0.963, TP2
# M32768 0.939 / 0.932 / 0.933 / 0.924.
PT_CHUNK = 4


def _stage_end():
    rocdl.sched_barrier(0)
    rocdl.s_barrier()
    rocdl.sched_barrier(0)


def _sgpr_pin(value):
    """``value`` (a wave-uniform i32) through an empty inline asm with side effects: no instruction, but what is
    computed from it stays after this point (the next item's buffers and N offsets, rule PT10).
    """
    # Raw llvm.inline_asm: FlyDSL 0.5.3 has no typed optimization barrier.
    return fx.Int32(
        llvm.inline_asm(
            ir.IntegerType.get_signless(32),
            [fx.Int32(value).ir_value()],
            "",
            "=s,0",
            has_side_effects=True,
        )
    )


def _pin(value):
    """A VGPR value (scalar or vector of 32-bit elements) through an empty inline asm with side effects: no
    instruction, but what produces it stays before this point and what reads it after (rule PT5: SelectionDAG
    otherwise sinks MFMA chains, FP4 decodes and per-item offsets past the stage barriers).
    """
    # Raw llvm.inline_asm: FlyDSL 0.5.3 has no typed optimization barrier.
    raw = _raw(value)
    out = llvm.inline_asm(raw.type, [raw], "", "=v,0", has_side_effects=True)
    return Vec(out) if isinstance(value, Vec) else type(value)(out)


def _pt_slots(counts, n_mfma):
    """MFMA slot after which each VALU unit (``counts`` VALU each, in order) is emitted (rule PT5): as early as the
    running VALU count stays within the even share of the block + 2."""
    total = sum(counts)
    slot, done, j = [], 0, 0
    for cnt in counts:
        while j < n_mfma - 1 and done + cnt > (total * (j + 1)) // n_mfma + 2:
            j += 1
        slot.append(j)
        done += cnt
    return slot


def _priority(value):
    rocdl.sched_barrier(0)
    rocdl.s_setprio(value)
    rocdl.sched_barrier(0)


def _pt_w_loads(tile):
    # Weight loads of one K tile per lane: two 16-byte halves, plus the delta dwordx2 on even tiles (tiles 2j and
    # 2j+1 share one 256-K delta dword pair, rule PT4).
    return 2 + int(tile % 2 == 0)


def _pt_vmcnt(num_tiles, a_loads, mid_events, post_events, ahead):
    """vmcnt of memory stage k of an item of the persistent Gate/Up (rule PT2): the same for every item.

    Events, one per VMEM instruction of a lane in issue order: memory stage k (after its wait) issues
    A(k+ahead) then W(k+ahead) (tiles past the item are the next item's first ones), stage k before them
    ``mid_events[k]`` and after them ``post_events[k]`` other events (the last stage's two channel factor
    loads; the metadata loads and the previous item's stores); the prologue issues tiles 0 .. ahead-2, the
    factors, tile ahead-1, as the tail of a previous item would. Memory stage k waits for A(k+1) and W(k+1), so
    the extra events of stage s change the waits of stages s + 1 .. s + ahead - 1 only.
    """
    events, last = 0, {}

    def issue(tile):
        nonlocal events
        events += a_loads + _pt_w_loads(tile % num_tiles)
        last[tile] = events - 1

    for tile in range(ahead - 1):
        issue(tile)
    events += 2
    issue(ahead - 1)
    waits = []
    for g in range(3 * num_tiles):
        k = g % num_tiles
        waits.append(events - 1 - last[g + 1])
        events += mid_events.get(k, 0)
        issue(g + ahead)
        events += post_events.get(k, 0)
    per = waits[num_tiles : 2 * num_tiles]
    assert per == waits[:num_tiles] == waits[2 * num_tiles :], "items must wait alike"
    return per


def compile_a8w4_gemm1(
    *,
    N,
    K,
    TOPK,
    BLOCK_TILE_SIZE_M=64,
    BLOCK_TILE_SIZE_N=128,
    TILE_K=256,
    E=None,
    SWIGLU_LIMIT=0.0,
    XCD_CHUNK=0,
    PERSIST=0,
    CUS=None,
    CHUNKED=False,
):
    """Build the A8W4 Gate/Up launcher.

    ``N`` = 2 * I (weight rows ``[0, I)`` gate, ``[I, 2I)`` up; ``I % (BLOCK_TILE_SIZE_N/2) == 0``),
    ``K`` = hidden (``K % (2 * TILE_K) == 0``). ``BLOCK_TILE_SIZE_M`` must equal the sorting block.
    Launch arguments: x FP8 [M, K], w and w_delta (``common_a8w4`` layout, uint8), out f32
    [M, TOPK, I] (``M * TOPK * I * 4 < 2**31``), sorted_ids, sorted_weights (unused),
    sorted_expert_ids, num_valid_ids, w_scale f32 [E, N], x_scale f32 [M], then M, task_num, stream.
    ``SWIGLU_LIMIT`` > 0 clamps the dequantized gate and up before SiLU (``common_a8w4.swiglu_clamp``).
    ``XCD_CHUNK`` > 0: a 1-D grid whose workgroup ``L`` (dispatched to XCD ``L % XCDS``) takes the next
    (sorted block, N tile) of chunks of ``XCD_CHUNK`` consecutive blocks dealt to the XCDs in turn, so the N tiles
    of a block (same activation rows) and neighbouring blocks of an expert (same weights) share an L2.
    ``PERSIST`` = 1: the persistent 8-wave ping-pong (module docstring; BM 64, BN 128, TILE_K 128, K % 512 == 0,
    K >= 2560), one workgroup per CU (``CUS`` CUs, by default the current device's) dealing chunks of ``PT_CHUNK``
    sorted blocks to the XCDs; ``XCD_CHUNK`` does not apply to it.
    ``CHUNKED``: ``num_valid_ids`` is a token chunk's descriptor row (``chunks_a8w4``) and the (sorted block, N tile)
    positions are those of its block list (``common_a8w4.chunk_block``; with ``PERSIST`` rule PT11), task_num its
    bound (``chunks_a8w4.chunk_bound``).
    Not cached here: ``aiter.ops.flydsl.moe_a8w4`` caches the launcher per device.
    """
    BM, BN = BLOCK_TILE_SIZE_M, BLOCK_TILE_SIZE_N
    assert BN in (128, 256), "BLOCK_TILE_SIZE_N must be 128 or 256"
    assert (N // 2) % (BN // 2) == 0, f"I={N // 2} must be a multiple of {BN // 2}"
    assert TILE_K in (128, 256), f"TILE_K must be 128 or 256, got {TILE_K}"
    assert K % (2 * TILE_K) == 0, f"K={K} needs an even number of {TILE_K}-wide tiles"
    assert (
        32 <= BM <= 256 and BM % 32 == 0
    ), f"BLOCK_TILE_SIZE_M={BM} must be 32..256, step 32"
    a_lds_size = BM * TILE_K
    assert 2 * a_lds_size <= 64 * 1024, f"A ping-pong needs {2 * a_lds_size} B of LDS"
    if PERSIST:
        assert (BM, BN, TILE_K) == (64, 128, 128), "PERSIST: BM64 BN128 TK128 only"
        assert (
            K % (4 * TILE_K) == 0 and K >= 20 * TILE_K
        ), "PERSIST needs K % 512 == 0, K >= 2560"
        XCD_CHUNK = 0  # its own XCD chunks (PT_CHUNK)

    KB = K // 64
    KQ = a8w4.delta_dwords(K)
    KB_PER_TILE = TILE_K // 64
    A_AHEAD = 2 if K <= 2560 else 1  # rule 2
    WAVES_PER_EU = 4 if BN == 128 and TILE_K == 128 else None  # occupancy
    W_BYTES = a8w4.weight_bytes(N, K)
    D_BYTES = a8w4.delta_bytes(N, K)
    fp8 = fx.Float8E4M3FNUZ
    NUM_N_BLOCKS = (N + BN - 1) // BN
    CHUNK = XCD_CHUNK * NUM_N_BLOCKS  # workgroups of one XCD chunk

    @fx.struct
    class GemmBuffers:
        a_ping: fx.Array[fp8, a_lds_size, 16]
        a_pong: fx.Array[fp8, a_lds_size, 16]

    @fx.union
    class SharedStorage:
        sorted_lds: fx.Array[fx.Int32, 256, 16]
        gemm: GemmBuffers

    TensorWithIndex, _read_sorted_index, _ = make_gemm_helpers(K, fp8, BM, TOPK)

    def _chan_base(lane):
        # First of the 4 channels (of the wave's 16) lane group G = 0, 1, 2, 3 holds after _unpair.
        return ((lane // 16) % 2) * 8 + (lane // 32) * 4

    def _store_silu_f32(
        gate_frag, up_frag, tid, blk_n, contiguous_n, asc_idx, M, p_output
    ):
        # Lane holds channels _chan_base + v of token lane % 16 for each (m, n) MMA tile.
        log2_exp1 = -1.4426950408889634
        I = N // 2
        lane = tid % 64
        wave = tid // 64
        oob = M * (TOPK * I * 4)
        out = fx.rocdl.make_buffer_tensor(
            fx.make_view(
                fx.recast_iter(fx.Float32, fxh._as_ptr(p_output)), fx.make_layout(1, 1)
            ),
            max_size=False,
            num_records_bytes=fx.Int64(oob),
        )
        channel = blk_n * contiguous_n + wave * 16 + _chan_base(lane)
        m_reps = fx.size(fx.get_shape(gate_frag)[1]).to_py_value()
        n_reps = fx.size(fx.get_shape(gate_frag)[2]).to_py_value()
        for n in range_constexpr(n_reps):
            sorted_id = asc_idx[0, n]
            token = sorted_id & 0xFFFFFF
            slot = (sorted_id >> 24) & 0xFF
            row_bytes = (token * TOPK + slot) * (I * 4)
            for m in range_constexpr(m_reps):
                gate = gate_frag[None, m, n].load()
                up = up_frag[None, m, n].load()
                acc = []
                for j in range_constexpr(gate.numel):
                    # Bare v_exp_f32 / v_rcp_f32 (raw rocdl): fx.math.exp2 and the f32 division lower
                    # to the denormal-scaled exp and the correctly rounded divide, several VALU ops more
                    # per element; the SiLU tolerance is met with the approximations.
                    tmp = rocdl.exp2(T.f32, _raw(gate[j] * log2_exp1))
                    acc.append((gate[j] * rocdl.rcp(T.f32, 1.0 + tmp)) * up[j])
                offset = row_bytes + (channel + m * 64) * 4
                # Padding rows carry token id >= M: redirect them past the buffer end.
                offset = (token < M).select(offset, oob)
                a8w4.store_vector(
                    out, Vec.from_elements(acc, fx.Float32), offset, fx.Int32(0)
                )

    def _unpair(c_even, c_odd, tid):
        # Row 4G + v of MFMA p is channel 8 * (G % 2) + 2v + p of the wave's gate (G < 2) or up
        # (G >= 2) block: lanes l and l ^ 32 trade raw accumulators so that the low lane holds gate
        # and up of channels 0..3 of those 8 and the high lane 4..7 (_chan_base).
        lane = tid % 64
        is_up = lane >= 32
        partner = (lane ^ 32) * 4
        m_reps = fx.size(fx.get_shape(c_even)[1]).to_py_value()
        n_reps = fx.size(fx.get_shape(c_even)[2]).to_py_value()
        for m in range_constexpr(m_reps):
            for n in range_constexpr(n_reps):
                ev = c_even[None, m, n].load()
                od = c_odd[None, m, n].load()
                vals = [ev[0], od[0], ev[1], od[1], ev[2], od[2], ev[3], od[3]]
                gate, up = [], []
                for k in range_constexpr(4):
                    keep = is_up.select(vals[4 + k], vals[k])
                    send = is_up.select(vals[k], vals[4 + k])
                    # Raw ds_bpermute with the fixed partner byte address: fx.gpu.shuffle_idx scales the
                    # lane and range-checks it on every call.
                    got = rocdl.ds_bpermute(
                        T.i32, _raw(partner), _raw(send.bitcast(fx.Int32))
                    )
                    got = fx.Int32(got).bitcast(fx.Float32)
                    gate.append(is_up.select(got, keep))
                    up.append(is_up.select(keep, got))
                c_even[None, m, n].store(Vec.from_elements(gate, fx.Float32))
                c_odd[None, m, n].store(Vec.from_elements(up, fx.Float32))

    def _make_1x4_tiled_mma():
        mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, fp8))
        k_perm = fx.make_layout((8, 4, 2), (1, 16, 8))
        tiled_mma = fx.make_tiled_mma(
            mma_atom,
            fx.make_layout((4, 1, 1), (1, 0, 0)),
            fx.make_tile(None, None, k_perm),
        )
        return mma_atom, tiled_mma

    @flyc.jit
    def gemm_1x4(TILE_M, TILE_N, blk_n: int, arg_p_input: fx.Tensor, w_buf, d_buf, lds):
        tid = gpu.thread_idx.x
        contiguous_n = TILE_N // 2

        a_tensor = fx.rocdl.make_buffer_tensor(arg_p_input, max_size=False)
        mma_atom, tiled_mma = _make_1x4_tiled_mma()

        buf_cp_atom_r = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fp8)
        _val_per_thr = 16
        _thrs_k = TILE_K // _val_per_thr
        _thrs_m = 256 // _thrs_k
        # Rows of A loaded and stored to LDS: whole copy passes covering the TILE_M computed rows.
        TILE_M_LD = -(-TILE_M // _thrs_m) * _thrs_m
        a_size_buf = fx.rocdl.make_buffer_tensor(
            fx.make_view(
                fx.get_iter(arg_p_input), fx.make_layout((TILE_M_LD, K), (K, 1))
            ),
            max_size=False,
        )
        a_tile = fx.flat_divide(a_size_buf, fx.make_tile(TILE_M_LD, TILE_K))[
            None, None, 0, None
        ]
        g2r_tv_layout = fx.make_layout(
            ((_thrs_k, _thrs_m), (1, _val_per_thr)),
            ((_thrs_m * _val_per_thr, 1), (1, _thrs_m)),
        )
        a_mem_cp_g2r = fx.make_tiled_copy(
            buf_cp_atom_r, g2r_tv_layout, fx.make_tile(_thrs_m, TILE_K)
        )
        _m_per_wave = _thrs_m // 4
        tiled_copy_sortid_a = fx.make_tiled_copy(
            fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32),
            fx.make_layout(((_thrs_k, _m_per_wave, 4), 1), ((0, 1, _m_per_wave), 0)),
            fx.make_tile(_thrs_m),
        )
        a_index_frag = _read_sorted_index(
            tiled_copy_sortid_a, tid, lds.sorted_lds, index_size=TILE_M_LD
        )
        a_idx = TensorWithIndex(
            a_tensor, TILE_M_LD, TILE_K, a_index_frag, a_mem_cp_g2r, tid
        )
        a_mem_thr = a_mem_cp_g2r.get_slice(tid).partition_S(a_tile)
        a_cp_frag = [
            fx.make_fragment_like(a_mem_thr[None, None, None, 0])
            for _ in range(A_AHEAD)
        ]

        # All indices must be captured before a_ping reuses sorted_lds.
        gpu.barrier()

        swz = fx.SwizzleType.get(3, 4, 3)

        def _tile_view(buf, rows):
            return fx.make_view(
                buf.ptr,
                fx.make_composed_layout(
                    fx.static(swz), fx.make_ordered_layout((rows, TILE_K), order=(1, 0))
                ),
            )

        a_ping = _tile_view(lds.gemm.a_ping, TILE_M_LD)
        a_pong = _tile_view(lds.gemm.a_pong, TILE_M_LD)
        uni_cp_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fp8)
        a_r2s = fx.make_tiled_copy(
            uni_cp_atom, g2r_tv_layout, fx.make_tile(_thrs_m, TILE_K)
        )
        a_lds_w = [
            a_r2s.get_slice(tid).partition_D(a_ping),
            a_r2s.get_slice(tid).partition_D(a_pong),
        ]
        a_cp_frag_retile = [a_r2s.get_slice(tid).retile(frag) for frag in a_cp_frag]

        # MMA reads see K permuted within each 128-K step so that lane group g reads 32-K
        # group g of the step in both 64-K halves h (one FP8 LUT per lane and step):
        # MMA-side K 64*h + 16*g + 8*c + v -> stored K 32*g + 16*h + 8*c + v.
        k_shape = (8, 2, 4, 2, TILE_K // 128)
        k_stride = (1, 8, 32, 16, 128)

        def _read_view(buf):
            return fx.make_view(
                buf.ptr,
                fx.make_composed_layout(
                    fx.static(swz),
                    fx.make_layout((TILE_M, k_shape), (TILE_K, k_stride)),
                ),
            )

        a_lds_r = [
            fx.make_tiled_copy_B(uni_cp_atom, tiled_mma)
            .get_slice(tid)
            .partition_S(_read_view(lds.gemm.a_ping)),
            fx.make_tiled_copy_B(uni_cp_atom, tiled_mma)
            .get_slice(tid)
            .partition_S(_read_view(lds.gemm.a_pong)),
        ]
        a_frag = tiled_mma.make_fragment_B(_tile_view(lds.gemm.a_ping, TILE_M))
        a_frag_retile = (
            fx.make_tiled_copy_B(uni_cp_atom, tiled_mma).get_slice(tid).retile(a_frag)
        )

        w_fake = fx.make_view(
            fx.get_iter(arg_p_input),
            fx.make_layout((contiguous_n, TILE_K), (TILE_K, 1)),
        )
        # Decoded FP8 weight operands of the current tile per MFMA p, each (8, m_reps, (2, k_iters)).
        w_frag = [tiled_mma.make_fragment_A(w_fake), tiled_mma.make_fragment_A(w_fake)]

        c_fake_buf = fx.rocdl.make_buffer_tensor(
            fx.make_view(
                fx.get_iter(arg_p_input),
                fx.make_layout((contiguous_n, TILE_M), (TILE_M, 1)),
            ),
            max_size=False,
        )
        c_fake = fx.flat_divide(c_fake_buf, fx.make_tile(contiguous_n, TILE_M))[
            None, None, 0, 0
        ]
        c_even = tiled_mma.make_fragment_C(c_fake)
        c_odd = tiled_mma.make_fragment_C(c_fake)
        c_even.fill(0)
        c_odd.fill(0)

        num_tiles = K // TILE_K
        _m_reps = fx.size(fx.get_shape(c_even)[1]).to_py_value()
        _n_reps = fx.size(fx.get_shape(c_even)[2]).to_py_value()
        k_iters = KB_PER_TILE

        # Lane (g, i) of wave w: 64-K block g // 2 of the step, layout lane group 2 * (g % 2) + h for
        # half h (+128 B), rows 2 * (i % 8) and + 1 of the gate (i < 8) or up (i >= 8) block; delta
        # half g % 2 and byte 2 * (step % 2) + g // 2 of each row's dword.
        lane = tid % 64
        lane_group = lane // 16
        wave = tid // 64
        up_lane = (lane % 16) // 8
        w_voff = fx.Int32(
            (lane_group // 2) * a8w4.W_BLOCK_BYTES
            + (lane_group % 2) * 256
            + (lane % 8) * 16
            + up_lane * ((N // 32) * KB * a8w4.W_BLOCK_BYTES)
            + wave * (KB * a8w4.W_BLOCK_BYTES)
        )
        d_voff = fx.Int32(
            (lane_group % 2) * 64
            + (lane % 8) * 8
            + up_lane * ((N // 32) * KQ * a8w4.D_BLOCK_BYTES)
            + wave * (KQ * a8w4.D_BLOCK_BYTES)
        )
        lut_sel = [fx.Uint32((lane_group // 2 + 2 * v) * 0x01010101) for v in range(2)]
        # FP8 LUT of the latest decoded step per [row p][m] (reused by its second half).
        lut_regs = [
            [
                fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Uint32)
                for _ in range(_m_reps)
            ]
            for _ in range(2)
        ]
        # Raw FP4 dwords (row 2j: 0..1, row 2j+1: 2..3) per [slot][m][ki] and the two rows' delta
        # dwords per [slot][m]; slot = tile parity.
        w_regs = [
            [
                [
                    fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Uint32)
                    for _ in range(k_iters)
                ]
                for _ in range(_m_reps)
            ]
            for _ in range(2)
        ]
        d_regs = [
            [
                fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Uint32)
                for _ in range(_m_reps)
            ]
            for _ in range(2)
        ]

        def load16(buffer, voff, soff):
            packet = fxh.BufferTensor(
                fx.make_view(fx.get_iter(buffer), fx.make_layout(16, 1))
            )
            return packet.load(voffset_bytes=voff, soffset_bytes=soff).bitcast(
                fx.Uint32
            )

        def row_block16(m):
            return blk_n * (contiguous_n // 16) + m * 4

        def load_weights(slot, k_tile):
            kb0 = k_tile * KB_PER_TILE
            for m in range_constexpr(_m_reps):
                rb = row_block16(m)
                for ki in range_constexpr(k_iters):
                    # Half ki % 2 of the 128-K step starting at 64-K block kb0 + ki - ki % 2.
                    w_regs[slot][m][ki].store(
                        load16(
                            w_buf,
                            w_voff,
                            fx.Int32(
                                (rb * KB + kb0 + ki - ki % 2) * a8w4.W_BLOCK_BYTES
                                + (ki % 2) * 128
                            ),
                        )
                    )
                if const_expr(KB_PER_TILE == 2 and slot == 1):
                    d_regs[1][m].store(d_regs[0][m].load())
                else:
                    d_regs[slot][m].store(
                        a8w4.load_dwordx2(
                            d_buf,
                            d_voff,
                            fx.Int32((rb * KQ + kb0 // 4) * a8w4.D_BLOCK_BYTES),
                        )
                    )

        def decode_weights(slot, parity, ki):
            # parity = tile index % 2 (static: ping tiles are even); the first half of a
            # 128-K step builds the LUTs, the second half reuses them. Row p feeds MFMA p.
            step_parity = ((parity * KB_PER_TILE + ki) // 2) % 2
            for m in range_constexpr(_m_reps):
                if const_expr(ki % 2 == 0):
                    deltas = d_regs[slot][m].load()
                    luts = [
                        a8w4.fp8_lut(deltas[p], lut_sel[step_parity]) for p in range(2)
                    ]
                    for p in range_constexpr(2):
                        lut_regs[p][m].store(
                            Vec.from_elements(list(luts[p]), fx.Uint32)
                        )
                else:
                    luts = []
                    for p in range_constexpr(2):
                        held = lut_regs[p][m].load()
                        luts.append((held[0], held[1]))
                raw = w_regs[slot][m][ki].load()
                for p in range_constexpr(2):
                    for c in range_constexpr(2):
                        w_frag[p][None, m, (c, ki)].store(
                            a8w4.fp4x8_to_fp8(raw[2 * p + c], luts[p])
                        )

        mfma_per_ki = 4 * _m_reps * _n_reps
        dsrd_per_ki = TILE_M // 16

        def valu_for(ki):
            # Region ki decodes block ki + 1 (or the next tile's block 0); first halves add the LUT.
            return 2 * _m_reps * (20 if (ki + 1) % 2 == 0 else 16)

        a_vmem_cnt = TILE_M_LD * TILE_K // (256 * 16)
        # Per weight slot (rule 4: with TILE_K 128 slot 1 loads no deltas).
        w_vmem_cnt = [
            _m_reps * (k_iters + 1),
            _m_reps * (k_iters + int(KB_PER_TILE != 2)),
        ]

        def hot_loop_scheduler(issue_a, has_next, n_w):
            # Next-tile A loads go out with the first MFMAs, the weight loads of the tile after it
            # with the first MFMAs of the last block; the next 64-K block's LDS reads and FP4
            # decode hide under the current block's MFMAs (the last block decodes the next tile's
            # first block); LDS writes close the stage.
            valu = 0x002
            n_a = a_vmem_cnt * int(issue_a)
            n_dswr = a_vmem_cnt * int(has_next)
            rocdl.sched_dsrd(dsrd_per_ki)
            for ki in range_constexpr(k_iters):
                last = ki + 1 == k_iters
                valu_per_ki = valu_for(ki)
                for j in range_constexpr(mfma_per_ki):
                    rocdl.sched_mfma(1)
                    if const_expr((ki == 0 and j < n_a) or (last and j < n_w)):
                        rocdl.sched_vmem(1)
                    if const_expr(not last or has_next):
                        cnt = (valu_per_ki * (j + 1)) // mfma_per_ki - (
                            valu_per_ki * j
                        ) // mfma_per_ki
                        if const_expr(cnt > 0):
                            rocdl.sched_group_barrier(valu, cnt, 0)
                    if const_expr(not last and j % 2 == 1 and j // 2 < dsrd_per_ki):
                        rocdl.sched_dsrd(1)
                    if const_expr(last and j >= mfma_per_ki - n_dswr):
                        rocdl.sched_dswr(1)

        def pipeline_stage(read_i, k_cur, k_next, has_next, ahead=None):
            # ahead: tile k_cur + 2, whose weights reuse this tile's slot once its last block is
            # decoded, a whole stage before the end of the next stage decodes their first block
            # (with A_AHEAD 2 its A also goes to this tile's A slot, freed when A(k_cur) went to
            # LDS).
            write_i = read_i ^ 1
            issue_a = (ahead is not None) if A_AHEAD == 2 else has_next
            if const_expr(issue_a):
                if const_expr(A_AHEAD == 2):
                    a_idx.copy(buf_cp_atom_r, ahead, a_cp_frag[read_i])
                else:
                    a_idx.copy(buf_cp_atom_r, k_next, a_cp_frag[0])
            for ki in range_constexpr(k_iters):
                fx.copy(
                    uni_cp_atom,
                    a_lds_r[read_i][None, None, ki],
                    a_frag_retile[None, None, ki],
                )
                if const_expr(ki > 0):
                    decode_weights(read_i, read_i, ki)
                if const_expr(ki + 1 == k_iters and ahead is not None):
                    load_weights(read_i, ahead)
                for n in range_constexpr(_n_reps):
                    for m in range_constexpr(_m_reps):
                        for k in range_constexpr(2):
                            fx.mma_atom_call(
                                mma_atom,
                                c_even[None, m, n],
                                w_frag[0][None, m, (k, ki)],
                                a_frag[None, n, (k, ki)],
                                c_even[None, m, n],
                            )
                            fx.mma_atom_call(
                                mma_atom,
                                c_odd[None, m, n],
                                w_frag[1][None, m, (k, ki)],
                                a_frag[None, n, (k, ki)],
                                c_odd[None, m, n],
                            )
            if const_expr(has_next):
                decode_weights(write_i, write_i, 0)
                fx.copy(
                    uni_cp_atom, a_cp_frag_retile[write_i % A_AHEAD], a_lds_w[write_i]
                )
            hot_loop_scheduler(
                issue_a, has_next, w_vmem_cnt[read_i] if ahead is not None else 0
            )
            rocdl.sched_barrier(0)
            gpu.barrier()

        a_idx.copy(buf_cp_atom_r, fx.Int32(0), a_cp_frag[0])
        load_weights(0, fx.Int32(0))
        rocdl.s_waitcnt(vmcnt=0)
        load_weights(1, fx.Int32(1))
        fx.copy(uni_cp_atom, a_cp_frag_retile[0], a_lds_w[0])
        if const_expr(A_AHEAD == 2):
            a_idx.copy(buf_cp_atom_r, fx.Int32(1), a_cp_frag[1])
        decode_weights(0, 0, 0)
        gpu.barrier()

        acc_init = [c_even.load(), c_odd.load()]
        results = acc_init
        for iv, state in range(0, num_tiles // 2 - 1, 1, init=acc_init):
            c_even.store(state[0])
            c_odd.store(state[1])
            kb = fx.Int32(iv * 2)
            pipeline_stage(0, kb, kb + 1, True, kb + 2)
            pipeline_stage(1, kb + 1, kb + 2, True, kb + 3)
            results = yield [c_even.load(), c_odd.load()]
        c_even.store(results[0])
        c_odd.store(results[1])
        kb = fx.Int32(num_tiles - 2)
        pipeline_stage(0, kb, kb + 1, True)
        pipeline_stage(1, kb + 1, fx.Int32(0), False)
        return c_even, c_odd

    def _apply_dequant(
        c_gate_frag,
        c_up_frag,
        tid,
        expert_id,
        blk_n,
        contiguous_n,
        asc_idx,
        M,
        p_w_scale,
        p_a_scale,
    ):
        m_reps = fx.size(fx.get_shape(c_gate_frag)[1]).to_py_value()
        n_reps = fx.size(fx.get_shape(c_gate_frag)[2]).to_py_value()
        scale_gate = fx.make_view(
            fxh._as_ptr(p_w_scale) + expert_id * N + blk_n * contiguous_n,
            fx.make_layout(contiguous_n, 1),
        )
        scale_up = fx.make_view(
            fxh._as_ptr(p_w_scale) + expert_id * N + N // 2 + blk_n * contiguous_n,
            fx.make_layout(contiguous_n, 1),
        )
        cp_atom_scale = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
        # Thread (t, G, w) loads channels 16w + _chan_base + v of each 64-channel group.
        scale_copy = fx.make_tiled_copy(
            cp_atom_scale,
            fx.make_layout(((16, (2, 2), 4), 4), ((0, (8, 4), 16), 1)),
            fx.make_tile(64),
        )
        sg_thr = scale_copy.get_slice(tid).partition_S(scale_gate)
        su_thr = scale_copy.get_slice(tid).partition_S(scale_up)
        gate_scale = fx.make_fragment_like(sg_thr)
        up_scale = fx.make_fragment_like(su_thr)
        fx.copy(cp_atom_scale, sg_thr, gate_scale)
        fx.copy(cp_atom_scale, su_thr, up_scale)

        a_scale_tensor = fx.rocdl.make_buffer_tensor(
            fx.make_view(
                fx.recast_iter(fx.Float32, fxh._as_ptr(p_a_scale)), fx.make_layout(M, 1)
            ),
            max_size=False,
        )
        a_sc_n = [
            a_scale_tensor[asc_idx[0, n] & 0xFFFFFF] for n in range_constexpr(n_reps)
        ]
        for m in range_constexpr(m_reps):
            sg_v = gate_scale[None, m].load()
            su_v = up_scale[None, m].load()
            for n in range_constexpr(n_reps):
                a_sc = a_sc_n[n]
                cg = c_gate_frag[None, m, n].load()
                cu = c_up_frag[None, m, n].load()
                cg_items = []
                cu_items = []
                for v in range_constexpr(4):
                    g, u = a8w4.swiglu_clamp(
                        cg[v] * sg_v[v] * a_sc, cu[v] * su_v[v] * a_sc, SWIGLU_LIMIT
                    )
                    cg_items.append(g)
                    cu_items.append(u)
                c_gate_frag[None, m, n].store(Vec.from_elements(cg_items, fx.Float32))
                c_up_frag[None, m, n].store(Vec.from_elements(cu_items, fx.Float32))

    # ==================== PERSIST: persistent 8-wave ping-pong, two 4-wave group streams per CU ====================
    # Staged A tiles (slot = tile parity), raw weight tiles (slot = tile % 4, rule PT2), K tiles per loop iteration
    # (every static slot / buffer index repeats).
    PT_A_SLOTS, PT_W_SLOTS, PT_UNROLL = 2, 4, 4
    # Leading K tiles of an item whose stages carry the previous item's epilogue and the metadata (rule PT6).
    PT_HEAD = 16
    PT_CUS = (CUS or fxh.get_cu_num()) if PERSIST else a8w4.XCDS
    PT_WGS = (
        PT_CUS - PT_CUS % a8w4.XCDS
    )  # persistent workgroups: one per CU, a multiple of the XCDs
    PT_SPX = 2 * PT_WGS // a8w4.XCDS  # group streams per XCD
    pt_chunk = PT_CHUNK  # sorted blocks per XCD chunk
    NT = NUM_N_BLOCKS
    pt_ahead = PT_AHEAD
    # Head plan (rule PT6): row block n of the previous item: send selects in compute stage 3n, the ds_bpermute swap
    # in memory stage 3n + 1, pick + dequant in compute stages 3n + 1 .. 3n + 2, SiLU in 3n + 2 .. 3n + 3, the
    # 16-byte store in memory stage 3n + 5.
    PT_EPI_COMP = {}
    for _n in range(4):
        for _s, _ops in (
            (0, [("send", None)]),
            (1, [("pick", None), ("deq", 0), ("deq", 1)]),
            (2, [("deq", 2), ("deq", 3), ("silu", 0), ("silu", 1)]),
            (3, [("silu", 2), ("silu", 3)]),
        ):
            PT_EPI_COMP.setdefault(3 * _n + _s, []).extend(
                (op, _n, ch) for op, ch in _ops
            )
    PT_EPI_SWAP = {3 * n + 1: n for n in range(4)}
    PT_EPI_STORE = {3 * n + 5: n for n in range(4)}
    # Metadata (rule PT8), at most two extra VMEM per memory stage, by step (tail steps T0 .. T3 are -4 .. -1):
    # loads after the stage's tile loads ("late": the next item's gather ids, the expert two items ahead, this item's
    # ids and x_scale), LDS broadcasts before the stage's reads ("pre"), VALU in the compute stage ("comp", with its
    # VALU count: x_scale offsets, the next item's gather offsets, the epilogue rows' store offsets).
    PT_META_LATE = {2: ["ids_nxt"], 3: ["e2"], 6: ["ids_all"], 9: ["asc_all"]}
    PT_META_PRE = {-4: ["bcast_ids"], -3: ["bcast_asc"]}
    PT_META_COMP = {
        8: [("as_all", 2)],
        12: [("gather", 6)],
        -4: [("rows01", 16)],
        -3: [("rows23", 16)],
    }
    PT_META_LOADS = {"e2": 1, "ids_nxt": 2, "ids_all": 1, "asc_all": 1}
    if CHUNKED:
        # Rule PT11: the block list entry of the item two ahead, read into an SGPR before the expert id load ("e2").
        PT_META_LATE = {0: ["blk2"], **PT_META_LATE}
        PT_META_COMP = {2: [("b2", 1)], **PT_META_COMP}
        PT_META_LOADS = {**PT_META_LOADS, "blk2": 1}

    assert (
        pt_chunk > 0 and pt_chunk & (pt_chunk - 1) == 0
    ), "PT_CHUNK must be a power of 2"

    def _pt_block(lb, xcd):
        # Local block lb of XCD xcd -> sorted block: blocks in chunks of pt_chunk dealt to the XCDs in turn.
        return (
            (lb >> (pt_chunk.bit_length() - 1)) * (a8w4.XCDS * pt_chunk)
            + xcd * pt_chunk
            + (lb & (pt_chunk - 1))
        )

    def _pt_next(lb, n):
        # (local block, N tile) of local item t -> of item t + PT_SPX (an XCD's items block-major), without a
        # division: PT_SPX // NT blocks and PT_SPX % NT N tiles further, carrying one block on N tile overflow.
        n2 = n + PT_SPX % NT
        wrap = n2 >= NT
        return (
            lb + PT_SPX // NT + wrap.select(fx.Int32(1), fx.Int32(0)),
            wrap.select(n2 - NT, n2),
        )

    @flyc.jit
    def gemm_pt(
        group,
        gtid,
        q,
        xcd,
        n_items,
        arg_p_input: fx.Tensor,
        a_base,
        M,
        task_num,
        p_output,
        p_w_scale,
        p_a_scale,
        p_weight,
        p_w_delta,
        p_sorted_ids,
        p_sorted_expert_ids,
        p_desc,
    ):
        # One group stream: items q, q + PT_SPX, ... of its XCD, each a sorted block's 64 rows by one N tile.
        # a_base: LDS pointer of the group's A ping buffer (pong follows). CHUNKED: p_desc the chunk's descriptor
        # row, and the items' blocks are positions of its block list (rule PT11).
        TILE_M = BM
        contiguous_n = BN // 2
        I = N // 2
        a_tensor = fx.rocdl.make_buffer_tensor(arg_p_input, max_size=False)
        mma_atom, tiled_mma = _make_1x4_tiled_mma()
        buf_cp_atom_r = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fp8)
        uni_cp_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fp8)
        _val_per_thr = 16
        _thrs_k = TILE_K // _val_per_thr
        _thrs_m = 256 // _thrs_k
        A_PASSES = TILE_M // _thrs_m
        g2r_tv_layout = fx.make_layout(
            ((_thrs_k, _thrs_m), (1, _val_per_thr)),
            ((_thrs_m * _val_per_thr, 1), (1, _thrs_m)),
        )
        a_size_buf = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.get_iter(arg_p_input), fx.make_layout((TILE_M, K), (K, 1))),
            max_size=False,
        )
        a_tile = fx.flat_divide(a_size_buf, fx.make_tile(TILE_M, TILE_K))[
            None, None, 0, None
        ]
        a_mem_cp_g2r = fx.make_tiled_copy(
            buf_cp_atom_r, g2r_tv_layout, fx.make_tile(_thrs_m, TILE_K)
        )
        a_mem_thr = a_mem_cp_g2r.get_slice(gtid).partition_S(a_tile)
        a_stage = [
            fx.make_fragment_like(a_mem_thr[None, None, None, 0])
            for _ in range(PT_A_SLOTS)
        ]
        # The g2r layout: thread t loads row t // 8 + 32 j (pass j), K bytes 16 (t % 8) of a tile. Loop-invariant
        # VGPR parts; the item's rows come with its ids, the K tile goes in the SGPR soffset (rule PT1).
        a_lane_row = gtid // _thrs_k
        a_lane_k = (gtid % _thrs_k) * _val_per_thr
        a_packet = fxh.BufferTensor(
            fx.make_view(fx.get_iter(a_tensor), fx.make_layout(16, 1))
        )
        lane = gtid % 64
        lane_group = lane // 16
        wave = gtid // 64
        # Sorted ids and expert ids of every block (task_num blocks): an item's at its block's SGPR offset.
        ids_buf = fx.rocdl.make_buffer_tensor(
            fx.make_view(
                fx.recast_iter(fx.Int32, fxh._as_ptr(p_sorted_ids)),
                fx.make_layout(1, 1),
            ),
            max_size=False,
            num_records_bytes=fx.Int64(task_num) * (BM * 4),
        )
        eid_buf = fx.rocdl.make_buffer_tensor(
            fx.make_view(
                fx.recast_iter(fx.Int32, fxh._as_ptr(p_sorted_expert_ids)),
                fx.make_layout(1, 1),
            ),
            max_size=False,
            num_records_bytes=fx.Int64(task_num) * 4,
        )
        if const_expr(CHUNKED):
            # The chunk's block list (rule PT11; task_num: the call's sorted blocks, which bound its entries).
            desc_buf = fx.rocdl.make_buffer_tensor(
                fx.make_view(
                    fx.recast_iter(fx.Int32, fxh._as_ptr(p_desc)), fx.make_layout(1, 1)
                ),
                max_size=False,
                num_records_bytes=fx.Int64(task_num + DESC_WORDS) * 4,
            )
        gather_ids_voff = [
            fx.Int32((a_lane_row + _thrs_m * j) * 4) for j in range(A_PASSES)
        ]
        # Rows lane % 16 + 16 n of the epilogue (the MFMA output column of each 16-row block).
        # Lane l loads the id of row l (one load per item), and reads row lane % 16 + 16 n's from lane
        # lane % 16 + 16 n (ds_bpermute byte address) for its epilogue rows (rule PT8).
        all_ids_voff = [fx.Int32(lane * 4)]
        bcast_addr = [fx.Int32((lane % 16 + 16 * n) * 4) for n in range(BM // 16)]
        zero_voff = fx.Int32(0)

        swz = fx.SwizzleType.get(3, 4, 3)

        def _tile_view(ptr, rows):
            return fx.make_view(
                ptr,
                fx.make_composed_layout(
                    fx.static(swz), fx.make_ordered_layout((rows, TILE_K), order=(1, 0))
                ),
            )

        k_shape = (8, 2, 4, 2, TILE_K // 128)
        k_stride = (1, 8, 32, 16, 128)

        def _read_view(ptr):
            return fx.make_view(
                ptr,
                fx.make_composed_layout(
                    fx.static(swz),
                    fx.make_layout((TILE_M, k_shape), (TILE_K, k_stride)),
                ),
            )

        a_bufs = [a_base, a_base + a_lds_size]
        a_r2s = fx.make_tiled_copy(
            uni_cp_atom, g2r_tv_layout, fx.make_tile(_thrs_m, TILE_K)
        )
        a_lds_w = [
            a_r2s.get_slice(gtid).partition_D(_tile_view(p, TILE_M)) for p in a_bufs
        ]
        a_stage_r2s = [a_r2s.get_slice(gtid).retile(frag) for frag in a_stage]
        a_lds_r = [
            fx.make_tiled_copy_B(uni_cp_atom, tiled_mma)
            .get_slice(gtid)
            .partition_S(_read_view(p))
            for p in a_bufs
        ]
        a_frag = tiled_mma.make_fragment_B(_tile_view(a_bufs[0], TILE_M))
        a_frag_retile = (
            fx.make_tiled_copy_B(uni_cp_atom, tiled_mma).get_slice(gtid).retile(a_frag)
        )

        w_fake = fx.make_view(
            fx.get_iter(arg_p_input),
            fx.make_layout((contiguous_n, TILE_K), (TILE_K, 1)),
        )
        # Decoded weights per [set][p]: the 64-K block 0 of tile k in set k % 2 (decoded a stage ahead while block 0
        # of tile k - 1 still reads the other set), block 1 in set 0 (rule PT5).
        w_frags = [
            [tiled_mma.make_fragment_A(w_fake), tiled_mma.make_fragment_A(w_fake)]
            for _ in range(2)
        ]
        c_fake_buf = fx.rocdl.make_buffer_tensor(
            fx.make_view(
                fx.get_iter(arg_p_input),
                fx.make_layout((contiguous_n, TILE_M), (1, contiguous_n)),
            ),
            max_size=False,
        )
        c_fake = fx.flat_divide(c_fake_buf, fx.make_tile(contiguous_n, TILE_M))[
            None, None, 0, 0
        ]
        c_even = tiled_mma.make_fragment_C(c_fake)
        c_odd = tiled_mma.make_fragment_C(c_fake)
        c_even.fill(0)
        c_odd.fill(0)

        num_tiles = K // TILE_K
        _m_reps = fx.size(fx.get_shape(c_even)[1]).to_py_value()
        _n_reps = fx.size(fx.get_shape(c_even)[2]).to_py_value()
        k_iters = KB_PER_TILE
        assert _m_reps == 1, "PERSIST: one 16-row gate / up block per wave (BN 128)"

        # Weight lanes as in gemm_1x4 (wave = the wave within the group): lanes 0..7 / 8..15 of a lane group read
        # 128 contiguous bytes of the gate / up block (rule PT9).
        row_pair = lane % 8
        up_lane = (lane % 16) // 8
        w_voff = fx.Int32(
            (lane_group // 2) * a8w4.W_BLOCK_BYTES
            + (lane_group % 2) * 256
            + row_pair * 16
            + up_lane * ((N // 32) * KB * a8w4.W_BLOCK_BYTES)
            + wave * (KB * a8w4.W_BLOCK_BYTES)
        )
        d_voff = fx.Int32(
            (lane_group % 2) * 64
            + row_pair * 8
            + up_lane * ((N // 32) * KQ * a8w4.D_BLOCK_BYTES)
            + wave * (KQ * a8w4.D_BLOCK_BYTES)
        )
        chan_lane = wave * 16 + _chan_base(lane)
        is_up = lane >= 32
        partner = fx.Int32((lane ^ 32) * 4)
        lut_sel = [fx.Uint32((lane_group // 2 + 2 * v) * 0x01010101) for v in range(2)]
        lut_regs = [
            fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Uint32) for _ in range(2)
        ]
        # Raw FP4 dwords per [slot][ki]; delta dwords per [slot] on even slots (rule PT4).
        w_regs = [
            [
                fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Uint32)
                for _ in range(k_iters)
            ]
            for _ in range(PT_W_SLOTS)
        ]
        d_regs = [
            fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Uint32)
            for _ in range(PT_W_SLOTS)
        ]

        def load16(buffer, voff, soff):
            packet = fxh.BufferTensor(
                fx.make_view(fx.get_iter(buffer), fx.make_layout(16, 1))
            )
            return packet.load(voffset_bytes=voff, soffset_bytes=soff).bitcast(
                fx.Uint32
            )

        def load_a_g2r(slot, k_off, voff, packet):
            # k_off: the K tile's byte offset (SGPR).
            for j in range_constexpr(A_PASSES):
                a_stage[slot][None, j, 0].store(
                    packet.load(voffset_bytes=voff[j], soffset_bytes=k_off)
                )

        def load_w_g2r(slot, w_base, d_base, k_tile, wb, db):
            # w_base / d_base: the item's N tile offset in the weight / delta (SGPR, rule PT10); k_tile static or
            # dynamic.
            kb0 = k_tile * KB_PER_TILE
            for ki in range_constexpr(k_iters):
                w_regs[slot][ki].store(
                    load16(
                        wb,
                        w_voff,
                        w_base
                        + (kb0 + ki - ki % 2) * a8w4.W_BLOCK_BYTES
                        + (ki % 2) * 128,
                    )
                )
            if const_expr(slot % 2 == 0):
                d_regs[slot].store(
                    a8w4.load_dwordx2(
                        db, d_voff, d_base + (kb0 // 4) * a8w4.D_BLOCK_BYTES
                    )
                )

        def decode_w(slot, ki):
            # W(k, ki) of the tile in raw slot ``slot`` (the prologue's W(0, 0), set 0): as gemm_1x4's decode_weights.
            if const_expr(ki % 2 == 0):
                deltas = d_regs[slot - slot % 2].load()
                luts = [a8w4.fp8_lut(deltas[p], lut_sel[slot % 2]) for p in range(2)]
                for p in range_constexpr(2):
                    lut_regs[p].store(Vec.from_elements(list(luts[p]), fx.Uint32))
            else:
                luts = []
                for p in range_constexpr(2):
                    held = lut_regs[p].load()
                    luts.append((held[0], held[1]))
            raw = w_regs[slot][ki].load()
            for p in range_constexpr(2):
                for c in range_constexpr(2):
                    w_frags[0][p][None, 0, (c, ki)].store(
                        a8w4.fp4x8_to_fp8(raw[2 * p + c], luts[p])
                    )

        def decode_units(slot, ki, wset):
            # W(k, ki) as VALU units of 4 (rule PT5): the LUT of each row p (even ki), then each FP4 dword's even /
            # odd FP8 dword (common_a8w4.fp4x8_to_fp8 in two halves: the same operations).
            units = []
            sign = fx.Uint32(0x80808080)
            mag = fx.Uint32(0x07070707)
            half = {}
            if const_expr(ki % 2 == 0):
                for p in range_constexpr(2):

                    def lut(p=p):
                        deltas = d_regs[slot - slot % 2].load()
                        lo, hi = a8w4.fp8_lut(deltas[p], lut_sel[slot % 2])
                        lut_regs[p].store(Vec.from_elements([lo, hi], fx.Uint32))

                    units.append((lut, 4))
            for p in range_constexpr(2):
                for c in range_constexpr(2):

                    def even(p=p, c=c):
                        held = lut_regs[p].load()
                        raw = fx.Uint32(w_regs[slot][ki].load()[2 * p + c])
                        half[(p, c)] = ((raw << 4) & sign) | a8w4._perm(
                            held[1], held[0], raw & mag
                        )

                    def odd(p=p, c=c):
                        held = lut_regs[p].load()
                        raw = fx.Uint32(w_regs[slot][ki].load()[2 * p + c])
                        o = (raw & sign) | a8w4._perm(
                            held[1], held[0], (raw >> 4) & mag
                        )
                        w_frags[wset][p][None, 0, (c, ki)].store(
                            Vec.from_elements([half[(p, c)], o], fx.Uint32).bitcast(fp8)
                        )

                    units += [(even, 4), (odd, 4)]
            return units

        # MFMA order of a compute stage (rule PT5): each accumulator's MFMAs keep gemm_1x4's order either way; the
        # K halves outermost (an accumulator's two MFMAs of a 64-K block 8 apart) when the item has no body loop.
        k_outer = num_tiles == PT_HEAD + PT_UNROLL

        def emit_stage(wset, units, n_first):
            # The stage's 32 MFMAs (gemm_1x4's per-accumulator order: block 0 from set ``wset``, block 1 from set 0)
            # with ``units`` placed between them in source order, evenly by VALU count; the first ``n_first`` units
            # (the decode of block 1) land before block 1. Returns the even VALU pattern for the sched_group_barrier
            # hints (rule PT5).
            if const_expr(k_outer):
                mm = [
                    (ki, n, k)
                    for ki in range(k_iters)
                    for k in range(2)
                    for n in range(_n_reps)
                ]
            else:
                mm = [
                    (ki, n, k)
                    for ki in range(k_iters)
                    for n in range(_n_reps)
                    for k in range(2)
                ]
            n_mfma = 2 * len(mm)
            slot = _pt_slots([u[1] for u in units], n_mfma)
            assert all(
                s < n_mfma // 2 - 1 for s in slot[:n_first]
            ), "block 1's decode must precede block 1"
            for i in range_constexpr(len(mm)):
                ki, n, k = mm[i]
                for p in range_constexpr(2):
                    fx.mma_atom_call(
                        mma_atom,
                        (c_even, c_odd)[p][None, 0, n],
                        w_frags[wset if ki == 0 else 0][p][None, 0, (k, ki)],
                        a_frag[None, n, (k, ki)],
                        (c_even, c_odd)[p][None, 0, n],
                    )
                    for u in range_constexpr(len(units)):
                        if const_expr(slot[u] == 2 * i + p):
                            units[u][0]()
            total = sum(u[1] for u in units)
            return [
                (total * (j + 1)) // n_mfma - (total * j) // n_mfma
                for j in range(n_mfma)
            ]

        n_dswr = A_PASSES  # ds_write_b128 of one staged A tile per lane
        vmcnt = _pt_vmcnt(
            num_tiles,
            A_PASSES,
            {num_tiles - 1: 2},
            {
                k: int(k in PT_EPI_STORE)
                + sum(PT_META_LOADS[m] for m in PT_META_LATE.get(k, []))
                + sum(PT_META_LOADS[m] for m in PT_META_LATE.get(k - num_tiles, []))
                for k in range(num_tiles)
            },
            pt_ahead,
        )
        assert num_tiles >= PT_HEAD + PT_UNROLL and max(PT_EPI_STORE) < PT_HEAD
        assert max(PT_META_LATE) < PT_HEAD - 1
        assert all(
            vmcnt[k] == vmcnt[PT_HEAD + (k - PT_HEAD) % PT_UNROLL]
            for k in range(PT_HEAD, num_tiles - PT_UNROLL)
        ), "loop-body vmcnt budgets must repeat every PT_UNROLL tiles"

        # ---- Epilogue of an item (rule PT6): dequant, SwiGLU limit, SiLU(gate) * up, store; as _apply_dequant /
        # _store_silu_f32 element by element (same operations, same order). ----
        oob = M * (TOPK * I * 4)
        log2_exp1 = -1.4426950408889634
        as_buf = fx.rocdl.make_buffer_tensor(
            fx.make_view(
                fx.recast_iter(fx.Float32, fxh._as_ptr(p_a_scale)), fx.make_layout(M, 1)
            ),
            max_size=False,
        )
        # Per-channel factors of the item being finished (gate, up), loaded at its last step.
        sc_regs = [
            fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32) for _ in range(2)
        ]
        c_prev = [fx.make_fragment_like(c_even), fx.make_fragment_like(c_odd)]

        def ws_packet_of(expert):
            ws_buf = fx.rocdl.make_buffer_tensor(
                fx.make_view(fxh._as_ptr(p_w_scale) + expert * N, fx.make_layout(N, 1)),
                max_size=False,
                num_records_bytes=N * 4,
            )
            return fxh.BufferTensor(
                fx.make_view(fx.get_iter(ws_buf), fx.make_layout(4, 1))
            )

        def load_scales(packet, n_tile):
            voff = fx.Int32(chan_lane * 4)
            sc_regs[0].store(
                packet.load(
                    voffset_bytes=voff,
                    soffset_bytes=fx.Int32(n_tile * (contiguous_n * 4)),
                )
            )  # VMEM s_gate(n)
            sc_regs[1].store(
                packet.load(
                    voffset_bytes=voff,
                    soffset_bytes=fx.Int32((I + n_tile * contiguous_n) * 4),
                )
            )  # VMEM s_up(n)

        def load_ids(block, voffs):
            # Sorted ids of rows voffs / 4 of ``block`` (SGPR block offset, rule PT8).
            soff = fx.Int32(block * (BM * 4))
            return [
                fx.Int32(a8w4.load_dword(ids_buf, voffs[i], soff)[0])
                for i in range_constexpr(len(voffs))
            ]

        def load_expert(block):
            return fx.Int32(a8w4.load_dword(eid_buf, zero_voff, fx.Int32(block * 4))[0])

        def load_block(pos):
            # CHUNKED: the sorted block at position pos of the chunk's block list (rule PT11).
            word = fx.Int32((pos + DESC_WORDS) * 4)
            return fx.Int32(a8w4.load_dword(desc_buf, zero_voff, word)[0])

        def uniform(value):
            return fx.Int32(rocdl.readfirstlane(T.i32, _raw(fx.Int32(value))))

        def gather_voff(ids):
            # A gather offsets of an item's rows; a padding row (token >= M) reads past the activations: 0.
            return [
                fx.Int32((ids[j] & 0xFFFFFF) * K + a_lane_k) for j in range(A_PASSES)
            ]

        def epi_row(sid):
            # Store offset of one epilogue row.
            token = sid & 0xFFFFFF
            slot = (sid >> 24) & 0xFF
            row = (token * TOPK + slot) * (I * 4) + chan_lane * 4
            # Padding rows (token >= M) store past the buffer end, where the range check drops them.
            return fx.Int32((token < M).select(row, oob))

        def epi_swap(ep, n):
            # LDS (memory stage): raw ds_bpermute with the fixed partner byte address (as _unpair), row block n.
            for kk in range_constexpr(4):
                ep[("got", n, kk)] = fx.Int32(
                    rocdl.ds_bpermute(
                        T.i32,
                        _raw(partner),
                        _raw(ep[("send", n, kk)].bitcast(fx.Int32)),
                    )
                ).bitcast(fx.Float32)

        def epi_units(ep, ops):
            units = []
            for op, n, ch in ops:
                if const_expr(op == "send"):

                    def send(n=n):
                        # Lanes l and l ^ 32 keep half of row block n's raw accumulators and send the other half.
                        ev = c_prev[0][None, 0, n].load()
                        od = c_prev[1][None, 0, n].load()
                        vals = [ev[0], od[0], ev[1], od[1], ev[2], od[2], ev[3], od[3]]
                        for kk in range_constexpr(4):
                            ep[("keep", n, kk)] = is_up.select(vals[4 + kk], vals[kk])
                            ep[("send", n, kk)] = is_up.select(vals[kk], vals[4 + kk])

                    units.append((send, 8))
                elif const_expr(op == "pick"):

                    def pick(n=n):
                        # Gate / up of 4 channels per lane (_chan_base).
                        for kk in range_constexpr(4):
                            kp, g = ep[("keep", n, kk)], ep[("got", n, kk)]
                            ep[("g0", n, kk)] = is_up.select(g, kp)
                            ep[("u0", n, kk)] = is_up.select(kp, g)

                    units.append((pick, 8))
                elif const_expr(op == "deq"):

                    def deq(n=n, ch=ch):
                        sg = sc_regs[0].load()
                        su = sc_regs[1].load()
                        ep[("g", n, ch)], ep[("u", n, ch)] = a8w4.swiglu_clamp(
                            ep[("g0", n, ch)] * sg[ch] * ep["a_sc"][n],
                            ep[("u0", n, ch)] * su[ch] * ep["a_sc"][n],
                            SWIGLU_LIMIT,
                        )

                    # 4 v_mul (+ v_min, v_med3 with the SwiGLU limit)
                    units.append((deq, 6 if SWIGLU_LIMIT > 0 else 4))
                else:

                    def silu(n=n, ch=ch):
                        # Bare v_exp_f32 / v_rcp_f32 (raw rocdl) as _store_silu_f32.
                        g, u = ep[("g", n, ch)], ep[("u", n, ch)]
                        tmp = rocdl.exp2(T.f32, _raw(g * log2_exp1))
                        ep[("o", n, ch)] = (g * rocdl.rcp(T.f32, 1.0 + tmp)) * u

                    units.append((silu, 6))  # 2 of them TRANS (v_exp, v_rcp)
            return units

        def epi_store(ep, out_buf, n_tile, n):
            # The 16-byte store of row block n; the N tile's channel offset in the soffset.
            a8w4.store_vector(
                out_buf,
                Vec.from_elements([ep[("o", n, ch)] for ch in range(4)], fx.Float32),
                ep["st_voff"][n],
                fx.Int32(n_tile * (contiguous_n * 4)),
            )

        def step(t, kt, k, it, comp_units=(), mid=None, post=None, pre=None, late=None):
            # K tile k of the item (kt its SGPR byte offset in A, t = k % PT_UNROLL static): memory stage, then
            # compute stage. Tiles k + 2 past the item are tiles 0 .. 1 of the next item, loaded through it["next"]
            # (0-byte views after the stream's last item).
            buf, nbuf = t % 2, (t + 1) % 2
            # ======== Memory stage (priority 0): LDS reads, VMEM, LDS writes; no VALU ========
            _priority(0)
            if const_expr(pre is not None):
                pre()  # LDS: the previous item's accumulator swap or the metadata broadcasts (rule PT8)
            for ki in range_constexpr(k_iters):
                fx.copy(
                    uni_cp_atom,
                    a_lds_r[buf][None, None, ki],
                    a_frag_retile[None, None, ki],
                )  # LR A(k)
            rocdl.s_waitcnt(vmcnt=vmcnt[k])  # A(k+1), W(k+1) landed (rule PT2)
            fx.copy(uni_cp_atom, a_stage_r2s[nbuf], a_lds_w[nbuf])  # A(k+1) -> LDS
            if const_expr(mid is not None):
                mid()  # VMEM: the item's channel factors (last tile)
            a_slot = (t + pt_ahead) % PT_A_SLOTS
            if const_expr(k + pt_ahead < num_tiles):
                w_base, d_base = it["w_base"], it["d_base"]
                load_a_g2r(
                    a_slot, kt + pt_ahead * TILE_K, it["a_voff"], a_packet
                )  # DMA A(k+2) into a slot already written to LDS
                load_w_g2r(
                    (t + pt_ahead) % PT_W_SLOTS,
                    w_base,
                    d_base,
                    (k + pt_ahead) if k < PT_HEAD else (kt // TILE_K + pt_ahead),
                    it["w_buf"],
                    it["d_buf"],
                )  # DMA W(k+2)
            else:
                k3 = k + pt_ahead - num_tiles
                nx = it["next"]
                load_a_g2r(
                    a_slot, fx.Int32(k3 * TILE_K), nx["a_voff"], nx["a_packet"]
                )  # DMA A(k3) of the next item
                load_w_g2r(
                    k3 % PT_W_SLOTS,
                    nx["w_base"],
                    nx["d_base"],
                    k3,
                    nx["w_buf"],
                    nx["d_buf"],
                )  # DMA W(next, k3)
            if const_expr(late is not None):
                late()  # VMEM: metadata after the tile loads (rule PT8)
            if const_expr(post is not None):
                post()  # VMEM: the previous item's stores
            _stage_end()
            # ======== Compute stage (priority 3): MFMA + FP4 decode (+ epilogue) VALU, interleaved ========
            _priority(3)
            rocdl.s_waitcnt(lgkmcnt=n_dswr)  # LR A(k) (and the swap) landed
            dec1 = decode_units(t % PT_W_SLOTS, 1, 0)  # W(k,1), read by block 1
            dec0 = decode_units(
                (t + 1) % PT_W_SLOTS, 0, (t + 1) % 2
            )  # W(k+1,0), for the next stage
            pattern = emit_stage(
                t % 2, dec1 + dec0 + list(comp_units), len(dec1)
            )  # C += W(k,0) A(k,0) + W(k,1) A(k,1)
            for cnt in pattern:
                rocdl.sched_group_barrier(0x008, 1, 0)
                if const_expr(cnt > 0):
                    # VALU or TRANS: v_exp / v_rcp are no VALU to the scheduling groups
                    rocdl.sched_group_barrier(0x402, cnt, 0)
            rocdl.sched_barrier(0)
            for acc in (c_even, c_odd):
                for n in range_constexpr(_n_reps):
                    acc[None, 0, n].store(_pin(acc[None, 0, n].load()))
            for p in range_constexpr(2):
                for c in range_constexpr(2):
                    w_next = (
                        w_frags[(t + 1) % 2][p][None, 0, (c, 0)]
                        .load()
                        .bitcast(fx.Uint32)
                    )
                    w_frags[(t + 1) % 2][p][None, 0, (c, 0)].store(
                        _pin(w_next).bitcast(fp8)
                    )
            rocdl.s_waitcnt(
                lgkmcnt=0
            )  # the A(k+1) write lands before the barrier (rule PT3)
            _priority(0)
            _stage_end()

        def n_offsets(n_tile):
            # SGPR offsets of N tile n_tile's first 16-row weight / delta block (rule PT10).
            rb = n_tile * (contiguous_n // 16)
            return fx.Int32(rb * KB * a8w4.W_BLOCK_BYTES), fx.Int32(
                rb * KQ * a8w4.D_BLOCK_BYTES
            )

        # ======== Prologue: items 0, 1; item 0's ids; A(0), W(0); A(0) -> LDS; factors, A(1), W(1); W(0,0) ========
        lb0 = q // NT
        n0 = q - lb0 * NT
        b0 = _pt_block(lb0, xcd)
        has1 = n_items > 1
        lb1, n1 = _pt_next(lb0, n0)
        lb1, n1 = has1.select(lb1, lb0), has1.select(n1, n0)
        b1 = _pt_block(lb1, xcd)
        if const_expr(CHUNKED):
            b0 = uniform(load_block(b0))
            b1 = uniform(load_block(b1))
        e0 = uniform(load_expert(b0))
        e1 = uniform(load_expert(b1))
        a_voff0 = gather_voff(load_ids(b0, gather_ids_voff))
        w_buf0 = a8w4.expert_bytes(p_weight, e0, W_BYTES)
        d_buf0 = a8w4.expert_bytes(p_w_delta, e0, D_BYTES)
        wb0, db0 = n_offsets(n0)
        load_a_g2r(0, fx.Int32(0), a_voff0, a_packet)
        load_w_g2r(0, wb0, db0, 0, w_buf0, d_buf0)
        rocdl.s_waitcnt(vmcnt=0)
        fx.copy(uni_cp_atom, a_stage_r2s[0], a_lds_w[0])
        load_scales(
            ws_packet_of(e0), n0
        )  # stands in for the factors of the (absent) previous item
        load_a_g2r(1, fx.Int32(TILE_K), a_voff0, a_packet)
        load_w_g2r(1, wb0, db0, 1, w_buf0, d_buf0)
        decode_w(0, 0)
        rocdl.s_waitcnt(lgkmcnt=0)
        _stage_end()
        # Stagger: group 1 runs a stage behind group 0 (its memory stage under group 0's compute).
        if group == 1:
            _stage_end()

        def item_meta(meta, ids_epi, b_cur, b_nxt, b_nxt2):
            # The metadata units of an item by name (rule PT8); ``meta`` / ``ids_epi`` collect their results.
            # CHUNKED: b_nxt2 is the block list position of the item two ahead, its sorted block meta["b_nxt2"].
            def rows(h):
                for n in range_constexpr(2 * h, 2 * h + 2):
                    meta[("st", n)] = _pin(epi_row(ids_epi[n]))

            def blk2():
                meta["b_raw2"] = load_block(b_nxt2)

            def b2():
                meta["b_nxt2"] = uniform(meta["b_raw2"])

            def e2():
                if const_expr(CHUNKED):
                    meta["e_raw2"] = load_expert(meta["b_nxt2"])
                else:
                    meta["e_raw2"] = load_expert(b_nxt2)

            def ids_nxt():
                meta["ids_nxt"] = load_ids(b_nxt, gather_ids_voff)

            def gather():
                meta["a_voff_nxt"] = [_pin(v) for v in gather_voff(meta["ids_nxt"])]

            def ids_all():
                meta["ids_all"] = load_ids(b_cur, all_ids_voff)[0]

            def as_all():
                meta["as_all"] = _pin(fx.Int32((meta["ids_all"] & 0xFFFFFF) * 4))

            def asc_all():
                meta["asc_all"] = fx.Int32(
                    a8w4.load_dword(as_buf, meta["as_all"], fx.Int32(0))[0]
                )

            def bpermute(value, n):
                return fx.Int32(
                    rocdl.ds_bpermute(T.i32, _raw(bcast_addr[n]), _raw(value))
                )

            def bcast_ids():
                for n in range_constexpr(_n_reps):
                    ids_epi[n] = bpermute(meta["ids_all"], n)

            def bcast_asc():
                for n in range_constexpr(_n_reps):
                    meta[("asc", n)] = bpermute(meta["asc_all"], n).bitcast(fx.Float32)

            return {
                "ids_all": ids_all,
                "as_all": as_all,
                "asc_all": asc_all,
                "bcast_ids": bcast_ids,
                "bcast_asc": bcast_asc,
                "e2": e2,
                "ids_nxt": ids_nxt,
                "gather": gather,
                "rows01": functools.partial(rows, 0),
                "rows23": functools.partial(rows, 1),
                "blk2": blk2,
                "b2": b2,
            }

        def hooks(fns, names):
            # A stage hook running the units ``names`` of ``fns`` in order (None without any).
            if const_expr(not names):
                return None

            def run():
                for name in names:
                    fns[name]()

            return run

        def build_next(it, meta, has_next, e_nxt, n_nxt):
            # The next item's buffers and offsets, in the tail's first memory stage (pinned there: LLVM would
            # otherwise compute them at the item start, rule PT10).
            e_n = _sgpr_pin(has_next.select(e_nxt, fx.Int32(-1)))
            nw_base, nd_base = n_offsets(_sgpr_pin(n_nxt))
            it["next"] = {
                "a_voff": meta["a_voff_nxt"],
                "w_base": nw_base,
                "d_base": nd_base,
                # The stream's last item prefetches nothing: its next-item loads go through 0-byte views.
                "a_packet": fxh.BufferTensor(
                    fx.make_view(
                        fx.get_iter(
                            fx.rocdl.make_buffer_tensor(
                                arg_p_input,
                                max_size=False,
                                num_records_bytes=(e_n >= 0).select(
                                    fx.Int64(M) * K, fx.Int64(0)
                                ),
                            )
                        ),
                        fx.make_layout(16, 1),
                    )
                ),
                "w_buf": a8w4.expert_bytes(p_weight, e_n, W_BYTES, masked=True),
                "d_buf": a8w4.expert_bytes(p_w_delta, e_n, D_BYTES, masked=True),
            }

        # ======== Item loop: the previous item's accumulators and epilogue rows ride along ========
        n_body = (num_tiles - PT_HEAD - PT_UNROLL) // PT_UNROLL
        init = [c_even.load(), c_odd.load()] + a_voff0
        init += [fx.Int32(oob) for _ in range(_n_reps)]
        init += [fx.Float32(0.0) for _ in range(_n_reps)]
        init += [e0, e1, b0, n0, lb1, b1, n1, n0]
        results = init
        for j, st in range(0, n_items, 1, init=init):
            c_prev[0].store(st[0])
            c_prev[1].store(st[1])
            c_even.fill(0)
            c_odd.fill(0)
            a_voff = [fx.Int32(st[2 + i]) for i in range(A_PASSES)]
            o = 2 + A_PASSES
            ep = {
                "st_voff": [fx.Int32(st[o + n]) for n in range(_n_reps)],
                "a_sc": [fx.Float32(st[o + _n_reps + n]) for n in range(_n_reps)],
            }
            o += 2 * _n_reps
            e_cur, e_nxt, b_cur, n_cur, lb_nxt, b_nxt, n_nxt, n_prev = [
                fx.Int32(st[o + i]) for i in range(8)
            ]
            jj = fx.Int32(j)
            has_next = jj + 1 < n_items
            has_next2 = jj + 2 < n_items
            lb_nxt2, n_nxt2 = _pt_next(lb_nxt, n_nxt)
            lb_nxt2 = has_next2.select(lb_nxt2, lb_nxt)
            n_nxt2 = has_next2.select(n_nxt2, n_nxt)
            b_nxt2 = _pt_block(lb_nxt2, xcd)
            ids_epi = [None] * _n_reps
            # Before the first item there is nothing to store: a 0-byte view drops the stores.
            out_buf = fx.rocdl.make_buffer_tensor(
                fx.make_view(
                    fx.recast_iter(fx.Float32, fxh._as_ptr(p_output)),
                    fx.make_layout(1, 1),
                ),
                max_size=False,
                num_records_bytes=(jj > 0).select(fx.Int64(oob), fx.Int64(0)),
            )
            meta = {}
            meta_fn = item_meta(meta, ids_epi, b_cur, b_nxt, b_nxt2)

            w_base, d_base = n_offsets(n_cur)
            it = {
                "a_voff": a_voff,
                "w_base": w_base,
                "d_base": d_base,
                "w_buf": a8w4.expert_bytes(p_weight, e_cur, W_BYTES),
                "d_buf": a8w4.expert_bytes(p_w_delta, e_cur, D_BYTES),
            }
            # ---- Head: the previous item's epilogue and this item's metadata under the first PT_HEAD stages ----
            for k in range_constexpr(PT_HEAD):
                comp = epi_units(ep, PT_EPI_COMP.get(k, []))
                comp += [(meta_fn[name], cnt) for name, cnt in PT_META_COMP.get(k, [])]
                late = hooks(meta_fn, PT_META_LATE.get(k, []))
                post = (
                    functools.partial(epi_store, ep, out_buf, n_prev, PT_EPI_STORE[k])
                    if k in PT_EPI_STORE
                    else None
                )
                pre = (
                    functools.partial(epi_swap, ep, PT_EPI_SWAP[k])
                    if k in PT_EPI_SWAP
                    else None
                )
                assert k not in PT_META_PRE
                step(
                    k % PT_UNROLL,
                    fx.Int32(k * TILE_K),
                    k,
                    it,
                    comp,
                    post=post,
                    pre=pre,
                    late=late,
                )
            # ---- Body: PT_UNROLL K tiles per iteration ----
            if const_expr(n_body > 0):
                kstate0 = [c_even.load(), c_odd.load()]
                kres = kstate0
                for iv, kstate in range(0, n_body, 1, init=kstate0):
                    c_even.store(kstate[0])
                    c_odd.store(kstate[1])
                    kb = fx.Int32((PT_HEAD + iv * PT_UNROLL) * TILE_K)
                    for t in range_constexpr(PT_UNROLL):
                        step(t, kb + t * TILE_K, PT_HEAD + t, it)
                    kres = yield [c_even.load(), c_odd.load()]
                c_even.store(kres[0])
                c_odd.store(kres[1])
            # ---- Tail: the last PT_UNROLL K tiles prefetch the next item (and load this item's factors) ----
            next_t0 = functools.partial(build_next, it, meta, has_next, e_nxt, n_nxt)
            for t in range_constexpr(PT_UNROLL):
                k = num_tiles - PT_UNROLL + t
                tk = t - PT_UNROLL
                late_t = hooks(meta_fn, PT_META_LATE.get(tk, []))
                pre_t = hooks(meta_fn, PT_META_PRE.get(tk, []))
                if const_expr(t == 0):
                    late_t = (
                        next_t0
                        if late_t is None
                        else (lambda f=late_t, g=next_t0: (g(), f()))
                    )
                step(
                    t,
                    fx.Int32(k * TILE_K),
                    k,
                    it,
                    [(meta_fn[name], cnt) for name, cnt in PT_META_COMP.get(tk, [])],
                    mid=(
                        functools.partial(load_scales, ws_packet_of(e_cur), n_cur)
                        if k == num_tiles - 1
                        else None
                    ),
                    late=late_t,
                    pre=pre_t,
                )
            nstate = [c_even.load(), c_odd.load()] + meta["a_voff_nxt"]
            nstate += [meta[("st", n)] for n in range(_n_reps)]
            nstate += [meta[("asc", n)] for n in range(_n_reps)]
            if const_expr(CHUNKED):
                b_nxt2 = meta["b_nxt2"]
            nstate += [
                e_nxt,
                uniform(meta["e_raw2"]),
                b_nxt,
                n_nxt,
                lb_nxt2,
                b_nxt2,
                n_nxt2,
                n_cur,
            ]
            results = yield nstate
        # Group 0 pairs group 1's stagger barrier, then both groups finish the last item.
        if group == 0:
            _stage_end()
        c_prev[0].store(results[0])
        c_prev[1].store(results[1])
        o = 2 + A_PASSES
        ep = {
            "st_voff": [fx.Int32(results[o + n]) for n in range(_n_reps)],
            "a_sc": [fx.Float32(results[o + _n_reps + n]) for n in range(_n_reps)],
        }
        n_last = fx.Int32(results[o + 2 * _n_reps + 7])
        rocdl.s_waitcnt(vmcnt=0)
        out_last = fx.rocdl.make_buffer_tensor(
            fx.make_view(
                fx.recast_iter(fx.Float32, fxh._as_ptr(p_output)), fx.make_layout(1, 1)
            ),
            max_size=False,
            num_records_bytes=fx.Int64(oob),
        )
        for n in range_constexpr(_n_reps):
            epi_units(ep, [("send", n, None)])[0][0]()
            epi_swap(ep, n)
            for unit, _ in epi_units(
                ep,
                [("pick", n, None)]
                + [("deq", n, ch) for ch in range(4)]
                + [("silu", n, ch) for ch in range(4)],
            ):
                unit()
            epi_store(ep, out_last, n_last, n)

    PT_LDS_GROUP = 2 * a_lds_size  # one group's A ping + pong

    @fx.struct
    class PTBuffers:
        a: fx.Array[fp8, 2 * PT_LDS_GROUP, 16]

    @fx.union
    class PTStorage:
        sorted_lds: fx.Array[fx.Int32, 2 * BM, 16]
        gemm: PTBuffers

    @flyc.kernel(name=a8w4.swiglu_kernel_name("a8w4_gateup_prefill_pt", SWIGLU_LIMIT))
    def a8w4_gateup_prefill_pt(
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
        M: fx.Int32,
        task_num: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_idx.x)
        group = fx.Int32(rocdl.readfirstlane(T.i32, _raw(tid // 256)))
        gtid = tid % 256
        wg = fx.Int32(gpu.block_idx.x)
        xcd = wg % a8w4.XCDS
        q = (wg // a8w4.XCDS) * 2 + group
        num_valid_buf = fx.make_view(
            fx.recast_iter(fx.Int32, fxh._as_ptr(p_num_valid_ids)), fx.make_layout(1, 1)
        )
        num_valid = fx.Int32(rocdl.readfirstlane(T.i32, _raw(num_valid_buf[0])))
        # Items of this XCD: its blocks (chunks of pt_chunk dealt to the XCDs in turn) times the N tiles.
        n_blocks = (num_valid + (BM - 1)) // BM
        blocks = task_num
        if const_expr(CHUNKED):
            # Rule PT11: the positions of the chunk's block list (its length desc[4]); the call's sorted blocks
            # (desc[0]: the whole call's valid count) bound the list's entries.
            blocks = n_blocks
            desc = fx.recast_iter(fx.Int32, fxh._as_ptr(p_num_valid_ids))
            n_blocks = fx.Int32(rocdl.readfirstlane(T.i32, _raw(fx.Int32(desc[4]))))
        n_blocks = (n_blocks < task_num).select(n_blocks, task_num)
        per = pt_chunk * a8w4.XCDS
        full = n_blocks // per
        part = n_blocks - full * per - xcd * pt_chunk
        part = (part < 0).select(fx.Int32(0), part)
        part = (part > pt_chunk).select(fx.Int32(pt_chunk), part)
        xcd_items = (full * pt_chunk + part) * NT
        n_items = (xcd_items > q).select(
            (xcd_items - q + (PT_SPX - 1)) // PT_SPX, fx.Int32(0)
        )
        if n_items > 0:
            in_ptr = fx.recast_iter(fp8, fxh._as_ptr(p_input))
            arg_p_input = fx.make_view(in_ptr, fx.make_layout((M, K), (K, 1)))
            lds = fx.SharedAllocator().allocate(PTStorage)
            lds.sorted_lds = lds.sorted_lds.peek()
            lds.gemm = lds.gemm.peek()
            a_base = lds.gemm.a.ptr + group * PT_LDS_GROUP
            gemm_pt(
                group,
                gtid,
                q,
                xcd,
                n_items,
                arg_p_input,
                a_base,
                M,
                blocks,
                p_output,
                p_w_scale,
                p_a_scale,
                p_weight,
                p_w_delta,
                p_sorted_ids,
                p_sorted_expert_ids,
                p_num_valid_ids,
            )

    @flyc.jit
    def launch_pt(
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
        M: fx.Int32,
        task_num: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        features = ir.Attribute.parse('#llvm.target_features<["-packed-fp32-ops"]>')
        a8w4_gateup_prefill_pt(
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
            M,
            task_num,
            value_attrs={
                "rocdl.waves_per_eu": 2,
                "llvm.target_features": features,
            },
        ).launch(grid=(PT_WGS, 1, 1), block=(512, 1, 1), stream=stream)

    if PERSIST:
        launch_pt.compile_hints["target_features"] = "-packed-fp32-ops"
        return launch_pt

    @flyc.kernel(name=a8w4.swiglu_kernel_name("a8w4_gateup_prefill", SWIGLU_LIMIT))
    def a8w4_gateup_prefill(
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
        M: fx.Int32,
    ):
        tid = gpu.thread_idx.x
        if const_expr(XCD_CHUNK > 0):
            wg = fx.Int32(gpu.block_idx.x)
            step = wg // a8w4.XCDS
            work = ((step // CHUNK) * a8w4.XCDS + wg % a8w4.XCDS) * CHUNK + step % CHUNK
            blk_n = work % NUM_N_BLOCKS
            e_idx = work // NUM_N_BLOCKS
        else:
            blk_n = gpu.block_idx.x
            e_idx = gpu.block_idx.y

        in_ptr = fx.recast_iter(fp8, fxh._as_ptr(p_input))
        arg_p_input = fx.make_view(in_ptr, fx.make_layout((M, K), (K, 1)))
        num_valid_buf = fx.make_view(
            fx.recast_iter(fx.Int32, fxh._as_ptr(p_num_valid_ids)), fx.make_layout(1, 1)
        )
        if const_expr(CHUNKED):
            live, e_idx = a8w4.chunk_block(p_num_valid_ids, e_idx)
        else:
            max_valid_id = num_valid_buf[0]
            live = e_idx * BM < max_valid_id
        if live:
            lds = fx.SharedAllocator().allocate(SharedStorage)
            lds.sorted_lds = lds.sorted_lds.peek()
            lds.gemm = lds.gemm.peek()
            arg_p_sorted_ids = fx.make_view(
                fx.recast_iter(fx.Int32, fxh._as_ptr(p_sorted_ids) + e_idx * BM),
                fx.make_layout(BM, 1),
            )
            expert_id = fx.recast_iter(fx.Int32, fxh._as_ptr(p_sorted_expert_ids))[
                e_idx
            ]
            contiguous_n = BN // 2
            w_buf = a8w4.expert_bytes(p_weight, expert_id, W_BYTES)
            d_buf = a8w4.expert_bytes(p_w_delta, expert_id, D_BYTES)

            sorted_ids_buf = fx.rocdl.make_buffer_tensor(
                arg_p_sorted_ids, max_size=False
            )
            if tid < BM:
                lds_view = fx.make_view(lds.sorted_lds.ptr, fx.make_layout(BM, 1))
                lds_view[tid] = sorted_ids_buf[tid]
            gpu.barrier()

            # Capture scatter indices before a_ping reuses sorted_lds.
            asc_index_copy = fx.make_tiled_copy(
                fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32),
                fx.make_layout(((16, 4, 4), 1), ((1, 0, 0), 0)),
                fx.make_tile(16),
            )
            asc_lds = fx.make_view(lds.sorted_lds.ptr, fx.make_layout(BM, 1))
            asc_thr = asc_index_copy.get_slice(tid).partition_S(asc_lds)
            asc_idx = fx.make_fragment_like(asc_thr)
            fx.copy(
                fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32), asc_thr, asc_idx
            )

            def run(tile_m):
                # c_even / c_odd of the main loop become gate / up in _unpair.
                c_gate_frag, c_up_frag = gemm_1x4(
                    tile_m, BN, blk_n, arg_p_input, w_buf, d_buf, lds
                )
                _unpair(c_gate_frag, c_up_frag, tid)
                _apply_dequant(
                    c_gate_frag,
                    c_up_frag,
                    tid,
                    expert_id,
                    blk_n,
                    contiguous_n,
                    asc_idx,
                    M,
                    p_w_scale,
                    p_a_scale,
                )
                _store_silu_f32(
                    c_gate_frag,
                    c_up_frag,
                    tid,
                    blk_n,
                    contiguous_n,
                    asc_idx,
                    M,
                    p_output,
                )

            ids = fx.make_view(lds.sorted_lds.ptr, fx.make_layout(BM, 1))

            def padding(row):
                # Raw readfirstlane: FlyDSL 0.5.3 has no typed wave-uniform broadcast (fx.gpu offers only
                # the shuffle family, whose result is a VGPR); a scalar condition keeps the branch uniform.
                return (fx.Int32(rocdl.readfirstlane(T.i32, ids[row])) & 0xFFFFFF) >= M

            # Valid rows lead a sorted block: compute only the rows up to the first padding row.
            if const_expr(BM == 64):
                if padding(32):
                    if padding(16):
                        run(16)
                    else:
                        run(32)
                else:
                    if padding(48):
                        run(48)
                    else:
                        run(64)
            elif const_expr(BM % 64 == 0):
                if padding(BM // 2):
                    run(BM // 2)
                else:
                    run(BM)
            else:
                run(BM)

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
        M: fx.Int32,
        task_num: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        num_n_blocks = fxh.div_up(N, BN)
        if const_expr(E is not None) and M * TOPK <= E:
            task_num = M * TOPK
        if const_expr(XCD_CHUNK > 0):
            per = a8w4.XCDS * XCD_CHUNK
            grid = ((task_num + (per - 1)) // per * (a8w4.XCDS * CHUNK), 1, 1)
        else:
            grid = (num_n_blocks, task_num, 1)
        a8w4_gateup_prefill(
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
            M,
            **(
                {"value_attrs": {"rocdl.waves_per_eu": WAVES_PER_EU}}
                if WAVES_PER_EU
                else {}
            ),
        ).launch(grid=grid, block=(256, 1, 1), stream=stream)

    return launch
