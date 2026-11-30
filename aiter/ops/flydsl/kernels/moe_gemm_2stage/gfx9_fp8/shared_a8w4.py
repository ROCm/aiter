# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The A8W4 MoE's shared FP8 expert kernels (gfx942): the step between its two dense GEMMs and its Down GEMM.

``aiter.ops.flydsl.moe_a8w4`` runs a shared expert in FP8 with per-row scales (DeepSeek-V4.1-Flash, chosen by every
token) as two FP8 GEMMs on the routed path's quantized input and folds the second one's BF16 output into the routed
path's last reduction (``_SharedFold``): the Gate/Up GEMM is aiter's preshuffle GEMM (``moe_a8w4._shared_gemm``), the
Down GEMM ``compile_shared_down`` from enough rows on (else the preshuffle GEMM, ``moe_a8w4._shared_down``; the same
values bit for bit), for many rows its persistent 8-wave ping-pong tile ``compile_shared_down_pp``.
``compile_shared_mid`` sits between them: it reads the Gate/Up GEMM's BF16 [M, 2I], computes SiLU(gate) * up in f32
(with DeepSeek-V4.1's SwiGLU limit), quantizes each row to FP8 for the Down GEMM (zero-padded to the K of its weight,
so the GEMM needs no padding copy) and folds the shared expert's routing weight into the row scale: the Down GEMM
then writes ``weight * shared(x)`` directly. A token whose shared expert is dropped (ATOM's rule: first routed id -1,
or the last id not E) gets an all-zero row and scale 0, so the Down GEMM writes +0. Optionally it also sets the shared
expert's column of ``loc_ids`` (the row of the routes buffer that ``a8w4_route_sum`` adds for the prefill tier).

Raw operations: the Down kernels address global memory through the raw buffer descriptors of ``stream_a8w4``
(``_rsrc`` / ``_load``, a raw store with cache-policy bits here), run MFMA on register operands and turn off packed
FP32 through an LLVM function attribute, the ping-pong tile's phases end in raw barriers with raw wave priorities; the
mid kernel's row maximum uses raw DPP moves and its quantization a raw wave vote; each names the stable FlyDSL 0.5.3
API it lacks at the call (``aiter/ops/flydsl/AGENTS.md``).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as _raw

from . import common as fxh
from . import common_a8w4 as a8w4
from .decode_a8w4 import (
    _FAST_DIV_MAX,
    _FAST_DIV_MIN,
    _LOG2E,
    _abs_max,
    _fp8_words,
    _fp8_words_fast,
    _global_ptr,
    _row_scale,
    _wave_max,
)
from .stream_a8w4 import (
    _DROP,
    _address,
    _bf16_pair,
    _f32,
    _lds_barrier,
    _lds_base,
    _lds_load4,
    _lds_store,
    _load,
    _mfma,
    _pack64,
    _rsrc,
    _uniform,
    _uniform_if,
    _zeros,
)

# DPP controls of the max over a row's lanes (shared_fold_mid): quad_perm [1, 0, 3, 2], quad_perm [2, 3, 0, 1],
# row_half_mirror (lane i <-> 7 - i of each 8 lanes), row_mirror (lane i <-> 15 - i of each 16 lanes).
_ROW_DPP = (0xB1, 0x4E, 0x141, 0x140)


def mid_row_lanes(I):
    """Lanes per row of ``compile_shared_mid`` for many rows of ``I`` values: 8 up to 40 pieces of 8 values
    (I <= 320), else 16 (at most 5 pieces per lane for I <= 640; DeepSeek-V4.1's I 320 and 576 then leave no lane / 8
    of 80 slots idle). Few rows take 64 (one row per wave, the shortest latency; ``moe_a8w4``'s
    SHARED_MID_WAVE_ROW_MAX_M)."""
    return 8 if I // 8 <= 40 else 16


def _row_max(value, lanes):
    """Max over the ``lanes`` (8 / 16 / 64) consecutive lanes that hold one row (wave-uniform for 64)."""
    if lanes == 64:
        return _wave_max(value)
    # Raw DPP moves: FlyDSL 0.5.3 has no typed DPP operand (the permutations are free modifiers of the max, where
    # fx.gpu.shuffle_xor issues a separate cross-lane permute per step).
    for ctrl in _ROW_DPP[: 3 if lanes == 8 else 4]:
        bits = value.bitcast(fx.Int32)
        moved = fx.rocdl.update_dpp(
            fx.Int32.ir_type, _raw(bits), _raw(bits), ctrl, 0xF, 0xF, False
        )
        value = fx.maxnumf(value, fx.Int32(moved).bitcast(fx.Float32))
    return value


def _row_fp8_words(values, amax, scale):
    """FP8 bytes of ``values / scale`` (a multiple of 4 values; ``amax`` the row's abs-max and ``scale`` its FP8 scale,
    per lane) exactly as ``quant_a8w4`` (IEEE division, clamp +-240, RNE, -0 -> +0), four per Uint32 word: through
    the reciprocal with two corrections (the correctly rounded quotient, ``decode_a8w4._quant_fast``), or the IEEE
    division where some lane's row abs-max is outside ``_fast_div_ok`` (a wave-uniform branch, taken only then).
    """
    inv = fx.Float32(1.0) / scale
    fast = _fp8_words_fast(values, scale, inv, 2)
    n = len(values) // 4
    fast = [fx.Uint32(fast[i]) for i in range(n)]
    off = (amax >= fx.Float32(_FAST_DIV_MAX)) | (
        (amax < fx.Float32(_FAST_DIV_MIN)) & (amax != 0.0)
    )
    # rocdl.ballot: FlyDSL 0.5.3 has no typed wave vote (fx.gpu offers only the shuffle family); the 64-lane mask
    # makes the fallback branch wave-uniform.
    redo = fx.Int64(rocdl.ballot(T.i64, _raw(off))) != fx.Int64(0)

    def ieee():
        words = _fp8_words(values, scale)
        return [fx.Uint32(words[i]) for i in range(n)]

    return _uniform_if(redo, ieee, fast)


def compile_shared_mid(*, I, KP, COLS, E, SWIGLU_LIMIT=0.0, LOC=False, LANES=0):
    """Launcher ``(gate_up, topk_ids, topk_weight, q, scale, loc, rows, base, stream)``.

    gate_up BF16 [rows, 2 * I] (gate columns [0, I), up columns [I, 2I); ``I % 8 == 0``) -> q FP8 E4M3FNUZ [rows, KP]
    (``KP >= I``, ``KP % 8 == 0``; columns [I, KP) zero) and scale f32 [rows]. Per row: g, u in f32 (with
    ``SWIGLU_LIMIT`` L > 0: ``g = min(g, L)``, ``u = clamp(u, -L, L)``), h = SiLU(g) * u, quantized with the
    arithmetic of ``quant_a8w4`` (``s = amax / 240``, an all-zero row 1, ``q = RNE(h / s)``, -0 stored as +0); the
    stored scale is ``s * w``, w the row's shared-expert weight: ``topk_weight[t, COLS - 1]`` where
    ``topk_ids[t, 0] >= 0`` and ``topk_ids[t, COLS - 1] == E`` (int32 / f32 [rows, COLS], contiguous), else 0 with h
    taken as 0 (an all-zero q row: the Down GEMM's product is +0 whatever its weight). With ``LOC`` int32 ``loc``
    [rows, COLS] gets ``base + t`` in column COLS - 1 of row t where the shared expert is live, -1 elsewhere (``loc``
    and ``base`` are unused without it). Each row is held by ``LANES`` (8 / 16 / 64; 0: ``mid_row_lanes``)
    consecutive lanes: lane r of the row loads the 16-byte pieces (8 values) r, r + LANES, ... of gate and up (the
    lanes of a row read contiguous bytes per load), the row maximum is a DPP max over them, and each piece's 8 FP8
    bytes are one 8-byte store; 256 threads take 1024 / LANES rows. With 8 / 16 lanes the quotients are the correctly
    rounded ones through the reciprocal (``_row_fp8_words``), with 64 the per-value IEEE divisions: the same bytes.
    """
    assert I % 8 == 0 and KP % 8 == 0 and KP >= I, f"unsupported I={I} KP={KP}"
    assert COLS >= 2
    PIECES = I // 8
    G = LANES or mid_row_lanes(I)
    assert G in (8, 16, 64), f"unsupported LANES={LANES}"
    PER_LANE = (PIECES + G - 1) // G
    PAD = (KP - I) // 8  # zero pieces of 8 bytes past the row's I columns
    PAD_PER_LANE = (PAD + G - 1) // G
    WAVES = 4
    ROWS = WAVES * (64 // G)  # rows per workgroup
    HALF = I // 2  # Uint32 words of the gate half of a row

    @flyc.kernel(name=a8w4.swiglu_kernel_name("a8w4_shared_mid", SWIGLU_LIMIT))
    def a8w4_shared_mid(
        p_in: fx.Pointer,
        p_ids: fx.Pointer,
        p_weight: fx.Pointer,
        p_q: fx.Pointer,
        p_scale: fx.Pointer,
        p_loc: fx.Pointer,
        rows: fx.Int32,
        base: fx.Int32,
    ):
        tid = gpu.thread_idx.x
        lane_r = tid % G
        row = gpu.block_idx.x * ROWS + tid // G
        if row < rows:
            ids = fx.recast_iter(fx.Int32, fxh._as_ptr(p_ids))
            tws = fx.recast_iter(fx.Float32, fxh._as_ptr(p_weight))
            live = (ids[row * COLS] >= 0) & (ids[row * COLS + (COLS - 1)] == E)
            weight = live.select(tws[row * COLS + (COLS - 1)], fx.Float32(0.0))
            # 2I BF16 = I Uint32 words per row; the up half starts HALF words in.
            src = _global_ptr(p_in, fx.Uint32, 16) + fx.Int64(row) * I
            pieces, values = [], []
            for k in range_constexpr(PER_LANE):
                piece = lane_r + G * k
                if const_expr(G * (k + 1) > PIECES):
                    # Duplicates of the last piece leave the row maximum unchanged and are not stored.
                    piece = (piece < PIECES).select(piece, fx.Int32(PIECES - 1))
                pieces.append(piece)
                gate_words = fx.ptr_load(
                    src + piece * 4, result_type=Vec.make_type(4, fx.Uint32)
                )
                up_words = fx.ptr_load(
                    src + (HALF + piece * 4), result_type=Vec.make_type(4, fx.Uint32)
                )
                for w in range_constexpr(4):
                    gw, uw = fx.Uint32(gate_words[w]), fx.Uint32(up_words[w])
                    halves = (
                        ((gw << 16), (uw << 16)),
                        (gw & fx.Uint32(0xFFFF0000), uw & fx.Uint32(0xFFFF0000)),
                    )
                    for g_bits, u_bits in halves:
                        gate, up = a8w4.swiglu_clamp(
                            g_bits.bitcast(fx.Float32),
                            u_bits.bitcast(fx.Float32),
                            SWIGLU_LIMIT,
                        )
                        # Bare v_exp_f32 / v_rcp_f32 (raw rocdl), as the decode Gate/Up's epilogue: fx.math.exp2 and
                        # the f32 division lower to the denormal-scaled exp and the correctly rounded divide.
                        tmp = rocdl.exp2(T.f32, _raw(gate * (-_LOG2E)))
                        h = (gate * rocdl.rcp(T.f32, 1.0 + tmp)) * up
                        values.append(live.select(h, fx.Float32(0.0)))
            amax = _row_max(_abs_max(values), G)
            scale = _row_scale(amax)
            if const_expr(G == 64):
                # One row per wave (few rows, latency-bound): the per-value IEEE division, no wave vote.
                words = _fp8_words(values, scale)
            else:
                words = _row_fp8_words(values, amax, scale)
            dst = _global_ptr(p_q, fx.Uint32, 8) + fx.Int64(row) * (KP // 4)
            for k in range_constexpr(PER_LANE):
                stored = Vec.from_elements([words[2 * k], words[2 * k + 1]], fx.Uint32)
                if const_expr(G * (k + 1) <= PIECES):
                    fx.ptr_store(stored, dst + pieces[k] * 2)
                else:
                    if lane_r + G * k < PIECES:
                        fx.ptr_store(stored, dst + pieces[k] * 2)
            for k in range_constexpr(PAD_PER_LANE):
                if lane_r + G * k < PAD:
                    fx.ptr_store(
                        Vec.from_elements([fx.Uint32(0), fx.Uint32(0)], fx.Uint32),
                        dst + (PIECES + lane_r + G * k) * 2,
                    )
            if lane_r == 0:
                scale_out = fx.make_view(
                    fxh._as_ptr(p_scale, fx.Float32) + fx.Int64(row),
                    fx.make_layout(1, 1),
                )
                scale_out[0] = scale * weight
                if const_expr(LOC):
                    loc_out = fx.make_view(
                        fxh._as_ptr(p_loc, fx.Int32)
                        + fx.Int64(row * COLS + (COLS - 1)),
                        fx.make_layout(1, 1),
                    )
                    loc_out[0] = live.select(base + row, fx.Int32(-1))

    @flyc.jit
    def launch(
        p_in: fx.Pointer,
        p_ids: fx.Pointer,
        p_weight: fx.Pointer,
        p_q: fx.Pointer,
        p_scale: fx.Pointer,
        p_loc: fx.Pointer,
        rows: fx.Int32,
        base: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        a8w4_shared_mid(p_in, p_ids, p_weight, p_q, p_scale, p_loc, rows, base).launch(
            grid=((rows + ROWS - 1) // ROWS, 1, 1),
            block=(64 * WAVES, 1, 1),
            stream=stream,
        )

    return launch


def _store_dwordx4(rsrc, words, voffset, aux, soffset=0):
    """Raw 16-byte buffer store of four dwords at a per-lane byte offset plus a uniform one (``aux``: cache policy
    bits)."""
    # Raw buffer store: the typed fx.copy store takes its offset from a view layout and has no cache-policy bits; here
    # a per-lane byte offset (rows past the token count land past the descriptor's range, where the hardware range
    # check drops them, no branch) and the policy bits.
    rocdl.raw_ptr_buffer_store(
        Vec.from_elements(list(words), fx.Uint32).bitcast(fx.Int32).ir_value(),
        rsrc,
        fx.Int32(voffset).ir_value(),
        fx.Int32(soffset).ir_value(),
        aux=ir.IntegerAttr.get(fx.Int32.ir_type, aux),
    )


def compile_shared_down(*, N, K, KP, PAIRS=4, OUT_AUX=0, WAVES=4, LDS_ACTS=False):
    """Launcher ``(a, a_scale, w, w_scale, out, M, stream)`` of the shared expert's Down GEMM:
    out BF16 [M, N] = (a[:, :K] @ w[:, :K].T) * a_scale * w_scale.T, each value rounded once (RNE) from
    ``(acc * a_scale[m]) * w_scale[n]``: bit for bit the preshuffle GEMM's output on the same operands.

    a FP8 E4M3FNUZ [M, KP] (row stride KP; columns [K, KP) are not read), a_scale f32 [M], w FP8 [N, KP] in
    ``shuffle_weight(layout=(16, 16))`` (16-row blocks of 16 * KP bytes; in each, 64-K blocks of 1 KiB: K group q of
    the 16 rows at 256 q, 16 bytes per row), w_scale f32 [N], out BF16 [M, N] (16-byte aligned). ``K`` (the useful
    reduction) and ``KP`` (the weight's padded K and the row stride of a) are multiples of 64; ``N % (32 * WAVES *
    PAIRS) == 0``. Rows past M are neither read (0) nor written (dropped by the buffer range checks). ``OUT_AUX``: the
    cache policy bits of the output stores (2: non-temporal). PAIRS 0 builds the persistent 8-wave ping-pong tile
    instead (``compile_shared_down_pp``; N % 1024 == 0).

    Tile: a workgroup (WAVES waves) takes BM = 64 rows of a (S = 4 sub-blocks of 16) and NG = 32 * WAVES * PAIRS
    output columns; wave w owns PAIRS pairs of 16-row weight blocks (32 columns each). MFMA 16x16x32 FP8, the weights
    as A, 16 rows of a as B. A pair runs two chains t: MFMA row R of chain t is column 8 (R >> 2) + 4 t + (R & 3) of
    the pair (block R >> 3), so the C layout gives lane 16 q + j the eight consecutive columns 8 q .. 8 q + 7 of the
    pair for row j of a sub-block: one 16-byte BF16 store per sub-block and pair. Accumulators: 2 chains x S x 4 f32
    per lane (two sets: a pair's epilogue overlaps the next pair). The activations of all of K (S x K / 64 x 16 bytes
    per lane: lane 16 q + j holds bytes 16 q .. 16 q + 15 of each 64-K block of row j, the weight layout's K order)
    stay in VGPRs, or with ``LDS_ACTS`` in LDS, read at every 64-K step (the VGPRs this frees let 8 waves share a
    workgroup at K 576: 2 waves per SIMD instead of 1). LDS: the block's 64 rows of a (row stride K + 16) and the
    workgroup's NG channel factors, both loaded once per workgroup in the prologue (64 (K + 16) + 4 NG bytes: K 320 /
    NG 2560 31 KiB, two workgroups per CU; K 576 47 KiB, one, as its 292 VGPRs allow anyway; K 576 with 8 waves and
    NG 1024 41 KiB, one).
    Schedule: grid (N / NG, ceil(M / 64)), the column groups of a row block adjacent.
    Prologue: global -> LDS of the rows and factors (16-byte loads spread over the workgroup's lanes), the row scales
    and the weights of the wave's first LOOK 64-K blocks from global, a barrier, then the rows from LDS into VGPRs
    (with LDS_ACTS those of block 0).
    K step (64-K block g = KB u + kb of the wave: block kb of pair u, KB = K / 64; no DMA):

        step    MFMA                         VMEM                      LDS
        g       C_t[s] += W_t(g) A_s(g)      W_0 / W_1(g + LOOK)       A_s(g + 1) with LDS_ACTS (4 x 16 bytes)
                (2 chains x 2 MMAs x 4 sub-blocks)
        kb 0                                                           factors of pair u + 1 (two 16-byte reads)
        kb 1..4 (after the MFMAs) epilogue of pair u - 1's sub-block kb - 1: (C * a_scale) * w_scale -> BF16 -> 1 store,
                its VALU between the block's MFMAs at K > 384 (rule 5)
                (K / 64 < 5: the sub-blocks past the last block there)
    Naming: q = lane >> 4 (K group / column octet), j = lane & 15 (row of a sub-block, MFMA row of the A operand),
    s = sub-block, t = chain, u = pair, kb = 64-K block of a pair, g = KB u + kb the wave's 64-K block (NB = PAIRS KB
    of them); ``rb_wave`` = the wave's first 16-row weight block; LOOK = 64-K blocks of weights issued ahead (rule 2),
    EPI_VALU = VALU instructions of one epilogue sub-block (rule 5).
    Pipeline rules, to keep when editing the kernel body:
    1. Every accumulator chain runs kb = 0 .. K / 64 - 1 and the two MMAs of a block in order, as the preshuffle GEMM
       does (its zero K tail adds +0), and the epilogue multiplies by a_scale first: the output bits equal its output.
    2. Block g's weights are issued LOOK blocks ahead, in block g - LOOK (the first LOOK in the prologue), so each load
       has LOOK blocks of MFMAs to land: a whole pair (LOOK = KB) at K <= 384 (two workgroups of 4 waves per CU), 4
       blocks at K > 384 (one workgroup of 4 waves), 3 with LDS_ACTS (one of 8). A wave then has its 2 LOOK weight
       loads and its last epilogue stores in flight, about 48 per CU (ATT of one CU, cold operands, mean / p90 per CU,
       a whole pair ahead -> LOOK): K 576 M32768 80 / 94 -> 37 / 47, M8192 71 / 94 -> 34 / 47, 8 waves M4096 106 /
       169 -> 43 / 62. Alone, the same bits: K 576 4 waves M8192-32768 0.98-0.99x the time, 8 waves M1024-6144
       0.95-0.97x; 2 blocks with 8 waves (p90 48) 2.5% slower than 3. K 320 is bound by VMEM issue, not by loads in
       flight (ATT M32768, 2 blocks ahead: 101 -> 47 per CU, issue stall per load 78 -> 111 cycles): 2-4 blocks
       1.00-1.01x. VMEM loads and stores share one counter on gfx942, so pair u - 1's stores come after the loads
       ahead of them and a wait for weights never waits for the stores just issued.
    3. A sched_barrier closes every 64-K block: its weight loads, MFMAs and epilogue sub-block stay in that block (left
       free, the scheduler sank 16 of the 18 next-pair loads of K 576 below the epilogue's stores, and the next pair's
       first waits for weights also waited for those stores; alone, eager, cold operands, PTL on, us: K 576 M8192 145
       -> 141, M32768 527 -> 504; K 320 M4096 43.0 -> 41.3, M16384 156 -> 149).
    4. No packed FP32 (the kernel's target feature -packed-fp32-ops): the epilogue's multiplies stay v_mul_f32, which
       co-issue with the MFMAs; the compiler otherwise packs most of them into v_pk_mul_f32, which do not (8 waves,
       K 576: 194 of the 256 multiplies in 97 of them). Alone, the same bits, 0-5% faster at every tile, us: K 576 8
       waves M2048 34.9 -> 33.8, 4 waves 10 pairs M8192 142.0 -> 139.8; K 320 4 pairs M8192 80.0 -> 76.1; in the TP8
       layers (K 320, bench INFO, eager) M1024 / 2048 / 4096 0.95-0.96x.
    5. At K > 384 every 64-K block that carries an epilogue sub-block orders that sub-block's EPI_VALU VALU
       instructions between the block's 16 MFMAs with sched_group_barrier (3 after each of the first EPI_VALU - 2 x 16
       MFMAs, 2 after each of the others), so that they issue under the MFMAs instead of in a cluster between two of
       them, where the matrix pipe idles (left to the scheduler, K 576 with 20 pairs had 145 of its 2879 MFMA gaps
       holding 4-28 VALU; now 5). ATT, K 576 M32768: VALU issued under an MFMA (within 16 cycles of one on its SIMD)
       28% -> 89%, MFMA busy 71.5% -> 78.2%, MFMA gaps at an s_nop 5.0% -> 0.3% of the time. On top of rule 2, the
       same bits: 0.93-0.95x the time at K 576 with 4 waves (1 MFMA : 3 VALU, the 37 behind the first 13 MFMAs: 1.5%
       slower), 0.99x with 8; at K <= 384 two waves per SIMD fill each other's clusters and the order made no
       difference (0.99-1.01x), so the scheduler keeps its own there.
    6. With LDS_ACTS block g + 1's rows are read from LDS in block g (16 VGPRs more), so that no block's MFMAs wait for
       its own LDS reads: alone 0.95-0.97x the time (8 waves, M1024-6144).
    Rules 2, 5 and 6 together, alone (eager, cold operands, PTL on), us: K 576 4 waves M8192 / 16384 / 32768 140.2 /
    263.0 / 495.4 -> 129.1 / 244.1 / 466.0 (374 / 396 / 415 TFLOPS), 8 waves M1024 / 2048 / 4096 / 6144 18.5 / 33.9 /
    65.8 / 97.8 -> 16.9 / 30.7 / 60.6 / 88.7; in the main / MTP TP4 layers (frozen benchmark, same-GPU ABBA) the
    kernel (eager) M2048-32768 0.92-0.96x, the whole layer (CUDA graph) M1024-32768 0.995-0.999x.
    """
    if PAIRS == 0:
        return compile_shared_down_pp(N=N, K=K, KP=KP, OUT_AUX=OUT_AUX)
    assert K % 64 == 0 and KP % 64 == 0 and 0 < K <= KP, f"unsupported K={K} KP={KP}"
    S = 4  # 16-row sub-blocks of the workgroup's 64 rows
    BM = 16 * S
    KB = K // 64
    BLOCK_BYTES = 16 * KP  # one 16-row block of the shuffled weight
    NG = 32 * WAVES * PAIRS
    assert N % NG == 0, f"N={N} must be a multiple of {NG}"
    PP = 1  # pairs of channel factors in flight
    NB = PAIRS * KB  # 64-K blocks of a wave
    LOOK = (
        KB if K <= 384 else 3 if LDS_ACTS else 4
    )  # 64-K blocks of weights issued ahead (pipeline rule 2)
    # VALU instructions of one epilogue sub-block in the ISA (pipeline rule 5): 2 multiplies per value, 5 per pair of
    # values for the BF16 rounding and packing, 1 for the store's address.
    EPI_VALU = 8 * 2 + 4 * 5 + 1
    THREADS = 64 * WAVES
    # LDS: the block's 64 rows of a (row stride K + 16: the 16-byte reads of 16 rows spread over the banks), then the
    # workgroup's NG channel factors.
    A_STRIDE = K + 16
    ACT_LDS = BM * A_STRIDE
    WCH = NG // 4  # 16-byte chunks of the workgroup's channel factors
    CH = K // 16  # 16-byte chunks of a row
    TOTAL = BM * CH  # 16-byte chunks of the block's rows
    assert (
        ACT_LDS + WCH * 16 <= a8w4.LDS_BYTES
    ), f"Down needs {ACT_LDS + WCH * 16} B of LDS"

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def a8w4_shared_down(
        p_a: fx.Pointer,
        p_a_scale: fx.Pointer,
        p_w: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_out: fx.Pointer,
        M: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        wave = _uniform(tid >> 6)
        group = fx.Int32(gpu.block_id("x"))
        row0 = fx.Int32(gpu.block_id("y")) * BM
        rows = M - row0
        # Descriptors start at the block's first row: a row past M has a byte offset past the range (0 / dropped).
        a_rsrc = _rsrc(_address(p_a) + fx.Int64(row0) * KP, fx.Int64(rows) * KP)
        as_rsrc = _rsrc(_address(p_a_scale) + fx.Int64(row0) * 4, fx.Int64(rows) * 4)
        out_rsrc = _rsrc(
            _address(p_out) + fx.Int64(row0) * (2 * N), fx.Int64(rows) * (2 * N)
        )
        w_rsrc = _rsrc(_address(p_w), N * KP)
        quad = lane >> 4
        j = lane & 15
        # First 16-row weight block of the wave (wave-uniform).
        rb_wave = (group * WAVES + wave) * (2 * PAIRS)
        # MFMA row j of chain t is column 8 (j >> 2) + 4 t + (j & 3) of the pair: block j >> 3, row 8 ((j >> 2) & 1)
        # + 4 t + (j & 3) of it; lane 16 q + j reads K group q (bytes 16 q .. 16 q + 15) of each 64-K block.
        w_voff = (
            (j >> 3) * BLOCK_BYTES + quad * 256 + (((j >> 2) & 1) * 8 + (j & 3)) * 16
        )

        def load_w(u, kb):
            """The two chains' 16-byte weight loads of block kb of pair u."""
            base = (rb_wave + 2 * u) * BLOCK_BYTES + kb * 1024
            return [_load(w_rsrc, w_voff + 64 * t, base, 4) for t in range(2)]

        def load_ws(u):
            """Channel factors of columns 8 q .. 8 q + 7 of pair u (from the workgroup's LDS copy)."""
            at = ws_lds + ((wave * PAIRS + u) * 32 + quad * 8) * 4
            words = [_lds_load4(at + 16 * h) for h in range_constexpr(2)]
            return [_f32(x[i]) for x in words for i in range_constexpr(4)]

        # ======== Prologue: activations, row scales, the first pair's weights and factors ========
        # The block's rows of a and the workgroup's channel factors go through LDS, each byte loaded once per
        # workgroup (each wave loading its own copy filled the VMEM queue at the start).
        lds = _lds_base(ACT_LDS + WCH * 16)
        ws_lds = lds + ACT_LDS
        wsg_rsrc = _rsrc(_address(p_w_scale) + fx.Int64(group) * (NG * 4), NG * 4)
        staged = []
        for i in range_constexpr((TOTAL + THREADS - 1) // THREADS):
            c = tid + THREADS * i
            r = c // CH
            col = c - r * CH
            if const_expr(THREADS * (i + 1) <= TOTAL):
                staged.append(
                    (
                        lds + r * A_STRIDE + col * 16,
                        _load(a_rsrc, r * KP + col * 16, 0, 4),
                    )
                )
            else:
                # Lanes past the rows load nothing (offset past the range) and write the unread 16 bytes at the end
                # of a row.
                live = c < TOTAL
                off = live.select(r * KP + col * 16, fx.Int32(_DROP))
                pad = lds + (c & (BM - 1)) * A_STRIDE + K
                staged.append(
                    (
                        live.select(lds + r * A_STRIDE + col * 16, pad),
                        _load(a_rsrc, off, 0, 4),
                    )
                )
        ws_tail = []
        for i in range_constexpr((WCH + THREADS - 1) // THREADS):
            c = tid + THREADS * i
            if const_expr(THREADS * (i + 1) <= WCH):
                staged.append((ws_lds + c * 16, _load(wsg_rsrc, c * 16, 0, 4)))
            else:
                # Lanes past the factors load nothing (offset past the range) and store nothing.
                off = (c < WCH).select(c * 16, fx.Int32(_DROP))
                ws_tail.append((c, _load(wsg_rsrc, off, 0, 4)))
        row_scale = [
            _f32(_load(as_rsrc, (s * 16 + j) * 4, 0, 1)[0]) for s in range_constexpr(S)
        ]
        weights = {
            g: load_w(*divmod(g, KB)) for g in range(min(LOOK, NB))
        }  # W(0 .. LOOK - 1)
        for i in range_constexpr(len(staged)):
            _lds_store(staged[i][0], staged[i][1])
        for i in range_constexpr(len(ws_tail)):
            c, words = ws_tail[i]
            if c < WCH:
                _lds_store(ws_lds + c * 16, words)
        _lds_barrier()
        a_rd = lds + j * A_STRIDE + quad * 16

        def read_act(s, kb):
            """Sub-block s's 16 bytes of 64-K block kb (lane 16 q + j: row j, K group q) from LDS."""
            x = _lds_load4(a_rd + s * (16 * A_STRIDE) + kb * 64)
            return (_pack64(x[0], x[1]), _pack64(x[2], x[3]))

        acts = []
        if const_expr(not LDS_ACTS):
            for s in range_constexpr(S):
                acts.append([read_act(s, kb) for kb in range_constexpr(KB)])
        factors = {u: load_ws(u) for u in range(PP)}
        out_voff = j * (2 * N) + quad * 16

        def epilogue(acc, ws, u, subs):
            """Scale, BF16 and one 16-byte store per sub-block of pair u (the sub-blocks ``subs``)."""
            col = (rb_wave + 2 * u) * 32
            for s in subs:
                vals = [
                    (acc[t][s][v] * row_scale[s]) * ws[4 * t + v]
                    for t in range_constexpr(2)
                    for v in range_constexpr(4)
                ]
                words = [
                    _bf16_pair(vals[2 * i], vals[2 * i + 1]) for i in range_constexpr(4)
                ]
                _store_dwordx4(
                    out_rsrc, words, out_voff + s * (16 * 2 * N) + col, OUT_AUX
                )

        # ======== Main loop over the wave's pairs (unrolled) ========
        # The epilogue of pair u - 1 runs inside pair u's MFMA stream, sub-block s after the MFMAs of 64-K block
        # epi_at[s] (blocks 1 .. 4), on the previous pair's accumulators: its VALU work and stores issue while the
        # matrix pipe is busy, and each block's barrier keeps them behind that block's weight loads.
        epi_at = [min(s + 1, KB - 1) for s in range(S)]
        pending = None
        if const_expr(LDS_ACTS):
            b_next = [read_act(s, 0) for s in range_constexpr(S)]  # LR A(0)
        for u in range_constexpr(PAIRS):
            if const_expr(u + PP < PAIRS):
                factors[u + PP] = load_ws(u + PP)
            acc = [[_zeros() for _ in range(S)] for _ in range(2)]
            for kb in range_constexpr(KB):
                g = u * KB + kb
                if const_expr(g + LOOK < NB):
                    weights[g + LOOK] = load_w(*divmod(g + LOOK, KB))  # W(g + LOOK)
                ops = [
                    (_pack64(x[0], x[1]), _pack64(x[2], x[3])) for x in weights.pop(g)
                ]
                if const_expr(LDS_ACTS):
                    b = b_next
                    if const_expr(g + 1 < NB):
                        b_next = [
                            read_act(s, (g + 1) % KB) for s in range_constexpr(S)
                        ]  # LR A(g + 1)
                else:
                    b = [acts[s][kb] for s in range_constexpr(S)]
                for c in range_constexpr(2):
                    for t in range_constexpr(2):
                        for s in range_constexpr(S):
                            acc[t][s] = _mfma(ops[t][c], b[s][c], acc[t][s])
                subs = (
                    [s for s in range(S) if epi_at[s] == kb]
                    if pending is not None
                    else []
                )
                if const_expr(subs):
                    epilogue(*pending, subs)  # pair u - 1
                    if const_expr(K > 384):
                        # Pipeline rule 5: the sub-block's VALU between the block's 4 S MFMAs.
                        for i in range_constexpr(4 * S):
                            rocdl.sched_group_barrier(0x008, 1, 0)  # one MFMA
                            rocdl.sched_group_barrier(
                                0x002, 3 if i < EPI_VALU - 2 * 4 * S else 2, 0
                            )  # then VALU
                rocdl.sched_barrier(0)
            pending = (acc, factors.pop(u), u)
        # ======== Epilogue of the last pair ========
        epilogue(*pending, range(S))

    @flyc.jit
    def launch(
        p_a: fx.Pointer,
        p_a_scale: fx.Pointer,
        p_w: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_out: fx.Pointer,
        M: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        # Pipeline rule 4. FlyDSL 0.5.3 has no typed per-kernel target-feature option: the LLVM function attribute
        # goes through the kernel's value_attrs.
        a8w4_shared_down(
            p_a,
            p_a_scale,
            p_w,
            p_w_scale,
            p_out,
            M,
            value_attrs={"llvm.passthrough": [["target-features", "-packed-fp32-ops"]]},
        ).launch(
            grid=(N // NG, (M + BM - 1) // BM, 1),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    return launch


def _stage_end():
    """Close a ping-pong phase: a workgroup barrier no instruction is scheduled across."""
    rocdl.sched_barrier(0)
    # Raw s_barrier (as _lds_barrier): FlyDSL 0.5.3's gpu.barrier adds workgroup fences over every address space,
    # which would also wait for the weight loads issued two stages ahead.
    rocdl.s_barrier()
    rocdl.sched_barrier(0)


def _priority(value):
    """Wave issue priority (s_setprio) at a point no instruction is scheduled across."""
    rocdl.sched_barrier(0)
    # Raw s_setprio (as gemm2_8x1.priority): FlyDSL 0.5.3 has no typed wave priority.
    rocdl.s_setprio(value)
    rocdl.sched_barrier(0)


def _interleave(mfma, valu):
    """Order ``valu`` VALU instructions between ``mfma`` MFMAs of the current scheduling region: after each MFMA 3
    of them while more than 2 per remaining MFMA are left, else 2 (sched_group_barrier).
    """
    for i in range_constexpr(mfma):
        rocdl.sched_group_barrier(0x008, 1, 0)
        n = 3 if i < valu - 2 * mfma else 2
        if const_expr(n > 0 and 2 * i < valu):
            rocdl.sched_group_barrier(0x002, n, 0)


def shared_down_pp_plan(K, NG=1024):
    """Static plan of one tile of ``compile_shared_down_pp`` (pure Python; also the CPU model of its indices): KB, NH,
    NS (stages per tile), ``blocks[i]`` = the 64-K blocks (h, kb) of stage i, ``epi[i]`` / ``wrap[i]`` = the (h, p, s)
    of this tile / of the previous tile (its last column tile) whose epilogue compute phase i runs (pipeline rule 6),
    ``acts[i]`` = the activation loads of memory phase i as (kb, s, next): next = the next tile's, else this tile's
    (not carried, the prologue skips them; rule 5), or None where the schedule does not hold for K (``_pp_plan_ok``).
    """
    KB = K // 64
    NH = NG // 64
    NS = NH * KB // 2
    blocks = [[divmod(2 * i + g, KB) for g in range(2)] for i in range(NS)]
    # Epilogue sub-blocks per stage (rule 6): one at K > 384 where the four fit before the column tile's accumulator
    # set is reused (not at K 448), else two.
    for per_stage in (1, 2) if K > 384 else (2,):
        epi, wrap = {}, {}
        for h in range(NH):
            done = (KB * h + KB - 1) // 2  # stage of the column tile's last block
            for n, (p, s) in enumerate((p, s) for p in range(2) for s in range(2)):
                st = done + 1 + n // per_stage
                (epi if st < NS else wrap).setdefault(st % NS, []).append((h, p, s))
        if _pp_plan_ok(KB, NH, NS, epi, wrap):
            break
    else:
        return None
    acts = {}
    act_db = (
        KB if K <= 384 else 4
    )  # 64-K blocks of the next tile's activations in registers of their own (rule 5)
    db = [(kb, s) for kb in range(act_db) for s in range(2)]
    for n, (kb, s) in enumerate(db):
        acts.setdefault(NS - 3 - len(db) + n, []).append((kb, s, True))
    at = None
    for kb in range(act_db, KB):
        free = (
            ((NH - 1) * KB + kb) // 2 + 1 - NS
        )  # the memory phase after the last MFMA that reads kb (- NS)
        at = free if at is None else max(free, at + 1)
        if at > kb // 2 - 1:
            at = free
        for s in range(2):
            acts.setdefault(at % NS, []).append((kb, s, at < 0))
    return KB, NH, NS, blocks, epi, wrap, acts


def _pp_plan_ok(KB, NH, NS, epi, wrap):
    """The epilogue schedule of ``shared_down_pp_plan`` fits the kernel: only the last column tile's epilogue wraps
    into the next tile (its accumulators are carried) and ends a stage before the tile's end, and a column tile's
    accumulators are read before column tile h + 2 starts (two sets)."""
    return (
        NS % 2 == 0
        and all(h == NH - 1 for v in wrap.values() for h, _, _ in v)
        and max(wrap) + 1 < NS
        and all(
            st < (KB * (h + 2)) // 2
            for st, v in epi.items()
            for h, _, _ in v
            if h + 2 < NH
        )
    )


def shared_down_pp_supported(N, K):
    """Whether ``compile_shared_down_pp`` is built for hidden N and useful K (multiples of 1024 / 64 up to 576, K from
    256 on: shorter K wraps several column tiles' epilogues into the next tile)."""
    return (
        N % 1024 == 0
        and K % 64 == 0
        and 0 < K <= 576
        and shared_down_pp_plan(K) is not None
    )


def compile_shared_down_pp(*, N, K, KP, OUT_AUX=0, CUS=None):
    """Launcher ``(a, a_scale, w, w_scale, out, M, stream)``: the Down GEMM of ``compile_shared_down`` (same operands,
    same output bits) on eight waves in two ping-pong groups, persistent, the weights shared by 256 rows through LDS.
    ``CUS``: the CUs to fill (default: the device's).

    Tile: 256 rows of a (row block) x NG = 1024 output columns (column group), walked as NH = 16 column tiles h of 64
    columns (two pairs p of 32 = four 16-row weight blocks). Wave w owns rows 32 w .. 32 w + 31 (two 16-row
    sub-blocks s); their activations of all of K stay in VGPRs (2 x K / 64 x 16 bytes per lane, the layout of
    ``compile_shared_down``). The weights of a 64-K block b = KB h + kb of the column group (64 columns x 64 K, 4 KiB)
    go global -> VGPR -> LDS once per workgroup and feed all 8 waves (``compile_shared_down`` loads them per 64 rows).
    Per block a wave runs 16 MFMA 16x16x32 FP8 (weights as A; 2 pairs x 2 chains t x 2 MMAs c x 2 sub-blocks; chains,
    K order and store layout of ``compile_shared_down``). Accumulators: 2 pairs x 2 chains x 2 sub-blocks x 4 f32 per
    lane in two sets, column tile h in set h % 2, its epilogue during column tile h + 1 (the last one's during the
    next tile). VGPRs (CPU compile): 229 at K 576, 209 at K 320, so two waves per SIMD: one workgroup per CU. LDS: two
    slots of a stage's two weight blocks (16 KiB; a block's MFMA operand of pair p, chain t at (2 p + t) KiB, lane L's
    16 bytes at 16 L) and the column group's 4 KiB of channel factors.
    Schedule: persistent, G = min(tiles, CUS rounded down to a multiple of N / NG) workgroups; workgroup c runs the
    tiles c, c + G, ... (tile = row block x N / NG + column group): one column group (weights, factors), row blocks
    G / (N / NG) apart. The pipeline runs on across tiles (the next tile's weights are this tile's).
    K step: stage i of a tile holds blocks 2 i (loaded by group 0) and 2 i + 1 (group 1). Every wave runs, per stage,
    a memory phase then a compute phase, each closed by a workgroup barrier; group 1 starts one phase late, so one
    group computes while the other moves data, and the two waves of each SIMD (w, w + 4) alternate:

        phase     work of a wave in stage i                                                  priority
        memory    stores of stage i - 1's epilogue words, W(i + 1) r->s (its group's block),  0
                  DMA W(i + 3) g->r, row scales (stage 0), activation loads acts[i],
                  LR W(i) (8 x 16 bytes), LR factors of epi[i] / wrap[i]; lgkmcnt(0)
        compute   32 MFMA of blocks 2 i, 2 i + 1, the epilogue VALU of epi[i] / wrap[i]         3
                  (2 or 3 after each MFMA)

    Prologue: factors, W(0) .. W(2), the first tile's activations (but this tile's late ones); W(0) and the factors
    r->s; barrier; group 1 one extra barrier. Epilogue: the last tile's last column tile; group 0 one extra barrier.
    Naming: q = lane >> 4 (K group / column octet), j = lane & 15, gw = wave & 3 (wave in its group), s = sub-block,
    p = pair of a column tile, t = chain, c = MMA of a 64-K block; W(i) = the two weight blocks of stage i.
    Pipeline rules, to keep when editing the kernel body:
    1. Every accumulator chain runs kb = 0 .. K / 64 - 1 and the two MMAs of a block in order, and the epilogue
       multiplies by a_scale first: the output bits equal ``compile_shared_down``'s and the preshuffle GEMM's.
    2. Slot i % 2 holds W(i) (NS even: the slots alternate across tiles too): written in memory phase i - 1 (group 0
       one phase before group 1), read in memory phase i. A memory phase ends with lgkmcnt(0): W(i + 1)'s write is
       visible to the next memory phase of either group, and W(i)'s reads are done before the other group writes
       W(i + 2) to the slot in the next phase (waiting for the write alone raced: wrong outputs).
    3. Rows past M read 0 and are not stored: the row part of every activation / scale / store offset is in the VGPR
       offset (range-checked against the descriptor's exact byte count: rows x bytes per row), only static K /
       column offsets in the SGPR offset (a row < M stays in range with it, a row >= M is out of range without it);
       the previous tile's stores in the first tile and the next tile's loads in the last go to empty descriptors.
    4. The tile loop carries the next tile's activations, the last column tile's accumulators and row scales (its
       epilogue runs in the next tile's first stages with the previous tile's descriptor), W(1), W(2) and the words
       of the last compute phase; one workgroup per CU keeps the pipeline full across tiles (one workgroup per tile
       spent 10-12% of each tile before its first MFMA and 2-7% after its last).
    5. The next tile's activations: the first ``act_db`` 64-K blocks (all at K <= 384, 4 above: VGPRs) into
       registers of their own, one 16-byte load per memory phase ending 3 stages before the tile's end; the others
       into the registers the last column tile no longer reads, one 64-K block per memory phase, at least a stage
       before their first MFMA (2-4 per phase stalled the VMEM issue ~1.6k cycles at every tile boundary: ATT).
    6. The words of the previous compute phase are stored first in a memory phase. K 512 / 576: one epilogue
       sub-block per compute phase (2 VALU after each of 18 MFMAs), so every memory phase stores once (alone, K 576
       M32768 445 -> 432 us, M16384 210 -> 202); else a pair per compute phase (at K <= 448 sub-blocks spread over 4
       stages would outlive the two accumulator sets).
    7. No packed FP32 (target feature -packed-fp32-ops, ``compile_shared_down``'s rule 4); non-temporal stores
       (plain ones: K 576 M32768 445 -> 475 us, K 320 M16384 136 -> 171).
    """
    assert K % 64 == 0 and KP % 64 == 0 and 0 < K <= KP, f"unsupported K={K} KP={KP}"
    NG = 1024  # columns per tile
    AHEAD = 2  # stages a weight load is issued ahead of its LDS write
    BM = 256
    THREADS = 512
    NCG = N // NG  # column groups
    CUS = CUS or fxh.get_cu_num()
    CUSF = max(NCG, CUS - CUS % NCG)  # most persistent workgroups
    # VALU instructions of one epilogue sub-block: 2 multiplies per value, 5 per pair of values (rounding, packing).
    VALU_EPI = 8 * 2 + 4 * 5
    assert shared_down_pp_supported(N, K), f"unsupported N={N} K={K}"
    KB, NH, NS, blocks, epi, wrap, act_plan = shared_down_pp_plan(K, NG)
    assert NS > AHEAD + 1
    # Epilogue words of the tile's last compute phase: stored in the next tile's first memory phase (carried).
    tail = list(epi.get(NS - 1, []))
    late = [(kb, s) for v in act_plan.values() for kb, s, nxt in v if not nxt]
    assert all(i <= kb // 2 for i, v in act_plan.items() for kb, _, nxt in v if not nxt)
    carried = [(kb, s) for kb in range(KB) for s in range(2) if (kb, s) not in late]
    BLOCK_BYTES = 16 * KP
    TILE = 4096
    SLOT = 2 * TILE
    W_LDS = 2 * SLOT
    WCH = NG // 4  # 16-byte chunks of the column group's channel factors
    assert W_LDS + 16 * WCH <= a8w4.LDS_BYTES
    # The prologue's loads in the order of first use (loads retire in order): W(0) before the prologue barrier, W(s)
    # in memory phase s - 1 (phase 2 (s - 1) of group 0), the activations of block kb in compute phase kb // 2.
    first_need = [(-1 if s == 0 else 2 * (s - 1), 0, "w", s) for s in range(AHEAD + 1)]
    first_need += [
        (2 * (kb // 2) + 1, 1, "a", kb) for kb in sorted({kb for kb, _ in carried})
    ]
    first_need = [x[2:] for x in sorted(first_need)]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def a8w4_shared_down_pp(
        p_a: fx.Pointer,
        p_a_scale: fx.Pointer,
        p_w: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_out: fx.Pointer,
        M: fx.Int32,
        G: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        wave = _uniform(tid >> 6)
        group = _uniform(tid >> 8)
        gw = wave & 3
        wg = fx.Int32(gpu.block_id("x"))
        cg = wg % NCG
        n0 = cg * NG
        row_step = (G // NCG) * BM  # rows between the workgroup's tiles
        n_tiles = ((M + BM - 1) // BM) * NCG
        q = lane >> 4
        j = lane & 15
        w_rsrc = _rsrc(
            _address(p_w) + fx.Int64(cg) * (NG // 16 * BLOCK_BYTES),
            NG // 16 * BLOCK_BYTES,
        )
        ws_rsrc = _rsrc(_address(p_w_scale) + fx.Int64(n0) * 4, NG * 4)

        def rows_of(row0):
            rows = M - row0
            return (rows > 0).select(rows, fx.Int32(0))

        def a_rsrc_of(row0):
            return _rsrc(
                _address(p_a) + fx.Int64(row0) * KP, fx.Int64(rows_of(row0)) * KP
            )

        def out_rsrc_of(row0, live):
            # Starts at the tile's first row and column; empty unless ``live`` (then row0 < M).
            nbytes = fx.Int64(rows_of(row0)) * (2 * N) - fx.Int64(n0) * 2
            return _rsrc(
                _address(p_out) + fx.Int64(row0) * (2 * N) + fx.Int64(n0) * 2,
                live.select(nbytes, fx.Int64(0)),
            )

        lds = _lds_base(W_LDS + 16 * WCH)
        ws_lds = lds + W_LDS
        # Lane 16 q + j of wave gw loads row j, K group q of the 16-row weight block 4 h + gw of its group's block ...
        w_voff = gw * BLOCK_BYTES + lane * 16
        # ... which is MFMA row 8 (gw & 1) + 4 (j >> 3) + (j & 3) of chain (j >> 2) & 1 of pair gw >> 1.
        w_wr = (
            lds
            + group * TILE
            + (2 * (gw >> 1) + ((j >> 2) & 1)) * 1024
            + (16 * q + 8 * (gw & 1) + 4 * (j >> 3) + (j & 3)) * 16
        )
        w_rd = lds + lane * 16
        a_voff = [(32 * wave + 16 * s + j) * KP + q * 16 for s in range(2)]
        out_voff = [(32 * wave + 16 * s + j) * (2 * N) + q * 16 for s in range(2)]
        rs_voff = [(32 * wave + 16 * s + j) * 4 for s in range(2)]

        def load_w(i):
            """DMA (global -> VGPR) of this group's block of stage i % NS (block 2 i + group): 16 bytes per lane."""
            (h0, kb0), (h1, kb1) = blocks[i % NS]
            off0 = 4 * h0 * BLOCK_BYTES + kb0 * 1024
            off1 = 4 * h1 * BLOCK_BYTES + kb1 * 1024
            return Vec.from_elements(
                _load(w_rsrc, w_voff, off0 + group * (off1 - off0), 4), fx.Uint32
            )

        def load_act(rsrc, s, kb):
            # Rule 3: the row in the VGPR offset, the static K offset in the SGPR offset.
            return Vec.from_elements(_load(rsrc, a_voff[s], kb * 64, 4), fx.Uint32)

        def read_w(i):
            """LR of both blocks of stage i: per block, pair, chain the 16 bytes of the lane's MFMA row."""
            out = []
            for g in range_constexpr(2):
                base = w_rd + (i % 2) * SLOT + g * TILE
                words = [
                    [_lds_load4(base + (2 * p + t) * 1024) for t in range(2)]
                    for p in range(2)
                ]
                out.append(
                    [
                        [(_pack64(x[0], x[1]), _pack64(x[2], x[3])) for x in w2]
                        for w2 in words
                    ]
                )
            return out

        def read_factors(h, p):
            """Channel factors of columns 8 q .. 8 q + 7 of pair p of column tile h (LDS)."""
            at = ws_lds + (64 * h + 32 * p + 8 * q) * 4
            words = [_lds_load4(at + 16 * e) for e in range(2)]
            return [_f32(x[i]) for x in words for i in range(4)]

        def epilogue_words(acc, ws, s, row_scale):
            vals = [
                (acc[t][s][v] * row_scale[s]) * ws[4 * t + v]
                for t in range(2)
                for v in range(4)
            ]
            return [_bf16_pair(vals[2 * i], vals[2 * i + 1]) for i in range(4)]

        def store(rsrc, words, h, p, s):
            # Rule 3: the row in the VGPR offset, the static column offset in the SGPR offset.
            _store_dwordx4(rsrc, words, out_voff[s], OUT_AUX, (64 * h + 32 * p) * 2)

        # ======== Prologue: factors, W(0 .. AHEAD), the first tile's activations ========
        row0_first = (wg // NCG) * BM
        a_first = a_rsrc_of(row0_first)
        ws_staged = []
        for i in range_constexpr((WCH + THREADS - 1) // THREADS):
            c = tid + THREADS * i
            if const_expr(THREADS * (i + 1) > WCH):
                # Lanes past the factors repeat the last chunk (the same bytes to the same LDS address).
                c = (c < WCH).select(c, fx.Int32(WCH - 1))
            ws_staged.append((ws_lds + c * 16, _load(ws_rsrc, c * 16, 0, 4)))
        staged = {}
        acts0 = {}
        for n in range_constexpr(len(first_need)):
            kind, idx = first_need[n]
            if const_expr(kind == "w"):
                staged[idx] = load_w(idx)  # DMA W(idx)
            else:
                for s in range_constexpr(2):
                    if const_expr((idx, s) in carried):
                        acts0[(s, idx)] = load_act(a_first, s, idx)
        _lds_store(w_wr, staged.pop(0))  # W(0) r->s
        for i in range_constexpr(len(ws_staged)):
            _lds_store(ws_staged[i][0], ws_staged[i][1])
        _lds_barrier()
        if group == 1:
            _stage_end()

        # Loop-carried state: the tile's early activations, the previous tile's last column tile (accumulators,
        # row scales), W(1 .. AHEAD).
        state = [acts0[(s, kb)] for kb, s in carried]
        state += [_zeros() for _ in range(8)]
        state += [fx.Float32(0.0), fx.Float32(0.0)]
        state += [staged[s] for s in range(1, AHEAD + 1)]
        state += [_zeros().bitcast(fx.Uint32) for _ in tail]

        # ======== Main loop over the workgroup's tiles (stages unrolled) ========
        for tile_, st in range(wg, n_tiles, G, init=state):
            tile = fx.Int32(tile_)
            row0 = (tile // NCG) * BM
            first = tile < G
            a_cur = a_rsrc_of(row0)
            a_next = a_rsrc_of(row0 + row_step)
            as_cur = _rsrc(
                _address(p_a_scale) + fx.Int64(row0) * 4, fx.Int64(rows_of(row0)) * 4
            )
            out_cur = out_rsrc_of(row0, tile >= 0)
            out_prev = out_rsrc_of(first.select(row0, row0 - row_step), tile >= G)
            n_ear = len(carried)
            acts = {}
            for n in range_constexpr(len(carried)):
                kb, s = carried[n]
                acts[(s, kb)] = Vec(st[n]).bitcast(fx.Uint32)
            prev_acc = [
                [
                    [Vec(st[n_ear + 4 * p + 2 * t + s]) for s in range(2)]
                    for t in range(2)
                ]
                for p in range(2)
            ]
            prev_rs = [fx.Float32(st[n_ear + 8 + s]) for s in range(2)]
            staged = {
                s: Vec(st[n_ear + 10 + s - 1]).bitcast(fx.Uint32)
                for s in range(1, AHEAD + 1)
            }
            acts_next = {}
            row_scale = None
            acc = [None, None]
            done = {}
            # The previous tile's last compute phase's words (empty descriptor in the first tile).
            pending = []
            for n in range_constexpr(len(tail)):
                x = Vec(st[n_ear + 10 + AHEAD + n]).bitcast(fx.Uint32)
                pending.append((out_prev, [x[e] for e in range(4)], *tail[n]))
            for i in range_constexpr(NS):
                # -------- memory phase of stage i --------
                for n in range_constexpr(len(pending)):
                    rsrc, words, h, p, s = pending[n]
                    store(rsrc, words, h, p, s)  # rule 6
                pending = []
                _lds_store(
                    w_wr + ((i + 1) % 2) * SLOT, staged.pop(i + 1)
                )  # W(i+1) r->s
                staged[i + 1 + AHEAD] = load_w(i + 1 + AHEAD)  # DMA W(i+1+AHEAD)
                if const_expr(i == 0):
                    row_scale = [
                        _f32(_load(as_cur, rs_voff[s], 0, 1)[0]) for s in range(2)
                    ]
                for kb, s, nxt in act_plan.get(i, []):
                    if const_expr(nxt):
                        acts_next[(s, kb)] = load_act(
                            a_next, s, kb
                        )  # the next tile's activations
                    else:
                        acts[(s, kb)] = load_act(
                            a_cur, s, kb
                        )  # this tile's late activations
                bw = read_w(i)  # LR W(i)
                hps = epi.get(i, []) + wrap.get(i, [])
                factors = {
                    (h, p): read_factors(h, p)
                    for h, p in sorted({(h, p) for h, p, _ in hps})
                }  # LR factors
                rocdl.s_waitcnt(lgkmcnt=0)  # rule 2
                _stage_end()
                # -------- compute phase of stage i --------
                _priority(3)
                for g in range_constexpr(2):
                    h, kb = blocks[i][g]
                    if const_expr(kb == 0):
                        acc[h % 2] = [
                            [[_zeros() for _ in range(2)] for _ in range(2)]
                            for _ in range(2)
                        ]
                    cur = acc[h % 2]
                    for c in range_constexpr(2):
                        for p in range_constexpr(2):
                            for t in range_constexpr(2):
                                for s in range_constexpr(2):
                                    x = acts[(s, kb)]
                                    b = _pack64(x[2 * c], x[2 * c + 1])
                                    cur[p][t][s] = _mfma(
                                        bw[g][p][t][c], b, cur[p][t][s]
                                    )
                    if const_expr(kb == KB - 1):
                        done[h] = cur
                for n in range_constexpr(len(epi.get(i, []))):
                    h, p, s = epi[i][n]
                    words = epilogue_words(done[h][p], factors[(h, p)], s, row_scale)
                    pending.append((out_cur, words, h, p, s))
                for n in range_constexpr(len(wrap.get(i, []))):
                    h, p, s = wrap[i][n]
                    words = epilogue_words(prev_acc[p], factors[(h, p)], s, prev_rs)
                    pending.append((out_prev, words, h, p, s))
                if const_expr(hps):
                    _interleave(32, VALU_EPI * len(hps))
                _priority(0)
                _stage_end()
            last = done[NH - 1]
            new_state = [acts_next[(s, kb)] for kb, s in carried]
            new_state += [
                last[p][t][s] for p in range(2) for t in range(2) for s in range(2)
            ]
            new_state += row_scale
            new_state += [staged[NS + s] for s in range(1, AHEAD + 1)]
            new_state += [
                Vec.from_elements(pending[n][1], fx.Uint32) for n in range(len(tail))
            ]
            results = yield new_state

        # ======== Epilogue: the last tile's last column tile ========
        n_ear = len(carried)
        last_tile = wg + ((n_tiles - 1 - wg) // G) * G
        out_last = out_rsrc_of((last_tile // NCG) * BM, last_tile >= 0)
        fin_acc = [
            [
                [Vec(results[n_ear + 4 * p + 2 * t + s]) for s in range(2)]
                for t in range(2)
            ]
            for p in range(2)
        ]
        fin_rs = [fx.Float32(results[n_ear + 8 + s]) for s in range(2)]
        for n in range_constexpr(len(tail)):
            x = Vec(results[n_ear + 10 + AHEAD + n]).bitcast(fx.Uint32)
            store(out_last, [x[e] for e in range(4)], *tail[n])
        for p in range_constexpr(2):
            ws = read_factors(NH - 1, p)
            for s in range_constexpr(2):
                store(out_last, epilogue_words(fin_acc[p], ws, s, fin_rs), NH - 1, p, s)
        if group == 0:
            _stage_end()

    @flyc.jit
    def launch(
        p_a: fx.Pointer,
        p_a_scale: fx.Pointer,
        p_w: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_out: fx.Pointer,
        M: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        n_tiles = ((M + BM - 1) // BM) * NCG
        G = (n_tiles < CUSF).select(n_tiles, fx.Int32(CUSF))
        a8w4_shared_down_pp(
            p_a,
            p_a_scale,
            p_w,
            p_w_scale,
            p_out,
            M,
            G,
            value_attrs={"llvm.passthrough": [["target-features", "-packed-fp32-ops"]]},
        ).launch(
            grid=(G, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    return launch
