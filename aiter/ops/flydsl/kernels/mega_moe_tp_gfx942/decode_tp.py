# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Down decode kernels with the cross-rank sum in their epilogue (``MegaMoeTPGfx942``, M <= 32 rows), gfx942.

``compile_down_decode_tp`` builds the single-slot (``a8w4_down_decode_tp``: the Down that quantizes its rows, one
wave per routing column) or slot-pair (``a8w4_down_decode_pq_tp``, with a folded shared expert
``a8w4_down_decode_pq_shared_tp``) Down decode kernel of ``moe_gemm_2stage/gfx9_fp8/decode_a8w4.py``,
``compile_down_decode_mixed_tp`` its mixed Down (``a8w4_down_decode_mixed_tp``: the shared FP8 expert in the last
routing column) -- the same bodies (``down_decode_mixed_partials`` without / with ``SHARED``,
``down_decode_pq_partials``) and grids -- whose last
step, instead of writing the BF16 channels of its workgroup, exchanges this rank's f32 partial sums of them with the
other ranks and writes the sum over the ranks. It replaces the Down kernel **and** the all-reduce after it.

Blocks: the exchange works on blocks of 16 output channels of a token, ``NB = N / 16`` per token, block
``blk = token * NB + jj``. A slot-pair workgroup ``(j, token)`` (grid ``(N / 16, M)``) owns block ``jj = j``; a
single-slot or mixed workgroup (grid ``(N / 32, M)``, 32 channels) owns blocks ``jj = 2 j`` and ``2 j + 1`` (its
channels 0..15 and 16..31), which its waves 0 and 1 exchange side by side (a one-wave workgroup: one after the other).

Partial: the f32 value the single-GPU kernel rounds to BF16 -- this rank's routes summed in the kernel's order; with a
folded shared expert (``SHARED``, ``moe_a8w4._SharedFold``) plus this rank's shared expert output that it finds in
``out``; in the mixed kernel the shared expert is the last route.

Inbox: symmetric (same layout on every rank) uncached int32 ``[2][WORLD][MAX_M * NB][16]``: word ``[b][s][blk][c]``
holds rank s's partial of channel c of block blk in buffer b. Every word rests at the sentinel 0xFFFFFFFF, an f32 NaN
no kernel stores (a computed 0xFFFFFFFF is sent as 0x7FFFFFFF), so the data is its own flag: no separate flag, no
fence.

Destinations (``DEST``, compile time): "ar" (all-reduce, ``MegaMoeTPGfx942``): every rank sends its partial to every
peer, every rank sums and writes the block. "dp" (reduce-scatter, ``MegaMoeTPGfx942`` with ``comm_mode="ag_rs"``:
rank r holds the tokens ``[r * M / WORLD, (r + 1) * M / WORLD)``): only the token's home rank ``token // (M / WORLD)``
receives, sums and writes it (``out`` [M, N] on every rank, the other rows left as they are), the other ranks send to
it alone. Kernel names of "dp" end in ``_rs``.

Schedule: after the waves' partials are in LDS, the exchanging wave goes on alone: it loads (scalar memory, one batch
under the LDS reads of the partial; not in the body's head, where they raise the slot-pair kernel's VGPRs past an
occupancy step on some shapes) the block's buffer ``b = parity[blk]``, ``err`` and the ranks' inbox addresses, then
lane ``l = 16 s + c`` (rank s, channel c; lanes of ranks >= WORLD idle):

1. send: for a peer s that receives the block, this rank's partial of channel c into word ``[b][rank][blk][c]`` of
   rank s's inbox (system scope, written through: one 64-byte write per peer);
2. wait (a rank that receives the block): poll the words ``[b][s][blk][c]`` of the own inbox until no peer's lane
   sees the sentinel;
3. put the sentinels back, add the ranks' partials in rank order 0..WORLD-1 in f32 (the own one from registers),
   lanes 0..15 store the BF16 channels (a rank that receives the block), lane 0 flips ``parity[blk]`` (every rank).

Deferred blocks (``DEFER``, the mixed kernel with "ar"): the workgroup of an even token t with a next one (t + 1 < M,
the lead) does step 1 for its blocks with this rank's own slot ``[b][rank][blk]`` of the own inbox among the
destinations (no peer writes it with "ar") and ends: it never waits. The workgroup of token t + 1 (the finisher) does
step 1 for its own blocks, then steps 2-3 for token t's blocks -- waiting for every slot, the own one included, which
is also where the own partial comes from -- and then for its own. The last token of an odd M exchanges alone. Why: at
DeepSeek-V4.1 TP4 the mixed Down's workgroups (7 waves, 104 VGPRs) fit two per CU, M = 2 rows take two rounds of
them, and a workgroup waiting for the peers holds its slot; with half of them never waiting the second round starts
earlier (paired: ds_layer_tp4 M = 2 1.7-1.9 % faster; ``MegaMoeTPGfx942`` uses it from DECODE_TP_DEFER_MIN_M rows).

Naming: ``tab`` int64 [WORLD] the ranks' inbox addresses (as int32); ``parity`` int32 [MAX_M * NB] (zeroed once,
this rank's, plain device memory); ``err`` int32 [1]; ``limit`` the wait bound in ``LIMIT_TICKS`` timer ticks.

Rules:

1. No deadlock: a workgroup only waits for the peers' workgroups of its own blocks, which send before they wait, and
   workgroups are dispatched in index order on each XCD: the smallest block anybody waits for belongs to a running
   workgroup (it sends) or to one not dispatched although every slot of its XCD holds a smaller block waiting for an
   even smaller one -- a contradiction. A one-wave workgroup exchanges its blocks in order, as its peers do. Deferred
   blocks keep it: a finisher sends before it waits, and the leads it waits for have smaller indices and never wait.
2. Two buffers: a peer writes word ``[b][s][blk][c]`` again two calls using blk later, after it received this rank's
   data of the call in between, sent after this rank's kernel of this call (sentinel resets included) completed.
   With "ar" every rank receives every block; with "dp" a rank receives the blocks of its own tokens, so every rank
   must hold a token in every call (M >= WORLD). The parity of a block flips once per call that uses it, on every
   rank alike (every rank makes the same calls with the same M): no host state, so CUDA graph replays advance it too.
   A deferred block's own slot is written by the lead and reset by the finisher of the same call; the finisher flips
   the block's parity after it received the lead's word, whose address the lead took from the parity: both read the
   same buffer.
3. Bounded waits: a wait gives up after ``limit * LIMIT_TICKS`` ticks of the 100 MHz timer (after its first poll if
   ``err`` is already set), ORs ``ERR_TIMEOUT`` into ``err`` and goes on: wrong output, never a hang. A timeout can
   leave the inbox dirty (a late peer's word): later calls are wrong until the inboxes are refilled with 0xFF and the
   parities zeroed (``MegaMoeTPGfx942.reset``).
4. Bitwise equal outputs: every rank that writes a block adds the same f32 partials in the same order and rounds
   once (a deferred block's own partial read back from the own slot is the word the peers received).
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import scf
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import gpu, rocdl
from flydsl.expr.utils.arith import _to_raw as _raw

from ..communication_ops_utils import (
    atomic_or_global_at,
    load_i32_global_system,
    memrealtime,
    store_i32_global_system_monotonic,
)
from ..moe_gemm_2stage.gfx9_fp8 import common as fxh
from ..moe_gemm_2stage.gfx9_fp8 import decode_a8w4 as dec
from ..moe_gemm_2stage.gfx9_fp8.stream_a8w4 import _address, _pack64
from .tp_reduce import LIMIT_TICKS, _ballot_any, _when

# Bit of ``err`` set by a wait of these kernels that gave up (tp_reduce.ERR_TIMEOUT is 1).
ERR_TIMEOUT = 2
SENTINEL = -1  # 0xFFFFFFFF
_LIMIT_SHIFT = LIMIT_TICKS.bit_length() - 1
DESTS = ("ar", "dp")


def inbox_words(N, WORLD, MAX_M):
    """int32 words of the symmetric inbox of ``compile_down_decode_tp`` / ``compile_down_decode_mixed_tp``."""
    return 2 * WORLD * MAX_M * N


def kernel_name(base, DEST):
    """Name of the cross-rank variant of the decode Down kernel ``base`` (``a8w4_down_decode...``) for ``DEST``."""
    return base + "_tp" + ("" if DEST == "ar" else "_rs")


def _s_load(p, offset, count=1):
    """Scalar (SMEM) load of ``count`` (1 or 4) int32 words at word ``offset`` (wave-uniform) of the tensor at ``p``."""
    ptr = rocdl.make_buffer_ptr(fxh._as_ptr(p, fx.Int32))
    return rocdl.s_buffer_load(ptr, offset, count=count)


def _exchange_state(blk, WORLD, p_tab, p_parity, p_err):
    """Scalar loads of block ``blk``'s buffer, ``err`` and the ranks' inbox addresses (int32 words)."""
    words = [_s_load(p_parity, blk), _s_load(p_err, 0)]
    for q in range(0, 2 * WORLD, 4):
        row = _s_load(p_tab, q, count=4)
        words += [fx.Int32(row[i]) for i in range(4)]
    return words


def _keep(values):
    """Empty side-effecting asm reading the scalar ``values`` (Int32 / Int64): pins the loads producing them before
    this point. LLVM would otherwise sink these loads (no memory effects) to their first use, apart from each other
    and behind the exchange's branches: their latencies would add up in the tail."""
    # Raw llvm.inline_asm: FlyDSL has no opaque use of a value (as kernels_common.hold).
    from flydsl._mlir.dialects import llvm

    operands = [v.ir_value() for v in values]
    llvm.inline_asm(
        None, operands, "", ",".join(["s"] * len(operands)), has_side_effects=True
    )


def _pick(values, idx):
    """``values[idx]`` by selects (``idx`` per lane)."""
    v = values[0]
    for s in range(1, len(values)):
        v = (idx == fx.Int32(s)).select(values[s], v)
    return v


def _spin_value(poll, limit):
    """Poll until ``poll()`` -> (pending: wave-uniform i1, value: i32) is not pending or ``limit * LIMIT_TICKS``
    timer ticks have passed; returns (gave up: wave-uniform i1, the last value)."""
    # Raw scf.while: a loop-carried value in a helper outside the kernel function, which FlyDSL's AST rewriter does
    # not convert (as tp_reduce._spin).
    loc = ir.Location.unknown()
    i32 = fx.Int32.ir_type
    start = memrealtime()
    zero = fx.Int32(0).ir_value()
    loop = scf.WhileOp([i32, i32], [zero, zero], loc=loc)
    loop.regions[0].blocks.append(i32, i32, arg_locs=[loc, loc])
    loop.regions[1].blocks.append(i32, i32, arg_locs=[loc, loc])
    after = loop.regions[1].blocks[0]
    with ir.InsertionPoint(loop.regions[0].blocks[0]):
        pending, value = poll()
        elapsed = (memrealtime() - start) >> _LIMIT_SHIFT
        go = pending & (elapsed < fx.Int64(limit))
        scf.ConditionOp(
            _raw(go),
            [
                pending.select(fx.Int32(1), fx.Int32(0)).ir_value(),
                fx.Int32(value).ir_value(),
            ],
            loc=loc,
        )
    with ir.InsertionPoint(after):
        rocdl.s_sleep(2)
        scf.YieldOp(list(after.arguments), loc=loc)
    return fx.Int32(loop.results[0]) != 0, fx.Int32(loop.results[1])


def _home(token, M, WORLD):
    """Home rank of ``token`` among ``M = WORLD * M_r`` tokens: ``token // M_r`` (``DEST`` "dp")."""
    local = M >> (WORLD.bit_length() - 1)
    home = fx.Int32(0)
    for s in range(1, WORLD):
        home = home + (token >= local * s).select(fx.Int32(1), fx.Int32(0))
    return home


def _exchange_send(
    partial,
    lane,
    jj,
    token,
    M,
    p_tab,
    p_parity,
    p_err,
    rank,
    NB,
    BLKS,
    WORLD,
    DEST,
    OWN=False,
):
    """Step 1 of the module docstring for block ``jj`` (wave-uniform) of ``token``: the block's state, then this
    rank's partial ``partial()`` of channel ``lane % 16`` (None: nothing sent) to the peers that receive the block;
    ``OWN``: into the own slot of this rank's inbox too (a deferred block, module docstring). Returns the state of
    ``_exchange_recv``."""
    blk = token * NB + jj
    state = _exchange_state(blk, WORLD, p_tab, p_parity, p_err)
    y = None if partial is None else partial()
    # Issued together, under the partial's LDS reads: one wait (else sunk to each first use, behind branches).
    _keep(state)
    buf, err = state[0], state[1]
    bases = [
        _pack64(fx.Uint32(state[2 + 2 * s]), fx.Uint32(state[3 + 2 * s]))
        for s in range(WORLD)
    ]
    src = lane // 16
    c = lane % 16
    peer = (src < WORLD) & (src != rank)
    if DEST == "ar":
        send, recv, writes = peer, peer, lane < 16
    else:
        home = _home(token, M, WORLD)
        send = peer & (src == home)
        recv = peer & (rank == home)
        writes = (lane < 16) & (rank == home)
    if OWN:
        send = send | (src == rank)
    slot_rank = (src < WORLD).select(src, rank)

    def word(base, s):
        """Address of word [buf][s][blk][c] of the inbox at ``base``."""
        return base + fx.Int64((((buf * WORLD + s) * BLKS + blk) * 16 + c) * 4)

    if y is not None:
        bits = y.bitcast(fx.Int32)
        bits = (bits == fx.Int32(SENTINEL)).select(fx.Int32(0x7FFFFFFF), bits)
        _when(
            send,
            lambda: store_i32_global_system_monotonic(
                word(_pick(bases, slot_rank), rank), bits
            ),
        )
    return blk, y, buf, err, bases, src, c, recv, writes, slot_rank, word


def _exchange_recv(
    sent, lane, jj, token, p_out, p_parity, p_err, rank, limit, N, WORLD, OWN=False
):
    """Steps 2-3 of the module docstring for the block of ``_exchange_send``'s state ``sent``; ``OWN``: this rank's
    partial from the own slot of its inbox (a deferred block), else from the registers.
    """
    blk, y, buf, err, bases, src, c, recv, writes, slot_rank, word = sent
    if OWN:
        recv = recv | (src == rank)
    own = word(_pick(bases, rank), slot_rank)

    def poll():
        seen = fx.Int32(load_i32_global_system(own))
        return _ballot_any(recv & (seen == fx.Int32(SENTINEL))), seen

    late, seen = _spin_value(poll, (err != fx.Int32(0)).select(fx.Int32(0), limit))
    _when(recv, lambda: store_i32_global_system_monotonic(own, fx.Int32(SENTINEL)))

    total = None
    for s in range(WORLD):
        v = fx.Int32(gpu.shuffle_idx(seen, fx.Int32(16 * s) + c, 64)).bitcast(
            fx.Float32
        )
        if not OWN:
            v = (rank == fx.Int32(s)).select(y, v)
        total = v if total is None else total + v

    def store_out():
        out = fx.make_view(
            fxh._as_ptr(p_out, fx.BFloat16) + fx.Int64(token) * N, fx.make_layout(N, 1)
        )
        out[jj * 16 + c] = fxh._f32_to_bf16(total)

    def flip():
        fx.recast_iter(fx.Int32, fxh._as_ptr(p_parity))[blk] = buf ^ fx.Int32(1)

    _when(writes, store_out)
    _when(lane == 0, flip)
    _when(late & (lane == 0), lambda: atomic_or_global_at(_address(p_err), ERR_TIMEOUT))


def _exchange(
    partial,
    lane,
    jj,
    token,
    M,
    p_out,
    p_tab,
    p_parity,
    p_err,
    rank,
    limit,
    N,
    NB,
    BLKS,
    WORLD,
    DEST,
):
    """One wave after the body (module docstring, steps 1-3) for block ``jj`` (wave-uniform) of ``token``;
    ``partial()`` is this rank's partial of channel ``lane % 16`` of the block."""
    sent = _exchange_send(
        partial, lane, jj, token, M, p_tab, p_parity, p_err, rank, NB, BLKS, WORLD, DEST
    )
    _exchange_recv(sent, lane, jj, token, p_out, p_parity, p_err, rank, limit, N, WORLD)


def _exchange_pair(partial, tid, j, token, WAVES, *args):
    """Blocks ``2 j`` and ``2 j + 1`` of a 32-channel workgroup (module docstring, "Blocks"): waves 0 and 1 side by
    side, a one-wave workgroup one after the other; ``partial(c)`` is this rank's partial of the workgroup's channel
    ``c`` (0..31)."""
    if WAVES >= 2:

        def wave():
            sub = dec._wave_index(tid)
            lane = tid % 64
            _exchange(
                lambda: partial(sub * 16 + lane % 16), lane, 2 * j + sub, token, *args
            )

        _when(tid < 128, wave)
    else:

        def wave():
            for sub in range(2):
                _exchange(
                    lambda sub=sub: partial(sub * 16 + tid % 16),
                    tid,
                    2 * j + sub,
                    token,
                    *args,
                )

        _when(tid < 64, wave)


def _exchange_pair_deferred(partial, tid, j, token, M, *args):
    """``_exchange_pair`` (two or more waves) with the deferred blocks of the module docstring: the workgroup of an
    even token with a next one sends its partials (into the own inbox slot too) and ends; the next token's
    workgroup sends its own, then receives and writes both tokens' blocks; the last of an odd M exchanges alone.
    """
    p_out, p_tab, p_parity, p_err, rank, limit, N, NB, BLKS, WORLD, DEST = args
    assert DEST == "ar", DEST
    send_args = (p_tab, p_parity, p_err, rank, NB, BLKS, WORLD, DEST)
    recv_args = (p_out, p_parity, p_err, rank, limit, N, WORLD)

    def wave():
        sub = dec._wave_index(tid)
        lane = tid % 64
        jj = 2 * j + sub

        def part():
            return partial(sub * 16 + lane % 16)

        odd = (token % 2) == fx.Int32(1)
        even = (token % 2) == fx.Int32(0)
        paired = (token + 1) < M

        def lead():
            _exchange_send(part, lane, jj, token, M, *send_args, OWN=True)

        def finish():
            mine = _exchange_send(part, lane, jj, token, M, *send_args)
            prev = _exchange_send(None, lane, jj, token - 1, M, *send_args)
            _exchange_recv(prev, lane, jj, token - 1, *recv_args, OWN=True)
            _exchange_recv(mine, lane, jj, token, *recv_args)

        def alone():
            _exchange(part, lane, jj, token, M, *args)

        _when(even & paired, lead)
        _when(odd, finish)
        _when(even & (token + 1 >= M), alone)

    _when(tid < 128, wave)


@functools.cache
def compile_down_decode_tp(
    *,
    N,
    K,
    TOPK,
    WAVES,
    WORLD,
    MAX_M,
    PAIRED,
    SHARED=False,
    ID_COLS=None,
    DEST="ar",
    MIXED=None,
    K_REAL=None,
):
    """Launcher ``(mid, mid_scale, topk_ids, topk_weight, w, w_delta, w_scale, out, M, tab, parity, err, rank, limit,
    stream)`` (module docstring): the arguments of ``decode_a8w4.compile_a8w4_down_decode_mixed`` without ``SHARED``
    (``WAVES`` = ``TOPK``; ``PAIRED``: ``compile_a8w4_down_decode_pq`` with ``SHARED`` / ``ID_COLS``) with ``N``,
    ``K``, ``TOPK``, ``WAVES``, then the
    exchange state of ``WORLD`` (2 or 4) ranks for batches of up to ``MAX_M`` rows; ``DEST`` the destination rule.
    ``MIXED`` = ``(E, KP)`` (``PAIRED``, not ``SHARED``): the slot-pair Down with the mixed decode's shared expert in
    its last column and wave (``decode_a8w4.down_decode_pq_partials``; ``TOPK`` / ``WAVES`` count them, the routing
    has ``TOPK`` columns), launcher ``(mid, mid_scale, topk_ids, topk_weight, w, w_delta, w_scale, shared_w,
    shared_scale, out, M, tab, parity, err, rank, limit, stream)``. ``K_REAL`` (zero-padded ``K``): the partials' tail
    step over the last 64-K block's real first half (``decode_a8w4.down_decode_mixed_partials``).
    """
    assert WORLD in (2, 4), WORLD  # lanes 16 s + c of one wave cover the ranks
    assert DEST in DESTS, DEST
    assert (
        N % (16 if PAIRED else 32) == 0 and K % 64 == 0
    ), f"unsupported Down decode shape N={N} K={K}"
    assert PAIRED or not SHARED
    assert MIXED is None or (PAIRED and not SHARED)
    mixed = MIXED is not None
    NB = N // 16
    tail = (N, NB, MAX_M * NB, WORLD, DEST)
    if PAIRED:
        if mixed:
            assert ID_COLS in (None, TOPK) and dec.down_decode_pq_mixed_fits(
                K, TOPK, WAVES
            ), f"unsupported mixed slot-pair Down shape K={K} TOPK={TOPK} WAVES={WAVES}"
        else:
            assert K // 16 <= 64 * WAVES
        ID_COLS = TOPK if ID_COLS is None else ID_COLS
        PREFETCH = dec.down_decode_pq_prefetch(K, TOPK - mixed, WAVES - mixed)
        Storage = dec.down_decode_pq_storage(K, TOPK, WAVES, mixed)
        base = (
            "a8w4_down_decode_pq"
            + ("_shared" if SHARED else "")
            + ("_mixed" if mixed else "")
        )
        grid_x = NB
    else:
        # The Down that quantizes its rows: one wave per routing column (decode_a8w4.compile_a8w4_down_decode_mixed
        # without SHARED).
        assert WAVES == TOPK and dec.down_decode_mixed_fits(
            K, TOPK, SHARED=False
        ), f"unsupported Down decode shape K={K} TOPK={TOPK} WAVES={WAVES}"
        PREFETCH = dec.down_decode_mixed_prefetch(K, False)
        Storage = dec.down_decode_mixed_storage(K, TOPK, False)
        base = "a8w4_down_decode"
        grid_x = N // 32

    def body(
        p_mid,
        p_mid_scale,
        p_ids,
        p_topk_weight,
        p_weight,
        p_w_delta,
        p_w_scale,
        p_out,
        M,
        state,
        shared=(),
    ):
        if PAIRED:
            tid, j, token, part_base, shared_value = dec.down_decode_pq_partials(
                N,
                K,
                TOPK,
                WAVES,
                SHARED,
                ID_COLS,
                PREFETCH,
                Storage,
                p_mid,
                p_mid_scale,
                p_ids,
                p_topk_weight,
                p_weight,
                p_w_delta,
                p_w_scale,
                p_out,
                *((MIXED, *shared) if mixed else ()),
                **({} if K_REAL is None else {"K_REAL": K_REAL}),
            )
            gpu.barrier()
            if mixed:
                total = lambda: dec.down_decode_pq_mixed_sum(WAVES, part_base, tid % 16)
            else:
                total = lambda: dec.down_decode_pq_sum(
                    WAVES, part_base, tid % 16, shared_value
                )
            _when(
                tid < 64,
                lambda: _exchange(
                    total,
                    tid,
                    j,
                    token,
                    M,
                    p_out,
                    *state,
                    *tail,
                ),
            )
        else:
            # The shared expert's pointers of the mixed kernel: unread without SHARED.
            tid, j, token, part_base = dec.down_decode_mixed_partials(
                N,
                K,
                K,
                TOPK,
                0,
                False,
                PREFETCH,
                Storage,
                p_mid,
                p_ids,
                p_topk_weight,
                p_weight,
                p_w_delta,
                p_w_scale,
                p_weight,
                p_w_scale,
                K_REAL,
            )
            gpu.barrier()
            _exchange_pair(
                lambda c: dec.down_decode_mixed_sum(TOPK, part_base, c),
                tid,
                j,
                token,
                WAVES,
                M,
                p_out,
                *state,
                *tail,
            )

    # The shared expert's weight pointers: kernel arguments with MIXED only (none otherwise, the arguments unchanged).
    SP = fx.Pointer if mixed else fx.Constexpr

    @flyc.kernel(name=kernel_name(base, DEST))
    def a8w4_down_decode_tp(
        p_mid: fx.Pointer,
        p_mid_scale: fx.Pointer,
        p_ids: fx.Pointer,
        p_topk_weight: fx.Pointer,
        p_weight: fx.Pointer,
        p_w_delta: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_out: fx.Pointer,
        M: fx.Int32,
        p_tab: fx.Pointer,
        p_parity: fx.Pointer,
        p_err: fx.Pointer,
        rank: fx.Int32,
        limit: fx.Int32,
        p_shared: SP = None,
        p_shared_scale: SP = None,
    ):
        body(
            p_mid,
            p_mid_scale,
            p_ids,
            p_topk_weight,
            p_weight,
            p_w_delta,
            p_w_scale,
            p_out,
            M,
            (p_tab, p_parity, p_err, rank, limit),
            (p_shared, p_shared_scale),
        )

    if mixed:

        @flyc.jit
        def launch_mixed(
            p_mid: fx.Pointer,
            p_mid_scale: fx.Pointer,
            p_ids: fx.Pointer,
            p_topk_weight: fx.Pointer,
            p_weight: fx.Pointer,
            p_w_delta: fx.Pointer,
            p_w_scale: fx.Pointer,
            p_shared: fx.Pointer,
            p_shared_scale: fx.Pointer,
            p_out: fx.Pointer,
            M: fx.Int32,
            p_tab: fx.Pointer,
            p_parity: fx.Pointer,
            p_err: fx.Pointer,
            rank: fx.Int32,
            limit: fx.Int32,
            stream: fx.Stream,
        ):
            CompilationContext.get_current()
            a8w4_down_decode_tp(
                p_mid,
                p_mid_scale,
                p_ids,
                p_topk_weight,
                p_weight,
                p_w_delta,
                p_w_scale,
                p_out,
                M,
                p_tab,
                p_parity,
                p_err,
                rank,
                limit,
                p_shared,
                p_shared_scale,
            ).launch(grid=(grid_x, M, 1), block=(64 * WAVES, 1, 1), stream=stream)

        return launch_mixed

    @flyc.jit
    def launch(
        p_mid: fx.Pointer,
        p_mid_scale: fx.Pointer,
        p_ids: fx.Pointer,
        p_topk_weight: fx.Pointer,
        p_weight: fx.Pointer,
        p_w_delta: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_out: fx.Pointer,
        M: fx.Int32,
        p_tab: fx.Pointer,
        p_parity: fx.Pointer,
        p_err: fx.Pointer,
        rank: fx.Int32,
        limit: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        a8w4_down_decode_tp(
            p_mid,
            p_mid_scale,
            p_ids,
            p_topk_weight,
            p_weight,
            p_w_delta,
            p_w_scale,
            p_out,
            M,
            p_tab,
            p_parity,
            p_err,
            rank,
            limit,
        ).launch(grid=(grid_x, M, 1), block=(64 * WAVES, 1, 1), stream=stream)

    return launch


@functools.cache
def compile_down_decode_mixed_tp(
    *, N, K, KP, TOPK, E, WORLD, MAX_M, DEST="ar", DEFER=False
):
    """Launcher ``(mid, topk_ids, topk_weight, w, w_delta, w_scale, shared_w, shared_scale, out, M, tab, parity, err,
    rank, limit, stream)`` (module docstring): the arguments of ``decode_a8w4.compile_a8w4_down_decode_mixed`` with
    ``N``, ``K``, ``KP``, ``TOPK`` (the shared expert's column included), ``E``, then the exchange state as in
    ``compile_down_decode_tp``; ``DEFER``: the deferred blocks of the module docstring (``DEST`` "ar").
    """
    assert WORLD in (2, 4), WORLD
    assert DEST in DESTS, DEST
    assert not DEFER or (DEST == "ar" and TOPK >= 2), (DEST, TOPK)
    assert (
        N % 32 == 0 and KP % 64 == 0 and KP >= K and dec.down_decode_mixed_fits(K, TOPK)
    ), f"unsupported mixed Down decode shape N={N} K={K} KP={KP} TOPK={TOPK}"
    NB = N // 16
    tail = (N, NB, MAX_M * NB, WORLD, DEST)
    # The single-GPU mixed Down's waves (the shared column on two where that fits) and prefetch.
    _, WAVES = dec._down_mixed_waves(K, TOPK, True)
    PREFETCH = dec.down_decode_mixed_prefetch(K, True)
    Storage = dec.down_decode_mixed_storage(K, TOPK, True)
    if DEFER:
        exchange = _exchange_pair_deferred
    else:

        def exchange(partial, tid, j, token, M, *args):
            _exchange_pair(partial, tid, j, token, WAVES, M, *args)

    @flyc.kernel(name=kernel_name("a8w4_down_decode_mixed", DEST))
    def a8w4_down_decode_mixed_tp(
        p_mid: fx.Pointer,
        p_ids: fx.Pointer,
        p_topk_weight: fx.Pointer,
        p_weight: fx.Pointer,
        p_w_delta: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_shared: fx.Pointer,
        p_shared_scale: fx.Pointer,
        p_out: fx.Pointer,
        M: fx.Int32,
        p_tab: fx.Pointer,
        p_parity: fx.Pointer,
        p_err: fx.Pointer,
        rank: fx.Int32,
        limit: fx.Int32,
    ):
        tid, j, token, part_base = dec.down_decode_mixed_partials(
            N,
            K,
            KP,
            TOPK,
            E,
            True,
            PREFETCH,
            Storage,
            p_mid,
            p_ids,
            p_topk_weight,
            p_weight,
            p_w_delta,
            p_w_scale,
            p_shared,
            p_shared_scale,
        )
        gpu.barrier()
        exchange(
            lambda c: dec.down_decode_mixed_sum(TOPK, part_base, c),
            tid,
            j,
            token,
            M,
            p_out,
            p_tab,
            p_parity,
            p_err,
            rank,
            limit,
            *tail,
        )

    @flyc.jit
    def launch(
        p_mid: fx.Pointer,
        p_ids: fx.Pointer,
        p_topk_weight: fx.Pointer,
        p_weight: fx.Pointer,
        p_w_delta: fx.Pointer,
        p_w_scale: fx.Pointer,
        p_shared: fx.Pointer,
        p_shared_scale: fx.Pointer,
        p_out: fx.Pointer,
        M: fx.Int32,
        p_tab: fx.Pointer,
        p_parity: fx.Pointer,
        p_err: fx.Pointer,
        rank: fx.Int32,
        limit: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        a8w4_down_decode_mixed_tp(
            p_mid,
            p_ids,
            p_topk_weight,
            p_weight,
            p_w_delta,
            p_w_scale,
            p_shared,
            p_shared_scale,
            p_out,
            M,
            p_tab,
            p_parity,
            p_err,
            rank,
            limit,
        ).launch(grid=(N // 32, M, 1), block=(64 * WAVES, 1, 1), stream=stream)

    return launch
