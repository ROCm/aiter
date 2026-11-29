# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Entry all-gather of the ag_rs mode fused with the op's input quantization (``MegaMoeTPGfx942``), gfx942.

``compile_quant_ag_tp`` replaces the all-gather of x and the routing **and** the per-row FP8 quantization of the
gathered rows that the op runs first: every rank quantizes only its own M_r rows, stores them with their routing into
its own outputs and into every peer's inbox over hipIpc symmetric memory, then copies the peers' rows from its inbox
into its outputs. The bytes are ``stream_a8w4.compile_stream_prep``'s (``scale = amax / 240``, 1 for a zero row;
``q = RNE(clamp(x / scale, +-240))``, -0 -> +0: the bytes of every input quantization of ``moe_a8w4``; the quotient
comes from a corrected reciprocal product, ``_fp8_words``), so the op on the gathered FP8 rows
(``moe_a8w4._TPHooks.x_scale``) gives bitwise the output of the all-gather followed by the op.

Tile: a row quad, rows ``4 q .. 4 q + 3`` of a rank's M_r. Workgroup ``w`` (4 waves) takes the quads ``w, w + nwg,
..`` (``nwg = grid(M_r)``, the same on every rank); wave ``i`` takes row ``4 q + i``. A row is read in 1024-column
chunks (the last one 512 columns when ``H % 1024 == 512``), 16 columns per lane: two 16-byte loads of BF16, one
16-byte store of FP8.

Schedule (one workgroup): push loop over its quads: x and routing loads -> wave max of |x| -> quantize -> stores
into the own outputs (plain stores) and into every peer's inbox (system scope, written through); then ``s_waitcnt
vmcnt(0)``, workgroup barrier, ``F[w][rank] = epoch & _EPOCH_BITS`` (the epoch's low 30 bits, rule 1) on every peer
-> wait for ``F[w][s]`` of every peer s in the own flags -> copy loop over the same quads of every peer: inbox loads
(system scope) of all peers' rows, then their (plain) stores into the outputs -> ``epoch[w]`` stored back.

Naming: ``m`` = M_r, ``M = WORLD * m``; rank r's row i is global row ``g = r * m + i``. Inputs x BF16 [m, H], ids
int32 [m, WIDTH], tw f32 [m, WIDTH] (contiguous); outputs (plain device memory) xq FP8 [M, H], xs f32 [M], ido int32
[M, WIDTH], two f32 [M, WIDTH]. ``tab`` int64 [2, WORLD] (as int32): per rank the address of its ``inbox`` (row g at
``g * REC``, ``REC = H + META`` bytes: the FP8 row, then the scale, the WIDTH ids and the WIDTH weights, a word each)
and its ``flags`` (int32 ``[NWG_MAX * WORLD]``: ``F[w][s]`` at ``w * WORLD + s``); ``epoch`` int32 [NWG_MAX] (this
rank's, plain device memory); ``err`` int32 [1]; ``limit`` the wait bound in ``tp_reduce.LIMIT_TICKS`` timer ticks.

Rules (``tp_reduce``'s protocol):

1. Epochs live on the device: workgroup w's epoch is ``epoch[w] + 1``, stored back once it is done. Every rank makes
   the same calls with the same ``nwg``, so the epochs agree without a host counter (CUDA graph replays advance
   them). Flags hold the last epoch's low 30 bits and are never cleared between calls.
2. Release: payload stores (system scope), ``s_waitcnt vmcnt(0)``, workgroup barrier, then the flag stores (system
   scope). Acquire: wave 0 polls the flags with system-scope loads, workgroup barrier, then the inbox loads (system
   scope: past the caches).
3. Reuse across calls: a rank writes a peer's inbox again only in its next call's kernel, which follows the layer's
   reduce-scatter of this call (fused or not) on its stream. That needs data every peer sends after its own kernel of
   this call, copies included, ended (every rank has M_r >= 1 home tokens, so every exit hears from every peer).
4. No deadlock: the pushes never wait, and workgroup w only waits for workgroup w of the peers; workgroups are
   dispatched in index order on every XCD, so the lowest unfinished one is resident on every rank (``tp_reduce``
   rule 4).
5. Bounded waits: as ``tp_reduce`` rule 5 (``ERR_TIMEOUT`` here): a wait gives up after ``limit * LIMIT_TICKS``
   ticks (after its first poll if ``err`` is already set), ORs ``ERR_TIMEOUT`` into ``err`` and copies what the
   inbox holds: wrong output, never a hang. ``MegaMoeTPGfx942.reset`` zeroes the flags and epochs.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import gpu, rocdl
from flydsl.expr.typing import T

from ..communication_ops_utils import atomic_or_global_at
from ..moe_gemm_2stage.gfx9_fp8.stream_a8w4 import (
    _DROP,
    _abs_bits_max,
    _address,
    _clamp240,
    _fp8_byte,
    _lanes_max,
    _load,
    _pack64,
    _pack_bytes,
    _row_scale,
    _rsrc,
    _uniform,
    _uniform_if,
)
from .tp_reduce import (
    _EPOCH_BITS,
    SYS,
    _ballot_any,
    _loop,
    _spin,
    _store,
    _when,
    _when_int,
)

# Bit of ``err`` set by a wait of this kernel that gave up (tp_reduce: 1, decode_tp: 2, sum_tp: 4).
ERR_TIMEOUT = 8
# Most workgroups of a launch (flags and epochs per rank).
NWG_MAX = 256
# Bytes of an inbox row after its FP8 row: the scale, the ids and the weights, a word each.
META = 128
WIDTH_MAX = (META // 4 - 1) // 2


def inbox_bytes(H, rows):
    """Bytes of the symmetric inbox of ``rows`` gathered rows (the batch bound) of hidden size ``H``."""
    return rows * (H + META)


def flag_words(WORLD):
    """int32 words of the symmetric flags."""
    return NWG_MAX * WORLD


def grid(m):
    """Workgroups of a launch for ``m`` rows per rank."""
    return min(NWG_MAX, -(-m // 4))


# Row scales below this quantize with IEEE divisions (``_fp8_words``): from it up, every intermediate of the corrected
# quotient that can still decide a non-zero FP8 byte is a normal number, whatever the denormal mode.
SCALE_MIN = 2.0**-60


def _scale_odd(scale):
    """Wave-uniform: some lane's row scale is below ``SCALE_MIN``, above 3e38 or NaN (``_fp8_words``' IEEE path)."""
    # scale != scale: the NaN test of the device value (an fx.Float32 comparison, not a Python self-comparison).
    return _ballot_any(
        (scale < SCALE_MIN) | (scale > 3.0e38) | (scale != scale)  # noqa: PLR0124
    )


def _fp8_words(values, scale, recip, odd):
    """FP8 words (4 bytes each, byte i of a word at bits 8 i) of ``values / scale``, bitwise ``stream_a8w4._fp8_bytes``:
    the correctly rounded quotient, clamp +-240, RNE to FP8 E4M3FNUZ, -0 -> +0.

    ``recip`` is ``1 / scale`` correctly rounded (one IEEE division per row). ``q = v * recip`` and one Markstein
    correction ``fma(fma(-q, scale, v), recip, q)`` give the correctly rounded quotient: checked exhaustively on gfx942
    for every BF16 row peak whose scale is at least ``SCALE_MIN`` and every BF16 value up to it. Unlike
    ``_fp8_bytes``' bracket, no value needs the IEEE divisions (a wave redid them for all its values, several
    microseconds per row, whenever a row's values sat on FP8 rounding ties); ``odd`` (``_scale_odd``) takes them for
    the whole wave.
    """
    fast = []
    for i in range(0, len(values), 4):
        q = []
        for v in values[i : i + 4]:
            q0 = v * recip
            residual = fx.Float32(fx.fma(-q0, scale, v))
            q.append(_clamp240(fx.Float32(fx.fma(residual, recip, q0))))
        # v_cvt_pk_fp8_f32 (FlyDSL 0.5.3 has no typed FP8 conversion, see stream_a8w4._fp8_raw): bytes 0 and 1, then
        # bytes 2 and 3 into the high half of the same word.
        low = fx.Int32(rocdl.cvt_pk_fp8_f32(T.i32, q[0], q[1], fx.Int32(0), False))
        word = fx.Uint32(rocdl.cvt_pk_fp8_f32(T.i32, q[2], q[3], low, True))
        mag = word & fx.Uint32(0x7F7F7F7F)
        # -0 -> +0: a byte keeps its sign bit only when its magnitude is not zero.
        keep = (mag + fx.Uint32(0x7F7F7F7F)) & fx.Uint32(0x80808080)
        fast.append(mag | (word & keep))
    return _uniform_if(
        odd,
        lambda: [
            _pack_bytes([_fp8_byte(v / scale) for v in values[i : i + 4]])
            for i in range(0, len(values), 4)
        ],
        fast,
    )


@functools.cache
def compile_quant_ag_tp(*, WORLD, H, WIDTH):
    """Launcher ``(x, ids, tw, xq, xs, ido, two, tab, epoch, err, m, rank, limit, nwg, stream)`` (module docstring).

    ``WORLD`` ranks (2, 4 or 8), hidden size ``H`` (``% 512 == 0``), ``WIDTH`` routing columns (at most
    ``WIDTH_MAX``); ``M * (H + META) < 2**31``. Grid: ``nwg = grid(m)`` workgroups of 256 threads.
    """
    assert WORLD in (2, 4, 8), WORLD
    assert H % 512 == 0, H
    assert 1 <= WIDTH <= WIDTH_MAX, WIDTH
    REC = H + META
    CHUNKS = -(-H // 1024)
    HALF = H % 1024 != 0  # the last chunk has 512 columns: lanes 0 .. 31
    MW = 1 + 2 * WIDTH  # meta words of a row

    def body(
        p_x,
        p_ids,
        p_tw,
        p_xq,
        p_xs,
        p_ido,
        p_two,
        p_tab,
        p_epoch,
        p_err,
        m,
        rank,
        limit,
        nwg,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        wave = _uniform(tid >> 6)
        w = fx.Int32(gpu.block_id("x"))
        M = m * WORLD
        quads = (m + 3) // 4
        tab = _rsrc(_address(p_tab), 2 * WORLD * 8)

        def entry(row, p):
            words = _load(tab, (row * WORLD + p) * 8, 0, 2)
            return _pack64(fx.Uint32(_uniform(words[0])), fx.Uint32(_uniform(words[1])))

        rec_bytes = M * REC
        flag_bytes = flag_words(WORLD) * 4
        # Peers in the order rank + 1, rank + 2, ..: every rank starts on another link.
        peers = [(rank + k) & (WORLD - 1) for k in range(1, WORLD)]
        peer_inbox = [_rsrc(entry(0, p), rec_bytes) for p in peers]
        peer_flags = [_rsrc(entry(1, p), flag_bytes) for p in peers]
        own_inbox = _rsrc(entry(0, rank), rec_bytes)
        own_flags = _rsrc(entry(1, rank), flag_bytes)
        x_rsrc = _rsrc(_address(p_x), m * (2 * H))
        ids_rsrc = _rsrc(_address(p_ids), m * (WIDTH * 4))
        tw_rsrc = _rsrc(_address(p_tw), m * (WIDTH * 4))
        xq_rsrc = _rsrc(_address(p_xq), M * H)
        xs_rsrc = _rsrc(_address(p_xs), M * 4)
        ido_rsrc = _rsrc(_address(p_ido), M * (WIDTH * 4))
        two_rsrc = _rsrc(_address(p_two), M * (WIDTH * 4))
        ep_rsrc = _rsrc(_address(p_epoch), NWG_MAX * 4)
        err_rsrc = _rsrc(_address(p_err), 4)
        epoch = fx.Int32(_uniform(_load(ep_rsrc, w * 4, 0, 1)[0])) + 1
        want = epoch & _EPOCH_BITS

        def columns(ok):
            """(first column, liveness) of this lane's 16 columns in each chunk of a row (``ok``: the row is live)."""
            cols = []
            for c in range(CHUNKS):
                live = ok & (lane < 32) if HALF and c == CHUNKS - 1 else ok
                cols.append((c * 1024 + lane * 16, live))
            return cols

        def store_meta(g, ok, word):
            """Lane 0: the scale into xs; lanes 1 .. WIDTH: the ids; then the weights (``word``: this lane's)."""
            _store(xs_rsrc, [word], (ok & (lane == 0)).select(g * 4, fx.Int32(_DROP)))
            _store(
                ido_rsrc,
                [word],
                (ok & (lane >= 1) & (lane <= WIDTH)).select(
                    (g * WIDTH + lane - 1) * 4, fx.Int32(_DROP)
                ),
            )
            _store(
                two_rsrc,
                [word],
                (ok & (lane > WIDTH) & (lane < MW)).select(
                    (g * WIDTH + lane - (1 + WIDTH)) * 4, fx.Int32(_DROP)
                ),
            )

        def push(q):
            r = q * 4 + wave
            ok = r < m
            g = rank * m + r
            cols = columns(ok)
            raw = []
            for col, live in cols:
                at = r * (2 * H) + col * 2
                raw.append(
                    _load(x_rsrc, live.select(at, fx.Int32(_DROP)), 0, 4)
                    + _load(x_rsrc, live.select(at + 16, fx.Int32(_DROP)), 0, 4)
                )
            id_word = _load(
                ids_rsrc,
                (ok & (lane >= 1) & (lane <= WIDTH)).select(
                    (r * WIDTH + lane - 1) * 4, fx.Int32(_DROP)
                ),
                0,
                1,
            )[0]
            tw_word = _load(
                tw_rsrc,
                (ok & (lane > WIDTH) & (lane < MW)).select(
                    (r * WIDTH + lane - (1 + WIDTH)) * 4, fx.Int32(_DROP)
                ),
                0,
                1,
            )[0]
            values = []
            for words in raw:
                chunk = []
                for word in words:
                    chunk.append((word << 16).bitcast(fx.Float32))
                    chunk.append((word & fx.Uint32(0xFFFF0000)).bitcast(fx.Float32))
                values.append(chunk)
            peak = _lanes_max(
                _abs_bits_max([v for chunk in values for v in chunk]),
                (32, 16, 8, 4, 2, 1),
            )
            scale = _row_scale(peak.bitcast(fx.Float32))
            recip = fx.Float32(1.0) / scale
            odd = _scale_odd(scale)
            for (col, live), chunk in zip(cols, values):
                words = _fp8_words(chunk, scale, recip, odd)
                _store(xq_rsrc, words, live.select(g * H + col, fx.Int32(_DROP)))
                for inbox in peer_inbox:
                    _store(
                        inbox, words, live.select(g * REC + col, fx.Int32(_DROP)), SYS
                    )
            meta = (lane == 0).select(
                scale.bitcast(fx.Uint32), (lane <= WIDTH).select(id_word, tw_word)
            )
            store_meta(g, ok, meta)
            for inbox in peer_inbox:
                _store(
                    inbox,
                    [meta],
                    (ok & (lane < MW)).select(g * REC + H + lane * 4, fx.Int32(_DROP)),
                    SYS,
                )

        def wait():
            """Wave 0 polls the peers' flags of this workgroup (bounded, rule 5), then a workgroup barrier."""
            peer = (lane < WORLD) & (lane != rank)

            def pending():
                seen = fx.Int32(
                    _load(
                        own_flags,
                        peer.select((w * WORLD + lane) * 4, fx.Int32(_DROP)),
                        0,
                        1,
                        aux=SYS,
                    )[0]
                )
                return _ballot_any(peer & (seen != want))

            def wave0():
                failed = fx.Int32(_load(err_rsrc, 0, 0, 1, aux=SYS)[0]) != 0
                late = _spin(pending, failed.select(fx.Int32(0), limit))
                _when(
                    late & (lane == 0),
                    lambda: atomic_or_global_at(_address(p_err), ERR_TIMEOUT),
                )
                return fx.Int32(0)

            _when_int(wave == 0, wave0)
            gpu.barrier()

        def copy(q):
            r = q * 4 + wave
            ok = r < m
            cols = columns(ok)
            rows = []
            for s in peers:
                g = s * m + r
                got = [
                    (
                        _load(
                            own_inbox,
                            live.select(g * REC + col, fx.Int32(_DROP)),
                            0,
                            4,
                            aux=SYS,
                        ),
                        live.select(g * H + col, fx.Int32(_DROP)),
                    )
                    for col, live in cols
                ]
                meta = _load(
                    own_inbox,
                    (ok & (lane < MW)).select(g * REC + H + lane * 4, fx.Int32(_DROP)),
                    0,
                    1,
                    aux=SYS,
                )[0]
                rows.append((g, got, meta))
            for g, got, meta in rows:
                for words, at in got:
                    _store(xq_rsrc, words, at)
                store_meta(g, ok, meta)

        _loop(w, quads, nwg, push)
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        for flags in peer_flags:
            _store(
                flags,
                [want],
                (tid == 0).select((w * WORLD + rank) * 4, fx.Int32(_DROP)),
                SYS,
            )
        wait()
        _loop(w, quads, nwg, copy)
        _store(ep_rsrc, [epoch], (tid == 0).select(w * 4, fx.Int32(_DROP)))

    @flyc.kernel(known_block_size=[256, 1, 1])
    def a8w4_quant_ag_tp(
        p_x: fx.Pointer,
        p_ids: fx.Pointer,
        p_tw: fx.Pointer,
        p_xq: fx.Pointer,
        p_xs: fx.Pointer,
        p_ido: fx.Pointer,
        p_two: fx.Pointer,
        p_tab: fx.Pointer,
        p_epoch: fx.Pointer,
        p_err: fx.Pointer,
        m: fx.Int32,
        rank: fx.Int32,
        limit: fx.Int32,
        nwg: fx.Int32,
    ):
        body(
            p_x,
            p_ids,
            p_tw,
            p_xq,
            p_xs,
            p_ido,
            p_two,
            p_tab,
            p_epoch,
            p_err,
            m,
            rank,
            limit,
            nwg,
        )

    @flyc.jit
    def launch(
        p_x: fx.Pointer,
        p_ids: fx.Pointer,
        p_tw: fx.Pointer,
        p_xq: fx.Pointer,
        p_xs: fx.Pointer,
        p_ido: fx.Pointer,
        p_two: fx.Pointer,
        p_tab: fx.Pointer,
        p_epoch: fx.Pointer,
        p_err: fx.Pointer,
        m: fx.Int32,
        rank: fx.Int32,
        limit: fx.Int32,
        nwg: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()
        a8w4_quant_ag_tp(
            p_x,
            p_ids,
            p_tw,
            p_xq,
            p_xs,
            p_ido,
            p_two,
            p_tab,
            p_epoch,
            p_err,
            m,
            rank,
            limit,
            nwg,
        ).launch(grid=(nwg, 1, 1), block=(256, 1, 1), stream=stream)

    return launch
