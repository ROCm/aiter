# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx942/gfx950 TP∈{2,4,8} exact two-shot (reduce-scatter + all-gather)
all-reduce, Lamport-handshaked, for the payloads above the one-shot's window.

The one-shot (``one_shot_allreduce``) pushes the whole payload to every peer,
``(N-1)*S`` per rank. This schedule splits each tile among the ranks instead:

1. **Reduce-scatter.** A tile is ``block = N * waves_per_owner * 64`` threads x
   ``atoms`` 16 B atoms, the plain one-shot's flat tiling. Waves
   ``[r * waves_per_owner, (r + 1) * waves_per_owner)`` of every workgroup own
   their atoms on rank ``r``. A non-owner wave pushes its atoms to the owner;
   the owner's wave polls the ``N - 1`` contributions and sums all ``N`` in
   rank order in fp32.
2. **All-gather.** The owner pushes the sum to every peer -- rounded once to
   bf16, or, for a sconv build whose call 2 reads the fp32 sum
   (``x_dtype="f32"``), the fp32 sum itself; a non-owner wave polls it.
3. **Epilogue.** Every wave hands its atoms, now the same sum on every rank,
   to a one-shot epilogue: the plain one (``fusion="none"``), which stores
   them, or the short convolution (``fusion="sconv"``,
   ``OneShotSconvEpilogue``), decode or verify.

Exactness: only the owner sums a column, in rank order, and every rank receives
its bits, so the result is the one-shot's (and ``cross_device_reduce``'s) bit
for bit, and identical on every rank by construction. On a bf16 all-gather the
epilogue sees ``float(bf16(sum))`` instead of the fp32 sum; every epilogue
built that way rounds the sum to bf16 first, so it computes the same bits.

The reduce-scatter carries the input dtype (``wire`` ``"bf16"``, or ``"f32"``
for the sconv build's MoE site). The all-gather carries 2 B a value (bf16) or
4 B (fp32), in 16 B chunks. Per rank that is ``(N-1)/N * S`` out on each lap,
against the one-shot's ``(N-1) * S``, for a second fabric traversal.

Roles are per wave, never per lane: every wave is wholly an owner or wholly a
non-owner, so no wave serializes the two roles' spins. Wave ``w`` of a block
talks only to wave ``w`` of the same block on the other ranks, so the
three-buffer rotation argument of the one-shot holds per wave group:

* a non-owner pushes round ``c+1`` to the owner only after it has polled the
  owner's all-gather of round ``c``, which the owner issued after the
  ``s_waitcnt`` that lands its re-arm of buffer ``c+1`` (made in round ``c-1``);
* the owner pushes the all-gather of round ``c+1`` only after the non-owner's
  round ``c+1`` push arrived, which the non-owner issued after landing its
  re-arm of buffer ``c+1``, also made in round ``c-1``.

The colour is stored after a workgroup barrier, as in the one-shot:
waves progress independently, and a wave that read the colour after thread 0
stored the next one would work a round ahead.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from ...allreduce_policy import SUPPORTED_ATOMS, SUPPORTED_BLOCKS, SUPPORTED_WORLDS
from .one_shot_allreduce import (
    ATOM_BYTES,
    ATOM_I32,
    INBOX_BUFFERS,
    N_AUX,
    SENTINEL_FILL_BYTE,
    _canonicalize,
    _has_sentinel,
    _PlainEpilogue,
)
from .one_shot_allreduce_sconv import WIRE_BYTES, WIRES, OneShotSconvEpilogue
from .quick_allreduce_fusions import make_row_io
from .transport import (
    _CM_SC0,
    _CM_SC1,
    _INBOX_POLICY,
    _RECV_POLICY,
    WAVE,
    _buffer_load,
    _buffer_ptr,
    _buffer_store,
    _color_io,
    _global_ptr,
    _i32_to_bytes,
    _load_peers,
    _release_inbox,
    _to_sgpr_i64,
    atom_bf16_to_f32,
)

assert N_AUX == 10

# Epilogues this schedule builds with.
FUSIONS = ("none", "sconv")


def _store_peer(addr_i64, data, policy, align):
    """Store *data* (an i32 vector) to a peer address with the inbox policy."""
    fx.generic_store(_global_ptr(addr_i64, T.i32, align), data, **dict(policy))


def _poll_words(addr_i64, n_i32):
    """Re-read *n_i32* (2 or 4) i32 of an inbox slot, through relaxed atomic
    i64 loads that a spin cannot be optimized away around (``_poll_v4i32``)."""
    halves = [
        fx.generic_load(
            _global_ptr(addr_i64 + fx.Int64(8 * h), T.i64, 8),
            dtype=fx.Int64,
            memory_order=fx.AtomicOrdering.Monotonic,
        )
        for h in range(n_i32 // 2)
    ]
    return fx.Vector.from_elements(halves, fx.Int64).bitcast(fx.Int32)


def _to_bf16_words(acc_f32):
    """fp32 sums -> their bf16 rounding, packed in i32 (two values per word)."""
    return acc_f32.to(fx.BFloat16).bitcast(fx.Int32)


def make_two_shot_exact_allreduce_kernel(
    *,
    world_size: int,
    atoms: int,
    grid: int,
    inbox_memory: str,
    rank: int,
    waves_per_owner: int = 1,
    wire: str = "bf16",
    fusion: str = "none",
    hidden: int | None = None,
    width: int | None = None,
    residual: bool = False,
    x_dtype: str | None = None,
    verify_width: int | None = None,
):
    """Build the exact two-shot all-reduce, plain (``fusion="none"``) or fused
    with the short convolution (``fusion="sconv"``, see
    ``one_shot_allreduce_sconv``). ``wire="f32"`` (sconv with ``residual``
    only) reduces fp32 inputs; ``hidden``, ``width``, ``residual``,
    ``x_dtype`` and ``verify_width`` are the sconv build's. With
    ``x_dtype="f32"`` the all-gather carries the fp32 sum instead of its bf16
    rounding. The kernel signature is the one-shot's."""
    if world_size not in SUPPORTED_WORLDS:
        raise ValueError(
            f"world_size must be one of {SUPPORTED_WORLDS}, got {world_size}"
        )
    if not 0 <= int(rank) < world_size:
        raise ValueError(f"rank must be in [0, {world_size}), got {rank}")
    if atoms not in SUPPORTED_ATOMS:
        raise ValueError(f"atoms must be one of {SUPPORTED_ATOMS}, got {atoms!r}")
    if inbox_memory not in _INBOX_POLICY:
        raise ValueError(
            f"inbox_memory must be one of {tuple(_INBOX_POLICY)}, got {inbox_memory!r}"
        )
    if wire not in WIRES:
        raise ValueError(f"wire must be one of {WIRES}, got {wire!r}")
    if grid < 1:
        raise ValueError(f"grid must be positive, got {grid}")
    waves_per_owner = int(waves_per_owner)
    block = world_size * waves_per_owner * WAVE
    if block not in SUPPORTED_BLOCKS:
        raise ValueError(
            f"world_size={world_size} x waves_per_owner={waves_per_owner} waves "
            f"make a {block}-thread block; supported: {SUPPORTED_BLOCKS}"
        )
    if fusion not in FUSIONS:
        raise ValueError(f"fusion must be one of {FUSIONS}, got {fusion!r}")
    if fusion == "none":
        if hidden is not None or width is not None or residual or x_dtype:
            raise ValueError(
                "hidden, width, residual and x_dtype are only meaningful for sconv"
            )
        if verify_width is not None:
            raise ValueError("verify_width is only meaningful for sconv")
        if wire != "bf16":
            raise ValueError("fusion='none' takes a bf16 wire only")
        epilogue = _PlainEpilogue(block=block, atoms=atoms)
    else:
        if hidden is None or width is None:
            raise ValueError("fusion='sconv' requires hidden and width")
        epilogue = OneShotSconvEpilogue(
            hidden=hidden,
            width=width,
            wire=wire,
            residual=residual,
            block=block,
            atoms=atoms,
            x_dtype=x_dtype,
            verify_width=verify_width,
        )

    policy = _INBOX_POLICY[inbox_memory]
    payload_policy = policy["payload"]
    release_scope = policy["release"]
    self_rank = int(rank)
    peers_of = [p for p in range(world_size) if p != self_rank]

    tile_bytes = block * atoms * ATOM_BYTES
    # One owner's share of a tile: its waves' atoms.
    share_threads = waves_per_owner * WAVE
    rs_atom_i32 = ATOM_I32
    # The all-gather carries the bf16 sum (a 16 B atom of an fp32 wire is 4
    # values, 8 B), or the fp32 sum when call 2 reads it unrounded (32 B a bf16
    # atom). It moves in chunks of at most 16 B, as the reduce-scatter does.
    ag_f32 = fusion == "sconv" and epilogue.x_dtype == "f32"
    ag_wire = "f32" if ag_f32 else "bf16"
    atom_values = ATOM_BYTES // WIRE_BYTES[wire]
    ag_atom_i32 = atom_values if ag_f32 else atom_values // 2
    ag_chunk_i32 = min(ATOM_I32, ag_atom_i32)
    ag_chunks = ag_atom_i32 // ag_chunk_i32
    rs_slot_i32 = share_threads * atoms * rs_atom_i32
    ag_slot_i32 = share_threads * atoms * ag_atom_i32
    # Per buffer and block: N reduce-scatter slots (one per source, for this
    # rank's share) and N all-gather slots (one per owner).
    rs_region_i32 = world_size * rs_slot_i32
    block_i32 = rs_region_i32 + world_size * ag_slot_i32
    buffer_i32 = grid * block_i32
    data_bytes = INBOX_BUFFERS * buffer_i32 * 4

    @flyc.kernel(known_block_size=[block, 1, 1])
    def two_shot_exact_allreduce(
        rank: fx.Int32,
        nbytes: fx.Int64,
        num_tiles: fx.Int32,
        inp_ptr: fx.Int64,
        out_ptr: fx.Int64,
        peer_ptrs: fx.Int64,
        colors_ptr: fx.Int64,
        n_blocks: fx.Int32,
        res_in_ptr: fx.Int64,
        res_out_ptr: fx.Int64,
        w_ptr: fx.Int64,
        eps: fx.Float32,
        xchg_ptr: fx.Int64,
        aux0: fx.Int64,
        aux1: fx.Int64,
        aux2: fx.Int64,
        aux3: fx.Int64,
        aux4: fx.Int64,
        aux5: fx.Int64,
        aux6: fx.Int64,
        aux7: fx.Int64,
        aux8: fx.Int64,
        aux9: fx.Int64,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        bid = fx.Int32(gpu.block_id("x"))
        wave = tid // fx.Int32(WAVE)
        owner = wave // fx.Int32(waves_per_owner)
        # This thread's place in its owner's share.
        share_tid = tid - owner * fx.Int32(share_threads)
        is_owner = owner == fx.Int32(self_rank)

        io = make_row_io(
            tid=tid,
            nbytes=nbytes,
            num_tiles=num_tiles,
            block=block,
            atoms_per_row=atoms,
            rows_per_tile=1,
            row_stride_i32=epilogue.row_stride_i32,
            padded=False,
            hidden=None,
            bound_rows=False,
        )
        peers = _load_peers(peer_ptrs, world_size)
        peer_vec = fx.Vector.from_elements(peers, dtype=fx.Int64)
        inbox = _buffer_ptr(_to_sgpr_i64(peer_vec[rank]), T.i32, 16)
        in_buf = io.operand(inp_ptr)
        out_buf = io.operand(out_ptr)
        _load_color, _store_color = _color_io(colors_ptr, bid)

        def _wrap(color):
            if color >= fx.Int32(INBOX_BUFFERS):
                color = color - fx.Int32(INBOX_BUFFERS)
            return color

        ep = epilogue.bind(
            tid=tid,
            bid=bid,
            io=io,
            out_buf=out_buf,
            res_in_ptr=res_in_ptr,
            res_out_ptr=res_out_ptr,
            w_ptr=w_ptr,
            eps=eps,
            xchg_ptr=xchg_ptr,
            nbytes=nbytes,
            out_ptr=out_ptr,
            inp_ptr=inp_ptr,
            aux=(aux0, aux1, aux2, aux3, aux4, aux5, aux6, aux7, aux8, aux9),
        )
        # Bare names, not ``ep.<hook>(...)`` / ``io.load_tile(...)``: the
        # rewriter takes a method call inside a runtime loop or branch as a
        # possible mutation of its base and would carry the base as SSA state.
        _prefetch = ep.prefetch
        _finish = ep.finish
        _persist = ep.persist

        # An epilogue with its own input layout (the sconv verify build) loads
        # the input itself.
        _ep_load_tile = getattr(ep, "load_tile", None)

        def _load_tile(tile):
            if const_expr(_ep_load_tile is not None):
                return _ep_load_tile(tile)
            return io.load_tile(in_buf, tile)

        def _rs_i32(buf, src, atom):
            """i32 offset of this thread's *atom* in the reduce-scatter slot of
            *src*, block ``bid``, buffer *buf*, in the owner's inbox."""
            return (
                buf * fx.Int32(buffer_i32)
                + bid * fx.Int32(block_i32)
                + src * fx.Int32(rs_slot_i32)
                + fx.Int32(atom * share_threads * rs_atom_i32)
                + share_tid * fx.Int32(rs_atom_i32)
            )

        def _ag_i32(buf, own, piece):
            """i32 offset of this thread's all-gather chunk *piece* (``atom *
            ag_chunks + k``) in the slot of owner *own*, block ``bid``, buffer
            *buf*, in the receiver's inbox. Chunk-major: one chunk of every
            thread of the share is contiguous, so each store and poll
            instruction of a wave covers whole 64 B sectors."""
            return (
                buf * fx.Int32(buffer_i32)
                + bid * fx.Int32(block_i32)
                + fx.Int32(rs_region_i32)
                + own * fx.Int32(ag_slot_i32)
                + fx.Int32(piece * share_threads * ag_chunk_i32)
                + share_tid * fx.Int32(ag_chunk_i32)
            )

        def _ag_offsets(buf, own):
            """i32 offsets of this thread's all-gather chunks (atom-major) in
            the slot of owner *own*."""
            return [
                _ag_i32(buf, own, atom * ag_chunks + k)
                for atom in range_constexpr(atoms)
                for k in range_constexpr(ag_chunks)
            ]

        def _poll(offsets, n_i32, sentinel_wire):
            """The words at *offsets* of this rank's inbox once none of them is
            the sentinel; every slot re-read together on each pass."""
            addrs = [peer_vec[rank] + _i32_to_bytes(off) for off in offsets]

            def _pack(vecs):
                return fx.Vector.from_elements(
                    [v[e] for v in vecs for e in range_constexpr(n_i32)], fx.Int32
                )

            got = _pack(
                [
                    _buffer_load(inbox, off, n_i32, fx.Int32, _RECV_POLICY)
                    for off in offsets
                ]
            )
            while _has_sentinel(got, sentinel_wire):
                got = _pack([_poll_words(a, n_i32) for a in addrs])
            return [
                fx.Vector.from_elements(
                    [got[i * n_i32 + e] for e in range_constexpr(n_i32)], fx.Int32
                )
                for i in range(len(offsets))
            ]

        def _rearm(offsets, n_i32):
            sentinel = fx.Vector.filled((n_i32,), -1, fx.Int32)
            for off in offsets:
                if const_expr(release_scope is not None):
                    _buffer_store(inbox, off, sentinel, _CM_SC0 | _CM_SC1)
                else:
                    _store_peer(
                        peer_vec[rank] + _i32_to_bytes(off),
                        sentinel,
                        payload_policy,
                        4 * n_i32,
                    )

        def _unpack(raw):
            if const_expr(wire == "f32"):
                return fx.Vector(raw).bitcast(fx.Float32)
            return atom_bf16_to_f32(raw)

        def _pack_words(vecs, n_i32):
            """One i32 vector of all atoms' all-gather words, from vectors of
            *n_i32* words each: a runtime ``if`` yields single values, not
            lists."""
            return fx.Vector.from_elements(
                [v[e] for v in vecs for e in range_constexpr(n_i32)], fx.Int32
            )

        def _chunk(words, i):
            """Chunk *i* of the all-gather words *words*."""
            return fx.Vector.from_elements(
                [words[i * ag_chunk_i32 + e] for e in range_constexpr(ag_chunk_i32)],
                fx.Int32,
            )

        def _owner_round(buf, my_atoms):
            """Owner: reduce the share, push the sum (fp32, or its bf16
            rounding) to every peer, and return its words (``_pack_words``)."""
            keys = [(src, atom) for src in peers_of for atom in range_constexpr(atoms)]
            got = _poll(
                [_rs_i32(buf, fx.Int32(s), a) for s, a in keys], rs_atom_i32, wire
            )
            polled = dict(zip(keys, got))
            xs = []
            for atom in range_constexpr(atoms):
                acc = None
                for src in range_constexpr(world_size):
                    raw = my_atoms[atom] if src == self_rank else polled[(src, atom)]
                    v = _unpack(raw)
                    acc = v if acc is None else acc + v
                # The sum, canonicalized so that the owner keeps the same bits
                # it sends (a 0xFFFF NaN would go out as 0x7FFF).
                if const_expr(ag_f32):
                    xs.append(_canonicalize(acc.bitcast(fx.Int32), "f32"))
                else:
                    xs.append(_canonicalize(_to_bf16_words(acc), "bf16"))
            words = _pack_words(xs, ag_atom_i32)
            offsets = _ag_offsets(buf, fx.Int32(self_rank))
            for peer in peers_of:
                for i, off in enumerate(offsets):
                    _store_peer(
                        peer_vec[peer] + _i32_to_bytes(off),
                        _chunk(words, i),
                        payload_policy,
                        4 * ag_chunk_i32,
                    )
            if const_expr(release_scope is not None):
                _release_inbox(release_scope)
            return words

        def _member_round(buf, my_atoms):
            """Non-owner: push the share to its owner, poll the owner's sum."""
            for atom in range_constexpr(atoms):
                _store_peer(
                    peer_vec[owner]
                    + _i32_to_bytes(_rs_i32(buf, fx.Int32(self_rank), atom)),
                    my_atoms[atom],
                    payload_policy,
                    ATOM_BYTES,
                )
            if const_expr(release_scope is not None):
                _release_inbox(release_scope)
            got = _poll(_ag_offsets(buf, owner), ag_chunk_i32, ag_wire)
            return _pack_words(got, ag_chunk_i32)

        def _ag_values(raw):
            """An atom's all-gather words as the f32 values the epilogue takes."""
            if const_expr(ag_f32):
                return fx.Vector(raw).bitcast(fx.Float32)
            return atom_bf16_to_f32(raw)

        def _round(tile, color, raw_atoms, prefetched, state):
            my_atoms = [_canonicalize(v, wire) for v in raw_atoms]
            # Defined before the branch: the AST rewriter carries a value out
            # of a runtime ``if`` only if it exists before it.
            words = fx.Vector.filled((atoms * ag_atom_i32,), 0, fx.Int32)
            if is_owner:
                words = _owner_round(color, my_atoms)
            else:
                words = _member_round(color, my_atoms)
            xs = [
                _ag_values(
                    fx.Vector.from_elements(
                        [
                            words[a * ag_atom_i32 + e]
                            for e in range_constexpr(ag_atom_i32)
                        ],
                        fx.Int32,
                    )
                )
                for a in range_constexpr(atoms)
            ]
            state = _finish(tile, color, xs, prefetched, state)
            nxt = _wrap(color + fx.Int32(2))
            if is_owner:
                _rearm(
                    [
                        _rs_i32(nxt, fx.Int32(s), a)
                        for s in peers_of
                        for a in range_constexpr(atoms)
                    ],
                    rs_atom_i32,
                )
            else:
                _rearm(_ag_offsets(nxt, owner), ag_chunk_i32)
            return _wrap(color + fx.Int32(1)), state

        n_block_tiles = (num_tiles - bid + n_blocks - fx.Int32(1)) // n_blocks
        first_atoms = _load_tile(bid)
        first_x = _prefetch(bid)
        color = _load_color()
        state = ep.init_state(color)
        first = _round(bid, color, first_atoms, first_x, state)
        color = first[0]
        state = first[1]
        for i in range(fx.Int32(1), n_block_tiles, fx.Int32(1)):
            # The last round's re-arm lands before this round's pushes.
            rocdl.s_waitcnt(vmcnt=0)
            tile = bid + i * n_blocks
            step = _round(tile, color, _load_tile(tile), _prefetch(tile), state)
            color = step[0]
            state = step[1]
        # Every wave has finished its rounds before the next colour is stored
        # (see the one-shot): waves progress independently here too.
        gpu.barrier()
        if tid == 0:
            _store_color(color)
            _persist(color, state)

    flat_wg = f"{block},{block}"

    @flyc.jit
    def launch_two_shot_exact_allreduce(
        rank: fx.Int32,
        nbytes: fx.Int64,
        num_tiles: fx.Int32,
        inp_ptr: fx.Int64,
        out_ptr: fx.Int64,
        peer_ptrs: fx.Int64,
        colors_ptr: fx.Int64,
        grid_x: fx.Int32,
        res_in_ptr: fx.Int64,
        res_out_ptr: fx.Int64,
        w_ptr: fx.Int64,
        eps: fx.Float32,
        xchg_ptr: fx.Int64,
        aux0: fx.Int64,
        aux1: fx.Int64,
        aux2: fx.Int64,
        aux3: fx.Int64,
        aux4: fx.Int64,
        aux5: fx.Int64,
        aux6: fx.Int64,
        aux7: fx.Int64,
        aux8: fx.Int64,
        aux9: fx.Int64,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        two_shot_exact_allreduce(
            rank,
            nbytes,
            num_tiles,
            inp_ptr,
            out_ptr,
            peer_ptrs,
            colors_ptr,
            grid_x,
            res_in_ptr,
            res_out_ptr,
            w_ptr,
            eps,
            xchg_ptr,
            aux0,
            aux1,
            aux2,
            aux3,
            aux4,
            aux5,
            aux6,
            aux7,
            aux8,
            aux9,
            value_attrs={"rocdl.flat_work_group_size": flat_wg},
        ).launch(grid=(grid_x, 1, 1), block=(block, 1, 1), stream=stream)

    tag = f"ws{world_size}_r{self_rank}_a{atoms}_g{grid}_{inbox_memory}_o{waves_per_owner}"
    if wire != "bf16":
        tag += f"_{wire}"
    tag += epilogue.tag
    launch_two_shot_exact_allreduce.func.__name__ = (
        f"launch_two_shot_exact_allreduce_{tag}"
    )
    try:
        two_shot_exact_allreduce.func.__name__ = f"two_shot_exact_allreduce_{tag}"
    except AttributeError:
        pass
    return {
        "launch": launch_two_shot_exact_allreduce,
        "flags_bytes": 0,
        "data_bytes": data_bytes,
        "lds_bytes": epilogue.lds_bytes,
        "tile_bytes": tile_bytes,
        "wire_tile_bytes": tile_bytes,
        # ``_StEngine`` shims, as the one-shot's.
        "super_tile": 1,
        "rank_tile_bytes": tile_bytes,
        "tile_fp16": tile_bytes // 2,
        "atoms": atoms,
        "world_size": world_size,
        "inbox_memory": inbox_memory,
        "rank": self_rank,
        "inbox_fill": SENTINEL_FILL_BYTE,
        "grid": grid,
        "block": block,
        "wire": wire,
        "waves_per_owner": waves_per_owner,
        **epilogue.spec(),
    }
