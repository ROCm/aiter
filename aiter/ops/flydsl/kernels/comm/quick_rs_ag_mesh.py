# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx950 TP in {2,4,8} row-block reduce-scatter and all-gather on the Lamport
handshake.

Each op is one lap of the mesh all-reduce (``quick_allreduce_mesh``): every
rank pushes to the ``N-1`` peers once. Only the HBM source and destination of
each atom differ. Rank ``d`` owns a contiguous block of rows, not ``ATOMS/N``
atoms of every tile.

* **Reduce-scatter** (``op="rs"``). Input is the rank's ``[T, H]`` partial.
  Destination ``d`` owns bytes ``[d*B - h, (d+1)*B)``, or ``[0, B + h)`` for
  ``d = 0``. ``B`` is the block (``T/N`` rows) and ``h`` the halo, so every
  range has length ``L = B + h``. A tile is ``ATOMS/N`` atoms of every
  destination's range at the same offset. A rank quantizes the ``N-1`` peer
  slices, pushes each to its owner, polls the ``N-1`` slices pushed to it, and
  adds them to its own slice in rank order.
* **All-gather** (``op="ag"``). Input is the rank's ``B`` bytes. A tile is
  ``ATOMS/N`` atoms of it. A rank quantizes them once, pushes the same packets
  to every peer, and writes each rank's slice to the output at ``src * B``.
  It decodes its own slice from the packets it sends, so all ranks write the
  same bits.

Codecs: ``int4`` and ``int6`` (the mesh codecs, packed fp16 arithmetic),
``int8`` (``int4`` nibble plane plus a 4-bit plane), ``bf16`` (reduce-scatter
only) and ``raw`` (all-gather only).

* ``bf16`` sends the payload bits unchanged and reduces in fp32 in rank order,
  with one rounding at the end (exact, deterministic). A dword of two
  ``0xFFFF`` NaNs is sent as ``0x7FFF7FFF`` (still two NaNs), so it is never
  the sentinel. The rank adds its own share the same way. A NaN sum is
  written as ``0x7FC0``. A gather could not undo the substitution, so the
  exact all-gather is ``raw``.
* ``raw`` moves bytes of any dtype bit for bit. An all-ones dword is sent as
  0 and its bit is set in an escape word (one per thread octet), which the
  reader polls with the data.

**Own share.** The reduce-scatter adds its own slice exactly by default. With
``own_via_codec`` it quantizes and decodes the slice first, as a peer's would
be. Halo rows need this: the owner and a neighbour both reduce a halo row and
must see the same packets from every source. This requires ``B`` and ``h`` to
be whole scale groups (32 B).

**Prefetch** (reduce-scatter). A tile's input loads are issued before the
previous tile's pushes. Its packets are quantized into a second LDS pack
buffer between those pushes and the previous tile's poll. ``vmcnt`` retires in
order, so the quantize waits only for the loads, while the first poll wait
also covers the acknowledgement of the wave's own pushes. The quantize
therefore runs inside that wait. A block with one tile has nothing to overlap,
so ``prefetch=False`` builds the unpipelined kernel. The host launches it when
no block has a second tile.

**Early push** (unpipelined reduce-scatter, quantized codecs). A tile packs and
pushes one peer at a time. Each packet is pushed behind its own barrier as
soon as it is packed, so the fabric carries it while the next one is
quantized. Block ``b`` starts at push peer ``b % (N-1)``, so blocks push to
different peers at once. With the same order in every block, each link would
take all blocks' packets in one burst while the others idle. The exact codec
has no quantize to overlap, so it uses one barrier and the striped fanout.

**Inbox.** One inbox and one colour array serve every kernel of an engine,
whatever its op, codec or halo variant. The inbox has ``BUFFERS`` regions,
each with one slot per (source, block), sized for the widest codec the
engine launches (*slot_codecs*): an engine of one quantized level needs no
room for ``raw``. Round
``r`` uses region ``r % BUFFERS``. A block's colour is its next round's
region. It persists across launches, so any call sequence is legal. Slots are
source-major, so one source's pushes into a region are consecutive slots.
Block-major slots interleave the sources, which lowers the push rate the
fabric accepts and made the kernels slower.

Why three regions suffice. Per block, a round is push, poll, re-arm. The
all-gather and the unpipelined reduce-scatter pack round ``r`` before its
push. The pipelined reduce-scatter packs round ``r + 1`` between the push and
poll of ``r``.

* A peer finishes round ``r`` only with our push of ``r``, so it pushes
  ``r + 3`` (our region of ``r`` again) only after it has our push of
  ``r + 2``.
* We issue that push after the poll of ``r + 1``, whose ``vmcnt(0)``
  (``lamport_rearm_dwords``) drains our re-arm of ``r``.
* Across the waves of a block, the barrier before each push keeps this order:
  the wave that pushes ``r + 2`` passes it only after every wave has finished
  the poll of ``r + 1``.
* Across launches, the kernel boundary orders one launch's last round before
  the next launch's first.

Persistent: every block polls the same block of every peer, so the host sizes
the grid to be resident (``clamp_grid_cap``, ``FlyQuickRsAg._load_checked``).
"""

import dataclasses

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import T

from ...collectives_shared_policy import SUPPORTED_WORLDS
from .quick_allreduce_lamport import (
    lamport_offsets,
    lamport_packets,
    lamport_poll,
    lamport_pushed,
    lamport_rearm_dwords,
    lamport_rearm_modifier,
)
from .shared_codec import (
    _K_HALF2_1152,
    GROUP,
    SCALE_CODEC_TAG,
    SECTOR_I32,
    Codec,
    _atom_bf16_to_f16,
    _atom_f16_to_bf16,
    _clamp_fp16_overflow,
    _codec_dequant,
    _codec_quant,
    _round_up_to_sector,
    _scale_from_word,
    add_f16,
    codecs_for_block,
    lamport_safe_plane_words,
    scale_slot_of,
    thread_lane,
)
from .transport import (
    _INBOX_POLICY,
    ATOMS,
    LAMPORT_FILL_BYTE,
    LAMPORT_SENTINEL,
    QUAD_LANES,
    WAVE,
    _atom_view,
    _buffer_ptr,
    _buffer_store,
    _color_io,
    _lds_free,
    atom_bf16_to_f32,
    fanout_contiguous,
    fanout_striped,
    fanout_stripes,
    lds_write_packet,
    make_pack_storage,
    push_base,
)

OPS = ("rs", "ag")
# Wire formats. ``bf16`` and ``raw`` are exact; the others are quantized.
RS_AG_CODECS = ("bf16", "int4", "int6", "int8", "raw")
# Reduce-scatter wire formats: all but ``raw``.
RS_CODECS = tuple(c for c in RS_AG_CODECS if c != "raw")
# All-gather wire formats: all but ``bf16`` (see the module docstring).
AG_CODECS = tuple(c for c in RS_AG_CODECS if c != "bf16")
# Inbox regions; see the module docstring.
BUFFERS = 3
# LDS pack buffers per op. The reduce-scatter packs the next tile while the
# current one is in flight (see Prefetch).
PACK_BUFFERS = {"rs": 2, "ag": 1}
# World sizes with peer-major fanout.
PEER_MAJOR_WORLDS = (8,)
# Fill byte of an armed inbox.
INBOX_FILL = LAMPORT_FILL_BYTE
# Inbox memory type: gfx950 on xGMI only.
INBOX_MEMORY = "uncached"
# Row and halo granularity in bytes: one 16 B lane for exact codecs, one scale
# group (two lanes) for quantized codecs, so all ranks quantize the same groups.
EXACT_GRAIN = 16
GROUP_GRAIN = 32
# Extent of a layout's outermost mode; no index exceeds it. FlyDSL 0.5.5 does
# not fold its modulo (a few VALU per decode).
UNBOUNDED = 2**31 - 1
# Threads sharing one ``raw`` escape word (4 bits each).
RAW_SHARE = 8
# Escape word of an octet whose 32 dwords are all ones (last dword's bit clear).
RAW_ALL_ONES = 0x7FFFFFFF


def rs_ag_codec(name: str, block: int):
    """``Codec`` of wire format *name* at *block* threads."""
    if name not in RS_AG_CODECS:
        raise ValueError(f"codec must be one of {RS_AG_CODECS}, got {name!r}")
    table = codecs_for_block(block)
    if name == "bf16":
        # fp16 passthrough geometry (four dense planes), bits unchanged.
        return dataclasses.replace(table["fp16"], name="bf16")
    if name == "raw":
        # Four dense planes plus an escape plane of one i32 per thread octet
        # (``_raw_escape``): 4.125*block i32 (4224 B, 66 sectors at block 256).
        return dataclasses.replace(
            table["fp16"], name="raw", rank_tile_i32=4 * block + block // RAW_SHARE
        )
    if name == "int8":
        # ``int4`` nibble plane, a 4-bit plane (one i32 per thread), then the
        # group-16 scale: 8.5*block B (2176 B, 34 sectors at block 256).
        nibble = block
        return Codec(
            name="int8",
            bits=8,
            bias=128,
            dequant_bias=_K_HALF2_1152,
            hi2_i32_off=nibble,
            scale_i32_off=nibble + block,
            rank_tile_i32=nibble + block + _round_up_to_sector(block // GROUP),
            n_words_per_thread=2,
            block=block,
        )
    return table[name]


def check_block(block: int) -> None:
    """Raise unless the kernels support *block* threads per workgroup.

    Every pushed dword must be polled and re-armed by the reader. A scale
    plane that is not a whole number of sectors pushes padding that LDS never
    holds. The padding stays off the sentinel in the inbox, so a later round of
    a wider codec would take it as landed.
    """
    block = int(block)
    if block < 1 or _round_up_to_sector(block // GROUP) != block // GROUP:
        raise ValueError(
            f"block must be a multiple of {GROUP * SECTOR_I32}, got {block}"
        )


def rank_atoms_of(world_size: int) -> int:
    return ATOMS // int(world_size)


def chunk_bytes(world_size: int, block: int) -> int:
    """HBM bytes of one rank's slice of a tile: ``ATOMS/N`` atoms."""
    return rank_atoms_of(world_size) * int(block) * 16


def slot_i32(world_size: int, block: int, codecs=RS_AG_CODECS) -> int:
    """i32 of one inbox slot: one slice of the packets of the widest of
    *codecs*, the codecs that share the inbox."""
    widest = max(rs_ag_codec(n, block).rank_tile_i32 for n in codecs)
    return rank_atoms_of(world_size) * widest


def inbox_bytes(world_size: int, grid: int, block: int, codecs=RS_AG_CODECS) -> int:
    slot = slot_i32(world_size, block, codecs)
    return BUFFERS * int(grid) * int(world_size) * slot * 4


def pack_buffers(op: str, prefetch: bool) -> int:
    """LDS pack buffers of a kernel: two for the pipelined reduce-scatter,
    else one."""
    return PACK_BUFFERS[op] if prefetch and op == "rs" else 1


def lds_bytes(
    world_size: int, block: int, codec: str, op: str, prefetch: bool = False
) -> int:
    """LDS bytes of one workgroup: one packet per (peer, rank-atom, pack
    buffer)."""
    c = rs_ag_codec(codec, block)
    return (
        pack_buffers(op, prefetch)
        * (int(world_size) - 1)
        * rank_atoms_of(world_size)
        * c.rank_tile_bytes
    )


def grain_bytes(codec: str) -> int:
    return EXACT_GRAIN if codec in ("bf16", "raw") else GROUP_GRAIN


def _canonical_nan_bf16(acc_f32):
    """8 f32 -> 16 B of bf16 as ``atom_f32_to_bf16``, with every NaN as
    ``0x7FC0``.

    A sum of two NaNs takes the payload of the first operand, and ranks may
    order the operands differently. Without this, a halo row could differ from
    its owner's in NaN bits. The select is on the bits after rounding, because
    a NaN-for-NaN select on floats may be folded away.
    """
    bits = acc_f32.to(fx.BFloat16).bitcast(fx.Int16)
    nan = (bits & fx.Int16(0x7FFF)) > fx.Int16(0x7F80)
    return nan.select(fx.full_like(bits, 0x7FC0), bits).bitcast(fx.Int32)


def make_quick_rs_ag_kernel(
    *,
    op: str,
    world_size: int,
    rank: int,
    grid: int,
    codec: str,
    block: int = 256,
    own_via_codec: bool = False,
    stacked: bool = False,
    prefetch: bool = True,
    slot_codecs=RS_AG_CODECS,
):
    """Build the reduce-scatter (``op="rs"``) or all-gather (``op="ag"``)
    kernel of *rank* and return its spec (``launch`` and geometry).

    Launch arguments: ``(nbytes, aux_bytes, num_tiles, inp, out, peer0..7,
    colors, grid_x, stream)``.

    * ``nbytes``: the block ``B``, the bytes each rank owns.
    * ``aux_bytes``: the halo ``h`` (reduce-scatter), the segment size
      (stacked all-gather), else 0.
    * ``num_tiles``: ``ceil((B + h) / chunk_bytes)``.

    *stacked* (all-gather): the input is ``n`` segments of ``aux_bytes``.
    Segment ``s`` of rank ``r`` goes to ``(s * N + r) * aux_bytes`` of the
    output, as in sglang's ``QuickRsAg.all_gather`` of an ``(n, S, H)`` block.
    Each segment must be a whole number of 16 B lanes.

    *prefetch* (reduce-scatter): pipeline the tiles of a block (see Prefetch).
    Without it each tile loads, packs, pushes and polls in turn, with one pack
    buffer.

    *slot_codecs*: the codecs of every kernel that shares the inbox, *codec*
    among them. The inbox slot is sized for the widest, so all of them must
    pass the same set.
    """
    if op not in OPS:
        raise ValueError(f"op must be one of {OPS}, got {op!r}")
    if world_size not in SUPPORTED_WORLDS:
        raise ValueError(
            f"world_size must be one of {SUPPORTED_WORLDS}, got {world_size}"
        )
    if not 0 <= int(rank) < world_size:
        raise ValueError(f"rank must be in [0, {world_size}), got {rank}")
    if grid < 1:
        raise ValueError(f"grid must be positive, got {grid}")
    if own_via_codec and op != "rs":
        raise ValueError("own_via_codec is a reduce-scatter option")
    if stacked and op != "ag":
        raise ValueError("stacked is an all-gather option")
    if op == "rs" and codec not in RS_CODECS:
        raise ValueError(f"the reduce-scatter takes {RS_CODECS}, got {codec!r}")
    if op == "ag" and codec not in AG_CODECS:
        raise ValueError(f"the all-gather takes {AG_CODECS}, got {codec!r}")
    check_block(block)
    slot_codecs = tuple(sorted(set(slot_codecs)))
    if codec not in slot_codecs:
        raise ValueError(f"codec {codec!r} is not in slot_codecs {slot_codecs}")
    c = rs_ag_codec(codec, block)
    raw = codec == "raw"
    # Bits move unchanged: no fp16 arithmetic or conversion.
    exact = codec in ("bf16", "raw")
    # The exact own share already equals a peer's decode.
    own_via_codec = bool(own_via_codec) and not exact

    rank_atoms = rank_atoms_of(world_size)
    self_rank = int(rank)
    push_peers = [p for p in range(world_size) if p != self_rank]
    n_push = len(push_peers)
    quads_per_block = block // QUAD_LANES
    policy = _INBOX_POLICY[INBOX_MEMORY]
    payload_policy = policy["payload"]
    release_scope = policy["release"]
    sector_fastest = policy["fanout"] != "peer" and world_size not in PEER_MAJOR_WORLDS
    rearm_cm = lamport_rearm_modifier(INBOX_MEMORY)
    stripes = fanout_stripes(c.n_sectors, min(8, quads_per_block // n_push))
    slot = slot_i32(world_size, block, slot_codecs)
    pack_rows = n_push * rank_atoms
    prefetch = bool(prefetch) and op == "rs"
    n_pack = pack_buffers(op, prefetch)
    PackStorage = make_pack_storage(n_pack * pack_rows * c.rank_tile_i32)
    # Kernel symbol name; unique per variant.
    tag = (
        f"{op}_{SCALE_CODEC_TAG}_ws{world_size}_r{self_rank}_g{grid}_{codec}_b{block}"
        + f"_s{slot}"
        + ("_ownq" if own_via_codec else "")
        + ("_stacked" if stacked else "")
        + ("_nopf" if op == "rs" and not prefetch else "")
    )

    @flyc.kernel(known_block_size=[block, 1, 1], name=f"quick_rs_ag_{tag}")
    def quick_rs_ag(
        nbytes: fx.Int64,
        aux_bytes: fx.Int64,
        num_tiles: fx.Int32,
        inp_ptr: fx.Int64,
        out_ptr: fx.Int64,
        colors_ptr: fx.Int64,
        n_blocks: fx.Int32,
        peer0: fx.Int64,
        peer1: fx.Int64,
        peer2: fx.Int64,
        peer3: fx.Int64,
        peer4: fx.Int64,
        peer5: fx.Int64,
        peer6: fx.Int64,
        peer7: fx.Int64,
    ):
        if const_expr(not exact):
            _clamp_fp16_overflow()
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)

        _, lane = thread_lane(tid, block)
        # Quads of four lanes, in order within a wave.
        quad_layout = fx.make_layout((quads_per_block, QUAD_LANES), (QUAD_LANES, 1))
        quad_id, lane_in_quad = fx.idx2crd(tid, quad_layout).unpack()
        scale_slot, pair_in_slot = scale_slot_of(tid, block)

        # Packet (peer j, rank-atom k) of pack buffer h is row
        # k + j * rank_atoms + h * pack_rows. A scalar row
        # (``lds_write_packet``) decodes to the same (k, j, h).
        pack_layout = fx.make_layout(
            ((rank_atoms, n_push, n_pack), c.rank_tile_i32),
            (
                (
                    c.rank_tile_i32,
                    rank_atoms * c.rank_tile_i32,
                    pack_rows * c.rank_tile_i32,
                ),
                1,
            ),
        )
        # Inbox: (region, source, block) slots sized for the widest of
        # *slot_codecs*, each holding this codec's rank-atom packets.
        wire_layout = fx.make_layout(
            (BUFFERS, world_size, grid, rank_atoms, c.rank_tile_i32),
            (world_size * grid * slot, grid * slot, slot, c.rank_tile_i32, 1),
        )
        allocator = fx.SharedAllocator()
        lds = allocator.allocate(PackStorage).peek()
        pack = lds.pack.view(pack_layout)
        smem_ptr = lds.pack.ptr
        peers = [peer0, peer1, peer2, peer3, peer4, peer5, peer6, peer7][:world_size]
        self_inbox = peers[self_rank]
        inbox = _buffer_ptr(self_inbox, T.i32, 4)
        _load_color, _store_color = _color_io(colors_ptr, bid)

        # HBM views. Each destination range (rs) and each source slice of the
        # output (ag) is a separate bounded tensor. A partial last tile reads
        # zeros and drops its stores instead of touching a neighbour's rows.
        if const_expr(op == "rs"):
            halo_bytes = aux_bytes
            length = nbytes + halo_bytes
            loads = []
            for d in range_constexpr(world_size):
                start = fx.Int64(0)
                if const_expr(d != 0):
                    start = fx.Int64(d) * nbytes - halo_bytes
                ld, _ = _atom_view(
                    inp_ptr + start, length, num_tiles, rank_atoms, block, tid
                )
                loads.append(ld)
            _, store_out = _atom_view(
                out_ptr, length, num_tiles, rank_atoms, block, tid
            )
        elif const_expr(stacked):
            load_in, _ = _atom_view(inp_ptr, nbytes, num_tiles, rank_atoms, block, tid)
            out_bytes = fx.Int64(world_size) * nbytes
            out_buf = _buffer_ptr(out_ptr, T.i32, 16, num_records_bytes=out_bytes)
            seg_v = fx.Int32(aux_bytes // fx.Int64(16))
            n_v = fx.Int32(nbytes // fx.Int64(16))
            end_v = fx.Int32(world_size) * n_v
            split = fx.make_layout((seg_v, UNBOUNDED), (1, seg_v))
            out_layout = fx.make_layout(
                (seg_v, world_size, UNBOUNDED),
                (1, seg_v, fx.Int32(world_size) * seg_v),
            )

            def _stacked_offsets(tile, k):
                """Per-source i32 offsets of this lane's 16 B of atom *k* of
                *tile*. A lane past the input gets the end of the output, so
                its store drops."""
                v = (tile * fx.Int32(rank_atoms) + fx.Int32(k)) * fx.Int32(block) + tid
                in_seg, seg = fx.idx2crd(v, split).unpack()
                offs = []
                for src in range_constexpr(world_size):
                    at = fx.get_scalar(fx.crd2idx((in_seg, src, seg), out_layout))
                    offs.append((v < n_v).select(at, end_v) * fx.Int32(4))
                return offs

        else:
            load_in, _ = _atom_view(inp_ptr, nbytes, num_tiles, rank_atoms, block, tid)
            stores = []
            for s in range_constexpr(world_size):
                _, st = _atom_view(
                    out_ptr + fx.Int64(s) * nbytes,
                    nbytes,
                    num_tiles,
                    rank_atoms,
                    block,
                    tid,
                )
                stores.append(st)

        def _to_math(raw):
            """HBM atom in the codec's arithmetic: bf16 or packed fp16."""
            if const_expr(exact):
                return raw
            return _atom_bf16_to_f16(raw)

        def _to_hbm(val):
            if const_expr(exact):
                return val
            return _atom_f16_to_bf16(val)

        def _wire_i32(buf, src, k, vec_idx=0):
            """i32 offset of *vec_idx* in packet *k* from *src* in region *buf*."""
            coord = (buf, fx.Int32(src), bid, fx.Int32(k), fx.Int32(vec_idx))
            return fx.get_scalar(fx.crd2idx(coord, wire_layout))

        esc_lane = tid & fx.Int32(RAW_SHARE - 1)
        esc_leader = esc_lane == fx.Int32(0)
        esc_i32 = fx.Int32(4 * block) + tid // fx.Int32(RAW_SHARE)

        def _raw_escape(atom):
            """``raw``: return *atom*'s dwords with each all-ones dword as 0,
            and the octet's escape word (bit ``4*q + j`` for dword ``j`` of
            lane ``q``). All lanes of the octet compute the same word. An
            all-ones octet sends ``RAW_ALL_ONES`` and its dwords as 1."""
            ones = fx.Int32(LAMPORT_SENTINEL)
            hits, mask = [], fx.Int32(0)
            for j in range_constexpr(4):
                hit = atom[j] == ones
                hits.append(hit)
                mask = mask | hit.select(fx.Int32(1 << j), fx.Int32(0))
            esc = mask << (esc_lane * fx.Int32(4))
            for d in range_constexpr(RAW_SHARE.bit_length() - 1):
                esc = esc | fx.Int32(gpu.shuffle_xor(esc, 1 << d, WAVE))
            all_ones = esc == ones
            fill = all_ones.select(fx.Int32(1), fx.Int32(0))
            words = [hits[j].select(fill, atom[j]) for j in range_constexpr(4)]
            esc = all_ones.select(fx.Int32(RAW_ALL_ONES), esc)
            return tuple(words), esc

        def _quant(atom):
            """Packet of *atom*: ``(words, scale_word, is_leader)``, never the
            sentinel. For ``raw``, the last two are the escape word and the
            lane that stores it."""
            if const_expr(raw):
                words, esc = _raw_escape(atom)
                return words, esc, esc_leader
            words, scale, is_leader = _codec_quant(c, atom, lane, tid)
            return lamport_safe_plane_words(c, words, tid), scale, is_leader

        def _decode(words, scale, acc=None):
            """Decode *words* to the codec's arithmetic; add into *acc* if given."""
            if const_expr(exact):
                return fx.Vector.from_elements(list(words[:4]), fx.Int32)
            return _codec_dequant(c, words, scale, tid, acc)

        def _write_packet(row, words, scale, is_leader):
            lds_write_packet(
                pack, c, fx.Int32(row), words, scale, is_leader, tid, scale_slot
            )
            if const_expr(raw):  # noqa: SIM102
                if is_leader:
                    fx.memref_store(scale, pack, (fx.Int32(row), esc_i32))

        def _fanout(buf, half):
            """Push pack buffer *half* to each peer's slot for this rank in
            region *buf*. No flag: the words are the flag."""

            def _lds_ptr(j, k, vec_idx):
                coord = ((fx.Int32(k), j, half), vec_idx)
                return smem_ptr + fx.get_scalar(fx.crd2idx(coord, pack_layout))

            def _wire(k, vec_idx):
                return _wire_i32(buf, self_rank, k, vec_idx)

            fanout_striped(
                stripes,
                rank_atoms,
                push_peers,
                peers,
                sector_fastest,
                quad_id,
                lane_in_quad,
                _lds_ptr,
                _wire,
                payload_policy,
            )
            lamport_pushed(release_scope)

        def _fanout_one(buf, j):
            """Push the packets of push peer *j* (index into the push peers)
            from pack buffer 0 to its slot for this rank in region *buf*, as
            one contiguous run of sectors."""
            n_total = rank_atoms * c.n_sectors

            def _flat_i32(rnd, s):
                safe = (s < fx.Int32(n_total)).select(s, fx.Int32(0))
                kk = safe // fx.Int32(c.n_sectors)
                sector = safe - kk * fx.Int32(c.n_sectors)
                return lambda: (
                    kk * fx.Int32(c.rank_tile_i32)
                    + sector * fx.Int32(16)
                    + lane_in_quad * fx.Int32(4)
                )

            fanout_contiguous(
                n_total,
                quad_id,
                quads_per_block,
                _flat_i32,
                smem_ptr + j * fx.Int32(rank_atoms * c.rank_tile_i32),
                push_base(peers, push_peers, j),
                lambda: _wire_i32(buf, self_rank, 0),
                payload_policy,
            )

        def _recv_raw(buf, keys):
            """``_recv`` for ``raw``: poll the four data dwords and the escape
            word of each packet, and restore escaped dwords to all ones."""
            offs, rearm = [], []
            for src, k in keys:
                base = _wire_i32(buf, src, k)
                for w in range_constexpr(4):
                    off = base + fx.Int32(w * block) + tid
                    offs.append(off)
                    rearm.append((off, True))
                # One lane re-arms the shared word. All its sharers are in one
                # wave and leave the spin together.
                offs.append(base + esc_i32)
                rearm.append((base + esc_i32, esc_leader))
            got = lamport_poll(inbox, self_inbox, offs)
            lamport_rearm_dwords(inbox, rearm, rearm_cm)
            polled = {}
            for i, key in enumerate(keys):
                esc = got[5 * i + 4]
                mask = esc.shrui(esc_lane * fx.Int32(4))
                words = [
                    ((mask & fx.Int32(1 << j)) != fx.Int32(0)).select(
                        fx.Int32(LAMPORT_SENTINEL), got[5 * i + j]
                    )
                    for j in range_constexpr(4)
                ]
                # Last dword of an octet escaped as ``RAW_ALL_ONES``: its
                # lane's first dword was sent as 1, not 0.
                last_ones = (
                    (esc_lane == fx.Int32(RAW_SHARE - 1))
                    & (esc == fx.Int32(RAW_ALL_ONES))
                    & (got[5 * i] == fx.Int32(1))
                )
                words[3] = last_ones.select(fx.Int32(LAMPORT_SENTINEL), words[3])
                polled[key] = (words, None)
            return polled

        def _recv(buf):
            """Poll every peer's packets in region *buf* until none of this
            thread's dwords is the sentinel, then re-arm them. Return
            ``{(src, k): (words, scale)}``."""
            keys = [(src, k) for src in push_peers for k in range_constexpr(rank_atoms)]
            if const_expr(raw):
                return _recv_raw(buf, keys)
            offs, rearm = lamport_offsets(
                c,
                tid,
                scale_slot,
                (_wire_i32(buf, src, k) for src, k in keys),
            )
            got = lamport_poll(inbox, self_inbox, offs)
            lamport_rearm_dwords(inbox, rearm, rearm_cm)
            return {
                key: (words, _scale_from_word(c, word, pair_in_slot))
                for key, (words, word) in zip(keys, lamport_packets(c, got, len(keys)))
            }

        def _reduce(own, polled):
            """Sum every source's share of this rank's slice in rank order."""
            out = []
            for k in range_constexpr(rank_atoms):
                if const_expr(exact):
                    acc = None
                    for src in range_constexpr(world_size):
                        if const_expr(src == self_rank):
                            # Pass through the codec as a peer's share does,
                            # so a halo row's NaN payloads match its owner's.
                            v = _decode(_quant(own[k])[0], None)
                        else:
                            v = _decode(polled[(src, k)][0], None)
                        f = atom_bf16_to_f32(v)
                        acc = f if const_expr(acc is None) else acc + f
                    out.append(_canonical_nan_bf16(acc))
                else:
                    acc = None
                    for src in range_constexpr(world_size):
                        if const_expr(src == self_rank):
                            if const_expr(own_via_codec):
                                words, sw, _ = _quant(own[k])
                                acc = _decode(
                                    words, _scale_from_word(c, sw, pair_in_slot), acc
                                )
                            elif const_expr(acc is None):
                                acc = own[k]
                            else:
                                acc = add_f16(own[k], acc)
                        else:
                            words, scale = polled[(src, k)]
                            acc = _decode(words, scale, acc)
                    out.append(acc)
            return out

        def _next_buf(buf):
            nxt = buf + fx.Int32(1)
            return (nxt >= fx.Int32(BUFFERS)).select(fx.Int32(0), nxt)

        n_block_tiles = (num_tiles - bid + n_blocks - fx.Int32(1)) // n_blocks
        color = _load_color()
        # All waves have loaded the colour before thread 0 stores the next.
        gpu.barrier()

        if const_expr(op == "rs"):

            def _load_tile(tile):
                """Every destination's slice of *tile* in the codec's arithmetic.
                Past the last tile the bounded views read 0."""
                return [
                    [_to_math(loads[d](tile, k)) for k in range_constexpr(rank_atoms)]
                    for d in range_constexpr(world_size)
                ]

            def _pack(atoms, half):
                """Quantize the peers' slices of *atoms* into pack buffer *half*."""
                for j, dest in enumerate(push_peers):
                    for k in range_constexpr(rank_atoms):
                        words, scale, lead = _quant(atoms[dest][k])
                        row = half * fx.Int32(pack_rows) + fx.Int32(j * rank_atoms + k)
                        _write_packet(row, words, scale, lead)

            if const_expr(prefetch):
                # First tile of the block into buffer 0; tile i uses buffer i % 2.
                first = _load_tile(bid)
                _pack(first, fx.Int32(0))
                own = first[self_rank]

                for i in range(fx.Int32(0), n_block_tiles, fx.Int32(1)):
                    tile = bid + i * n_blocks
                    half = i & fx.Int32(1)
                    # All waves have packed this tile into ``half`` and finished
                    # reading the other buffer for the previous tile's pushes.
                    _lds_free()
                    # Issue the next tile's loads before this tile's pushes, so
                    # its quantize waits only for the loads (see Prefetch).
                    nxt = _load_tile(tile + n_blocks)
                    _fanout(color, half)
                    nhalf = fx.Int32(1) - half
                    _pack(nxt, nhalf)
                    polled = _recv(color)
                    reduced = _reduce(own, polled)
                    for k in range_constexpr(rank_atoms):
                        store_out(tile, k, _to_hbm(reduced[k]))
                    own = nxt[self_rank]
                    color = _next_buf(color)
            elif const_expr(not exact):
                # One tile at a time; push each peer's packet as soon as it is
                # packed (see Early push).
                rot = bid % fx.Int32(n_push)
                for i in range(fx.Int32(0), n_block_tiles, fx.Int32(1)):
                    tile = bid + i * n_blocks
                    atoms = _load_tile(tile)
                    # All waves' pushes of the previous tile have read the pack
                    # buffer.
                    _lds_free()
                    for jj in range_constexpr(n_push):
                        # Push peer j = (bid + jj) % n_push (index into
                        # push_peers).
                        j = rot + fx.Int32(jj)
                        j = (j >= fx.Int32(n_push)).select(j - fx.Int32(n_push), j)
                        for k in range_constexpr(rank_atoms):
                            # Select its slice dword by dword.
                            dws = []
                            for e in range_constexpr(4):
                                dw = atoms[push_peers[0]][k][e]
                                for x in range_constexpr(1, n_push):
                                    dw = (j == fx.Int32(x)).select(
                                        atoms[push_peers[x]][k][e], dw
                                    )
                                dws.append(dw)
                            atom = fx.Vector.from_elements(dws, fx.Int32)
                            words, scale, lead = _quant(atom)
                            _write_packet(
                                j * fx.Int32(rank_atoms) + fx.Int32(k),
                                words,
                                scale,
                                lead,
                            )
                        # All waves have written this peer's packets.
                        gpu.barrier()
                        _fanout_one(color, j)
                    lamport_pushed(release_scope)
                    polled = _recv(color)
                    reduced = _reduce(atoms[self_rank], polled)
                    for k in range_constexpr(rank_atoms):
                        store_out(tile, k, _to_hbm(reduced[k]))
                    color = _next_buf(color)
            else:
                # One tile at a time: load, pack, push, poll, reduce.
                for i in range(fx.Int32(0), n_block_tiles, fx.Int32(1)):
                    tile = bid + i * n_blocks
                    atoms = _load_tile(tile)
                    # All waves' pushes of the previous tile have read the pack
                    # buffer.
                    _lds_free()
                    _pack(atoms, fx.Int32(0))
                    gpu.barrier()
                    _fanout(color, fx.Int32(0))
                    polled = _recv(color)
                    reduced = _reduce(atoms[self_rank], polled)
                    for k in range_constexpr(rank_atoms):
                        store_out(tile, k, _to_hbm(reduced[k]))
                    color = _next_buf(color)

        if const_expr(op == "ag"):
            for i in range(fx.Int32(0), n_block_tiles, fx.Int32(1)):
                tile = bid + i * n_blocks
                own = [_to_math(load_in(tile, k)) for k in range_constexpr(rank_atoms)]
                _lds_free()
                own_dec = []
                for k in range_constexpr(rank_atoms):
                    words, scale, lead = _quant(own[k])
                    for j in range_constexpr(n_push):
                        _write_packet(j * rank_atoms + k, words, scale, lead)
                    # Decode as a peer does so all ranks write the same bits.
                    # ``raw`` is already bit exact.
                    if const_expr(raw):
                        own_dec.append(own[k])
                    else:
                        own_dec.append(
                            _decode(words, _scale_from_word(c, scale, pair_in_slot))
                        )
                gpu.barrier()
                _fanout(color, fx.Int32(0))
                polled = _recv(color)
                for k in range_constexpr(rank_atoms):
                    if const_expr(stacked):
                        offs_i32 = _stacked_offsets(tile, k)
                    for src in range_constexpr(world_size):
                        if const_expr(src == self_rank):
                            val = own_dec[k]
                        else:
                            words, scale = polled[(src, k)]
                            val = _decode(words, scale)
                        if const_expr(stacked):
                            _buffer_store(out_buf, offs_i32[src], _to_hbm(val))
                        else:
                            stores[src](tile, k, _to_hbm(val))
                color = _next_buf(color)
        if tid == 0:
            _store_color(color)

    flat_wg = f"{block},{block}"

    @flyc.jit
    def launch_quick_rs_ag(
        nbytes: fx.Int64,
        aux_bytes: fx.Int64,
        num_tiles: fx.Int32,
        inp_ptr: fx.Int64,
        out_ptr: fx.Int64,
        peer0: fx.Int64,
        peer1: fx.Int64,
        peer2: fx.Int64,
        peer3: fx.Int64,
        peer4: fx.Int64,
        peer5: fx.Int64,
        peer6: fx.Int64,
        peer7: fx.Int64,
        colors_ptr: fx.Int64,
        grid_x: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        quick_rs_ag(
            nbytes,
            aux_bytes,
            num_tiles,
            inp_ptr,
            out_ptr,
            colors_ptr,
            grid_x,
            peer0,
            peer1,
            peer2,
            peer3,
            peer4,
            peer5,
            peer6,
            peer7,
            value_attrs={"rocdl.flat_work_group_size": flat_wg},
        ).launch(
            grid=(grid_x, 1, 1),
            block=(block, 1, 1),
            stream=stream,
        )

    launch_quick_rs_ag.func.__name__ = f"launch_quick_rs_ag_{tag}"
    return {
        "launch": launch_quick_rs_ag,
        "op": op,
        "codec": codec,
        "own_via_codec": own_via_codec,
        "stacked": bool(stacked),
        "world_size": world_size,
        "rank": self_rank,
        "grid": grid,
        "block": block,
        "super_tile": 1,
        "flags_bytes": 0,
        "data_bytes": inbox_bytes(world_size, grid, block, slot_codecs),
        "lds_bytes": lds_bytes(world_size, block, codec, op, prefetch),
        "tile_bytes": chunk_bytes(world_size, block),
        "tile_fp16": chunk_bytes(world_size, block) // 2,
        "rank_tile_bytes": c.rank_tile_bytes,
        "wire_tile_bytes": slot * 4,
        "inbox_fill": INBOX_FILL,
        "device_colors": True,
        "tag": tag,
    }
