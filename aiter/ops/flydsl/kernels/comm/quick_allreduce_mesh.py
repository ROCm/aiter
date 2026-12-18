# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx942/gfx950 TP∈{2,4,8} INT4 **mesh** all-reduce.

Topology of each lap: every rank pushes directly to all ``N-1`` peers, twice.

INT4 nibble: [-8,+7], −1/8, 4 B/thread, 1152 B rank-tile. Scale is
group-16 signed E5M2 (bias 12) in the 128 B region. Super-tile ST∈{1,8}; host
uses ST=1 when ``num_tiles ≤`` the occupancy-clamped persistent grid.
Payload HBM is bf16; in-kernel math is packed fp16. Each rank owns
``ATOMS / world_size`` atoms of a tile (8 GPUs → 1, 4 → 2, 2 → 4); LDS
stays ``ATOMS * rank_tile_bytes``.

The geometry and the cache policy are in ``transport``.
The wire codec is in ``quick_allreduce_codec``.
The Lamport receive and re-arm helpers are in ``quick_allreduce_lamport``.

One tuning knob besides the super-tile: ``block``, threads per workgroup. It
sets the tile (``block * ATOMS * 16 B``), hence how many blocks a payload gets
and how many flags it costs.

The Lamport build also takes ``knobs`` (``MeshKnobs``): default-off levers on
the fanout stripe, the poll, the receive order, the LDS staging and the wave
priority. The defaults are the kernel as it was, and every
other value is bit-identical to it; each lever's argument is at its code.

A rank never round-trips through its own inbox: its reduce-scatter share is
added from registers, and its reduced chunk is decoded from the same packet it
sends. That needs the rank at trace time, which costs one binary per rank.

``divisor`` defaults to ``DEFAULT_DIVISOR``. Loaded fp16 is divided by it
before the first pack; the gathered sum is multiplied by it once, through
the all-gather dequant scale, before the bf16 store. The second pack is
left unchanged. Only a codec with a scale plane (INT4) uses it, and the
fused all-reduce + RMSNorm build does not take one.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from ...allreduce_policy import (
    DEFAULT_MESH_KNOBS,
    MESH_CODECS,
    SUPPORTED_WORLDS,
    MeshKnobs,
    mesh_super_tiles,
)
from ...allreduce_policy import lane_split_geometry as ls_geometry
from .quick_allreduce_codec import (
    codecs_for_virtual_block,
    SCALE_CODEC_TAG,
    _clamp_fp16_overflow,
    _codec_dequant,
    _codec_load,
    _codec_quant,
    _f16x2,
    _i32,
    _scale_from_word,
    _splat_f16x2,
    add_f16,
    codecs_for_block,
    lamport_safe_plane_words,
    lamport_slots,
    scale_slot_of,
    split_lamport_packet,
    thread_lane,
)
from .quick_allreduce_epilogue import QuickReducePlainEpilogue
from .quick_allreduce_fusions import check_fusion_args
from .quick_allreduce_lamport import (
    _any_sentinel,
    check_handshake,
    lamport_addrs,
    lamport_defers_rearm,
    lamport_first_reads,
    lamport_poll,
    lamport_pushed,
    lamport_rearm_dwords,
    lamport_rearm_modifier,
    lamport_rearm_span,
    lamport_spin,
)
from .quick_allreduce_rmsnorm import MeshRMSNormEpilogue
from .transport import (
    _INBOX_POLICY,
    ATOMS,
    FLAG_I32_PER_LANE,
    FLAG_LANES,
    LAMPORT_FILL_BYTE,
    QUAD_LANES,
    QUADS_PER_WAVE,
    TILE_BYTES,
    WORLD,
    _acquire_inbox,
    _buffer_load,
    _buffer_ptr,
    _color_io,
    _i32_to_bytes,
    _lds_free,
    _load_flag,
    _release_inbox,
    _store_flag_peer,
    fanout_striped,
    fanout_stripes,
    lds_write_packet,
    make_pack_storage,
    push_base,
)

# 1 keeps the undivided INT4 result; larger divisors are opt-in.
DEFAULT_DIVISOR = 1.0

# Re-exported for the host, which imports its tile math from this module.
__all__ = [
    "DEFAULT_DIVISOR",
    "TILE_BYTES",
    "WORLD",
    "ls_geometry",
    "make_quick_allreduce_mesh_kernel",
    "mesh_lds_bytes",
]

PHASES = 2
PHASE_REDUCE_SCATTER = 0
PHASE_ALL_GATHER = 1

# Inbox buffers of the Lamport handshake. A tile (or super-tile group) is two
# rounds, its reduce-scatter and its all-gather, and round ``r`` uses buffer
# ``r % 3`` for both laps. A peer is at most one round ahead: its all-gather of
# group ``g`` needs our reduce-scatter of ``g``, and its reduce-scatter of
# ``g + 1`` needs our all-gather of ``g``. So while we read round ``r``, a peer
# writes ``r`` or ``r + 1``, and it writes ``r + 3`` -- our buffer of ``r``
# again -- only after our push of ``r + 2``. Our re-arm of ``r`` is drained
# before that push (``_lamport_recv``), so it is never on the critical path.
LAMPORT_BUFFERS = 3

# Inbox buffers of the Lamport handshake on a cacheable (fine-grained) inbox,
# where the re-arm is deferred (``lamport_defers_rearm``). After our push of
# round ``q`` we re-arm every slot of round ``q - 2`` (``_rearm_round``): by
# then we hold every peer's packet of round ``q - 1``, which it pushed after
# its release of round ``q - 2``. A peer writes the buffer of ``q - 2`` again
# in round ``q + 2``, only after our push of ``q + 1``; the poll of round
# ``q`` comes before that push, and its ``vmcnt(0)`` drains the re-arm, so it
# stays off the critical path.
LAMPORT_BUFFERS_DEFERRED = 4


class _LazyPolled:
    """``polled`` of ``recv_order="per_source"``: ``{(src, k): (words, scale)}``
    whose source is spun on at its first lookup, and re-armed once by ``finish``.

    Trace-time only. It holds no loop of its own: the spin is *fetch*, a kernel
    closure the FlyDSL rewriter sees.
    """

    def __init__(self, fetch, finish):
        self._fetch, self._finish, self._got = fetch, finish, {}

    def __getitem__(self, key):
        if key not in self._got:
            self._got.update(self._fetch(key[0]))
        return self._got[key]

    def finish(self):
        self._finish()


def mesh_stripe_width(block: int, world_size: int, knobs: MeshKnobs) -> int:
    """Sectors per fanout stripe: as many as give every ``(peer, sector)`` of
    the stripe its own quad, capped at 8 unless ``stripe=full``.

    The stripes loop (``fanout_striped``), so a narrow block only takes more
    passes over the rank-tile; at block 128 and TP8 it is 4 sectors a stripe
    (28 of the 32 quads), three stripes for INT4's 9 sectors.
    """
    width = (int(block) // QUAD_LANES) // (int(world_size) - 1)
    if knobs.stripe == "cap8":
        width = min(8, width)
    return width


def mesh_fanout_quads(block: int, world_size: int, codec: str) -> tuple[int, int]:
    """``(quads the block has, quads the mesh fanout needs)`` at this geometry.

    The fanout covers a rank-tile in stripes of ``mesh_stripe_width`` sectors,
    one quad per ``(peer, sector)`` of a stripe, as many stripes as it takes.
    So it needs one quad per destination, for a one-sector stripe; any block
    with that many builds, and a narrower one only runs more stripes.
    """
    codecs_for_block(int(block))[codec]  # validates block and codec
    return int(block) // QUAD_LANES, int(world_size) - 1


def mesh_lds_bytes(
    block: int,
    world_size: int,
    codec: str,
    partial_floats: int = 0,
    lds_bufs: int = 1,
    *,
    tile_atoms: int | None = None,
    hidden: int | None = None,
    super_tile: int = 1,
) -> int:
    """LDS of one mesh workgroup: a packet per destination, ``lds_bufs`` times
    over, the lane split's own area (``super_tile`` slots of 16 B a virtual
    lane), then the epilogue's per-wave partials, if any.

    The wider codecs pack bigger packets, so from INT6 on LDS, not VGPRs,
    can bound how many workgroups a CU holds (gfx942 TP8 ST=8).
    """
    if tile_atoms is None:
        # One sub-packet of ``block`` lanes per atom a rank owns.
        n_sub, sub_block, own = ATOMS // int(world_size), int(block), 0
    else:
        *_, n_virtual = ls_geometry(hidden, block, tile_atoms, world_size)
        n_sub, sub_block = 1, n_virtual
        own = int(super_tile) * n_virtual * 16
    c = codecs_for_virtual_block(sub_block)[codec]
    pack_rows = (int(world_size) - 1) * n_sub
    return (
        int(lds_bufs) * pack_rows * c.rank_tile_bytes + own + int(partial_floats) * 4
    )


def mesh_fanout_fits(block: int, world_size: int, codec: str) -> bool:
    """Whether the mesh fanout fits in *block*'s quads. For host-side gates."""
    have, need = mesh_fanout_quads(block, world_size, codec)
    return have >= need


# Ownership: atom split and lane split (``tile_atoms``)
# ====================================================
#
# The fused all-reduce + RMSNorm mesh with **lane-split** ownership, which
# ``make_quick_allreduce_mesh_kernel(tile_atoms=A)`` builds. The build above
# gives every thread ``ATOMS = 8`` 16 B atoms of a tile and every rank
# ``ATOMS / world_size`` whole atoms of it. A tile is then ``block * 64``
# elements, so a width has only the blocks ``rows * hidden / 64``: 5120 builds
# at 640 threads and no other.
#
# This build frees both:
#
# * A tile is ``tile_atoms = A`` atoms (1..8) of ``block`` threads. A token row is
#   ``A`` atoms of ``T = hidden / (8 A)`` consecutive threads, so a tile holds
#   ``Nr = block / T`` rows, one per thread group. Thread ``i = g T + l`` holds
#   row ``g``'s columns ``(a T + l) * 8 .. + 8`` for ``a < A``: for one atom,
#   consecutive lanes read consecutive 16 B, and every unit a thread holds is in
#   one row, so the norm is a reduction per thread group.
# * Rank ``r`` owns the lanes ``[r w, (r + 1) w)`` of *every* atom,
#   ``w = block / world_size``, rather than whole atoms. On the wire, rank
#   ``r``'s chunk is one packet of ``V = A w`` *virtual* lanes, ``v = a w + l'``
#   for lane ``l' = i - r w`` of atom ``a``. The codec addresses a packet by the
#   virtual lane and shuffles on the real one; ``w`` is a multiple of 16, so a
#   group-16 scale never straddles two ranks and ``v = i (mod 8)``.
#
# Per tile (Lamport handshake, ``super_tile = 1``):
#
# 1. Load the ``A`` input atoms. Quantize each; a lane of a peer's chunk stages
#    its words in that peer's LDS packet, a lane of our own chunk stages its raw
#    fp16 atom in the *own* area. Push every packet (``fanout_striped``).
# 2. Reduce our chunk: virtual lane ``v`` on thread ``v mod block`` in
#    ``ceil(V / block)`` rounds, our share from the own area, the peers' from
#    the inbox, in rank order. Threads past ``V`` sit the round out.
# 3. Quantize the reduced chunk once into one LDS packet and push it to every
#    peer.
#    The thread that quantizes a virtual lane also decodes it, into the own
#    area, exactly as every peer will.
# 4. Thread ``i`` decodes its ``A`` atoms from the packet of the rank that owns
#    its lanes: a peer's from the inbox, ours from the own area, so every rank
#    holds the same bits. Then the residual add and the norm of its row.
#
# ``hidden`` is never padded: every multiple of 1024 up to 8192 builds at
# blocks 128, 256 and 512 with ``T = 128`` (``ls_geometry``, which is
# ``allreduce_policy.lane_split_geometry``: the ladder loader checks it too).
# The build is Lamport and ``super_tile = 1`` only; the knobs it reads are
# ``stripe`` and ``fanout``.


def make_quick_allreduce_mesh_kernel(
    *,
    world_size: int,
    super_tile: int = 1,
    grid: int,
    inbox_memory: str,
    codec: str,
    fusion: str = "none",
    hidden: int | None = None,
    block: int | None = None,
    h_pad: int | None = None,
    mxfp4: bool = False,
    low_latency: bool = False,
    rank: int,
    handshake: str = "flag",
    knobs: MeshKnobs = DEFAULT_MESH_KNOBS,
    tile_atoms: int | None = None,
):
    """The mesh all-reduce. ``tile_atoms`` (fused only) selects the lane split:
    a tile of ``tile_atoms`` atoms of ``block`` threads, ranks owning lanes
    rather than atoms (see "Ownership" above this function)."""
    check_fusion_args(fusion, hidden, h_pad, mxfp4=mxfp4)
    lamport = check_handshake(handshake)
    knobs = MeshKnobs.parse(knobs)
    if tile_atoms is not None:
        if fusion != "rmsnorm" or block is None:
            raise ValueError("tile_atoms needs fusion='rmsnorm' and a block")
        if mxfp4:
            raise ValueError("the lane-split build has no MXFP4 variant")
        if h_pad not in (None, hidden):
            raise ValueError("the lane-split build never pads hidden")
    knobs.check(handshake=handshake, where="knobs")
    if low_latency and (fusion == "none" or super_tile != 1):
        raise ValueError("low_latency needs a fused build with super_tile=1")
    if world_size not in SUPPORTED_WORLDS:
        raise ValueError(
            f"world_size must be one of {SUPPORTED_WORLDS}, got {world_size}"
        )
    if inbox_memory not in _INBOX_POLICY:
        raise ValueError(
            f"inbox_memory must be one of {tuple(_INBOX_POLICY)}, got {inbox_memory!r}"
        )
    if codec not in MESH_CODECS:
        raise ValueError(f"codec must be one of {MESH_CODECS}, got {codec!r}")
    if not 0 <= int(rank) < world_size:
        raise ValueError(f"rank must be in [0, {world_size}), got {rank}")

    if fusion == "none":
        epilogue = QuickReducePlainEpilogue(block=block, world_size=world_size)
    else:
        epilogue = MeshRMSNormEpilogue(
            hidden=hidden,
            h_pad=h_pad,
            block=block,
            world_size=world_size,
            mxfp4=mxfp4,
            low_latency=low_latency,
            tile_atoms=tile_atoms,
        )
    block = epilogue.block
    if ATOMS % world_size != 0:
        raise ValueError(f"ATOMS={ATOMS} is not divisible by world_size={world_size}")
    # Each rank owns this many 16-byte atoms of an atom-split tile
    # (8 GPUs -> 1, 4 -> 2, 2 -> 4).
    rank_atoms = ATOMS // world_size
    # Ownership (see "Ownership" below): the atom split gives rank r the atoms
    # [r * rank_atoms, (r + 1) * rank_atoms) of an 8-atom tile; the lane split
    # (``tile_atoms``) gives it the lanes [r * w, (r + 1) * w) of every atom of
    # a ``tile_atoms``-atom tile. Either way rank r's chunk of a tile is one
    # packet of ``n_virtual`` virtual lanes.
    lane_split = tile_atoms is not None
    a_tile = int(tile_atoms) if lane_split else ATOMS
    if lane_split:
        _row_t, _n_rows, w_lanes, n_virtual = ls_geometry(
            hidden, block, tile_atoms, world_size
        )
    else:
        w_lanes, n_virtual = None, rank_atoms * block
    # Virtual lane v is reduced on thread ``v % block`` in round ``v // block``:
    # the atom split's rounds are its ``rank_atoms`` atoms, every lane live; a
    # lane-split chunk need not fill its last round.
    rounds = -(-n_virtual // block)
    partial_round = n_virtual % block != 0
    tile_i32 = block * a_tile * 4
    tile_bytes = tile_i32 * 4

    # The chunk travels as ``n_sub`` sub-packets of ``sub_block`` lanes: the
    # atom split's one per atom of ``block`` lanes (round k is sub-packet k,
    # lane ``tid``: the wire format, LDS rows and fanout of the atom-split
    # kernel before the merge), the lane split's one of all ``n_virtual``.
    n_sub, sub_block = (1, n_virtual) if lane_split else (rank_atoms, block)
    c = codecs_for_virtual_block(sub_block)[codec]
    quads_per_block = block // QUAD_LANES
    policy = _INBOX_POLICY[inbox_memory]
    payload_policy = policy["payload"]
    flag_policy = policy["flag"]
    release_scope = policy["release"]
    acquire_scope = policy["acquire"]
    recv_policy = policy["recv"]
    legal_super_tiles = mesh_super_tiles(handshake)
    if super_tile not in legal_super_tiles:
        raise ValueError(
            f"super_tile must be one of {legal_super_tiles} on handshake="
            f"{handshake!r}, got {super_tile!r}"
        )
    if grid < 1:
        raise ValueError(f"grid must be positive, got {grid}")
    # A rank's chunk of a sub-tile is its sub-packets; the handshake sector,
    # if any, follows the ST chunks.
    rank_payload_i32 = n_sub * c.rank_tile_i32
    release_i32_off = super_tile * rank_payload_i32
    # A Lamport slot has no handshake sector.
    wire_tile_i32 = release_i32_off + (0 if lamport else 16)
    wire_tile_bytes = wire_tile_i32 * 4
    rearm_cm = lamport_rearm_modifier(inbox_memory)
    # Re-arm a round late, whole slots, rather than each polled dword at once.
    defer_rearm = lamport and lamport_defers_rearm(inbox_memory)

    # This rank's own index as a trace-time constant: its own slice of every
    # tile never leaves registers, and "all peers but me" is only expressible
    # over trace-time peer indices.
    self_rank = int(rank)
    # Destinations this rank pushes packets and flags to, in rank order. Every
    # per-destination structure below -- LDS pack rows, fanout quads, flag
    # lanes -- is indexed by position in this list, not by rank.
    push_peers = [p for p in range(world_size) if p != self_rank]
    n_push = len(push_peers)

    # A stripe needs one quad per destination; every block of BLOCK_ALIGN or
    # more has that, so this only guards the predicate and the factory agreeing.
    _, need_quads = mesh_fanout_quads(block, world_size, codec)
    if quads_per_block < need_quads:
        raise ValueError(
            f"BLOCK={block} ({quads_per_block} quads) is under the {need_quads} "
            f"the {codec} fanout needs at world_size={world_size}"
        )

    # A rank-tile's sectors, in stripes of ``mesh_stripe_width`` sectors, one
    # quad per (destination, sector) of a stripe, the stripes in turn: no
    # sector is dropped or doubled at any width, which only changes how many
    # store instructions cover the rank-tile. ``stripe=full`` (Lamport tuning
    # knob) lifts the cap of 8.
    stripe_width = mesh_stripe_width(block, world_size, knobs)
    stripes = fanout_stripes(c.n_sectors, stripe_width)
    # ``fanout`` knob: either quad order is a bijection of the stripe's
    # (destination, sector) pairs onto quads (see ``_fanout_nt``), so forcing
    # one moves stores between lanes but not between addresses.
    fanout_axis = policy["fanout"] if knobs.fanout == "policy" else knobs.fanout
    sector_fastest = fanout_axis != "peer"
    lds_bufs = knobs.lds_bufs

    # One pack row per (destination, sub-packet). The all-gather packet is the
    # same for every destination but is staged once per destination too: one
    # LDS row read by all of a stripe's destinations raises the register
    # pressure of the 128-VGPR builds (block 896, low-latency block 512) and
    # their spills (7168 TP8: 14 vs 11, TP4: 11 vs 4).
    pack_rows = n_push * n_sub
    # ``lds_bufs`` copies of the pack staging, one after another.
    pack_i32 = lds_bufs * pack_rows * c.rank_tile_i32
    # The lane split's own area: our chunk's raw atoms for the reduce, then its
    # decoded all-gather values, 16 B a virtual lane, one slot a sub-tile.
    own_i32 = super_tile * n_virtual * 4 if lane_split else 0
    # The epilogue's per-wave LDS partials, if any, follow the pack staging.
    lds_bytes = mesh_lds_bytes(
        block,
        world_size,
        codec,
        epilogue.partial_floats,
        lds_bufs,
        tile_atoms=tile_atoms,
        hidden=hidden,
        super_tile=super_tile,
    )
    if lane_split:

        @fx.struct
        class PackStorage:
            pack: fx.Array[fx.Int32, pack_i32, 16]
            own: fx.Array[fx.Int32, own_i32, 16]

    else:
        PackStorage = make_pack_storage(pack_i32)

    # flags_i32 is also the i32 offset of the wire area, so the flag prefix has
    # to be a whole number of 64 B sectors (16 i32s). At a smaller multiple every
    # rank-tile and release sector straddles two hardware sectors, so the 64 B
    # fanout stores and the last-sector release stop being one sector wide.
    # A Lamport inbox has no flag prefix: its wire area starts at 0.
    grid_multiple = 1 if lamport else 16 // (PHASES * world_size)
    if grid % grid_multiple != 0:
        raise ValueError(
            f"grid must be a multiple of {grid_multiple} at "
            f"world_size={world_size} to keep the wire area 64 B aligned, got "
            f"{grid}"
        )
    flags_i32 = 0 if lamport else PHASES * grid * world_size
    if not lamport:
        wire_buffers = PHASES
    elif defer_rearm:
        wire_buffers = LAMPORT_BUFFERS_DEFERRED
    else:
        wire_buffers = LAMPORT_BUFFERS

    # One signature for both modes; the plain launcher below passes zeros for
    # the fused operands, which a plain epilogue never reads. See the ring
    # kernel for why the split is at the launcher and not here.
    @flyc.kernel(known_block_size=[block, 1, 1])
    def quick_allreduce_mesh(
        rank: fx.Int32,
        nbytes: fx.Int64,
        num_tiles: fx.Int32,
        inp_ptr: fx.Int64,
        out_ptr: fx.Int64,
        colors_ptr: fx.Int64,
        n_blocks: fx.Int32,
        res_in_ptr: fx.Int64,
        res_out_ptr: fx.Int64,
        w_ptr: fx.Int64,
        eps: fx.Float32,
        w_bias: fx.Float32,
        q_ptr: fx.Int64,
        q_scale_ptr: fx.Int64,
        peer0: fx.Int64,
        peer1: fx.Int64,
        peer2: fx.Int64,
        peer3: fx.Int64,
        peer4: fx.Int64,
        peer5: fx.Int64,
        peer6: fx.Int64,
        peer7: fx.Int64,
        divisor: fx.Float32 = fx.Float32(DEFAULT_DIVISOR),  # noqa: B008
    ):
        _clamp_fp16_overflow()
        tid = fx.Int32(gpu.thread_id("x"))
        bid = fx.Int32(gpu.block_id("x"))

        wave, lane = thread_lane(tid, block)
        quad_layout = fx.make_layout((QUADS_PER_WAVE, QUAD_LANES), (QUAD_LANES, 1))
        quad, lane_in_quad = fx.idx2crd(lane, quad_layout).unpack()
        quad_id = wave * fx.Int32(QUADS_PER_WAVE) + quad

        pack_layout = fx.make_layout(
            (lds_bufs * pack_rows, c.rank_tile_i32), (c.rank_tile_i32, 1)
        )
        # Ownership. Round q reduces virtual lane ``q * block + tid``.
        round_layout = fx.make_layout((rounds, block), (block, 1))
        if const_expr(lane_split):
            # Thread -> (owner rank, lane in the owner's lanes); atom a of it is
            # virtual lane ``a * w + l`` of the owner's packet.
            rank_layout = fx.make_layout((world_size, w_lanes), (w_lanes, 1))
            owner, l_rank = fx.idx2crd(tid, rank_layout).unpack()
            virt_layout = fx.make_layout((a_tile, w_lanes), (w_lanes, 1))
            own_area_layout = fx.make_layout(
                (super_tile, n_virtual, 4), (n_virtual * 4, 4, 1)
            )
        # The first mode is the lap on the flag handshake, the buffer on the
        # Lamport one.
        wire_slot_layout = fx.make_layout(
            (wire_buffers, grid, world_size, super_tile),
            (
                grid * world_size * wire_tile_i32,
                world_size * wire_tile_i32,
                wire_tile_i32,
                rank_payload_i32,
            ),
        )

        allocator = fx.SharedAllocator()
        lds = allocator.allocate(PackStorage).peek()
        pack = lds.pack.view(pack_layout)
        smem_ptr = lds.pack.ptr
        own_ptr = lds.own.ptr if const_expr(lane_split) else None
        peers = [peer0, peer1, peer2, peer3, peer4, peer5, peer6, peer7][:world_size]
        self_inbox = peers[self_rank]
        inbox = _buffer_ptr(self_inbox, T.i32, 4)

        def _push_base(j):
            return push_base(peers, push_peers, j)

        # Everything that touches HBM goes through the epilogue: the plain one
        # moves whole tiles through ``_payload_io``, a fused one reaches the
        # same rows as raw bf16 atoms. Its LDS, if any, comes from this kernel's
        # one allocator, after the pack staging.
        ep = epilogue.bind(
            tid=tid,
            nbytes=nbytes,
            num_tiles=num_tiles,
            inp_ptr=inp_ptr,
            out_ptr=out_ptr,
            res_in_ptr=res_in_ptr,
            res_out_ptr=res_out_ptr,
            w_ptr=w_ptr,
            eps=eps,
            w_bias=w_bias,
            q_ptr=q_ptr,
            q_scale_ptr=q_scale_ptr,
            allocator=allocator,
        )
        # Bare names, not ``ep.<hook>(...)``: the rewriter takes a method call
        # inside a runtime loop or branch as a possible mutation of its base
        # and would try to carry ``ep`` through the loop as an SSA value.
        _load_atom_raw = ep.load_atom
        _stash_own = ep.stash_own
        _unstash_own = ep.unstash_own
        _prefetch = ep.prefetch
        _finish_tile = ep.finish_tile
        _load_color, _store_color = _color_io(colors_ptr, bid)

        # One shared divisor. Every read of the input is scaled, so the group
        # max and E4M3 byte of the first pack see the scaled values, and so
        # does our own share, which stays in registers or is reloaded. The
        # second pack's input is already a scaled sum, so it must not scale.
        # A packed fp16 divide expands per element, so multiply by a
        # reciprocal taken once.
        inv_div_h = _splat_f16x2((fx.Float32(1.0) / divisor).to(fx.Float16))
        div_h = _splat_f16x2(divisor.to(fx.Float16))

        # The fused build keeps the divisor at 1, so it skips the scaling.
        scaled = c.has_scale and not epilogue.takes_operands

        def _load_atom(tile, atom):
            raw = _load_atom_raw(tile, atom)
            if const_expr(not scaled):
                return raw
            return fx.Vector.from_elements(
                [_i32(_f16x2(raw[j]) * inv_div_h) for j in range_constexpr(4)],
                fx.Int32,
            )

        def _ag_scale(scale):
            """The all-gather dequant scale, with the divisor multiply folded in:
            one packed multiply per packet instead of one per fp16 pair."""
            return scale * div_h if const_expr(scaled) else scale

        def _pack_off(peer, i32_idx):
            return fx.get_scalar(fx.crd2idx((peer, i32_idx), pack_layout))

        def _sub_tile_i32(phase, src, sub):
            slot = fx.get_scalar(
                fx.crd2idx((fx.Int32(phase), bid, src, sub), wire_slot_layout)
            )
            return fx.Int32(flags_i32) + slot

        def _load_tile_atoms(tile):
            return [_load_atom(tile, atom) for atom in range_constexpr(a_tile)]

        def _vlane(q):
            """The lane, within sub-packet ``_vsub(q)``, this thread reduces in
            round *q*: ``tid`` (atom split), or virtual lane ``q * block +
            tid`` of the one packet (lane split)."""
            if const_expr(not lane_split):
                return tid
            return fx.get_scalar(fx.crd2idx((fx.Int32(q), tid), round_layout))

        def _vsub(q):
            """The sub-packet of round *q*."""
            return 0 if const_expr(lane_split) else q

        def _active(q):
            """Whether round *q*'s lane is live here; None where every lane of
            the round is (every atom-split round)."""
            if const_expr(not partial_round or q < rounds - 1):
                return None
            return _vlane(q) < fx.Int32(n_virtual)

        def _vsafe(q):
            """``_vlane(q)``, clamped to lane 0 where it is not live, so every
            address it reaches stays inside the packet."""
            act = _active(q)
            if const_expr(act is None):
                return _vlane(q)
            return act.select(_vlane(q), fx.Int32(0))

        def _virt(a):
            """The lane-split virtual lane of this thread's atom *a*."""
            return fx.get_scalar(fx.crd2idx((fx.Int32(a), l_rank), virt_layout))

        def _own_ptr(sub, v):
            return own_ptr + fx.get_scalar(
                fx.crd2idx((sub, v, fx.Int32(0)), own_area_layout)
            )

        def _own_store(sub, v, atom):
            fx.ptr_store(fx.Vector(atom), _own_ptr(sub, v))

        def _own_load(sub, v):
            return fx.ptr_load(
                _own_ptr(sub, v), result_type=fx.Vector.make_type(4, fx.Int32)
            )

        def _own_atoms(atoms, sub=None):
            """This rank's reduce-scatter share, one atom per round: out of the
            tile's atoms (atom split), or from the own area (lane split)."""
            if const_expr(lane_split):
                return [_own_load(sub, _vsafe(q)) for q in range_constexpr(rounds)]
            return atoms[self_rank * rank_atoms : (self_rank + 1) * rank_atoms]

        def _row_in(buf_row0, row):
            """*row* of the pack staging, in the buffer at row *buf_row0*;
            ``None`` is the first (and, at ``lds_bufs=1``, only) buffer."""
            if const_expr(buf_row0 is None):
                return row
            return row + buf_row0

        def _pkt_row(j, q_sub):
            """Pack row of destination index *j*'s sub-packet *q_sub*."""
            if const_expr(n_sub == 1):
                return j
            return j * fx.Int32(n_sub) + fx.Int32(q_sub)

        def _lds_write_packet(row, words, scale, is_leader, v):
            slot, _pair = scale_slot_of(v, sub_block)
            lds_write_packet(pack, c, row, words, scale, is_leader, v, slot)

        def _pack_reduce_scatter(atoms, row0=None, sub=None):
            """Quantize each destination's chunk of this tile into its LDS
            packet (row = its index in ``push_peers``).

            *atoms* is this thread's ``a_tile`` atoms (``_load_tile_atoms``).
            Atom split: atom ``d * rank_atoms + k`` is lane ``k * block + tid``
            of destination ``d``'s packet, and our own atoms stay in
            registers. Lane split: every atom of this thread is lane
            ``a * w + l`` of its lanes' owner's packet; if that is us, the raw
            atom goes to the own area's slot *sub* for the reduce instead.
            """
            if const_expr(not lane_split):
                for j, dest in enumerate(push_peers):
                    for k in range_constexpr(rank_atoms):
                        v = _vlane(k)
                        words, scale, is_leader = _codec_quant(
                            c, atoms[dest * rank_atoms + k], lane, v
                        )
                        if const_expr(lamport):
                            words = lamport_safe_plane_words(c, words, v)
                        _lds_write_packet(
                            _row_in(row0, _pkt_row(fx.Int32(j), k)),
                            words,
                            scale,
                            is_leader,
                            v,
                        )
            else:
                is_own = owner == fx.Int32(self_rank)
                # The owner's index in ``push_peers``, which skips this rank.
                push_j = owner - (owner > fx.Int32(self_rank)).select(
                    fx.Int32(1), fx.Int32(0)
                )
                for a in range_constexpr(a_tile):
                    v = _virt(a)
                    # Every lane quantizes: the codec's shuffles span its group.
                    words, scale, is_leader = _codec_quant(c, atoms[a], lane, v)
                    if const_expr(lamport):
                        words = lamport_safe_plane_words(c, words, v)
                    if is_own:
                        _own_store(sub, v, atoms[a])
                    else:
                        _lds_write_packet(
                            _row_in(row0, push_j), words, scale, is_leader, v
                        )

        def _pack_all_gather(accs, row0=None, sub=None):
            """Quantize our reduced chunk into the all-gather packet, staged in
            every destination's row, and decode it back as every peer will.

            Returns our decoded atoms per round (atom split); the lane split
            parks them in the own area's slot *sub*, since other threads read
            them.
            """
            own = []
            for q in range_constexpr(rounds):
                v = _vsafe(q)
                act = _active(q)
                words, scale, is_leader = _codec_quant(c, accs[q], lane, v)
                if const_expr(lamport):
                    # Before our own decode below, so it decodes what the
                    # peers do.
                    words = lamport_safe_plane_words(c, words, v)
                # The same scale arithmetic as a peer's decode of this packet,
                # so every rank writes identical bits.
                _slot, pair = scale_slot_of(v, sub_block)
                dq = _codec_dequant(
                    c, words, _ag_scale(_scale_from_word(c, scale, pair)), v
                )
                if const_expr(act is None):
                    for j in range_constexpr(n_push):
                        _lds_write_packet(
                            _row_in(row0, _pkt_row(fx.Int32(j), _vsub(q))),
                            words,
                            scale,
                            is_leader,
                            v,
                        )
                    if const_expr(lane_split):
                        _own_store(sub, v, dq)
                else:
                    if act:
                        for j in range_constexpr(n_push):
                            _lds_write_packet(
                                _row_in(row0, _pkt_row(fx.Int32(j), _vsub(q))),
                                words,
                                scale,
                                is_leader,
                                v,
                            )
                        _own_store(sub, v, dq)
                own.append(dq)
            return own

        def _fanout_nt(phase, inbox_src, sub, row0=None):
            """NT-store our packet to every destination's inbox
            (``fanout_striped``), each from its own row of the pack buffer at
            row *row0*."""

            def _lds_ptr(j, k, vec_idx):
                return smem_ptr + _pack_off(_row_in(row0, _pkt_row(j, k)), vec_idx)

            def _wire_i32(k, vec_idx):
                if const_expr(k):
                    vec_idx = vec_idx + fx.Int32(k * c.rank_tile_i32)
                return _sub_tile_i32(phase, inbox_src, sub) + vec_idx

            fanout_striped(
                stripes,
                n_sub,
                push_peers,
                peers,
                sector_fastest,
                quad_id,
                lane_in_quad,
                _lds_ptr,
                _wire_i32,
                payload_policy,
            )

        def _publish(phase, inbox_src, color):
            """Drain payload NT stores, then write *color* into every peer inbox.

            Last 64 B of this rank's slot (after the ST rank-tiles) is the
            handshake: 16 i32s all equal to *color*. Peers spin on that
            sector in their copy of our slot; seeing *color* means our
            payload is visible.

            ``vmcnt(0)``: this 64-lane wave's NT payload stores are done.
            The workgroup barrier: the other three 64-lane waves issued
            payload too; ``vmcnt`` is per-wave, so without the join a
            wave-0 handshake could race stores still in flight. Neither
            can move after the color store, and neither can be dropped.

            On a cacheable inbox retiring the stores is not enough -- they
            can be sitting in this XCD's L2. The release fence after the join
            writes them back (``buffer_wbl2``) and waits for that to land
            before the flag goes out. Every workgroup issues its own: L2 is
            per-XCD.

            ``FLAG_LANES`` lanes per destination, 8 B each, so at most 64
            lanes: the whole handshake is one store instruction from wave 0.
            """
            rocdl.s_waitcnt(vmcnt=0)
            gpu.barrier()
            if const_expr(release_scope is not None):
                _release_inbox(release_scope)
            limit = fx.Int32(n_push)
            dest = tid // fx.Int32(FLAG_LANES)
            safe = (dest < limit).select(dest, fx.Int32(0))
            if dest < limit:
                elem = (
                    _sub_tile_i32(phase, inbox_src, fx.Int32(0))
                    + fx.Int32(release_i32_off)
                    + (tid % fx.Int32(FLAG_LANES)) * fx.Int32(FLAG_I32_PER_LANE)
                )
                _store_flag_peer(
                    _push_base(safe) + _i32_to_bytes(elem), color, flag_policy
                )

        def _wait_flag(flag, color):
            # No fence in the loop body: _load_flag carries `sc0 sc1`, so a
            # retry cannot be served from a stale line. The acquire that
            # orders the payload reads is in _wait_release, once, after the
            # join.
            current = _load_flag(flag)
            while current != color:
                current = _load_flag(flag)

        def _wait_release(phase, color):
            # Lane ``t`` watches one source. Our own flag is never published,
            # so the N-1 lanes step over our own index.
            spin_src = tid
            if tid >= fx.Int32(self_rank):
                spin_src = tid + fx.Int32(1)
            if tid < n_push:
                elem = _sub_tile_i32(phase, spin_src, fx.Int32(0)) + fx.Int32(
                    release_i32_off
                )
                _wait_flag(self_inbox + _i32_to_bytes(elem), color)
            gpu.barrier()
            # Unconditional and after the join. Only `tid < n_push` spun,
            # so scoping the acquire to the spin would leave the other waves
            # of this workgroup reading the payload unordered after it -- and
            # would also skip it entirely in the common case where the flag is
            # already set on the first read.
            #
            # The scope is the inbox policy's. On a fine-grained inbox it is
            # system scope, an L1+L2 invalidate, which the `nt` payload loads
            # rely on. On an uncached inbox it is workgroup scope, which
            # invalidates nothing and is only a compiler barrier; that is safe
            # because the policy pairs it with `sc0 sc1` payload loads
            # (`recv_policy`), which bypass both caches.
            _acquire_inbox(acquire_scope)

        def _recv_quantized(phase, src, sub, v, q_sub=0):
            """Lane *v* of sub-packet *q_sub* of *src*'s chunk in our inbox,
            read directly (flag handshake: after ``_wait_release``)."""
            base = _sub_tile_i32(phase, src, sub)
            if const_expr(q_sub):
                base = base + fx.Int32(q_sub * c.rank_tile_i32)
            slot, pair = scale_slot_of(v, sub_block)

            def _get(off):
                return _buffer_load(inbox, base + off, 1, fx.Int32, recv_policy)[0]

            words, word = _codec_load(c, _get, v, slot)
            return words, _scale_from_word(c, word, pair)

        def _reduce_scattered(sub, own, polled=None):
            """Dequant-accumulate every peer's reduce-scatter packet for *sub*,
            and *own*, our share from registers, in rank order.

            *polled* is ``_lamport_recv``'s result on the Lamport handshake;
            on the flag handshake the packets are read here."""
            accs = [None] * rounds
            for src in range_constexpr(world_size):
                for k in range_constexpr(rounds):
                    v = _vsafe(k)
                    if const_expr(src == self_rank):
                        if const_expr(accs[k] is None):
                            accs[k] = own[k]
                        else:
                            accs[k] = add_f16(own[k], accs[k])
                    else:
                        if const_expr(polled is None):
                            words, scale = _recv_quantized(
                                PHASE_REDUCE_SCATTER, fx.Int32(src), sub, v, _vsub(k)
                            )
                        else:
                            words, scale = polled[(src, k)]
                        if const_expr(accs[k] is None):
                            accs[k] = _codec_dequant(c, words, scale, v)
                        else:
                            accs[k] = _codec_dequant(c, words, scale, v, accs[k])
            if const_expr(isinstance(polled, _LazyPolled)):
                polled.finish()
            return accs

        def _recv_all_gather(sub, own, polled=None):
            """Dequantize every peer's all-gather packet back into full-tile atoms.

            Our own chunk is *own*, with ``None`` for atoms stored already.
            Both are already multiplied back by the divisor, which is folded
            into each packet's group scale.
            """
            gathered = []
            if const_expr(lane_split):
                # Every atom comes from the rank that owns this thread's lanes:
                # a peer's packet in the inbox, or our own decoded chunk.
                from_inbox = owner != fx.Int32(self_rank)
                for a in range_constexpr(a_tile):
                    v = _virt(a)
                    if const_expr(polled is None):
                        words, scale = _recv_quantized(
                            PHASE_ALL_GATHER, owner, sub, v
                        )
                    else:
                        words, scale = polled[a]
                    peer = _codec_dequant(c, words, _ag_scale(scale), v)
                    gathered.append(from_inbox.select(peer, _own_load(sub, v)))
                return gathered
            for src in range_constexpr(world_size):
                for k in range_constexpr(rank_atoms):
                    if const_expr(src == self_rank):
                        gathered.append(own[k])
                    else:
                        v = _vlane(k)
                        if const_expr(polled is None):
                            words, scale = _recv_quantized(
                                PHASE_ALL_GATHER, fx.Int32(src), sub, v, k
                            )
                        else:
                            words, scale = polled[(src, k)]
                        gathered.append(_codec_dequant(c, words, _ag_scale(scale), v))
            if const_expr(isinstance(polled, _LazyPolled)):
                polled.finish()
            return gathered

        def _prio(level):
            """Raise (or reset, at 0) this wave's issue priority.

            ``prio`` knob. ``s_setprio`` only reorders which ready wave the
            scheduler picks; it orders no memory operation and no barrier, so
            it cannot change a result or open a deadlock. FlyDSL has no typed
            wave-priority API, hence the raw call; it is emitted only when the
            knob is non-zero, and every raise is paired with a reset to 0 once
            the poll it covers has finished.
            """
            if const_expr(knobs.prio != 0):
                rocdl.s_setprio(level)

        def _lamport_fanout(buf, sub, row0=None, keep_prio=False):
            """Push one sub-tile into every peer's slot for this rank in *buf*.

            No drain and no flag: the packet words are their own flag. On a
            cacheable inbox each wave writes its stores back out of L2.

            The ``prio`` knob raises the wave for the fanout; a caller that
            polls next passes *keep_prio*, and the poll resets it.
            """
            _prio(knobs.prio)
            _fanout_nt(buf, rank, sub, row0)
            lamport_pushed(release_scope)
            if const_expr(not keep_prio):
                _prio(0)

        def _lamport_rearm(rearm):
            """``lamport_rearm_dwords``, then drop the ``prio`` boost that the
            fanout and the poll shared. With the re-arm deferred
            (``_rearm_round``) only ``vmcnt(0)``: it drains the round re-arm
            issued before this poll (``LAMPORT_BUFFERS_DEFERRED``)."""
            if const_expr(defer_rearm):
                rocdl.s_waitcnt(vmcnt=0)
            else:
                lamport_rearm_dwords(inbox, rearm, rearm_cm)
            _prio(0)

        def _lamport_recv(buf, sub, ag=False):
            """Every peer's packet of *sub* in *buf*, ``{(src, k): (words,
            scale)}``, once none of the dwords this thread reads is the
            sentinel (``lamport_poll``, ``poll_sleep`` knob); then put the
            sentinel back in them (``lamport_rearm_dwords``, ``LAMPORT_BUFFERS``),
            or, deferred, leave that to ``_rearm_round``.

            ``recv_order="per_source"`` keeps the first reads (all issued up
            front, so the round trips still overlap) but tests and re-reads one
            source's dwords at a time, and returns a ``_LazyPolled``: a
            source's spin runs when the consumer first asks for it, so the
            dequant of source ``s`` runs while the later sources' first reads
            are still in flight. The consumer asks in rank order, which is the
            accumulation order of the batch path, so the sum is bit-identical.
            The re-arm and its ``vmcnt(0)`` run once, after the consumer's
            last source (``_LazyPolled.finish``), so no re-arm store is issued
            before a dword of this round has been decoded and every lane of a
            wave has left every spin, which the shared-dword re-arm needs.
            """
            # (key, packet base, virtual lane, liveness or None) per packet lane
            # this thread reads: (source, round) for the reduce-scatter and the
            # atom split's all-gather; atom ``a`` of the lane split's all-gather,
            # from the rank that owns this thread's lanes.
            if const_expr(lane_split and ag):
                from_inbox = owner != fx.Int32(self_rank)
                base = _sub_tile_i32(buf, owner, sub)
                reads = [(a, base, _virt(a), from_inbox) for a in range_constexpr(a_tile)]
            else:
                reads = [
                    (
                        (src, k),
                        _sub_tile_i32(buf, fx.Int32(src), sub)
                        + fx.Int32(_vsub(k) * c.rank_tile_i32),
                        _vsafe(k),
                        _active(k),
                    )
                    for src in push_peers
                    for k in range_constexpr(rounds)
                ]
            offs, rearm, pairs = [], [], []
            for _key, base, v, act in reads:
                slot, pair = scale_slot_of(v, sub_block)
                pairs.append(pair)
                for off, pred in lamport_slots(c, v, slot):
                    offs.append(base + off)
                    if const_expr(act is not None):
                        pred = act if pred is True else pred & act
                    rearm.append((base + off, pred))
            keys = [key for key, *_ in reads]
            per = len(offs) // len(reads)

            def _decode(got, i):
                words, word = split_lamport_packet(
                    c, [got[i * per + e] for e in range_constexpr(per)]
                )
                return words, _scale_from_word(c, word, pairs[i])

            if const_expr(any(r[3] is not None for r in reads)):
                # Some lanes read nothing live (a lane split's partial round,
                # or its own lanes): they neither spin, which could never end,
                # nor re-arm, which could race the real reader.
                first = lamport_first_reads(inbox, offs)
                addrs = lamport_addrs(self_inbox, offs)
                got = fx.Vector.from_elements(first, fx.Int32)
                while _pending(got, reads, per):
                    if const_expr(knobs.poll_sleep != 0):
                        rocdl.s_sleep(knobs.poll_sleep)
                    got = fx.Vector.from_elements(
                        [_load_flag(x) for x in addrs], fx.Int32
                    )
                _lamport_rearm(rearm)
                return {key: _decode(got, i) for i, key in enumerate(keys)}
            if const_expr(knobs.recv_order == "per_source"):
                first = lamport_first_reads(inbox, offs)
                addrs = lamport_addrs(self_inbox, offs)
                span = len(offs) // n_push

                def _fetch(src):
                    i = push_peers.index(src)
                    lo, hi = i * span, (i + 1) * span
                    got = lamport_spin(
                        fx.Vector.from_elements(first[lo:hi], fx.Int32),
                        addrs[lo:hi],
                        knobs.poll_sleep,
                    )
                    return {
                        keys[i * rounds + k]: _decode(got, k)
                        for k in range_constexpr(rounds)
                    }

                return _LazyPolled(_fetch, lambda: _lamport_rearm(rearm))
            got = lamport_poll(inbox, self_inbox, offs, knobs.poll_sleep)
            _lamport_rearm(rearm)
            return {key: _decode(got, i) for i, key in enumerate(keys)}

        def _pending(got, reads, per):
            """Whether a live read of *got* is still the sentinel."""
            hit = None
            for i, (_key, _base, _v, act) in enumerate(reads):
                h = _any_sentinel(
                    fx.Vector.from_elements(
                        [got[i * per + e] for e in range_constexpr(per)], fx.Int32
                    )
                )
                if const_expr(act is not None):
                    h = h & act
                hit = h if hit is None else hit | h
            return hit

        def _next_buf(buf):
            nxt = buf + fx.Int32(1)
            return (nxt >= fx.Int32(wire_buffers)).select(fx.Int32(0), nxt)

        def _rearm_round(pushed_buf):
            """Deferred re-arm, after our push of the round in *pushed_buf*:
            every slot of this block in the buffer of two rounds before
            (``LAMPORT_BUFFERS_DEFERRED``)."""
            if const_expr(defer_rearm):
                back = pushed_buf - fx.Int32(2)
                back = (back < fx.Int32(0)).select(back + fx.Int32(wire_buffers), back)
                lamport_rearm_span(
                    inbox,
                    _sub_tile_i32(back, fx.Int32(0), fx.Int32(0)),
                    world_size * wire_tile_i32,
                    tid,
                    block,
                    rearm_cm,
                )

        # ``lds_bufs`` knob: the packs of a group alternate between two LDS
        # buffers by their running index p (ST=1: RS is 0, AG is 1; ST>1: RS
        # sub-tile s is s, AG sub-tile s is n_this + s, and every group starts
        # again at 0 -- its last pack is odd, so the first of the next group
        # lands in the other buffer). Pack p+2 reuses the buffer of pack p. The
        # reads of pack p's buffer are the fanout after its post-pack barrier,
        # all issued before pack p+1's post-pack barrier (p+1's pack, then its
        # barrier, come after p's fanout in program order). With ``lgkmcnt(0)``
        # right before that barrier every wave's reads have landed, and no wave
        # writes pack p+2 before it passes the barrier. So the join that
        # ``_lds_free`` puts before each pack is redundant: the post-pack
        # barrier does it, one pack later. The same holds across the group
        # boundary and the poll, which touch no LDS.
        def _stage_row0(p):
            """First pack row of the buffer pack number *p* writes."""
            if const_expr(lds_bufs == 1):
                return None
            return (p % fx.Int32(2)) * fx.Int32(pack_rows)

        def _pack_free():
            """Before a pack: with one buffer, wait until no wave still reads
            the rows it is about to overwrite."""
            if const_expr(lds_bufs == 1):
                _lds_free()

        def _pack_join():
            """After a pack: every wave's pack is in LDS before any fanout
            reads it. With two buffers it also lands this wave's LDS reads of
            the previous pack's buffer (see above)."""
            if const_expr(lds_bufs == 2):
                rocdl.s_waitcnt(lgkmcnt=0)
            gpu.barrier()

        # ST>1 carries nothing in registers between the three super-tile
        # loops; these move our own share and reduced chunk instead.
        def _load_own_share(tile, sub):
            """Our reduce-scatter share of sub-tile *sub*: reloaded from the
            input (atom split), or the own area's slot (lane split)."""
            if const_expr(lane_split):
                return _own_atoms(None, sub)
            return [
                _load_atom(tile, self_rank * rank_atoms + k)
                for k in range_constexpr(rank_atoms)
            ]

        def _stash_own_chunk(tile, own_ag):
            """Park our decoded chunk for the third loop: in ``out`` (atom
            split, ``_stash_own``); the lane split keeps it in the own area."""
            if const_expr(not lane_split):
                for k in range_constexpr(rank_atoms):
                    _stash_own(tile, self_rank * rank_atoms + k, own_ag[k])

        def _unstash_own_chunk(tile):
            """The own slot for ``_recv_all_gather`` in the third loop: what
            ``_stash_own`` parked, or ``None`` per atom where that store was
            already final (atom split); unused by the lane split."""
            if const_expr(lane_split):
                return None
            return [
                _unstash_own(tile, self_rank * rank_atoms + k)
                for k in range_constexpr(rank_atoms)
            ]

        # Stride by the *launched* grid, not the compile-time cap. The host
        # launches fewer blocks than `grid` whenever it wants each block to own
        # several tiles (see FlyQuickAllReduce._grid_x); striding by the cap
        # instead would silently leave every tile above n_blocks unprocessed.
        # `grid` still sizes the wire slots and colour array, so
        # n_blocks <= grid always.
        n_block_tiles = (num_tiles - bid + n_blocks - fx.Int32(1)) // n_blocks
        # On the flag handshake the colour is the flag value; on the Lamport
        # one it is the buffer of the next reduce-scatter round.
        color = _load_color()

        def _lamport_tile_st1(tile, atoms, pre, color):
            """One ST=1 Lamport tile: both rounds. Returns the next colour."""
            ag_buf = _next_buf(color)
            rs_row0 = None  # pack 0 of the tile: the first buffer
            ag_row0 = fx.Int32(pack_rows) if const_expr(lds_bufs == 2) else None
            sub0 = fx.Int32(0)
            _pack_free()
            _pack_reduce_scatter(atoms, rs_row0, sub0)
            _pack_join()
            _lamport_fanout(color, sub0, rs_row0, keep_prio=True)
            _rearm_round(color)
            polled = _lamport_recv(color, sub0)
            acc = _reduce_scattered(sub0, _own_atoms(atoms, sub0), polled)

            _pack_free()
            own_ag = _pack_all_gather(acc, ag_row0, sub0)
            _pack_join()
            _lamport_fanout(ag_buf, sub0, ag_row0, keep_prio=True)
            _rearm_round(ag_buf)
            polled = _lamport_recv(ag_buf, sub0, ag=True)
            gathered = _recv_all_gather(sub0, own_ag, polled)
            _finish_tile(tile, gathered, pre)
            return _next_buf(ag_buf)

        if const_expr(lamport and super_tile == 1):
            for i in range(fx.Int32(0), n_block_tiles, fx.Int32(1)):
                tile = bid + i * n_blocks
                atoms = _load_tile_atoms(tile)
                pre = _prefetch(tile)
                color = _lamport_tile_st1(tile, atoms, pre, color)
        elif const_expr(lamport):
            st_i = fx.Int32(super_tile)
            for i in range(fx.Int32(0), n_block_tiles, st_i):
                remain = n_block_tiles - i
                n_this = (remain < st_i).select(remain, st_i)
                ag_buf = _next_buf(color)

                for s in range(fx.Int32(0), n_this, fx.Int32(1)):
                    tile = bid + (i + s) * n_blocks
                    atoms = _load_tile_atoms(tile)
                    rs_row0 = _stage_row0(s)
                    _pack_free()
                    _pack_reduce_scatter(atoms, rs_row0, s)
                    _pack_join()
                    _lamport_fanout(color, s, rs_row0)
                _rearm_round(color)

                # Each sub-tile is reduced as soon as its own packets land,
                # not once the whole group has.
                for s in range(fx.Int32(0), n_this, fx.Int32(1)):
                    tile = bid + (i + s) * n_blocks
                    own_rs = _load_own_share(tile, s)
                    ag_row0 = _stage_row0(n_this + s)
                    _prio(knobs.prio)
                    polled = _lamport_recv(color, s)
                    acc = _reduce_scattered(s, own_rs, polled)
                    _pack_free()
                    own_ag = _pack_all_gather(acc, ag_row0, s)
                    _stash_own_chunk(tile, own_ag)
                    _pack_join()
                    _lamport_fanout(ag_buf, s, ag_row0)
                _rearm_round(ag_buf)

                for s in range(fx.Int32(0), n_this, fx.Int32(1)):
                    tile = bid + (i + s) * n_blocks
                    _prio(knobs.prio)
                    polled = _lamport_recv(ag_buf, s, ag=True)
                    gathered = _recv_all_gather(s, _unstash_own_chunk(tile), polled)
                    _finish_tile(tile, gathered, None)

                color = _next_buf(ag_buf)
        elif const_expr(super_tile == 1):
            for i in range(fx.Int32(0), n_block_tiles, fx.Int32(1)):
                tile = bid + i * n_blocks
                atoms = _load_tile_atoms(tile)
                pre = _prefetch(tile)
                sub0 = fx.Int32(0)
                _pack_reduce_scatter(atoms, None, sub0)
                gpu.barrier()
                _fanout_nt(PHASE_REDUCE_SCATTER, rank, sub0)
                _publish(PHASE_REDUCE_SCATTER, rank, color)

                _wait_release(PHASE_REDUCE_SCATTER, color)
                # ST=1 keeps the whole tile in registers across the wait, so
                # our share is simply read back out of it (atom split), or out
                # of the own area (lane split).
                acc = _reduce_scattered(sub0, _own_atoms(atoms, sub0))

                own_ag = _pack_all_gather(acc, None, sub0)
                gpu.barrier()
                _fanout_nt(PHASE_ALL_GATHER, rank, sub0)
                _publish(PHASE_ALL_GATHER, rank, color)

                _wait_release(PHASE_ALL_GATHER, color)
                gathered = _recv_all_gather(fx.Int32(0), own_ag)
                _finish_tile(tile, gathered, pre)

                color = color + fx.Int32(1)
                if color == fx.Int32(0):  # 0 is unset sentinel
                    color = fx.Int32(1)
        else:
            st_i = fx.Int32(super_tile)
            for i in range(fx.Int32(0), n_block_tiles, st_i):
                remain = n_block_tiles - i
                n_this = (remain < st_i).select(remain, st_i)

                for s in range(fx.Int32(0), n_this, fx.Int32(1)):
                    tile = bid + (i + s) * n_blocks
                    atoms = _load_tile_atoms(tile)
                    _pack_reduce_scatter(atoms, None, s)
                    gpu.barrier()
                    _fanout_nt(PHASE_REDUCE_SCATTER, rank, s)
                    if (s + fx.Int32(1)) < n_this:
                        # Drain this wave's LDS loads, then join the WG.
                        # world_size<8 leaves waves idle in fanout; without the
                        # barrier they pack the next sub-tile into LDS while
                        # a busy wave still ptr_loads it. lgkmcnt only: NT
                        # payload stays in flight until _publish.
                        rocdl.s_waitcnt(lgkmcnt=0)
                        gpu.barrier()

                _publish(PHASE_REDUCE_SCATTER, rank, color)
                _wait_release(PHASE_REDUCE_SCATTER, color)

                for s in range(fx.Int32(0), n_this, fx.Int32(1)):
                    # Nothing is carried from the first loop -- that would be ST
                    # tiles of registers across the wait -- so our share is
                    # reloaded from the input, a local cached read against the
                    # uncached inbox read it replaces. Likewise our reduced
                    # chunk is stored now rather than carried to the third loop;
                    # the all-gather publish below releases it.
                    tile = bid + (i + s) * n_blocks
                    own_rs = _load_own_share(tile, s)
                    acc = _reduce_scattered(s, own_rs)
                    own_ag = _pack_all_gather(acc, None, s)
                    _stash_own_chunk(tile, own_ag)
                    gpu.barrier()
                    _fanout_nt(PHASE_ALL_GATHER, rank, s)
                    if (s + fx.Int32(1)) < n_this:
                        rocdl.s_waitcnt(lgkmcnt=0)
                        gpu.barrier()

                _publish(PHASE_ALL_GATHER, rank, color)
                _wait_release(PHASE_ALL_GATHER, color)

                for s in range(fx.Int32(0), n_this, fx.Int32(1)):
                    tile = bid + (i + s) * n_blocks
                    gathered = _recv_all_gather(s, _unstash_own_chunk(tile))
                    _finish_tile(tile, gathered, None)

                color = color + fx.Int32(1)
                if color == fx.Int32(0):  # 0 is unset sentinel
                    color = fx.Int32(1)
        if tid == 0:
            _store_color(color)
        gpu.barrier()

    flat_wg = f"{block},{block}"

    # Two launchers over one kernel: the plain one keeps the eight-argument
    # signature the host builds today and passes zeros for the fused operands.
    @flyc.jit
    def launch_quick_allreduce_mesh(
        rank: fx.Int32,
        nbytes: fx.Int64,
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
        divisor: fx.Float32 = fx.Float32(DEFAULT_DIVISOR),  # noqa: B008
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        quick_allreduce_mesh(
            rank,
            nbytes,
            num_tiles,
            inp_ptr,
            out_ptr,
            colors_ptr,
            grid_x,
            fx.Int64(0),
            fx.Int64(0),
            fx.Int64(0),
            fx.Float32(0.0),
            fx.Float32(0.0),
            fx.Int64(0),
            fx.Int64(0),
            peer0,
            peer1,
            peer2,
            peer3,
            peer4,
            peer5,
            peer6,
            peer7,
            divisor,
            value_attrs={"rocdl.flat_work_group_size": flat_wg},
        ).launch(
            grid=(grid_x, 1, 1),
            block=(block, 1, 1),
            stream=stream,
        )

    @flyc.jit
    def launch_quick_allreduce_mesh_fused(
        rank: fx.Int32,
        nbytes: fx.Int64,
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
        res_in_ptr: fx.Int64,
        res_out_ptr: fx.Int64,
        w_ptr: fx.Int64,
        eps: fx.Float32,
        w_bias: fx.Float32,
        q_ptr: fx.Int64,
        q_scale_ptr: fx.Int64,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        quick_allreduce_mesh(
            rank,
            nbytes,
            num_tiles,
            inp_ptr,
            out_ptr,
            colors_ptr,
            grid_x,
            res_in_ptr,
            res_out_ptr,
            w_ptr,
            eps,
            w_bias,
            q_ptr,
            q_scale_ptr,
            peer0,
            peer1,
            peer2,
            peer3,
            peer4,
            peer5,
            peer6,
            peer7,
            fx.Float32(DEFAULT_DIVISOR),
            value_attrs={"rocdl.flat_work_group_size": flat_wg},
        ).launch(
            grid=(grid_x, 1, 1),
            block=(block, 1, 1),
            stream=stream,
        )

    # The inbox memory type and wire codec both change the emitted code, so
    # both have to be part of the symbol name -- two variants that differ only
    # in cache bits or wire format must not collide in the JIT cache.
    tag = f"{SCALE_CODEC_TAG}_ws{world_size}_r{self_rank}_st{super_tile}_g{grid}"
    tag += f"_{inbox_memory}_{codec}_b{block}"
    if lane_split:
        tag += f"_a{a_tile}"
    tag += epilogue.tag
    if lamport:
        tag += "_lamport"
    if lane_split:
        tag += "_ls"
    tag += knobs.tag()
    launcher = (
        launch_quick_allreduce_mesh_fused
        if epilogue.takes_operands
        else launch_quick_allreduce_mesh
    )
    launcher.func.__name__ = f"launch_quick_allreduce_mesh_{tag}"
    try:
        quick_allreduce_mesh.func.__name__ = f"quick_allreduce_mesh_{tag}"
    except AttributeError:
        pass
    return {
        "launch": launcher,
        "flags_bytes": flags_i32 * 4,
        "data_bytes": wire_buffers * grid * world_size * wire_tile_bytes,
        "lds_bytes": lds_bytes,
        "tile_bytes": tile_bytes,
        # HBM bytes one tile spans, which is what a tile *count* has to come
        # from. Equal to tile_bytes unless the build is padded, where the wire
        # tile is rows_per_tile rows of h_pad but the footprint is
        # rows_per_tile rows of hidden.
        "hbm_tile_bytes": epilogue.hbm_tile_bytes,
        "tile_fp16": tile_bytes // 2,
        "rank_tile_bytes": c.rank_tile_bytes,
        "wire_tile_bytes": wire_tile_bytes,
        "super_tile": super_tile,
        "world_size": world_size,
        "inbox_memory": inbox_memory,
        "codec": codec,
        "payload_policy": payload_policy,
        "flag_policy": flag_policy,
        "release_scope": release_scope,
        "rank_atoms": rank_atoms,
        "tile_atoms": a_tile,
        "virtual_block": n_virtual,
        "grid": grid,
        "block": block,
        "rank": self_rank,
        "handshake": handshake,
        "knobs": knobs,
        # Byte every inbox byte starts as: the Lamport sentinel, or 0.
        "inbox_fill": LAMPORT_FILL_BYTE if lamport else 0,
        "device_colors": True,
        **epilogue.spec(),
    }
