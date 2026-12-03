# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx942/gfx950 quantized **hierarchical** all-reduce, for hosts whose GPUs
form uniform groups (the CPU sockets of a two-socket PCIe host).

The ranks split into two groups of ``G``. Ranks at the same local index in the
two groups are *partners*. One super-tile group of tiles takes three laps:

1. **Local reduce-scatter.** A tile's ``ATOMS`` atoms split into ``G`` chunks
   of ``ATOMS / G`` atoms; chunk ``l`` belongs to local index ``l``. Each rank
   ends the lap with its group's partial sum of its own chunk.
2. **Cross exchange.** Each rank quantizes its group's partial sum and sends
   it to its partner, a one-shot between two ranks, and also into its own
   inbox. Both partners then evaluate ``dq(P_group0) + dq(P_group1)`` from the
   same two packets in the same order, so they hold bit-identical sums.
3. **Local all-gather.** Each rank quantizes the sum once, decodes its own
   chunk from that packet, and the group passes the packets around. All ``N``
   ranks decode the same packets, so they end with the same bits.

Each local lap runs one of two schedules inside the group (``local_rs``,
``local_ag``):

* ``"mesh"``: one hop. Each rank pushes every chunk it does not own straight
  to its owner (reduce-scatter), or its own chunk to every other rank of the
  group (all-gather). Every value is quantized once on the lap.
* ``"ring"``: ``G - 1`` hops to the next rank of the group, each a single
  contiguous run into one inbox, as in the ring kernel. The reduce-scatter
  requantizes the running partial at every hop; the all-gather forwards the
  bytes it received untouched, so it adds one quantization, as the mesh does.

Only lap 2 crosses between groups: ``1/G`` of a tile per rank, on ``G``
concurrent pair streams, instead of the mesh's fanout to every remote peer or
the ring's single crossing stream. Laps 1 and 3 move the bytes of a TP``G``
mesh or ring inside each group. Each lap has its own codec.

Lamport handshake
-----------------
The kernel runs the Lamport handshake only (``quick_allreduce_lamport``), on
all three laps: no flags and no handshake sectors. An unwritten inbox dword
holds the sentinel (the inbox starts filled with ``LAMPORT_FILL_BYTE``), every
packet goes through ``lamport_safe_plane_words`` before it is staged, and a
reader polls the dwords it reads, one sub-tile at a time, until none is the
sentinel. On a cacheable inbox each wave writes its pushes back out of L2 with
a release after every lap (every hop on the ring); there is no drain barrier
and no flag round trip.

A slot is **re-armed one super-tile group late**. On a fine-grained inbox a
push can reach the reader by eviction before the writer's release writes the
line back, and a sentinel put back at once can be overwritten by the same
old bytes (seen with the cross-exchange mover prototype). A reader therefore
re-arms a writer's slots only once it holds a later packet from that writer,
which left after the writer's release:

* Local slots of group ``i - 1``, after group ``i``'s reduce-scatter has
  landed: every local rank's contribution to it, directly on the mesh or
  through the ring, left after that rank had finished ``i - 1``.
* The partner's cross slot of ``i - 1``, after its packet of ``i`` has landed.

Whole slots are re-armed with 16 B write-through stores
(``quick_allreduce_lamport.lamport_rearm_span``).

Buffers:

* Local slots, two by group parity. A local rank writes group ``i + 1`` while
  we may still read ``i``. It writes ``i + 2``, the buffer of ``i`` again,
  only after it has our all-gather of ``i + 1``, which we push after the cross
  poll of ``i + 1``; that poll's ``vmcnt(0)`` drains our re-arm of ``i``,
  issued after the reduce-scatter of ``i + 1`` landed.
* Cross slots, three. Once our partner has our group ``i`` packet it can
  finish group ``i`` and run group ``i + 1``'s local reduce-scatter inside its
  own group without us, and send its next cross packet, so it runs up to a
  group ahead; and our re-arm of ``i`` waits for its packet of ``i + 1``. It writes ``i + 3`` only
  after it has our ``i + 2``, which we push after the reduce-scatter polls of
  ``i + 2`` have drained the re-arm.

The colour cycles through ``0 .. 5``: its parity is the local buffer, its
value mod 3 the cross buffer. Our own cross packet also goes into our own
inbox; lap 3 reads it after the partner's has landed, by which time every
wave's poll has drained its stores.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from ...allreduce_policy import (
    HIER_CODECS,
    HIER_LOCAL_SCHEDULES,
    HIER_SUPER_TILES,
)
from .quick_allreduce_codec import (
    SCALE_CODEC_TAG,
    _clamp_fp16_overflow,
    _codec_dequant,
    _codec_load,
    _codec_quant,
    _scale_from_word,
    add_f16,
    codecs_for_block,
    is_scale_leader,
    lamport_safe_plane_words,
    scale_slot_of,
    thread_lane,
)
from .quick_allreduce_epilogue import QuickReducePlainEpilogue
from .quick_allreduce_lamport import (
    check_handshake,
    lamport_offsets,
    lamport_packets,
    lamport_poll,
    lamport_pushed,
    lamport_rearm_modifier,
    lamport_rearm_span,
)
from .transport import (
    _CM_SC1,
    _INBOX_POLICY,
    ATOMS,
    LAMPORT_FILL_BYTE,
    QUAD_LANES,
    QUADS_PER_WAVE,
    _buffer_load,
    _buffer_ptr,
    _color_io,
    _lds_free,
    fanout_contiguous,
    fanout_striped,
    fanout_stripes,
    lds_write_packet,
    make_pack_storage,
)

# Inbox buffers and colour cycle; see the module docstring.
_LAMPORT_LOCAL_BUFFERS = 2
_LAMPORT_X_BUFFERS = 3
_LAMPORT_COLORS = 6


def check_groups(groups, world_size: int) -> tuple[tuple[int, ...], ...]:
    """*groups* as a tuple of sorted tuples, itself sorted, or raise.

    The order of the groups is canonical so that every rank agrees on which
    group it is in: a caller that lists them differently per rank would
    otherwise have both partners believe they are group 0 and poll a slot
    nobody writes.

    Two groups of equal size ``G >= 2`` that together hold every rank once,
    with ``ATOMS`` divisible by ``G``.
    """
    groups = tuple(sorted(tuple(sorted(int(r) for r in g)) for g in groups))
    if len(groups) != 2:
        raise ValueError(f"hier needs exactly 2 groups, got {groups}")
    size = len(groups[0])
    if size < 2 or any(len(g) != size for g in groups):
        raise ValueError(f"hier needs 2 groups of equal size >= 2, got {groups}")
    if sorted(r for g in groups for r in g) != list(range(world_size)):
        raise ValueError(
            f"groups {groups} must hold every rank of world_size={world_size} once"
        )
    if ATOMS % size:
        raise ValueError(f"ATOMS={ATOMS} is not divisible by the group size {size}")
    return groups


def check_local_schedule(label: str, schedule: str) -> str:
    """*schedule* if a local lap can run it, or raise."""
    if schedule not in HIER_LOCAL_SCHEDULES:
        raise ValueError(
            f"{label} must be one of {HIER_LOCAL_SCHEDULES}, got {schedule!r}"
        )
    return schedule


def _local_rows(schedule: str, group_size: int) -> int:
    """Pack rows of a local lap, in units of ``ATOMS / G`` rank-tiles: one
    destination per hop on the ring, ``G - 1`` at once on the mesh."""
    return int(group_size) - 1 if schedule == "mesh" else 1


def hier_fanout_quads(block: int, group_size: int, codecs) -> tuple[int, int]:
    """``(quads the block has, quads the local fanout needs)``, for the
    *codecs* of the laps that run the mesh. A block with fewer would drop the
    sectors past the end. The ring's one destination stores in rounds, so it
    fits any block."""
    have = int(block) // QUAD_LANES
    need = 0
    for name in codecs:
        c = codecs_for_block(int(block))[name]
        need = max(need, (group_size - 1) * min(8, c.n_sectors))
    return have, need


def hier_lds_bytes(
    block: int,
    group_size: int,
    rs_codec,
    x_codec,
    ag_codec,
    local_rs: str = "mesh",
    local_ag: str = "mesh",
) -> int:
    """LDS of one workgroup: the largest of the laps' staging, ``ATOMS / G``
    rank-tiles per destination. A mesh lap stages ``G - 1`` destinations, a
    ring hop and the cross lap one."""
    cs = codecs_for_block(int(block))
    rank_atoms = ATOMS // int(group_size)
    widest = max(
        _local_rows(local_rs, group_size) * cs[rs_codec].rank_tile_i32,
        cs[x_codec].rank_tile_i32,
        _local_rows(local_ag, group_size) * cs[ag_codec].rank_tile_i32,
    )
    return 4 * rank_atoms * widest


def make_quick_allreduce_hier_kernel(
    *,
    world_size: int,
    rank: int,
    groups,
    super_tile: int = 1,
    grid: int,
    inbox_memory: str,
    rs_codec: str,
    x_codec: str,
    ag_codec: str,
    block: int,
    local_rs: str = "mesh",
    local_ag: str = "mesh",
    handshake: str = "lamport",
):
    """Build the hierarchical kernel for one *rank*.

    *groups* is two tuples of ranks; partners sit at the same position of the
    sorted groups. The rank, its group, its local peers and its partner are
    all trace-time constants, so this is one binary per rank. *local_rs* and
    *local_ag* pick the schedule of the two local laps, ``"mesh"`` or
    ``"ring"``. *handshake* must be ``"lamport"``, the only one the kernel
    has.
    """
    if not check_handshake(handshake):
        raise ValueError(
            f"the hierarchical kernel runs the Lamport handshake only, got "
            f"handshake={handshake!r}"
        )
    groups = check_groups(groups, world_size)
    if not 0 <= int(rank) < world_size:
        raise ValueError(f"rank must be in [0, {world_size}), got {rank}")
    if inbox_memory not in _INBOX_POLICY:
        raise ValueError(
            f"inbox_memory must be one of {tuple(_INBOX_POLICY)}, got {inbox_memory!r}"
        )
    for label, name in (("rs", rs_codec), ("x", x_codec), ("ag", ag_codec)):
        if name not in HIER_CODECS:
            raise ValueError(
                f"{label}_codec must be one of {HIER_CODECS}, got {name!r}"
            )
    if super_tile not in HIER_SUPER_TILES:
        raise ValueError(
            f"super_tile must be one of {HIER_SUPER_TILES}, got {super_tile!r}"
        )
    if grid < 1:
        raise ValueError(f"grid must be positive, got {grid}")
    check_local_schedule("local_rs", local_rs)
    check_local_schedule("local_ag", local_ag)
    rs_ring = local_rs == "ring"
    ag_ring = local_ag == "ring"

    epilogue = QuickReducePlainEpilogue(block=block, world_size=len(groups[0]))
    block = epilogue.block
    tile_bytes = block * ATOMS * 16
    quads_per_block = block // QUAD_LANES

    self_rank = int(rank)
    my_group = 0 if self_rank in groups[0] else 1
    local = groups[my_group]
    G = len(local)
    li = local.index(self_rank)
    partner = groups[1 - my_group][li]
    # The ring successor inside the group, for the local laps that run the ring.
    nxt = local[(li + 1) % G]
    # Local peers in local-index order; every per-destination structure of a
    # local lap -- pack rows, fanout quads -- is indexed by
    # position in this list.
    push_locals = [m for m in range(G) if m != li]
    push_ranks = [local[m] for m in push_locals]
    n_push = len(push_ranks)
    rank_atoms = ATOMS // G

    mesh_codecs = [
        c for c, ring in ((rs_codec, rs_ring), (ag_codec, ag_ring)) if not ring
    ]
    have, need = hier_fanout_quads(block, G, mesh_codecs)
    if have < need:
        raise ValueError(
            f"block={block} has {have} quads, under the {need} the local fanout "
            f"needs at group size {G}"
        )

    policy = _INBOX_POLICY[inbox_memory]
    payload_policy = policy["payload"]
    release_scope = policy["release"]
    sector_fastest = policy["fanout"] != "peer"

    cs = codecs_for_block(block)
    rs, xc, ag = cs[rs_codec], cs[x_codec], cs[ag_codec]

    # Inbox geometry, in i32. Each slot is ST sub-tiles of rank_atoms
    # rank-tiles. Every rank-tile is a whole number of sectors, so every slot
    # and region stays 64 B aligned.
    def _slot(c):
        payload = rank_atoms * c.rank_tile_i32
        return payload, super_tile * payload

    rs_payload, rs_slot = _slot(rs)
    x_payload, x_slot = _slot(xc)
    ag_payload, ag_slot = _slot(ag)
    # A local lap's slots per block: on the mesh one per source local index,
    # on the ring one per hop, each written only by the ring predecessor.
    rs_n = G - 1 if rs_ring else G
    ag_n = G - 1 if ag_ring else G
    local_buffers = _LAMPORT_LOCAL_BUFFERS
    x_buffers = _LAMPORT_X_BUFFERS
    # LOCAL_RS [local_buffers][grid][rs_n], CROSS [x_buffers][grid][2 groups],
    # LOCAL_AG [local_buffers][grid][ag_n].
    rs_base = 0
    x_base = rs_base + local_buffers * grid * rs_n * rs_slot
    ag_base = x_base + x_buffers * grid * 2 * x_slot
    inbox_i32 = ag_base + local_buffers * grid * ag_n * ag_slot
    if inbox_i32 * 4 >= 1 << 32:
        # The kernel addresses the inbox through 32-bit buffer-descriptor ranges.
        raise ValueError(
            f"hier inbox of {inbox_i32 * 4} B is past the 4 GiB buffer range; "
            f"lower super_tile, grid or block (super_tile={super_tile}, "
            f"grid={grid}, block={block})"
        )
    rearm_cm = lamport_rearm_modifier(inbox_memory)

    lds_bytes = hier_lds_bytes(
        block, G, rs_codec, x_codec, ag_codec, local_rs, local_ag
    )
    PackStorage = make_pack_storage(lds_bytes // 4)

    @flyc.kernel(known_block_size=[block, 1, 1])
    def quick_allreduce_hier(
        rank_unused: fx.Int32,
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
        n_blocks: fx.Int32,
    ):
        _clamp_fp16_overflow()
        tid = fx.Int32(gpu.thread_id("x"))
        bid = fx.Int32(gpu.block_id("x"))

        wave, lane = thread_lane(tid, block)
        quad_layout = fx.make_layout((QUADS_PER_WAVE, QUAD_LANES), (QUAD_LANES, 1))
        quad, lane_in_quad = fx.idx2crd(lane, quad_layout).unpack()
        quad_id = wave * fx.Int32(QUADS_PER_WAVE) + quad
        scale_slot, pair_in_slot = scale_slot_of(tid, block)

        # One allocation, one row view per codec.
        allocator = fx.SharedAllocator()
        lds = allocator.allocate(PackStorage).peek()
        smem_ptr = lds.pack.ptr
        pack_rows = {c.name: lds_bytes // 4 // c.rank_tile_i32 for c in (rs, xc, ag)}
        packs = {
            c.name: lds.pack.view(
                fx.make_layout(
                    (pack_rows[c.name], c.rank_tile_i32), (c.rank_tile_i32, 1)
                )
            )
            for c in (rs, xc, ag)
        }

        peers = [peer0, peer1, peer2, peer3, peer4, peer5, peer6, peer7][:world_size]
        self_base = peers[self_rank]
        partner_base = peers[partner]
        next_base = peers[nxt]
        inbox = _buffer_ptr(self_base, T.i32, 4)

        ep = epilogue.bind(
            tid=tid,
            nbytes=nbytes,
            num_tiles=num_tiles,
            inp_ptr=inp_ptr,
            out_ptr=out_ptr,
        )
        # Bare names, not ``ep.<hook>(...)``; see the mesh kernel.
        _load_atom = ep.load_atom
        _stash_own = ep.stash_own
        _complete = ep.complete
        _unstash_own = ep.unstash_own
        _finish_tile = ep.finish_tile
        _load_color, _store_color = _color_io(colors_ptr, bid)

        # Slot layouts: (buffer, block, member, sub-tile) -> i32 offset, as the
        # mesh's ``wire_slot_layout``. The member is the source local index on
        # a mesh lap, the hop on a ring lap, the group on the cross lap.
        def _slot_layout(buffers, n, slot, payload):
            return fx.make_layout(
                (buffers, grid, n, super_tile),
                (grid * n * slot, n * slot, slot, payload),
            )

        rs_layout = _slot_layout(local_buffers, rs_n, rs_slot, rs_payload)
        ag_layout = _slot_layout(local_buffers, ag_n, ag_slot, ag_payload)
        x_layout = _slot_layout(x_buffers, 2, x_slot, x_payload)

        def _slot_off(base, layout, buf, member, sub):
            return fx.Int32(base) + fx.get_scalar(
                fx.crd2idx((buf, bid, fx.Int32(member), sub), layout)
            )

        def _rs_slot(idx, sub, buf):
            """Mesh: *idx* is the source local index. Ring: the hop."""
            return _slot_off(rs_base, rs_layout, buf, idx, sub)

        def _ag_slot(idx, sub, buf):
            return _slot_off(ag_base, ag_layout, buf, idx, sub)

        def _x_slot(grp, sub, buf):
            """The cross slot of group *grp* in buffer *buf*."""
            return _slot_off(x_base, x_layout, buf, grp, sub)

        def _lds_write_packet(c, row, words, scale, is_leader):
            lds_write_packet(
                packs[c.name], c, row, words, scale, is_leader, tid, scale_slot
            )

        def _recv_own(c, base):
            """Our own cross packet of codec *c* at i32 offset *base* of our
            inbox, undecoded. This block stored it there in lap 2: read it
            from L2 (``sc1``), where its ``nt`` stores may still sit."""

            def _get(off):
                return _buffer_load(inbox, base + off, 1, fx.Int32, _CM_SC1)[0]

            return _codec_load(c, _get, tid, scale_slot)

        def _scale(c, word):
            return _scale_from_word(c, word, pair_in_slot)

        def _fanout_local(c, slot_i32):
            """NT-store the staged rank-tiles from LDS into every local
            destination's inbox, at the same *slot_i32* in each
            (``fanout_striped``): pack row ``j * rank_atoms + k`` goes to
            ``push_ranks[j]`` as rank-tile ``k`` of the slot."""

            def _lds_ptr(j, k, vec_idx):
                row = j * fx.Int32(rank_atoms) + fx.Int32(k)
                return smem_ptr + row * fx.Int32(c.rank_tile_i32) + vec_idx

            fanout_striped(
                fanout_stripes(c.n_sectors, min(8, quads_per_block // n_push)),
                rank_atoms,
                push_ranks,
                peers,
                sector_fastest,
                quad_id,
                lane_in_quad,
                _lds_ptr,
                lambda k, vec_idx: (slot_i32 + fx.Int32(k * c.rank_tile_i32) + vec_idx),
                payload_policy,
            )

        def _store_rows(c, dest_base, slot_i32):
            """Store pack rows ``0..rank_atoms-1`` of codec *c* to one
            destination as a single contiguous run (``fanout_contiguous``)."""
            fanout_contiguous(
                rank_atoms * c.n_sectors,
                quad_id,
                quads_per_block,
                lambda rnd, s: lambda: (tid + fx.Int32(rnd * block)) * fx.Int32(4),
                smem_ptr,
                dest_base,
                lambda: slot_i32,
                payload_policy,
            )

        def _own_share(tile, k):
            return _load_atom(tile, li * rank_atoms + k)

        def _poll(c, bases):
            """``[(words, scale_word)]`` of the packets of codec *c* at the i32
            offsets *bases* of our inbox, undecoded,
            once none of the dwords this thread reads is the sentinel
            (``lamport_poll``).
            ``vmcnt(0)`` drains every store issued before, the re-arms among
            them, which the buffer argument needs.
            """
            offs, _rearm = lamport_offsets(c, tid, scale_slot, bases)
            got = lamport_poll(inbox, self_base, offs)
            rocdl.s_waitcnt(vmcnt=0)
            return list(lamport_packets(c, got, len(bases)))

        def _rearm(base_i32, n_i32):
            lamport_rearm_span(inbox, base_i32, n_i32, tid, block, rearm_cm)

        def _rearm_local(buf):
            """Every local slot of this block in buffer *buf*."""
            _rearm(_rs_slot(fx.Int32(0), fx.Int32(0), buf), rs_n * rs_slot)
            _rearm(_ag_slot(fx.Int32(0), fx.Int32(0), buf), ag_n * ag_slot)

        def _rearm_cross(buf):
            """The partner's cross slot of this block in buffer *buf*."""
            _rearm(_x_slot(1 - my_group, fx.Int32(0), buf), x_slot)

        def _incoming(c, slot_fn, idxs, s, buf):
            """``{(idx, k): (words, scale_word)}``: rank-tile *k* of sub-tile
            *s* in each of our slots *idxs*, undecoded,
            all polled together (``_poll``)."""
            keys = [(m, k) for m in idxs for k in range_constexpr(rank_atoms)]
            bases = [
                slot_fn(fx.Int32(m), s, buf) + fx.Int32(k * c.rank_tile_i32)
                for m, k in keys
            ]
            return dict(zip(keys, _poll(c, bases)))

        # ---- The local laps. *buf* is the buffer of the local slots. A
        # sub-tile's pack starts with ``_lds_free``: its rows are free once
        # the pushes of the sub-tile before have read them. A lap's pushes end
        # with ``lamport_pushed``, which writes them back on a cacheable inbox.

        def _rs_mesh(i, n_this, buf):
            """Lap 1 on the mesh: quantize each local peer's chunk and push
            it; our own chunk is reloaded in lap 2."""
            for s in range(fx.Int32(0), n_this, fx.Int32(1)):
                tile = bid + (i + s) * n_blocks
                _lds_free()
                for j in range_constexpr(n_push):
                    for k in range_constexpr(rank_atoms):
                        atom = _load_atom(tile, push_locals[j] * rank_atoms + k)
                        words, scale, is_leader = _codec_quant(rs, atom, lane, tid)
                        words = lamport_safe_plane_words(rs, words, tid)
                        _lds_write_packet(
                            rs, fx.Int32(j * rank_atoms + k), words, scale, is_leader
                        )
                gpu.barrier()
                _fanout_local(rs, _rs_slot(fx.Int32(li), s, buf))
            lamport_pushed(release_scope)

        def _rs_ring(i, n_this, buf):
            """Lap 1 on the ring: hops ``1 .. G-1``. Hop ``h`` adds our share
            of chunk ``li - h`` to the partial that came in on hop ``h - 1``
            (hop 1 starts from our share alone) and sends it into slot
            ``h - 1`` of the successor. The last hop into us carries the
            partial of our own chunk, which lap 2 completes. Each sub-tile of
            hop ``h`` starts as soon as the same sub-tile of hop ``h - 1``
            lands."""
            for _h in range_constexpr(G - 1):
                h = _h + 1
                chunk = (li - h) % G
                for s in range(fx.Int32(0), n_this, fx.Int32(1)):
                    tile = bid + (i + s) * n_blocks
                    if const_expr(h >= 2):
                        packets = _incoming(rs, _rs_slot, [h - 2], s, buf)
                    else:
                        pass  # hop 1 is a pure send
                    _lds_free()
                    for k in range_constexpr(rank_atoms):
                        acc = _load_atom(tile, chunk * rank_atoms + k)
                        if const_expr(h >= 2):
                            words, word = packets[(h - 2, k)]
                            acc = _codec_dequant(rs, words, _scale(rs, word), tid, acc)
                        else:
                            pass
                        words, scale, is_leader = _codec_quant(rs, acc, lane, tid)
                        words = lamport_safe_plane_words(rs, words, tid)
                        _lds_write_packet(rs, fx.Int32(k), words, scale, is_leader)
                    gpu.barrier()
                    _store_rows(rs, next_base, _rs_slot(fx.Int32(h - 1), s, buf))
                lamport_pushed(release_scope)

        def _group_partial(tile, k, packets):
            """Our group's partial sum of atom *k* of our own chunk, from the
            reduce-scatter packets *packets* (``_incoming``) of its sub-tile."""
            if const_expr(rs_ring):
                # The ring's last hop: the other G - 1 contributions, plus ours.
                words, word = packets[(G - 2, k)]
                acc = _codec_dequant(
                    rs, words, _scale(rs, word), tid, _own_share(tile, k)
                )
            else:
                # In local-index order.
                acc = None
                for m in range_constexpr(G):
                    if const_expr(m == li):
                        own = _own_share(tile, k)
                        if const_expr(acc is None):
                            acc = own
                        else:
                            acc = add_f16(own, acc)
                    else:
                        words, word = packets[(m, k)]
                        acc = _codec_dequant(rs, words, _scale(rs, word), tid, acc)
            return acc

        def _ag_mesh(i, n_this, buf):
            """The gather on the mesh: every local peer's packet of each
            sub-tile, as soon as it lands."""
            for s in range(fx.Int32(0), n_this, fx.Int32(1)):
                tile = bid + (i + s) * n_blocks
                packets = _incoming(ag, _ag_slot, push_locals, s, buf)
                gathered = []
                for m in range_constexpr(G):
                    for k in range_constexpr(rank_atoms):
                        if const_expr(m == li):
                            gathered.append(_unstash_own(tile, li * rank_atoms + k))
                        else:
                            words, word = packets[(m, k)]
                            gathered.append(
                                _codec_dequant(ag, words, _scale(ag, word), tid)
                            )
                _finish_tile(tile, gathered, None)

        def _ag_ring(i, n_this, buf):
            """Hops ``2 .. G`` of the gather on the ring: our packet went
            into slot 0 of the successor as hop 1. Hop ``h`` brings chunk
            ``li - h + 1`` into slot ``h - 2``: decode it into the output and
            forward the bytes untouched (already off the sentinel) into slot
            ``h - 1`` of the successor, except on the last hop, whose chunk
            the successor owns."""
            is_leader = is_scale_leader(tid)
            for _h in range_constexpr(G - 1):
                h = _h + 2
                chunk = (li - h + 1) % G
                for s in range(fx.Int32(0), n_this, fx.Int32(1)):
                    tile = bid + (i + s) * n_blocks
                    packets = _incoming(ag, _ag_slot, [h - 2], s, buf)
                    if const_expr(h < G):
                        _lds_free()
                    else:
                        pass
                    for k in range_constexpr(rank_atoms):
                        words, word = packets[(h - 2, k)]
                        _complete(
                            tile,
                            chunk * rank_atoms + k,
                            _codec_dequant(ag, words, _scale(ag, word), tid),
                            None,
                        )
                        if const_expr(h < G):
                            _lds_write_packet(ag, fx.Int32(k), words, word, is_leader)
                        else:
                            pass
                    if const_expr(h < G):
                        gpu.barrier()
                        _store_rows(ag, next_base, _ag_slot(fx.Int32(h - 1), s, buf))
                    else:
                        pass  # the last hop receives only
                if const_expr(h < G):
                    lamport_pushed(release_scope)
                else:
                    pass

        n_block_tiles = (num_tiles - bid + n_blocks - fx.Int32(1)) // n_blocks
        color = _load_color()
        st_i = fx.Int32(super_tile)
        for i in range(fx.Int32(0), n_block_tiles, st_i):
            remain = n_block_tiles - i
            n_this = (remain < st_i).select(remain, st_i)
            # The buffers of this super-tile group.
            lbuf = color & fx.Int32(1)
            xbuf = color % fx.Int32(_LAMPORT_X_BUFFERS)

            # Lap 1: local reduce-scatter.
            if const_expr(rs_ring):
                _rs_ring(i, n_this, lbuf)
            else:
                _rs_mesh(i, n_this, lbuf)

            # Lap 2: each sub-tile's group partial of our own chunk as soon as
            # its reduce-scatter packets land, to the partner and to our own
            # cross slot.
            for s in range(fx.Int32(0), n_this, fx.Int32(1)):
                tile = bid + (i + s) * n_blocks
                packets = _incoming(
                    rs, _rs_slot, [G - 2] if rs_ring else push_locals, s, lbuf
                )
                _lds_free()
                for k in range_constexpr(rank_atoms):
                    acc = _group_partial(tile, k, packets)
                    words, scale, is_leader = _codec_quant(xc, acc, lane, tid)
                    words = lamport_safe_plane_words(xc, words, tid)
                    _lds_write_packet(xc, fx.Int32(k), words, scale, is_leader)
                gpu.barrier()
                _store_rows(xc, partner_base, _x_slot(my_group, s, xbuf))
                _store_rows(xc, self_base, _x_slot(my_group, s, xbuf))
            lamport_pushed(release_scope)
            # This group's reduce-scatter has landed from every local rank:
            # the previous group's local slots can be re-armed.
            _rearm_local(fx.Int32(1) - lbuf)

            # Lap 3: the final sum, group 0's packet first on both partners,
            # quantized once. Our own chunk is decoded from the same packet
            # and stored now. The packet goes to every local peer (mesh) or to
            # the successor as the all-gather's first hop (ring).
            for s in range(fx.Int32(0), n_this, fx.Int32(1)):
                tile = bid + (i + s) * n_blocks
                packets = _incoming(xc, _x_slot, [1 - my_group], s, xbuf)
                _lds_free()
                for k in range_constexpr(rank_atoms):
                    acc = None
                    for g in range_constexpr(2):
                        if const_expr(g == my_group):
                            # The barrier above follows every wave's
                            # ``vmcnt(0)`` (``_poll``), so our own packet is
                            # in L2 by now.
                            words, word = _recv_own(
                                xc,
                                _x_slot(g, s, xbuf) + fx.Int32(k * xc.rank_tile_i32),
                            )
                        else:
                            words, word = packets[(g, k)]
                        acc = _codec_dequant(xc, words, _scale(xc, word), tid, acc)
                    words, scale, is_leader = _codec_quant(ag, acc, lane, tid)
                    # Before our own decode below, so it decodes what the
                    # peers do.
                    words = lamport_safe_plane_words(ag, words, tid)
                    for j in range_constexpr(_local_rows(local_ag, G)):
                        _lds_write_packet(
                            ag, fx.Int32(j * rank_atoms + k), words, scale, is_leader
                        )
                    _stash_own(
                        tile,
                        li * rank_atoms + k,
                        _codec_dequant(ag, words, _scale(ag, scale), tid),
                    )
                gpu.barrier()
                if const_expr(ag_ring):
                    _store_rows(ag, next_base, _ag_slot(fx.Int32(0), s, lbuf))
                else:
                    _fanout_local(ag, _ag_slot(fx.Int32(li), s, lbuf))
            lamport_pushed(release_scope)
            # The partner's packet of this group has landed: its previous
            # cross slot can be re-armed.
            _rearm_cross(
                (xbuf + fx.Int32(_LAMPORT_X_BUFFERS - 1)) % fx.Int32(_LAMPORT_X_BUFFERS)
            )

            if const_expr(ag_ring):
                _ag_ring(i, n_this, lbuf)
            else:
                _ag_mesh(i, n_this, lbuf)

            color = color + fx.Int32(1)
            if color == fx.Int32(_LAMPORT_COLORS):
                color = fx.Int32(0)
        if tid == 0:
            _store_color(color)
        gpu.barrier()

    flat_wg = f"{block},{block}"

    @flyc.jit
    def launch_quick_allreduce_hier(
        rank_arg: fx.Int32,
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
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        quick_allreduce_hier(
            rank_arg,
            nbytes,
            num_tiles,
            inp_ptr,
            out_ptr,
            peer0,
            peer1,
            peer2,
            peer3,
            peer4,
            peer5,
            peer6,
            peer7,
            colors_ptr,
            grid_x,
            value_attrs={"rocdl.flat_work_group_size": flat_wg},
        ).launch(
            grid=(grid_x, 1, 1),
            block=(block, 1, 1),
            stream=stream,
        )

    # The groups, rank and codecs are all baked into the binary.
    gtag = "_".join("".join(str(r) for r in g) for g in groups)
    tag = (
        f"{SCALE_CODEC_TAG}_ws{world_size}_g{gtag}_r{self_rank}_st{super_tile}"
        f"_g{grid}_{inbox_memory}_{rs_codec}_{x_codec}_{ag_codec}_b{block}"
        f"_{local_rs}_{local_ag}"
    )
    # The handshake, which once had a flag alternative; kept in the name.
    tag += "_lamport"
    launch_quick_allreduce_hier.func.__name__ = f"launch_quick_allreduce_hier_{tag}"
    try:
        quick_allreduce_hier.func.__name__ = f"quick_allreduce_hier_{tag}"
    except AttributeError:
        pass
    return {
        "launch": launch_quick_allreduce_hier,
        # No handshake sectors.
        "flags_bytes": 0,
        "data_bytes": inbox_i32 * 4,
        "lds_bytes": lds_bytes,
        "tile_bytes": tile_bytes,
        "hbm_tile_bytes": epilogue.hbm_tile_bytes,
        "tile_fp16": tile_bytes // 2,
        "rank_tile_bytes": rs.rank_tile_bytes,
        "wire_tile_bytes": rs_slot * 4,
        "super_tile": super_tile,
        "world_size": world_size,
        "groups": groups,
        "group_size": G,
        "partner": partner,
        "inbox_memory": inbox_memory,
        "rs_codec": rs_codec,
        "x_codec": x_codec,
        "ag_codec": ag_codec,
        "local_rs": local_rs,
        "local_ag": local_ag,
        "payload_policy": payload_policy,
        "release_scope": release_scope,
        "rank_atoms": rank_atoms,
        "grid": grid,
        "block": block,
        "rank": self_rank,
        "handshake": handshake,
        # Byte every inbox byte starts as: the Lamport sentinel.
        "inbox_fill": LAMPORT_FILL_BYTE,
        **epilogue.spec(),
    }
