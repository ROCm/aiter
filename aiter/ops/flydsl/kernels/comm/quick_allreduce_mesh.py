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

One tuning knob besides the super-tile: ``block``, threads per workgroup. It
sets the tile (``block * ATOMS * 16 B``), hence how many blocks a payload gets
and how many flags it costs.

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
    MESH_CODECS,
    SUPER_TILES,
    SUPPORTED_ARCHS,
    SUPPORTED_WORLDS,
)
from .quick_allreduce_attn_res import MeshAttnResEpilogue
from .quick_allreduce_codec import (
    SCALE_CODEC_TAG,
    _clamp_fp16_overflow,
    _codec_dequant,
    _codec_load,
    _codec_quant,
    _f16x2,
    _i32,
    _scale_from_word,
    _splat_f16x2,
    codecs_for_block,
    scale_slot_of,
    thread_lane,
)
from .quick_allreduce_epilogue import QuickReducePlainEpilogue
from .quick_allreduce_fusions import check_fusion_args
from .quick_allreduce_rmsnorm import MeshRMSNormEpilogue
from .transport import (
    _INBOX_POLICY,
    ATOMS,
    BLOCK,
    FLAG_I32_PER_LANE,
    FLAG_LANES,
    QUAD_LANES,
    QUADS_PER_WAVE,
    TILE_BYTES,
    WORLD,
    _acquire_inbox,
    _buffer_load,
    _buffer_ptr,
    _color_io,
    _i32_to_bytes,
    _load_flag,
    _release_inbox,
    _store_flag_peer,
    _store_v4i32_peer,
    make_pack_storage,
)

# 1 keeps the undivided INT4 result; larger divisors are opt-in.
DEFAULT_DIVISOR = 1.0

# Re-exported for the host, which imports its tile math from this module.
__all__ = [
    "DEFAULT_DIVISOR",
    "TILE_BYTES",
    "WORLD",
    "clamp_grid_cap",
    "make_quick_allreduce_mesh_kernel",
    "mesh_lds_bytes",
]

PHASES = 2
PHASE_REDUCE_SCATTER = 0
PHASE_ALL_GATHER = 1

# (world_size, super_tile) → VGPR-limited workgroups per CU, measured on the
# mesh kernel. Super-tile widens the live atom list, so residency falls as it
# grows; world size narrows each rank's share of a tile, so it rises with N.
_RESIDENT_WGS_PER_CU = {
    (2, 1): 3,
    (2, 8): 4,
    (4, 1): 4,
    (4, 8): 5,
    (8, 1): 4,
    (8, 8): 6,
}


class _LazyAtoms:
    """``gathered`` for an epilogue that asks for it (``lazy_ag``): indexing
    emits the load + dequant of that atom's all-gather packet at the point of
    use, so a row's peer atom is read from the inbox when the row runs instead
    of being held in VGPRs across every earlier row. Trace-time only -- the
    object never reaches the IR."""

    def __init__(self, fn, *args):
        self.fn, self.args = fn, args

    def __getitem__(self, j):
        return self.fn(*self.args, j)


def clamp_grid_cap(
    requested: int,
    *,
    arch: str,
    world_size: int,
    super_tile: int,
    cu_count: int,
    block: int = BLOCK,
) -> int:
    """Clamp a requested persistent grid to what actually fits on the device.

    A persistent kernel deadlocks if it launches more workgroups than can be
    co-resident, so the cap has to respect VGPR-limited occupancy.

    An unmeasured *super_tile* -- the ring runs ST=16 and ST=32, which this
    table does not cover -- falls back to the smallest measurement for that
    world size rather than raising. Under-launching a persistent kernel is
    always safe (each block simply loops over more tiles); over-launching is
    the failure mode, so the fallback has to err small. An unknown *arch* or
    *world_size* still raises, because there is nothing to be conservative
    with.

    *block* wider than the measured 256 scales the answer down: the table is
    VGPR- and wave-slot-limited workgroups per CU at four waves, and a 14-wave
    workgroup takes 3.5x the slots. That scaling is a **model**, not a
    measurement, and over-estimating residency here is a hang rather than a
    slowdown -- so a fused build must not rely on it alone. The host bounds
    those launches at one workgroup per CU as well; see
    ``FlyQuickAllReduceRMSNorm``.
    """
    if requested < 1 or cu_count < 1:
        raise ValueError("grid_cap and cu_count must be positive")
    if block < 1:
        raise ValueError("block must be positive")
    if arch not in SUPPORTED_ARCHS:
        raise ValueError(
            f"quick_allreduce_mesh has no residency measurement for {arch!r}"
        )
    key = (int(world_size), int(super_tile))
    resident = _RESIDENT_WGS_PER_CU.get(key)
    if resident is None:
        for_world = [v for (w, _st), v in _RESIDENT_WGS_PER_CU.items() if w == key[0]]
        if not for_world:
            raise ValueError(
                "quick_allreduce_mesh has no residency measurement for "
                f"world_size={world_size}"
            )
        resident = min(for_world)
    if block > BLOCK:
        resident = max(1, (resident * BLOCK) // int(block))
    return min(int(requested), resident * int(cu_count))


def mesh_fanout_quads(block: int, world_size: int, codec: str) -> tuple[int, int]:
    """``(quads the block has, quads the mesh fanout needs)`` at this geometry.

    A rank-tile's sectors go out in stripes of up to 8, one quad per
    ``(peer, sector)`` of a stripe, in a single pass. A block with fewer quads
    than that would silently drop the sectors past the end.
    """
    c = codecs_for_block(int(block))[codec]
    stripes = [(b, min(8, c.n_sectors - b)) for b in range(0, c.n_sectors, 8)]
    return int(block) // QUAD_LANES, max(int(world_size) * w for _, w in stripes)


def mesh_lds_bytes(
    block: int, world_size: int, codec: str, partial_floats: int = 0
) -> int:
    """LDS of one mesh workgroup: a packed rank-tile per (destination,
    rank-atom), then the epilogue's per-wave partials, if any.

    The wider codecs pack bigger rank-tiles, so from INT6 on LDS, not VGPRs,
    can bound how many workgroups a CU holds (gfx942 TP8 ST=8).
    """
    c = codecs_for_block(int(block))[codec]
    pack_rows = (int(world_size) - 1) * (ATOMS // int(world_size))
    return pack_rows * c.rank_tile_bytes + int(partial_floats) * 4


def mesh_fanout_fits(block: int, world_size: int, codec: str) -> bool:
    """Whether the mesh fanout fits in *block*'s quads. For host-side gates."""
    have, need = mesh_fanout_quads(block, world_size, codec)
    return have >= need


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
    # Build parameters of the AttnRes epilogue (``nvb``, ``bank_nb``,
    # ``write_bank``, ``out_norm``); ignored by every other fusion.
    attn_res: dict | None = None,
):
    check_fusion_args(fusion, hidden, h_pad, mxfp4=mxfp4)
    attn_res = dict(attn_res or {})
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
    elif fusion == "attn_res":
        if mxfp4 or low_latency:
            raise ValueError("the AttnRes epilogue has no MXFP4 or low-latency build")
        epilogue = MeshAttnResEpilogue(
            hidden=hidden,
            h_pad=h_pad,
            block=block,
            world_size=world_size,
            **attn_res,
        )
        if epilogue.n_pf and super_tile != 1:
            # Only the ST=1 schedule calls ``overlap_wait``; a super-tile build
            # would read windows nobody wrote.
            raise ValueError("bank-score prefetch (pf_rs/pf_ag) needs super_tile=1")
        if epilogue.lazy_ag and super_tile != 1:
            raise ValueError("lazy_ag is built for the super_tile=1 schedule only")
        if epilogue.rs_ahead and super_tile != 1:
            raise ValueError("rs_ahead is built for the super_tile=1 schedule only")
        if epilogue.help_pair and (
            super_tile != 1 or epilogue.rows_per_tile != world_size
        ):
            raise ValueError("help_pair needs super_tile=1 and TP8 apr 1")
        if epilogue.help_bal and (
            super_tile != 1
            or epilogue.rows_per_tile != world_size
            or not 1 <= epilogue.help_bal // 10 < world_size
            or epilogue.help_bal % 10 < 1
        ):
            raise ValueError(
                "help_bal = 10*G + S needs super_tile=1, TP8 apr 1, 1 <= G < 8, S >= 1"
            )
        if epilogue.helpers and (
            super_tile != 1
            or epilogue.rows_per_tile != world_size
            or world_size % (epilogue.helpers + 1)
        ):
            raise ValueError(
                "helpers need super_tile=1, one row per rank (TP8, apr 1) and "
                "helpers + 1 dividing the world size"
            )
    else:
        epilogue = MeshRMSNormEpilogue(
            hidden=hidden,
            h_pad=h_pad,
            block=block,
            world_size=world_size,
            mxfp4=mxfp4,
            low_latency=low_latency,
        )
    block = epilogue.block
    tile_i32 = block * ATOMS * 4
    tile_bytes = tile_i32 * 4

    c = codecs_for_block(block)[codec]
    quads_per_block = block // QUAD_LANES
    policy = _INBOX_POLICY[inbox_memory]
    payload_policy = policy["payload"]
    flag_policy = policy["flag"]
    # Per-row all-gather reads (AttnRes ``lazy_ag``); False for every other
    # epilogue, which then builds exactly what it did before.
    lazy_ag = bool(getattr(epilogue, "lazy_ag", False))
    # Next tile's reduce-scatter published before this tile's epilogue
    # (AttnRes ``rs_ahead``); False for every other epilogue.
    rs_ahead = bool(getattr(epilogue, "rs_ahead", False))
    # Helper workgroups on the CUs a 1-tile-per-WG launch leaves idle
    # (AttnRes ``helpers``); False for every other epilogue.
    n_help = int(getattr(epilogue, "helpers", 0))
    helpers = n_help > 0
    # Balanced helpers (AttnRes ``help_bal`` = 10*G + S): every main WG gives
    # its last G rows to a helper WG that serves S consecutive mains.
    bal_g, bal_s = divmod(int(getattr(epilogue, "help_bal", 0)), 10)
    help_bal = bal_g > 0
    helper_pf = bool(getattr(epilogue, "helper_pf", False))
    # Paired helpers over many tiles (AttnRes ``help_pair`` = G): the host
    # launches 2 * min(num_tiles, grid // 2) blocks; main b loops over its
    # tiles, helper b runs the last G rows of each of them.
    pair_g = int(getattr(epilogue, "help_pair", 0))
    help_pair = pair_g > 0
    release_scope = policy["release"]
    acquire_scope = policy["acquire"]
    recv_policy = policy["recv"]
    if ATOMS % world_size != 0:
        raise ValueError(f"ATOMS={ATOMS} is not divisible by world_size={world_size}")
    if super_tile not in SUPER_TILES:
        raise ValueError(f"super_tile must be one of {SUPER_TILES}, got {super_tile!r}")
    if grid < 1:
        raise ValueError(f"grid must be positive, got {grid}")
    # Each rank owns this many 16-byte atoms of a 32 KiB tile
    # (8 GPUs → 1, 4 → 2, 2 → 4). LDS still holds all ATOMS atoms.
    rank_atoms = ATOMS // world_size
    # Last-sector pad is ST * rank_atoms * rank_tile_i32 after the ST tiles.
    rank_payload_i32 = rank_atoms * c.rank_tile_i32
    release_i32_off = super_tile * rank_payload_i32
    wire_tile_i32 = release_i32_off + 16
    wire_tile_bytes = wire_tile_i32 * 4

    # This rank's own index as a trace-time constant: its own slice of every
    # tile never leaves registers, and "all peers but me" is only expressible
    # over trace-time peer indices.
    self_rank = int(rank)
    # Destinations this rank pushes packets and flags to, in rank order. Every
    # per-destination structure below -- LDS pack rows, fanout quads, flag
    # lanes -- is indexed by position in this list, not by rank.
    push_peers = [p for p in range(world_size) if p != self_rank]
    # ``helpers``: rows (= source ranks at one row per rank) the main WG keeps
    # -- its own row, so no own chunk has to cross WGs -- and the rows its
    # helper WG takes, which need only peers' all-gather packets.
    # Group g of n_help + 1: rows self_rank + g*rpg .. + rpg-1 (mod world);
    # group 0 is the main WG's, so it holds our own row.
    _n_groups = max(1, n_help + 1)
    _rpg = world_size // _n_groups if world_size % _n_groups == 0 else world_size
    ROW_GROUPS = tuple(
        tuple(sorted((self_rank + g * _rpg + i) % world_size for i in range(_rpg)))
        for g in range(_n_groups)
    )
    REST_ROWS = tuple(r for g in ROW_GROUPS[1:] for r in g)
    BAL_KEEP = tuple(
        sorted((self_rank + i) % world_size for i in range(world_size - bal_g))
    )
    BAL_GIVE = tuple(r for r in range(world_size) if r not in BAL_KEEP)
    PAIR_KEEP = tuple(
        sorted((self_rank + i) % world_size for i in range(world_size - pair_g))
    )
    PAIR_GIVE = tuple(r for r in range(world_size) if r not in PAIR_KEEP)
    n_push = len(push_peers)

    # One quad per (destination, sector) of a stripe, in a single pass -- unlike
    # the ring, which loops rounds. A block narrower than the shipped 256 would
    # run out of quads and silently drop the sectors past the end, so a fused
    # build that lands there is rejected rather than built. (The plain path can
    # still narrow ``stripe_width`` below; only fused derives its own block.)
    if fusion != "none":
        _, need_quads = mesh_fanout_quads(block, world_size, codec)
        if quads_per_block < need_quads:
            raise ValueError(
                f"fused hidden={hidden} gives BLOCK={block} ({quads_per_block} "
                f"quads), under the {need_quads} the {codec} fanout needs at "
                f"world_size={world_size}; use a wider hidden or the ring schedule"
            )

    # A rank-tile's sectors, in stripes of up to 8, one quad per (destination,
    # sector) of a stripe, in a single pass.
    stripe_width = min(8, quads_per_block // n_push)
    stripes = [
        (b, min(stripe_width, c.n_sectors - b))
        for b in range(0, c.n_sectors, stripe_width)
    ]
    sector_fastest = policy["fanout"] != "peer"

    # One pack row per (destination, rank-atom).
    pack_rows = n_push * rank_atoms
    pack_i32 = pack_rows * c.rank_tile_i32
    # The epilogue's per-wave LDS partials, if any, follow the pack staging.
    lds_bytes = mesh_lds_bytes(block, world_size, codec, epilogue.partial_floats)
    PackStorage = make_pack_storage(pack_i32)

    # flags_i32 is also the i32 offset of the wire area, so the flag prefix has
    # to be a whole number of 64 B sectors (16 i32s). At a smaller multiple every
    # rank-tile and release sector straddles two hardware sectors, so the 64 B
    # fanout stores and the last-sector release stop being one sector wide.
    grid_multiple = 16 // (PHASES * world_size)
    if grid % grid_multiple != 0:
        raise ValueError(
            f"grid must be a multiple of {grid_multiple} at "
            f"world_size={world_size} to keep the wire area 64 B aligned, got "
            f"{grid}"
        )
    flags_i32 = PHASES * grid * world_size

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

        pack_layout = fx.make_layout((pack_rows, c.rank_tile_i32), (c.rank_tile_i32, 1))
        # 64 B NT sectors of one rank-tile: (sector, lane-in-quad) -> i32
        # start of the dwordx4. Isolated NT store stays explicit.
        nt_own_layout = fx.make_layout((c.n_sectors, QUAD_LANES), (16, 4))
        # Four group-16 scale bytes share the i32 slot eight threads already own.
        scale_slot, pair_in_slot = scale_slot_of(tid, block)
        wire_slot_layout = fx.make_layout(
            (PHASES, grid, world_size, super_tile),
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
        peers = [peer0, peer1, peer2, peer3, peer4, peer5, peer6, peer7][:world_size]
        self_inbox = peers[self_rank]
        inbox = _buffer_ptr(self_inbox, T.i32, 4)

        def _push_base(j):
            """Inbox base of destination *j*, a lane-varying ``push_peers`` index."""

            base = peers[push_peers[0]]
            for i in range_constexpr(1, n_push):
                base = (j == fx.Int32(i)).select(peers[push_peers[i]], base)
            return base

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
        # Work an epilogue overlaps with the flag waits (AttnRes bank-score
        # prefetch); None for every epilogue without the hook, which then emits
        # exactly what it did before the hook existed.
        _overlap_wait = getattr(ep, "overlap_wait", None)
        _prefetch_rows = getattr(ep, "prefetch_rows", None)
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
            return [_load_atom(tile, atom) for atom in range_constexpr(ATOMS)]

        def _own_atoms(atoms):
            """This rank's reduce-scatter share, out of a whole tile's atoms."""
            return atoms[self_rank * rank_atoms : (self_rank + 1) * rank_atoms]

        def _add_f16(a, b):
            """Packed fp16 ``a + b`` of two atoms -- the codec's own FP16 add."""
            return fx.Vector.from_elements(
                [_i32(_f16x2(a[i]) + _f16x2(b[i])) for i in range_constexpr(4)],
                fx.Int32,
            )

        def _lds_write_packet(slot, words, scale, is_leader):
            for (off, pred), word in zip(c.plane_slots(tid), words):
                if pred:
                    fx.memref_store(word, pack, (slot, off))
            if const_expr(c.has_scale):  # noqa: SIM102
                if is_leader:
                    fx.memref_store(
                        scale, pack, (slot, fx.Int32(c.scale_i32_off) + scale_slot)
                    )

        def _pack_reduce_scatter(atoms):
            """Quantize each destination's slice of this tile into LDS.

            *atoms* is this thread's share of the whole tile, as loaded by
            ``_load_tile_atoms``: always ``ATOMS`` (8) 16 B atoms. Destination *d*
            owns ``atoms[d * rank_atoms : (d+1) * rank_atoms]``. Those packets
            are later NT-stored into *d*'s reduce-scatter inbox. Our own
            slice is never packed: it stays in registers.
            """
            for j, dest in enumerate(push_peers):
                for k in range_constexpr(rank_atoms):
                    words, scale, is_leader = _codec_quant(
                        c, atoms[dest * rank_atoms + k], lane, tid
                    )
                    _lds_write_packet(
                        fx.Int32(j * rank_atoms + k), words, scale, is_leader
                    )

        def _pack_all_gather(accs):
            """Quantize the reduced slice and replicate it for every peer.

            After reduce-scatter this rank holds ``rank_atoms`` reduced
            atoms. Copy the same packets into every destination slot so the
            NT fanout can push them into every peer's all-gather inbox, and
            return our own chunk decoded from those same packets.
            """
            own = []
            for k in range_constexpr(rank_atoms):
                words, scale, is_leader = _codec_quant(c, accs[k], lane, tid)
                for j in range_constexpr(n_push):
                    _lds_write_packet(
                        fx.Int32(j * rank_atoms + k), words, scale, is_leader
                    )
                # The same scale arithmetic as a peer's decode of this packet,
                # so every rank writes identical bits.
                own.append(
                    _codec_dequant(
                        c,
                        words,
                        _ag_scale(_scale_from_word(c, scale, pair_in_slot)),
                        tid,
                    )
                )
            return own

        def _fanout_nt(phase, inbox_src, sub):
            """NT-store one rank-tile from LDS to every destination's inbox.

            Lockstep stripes of up to 8 sectors cover the rank-tile: at the
            default block INT4 is 8+8+2 (16 nibble sectors then the 2-sector
            scale tail), fp16 is eight full stripes. ``sector_base`` is the first
            sector of each stripe.

            One quad per (destination, sector) of a stripe; leftover quads sit
            idle. Which axis runs fastest across consecutive quads is a fabric
            question.
                - "sector": consecutive quads target consecutive peers of
                  one sector, so a single store instruction hits every GPU
                  -- ideal on xGMI, whose native packet is exactly the 64 B
                  a quad writes.
                - "peer": consecutive quads walk the sectors of one peer,
                  giving each destination a ``64 * width`` B contiguous run
                  -- ideal on PCIe.
            """
            for k in range_constexpr(rank_atoms):
                for sector_base, width in stripes:
                    n_quads = fx.Int32(n_push * width)
                    safe = (quad_id < n_quads).select(quad_id, fx.Int32(0))
                    if const_expr(sector_fastest):
                        # sector fastest
                        j = safe % fx.Int32(n_push)
                        sector_in_stripe = safe // fx.Int32(n_push)
                    else:
                        # peer fastest
                        j = safe // fx.Int32(width)
                        sector_in_stripe = safe % fx.Int32(width)
                    sector = fx.Int32(sector_base) + sector_in_stripe
                    if quad_id < n_quads:
                        vec_idx = fx.get_scalar(
                            fx.crd2idx((sector, lane_in_quad), nt_own_layout)
                        )
                        pack_row = j
                        wire_idx = vec_idx
                        if const_expr(rank_atoms != 1):
                            pack_row = j * fx.Int32(rank_atoms) + fx.Int32(k)
                            wire_idx = vec_idx + fx.Int32(k * c.rank_tile_i32)
                        # 4xi32 NT vector cannot go through the i32 pack view.
                        v4 = fx.ptr_load(
                            smem_ptr + _pack_off(pack_row, vec_idx),
                            result_type=fx.Vector.make_type(4, fx.Int32),
                        )
                        byte_off = _i32_to_bytes(
                            _sub_tile_i32(phase, inbox_src, sub) + wire_idx
                        )
                        _store_v4i32_peer(_push_base(j) + byte_off, v4, payload_policy)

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

        def _recv_quantized(phase, src, sub, k=0):
            base = _sub_tile_i32(phase, src, sub)
            if const_expr(k):
                base = base + fx.Int32(k * c.rank_tile_i32)

            def _get(off):
                return _buffer_load(inbox, base + off, 1, fx.Int32, recv_policy)[0]

            words, word = _codec_load(c, _get, tid, scale_slot)
            return words, _scale_from_word(c, word, pair_in_slot)

        def _reduce_scattered(sub, own):
            """Dequant-accumulate every peer's reduce-scatter packet for *sub*,
            and *own*, our share from registers, in rank order."""
            accs = [None] * rank_atoms
            for src in range_constexpr(world_size):
                for k in range_constexpr(rank_atoms):
                    if const_expr(src == self_rank):
                        if const_expr(accs[k] is None):
                            accs[k] = own[k]
                        else:
                            accs[k] = _add_f16(own[k], accs[k])
                    else:
                        words, scale = _recv_quantized(
                            PHASE_REDUCE_SCATTER, fx.Int32(src), sub, k
                        )
                        if const_expr(accs[k] is None):
                            accs[k] = _codec_dequant(c, words, scale, tid)
                        else:
                            accs[k] = _codec_dequant(c, words, scale, tid, accs[k])
            return accs

        def _recv_ag_atom(sub, own, j):
            """Atom *j* of the all-gathered tile, as ``_recv_all_gather`` builds
            it: our own chunk from *own*, a peer's dequantized from its packet."""
            src = j // rank_atoms
            k = j % rank_atoms
            if const_expr(src == self_rank):
                return own[k]
            words, scale = _recv_quantized(PHASE_ALL_GATHER, fx.Int32(src), sub, k)
            return _codec_dequant(c, words, _ag_scale(scale), tid)

        def _recv_all_gather(sub, own):
            """Dequantize every peer's all-gather packet back into full-tile atoms.

            Our own chunk is *own*, with ``None`` for atoms stored already.
            Both are already multiplied back by the divisor, which is folded
            into each packet's group scale.
            """
            gathered = []
            for src in range_constexpr(world_size):
                for k in range_constexpr(rank_atoms):
                    if const_expr(src == self_rank):
                        gathered.append(own[k])
                    else:
                        words, scale = _recv_quantized(
                            PHASE_ALL_GATHER, fx.Int32(src), sub, k
                        )
                        gathered.append(_codec_dequant(c, words, _ag_scale(scale), tid))
            return gathered

        # ST>1 carries nothing in registers between the three super-tile
        # loops; these move our own share and reduced chunk instead.
        def _load_own_share(tile, k):
            """Our reduce-scatter share of *tile*, reloaded from the input."""
            return _load_atom(tile, self_rank * rank_atoms + k)

        def _unstash_own_chunk(tile):
            """The own slot for ``_recv_all_gather`` in the third loop: what
            ``_stash_own`` parked, or ``None`` per atom where that store was
            already final."""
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
        color = _load_color()

        def _rs_publish(tile, rs_color):
            """``rs_ahead``: load *tile*, pack and push its reduce-scatter
            packets and publish *rs_color*. Nothing escapes: the own share is
            reloaded from the input after the wait."""
            atoms = _load_tile_atoms(tile)
            _pack_reduce_scatter(atoms)
            gpu.barrier()
            _fanout_nt(PHASE_REDUCE_SCATTER, rank, fx.Int32(0))
            _publish(PHASE_REDUCE_SCATTER, rank, rs_color)

        def _slot_i32(phase, b, src, sub):
            """``_sub_tile_i32`` for workgroup slot *b* instead of ``bid``."""
            slot = fx.get_scalar(
                fx.crd2idx((fx.Int32(phase), b, src, sub), wire_slot_layout)
            )
            return fx.Int32(flags_i32) + slot

        def _ack_addr(b):
            """Our own inbox's never-published self slot of WG *b* (reduce-scatter
            phase, src = us): the helper's start acknowledgement."""
            elem = _slot_i32(
                PHASE_REDUCE_SCATTER, b, fx.Int32(self_rank), fx.Int32(0)
            ) + fx.Int32(release_i32_off)
            return self_inbox + _i32_to_bytes(elem)

        def _recv_ag_b(b, src):
            """Peer *src*'s all-gather atom of WG slot *b*, dequantized."""
            base = _slot_i32(PHASE_ALL_GATHER, b, fx.Int32(src), fx.Int32(0))

            def _get(off):
                return _buffer_load(inbox, base + off, 1, fx.Int32, recv_policy)[0]

            words, word = _codec_load(c, _get, tid, scale_slot)
            scale = _scale_from_word(c, word, pair_in_slot)
            return _codec_dequant(c, words, _ag_scale(scale), tid)

        def _helper_rows(b, tile, c0, rows, rd_addr=None):
            """A helper WG's share of tile *b*: wait for *rows*' source ranks'
            all-gather flags at colour *c0*, dequantize their packets, run the
            epilogue on those rows."""
            if const_expr(helper_pf):
                _prefetch_rows(tile, rows)
            if tid < fx.Int32(len(rows)):
                src = fx.Int32(rows[0])
                for k in range_constexpr(1, len(rows)):
                    src = (tid == fx.Int32(k)).select(fx.Int32(rows[k]), src)
                elem = _slot_i32(PHASE_ALL_GATHER, b, src, fx.Int32(0)) + fx.Int32(
                    release_i32_off
                )
                _wait_flag(self_inbox + _i32_to_bytes(elem), c0)
            gpu.barrier()
            _acquire_inbox(acquire_scope)
            gathered = [None] * ATOMS
            for r in rows:
                gathered[r] = _recv_ag_b(b, r)
            if const_expr(rd_addr is not None):
                # help_pair: our packets are in registers; the main WG may now
                # publish its next reduce-scatter (after which peers reuse
                # this all-gather slot)
                rocdl.s_waitcnt(vmcnt=0)
                gpu.barrier()
                if tid == 0:
                    _store_flag_peer(rd_addr, c0, flag_policy)
            # helper_pf: these rows were scored before the wait
            _finish_tile(tile, gathered, tuple(rows) if helper_pf else None, rows)

        if const_expr(super_tile == 1 and help_pair):
            # Main b < n_blocks/2 runs the ST=1 mesh over tiles b + i*n_main and
            # PAIR_KEEP of each; helper n_main + b runs PAIR_GIVE of the same
            # tiles in the same order, colour c0 + i. Per tile the helper stores
            # "packets read" (word 1 of b's self slot) and the main waits for it
            # before publishing the next tile's reduce-scatter, since peers
            # overwrite this all-gather slot only after that publish. The start
            # ack (word 0) orders the helper's colour read before the main's
            # final colour store, as in ``help_bal``.
            n_main = n_blocks // fx.Int32(2)
            if bid < n_main:
                c_start = color
                main_tiles = (num_tiles - bid + n_main - fx.Int32(1)) // n_main
                rd_addr = _ack_addr(bid) + fx.Int64(FLAG_I32_PER_LANE * 4)
                last = color
                for i in range(fx.Int32(0), main_tiles, fx.Int32(1)):
                    tile = bid + i * n_main
                    atoms = _load_tile_atoms(tile)
                    _pack_reduce_scatter(atoms)
                    gpu.barrier()
                    _fanout_nt(PHASE_REDUCE_SCATTER, rank, fx.Int32(0))
                    if i > fx.Int32(0):  # noqa: SIM102
                        if tid == 0:
                            _wait_flag(rd_addr, last)
                    _publish(PHASE_REDUCE_SCATTER, rank, color)
                    _wait_release(PHASE_REDUCE_SCATTER, color)
                    acc = _reduce_scattered(fx.Int32(0), _own_atoms(atoms))
                    own_ag = _pack_all_gather(acc)
                    gpu.barrier()
                    _fanout_nt(PHASE_ALL_GATHER, rank, fx.Int32(0))
                    _publish(PHASE_ALL_GATHER, rank, color)
                    _wait_release(PHASE_ALL_GATHER, color)
                    gathered = _recv_all_gather(fx.Int32(0), own_ag)
                    _finish_tile(tile, gathered, None, PAIR_KEEP)
                    last = color
                    color = color + fx.Int32(1)
                    if color == fx.Int32(0):  # 0 is unset sentinel
                        color = fx.Int32(1)
                if tid == 0:
                    _wait_flag(_ack_addr(bid), c_start)
                    _store_color(color)
            else:
                b = bid - n_main
                hc = _color_io(colors_ptr, b)[0]()
                if tid == 0:
                    _store_flag_peer(_ack_addr(b), hc, flag_policy)
                rd = _ack_addr(b) + fx.Int64(FLAG_I32_PER_LANE * 4)
                h_tiles = (num_tiles - b + n_main - fx.Int32(1)) // n_main
                for i in range(fx.Int32(0), h_tiles, fx.Int32(1)):
                    _helper_rows(b, b + i * n_main, hc, PAIR_GIVE, rd)
                    hc = hc + fx.Int32(1)
                    if hc == fx.Int32(0):
                        hc = fx.Int32(1)
        elif const_expr(super_tile == 1 and help_bal):
            # A launch of num_tiles + ceil(num_tiles / S) workgroups (host: only
            # when it fits the grid) gives every tile b its main WG b and helper
            # num_tiles + b // S, which serves mains b // S * S .. + S-1 in
            # order: per main it reads colour[b], acks it into word 0 of our
            # own inbox's never-published self slot of b, waits on the
            # all-gather flags of BAL_GIVE's sources and runs those rows. Main
            # runs the mesh and BAL_KEEP (its own row among them) and waits for
            # the ack before its colour store. Any other launch is plain ST=1.
            helper_mode = n_blocks > num_tiles
            n_main = helper_mode.select(num_tiles, n_blocks)
            if bid < n_main:
                c_start = color
                main_tiles = (num_tiles - bid + n_main - fx.Int32(1)) // n_main
                for i in range(fx.Int32(0), main_tiles, fx.Int32(1)):
                    tile = bid + i * n_main
                    atoms = _load_tile_atoms(tile)
                    _pack_reduce_scatter(atoms)
                    gpu.barrier()
                    _fanout_nt(PHASE_REDUCE_SCATTER, rank, fx.Int32(0))
                    _publish(PHASE_REDUCE_SCATTER, rank, color)
                    _wait_release(PHASE_REDUCE_SCATTER, color)
                    acc = _reduce_scattered(fx.Int32(0), _own_atoms(atoms))
                    own_ag = _pack_all_gather(acc)
                    gpu.barrier()
                    _fanout_nt(PHASE_ALL_GATHER, rank, fx.Int32(0))
                    _publish(PHASE_ALL_GATHER, rank, color)
                    _wait_release(PHASE_ALL_GATHER, color)
                    gathered = _recv_all_gather(fx.Int32(0), own_ag)
                    _finish_tile(tile, gathered, None, BAL_KEEP)
                    if not helper_mode:
                        _finish_tile(tile, gathered, None, BAL_GIVE)
                    color = color + fx.Int32(1)
                    if color == fx.Int32(0):  # 0 is unset sentinel
                        color = fx.Int32(1)
                if tid == 0:
                    if helper_mode:
                        _wait_flag(_ack_addr(bid), c_start)
                    _store_color(color)
            else:
                h = bid - n_main
                for sidx in range_constexpr(bal_s):
                    b = h * fx.Int32(bal_s) + fx.Int32(sidx)
                    if b < num_tiles:
                        c0 = _color_io(colors_ptr, b)[0]()
                        if tid == 0:
                            _store_flag_peer(_ack_addr(b), c0, flag_policy)
                        _helper_rows(b, b, c0, BAL_GIVE)
        elif const_expr(super_tile == 1 and helpers):
            # A launch of (n_help + 1) * num_tiles workgroups (host: only when
            # that fits the grid, so every block is resident) gives each tile
            # b < num_tiles its main WG b plus n_help helpers num_tiles*j + b,
            # j = 1..n_help. Main runs the mesh as at ST=1 and the epilogue of
            # row group 0 (its own row among them); helper j waits on the same
            # inbox's all-gather flags of group j's source ranks and runs those
            # rows. Each helper reads colour[b] before the main WG can store
            # the next one: it acks that colour into word j-1 of our own
            # inbox's never-published self slot, and the main WG waits for all
            # acks before its colour store. Colours only grow, so a stale ack
            # never matches. Any other launch (n_blocks <= num_tiles) is the
            # plain ST=1 schedule over all rows.
            helper_mode = n_blocks >= num_tiles * fx.Int32(n_help + 1)
            n_main = helper_mode.select(num_tiles, n_blocks)
            if bid < n_main:
                c_start = color
                main_tiles = (num_tiles - bid + n_main - fx.Int32(1)) // n_main
                for i in range(fx.Int32(0), main_tiles, fx.Int32(1)):
                    tile = bid + i * n_main
                    atoms = _load_tile_atoms(tile)
                    _pack_reduce_scatter(atoms)
                    gpu.barrier()
                    _fanout_nt(PHASE_REDUCE_SCATTER, rank, fx.Int32(0))
                    _publish(PHASE_REDUCE_SCATTER, rank, color)
                    _wait_release(PHASE_REDUCE_SCATTER, color)
                    acc = _reduce_scattered(fx.Int32(0), _own_atoms(atoms))
                    own_ag = _pack_all_gather(acc)
                    gpu.barrier()
                    _fanout_nt(PHASE_ALL_GATHER, rank, fx.Int32(0))
                    _publish(PHASE_ALL_GATHER, rank, color)
                    _wait_release(PHASE_ALL_GATHER, color)
                    gathered = _recv_all_gather(fx.Int32(0), own_ag)
                    _finish_tile(tile, gathered, None, ROW_GROUPS[0])
                    if not helper_mode:
                        _finish_tile(tile, gathered, None, REST_ROWS)
                    color = color + fx.Int32(1)
                    if color == fx.Int32(0):  # 0 is unset sentinel
                        color = fx.Int32(1)
                if tid == 0:
                    if helper_mode:
                        for j in range_constexpr(n_help):
                            _wait_flag(
                                _ack_addr(bid) + fx.Int64(j * FLAG_I32_PER_LANE * 4),
                                c_start,
                            )
                    _store_color(color)
            else:
                h = bid - n_main
                jm1 = h // num_tiles
                b = h - jm1 * num_tiles
                c0 = _color_io(colors_ptr, b)[0]()
                if tid == 0:
                    _store_flag_peer(
                        _ack_addr(b) + fx.Int64(jm1 * fx.Int32(FLAG_I32_PER_LANE * 4)),
                        c0,
                        flag_policy,
                    )
                for g in range_constexpr(1, n_help + 1):
                    if jm1 == fx.Int32(g - 1):
                        _helper_rows(b, b, c0, ROW_GROUPS[g])
        elif const_expr(super_tile == 1 and rs_ahead):
            # Tile i+1's reduce-scatter goes out before tile i's epilogue, so
            # its xGMI traffic and the peers' flag latency overlap the bank
            # read instead of following it. Safe slot reuse: our RS(i+1)
            # payload lands after every peer published AG(i), i.e. after each
            # finished reading RS(i); our AG(i+1) lands after every peer
            # published RS(i+1), which each does only after its AG(i) reads
            # are back in registers (no lazy_ag). Colours stay monotonic.
            if bid < num_tiles:
                _rs_publish(bid, color)
            for i in range(fx.Int32(0), n_block_tiles, fx.Int32(1)):
                tile = bid + i * n_blocks
                own = [_load_own_share(tile, k) for k in range_constexpr(rank_atoms)]
                _wait_release(PHASE_REDUCE_SCATTER, color)
                acc = _reduce_scattered(fx.Int32(0), own)

                own_ag = _pack_all_gather(acc)
                gpu.barrier()
                _fanout_nt(PHASE_ALL_GATHER, rank, fx.Int32(0))
                _publish(PHASE_ALL_GATHER, rank, color)
                if const_expr(_overlap_wait is not None):
                    _overlap_wait(tile, PHASE_ALL_GATHER)

                _wait_release(PHASE_ALL_GATHER, color)
                gathered = _recv_all_gather(fx.Int32(0), own_ag)

                nxt = color + fx.Int32(1)
                if nxt == fx.Int32(0):  # 0 is unset sentinel
                    nxt = fx.Int32(1)
                if i + fx.Int32(1) < n_block_tiles:
                    _rs_publish(tile + n_blocks, nxt)
                _finish_tile(tile, gathered, None)
                color = nxt
        elif const_expr(super_tile == 1):
            for i in range(fx.Int32(0), n_block_tiles, fx.Int32(1)):
                tile = bid + i * n_blocks
                atoms = _load_tile_atoms(tile)
                pre = _prefetch(tile)
                _pack_reduce_scatter(atoms)
                gpu.barrier()
                _fanout_nt(PHASE_REDUCE_SCATTER, rank, fx.Int32(0))
                _publish(PHASE_REDUCE_SCATTER, rank, color)
                if const_expr(_overlap_wait is not None):
                    _overlap_wait(tile, PHASE_REDUCE_SCATTER)

                _wait_release(PHASE_REDUCE_SCATTER, color)
                # ST=1 keeps the whole tile in registers across the wait, so
                # our share is simply read back out of it.
                acc = _reduce_scattered(fx.Int32(0), _own_atoms(atoms))

                own_ag = _pack_all_gather(acc)
                gpu.barrier()
                _fanout_nt(PHASE_ALL_GATHER, rank, fx.Int32(0))
                _publish(PHASE_ALL_GATHER, rank, color)
                if const_expr(_overlap_wait is not None):
                    _overlap_wait(tile, PHASE_ALL_GATHER)

                _wait_release(PHASE_ALL_GATHER, color)
                if const_expr(lazy_ag):
                    # The slot stays ours until our next reduce-scatter
                    # publish: a peer reuses it only after that, so reading it
                    # row by row inside the epilogue is safe.
                    gathered = _LazyAtoms(_recv_ag_atom, fx.Int32(0), own_ag)
                else:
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
                    _pack_reduce_scatter(atoms)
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
                    own_rs = [
                        _load_own_share(tile, k) for k in range_constexpr(rank_atoms)
                    ]
                    acc = _reduce_scattered(s, own_rs)
                    own_ag = _pack_all_gather(acc)
                    for k in range_constexpr(rank_atoms):
                        _stash_own(tile, self_rank * rank_atoms + k, own_ag[k])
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
        if const_expr(  # noqa: SIM102
            not (super_tile == 1 and (helpers or help_bal or help_pair))
        ):
            # (the helpers build stores the main WGs' colours itself)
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
    tag += f"_{inbox_memory}_{codec}_b{block}" + epilogue.tag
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
        "data_bytes": PHASES * grid * world_size * wire_tile_bytes,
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
        "grid": grid,
        "block": block,
        "rank": self_rank,
        "device_colors": True,
        **epilogue.spec(),
    }
