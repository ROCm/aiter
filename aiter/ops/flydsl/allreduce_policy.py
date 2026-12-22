# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Every tuned decision of the FlyDSL all-reduce: which kernel runs a payload,
and in which configuration.

**Kernels**

* **one-shot** (``OneShotAllReduce``) -- one round, no grid-wide barrier, wire
  volume ``(N-1)*S``. Exact: fp32 accumulate, one bf16 rounding.
* **mesh** (``FlyQuickAllReduce(algorithm="mesh")``) -- two-shot, fanout to all
  ``N-1`` peers twice, wire volume ``2(N-1)/N*S``, INT4 on the wire by default
  (INT5, INT6 or FP16 when pinned).
* **ring** (``FlyQuickAllReduce(algorithm="ring")``) -- two-shot, ``2(N-1)``
  hops, same wire volume as the mesh, traded for per-destination locality.

The decisions come in two levels.

**Level 1: which algorithm**

``FAMILY_POLICIES`` has one ``FamilyPolicy`` per ``(arch, link,
world_size)``. A policy has one ``Window`` of payload sizes per algorithm
(``AllReduceAlgorithm``): ``min`` inclusive, ``max`` exclusive, ``max=None``
for no upper limit. A missing or empty window disables the algorithm, and a
payload in no window goes to other Aiter all-reduce implementations.
On the payload axis, a policy reads::

    quantized (AITER_QUICK_REDUCE_QUANTIZATION=INT4):
      0 --- oneshot ---)    (gap)    [--- mesh ---)[--- ring --->

    exact (quick reduce off):
      0 --- oneshot ---)    cross_device_reduce / RCCL --->

The one-shot window may overlap the mesh and the ring windows:
``QuickAllReduce`` runs before ``CustomAllreduce``, and with quantization on,
the mesh and the ring take their payloads first.

A row may also give the hierarchical schedule a window (``hier``). It applies
only on a host whose ranks split into two uniform groups.

``resolve_family_policy`` gives the policy for a given rank: the table row for the
host's arch and link, with the ``AITER_FLY_AR_<ALG>_{MIN,MAX}_BYTES``
overrides applied.

**Level 2: which configuration**

Each algorithm has a tuning ladder per ``(arch, link, world_size)``:
``ONESHOT_LADDER``, ``MESH_ST_LADDER``, ``RING_ST_LADDER`` and
``HIER_ST_LADDER``. A ladder is a
tuple of rungs in ascending ``min_bytes`` order, and a payload runs on the last
rung whose ``min_bytes`` is at most its size (``select_rung``). The host builds
one engine per rung. A hierarchical rung (``HierRung``) also picks the schedule
of its two local laps, the mesh or the ring.

**Fused all-reduce + RMSNorm**

The fused tables (``FUSED_FAMILY_POLICIES``, ``fused_allreduce_ladders.json``)
have the same two levels, keyed by the hidden width as well, and
``AITER_FLY_AR_FUSED_<ALG>_{MIN,MAX}_BYTES`` move their windows.

**Pull (fused, Gemma only)**

The exact bf16 ``pull`` schedule reads the ranks' CUDA-graph-registered inputs
in place (``pull_allreduce_rmsnorm``). It is not an ``AllReduceAlgorithm``: it
has no plain all-reduce and no quantized mode. Its window is
``FamilyPolicy.pull`` (``AITER_FLY_AR_FUSED_PULL_{MIN,MAX}_BYTES``, an empty
window or ``MAX_BYTES=0`` switches it off) and its ladder, per hidden width and
without a default, is ``FUSED_PULL_LADDER``: rungs of ``FusedPullRung`` that
name the kernel a payload runs. A width with no ladder is not served.
``AITER_FLY_AR_PULL`` is only a kill switch for building the engine.
"""

from __future__ import annotations

import dataclasses
import enum
import functools
import json
import logging
import os
import re
from dataclasses import dataclass

logger = logging.getLogger("aiter")

# Limits
# ======
#
# What the FlyDSL all-reduce kernels and their hosts support.

SUPPORTED_ARCHS = ("gfx942", "gfx950")
SUPPORTED_WORLDS = (2, 4, 8)
# Fabric between GPUs.
LINKS = ("pcie", "xgmi")
# Threads per workgroup that every kernel can build. The block sets the tile.
SUPPORTED_BLOCKS = (64, 128, 256, 512)
# The fused schedules size a workgroup to one token row instead, on any
# BLOCK_ALIGN multiple up to the hardware workgroup limit MAX_BLOCK.
BLOCK_ALIGN = 128
MAX_BLOCK = 1024
# Payload and buffer address alignment, in bytes: one 16 B store per lane.
PAYLOAD_ALIGN_BYTES = 16
# Largest payload, in bytes: the window of a buffer descriptor.
MAX_PAYLOAD_BYTES = 0xFFFFFFFF
# Largest payload a padded fused build may address, in bytes: the 31-bit
# byte-offset range. The host gates reject a padded fused payload above it.
PAD_MASK_MAX_BYTES = 0x7FFFFFFF

# Legal build values
# ------------------
#
# One-shot algorithm.
#
# Atoms per thread per tile. More atoms means a bigger tile, hence fewer blocks
# for a given payload, at the cost of coarser load balance on the last partial
# tile.
SUPPORTED_ATOMS = (1, 2, 4)

# Workgroups one fused token row is split over. 1 is one workgroup per row, the
# unsplit build. The rest are the counts that divide the shipped widths into
# whole waves: 7168 = 14 waves at atoms=1 gives {2, 7, 14}; 4096/8192 give the
# powers of two.
SUPPORTED_SPLITS = (1, 2, 4, 7, 8, 14, 16)

# Which axis of the (peer, atom) fanout runs fastest across consecutive stores.
#
# "peer": a thread pushes all its atoms to one destination before moving to the
# next, so a wave hands each destination a contiguous ``block * 16`` B run.
#
# "atom": consecutive stores walk the peers of one atom. On xGMI the native
# packet is 64 B and there is no per-destination run-length benefit to collect,
# so spreading across links sooner can start more of them in parallel.
FANOUT_ORDERS = ("peer", "atom")

# Mesh algorithm.
#
# Super-tile values the mesh accepts.
SUPER_TILES = (1, 8)

# The Lamport handshake has no publish to batch, so a super-tile there is only
# an overlap of several tiles' fanouts and polls, and 2 and 4 are worth trying.
LAMPORT_SUPER_TILES = (1, 2, 4, 8)


def mesh_super_tiles(handshake: str) -> tuple[int, ...]:
    """Super-tile values the mesh accepts on *handshake*."""
    return LAMPORT_SUPER_TILES if handshake == "lamport" else SUPER_TILES


# Wire formats the mesh can build.
MESH_CODECS = ("int4", "int5", "int6", "fp16")

# The pull schedule moves bf16 rows as they are: its one "wire format" is the
# identity, so it has no quantization to choose.
PULL_CODECS = ("bf16",)

# Ring algorithm.
#
# Super-tile values the ring accepts.
#
# The ring publishes 2(N-1) times per super-tile.
# On a cacheable inbox every publish is a full L2 writeback. Publishes per rank
# are ``num_tiles / ST * 2(N-1)``.
RING_SUPER_TILES = (1, 8, 16, 32)

# Wire formats accepted per lap.
#
# Both laps take the same set, but they are separate arguments because they are
# separate decisions: the reduce-scatter lap requantizes ``N-1`` times, while
# the all-gather lap forwards the bytes it received without touching them.
RS_CODECS = ("int4", "int6", "fp16")
AG_CODECS = ("int4", "int6", "fp16")

# Mesh and ring algorithms.
#
# How a receiver learns that a peer's packet has landed.
#
# "flag": the sender drains its payload stores, then writes a colour into a
# 64 B handshake sector; the receiver spins on the flag.
#
# "lamport": no flag. An unwritten inbox dword holds a sentinel, the sender
# keeps its packets off that value, and the receiver polls the packet words it
# reads until none is the sentinel, then re-arms them.
HANDSHAKES = ("flag", "lamport")

# Hierarchical algorithm. It runs the Lamport handshake only, on all three laps.
HIER_CODECS = ("int4", "int5", "int6", "fp16")
HIER_SUPER_TILES = (1, 8, 16, 32)
HIER_LOCAL_SCHEDULES = ("mesh", "ring")
# The default wire format of the hierarchical algorithm's exchange between the two
# groups.
HIER_X_CODEC = "int6"

# How the IPC inbox is allocated. ``"auto"`` resolves to one of the others. The
# wire protocol is identical in every mode; only the memory type changes.
INBOX_MEMORY_MODES = ("auto", "uncached", "finegrained")


# Mesh tuning knobs
# =================
#
# Default-off levers of the Lamport mesh kernel, which a search tunes per rung.
# Every default is what the kernel did before the knob existed: a rung with
# ``DEFAULT_MESH_KNOBS`` builds the same code, under the same symbol name.
#
#   stripe       "cap8": a rank-tile's sectors go out in stripes of at most 8
#                quads per destination. "full": as wide as the block's quads
#                allow, fewer and wider store instructions.
#   fanout       "policy": the inbox memory type's own quad order. "sector" /
#                "peer": force the axis that runs fastest across quads.
#   poll_sleep   ``s_sleep`` count in the Lamport spin loop (0 = none).
#   recv_order   "batch": all packets are polled together, then dequantized.
#                "per_source": poll and dequantize one source at a time, so the
#                dequant of early sources overlaps the arrival of later ones.
#   lds_bufs     2: the reduce-scatter and all-gather packs stage in separate
#                LDS buffers, which drops one workgroup join per pack.
#   prio         ``s_setprio`` level raised around the fanout and the poll.
#   atoms        16 B atoms a thread carries per tile (8: the kernel as it was).
#                4 halves a wave's serial work (load, pack, reduce, decode) and
#                the tile, so a payload spreads over twice the waves. Unlike the
#                other knobs it moves the reduce-scatter ownership boundaries
#                (``block * atoms / world_size * 16 B`` per rank): it is
#                bit-identical to the default only together with twice the
#                block (``block=256, atoms=4`` reduces as ``block=128`` does).
#   one_tile     1: a straight-line build for payloads whose tiles all fit the
#                grid, one tile per workgroup. Without the tile loop there is
#                no zero-trip branch for the compiler to sink loads behind: the
#                kernel arguments load in one batch and the tile's input loads
#                are issued first, ahead of the colour load and the setup.
#                Bit-identical. The host checks that every payload of such a
#                rung has at most ``grid`` tiles (``FlyQuickAllReduce``), so a
#                ladder must end in rungs without it. Needs super_tile=1.
#   stagger      Spread the reduce-scatter pushes of a launch over
#                ``8 * stagger`` ``s_sleep 1`` (about 0.19 us a unit) in block
#                order: workgroup ``b`` of ``n`` sleeps ``b / n`` of that
#                before its push (0: none). With the pushes issued at about the
#                rate the links carry them, a block's packets do not queue
#                behind the whole launch's, so an early block's reduce-scatter
#                completes early and its all-gather overlaps the later blocks'
#                reduce-scatter. It pays while the spread is of the order of a
#                lap's wire time (160-384 rows of 5120 at TP4); a backlog is
#                served in no particular order, so it does little for payloads
#                whose lap is much longer. Bit-identical: it only delays a
#                push. Needs one_tile=1.
#   rs_stream    1: the reduce-scatter goes out one destination at a time, each
#                packet as soon as it is packed, instead of all destinations
#                after the whole pack. The order of the destinations rotates
#                with the block index, so at every step each link gets a third
#                of the blocks' packets (TP4) and carries them while the waves
#                pack the next ones. Bit-identical. Needs one_tile=1.
MESH_KNOB_VALUES = {
    "stripe": ("cap8", "full"),
    "fanout": ("policy", "sector", "peer"),
    "poll_sleep": (0, 1, 2),
    "recv_order": ("batch", "per_source"),
    "lds_bufs": (1, 2),
    "prio": (0, 1, 2),
    "atoms": (8, 4),
    "one_tile": (0, 1),
    "stagger": tuple(range(65)),
    "rs_stream": (0, 1),
}
# Short key and value spellings of ``MeshKnobs.tag``.
_KNOB_TAG_KEY = {
    "stripe": "stripe",
    "fanout": "fan",
    "poll_sleep": "slp",
    "recv_order": "ord",
    "lds_bufs": "lds",
    "prio": "prio",
    "atoms": "atoms",
    "one_tile": "one",
    "stagger": "stg",
    "rs_stream": "rss",
}
_KNOB_TAG_VALUE = {"per_source": "src"}


@dataclass(frozen=True)
class MeshKnobs:
    """Tuning knobs of the Lamport mesh kernel; see ``MESH_KNOB_VALUES``.

    ``str(knobs)`` is the ``"key=value;key=value"`` form of the non-default
    fields (``""`` at the defaults), and ``MeshKnobs.parse`` reads it back.
    ``tag()`` is the symbol-name suffix, ``""`` at the defaults.
    """

    stripe: str = "cap8"
    fanout: str = "policy"
    poll_sleep: int = 0
    recv_order: str = "batch"
    lds_bufs: int = 1
    prio: int = 0
    atoms: int = 8
    one_tile: int = 0
    stagger: int = 0
    rs_stream: int = 0

    def __post_init__(self) -> None:
        for f in dataclasses.fields(self):
            value = getattr(self, f.name)
            legal = MESH_KNOB_VALUES[f.name]
            # bool is an int: ``lds_bufs=True`` is not a legal spelling.
            if isinstance(value, bool) or value not in legal:
                raise ValueError(
                    f"mesh knob {f.name}: must be one of {legal}, got {value!r}"
                )

    def is_default(self) -> bool:
        return self == DEFAULT_MESH_KNOBS

    def _non_default(self) -> list[tuple[str, object]]:
        return [
            (f.name, getattr(self, f.name))
            for f in dataclasses.fields(self)
            if getattr(self, f.name) != f.default
        ]

    def tag(self) -> str:
        """Symbol-name suffix: ``""`` at the defaults, else ``_k<key><value>``
        per non-default field, in field order (``_kstripefull_klds2``)."""
        return "".join(
            f"_k{_KNOB_TAG_KEY[k]}{_KNOB_TAG_VALUE.get(v, v)}"
            for k, v in self._non_default()
        )

    def __str__(self) -> str:
        return ";".join(f"{k}={v}" for k, v in self._non_default())

    @classmethod
    def parse(cls, text) -> MeshKnobs:
        """``"stripe=full;lds_bufs=2"`` -> ``MeshKnobs``. ``""`` / ``None`` are
        the defaults; a ``MeshKnobs`` passes through. An unknown key, a value
        out of range or a repeated key raises."""
        if isinstance(text, cls):
            return text
        if text is None or not str(text).strip():
            return DEFAULT_MESH_KNOBS
        values: dict = {}
        for part in str(text).split(";"):
            part = part.strip()
            if not part:
                continue
            key, sep, raw = part.partition("=")
            key, raw = key.strip(), raw.strip()
            if not sep or key not in MESH_KNOB_VALUES:
                raise ValueError(
                    f"mesh knob {part!r}: expected key=value with key in "
                    f"{tuple(MESH_KNOB_VALUES)}"
                )
            if key in values:
                raise ValueError(f"mesh knob {key} given twice in {text!r}")
            legal = MESH_KNOB_VALUES[key]
            if isinstance(legal[0], int):
                try:
                    raw = int(raw)
                except ValueError:
                    raise ValueError(
                        f"mesh knob {key}: must be one of {legal}, got {raw!r}"
                    ) from None
            values[key] = raw
        return cls(**values)

    def check(self, *, handshake: str, super_tile: int, where: str = "knobs") -> None:
        """Reject a combination the kernel cannot build. The defaults pass on
        every rung."""
        if self.is_default():
            return
        if handshake != "lamport":
            raise ValueError(
                f"{where}: mesh knobs ({self}) need handshake='lamport', got "
                f"{handshake!r}"
            )
        if self.stagger and not self.one_tile:
            raise ValueError(f"{where}: stagger needs one_tile=1")
        if self.rs_stream and not self.one_tile:
            raise ValueError(f"{where}: rs_stream=1 needs one_tile=1")
        if self.one_tile and super_tile != 1:
            raise ValueError(
                f"{where}: one_tile=1 needs super_tile=1, got {super_tile}"
            )


DEFAULT_MESH_KNOBS = MeshKnobs()

# Defaults
# ========

# Mesh and ring algorithms.
#
# Floor on the block count of the mesh and the ring when they batch publishes
# into super-tiles. Shrinking the grid trades parallelism for fewer release fences,
# which is only a good trade once there are enough fences to matter.
MIN_BATCH_BLOCKS = 32

# World size from which the ring's reduce-scatter lap defaults to INT6, to
# clear the 18 dB SQNR floor the schedules are held to. The ring requantizes
# the running partial at every hop, and the partial's extremum grows with the
# contributions folded in, so unlike the mesh its error grows with N. With the
# E5M2 group scale an all-INT4 ring reaches 17.9 dB at TP4 (E4M3: 18.3), under
# the floor, so INT6 starts at TP4. On PCIe that is up to 26/18 of the
# reduce-scatter bytes at TP4; a precision-preserving scale (per-slice
# E4M3/E5M2) would let it move back to TP8.
RS_INT6_MIN_WORLD = 4

# The codecs each two-shot algorithm can build, per lap, as ``(rs, ag)``.
_TWO_SHOT_CODECS = {
    "mesh": (MESH_CODECS, MESH_CODECS),
    "ring": (RS_CODECS, AG_CODECS),
    "hier": (HIER_CODECS, HIER_CODECS),
    "pull": (PULL_CODECS, PULL_CODECS),
}


def default_codecs(algorithm: str, world_size: int) -> tuple[str, str]:
    """The ``(rs_codec, ag_codec)`` of a two-shot *algorithm* at *world_size*.

    Only the ring moves its reduce-scatter lap to INT6 (``RS_INT6_MIN_WORLD``).
    The mesh stays on INT4 at every world size; its INT5 and INT6 are opt-in.
    """
    rs_codecs, ag_codecs = _TWO_SHOT_CODECS[algorithm]
    ring_int6 = algorithm == "ring" and int(world_size) >= RS_INT6_MIN_WORLD
    rs = "int6" if ring_int6 else "int4"
    ag = "int4"
    return (
        rs if rs in rs_codecs else rs_codecs[0],
        ag if ag in ag_codecs else ag_codecs[0],
    )


def default_inbox_memory(world_size: int, link: str) -> str:
    """The memory type that ``inbox_memory="auto"`` resolves to.

    ``uncached`` on xGMI and ``finegrained`` on PCIe, except at TP2, where it
    is ``uncached`` on PCIe too.
    """
    if int(world_size) == 2 or link == "xgmi":
        return "uncached"
    return "finegrained"


def quantized_floor(
    *, world_size: int, link: str, arch: str | None = None, fused: bool = False
) -> int:
    """The default ``min_bytes`` of a mesh or ring host: the smallest payload
    the policy routes to the mesh or the ring, which is where the quantized
    windows start. 0 when the policy routes no payload to either.

    Below the quantized windows the policy runs an exact all-reduce: the
    quantized wire would cost accuracy for time that a smaller message does not
    save.
    """
    resolve = resolve_fused_policy if fused else resolve_family_policy
    policy = resolve(world_size=world_size, arch=arch, link=link)
    mins = [
        w.min
        for alg in (AllReduceAlgorithm.TwoShotMesh, AllReduceAlgorithm.TwoShotRing)
        if (w := policy.window(alg, quantized=True)) is not None
    ]
    return min(mins, default=0)


# Rung records
# ============
#
# A ladder is a tuple of rungs in ascending ``min_bytes`` order, and the first
# rung has ``min_bytes == 0``. The host builds one engine per distinct rung
# and, at launch, runs a payload on the last rung whose ``min_bytes`` is at
# most the payload size.


@dataclass(frozen=True)
class OneShotRung:
    """The one-shot kernel configuration for payloads of at least ``min_bytes``.

    ``atoms`` and ``block`` both scale the tile, and their product sets the
    block count. In addition, ``block`` also changes the workgroup size, and ``atoms``
    also changes how many stores one thread has in flight. ``grid_cap`` bounds
    the block count. ``fanout``selects the order of the stores to the peers.
    """

    min_bytes: int
    atoms: int
    grid_cap: int
    fanout: str
    block: int

    @property
    def cfg(self) -> tuple[int, int, str, int]:
        """The engine key: every field except ``min_bytes``."""
        return (self.atoms, self.grid_cap, self.fanout, self.block)


@dataclass(frozen=True)
class TwoShotRung:
    """The mesh or ring kernel configuration for payloads of at least
    ``min_bytes``.

    ``super_tile`` is the number of tiles a block publishes at once, and
    ``block`` sets the tile. ``grid_cap`` bounds the block count, and with
    ``super_tile`` it sets the size of the IPC inbox. ``handshake`` is one of
    ``HANDSHAKES``; every rung of one ladder names the same one, because one
    ``FlyQuickAllReduce`` runs one handshake. ``knobs`` are the Lamport mesh
    tuning knobs (``MeshKnobs``); the defaults leave the kernel as it was, and
    the ring takes only the defaults.
    """

    min_bytes: int
    super_tile: int
    grid_cap: int
    block: int
    handshake: str = "flag"
    knobs: MeshKnobs = DEFAULT_MESH_KNOBS

    def __post_init__(self) -> None:
        self.knobs.check(
            handshake=self.handshake,
            super_tile=self.super_tile,
            where="TwoShotRung.knobs",
        )

    @property
    def engine_key(self) -> tuple:
        """The host's engine key, ``(super_tile, block, knobs)``: rungs that
        share it share one engine, at the first such rung's ``grid_cap``."""
        return (self.super_tile, self.block, self.knobs)


@dataclass(frozen=True)
class HierRung(TwoShotRung):
    """A hierarchical rung: a ``TwoShotRung`` plus the schedule of the local
    all-gather inside a group, ``local_ag``, ``"mesh"`` or ``"ring"``. The
    local reduce-scatter is always a mesh.

    The choice follows the TP``G`` policy of the same platform: the mesh's one
    hop wins on small payloads, the ring's ``G - 1`` single-destination hops
    on large ones.

    ``rs_codec``, ``x_codec`` and ``ag_codec`` are the rung's wire formats,
    ``None`` for the default: ``HIER_X_CODEC`` on the exchange and, on a local
    lap, that of a TP``G`` mesh (``default_codecs``). Codecs a caller passes to
    the engine override them.

    The hierarchical kernel runs the Lamport handshake only, on all three
    laps, so ``handshake`` must be ``"lamport"``, the default here. It has no
    tuning knobs, so ``knobs`` must be the defaults.
    """

    handshake: str = "lamport"
    local_ag: str = "mesh"
    rs_codec: str | None = None
    x_codec: str | None = None
    ag_codec: str | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.handshake != "lamport":
            raise ValueError(
                f"HierRung.handshake: the hierarchical kernel runs the Lamport "
                f"handshake only, got {self.handshake!r}"
            )
        if not self.knobs.is_default():
            raise ValueError(
                f"HierRung.knobs: the hierarchical kernel takes no mesh tuning "
                f"knobs, got {str(self.knobs)!r}"
            )
        if self.local_ag not in HIER_LOCAL_SCHEDULES:
            raise ValueError(
                f"local_ag must be one of {HIER_LOCAL_SCHEDULES}, "
                f"got {self.local_ag!r}"
            )
        for name in ("rs_codec", "x_codec", "ag_codec"):
            value = getattr(self, name)
            if value is not None and value not in HIER_CODECS:
                raise ValueError(
                    f"{name} must be one of {HIER_CODECS} or None, got {value!r}"
                )

    @property
    def engine_key(self) -> tuple:
        """``(super_tile, block, local_ag, rs_codec, x_codec, ag_codec)``."""
        return (
            self.super_tile,
            self.block,
            self.local_ag,
            self.rs_codec,
            self.x_codec,
            self.ag_codec,
        )


@dataclass(frozen=True)
class FusedOneShotRung:
    """The fused (all-reduce + RMSNorm) one-shot configuration for payloads of
    at least ``min_bytes``.

    The fused tile is one token row, or one ``1/split`` slice of it, because
    the RMSNorm reduces over the row. So ``atoms`` sets the block width
    (``block = hidden / (split * 8 * atoms)``) instead of the tile, and there
    is no ``block`` field. ``split`` spreads a row over that many workgroups.
    """

    min_bytes: int
    atoms: int
    grid_cap: int
    fanout: str
    split: int


@dataclass(frozen=True)
class FusedTwoShotRung:
    """The fused mesh or ring configuration for payloads of at least
    ``min_bytes``. Without ``block``: a fused build sizes
    its workgroup to the token row (``FUSED_QR_ROW_ATOMS``).

    ``low_latency`` picks the mesh's low-latency build: the residual is loaded
    ahead of the exchanges, and two workgroups per CU stay resident instead of
    one, so ``grid_cap`` may go up to twice the CU count. It needs
    ``super_tile=1`` and a width whose block is ``BLOCK``. ``handshake`` is as
    on ``TwoShotRung``: one of ``HANDSHAKES``, the same on every rung of a
    width's ladder. ``knobs`` are the Lamport mesh tuning knobs (``MeshKnobs``;
    in the JSON file a ``"knobs": "stripe=full;fanout=peer"`` string): every
    knob works with a fused build, low-latency included. The
    ring takes only the defaults.
    """

    min_bytes: int
    super_tile: int
    grid_cap: int
    low_latency: bool = False
    handshake: str = "flag"
    knobs: MeshKnobs = DEFAULT_MESH_KNOBS

    def __post_init__(self) -> None:
        self.knobs.check(
            handshake=self.handshake,
            super_tile=self.super_tile,
            where="FusedTwoShotRung.knobs",
        )


#: The kernels of the pull schedule, in payload order: the one-shot with read
#: acks, the one-row-per-workgroup pull and the streamed pull.
PULL_KERNELS = ("oneshot", "pull", "stream")

#: The most rows of a payload each pull kernel has been run on and found exact
#: (MI355X, TP4, hidden 6144). The one-row-per-workgroup kernels spin on their
#: peers' flags, so every workgroup of a launch has to be resident: they hang a
#: step above 640 rows (768 rows timed out on the pull kernel, 1024 on the
#: one-row grid too). The one-shot's flag table holds 32 rows; 16 are checked.
#: The streamed kernel is bounded by the kernels' flag tables (1024 rows).
PULL_KERNEL_MAX_ROWS = {"oneshot": 16, "pull": 640, "stream": 1024}

#: Rows per workgroup of the streamed pull kernel.
PULL_STREAM_ROWS_PER_WG = (2, 4)


@dataclass(frozen=True)
class FusedPullRung:
    """The pull (exact bf16 Gemma all-reduce + RMSNorm on registered inputs)
    kernel for payloads of at least ``min_bytes``.

    ``kernel`` picks the schedule. ``wave`` (``kernel="pull"``) hands the
    reduced row over per wave instead of per workgroup. ``rows_per_wg`` and
    ``hoist`` (``kernel="stream"``) are the rows one workgroup streams and
    whether it keeps the weight in registers.
    """

    min_bytes: int
    kernel: str
    wave: bool = False
    rows_per_wg: int = 0
    hoist: bool = True

    @property
    def cfg(self) -> tuple:
        """The launcher key: every field except ``min_bytes``, as the engine
        builds its kernels from it."""
        if self.kernel == "oneshot":
            return ("oneshot",)
        if self.kernel == "pull":
            return ("pull", self.wave)
        return ("stream", self.rows_per_wg, self.hoist)


def select_rung(ladder, nbytes: int):
    """The rung of *ladder* that runs a payload of *nbytes*."""
    chosen = ladder[0]
    for rung in ladder:
        if nbytes >= rung.min_bytes:
            chosen = rung
    return chosen


# Dispatch policy records
# =======================
#
# The tables below are made of these records.


class AllReduceAlgorithm(enum.Enum):
    """The FlyDSL all-reduce algorithms."""

    OneShot = "oneshot"
    TwoShotMesh = "mesh"
    TwoShotRing = "ring"
    TwoShotHierarchical = "hier"


@dataclass(frozen=True)
class Window:
    """A range of payload sizes in bytes: ``min`` inclusive, ``max`` exclusive.

    ``max=None`` means no upper limit. ``min == max`` is an empty window, which
    disables the algorithm it belongs to.
    """

    min: int
    max: int | None = None

    def __post_init__(self):
        if self.min < 0:
            raise ValueError(f"window min ({self.min}) must be non-negative")
        if self.max is not None and self.max < self.min:
            raise ValueError(f"window max ({self.max}) must be >= min ({self.min})")

    @property
    def is_empty(self) -> bool:
        return self.max is not None and self.max <= self.min

    def contains(self, nbytes: int) -> bool:
        return self.min <= nbytes and (self.max is None or nbytes < self.max)

    def inclusive_range(self) -> tuple[int, int]:
        """``(first, last)`` payload sizes, both inclusive, for the callers
        that need finite bounds. An unbounded window ends at
        ``MAX_PAYLOAD_BYTES``."""
        return self.min, MAX_PAYLOAD_BYTES if self.max is None else self.max - 1

    def __str__(self) -> str:
        return f"[{_fmt_bytes(self.min)}, {_fmt_bytes(self.max)})"


def _fmt_bytes(nbytes: int | None) -> str:
    if nbytes is None:
        return "inf"
    for unit, shift in (("MiB", 20), ("KiB", 10)):
        if nbytes >= 1 << shift and nbytes % (1 << shift) == 0:
            return f"{nbytes >> shift} {unit}"
    return f"{nbytes} B"


@dataclass(frozen=True)
class FamilyPolicy:
    """Which algorithm runs which payload sizes, on one platform.

    Three families of all-reduce kernels: one-shot, mesh, and ring.
    Depending on the interconnect type (PCIe or xGMI), the one-shot is best for
    smaller messages, the mesh overtakes for bigger messages, and finally the
    ring is the choice for very large messages on PCIe. The message sizes at
    which the transitions take place depend on the architecture, the world size,
    and the interconnect type. Hence, the policy is a function of ``(arch, link, world_size)``.

    Each algorithm has a ``Window`` of payload sizes. ``None`` or an empty
    window disables the algorithm.

    The mesh and the ring are quantized, so they run only with quantization on
    (``AITER_QUICK_REDUCE_QUANTIZATION=INT4``), and their windows do not
    overlap. The one-shot is exact and runs in both modes.

    ``hier`` is the window of the hierarchical schedule, which needs the ranks
    to split into two uniform groups (``PeerTopology.is_hierarchical``). It
    applies only once ``with_topology(hierarchical=True)`` has set
    ``hierarchical``, and then it takes over from the mesh at ``hier.min`` and
    takes the start of the ring's window.
    """

    arch: str
    link: str
    world_size: int
    oneshot: Window | None
    mesh: Window | None
    ring: Window | None
    hier: Window | None = None
    hierarchical: bool = False
    # The pull schedule (fused tables only): exact bf16, Gemma RMSNorm only,
    # on the inputs of a registered CUDA graph. It is not an
    # ``AllReduceAlgorithm``: it has no plain all-reduce, no quantized mode and
    # no ladder by ``(arch, link, world_size)`` alone, only per hidden width
    # (``FUSED_PULL_LADDER``). Its window is the first thing a Gemma call
    # meets; a payload outside it goes to the other fused paths.
    pull: Window | None = None

    def __post_init__(self):
        if self.arch not in SUPPORTED_ARCHS:
            raise ValueError(
                f"arch must be one of {SUPPORTED_ARCHS}, got {self.arch!r}"
            )
        if self.link not in LINKS:
            raise ValueError(f"link must be one of {LINKS}, got {self.link!r}")
        if self.world_size not in SUPPORTED_WORLDS:
            raise ValueError(
                f"world_size must be one of {SUPPORTED_WORLDS}, got {self.world_size}"
            )
        mesh, ring = self.mesh, self.ring
        if mesh is None or mesh.is_empty or ring is None or ring.is_empty:
            return
        lo, hi = sorted((mesh, ring), key=lambda w: w.min)
        if lo.max is None or lo.max > hi.min:
            raise ValueError(
                f"{self._cell()}: the mesh window {mesh} overlaps the ring "
                f"window {ring}"
            )

    def _cell(self) -> str:
        return f"{self.arch}/{self.link}/TP{self.world_size}"

    def window(
        self, algorithm: AllReduceAlgorithm, *, quantized: bool
    ) -> Window | None:
        """The window of *algorithm*, or None if it is disabled."""
        if algorithm == AllReduceAlgorithm.OneShot:
            w = self.oneshot
        elif not quantized:
            w = None
        elif algorithm == AllReduceAlgorithm.TwoShotMesh:
            w = self.mesh
        elif algorithm == AllReduceAlgorithm.TwoShotHierarchical:
            w = self.hier if self.hierarchical else None
        else:
            w = self.ring
        return None if w is None or w.is_empty else w

    def pull_window(self) -> Window | None:
        """The pull window, or None if the pull schedule is disabled."""
        w = self.pull
        return None if w is None or w.is_empty else w

    def algorithms(self, *, quantized: bool) -> tuple[AllReduceAlgorithm, ...]:
        """The enabled algorithms, in payload order."""
        enabled = [
            (w.min, alg)
            for alg in AllReduceAlgorithm
            if (w := self.window(alg, quantized=quantized)) is not None
        ]
        return tuple(alg for _min, alg in sorted(enabled, key=lambda e: e[0]))

    def select(self, nbytes: int, *, quantized: bool) -> AllReduceAlgorithm | None:
        """The algorithm that runs *nbytes*, or None for
        ``cross_device_reduce`` or RCCL. The quantized schedules come first,
        as in dispatch, and the hierarchical one first of them."""
        for alg in (
            AllReduceAlgorithm.TwoShotHierarchical,
            AllReduceAlgorithm.TwoShotMesh,
            AllReduceAlgorithm.TwoShotRing,
            AllReduceAlgorithm.OneShot,
        ):
            w = self.window(alg, quantized=quantized)
            if w is not None and w.contains(nbytes):
                return alg
        return None

    def with_topology(self, *, hierarchical: bool) -> FamilyPolicy:
        """This policy on a host whose ranks do (or do not) split into two
        uniform groups. Splitting enables ``hier``, ends the mesh where
        ``hier`` starts, and starts the ring where ``hier`` ends, so that no
        ring engine is built for payloads it would never run."""
        if not hierarchical or self.hier is None or self.hier.is_empty:
            return dataclasses.replace(self, hierarchical=False)
        mesh = self.mesh
        if mesh is not None and not mesh.is_empty:
            if self.hier.min <= mesh.min:
                mesh = None
            else:
                end = (
                    self.hier.min if mesh.max is None else min(mesh.max, self.hier.min)
                )
                mesh = Window(mesh.min, end)
        ring = self.ring
        if ring is not None and not ring.is_empty:
            if self.hier.max is None:
                ring = None
            else:
                lo = max(ring.min, self.hier.max)
                ring = Window(lo, None if ring.max is None else max(ring.max, lo))
        return dataclasses.replace(self, hierarchical=True, mesh=mesh, ring=ring)

    def describe(self, *, quantized: bool) -> str:
        """The enabled windows, for logs."""
        parts = [
            f"{alg.value} {self.window(alg, quantized=quantized)}"
            for alg in self.algorithms(quantized=quantized)
        ]
        return ", ".join(parts) or "no FlyDSL algorithm"


# Level 1: algorithm boundaries
# ==============================

KiB = 1 << 10
MiB = 1 << 20

FAMILY_POLICIES: tuple[FamilyPolicy, ...] = (
    # --- gfx942 (MI300X) / xGMI ----------------------------------------------
    FamilyPolicy(
        arch="gfx942",
        link="xgmi",
        world_size=2,
        oneshot=Window(0, 1536 * KiB),
        mesh=Window(384 * KiB, 128 * MiB),
        ring=Window(128 * MiB, None),
    ),
    FamilyPolicy(
        arch="gfx942",
        link="xgmi",
        world_size=4,
        oneshot=Window(0, 384 * KiB),
        mesh=Window(384 * KiB, 128 * MiB),
        ring=Window(128 * MiB, None),
    ),
    FamilyPolicy(
        arch="gfx942",
        link="xgmi",
        world_size=8,
        oneshot=Window(0, 168 * KiB),
        mesh=Window(256 * KiB, 128 * MiB),
        ring=Window(128 * MiB, None),
    ),
    # --- gfx950 (MI355X) / xGMI ----------------------------------------------
    FamilyPolicy(
        arch="gfx950",
        link="xgmi",
        world_size=2,
        oneshot=Window(0, 4 * MiB),
        mesh=Window(512 * KiB, None),
        ring=None,
    ),
    FamilyPolicy(
        arch="gfx950",
        link="xgmi",
        world_size=4,
        oneshot=Window(0, 160 * KiB),
        mesh=Window(384 * KiB, None),
        ring=None,
    ),
    FamilyPolicy(
        arch="gfx950",
        link="xgmi",
        world_size=8,
        oneshot=Window(0, 96 * KiB),
        mesh=Window(384 * KiB, None),
        ring=None,
    ),
    # --- gfx950 (MI350P) / PCIe ----------------------------------------------
    FamilyPolicy(
        arch="gfx950",
        link="pcie",
        world_size=2,
        oneshot=Window(0, 64 * MiB),
        mesh=Window(384 * KiB, None),
        ring=None,
    ),
    FamilyPolicy(
        arch="gfx950",
        link="pcie",
        world_size=4,
        oneshot=Window(0, 896 * KiB),
        # The Lamport mesh leads the flag ring up to 24 MiB (PCIe search on
        # one socket's four GPUs, 2026-11-19).
        mesh=Window(128 * KiB, 24 * MiB),
        ring=Window(24 * MiB, None),
    ),
    FamilyPolicy(
        arch="gfx950",
        link="pcie",
        world_size=8,
        oneshot=Window(0, 1216 * KiB),
        # The mesh/ring is the fallback of a host that does not split into two
        # groups, or whose topology cannot be read.
        mesh=Window(96 * KiB, 256 * MiB),
        ring=Window(256 * MiB, None),
        # On a host that splits into two groups the hierarchical algorithm
        # takes over from the Lamport mesh at 28 MiB (2-8 % ahead up to
        # 128 MiB; the mesh is ahead below).
        hier=Window(28 * MiB, None),
    ),
)


class NoPolicyError(ValueError):
    """There is no FlyDSL all-reduce policy for the platform."""


# Platforms that are not supported, ``(arch, link)``. A lookup raises for them.
NOT_SUPPORTED_PLATFORMS: dict[tuple[str, str], str] = {
    ("gfx942", "pcie"): "gfx942 has no PCIe-only device",
}


def _index(rows):
    index = {}
    for row in rows:
        key = (row.arch, row.link, row.world_size)
        if key in index:
            raise ValueError(f"duplicate table entry for {key}")
        index[key] = row
    return index


_POLICY_BY_KEY = _index(FAMILY_POLICIES)


# Level 2: configuration ladders
# ==============================
#
# The ladders are keyed by ``(arch, link, world_size)``.


# One-shot, ``OneShotRung``.
#
#   PCIe
#
#     TP2  b256 a1 cap128 -- the 4 KiB tile to 384 KiB, then b512 a4 cap128,
#                            the 32 KiB tile, over the rest of the exact-mode
#                            window, which runs to 64 MiB.
#     TP4  b128 a1 cap128 -- the 2 KiB tile to 96 KiB, then b512 a2 cap64, the
#                            16 KiB tile, to the 896 KiB exact-mode ceiling.
#     TP8  b64 a1 cap64   -- the 1 KiB tile, except b256 a1 cap64, the 4 KiB
#                            tile, from 48 to 192 KiB.
#
#   xGMI
#
#     TP2  atoms=1 cap128 b128/b256 -- the 2 KiB tile to 256 KiB, the most it
#                               covers in one round, then the 4 KiB tile.
#     TP4  atoms=1 cap128 b256 -- one rung over the whole window
#     TP8  atoms=1 cap128 b128 -- one rung over the whole window
#
#     The numbers above are gfx942. On gfx950 the rung is atoms=1 cap128 and
#     one rung over the whole window: b256 for TP2, b128 for TP4 and TP8.
ONESHOT_LADDER: dict[tuple[str, str, int], tuple[OneShotRung, ...]] = {
    # --- gfx942 (MI300X) / xGMI ----------------------------------------------
    ("gfx942", "xgmi", 2): (
        OneShotRung(min_bytes=0, atoms=1, grid_cap=128, fanout="peer", block=128),
        OneShotRung(
            min_bytes=256 * KiB, atoms=1, grid_cap=128, fanout="peer", block=256
        ),
    ),
    ("gfx942", "xgmi", 4): (
        OneShotRung(min_bytes=0, atoms=1, grid_cap=128, fanout="peer", block=256),
    ),
    ("gfx942", "xgmi", 8): (
        OneShotRung(min_bytes=0, atoms=1, grid_cap=128, fanout="peer", block=128),
    ),
    # --- gfx950 (MI355X) / xGMI ----------------------------------------------
    ("gfx950", "xgmi", 2): (
        OneShotRung(min_bytes=0, atoms=1, grid_cap=128, fanout="peer", block=256),
    ),
    ("gfx950", "xgmi", 4): (
        OneShotRung(min_bytes=0, atoms=1, grid_cap=128, fanout="peer", block=128),
    ),
    ("gfx950", "xgmi", 8): (
        OneShotRung(min_bytes=0, atoms=1, grid_cap=128, fanout="peer", block=128),
    ),
    # --- gfx950 (MI350P) / PCIe ----------------------------------------------
    ("gfx950", "pcie", 2): (
        OneShotRung(min_bytes=0, atoms=1, grid_cap=128, fanout="peer", block=256),
        OneShotRung(
            min_bytes=384 * KiB, atoms=4, grid_cap=128, fanout="peer", block=512
        ),
    ),
    ("gfx950", "pcie", 4): (
        OneShotRung(min_bytes=0, atoms=1, grid_cap=128, fanout="peer", block=128),
        OneShotRung(min_bytes=96 * KiB, atoms=2, grid_cap=64, fanout="peer", block=512),
    ),
    ("gfx950", "pcie", 8): (
        OneShotRung(min_bytes=0, atoms=1, grid_cap=64, fanout="peer", block=64),
        OneShotRung(min_bytes=48 * KiB, atoms=1, grid_cap=64, fanout="peer", block=256),
        OneShotRung(min_bytes=192 * KiB, atoms=1, grid_cap=64, fanout="peer", block=64),
    ),
}

# The one knob the TP2/TP4 Lamport rungs set: one fanout stripe per rank-tile.
_STRIPE_FULL = MeshKnobs(stripe="full")

# Mesh, ``TwoShotRung``. A rung's super-tile only takes effect once the tiles
# outnumber its grid; until then the mesh runs ST=1.
#
#   xGMI, gfx942 (flag handshake)
#
#     ST=1 at block 256, block 512 from 4 MiB. TP4 runs ST=8 below 4 MiB and
#     TP8 ST=8 from 6 MiB.
#
#   xGMI, gfx950 (Lamport handshake: no publish to batch)
#
#     TP2  Below 4 MiB ST=1 at block 256 with atoms=4, one_tile, rs_stream,
#          stagger=4, lds_bufs=2 and fanout=peer; then ST=1 with stripe=full
#          to 12 MiB, then default knobs.
#     TP4  ST=1 with stripe=full; below 8 MiB atoms=4, one_tile, rs_stream,
#          a push stagger (8, then 24 from 4.5 MiB), lds_bufs=2 and
#          fanout=peer at blocks 256/512; default knobs from 32 MiB.
#
#     No rung sets ST>1 below TP8: without publish batching the super-tile
#     only runs once the tiles outnumber the grid, and no payload of the TP2
#     and TP4 rungs does, so an ST>1 engine would be built and never selected.
#
#     A one_tile rung has to hold its payloads in the grid of every mesh
#     codec, and int5/int6/fp16 need more LDS than INT4: at block 512 they
#     fit one workgroup per CU, 8 MiB of tiles.
#     TP8  ST=1 with stripe=full, one_tile, lds_bufs=2 and fanout=peer to
#          14 MiB: rs_stream from 1.25 MiB (below it the seven streamed
#          steps cost more than they save), stagger=8 from 4 MiB. Then ST=2
#          with fanout=peer and prio=1.
#
#     Block 128 at the small end of each ladder, block 256 at the large end
#     (TP2 below 4 MiB and TP4 below 10 MiB at atoms=4 and twice the block,
#     the same tiles).
#
#   PCIe, gfx950 (Lamport handshake)
#
#     ST=1 almost everywhere (TP2 runs ST=2 from 12 MiB). The small rungs use
#     stripe=full, lds_bufs=2 and prio; the large ones fanout=peer or a poll
#     sleep. TP2 and TP4 were tuned on one socket's GPUs.
MESH_ST_LADDER: dict[tuple[str, str, int], tuple[TwoShotRung, ...]] = {
    # --- gfx942 (MI300X) / xGMI ----------------------------------------------
    ("gfx942", "xgmi", 2): (
        TwoShotRung(min_bytes=0, super_tile=1, grid_cap=128, block=256),
        TwoShotRung(min_bytes=4 * MiB, super_tile=1, grid_cap=128, block=512),
    ),
    ("gfx942", "xgmi", 4): (
        TwoShotRung(min_bytes=0, super_tile=8, grid_cap=128, block=256),
        TwoShotRung(min_bytes=4 * MiB, super_tile=1, grid_cap=128, block=512),
    ),
    ("gfx942", "xgmi", 8): (
        TwoShotRung(min_bytes=0, super_tile=1, grid_cap=128, block=256),
        TwoShotRung(min_bytes=4 * MiB, super_tile=1, grid_cap=128, block=512),
        TwoShotRung(min_bytes=6 * MiB, super_tile=8, grid_cap=128, block=512),
    ),
    # --- gfx950 (MI355X) / xGMI ----------------------------------------------
    ("gfx950", "xgmi", 2): (
        TwoShotRung(
            min_bytes=0,
            super_tile=1,
            grid_cap=384,
            block=256,
            handshake="lamport",
            knobs=MeshKnobs(
                stripe="full",
                atoms=4,
                one_tile=1,
                rs_stream=1,
                stagger=4,
                lds_bufs=2,
                fanout="peer",
            ),
        ),
        TwoShotRung(
            min_bytes=4 * MiB,
            super_tile=1,
            grid_cap=384,
            block=256,
            handshake="lamport",
            knobs=_STRIPE_FULL,
        ),
        TwoShotRung(
            min_bytes=12 * MiB,
            super_tile=1,
            grid_cap=256,
            block=256,
            handshake="lamport",
        ),
    ),
    ("gfx950", "xgmi", 4): (
        TwoShotRung(
            min_bytes=0,
            super_tile=1,
            grid_cap=1024,
            block=256,
            handshake="lamport",
            knobs=MeshKnobs(
                stripe="full",
                atoms=4,
                one_tile=1,
                rs_stream=1,
                stagger=8,
                lds_bufs=2,
                fanout="peer",
            ),
        ),
        TwoShotRung(
            min_bytes=4 * MiB + 512 * KiB,
            super_tile=1,
            grid_cap=512,
            block=512,
            handshake="lamport",
            knobs=MeshKnobs(
                stripe="full",
                atoms=4,
                one_tile=1,
                rs_stream=1,
                stagger=24,
                lds_bufs=2,
                fanout="peer",
            ),
        ),
        TwoShotRung(
            min_bytes=8 * MiB,
            super_tile=1,
            grid_cap=768,
            block=256,
            handshake="lamport",
            knobs=_STRIPE_FULL,
        ),
        TwoShotRung(
            min_bytes=10 * MiB,
            super_tile=1,
            grid_cap=1024,
            block=128,
            handshake="lamport",
            knobs=_STRIPE_FULL,
        ),
        TwoShotRung(
            min_bytes=32 * MiB,
            super_tile=1,
            grid_cap=1024,
            block=256,
            handshake="lamport",
        ),
    ),
    ("gfx950", "xgmi", 8): (
        TwoShotRung(
            min_bytes=0,
            super_tile=1,
            grid_cap=384,
            block=128,
            handshake="lamport",
            knobs=MeshKnobs(stripe="full", one_tile=1, lds_bufs=2, fanout="peer"),
        ),
        TwoShotRung(
            min_bytes=MiB + 256 * KiB,
            super_tile=1,
            grid_cap=384,
            block=128,
            handshake="lamport",
            knobs=MeshKnobs(
                stripe="full", one_tile=1, rs_stream=1, lds_bufs=2, fanout="peer"
            ),
        ),
        TwoShotRung(
            min_bytes=4 * MiB,
            super_tile=1,
            grid_cap=512,
            block=256,
            handshake="lamport",
            knobs=MeshKnobs(
                stripe="full",
                one_tile=1,
                rs_stream=1,
                stagger=8,
                lds_bufs=2,
                fanout="peer",
            ),
        ),
        TwoShotRung(
            min_bytes=14 * MiB,
            super_tile=2,
            grid_cap=384,
            block=256,
            handshake="lamport",
            knobs=MeshKnobs(fanout="peer", prio=1),
        ),
    ),
    # --- gfx950 (MI350P) / PCIe ----------------------------------------------
    ("gfx950", "pcie", 2): (
        TwoShotRung(
            min_bytes=0,
            super_tile=1,
            grid_cap=384,
            block=128,
            handshake="lamport",
            knobs=MeshKnobs(stripe="full", fanout="sector", lds_bufs=2),
        ),
        TwoShotRung(
            min_bytes=3 * MiB,
            super_tile=1,
            grid_cap=128,
            block=256,
            handshake="lamport",
        ),
        TwoShotRung(
            min_bytes=4 * MiB,
            super_tile=1,
            grid_cap=1024,
            block=512,
            handshake="lamport",
            knobs=MeshKnobs(fanout="peer", lds_bufs=2, prio=2),
        ),
        TwoShotRung(
            min_bytes=12 * MiB,
            super_tile=2,
            grid_cap=128,
            block=512,
            handshake="lamport",
            knobs=MeshKnobs(poll_sleep=1, recv_order="per_source", lds_bufs=2, prio=2),
        ),
    ),
    ("gfx950", "pcie", 4): (
        TwoShotRung(
            min_bytes=0,
            super_tile=1,
            grid_cap=384,
            block=256,
            handshake="lamport",
            knobs=MeshKnobs(stripe="full", lds_bufs=2, prio=1),
        ),
        TwoShotRung(
            min_bytes=2 * MiB,
            super_tile=1,
            grid_cap=64,
            block=512,
            handshake="lamport",
            knobs=MeshKnobs(poll_sleep=1, lds_bufs=2),
        ),
        TwoShotRung(
            min_bytes=6 * MiB,
            super_tile=1,
            grid_cap=128,
            block=512,
            handshake="lamport",
            knobs=MeshKnobs(fanout="peer", poll_sleep=2, lds_bufs=2, prio=1),
        ),
        TwoShotRung(
            min_bytes=8 * MiB,
            super_tile=1,
            grid_cap=64,
            block=512,
            handshake="lamport",
            knobs=MeshKnobs(poll_sleep=2, lds_bufs=2),
        ),
    ),
    ("gfx950", "pcie", 8): (
        TwoShotRung(
            min_bytes=0,
            super_tile=1,
            grid_cap=128,
            block=256,
            handshake="lamport",
            knobs=MeshKnobs(stripe="full", lds_bufs=2, prio=2),
        ),
        TwoShotRung(
            min_bytes=1536 * KiB,
            super_tile=1,
            grid_cap=64,
            block=512,
            handshake="lamport",
            knobs=MeshKnobs(fanout="peer", lds_bufs=2, prio=2),
        ),
        TwoShotRung(
            min_bytes=96 * MiB,
            super_tile=1,
            grid_cap=64,
            block=512,
            handshake="lamport",
            knobs=MeshKnobs(poll_sleep=1),
        ),
    ),
}

# Ring, ``TwoShotRung``. The ring publishes ``2(N-1)`` times per super-tile,
# so a larger payload wants a larger super-tile. Only platforms whose policy
# picks the ring have a row: gfx950/xGMI and gfx950/PCIe TP2 never do.
#
#   xGMI, gfx942
#
#     Block 256. TP2 and TP4 run ST=8, ST=16 from 24 MiB; TP4 ST=32 from
#     48 MiB. TP8 runs ST=16, ST=32 from 48 MiB.
#
#   PCIe, gfx950
#
#     TP4 and TP8: one rung, ST=32 at block 512.
RING_ST_LADDER: dict[tuple[str, str, int], tuple[TwoShotRung, ...]] = {
    # --- gfx942 (MI300X) / xGMI ----------------------------------------------
    ("gfx942", "xgmi", 2): (
        TwoShotRung(min_bytes=0, super_tile=8, grid_cap=128, block=256),
        TwoShotRung(min_bytes=24 * MiB, super_tile=16, grid_cap=128, block=256),
    ),
    ("gfx942", "xgmi", 4): (
        TwoShotRung(min_bytes=0, super_tile=8, grid_cap=128, block=256),
        TwoShotRung(min_bytes=24 * MiB, super_tile=16, grid_cap=128, block=256),
        TwoShotRung(min_bytes=48 * MiB, super_tile=32, grid_cap=128, block=256),
    ),
    ("gfx942", "xgmi", 8): (
        TwoShotRung(min_bytes=0, super_tile=16, grid_cap=128, block=256),
        TwoShotRung(min_bytes=48 * MiB, super_tile=32, grid_cap=128, block=256),
    ),
    # --- gfx950 (MI350P) / PCIe ----------------------------------------------
    ("gfx950", "pcie", 4): (
        TwoShotRung(min_bytes=0, super_tile=32, grid_cap=128, block=512),
    ),
    ("gfx950", "pcie", 8): (
        TwoShotRung(min_bytes=0, super_tile=32, grid_cap=128, block=512),
    ),
}

# Hierarchical, ``HierRung``. Only for hosts whose ranks split into two
# uniform groups, and only from the start of its window (28 MiB), where it
# overtakes the Lamport mesh.
#
#   PCIe, gfx950, TP8 (Lamport handshake)
#
#     Mesh reduce-scatter (INT4), INT5 exchange and ring all-gather (INT5) at
#     ST=16; from 96 MiB, mesh laps (INT4) around the INT6 exchange at ST=8.
HIER_ST_LADDER: dict[tuple[str, str, int], tuple[HierRung, ...]] = {
    ("gfx950", "pcie", 8): (
        HierRung(
            min_bytes=0,
            super_tile=16,
            grid_cap=256,
            block=512,
            handshake="lamport",
            local_ag="ring",
            rs_codec="int4",
            x_codec="int5",
            ag_codec="int5",
        ),
        HierRung(
            min_bytes=96 * MiB,
            super_tile=8,
            grid_cap=256,
            block=256,
            handshake="lamport",
        ),
    ),
}

# The ladder table of each algorithm. A table has a row exactly where the
# policy table gives its algorithm a window.
LADDERS: dict[AllReduceAlgorithm, dict] = {
    AllReduceAlgorithm.OneShot: ONESHOT_LADDER,
    AllReduceAlgorithm.TwoShotMesh: MESH_ST_LADDER,
    AllReduceAlgorithm.TwoShotRing: RING_ST_LADDER,
    AllReduceAlgorithm.TwoShotHierarchical: HIER_ST_LADDER,
}


def _ladder(table: dict, name: str, arch, link: str, world_size: int):
    arch = detect_arch() if arch is None else arch
    _check_platform(arch, link, int(world_size))
    rungs = table.get((arch, link, int(world_size)))
    if rungs is None:
        raise NoPolicyError(f"no {name} ladder for {arch}/{link}/TP{world_size}")
    return rungs


def oneshot_ladder(
    *, world_size: int, link: str, arch: str | None = None
) -> tuple[OneShotRung, ...]:
    """The one-shot rungs for *(arch, link, world_size)*. *arch* defaults to
    this host's."""
    return _ladder(ONESHOT_LADDER, "one-shot", arch, link, world_size)


def mesh_st_ladder(
    *, world_size: int, link: str, arch: str | None = None
) -> tuple[TwoShotRung, ...]:
    """The mesh rungs for *(arch, link, world_size)*. *arch* defaults to this
    host's."""
    return _ladder(MESH_ST_LADDER, "mesh", arch, link, world_size)


def ring_st_ladder(
    *, world_size: int, link: str, arch: str | None = None
) -> tuple[TwoShotRung, ...]:
    """The ring rungs for *(arch, link, world_size)*. *arch* defaults to this
    host's."""
    return _ladder(RING_ST_LADDER, "ring", arch, link, world_size)


def hier_st_ladder(
    *, world_size: int, link: str, arch: str | None = None
) -> tuple[HierRung, ...]:
    """The hierarchical rungs for *(arch, link, world_size)*. *arch* defaults
    to this host's."""
    return _ladder(HIER_ST_LADDER, "hier", arch, link, world_size)


# Host and environment
# ====================


_UNSET = object()


def _env_bound(name: str, *, is_max: bool):
    """The window bound that the variable *name* sets, or ``_UNSET``.

    Unset, empty or ``-1``: ``_UNSET``. ``none`` or ``inf``: None, no upper
    limit, for a maximum only. Anything else that is not a non-negative
    integer: a warning, and ``_UNSET``.
    """
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return _UNSET
    text = raw.strip().lower()
    if text in ("none", "inf"):
        if is_max:
            return None
        logger.warning(
            "FlyDSL all-reduce: ignoring %s=%r, a minimum is a number", name, raw
        )
        return _UNSET
    try:
        val = int(text)
    except ValueError:
        val = -2
    if val == -1:
        return _UNSET
    if val < 0:
        logger.warning(
            "FlyDSL all-reduce: ignoring %s=%r, expected bytes, -1, none or inf",
            name,
            raw,
        )
        return _UNSET
    return val


# The environment variables that override each window, as their infix.
_WINDOW_ENV = {
    AllReduceAlgorithm.OneShot: "ONESHOT",
    AllReduceAlgorithm.TwoShotMesh: "MESH",
    AllReduceAlgorithm.TwoShotRing: "RING",
    AllReduceAlgorithm.TwoShotHierarchical: "HIER",
}


def _override(window: Window | None, lo, hi) -> Window | None:
    if lo is _UNSET and hi is _UNSET:
        return window
    if hi == 0:
        # A maximum of 0 disables the algorithm, whatever its minimum.
        return Window(0, 0)
    base = Window(0, None) if window is None else window
    return Window(base.min if lo is _UNSET else lo, base.max if hi is _UNSET else hi)


def _has_ladder(alg: AllReduceAlgorithm, key: tuple, *, fused: bool) -> bool:
    """Whether *alg* has a tuned ladder for ``(arch, link, world_size)``.

    The fused tables are also keyed by the hidden size; any width counts.
    """
    if not fused:
        return key in LADDERS[alg]
    table = {
        AllReduceAlgorithm.OneShot: FUSED_ONESHOT_LADDER,
        AllReduceAlgorithm.TwoShotMesh: FUSED_MESH_ST_LADDER,
        AllReduceAlgorithm.TwoShotRing: FUSED_RING_ST_LADDER,
    }.get(alg, {})
    return any(k[:3] == key for k in table)


def apply_env_overrides(
    policy: FamilyPolicy, prefix: str = "AITER_FLY_AR"
) -> FamilyPolicy:
    """*policy* with the ``<prefix>_<ALG>_{MIN,MAX}_BYTES`` overrides.

    An override can move a window and enable an algorithm, but only where
    the algorithm has a ladder for the platform. Elsewhere the override is
    ignored.
    """

    bounds = {
        alg: (
            _env_bound(f"{prefix}_{infix}_MIN_BYTES", is_max=False),
            _env_bound(f"{prefix}_{infix}_MAX_BYTES", is_max=True),
        )
        for alg, infix in _WINDOW_ENV.items()
    }
    key = (policy.arch, policy.link, policy.world_size)
    fused = prefix == FUSED_ENV_PREFIX
    windows = {}
    for alg, field in (
        (AllReduceAlgorithm.OneShot, "oneshot"),
        (AllReduceAlgorithm.TwoShotMesh, "mesh"),
        (AllReduceAlgorithm.TwoShotRing, "ring"),
        (AllReduceAlgorithm.TwoShotHierarchical, "hier"),
    ):
        window = _override(getattr(policy, field), *bounds[alg])
        if (
            window is not None
            and not window.is_empty
            and not _has_ladder(alg, key, fused=prefix == FUSED_ENV_PREFIX)
        ):
            logger.warning(
                f"{prefix}_%s_{{MIN,MAX}}_BYTES ignored: the %s has no tuned "
                "configuration on %s/%s/TP%d.",
                _WINDOW_ENV[alg],
                alg.value,
                *key,
            )
            window = getattr(policy, field)
        windows[field] = window
    # The pull schedule exists in the fused tables only, and only where a
    # width has a pull ladder.
    if fused:
        lo = _env_bound(f"{prefix}_PULL_MIN_BYTES", is_max=False)
        hi = _env_bound(f"{prefix}_PULL_MAX_BYTES", is_max=True)
        window = _override(policy.pull, lo, hi)
        if (
            window is not None
            and not window.is_empty
            and not any(k[:3] == key for k in FUSED_PULL_LADDER)
        ):
            logger.warning(
                f"{prefix}_PULL_{{MIN,MAX}}_BYTES ignored: the pull schedule has "
                "no tuned configuration on %s/%s/TP%d.",
                *key,
            )
            window = policy.pull
        windows["pull"] = window
    return dataclasses.replace(policy, **windows)


def enabled() -> bool:
    """Whether ``AITER_FLY_AR`` opts in to the FlyDSL all-reduce path.

    Opt-in only, and only ``"1"`` opts in -- unset, ``"0"`` and anything else
    means disabled.
    """
    return os.environ.get("AITER_FLY_AR", "").strip() == "1"


@functools.lru_cache(maxsize=1)
def detect_arch() -> str | None:
    """This host's ``gfx`` arch, or None if it cannot be read."""
    from aiter.jit.utils.chip_info import get_gfx_runtime

    try:
        return get_gfx_runtime()
    except (KeyError, RuntimeError):
        return None


# The environment variable that sets the interconnect type.
LINK_ENV = "AITER_FLY_AR_LINK"


def resolve_link(link: str | None) -> str:
    """*link*, or this host's when it is None. Raises on an unknown link."""
    if link is None:
        link = detect_link()
    if link not in LINKS:
        raise ValueError(f"link must be one of {LINKS}, got {link!r}")
    return link


@functools.lru_cache(maxsize=1)
def _probe_link() -> str | None:
    from .comm_collectives_host_shared import probe_xgmi_peer_links

    peer_link_type = probe_xgmi_peer_links()
    return None if peer_link_type is None else "xgmi" if peer_link_type else "pcie"


def detect_link() -> str:
    """``"xgmi"`` or ``"pcie"`` for this host.

    Try first reading from the KFD topology, once per process
    (``probe_xgmi_peer_links``). Only when that is unreadable, fall back to the
    env variable ``AITER_FLY_AR_LINK``.

    Host-wide, not per group; see ``probe_xgmi_peer_links`` for the
    uniform-node assumption that makes that safe.
    """
    link = _probe_link()

    if link is None:
        raw = os.environ.get(LINK_ENV, "").strip().lower()
        if raw:
            if raw not in LINKS:
                raise ValueError(f"{LINK_ENV} must be one of {LINKS}, got {raw!r}")
            return raw

    if link is None:
        raise ValueError(
            f"cannot tell if this host has xGMI or PCIe links: the KFD topology "
            f"is not readable. Set {LINK_ENV} to one of {LINKS}."
        )
    return link


# Level 1: resolution
# ===================


def _check_platform(arch: str, link: str, world_size: int) -> None:
    if link not in LINKS:
        raise ValueError(f"link must be one of {LINKS}, got {link!r}")
    if world_size not in SUPPORTED_WORLDS:
        raise ValueError(
            f"world_size must be one of {SUPPORTED_WORLDS}, got {world_size}"
        )
    reason = NOT_SUPPORTED_PLATFORMS.get((arch, link))
    if reason is not None:
        raise NoPolicyError(f"no FlyDSL all-reduce for {arch}/{link}: {reason}")


def family_policy(*, arch: str, link: str, world_size: int) -> FamilyPolicy:
    """The table row for *(arch, link, world_size)*, without overrides."""
    _check_platform(arch, link, int(world_size))
    row = _POLICY_BY_KEY.get((arch, link, int(world_size)))
    if row is None:
        raise NoPolicyError(
            f"no FlyDSL all-reduce policy for {arch}/{link}/TP{world_size}"
        )
    return row


def resolve_family_policy(
    *, world_size: int, arch: str | None = None, link: str | None = None
) -> FamilyPolicy:
    """The policy of this rank, with the environment overrides applied."""
    row = family_policy(
        arch=detect_arch() if arch is None else arch,
        link=resolve_link(link),
        world_size=world_size,
    )
    return apply_env_overrides(row)


# Fused all-reduce + RMSNorm
# ==========================
#
# The same two levels as the plain all-reduce, with tables of their own: the
# fused kernels move the same bytes, but the epilogue changes where each
# family pays, and the one-shot tile is pinned to the token row.


# Level 1: algorithm boundaries
#
# The one-shot window is measured against what the caller would run instead,
# the fused ``cross_device_reduce`` or RCCL plus a separate RMSNorm, and above
# it the fused path declines. With quantization on
# (``AITER_QUICK_REDUCE_QUANTIZATION=INT4``) the mesh and the ring take the
# payloads of their windows first.
FUSED_FAMILY_POLICIES: tuple[FamilyPolicy, ...] = (
    # --- gfx942 (MI300X) / xGMI ----------------------------------------------
    # Measured on MI325X. No ring: the mesh wins above the one-shot.
    FamilyPolicy(
        arch="gfx942",
        link="xgmi",
        world_size=2,
        oneshot=Window(0, 32 * MiB),
        mesh=Window(2 * MiB, None),
        ring=None,
    ),
    FamilyPolicy(
        arch="gfx942",
        link="xgmi",
        world_size=4,
        oneshot=Window(0, 512 * KiB),
        mesh=Window(1344 * KiB, None),
        ring=None,
    ),
    FamilyPolicy(
        arch="gfx942",
        link="xgmi",
        world_size=8,
        oneshot=Window(0, 128 * KiB),
        mesh=Window(448 * KiB, None),
        ring=None,
    ),
    # --- gfx950 (MI355X) / xGMI ----------------------------------------------
    FamilyPolicy(
        arch="gfx950",
        link="xgmi",
        world_size=2,
        oneshot=Window(0, 2688 * KiB),
        mesh=None,
        ring=Window(768 * KiB, None),
    ),
    FamilyPolicy(
        arch="gfx950",
        link="xgmi",
        world_size=4,
        oneshot=Window(0, 384 * KiB),
        mesh=Window(1536 * KiB, None),
        ring=None,
        # Rows 1..1024 of 6144 bf16 (the registered-input tiers of the pull
        # kernels, ``FUSED_PULL_LADDER``); a Gemma call only. Above it the
        # kernels' flag tables end, and the all-reduce + RMSNorm pair of the
        # caller's next backend is as fast or faster (see
        # docs/flydsl_pull_ar_m31.md).
        pull=Window(0, 12300 * KiB),
    ),
    FamilyPolicy(
        arch="gfx950",
        link="xgmi",
        world_size=8,
        oneshot=Window(0, 168 * KiB),
        mesh=Window(2 * MiB, None),
        ring=None,
    ),
    # --- gfx950 (MI350P) / PCIe ----------------------------------------------
    FamilyPolicy(
        arch="gfx950",
        link="pcie",
        world_size=2,
        oneshot=Window(0, None),
        mesh=None,
        ring=Window(768 * KiB, None),
    ),
    FamilyPolicy(
        arch="gfx950",
        link="pcie",
        world_size=4,
        oneshot=Window(0, None),
        mesh=Window(256 * KiB, 16 * MiB),
        ring=Window(16 * MiB, None),
    ),
    FamilyPolicy(
        arch="gfx950",
        link="pcie",
        world_size=8,
        oneshot=Window(0, None),
        mesh=Window(128 * KiB, None),
        ring=None,
    ),
)

_FUSED_POLICY_BY_KEY = _index(FUSED_FAMILY_POLICIES)


# Level 2: configuration ladders
#
# The tables are keyed ``(arch, link, world_size, hidden)``, with
# ``hidden=None`` for the default ladder; ``FUSED_QR_ROW_ATOMS`` by ``(arch,
# link, world_size, algorithm, hidden)``.

# The environment variable that names another ladder file.
FUSED_LADDERS_ENV = "AITER_FLY_AR_FUSED_LADDERS"
FUSED_LADDERS_JSON = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "configs",
    "comm",
    "fused_allreduce_ladders.json",
)
FUSED_LADDERS_SCHEMA_VERSION = 1

# The quantized fused algorithms, whose entries carry ``atoms_per_row``.
FUSED_QR_ALGORITHMS = ("mesh", "ring")

_BYTES_RE = re.compile(r"^\s*(\d+)\s*(B|KiB|MiB)?\s*$")
_BYTE_UNITS = {None: 1, "B": 1, "KiB": KiB, "MiB": MiB}


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_bytes(value, where: str) -> int:
    if _is_int(value) and value >= 0:
        return value
    m = _BYTES_RE.match(value) if isinstance(value, str) else None
    if m is None:
        raise ValueError(
            f"{where}: expected a non-negative integer or '<n> KiB|MiB', "
            f"got {value!r}"
        )
    return int(m[1]) * _BYTE_UNITS[m[2]]


# A malformed ladder file raises ``ValueError`` whatever is wrong with it,
# wrong JSON types included, so a caller handles one exception type.


def _check_keys(obj, where: str, required, optional=()) -> None:
    if not isinstance(obj, dict):
        got = type(obj).__name__
        raise ValueError(f"{where}: expected an object, got {got}")  # noqa: TRY004
    keys = {k for k in obj if not k.startswith("_")}
    missing = sorted(set(required) - keys)
    unknown = sorted(keys - set(required) - set(optional))
    if missing:
        raise ValueError(f"{where}: missing {missing}")
    if unknown:
        raise ValueError(f"{where}: unknown {unknown}")


def _check_in(value, legal, where: str) -> None:
    if not _is_int(value) or value not in legal:
        raise ValueError(f"{where}: must be one of {legal}, got {value!r}")


def _check_grid_cap(rung, where: str) -> None:
    if not _is_int(rung.grid_cap) or rung.grid_cap < 1:
        raise ValueError(f"{where}.grid_cap: must be positive, got {rung.grid_cap!r}")


def _check_oneshot_rung(rung: FusedOneShotRung, where: str) -> None:
    _check_in(rung.atoms, SUPPORTED_ATOMS, f"{where}.atoms")
    _check_in(rung.split, SUPPORTED_SPLITS, f"{where}.split")
    _check_grid_cap(rung, where)
    if rung.fanout not in FANOUT_ORDERS:
        raise ValueError(
            f"{where}.fanout: must be one of {FANOUT_ORDERS}, got {rung.fanout!r}"
        )


def _two_shot_check(
    super_tiles, *, low_latency: bool, by_handshake=None, knobs: bool = False
):
    """The rung check of a fused family. *by_handshake*, if given, maps a
    handshake to the super-tiles legal on it, and replaces *super_tiles*."""

    def check(rung: FusedTwoShotRung, where: str) -> None:
        legal = super_tiles if by_handshake is None else by_handshake(rung.handshake)
        _check_in(rung.super_tile, legal, f"{where}.super_tile")
        _check_grid_cap(rung, where)
        if rung.knobs != DEFAULT_MESH_KNOBS and not knobs:
            raise ValueError(
                f"{where}.knobs: only a mesh rung takes tuning knobs, got "
                f"{str(rung.knobs)!r}"
            )
        if not isinstance(rung.low_latency, bool):
            msg = f"{where}.low_latency: must be true or false"
            raise ValueError(msg)  # noqa: TRY004
        if rung.low_latency and not (low_latency and rung.super_tile == 1):
            raise ValueError(
                f"{where}.low_latency: only a mesh rung with super_tile=1 can be a "
                "low-latency build"
            )
        if rung.handshake not in HANDSHAKES:
            raise ValueError(
                f"{where}.handshake: must be one of {HANDSHAKES}, got "
                f"{rung.handshake!r}"
            )

    return check


# The rung record and the rung check of each family in the file.
_FUSED_FAMILIES = {
    "oneshot": (FusedOneShotRung, _check_oneshot_rung),
    "mesh": (
        FusedTwoShotRung,
        _two_shot_check(
            SUPER_TILES,
            low_latency=True,
            by_handshake=mesh_super_tiles,
            knobs=True,
        ),
    ),
    "ring": (FusedTwoShotRung, _two_shot_check(RING_SUPER_TILES, low_latency=False)),
}


def _parse_rungs(raw, cls, check, where: str) -> tuple:
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{where}.rungs: expected a non-empty list")
    all_fields = dataclasses.fields(cls)
    names = [f.name for f in all_fields if f.default is dataclasses.MISSING]
    optional = {f.name: f.default for f in all_fields if f.name not in names}
    rungs = []
    for i, fields in enumerate(raw):
        rw = f"{where}.rungs[{i}]"
        _check_keys(fields, rw, names, optional)
        values = {name: fields[name] for name in names}
        values.update({k: fields.get(k, v) for k, v in optional.items()})
        values["min_bytes"] = _parse_bytes(values["min_bytes"], f"{rw}.min_bytes")
        if "knobs" in fields:
            raw_knobs = fields["knobs"]
            if not isinstance(raw_knobs, str):
                raise ValueError(
                    f"{rw}.knobs: expected a string like 'stripe=full;fanout=peer', "
                    f"got {raw_knobs!r}"
                )
            try:
                values["knobs"] = MeshKnobs.parse(raw_knobs)
            except ValueError as exc:
                raise ValueError(f"{rw}.knobs: {exc}") from None
        try:
            rung = cls(**values)
        except ValueError as exc:
            raise ValueError(f"{rw}: {exc}") from None
        check(rung, rw)
        rungs.append(rung)
    floors = [r.min_bytes for r in rungs]
    if floors[0] != 0 or floors != sorted(set(floors)):
        raise ValueError(
            f"{where}: min_bytes must start at 0 and increase, got {floors}"
        )
    return tuple(rungs)


def _check_pull_rung(rung: FusedPullRung, where: str) -> None:
    _check_in_str(rung.kernel, PULL_KERNELS, f"{where}.kernel")
    for name in ("wave", "hoist"):
        if not isinstance(getattr(rung, name), bool):
            raise ValueError(f"{where}.{name}: must be true or false")  # noqa: TRY004
    if rung.kernel != "pull" and rung.wave:
        raise ValueError(f"{where}.wave: only a pull rung hands off per wave")
    if rung.kernel == "stream":
        _check_in(rung.rows_per_wg, PULL_STREAM_ROWS_PER_WG, f"{where}.rows_per_wg")
    elif rung.rows_per_wg or not rung.hoist:
        raise ValueError(f"{where}: rows_per_wg and hoist are for a stream rung")


def _check_in_str(value, legal, where: str) -> None:
    if value not in legal:
        raise ValueError(f"{where}: must be one of {legal}, got {value!r}")


def _parse_hidden(key: str, where: str) -> int:
    if not key.isdigit() or int(key) <= 0 or str(int(key)) != key:
        raise ValueError(f"{where}: a width is a positive integer, got {key!r}")
    return int(key)


def _no_duplicate_keys(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate key {key!r}")
        out[key] = value
    return out


@dataclass(frozen=True)
class FusedLadders:
    """The fused ladders of one file, as ``load_fused_ladders`` reads them.

    ``oneshot``, ``mesh`` and ``ring`` map ``(arch, link, world_size, hidden)``
    to a ladder, ``hidden=None`` being the default. ``row_atoms`` maps ``(arch,
    link, world_size, algorithm, hidden)`` to ``atoms_per_row`` for the entries
    that set it.
    """

    oneshot: dict[tuple, tuple[FusedOneShotRung, ...]]
    mesh: dict[tuple, tuple[FusedTwoShotRung, ...]]
    ring: dict[tuple, tuple[FusedTwoShotRung, ...]]
    row_atoms: dict[tuple, int | None]
    # The pull ladders, by ``(arch, link, world_size, hidden)``: a width
    # without an entry is not served by the pull schedule (there is no default
    # ladder, its kernels are built per width).
    pull: dict[tuple, tuple[FusedPullRung, ...]] = dataclasses.field(
        default_factory=dict
    )


def load_fused_ladders(path: str) -> FusedLadders:
    """Read and check the fused ladder file at *path*. Raises ``ValueError``,
    naming the entry, on anything the engines could not build."""
    with open(path) as f:
        try:
            doc = json.load(f, object_pairs_hook=_no_duplicate_keys)
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"{path}: {exc}") from None
    _check_keys(doc, path, ("schema_version", "platforms"))
    if doc["schema_version"] != FUSED_LADDERS_SCHEMA_VERSION:
        raise ValueError(
            f"{path}: schema_version {doc['schema_version']!r}, expected "
            f"{FUSED_LADDERS_SCHEMA_VERSION}"
        )
    if not isinstance(doc["platforms"], list):
        raise ValueError(f"{path}: platforms must be a list")  # noqa: TRY004

    tables = {family: {} for family in _FUSED_FAMILIES}
    pull_tables = {}
    row_atoms = {}
    for i, plat in enumerate(doc["platforms"]):
        where = f"{path}: platforms[{i}]"
        _check_keys(
            plat, where, ("arch", "link", "world_size", *_FUSED_FAMILIES), ("pull",)
        )
        arch, link, ws = plat["arch"], plat["link"], plat["world_size"]
        if arch not in SUPPORTED_ARCHS:
            raise ValueError(f"{where}.arch: must be one of {SUPPORTED_ARCHS}")
        if not _is_int(ws):
            raise ValueError(f"{where}.world_size: expected an integer, got {ws!r}")
        try:
            _check_platform(arch, link, ws)
        except ValueError as exc:
            raise ValueError(f"{where}: {exc}") from None
        cell = (arch, link, ws)
        if (*cell, None) in tables["oneshot"]:
            raise ValueError(f"{where}: duplicate platform {arch}/{link}/TP{ws}")
        where = f"{path}: {arch}/{link}/TP{ws}"

        for family, (cls, check) in _FUSED_FAMILIES.items():
            fw = f"{where}.{family}"
            spec = plat[family]
            _check_keys(spec, fw, ("default",), ("hidden",))
            by_width = spec.get("hidden", {})
            if not isinstance(by_width, dict):
                raise ValueError(f"{fw}.hidden: expected an object")  # noqa: TRY004
            entries = [(None, spec["default"], f"{fw}.default")]
            entries += [
                (_parse_hidden(key, f"{fw}.hidden"), entry, f"{fw}.hidden.{key}")
                for key, entry in by_width.items()
                if not key.startswith("_")
            ]
            qr = family in FUSED_QR_ALGORITHMS
            for hidden, entry, ew in entries:
                _check_keys(entry, ew, ("rungs",), ("atoms_per_row",) if qr else ())
                rungs = _parse_rungs(entry["rungs"], cls, check, ew)
                named = {r.handshake for r in rungs if hasattr(r, "handshake")}
                if len(named) > 1:
                    raise ValueError(
                        f"{ew}: every rung must name one handshake, got "
                        f"{sorted(named)}"
                    )
                if link != "xgmi" and any(
                    getattr(r, "low_latency", False) for r in rungs
                ):
                    raise ValueError(
                        f"{ew}: a low-latency rung is only for xgmi: the build "
                        "has not been measured on other links, where it ran "
                        "slower than the default"
                    )
                if family == "oneshot" and hidden is None:
                    splits = sorted({r.split for r in rungs} - {1})
                    if splits:
                        raise ValueError(
                            f"{ew}: the default ladder runs at every width, so it "
                            f"does not split (split=1), got split={splits}"
                        )
                tables[family][(*cell, hidden)] = rungs
                if "atoms_per_row" in entry:
                    apr = entry["atoms_per_row"]
                    # The ring normalizes one reduce-scatter chunk at a time, so
                    # its row fits in one; the mesh normalizes the gathered
                    # tile, so its row may span a whole tile of 8 atoms.
                    span = 8 if family == "mesh" else 8 // ws
                    if apr is not None and (not _is_int(apr) or apr < 1 or span % apr):
                        what = (
                            "a tile's 8 atoms"
                            if family == "mesh"
                            else f"a rank's reduce-scatter chunk of {span} atoms"
                        )
                        raise ValueError(
                            f"{ew}.atoms_per_row: must divide {what}, got {apr!r}"
                        )
                    row_atoms[(*cell, family, hidden)] = apr
        if "pull" in plat:
            pw = f"{where}.pull"
            spec = plat["pull"]
            _check_keys(spec, pw, ("hidden",))
            if not isinstance(spec["hidden"], dict):
                raise ValueError(f"{pw}.hidden: expected an object")
            for key, entry in spec["hidden"].items():
                if key.startswith("_"):
                    continue
                hidden = _parse_hidden(key, f"{pw}.hidden")
                ew = f"{pw}.hidden.{key}"
                _check_keys(entry, ew, ("rungs",))
                pull_tables[(*cell, hidden)] = _parse_rungs(
                    entry["rungs"], FusedPullRung, _check_pull_rung, ew
                )
    return FusedLadders(row_atoms=row_atoms, pull=pull_tables, **tables)


def fused_ladders_path() -> str:
    """The fused ladder file: ``AITER_FLY_AR_FUSED_LADDERS``, or the shipped
    one when it is unset."""
    return os.environ.get(FUSED_LADDERS_ENV, "").strip() or FUSED_LADDERS_JSON


def _load_fused_ladders() -> FusedLadders:
    path = fused_ladders_path()
    if path != FUSED_LADDERS_JSON:
        logger.info(
            "FlyDSL all-reduce: fused ladders from %s=%s", FUSED_LADDERS_ENV, path
        )
    return load_fused_ladders(path)


FUSED_LADDERS = _load_fused_ladders()
FUSED_ONESHOT_LADDER = FUSED_LADDERS.oneshot
FUSED_MESH_ST_LADDER = FUSED_LADDERS.mesh
FUSED_RING_ST_LADDER = FUSED_LADDERS.ring
FUSED_QR_ROW_ATOMS = FUSED_LADDERS.row_atoms
FUSED_PULL_LADDER = FUSED_LADDERS.pull


def _fused_ladder(table: dict, name: str, arch, link: str, world_size: int, hidden):
    """*hidden*'s ladder in *table*, or the platform's default ladder when the
    width has none of its own or *hidden* is None."""
    arch = detect_arch() if arch is None else arch
    _check_platform(arch, link, int(world_size))
    cell = (arch, link, int(world_size))
    if hidden is not None:
        rungs = table.get((*cell, int(hidden)))
        if rungs is not None:
            return rungs
    rungs = table.get((*cell, None))
    if rungs is None:
        raise NoPolicyError(f"no {name} ladder for {arch}/{link}/TP{world_size}")
    return rungs


def fused_oneshot_ladder(
    *, world_size: int, link: str, arch: str | None = None, hidden: int | None = None
) -> tuple[FusedOneShotRung, ...]:
    """The fused one-shot rungs for *(arch, link, world_size)* at *hidden*:
    the width's own ladder, or the default one. *arch* defaults to this host's.

    A split rung (``split > 1``) is returned as the same rung unsplit unless
    ``AITER_FLY_AR_FUSED_SPLIT=1`` (``fused_split_enabled``): its atoms, grid cap
    and fanout stay, so the unsplit build is the rung's own geometry with the
    whole row on one workgroup.
    """
    rungs = _fused_ladder(
        FUSED_ONESHOT_LADDER, "fused one-shot", arch, link, world_size, hidden
    )
    if fused_split_enabled():
        return rungs
    return tuple(dataclasses.replace(r, split=1) for r in rungs)


def fused_mesh_st_ladder(
    *, world_size: int, link: str, arch: str | None = None, hidden: int | None = None
) -> tuple[FusedTwoShotRung, ...]:
    """The fused mesh rungs for *(arch, link, world_size)* at *hidden*: the
    width's own ladder, or the default one. *arch* defaults to this host's."""
    return _fused_ladder(
        FUSED_MESH_ST_LADDER, "fused mesh", arch, link, world_size, hidden
    )


def fused_ring_st_ladder(
    *, world_size: int, link: str, arch: str | None = None, hidden: int | None = None
) -> tuple[FusedTwoShotRung, ...]:
    """The fused ring rungs for *(arch, link, world_size)* at *hidden*: the
    width's own ladder, or the default one. *arch* defaults to this host's."""
    return _fused_ladder(
        FUSED_RING_ST_LADDER, "fused ring", arch, link, world_size, hidden
    )


def fused_pull_ladder(
    *, world_size: int, link: str, arch: str | None = None, hidden: int
) -> tuple[FusedPullRung, ...] | None:
    """The pull rungs for *(arch, link, world_size)* at *hidden*, or None when
    the width has none: the pull schedule serves only the widths with a ladder
    of their own."""
    arch = detect_arch() if arch is None else arch
    _check_platform(arch, link, int(world_size))
    return FUSED_PULL_LADDER.get((arch, link, int(world_size), int(hidden)))


def fused_pull_hiddens(
    *, world_size: int, link: str, arch: str | None = None
) -> tuple[int, ...]:
    """The widths with a pull ladder, sorted."""
    arch = detect_arch() if arch is None else arch
    cell = (arch, link, int(world_size))
    return tuple(sorted(k[3] for k in FUSED_PULL_LADDER if k[:3] == cell))


def fused_qr_row_atoms(
    *,
    world_size: int,
    algorithm: str,
    link: str,
    arch: str | None = None,
    hidden: int | None = None,
) -> int | None:
    """``atoms_per_row`` of a fused *algorithm* build at *hidden*, or None for
    the widest workgroup the row allows. A width whose entry does not set it
    takes the default's."""
    arch = detect_arch() if arch is None else arch
    key = (arch, link, int(world_size), str(algorithm))
    if hidden is not None and (*key, int(hidden)) in FUSED_QR_ROW_ATOMS:
        return FUSED_QR_ROW_ATOMS[(*key, int(hidden))]
    return FUSED_QR_ROW_ATOMS.get((*key, None))


def fused_ladder_hiddens(
    *, world_size: int, link: str, arch: str | None = None
) -> tuple[int, ...]:
    """The widths with a ladder of their own in any fused family, sorted."""
    arch = detect_arch() if arch is None else arch
    cell = (arch, link, int(world_size))
    return tuple(
        sorted(
            {
                key[3]
                for table in (
                    FUSED_ONESHOT_LADDER,
                    FUSED_MESH_ST_LADDER,
                    FUSED_RING_ST_LADDER,
                )
                for key in table
                if key[:3] == cell and key[3] is not None
            }
        )
    )


def fused_platform_ladders(
    *, world_size: int, link: str, arch: str | None = None
) -> tuple:
    """Fused ladders for this platform. Two ranks build the same
    fused engines at every width exactly when this is equal on both."""
    kw = {"world_size": world_size, "link": link, "arch": arch}
    pull = tuple(
        (hidden, fused_pull_ladder(**kw, hidden=hidden))
        for hidden in fused_pull_hiddens(**kw)
    )
    # Cells without a pull ladder keep the shape they had before the pull
    # schedule: a trailing ``("pull", ...)`` entry exists only where one does.
    return tuple(
        (
            hidden,
            fused_oneshot_ladder(**kw, hidden=hidden),
            fused_mesh_st_ladder(**kw, hidden=hidden),
            fused_ring_st_ladder(**kw, hidden=hidden),
            *(
                fused_qr_row_atoms(**kw, algorithm=alg, hidden=hidden)
                for alg in FUSED_QR_ALGORITHMS
            ),
        )
        for hidden in (None, *fused_ladder_hiddens(**kw))
    ) + ((("pull", pull),) if pull else ())


# Host and environment

# Comma-separated hidden sizes to build the fused engines for at startup. The
# fused wire layout depends on the width, so a width cannot be built until it
# is known, and building inside a HIP graph capture is not possible.
FUSED_HIDDENS_ENV = "AITER_FLY_AR_FUSED_HIDDENS"

# The prefix of the fused window overrides, ``<prefix>_<ALG>_{MIN,MAX}_BYTES``.
FUSED_ENV_PREFIX = "AITER_FLY_AR_FUSED"

# ``1`` lets the fused one-shot ladder split a token row over several
# workgroups (its ``split`` rungs). Opt-in: unset, ``0`` and anything else run
# every rung unsplit, one workgroup per row.
FUSED_SPLIT_ENV = "AITER_FLY_AR_FUSED_SPLIT"


def fused_split_enabled() -> bool:
    """Whether ``AITER_FLY_AR_FUSED_SPLIT=1`` allows split fused one-shot rows."""
    return os.environ.get(FUSED_SPLIT_ENV, "").strip() == "1"


def fused_hiddens(extra: tuple[int, ...] = ()) -> tuple[int, ...]:
    """Widths to build the fused engines for up front, sorted and deduped.

    ``AITER_FLY_AR_FUSED_HIDDENS`` plus *extra*. Sorted so every rank builds in
    the same order: each build is a collective.
    """
    out = {int(h) for h in extra if int(h) > 0}
    raw = os.environ.get(FUSED_HIDDENS_ENV, "")
    for tok in raw.replace(" ", "").split(","):
        if not tok:
            continue
        try:
            val = int(tok)
        except ValueError:
            logger.warning(
                "FlyDSL all-reduce: ignoring %r in %s, expected an integer",
                tok,
                FUSED_HIDDENS_ENV,
            )
            continue
        if val > 0:
            out.add(val)
    return tuple(sorted(out))


# Level 1: resolution


def fused_family_policy(*, arch: str, link: str, world_size: int) -> FamilyPolicy:
    """The fused table row for *(arch, link, world_size)*, without overrides."""
    _check_platform(arch, link, int(world_size))
    row = _FUSED_POLICY_BY_KEY.get((arch, link, int(world_size)))
    if row is None:
        raise NoPolicyError(
            f"no FlyDSL fused all-reduce policy for {arch}/{link}/TP{world_size}"
        )
    return row


def resolve_fused_policy(
    *, world_size: int, arch: str | None = None, link: str | None = None
) -> FamilyPolicy:
    """The fused policy of this rank, with the
    ``AITER_FLY_AR_FUSED_<ALG>_{MIN,MAX}_BYTES`` overrides applied.

    Select with ``quantized=True`` when quantization is on
    (``AITER_QUICK_REDUCE_QUANTIZATION=INT4``).
    """
    row = fused_family_policy(
        arch=detect_arch() if arch is None else arch,
        link=resolve_link(link),
        world_size=world_size,
    )
    return apply_env_overrides(row, prefix=FUSED_ENV_PREFIX)
