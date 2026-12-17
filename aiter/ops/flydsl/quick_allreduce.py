# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host launch for gfx942/gfx950 TP∈{2,4,8} INT4/INT5/INT6 all-reduce.

Public types ``FlyQuickAllReduce`` (plain) and ``FlyQuickAllReduceRMSNorm``
(fused with residual-add + RMSNorm), with two interchangeable schedules selected
by ``algorithm``. Both are two-shot -- reduce-scatter then all-gather -- so
they are named for the topology of each lap instead:

* ``"mesh"`` the default: fanout to all N-1 peers, twice.
* ``"ring"`` 2(N-1) single-destination hops.
* ``"pull"`` (``FlyQuickAllReduceRMSNorm`` only) exact bf16 rows read in place
  from the ranks' CUDA-graph-registered inputs: no codec, no ladder
  (``pull_allreduce_rmsnorm``).

Super-tile ST∈{1,8} on the mesh, ST∈{1,8,16,32} on the ring. INT4 nibble,
INT5 nibble+1-bit plane, or INT6 bit-plane pair, all with group-16 E5M2
scales. INT5 is mesh-only. Payload HBM is bf16.

The kernel configuration comes from a tuning ladder of ``TwoShotRung``, keyed
on ``(arch, link, world_size)`` in ``allreduce_policy``.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.distributed as dist
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr.typing import Float32, Int32, Int64, Stream

from aiter.jit.utils.chip_info import get_lds_capacity_bytes

from .allreduce_policy import (
    LOW_LATENCY_BLOCK,
    AG_CODECS,
    DEFAULT_MESH_KNOBS,
    HANDSHAKES,
    HIER_CODECS,
    HIER_LOCAL_SCHEDULES,
    HIER_SUPER_TILES,
    HIER_X_CODEC,
    INBOX_MEMORY_MODES,
    MESH_CODECS,
    MIN_BATCH_BLOCKS,
    PAD_MASK_MAX_BYTES,
    PULL_CODECS,
    RING_SUPER_TILES,
    RS_CODECS,
    SUPER_TILES,
    FusedTwoShotRung,
    HierRung,
    MeshKnobs,
    NoPolicyError,
    TwoShotRung,
    Window,
    default_codecs,
    fused_mesh_st_ladder,
    fused_pull_hiddens,
    fused_pull_ladder,
    fused_qr_row_atoms,
    fused_ring_st_ladder,
    hier_st_ladder,
    mesh_st_ladder,
    mesh_super_tiles,
    quantized_floor,
    resolve_fused_policy,
    resolve_link,
    ring_st_ladder,
    select_rung,
)
from .comm_collectives_host_shared import (
    _cuda_index,
    _StEngine,
    _validate_ipc_process_group,
    check_build_outside_capture,
    check_fused_aliasing,
    check_launch_outside_capture,
    check_payload,
    check_resident_grid,
    check_world_size,
    clamp_grid_cap,
    grid_is_resident,
    inbox_bytes_of,
    kernel_symbol,
    load_launcher,
    payload_probes,
    probe_peer_topology,
    require_arch,
    resident_waves_per_eu,
    resolve_inbox_flags,
)
from .kernels.comm.quick_allreduce_fusions import (
    mxfp4_scale_shape,
    quick_reduce_padded_row_block_options,
    quick_reduce_row_block_at,
    quick_reduce_row_block_for,
    quick_reduce_row_block_options,
)
from .kernels.comm.quick_allreduce_hier import (
    check_groups,
    hier_lds_bytes,
    make_quick_allreduce_hier_kernel,
)
from .kernels.comm.quick_allreduce_mesh import (
    ls_geometry,
    DEFAULT_DIVISOR,
    make_quick_allreduce_mesh_kernel,
    mesh_fanout_fits,
    mesh_lds_bytes,
)
from .kernels.comm.quick_allreduce_ring import (
    make_quick_allreduce_ring_kernel,
)
from .kernels.comm.transport import (
    ATOMS,
    WAVE,
    WORLD,
    has_release_fence,
)
from .kernels.tensor_shim import _run_compiled

logger = logging.getLogger("aiter")


def _pin_handshake(rung, handshake):
    """*rung* on *handshake*, in the plain and the fused engine alike.

    The mesh knobs need the Lamport handshake, so pinning another one resets a
    tuned rung to the default knobs, and says so.
    """
    if handshake == "lamport" or rung.knobs.is_default():
        return dataclasses.replace(rung, handshake=handshake)
    logger.info(
        "handshake=%r drops the mesh knobs %s of the rung from %d B",
        handshake,
        rung.knobs,
        rung.min_bytes,
    )
    return dataclasses.replace(rung, handshake=handshake, knobs=DEFAULT_MESH_KNOBS)


# The sum is restored in fp16 before the bf16 store, by scaling each group's
# dequant step (group scale * 1/bias) by the divisor. With the E5M2 group
# scale every fp16 extremum fits at divisor 1, so the divisor is opt-in and the
# scale range no longer sets these bounds. The smallest step is 2**-15 (INT4
# and INT6 alike, see Codec.scale_min_e5); at DIVISOR_MIN it is restored as
# 2**-19, an fp16 subnormal that still holds the 2-bit mantissa exactly
# (subnormal spacing 2**-24). Inputs are divided by the divisor before the
# first pack, so restored values keep the input's magnitude at DIVISOR_MAX.
DIVISOR_MIN = 2.0**-4
DIVISOR_MAX = 128.0


def _check_divisor(divisor: float) -> float:
    """One shared positive divisor. ``1`` disables the scaling."""
    msg = (
        f"FlyQuickAllReduce divisor must be a finite float in "
        f"[{DIVISOR_MIN:g}, {DIVISOR_MAX:g}], got {divisor!r}"
    )
    try:
        value = float(divisor)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(msg) from exc
    if not math.isfinite(value) or not DIVISOR_MIN <= value <= DIVISOR_MAX:
        raise ValueError(msg)
    return value


@dataclass(frozen=True)
class _Algorithm:
    """One all-reduce schedule, plus the host-side policy that tunes it."""

    name: str
    build: Callable[..., dict]
    super_tiles: tuple[int, ...]
    rs_codecs: tuple[str, ...]
    ag_codecs: tuple[str, ...]
    # ``(*, world_size, link, arch) -> (TwoShotRung, ...)``: the tuning ladder.
    st_ladder: Callable[..., tuple[TwoShotRung, ...]]
    # The same for the fused (all-reduce + RMSNorm) build.
    fused_st_ladder: Callable[..., tuple[FusedTwoShotRung, ...]]
    # ``(block, world_size, codec) -> bool``: whether a fused row-sized block
    # can build; None when every row geometry can.
    fused_block_ok: Callable[[int, int, str], bool] | None = None
    # Whether the plain kernel takes the shared ``divisor`` as its last argument.
    has_divisor: bool = False
    # Whether the schedule carries one wire format on both laps (the mesh).
    single_codec: bool = False
    # Whether the schedule reads the ranks' inputs in place (registered CUDA-graph
    # inputs, bf16 on the wire) instead of exchanging packets through an inbox.
    # Such a schedule is fused-only: it has no plain kernel, no ladder and no
    # super-tile, and ``FlyQuickAllReduceRMSNorm`` hands it to its own engine.
    registered: bool = False
    # ``(block, world_size, codec) -> bytes``: LDS of one plain workgroup, to
    # bound the persistent grid by LDS residency as well as by VGPRs; None
    # when the VGPR table is the tighter bound for every codec.
    lds_bytes: Callable[[int, int, str], int] | None = None
    # Whether ``build`` takes ``knobs`` (``MeshKnobs``) and ``lds_bytes`` the
    # ``lds_bufs=`` keyword: the mesh does, the ring takes only the defaults.
    has_knobs: bool = False
    # Whether the schedule needs the host split into socket groups (the
    # hierarchical one): its build then takes ``groups``, ``x_codec``,
    # ``local_rs`` and ``local_ag``, and its ladder holds ``HierRung``s.
    hierarchical: bool = False


def _build_mesh(
    *,
    world_size,
    rank,
    super_tile,
    grid,
    inbox_memory,
    rs_codec,
    ag_codec,
    block=None,
    fusion="none",
    hidden=None,
    h_pad=None,
    mxfp4=False,
    low_latency=False,
    handshake="flag",
    knobs=DEFAULT_MESH_KNOBS,
    tile_atoms=None,
):
    if rs_codec != ag_codec:
        raise ValueError(
            f"mesh algorithm has one wire format for both laps, got "
            f"rs_codec={rs_codec!r} != ag_codec={ag_codec!r}"
        )
    return make_quick_allreduce_mesh_kernel(
        world_size=world_size,
        super_tile=super_tile,
        grid=grid,
        inbox_memory=inbox_memory,
        codec=rs_codec,
        block=block,
        rank=rank,
        fusion=fusion,
        hidden=hidden,
        h_pad=h_pad,
        mxfp4=mxfp4,
        low_latency=low_latency,
        handshake=handshake,
        knobs=knobs,
        tile_atoms=tile_atoms,
    )


def _no_fused_ladder(*, world_size, link, arch=None, hidden=None):
    raise NoPolicyError("the hierarchical all-reduce has no fused build")


def _no_ladder(**_):
    return ()


ALGORITHMS = {
    "mesh": _Algorithm(
        name="mesh",
        build=_build_mesh,
        super_tiles=SUPER_TILES,
        rs_codecs=MESH_CODECS,
        ag_codecs=MESH_CODECS,
        st_ladder=mesh_st_ladder,
        fused_st_ladder=fused_mesh_st_ladder,
        fused_block_ok=mesh_fanout_fits,
        has_divisor=True,
        single_codec=True,
        lds_bytes=mesh_lds_bytes,
        has_knobs=True,
    ),
    "ring": _Algorithm(
        name="ring",
        build=make_quick_allreduce_ring_kernel,
        super_tiles=RING_SUPER_TILES,
        rs_codecs=RS_CODECS,
        ag_codecs=AG_CODECS,
        st_ladder=ring_st_ladder,
        fused_st_ladder=fused_ring_st_ladder,
    ),
    "hier": _Algorithm(
        name="hier",
        build=make_quick_allreduce_hier_kernel,
        super_tiles=HIER_SUPER_TILES,
        rs_codecs=HIER_CODECS,
        ag_codecs=HIER_CODECS,
        st_ladder=hier_st_ladder,
        fused_st_ladder=_no_fused_ladder,
        hierarchical=True,
    ),
    "pull": _Algorithm(
        name="pull",
        build=None,
        super_tiles=(),
        rs_codecs=PULL_CODECS,
        ag_codecs=PULL_CODECS,
        st_ladder=_no_ladder,
        fused_st_ladder=_no_ladder,
        single_codec=True,
        registered=True,
    ),
}


def _resolve_codecs(algo, world_size, rs_codec, ag_codec):
    """Codecs for one engine: explicit argument > ``default_codecs``.

    ``None`` means "not specified", and the caller is expected to pass it
    whenever it wants the schedule's own default rather than a pinned wire
    format. That distinction matters from TP4, where the ring's reduce-scatter
    lap defaults to INT6: an explicit ``rs_codec="int4"`` there is a real
    downgrade, not a restatement of the default.

    A codec the selected schedule cannot build raises.

    The mesh is single-codec: ``rs_codec`` and ``ag_codec`` follow each other,
    so give either one and the other takes the same value, and giving two
    different values raises. It stays on INT4 unless a caller names another
    format, so the ring's INT6 reduce-scatter default does not leak into it.
    """
    if algo.single_codec:
        if rs_codec is not None and ag_codec is not None and rs_codec != ag_codec:
            raise ValueError(
                f"{algo.name} algorithm carries one wire format, got "
                f"rs_codec={rs_codec!r} != ag_codec={ag_codec!r}"
            )
        rs_codec = ag_codec = rs_codec if rs_codec is not None else ag_codec

    rs_default, ag_default = default_codecs(algo.name, world_size)

    def _pick(requested, default, supported, label):
        if requested is None:
            return default
        if requested not in supported:
            raise ValueError(
                f"{label} must be one of {supported} for "
                f"algorithm={algo.name!r}, got {requested!r}"
            )
        return requested

    resolved_rs = _pick(rs_codec, rs_default, algo.rs_codecs, "rs_codec")
    resolved_ag = _pick(ag_codec, ag_default, algo.ag_codecs, "ag_codec")
    return resolved_rs, resolved_ag


def _as_hier_rung(rung: TwoShotRung, local_rs, local_ag) -> HierRung:
    """*rung* as a ``HierRung``. A plain ``TwoShotRung`` runs the mesh on both
    local laps at the default codecs, on the Lamport handshake, the only one
    the hierarchical kernel has; *local_rs* and *local_ag*, when not None,
    replace the rung's schedules."""
    if not isinstance(rung, HierRung):
        rung = HierRung(
            min_bytes=rung.min_bytes,
            super_tile=rung.super_tile,
            grid_cap=rung.grid_cap,
            block=rung.block,
            knobs=rung.knobs,
        )
    return dataclasses.replace(
        rung,
        local_rs=local_rs or rung.local_rs,
        local_ag=local_ag or rung.local_ag,
    )


def _engine_sort_key(key: tuple) -> tuple:
    """A total order on engine keys that every rank computes alike: ``None``
    sorts as ``""`` and ``MeshKnobs`` by its string form."""
    return tuple(
        "" if v is None else str(v) if isinstance(v, MeshKnobs) else v for v in key
    )


def _hier_codecs(requested, rung: HierRung, group_size: int):
    """``(rs, x, ag)`` codecs of the engine for *rung*: the caller's
    *requested* ``(rs, x, ag)``, else the rung's, else the defaults
    (``HierRung``)."""
    rs, x, ag = requested
    return (
        rs or rung.rs_codec or default_codecs(rung.local_rs, group_size)[0],
        x or rung.x_codec or HIER_X_CODEC,
        ag or rung.ag_codec or default_codecs(rung.local_ag, group_size)[1],
    )


def _check_inbox_agrees(resolved_inbox: str, group) -> None:
    """Raise unless every rank in *group* resolved the same inbox memory.

    The Lamport inbox holds 3 or 4 buffers (2 or 3 on the ring) by this memory
    type, so a rank that resolved another one would lay its slots out
    differently from its peers.
    """
    memory_id = INBOX_MEMORY_MODES.index(resolved_inbox)
    bounds = torch.tensor([memory_id, -memory_id], dtype=torch.int64)
    dist.all_reduce(bounds, op=dist.ReduceOp.MAX, group=group)
    if int(bounds[0]) != -int(bounds[1]):
        raise ValueError(
            f"the ranks resolved different inbox memory (this rank: "
            f"{resolved_inbox!r}); set inbox_memory or the link environment "
            f"the same on every rank"
        )


def batches_publishes(inbox_memory: str, algorithm: str, link: str) -> bool:
    """Whether ``FlyQuickAllReduce`` batches publishes into super-tiles.

    Always with a release fence, where every publish is an L2 writeback. The
    PCIe ring batches without one too: each of its ``2(N-1)`` hops ends in a
    handshake that is a PCIe round trip whether or not a writeback precedes it.
    """
    return has_release_fence(inbox_memory) or (algorithm == "ring" and link == "pcie")


class FlyQuickAllReduce:
    """IPC inbox + flag buffer and launch wrapper for ``quick_allreduce_mesh``.

    Requires a non-NCCL, single-node process group for IPC metadata exchange.

    ``algorithm`` selects the schedule. Both are two-shot -- reduce-scatter
    then all-gather -- so they are named for the topology of each lap:

    * ``"mesh"``: each rank pushes to every one of the ``N-1``
      peers, twice. Two hops. Optimal on a meshed xGMI node.
    * ``"ring"``: ``2(N-1)`` hops, each a single contiguous run into exactly
      one peer's inbox. Same wire volume (``2(N-1)/N`` of the payload), traded
      for per-destination locality. Optimal for large messages on PCIe.
    * ``"hier"``: for hosts whose ranks split into two uniform groups (the
      CPU sockets of a two-socket PCIe host). A reduce-scatter inside each
      group, an exchange between partner ranks of the two groups, and an
      all-gather inside each group; only the exchange crosses groups.
      ``groups`` gives the split; by default it is detected from the KFD
      topology (``probe_peer_topology``), and a host that does not split
      raises. ``x_codec`` is the wire format of the exchange. Each rung of
      the ladder (``HierRung``) picks the mesh or the ring for each local
      lap, and its codecs; ``local_rs`` and ``local_ag`` pin one schedule,
      and ``rs_codec``, ``x_codec`` and ``ag_codec`` one codec, on every
      rung. It runs the Lamport handshake only.

    ``rs_codec`` and ``ag_codec`` are the wire formats of the ring's two laps.
    The reduce-scatter lap requantizes ``N-1`` times and it defaults to ``"int6"``
    from TP4, where INT4 would cost too much accuracy. The all-gather lap forwards
    bytes verbatim and contributes a single quantization, so it defaults to ``"int4"``
    everywhere.

    ``inbox_memory`` selects how the IPC inbox is allocated:

    * ``"auto"`` (default) -- ``uncached`` on hosts with xGMI peer links,
      ``finegrained`` on PCIe-attached hosts, decided from the KFD topology.
      TP2 is ``uncached`` on PCIe too: one remote peer cannot collapse.
    * ``"uncached"`` -- correct everywhere, but peer writes collapse on PCIe.
    * ``"finegrained"`` -- device-coherent, full PCIe rate. Cacheable, so each
      publish writes the payload back from the writer's L2 with a release fence
      before the flag goes out write-through (``sc0 sc1``).

    ``min_bytes`` is the payload below which ``allreduce`` refuses to run,
    defaulting to where the policy's mesh and ring windows start
    (``quantized_floor``).

    ``link`` selects the tuning ladder and is detected from the KFD topology
    when not given. ``ladder`` replaces the tuning ladder of the policy, for
    tests that run other configurations. Both schedules specialise their
    binary to this rank, so the JIT symbol carries an ``_r<n>_`` field.

    ``handshake`` is how a receiver learns that a packet has landed:
    ``"flag"``, a colour written after the drained payload, or ``"lamport"``,
    the packet words themselves against a sentinel (see
    ``allreduce_policy.HANDSHAKES``). ``None`` (default) takes the ladder's
    (``TwoShotRung.handshake``); a value replaces it on every rung.

    ``payload_range=(lo, hi)`` is the payload bytes (inclusive) the caller
    routes to this object, a dispatcher's policy window. Only the engines
    those payloads select are built, so a rung outside the window holds no
    inbox, and ``allreduce`` refuses a payload outside it. ``None`` (default)
    builds every rung of the ladder and its ST=1 fallback.
    """

    def __init__(
        self,
        *,
        group,
        device,
        rank: int,
        world_size: int,
        inbox_memory: str = "auto",
        min_bytes: int | None = None,
        algorithm: str,
        rs_codec: str | None = None,
        ag_codec: str | None = None,
        link: str | None = None,
        ladder: tuple[TwoShotRung, ...] | None = None,
        handshake: str | None = None,
        x_codec: str | None = None,
        groups=None,
        local_rs: str | None = None,
        local_ag: str | None = None,
        payload_range: tuple[int, int] | None = None,
    ):
        check_world_size(world_size)
        if handshake is not None and handshake not in HANDSHAKES:
            raise ValueError(
                f"handshake must be one of {HANDSHAKES}, got {handshake!r}"
            )
        if algorithm not in ALGORITHMS:
            raise ValueError(
                f"algorithm must be one of {tuple(ALGORITHMS)}, got {algorithm!r}"
            )
        algo = ALGORITHMS[algorithm]
        if algo.registered:
            raise ValueError(
                f"algorithm={algorithm!r} is fused-only: use FlyQuickAllReduceRMSNorm"
            )
        link = resolve_link(link)
        # A hierarchical engine resolves its codecs per rung; the request is
        # kept for that.
        requested_codecs = (rs_codec, x_codec, ag_codec)
        rs_codec, ag_codec = _resolve_codecs(algo, int(world_size), rs_codec, ag_codec)
        if not algo.hierarchical and any(
            v is not None for v in (x_codec, groups, local_rs, local_ag)
        ):
            raise ValueError(
                "x_codec, groups, local_rs and local_ag are for algorithm='hier' only"
            )
        for label, sched in (("local_rs", local_rs), ("local_ag", local_ag)):
            if sched is not None and sched not in HIER_LOCAL_SCHEDULES:
                raise ValueError(
                    f"{label} must be one of {HIER_LOCAL_SCHEDULES}, got {sched!r}"
                )
        _validate_ipc_process_group(
            group, rank=int(rank), world_size=world_size, owner="FlyQuickAllReduce"
        )
        arch = require_arch(owner="FlyQuickAllReduce")
        self._device_index = _cuda_index(device, owner="FlyQuickAllReduce")
        # The hierarchical schedule's extra build arguments.
        build_kw = {}
        self.x_codec = None
        self.groups = None
        self.local_rs = self.local_ag = None
        if algo.hierarchical:
            if x_codec is not None and x_codec not in HIER_CODECS:
                raise ValueError(
                    f"x_codec must be one of {HIER_CODECS}, got {x_codec!r}"
                )
            if groups is None:
                topo = probe_peer_topology(
                    group,
                    rank=int(rank),
                    world_size=int(world_size),
                    device_index=self._device_index,
                )
                if len(topo.groups) != 2:
                    raise ValueError(
                        f"algorithm='hier' needs the ranks to split into two "
                        f"uniform groups; the topology ({topo.source}) gives "
                        f"{topo.groups}"
                    )
                groups = topo.groups
            groups = check_groups(groups, int(world_size))
            self.groups = groups
            build_kw = {"groups": groups}
        if ladder is None:
            ladder = algo.st_ladder(world_size=world_size, link=link, arch=arch)
        if not ladder:
            raise ValueError("ladder must have at least one rung")
        if handshake is None:
            named = {r.handshake for r in ladder}
            if len(named) != 1:
                raise ValueError(
                    f"every rung of a ladder must name one handshake, got {named}"
                )
            (handshake,) = named
        if algo.hierarchical and handshake != "lamport":
            raise ValueError(
                f"algorithm={algorithm!r} runs the Lamport handshake only, got "
                f"handshake={handshake!r}"
            )
        ladder = tuple(_pin_handshake(r, handshake) for r in ladder)
        if not algo.has_knobs:
            for r in ladder:
                if not r.knobs.is_default():
                    raise ValueError(
                        f"algorithm={algorithm!r} takes no mesh tuning knobs, "
                        f"got {str(r.knobs)!r}"
                    )
        if algo.hierarchical:
            ladder = tuple(_as_hier_rung(r, local_rs, local_ag) for r in ladder)
        inbox_flags, resolved_inbox = resolve_inbox_flags(
            inbox_memory, world_size, link
        )
        _check_inbox_agrees(resolved_inbox, group)
        self.group = group
        self.device = torch.device("cuda", self._device_index)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.link = link
        self.inbox_memory = resolved_inbox
        self.algorithm = algorithm
        self.handshake = handshake
        self.rs_codec = rs_codec
        self.ag_codec = ag_codec
        self._algo = algo
        self._has_launched = False
        cu_count = self._cu_count = int(
            torch.cuda.get_device_properties(self._device_index).multi_processor_count
        )
        lds_capacity = get_lds_capacity_bytes(arch)

        self._batch_publishes = batches_publishes(resolved_inbox, algorithm, link)

        self.min_bytes = (
            quantized_floor(world_size=world_size, link=link, arch=arch)
            if min_bytes is None
            else int(min_bytes)
        )
        if self.min_bytes < 0:
            raise ValueError(f"min_bytes must be non-negative, got {self.min_bytes}")

        # One engine per distinct ``engine_key`` -- ``(super_tile, block,
        # knobs)``, and on a hierarchical rung ``(super_tile, block)`` plus its
        # local schedules and codecs (``HierRung.engine_key``) -- keyed that way
        # in ``_by_cfg``. Each key tail also gets an ST=1 engine: _pick_cfg
        # falls back to it when a payload has fewer tiles than the chosen
        # super-tile, and the fallback has to share the rung's block -- a
        # different tile size would change the tile count it was picked for --
        # and the rest of its key, so a tuned rung stays on its tuned kernel
        # and a hierarchical one on its local schedules. Engines are built
        # in a fixed order because each does its own IPC handle exchange, which
        # is a collective -- ranks disagreeing on the order would deadlock.
        #
        # The rungs go in first so an ST=1 that the ladder *sites* keeps its own
        # cap. Only then is the fallback filled in, and at the smallest cap
        # among its rungs rather than at the global default: the fallback fires
        # only when a payload has fewer tiles than the super-tile it would
        # otherwise take, so ``_grid_x`` there is bounded by that super-tile
        # (<= 32) with a release fence, and by the chosen rung's own cap without
        # one -- under 128 either way. Seeding it with the 1216 default instead
        # built a 194 MiB inbox to launch at most 32 blocks into, and did it on
        # every object ever constructed.
        #
        # With a ``payload_range`` only the engines its payloads select are
        # built (``_routed_keys``).
        caps = {}
        rungs = {}
        for r in ladder:
            caps.setdefault(r.engine_key, r.grid_cap)
            rungs.setdefault(r.engine_key[1:], r)
        for tail in {key[1:] for key in list(caps)}:
            caps.setdefault(
                (1, *tail), min(c for key, c in caps.items() if key[1:] == tail)
            )
        self._payload_range = None
        if payload_range is not None:
            lo, hi = (int(v) for v in payload_range)
            self._payload_range = (lo, hi)
            routed = self._routed_keys(ladder, lo, hi)
            caps = {key: cap for key, cap in caps.items() if key in routed}
            if not caps:
                raise ValueError(
                    f"payload_range {lo}..{hi} B holds no valid payload size"
                )
        self._ladder = ladder
        self._by_cfg = {}
        try:
            with torch.cuda.device(self._device_index):
                # Knobs sort by their string form, and a hierarchical key may
                # hold None (a default codec) where another holds a name: the
                # order only has to be a total one that every rank shares, which
                # the collective setup below needs.
                for key in sorted(caps, key=_engine_sort_key):
                    st, b = key[0], key[1]
                    rung = rungs[key[1:]]
                    kn = rung.knobs
                    eng_rs, eng_ag = rs_codec, ag_codec
                    if algo.hierarchical:
                        eng_rs, eng_x, eng_ag = _hier_codecs(
                            requested_codecs, rung, len(self.groups[0])
                        )
                        build_kw.update(
                            local_rs=rung.local_rs,
                            local_ag=rung.local_ag,
                            x_codec=eng_x,
                        )
                    # A persistent kernel deadlocks if it launches more workgroups
                    # than fit, and the ranks have to agree on the number: take the
                    # minimum across the group so a heterogeneous node converges.
                    grid = clamp_grid_cap(
                        caps[key],
                        arch=arch,
                        # The hierarchical kernel's registers are those of a
                        # mesh over one group.
                        world_size=(
                            len(self.groups[0])
                            if algo.hierarchical
                            else self.world_size
                        ),
                        super_tile=st,
                        cu_count=cu_count,
                        block=b,
                        handshake=handshake,
                        **({"codec": rs_codec} if algo.single_codec else {}),
                    )
                    if algo.hierarchical:
                        wg_lds = hier_lds_bytes(
                            b,
                            len(self.groups[0]),
                            eng_rs,
                            eng_x,
                            eng_ag,
                            rung.local_rs,
                            rung.local_ag,
                        )
                        grid = min(grid, max(1, lds_capacity // wg_lds) * cu_count)
                    if algo.lds_bytes is not None:
                        # The VGPR table assumes INT4's rank-tile; a wider
                        # codec can run out of LDS first.
                        wg_lds = algo.lds_bytes(
                            b, self.world_size, rs_codec, lds_bufs=kn.lds_bufs
                        )
                        grid = min(grid, max(1, lds_capacity // wg_lds) * cu_count)
                    shared_grid = torch.tensor(grid, dtype=torch.int64)
                    dist.all_reduce(shared_grid, op=dist.ReduceOp.MIN, group=group)
                    spec = algo.build(
                        world_size=self.world_size,
                        rank=self.rank,
                        super_tile=st,
                        grid=int(shared_grid.item()),
                        inbox_memory=resolved_inbox,
                        rs_codec=eng_rs,
                        ag_codec=eng_ag,
                        block=b,
                        handshake=handshake,
                        **({"knobs": kn} if algo.has_knobs else {}),
                        **build_kw,
                    )
                    if spec["lds_bytes"] > lds_capacity:
                        raise ValueError(
                            f"{algorithm} (rs_codec={eng_rs}, ag_codec={eng_ag}) "
                            f"at block={b} needs "
                            f"{spec['lds_bytes']} B of LDS, over the "
                            f"{lds_capacity} B {arch} has"
                        )
                    self._by_cfg[key] = _StEngine(
                        spec=spec,
                        group=self.group,
                        rank=self.rank,
                        world_size=self.world_size,
                        inbox_flags=inbox_flags,
                    )
        except Exception:
            self.close()
            raise

        # The first built rung's shape, reported as this object's own; on a
        # hierarchical engine its codecs and local schedules too.
        first = next(r for r in ladder if r.engine_key in self._by_cfg)
        self.super_tile, self.block = first.super_tile, first.block
        primary = self._by_cfg[first.engine_key]
        if algo.hierarchical:
            self.rs_codec = primary.spec["rs_codec"]
            self.x_codec = primary.spec["x_codec"]
            self.ag_codec = primary.spec["ag_codec"]
            self.local_rs, self.local_ag = first.local_rs, first.local_ag
        self.buf_bytes = primary.buf_bytes
        self.lds_bytes = primary.lds_bytes
        self.tile_bytes = primary.tile_bytes
        self.tile_fp16 = primary.tile_fp16
        self.rank_tile_bytes = primary.rank_tile_bytes
        self.wire_tile_bytes = primary.wire_tile_bytes

    @property
    def inbox_bytes(self) -> int:
        """IPC inbox bytes this object holds on this rank."""
        return inbox_bytes_of(self._by_cfg.values())

    def _routed_keys(self, ladder, lo: int, hi: int) -> set:
        """The engine keys ``_pick_cfg`` can return for a payload of
        ``lo..hi`` bytes (inclusive), before any engine is built.

        A rung's ST=1 fallback counts only if some payload in the range has
        too few tiles for the rung's super-tile. Without publish batching
        ``_pick_cfg`` compares the tiles with the engine's grid, which is
        not agreed on yet; the rung's ``grid_cap`` bounds it from above, so
        the fallback is kept wherever it could be taken.
        """
        keys = set()
        for nbytes in payload_probes([r.min_bytes for r in ladder], lo, hi):
            rung = select_rung(ladder, nbytes)
            keys.add(rung.engine_key)
            if rung.super_tile == 1:
                continue
            enough = rung.super_tile if self._batch_publishes else rung.grid_cap + 1
            if self._num_tiles(nbytes, rung.block) < enough:
                keys.add((1, *rung.engine_key[1:]))
        return keys

    def _ladder_cfg(self, live_bytes: int) -> tuple:
        """The engine key the ladder assigns to *live_bytes*
        (``TwoShotRung.engine_key``, ``HierRung.engine_key``).

        Publishes per rank are ``num_tiles / ST * 2(N-1)`` and cost a full L2
        writeback each, so a bigger payload wants a bigger ST -- but ST also
        divides the block count, so it cannot simply be maximised. The rungs
        and the measurements behind them are in ``MESH_ST_LADDER`` and
        ``RING_ST_LADDER``.
        """
        return select_rung(self._ladder, live_bytes).engine_key

    @staticmethod
    def _num_tiles(live_bytes: int, block: int) -> int:
        tile_bytes = int(block) * ATOMS * 16
        return max(1, (live_bytes + tile_bytes - 1) // tile_bytes)

    def _pick_cfg(self, live_bytes: int) -> tuple[tuple, int]:
        """Engine key for a *live_bytes* payload, and its tile count.

        The ladder chooses the rung, which fixes the block and so the tile
        count; the tile count then only has to confirm there is a whole
        super-tile to take, falling back to the same block's ST=1 engine when
        there is not.
        """

        key = self._ladder_cfg(live_bytes)
        want, b = key[0], key[1]
        num_tiles = self._num_tiles(live_bytes, b)
        if want == 1:
            st = 1
        elif self._batch_publishes:
            st = want if num_tiles >= want else 1
        else:
            st = want if num_tiles > self._by_cfg[key].grid else 1
        return (st, *key[1:]), num_tiles

    def _grid_x(self, num_tiles: int, super_tile: int, grid: int) -> int:
        """Blocks to launch for *num_tiles* tiles under *super_tile*.

        *grid* is the compile-time cap of the engine that will run, which is
        per-super-tile once a ladder is in play -- the wire buffer scales with
        ``ST * grid``, so a high rung pairs a large ST with a small cap.

        Batching publishes only pays if a block actually owns a super-tile's
        worth of work: ST=8 across 448 blocks holding one tile each still
        publishes per tile. Hand each block a full super-tile instead, which
        cuts publishes to ``num_tiles / ST`` per phase.
        """
        if self._batch_publishes and super_tile != 1:
            batched = max(-(-num_tiles // super_tile), MIN_BATCH_BLOCKS)
            num_tiles = min(num_tiles, batched)
        return max(1, min(num_tiles, grid))

    def _launch_args(
        self,
        eng: _StEngine,
        inp_ptr,
        out_ptr,
        stream,
        *,
        live_bytes,
        num_tiles,
        divisor: float = DEFAULT_DIVISOR,
    ):
        if stream is None:
            stream = Stream(torch.cuda.current_stream(self._device_index))
        elif not isinstance(stream, Stream):
            stream = Stream(stream)
        return (
            Int32(self.rank),
            Int64(live_bytes),
            Int32(num_tiles),
            Int64(inp_ptr),
            Int64(out_ptr),
            *(Int64(p) for p in eng.peer_args(WORLD)),
            Int64(eng.colors_ptr()),
            Int32(self._grid_x(num_tiles, eng.super_tile, eng.grid)),
            *((Float32(divisor),) if self._algo.has_divisor else ()),
            stream,
        )

    def _launch_eng(
        self,
        eng: _StEngine,
        inp,
        out,
        stream,
        *,
        live_bytes: int,
        divisor: float = DEFAULT_DIVISOR,
    ) -> None:
        num_tiles = max(1, (live_bytes + eng.tile_bytes - 1) // eng.tile_bytes)
        args = self._launch_args(
            eng,
            int(inp.data_ptr()),
            int(out.data_ptr()),
            stream,
            live_bytes=live_bytes,
            num_tiles=num_tiles,
            divisor=divisor,
        )
        # A launch may still be using the raw HIP allocations when Python drops
        # the communicator. Keep cleanup conservative even if launch raises.
        self._has_launched = True
        with torch.cuda.device(self._device_index):
            if getattr(eng.launch, "_cf", None) is not None:
                _run_compiled(eng.launch, *args)
                return
            # First call: load without launching and make sure that the grid
            # fits, then launch under the hints the binary is keyed on.
            hints = self._load_checked(eng, args)
            with CompilationContext.compile_hints(hints):
                _run_compiled(eng.launch, *args)

    def _load_checked(self, eng, args) -> dict:
        """Compile and load *eng* for *args* without launching it, so that its
        whole persistent grid is resident, and return the compile hints of
        that binary.

        ``clamp_grid_cap`` sizes the grid from tables measured on the mesh. A
        binary that does not fit it would hang. It is compiled again under the
        waves-per-EU floor of its grid (``resident_waves_per_eu``) instead,
        which makes the compiler cap its registers. Raises if even the floor does
        not fit. FlyDSL keys its JIT cache on the hints, so every compile of the
        engine has to run under the hints returned here.
        """
        if eng.compile_hints is not None:
            return eng.compile_hints
        compiled = load_launcher(eng.launch, *args)
        hints = {}
        if not grid_is_resident(compiled, grid=eng.grid, cu_count=self._cu_count):
            hints = {
                "waves_per_eu": resident_waves_per_eu(
                    grid=eng.grid, block=eng.block, cu_count=self._cu_count
                )
            }
            # The handle is the binary this compile resolved to, so the check
            # holds even when the hinted compile is served from a cache.
            with CompilationContext.compile_hints(hints):
                compiled = load_launcher(eng.launch, *args)
            check_resident_grid(
                eng.launch,
                compiled,
                grid=eng.grid,
                cu_count=self._cu_count,
                owner="FlyQuickAllReduce",
            )
            logger.info(
                "FlyQuickAllReduce: %s does not fit %d persistent workgroups on "
                "%d CUs; compiled under waves_per_eu=%d instead",
                kernel_symbol(eng.launch),
                eng.grid,
                self._cu_count,
                hints["waves_per_eu"],
            )
        eng.compile_hints = hints
        return hints

    def cfgs_for(self, lo: int, hi: int) -> list[tuple]:
        """``_by_cfg`` keys a payload of ``lo..hi`` bytes (inclusive) can
        select, in build order."""
        if self._payload_range is not None:
            lo = max(lo, self._payload_range[0])
            hi = min(hi, self._payload_range[1])
        floors = [rung.min_bytes for rung in self._ladder]
        picked = {self._pick_cfg(n)[0] for n in payload_probes(floors, lo, hi)}
        return [key for key in self._by_cfg if key in picked]

    def preload(self, *, payload_range=None) -> None:
        """JIT-compile engine binaries and load them onto the device, without
        launching any of them.

        ``payload_range=(lo, hi)`` takes only the binaries ``allreduce`` would
        run for a payload of ``lo..hi`` bytes (inclusive); ``None`` takes every
        one. The ladder builds engines for the whole size range, while a
        dispatcher routes only its own window here, so the rest never run.

        Local to this rank, not a collective. ``QuickAllReduce`` calls it once
        at init, via ``preload_fly_engines``, to keep JIT compiles and module
        loads out of HIP graph capture; the op tests call it before timing or
        correctness checks begin.
        """
        keys = self._by_cfg if payload_range is None else self.cfgs_for(*payload_range)
        with torch.cuda.device(self._device_index):
            for key in keys:
                eng = self._by_cfg[key]
                args = self._launch_args(eng, 0, 0, None, live_bytes=0, num_tiles=0)
                self._load_checked(eng, args)

    def close(self):
        engines = getattr(self, "_by_cfg", None)
        if not engines:
            return
        with torch.cuda.device(self._device_index):
            if getattr(self, "_has_launched", False):
                torch.cuda.synchronize(self._device_index)
                self._has_launched = False
            for eng in engines.values():
                eng.close()
            engines.clear()

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001
            # Destructors must not raise, especially during interpreter shutdown.
            return

    def variant(self, nbytes: int) -> str:
        """Identity of the binary an *nbytes* payload would actually run."""
        cfg, num_tiles = self._pick_cfg(int(nbytes))
        eng = self._by_cfg[cfg]
        grid_x = self._grid_x(num_tiles, eng.super_tile, eng.grid)
        return f"{kernel_symbol(eng.launch)}/grid_x{grid_x}"

    def is_beneficial(self, nbytes: int) -> bool:
        """Whether *nbytes* is large enough for this kernel to be worth using.

        Callers with a fallback should route anything smaller to it; see
        ``quantized_floor``. ``allreduce`` refuses payloads below the
        threshold rather than silently running them slowly.
        """
        return int(nbytes) >= self.min_bytes

    def _check_divisor_supported(self, divisor: float) -> None:
        """A divisor other than 1 needs the mesh schedule's INT4 wire format."""
        if divisor != DEFAULT_DIVISOR and (
            not self._algo.has_divisor or "int4" not in (self.rs_codec, self.ag_codec)
        ):
            raise ValueError(
                "FlyQuickAllReduce divisor is only supported by the mesh "
                f"algorithm with the int4 codec, got algorithm={self.algorithm!r}, "
                f"rs_codec={self.rs_codec!r}, ag_codec={self.ag_codec!r}"
            )

    def allreduce(self, inp, out, stream=None, divisor: float = DEFAULT_DIVISOR):
        """Two-shot INT4 all-reduce into ``out``.

        ``stream=None`` uses the current PyTorch stream on this device.
        ``divisor`` defaults to 1, which keeps the previous INT4 result.
        Loaded values are divided by it before the first pack, and the
        finished sum is multiplied by it once. Every rank must pass the same
        divisor; this is not checked, and a mismatch silently gives each rank
        a different result. Only the mesh schedule with the INT4 codec takes
        a divisor other than 1.
        """
        divisor = _check_divisor(divisor)
        self._check_divisor_supported(divisor)
        live_bytes = check_payload(
            inp, out, device_index=self._device_index, owner="FlyQuickAllReduce"
        )
        if live_bytes == 0:
            return
        if not self.is_beneficial(live_bytes):
            raise ValueError(
                f"FlyQuickAllReduce.allreduce got a {live_bytes} B payload, "
                f"below the {self.min_bytes} B floor: at decode sizes this "
                "kernel saves a few microseconds on a collective that is not "
                "the bottleneck, and charges ~36 dB of SQNR for them. Route "
                "small messages to an exact all-reduce, or pass min_bytes=0 "
                "to override."
            )
        if self._payload_range is not None and not (
            self._payload_range[0] <= live_bytes <= self._payload_range[1]
        ):
            raise ValueError(
                f"FlyQuickAllReduce.allreduce got a {live_bytes} B payload, "
                f"outside the payload_range {self._payload_range} its engines "
                "were built for"
            )
        cfg, _num_tiles = self._pick_cfg(live_bytes)
        self._launch_eng(
            self._by_cfg[cfg],
            inp,
            out,
            stream,
            live_bytes=live_bytes,
            divisor=divisor,
        )


class QuickAllReduceInt4(FlyQuickAllReduce):
    """vLLM alias, which builds ``QuickAllReduceInt4(group=, device=, rank=,
    world_size=)`` and calls ``compile``, ``allreduce`` and ``close`` on it.
    ``algorithm`` defaults to ``"mesh"``. ``min_bytes`` defaults to 0, as the
    old class had no floor: vLLM picks the payloads it sends on its own. Use
    ``FlyQuickAllReduce`` in new code and remove this class once vLLM is updated
    to use the Aiter communication dispatcher interface.
    """

    def __init__(self, *, algorithm: str = "mesh", min_bytes: int | None = 0, **kwargs):
        super().__init__(algorithm=algorithm, min_bytes=min_bytes, **kwargs)

    def compile(self, inp=None, out=None) -> None:
        """Old interface to JIT-compile and load the kernels. The arguments are ignored."""
        self.preload()


class FlyQuickAllReduceRMSNorm:
    """Quantized all-reduce fused with residual-add and RMSNorm.

    Per token row::

        acc = allreduce(input)         (quantized wire, dequantized to fp16)
        acc = float(bf16(acc))         (deliberate: matches the unfused path)
        acc += residual_in
        residual_out = bf16(acc)
        out = bf16(acc * rsqrt(sum(acc^2)/hidden + eps) * weight)

    The mesh runs its epilogue once per tile, as a
    tail after the all-gather, on values already in registers -- so it collects
    the two saved HBM passes and nothing else changes. The ring runs it inside
    the ``2(N-1)``-op pipeline, once per chunk, putting barriers and norm
    arithmetic between one receive and the next.

    Unlike ``FlyQuickAllReduce`` the *geometry* depends on ``hidden``, not just
    the epilogue -- the block is sized so one 16 B atom is one token row (see
    ``quick_allreduce_fusions.quick_reduce_row_block``). A new hidden therefore
    needs a new engine, and building one is a collective (IPC handle exchange).
    Engines are built lazily on first use, which is safe because TP ranks enter
    a collective with the same shape in lockstep; pass ``hiddens=(...)`` to
    build them up front instead.

    Supported widths are multiples of 1024 up to 8192 -- 7168 and 5120
    included.

    ``link`` selects the super-tile ladder (``FUSED_MESH_ST_LADDER``,
    ``FUSED_RING_ST_LADDER``), as in ``FlyQuickAllReduce``, and is detected
    from the KFD topology when not given. Each width runs its own ladder and
    ``atoms_per_row`` from the policy, or the policy's default ones when it has
    none for the width. ``min_bytes`` is the payload below which
    ``allreduce_rmsnorm`` refuses to run, defaulting to where the fused
    policy's mesh and ring windows start (``quantized_floor``).

    ``super_tile`` and ``grid_cap`` each override that field on every rung of
    every width's ladder, and ``block`` or ``atoms_per_row`` the row geometry
    of every width; the knobs left unset keep the policy's values.
    """

    #: Fused launches are capped at one workgroup per CU. That is not a
    #: performance choice: a block spins on flags written by the *same block id*
    #: on every peer, so every launched block must be resident on every rank at
    #: once or the ranks deadlock. At one workgroup per CU that needs no
    #: residency model -- either a single workgroup fits, or HIP fails the
    #: launch out of resources, which is loud and immediate. It costs nothing
    #: here: both ST ladders already cap the grid at 128, and a 14-wave fused
    #: workgroup puts more waves on a CU than the 4-wave plain one does at the
    #: same block count.
    WGS_PER_CU = 1

    #: The low-latency build trades that margin for parallelism: it is compiled
    #: for two resident workgroups per CU (``_compile_hints``), which the same
    #: argument covers -- HIP fails the launch if they do not fit -- so its grid
    #: may reach twice the CU count.
    LOW_LATENCY_WGS_PER_CU = 2

    def __init__(
        self,
        *,
        group,
        device,
        rank: int,
        world_size: int,
        algorithm: str,
        super_tile: int | None = None,
        grid_cap: int | None = None,
        inbox_memory: str = "auto",
        batch_publishes: bool | None = None,
        min_bytes: int | None = None,
        max_bytes: int | None = None,
        rs_codec: str | None = None,
        ag_codec: str | None = None,
        block: int | None = None,
        atoms_per_row: int | None = None,
        hiddens: tuple[int, ...] = (),
        link: str | None = None,
        low_latency: bool | None = None,
        handshake: str | None = None,
        tuning: MeshKnobs | str | None = None,
        tile_atoms: int | None = None,
    ):
        check_world_size(world_size)
        if handshake is not None and handshake not in HANDSHAKES:
            raise ValueError(
                f"handshake must be one of {HANDSHAKES}, got {handshake!r}"
            )
        link = resolve_link(link)
        if algorithm not in ALGORITHMS:
            raise ValueError(
                f"algorithm must be one of {tuple(ALGORITHMS)}, got {algorithm!r}"
            )
        algo = ALGORITHMS[algorithm]
        if algo.hierarchical:
            raise ValueError(
                f"FlyQuickAllReduceRMSNorm has no {algorithm!r} build; use "
                "'mesh' or 'ring'"
            )
        # The mesh also takes 2 and 4 on the Lamport handshake, which a rung may
        # name without the pin; the kernel build rejects them on a flag one.
        legal_st = (
            mesh_super_tiles("lamport") if algorithm == "mesh" else algo.super_tiles
        )
        if super_tile is not None and super_tile not in legal_st:
            raise ValueError(
                f"super_tile must be one of {legal_st} for "
                f"algorithm={algorithm!r}, got {super_tile!r}"
            )
        rs_codec, ag_codec = _resolve_codecs(algo, int(world_size), rs_codec, ag_codec)
        _validate_ipc_process_group(
            group,
            rank=int(rank),
            world_size=world_size,
            owner="FlyQuickAllReduceRMSNorm",
        )
        arch = require_arch(owner="FlyQuickAllReduceRMSNorm")
        if algo.registered:
            self._init_registered(
                group=group,
                device=device,
                rank=rank,
                world_size=world_size,
                algorithm=algorithm,
                rs_codec=rs_codec,
                ag_codec=ag_codec,
                link=link,
                arch=arch,
                min_bytes=min_bytes,
                max_bytes=max_bytes,
            )
            return
        if grid_cap is not None and int(grid_cap) < 1:
            raise ValueError(f"grid_cap must be positive, got {grid_cap}")

        inbox_flags, resolved_inbox = resolve_inbox_flags(
            inbox_memory, world_size, link
        )
        _check_inbox_agrees(resolved_inbox, group)
        self._device_index = _cuda_index(device, owner="FlyQuickAllReduceRMSNorm")
        self.group = group
        self.device = torch.device("cuda", self._device_index)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.algorithm = algorithm
        self.link = link
        self.rs_codec = rs_codec
        self.ag_codec = ag_codec
        self.inbox_memory = resolved_inbox
        self.arch = arch
        # The fused MXFP4 quantization uses gfx950's scaled fp4 convert.
        self.supports_mxfp4 = arch == "gfx950"
        # Threads per block, or None for the policy's ``atoms_per_row``. It is
        # not a free knob: one workgroup covers one token row.
        if block is not None and atoms_per_row is not None:
            raise ValueError("pin block or atoms_per_row, not both")
        self.block = None if block is None else int(block)
        self.atoms_per_row = None if atoms_per_row is None else int(atoms_per_row)
        # Widths whose requested ``atoms_per_row`` was substituted, logged once.
        self._apr_substituted: set[int] = set()
        self._algo = algo
        self._inbox_flags = inbox_flags
        self._has_launched = False
        self._lds_capacity = get_lds_capacity_bytes(arch)
        self._cu_count = int(
            torch.cuda.get_device_properties(self._device_index).multi_processor_count
        )
        self._batch_publishes = (
            has_release_fence(resolved_inbox)
            if batch_publishes is None
            else bool(batch_publishes)
        )
        # The ceiling is None because nothing here pushes the whole payload to
        # every peer.
        self.min_bytes = (
            quantized_floor(world_size=world_size, link=link, arch=arch, fused=True)
            if min_bytes is None
            else int(min_bytes)
        )
        if self.min_bytes < 0:
            raise ValueError(f"min_bytes must be non-negative, got {self.min_bytes}")
        self.max_bytes = max_bytes

        # A pinned ``super_tile`` or ``grid_cap`` overrides that field on every
        # rung of every width's ladder.
        self._pins = {
            name: int(value)
            for name, value in (("super_tile", super_tile), ("grid_cap", grid_cap))
            if value is not None
        }
        # ``low_latency`` pins the low-latency build (True) or the occupancy-pinned
        # one (False) on every rung; None keeps the ladder's own choice.
        if low_latency is not None:
            if low_latency and (algorithm != "mesh" or super_tile not in (None, 1)):
                raise ValueError(
                    "the low-latency build is a mesh build with super_tile=1"
                )
            self._pins["low_latency"] = bool(low_latency)
            if low_latency:
                self._pins["super_tile"] = 1
        # ``handshake`` replaces the ladder's on every rung; None keeps it.
        if handshake is not None:
            self._pins["handshake"] = handshake
        # ``tuning`` (``MeshKnobs`` or its string form) replaces the knobs of
        # every rung; None keeps the ladder's own. Mesh only, Lamport only
        # (``FusedTwoShotRung`` checks the latter when the pin is applied).
        if tuning is not None:
            tuning = MeshKnobs.parse(tuning)
            if algorithm != "mesh" and not tuning.is_default():
                raise ValueError(
                    f"algorithm={algorithm!r} takes no mesh tuning knobs, got "
                    f"{str(tuning)!r}"
                )
            self._pins["knobs"] = tuning
        # ``tile_atoms`` pins the lane-split build
        # (``FusedTwoShotRung.tile_atoms``) on every rung, at the pinned
        # ``block``; None keeps each rung's own.
        self.tile_atoms = None
        if tile_atoms is not None:
            if algorithm != "mesh" or self.block is None:
                raise ValueError("tile_atoms needs algorithm='mesh' and a pinned block")
            self.tile_atoms = int(tile_atoms)
            self._pins["tile_atoms"] = self.tile_atoms
        # hidden -> (that width's ladder, its grid cap per
        # (super-tile, low_latency, knobs, block, tile_atoms)).
        self._ladders: dict[
            int,
            tuple[
                tuple, dict[tuple[int, bool, MeshKnobs, int | None, int | None], int]
            ],
        ] = {}

        # (hidden, super_tile, mxfp4, low_latency, knobs, block, tile_atoms) ->
        # (engine, spec). MXFP4 builds, low-latency builds and each rung block
        # and tile_atoms are separate engines, built on first use.
        self._by_cfg: dict[tuple, tuple] = {}
        try:
            for h in sorted({int(x) for x in hiddens}):
                self._build_hidden(h)
        except Exception:
            self.close()
            raise

    #: The engine of a registered schedule (``algorithm="pull"``), which has
    #: none of the inbox / ladder / geometry state below; ``None`` otherwise.
    _registered_engine = None
    #: The lane-split mesh's atoms per tile (prototype pin), or None.
    tile_atoms = None

    def _init_registered(
        self,
        *,
        group,
        device,
        rank,
        world_size,
        algorithm,
        rs_codec,
        ag_codec,
        link,
        arch,
        min_bytes,
        max_bytes,
    ):
        """A schedule that reads registered inputs in place: it keeps its own
        engine (``pull_allreduce_rmsnorm``) behind this class's methods. Its
        wire is bf16 (``rs_codec == ag_codec == "bf16"``), so there is no
        quantization floor, ladder, super-tile or inbox geometry."""
        from .pull_allreduce_rmsnorm import PullAllReduceRMSNorm

        self.group = group
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.algorithm = algorithm
        self.link = link
        self.rs_codec = rs_codec
        self.ag_codec = ag_codec
        self.inbox_memory = "uncached"
        self.arch = arch
        self.supports_mxfp4 = False
        # The window and the rungs come from the fused policy. An explicit
        # ``min_bytes`` / ``max_bytes`` (inclusive) moves the window as the
        # ``AITER_FLY_AR_FUSED_PULL_{MIN,MAX}_BYTES`` overrides do.
        row = resolve_fused_policy(world_size=int(world_size), arch=arch, link=link)
        window = row.pull_window()
        if window is None:
            raise NoPolicyError(
                f"the pull schedule is disabled on {arch}/{link}/TP{world_size}"
            )
        if min_bytes is not None or max_bytes is not None:
            window = Window(
                window.min if min_bytes is None else int(min_bytes),
                window.max if max_bytes is None else int(max_bytes) + 1,
            )
        self.min_bytes = window.min
        self.max_bytes = None if window.max is None else window.max - 1
        self._by_cfg = {}
        self._registered_engine = PullAllReduceRMSNorm(
            group=group,
            device=device,
            rank=rank,
            world_size=world_size,
            window=window,
            ladders={
                h: fused_pull_ladder(
                    world_size=int(world_size), link=link, arch=arch, hidden=h
                )
                for h in fused_pull_hiddens(
                    world_size=int(world_size), link=link, arch=arch
                )
            },
        )
        self.device = self._registered_engine.device

    def capture(self):
        """Context manager around every graph capture, on every rank, for a
        registered schedule: the calls recorded inside have their inputs
        registered when it exits. A schedule that does not read the inputs in
        place has nothing to register."""
        if self._registered_engine is None:
            return contextlib.nullcontext()
        return self._registered_engine.capture()

    def accepts(
        self,
        inp,
        residual_in,
        weight,
        gemma_norm: bool = False,
        out=None,
        residual_out=None,
        mxfp8: bool = False,
    ) -> bool:
        """Whether ``allreduce_rmsnorm`` (``mxfp8``: ``allreduce_rmsnorm_mxfp8``) would serve this call now
        (``out`` / ``residual_out`` are the caller's destinations, if any). Never raises.

        The mesh and the ring serve any call their geometry has a build for. A
        registered schedule serves only ``gemma_norm`` calls recorded inside
        ``capture()`` on a graph capture, for the widths and rows its tiers
        cover."""
        eng = self._registered_engine
        if eng is None:
            return not mxfp8
        return bool(gemma_norm) and eng.accepts(
            inp, residual_in, weight, out, residual_out, mxfp8=mxfp8
        )

    # -- engine construction -------------------------------------------------

    @functools.cached_property
    def _supports_hidden(self) -> dict[int, bool]:
        return {}

    @staticmethod
    def _tile_bytes(
        block: int, atoms_per_row: int, hidden: int, tile_atoms: int | None = None
    ) -> int:
        """HBM bytes of one tile: ``ATOMS / atoms_per_row`` rows of *hidden*,
        or ``block`` threads of ``tile_atoms`` atoms on a lane-split build."""
        if tile_atoms is not None:
            return int(block) * int(tile_atoms) * 16
        return ATOMS // atoms_per_row * int(hidden) * 2

    def _tile_atoms_for(self, rung_tile_atoms: int | None, mxfp4: bool = False):
        """The ``tile_atoms`` a rung builds with: the constructor pin, else the
        rung's. None for an MXFP4 build, which keeps the width's own geometry,
        and under a constructor ``block`` or ``atoms_per_row`` pin without
        ``tile_atoms``: like ``_block_for``, that pin overrides every rung's
        geometry with the atom-split build."""
        if mxfp4:
            return None
        if self.tile_atoms is not None:
            return self.tile_atoms
        if self.block is not None or self.atoms_per_row is not None:
            return None
        return rung_tile_atoms

    def supports_hidden(self, hidden: int) -> bool:
        """Whether a fused build exists for hidden dim, padded ones included.

        Memoized per width: every launch asks (``_check``), the answer depends
        only on state fixed at construction.
        """
        hidden = int(hidden)
        if self._registered_engine is not None:
            return self._registered_engine.supports_hidden(hidden)
        got = self._supports_hidden.get(hidden)
        if got is None:
            if self.tile_atoms is not None:
                try:
                    ls_geometry(hidden, self.block, self.tile_atoms, self.world_size)
                    got = True
                except ValueError:
                    got = False
                self._supports_hidden[hidden] = got
                return got
            got = self._supports_hidden[hidden] = bool(
                self._native_opts(hidden) or self._padded_opts(hidden)
            )
        return got

    def _block_ok(self, block: int) -> bool:
        """Whether this schedule can actually build at *block*."""
        ok = self._algo.fused_block_ok
        return ok is None or ok(int(block), self.world_size, self.rs_codec)

    def _block_for(self, rung_block: int | None) -> int | None:
        """The block a rung builds at. Order: the constructor's ``block`` or
        ``atoms_per_row`` pin (overrides all rungs), then the rung's
        ``FusedTwoShotRung.block``, then None (the width's row geometry)."""
        if self.block is not None or self.atoms_per_row is not None:
            return self.block
        return rung_block

    def _wide_rows(self, hidden: int, block: int | None = None) -> bool:
        """Whether *hidden* may take a mesh row wider than a reduce-scatter
        chunk. *block* is the rung's block, as in ``_geom_for``."""
        if self._algo.name != "mesh":
            return False
        block = self._block_for(block)
        if block is not None or getattr(self, "_pins", {}).get("low_latency"):
            return True
        want = self._row_atoms(hidden)
        return want is not None and int(want) > ATOMS // self.world_size

    def _native_opts(
        self, hidden: int, block: int | None = None
    ) -> tuple[tuple[int, int], ...]:
        """``(block, atoms_per_row)`` options of this width without padding,
        restricted to the rung's *block* if set. None on the lane-split mesh,
        whose geometry is its own (``_geom_for``)."""
        if self.tile_atoms is not None:
            return ()
        opts = quick_reduce_row_block_options(
            int(hidden), self.world_size, wide_rows=self._wide_rows(hidden, block)
        )
        opts = tuple(o for o in opts if self._block_ok(o[0]))
        block = self._block_for(block)
        if block is not None:
            opts = tuple(o for o in opts if o[0] == block)
        return opts

    def _padded_opts(
        self, hidden: int, block: int | None = None
    ) -> tuple[tuple[int, int, int], ...]:
        """``(block, atoms_per_row, h_pad)`` options of this width with padding,
        restricted to the rung's *block* if set.

        Ascending ``h_pad``, so ``[0]`` is the least wire volume that every
        constraint accepts.
        """
        opts = quick_reduce_padded_row_block_options(
            int(hidden), self.world_size, wide_rows=self._wide_rows(hidden, block)
        )
        opts = tuple(o for o in opts if self._block_ok(o[0]))
        block = self._block_for(block)
        if block is not None:
            opts = tuple(o for o in opts if o[0] == block)
        return opts

    def _row_atoms(self, hidden: int, block: int | None = None) -> int | None:
        """``atoms_per_row`` wanted at hidden dim: the pinned one, else the
        policy's for this width (``fused_qr_row_atoms``), else None for the
        widest block the row admits. A pinned ``block`` (constructor or rung)
        wants none."""
        if self.atoms_per_row is not None or self._block_for(block) is not None:
            return self.atoms_per_row
        return fused_qr_row_atoms(
            world_size=self.world_size,
            algorithm=self._algo.name,
            link=self.link,
            arch=self.arch,
            hidden=int(hidden),
        )

    def _geom_for(
        self,
        hidden: int,
        block: int | None = None,
        mxfp4: bool = False,
        tile_atoms: int | None = None,
    ) -> tuple[int, int, int]:
        """``(block, atoms_per_row, h_pad)`` for hidden dim at a rung's *block*
        (``FusedTwoShotRung.block``; None: the width's geometry).

        A width with a native geometry resolves exactly. A width without one
        falls to the padded set, least wire volume first, with the wanted
        ``atoms_per_row`` (``_row_atoms``) breaking ties among equally-padded
        candidates. An MXFP4 build cannot pad: if the rung's block pads, it
        uses the width's own geometry.
        """
        hidden = int(hidden)
        if mxfp4 and self.tile_atoms is not None:
            raise ValueError("the lane-split mesh has no MXFP4 build")
        ta = self._tile_atoms_for(tile_atoms, mxfp4)
        if ta is not None:
            # A lane-split rung (``FusedTwoShotRung.tile_atoms``): a row is
            # ``ta`` atoms, never padded. Its MXFP4 build takes the branch below
            # with ``block`` None, the width's own geometry.
            blk = self._block_for(block)
            ls_geometry(hidden, blk, ta, self.world_size)
            return blk, ta, hidden
        if mxfp4 and tile_atoms is not None:
            block = None
        if mxfp4 and block is not None:
            got = self._geom_for(hidden, block)
            if got[2] != hidden:
                return self._geom_for(hidden)
            return got
        want = self._row_atoms(hidden, block)
        native = self._native_opts(hidden, block)
        pinned = self._block_for(block)
        if native:
            if want is not None and pinned is None:
                # Pick among the options this schedule can build, not every
                # legal one: a block the fanout cannot fill is not a candidate.
                block, apr = min(native, key=lambda ba: (abs(ba[1] - want), ba[1]))
            else:
                block, apr = quick_reduce_row_block_for(
                    hidden,
                    self.world_size,
                    block=pinned,
                    atoms_per_row=want,
                    wide_rows=self._wide_rows(hidden, block),
                )
            if want is not None and apr != want and hidden not in self._apr_substituted:
                # The width has no block for the requested atoms_per_row,
                # so it takes the earest it has.
                self._apr_substituted.add(hidden)
                logger.info(
                    "FlyDSL fused %s: hidden=%d has no native atoms_per_row=%d at "
                    "world_size=%d; building atoms_per_row=%d (block=%d) instead.",
                    self._algo.name,
                    hidden,
                    want,
                    self.world_size,
                    apr,
                    block,
                )
            return block, apr, hidden
        opts = self._padded_opts(hidden, block)
        if not opts:
            # No geometry at all: re-resolve so the build raises with the
            # message that names the constraint that failed.
            block, apr = quick_reduce_row_block_for(
                hidden,
                self.world_size,
                block=pinned,
                atoms_per_row=want,
                wide_rows=self._wide_rows(hidden, block),
            )
            return block, apr, hidden
        tied = [o for o in opts if o[2] == opts[0][2]]
        if want is not None:
            return min(tied, key=lambda o: (abs(o[1] - int(want)), o[1]))
        return tied[0]

    def pads_hidden(
        self, hidden: int, nbytes: int | None = None, mxfp4: bool = False
    ) -> int:
        """``h_pad`` of the build that runs a payload of *nbytes* (hidden dim if
        unpadded). Rungs can differ (``FusedTwoShotRung.block``), so without
        *nbytes* this is the largest ``h_pad`` of all rungs. *mxfp4*: the MXFP4
        build, which pads only if the width itself has no native geometry."""
        hidden = int(hidden)
        if self._registered_engine is not None:
            return hidden
        if nbytes is not None:
            rung = select_rung(self._ladder(hidden)[0], int(nbytes))
            return self._geom_for(hidden, rung.block, mxfp4, rung.tile_atoms)[2]
        return max(
            self._geom_for(hidden, b, mxfp4, ta)[2]
            for b, ta in {(r.block, r.tile_atoms) for r in self._ladder(hidden)[0]}
        )

    def _grid_for(
        self, super_tile: int, rung_cap: int, block: int, low_latency: bool = False
    ) -> int:
        """Persistent grid for one rung: the minimum of every bound we have.

        One workgroup per CU is the bound that does not rest on a model; see
        ``WGS_PER_CU``. ``clamp_grid_cap`` is kept above it as a second opinion,
        and the group-wide MIN makes the ranks agree -- which is the other half
        of the co-residency invariant, since a block waits on its own id at
        every peer.
        """
        grid = clamp_grid_cap(
            rung_cap,
            arch=self.arch,
            world_size=self.world_size,
            super_tile=super_tile,
            cu_count=self._cu_count,
            block=block,
        )
        grid = min(
            grid,
            (self.LOW_LATENCY_WGS_PER_CU if low_latency else self.WGS_PER_CU)
            * self._cu_count,
        )
        shared = torch.tensor(grid, dtype=torch.int64)
        dist.all_reduce(shared, op=dist.ReduceOp.MIN, group=self.group)
        return max(1, int(shared.item()))

    def _ladder(self, hidden: int) -> tuple[tuple, dict[tuple, int]]:
        """``(rungs, grid cap per (super-tile, low_latency, knobs, block, tile_atoms))`` at
        *hidden*: the policy's
        ladder for this width, or its default ladder, with the pins applied.

        ST=1 is always built: it is the fallback when a payload has fewer
        tiles than the chosen super-tile.
        """
        hidden = int(hidden)
        got = self._ladders.get(hidden)
        if got is None:
            rungs = self._algo.fused_st_ladder(
                world_size=self.world_size,
                link=self.link,
                arch=self.arch,
                hidden=hidden,
            )
            if "handshake" in self._pins and "knobs" not in self._pins:
                rungs = [_pin_handshake(r, self._pins["handshake"]) for r in rungs]
            rungs = tuple(dataclasses.replace(r, **self._pins) for r in rungs)
            # A constructor block / atoms_per_row pins the atom-split
            # geometry, so it runs a lane-split rung atom-split.
            geometry_pinned = self.block is not None or self.atoms_per_row is not None
            rungs = tuple(
                dataclasses.replace(r, tile_atoms=None)
                if r.tile_atoms is not None
                and self.tile_atoms is None
                and geometry_pinned
                else r
                for r in rungs
            )
            named = {r.handshake for r in rungs}
            if len(named) != 1:
                raise ValueError(
                    f"every rung of the hidden={hidden} ladder must name one "
                    f"handshake, got {named}"
                )
            by_cap = {}
            for r in rungs:
                by_cap.setdefault(
                    (r.super_tile, r.low_latency, r.knobs, r.block, r.tile_atoms),
                    r.grid_cap,
                )
            # One ST=1 fallback per (knobs, block, tile_atoms), so a rung falls
            # back to a kernel with its own knobs and geometry.
            for kn, blk, ta in {(k, b, a) for _st, _ll, k, b, a in list(by_cap)}:
                by_cap.setdefault(
                    (1, False, kn, blk, ta),
                    min(
                        c
                        for (_st, _ll, k, b, a), c in by_cap.items()
                        if (k, b, a) == (kn, blk, ta)
                    ),
                )
            got = self._ladders[hidden] = (
                rungs,
                dict(
                    sorted(
                        by_cap.items(),
                        key=lambda kv: (
                            *kv[0][:2],
                            str(kv[0][2]),
                            kv[0][3] or 0,
                            kv[0][4] or 0,
                        ),
                    )
                ),
            )
        return got

    @staticmethod
    def _low_latency_at(
        low_latency: bool, block: int, tile_atoms: int | None = None
    ) -> bool:
        """Whether a rung builds low-latency at the *block* it resolved to.

        An atom-split low-latency rung is ``LOW_LATENCY_BLOCK`` threads wide; a
        lane-split one (*tile_atoms*) may be any block. On a padded or
        lane-split rung an MXFP4 build takes the width's own atom-split
        geometry (``_geom_for``), whose block may be another: that build runs
        without the low-latency prefetch, which changes no result."""
        if not low_latency:
            return False
        return tile_atoms is not None or int(block) == LOW_LATENCY_BLOCK

    def _build_hidden(self, hidden: int, mxfp4: bool = False) -> None:
        """Build every rung for *hidden*, the MXFP4-quantizing ones when *mxfp4*.

        A collective: each rung does its own IPC handle exchange and a grid
        MIN-reduce, so every rank must reach this with the same hidden and walk
        the rungs in the same order. Raises under HIP graph capture when any
        rung is missing.
        """
        hidden = int(hidden)
        if not self.supports_hidden(hidden):
            # Resolve again for the message: it names the constraint that failed.
            quick_reduce_row_block_at(
                hidden, self.world_size, self.block, wide_rows=self._wide_rows(hidden)
            )
        rungs, by_cap = self._ladder(hidden)
        for (st, low_latency, kn, rung_block, rung_ta), rung_cap in by_cap.items():
            block, atoms_per_row, h_pad = self._geom_for(
                hidden, rung_block, mxfp4, rung_ta
            )
            ta = self._tile_atoms_for(rung_ta, mxfp4)
            low_latency = self._low_latency_at(low_latency, block, ta)
            key = (hidden, st, bool(mxfp4), low_latency, kn, block, ta)
            if key in self._by_cfg:
                continue
            check_build_outside_capture(owner="FlyQuickAllReduceRMSNorm", hidden=hidden)
            spec = self._algo.build(
                world_size=self.world_size,
                rank=self.rank,
                super_tile=st,
                grid=self._grid_for(st, rung_cap, block, low_latency),
                inbox_memory=self.inbox_memory,
                rs_codec=self.rs_codec,
                ag_codec=self.ag_codec,
                fusion="rmsnorm",
                hidden=hidden,
                block=block,
                h_pad=h_pad,
                mxfp4=bool(mxfp4),
                handshake=rungs[0].handshake,
                **({"low_latency": True} if low_latency else {}),
                **({"knobs": kn} if self._algo.has_knobs else {}),
                **({"tile_atoms": ta} if ta is not None else {}),
            )
            tile_bytes = self._tile_bytes(block, atoms_per_row, hidden, ta)
            if spec["hbm_tile_bytes"] != tile_bytes:
                # ``_pick_cfg`` computes the tile size without a build; check
                # that it matches the kernel.
                raise AssertionError(
                    f"fused {self._algo.name} at hidden={hidden}, block={block}: "
                    f"hbm_tile_bytes={spec['hbm_tile_bytes']}, expected "
                    f"{tile_bytes}"
                )
            if spec["lds_bytes"] * (2 if low_latency else 1) > self._lds_capacity:
                raise ValueError(
                    f"fused {self._algo.name} at hidden={hidden} needs "
                    f"{spec['lds_bytes']} B of LDS"
                    f"{' per workgroup, two of which share a CU,' if low_latency else ''}"
                    f" over {self.arch}'s {self._lds_capacity} B: use a narrower "
                    "hidden, a narrower codec, or the ring schedule"
                )
            with torch.cuda.device(self._device_index):
                self._by_cfg[key] = (
                    _StEngine(
                        spec=spec,
                        group=self.group,
                        rank=self.rank,
                        world_size=self.world_size,
                        inbox_flags=self._inbox_flags,
                    ),
                    spec,
                )

    @property
    def inbox_bytes(self) -> int:
        """IPC inbox bytes this object holds on this rank."""
        if self._registered_engine is not None:
            return inbox_bytes_of([self._registered_engine])
        return inbox_bytes_of(self._by_cfg.values())

    @property
    def hiddens(self) -> tuple[int, ...]:
        return tuple(sorted({k[0] for k in self._by_cfg}))

    # -- selection -----------------------------------------------------------

    def _pick_cfg(
        self, hidden: int, live_bytes: int, mxfp4: bool = False
    ) -> tuple[tuple, int]:
        """``(_by_cfg key, num_tiles)`` for a payload of *live_bytes*.

        The rung sets the row geometry and so the tile: ``ATOMS /
        atoms_per_row`` token rows of this width. This is the HBM footprint;
        the wire tile of a padded build is wider (``h_pad``).
        """
        hidden = int(hidden)
        rungs, by_cap = self._ladder(hidden)
        rung = select_rung(rungs, live_bytes)
        want, low_latency, kn = rung.super_tile, rung.low_latency, rung.knobs
        block, atoms_per_row, _h_pad = self._geom_for(
            hidden, rung.block, mxfp4, rung.tile_atoms
        )
        ta = self._tile_atoms_for(rung.tile_atoms, mxfp4)
        low_latency = self._low_latency_at(low_latency, block, ta)
        tile_bytes = self._tile_bytes(block, atoms_per_row, hidden, ta)
        num_tiles = max(1, -(-int(live_bytes) // tile_bytes))
        if want != 1:
            if self._batch_publishes:
                want = want if num_tiles >= want else 1
            else:
                key = (hidden, want, bool(mxfp4), False, kn, block, ta)
                built = self._by_cfg.get(key)
                grid = (
                    built[0].grid
                    if built
                    else by_cap[(want, False, kn, rung.block, rung.tile_atoms)]
                )
                want = want if num_tiles > grid else 1
        key = (hidden, want, bool(mxfp4), bool(low_latency), kn, block, ta)
        if key not in self._by_cfg:
            self._build_hidden(hidden, mxfp4)
        return key, num_tiles

    def _grid_x(self, num_tiles: int, super_tile: int, grid: int) -> int:
        if self._batch_publishes and super_tile != 1:
            batched = max(-(-num_tiles // super_tile), MIN_BATCH_BLOCKS)
            num_tiles = min(num_tiles, batched)
        return max(1, min(num_tiles, grid))

    # -- launch --------------------------------------------------------------

    def _check(self, inp, residual_in, weight, out, residual_out):
        tensors = {
            "inp": inp,
            "residual_in": residual_in,
            "weight": weight,
            "out": out,
            "residual_out": residual_out,
        }
        for name, t in tensors.items():
            if not isinstance(t, torch.Tensor):
                raise TypeError(
                    f"FlyQuickAllReduceRMSNorm requires a Tensor for {name}"
                )
            if t.dtype != torch.bfloat16:
                raise ValueError(
                    f"FlyQuickAllReduceRMSNorm is bf16-only, {name} is {t.dtype}"
                )
            if not t.is_cuda or t.device.index != self._device_index:
                raise ValueError(
                    f"{name} must be on cuda:{self._device_index}, got {t.device}"
                )
            if not t.is_contiguous():
                raise ValueError(f"{name} must be contiguous")
            if int(t.data_ptr()) % 16 != 0:
                raise ValueError(f"{name} must be 16-byte aligned")

        hidden = int(inp.shape[-1])
        if weight.numel() != hidden:
            raise ValueError(
                f"weight width {weight.numel()} does not match input width {hidden}"
            )
        if tuple(residual_in.shape) != tuple(inp.shape):
            raise ValueError(
                f"residual_in shape {tuple(residual_in.shape)} != inp {tuple(inp.shape)}"
            )
        if tuple(out.shape) != tuple(inp.shape) or tuple(residual_out.shape) != tuple(
            inp.shape
        ):
            raise ValueError("out/residual_out must have the input's shape")
        if not self.supports_hidden(hidden):
            quick_reduce_row_block_at(
                hidden, self.world_size, self.block, wide_rows=self._wide_rows(hidden)
            )
        live_bytes = int(inp.numel()) * 2
        if live_bytes > 0xFFFFFFFF:
            raise ValueError("payload must not exceed the 4 GiB buffer window")
        if (
            live_bytes > PAD_MASK_MAX_BYTES
            and self.pads_hidden(hidden, live_bytes) != hidden
        ):
            raise ValueError(
                f"a padded fused build (hidden={hidden} runs at "
                f"h_pad={self.pads_hidden(hidden, live_bytes)}) takes payloads of "
                f"at most {PAD_MASK_MAX_BYTES} B; got {live_bytes} B"
            )

        if residual_out.data_ptr() == residual_in.data_ptr() and tuple(
            residual_out.shape
        ) != tuple(residual_in.shape):
            raise ValueError("an in-place residual must have residual_in's shape")
        check_fused_aliasing(inp, residual_in, out, residual_out, live_bytes)
        return hidden, live_bytes

    @staticmethod
    def _compile_hints(spec):
        """The waves-per-EU floor every fused binary is compiled under.

        The hint is what makes "one workgroup fits a CU" the compiler's problem
        rather than an assumption: a fused workgroup is
        ``ceil(block/WAVE/4)`` waves deep on its busiest SIMD, and asking for
        that many waves per EU caps the register allocation to match.

        FlyDSL keys its JIT cache on the hints, so ``preload`` must compile
        under exactly this context too, or the first launch compiles again.
        """
        waves_per_eu = -(-(spec["block"] // WAVE) // 4)
        if spec.get("low_latency"):
            # Two workgroups per CU: half the registers each.
            waves_per_eu *= FlyQuickAllReduceRMSNorm.LOW_LATENCY_WGS_PER_CU
        return CompilationContext.compile_hints({"waves_per_eu": waves_per_eu})

    def _launch_eng(self, eng, spec, args) -> None:
        """Run *args*, compiling under ``_compile_hints`` on the first call.

        The hint only has an effect on the compile, so the steady-state path
        skips the context entirely. Under HIP graph capture the binary must
        already be loaded (``preload``).
        """
        check_launch_outside_capture(eng.launch, owner="FlyQuickAllReduceRMSNorm")
        self._has_launched = True
        with torch.cuda.device(self._device_index):
            if getattr(eng.launch, "_cf", None) is not None:
                _run_compiled(eng.launch, *args)
                return
            with self._compile_hints(spec):
                self._load_checked(eng, args)
                _run_compiled(eng.launch, *args)

    def _load_checked(self, eng, args) -> None:
        """Compile and load *eng* for *args* without launching it, and raise
        if its grid cannot be resident (``check_resident_grid``).

        The occupancy query loads a module, which HIP graph capture forbids,
        so it runs once per engine, at ``preload`` or on the first call.
        """
        if eng.compile_hints is not None:
            return
        check_resident_grid(
            eng.launch,
            load_launcher(eng.launch, *args),
            grid=eng.grid,
            cu_count=self._cu_count,
            owner="FlyQuickAllReduceRMSNorm",
        )
        eng.compile_hints = CompilationContext.get_compile_hints()

    def _launch_args(
        self,
        eng,
        spec,
        ptrs,
        eps,
        stream,
        *,
        live_bytes,
        num_tiles,
        gemma_norm=False,
        mxfp4_ptrs=(0, 0),
    ):
        """Kernel arguments. *ptrs* is ``(inp, out, residual_in, residual_out,
        weight)`` as raw addresses, *mxfp4_ptrs* the packed values and scales
        of an MXFP4 build (zeros otherwise)."""
        inp_ptr, out_ptr, res_in_ptr, res_out_ptr, w_ptr = ptrs
        q_ptr, q_scale_ptr = mxfp4_ptrs
        if stream is None:
            stream = Stream(torch.cuda.current_stream(self._device_index))
        elif not isinstance(stream, Stream):
            stream = Stream(stream)
        return (
            Int32(self.rank),
            Int64(live_bytes),
            Int32(num_tiles),
            Int64(inp_ptr),
            Int64(out_ptr),
            *(Int64(p) for p in eng.peer_args(WORLD)),
            Int64(eng.colors_ptr()),
            Int32(self._grid_x(num_tiles, spec["super_tile"], eng.grid)),
            Int64(res_in_ptr),
            Int64(res_out_ptr),
            Int64(w_ptr),
            Float32(float(eps)),
            # Gemma's gain is ``1 + weight``.
            Float32(1.0 if gemma_norm else 0.0),
            Int64(q_ptr),
            Int64(q_scale_ptr),
            stream,
        )

    def _launch(
        self,
        inp,
        residual_in,
        weight,
        eps,
        out,
        residual_out,
        stream,
        *,
        hidden,
        gemma_norm=False,
        mxfp4=None,
    ):
        live_bytes = int(inp.numel()) * 2
        key, num_tiles = self._pick_cfg(hidden, live_bytes, mxfp4 is not None)
        eng, spec = self._by_cfg[key]
        ptrs = tuple(
            int(t.data_ptr()) for t in (inp, out, residual_in, residual_out, weight)
        )
        args = self._launch_args(
            eng,
            spec,
            ptrs,
            eps,
            stream,
            live_bytes=live_bytes,
            num_tiles=num_tiles,
            gemma_norm=gemma_norm,
            mxfp4_ptrs=(
                (0, 0) if mxfp4 is None else tuple(int(t.data_ptr()) for t in mxfp4)
            ),
        )
        self._launch_eng(eng, spec, args)

    def _check_mxfp4(self, out_q, out_scale, hidden: int, live_bytes: int):
        """The MXFP4 outputs: packed fp4x2 ``(rows, hidden // 2)`` bytes and the
        shuffled e8m0 scales of ``mxfp4_scale_shape(rows, hidden)``."""
        if not self.supports_mxfp4:
            raise RuntimeError(
                f"fused MXFP4 quantization needs gfx950, not {self.arch}"
            )
        rows = live_bytes // (hidden * 2)
        for name, t, nbytes in (
            ("out_q", out_q, live_bytes // 4),
            ("out_scale", out_scale, math.prod(mxfp4_scale_shape(rows, hidden))),
        ):
            if not isinstance(t, torch.Tensor):
                raise TypeError(
                    f"FlyQuickAllReduceRMSNorm requires a Tensor for {name}"
                )
            if t.element_size() != 1:
                raise ValueError(f"{name} must be a 1-byte tensor")
            if not t.is_cuda or t.device.index != self._device_index:
                raise ValueError(f"{name} must be on cuda:{self._device_index}")
            if not t.is_contiguous() or t.numel() != nbytes:
                raise ValueError(f"{name} must be contiguous with {nbytes} bytes")

    def allreduce_rmsnorm(
        self,
        inp,
        residual_in,
        weight,
        eps,
        *,
        out=None,
        residual_out=None,
        gemma_norm: bool = False,
        stream=None,
    ):
        """``(out, residual_out)``; both are allocated when not supplied.

        ``gemma_norm`` scales by ``1 + weight``, as Gemma's RMSNorm does.
        """
        return self._allreduce_rmsnorm(
            inp,
            residual_in,
            weight,
            eps,
            out,
            residual_out,
            gemma_norm,
            stream,
            None,
        )

    def allreduce_rmsnorm_mxfp8(self, inp, residual_in, weight, eps, *, stream=None):
        """``(codes, scales, residual_out)``: Gemma ``allreduce_rmsnorm``'s output as group-32 MXFP8 (E4M3 codes,
        row-major E8M0 scales), in the same launch. The registered (``pull``) schedule only; check ``accepts(...,
        gemma_norm=True, mxfp8=True)`` first."""
        return self._registered_engine.allreduce_rmsnorm_mxfp8(
            inp, residual_in, weight, eps, stream=stream
        )

    def allreduce_rmsnorm_mxfp4(
        self,
        inp,
        residual_in,
        weight,
        eps,
        out_q,
        out_scale,
        *,
        out=None,
        residual_out=None,
        gemma_norm: bool = False,
        stream=None,
    ):
        """``allreduce_rmsnorm`` that also MXFP4-quantizes ``out`` (gfx950).

        *out_q* is a 1-byte tensor of ``rows * hidden // 2`` bytes for the packed
        fp4 values, *out_scale* one of ``mxfp4_scale_shape(rows, hidden)`` for
        the shuffled e8m0 scales: bit for bit what
        ``per_1x32_f4_quant_hip(out, shuffle=True)`` returns. Needs an unpadded
        hidden. Returns ``(out, residual_out)``.
        """
        return self._allreduce_rmsnorm(
            inp,
            residual_in,
            weight,
            eps,
            out,
            residual_out,
            gemma_norm,
            stream,
            (out_q, out_scale),
        )

    def _allreduce_rmsnorm(
        self,
        inp,
        residual_in,
        weight,
        eps,
        out,
        residual_out,
        gemma_norm,
        stream,
        mxfp4,
    ):
        if self._registered_engine is not None:
            if mxfp4 is not None:
                raise ValueError("the pull schedule has no MXFP4 output")
            if not gemma_norm:
                raise ValueError("the pull schedule normalizes with Gemma's 1 + weight")
            return self._registered_engine.allreduce_rmsnorm(
                inp,
                residual_in,
                weight,
                eps,
                out=out,
                residual_out=residual_out,
                stream=stream,
            )
        if out is None:
            out = torch.empty_like(inp)
        if residual_out is None:
            residual_out = torch.empty_like(residual_in)
        hidden, live_bytes = self._check(inp, residual_in, weight, out, residual_out)
        if mxfp4 is not None:
            self._check_mxfp4(*mxfp4, hidden, live_bytes)
        if live_bytes == 0:
            return out, residual_out
        if not self.is_beneficial(live_bytes):
            raise ValueError(
                f"FlyQuickAllReduceRMSNorm got a {live_bytes} B payload, below "
                f"the {self.min_bytes} B floor: at decode sizes this kernel "
                "charges real SQNR for microseconds that are not the "
                "bottleneck. Route small messages to OneShotAllReduceRMSNorm."
            )
        self._launch(
            inp,
            residual_in,
            weight,
            eps,
            out,
            residual_out,
            stream,
            hidden=hidden,
            gemma_norm=gemma_norm,
            mxfp4=mxfp4,
        )
        return out, residual_out

    def cfgs_for(
        self, hidden: int, lo: int, hi: int, mxfp4: bool = False
    ) -> list[tuple]:
        """``_by_cfg`` keys at hidden dim a payload of ``lo..hi`` bytes
        (inclusive) can select, in build order. Builds the width if needed."""
        hidden = int(hidden)
        floors = [rung.min_bytes for rung in self._ladder(hidden)[0]]
        picked = {
            self._pick_cfg(hidden, n, mxfp4)[0] for n in payload_probes(floors, lo, hi)
        }
        return [key for key in self._by_cfg if key in picked]

    def preload(
        self,
        hidden: int,
        *,
        payload_range=None,
        mxfp4: bool = False,
        mxfp8: bool = False,
    ) -> None:
        """Build hidden dim and JIT-compile its engine binaries and load them
        onto the device, without launching any of them.

        ``payload_range=(lo, hi)`` takes only the binaries ``allreduce_rmsnorm``
        would run for a payload of ``lo..hi`` bytes (inclusive); ``None`` takes
        every one. Not gated by ``min_bytes``. The build still covers every
        super-tile: a width's engines are built together.

        A collective only when hidden dim is not built yet, since building
        exchanges IPC handles and MIN-reduces the grid, so every rank must call
        it with the same widths in the same order. The compile itself is local.
        ``FlyDSLAllReduceRMSNorm`` calls it via ``preload_fly_engines`` to keep
        the JIT and the module load off the first real call, which may be
        inside a HIP graph capture. ``mxfp8``: the registered (``pull``) schedule
        also builds its MXFP8-output kernels (``allreduce_rmsnorm_mxfp8``).
        """
        hidden = int(hidden)
        if self._registered_engine is not None:
            self._registered_engine.preload(
                hidden, payload_range=payload_range, mxfp8=mxfp8
            )
            return
        self._build_hidden(hidden, mxfp4)
        if payload_range is None:
            keys = [
                key
                for key in self._by_cfg
                if key[0] == hidden and key[2] == bool(mxfp4)
            ]
        else:
            keys = self.cfgs_for(hidden, *payload_range, mxfp4=mxfp4)
        with torch.cuda.device(self._device_index):
            for key in keys:
                eng, spec = self._by_cfg[key]
                args = self._launch_args(
                    eng, spec, (0,) * 5, 0.0, None, live_bytes=0, num_tiles=0
                )
                with self._compile_hints(spec):
                    self._load_checked(eng, args)

    def variant(self, hidden: int, nbytes: int, mxfp4: bool = False) -> str:
        """``<jit symbol>/g<grid>/x<grid_x>`` for this (hidden, payload)."""
        hidden = int(hidden)
        if self._registered_engine is not None:
            rows = max(1, int(nbytes) // (2 * hidden))
            return f"pull:{self._registered_engine.tier_name(rows)}"
        key, num_tiles = self._pick_cfg(hidden, int(nbytes), mxfp4)
        eng, spec = self._by_cfg[key]
        grid_x = self._grid_x(num_tiles, spec["super_tile"], eng.grid)
        return f"{kernel_symbol(eng.launch)}/g{eng.grid}/x{grid_x}"

    def is_beneficial(self, nbytes: int) -> bool:
        if self.max_bytes is not None and int(nbytes) > self.max_bytes:
            return False
        return int(nbytes) >= self.min_bytes

    def close(self):
        if self._registered_engine is not None:
            self._registered_engine.close()
            self._registered_engine = None
            return
        engines = getattr(self, "_by_cfg", None)
        if not engines:
            return
        with torch.cuda.device(self._device_index):
            if getattr(self, "_has_launched", False):
                torch.cuda.synchronize(self._device_index)
                self._has_launched = False
            for eng, _ in engines.values():
                eng.close()
            engines.clear()

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001
            # Destructors must not raise, especially during interpreter shutdown.
            return
