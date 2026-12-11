# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""``FlyQuickRsAg``: row-block reduce-scatter and all-gather on the Lamport
handshake (``kernels/comm/quick_rs_ag.py``).

* ``reduce_scatter(full, out=None, halo_rows=0)``: ``full`` is this rank's
  bf16 ``[T, H]`` partial. ``out`` is this rank's rows of the sum,
  ``[r*T/W, (r+1)*T/W)``, plus ``halo_rows`` rows before them, or after them
  on rank 0. A halo row is bitwise equal to the same row on its owner.
* ``all_gather(shard, out=None, level=None)``: ``shard`` is this rank's
  ``[S, H]`` block. ``out`` is the ``[W*S, H]`` concatenation in rank order,
  bitwise equal on every rank. A stacked ``[n, S, H]`` shard is gathered
  segment-major into ``[n, W*S, H]``.

Levels: ``FP`` is exact (bf16 on the wire, an fp32 sum in rank order).
``INT8``, ``INT6`` and ``INT4`` quantize every value once per call, in groups
of 16 with an E5M2 scale. ``RAW`` is an all-gather level only: it moves the
shard's bytes unchanged, whatever its dtype.

Calls need not alternate: one inbox and one colour per block serve every kernel,
in any order.

Configuration: each call runs on a rung of its (op, level) ladder
(``rs_ag_policy.rs_ag_ladder``), picked by its payload: a workgroup size
(``block``), a launched grid and the kernel knobs (``MeshKnobs``: ``stripe``,
``fanout``, ``poll_sleep``, ``prio``). None of them changes a result bit. The
tile depends on the block, so each distinct block of the ladders gets its own
inbox and colour array (a *lane*). Passing *block*, *knobs* or *launch_grid*
(or ``AITER_FLY_RS_AG_KNOBS``) instead runs every call on that one
configuration, which ``configure`` can change between calls.

Every rank must make the same calls in the same order, as with any collective,
and one object's calls must run one after another: on one stream, or ordered
across streams by events. Two at once would share the colour array and the
inbox regions.
Construction is a collective too: it exchanges IPC handles over *group*, which
must not be an NCCL group.
"""

from __future__ import annotations

import dataclasses
import os

import flydsl.expr as fx
import torch
import torch.distributed as dist
from flydsl.compiler.kernel_function import CompilationContext

from aiter.jit.utils.chip_info import get_lds_capacity_bytes

from .collectives_shared_policy import MAX_PAYLOAD_BYTES, resolve_link
from .comm_collectives_host_shared import (
    _StEngine,
    _validate_ipc_process_group,
    check_launch_outside_capture,
    check_world_size,
    clamp_grid_cap,
    load_resident,
    require_arch,
    resolve_inbox_flags,
)
from .kernels.comm.quick_rs_ag_mesh import (
    INBOX_MEMORY,
    check_block,
    check_knobs,
    chunk_bytes,
    grain_bytes,
    lds_bytes,
    make_quick_rs_ag_kernel,
)
from .kernels.comm.transport import WORLD
from .kernels.tensor_shim import _run_compiled
from .rs_ag_policy import (
    LADDER_LEVELS,
    SUPPORTED_ARCHS,
    SUPPORTED_LINKS,
    RsAgRung,
    ladder_rung,
    rs_ag_ladder,
)

FP, INT8, INT6, INT4, RAW = 0, 1, 2, 3, 4
LEVEL_NAMES = {FP: "FP", INT8: "INT8", INT6: "INT6", INT4: "INT4", RAW: "RAW"}
# The wire codec of each level.
LEVEL_CODECS = {FP: "bf16", INT8: "int8", INT6: "int6", INT4: "int4", RAW: "raw"}
# Threads per workgroup.
DEFAULT_BLOCK = 256
_OWNER = "FlyQuickRsAg"
# The tuning knobs of every kernel (``quick_rs_ag_mesh.RS_AG_KNOBS``), in
# ``MeshKnobs`` string form, when the constructor gets none.
KNOBS_ENV = "AITER_FLY_RS_AG_KNOBS"
# The residency tables of ``clamp_grid_cap`` name the wire formats of the
# all-reduce; the exact codec has the fp16 passthrough's geometry.
# INT8 and the byte gather take the widest of them, fp16's.
_RESIDENCY_CODEC = {
    "bf16": "fp16",
    "int8": "fp16",
    "int6": "int6",
    "int4": "int4",
    "raw": "fp16",
}


def _codec_of(level: int) -> str:
    if level not in LEVEL_NAMES:
        raise ValueError(f"level must be one of {sorted(LEVEL_NAMES)}, got {level!r}")
    return LEVEL_CODECS[level]


def _ladder_key(op: str, level: int) -> tuple[str, str]:
    """The ``(level name, op)`` a call's ladder is keyed by."""
    return LEVEL_NAMES[level], op


@dataclasses.dataclass
class _Lane:
    """The inbox, colour array and kernels of one workgroup size."""

    block: int
    grid: int
    chunk_bytes: int
    engine: _StEngine | None = None
    specs: dict = dataclasses.field(default_factory=dict)
    hints: dict = dataclasses.field(default_factory=dict)


class FlyQuickRsAg:
    """Reduce-scatter and all-gather of row blocks over an intra-node group.

    *max_bytes* bounds the full tensor of any call (the reduce-scatter's
    input, the all-gather's output). The inbox does not depend on it: the
    kernels are persistent, so the inbox is sized by the grid.
    """

    @staticmethod
    def supported(world_size: int) -> bool:
        """Whether this build runs at *world_size* on this device and link:
        the checks of the constructor that do not need a group."""
        try:
            check_world_size(int(world_size))
            from aiter.jit.utils.chip_info import get_gfx_runtime

            return (
                get_gfx_runtime() in SUPPORTED_ARCHS
                and resolve_link(None) in SUPPORTED_LINKS
            )
        except (ValueError, RuntimeError):
            return False

    def __init__(
        self,
        group,
        max_bytes: int,
        level: int = INT4,
        *,
        device=None,
        grid_cap: int | None = None,
        block: int | None = None,
        knobs=None,
        launch_grid: int | None = None,
    ):
        self._lanes: dict[int, _Lane] = {}
        self._has_launched = False
        rank = dist.get_rank(group=group)
        world_size = dist.get_world_size(group=group)
        # Properties of the group, the same on every rank.
        check_world_size(world_size)
        _validate_ipc_process_group(
            group, rank=rank, world_size=world_size, owner=_OWNER
        )
        if knobs is None:
            knobs = os.environ.get(KNOBS_ENV) or None
        # Every rank shares its verdict first and they all raise together.
        ladders = None
        try:
            arch, link, codec = self._check_args(max_bytes, level)
            ladders = self._make_ladders(
                arch, link, int(world_size), block, knobs, launch_grid
            )
            if device is None:
                device = torch.device("cuda", torch.cuda.current_device())
            device = torch.device(device)
            error = None
        except (ValueError, RuntimeError, TypeError) as e:
            error = e
        # Every rank must also agree on what shapes the inboxes and on what a
        # call accepts; a mismatch would hang the first call.
        mine = (max_bytes, level, grid_cap, repr(ladders))
        theirs = [None] * world_size
        dist.all_gather_object(
            theirs, (mine, None if error is None else repr(error)), group=group
        )
        if error is not None:
            raise error
        failed = {r: e for r, (_, e) in enumerate(theirs) if e is not None}
        if failed:
            raise RuntimeError(f"{_OWNER}: construction failed on peer ranks: {failed}")
        if any(t != mine for t, _ in theirs):
            raise ValueError(
                f"{_OWNER}: (max_bytes, level, grid_cap, ladders) differ across "
                f"ranks: {[t for t, _ in theirs]}"
            )
        self._device_index = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        self.device = torch.device("cuda", self._device_index)
        self.group = group
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.max_bytes = int(max_bytes)
        self.level = int(level)
        self._ladders = ladders
        # One configuration for every call (``configure``), or the ladders.
        self._fixed = block is not None or knobs is not None or launch_grid is not None
        blocks = sorted({r.block for ladder in ladders.values() for r in ladder})

        with torch.cuda.device(self._device_index):
            cu_count = self._cu_count = int(
                torch.cuda.get_device_properties(
                    self._device_index
                ).multi_processor_count
            )
            lds_capacity = get_lds_capacity_bytes(arch)
            requested = int(grid_cap) if grid_cap is not None else 4 * cu_count
            grids = []
            for b in blocks:
                grid = requested
                for c in LEVEL_CODECS.values():
                    grid = clamp_grid_cap(
                        grid,
                        arch=arch,
                        world_size=world_size,
                        super_tile=1,
                        cu_count=cu_count,
                        block=b,
                        handshake="lamport",
                        codec=_RESIDENCY_CODEC[c],
                    )
                    wg_lds = lds_bytes(world_size, b, c)
                    grid = min(grid, max(1, lds_capacity // wg_lds) * cu_count)
                grids.append(grid)
            shared = torch.tensor(grids, dtype=torch.int64)
            dist.all_reduce(shared, op=dist.ReduceOp.MIN, group=group)
            for b, grid in zip(blocks, shared.tolist()):
                self._lanes[b] = _Lane(
                    block=b, grid=int(grid), chunk_bytes=chunk_bytes(world_size, b)
                )
            if self._fixed:
                (rung,) = ladders[_ladder_key("rs", FP)]
                self._check_launch_grid(rung.block, rung.grid)
            inbox_flags, _ = resolve_inbox_flags(INBOX_MEMORY, world_size, link)
            for lane in self._lanes.values():
                first = self._spec(lane, "rs", codec, False)
                # The inbox and colour array every kernel of this block shares.
                lane.engine = _StEngine(
                    spec=first,
                    group=group,
                    rank=self.rank,
                    world_size=self.world_size,
                    inbox_flags=inbox_flags,
                )

    @staticmethod
    def _check_args(max_bytes, level) -> tuple[str, str, str]:
        """``(arch, link, codec)`` of this process, or raise if it cannot
        build the engine *max_bytes* and *level* ask for."""
        arch = require_arch(owner=_OWNER)
        if arch not in SUPPORTED_ARCHS:
            raise RuntimeError(f"{_OWNER} supports {SUPPORTED_ARCHS}, got {arch}")
        link = resolve_link(None)
        if link not in SUPPORTED_LINKS:
            raise RuntimeError(f"{_OWNER} supports {SUPPORTED_LINKS}, got {link}")
        if not 0 < int(max_bytes) <= MAX_PAYLOAD_BYTES:
            raise ValueError(
                f"max_bytes must be in (0, {MAX_PAYLOAD_BYTES}], got {max_bytes}"
            )
        if level == RAW:
            raise ValueError(
                "RAW is an all-gather level only; pass it to all_gather(level=RAW)"
            )
        codec = _codec_of(level)
        return arch, link, codec

    @staticmethod
    def _make_ladders(arch, link, world_size, block, knobs, launch_grid) -> dict:
        """``{(level name, op): ladder}`` of every call this object can take:
        the policy's, or one rung of *block*, *launch_grid* and *knobs* for
        all of them when any is given."""
        keys = [(lv, "rs") for lv in LADDER_LEVELS if lv != "RAW"]
        keys += [(lv, "ag") for lv in LADDER_LEVELS]
        if block is None and knobs is None and launch_grid is None:
            ladders = {
                k: rs_ag_ladder(
                    arch=arch, link=link, world_size=world_size, level=k[0], op=k[1]
                )
                for k in keys
            }
        else:
            rung = RsAgRung(
                0,
                DEFAULT_BLOCK if block is None else int(block),
                0 if launch_grid is None else int(launch_grid),
                check_knobs("" if knobs is None else knobs),
            )
            ladders = {k: (rung,) for k in keys}
        for ladder in ladders.values():
            for rung in ladder:
                check_block(rung.block)
                check_knobs(rung.knobs)
        return ladders

    # ---- configuration -----------------------------------------------------

    @property
    def grid(self) -> int:
        """The largest inbox grid of the lanes (the only one, when fixed)."""
        return max(lane.grid for lane in self._lanes.values())

    @property
    def ladders(self) -> dict:
        """``{(level name, op): (RsAgRung, ...)}`` of every call."""
        return dict(self._ladders)

    def _rung(self, op: str, level: int, nbytes: int) -> RsAgRung:
        """The rung that runs *op* at *level* on a payload of *nbytes*."""
        return ladder_rung(self._ladders[_ladder_key(op, level)], nbytes)

    def _check_launch_grid(self, block: int, launch_grid: int) -> int:
        """Raise unless *launch_grid* is 0 (the whole grid) or in
        ``[1, grid]`` of *block*'s lane."""
        grid = self._lanes[block].grid
        if not 0 <= int(launch_grid) <= grid:
            raise ValueError(f"launch_grid must be in [0, {grid}], got {launch_grid}")
        return int(launch_grid)

    def configure(self, *, knobs=None, launch_grid=None) -> None:
        """Change the knobs and the launched grid of later calls, on an object
        built with one configuration (*block*, *knobs* or *launch_grid*).

        A collective over the construction group, like the constructor: every
        rank passes the same values, after its last call that should run
        under the old ones has been issued. Neither changes a result bit nor
        an inbox, so calls before and after share it. ``None`` keeps a value
        (``launch_grid=0`` is the whole grid).
        """
        error = None
        (old,) = self._ladders[_ladder_key("rs", FP)]
        new = old
        try:
            if not self._fixed:
                raise RuntimeError(
                    f"{_OWNER}.configure needs an object built with block, knobs "
                    "or launch_grid; this one runs the policy's ladders"
                )
            new = dataclasses.replace(
                old,
                knobs=old.knobs if knobs is None else check_knobs(knobs),
                grid=(
                    old.grid
                    if launch_grid is None
                    else self._check_launch_grid(old.block, launch_grid)
                ),
            )
        except (ValueError, TypeError, RuntimeError) as e:
            error = e
        mine = repr(new)
        theirs = [None] * self.world_size
        dist.all_gather_object(
            theirs, (mine, None if error is None else repr(error)), group=self.group
        )
        if error is not None:
            raise error
        failed = {r: e for r, (_, e) in enumerate(theirs) if e is not None}
        if failed:
            raise RuntimeError(f"{_OWNER}: configure failed on peer ranks: {failed}")
        if any(t != mine for t, _ in theirs):
            raise ValueError(
                f"{_OWNER}: configure differs across ranks: "
                f"{[t for t, _ in theirs]}"
            )
        self._ladders = {k: (new,) for k in self._ladders}

    # ---- kernels -----------------------------------------------------------

    def _spec(
        self,
        lane: _Lane,
        op: str,
        codec: str,
        own_via_codec: bool,
        stacked: bool = False,
        knobs=None,
    ) -> dict:
        knobs = check_knobs("" if knobs is None else knobs)
        key = (op, codec, own_via_codec, stacked, knobs)
        spec = lane.specs.get(key)
        if spec is None:
            spec = make_quick_rs_ag_kernel(
                op=op,
                world_size=self.world_size,
                rank=self.rank,
                grid=lane.grid,
                codec=codec,
                block=lane.block,
                own_via_codec=own_via_codec,
                stacked=stacked,
                knobs=knobs,
            )
            lane.specs[key] = spec
        return spec

    def _load_checked(self, lane: _Lane, spec, args) -> dict:
        """Compile and load *spec*'s kernel without launching it, with its
        whole grid resident, and return the compile hints of that binary.
        See ``FlyQuickAllReduce._load_checked``."""
        launch = spec["launch"]
        hints = lane.hints.get(spec["tag"])
        if hints is not None:
            return hints
        check_launch_outside_capture(launch, owner=_OWNER)
        hints = load_resident(
            launch,
            args,
            grid=lane.grid,
            block=lane.block,
            cu_count=self._cu_count,
            owner=_OWNER,
        )
        lane.hints[spec["tag"]] = hints
        return hints

    def _args(self, lane, *, block_bytes, aux_bytes, num_tiles, inp, out, grid_x):
        eng = lane.engine
        return (
            fx.Int64(block_bytes),
            fx.Int64(aux_bytes),
            fx.Int32(num_tiles),
            fx.Int64(inp),
            fx.Int64(out),
            *(fx.Int64(p) for p in eng.peer_args(WORLD)),
            fx.Int64(eng.colors_ptr()),
            fx.Int32(grid_x),
            fx.Stream(torch.cuda.current_stream(self._device_index)),
        )

    def _launch(self, rung, op, codec, own_q, stacked, inp, out, **sizes):
        """Launch the kernel of *rung* on the current stream.

        *sizes* are ``block_bytes``, ``aux_bytes`` and ``length``, the bytes
        each rank's slice of the call spans (the reduce-scatter's block plus
        halo, the all-gather's block), which sets the tile count."""
        if not self._lanes or any(ln.engine is None for ln in self._lanes.values()):
            raise RuntimeError(f"{_OWNER} is closed")
        lane = self._lanes[rung.block]
        spec = self._spec(lane, op, codec, own_q, stacked, rung.knobs)
        length = sizes["length"]
        num_tiles = max(1, -(-length // lane.chunk_bytes))
        # The kernel's HBM views take 32-bit byte offsets, up to the end of
        # the last (partial) tile.
        if num_tiles * lane.chunk_bytes > 1 << 32:
            raise ValueError(
                f"{length} B per rank, in whole tiles of {lane.chunk_bytes} B, "
                "is over 4 GiB"
            )
        grid = min(rung.grid or lane.grid, lane.grid)
        args = self._args(
            lane,
            block_bytes=sizes["block_bytes"],
            aux_bytes=sizes["aux_bytes"],
            num_tiles=num_tiles,
            inp=int(inp.data_ptr()),
            out=int(out.data_ptr()),
            grid_x=min(num_tiles, grid),
        )
        launch = spec["launch"]
        self._has_launched = True
        with torch.cuda.device(self._device_index):
            if getattr(launch, "_cf", None) is not None:
                # Loaded and checked already, under its hints.
                _run_compiled(launch, *args)
                return
            hints = self._load_checked(lane, spec, args)
            with CompilationContext.compile_hints(hints):
                _run_compiled(launch, *args)

    def compile(
        self, levels=None, *, halo: bool = False, stacked: bool = False
    ) -> None:
        """Compile and load the kernels of *levels* (default: this object's),
        on every rung of their ladders, on this rank, so that a later call can
        be captured in a graph. With *halo*, the reduce-scatter's halo
        variant too; with *stacked*, the segment-major all-gather. RAW has the
        all-gathers only. Launches nothing."""
        levels = (self.level,) if levels is None else tuple(levels)
        for level in levels:
            codec = _codec_of(level)
            variants = [("ag", False, False)]
            if level != RAW:
                variants.append(("rs", False, False))
                if halo and codec != "bf16":
                    variants.append(("rs", True, False))
            if stacked:
                variants.append(("ag", False, True))
            for op, own_q, stk in variants:
                for rung in self._ladders[_ladder_key(op, level)]:
                    lane = self._lanes[rung.block]
                    spec = self._spec(lane, op, codec, own_q, stk, rung.knobs)
                    args = self._args(
                        lane,
                        block_bytes=0,
                        aux_bytes=0,
                        num_tiles=1,
                        inp=0,
                        out=0,
                        grid_x=1,
                    )
                    with torch.cuda.device(self._device_index):
                        self._load_checked(lane, spec, args)

    # ---- checks ------------------------------------------------------------

    # A call raises only on what every rank's call shares: dtypes, shapes and
    # sizes. Addresses and strides are this rank's own, and a raise on one
    # rank alone would leave its peers spinning in the kernel, so a tensor
    # the kernel cannot take as it is goes through a fresh one instead.

    def _check_tensor(self, t, name: str, ndim: int, dtype=torch.bfloat16) -> None:
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if t.dtype != dtype:
            raise ValueError(f"{name} must be {dtype}, got {t.dtype}")
        if t.device != self.device:
            raise ValueError(f"{name} must be on {self.device}, got {t.device}")
        if t.dim() != ndim:
            raise ValueError(f"{name} must be {ndim}-D, got shape {tuple(t.shape)}")
        if t.numel() == 0:
            raise ValueError(f"{name} must not be empty")

    @staticmethod
    def _direct(t) -> bool:
        """Whether the kernel can take *t* as it is."""
        return t.is_contiguous() and int(t.data_ptr()) % 16 == 0

    @classmethod
    def _staged_input(cls, t):
        """*t*, or a contiguous, aligned copy of it."""
        return t if cls._direct(t) else t.clone(memory_format=torch.contiguous_format)

    @classmethod
    def _output_of(cls, inp, out):
        """Where the kernel writes *out*: *out* itself, or a fresh tensor to
        copy into it afterwards if *out* is strided, misaligned or overlaps
        *inp*, which the kernel reads while it writes."""
        a0, b0 = int(inp.data_ptr()), int(out.data_ptr())
        a1 = a0 + inp.numel() * inp.element_size()
        b1 = b0 + out.numel() * out.element_size()
        if cls._direct(out) and not max(a0, b0) < min(a1, b1):
            return out
        return torch.empty(out.shape, dtype=out.dtype, device=out.device)

    # ---- ops ---------------------------------------------------------------

    def reduce_scatter(self, full, out=None, halo_rows: int = 0, *, stream=None):
        """This rank's rows of the sum of every rank's *full*, plus
        *halo_rows* rows before them (after them on rank 0). On *stream*, a
        ``torch.cuda.Stream``, if given, else the current stream."""
        if stream is not None:
            with torch.cuda.stream(stream):
                return self.reduce_scatter(full, out, halo_rows)
        self._check_tensor(full, "full", 2)
        full = self._staged_input(full)
        rows, hidden = full.shape
        w = self.world_size
        if rows % w:
            raise ValueError(f"rows ({rows}) must be divisible by world size {w}")
        s = rows // w
        halo_rows = int(halo_rows)
        if not 0 <= halo_rows <= s:
            raise ValueError(f"halo_rows must be in [0, {s}], got {halo_rows}")
        codec = LEVEL_CODECS[self.level]
        row_bytes = hidden * full.element_size()
        block_bytes, halo_bytes = s * row_bytes, halo_rows * row_bytes
        grain = grain_bytes(codec) if halo_rows else 16
        if block_bytes % grain or halo_bytes % grain:
            raise ValueError(
                f"the block ({block_bytes} B) and halo ({halo_bytes} B) must be "
                f"multiples of {grain} B"
            )
        if rows * row_bytes > self.max_bytes:
            raise ValueError(
                f"full is {rows * row_bytes} B, over max_bytes={self.max_bytes}"
            )
        if out is None:
            out = torch.empty(
                (s + halo_rows, hidden), dtype=full.dtype, device=full.device
            )
        self._check_tensor(out, "out", 2)
        if tuple(out.shape) != (s + halo_rows, hidden):
            raise ValueError(
                f"out must be {(s + halo_rows, hidden)}, got {tuple(out.shape)}"
            )
        dst = self._output_of(full, out)
        rung = self._rung("rs", self.level, rows * row_bytes)
        self._launch(
            rung,
            "rs",
            codec,
            halo_rows > 0 and codec != "bf16",
            False,
            full,
            dst,
            block_bytes=block_bytes,
            aux_bytes=halo_bytes,
            length=block_bytes + halo_bytes,
        )
        if dst is not out:
            out.copy_(dst)
        return out

    def all_gather(self, shard, out=None, level=None, *, stream=None):
        """Every rank's *shard*, concatenated in rank order.

        *shard* is ``(S, H)``, gathered into ``(W*S, H)``, or ``(n, S, H)``,
        gathered segment-major into ``(n, W*S, H)``: ``out[s, r*S:(r+1)*S]``
        is rank ``r``'s segment ``s``.

        At ``level=RAW`` *shard* may be any dtype; its bytes arrive unchanged.
        Every other level takes bf16. On *stream*, a ``torch.cuda.Stream``,
        if given, else the current stream.
        """
        if stream is not None:
            with torch.cuda.stream(stream):
                return self.all_gather(shard, out, level)
        level = self.level if level is None else int(level)
        codec = _codec_of(level)
        if not isinstance(shard, torch.Tensor):
            raise TypeError("shard must be a torch.Tensor")
        dtype = shard.dtype if level == RAW else torch.bfloat16
        stacked = shard.dim() == 3
        self._check_tensor(shard, "shard", 3 if stacked else 2, dtype)
        shard = self._staged_input(shard)
        w = self.world_size
        if stacked:
            n, s, hidden = shard.shape
            out_shape = (n, w * s, hidden)
        else:
            n, (s, hidden) = 1, shard.shape
            out_shape = (w * s, hidden)
        seg_bytes = s * hidden * shard.element_size()
        block_bytes = n * seg_bytes
        if seg_bytes % 16:
            raise ValueError(f"each segment ({seg_bytes} B) must be a multiple of 16 B")
        if w * block_bytes > self.max_bytes:
            raise ValueError(
                f"the gathered tensor is {w * block_bytes} B, over "
                f"max_bytes={self.max_bytes}"
            )
        if out is None:
            out = torch.empty(out_shape, dtype=shard.dtype, device=shard.device)
        self._check_tensor(out, "out", len(out_shape), dtype)
        if tuple(out.shape) != out_shape:
            raise ValueError(f"out must be {out_shape}, got {tuple(out.shape)}")
        dst = self._output_of(shard, out)
        # One segment is the plain gather.
        stacked = stacked and n > 1
        rung = self._rung("ag", level, w * block_bytes)
        self._launch(
            rung,
            "ag",
            codec,
            False,
            stacked,
            shard,
            dst,
            block_bytes=block_bytes,
            aux_bytes=seg_bytes if stacked else 0,
            length=block_bytes,
        )
        if dst is not out:
            out.copy_(dst)
        return out

    # ---- lifetime ----------------------------------------------------------

    @property
    def inbox_bytes(self) -> int:
        """The bytes of every lane's inbox."""
        return sum(
            int(lane.engine.buf_bytes)
            for lane in getattr(self, "_lanes", {}).values()
            if lane.engine is not None
        )

    def close(self) -> None:
        """Free the inboxes. Every rank must close after its last call has
        completed on every rank."""
        lanes = [ln for ln in getattr(self, "_lanes", {}).values() if ln.engine]
        if not lanes:
            return
        with torch.cuda.device(self._device_index):
            if self._has_launched:
                torch.cuda.synchronize(self._device_index)
                self._has_launched = False
            for lane in lanes:
                lane.engine.close()
                lane.engine = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001
            return
