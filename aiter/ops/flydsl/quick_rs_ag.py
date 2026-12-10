# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""``FlyQuickRsAg``: row-block reduce-scatter and all-gather on the Lamport
handshake (``kernels/comm/quick_rs_ag.py``).

The API follows SGLang's ``QuickRsAg`` (sgl-project/sglang#55911), so a caller
can swap one for the other:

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

Unlike ``QuickRsAg``, calls need not alternate: one inbox and one colour per
block serve every kernel, in any order.

Every rank must make the same calls in the same order, as with any collective.
Construction is a collective too: it exchanges IPC handles over *group*, which
must not be an NCCL group.
"""

from __future__ import annotations

import logging

import torch
import torch.distributed as dist
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr.typing import Int32, Int64, Stream

from aiter.jit.utils.chip_info import get_lds_capacity_bytes

from .collectives_shared_policy import MAX_PAYLOAD_BYTES, resolve_link
from .comm_collectives_host_shared import (
    _StEngine,
    _validate_ipc_process_group,
    check_launch_outside_capture,
    check_resident_grid,
    check_world_size,
    clamp_grid_cap,
    grid_is_resident,
    kernel_symbol,
    load_launcher,
    require_arch,
    resident_waves_per_eu,
    resolve_inbox_flags,
)
from .kernels.comm.quick_rs_ag_mesh import (
    INBOX_MEMORY,
    chunk_bytes,
    grain_bytes,
    lds_bytes,
    make_quick_rs_ag_kernel,
)
from .kernels.comm.transport import WORLD
from .kernels.tensor_shim import _run_compiled
from .rs_ag_policy import SUPPORTED_ARCHS, SUPPORTED_LINKS

logger = logging.getLogger("aiter")

# The level constants of sglang's QuickRsAg.
FP, INT8, INT6, INT4, RAW = 0, 1, 2, 3, 4
LEVEL_NAMES = {FP: "FP", INT8: "INT8", INT6: "INT6", INT4: "INT4", RAW: "RAW"}
# The wire codec of each level.
LEVEL_CODECS = {FP: "bf16", INT8: "int8", INT6: "int6", INT4: "int4", RAW: "raw"}
# Threads per workgroup.
DEFAULT_BLOCK = 256
_OWNER = "FlyQuickRsAg"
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


class FlyQuickRsAg:
    """Reduce-scatter and all-gather of row blocks over an intra-node group.

    *max_bytes* bounds the full tensor of any call (the reduce-scatter's
    input, the all-gather's output). The inbox does not depend on it: the
    kernels are persistent, so the inbox is sized by the grid. It is kept as
    QuickRsAg's argument and checked on every call. *level* is the default
    level of both ops.
    """

    @staticmethod
    def supported(world_size: int) -> bool:
        """Whether this build runs at *world_size* on this device."""
        try:
            check_world_size(int(world_size))
            from aiter.jit.utils.chip_info import get_gfx_runtime

            return get_gfx_runtime() in SUPPORTED_ARCHS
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
        block: int = DEFAULT_BLOCK,
    ):
        self._engine = None
        self._has_launched = False
        rank = dist.get_rank(group=group)
        world_size = dist.get_world_size(group=group)
        check_world_size(world_size)
        _validate_ipc_process_group(
            group, rank=rank, world_size=world_size, owner=_OWNER
        )
        arch = require_arch(owner=_OWNER)
        if arch not in SUPPORTED_ARCHS:
            raise RuntimeError(f"{_OWNER} supports {SUPPORTED_ARCHS}, got {arch}")
        link = resolve_link(None)
        if link not in SUPPORTED_LINKS:
            raise RuntimeError(f"{_OWNER} supports {SUPPORTED_LINKS}, got {link}")
        max_bytes = int(max_bytes)
        if not 0 < max_bytes <= MAX_PAYLOAD_BYTES:
            raise ValueError(
                f"max_bytes must be in (0, {MAX_PAYLOAD_BYTES}], got {max_bytes}"
            )
        if level == RAW:
            raise ValueError(
                "RAW is an all-gather level only; pass it to all_gather(level=RAW)"
            )
        codec = _codec_of(level)
        if device is None:
            device = torch.device("cuda", torch.cuda.current_device())
        device = torch.device(device)
        self._device_index = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        self.device = torch.device("cuda", self._device_index)
        self.group = group
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.max_bytes = max_bytes
        self.level = int(level)
        self.block = int(block)

        # Every rank must agree on what shapes the inbox and on what a call
        # accepts; a mismatch would hang the first call, so fail here instead.
        mine = (max_bytes, int(level), int(block), grid_cap)
        theirs = [None] * world_size
        dist.all_gather_object(theirs, mine, group=group)
        if any(t != mine for t in theirs):
            raise ValueError(
                f"{_OWNER}: (max_bytes, level, block, grid_cap) differ across "
                f"ranks: {theirs}"
            )

        with torch.cuda.device(self._device_index):
            cu_count = self._cu_count = int(
                torch.cuda.get_device_properties(
                    self._device_index
                ).multi_processor_count
            )
            lds_capacity = get_lds_capacity_bytes(arch)
            requested = int(grid_cap) if grid_cap is not None else 4 * cu_count
            grid = requested
            for c in LEVEL_CODECS.values():
                grid = clamp_grid_cap(
                    grid,
                    arch=arch,
                    world_size=world_size,
                    super_tile=1,
                    cu_count=cu_count,
                    block=self.block,
                    handshake="lamport",
                    codec=_RESIDENCY_CODEC[c],
                )
                wg_lds = lds_bytes(world_size, self.block, c)
                grid = min(grid, max(1, lds_capacity // wg_lds) * cu_count)
            shared = torch.tensor(grid, dtype=torch.int64)
            dist.all_reduce(shared, op=dist.ReduceOp.MIN, group=group)
            self.grid = int(shared.item())
            inbox_flags, _ = resolve_inbox_flags(INBOX_MEMORY, world_size, link)
            self._specs = {}
            first = self._spec("rs", codec, False)
            # The one inbox and colour array every kernel shares.
            self._engine = _StEngine(
                spec=first,
                group=group,
                rank=self.rank,
                world_size=self.world_size,
                inbox_flags=inbox_flags,
            )
        self._hints = {}
        self.chunk_bytes = chunk_bytes(world_size, self.block)

    # ---- kernels -----------------------------------------------------------

    def _spec(
        self, op: str, codec: str, own_via_codec: bool, stacked: bool = False
    ) -> dict:
        key = (op, codec, own_via_codec, stacked)
        spec = self._specs.get(key)
        if spec is None:
            spec = make_quick_rs_ag_kernel(
                op=op,
                world_size=self.world_size,
                rank=self.rank,
                grid=self.grid,
                codec=codec,
                block=self.block,
                own_via_codec=own_via_codec,
                stacked=stacked,
            )
            self._specs[key] = spec
        return spec

    def _load_checked(self, spec, args) -> dict:
        """Compile and load *spec*'s kernel without launching it, with its
        whole grid resident, and return the compile hints of that binary.
        See ``FlyQuickAllReduce._load_checked``."""
        launch = spec["launch"]
        hints = self._hints.get(spec["tag"])
        if hints is not None:
            return hints
        check_launch_outside_capture(launch, owner=_OWNER)
        compiled = load_launcher(launch, *args)
        hints = {}
        if not grid_is_resident(compiled, grid=self.grid, cu_count=self._cu_count):
            hints = {
                "waves_per_eu": resident_waves_per_eu(
                    grid=self.grid, block=self.block, cu_count=self._cu_count
                )
            }
            with CompilationContext.compile_hints(hints):
                compiled = load_launcher(launch, *args)
            check_resident_grid(
                launch, compiled, grid=self.grid, cu_count=self._cu_count, owner=_OWNER
            )
            logger.info(
                "%s: %s compiled under waves_per_eu=%d to keep %d workgroups "
                "resident",
                _OWNER,
                kernel_symbol(launch),
                hints["waves_per_eu"],
                self.grid,
            )
        self._hints[spec["tag"]] = hints
        return hints

    def _launch(self, spec, inp, out, *, block_bytes, aux_bytes, length, stream=None):
        """Launch *spec*'s kernel. *length* is the bytes each rank's slice of
        the call spans (the reduce-scatter's block plus halo, the
        all-gather's block), which sets the tile count."""
        if self._engine is None:
            raise RuntimeError(f"{_OWNER} is closed")
        num_tiles = max(1, -(-length // self.chunk_bytes))
        # The kernel's HBM views take 32-bit byte offsets, up to the end of
        # the last (partial) tile.
        if num_tiles * self.chunk_bytes > 1 << 32:
            raise ValueError(
                f"{length} B per rank, in whole tiles of {self.chunk_bytes} B, "
                "is over 4 GiB"
            )
        if stream is None:
            stream = Stream(torch.cuda.current_stream(self._device_index))
        elif not isinstance(stream, Stream):
            stream = Stream(stream)
        args = (
            Int64(block_bytes),
            Int64(aux_bytes),
            Int32(num_tiles),
            Int64(int(inp.data_ptr())),
            Int64(int(out.data_ptr())),
            *(Int64(p) for p in self._engine.peer_args(WORLD)),
            Int64(self._engine.colors_ptr()),
            Int32(min(num_tiles, self.grid)),
            stream,
        )
        launch = spec["launch"]
        self._has_launched = True
        with torch.cuda.device(self._device_index):
            hints = self._load_checked(spec, args)
            with CompilationContext.compile_hints(hints):
                _run_compiled(launch, *args)

    def compile(
        self, levels=None, *, halo: bool = False, stacked: bool = False
    ) -> None:
        """Compile and load the kernels of *levels* (default: this object's)
        on this rank, so that a later call can be captured in a graph. With
        *halo*, the reduce-scatter's halo variant too; with *stacked*, the
        segment-major all-gather. RAW has the all-gathers only. Launches
        nothing."""
        levels = (self.level,) if levels is None else tuple(levels)
        stream = Stream(torch.cuda.current_stream(self._device_index))
        for level in levels:
            codec = _codec_of(level)
            variants = [("ag", codec, False, False)]
            if level != RAW:
                variants.append(("rs", codec, False, False))
                if halo and codec != "bf16":
                    variants.append(("rs", codec, True, False))
            if stacked:
                variants.append(("ag", codec, False, True))
            for op, c, own_q, stk in variants:
                spec = self._spec(op, c, own_q, stk)
                args = (
                    Int64(0),
                    Int64(0),
                    Int32(1),
                    Int64(0),
                    Int64(0),
                    *(Int64(p) for p in self._engine.peer_args(WORLD)),
                    Int64(self._engine.colors_ptr()),
                    Int32(1),
                    stream,
                )
                with torch.cuda.device(self._device_index):
                    self._load_checked(spec, args)

    # ---- checks ------------------------------------------------------------

    def _check_tensor(self, t, name: str, ndim: int, dtype=torch.bfloat16) -> None:
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if t.dtype != dtype:
            raise ValueError(f"{name} must be {dtype}, got {t.dtype}")
        if t.device != self.device:
            raise ValueError(f"{name} must be on {self.device}, got {t.device}")
        if t.dim() != ndim:
            raise ValueError(f"{name} must be {ndim}-D, got shape {tuple(t.shape)}")
        if not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        if int(t.data_ptr()) % 16:
            raise ValueError(f"{name} must be 16-byte aligned")
        if t.numel() == 0:
            raise ValueError(f"{name} must not be empty")

    @staticmethod
    def _check_disjoint(a, b) -> None:
        a0, b0 = int(a.data_ptr()), int(b.data_ptr())
        a1 = a0 + a.numel() * a.element_size()
        b1 = b0 + b.numel() * b.element_size()
        if max(a0, b0) < min(a1, b1):
            raise ValueError("input and output must not overlap")

    # ---- ops ---------------------------------------------------------------

    def reduce_scatter(self, full, out=None, halo_rows: int = 0, *, stream=None):
        """This rank's rows of the sum of every rank's *full*, plus
        *halo_rows* rows before them (after them on rank 0)."""
        self._check_tensor(full, "full", 2)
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
        self._check_disjoint(full, out)
        spec = self._spec("rs", codec, halo_rows > 0 and codec != "bf16")
        self._launch(
            spec,
            full,
            out,
            block_bytes=block_bytes,
            aux_bytes=halo_bytes,
            length=block_bytes + halo_bytes,
            stream=stream,
        )
        return out

    def all_gather(self, shard, out=None, level=None, *, stream=None):
        """Every rank's *shard*, concatenated in rank order.

        *shard* is ``(S, H)``, gathered into ``(W*S, H)``, or ``(n, S, H)``,
        gathered segment-major into ``(n, W*S, H)``: ``out[s, r*S:(r+1)*S]``
        is rank ``r``'s segment ``s``.

        At ``level=RAW`` *shard* may be any dtype; its bytes arrive unchanged.
        Every other level takes bf16.
        """
        level = self.level if level is None else int(level)
        codec = _codec_of(level)
        if not isinstance(shard, torch.Tensor):
            raise TypeError("shard must be a torch.Tensor")
        dtype = shard.dtype if level == RAW else torch.bfloat16
        stacked = shard.dim() == 3
        self._check_tensor(shard, "shard", 3 if stacked else 2, dtype)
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
        self._check_disjoint(shard, out)
        # One segment is the plain gather.
        stacked = stacked and n > 1
        spec = self._spec("ag", codec, False, stacked)
        self._launch(
            spec,
            shard,
            out,
            block_bytes=block_bytes,
            aux_bytes=seg_bytes if stacked else 0,
            length=block_bytes,
            stream=stream,
        )
        return out

    # ---- lifetime ----------------------------------------------------------

    @property
    def inbox_bytes(self) -> int:
        return 0 if self._engine is None else int(self._engine.buf_bytes)

    def close(self) -> None:
        """Free the inbox. Every rank must close after its last call has
        completed on every rank."""
        eng = getattr(self, "_engine", None)
        if eng is None:
            return
        with torch.cuda.device(self._device_index):
            if self._has_launched:
                torch.cuda.synchronize(self._device_index)
                self._has_launched = False
            eng.close()
        self._engine = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001
            return
