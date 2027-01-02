# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""``FlyQuickRsAg``: row-block reduce-scatter and all-gather on the Lamport
handshake (``kernels/comm/quick_rs_ag_mesh.py``).

* ``reduce_scatter(full, out=None, halo_rows=0)``: ``full`` is this rank's
  bf16 ``[T, H]`` partial. ``out`` holds this rank's rows of the sum,
  ``[r*T/W, (r+1)*T/W)``, plus ``halo_rows`` rows before them (after them on
  rank 0). A halo row is bitwise equal to the same row on its owner.
* ``all_gather(shard, out=None, level=None)``: ``shard`` is this rank's
  ``[S, H]`` block. ``out`` is the ``[W*S, H]`` concatenation in rank order,
  bitwise equal on every rank. A stacked ``[n, S, H]`` shard is gathered
  segment-major into ``[n, W*S, H]``.

Levels:

* ``FP``: exact. The reduce-scatter sends bf16 and sums in fp32 in rank
  order. The all-gather is the ``RAW`` kernel, so every bit pattern arrives
  unchanged, NaN payloads included.
* ``INT8``, ``INT6``, ``INT4``: quantize each value once per call, in groups
  of 16 with an E5M2 scale.
* ``RAW``: all-gather only. Moves the shard's bytes unchanged, any dtype.

Calls may follow in any order: one inbox and one colour per block serve every
kernel.

Every rank must make the same calls in the same order. Calls of one object
must not overlap: run them on one stream, or order streams with events.
Overlapping calls would share the colour array and inbox regions.

Collective operations: construction (exchanges IPC handles over *group*, which
must not be an NCCL group) and the first load of each kernel (ranks vote over
*group*).
"""

from __future__ import annotations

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
    kernel_symbol,
    load_resident,
    require_arch,
    resolve_inbox_flags,
)
from .kernels.comm.quick_rs_ag_mesh import (
    INBOX_MEMORY,
    RS_CODECS,
    check_block,
    chunk_bytes,
    grain_bytes,
    lds_bytes,
    make_quick_rs_ag_kernel,
)
from .kernels.comm.transport import WORLD
from .kernels.tensor_shim import _run_compiled
from .rs_ag_policy import SUPPORTED_ARCHS, SUPPORTED_LINKS

FP, INT8, INT6, INT4, RAW = 0, 1, 2, 3, 4
LEVEL_NAMES = {FP: "FP", INT8: "INT8", INT6: "INT6", INT4: "INT4", RAW: "RAW"}
# The wire codec of each level's reduce-scatter.
LEVEL_CODECS = {FP: "bf16", INT8: "int8", INT6: "int6", INT4: "int4", RAW: "raw"}
# The wire codec of each level's all-gather. The exact gather moves bytes as
# ``raw`` does: ``bf16`` sends a dword of two ``0xFFFF`` NaNs as
# ``0x7FFF7FFF``, which a gather could not restore.
GATHER_CODECS = {**LEVEL_CODECS, FP: "raw"}
# Threads per workgroup.
DEFAULT_BLOCK = 256
_OWNER = "FlyQuickRsAg"
# ``clamp_grid_cap`` tables are keyed by all-reduce wire formats. The exact
# codec has the fp16 passthrough geometry. INT8 and ``raw`` use the widest,
# fp16.
_RESIDENCY_CODEC = {
    "bf16": "fp16",
    "int8": "fp16",
    "int6": "int6",
    "int4": "int4",
    "raw": "fp16",
}


def _rs_prefetch(codec: str, num_tiles: int, grid: int) -> bool:
    """Whether a reduce-scatter of *num_tiles* tiles uses the pipelined kernel.

    It overlaps a block's next tile with its current one, which hides the
    quantize. It pays off only at quantized levels, and only if some block has
    a second tile.
    """
    return codec != "bf16" and num_tiles > grid


def _rs_variant(codec: str, num_tiles: int, grid: int, halo: bool) -> tuple:
    """``_spec`` arguments ``(op, codec, own_via_codec, stacked, prefetch)``
    of the reduce-scatter kernel a call launches."""
    return (
        "rs",
        codec,
        halo and codec != "bf16",
        False,
        _rs_prefetch(codec, num_tiles, grid),
    )


def _codec_of(level: int) -> str:
    """The reduce-scatter codec of *level*."""
    if level not in LEVEL_NAMES:
        raise ValueError(f"level must be one of {sorted(LEVEL_NAMES)}, got {level!r}")
    return LEVEL_CODECS[level]


def _gather_codec_of(level: int) -> str:
    """The all-gather codec of *level*."""
    _codec_of(level)
    return GATHER_CODECS[level]


def _max_lds_bytes(world_size: int, block: int, codec: str) -> int:
    """LDS bytes of the largest kernel a call at *codec* can launch: the
    pipelined reduce-scatter at a quantized codec (``_rs_prefetch``), else
    one pack buffer (all-gathers, the exact reduce-scatter)."""
    pipelined = codec in RS_CODECS and codec != "bf16"
    op = "rs" if pipelined else "ag"
    return lds_bytes(world_size, block, codec, op, prefetch=pipelined)


def _slot_codecs(level: int, gather_levels) -> tuple[str, ...]:
    """Codecs of every kernel an object of *level* serving the all-gathers of
    *gather_levels* can launch. They size its inbox slots."""
    codecs = {_gather_codec_of(lv) for lv in gather_levels}
    codecs.add(_codec_of(level))
    return tuple(sorted(codecs))


class FlyQuickRsAg:
    """Reduce-scatter and all-gather of row blocks over an intra-node group.

    *max_bytes* bounds the full tensor of any call (reduce-scatter input,
    all-gather output). The inbox size depends on the grid and on the widest
    codec the object serves, not on it.

    *gather_levels* are the levels whose all-gathers the object serves besides
    its own *level* (default: every level). Leaving out the wider ones shrinks
    the inbox. An all-gather at a level it does not serve raises.
    """

    @staticmethod
    def supported(world_size: int) -> bool:
        """Whether this build runs at *world_size* on this device and link
        (the constructor checks that need no group)."""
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
        block: int = DEFAULT_BLOCK,
        gather_levels=None,
    ):
        self._engine = None
        self._has_launched = False
        rank = dist.get_rank(group=group)
        world_size = dist.get_world_size(group=group)
        # Group properties; the same on every rank.
        check_world_size(world_size)
        _validate_ipc_process_group(
            group, rank=rank, world_size=world_size, owner=_OWNER
        )
        if gather_levels is None:
            gather_levels = tuple(LEVEL_NAMES)
        # Share the verdict first so all ranks raise together.
        try:
            arch, link, codec = self._check_args(max_bytes, level, block)
            gather_levels = tuple(sorted({int(lv) for lv in gather_levels} | {level}))
            for lv in gather_levels:
                _codec_of(lv)
            device, cu_count = self._check_device(device)
            error = None
        except (ValueError, RuntimeError, TypeError, AssertionError) as e:
            error = e
        # Ranks must agree on the inbox shape and on what a call accepts;
        # a mismatch would hang the first call.
        mine = (max_bytes, level, block, grid_cap, gather_levels)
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
                f"{_OWNER}: (max_bytes, level, block, grid_cap, gather_levels) "
                f"differ across ranks: {[t for t, _ in theirs]}"
            )
        self._device_index = device.index
        self.device = device
        self.group = group
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.max_bytes = int(max_bytes)
        self.level = int(level)
        self.block = int(block)
        self.gather_levels = gather_levels
        self._slot_codecs = _slot_codecs(self.level, gather_levels)

        with torch.cuda.device(self._device_index):
            self._cu_count = cu_count
            lds_capacity = get_lds_capacity_bytes(arch)
            requested = int(grid_cap) if grid_cap is not None else 4 * cu_count
            grid = requested
            # Over every codec, whatever the object serves: the grid, and with
            # it each kernel's geometry, is the same for every object.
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
                wg_lds = _max_lds_bytes(world_size, self.block, c)
                grid = min(grid, max(1, lds_capacity // wg_lds) * cu_count)
            shared = torch.tensor(grid, dtype=torch.int64)
            dist.all_reduce(shared, op=dist.ReduceOp.MIN, group=group)
            self.grid = int(shared.item())
            inbox_flags, _ = resolve_inbox_flags(INBOX_MEMORY, world_size, link)
            self._specs = {}
            first = self._spec("rs", codec, False, prefetch=codec != "bf16")
            # The inbox and colour array shared by all kernels.
            self._engine = _StEngine(
                spec=first,
                group=group,
                rank=self.rank,
                world_size=self.world_size,
                inbox_flags=inbox_flags,
            )
        self._hints = {}
        self.chunk_bytes = chunk_bytes(world_size, self.block)

    @staticmethod
    def _check_device(device) -> tuple[torch.device, int]:
        """``(device, cu_count)`` of *device* (default: the current one), or
        raise if this process cannot use it. Runs before the construction
        vote: a rank that failed later, entering the device, would leave its
        peers waiting in the next collective."""
        if device is None:
            device = torch.device("cuda", torch.cuda.current_device())
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError(f"device must be a CUDA device, got {device}")
        index = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        count = torch.cuda.device_count()
        if not 0 <= index < count:
            raise ValueError(f"device {device} is not one of the {count} visible GPUs")
        cu_count = int(torch.cuda.get_device_properties(index).multi_processor_count)
        return torch.device("cuda", index), cu_count

    @staticmethod
    def _check_args(max_bytes, level, block) -> tuple[str, str, str]:
        """Return ``(arch, link, codec)`` of this process, or raise if it
        cannot build the requested engine."""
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
        check_block(block)
        return arch, link, codec

    # ---- kernels -----------------------------------------------------------

    def _spec(
        self,
        op: str,
        codec: str,
        own_via_codec: bool,
        stacked: bool = False,
        prefetch: bool = True,
    ) -> dict:
        key = (op, codec, own_via_codec, stacked, prefetch and op == "rs")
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
                prefetch=prefetch,
                slot_codecs=self._slot_codecs,
            )
            self._specs[key] = spec
        return spec

    def _load_checked(self, spec, args) -> dict:
        """Compile and load *spec*'s kernel without launching it, with the
        whole grid resident, and return its compile hints. See
        ``FlyQuickAllReduce._load_checked``.

        The first load of a kernel is a vote over the group. A compile or load
        may fail on one rank only, and its peers would wait in their launch
        forever, so all ranks raise together. All ranks reach the first load
        of a kernel at the same call."""
        launch = spec["launch"]
        hints = self._hints.get(spec["tag"])
        if hints is not None:
            return hints
        check_launch_outside_capture(
            launch,
            owner=_OWNER,
            hint="compile() the kernels the captured calls take",
        )
        error = None
        try:
            hints = load_resident(
                launch,
                args,
                grid=self.grid,
                block=self.block,
                cu_count=self._cu_count,
                owner=_OWNER,
            )
        except Exception as e:  # noqa: BLE001
            error = e
        ok = torch.tensor([error is None], dtype=torch.int32)
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=self.group)
        if error is not None:
            raise error
        if not ok.item():
            raise RuntimeError(
                f"{_OWNER}: {kernel_symbol(launch)} failed to compile or load "
                "on a peer rank"
            )
        self._hints[spec["tag"]] = hints
        return hints

    def _launch(self, spec, inp, out, *, block_bytes, aux_bytes, length):
        """Launch *spec*'s kernel on the current stream. *length* is the bytes
        of one rank's slice (reduce-scatter: block plus halo; all-gather:
        block). It sets the tile count."""
        if self._engine is None:
            raise RuntimeError(f"{_OWNER} is closed")
        num_tiles = max(1, -(-length // self.chunk_bytes))
        # The kernel's HBM views use 32-bit byte offsets, up to the end of the
        # last (partial) tile.
        if num_tiles * self.chunk_bytes > 1 << 32:
            raise ValueError(
                f"{length} B per rank, in whole tiles of {self.chunk_bytes} B, "
                "is over 4 GiB"
            )
        stream = fx.Stream(torch.cuda.current_stream(self._device_index))
        args = (
            fx.Int64(block_bytes),
            fx.Int64(aux_bytes),
            fx.Int32(num_tiles),
            fx.Int64(int(inp.data_ptr())),
            fx.Int64(int(out.data_ptr())),
            *(fx.Int64(p) for p in self._engine.peer_args(WORLD)),
            fx.Int64(self._engine.colors_ptr()),
            fx.Int32(min(num_tiles, self.grid)),
            stream,
        )
        launch = spec["launch"]
        self._has_launched = True
        with torch.cuda.device(self._device_index):
            if getattr(launch, "_cf", None) is not None:
                # Already loaded and checked under its hints.
                _run_compiled(launch, *args)
                return
            hints = self._load_checked(spec, args)
            with CompilationContext.compile_hints(hints):
                _run_compiled(launch, *args)

    @staticmethod
    def _compile_variants(
        level, gather_levels, *, halo: bool, stacked: bool, reduce_scatter: bool
    ) -> list[tuple]:
        """``_spec`` arguments ``(op, codec, own_via_codec, stacked, prefetch)``
        of every kernel ``compile`` builds: the all-gathers of
        *gather_levels*, then the reduce-scatters of *level*."""
        variants = []
        for lv in gather_levels:
            codec = _gather_codec_of(lv)
            variants.append(("ag", codec, False, False, False))
            if stacked:
                variants.append(("ag", codec, False, True, False))
        if reduce_scatter:
            codec = _codec_of(level)
            # Every reduce-scatter kernel a call can pick (``_rs_prefetch``).
            for pf in (True, False) if codec != "bf16" else (False,):
                variants.append(("rs", codec, False, False, pf))
                if halo and codec != "bf16":
                    variants.append(("rs", codec, True, False, pf))
        # Levels may share a kernel.
        return list(dict.fromkeys(variants))

    def compile(
        self,
        levels=None,
        *,
        halo: bool = False,
        stacked: bool = False,
        reduce_scatter: bool = True,
    ) -> None:
        """Compile and load the all-gathers of *levels* (default: this
        object's level) and this object's reduce-scatters, so that a later
        call can be captured in a graph.

        *halo* adds the reduce-scatter halo variant, *stacked* the
        segment-major all-gather, and ``reduce_scatter=False`` builds
        all-gathers only. Collective: the first load of each kernel is voted
        (``_load_checked``)."""
        levels = (self.level,) if levels is None else tuple(levels)
        for lv in levels:
            self._check_gather_level(lv)
        stream = fx.Stream(torch.cuda.current_stream(self._device_index))
        variants = self._compile_variants(
            self.level,
            levels,
            halo=halo,
            stacked=stacked,
            reduce_scatter=reduce_scatter,
        )
        for op, c, own_q, stk, pf in variants:
            spec = self._spec(op, c, own_q, stk, pf)
            args = (
                fx.Int64(0),
                fx.Int64(0),
                fx.Int32(1),
                fx.Int64(0),
                fx.Int64(0),
                *(fx.Int64(p) for p in self._engine.peer_args(WORLD)),
                fx.Int64(self._engine.colors_ptr()),
                fx.Int32(1),
                stream,
            )
            with torch.cuda.device(self._device_index):
                self._load_checked(spec, args)

    # ---- checks ------------------------------------------------------------

    def _check_gather_level(self, level: int) -> str:
        """The codec of an all-gather at *level*, or raise if this object
        does not serve it."""
        codec = _gather_codec_of(level)
        if level not in self.gather_levels:
            served = [LEVEL_NAMES[lv] for lv in self.gather_levels]
            raise ValueError(
                f"{_OWNER} serves all-gathers at {served}, not "
                f"{LEVEL_NAMES[level]}: its inbox is sized for those"
            )
        return codec

    # A call raises only on what all ranks share: dtypes, shapes and sizes.
    # Addresses and strides are per rank, and a raise on one rank would leave
    # its peers spinning in the kernel. A tensor the kernel cannot take as is
    # goes through a fresh tensor instead.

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
        """Whether the kernel can take *t* as it is. The memory of a conjugate
        or negative view holds the values before the conjugation or negation,
        so those go through a fresh tensor too."""
        return (
            t.is_contiguous()
            and int(t.data_ptr()) % 16 == 0
            and not t.is_conj()
            and not t.is_neg()
        )

    @classmethod
    def _staged_input(cls, t):
        """*t*, or a contiguous, aligned copy of its values."""
        if cls._direct(t):
            return t
        t = t.resolve_conj().resolve_neg()
        return t if cls._direct(t) else t.clone(memory_format=torch.contiguous_format)

    @classmethod
    def _output_of(cls, inp, out):
        """*out* itself, or a fresh tensor to copy from afterwards if *out* is
        strided, misaligned, a conjugate or negative view (``copy_`` applies
        the view's bit), or overlaps *inp* (the kernel reads *inp* while it
        writes)."""
        a0, b0 = int(inp.data_ptr()), int(out.data_ptr())
        a1 = a0 + inp.numel() * inp.element_size()
        b1 = b0 + out.numel() * out.element_size()
        if cls._direct(out) and not max(a0, b0) < min(a1, b1):
            return out
        return torch.empty(out.shape, dtype=out.dtype, device=out.device)

    # ---- ops ---------------------------------------------------------------

    def reduce_scatter(self, full, out=None, halo_rows: int = 0, *, stream=None):
        """This rank's rows of the sum of every rank's *full*, plus *halo_rows*
        rows before them (after them on rank 0). Runs on *stream*
        (``torch.cuda.Stream``) if given, else the current stream."""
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
        num_tiles = -(-(block_bytes + halo_bytes) // self.chunk_bytes)
        spec = self._spec(*_rs_variant(codec, num_tiles, self.grid, halo_rows > 0))
        self._launch(
            spec,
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
        """Concatenate every rank's *shard* in rank order.

        *shard* is ``(S, H)``, gathered into ``(W*S, H)``, or ``(n, S, H)``,
        gathered segment-major into ``(n, W*S, H)``, where ``out[s, r*S:(r+1)*S]``
        is rank ``r``'s segment ``s``.

        ``level=RAW`` takes any dtype and keeps the bytes unchanged. Other
        levels take bf16. Runs on *stream* (``torch.cuda.Stream``) if given,
        else the current stream.
        """
        if stream is not None:
            with torch.cuda.stream(stream):
                return self.all_gather(shard, out, level)
        level = self.level if level is None else int(level)
        codec = self._check_gather_level(level)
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
        spec = self._spec("ag", codec, False, stacked)
        self._launch(
            spec,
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
        return 0 if self._engine is None else int(self._engine.buf_bytes)

    def close(self) -> None:
        """Free the inbox. Close only after the last call has completed on
        every rank."""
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
