# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project

"""Host side of the ``pull`` schedule of ``FlyQuickAllReduceRMSNorm``: bf16 all-reduce + residual add + Gemma
RMSNorm on registered CUDA-graph inputs (TP4, gfx950, hidden 6144).

``PullAllReduceRMSNorm`` is what ``FlyQuickAllReduceRMSNorm(algorithm="pull")`` delegates to. Its wire is plain bf16
rows read in place, so it has no codec and no super-tile ladder; the ranks exchange two things instead:

* one uncached flag + reduced-row buffer per rank (``quick_allreduce_pull`` documents the layout), and
* the address of every graph-captured input. Calls recorded inside ``capture()`` each take a row of an int64[4]
  table; when the context exits the ranks exchange the IPC handles of the inputs' allocations and fill the rows, so
  the kernels read the peers' inputs through the table with no copy. ``capture()`` is the counterpart of
  ``CustomAllreduce.capture()``; calls outside a registered capture are declined (``accepts``) and the caller's next
  backend serves them.

Which payloads it serves and which kernel serves each is not decided here: the payload window is the ``pull`` window
of the fused policy row (``allreduce_policy.FUSED_FAMILY_POLICIES``, ``AITER_FLY_AR_FUSED_PULL_{MIN,MAX}_BYTES``) and
the kernel of each payload is a rung of the ``pull`` ladder of the width (``fused_allreduce_ladders.json``). The
kernels and the numerics follow amd-kernels' ``StagedArNormComm`` registered tiers
(``allreduce_add_rmsnorm/staged_host.py`` and ``host.py``): the residual output equals AITER's two-stage fp32 rank sum
bit for bit except a rare fp32 summation-order difference, and the norm output matches ``gemma_add_rmsnorm`` (Triton's
``tl.sum`` order).
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import logging
import struct

import torch
import torch.distributed as dist
from flydsl.expr.typing import Int32, Int64, Stream

from aiter.utility.dtypes import fp8, fp8_e8m0

from . import allreduce_policy as policy
from .comm_collectives_host_shared import (
    _cuda_index,
    _validate_ipc_process_group,
    aligned_destination,
    aligned_payload,
    check_launch_outside_capture,
    launcher_loaded,
    preload_launcher,
    require_arch,
)
from .ipc_heap import IpcHeap
from .kernels.comm import quick_allreduce_pull as K
from .kernels.tensor_shim import _run_compiled

logger = logging.getLogger("aiter")

WORLD = K.WORLD
HIDDEN = K.H
ROW_BYTES = 2 * HIDDEN
#: Rows the flag tables of the kernels hold: the physical bound, whatever the policy window says.
MAX_ROWS = K.MAX_ROWS
#: Captured calls the address table holds.
MAX_ENTRIES = 1 << 15


def _f32_bits(v: float) -> int:
    return struct.unpack("<i", struct.pack("<f", v))[0]


# One launcher object per device: `preload_launcher` and `launcher_loaded` use the builds of the object
# itself, not of `_run_compiled`'s copy for a further GPU, so engines of two GPUs must not share one.
@functools.cache
def _oneshot_kernel(device: int, mxfp8: bool = False):
    return K.make_oneshot_ack_kernel(mxfp8)


@functools.cache
def _pull_kernel(device: int, wave: bool, mxfp8: bool = False):
    return K.make_pull_kernel(wave, mxfp8)


@functools.cache
def _stream_kernel(device: int, rpw: int, hoist: bool, mxfp8: bool = False):
    return K.make_stream_pull_kernel(rpw, hoist, mxfp8)


def rung_name(rung: policy.FusedPullRung) -> str:
    return "_".join(
        str(k).lower() if not isinstance(k, bool) else ("wave" if k else "block")
        for k in rung.cfg
    )


class _IpcRegistry:
    """The peers' views of graph-captured input allocations, opened once per handle."""

    def __init__(self):
        self.opened: dict[bytes, int] = {}
        hip = IpcHeap._load_hip()
        hip.hipMemGetAddressRange.restype = ctypes.c_int
        hip.hipMemGetAddressRange.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p,
        ]
        self._hip = hip

    def export(self, ptr: int) -> tuple[int, bytes]:
        """(base of the allocation holding *ptr*, its IPC handle)."""
        base, size = ctypes.c_void_p(), ctypes.c_size_t()
        rc = self._hip.hipMemGetAddressRange(
            ctypes.byref(base), ctypes.byref(size), ctypes.c_void_p(ptr)
        )
        if rc != 0:
            raise RuntimeError(f"hipMemGetAddressRange failed: {rc}")
        return int(base.value), IpcHeap.get_mem_handle_bytes(int(base.value))

    def open(self, handle: bytes) -> int:
        if handle not in self.opened:
            self.opened[handle] = IpcHeap.open_mem_handle(handle)
        return self.opened[handle]

    def close(self):
        for base in self.opened.values():
            try:
                IpcHeap.close_mem_handle(base)
            except RuntimeError:
                pass
        self.opened.clear()


class PullAllReduceRMSNorm:
    """TP4 bf16 all-reduce + residual add + Gemma RMSNorm of rows of 6144, on graph-registered inputs.

    *window* (``policy.Window``, payload bytes) is where the engine serves and *ladders* maps a hidden width to its
    ``policy.FusedPullRung`` ladder, both from the fused policy (``allreduce_policy``): this class has no thresholds of
    its own, only the physical bound ``MAX_ROWS`` of the kernels' flag tables.

    Construction is a collective (IPC handle exchange of one flag buffer per rank). ``capture()`` wraps every graph
    capture on every rank. ``accepts`` says whether a call is served; ``allreduce_rmsnorm`` raises when it is not.
    """

    def __init__(
        self, *, group, device, rank: int, world_size: int, window, ladders: dict
    ):
        if window is None or window.is_empty:
            raise ValueError("the pull window is empty: nothing to serve")
        # The kernels are built for one width; a ladder for another one has nothing to run on.
        self._ladders = {
            int(h): tuple(r) for h, r in ladders.items() if int(h) == HIDDEN
        }
        if not self._ladders:
            raise ValueError(f"no pull ladder for hidden={HIDDEN}")
        self.window = window
        self.max_rows = min(MAX_ROWS, window.inclusive_range()[1] // ROW_BYTES)
        # The MXFP8 output's switch: every rank must serve it alike (the
        # caller clears it on every rank unless all of them built its kernels,
        # `mxfp8_loaded`).
        self.mxfp8_enabled = True
        self._preloaded = ()
        for ladder in self._ladders.values():
            self._check_ladder(ladder)
        if int(world_size) != WORLD:
            raise ValueError(f"the pull schedule is TP{WORLD} only, got TP{world_size}")
        _validate_ipc_process_group(
            group, rank=int(rank), world_size=world_size, owner="PullAllReduceRMSNorm"
        )
        arch = require_arch(owner="PullAllReduceRMSNorm")
        if arch != "gfx950":
            raise ValueError(f"the pull schedule needs gfx950, got {arch}")
        self._device_index = _cuda_index(device, owner="PullAllReduceRMSNorm")
        self.device = torch.device("cuda", self._device_index)
        self.group = group
        self.rank = int(rank)
        self.world_size = WORLD
        self._buf = None
        self._peer_bases: list[int | None] = [None] * WORLD
        self._bufs: list[int] = []
        self._registry = None
        self._inputs: list[int] = []  # this rank's input address per table row
        self._filled = 0
        self._capturing = False
        self._launched = False
        # Setup has two collectives; a rank that fails still takes part in both and reports through them, so
        # its peers cannot hang (see ``_StEngine``).
        error = None
        try:
            with torch.cuda.device(self._device_index):
                self._buf = IpcHeap.alloc_uncached(K.BUF_BYTES)
                mine = IpcHeap.get_mem_handle_bytes(self._buf)
                self._registry = _IpcRegistry()
        except Exception as e:  # noqa: BLE001
            error = e
            mine = None
        try:
            handles = IpcHeap.gather_object_list_via_broadcast(group, mine)
        except Exception:
            self.close()
            raise
        if error is None:
            try:
                if any(h is None for h in handles):
                    raise RuntimeError("a peer rank failed to allocate its pull buffer")
                for r in range(WORLD):
                    if r == self.rank:
                        self._bufs.append(self._buf)
                    else:
                        self._peer_bases[r] = IpcHeap.open_mem_handle(bytes(handles[r]))
                        self._bufs.append(self._peer_bases[r])
                with torch.cuda.device(self._device_index):
                    # the call counts (ack, pull, stream domains) and the table are written by this rank only
                    self._counts = torch.zeros(
                        3 * K.MAX_ROWS, dtype=torch.int32, device=self.device
                    )
                    self._table = torch.zeros(
                        (MAX_ENTRIES, WORLD), dtype=torch.int64, device=self.device
                    )
                    torch.cuda.synchronize(self.device)
            except Exception as e:  # noqa: BLE001
                error = e
        ok = torch.tensor([0 if error is not None else 1], dtype=torch.int32)
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
        if error is not None or not ok.item():
            self.close()
            raise error or RuntimeError("a peer rank failed to set up the pull engine")

    def _check_ladder(self, ladder) -> None:
        """Refuse a ladder that runs a kernel on rows it is not known to survive:
        the one-row-per-workgroup kernels hang when their grid cannot be
        resident (``policy.PULL_KERNEL_MAX_ROWS``), and a hang inside a graph
        replay cannot be recovered."""
        first = max(1, -(-self.window.min // ROW_BYTES))
        for i, rung in enumerate(ladder):
            lo = max(first, -(-rung.min_bytes // ROW_BYTES))
            hi = self.max_rows
            if i + 1 < len(ladder):
                hi = min(hi, -(-ladder[i + 1].min_bytes // ROW_BYTES) - 1)
            cap = policy.PULL_KERNEL_MAX_ROWS[rung.kernel]
            if lo <= hi and hi > cap:
                raise ValueError(
                    f"pull ladder: the {rung.kernel} kernel serves rows {lo}..{hi} "
                    f"but is only known to run to {cap} rows"
                )

    # -- registration --------------------------------------------------------

    @contextlib.contextmanager
    def capture(self):
        """Around graph capture on every rank (same captures in the same order): the calls recorded inside take table
        rows, filled with the ranks' input addresses when the context exits (a collective).
        """
        self._capturing = True
        try:
            try:
                yield
            finally:
                self._capturing = False
            self.register_graph_buffers()
        except BaseException:
            # a capture that failed, in its body or at registration, is discarded:
            # its rows would never be filled, and the next capture would try to
            # register them again
            del self._inputs[self._filled :]
            raise

    @property
    def capturing(self) -> bool:
        return self._capturing

    def _row(self, x: torch.Tensor) -> int:
        n = len(self._inputs)
        if n >= MAX_ENTRIES:
            raise RuntimeError("PullAllReduceRMSNorm: address table full")
        self._inputs.append(x.data_ptr())
        return self._table.data_ptr() + n * WORLD * 8

    def register_graph_buffers(self) -> None:
        """Fill the rows taken since the last call with the four ranks' input addresses (a collective: the ranks
        captured the same calls in order). If any rank cannot export one of its inputs, every rank raises.
        """
        new = self._inputs[self._filled :]
        counts = IpcHeap.gather_object_list_via_broadcast(self.group, len(new))
        if len(set(counts)) != 1:
            raise RuntimeError(f"PullAllReduceRMSNorm: captured calls differ {counts}")
        if not new:
            return
        handles: list[bytes] = []
        index: dict[int, int] = {}
        metas = []
        mine = (handles, metas)
        try:
            for p in new:
                base, raw = self._registry.export(p)
                if base not in index:
                    index[base] = len(handles)
                    handles.append(raw)
                metas.append((index[base], p - base))
        except RuntimeError as e:
            # A rank that copied an unaligned input exports the copy, which the capture allocated and which is
            # exportable; its peers export the caller's tensors, which may not be. A failure is sent in the exchange,
            # so every rank raises.
            mine = f"rank {self.rank}: {e}"
        every = IpcHeap.gather_object_list_via_broadcast(self.group, mine)
        failed = [x for x in every if isinstance(x, str)]
        if failed:
            raise RuntimeError(
                "PullAllReduceRMSNorm: a captured input cannot be IPC-exported ("
                + "; ".join(failed)
                + "). Allocate every captured input inside the capture window, after expandable_segments "
                "are turned off (issue #4174)."
            )
        rows = torch.empty((len(new), WORLD), dtype=torch.int64)
        for r, (hs, ms) in enumerate(every):
            if r == self.rank:
                rows[:, r] = torch.tensor(new, dtype=torch.int64)
                continue
            bases = [self._registry.open(bytes(h)) for h in hs]
            rows[:, r] = torch.tensor([bases[i] + off for i, off in ms])
        self._table[self._filled : self._filled + len(new)].copy_(rows)
        torch.cuda.synchronize(self.device)
        self._filled += len(new)

    # -- selection -----------------------------------------------------------

    def rung(self, rows: int) -> policy.FusedPullRung:
        """The rung of the ladder that runs *rows* rows."""
        return policy.select_rung(self._ladders[HIDDEN], rows * ROW_BYTES)

    def tier_name(self, rows: int) -> str:
        return rung_name(self.rung(rows))

    def supports_hidden(self, hidden: int) -> bool:
        return int(hidden) in self._ladders

    def accepts(
        self, inp, residual_in, weight, out=None, residual_out=None, mxfp8=False
    ) -> bool:
        """Whether this call is served: registered graph capture, bf16 [rows, 6144], a payload inside the window, a contiguous
        input and residual rows of 16-byte multiples; ``mxfp8``: by ``allreduce_rmsnorm_mxfp8``. Never raises.

        Not by alignment: every rank must record the same calls (``register_graph_buffers``), so the
        entry points copy an unaligned operand and write an unaligned destination through an aligned one.
        """
        if not (self._capturing and torch.cuda.is_current_stream_capturing()):
            return False
        if len(self._inputs) >= MAX_ENTRIES:
            # the address table is full: the caller's next backend serves it
            return False
        if (
            inp.dim() != 2
            or inp.shape[1] != HIDDEN
            or not 0 < inp.shape[0] <= self.max_rows
        ):
            return False
        if not self.window.contains(inp.shape[0] * ROW_BYTES):
            return False
        for t in (inp, residual_in, weight):
            if t.dtype is not torch.bfloat16 or t.device.index != self._device_index:
                return False
        rows = inp.shape[0]
        if not inp.is_contiguous() or residual_in.shape != inp.shape:
            return False
        # the stride is an Int32 launch argument (the kernels widen it before the byte offset)
        if (
            residual_in.stride(1) != 1
            or residual_in.stride(0) % 8
            or residual_in.stride(0) >= 2**31
        ):
            return False
        if weight.numel() != HIDDEN or not weight.is_contiguous():
            return False
        for t in (out, residual_out):
            if t is not None and (
                t.dtype is not torch.bfloat16
                or t.device.index != self._device_index  # a CPU tensor has no index
                or tuple(t.shape) != (rows, HIDDEN)
                or not t.is_contiguous()
            ):
                return False
        if out is not None and residual_out is not None:
            # each kernel stores the residual and then the normalized row: overlapping destinations
            # cannot both be returned
            span = lambda t: (t.data_ptr(), t.data_ptr() + t.numel() * t.element_size())
            (a0, a1), (b0, b1) = span(out), span(residual_out)
            if a0 < b1 and b0 < a1:
                return False

        # A destination (out, residual_out) must not share bytes with a source (inp, residual_in,
        # weight) either, unless it is the exact same tensor (identical data_ptr, shape and stride:
        # every element then reads and writes the same address, so there is no cross-row hazard).
        # A shifted or partial overlap -- e.g. residual_out advanced one row from residual_in, or an
        # output row landing on weight -- lets one workgroup's write land on bytes a different
        # workgroup (or the weight read of every row) has not read yet.
        def _extent(t):
            if t.dim() == 2 and t.shape[0] > 0:
                lo = t.data_ptr()
                hi = (
                    lo
                    + ((t.shape[0] - 1) * t.stride(0) + t.shape[1]) * t.element_size()
                )
                return lo, hi
            return t.data_ptr(), t.data_ptr() + t.numel() * t.element_size()

        def _exact_alias(a, b):
            return (
                a.data_ptr() == b.data_ptr()
                and tuple(a.shape) == tuple(b.shape)
                and tuple(a.stride()) == tuple(b.stride())
            )

        for d in (out, residual_out):
            if d is None:
                continue
            d0, d1 = _extent(d)
            for s in (inp, residual_in, weight):
                if _exact_alias(d, s):
                    continue
                s0, s1 = _extent(s)
                if d0 < s1 and s0 < d1:
                    return False
        if mxfp8 and not self.mxfp8_enabled:
            return False
        if not launcher_loaded(self._launcher(rows, mxfp8)[0]):
            return False  # not preloaded: a capture cannot JIT-compile
        if self.rung(rows).kernel == "oneshot":
            # the one-shot acks after the norm stores start: an output over the input would race the readers
            lo, hi = inp.data_ptr(), inp.data_ptr() + inp.numel() * inp.element_size()
            for t in (out, residual_out):
                if t is not None and not (
                    t.data_ptr() >= hi
                    or t.data_ptr() + t.numel() * t.element_size() <= lo
                ):
                    return False
        return True

    # -- launch --------------------------------------------------------------

    def _launcher(self, rows: int, mxfp8: bool = False):
        key = self.rung(rows).cfg
        if key[0] == "oneshot":
            return _oneshot_kernel(self._device_index, mxfp8), K.ACK_OFF, 0
        if key[0] == "pull":
            return (
                _pull_kernel(self._device_index, key[1], mxfp8),
                K.PULL_OFF,
                K.MAX_ROWS,
            )
        return (
            _stream_kernel(self._device_index, key[1], key[2], mxfp8),
            K.STREAM_OFF,
            2 * K.MAX_ROWS,
        )

    def _args(self, bufoff, cntoff, rows, ptrs, res_stride, eps, stream, scale=0):
        x, res_in, w, out, res_out = ptrs
        return (
            Int32(rows),
            Int32((rows + WORLD - 1) // WORLD),
            Int32(self.rank),
            Int32(res_stride),
            Int64(x),
            *(Int64(b + bufoff) for b in self._bufs),
            Int64(res_in),
            Int64(w),
            Int64(out),
            Int64(res_out),
            Int64(self._counts.data_ptr() + cntoff * 4),
            Int32(_f32_bits(eps)),
            Int64(scale),
            stream,
        )

    def mxfp8_loaded(self) -> bool:
        """Whether the MXFP8 variant of every kernel ``preload`` loaded is
        loaded too (the rungs its window and payload range reach; ``accepts``
        serves no other). Local, no collective."""
        return bool(self._preloaded) and all(
            launcher_loaded(self._launcher(rows, True)[0]) for rows in self._preloaded
        )

    def preload(
        self, hidden: int = HIDDEN, *, payload_range=None, mxfp8: bool = False
    ) -> None:
        """JIT-compile every tier kernel and load it onto the device without launching (graph capture cannot
        compile); ``mxfp8``: their MXFP8-output variants too. Local to the rank; no collective.
        """
        if not self.supports_hidden(hidden):
            raise ValueError(f"the pull schedule serves hidden={HIDDEN}, got {hidden}")
        lo_rows, hi_rows = 1, self.max_rows
        if payload_range is not None:
            lo_rows = max(1, -(-int(payload_range[0]) // ROW_BYTES))
            hi_rows = min(self.max_rows, int(payload_range[1]) // ROW_BYTES)
        # One row per kernel the ladder can pick inside [lo_rows, hi_rows]: the first row of each rung that the
        # window and the range leave.
        ladder = self._ladders[HIDDEN]
        seen = {}
        for i, rung in enumerate(ladder):
            first = max(lo_rows, -(-rung.min_bytes // ROW_BYTES))
            last = hi_rows
            if i + 1 < len(ladder):
                last = min(last, -(-ladder[i + 1].min_bytes // ROW_BYTES) - 1)
            if first <= last:
                seen.setdefault(rung.cfg, first)
        # the first row of each reachable rung (`mxfp8_loaded`)
        self._preloaded = tuple(seen.values())
        with torch.cuda.device(self._device_index):
            for variant in (False, True)[: 1 + bool(mxfp8)]:
                for rows in seen.values():
                    launch, bufoff, cntoff = self._launcher(rows, variant)
                    args = self._args(
                        bufoff, cntoff, rows, (0,) * 5, HIDDEN, 0.0,
                        Stream(torch.cuda.current_stream(self._device_index)),
                    )  # fmt: skip
                    if not variant:
                        preload_launcher(launch, *args)
                        continue
                    # The MXFP8 output is an extra: a build that fails leaves
                    # its kernels unloaded (`accepts(..., mxfp8=True)` declines),
                    # never the bf16 ones.
                    try:
                        preload_launcher(launch, *args)
                    except Exception:
                        logger.warning(
                            "PullAllReduceRMSNorm: MXFP8 output disabled, its "
                            "kernels failed to build",
                            exc_info=True,
                        )
                        break

    def allreduce_rmsnorm(
        self, inp, residual_in, weight, eps, *, out=None, residual_out=None, stream=None
    ):
        """``(out, residual_out)`` of ``gemma_add_rmsnorm(all_reduce(inp), residual_in)``; only inside a registered
        graph capture (``accepts``). The kernels take 16-byte-aligned tensors: an unaligned operand is copied and an
        unaligned destination written through an aligned one, on the stream the kernel launches on (*stream*, or the
        current one)."""
        if not self.accepts(inp, residual_in, weight, out, residual_out):
            raise ValueError(
                f"PullAllReduceRMSNorm serves bf16 [1..{self.max_rows}, {HIDDEN}] calls "
                "recorded inside capture() on a graph capture"
            )
        if out is None:
            out = torch.empty_like(inp)
        if residual_out is None:
            residual_out = torch.empty_like(residual_in)
        s = self._launch_stream(stream)
        # On the launch stream, the copies read and write the caller's tensors in that stream's order, as the kernel
        # alone does; their memory is freed to that stream.
        with torch.cuda.stream(s):
            dst = [aligned_destination(t) for t in (out, residual_out)]
            self._launch(
                aligned_payload(inp),
                aligned_payload(residual_in),
                aligned_payload(weight),
                eps,
                *dst,
                s,
            )
            for mine, d in zip((out, residual_out), dst):
                if d is not mine:
                    mine.copy_(d)
        return out, residual_out

    def allreduce_rmsnorm_mxfp8(self, inp, residual_in, weight, eps, *, stream=None):
        """``(codes, scales, residual_out)``: the group-32 MXFP8 quant of ``allreduce_rmsnorm``'s bf16 output, E4M3
        ``[rows, 6144]`` and row-major E8M0 ``[rows, 192]``, the bytes of ``per_1x32_mx_quant_hip`` of it, in the same
        launch; only inside a registered graph capture (``accepts``). An unaligned operand is copied on the stream the
        kernel launches on (*stream*, or the current one)."""
        if not self.accepts(inp, residual_in, weight, mxfp8=True):
            raise ValueError(
                f"PullAllReduceRMSNorm serves bf16 [1..{self.max_rows}, {HIDDEN}] calls "
                "recorded inside capture() on a graph capture"
            )
        rows = inp.shape[0]
        codes = torch.empty(rows, HIDDEN, dtype=fp8, device=inp.device)
        scales = torch.empty(rows, HIDDEN // 32, dtype=fp8_e8m0, device=inp.device)
        residual_out = torch.empty_like(residual_in)
        s = self._launch_stream(stream)
        with torch.cuda.stream(s):  # as in allreduce_rmsnorm
            self._launch(
                aligned_payload(inp),
                aligned_payload(residual_in),
                aligned_payload(weight),
                eps,
                codes,
                residual_out,
                s,
                scales=scales,
            )
        return codes, scales, residual_out

    def _launch_stream(self, stream) -> torch.cuda.Stream:
        """The torch stream that *stream* names: the current one for None; else the stream ``Stream`` passes the
        kernel (a ``Stream``'s value; None for the default stream, an ``int`` handle, or an object with
        ``cuda_stream``)."""
        if stream is None:
            return torch.cuda.current_stream(self._device_index)
        raw = stream.value if isinstance(stream, Stream) else stream
        if isinstance(raw, torch.cuda.Stream):
            return raw
        handle = 0 if raw is None else raw if isinstance(raw, int) else raw.cuda_stream
        if handle == 0:
            return torch.cuda.default_stream(self._device_index)
        return torch.cuda.ExternalStream(handle, device=self._device_index)

    def _launch(
        self, inp, residual_in, weight, eps, out, residual_out, stream, scales=None
    ):
        """Launch on the torch stream *stream*."""
        rows = inp.shape[0]
        launch, bufoff, cntoff = self._launcher(rows, scales is not None)
        check_launch_outside_capture(launch, owner="PullAllReduceRMSNorm")
        stream = Stream(stream)
        args = self._args(
            bufoff,
            cntoff,
            rows,
            (
                self._row(inp),
                residual_in.data_ptr(),
                weight.data_ptr(),
                out.data_ptr(),
                residual_out.data_ptr(),
            ),
            residual_in.stride(0),
            eps,
            stream,
            0 if scales is None else scales.data_ptr(),
        )
        self._launched = True
        with torch.cuda.device(self._device_index):
            _run_compiled(launch, *args)

    @property
    def buf_bytes(self) -> int:
        return K.BUF_BYTES

    def close(self):
        if getattr(self, "_launched", False):
            torch.cuda.synchronize(self._device_index)
            self._launched = False
        for i, base in enumerate(getattr(self, "_peer_bases", [])):
            if base is not None:
                try:
                    IpcHeap.close_mem_handle(int(base))
                except RuntimeError:
                    pass
                self._peer_bases[i] = None
        registry = getattr(self, "_registry", None)
        if registry is not None:
            registry.close()
            self._registry = None
        if getattr(self, "_buf", None):
            try:
                IpcHeap.free_device_mem(self._buf)
            except RuntimeError:
                pass
            self._buf = None
