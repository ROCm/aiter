# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Shared assets for the FlyDSL communication host wrappers."""

import ctypes
import logging
import os
import threading
from pathlib import Path

import torch
import torch.distributed as dist

from .allreduce_policy import (
    INBOX_MEMORY_MODES,
    MAX_PAYLOAD_BYTES,
    PAYLOAD_ALIGN_BYTES,
    SUPPORTED_ARCHS,
    SUPPORTED_WORLDS,
    default_inbox_memory,
    resolve_link,
)
from .ipc_heap import IpcHeap
from .kernels.tensor_shim import _preload_compiled, _run_compiled

logger = logging.getLogger("aiter")

# Trips a wait may take, 0.2 us or more each, before the call gives up: minutes, as
# in the other Lamport kernels (kLamportPollMaxTrips).
DEFAULT_WAIT_TRIPS = 1 << 30


def _cuda_index(device, *, owner: str) -> int:
    """The CUDA device index of *device*. *owner* names the caller in errors."""
    if isinstance(device, str):
        device = torch.device(device)
    if isinstance(device, torch.device):
        if device.type != "cuda":
            raise ValueError(f"{owner} requires a CUDA device, got {device}")
        if device.index is None:
            return int(torch.cuda.current_device())
        return int(device.index)
    return int(device)


def resolve_inbox_flags(
    mode: str, world_size: int, link: str | None = None
) -> tuple[int, str]:
    """(hipExtMallocWithFlags mode, resolved name) for an ``inbox_memory``.

    ``"auto"`` resolves to ``default_inbox_memory``. If the link cannot be told
    (unreadable KFD topology and ``AITER_FLY_AR_LINK`` unset), it falls back to
    ``uncached``, the memory the op used before the choice existed, and logs a
    warning.
    """
    if mode not in INBOX_MEMORY_MODES:
        raise ValueError(
            f"inbox_memory must be one of {INBOX_MEMORY_MODES}, got {mode!r}"
        )
    if mode == "auto":
        try:
            link = resolve_link(link)
        except ValueError as exc:
            if link is not None:
                raise
            logger.warning("inbox_memory='auto': %s Falling back to uncached.", exc)
            link = "xgmi"
        mode = default_inbox_memory(world_size, link)
    flags = {
        "uncached": IpcHeap._HIP_DEVICE_MALLOC_UNCACHED,
        "finegrained": IpcHeap._HIP_DEVICE_MALLOC_FINEGRAINED,
    }[mode]
    return flags, mode


class BoundedWaits:
    """Host part of an engine whose kernels give up on a peer after a bounded wait:
    the copy of their error word in host memory, so that a check costs no sync."""

    def __init__(self, *, owner: str, rank: int, device_index: int):
        self._owner = owner
        self.rank = rank
        self._device_index = device_index
        self._host_error = torch.zeros(1, dtype=torch.int32, device="cpu").pin_memory()
        # The same memory, read without a torch operator.
        self._host_error_word = self._host_error.numpy()
        self._closed = threading.Event()

    def _new_state(self, size_i32: int, host_error_at: int) -> torch.Tensor:
        """The kernels' state buffer: zeros, and at *host_error_at* the address of
        the host's copy of the error word."""
        state = torch.zeros(size_i32, dtype=torch.int32, device="cpu")
        at = slice(host_error_at, host_error_at + 2)
        state[at].view(torch.int64)[0] = self._host_error.data_ptr()
        return state.to(f"cuda:{self._device_index}")

    def check(self) -> None:
        """Raise if a wait ran out in a call that has ended. The results since then
        are not valid, and no later call touches an inbox."""
        code = int(self._host_error_word[0])
        if code:
            raise RuntimeError(
                f"{self._owner}: rank {self.rank} gave up waiting for a peer "
                f"(code {code})"
            )

    def exit_on_failure(self) -> None:
        """From now on end the process once a wait has run out, as the trap in the
        other Lamport kernels does: a replayed graph runs no Python that could
        raise. The GPU itself stays usable."""

        def watch():
            while not self._closed.wait(1.0):
                try:
                    self.check()
                except RuntimeError as e:
                    logger.critical("%s; ending the process", e)
                    # Not under running kernels, which can hang the GPU. The calls
                    # left end at once.
                    torch.cuda.synchronize(self._device_index)
                    os._exit(1)

        threading.Thread(target=watch, name=self._owner, daemon=True).start()

    def close(self) -> None:
        """Stop watching. The caller has waited for the last call to end."""
        self._closed.set()


class _StEngine:
    """One compile-time SUPER inbox + launch."""

    def __init__(
        self,
        *,
        spec,
        group,
        rank: int,
        world_size: int,
        inbox_flags: int,
    ):
        self.spec = spec
        self.launch = spec["launch"]
        self.super_tile = spec["super_tile"]
        self.grid = spec["grid"]
        self.buf_bytes = spec["flags_bytes"] + spec["data_bytes"]
        self.lds_bytes = spec["lds_bytes"]
        self.tile_bytes = spec["tile_bytes"]
        self.tile_fp16 = spec["tile_fp16"]
        self.rank_tile_bytes = spec["rank_tile_bytes"]
        self.wire_tile_bytes = spec["wire_tile_bytes"]
        self.block = spec["block"]
        self._peer_bases = [None] * world_size
        self._buf_ptr = None
        self._meta_ptr = None
        self._gpu_peer_ptrs = None
        self._colors = None
        self.peer_ptrs = [0] * world_size
        self._device_colors = None
        # Split-build exchange state inside the meta block; 0 when there is none.
        self._xchg = 0
        # Setup has two collectives, the handle exchange and a final agreement.
        # A rank that fails must still take part in both, and report the
        # failure through them. If it raised at once, its peers would wait in a
        # collective that it never joins, and they would hang. The error is
        # raised on every rank after the agreement.
        error = None
        try:
            # The inbox is the only allocation peers write into, so it is the
            # only one whose memory type matters for fabric throughput.
            self._buf_ptr = IpcHeap.alloc(
                self.buf_bytes, inbox_flags, fill=spec.get("inbox_fill", 0)
            )
            my_meta = (IpcHeap.get_mem_handle_bytes(self._buf_ptr), 0)
        except Exception as e:  # noqa: BLE001
            error = e
            my_meta = (None, 0)
        try:
            all_meta = IpcHeap.gather_object_list_via_broadcast(group, my_meta)
        except Exception:
            self.close()
            raise

        if error is None:
            try:
                if any(handle is None for handle, _off in all_meta):
                    raise RuntimeError(
                        "a peer rank failed to allocate its inbox, which has "
                        f"{self.buf_bytes} B"
                    )
                self._open_peers(all_meta, rank=rank, world_size=world_size)
            except Exception as e:  # noqa: BLE001
                error = e

        ok = torch.tensor(
            [0 if error is not None else 1], dtype=torch.int32, device="cpu"
        )
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
        if error is not None or not ok.item():
            self.close()
            raise error or RuntimeError("a peer rank failed to set up its engine")

    def _open_peers(self, all_meta, *, rank: int, world_size: int):
        """Open the peers' inboxes and upload the pointer table and the colours."""
        peer_ptrs = [0] * world_size
        for r in range(world_size):
            handle, off = all_meta[r]
            if r == rank:
                peer_ptrs[r] = self._buf_ptr + off
            else:
                base = int(IpcHeap.open_mem_handle(bytes(handle)))
                self._peer_bases[r] = base
                peer_ptrs[r] = base + off

        peer_bytes = world_size * 8
        color_bytes = self.grid * 4
        # Peer-pointer table and per-block colours: written by the host once
        # and by this rank's own kernel, never by a peer. Stays uncached in
        # every mode -- no cross-GPU visibility question, and it is a few
        # KiB.
        #
        # A split fused one-shot's exchange words and per-workgroup ``prev``
        # values follow, line-aligned after the colours. Like them, only this
        # rank's own kernel touches it; ``alloc`` zeroes it, and zero words with
        # zero ``prev`` are a consistent start.
        xchg_bytes = int(self.spec.get("xchg_bytes", 0))
        xchg_off = (peer_bytes + color_bytes + 127) // 128 * 128
        meta_bytes = xchg_off + xchg_bytes if xchg_bytes else peer_bytes + color_bytes
        self._meta_ptr = IpcHeap.alloc_uncached(meta_bytes)
        self._gpu_peer_ptrs = self._meta_ptr
        self._colors = self._meta_ptr + peer_bytes
        IpcHeap.copy_host_to_device(
            self._gpu_peer_ptrs,
            (ctypes.c_int64 * world_size)(*peer_ptrs),
            peer_bytes,
        )
        IpcHeap.copy_host_to_device(
            self._colors,
            (ctypes.c_int32 * self.grid)(*([1] * self.grid)),
            color_bytes,
        )
        if xchg_bytes:
            self._xchg = self._meta_ptr + xchg_off
        self.peer_ptrs = peer_ptrs
        if self.spec.get("device_colors", False):
            # Only this rank's kernel touches the colours, so they need not be
            # uncached. Allocate eagerly (a lazy fill could be captured into a
            # HIP graph) and synchronize before any launch on another stream.
            dev = torch.cuda.current_device()
            self._device_colors = torch.ones(self.grid, dtype=torch.int32, device=dev)
            torch.cuda.synchronize(dev)

    def colors_ptr(self) -> int:
        if self._device_colors is not None:
            return int(self._device_colors.data_ptr())
        return int(self._colors)

    def peer_args(self, world: int) -> list[int]:
        return list(self.peer_ptrs) + [0] * (int(world) - len(self.peer_ptrs))

    def close(self):
        for b in self._peer_bases:
            if b is not None:
                try:
                    IpcHeap.close_mem_handle(int(b))
                except RuntimeError:
                    pass
        self._peer_bases = []
        if self._meta_ptr:
            try:
                IpcHeap.free_device_mem(self._meta_ptr)
            except RuntimeError:
                pass
            self._meta_ptr = None
            self._gpu_peer_ptrs = None
            self._colors = None
            self._xchg = 0
        self._device_colors = None
        if self._buf_ptr:
            try:
                IpcHeap.free_device_mem(self._buf_ptr)
            except RuntimeError:
                pass
            self._buf_ptr = None


def overlap(a: torch.Tensor, b: torch.Tensor, live_bytes: int | None = None) -> bool:
    """Whether contiguous *a* and *b* share memory, in their first *live_bytes*."""
    a0, b0 = int(a.data_ptr()), int(b.data_ptr())
    a1, b1 = a0 + (live_bytes or a.nbytes), b0 + (live_bytes or b.nbytes)
    return max(a0, b0) < min(a1, b1)


def check_fused_aliasing(inp, residual_in, out, residual_out, live_bytes: int) -> None:
    """Raise unless the fused call's destinations are safe to write.

    ``out`` and ``residual_out`` are written, ``inp`` and ``residual_in`` are
    only read. Two ways to overlap are allowed:

    * ``inp`` with ``residual_in``: both are read-only.
    * ``residual_out`` is ``residual_in``: each thread reads
      its residual atoms before it stores the sum back to the same bytes.
    """

    in_place = residual_out.data_ptr() == residual_in.data_ptr()
    for wname, w in (("out", out), ("residual_out", residual_out)):
        for rname, r in (("inp", inp), ("residual_in", residual_in)):
            if in_place and wname == "residual_out" and rname == "residual_in":
                continue
            if overlap(w, r, live_bytes):
                raise ValueError(
                    f"{wname} overlaps {rname}; only residual_out aliasing "
                    "residual_in exactly is allowed"
                )
    if overlap(out, residual_out, live_bytes):
        raise ValueError("out and residual_out overlap")


def require_arch(*, owner: str) -> str:
    """This device's ``gfx`` arch. Raises if the kernels do not support it."""
    from aiter.jit.utils.chip_info import get_gfx_runtime

    arch = get_gfx_runtime()
    if arch not in SUPPORTED_ARCHS:
        raise RuntimeError(f"{owner} supports {', '.join(SUPPORTED_ARCHS)}, got {arch}")
    return arch


def check_world_size(world_size: int) -> None:
    if world_size not in SUPPORTED_WORLDS:
        raise ValueError(
            f"world_size must be one of {SUPPORTED_WORLDS}, got {world_size}"
        )


def check_payload(inp, out, *, device_index: int, owner: str) -> int:
    """The payload size of an all-reduce of *inp* into *out*, in bytes.

    Raises unless both are contiguous bf16 CUDA tensors on *device_index*, of
    the same size, aligned, not overlapping, and within ``MAX_PAYLOAD_BYTES``.
    """
    align = PAYLOAD_ALIGN_BYTES
    if not isinstance(inp, torch.Tensor) or not isinstance(out, torch.Tensor):
        raise TypeError(f"{owner} requires torch.Tensor input/output")
    if inp.dtype != torch.bfloat16 or out.dtype != torch.bfloat16:
        raise ValueError(f"{owner} supports bf16 input/output")
    if not inp.is_cuda or not out.is_cuda:
        raise ValueError(f"{owner} requires CUDA tensors")
    if inp.device.index != device_index or out.device.index != device_index:
        raise ValueError(
            f"inp/out must be on cuda:{device_index}, got {inp.device} / {out.device}"
        )
    if not inp.is_contiguous() or not out.is_contiguous():
        raise ValueError(f"{owner} requires contiguous input/output")
    inp_ptr = int(inp.data_ptr())
    out_ptr = int(out.data_ptr())
    if inp_ptr % align != 0 or out_ptr % align != 0:
        raise ValueError(f"{owner} requires {align}-byte-aligned input/output")
    live_bytes = int(inp.numel()) * int(inp.element_size())
    if live_bytes > MAX_PAYLOAD_BYTES:
        raise ValueError(f"{owner} payload must not exceed the 4 GiB buffer window")
    if live_bytes % align != 0:
        raise ValueError(f"byte size must be a multiple of {align} ({align // 2} bf16)")
    if int(out.numel()) * int(out.element_size()) != live_bytes:
        raise ValueError("inp/out byte size mismatch")
    if max(inp_ptr, out_ptr) < min(inp_ptr + live_bytes, out_ptr + live_bytes):
        raise ValueError(f"{owner} requires non-overlapping input/output")
    return live_bytes


def eligible_payload_bytes(inp, *, device: torch.device) -> int | None:
    """The payload size of *inp* in bytes if ``check_payload`` accepts it as the
    input of an all-reduce on *device*, otherwise None. Never raises.

    The dispatchers call this before they pick a FlyDSL engine. The output
    checks of ``check_payload`` do not apply: the dispatchers allocate ``out``.
    """
    align = PAYLOAD_ALIGN_BYTES
    if not isinstance(inp, torch.Tensor) or inp.dtype is not torch.bfloat16:
        return None
    if inp.device != device:
        return None
    if not inp.is_contiguous() or int(inp.data_ptr()) % align:
        return None
    nbytes = int(inp.numel()) * int(inp.element_size())
    if nbytes % align or nbytes > MAX_PAYLOAD_BYTES:
        return None
    return nbytes


def _validate_ipc_process_group(
    group, *, rank: int, world_size: int, owner: str
) -> None:
    """Reject groups that do not match *rank* and *world_size*, or that cannot
    exchange HIP IPC handles or CPU-side metadata."""
    # Keep parallel_state lazy: this module is imported while aiter's AOT setup
    # is still initializing the top-level package.
    from aiter.dist.parallel_state import in_the_same_node_as

    group_world = dist.get_world_size(group=group)
    group_rank = dist.get_rank(group=group)
    if group_world != int(world_size):
        raise ValueError(
            f"world_size={world_size} does not match group size {group_world}"
        )
    if group_rank != int(rank):
        raise ValueError(f"rank={rank} does not match group rank {group_rank}")

    backend = dist.get_backend(group)
    if backend == dist.Backend.NCCL:
        raise ValueError(
            f"{owner} does not support NCCL process groups (got "
            f"{backend!r} on group rank {rank}): IPC handle exchange requires "
            "CPU-side broadcast_object_list."
        )

    same_node = in_the_same_node_as(group, source_rank=0)
    if not all(same_node):
        off_node = [r for r, ok in enumerate(same_node) if not ok]
        raise RuntimeError(
            f"{owner} does not support multi-node process groups: HIP "
            f"IPC handles are node-local (ranks not on rank 0's node: {off_node})."
        )


# KFD io-link type for xGMI, from include/uapi/linux/kfd_sysfs.h. PCIe is 2.
_HSA_IOLINK_TYPE_XGMI = 11
_KFD_NODES = Path("/sys/class/kfd/kfd/topology/nodes")


def probe_xgmi_peer_links() -> bool | None:
    """Whether any GPU-to-GPU link on this host is xGMI rather than PCIe, from
    the KFD topology. None when the topology cannot be read.

    Arch is not enough to make this call: an MI350X (xGMI) and an MI350P
    (PCIe-only) both report ``gfx950``, and the right inbox memory type is
    opposite on the two. KFD exposes the real link type per peer pair, so read
    that instead of guessing from the SKU.

    Both ``io_links`` and ``p2p_links`` have to be scanned. KFD only populates
    ``p2p_links`` for peers reachable indirectly (through a host bridge), so on
    a directly-connected mesh it holds nothing but the PCIe links to the CPU
    nodes and the xGMI peers appear solely under ``io_links``. Reading
    ``p2p_links`` alone reports "PCIe" on an 8-GPU all-xGMI MI350X, which flips
    ``inbox_memory="auto"`` to the fine-grained heap and silently costs the
    uncached fanout the kernel was designed around.

    The function returns None, not False, when it finds no link ``properties``
    file at all or cannot read one.

    The answer is per host, not per process group: one xGMI link anywhere
    classifies every group on the node as xGMI. That assumes a node is uniformly
    xGMI or uniformly PCIe, which holds for the single-node systems this targets.
    """
    try:
        found = False
        for subdir in ("io_links", "p2p_links"):
            for props in _KFD_NODES.glob(f"*/{subdir}/*/properties"):
                found = True
                for line in props.read_text().splitlines():
                    field, _, value = line.partition(" ")
                    if field == "type" and int(value) == _HSA_IOLINK_TYPE_XGMI:
                        return True
        return False if found else None
    except (OSError, ValueError):
        logger.debug("FlyDSL all-reduce: cannot read KFD topology", exc_info=True)
        return None


def kernel_symbol(launch) -> str:
    """The JIT symbol a kernel factory stamped on its launch wrapper."""
    name = getattr(getattr(launch, "func", None), "__name__", None)
    if not name:
        return "?"
    return name.removeprefix("launch_")


def _launch_artifacts(launch) -> list:
    """The compiled artifacts of a ``@flyc.jit`` launch in this process."""
    cache = getattr(launch, "_mem_cache", None)
    if not isinstance(cache, dict):
        raise TypeError(
            f"cannot reach the compiled artifacts of {kernel_symbol(launch)}: "
            "this FlyDSL version has no JitFunction._mem_cache"
        )
    return list(cache.values())


def preload_launcher(launch, *args) -> None:
    """Compile launch for args and load it onto the current device,
    without launching it.

    The module loads into the current device, so the caller must make the
    engine's device current.
    """
    _preload_compiled(launch, *args)
    artifacts = _launch_artifacts(launch)
    if not artifacts:
        raise RuntimeError(f"FlyDSL compiled no artifact for {kernel_symbol(launch)}")
    for artifact in artifacts:
        # Builds the ExecutionEngine, which loads the module, on first use.
        artifact._get_func_exe()


def launcher_loaded(launch) -> bool:
    """Whether every compiled artifact of *launch* is loaded, so that its
    next launch does no JIT and no module load. False if none is compiled."""
    artifacts = _launch_artifacts(launch)
    return bool(artifacts) and all(a._engine is not None for a in artifacts)


def check_build_outside_capture(*, owner: str, hidden: int) -> None:
    """Raise if building the engines of hidden would run inside an open HIP
    graph capture.
    """
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"{owner}: hidden={hidden} is not built, and building it exchanges "
            "IPC handles with every rank, which cannot run under HIP graph "
            f"capture; pass hiddens=({hidden},) to the constructor or call "
            f"preload({hidden}) on every rank before the capture"
        )


def check_launch_outside_capture(launch, *, owner: str) -> None:
    """Raise if launching *launch* would JIT-compile it or load its module
    inside an open HIP graph capture.
    """
    if not launcher_loaded(launch) and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"{owner}: {kernel_symbol(launch)} is not compiled and loaded, and "
            "neither can run under HIP graph capture; call preload(hidden) on "
            "every rank before the capture"
        )


def launch_preloaded(launch, *args, owner: str) -> None:
    """Launch *launch* as ``_run_compiled`` does, but without its lookups once it is
    compiled. Raises where :func:`check_launch_outside_capture` does.
    """
    run = getattr(launch, "_cf", None)
    if run is not None:
        run(*args)
        return
    check_launch_outside_capture(launch, owner=owner)
    _run_compiled(launch, *args)


def payload_probes(floors, lo: int, hi: int) -> tuple[int, ...]:
    """Payload sizes in ``lo..hi`` bytes (inclusive) that together select every
    rung a ladder can use in that range.

    *floors* are the rungs' ``min_bytes``. The result is both ends of the range
    plus the valid sizes on either side of each floor inside it, all multiples
    of ``PAYLOAD_ALIGN_BYTES``, sorted. It is ``()`` if the range holds no valid
    size.
    """
    step = PAYLOAD_ALIGN_BYTES
    lo = max(step, -(-int(lo) // step) * step)
    hi = int(hi) // step * step
    if lo > hi:
        return ()
    probes = {lo, hi}
    for floor in floors:
        first = -(-int(floor) // step) * step
        if lo < first <= hi:
            probes.update((first - step, first))
    return tuple(sorted(probes))
