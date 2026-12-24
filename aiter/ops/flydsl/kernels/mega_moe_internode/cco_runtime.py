# SPDX-License-Identifier: MIT
"""Host ownership and addressing of MegaMoEInternode CCO windows."""

from __future__ import annotations

import logging

import torch
import torch.distributed as dist

from .cco_buffers import CCO_ALLOCATION_ALIGNMENT, CcoBufferSet
from .communication import PROBE_BYTES, uncached_window_requested, window_bypasses_l2
from .layout import STAGE1_RAIL_REGIONS, STAGE2_RAIL_REGIONS, _align_up

logger = logging.getLogger(__name__)


class _CudaArrayView:
    """Minimal ``__cuda_array_interface__`` to wrap a window VA in a tensor."""

    def __init__(self, ptr: int, shape, typestr: str, strides=None):
        self.__cuda_array_interface__ = {
            "data": (int(ptr), False),
            "shape": tuple(shape),
            "typestr": typestr,
            "version": 3,
            "strides": None if strides is None else tuple(strides),
        }


def _window_view(ptr: int, shape, typestr: str, strides=None) -> torch.Tensor:
    """Zero-copy view of window memory; ``strides`` are in bytes."""
    return torch.as_tensor(_CudaArrayView(ptr, shape, typestr, strides), device="cuda")


class CcoRuntime:
    """Own the local context and any rail context we create, never a supplied communicator."""

    def __init__(
        self,
        communicator,
        *,
        rank,
        world_size,
        gpus_per_node,
        device,
        layout,
        buffer_plan,
        gda_context_count,
        sdma,
    ):
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self.layout = layout
        self.buffer_plan = buffer_plan
        self.communicator = communicator
        self.context = self.local_context = None
        self.memory = self.window = self.dev_comm = self.buffers = None
        self._closed = False
        if communicator is not None:
            self._check_rank(communicator)
        try:
            if buffer_plan is None:
                self._open_single(gda_context_count, sdma)
                local = self.dev_comm
            else:
                self._open_separate(gda_context_count, sdma)
                local = self.buffers.local_dev_comm
            if (
                int(local.lsa_size) != gpus_per_node
                or int(local.lsa_rank) != rank % gpus_per_node
            ):
                raise ValueError(
                    f"CCO LSA team is rank {local.lsa_rank} of {local.lsa_size}, expected "
                    f"{rank % gpus_per_node} of {gpus_per_node} (consecutive ranks per node)"
                )
            self.sdma = sdma and int(getattr(local, "sdma_num_queue", 0) or 0) > 0
            if self.buffers is None:
                _window_view(
                    self.window.local_ptr, (layout.total_bytes,), "|i1"
                ).zero_()
            else:
                for spec in buffer_plan.windows:
                    ptr = self.buffers.windows[spec.name].local_ptr
                    _window_view(ptr, (spec.allocation_bytes,), "|i1").zero_()
            torch.cuda.synchronize(device)
            self.communicator.barrier()
        except Exception:
            self._release(rollback=True)
            raise

    def _check_rank(self, comm):
        if int(comm.nranks) != self.world_size or int(comm.rank) != self.rank:
            raise ValueError(
                f"communicator is rank {comm.rank} of {comm.nranks}, "
                f"expected {self.rank} of {self.world_size}"
            )

    def _open_context(self, per_rank_vmm):
        from mori.cco import Communicator, UniqueId

        payload = [bytes(Communicator.get_unique_id()) if self.rank == 0 else None]
        dist.broadcast_object_list(payload, src=0)
        context = Communicator.init(
            self.world_size,
            self.rank,
            UniqueId.from_bytes(payload[0]),
            per_rank_vmm=per_rank_vmm,
        )
        return context, context.__enter__()

    def _open_separate(self, gda_context_count, sdma):
        plan = self.buffer_plan
        self.local_context, local = self._open_context(plan.per_rank_vmm(rail=False))
        if self.communicator is None:
            self.context, self.communicator = self._open_context(
                plan.per_rank_vmm(rail=True)
            )
        self.buffers = CcoBufferSet(
            plan,
            local,
            self.communicator,
            gda_context_count=gda_context_count,
            sdma_queue_count=int(sdma),
        )
        self.dev_comm = self.buffers.rail_dev_comm

    def _open_single(self, gda_context_count, sdma):
        from mori.cco import GDA_CONNECTION_RAIL, CCODevCommRequirements

        if self.communicator is None:
            vmm = max(
                128 << 20, _align_up(self.layout.total_bytes, CCO_ALLOCATION_ALIGNMENT)
            )
            self.context, self.communicator = self._open_context(vmm)
            self._check_rank(self.communicator)
        communicator = self.communicator
        self.memory = communicator.alloc_mem(self.layout.total_bytes)
        # Only the RDMA prefix is registered with the NIC; node-local LSA
        # goes through alloc_mem's P2P mapping of the whole allocation.
        # Registering the whole window hits ENOMEM at large capacities.
        reg_bytes = min(
            self.memory.size,
            _align_up(self._rdma_prefix_end(), CCO_ALLOCATION_ALIGNMENT),
        )
        self.window = communicator.register_window(self.memory.ptr, reg_bytes)
        requirements = CCODevCommRequirements()
        requirements.gda_connection_type = GDA_CONNECTION_RAIL
        if self.layout.stage1.num_qp != self.layout.stage2.num_qp:
            raise AssertionError("Stage1/Stage2 must use the same CCO QP count")
        requirements.gda_context_count = max(
            self.layout.stage1.num_qp, gda_context_count
        )
        requirements.gda_signal_count = 0
        requirements.gda_counter_count = 0
        requirements.lsa_barrier_count = 0
        requirements.rail_gda_barrier_count = 0
        requirements.barrier_count = 0
        if sdma:
            requirements.sdma_queue_count = 1
        self.dev_comm = communicator.create_dev_comm(requirements)

    def close(self) -> None:
        self._release(rollback=False)

    def _release(self, *, rollback):
        if self._closed:
            return
        self._closed = True
        callbacks = []
        if self.buffer_plan is not None:
            # CcoBufferSet synchronizes and closes its own windows and device comms.
            if self.buffers is not None:
                callbacks.append(self.buffers.close)
        else:
            if not rollback:
                callbacks.append(lambda: torch.cuda.synchronize(self.device))
            # An owned MORI context already tracks these allocations.
            if self.context is None:
                callbacks.extend(
                    r.close
                    for r in (self.dev_comm, self.window, self.memory)
                    if r is not None
                )
        callbacks.extend(
            lambda c=c: c.__exit__(None, None, None)
            for c in (self.context, self.local_context)
            if c is not None
        )
        error = None
        for callback in callbacks:
            try:
                callback()
            except Exception as exc:
                logger.exception("MegaMoEInternode resource cleanup failed")
                if error is None:
                    error = exc
        if error is not None and not rollback:
            raise error

    def _rdma_prefix_end(self) -> int:
        """End offset (window coordinates) of the regions the rail touches."""
        end = 0
        for r in self.layout.stage1.regions:
            if r.name in STAGE1_RAIL_REGIONS:
                end = max(end, r.offset + r.nbytes)
        for r in self.layout.stage2.regions:
            if r.name in STAGE2_RAIL_REGIONS:
                end = max(end, self.layout.stage2_offset + r.offset + r.nbytes)
        return end

    def check_uncached_window(self) -> bool:
        """Whether the kernels may use the uncached-window (L1S) handoffs.

        MORI asks for uncached windows unless CCO_UNCACHED_WINDOW=0, but the
        runtime may map them cached; the L1S handoffs would then hang, so the
        window is probed and a cached one gets the cached-window protocol.
        Ranks write into each other's windows, so all must use the same
        protocol: L1S only if every rank's probe passed.
        """
        if not uncached_window_requested():
            return False
        if self.buffers is None:
            ptr = self.window.local_ptr
        else:
            name = next(
                w.name
                for w in self.buffer_plan.windows
                if w.cco and w.allocation_bytes >= PROBE_BYTES
            )
            ptr = self.buffers.windows[name].local_ptr
        votes = [None] * self.world_size
        dist.all_gather_object(votes, window_bypasses_l2(ptr, self.device))
        bypass = all(votes)
        _window_view(ptr, (PROBE_BYTES,), "|i1").zero_()
        if not bypass:
            logger.warning(
                "MegaMoEInternode: the CCO windows were requested uncached but "
                "%d of %d ranks map theirs cached; using the cached-window handoffs",
                votes.count(False),
                self.world_size,
            )
        return bypass

    def region_address(self, stage, name):
        if self.buffers is not None:
            return self.buffers.address(stage, name)
        layout = self.layout.stage1 if stage == 1 else self.layout.stage2
        offset = layout.region(name).offset + (
            self.layout.stage2_offset if stage == 2 else 0
        )
        return int(self.window.local_ptr) + offset
