# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Own the CCO SDMA queue bank used by token/peer-deduplicated dispatch."""

import os
import weakref

import torch

from aiter.ops.flydsl.kernels.tensor_shim import (
    _run_compiled,
    current_stream_arg,
    ptr_arg,
)
from aiter.ops.flydsl.kernels.uniq_comm.shared_dispatch_communication import (
    build_queue_probe,
)

_CONTEXTS = weakref.WeakKeyDictionary()


def prepare_sdma(queues):
    """Select transport before MORI snapshots its application context.

    required_vmm calls this before Communicator.init; setting it only in a
    kernel launcher would be too late. A caller's explicit disabled transport
    is rejected rather than silently running a COPY that moves no data.
    """
    if queues not in (1, 2, 4, 8):
        raise ValueError("SDMA queue count must be 1/2/4/8")
    from aiter.ops.flydsl.uniq_native import preload_sdma_cco

    if preload_sdma_cco():
        os.environ.setdefault("UNIQ_SDMA_ENGINE_POLICY", "3")
    os.environ.setdefault("MORI_ENABLE_SDMA", "1")
    os.environ.setdefault("MORI_SDMA_NUM_CHANNELS", str(queues))
    if os.environ["MORI_ENABLE_SDMA"] != "1":
        raise ValueError("This scatter configuration requires MORI_ENABLE_SDMA=1")


class SdmaContext:
    """Share one queue bank and a monotonic epoch across sequential operators."""

    def __init__(self, communicator, device, world, rank, queues):
        from mori.cco import GDA_CONNECTION_NONE, CCODevCommRequirements

        prepare_sdma(queues)
        self.communicator, self.device = communicator, device
        self.queues, self.users = queues, 0
        req = CCODevCommRequirements()
        req.gda_connection_type = GDA_CONNECTION_NONE
        req.gda_signal_count = req.gda_counter_count = 0
        req.sdma_queue_count = queues
        self.dev_comm = communicator.create_dev_comm(req)
        if self.dev_comm.lsa_size != world or self.dev_comm.lsa_rank != rank:
            self.dev_comm.close()
            raise ValueError("SDMA scatter requires all ranks in the same LSA domain")
        self.epoch = torch.zeros((1,), dtype=torch.int64, device=device)
        slots = torch.empty((world * queues,), dtype=torch.int64, device=device)
        _run_compiled(
            build_queue_probe(world=world, queues=queues),
            self.dev_comm.ptr,
            ptr_arg(slots),
            current_stream_arg(),
        )
        torch.cuda.current_stream(device).synchronize()
        values = slots.cpu().view(world, queues).tolist()
        if any(
            not value
            for peer, row in enumerate(values)
            if peer != rank
            for value in row
        ):
            self.dev_comm.close()
            raise RuntimeError("MORI did not create all requested SDMA signal slots")

    @classmethod
    def acquire(cls, communicator, device, world, rank, queues):
        context = _CONTEXTS.get(communicator)
        if context is None:
            context = cls(communicator, device, world, rank, queues)
            _CONTEXTS[communicator] = context
        if context.queues != queues or context.device != device:
            raise ValueError("A communicator's SDMA bank cannot change queues/device")
        context.users += 1
        return context

    def close(self):
        self.users -= 1
        if self.users == 0:
            _CONTEXTS.pop(self.communicator, None)
            self.dev_comm.close()
