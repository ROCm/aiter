# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Optional device-SDMA scatter resources for the native STREAM kernel."""

import os

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
from flydsl.expr.typing import T

SDMA_QUEUES = 4


def requested(*, default=False) -> bool:
    # The accepted M128 profile uses SDMA unless an explicit async experiment
    # selects the alternative scatter. Explicit conflicting switches still fail.
    async_scatter = os.environ.get("AITER_MEGAKERNEL_SCATTER_ASYNC", "0") == "1"
    value = os.environ.get(
        "AITER_MEGAKERNEL_SCATTER_SDMA", "1" if default and not async_scatter else "0"
    )
    if value not in ("0", "1"):
        raise ValueError("AITER_MEGAKERNEL_SCATTER_SDMA must be 0 or 1")
    if value == "1" and async_scatter:
        raise ValueError("SDMA and direct async LDS scatter are mutually exclusive")
    return value == "1"


def supports(config, tile, workers, stream) -> bool:
    """The validated native STREAM profiles; other variants use TDM scatter."""
    geo = config.geometry
    return bool(
        stream and config.world_size == 4
        and config.hidden_dim == 7168 and geo.inter_dim == 2048
        and config.experts_per_rank == 65 and config.topk == 9
        and geo.max_tokens_per_rank == 8192
        and tile["tile_n"] == tile["tile_n2"] == 256
        and ((workers == 512 and tile["tile_m"] == 128
              and tile["tile_k"] == 256 and tile["num_buffers"] == 3
              and tile["tile_k2"] == 128 and tile["num_buffers2"] == 3)
             or (os.environ.get("AITER_NATIVE_M256_STREAM", "0") == "1"
                 and workers == 256 and tile["tile_m"] == 256
                 and tile["tile_k"] == tile["tile_k2"] == 256
                 and tile["num_buffers"] == tile["num_buffers2"] == 4))
    )


def _queue_probe(npes, queues):
    @flyc.kernel(known_block_size=[32, 1, 1])
    def kernel(dev_comm: fx.Int64, slots: fx.Int64):
        index = fx.thread_idx.x
        if index < npes * queues:
            out = fx.inttoptr(
                fx.PointerType.get(T.i64, fx.AddressSpace.Global, 8), slots
            )
            out[index] = cco.DevComm(dev_comm).sdma().signal_slot(
                index // queues, index % queues
            )

    @flyc.jit
    def launch(dev_comm: fx.Int64, slots: fx.Int64, stream: fx.Stream):
        kernel(dev_comm, slots).launch(
            grid=(1, 1, 1), block=(32, 1, 1), stream=stream
        )

    return launch


class SdmaScatter:
    """Own the DevComm and one reusable packed BF16 output tile per WG.

    Each worker reuses its tile only after quiet_queue() has retired its previous
    copies. No extra symmetric arena allocation or GDA resource window is needed.
    Construction, queue probing and destruction run outside graph capture.
    """

    def __init__(self, communicator, device, workers, tile):
        import torch
        from mori.cco import CCODevCommRequirements, GDA_CONNECTION_NONE

        if os.environ.get("MORI_ENABLE_SDMA", "0") != "1":
            raise ValueError("SDMA scatter requires MORI_ENABLE_SDMA=1")
        self.dev_comm = None
        self.send = None
        reqs = CCODevCommRequirements()
        reqs.gda_connection_type = GDA_CONNECTION_NONE
        reqs.gda_signal_count = 0
        reqs.gda_counter_count = 0
        reqs.sdma_queue_count = SDMA_QUEUES
        try:
            self.dev_comm = communicator.create_dev_comm(reqs)
            npes = self.dev_comm.world_size
            rank = self.dev_comm.rank
            if self.dev_comm.lsa_size != npes or self.dev_comm.lsa_rank != rank:
                raise ValueError("SDMA scatter requires all peers in one LSA domain")
            if npes * SDMA_QUEUES > 32:
                raise ValueError("SDMA queue probe requires at most 32 slots")
            slots = torch.empty(npes * SDMA_QUEUES, dtype=torch.int64, device=device)
            _queue_probe(npes, SDMA_QUEUES)(
                self.dev_comm.ptr, slots.data_ptr(), fx.Stream(torch.cuda.current_stream(device))
            )
            torch.cuda.synchronize(device)
            values = slots.cpu().view(npes, SDMA_QUEUES).tolist()
            if any(not p for peer, row in enumerate(values) if peer != rank for p in row):
                raise RuntimeError("MORI did not materialize all requested SDMA queues")
            self.tile_bytes = tile["tile_m"] * tile["tile_n2"] * 2
            self.send = torch.empty(workers * self.tile_bytes, dtype=torch.uint8, device=device)
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.dev_comm is not None:
            self.dev_comm.close()
            self.dev_comm = None
        self.send = None
