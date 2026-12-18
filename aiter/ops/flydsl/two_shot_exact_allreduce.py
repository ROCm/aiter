# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host launch for the exact Lamport two-shot all-reduce.

Public type ``TwoShotExactAllReduce`` (plain, bf16 in, bf16 out). The kernel
(``kernels/comm/two_shot_exact_allreduce``) reduce-scatters in rank order at
an owner wave and all-gathers the bf16 sum, so its result is the one-shot's
and ``cross_device_reduce``'s bit for bit, for ``2(N-1)/N * S`` of wire volume
instead of the one-shot's ``(N-1) * S``. ``allreduce_sconv`` builds the same
kernel with the short-convolution epilogue.
"""

from __future__ import annotations

import logging

import torch
from flydsl.expr.typing import Float32, Int32, Int64, Stream

from .allreduce_policy import resolve_link
from .comm_collectives_host_shared import (
    _cuda_index,
    _StEngine,
    _validate_ipc_process_group,
    check_payload,
    check_world_size,
    inbox_bytes_of,
    kernel_symbol,
    preload_launcher,
    require_arch,
    resolve_inbox_flags,
)
from .kernels.comm.one_shot_allreduce import N_AUX
from .kernels.comm.two_shot_exact_allreduce import make_two_shot_exact_allreduce_kernel
from .kernels.tensor_shim import _run_compiled

logger = logging.getLogger("aiter")

# The two-shot's rungs per world size: (min_bytes, atoms, grid_cap,
# waves_per_owner), by ascending payload. Tuned on the sconv build; the
# epilogue does not change the wire.
TWO_SHOT_LADDERS: dict[int, tuple[tuple[int, int, int, int], ...]] = {
    4: ((0, 1, 64, 1), (256 * 1024, 1, 256, 1)),
    8: ((0, 1, 64, 1), (512 * 1024, 1, 128, 1), (1024 * 1024, 1, 256, 1)),
}
# World sizes without a measured ladder.
TWO_SHOT_DEFAULT_LADDER: tuple[tuple[int, int, int, int], ...] = ((0, 1, 128, 1),)


def two_shot_ladder(world_size: int) -> tuple[tuple[int, int, int, int], ...]:
    """The two-shot's rungs at *world_size*."""
    return TWO_SHOT_LADDERS.get(int(world_size), TWO_SHOT_DEFAULT_LADDER)


def two_shot_pick(ladder, live_bytes: int) -> tuple[int, int, int]:
    """``(atoms, grid_cap, waves_per_owner)`` of the rung of *ladder* that
    runs *live_bytes*."""
    cfg = None
    for floor, atoms, grid, wpo in ladder:
        if live_bytes >= floor or cfg is None:
            cfg = (atoms, grid, wpo)
    return cfg


def two_shot_tiles_and_grid(spec, live_bytes: int) -> tuple[int, int]:
    """``(num_tiles, grid_x)`` of a two-shot launch of *live_bytes*."""
    tiles = max(1, (live_bytes + spec["tile_bytes"] - 1) // spec["tile_bytes"])
    return tiles, max(1, min(tiles, spec["grid"]))


class TwoShotExactAllReduce:
    """IPC inbox + launch wrapper for the plain ``two_shot_exact_allreduce``.

    *ladder* is ``(min_bytes, atoms, grid_cap, waves_per_owner)`` rungs by
    ascending payload (default: ``two_shot_ladder``). ``inbox_memory`` and
    ``link`` are resolved as ``OneShotAllReduce`` resolves them. The kernel is
    specialised to the rank, as the one-shot's is. Building is a collective:
    every rank must construct it with the same arguments.
    """

    owner = "TwoShotExactAllReduce"

    def __init__(
        self,
        *,
        group,
        device,
        rank: int,
        world_size: int,
        inbox_memory: str = "auto",
        link: str | None = None,
        ladder=None,
    ):
        check_world_size(world_size)
        self.link = resolve_link(link)
        _validate_ipc_process_group(
            group, rank=int(rank), world_size=world_size, owner=self.owner
        )
        require_arch(owner=self.owner)
        self._ladder = tuple(two_shot_ladder(world_size) if ladder is None else ladder)
        if not self._ladder:
            raise ValueError("ladder must have at least one rung")
        inbox_flags, self.inbox_memory = resolve_inbox_flags(
            inbox_memory, world_size, self.link
        )
        self._device_index = _cuda_index(device, owner=self.owner)
        self.group = group
        self.device = torch.device("cuda", self._device_index)
        self._has_launched = False
        self.rank = int(rank)
        self.world_size = int(world_size)
        # One engine per distinct cfg, in rung order: each build is a
        # collective IPC exchange, so every rank builds in the same order.
        self._by_cfg = {}
        try:
            with torch.cuda.device(self._device_index):
                for _floor, atoms, grid, wpo in self._ladder:
                    cfg = (atoms, grid, wpo)
                    if cfg in self._by_cfg:
                        continue
                    spec = make_two_shot_exact_allreduce_kernel(
                        world_size=self.world_size,
                        atoms=atoms,
                        grid=grid,
                        inbox_memory=self.inbox_memory,
                        rank=self.rank,
                        waves_per_owner=wpo,
                    )
                    self._by_cfg[cfg] = (
                        _StEngine(
                            spec=spec,
                            group=group,
                            rank=self.rank,
                            world_size=self.world_size,
                            inbox_flags=inbox_flags,
                        ),
                        spec,
                    )
        except Exception:
            self.close()
            raise

    @property
    def inbox_bytes(self) -> int:
        """IPC inbox bytes this object holds on this rank."""
        return inbox_bytes_of(self._by_cfg.values())

    def _launch_args(self, eng, spec, inp_ptr, out_ptr, stream, *, live_bytes):
        num_tiles, grid_x = two_shot_tiles_and_grid(spec, live_bytes)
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
            Int64(int(eng._gpu_peer_ptrs)),
            Int64(int(eng._colors)),
            Int32(grid_x),
            # The fused epilogues' operands: a plain build never reads them.
            Int64(0),
            Int64(0),
            Int64(0),
            Float32(0.0),
            Int64(0),
            *(Int64(0) for _ in range(N_AUX)),
            stream,
        )

    def preload(self) -> None:
        """JIT-compile and load every rung binary without launching any; local
        to this rank. Call it before a HIP graph capture."""
        with torch.cuda.device(self._device_index):
            for eng, spec in self._by_cfg.values():
                args = self._launch_args(eng, spec, 0, 0, None, live_bytes=0)
                preload_launcher(eng.launch, *args)

    def variant(self, nbytes: int) -> str:
        """Identity of the binary an *nbytes* payload would run."""
        eng, spec = self._by_cfg[two_shot_pick(self._ladder, int(nbytes))]
        grid_x = two_shot_tiles_and_grid(spec, int(nbytes))[1]
        return f"{kernel_symbol(eng.launch)}/grid_x{grid_x}"

    def allreduce(self, inp, out, stream=None):
        live_bytes = check_payload(
            inp, out, device_index=self._device_index, owner=self.owner
        )
        if live_bytes == 0:
            return
        eng, spec = self._by_cfg[two_shot_pick(self._ladder, live_bytes)]
        args = self._launch_args(
            eng,
            spec,
            int(inp.data_ptr()),
            int(out.data_ptr()),
            stream,
            live_bytes=live_bytes,
        )
        # A launch may still be using the raw HIP allocations when Python drops
        # the communicator. Keep cleanup conservative even if launch raises.
        self._has_launched = True
        with torch.cuda.device(self._device_index):
            _run_compiled(eng.launch, *args)

    def close(self):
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
            return


__all__ = [
    "TWO_SHOT_DEFAULT_LADDER",
    "TWO_SHOT_LADDERS",
    "TwoShotExactAllReduce",
    "two_shot_ladder",
    "two_shot_pick",
    "two_shot_tiles_and_grid",
]
