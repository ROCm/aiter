# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""``QuickRsAg``: a row-block reduce-scatter / all-gather communicator for
callers that own their row layout, such as sequence-parallel prefill.

* ``reduce_scatter(full, out=None, halo_rows=0)``: this rank's ``[T/W, H]``
  rows of the bf16 sum, plus ``halo_rows`` rows before them (after them on
  rank 0), bitwise equal to the same rows on their owner.
* ``all_gather(shard, out=None, level=None)``: ``[S, H] -> [W*S, H]``, or
  stacked ``[n, S, H] -> [n, W*S, H]`` segment-major. ``level=RAW`` moves the
  bytes of any dtype unchanged.
* ``all_gather_parts(*parts)``: an exact all-gather of up to four separately
  allocated ``(S, ...)`` parts, each into its own ``(W*S, ...)`` output.

Levels: ``FP`` (exact bf16, an fp32 sum in rank order), ``INT8``, ``INT6``,
``INT4``, and ``RAW`` for the all-gather. Calls need not to alternate between 
reduce-scatters and all-gathers.

The kernels are the FlyDSL Lamport ones (``aiter.ops.flydsl.quick_rs_ag``):
gfx950 over xGMI, 2, 4 or 8 ranks. Construction is collective over a non-NCCL
group of one node. It compiles every kernel a call can take, so any call may
be the first one inside a HIP graph capture.
"""

from __future__ import annotations

import logging

import torch
import torch.distributed as dist

from .flydsl_backends import all_ranks_agree

logger = logging.getLogger(__name__)

FP, INT8, INT6, INT4, RAW = 0, 1, 2, 3, 4
LEVELS = (FP, INT8, INT6, INT4, RAW)
WORLD_SIZES = (2, 4, 8)
# The largest max_bytes: the full tensor of any one call. A stacked gather
# addresses its output with 32-bit offsets, which this keeps well inside.
MAX_BYTES = 1 << 30
MAX_PARTS = 4


def supported(world_size: int) -> bool:
    """Whether ``QuickRsAg`` runs a group of *world_size* ranks here."""
    if world_size not in WORLD_SIZES:
        return False
    try:
        from aiter.ops.flydsl import rs_ag_policy
        from aiter.ops.flydsl.collectives_shared_policy import detect_link
        from aiter.ops.flydsl.quick_rs_ag import FlyQuickRsAg

        return (
            FlyQuickRsAg.supported(world_size)
            and detect_link() in rs_ag_policy.SUPPORTED_LINKS
        )
    except Exception:  # noqa: BLE001
        return False


def _check_level(level) -> None:
    if level not in LEVELS:
        raise ValueError(
            f"unknown quick reduce level {level}, expected one of {LEVELS}"
        )


class QuickRsAg:
    """One rank's row-block reduce-scatter / all-gather over *group*.

    *max_bytes* bounds the full tensor of any call: the reduce-scatter's input
    or the all-gather's output. Every rank must pass the same *max_bytes* and
    *level*; the constructor compares them and raises on a difference.
    *level* is the reducing level (FP, INT8, INT6 or INT4) and the default
    all-gather level. RAW is an all-gather level only.

    Every rank must make the same calls in the same order, as with any
    collective, on one stream. ``close()`` (or leaving a ``with`` block) frees
    the inbox that peers map: close every rank after its last call has
    completed on every rank.
    """

    def __init__(self, group, max_bytes: int, level: int = INT4, *, device=None):
        self._engine = None
        world_size = dist.get_world_size(group)
        if world_size not in WORLD_SIZES:
            raise ValueError(
                f"quick RS/AG serves world size 2, 4 or 8, got {world_size}"
            )
        # The level and max_bytes come from each process: a rank that refused
        # them alone would leave its peers waiting in the engine's
        # construction, so the ranks raise together.
        try:
            _check_level(level)
            if level == RAW:
                raise ValueError(
                    "RAW is an all-gather level only: construct with FP / INT8 / "
                    "INT6 / INT4 and pass level=RAW to all_gather"
                )
            if not 0 < max_bytes <= MAX_BYTES:
                raise ValueError(
                    f"max_bytes must be in (0, {MAX_BYTES}], got {max_bytes}"
                )
            error = None
        except (ValueError, TypeError) as e:
            error = e
        if not all_ranks_agree(error is None, group):
            raise error or RuntimeError(
                "QuickRsAg: a peer rank refused its level or max_bytes"
            )
        from aiter.ops.flydsl.quick_rs_ag import FlyQuickRsAg

        self.group, self.level, self.max_bytes = group, level, int(max_bytes)
        self.rank, self.world_size = dist.get_rank(group), world_size
        # Collective: the IPC exchange, and a check that every rank passed the
        # same max_bytes and level.
        engine = FlyQuickRsAg(group, self.max_bytes, level=level, device=device)
        ok = True
        try:
            engine.compile((level, RAW), halo=True, stacked=True)
        except Exception:
            logger.warning("QuickRsAg: compiling the kernels failed.", exc_info=True)
            ok = False
        # A rank that failed alone must not leave its peers waiting in a call.
        if not all_ranks_agree(ok, group):
            engine.close()
            raise RuntimeError("QuickRsAg: compiling the kernels failed on a rank")
        self._engine = engine
        self.device = engine.device

    @property
    def engine(self):
        if self._engine is None:
            raise RuntimeError("QuickRsAg is closed")
        return self._engine

    def reduce_scatter(
        self, full: torch.Tensor, out: torch.Tensor | None = None, halo_rows: int = 0
    ) -> torch.Tensor:
        """``(T, H)`` per rank -> ``(T/W + halo_rows, H)`` rows of the sum:
        this rank's block, preceded by *halo_rows* rows (rank 0: followed by
        them), bitwise equal to those rows on their owner. ``T`` divisible by
        ``W``; the block a multiple of 16 bytes, and with a halo the block and
        the halo multiples of 32 bytes."""
        return self.engine.reduce_scatter(full, out, halo_rows)

    def all_gather(
        self,
        shard: torch.Tensor,
        out: torch.Tensor | None = None,
        level: int | None = None,
    ) -> torch.Tensor:
        """``(S, H)`` per rank -> ``(W*S, H)``, blocks in rank order; a stacked
        ``(n, S, H)`` block gathers into ``(n, W*S, H)``. ``level=RAW`` copies
        the bytes of any dtype exactly; the other levels take bf16. Each
        segment must be a multiple of 16 bytes."""
        if level is not None:
            _check_level(level)
        return self.engine.all_gather(shard, out, level)

    def all_gather_parts(self, *parts: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Exact all-gather of up to four separately allocated parts of this
        rank's block: each a non-empty ``(S, ...)`` tensor of any dtype and a
        multiple of 16 bytes, gathered into ``(W*S, ...)``, blocks in rank
        order. No concatenation before the gather and no copies after it,
        unless a part is strided or misaligned.

        Every part is checked before the first is launched: a refusal after
        a launch would leave the peers waiting in it."""
        engine = self.engine
        if not 1 <= len(parts) <= MAX_PARTS:
            raise ValueError(
                f"all_gather_parts takes 1 to {MAX_PARTS} parts, got {len(parts)}"
            )
        for part in parts:
            if not isinstance(part, torch.Tensor) or part.dim() < 1:
                raise ValueError("all_gather_parts takes (S, ...) tensors")
            if part.device != engine.device:
                raise ValueError(
                    f"all_gather_parts takes tensors on {engine.device}, got "
                    f"{part.device}"
                )
            nbytes = part.numel() * part.element_size()
            if nbytes == 0 or nbytes % 16:
                raise ValueError(
                    f"each part must be a non-empty multiple of 16 bytes, got "
                    f"{nbytes} B"
                )
            if self.world_size * nbytes > self.max_bytes:
                raise ValueError(
                    f"a part gathers to {self.world_size * nbytes} B, over "
                    f"max_bytes={self.max_bytes}"
                )
        outs = []
        for part in parts:
            # Viewing the bytes needs a contiguous part; the engine stages a
            # misaligned one.
            part = part.contiguous()
            rows = part.shape[0]
            out = part.new_empty((rows * self.world_size, *part.shape[1:]))
            # As bytes, one row per rank: RAW moves any dtype.
            engine.all_gather(
                part.view(-1).view(torch.uint8).view(1, -1),
                out.view(-1).view(torch.uint8).view(self.world_size, -1),
                level=RAW,
            )
            outs.append(out)
        return tuple(outs)

    @property
    def inbox_bytes(self) -> int:
        return 0 if self._engine is None else self._engine.inbox_bytes

    def close(self) -> None:
        engine, self._engine = getattr(self, "_engine", None), None
        if engine is not None:
            engine.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self):
        # At interpreter exit the HIP runtime may already be gone.
        try:
            self.close()
        except Exception:  # noqa: BLE001
            return
