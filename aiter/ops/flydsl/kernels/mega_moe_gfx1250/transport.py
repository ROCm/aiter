# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The recipe's dispatch and combine stages over one shared arena."""

import contextlib

import torch

from .arena import SymmetricArena, _ArenaLayout
from .megakernel import (
    CompactMegaSet,
    SlotsMega,
    SlotsMegaSet,
    compact_reason,
    compact_regions,
    slots_reason,
    slots_regions,
    slots_variants,
)
from .mori_caps import _mori_capabilities, _MoriCapabilities
from .recipe import MegaMoEConfig, MegaMoERecipe, _stage_classes
from .stages.base import (
    CombineStage,
    DispatchStage,
    Routing,
    _close_all,
    _ComputeTarget,
    _DispatchBatch,
    _EpResources,
)


def _warm_dsv_mhc(config, communicator):
    """Line up DSV4.1 ranks before their first persistent MoE launch.

    The usual 2048-row warmup runs ASM. At 1025..1280 rows even a single
    DP rank can instead need the HIP fallback, whose cold build can take
    longer than a peer's entire device-side timeout. Never barrier on a
    rank-local cache miss or a rank-local token count.
    """
    geo = config.geometry
    if (config.hidden_dim, geo.inter_dim, geo.experts, config.topk) != (
        5120,
        2304,
        384,
        6,
    ):
        return
    from aiter.ops.mega_mhc import _ASM_PS_HIP_RANGE, _precompile_stream_h5120

    if geo.max_tokens_per_rank >= _ASM_PS_HIP_RANGE[0]:
        _precompile_stream_h5120()
        communicator.barrier()


def _capabilities_for(recipe: MegaMoERecipe) -> _MoriCapabilities | None:
    """mori's capabilities if a stage ``recipe`` names drives mori, else None."""
    if any(stage.uses_mori for stage in _stage_classes(recipe)):
        return _mori_capabilities()
    return None


def _arena_layout(config: MegaMoEConfig, caps) -> _ArenaLayout:
    """The one arena formula: what the runtime allocates and what
    ``required_vmm_bytes`` reports."""
    dispatch, combine = _stage_classes(config.recipe)
    return _ArenaLayout.merge(
        dispatch.regions(config, caps),
        combine.regions(config, caps),
        slots_regions(config),
        compact_regions(config),
    )


class _EpDispatcher:
    """The recipe's dispatch and combine over one shared arena.

    Everything that can fail, and the host collectives, run before the arena --
    itself collective -- is allocated; a failure after it frees what was built.
    """

    def __init__(self, config: MegaMoEConfig, communicator):
        self.config = config
        self.device = torch.device("cuda", torch.cuda.current_device())
        self._closed = False
        recipe = config.recipe
        dispatch_cls, combine_cls = _stage_classes(recipe)
        caps = _capabilities_for(recipe)
        self._dispatch: DispatchStage = dispatch_cls(config, caps)
        self._combine: CombineStage = combine_cls(config, caps)
        # mori's op layer refuses this pair the same way.
        if (
            self._combine.needs_aggregated_reservation
            and not self._dispatch.provides_aggregated_reservation
        ):
            raise ValueError(
                f"combine={recipe.combine.value} on the {recipe.combine_wires[-1]} "
                "wire reads its landing offsets off mori's aggregated dispatch "
                "reservation, which this dispatch does not make "
                "(MORI_EP_TOKOFF_EXT=1 turns it off)"
            )
        self.layout = _arena_layout(config, caps)
        self.res = _EpResources(SymmetricArena(communicator, self.layout))
        self.slots = None
        self.compact = None
        try:
            self.res.allocate(config, self.device)
            self._dispatch.build(self.res)
            self._combine.build(self.res)
            if slots_reason(config) is None:
                # One kernel per tile step of a shape that has them.
                self.slots = (
                    SlotsMegaSet(config, self.res, self.device)
                    if len(slots_variants(config)) > 1
                    else SlotsMega(config, self.res, self.device)
                )
            if compact_reason(config) is None:
                self.compact = CompactMegaSet(config, self.res, self.device)
            if self.slots is not None or self.compact is not None:
                _warm_dsv_mhc(config, communicator)
        except BaseException:
            self.close()
            raise

    @property
    def arena(self) -> SymmetricArena:
        return self.res.arena

    @property
    def total_recv(self) -> torch.Tensor:
        return self.res.total_recv

    @property
    def recv_scales(self) -> torch.Tensor | None:
        """The forwarded e8m0 rows over the whole arena; None on bf16."""
        return self._dispatch.recv_scales

    def recv_views(self) -> tuple:
        """(recv_x, recv_weights, recv_ids) over the whole arena."""
        return self._dispatch.recv_views()

    def dispatch(self, hidden_states, topk_weights, topk_ids, **step) -> _DispatchBatch:
        """``step`` is recv_token_bound, next_topk_ids, next_recv_token_bound
        and begin_step, as the dispatch stage takes them."""
        return self._dispatch.dispatch(hidden_states, topk_weights, topk_ids, **step)

    def prepare(self, batch: _DispatchBatch, quant_bits: int) -> _ComputeTarget:
        return self._combine.prepare(batch, quant_bits)

    def combine(
        self,
        routing: Routing,
        quant_bits: int,
        expert_out=None,
        shared_add=None,
        post_norm=None,
        routed_scale=1.0,
    ):
        """``shared_add``: bf16 rows added to the combined output. The fused
        combine adds them inside its reduce; any other stage adds them after.
        ``post_norm``: ``(weight, eps, topk_weights)`` for the fused combine.
        ``routed_scale``: multiplies the routed sum in the reduce of a stage
        with ``scales_routed`` (the caller checks)."""
        if float(routed_scale) != 1.0:
            return self._combine.finish(
                routing,
                quant_bits,
                expert_out,
                shared_add=shared_add,
                routed_scale=routed_scale,
            )
        if post_norm is not None:
            return self._combine.finish(
                routing,
                quant_bits,
                expert_out,
                shared_add=shared_add,
                post_norm=post_norm,
            )
        if shared_add is None:
            return self._combine.finish(routing, quant_bits, expert_out)
        if getattr(self._combine, "adds_shared", False):
            return self._combine.finish(
                routing, quant_bits, expert_out, shared_add=shared_add
            )
        out = self._combine.finish(routing, quant_bits, expert_out)
        return out + shared_add[: out.shape[0]]

    def prefetch(self, topk_ids, recv_token_bound=None) -> None:
        self._dispatch.prefetch(topk_ids, recv_token_bound)

    def megakernel_for(self, recv_token_bound):
        """The single-kernel MegaMoE that runs a step with this bound, or None
        (the staged path): slots first, then compact."""
        for mk in (self.slots, self.compact):
            if mk is not None and mk.serves(recv_token_bound):
                return mk
        return None

    def drop_pending_plan(self) -> None:
        """Retire a compact plan started for a step another path runs: nothing
        reads it, and the next staged step plans its own routing. The plan ran
        in stream order, so that step's plan may reuse its slot."""
        if getattr(self._dispatch, "_plan_pending", False):
            self._dispatch._plan_pending = False

    def warmup(
        self,
        recv_token_bound=None,
        token_count=None,
        *,
        weights=None,
        shared_experts=None,
        shared_add=False,
        routed_scale=1.0,
    ) -> None:
        self._dispatch.warmup(recv_token_bound, token_count)
        mk = self.megakernel_for(recv_token_bound)
        if mk is not None:
            mk.warmup(
                recv_token_bound,
                weights=weights,
                shared_experts=shared_experts,
                shared_add=shared_add,
                routed_scale=routed_scale,
            )

    def close(self):
        if self._closed:
            return
        self._closed = True
        for mk in (self.slots, self.compact):
            if mk is not None:
                # Diagnostics only (AITER_DMK_TRACE): never fail a close over them.
                with contextlib.suppress(Exception):
                    mk.report()
        try:
            # A launch still in flight (a graph replay, say) reads the window:
            # let it finish before anything it reads is freed.
            torch.cuda.synchronize(self.device)
        finally:
            # The plans hold the window and their kernels dereference it, so
            # they go before the arena does.
            _close_all((self._combine, self._dispatch, self.res))
