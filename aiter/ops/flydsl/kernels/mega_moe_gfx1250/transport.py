# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The recipe's dispatch and combine stages over one shared arena."""

import os

import torch

from aiter import ActivationType
from aiter.jit.utils.chip_info import get_cu_num_device, get_gfx_runtime_device

from .arena import SymmetricArena, _ArenaLayout
from .config import read_megakernel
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
    regions = [dispatch.regions(config, caps), combine.regions(config, caps)]
    if read_megakernel():
        from .megakernel import compact_regions, slots_regions

        regions.extend((slots_regions(config), compact_regions(config)))
    return _ArenaLayout.merge(*regions)


def _use_dep4(config: MegaMoEConfig, device) -> bool:
    """Choose the wire protocol once, before any stage allocates or preloads."""
    if os.environ.get("AITER_DSV41_PROFILE") != "dep4":
        return False
    compute = config.recipe.compute
    return (
        config.stage1_fused
        and config.stage2_fused
        and config.dispatch_wire == "fp4"
        and not config.recipe.post_expert_norm
        and compute.activation == ActivationType.Silu
        and not compute.hidden_pad
        and not compute.intermediate_pad
        and config.world_size == 4
        and config.hidden_dim == 5120
        and config.geometry.inter_dim == 2304
        and (config.topk, config.experts_per_rank) in ((6, 96), (3, 32))
        and torch.version.hip is not None
        and get_gfx_runtime_device(device.index) == "gfx1250"
        and get_cu_num_device(device.index) == 256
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
        # Both stages use the same arena layout, but their local sync state
        # and preloads differ. Never switch protocols on a live communicator.
        self.dep4_profile = _use_dep4(config, self.device)
        if self.dep4_profile:
            if read_megakernel():
                raise ValueError("Flash DEP4 requires AITER_MEGAKERNEL disabled")
            from .stages.combine_dep4 import _FusedScatterCombine

            combine_cls = _FusedScatterCombine
            self._dispatch.fusion.dep4_profile = True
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
            if read_megakernel():
                from . import megakernel as mk

                if mk.slots_reason(config) is None:
                    self.slots = mk.SlotsMegaSet(config, self.res, self.device)
                if mk.compact_reason(config) is None:
                    self.compact = mk.CompactMegaSet(config, self.res, self.device)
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

    @property
    def supports_shared_ready_publish(self) -> bool:
        return bool(getattr(self._combine, "supports_shared_ready_publish", False))

    @property
    def waits_shared_ready_after_sync(self) -> bool:
        return bool(getattr(self._combine, "waits_shared_ready_after_sync", False))

    def ensure_combine_compiled(
        self, quant_bits: int, add_shared: bool, wait_shared_flag: bool
    ) -> None:
        fn = getattr(self._combine, "ensure_compiled", None)
        if fn is not None:
            fn(quant_bits, add_shared, wait_shared_flag)

    def publish_shared_ready(self, stream=None) -> bool:
        if not self.supports_shared_ready_publish:
            return False
        self._combine.publish_shared_ready(stream)
        return True

    def combine(
        self,
        routing: Routing,
        quant_bits: int,
        expert_out=None,
        shared_add=None,
        post_norm=None,
        routed_scale=1.0,
        shared_ready_published: bool = False,
        shared_ready=None,
    ):
        """``shared_add``: bf16 rows added to the combined output. The fused
        combine adds them inside its reduce; any other stage adds them after.
        ``post_norm``: ``(weight, eps, topk_weights)`` for the fused combine.
        ``routed_scale``: multiplies the routed sum in the reduce of a stage
        with ``scales_routed`` (the caller checks)."""
        if routed_scale != 1.0:
            return self._combine.finish(
                routing,
                quant_bits,
                expert_out,
                shared_add=shared_add,
                routed_scale=routed_scale,
            )
        if shared_ready_published:
            if shared_add is None:
                raise ValueError("shared_ready_published requires shared_add")
            if not self.supports_shared_ready_publish:
                raise ValueError(
                    f"combine stage {type(self._combine).__name__} does not "
                    "support shared_ready_published"
                )
        defer_wait = (
            shared_ready is not None
            and not shared_ready_published
            and self.waits_shared_ready_after_sync
        )
        if post_norm is not None:
            if (
                shared_ready is not None
                and not shared_ready_published
                and not defer_wait
            ):
                torch.cuda.current_stream().wait_event(shared_ready)
            kw = {"shared_ready": shared_ready} if defer_wait else {}
            return self._combine.finish(
                routing,
                quant_bits,
                expert_out,
                shared_add=shared_add,
                post_norm=post_norm,
                **kw,
            )
        if shared_add is None:
            if shared_ready is not None and not shared_ready_published:
                torch.cuda.current_stream().wait_event(shared_ready)
            return self._combine.finish(routing, quant_bits, expert_out)
        if getattr(self._combine, "adds_shared", False):
            if shared_ready_published:
                return self._combine.finish(
                    routing,
                    quant_bits,
                    expert_out,
                    shared_add=shared_add,
                    shared_ready_published=True,
                )
            if defer_wait:
                return self._combine.finish(
                    routing,
                    quant_bits,
                    expert_out,
                    shared_add=shared_add,
                    shared_ready=shared_ready,
                )
            if shared_ready is not None:
                torch.cuda.current_stream().wait_event(shared_ready)
            return self._combine.finish(
                routing, quant_bits, expert_out, shared_add=shared_add
            )
        out = self._combine.finish(routing, quant_bits, expert_out)
        if shared_ready is not None and not shared_ready_published:
            torch.cuda.current_stream().wait_event(shared_ready)
        return out + shared_add[: out.shape[0]]

    def prefetch(self, topk_ids, recv_token_bound=None) -> None:
        self._dispatch.prefetch(topk_ids, recv_token_bound)

    def megakernel_for(self, recv_token_bound):
        """The single-kernel MegaMoE that runs a step with this bound, or None
        (the staged path): slots first, then compact."""
        for kernels in (self.slots, self.compact):
            if kernels is not None:
                mk = kernels.for_bound(recv_token_bound)
                if mk is not None:
                    return mk
        return None

    def drop_pending_plan(self) -> None:
        """Retire a compact plan started for a step another path runs: nothing
        reads it, and the next staged step plans its own routing. The plan ran
        in stream order, so that step's plan may reuse its slot."""
        if getattr(self._dispatch, "_plan_pending", False):
            self._dispatch._plan_pending = False

    def warmup(self, recv_token_bound=None, token_count=None) -> None:
        self._dispatch.warmup(recv_token_bound, token_count)

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            # A launch still in flight (a graph replay, say) reads the window:
            # let it finish before anything it reads is freed.
            torch.cuda.synchronize(self.device)
        finally:
            # The plans hold the window and their kernels dereference it, so
            # they go before the arena does.
            _close_all((self._combine, self._dispatch, self.res))
