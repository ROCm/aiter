# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The recipe's dispatch and combine stages over one shared arena."""

import torch

from .arena import SymmetricArena, _ArenaLayout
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
        dispatch.regions(config, caps), combine.regions(config, caps)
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
        try:
            self.res.allocate(config, self.device)
            self._dispatch.build(self.res)
            self._combine.build(self.res)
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
        shared_ready_published: bool = False,
        shared_ready=None,
    ):
        """``shared_add``: bf16 rows added to the combined output. The fused
        combine adds them inside its reduce; any other stage adds them after.
        ``post_norm``: ``(weight, eps, topk_weights)`` for the fused combine."""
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
