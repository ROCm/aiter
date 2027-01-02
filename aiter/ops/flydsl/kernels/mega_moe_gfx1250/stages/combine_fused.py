# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The gemm2 epilogue's P2P scatter and the FlyDSL reduce as a combine stage."""

from collections.abc import Callable
from dataclasses import dataclass

import flydsl.expr as fx
import torch

from ...tensor_shim import _run_compiled
from ..combine import (
    CHUNK_ELEMS as _COMBINE_CHUNK_ELEMS,
)
from ..combine import (
    COMBINE_LDS_BUDGET,
    _make_combine_direct_reduce,
    _make_combine_fused_reduce,
    _make_combine_fused_sync,
    combine_direct_reduce_blocks,
    combine_reduce_lds_bytes,
)
from ..config import _WAVE_SIZE
from ..recipe import _COMBINE_WIRE_QUANT, MegaMoEConfig
from ..types import Stage2ScatterContext, _from_gpu_ptr
from .base import (
    BatchLayout,
    Routing,
    _ComputeTarget,
    _DispatchBatch,
    _EpResources,
)

# Preferred lane tile for the TDM combine: T tokens x C chunks per block
# iteration, which the reduce turns into T*C*256/16 lanes -- so the quantized
# path runs a wider block than the bf16 one. A ceiling, not the answer:
# `_combine_tile` walks these down until the tile fits a given topk.
_COMBINE_TOKENS_PER_BLOCK = 16
_COMBINE_CHUNKS_PER_ITER = 1
# The MX wires want a larger C: at the bf16 tile their reduce runs 4-14% slower.
_COMBINE_QUANT_TOKENS_PER_BLOCK = 8
_COMBINE_QUANT_CHUNKS_PER_ITER = 4


def _combine_tile(*, topk, hidden_dim, quant_bits):
    """(tokens_per_block, chunks_per_iter) for the reduce, widest that fits.

    C has to divide the hidden chunk count, since the reduce has no tail path
    along hidden, and 2*topk, so the tile's T*topk rows spread evenly over the
    block's T*C/2 warps.

    T then takes the tile as high as the LDS budget allows, since trips per block
    is what keeps the prefetch pipeline fed. LDS grows as T*topk, so a large topk
    trades height away: topk=8 on the mxfp8 wire lands on T=4.
    """
    n_chunks = hidden_dim // _COMBINE_CHUNK_ELEMS
    max_chunks, max_toks = (
        (_COMBINE_QUANT_CHUNKS_PER_ITER, _COMBINE_QUANT_TOKENS_PER_BLOCK)
        if quant_bits
        else (_COMBINE_CHUNKS_PER_ITER, _COMBINE_TOKENS_PER_BLOCK)
    )
    for chunks in range(max_chunks, 0, -1):
        if n_chunks % chunks or (2 * topk) % chunks:
            continue
        for toks in range(max_toks, 0, -1):
            lanes = toks * chunks * _COMBINE_CHUNK_ELEMS // 16
            if lanes % _WAVE_SIZE:
                continue
            # The tile's copies pass the block's warp count to a TDM atom, which
            # takes only a power of two.
            warps = lanes // _WAVE_SIZE
            if warps & (warps - 1):
                continue
            if (
                combine_reduce_lds_bytes(
                    experts_per_token=topk,
                    quant_bits=quant_bits,
                    tokens_per_block=toks,
                    chunks_per_iter=chunks,
                )
                <= COMBINE_LDS_BUDGET
            ):
                return toks, chunks
    raise ValueError(
        f"no combine reduce tile fits the {COMBINE_LDS_BUDGET // 1024}KB LDS "
        f"budget for topk={topk}, hidden_dim={hidden_dim}, "
        f"combine_quant_bits={quant_bits}"
    )


@dataclass(frozen=True)
class CombineTailArgs:
    """What a combine-tail launcher needs (see ``register_combine_tail``).

    Each rank's GEMM2 has scattered its routes into the source ranks' ``comb_inp``
    slots ``token * topk + k``, weighted, on the bf16 wire. The launcher must:

    - run the combine's cross-device barrier: push the phase in ``phase_flag``
      into slot ``rank`` of every peer's barrier words at ``xdb_offset``, wait
      until each peer's push into its own slots reaches it, and advance
      ``phase_flag`` by one;
    - return a bf16 [token_count, hidden] tensor with the bytes of the reduce it
      stands in for: each token's ``topk`` slots summed in k order (fp32 from
      +0), times ``scale``, rounded to bf16, plus its row of ``addend``, rounded
      to bf16;
    - or return None to decline, having launched nothing.
    """

    arena: int
    xdb_offset: int
    phase_flag: torch.Tensor
    comb_inp: int
    comb_inp_nbytes: int
    slot_stride: int
    topk: int
    hidden: int
    rank: int
    world_size: int
    max_tokens: int
    token_count: int
    addend: torch.Tensor
    scale: float


_COMBINE_TAIL: list = [None]


def register_combine_tail(
    launch: Callable[[CombineTailArgs], torch.Tensor | None],
) -> None:
    """Register the launcher that runs a bf16 step's combine in one launch of
    its own, instead of the barrier and the reduce here, when the step adds one
    shared output. Model-free: the addend and the scale are the step's
    ``shared_add`` and ``routed_scale``. The last registration wins."""
    _COMBINE_TAIL[0] = launch


class _FusedScatterCombine:
    """The gemm2 epilogue P2P-scatters each row into the slot of the peer its
    token came from, packed as the step's wire; after a cross-device barrier a
    FlyDSL reduce sums each token's slots."""

    wires = tuple(_COMBINE_WIRE_QUANT)
    accepted_layouts = frozenset(BatchLayout)
    uses_mori = False
    needs_aggregated_reservation = False
    # finish() can fold a bf16 [tokens, hidden] tensor into the reduce.
    adds_shared = True
    # finish() can scale the routed sum in the bf16-wire reduce.
    scales_routed = True
    supports_post_norm = True

    def __init__(self, config: MegaMoEConfig, caps=None):
        self.config = config
        self.res = None
        self._post_norm = config.recipe.post_expert_norm
        self._zero_centered = config.recipe.post_expert_norm_zero_centered
        self._tiles = {
            bits: _combine_tile(
                topk=config.topk, hidden_dim=config.hidden_dim, quant_bits=bits
            )
            for bits in config.combine_quant_bit_modes
        }

    @classmethod
    def check(cls, config: MegaMoEConfig) -> None:
        # Every wire, not just the quantized ones: the reduce tiles hidden in
        # whole chunks and has no tail path.
        if config.hidden_dim % _COMBINE_CHUNK_ELEMS:
            raise ValueError(
                f"the combine reduce tiles hidden in {_COMBINE_CHUNK_ELEMS}-"
                f"element chunks with no tail path, so it needs hidden_dim % "
                f"{_COMBINE_CHUNK_ELEMS} == 0, got {config.hidden_dim}"
            )

    @classmethod
    def regions(cls, config: MegaMoEConfig, caps=None) -> dict:
        return {
            "cross_device_barrier": config.world_size * 8,
            # Cut to the bf16 pitch whatever wire runs: it is the widest, so this
            # holds a step on any of them and a quantized one just packs into the
            # front of it at its own pitch.
            "comb_inp": (
                config.max_tokens_per_rank
                * config.topk
                * config.combine_slot_stride_bytes
            ),
        }

    def build(self, res: _EpResources) -> None:
        self.res = res
        config = self.config
        self._cross_device_flag = torch.ones(
            1, dtype=torch.int64, device=res.total_recv.device
        )
        self._reduces = {}
        if self._post_norm:
            self._norm_slots = torch.empty(
                (config.max_tokens_per_rank * config.topk, config.hidden_dim),
                dtype=torch.bfloat16,
                device=res.total_recv.device,
            )
        self._sync = _make_combine_fused_sync(
            rank=config.rank,
            npes=config.world_size,
            off_xdb_mem=res.arena.offset("cross_device_barrier"),
        )

        from aiter.aot.flydsl.call_warm_up import _enabled

        from ..warmup import try_preload

        if _enabled():
            try_preload("the gfx1250 MegaMoE combine", self._preload)

    def _preload(self):
        """Compile the combine launchers locally: no barrier or peer writes."""
        from ...tensor_shim import preload_launches

        config, res = self.config, self.res
        if self._post_norm:
            from ...rmsnorm_gfx1250 import preload_rmsnorm_gfx1250

            preload_rmsnorm_gfx1250(config.hidden_dim)
        with preload_launches():
            stream = fx.Stream(torch.cuda.current_stream())
            _run_compiled(self._sync, res.arena.handle, 0, config.rank, stream)
            # Without and with one shared expert; a larger stack compiles its
            # reducer at its first launch.
            for bits in (0,) if self._post_norm else self._tiles:
                for shared_count in (0, 1):
                    launch = self._reduce(bits, shared_count)
                    # Both the direct and MX launchers take five scalar
                    # arguments plus the stream.
                    _run_compiled(launch, 0, 0, 0, 0, 0, stream)

    def _reduce(self, bits: int, shared_count: int, routed_scale: float = 1.0):
        """Cache a reducer per wire, shared expert count and routed scale."""
        key = (bits, shared_count, routed_scale)
        if key not in self._reduces:
            config = self.config
            common = {
                "experts_per_token": config.topk,
                "hidden_dim": config.hidden_dim,
                "slot_stride_nbytes": (
                    config.hidden_dim * 2
                    if self._post_norm
                    else config.combine_slot_stride_for(bits)
                ),
                "add_shared": shared_count,
            }
            if bits == 0 and not self._post_norm:
                self._reduces[key] = _make_combine_direct_reduce(
                    **common, routed_scale=routed_scale
                )
            else:
                toks, chunks = self._tiles[bits]
                lanes = toks * chunks * _COMBINE_CHUNK_ELEMS // 16
                self._reduces[key] = _make_combine_fused_reduce(
                    **common,
                    block_num=512,
                    warp_num_per_block=lanes // _WAVE_SIZE,
                    quant_bits=bits,
                    tokens_per_block=toks,
                    chunks_per_iter=chunks,
                    apply_route_weight=self._post_norm,
                )
        return self._reduces[key]

    def prepare(self, batch: _DispatchBatch, quant_bits: int) -> _ComputeTarget:
        config, arena = self.config, self.res.arena
        grouped = batch.layout is BatchLayout.EXPERT_GROUPED
        scatter = Stage2ScatterContext(
            arena_handle=arena.handle,
            combine_input_offset=arena.offset("comb_inp"),
            slot_stride_bytes=config.combine_slot_stride_for(quant_bits),
            max_tokens_per_rank=config.max_tokens_per_rank,
            world_size=config.world_size,
            source_token_map=batch.routing.source_token_map,
            **(batch.grouping.scatter_fields() if grouped else {}),
            combine_quant_bits=quant_bits,
            post_norm_combine=self._post_norm,
        )
        return _ComputeTarget(
            scatter=scatter, dispatch_context=scatter if grouped else None
        )

    def finish(
        self,
        routing: Routing,
        quant_bits: int,
        expert_out=None,
        shared_add=None,
        post_norm=None,
        routed_scale=1.0,
    ) -> torch.Tensor:
        """The gemm2 epilogue has already scattered the results into the peers'
        slots, packed as the ``quant_bits`` wire; reduce them.

        ``shared_add``: a bf16 ``[>= token_count, hidden]`` tensor added to each
        token's sum in the reduce itself, bit-identical to adding it afterwards.
        A contiguous [E, token_count, hidden] (E >= 1) stack adds each expert in order.

        ``post_norm``: ``(weight, eps, topk_weights)``. Required when the recipe
        enables ``post_expert_norm``.

        ``routed_scale`` multiplies each token's routed sum before the shared
        add (bf16 wire without ``post_norm`` only).
        """
        res = self.res
        shared_count = 0
        if (post_norm is not None) != self._post_norm:
            raise ValueError(
                "post_norm must be given exactly when the recipe enables "
                "post_expert_norm"
            )
        if shared_add is not None:
            count = routing.token_count
            shared_count = shared_add.shape[0] if shared_add.dim() == 3 else 1
            valid_shape = (shared_add.dim() == 2 and shared_add.shape[0] >= count) or (
                shared_add.dim() == 3
                and shared_count >= 1
                and shared_add.shape[1] == count
            )
            if (
                shared_add.dtype != torch.bfloat16
                or not shared_add.is_contiguous()
                or not valid_shape
                or shared_add.shape[-1] != self.config.hidden_dim
                or shared_add.device != res.combine_output.device
            ):
                raise ValueError(
                    f"shared_add must be a contiguous bf16 [>={count}, "
                    f"{self.config.hidden_dim}] or [E >= 1, {count}, "
                    f"{self.config.hidden_dim}] on the combine device, got "
                    f"{tuple(shared_add.shape)} {shared_add.dtype}"
                )
        if (self._post_norm or quant_bits) and routed_scale != 1.0:
            raise ValueError("routed_scale is applied only by the bf16-wire reduce")
        if shared_count == 1 and not quant_bits and post_norm is None:
            out = self._registered_tail(routing.token_count, shared_add, routed_scale)
            if out is not None:
                return out
        reduce = self._reduce(quant_bits, shared_count, routed_scale)
        stream = fx.Stream(torch.cuda.current_stream())
        # 1-block cross-device barrier, then the barrier-free reduce on the
        # same stream; the kernel boundary gives the reduce its visibility.
        _run_compiled(
            self._sync,
            res.arena.handle,
            self._cross_device_flag.data_ptr(),
            self.config.rank,
            stream,
        )
        shared_ptr = 0 if shared_add is None else shared_add.data_ptr()
        if post_norm is not None:
            self._normalize_slots(routing.token_count, quant_bits, post_norm)
            _run_compiled(
                reduce,
                self._norm_slots.data_ptr(),
                res.combine_output.data_ptr(),
                post_norm[2].data_ptr(),
                routing.token_count,
                shared_ptr,
                stream,
            )
            return res.output(routing.token_count)
        if quant_bits == 0:
            _run_compiled(
                reduce,
                res.arena.local_ptr("comb_inp"),
                res.combine_output.data_ptr(),
                routing.token_count,
                shared_ptr,
                combine_direct_reduce_blocks(
                    self.config.hidden_dim, routing.token_count
                ),
                stream,
            )
        else:
            _run_compiled(
                reduce,
                res.arena.local_ptr("comb_inp"),
                res.combine_output.data_ptr(),
                0,  # GEMM2 already applied the route weights
                routing.token_count,
                shared_ptr,
                stream,
            )
        return res.output(routing.token_count)

    def _normalize_slots(self, token_count, quant_bits, post_norm) -> None:
        """RMSNorm this rank's bf16 slots into the dense ``_norm_slots`` buffer."""
        from aiter.ops.flydsl.kernels.rmsnorm_gfx1250 import rmsnorm_flydsl_out

        if quant_bits:
            raise ValueError("the post-GEMM2 RMSNorm supports only the bf16 wire")
        config = self.config
        weight, eps, topk_weights = post_norm
        if (
            topk_weights.dtype != torch.float32
            or not topk_weights.is_contiguous()
            or tuple(topk_weights.shape) != (token_count, config.topk)
        ):
            raise ValueError(
                f"topk_weights must be contiguous fp32 [{token_count}, "
                f"{config.topk}], got {tuple(topk_weights.shape)} "
                f"{topk_weights.dtype}"
            )
        rows = token_count * config.topk
        capacity = config.max_tokens_per_rank * config.topk
        pitch = config.combine_slot_stride_for(0) // 2
        slots = torch.as_strided(
            _from_gpu_ptr(
                self.res.arena.local_ptr("comb_inp"),
                (capacity * pitch,),
                torch.bfloat16,
            ),
            (capacity, config.hidden_dim),
            (pitch, 1),
        )
        rmsnorm_flydsl_out(
            self._norm_slots[:rows],
            slots[:rows],
            weight,
            float(eps),
            zero_centered=self._zero_centered,
        )

    def _registered_tail(self, token_count, shared_add, routed_scale):
        """The registered launcher's output for this step, or None: there is no
        launcher, or it declined."""
        launch = _COMBINE_TAIL[0]
        if launch is None:
            return None
        config, arena = self.config, self.res.arena
        return launch(
            CombineTailArgs(
                arena=arena.handle,
                xdb_offset=arena.offset("cross_device_barrier"),
                phase_flag=self._cross_device_flag,
                comb_inp=arena.local_ptr("comb_inp"),
                comb_inp_nbytes=arena.size("comb_inp"),
                slot_stride=config.combine_slot_stride_for(0),
                topk=config.topk,
                hidden=config.hidden_dim,
                rank=config.rank,
                world_size=config.world_size,
                max_tokens=config.max_tokens_per_rank,
                token_count=token_count,
                addend=shared_add.view(-1, config.hidden_dim)[:token_count],
                scale=routed_scale,
            )
        )

    def close(self) -> None:
        """Nothing to release: its kernels and buffers are not held by mori."""
