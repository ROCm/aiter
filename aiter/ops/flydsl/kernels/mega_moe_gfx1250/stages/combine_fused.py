# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The gemm2 epilogue's P2P scatter and the FlyDSL reduce as a combine stage."""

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


def _bf16_prefill_threads(config, token_count, quant_bits, shared_add):
    """Use the four-wave reduce for pinned EP4 prefill from T4096 per rank."""
    if (
        quant_bits == 0
        and shared_add is None
        and token_count >= 4096
        and config.max_tokens_per_rank >= 4096
        and config.stage1_fused
        and (
            config.hidden_dim,
            config.geometry.inter_dim,
            config.experts_per_rank,
            config.topk,
            config.world_size,
        )
        in ((5120, 2304, 96, 6, 4), (7168, 2048, 65, 9, 4))
        and config.combine_slot_stride_for(0) == 2 * config.hidden_dim
    ):
        return 128
    return 0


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
        # Keep the cross-device barrier in its own 1-block kernel so the reduce
        # grid is unconstrained. Both wires stage through LDS, so the block is
        # sized to the lane tile (T*C*256/16 lanes) -- which differs per wire,
        # hence one build per width rather than one shared spec.
        # Keyed (bits, add_shared): the second variant also adds the shared
        # expert's output in the same pass (see ``finish``).
        self._reduces = {}
        # The bf16 wire has no scale plane to stage, so it skips LDS and reduces
        # straight from global memory (see ``_make_combine_direct_reduce``).
        for bits, (toks, chunks) in self._tiles.items():
            lanes = toks * chunks * _COMBINE_CHUNK_ELEMS // 16
            for add_shared in (False, True):
                if bits == 0:
                    self._reduces[bits, add_shared] = _make_combine_direct_reduce(
                        experts_per_token=config.topk,
                        hidden_dim=config.hidden_dim,
                        slot_stride_nbytes=config.combine_slot_stride_for(bits),
                        add_shared=add_shared,
                    )
                    continue
                self._reduces[bits, add_shared] = _make_combine_fused_reduce(
                    experts_per_token=config.topk,
                    hidden_dim=config.hidden_dim,
                    block_num=512,
                    warp_num_per_block=lanes // _WAVE_SIZE,
                    slot_stride_nbytes=config.combine_slot_stride_for(bits),
                    quant_bits=bits,
                    tokens_per_block=toks,
                    chunks_per_iter=chunks,
                    add_shared=add_shared,
                )
        self._prefill_bf16_reduce = None
        if _bf16_prefill_threads(config, config.max_tokens_per_rank, 0, None):
            self._prefill_bf16_reduce = _make_combine_direct_reduce(
                experts_per_token=config.topk,
                hidden_dim=config.hidden_dim,
                slot_stride_nbytes=config.combine_slot_stride_for(0),
                block_threads=128,
            )
        if self._post_norm:
            self._norm_slots = torch.empty(
                (config.max_tokens_per_rank * config.topk, config.hidden_dim),
                dtype=torch.bfloat16,
                device=res.total_recv.device,
            )
            toks, chunks = self._tiles[0]
            lanes = toks * chunks * _COMBINE_CHUNK_ELEMS // 16
            self._norm_reduces = {
                add_shared: _make_combine_fused_reduce(
                    experts_per_token=config.topk,
                    hidden_dim=config.hidden_dim,
                    block_num=512,
                    warp_num_per_block=lanes // _WAVE_SIZE,
                    slot_stride_nbytes=config.hidden_dim * 2,
                    quant_bits=0,
                    tokens_per_block=toks,
                    chunks_per_iter=chunks,
                    apply_route_weight=True,
                    add_shared=add_shared,
                )
                for add_shared in (False, True)
            }
        self._sync = _make_combine_fused_sync(
            rank=config.rank,
            npes=config.world_size,
            off_xdb_mem=res.arena.offset("cross_device_barrier"),
        )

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
            source_token_count=batch.routing.token_count,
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
    ) -> torch.Tensor:
        """The gemm2 epilogue has already scattered the results into the peers'
        slots, packed as the ``quant_bits`` wire; reduce them.

        ``shared_add``: a bf16 ``[>= token_count, hidden]`` tensor added to each
        token's sum in the reduce itself, bit-identical to adding it afterwards.

        ``post_norm``: ``(weight, eps, topk_weights)``. Required when the recipe
        enables ``post_expert_norm``.
        """
        res = self.res
        if (post_norm is not None) != self._post_norm:
            raise ValueError(
                "post_norm must be given exactly when the recipe enables "
                "post_expert_norm"
            )
        if shared_add is not None:
            count = routing.token_count
            if (
                shared_add.dtype != torch.bfloat16
                or not shared_add.is_contiguous()
                or shared_add.dim() != 2
                or shared_add.shape[1] != self.config.hidden_dim
                or shared_add.shape[0] < count
            ):
                raise ValueError(
                    f"shared_add must be a contiguous bf16 [>={count}, "
                    f"{self.config.hidden_dim}] tensor, got "
                    f"{tuple(shared_add.shape)} {shared_add.dtype}"
                )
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
        # Source topk IDs mask the routes GEMM2 dropped, whose slots it did not
        # overwrite; 0 keeps the dropless full-topk contract.
        topk_ids_ptr = (
            routing.topk_ids.data_ptr() if routing.topk_ids is not None else 0
        )
        if post_norm is not None:
            self._normalize_slots(routing.token_count, quant_bits, post_norm)
            _run_compiled(
                self._norm_reduces[shared_add is not None],
                self._norm_slots.data_ptr(),
                res.combine_output.data_ptr(),
                post_norm[2].data_ptr(),
                routing.token_count,
                shared_ptr,
                stream,
                topk_ids_ptr,
            )
            return res.output(routing.token_count)
        if quant_bits == 0:
            direct_threads = _bf16_prefill_threads(
                self.config, routing.token_count, quant_bits, shared_add
            )
            reduce = (
                self._prefill_bf16_reduce
                if direct_threads
                else self._reduces[0, shared_add is not None]
            )
            _run_compiled(
                reduce,
                res.arena.local_ptr("comb_inp"),
                res.combine_output.data_ptr(),
                routing.token_count,
                shared_ptr,
                combine_direct_reduce_blocks(
                    self.config.hidden_dim, routing.token_count, direct_threads
                ),
                stream,
                topk_ids_ptr,
            )
        else:
            _run_compiled(
                self._reduces[quant_bits, shared_add is not None],
                res.arena.local_ptr("comb_inp"),
                res.combine_output.data_ptr(),
                0,  # GEMM2 already applied the route weights
                routing.token_count,
                shared_ptr,
                stream,
                topk_ids_ptr,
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

    def close(self) -> None:
        """Nothing to release: its kernels and buffers are not held by mori."""
