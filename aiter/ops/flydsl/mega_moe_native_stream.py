# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Launch the native compact STREAM kernel over a MegaMoE symmetric arena."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from .kernels.mega_moe_gfx1250.megakernel.config import (
    COMPACT_TILE,
    STREAM_MAX_TOKENS,
    STREAM_PRODUCERS,
    compact_caps,
    stream_layout,
    stream_tile_cap,
    wire_row,
)
from .kernels.mega_moe_gfx1250.megakernel.kernel import make_megakernel
from .kernels.mega_moe_gfx1250.megakernel.protocol import ctl_words
from .kernels.tensor_shim import _preload_compiled, _run_compiled


class CompactMega:
    """Native token chunks, with control state separate from staged S1F."""

    def __init__(self, config, res, device):
        from .grouped_moe_gfx1250 import get_wmma_m_rep

        self.config, self.res, self.device = config, res, device
        geo, arena = config.geometry, res.arena
        self.recv_cap = config.max_recv
        self.chunk_tokens = min(geo.max_tokens_per_rank, STREAM_MAX_TOKENS)
        self.rows = compact_caps(config, config.world_size * self.chunk_tokens)
        self.row = wire_row(config)
        self.tile = COMPACT_TILE
        mt_cap = self.rows // self.tile["tile_m"]
        lay = stream_layout(
            npes=config.world_size,
            experts_per_rank=config.experts_per_rank,
            max_tok_per_rank=self.chunk_tokens,
            row=self.row,
            tile_cap=stream_tile_cap(self.rows),
            inverse_rows=self.chunk_tokens * config.topk,
        )
        self.route = torch.zeros(lay["bytes"] // 4, dtype=torch.int32, device=device)
        # Initialize counters before a peer's first write can reach this arena.
        arena.zero("compact_ctl")
        torch.cuda.synchronize(device)
        rep2 = get_wmma_m_rep(128, 256, 1, 4, "gemm2")
        self.a2 = torch.empty(
            (self.rows, geo.inter_dim // 2), dtype=torch.uint8, device=device
        )
        self.a2_scale = torch.empty(
            (self.rows // rep2, geo.inter_dim // 32 * rep2),
            dtype=torch.uint8,
            device=device,
        )
        self.workers = 512
        self.ctl = torch.zeros(
            ctl_words(
                experts_per_rank=config.experts_per_rank,
                mt_cap=mt_cap,
                workers=self.workers,
                npes=config.world_size,
                compact=True,
            ),
            dtype=torch.int32,
            device=device,
        )
        self._launch = make_megakernel(
            rank=config.rank,
            npes=config.world_size,
            experts=geo.experts,
            experts_per_rank=config.experts_per_rank,
            topk=config.topk,
            model_dim=config.hidden_dim,
            inter_dim=geo.inter_dim,
            max_tok_per_rank=self.chunk_tokens,
            cap=self.rows,
            row_stride=self.row,
            off_disp=arena.offset("disp_out"),
            off_rowmap=arena.offset("ep_rowmap"),
            off_ctl=arena.offset("compact_ctl"),
            off_comb_inp=arena.offset("comb_inp"),
            comb_slot_stride=config.combine_slot_stride_for(0),
            arena_handle=arena.handle,
            stage1_act=1,
            workers=self.workers,
            ctas_per_cu=2,
            mt_cap=mt_cap,
            producers=STREAM_PRODUCERS,
            **self.tile,
        )
        self._lined_up = False

    def serves(self, recv_token_bound) -> bool:
        bound = self.recv_cap if recv_token_bound is None else int(recv_token_bound)
        return bound == self.recv_cap

    def forward(
        self,
        hidden_states,
        topk_weights,
        topk_ids,
        *,
        w1,
        w2,
        w1_scale,
        w2_scale,
        recv_token_bound=None
    ):
        from .grouped_moe_gfx1250 import _grouped_weight_uint8

        arena = self.res.arena
        disp = arena.local_ptr("disp_out")
        tokens = int(hidden_states.shape[0])
        if tokens > self.config.max_tokens_per_rank:
            raise ValueError("native STREAM tokens exceed max_tokens_per_rank")
        if (
            hidden_states.shape != (tokens, self.config.hidden_dim)
            or hidden_states.data_ptr() % 16
        ):
            raise ValueError(
                "native STREAM input needs shape [tokens, hidden] and 16 B alignment"
            )
        tensors = (hidden_states, topk_weights, topk_ids, w1, w2, w1_scale, w2_scale)
        if any(t.device != self.device for t in tensors):
            raise ValueError("native STREAM tensors must be on the launch device")
        if any(
            not t.is_contiguous() or t.data_ptr() % 16
            for t in (w1, w2, w1_scale, w2_scale)
        ):
            raise ValueError(
                "native STREAM weights and scales need contiguous, 16 B aligned storage"
            )
        for scale, weight in ((w1_scale, w1), (w2_scale, w2)):
            if scale.element_size() != 1 or scale.numel() != weight.numel() // 16:
                raise ValueError(
                    "native STREAM requires one e8m0 byte per 32 FP4 weights"
                )

        def ptr(addr):
            # ptr_arg does not expose assumed_align for raw arena addresses.
            # The arena, torch buffers and wire scale offset are all 16 B aligned.
            return flyc.from_c_void_p(fx.Uint8, int(addr), assumed_align=16)

        args = (
            ptr(self.a2.data_ptr()),
            ptr(disp),
            ptr(disp + self.config.hidden_dim // 2),
            ptr(_grouped_weight_uint8(w1).data_ptr()),
            ptr(w1_scale.data_ptr()),
            ptr(self.a2_scale.data_ptr()),
            ptr(_grouped_weight_uint8(w2).data_ptr()),
            ptr(w2_scale.data_ptr()),
            ptr(arena.local_ptr("ep_rowmap")),
            arena.handle,
            hidden_states.data_ptr(),
            topk_ids.data_ptr(),
            topk_weights.data_ptr(),
            self.res.combine_output.data_ptr(),
            self.ctl.data_ptr(),
            min(tokens, self.chunk_tokens),
            self.rows,
            self.route.data_ptr(),
            float("inf"),
            fx.Stream(torch.cuda.current_stream(self.device)),
        )
        if not self._lined_up:
            # Compile without launching, then align the ranks before timed waits.
            _preload_compiled(self._launch, *args)
            arena._communicator.barrier()
            self._lined_up = True
        # Every rank submits the same number of launches, including empty tails.
        # Each chunk's existing rendezvous completes before its workspace reuse.
        for start in range(0, self.config.max_tokens_per_rank, self.chunk_tokens):
            if start:
                begin = min(start, tokens)
                args = (
                    *args[:10],
                    hidden_states.data_ptr()
                    + begin * self.config.hidden_dim * hidden_states.element_size(),
                    topk_ids.data_ptr()
                    + begin * self.config.topk * topk_ids.element_size(),
                    topk_weights.data_ptr()
                    + begin * self.config.topk * topk_weights.element_size(),
                    self.res.combine_output.data_ptr()
                    + begin * self.config.hidden_dim * 2,
                    args[14],
                    min(tokens - begin, self.chunk_tokens),
                    *args[16:],
                )
            _run_compiled(self._launch, *args)
        return self.res.output(tokens)
