# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""LargeMRuntime: MegaMoEGfx942's large-input path (large_M), the LDS mega kernel, on a8w4's fd2 MXFP4 experts
(decoded to FP8 on the way into LDS).

Per call, on the current stream (x is first quantized to FP8 per 1x128, and out zeroed, by the main path's
comm.mega_quant_kernel):
  ep_prep    count routes per global expert, exchange the count rows, derive every route's sorted row
  ep_plan    the send list and this rank's sorted blocks
  ep_mega    one persistent kernel: P2P dispatch, GateUp and Down interleaved, every route added with BF16 atomics
             into its source rank's out
  finish     all ranks' adds done -> out is complete (the main path's comm.mega_finish_kernel)

The receive buffers hold the worst case (every route of every rank to this rank), so no route is ever dropped.
Construction is collective: every EP rank builds the same instances in the same order after MORI shmem is
initialized, and calls forward the same number of times.
"""

from contextlib import nullcontext

import torch

from .. import comm as main_comm
from ..host import launch, launcher, peer_table, symmetric
from .comm import (
    ROW_BITS,
    SCHED_EXPECTED,
    compile_ep_plan,
    compile_ep_prep,
    layout,
    row_bits,
)
from .kloop import OOB_OFFSET, SORT_BLOCK_M
from .mega import compile_ep_mega, mega_grid

# Producer workgroups of the mega kernel and the units Down lags GateUp by. On DSV4-Flash (8x MI300X, cold weights)
# 32 producers are 3-5% faster at 512 tokens per rank and 2-4% slower at 8192 and all-to-one; lag 1 or 3 is within
# 1.5% of 2.
_PRODUCERS, _LAG = 16, 2


def _on(stream):
    return torch.cuda.stream(stream) if stream is not None else nullcontext()


class LargeMRuntime:
    """One rank's EP4 / EP8 MoE layer on the LDS mega kernel, for a layer ``MegaMoEGfx942``
    found eligible; ``xcds``: XCDs of the GPU, 8 (MI300X) or 4 (MI308X); ``rows``: a
    ``host.RowBuffers`` whose buffers to use (shared with the main path) instead of its own.
    """

    @staticmethod
    def check_capacity(*, world_size, model_dim, experts, topk, max_tok_per_rank):
        """-> the worst-case receive rows: every route of every rank to this rank, plus one
        partial block per local expert. Refuses a max_tok_per_rank whose rows overflow
        send_info's (wide) row field or whose routes overflow an ep_plan slice."""
        tcap = 1 << max(int(max_tok_per_rank - 1).bit_length(), 1)
        rows = world_size * tcap * topk + experts // world_size * SORT_BLOCK_M
        s_cap = -(-rows // SORT_BLOCK_M) * SORT_BLOCK_M
        bits = row_bits(experts, wide=True)
        if s_cap > 1 << bits:
            raise ValueError(
                f"max_tok_per_rank={max_tok_per_rank}: the worst-case receive buffer of {s_cap} rows exceeds "
                f"send_info's {bits}-bit row field"
            )
        if tcap * topk > _PRODUCERS * 8 * 1024:
            raise ValueError(
                f"max_tok_per_rank={max_tok_per_rank}: too many routes per ep_plan slice"
            )
        return s_cap

    @staticmethod
    def is_wide(s_cap, model_dim, inter_dim):
        """Whether the receive rows or a2 reach OOB_OFFSET bytes (past the i32 offsets of one descriptor, whose
        masked lanes must stay out of range) or send_info's 19-bit row field: the kernels then address them per
        block and the plan packs wide rows (``compile_ep_mega``'s wide)."""
        return s_cap > 1 << ROW_BITS or s_cap * max(model_dim, inter_dim) >= OOB_OFFSET

    def __init__(
        self,
        *,
        rank,
        world_size,
        model_dim,
        inter_dim,
        experts,
        topk,
        max_tok_per_rank,
        xcds,
        swiglu_limit=0.0,
        w1=None,
        w1_scale=None,
        w2=None,
        w2_scale=None,
        rows=None,
    ):
        import mori.shmem as ms

        self.rank, self.world, self.topk, self.experts = rank, world_size, topk, experts
        self.e_local = e_local = experts // world_size
        o = layout(e_local, world_size)
        self.hidden, self.inter = model_dim, inter_dim
        self.swiglu_limit = float(swiglu_limit)
        self.xcds = int(xcds)
        self.token_shift = max(int(max_tok_per_rank - 1).bit_length(), 1)
        self.tcap = 1 << self.token_shift
        self.s_cap = self.check_capacity(
            world_size=world_size,
            model_dim=model_dim,
            experts=experts,
            topk=topk,
            max_tok_per_rank=max_tok_per_rank,
        )
        self.wide = self.is_wide(self.s_cap, model_dim, inter_dim)
        self.slices = _PRODUCERS * 8
        self.dev = torch.device("cuda", torch.cuda.current_device())
        H, I, S, dev = model_dim, inter_dim, self.s_cap, self.dev
        if rows is None:
            shared = {}
            self.recv_a = symmetric((S, H), torch.uint8)
            self.recv_scale = symmetric((S, H // 128), torch.float32)
            self.down_ids = symmetric((S,), torch.int32)
            self.recv_w = symmetric((S,), torch.float32)
            self.ws = symmetric((o["ARRIVED"] + S // SORT_BLOCK_M,), torch.int32)
            self.out = symmetric((self.tcap, H), torch.bfloat16)
        else:
            # the receive rows, output rows and a2 are shared; the workspace is ours
            shared = rows.take(S, self.tcap)
            for name in ("recv_a", "recv_scale", "down_ids", "recv_w", "out"):
                setattr(self, name, shared[name])
            self.ws = symmetric((o["ARRIVED"] + S // SORT_BLOCK_M,), torch.int32)
        torch.cuda.synchronize()
        ms.shmem_barrier_all()
        names = ["recv_a", "recv_scale", "down_ids", "recv_w", "ws", "out"]
        self.tables = {
            name: peer_table(getattr(self, name), rank, world_size) for name in names
        }

        def zeros(*shape):
            return torch.zeros(shape, dtype=torch.int32, device=dev)

        routes = self.tcap * topk
        self.route_idx = zeros(routes)
        self.gu_ids = zeros(S)
        self.expert_ids = zeros(S // SORT_BLOCK_M)
        self.num_valid = zeros(1)
        self.send_route = zeros(routes)
        self.send_info = zeros(routes)
        self.plan = zeros(o["PLAN_INTS"])
        self.sched = zeros(SCHED_EXPECTED + 3 * (S // SORT_BLOCK_M))
        # The calls completed: ep_prep and the finish kernel use calls[0] + 1 as this call's epoch, the finish
        # kernel stores it.
        self.calls = zeros(1)
        npes = world_size
        self.prep_k = launcher(compile_ep_prep, dev.index, E_LOCAL=e_local, NPES=npes)
        self.plan_k = launcher(
            compile_ep_plan, dev.index, E_LOCAL=e_local, NPES=npes, wide=self.wide
        )
        self.mega_k = launcher(
            compile_ep_mega,
            dev.index,
            hidden_dim=H,
            inter_dim=I,
            topk=topk,
            e_local=e_local,
            token_shift=self.token_shift,
            producers=_PRODUCERS,
            lag=_LAG,
            swiglu_limit=self.swiglu_limit,
            xcds=self.xcds,
            npes=npes,
            wide=self.wide,
        )
        # Persistent: about one workgroup per CU.
        self.grid = min(
            mega_grid(self, _PRODUCERS),
            torch.cuda.get_device_properties(dev).multi_processor_count,
        )
        self.finish_k = launcher(
            main_comm.mega_finish_kernel, dev.index, E_LOCAL=e_local, NPES=npes
        )
        # The mega kernel's GateUp A scales, transposed block by block from recv_scale; GateUp's FP8 output.
        self.recv_scale_t = torch.empty((H // 128, S), dtype=torch.float32, device=dev)
        if shared:
            self.a2, self.a2_scale_t = shared["a2"], shared["a2_scale_t"]
            self.x8, self.xs = shared["x8"], shared["xs"]
        else:
            self.a2 = torch.empty((S, I), dtype=torch.uint8, device=dev)
            self.a2_scale_t = torch.empty(
                (I // 128, S), dtype=torch.float32, device=dev
            )
            self.x8 = torch.empty((self.tcap, H), dtype=torch.uint8, device=dev)
            self.xs = torch.empty(
                (self.tcap, H // 128), dtype=torch.float32, device=dev
            )
        # x -> fp8 per 1x128 (and out zeroed), as the main path
        self.quant_k = launcher(main_comm.mega_quant_kernel, dev.index, H=H)
        self.w1 = self.w1_scale = self.w2 = self.w2_scale = None
        if w1 is not None:
            self.bind_weights(w1, w1_scale, w2, w2_scale)

    def bind_weights(self, w1, w1_scale, w2, w2_scale):
        """This rank's experts as ``MegaMoEGfx942`` checked them: a8w4's
        prepare_weights output."""
        self.w1, self.w1_scale, self.w2, self.w2_scale = w1, w1_scale, w2, w2_scale

    def forward(self, x, topk_weights, topk_ids, *, stream=None):
        """x bf16 [T, H], topk_weights [T, topk], topk_ids [T, topk] (ids out of [0, experts) are no route).
        Returns bf16 [T, H], a view of an internal buffer that the next call overwrites.
        """
        T = x.shape[0]
        if x.dim() != 2 or x.shape[1] != self.hidden or x.dtype != torch.bfloat16:
            raise ValueError(
                f"x {tuple(x.shape)} {x.dtype}: expected [T, {self.hidden}] bfloat16"
            )
        self._check_routes(T, topk_weights, topk_ids)
        with _on(stream):
            return self._run(
                x.contiguous(), self.x8[:T], self.xs[:T], topk_weights, topk_ids
            )

    __call__ = forward

    def forward_prequant(self, x_q, x_scale, topk_weights, topk_ids, *, stream=None):
        """forward on x quantized as forward does (fp8 per 1x128, comm.mega_quant_kernel):
        x_q float8_e4m3fnuz [T, H], x_scale f32 [T, H / 128]."""
        T = x_q.shape[0]
        if (
            x_q.dim() != 2
            or x_q.shape[1] != self.hidden
            or x_q.dtype != torch.float8_e4m3fnuz
            or tuple(x_scale.shape) != (T, self.hidden // 128)
            or x_scale.dtype != torch.float32
        ):
            raise ValueError(
                f"x_q {tuple(x_q.shape)} {x_q.dtype}, x_scale {tuple(x_scale.shape)} "
                f"{x_scale.dtype}: expected [T, {self.hidden}] float8_e4m3fnuz and "
                f"[T, {self.hidden // 128}] float32"
            )
        self._check_routes(T, topk_weights, topk_ids)
        with _on(stream):
            return self._run(
                None,
                x_q.contiguous().view(torch.uint8),
                x_scale.contiguous(),
                topk_weights,
                topk_ids,
            )

    def _check_routes(self, T, topk_weights, topk_ids):
        if tuple(topk_ids.shape) != (T, self.topk) or tuple(topk_weights.shape) != (
            T,
            self.topk,
        ):
            raise ValueError(
                f"topk_ids {tuple(topk_ids.shape)}, topk_weights {tuple(topk_weights.shape)}: expected "
                f"[{T}, {self.topk}]"
            )
        if T > self.tcap:
            raise ValueError(f"{T} rows: at most {self.tcap} (max_tok_per_rank)")
        if self.w1 is None:
            raise RuntimeError("bind_weights first")

    def _run(self, src, x8, xs, topk_weights, topk_ids):
        """src: bf16 x to quantize into x8 / xs, or None (x8 / xs hold it)."""
        T = x8.shape[0]
        ids = topk_ids.to(torch.int32).contiguous()
        w = topk_weights.to(torch.float32).contiguous()
        t = self.tables
        out = self.out[:T]
        # out zeroed: peers add into it only after this rank's ep_prep signalled (stream order).
        if T:
            waves = T * (self.hidden // 512)
            launch(
                self.quant_k, src, x8, xs, out, T, int(src is not None), -(-waves // 4)
            )
        routes = T * self.topk
        launch(
            self.prep_k,
            ids,
            self.route_idx,
            self.ws,
            t["ws"],
            self.num_valid,
            self.sched,
            self.plan,
            self.calls,
            routes,
            self.rank,
            self.s_cap,
            pointers=True,
        )
        launch(
            self.plan_k,
            ids,
            self.route_idx,
            self.plan,
            self.ws,
            self.send_route,
            self.send_info,
            self.gu_ids,
            self.down_ids,
            self.expert_ids,
            self.sched,
            routes,
            self.rank,
            self.s_cap,
            self.slices,
            pointers=True,
        )
        launch(
            self.mega_k,
            self.recv_a,
            self.w1,
            self.a2,
            self.a2_scale_t,
            self.recv_scale,
            self.w1_scale,
            self.gu_ids,
            self.w2,
            self.w2_scale,
            self.down_ids,
            self.recv_w,
            t["out"],
            self.expert_ids,
            self.num_valid,
            self.sched,
            self.ws,
            x8,
            xs,
            w,
            self.send_route,
            self.send_info,
            t["recv_a"],
            t["recv_scale"],
            t["down_ids"],
            t["recv_w"],
            t["ws"],
            self.recv_scale_t,
            routes,
            T,
            self.rank,
            self.s_cap // SORT_BLOCK_M,
            self.grid,
            pointers=True,
        )
        launch(self.finish_k, self.ws, t["ws"], self.calls, self.rank)
        return out
