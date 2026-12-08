# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""EP4 token/peer-deduplicated dispatch with a local shared expert.

The accepted T8192/H7168/I2048 profile quantizes before dispatch, runs shared
GEMM1/GEMM2 beside SDMA dispatch in one fused launch, packs received routes,
and reduces routed BF16 results before one partial per token/rank is returned.
Routed weights are applied inside GEMM2. Other profiles use the existing
MegaMoE implementation.
"""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.compiler.kernel_function import CompilationContext

from aiter import ActivationType, QuantType, logger
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.arena import (
    SymmetricArena,
    _ArenaLayout,
    _cco_alloc_bytes,
)
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.types import _from_gpu_ptr
from aiter.ops.flydsl.kernels.tensor_shim import (
    _run_compiled,
    current_stream_arg,
    ptr_arg,
)
from aiter.ops.flydsl.kernels.uniq_comm.combine_routed import build_routed_combine
from aiter.ops.flydsl.kernels.uniq_comm.quant_preshuffle import build_quant_preshuffle
from aiter.ops.flydsl.kernels.uniq_comm.reduce_scatter_rendezvous_tdm import (
    build_reduce_scatter_rendezvous,
)
from aiter.ops.flydsl.kernels.uniq_comm.route_pack import build_route_pack
from aiter.ops.flydsl.kernels.uniq_comm.route_preshuffle import build_route_preshuffle
from aiter.ops.flydsl.kernels.uniq_comm.shared_dispatch import build_shared128_fused
from aiter.ops.flydsl.moe_common import GateMode
from aiter.ops.flydsl.uniq_grouped_gemm_mxfp4 import flydsl_grouped_gemm_a8w4_masked
from aiter.ops.flydsl.uniq_sdma import SdmaContext, prepare_sdma


@dataclass(frozen=True)
class UniqueCommTuning:
    # The only retained comparison selects one or two receive-route launches.
    route_single_launch: bool = True


DEFAULT_TUNING = UniqueCommTuning()


def supports_unique_comm(recipe, geometry):
    c = recipe.compute
    return (
        (
            geometry.world_size,
            geometry.experts,
            geometry.topk,
            geometry.model_dim,
            geometry.inter_dim,
            geometry.max_tokens_per_rank,
            geometry.shared_experts_per_rank,
        )
        == (4, 260, 9, 7168, 2048, 8192, 1)
        and recipe.dispatch.value == "compact"
        and recipe.combine.value == "fused_scatter"
        and recipe.dispatch_wire == "fp4"
        and recipe.combine_wires == ("bf16",)
        and not recipe.post_expert_norm
        and not recipe.post_expert_norm_zero_centered
        and c.activation == ActivationType.Silu
        and c.gate_mode == GateMode.INTERLEAVE
        and c.quant_type == QuantType.per_1x32
        and c.hidden_pad == c.intermediate_pad == 0
        and c.swiglu_limit == 0
    )


def unique_arena_layout(geometry):
    rows = geometry.world_size * geometry.max_tokens_per_rank
    hidden = geometry.model_dim
    # Keep the accepted arena ABI, including transport-reserved storage.
    return _ArenaLayout.of(
        [
            ("payload", rows * hidden // 2),
            ("scales", rows * hidden // 32),
            ("ids", rows * 8 * 4),
            ("weights", rows * 8 * 4),
            ("partial", rows * hidden * 2),
            ("flags", 3 * geometry.world_size * 8),
            ("sdma_staging", rows * hidden * 2),
            ("sdma_ready", geometry.world_size * 4 * 8),
        ]
    )


def required_unique_vmm(geometry, granularity):
    prepare_sdma(4)
    return _cco_alloc_bytes(unique_arena_layout(geometry).total_bytes, granularity)


class UniqueCommMoE:
    def __init__(self, geometry, communicator, tuning=None):
        g = geometry
        self.tuning = DEFAULT_TUNING if tuning is None else tuning
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.tokens, self.hidden, self.inter = (
            g.max_tokens_per_rank,
            g.model_dim,
            g.inter_dim,
        )
        self.experts, self.route_k = 64, 8
        rows = self.tokens * g.world_size
        # Worst case: all eight routes of all origins arrive here. Each expert
        # prefix is padded to M256; allocation capacity is not the live extent.
        self.capacity = ((rows * self.route_k + self.experts * 255 + 255) // 256) * 256
        layout = unique_arena_layout(g)
        self.arena = SymmetricArena(communicator, layout)
        self.arena.zero("flags")
        self.arena.zero("sdma_ready")
        self._sdma = SdmaContext.acquire(
            communicator, self.device, g.world_size, g.rank, 4
        )
        self.recv_q = self._view("payload", (rows, self.hidden // 2), torch.uint8)
        self.recv_s = self._view("scales", (rows, self.hidden // 32), torch.uint8)
        self.recv_ids = self._view("ids", (rows, self.route_k), torch.int32)
        self.recv_weights = self._view("weights", (rows, self.route_k), torch.float32)
        self.partial = self._view(
            "partial", (g.world_size, self.tokens, self.hidden), torch.bfloat16
        )
        first = g.rank * self.tokens
        self.q = self.recv_q[first : first + self.tokens]
        self.qs = self.recv_s[first : first + self.tokens]
        self._replay_chains = []
        for name in ("counts", "starts", "ends", "cursors"):
            setattr(self, name, self._empty((self.experts,), torch.int32))
        self.routes = self._empty((rows, self.route_k), torch.int32)
        self.inverse = self._empty((self.capacity,), torch.int32)
        self.row_weights = self._empty((self.capacity, 2), torch.int32)
        for suffix, m in (("", self.capacity), ("shared_", self.tokens)):
            for stage, k in ((1, self.hidden), (2, self.inter)):
                setattr(
                    self, f"{suffix}a{stage}", self._empty((1, m, k // 2), torch.uint8)
                )
                setattr(
                    self,
                    f"{suffix}s{stage}",
                    self._empty((1, m // 8, k // 32 * 8), torch.uint8),
                )
            if not suffix:
                self.grouped = self._empty(
                    (1, self.capacity, self.hidden), torch.bfloat16
                )
        self.shared_out = self._empty((1, self.tokens, self.hidden), torch.bfloat16)
        self.shared_ends = torch.full(
            (1,), self.tokens, dtype=torch.int32, device=self.device
        )
        self.output = self._empty((self.tokens, self.hidden), torch.bfloat16)
        cu_count = torch.cuda.get_device_properties(self.device).multi_processor_count
        if cu_count != 256:
            raise ValueError(
                f"The accepted cooperative profile requires 256 CUs, got {cu_count}"
            )
        self.kernels = {
            "shared_dispatch": build_shared128_fused(
                rank=g.rank,
                world=g.world_size,
                tokens=self.tokens,
                hidden=self.hidden,
                inter=self.inter,
                experts=self.experts,
                route_k=self.route_k,
                offsets=layout.offsets,
            ),
            "reduce_scatter": build_reduce_scatter_rendezvous(
                rank=g.rank,
                world=g.world_size,
                tokens=self.tokens,
                hidden=self.hidden,
                route_k=self.route_k,
                partial_offset=layout.offsets["partial"],
                flag_offset=layout.offsets["flags"],
                source_rows=self.capacity,
            ),
            "combine": build_routed_combine(
                world=g.world_size,
                tokens=self.tokens,
                hidden=self.hidden,
                experts=self.experts,
                route_k=self.route_k,
            ),
        }
        self.counters = torch.zeros(
            self.kernels["reduce_scatter"].completion_state_entries,
            dtype=torch.int64,
            device=self.device,
        )
        self.fused_dispatch_state = torch.zeros(
            2, dtype=torch.int64, device=self.device
        )
        # Quant resets exactly the first 16 int64 chunk counters. The following
        # 64 reserved words and the independent, monotonic SDMA epoch are kept.
        self.dispatch_ready_storage = torch.zeros(
            80, dtype=torch.int64, device=self.device
        )
        self.quant_pack = build_quant_preshuffle(tokens=self.tokens, hidden=self.hidden)
        self.route_single = self.route_fused = None
        dimensions = {
            "rank": g.rank,
            "world": g.world_size,
            "tokens": self.tokens,
            "hidden": self.hidden,
            "experts": self.experts,
            "route_k": self.route_k,
            "capacity": self.capacity,
        }
        if self.tuning.route_single_launch:
            self.route_single = build_route_pack(**dimensions)
            placeholder = flyc.from_c_void_p(fx.Uint8, 0)
            with CompilationContext.compile_hints(self.route_single["compile_hints"]):
                handle = flyc.compile(
                    self.route_single["run"], *([placeholder] * 17), fx.Stream(None)
                )
            resident_limit = handle.max_blocks_per_cu() * cu_count
            if self.route_single["workers"] > resident_limit:
                raise ValueError(
                    f"Route+pack grid {self.route_single['workers']} exceeds residency {resident_limit}"
                )
            self.route_buckets = self._empty(
                (self.route_single["bucket_entries"],), torch.int32
            )
            self.route_histogram = self._empty(
                (self.route_single["histogram_entries"],), torch.int32
            )
            self.route_prefix = self._empty(
                (self.route_single["prefix_entries"],), torch.int32
            )
            # Tickets toggle on serial eager/graph replays, never per-step reset.
            self.route_state = torch.zeros(
                self.route_single["state_entries"],
                dtype=torch.int32,
                device=self.device,
            )
        else:
            self.route_fused = build_route_preshuffle(**dimensions)
            self.route_buckets = self._empty(
                (self.route_fused["bucket_entries"],), torch.int32
            )
            self.route_histogram = self._empty(
                (self.route_fused["chunks"], self.experts), torch.int32
            )
        self._weight_views = self._weight_key = None
        logger.info(
            "unique-comm: S292/D268 C512/M64, shared=128 WG dispatch=128 WG; "
            "reset16; route_single_launch=%s; SR02 scatter-ready fused",
            self.route_single is not None,
        )

    def _empty(self, shape, dtype):
        return torch.empty(shape, dtype=dtype, device=self.device)

    def _view(self, region, shape, dtype):
        return _from_gpu_ptr(self.arena.local_ptr(region), shape, dtype)

    def _weights(self, w1, w2, s1, s2):
        key = tuple(
            (w.data_ptr(), tuple(w.shape), tuple(w.stride()), w.dtype, w.device)
            for w in (w1, w2, s1, s2)
        )
        if key != self._weight_key:
            values = []
            for value in (w1, w2, s1, s2):
                raw = value.view(torch.uint8)
                per_expert = raw.numel() // 65
                flat = raw.reshape(-1)
                values.append((flat[: 64 * per_expert], flat[64 * per_expert :]))
            self._weight_views = values
            self._weight_key = key
        return self._weight_views

    def _gemm(self, stage, weights):
        a, sa = (self.a1, self.s1) if stage == 1 else (self.a2, self.s2)
        # Frozen routed APRE M256/N256/K256, 2x2 waves, b4, CM4/CN4,
        # workers256, WPT2. GEMM2 applies the routed weight before BF16 output.
        flydsl_grouped_gemm_a8w4_masked(
            self.a2 if stage == 1 else self.grouped,
            a,
            weights[0 if stage == 1 else 1][0],
            sa,
            weights[2 if stage == 1 else 3][0],
            self.ends,
            contiguous_m=self.capacity,
            N=2 * self.inter if stage == 1 else self.hidden,
            K=self.hidden if stage == 1 else self.inter,
            stage1_act=int(stage == 1),
            quant_scale=self.s2,
            ep_row_map=self.row_weights if stage == 2 else None,
        )

    def _quantize(self, x):
        _run_compiled(
            self.quant_pack,
            ptr_arg(x),
            ptr_arg(self.q),
            ptr_arg(self.qs),
            ptr_arg(self.shared_a1),
            ptr_arg(self.shared_s1),
            ptr_arg(self.dispatch_ready_storage),
            current_stream_arg(),
        )

    def forward(self, x, weights, ids, *, w1, w2, w1_scale, w2_scale):
        if x.shape != (self.tokens, self.hidden):
            raise ValueError("unique-comm requires the fixed T8192/H7168 profile")
        w = self._weights(w1, w2, w1_scale, w2_scale)
        self._quantize(x)
        self._shared_dispatch_inputs(ids, weights, w)
        self._route_inputs()
        self._gemm(1, w)
        self._gemm(2, w)
        self._reduce_and_scatter()
        self._final_combine(ids)
        return self.output

    def _shared_dispatch_inputs(self, ids, weights, w):
        """Quant and this complete fused stage share the caller's unmasked queue."""
        arguments = (
            # Scale words are recast to Int32 inside the copied GEMM body.
            # Keep their natural alignment in PointerJitArg instead of erasing
            # it through the default byte-pointer ABI.
            ptr_arg(self.shared_a1),
            ptr_arg(self.shared_s1, fx.Int32),
            ptr_arg(w[0][1]),
            ptr_arg(w[2][1], fx.Int32),
            ptr_arg(self.shared_a2),
            ptr_arg(self.shared_s2, fx.Int32),
            ptr_arg(w[1][1]),
            ptr_arg(w[3][1], fx.Int32),
            ptr_arg(self.shared_out, fx.BFloat16),
            ptr_arg(self.shared_ends, fx.Int32),
            ptr_arg(self.q),
            ptr_arg(self.qs),
            ptr_arg(ids, fx.Int32),
            ptr_arg(weights, fx.Float32),
            self.arena.handle,
            ptr_arg(self.counters, fx.Int64),
            ptr_arg(self.fused_dispatch_state, fx.Int64),
            ptr_arg(self.dispatch_ready_storage, fx.Int64),
            self._sdma.dev_comm.ptr,
            ptr_arg(self._sdma.epoch, fx.Int64),
            current_stream_arg(),
        )
        _run_compiled(self.kernels["shared_dispatch"], *arguments)

    def capture_independent_layer(
        self,
        x,
        weights,
        ids,
        *,
        w1,
        w2,
        w1_scale,
        w2_scale,
        input_transform=None,
        output_transform=None,
    ):
        """Capture four ordered stages; native replay submits one actual queue."""
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Stage capture must run outside another graph")
        w = self._weights(w1, w2, w1_scale, w2_scale)
        main = torch.cuda.Stream(device=self.device)
        main.wait_stream(torch.cuda.current_stream(self.device))
        graphs = [torch.cuda.CUDAGraph() for _ in range(4)]
        with torch.cuda.graph(graphs[0], stream=main):
            normalized = x if input_transform is None else input_transform(x)
            self._quantize(normalized)
        with torch.cuda.graph(graphs[1], stream=main):
            self._shared_dispatch_inputs(ids, weights, w)
        with torch.cuda.graph(graphs[2], stream=main):
            self._route_inputs()
            self._gemm(1, w)
            self._gemm(2, w)
            self._reduce_and_scatter()
        with torch.cuda.graph(graphs[3], stream=main):
            self._final_combine(ids)
            output = (
                self.output
                if output_transform is None
                else output_transform(x, self.output)
            )
        return {
            "graphs": graphs,
            "capture_stream": main,
            "input": x,
            "normalized": normalized,
            "output": output,
            "weights": w,
            "fused_shared_dispatch": True,
        }

    def make_independent_replay(self, layers):
        from aiter.ops.flydsl.uniq_native import NativeFusedReplayChain

        replay = NativeFusedReplayChain(torch.cuda.current_stream(self.device), layers)
        self._replay_chains.append(replay)
        return replay

    def _reduce_and_scatter(self):
        _run_compiled(
            self.kernels["reduce_scatter"],
            ptr_arg(self.grouped),
            ptr_arg(self.routes),
            self.arena.handle,
            ptr_arg(self.counters),
            self._sdma.dev_comm.ptr,
            ptr_arg(self._sdma.epoch),
            current_stream_arg(),
        )

    def _final_combine(self, ids):
        _run_compiled(
            self.kernels["combine"],
            ptr_arg(self.partial),
            ptr_arg(self.shared_out),
            ptr_arg(self.output),
            ptr_arg(self.counters),
            ptr_arg(ids),
            current_stream_arg(),
        )

    def _route_inputs(self):
        if self.route_single is not None:
            with CompilationContext.compile_hints(self.route_single["compile_hints"]):
                _run_compiled(
                    self.route_single["run"],
                    ptr_arg(self.recv_ids),
                    ptr_arg(self.recv_q),
                    ptr_arg(self.recv_s),
                    ptr_arg(self.recv_weights),
                    ptr_arg(self.route_buckets),
                    ptr_arg(self.route_histogram),
                    ptr_arg(self.route_prefix),
                    ptr_arg(self.counts),
                    ptr_arg(self.starts),
                    ptr_arg(self.ends),
                    ptr_arg(self.cursors),
                    ptr_arg(self.routes),
                    ptr_arg(self.inverse),
                    ptr_arg(self.row_weights),
                    ptr_arg(self.a1),
                    ptr_arg(self.s1),
                    ptr_arg(self.route_state),
                    current_stream_arg(),
                )
        elif self.route_fused is not None:
            _run_compiled(
                self.route_fused["bucket"],
                ptr_arg(self.recv_ids),
                ptr_arg(self.routes),
                ptr_arg(self.inverse),
                ptr_arg(self.route_buckets),
                ptr_arg(self.route_histogram),
                current_stream_arg(),
            )
            _run_compiled(
                self.route_fused["pack"],
                ptr_arg(self.recv_q),
                ptr_arg(self.recv_s),
                ptr_arg(self.recv_weights),
                ptr_arg(self.route_buckets),
                ptr_arg(self.route_histogram),
                ptr_arg(self.counts),
                ptr_arg(self.starts),
                ptr_arg(self.ends),
                ptr_arg(self.cursors),
                ptr_arg(self.routes),
                ptr_arg(self.inverse),
                ptr_arg(self.row_weights),
                ptr_arg(self.a1),
                ptr_arg(self.s1),
                current_stream_arg(),
            )

    def close(self):
        # The owner synchronizes outstanding graphs before releasing the op.
        for replay in self._replay_chains:
            replay.close()
        self._replay_chains.clear()
        self._sdma.close()
        self.arena.close()
