# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""EP4 token/peer-deduplicated dispatch with a local shared expert.

The EP4 T>=4096 profiles quantize before dispatch, pack received routes,
and reduce routed BF16 results before one partial per token/rank is returned.
H7168/I2048 fuses shared GEMM1/GEMM2 with SDMA dispatch; H5120/I2304 uses
224 shared workgroups and 32 SDMA dispatch workgroups for T>=4096. Its shared
schedule selects row handoff or a global stage barrier for the token scale.
Routed weights are applied inside GEMM2. Other profiles use the existing
MegaMoE implementation.
"""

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
from aiter.ops.flydsl.kernels.uniq_comm.shared_dispatch import build_shared128_fused
from aiter.ops.flydsl.moe_common import GateMode
from aiter.ops.flydsl.uniq_grouped_gemm_mxfp4 import flydsl_grouped_gemm_a8w4_masked
from aiter.ops.flydsl.uniq_sdma import SdmaContext, prepare_sdma


def supports_unique_comm(recipe, geometry):
    c = recipe.compute
    return (
        (
            geometry.world_size,
            geometry.experts,
            geometry.topk,
            geometry.model_dim,
            geometry.inter_dim,
            geometry.shared_experts_per_rank,
        )
        in ((4, 260, 9, 7168, 2048, 1), (4, 388, 7, 5120, 2304, 1))
        and geometry.max_tokens_per_rank >= 4096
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


def _uses_lossless_scatter(geometry):
    return (
        geometry.max_tokens_per_rank >= 4096
        # H7168/T8192 retains raw BF16: its standalone MoE replay
        # is faster with the original scatter/combine data path.
        and not (geometry.model_dim == 7168 and geometry.max_tokens_per_rank == 8192)
        and (
            geometry.world_size, geometry.model_dim, geometry.inter_dim,
            geometry.experts, geometry.topk, geometry.shared_experts_per_rank,
        ) in ((4, 5120, 2304, 388, 7, 1), (4, 7168, 2048, 260, 9, 1))
    )


def unique_arena_layout(geometry):
    rows = geometry.world_size * geometry.max_tokens_per_rank
    hidden = geometry.model_dim
    route_k = geometry.topk - geometry.shared_experts_per_rank
    regions = [
        ("payload", rows * hidden // 2), ("scales", rows * hidden // 32),
        ("ids", rows * route_k * 4), ("weights", rows * route_k * 4),
        ("partial", rows * hidden * 2), ("flags", 3 * geometry.world_size * 8),
        ("sdma_staging", rows * hidden * 2),
        ("sdma_ready", geometry.world_size * 4 * 8),
    ]
    if _uses_lossless_scatter(geometry):
        # Existing wire slots retain their size and offsets. Only the per-row
        # exact-code metadata is added (128 bytes per token/source rank).
        regions.append(("codec_metadata", rows * 128))
    return _ArenaLayout.of(regions)


def required_unique_vmm(geometry, granularity):
    prepare_sdma(4)
    return _cco_alloc_bytes(unique_arena_layout(geometry).total_bytes, granularity)


class UniqueCommMoE:
    def __init__(self, geometry, communicator):
        g = geometry
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.tokens, self.hidden, self.inter = (
            g.max_tokens_per_rank,
            g.model_dim,
            g.inter_dim,
        )
        self.experts = g.experts // g.world_size - g.shared_experts_per_rank
        self.route_k = g.topk - g.shared_experts_per_rank
        self.shared_tokens = (self.tokens + 255) // 256 * 256
        rows = self.tokens * g.world_size
        # Worst case: all eight routes of all origins arrive here. Each expert
        # prefix is padded to M256; allocation capacity is not the live extent.
        self.capacity = ((rows * self.route_k + self.experts * 255 + 255) // 256) * 256
        self.lossless_scatter = _uses_lossless_scatter(g)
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
        if self.lossless_scatter:
            self.scatter_wire = self._view(
                "sdma_staging", (g.world_size, self.tokens, self.hidden), torch.bfloat16
            )
            self.scatter_metadata = self._view(
                "codec_metadata", (g.world_size, self.tokens, 32), torch.int32
            )
        first = g.rank * self.tokens
        self.q = self.recv_q[first : first + self.tokens]
        self.qs = self.recv_s[first : first + self.tokens]
        for name in ("counts", "starts", "ends", "cursors"):
            setattr(self, name, self._empty((self.experts,), torch.int32))
        self.routes = self._empty((rows, self.route_k), torch.int32)
        self.inverse = self._empty((self.capacity,), torch.int32)
        self.row_weights = self._empty((self.capacity, 2), torch.int32)
        for suffix, m in (("", self.capacity), ("shared_", self.shared_tokens)):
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
        self.shared_out = self._empty(
            (1, self.shared_tokens, self.hidden), torch.bfloat16
        )
        self.shared_compute_type = "a4w4"
        self.fuse_dispatch_shared = True
        self._shared_weights = None
        self._shared_native_weights = None
        self._shared_done = None
        self._shared_resident_capacity = None
        self._shared_kernel_config = {
            "rank": g.rank,
            "world": g.world_size,
            "tokens": self.tokens,
            "hidden": self.hidden,
            "inter": self.inter,
            "experts": self.experts,
            "route_k": self.route_k,
            "offsets": layout.offsets,
        }
        self.shared_ends = torch.full(
            (1,), self.shared_tokens, dtype=torch.int32, device=self.device
        )
        self.output = self._empty((self.tokens, self.hidden), torch.bfloat16)
        cu_count = torch.cuda.get_device_properties(self.device).multi_processor_count
        if cu_count != 256:
            raise ValueError(
                f"The accepted cooperative profile requires 256 CUs, got {cu_count}"
            )
        reduce_factory = build_reduce_scatter_rendezvous
        combine_factory = build_routed_combine
        scatter_options = {}
        combine_options = {}
        if self.lossless_scatter:
            from aiter.ops.flydsl.kernels.uniq_comm.reduce_scatter_lossless_tdm import (
                build_reduce_scatter_rendezvous as build_lossless_scatter,
            )
            from aiter.ops.flydsl.kernels.uniq_comm.combine_lossless_scatter import (
                build_routed_combine as build_lossless_combine,
            )
            reduce_factory = build_lossless_scatter
            combine_factory = build_lossless_combine
            scatter_options = {
                "staging_offset": layout.offsets["sdma_staging"],
                "metadata_offset": layout.offsets["codec_metadata"],
                "tile_m": 4,
                "h_waves": 2,
                "group_parts": 2,
                "cohort_size": 64,
            }
            combine_options = {"local_rank": g.rank}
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
            "reduce_scatter": reduce_factory(
                rank=g.rank,
                world=g.world_size,
                tokens=self.tokens,
                hidden=self.hidden,
                route_k=self.route_k,
                partial_offset=layout.offsets["partial"],
                flag_offset=layout.offsets["flags"],
                source_rows=self.capacity,
                **scatter_options,
            ),
            "combine": combine_factory(
                world=g.world_size,
                tokens=self.tokens,
                hidden=self.hidden,
                experts=self.experts,
                route_k=self.route_k,
                **combine_options,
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
        # Quant resets at least 16 int64 ready entries; larger T follows C512.
        # Keep all 64 reserved words and the independent monotonic SDMA epoch.
        self.dispatch_ready_storage = torch.zeros(
            max(16, (self.tokens + 511) // 512) + 64, dtype=torch.int64, device=self.device
        )
        self.quant_pack = build_quant_preshuffle(tokens=self.tokens, hidden=self.hidden)
        dimensions = {
            "rank": g.rank,
            "world": g.world_size,
            "tokens": self.tokens,
            "hidden": self.hidden,
            "experts": self.experts,
            "route_k": self.route_k,
            "capacity": self.capacity,
        }
        self.route = build_route_pack(**dimensions)
        placeholder = flyc.from_c_void_p(fx.Uint8, 0)
        with CompilationContext.compile_hints(self.route["compile_hints"]):
            handle = flyc.compile(
                self.route["run"], *([placeholder] * 17), fx.Stream(None)
            )
        # Only a cooperative launch requires its entire polling grid to be resident.
        if self.route["cooperative"]:
            resident_limit = handle.max_blocks_per_cu() * cu_count
            if self.route["workers"] > resident_limit:
                raise ValueError(
                    f"Route+pack grid {self.route['workers']} exceeds residency {resident_limit}"
                )
        self.route_buckets = self._empty((self.route["bucket_entries"],), torch.int32)
        self.route_histogram = self._empty(
            (self.route["histogram_entries"],), torch.int32
        )
        self.route_prefix = self._empty((self.route["prefix_entries"],), torch.int32)
        # Tickets toggle on serial eager/graph replays, never per-step reset.
        self.route_state = torch.zeros(
            self.route["state_entries"], dtype=torch.int32, device=self.device
        )
        self._weight_views = self._weight_key = None
        logger.info(
            "unique-comm: S292/D268 C512/M64, T=%d padded_shared=%d; "
            "route=%s; SR02 scatter-ready fused",
            self.tokens,
            self.shared_tokens,
            self.route["configuration"],
        )

    def _empty(self, shape, dtype):
        return torch.empty(shape, dtype=dtype, device=self.device)

    def configure_shared_expert(
        self, *, fuse_dispatch=None, compute_type="a4w4", weights=None
    ):
        """Select the shared schedule before eager warmup or graph capture."""
        if compute_type not in ("a4w4", "a8w8"):
            raise ValueError(f"Unsupported shared-expert compute type: {compute_type}")
        if compute_type == "a8w8" and (weights is None or len(weights) != 4):
            raise ValueError("a8w8 requires row-major FP8 w1/w2 and E8M0 scales")
        native_profile = (
            compute_type == "a8w8"
            and (self.hidden, self.inter, self.experts, self.route_k)
            == (5120, 2304, 96, 6)
        )
        native_fusion = native_profile and self.tokens >= 4096
        if fuse_dispatch is None:
            fuse_dispatch = native_fusion or not native_profile
        unchanged_default = (
            self.shared_compute_type == "a4w4" and self.fuse_dispatch_shared
        )
        self.shared_compute_type = compute_type
        self.fuse_dispatch_shared = bool(fuse_dispatch)
        self._shared_weights = weights
        self._shared_native_weights = None
        self._shared_done = None
        self._shared_resident_capacity = None
        if compute_type == "a4w4" and fuse_dispatch:
            if not unchanged_default:
                self.kernels["shared_dispatch"] = build_shared128_fused(
                    **self._shared_kernel_config
                )
            return
        shared_builder = build_shared128_fused
        if compute_type == "a8w8":
            from aiter.ops.flydsl.kernels.uniq_comm.shared_mxfp8 import (
                build_shared8_fused,
                build_shared_fp8_quant,
            )

            for stage, k in ((1, self.hidden), (2, self.inter)):
                setattr(
                    self,
                    f"shared_fp8_a{stage}",
                    self._empty((1, self.shared_tokens, k), torch.uint8),
                )
                setattr(
                    self,
                    f"shared_fp8_s{stage}",
                    self._empty((1, self.shared_tokens, k // 32), torch.uint8),
                )
            self.shared_fp8_quant = build_shared_fp8_quant(
                tokens=self.tokens, hidden=self.hidden
            )
            if self.hidden == 5120:
                from aiter.ops.flydsl.kernels.uniq_comm.quant_dual_mxfp import build_quant_dual

                self.quant_dual = build_quant_dual(
                    tokens=self.tokens, hidden=self.hidden,
                    threads=512, tile_h=2560, prefetch=5,
                )
            shared_builder = build_shared8_fused
            if native_profile and (native_fusion or not fuse_dispatch):
                from aiter.ops.shuffle import shuffle_scale_n32k4, shuffle_weight
                from aiter.ops.flydsl.kernels.uniq_comm.shared_mxfp8_gemm import build_shared8_native

                w1, w2, s1, s2 = (value.view(torch.uint8) for value in weights)
                w1 = w1.reshape(2, self.inter // 16, 16, self.hidden).permute(
                    1, 0, 2, 3).contiguous().reshape(2 * self.inter, self.hidden)
                s1 = s1.reshape(2, self.inter // 16, 16, self.hidden // 32).permute(
                    1, 0, 2, 3).contiguous().reshape(2 * self.inter, self.hidden // 32)
                self._shared_native_weights = (
                    shuffle_weight(w1, layout=(16, 16)),
                    shuffle_weight(w2.reshape(self.hidden, self.inter), layout=(16, 16)),
                    shuffle_scale_n32k4(s1, experts_cnt=1),
                    shuffle_scale_n32k4(s2.reshape(self.hidden, self.inter // 32), experts_cnt=1),
                )
                if native_fusion and fuse_dispatch:
                    from aiter.ops.flydsl.kernels.uniq_comm.shared8_dispatch_optimized import (
                        build_shared8_dispatch_optimized,
                    )

                    shared_builder = build_shared8_dispatch_optimized
                else:
                    shared_builder = build_shared8_native
        if fuse_dispatch:
            self.kernels["shared_dispatch"] = shared_builder(
                **self._shared_kernel_config
            )
            if native_fusion:
                kernel = self.kernels["shared_dispatch"]
                self._shared_done = torch.zeros(
                    kernel.fused_info["shared_done_entries"],
                    dtype=torch.int64,
                    device=self.device,
                )
                self._shared_resident_capacity = self._check_shared_residency(kernel)
                logger.info(
                    "unique-comm MXFP8 shared: 224 shared + 32 dispatch WG, "
                    "T=%d, stage_order=%s, one launch, resident_capacity=%d",
                    self.tokens,
                    kernel.fused_info["stage_order"],
                    self._shared_resident_capacity,
                )
        else:
            self.kernels["dispatch"] = build_shared128_fused(
                **self._shared_kernel_config, role_mask=2
            )
            self.kernels["shared"] = shared_builder(
                **self._shared_kernel_config, role_mask=1
            )

    def _check_shared_residency(self, kernel):
        """Compile typed nulls without launching before cooperative row waits."""
        p8 = flyc.from_c_void_p(fx.Uint8, 0)
        p32 = flyc.from_c_void_p(fx.Int32, 0)
        p64 = flyc.from_c_void_p(fx.Int64, 0)
        pf = flyc.from_c_void_p(fx.Float32, 0)
        pb = flyc.from_c_void_p(fx.BFloat16, 0)
        arguments = (
            p8, p32, p8, p32, p8, p32, p8, p32, pb, p32,
            p8, p8, p32, pf, 0, p64, p64, p64, 0, p64, p64, fx.Stream(None),
        )
        with CompilationContext.compile_hints(kernel.compile_hints):
            handle = flyc.compile(kernel, *arguments)
        capacity = handle.max_blocks_per_cu() * torch.cuda.get_device_properties(
            self.device
        ).multi_processor_count
        if capacity < kernel.fused_info["full_grid_wg"]:
            raise ValueError(
                f"Shared/dispatch grid {kernel.fused_info['full_grid_wg']} "
                f"exceeds residency {capacity}"
            )
        return capacity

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
                per_expert = raw.numel() // (self.experts + 1)
                flat = raw.reshape(-1)
                split = self.experts * per_expert
                values.append((flat[:split], flat[split:]))
            self._weight_views = values
            self._weight_key = key
        return self._weight_views

    def _gemm(self, stage, weights):
        a, sa = (self.a1, self.s1) if stage == 1 else (self.a2, self.s2)
        # Count-aware routed APRE tiles preserve canonical ends and scales.
        # GEMM2 applies the routed weight before its valid-row BF16 stores.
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
            expert_counts=self.counts,
            tokens_per_rank=self.tokens,
        )

    def _quantize(self, x):
        if self.shared_compute_type == "a8w8" and self.hidden == 5120:
            _run_compiled(
                self.quant_dual, ptr_arg(x, fx.BFloat16),
                ptr_arg(self.q), ptr_arg(self.qs),
                ptr_arg(self.shared_fp8_a1), ptr_arg(self.shared_fp8_s1),
                ptr_arg(self.dispatch_ready_storage), current_stream_arg(),
            )
            return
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
        if self.shared_compute_type == "a8w8":
            _run_compiled(
                self.shared_fp8_quant,
                ptr_arg(x, fx.BFloat16),
                ptr_arg(self.shared_fp8_a1),
                ptr_arg(self.shared_fp8_s1),
                current_stream_arg(),
            )

    def forward(self, x, weights, ids, *, w1, w2, w1_scale, w2_scale):
        if x.shape != (self.tokens, self.hidden):
            raise ValueError(
                f"unique-comm requires input shape {(self.tokens, self.hidden)}"
            )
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
        a1, s1, a2, s2 = self.shared_a1, self.shared_s1, self.shared_a2, self.shared_s2
        sw1, sw2, ss1, ss2 = (value[1] for value in w)
        if self.shared_compute_type == "a8w8":
            a1, s1, a2, s2 = (
                self.shared_fp8_a1,
                self.shared_fp8_s1,
                self.shared_fp8_a2,
                self.shared_fp8_s2,
            )
            sw1, sw2, ss1, ss2 = self._shared_weights
            if self._shared_native_weights is not None:
                sw1, sw2, ss1, ss2 = self._shared_native_weights
        arguments = (
            # Scale words are recast to Int32 inside the copied GEMM body.
            # Keep their natural alignment in PointerJitArg instead of erasing
            # it through the default byte-pointer ABI.
            ptr_arg(a1),
            ptr_arg(s1, fx.Int32),
            ptr_arg(sw1),
            ptr_arg(ss1, fx.Int32),
            ptr_arg(a2),
            ptr_arg(s2, fx.Int32),
            ptr_arg(sw2),
            ptr_arg(ss2, fx.Int32),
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
        if self.fuse_dispatch_shared:
            if self._shared_done is not None:
                # Independent monotonic completion; quant only resets dispatch
                # ready. Resolve the stream on every eager/capture invocation.
                arguments = (
                    *arguments[:-1], ptr_arg(self._shared_done, fx.Int64), arguments[-1]
                )
            _run_compiled(self.kernels["shared_dispatch"], *arguments)
        else:
            _run_compiled(self.kernels["dispatch"], *arguments)
            _run_compiled(self.kernels["shared"], *arguments)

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
        if self.lossless_scatter:
            inputs = (ptr_arg(self.scatter_wire), ptr_arg(self.scatter_metadata))
        else:
            inputs = (ptr_arg(self.partial),)
        _run_compiled(
            self.kernels["combine"], *inputs,
            ptr_arg(self.shared_out), ptr_arg(self.output),
            ptr_arg(self.counters), ptr_arg(ids), current_stream_arg(),
        )

    def _route_inputs(self):
        with CompilationContext.compile_hints(self.route["compile_hints"]):
            _run_compiled(
                self.route["run"],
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

    def close(self):
        self._sdma.close()
        self.arena.close()
