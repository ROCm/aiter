# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""EP4 token/peer-deduplicated dispatch with a local shared expert.

The EP4 T>=4096 profiles quantize before dispatch, pack received routes,
and reduce routed BF16 results before one partial per token/rank is returned.
H7168/I2048 fuses shared GEMM1/GEMM2 with SDMA dispatch; H5120/I2304 uses
224 shared workgroups and 32 SDMA dispatch workgroups for T>=4096. Its shared
schedule selects row handoff or a global stage barrier for the token scale.
Routed weights are applied inside GEMM2. Other profiles use the existing
MegaMoE implementation. Set AITER_MEGA_FOUR_STAGE=0 before constructing the
operator to use the existing path for all profiles; the default is enabled.
"""

import os

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from .uniq_compile import prewarm_compiled_runtime, prewarm_native_cluster_fallbacks
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.utils import env

from aiter import ActivationType, QuantType, logger
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.arena import (
    SymmetricArena,
    _ArenaLayout,
    _cco_alloc_bytes,
)
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.types import _from_gpu_ptr
from aiter.ops.flydsl.kernels.tensor_shim import (
    _run_compiled,
    _compile_and_keep,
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
from aiter.ops.flydsl.uniq_execution import (
    ExecutionExtent, ExecutionConfiguration, EXECUTION_BUCKETS, ROUTED_GEMM_BUCKETS,
)


def supports_unique_comm(recipe, geometry):
    if os.environ.get("AITER_MEGA_FOUR_STAGE", "1") == "0":
        return False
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
        and not getattr(recipe, "post_expert_norm", False)
        and not getattr(recipe, "post_expert_norm_zero_centered", False)
        and c.activation == ActivationType.Silu
        and c.gate_mode == GateMode.INTERLEAVE
        and c.quant_type == QuantType.per_1x32
        and c.hidden_pad == c.intermediate_pad == 0
        and c.swiglu_limit == 0
    )


def _uses_lossless_scatter(geometry, tokens=None):
    tokens = geometry.max_tokens_per_rank if tokens is None else tokens
    return (
        geometry.max_tokens_per_rank >= 4096
        # H7168/T8192 retains raw BF16: its standalone MoE replay
        # is faster with the original scatter/combine data path.
        and not (geometry.model_dim == 7168 and tokens == 8192)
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
    if _uses_lossless_scatter(geometry, 4096):
        # Existing wire slots retain their size and offsets. Only the per-row
        # exact-code metadata is added (128 bytes per token/source rank).
        regions.append(("codec_metadata", rows * 128))
    return _ArenaLayout.of(regions)


def required_unique_vmm(geometry, granularity):
    # Select the retained physical placement before MORI snapshots context.
    middle_native = geometry.model_dim == 5120 and 8192 < geometry.max_tokens_per_rank < 16384
    os.environ["UNIQ_SDMA_ENGINE_POLICY"] = "4" if middle_native else "3"
    prepare_sdma(4)
    return _cco_alloc_bytes(unique_arena_layout(geometry).total_bytes, granularity)


class UniqueCommMoE:
    def __init__(self, geometry, communicator, *, routed_only=False, swiglu_limit=0.0):
        g = geometry
        self.geometry = g
        self.routed_only = bool(routed_only)
        self.swiglu_limit = float(swiglu_limit)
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
        if _uses_lossless_scatter(g, 4096):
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
        # Private completion banks are preallocated once. A protocol whose
        # participant count changes must never inherit another graph's ticket.
        self._shared_bank_rows = max(1, (self.shared_tokens + 511) // 512)
        shared_banks = 4 * 3 * (self._shared_bank_rows + 1)
        self._shared_done_storage = torch.zeros(
            (shared_banks, self._shared_bank_rows), dtype=torch.int64, device=self.device)
        self._shared_done_banks = {}
        self._route_state_storage = torch.zeros((16, 839), dtype=torch.int32, device=self.device)
        self._route_state_banks = {}
        self._shared_kernel_config = {
            "rank": g.rank,
            "world": g.world_size,
            "tokens": self.tokens,
            "token_capacity": self.tokens,
            "hidden": self.hidden,
            "inter": self.inter,
            "experts": self.experts,
            "route_k": self.route_k,
            "offsets": layout.offsets,
        }
        self._shared_end_values = torch.arange(
            256, self.shared_tokens + 1, 256, dtype=torch.int32, device=self.device)
        self.shared_ends = self._shared_end_values[-1:]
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
                token_capacity=self.tokens,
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
                token_capacity=self.tokens, reset_completion=True,
                **scatter_options,
            ),
            "combine": combine_factory(
                world=g.world_size,
                tokens=self.tokens,
                hidden=self.hidden,
                experts=self.experts,
                route_k=self.route_k,
                token_capacity=self.tokens,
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
            "token_capacity": self.tokens,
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
        self.route_state = self._route_completion_view(self.route)
        self._weight_views = self._weight_key = None
        self._routed_prewarmed = False
        self._plans = {}
        self._execution_components = {}
        self._active_plan = None
        self._remember_default_plan()
        logger.info(
            "unique-comm: S292/D268 C512/M64, T=%d padded_shared=%d; "
            "route=%s; SR02 scatter-ready fused",
            self.tokens,
            self.shared_tokens,
            self.route["configuration"],
        )

    def _route_completion_view(self, route):
        key = (route["backend"], route["workers"])
        if key not in self._route_state_banks:
            index = len(self._route_state_banks)
            if index >= self._route_state_storage.shape[0]:
                raise ValueError("Route protocol exceeds its preallocated completion banks")
            self._route_state_banks[key] = self._route_state_storage[index]
        return self._route_state_banks[key]

    def _shared_completion_view(self, kernel):
        info = kernel.fused_info
        key = (info["shared_clusters"], info["stage_order"], info["row_groups"])
        if key not in self._shared_done_banks:
            index = len(self._shared_done_banks)
            if index >= self._shared_done_storage.shape[0]:
                raise ValueError("Shared protocol exceeds its preallocated completion banks")
            self._shared_done_banks[key] = self._shared_done_storage[index]
        return self._shared_done_banks[key]

    def _routed_views(self, rows):
        result = {"routed_rows": rows}
        for stage, k in ((1, self.hidden), (2, self.inter)):
            result[f"a{stage}"] = getattr(self, f"a{stage}").reshape(-1)[
                :rows * (k // 2)].view(1, rows, k // 2)
            result[f"s{stage}"] = getattr(self, f"s{stage}").reshape(-1)[
                :rows * (k // 32)].view(1, rows // 8, k // 32 * 8)
        result["grouped"] = self.grouped[:, :rows]
        result["row_weights"] = self.row_weights[:rows]
        return result

    def _remember_default_plan(self):
        extent = ExecutionExtent.of(self.tokens, self.geometry.world_size,
                                    self.geometry.rank, self.tokens)
        plan = {
            "extent": extent, "kernels": dict(self.kernels), "route": self.route,
            "lossless_scatter": self.lossless_scatter,
            "quant_pack": self.quant_pack,
            "quant_dual": getattr(self, "quant_dual", None),
            "shared_fp8_quant": getattr(self, "shared_fp8_quant", None),
            "shared_done": self._shared_done, "shared_ends": self.shared_ends,
            "route_state": self.route_state, "output": self.output,
            **self._routed_views(self.capacity),
        }
        self._default_plan = plan
        # The legacy fixture plan is not a per-request compiler cache.

    def _compile_plan(self, plan):
        """Keep typed-placeholder handles in the exact fast-dispatch cache."""
        p8 = flyc.from_c_void_p(fx.Uint8, 0)
        p32 = flyc.from_c_void_p(fx.Int32, 0)
        p64 = flyc.from_c_void_p(fx.Int64, 0)
        pb = flyc.from_c_void_p(fx.BFloat16, 0)
        pf = flyc.from_c_void_p(fx.Float32, 0)
        stream = fx.Stream(None)
        handles = []

        def keep(kernel, args, hints=None):
            with torch.cuda.device(self.device):
                with CompilationContext.compile_hints(hints or kernel.compile_hints):
                    handle = _compile_and_keep(kernel, *args)
                    prewarm_compiled_runtime(handle)
            if handle is not None:
                kernel._cf = handle
            elif not env.compile.compile_only:
                raise RuntimeError("Four-stage precompile returned no executable handle")
            handles.append(handle)
            return handle

        counts = (0, 0, 0, 0)
        handle = keep(plan["route"]["run"], (*([p8] * 17), *counts, stream),
                      plan["route"]["compile_hints"])
        if handle is not None and plan["route"]["cooperative"]:
            resident = handle.max_blocks_per_cu() * torch.cuda.get_device_properties(
                self.device).multi_processor_count
            if plan["route"]["workers"] > resident:
                raise ValueError("Route execution grid exceeds cooperative residency")
        shared_args = (p8, p32, p8, p32, p8, p32, p8, p32, pb, p32,
                       p8, p8, p32, pf, 0, p64, p64, p64, 0, p64)
        for role in ("shared_dispatch", "dispatch", "shared"):
            kernel = plan["kernels"].get(role)
            if kernel is None:
                continue
            args = shared_args + ((p64,) if plan["native_shared"] and role != "dispatch" else ())
            handle = keep(kernel, (*args, 0, stream))
            if handle is not None and plan["native_shared"] and role != "dispatch":
                resident = handle.max_blocks_per_cu() * torch.cuda.get_device_properties(
                    self.device).multi_processor_count
                if resident < kernel.fused_info["full_grid_wg"]:
                    raise ValueError("Shared/dispatch execution grid exceeds cooperative residency")
        keep(plan["kernels"]["reduce_scatter"], (p8, p8, 0, p8, 0, p8, *counts, stream))
        combine_args = ((p8, p8) if plan["lossless_scatter"] else (p8,))
        keep(plan["kernels"]["combine"], (*combine_args, p8, p8, p8, p8, 0, stream))
        if plan["quant_dual"] is not None:
            mask_args = (p32,) if getattr(self, "_inference_input_mask", False) else ()
            weight_args = (p8,) * 4 if getattr(plan["quant_dual"], "weights_prefetch", False) else ()
            keep(plan["quant_dual"], (pb, p8, p8, p8, p8, p8, *weight_args, *mask_args, 0, stream))
        else:
            keep(plan["quant_pack"], (*([p8] * 6), 0, stream))
        plan["compiled"] = all(handle is not None for handle in handles)

    def _execution_plan(self, extent, *, configuration=None):
        key = configuration or ExecutionConfiguration.for_execution(
            self.tokens, self.hidden, extent.tokens)
        if key.token_capacity != self.tokens or extent.tokens > key.route_tokens:
            raise ValueError("Runtime counts exceed the preselected configuration capacity")
        if key not in self._plans:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Prewarm all four-stage configuration buckets before graph capture")
            g = self.geometry
            # Only the finite bucket representative reaches compiler factories.
            # Counts, logical M, output views and peer-plane limits are runtime.
            profile = key.profile(self.hidden)

            def component(name, bucket, factory):
                cache_key = (name, bucket, key.lossless_scatter)
                if cache_key not in self._execution_components:
                    self._execution_components[cache_key] = factory()
                return self._execution_components[cache_key]

            common = dict(rank=g.rank, world=g.world_size, tokens=profile.common,
                          token_capacity=self.tokens, hidden=self.hidden,
                          experts=self.experts, route_k=self.route_k,
                          runtime_extent=True)
            shared_configuration = dict(common, tokens=profile.shared, inter=self.inter,
                                        offsets=self.arena.layout.offsets)
            native_shared = self.shared_compute_type == "a8w8" and self._shared_native_weights is not None
            shared_builder, shared_options = build_shared128_fused, {}
            if native_shared:
                from aiter.ops.flydsl.kernels.uniq_comm.shared8_dispatch_optimized import (
                    build_shared8_dispatch_optimized,
                )
                shared_builder = build_shared8_dispatch_optimized
                shared_options["swiglu_limit"] = self.swiglu_limit
            elif self.shared_compute_type == "a8w8":
                raise ValueError("Configure native MXFP8 shared weights before preparing four-stage plans")
            kernels = {}
            if self.fuse_dispatch_shared:
                kernels["shared_dispatch"] = component("shared_dispatch", profile.shared,
                    lambda: shared_builder(**shared_configuration, **shared_options))
            else:
                kernels["dispatch"] = component("dispatch", profile.shared,
                    lambda: build_shared128_fused(**shared_configuration, role_mask=2))
                kernels["shared"] = component("shared", profile.shared,
                    lambda: shared_builder(**shared_configuration, role_mask=1, **shared_options))
            route_bound = ExecutionConfiguration.of(self.tokens, self.hidden,
                                                     bucket=profile.common).route_tokens
            route_config = dict(common, tokens=route_bound, profile_tokens=profile.common)
            route = component("route", profile.common,
                lambda: build_route_pack(**route_config, capacity=self.capacity))
            scatter_builder, combine_builder = build_reduce_scatter_rendezvous, build_routed_combine
            scatter_options, combine_options = {}, {}
            if key.lossless_scatter:
                from aiter.ops.flydsl.kernels.uniq_comm.reduce_scatter_lossless_tdm import (
                    build_reduce_scatter_rendezvous as scatter_builder,
                )
                from aiter.ops.flydsl.kernels.uniq_comm.combine_lossless_scatter import (
                    build_routed_combine as combine_builder,
                )
                scatter_options = dict(staging_offset=self.arena.layout.offsets["sdma_staging"],
                                       metadata_offset=self.arena.layout.offsets["codec_metadata"])
                combine_options["local_rank"] = g.rank
            kernels["reduce_scatter"] = component("reduce_scatter", profile.tail, lambda: scatter_builder(
                rank=g.rank, world=g.world_size, tokens=profile.tail,
                token_capacity=self.tokens, runtime_extent=True,
                hidden=self.hidden, route_k=self.route_k, source_rows=self.capacity,
                partial_offset=self.arena.layout.offsets["partial"],
                flag_offset=self.arena.layout.offsets["flags"],
                reset_completion=True, **scatter_options))
            kernels["combine"] = component("combine", profile.tail, lambda: combine_builder(
                world=g.world_size, tokens=profile.tail, token_capacity=self.tokens,
                runtime_extent=True, hidden=self.hidden, experts=self.experts,
                route_k=self.route_k, **combine_options))
            plan = dict(configuration=key, runtime_extent=True, kernels=kernels, route=route,
                        native_shared=native_shared, lossless_scatter=key.lossless_scatter,
                        quant_pack=None, quant_dual=None, shared_fp8_quant=None,
                        route_state=self._route_completion_view(route), warmed=False)
            if self.shared_compute_type == "a8w8":
                from aiter.ops.flydsl.kernels.uniq_comm.quant_dual_mxfp import build_quant_dual
                plan["quant_dual"] = component("quant_dual", profile.common, lambda: build_quant_dual(
                                                       tokens=profile.common, hidden=self.hidden,
                                                      threads=512, tile_h=2560, prefetch=5,
                                                       token_capacity=self.tokens, runtime_extent=True,
                                                       mask_route_k=self.route_k if getattr(self, "_inference_input_mask", False) else None,
                                                       weight_prefetch=1 if getattr(self, "_inference_input_mask", False) and self.tokens == 16384 and profile.common in (4621, 5119) else 0))
            else:
                plan["quant_pack"] = component("quant_pack", profile.common, lambda: build_quant_preshuffle(
                    tokens=profile.common, hidden=self.hidden, token_capacity=self.tokens,
                    runtime_extent=True))
            self._compile_plan(plan)
            self._plans[key] = plan
        template = self._plans[key]
        if not template.get("compiled", False) and not env.compile.compile_only:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Four-stage configuration has no precompiled handles")
            self._compile_plan(template)
        shared_kernel = template["kernels"].get("shared_dispatch", template["kernels"].get("shared"))
        shared_done = None
        if template["native_shared"]:
            info = shared_kernel.fused_info
            row_groups = (extent.shared_rows + info["shared_tile"][0] * info["cluster"][0] - 1) // (
                info["shared_tile"][0] * info["cluster"][0])
            # Participant geometry selects a private state view, never code.
            bank = (info["shared_clusters"], info["stage_order"], row_groups)
            if bank not in self._shared_done_banks:
                index = len(self._shared_done_banks)
                if index >= self._shared_done_storage.shape[0]:
                    raise ValueError("Shared protocol exceeds preallocated completion banks")
                self._shared_done_banks[bank] = self._shared_done_storage[index]
            shared_done = self._shared_done_banks[bank]
        return dict(template, extent=extent, template=template, shared_done=shared_done,
                    shared_ends=self._shared_end_values[
                        extent.shared_rows // 256 - 1:extent.shared_rows // 256],
                    output=self.output[:extent.local_tokens],
                    **self._routed_views(extent.routed_rows(self.experts, self.route_k)))

    def prewarm_execution_plans(self):
        """Prepare finite native handles once, before serving or graph capture."""
        for width in EXECUTION_BUCKETS:
            if width <= self.tokens:
                extent = ExecutionExtent.of(self.tokens, self.geometry.world_size,
                                            self.geometry.rank, width)
                configuration = ExecutionConfiguration.of(self.tokens, self.hidden, bucket=width)
                self._execution_plan(extent, configuration=configuration)

    def _activate_plan(self, plan):
        self._active_plan = plan
        self.kernels, self.route = plan["kernels"], plan["route"]
        self.lossless_scatter = plan["lossless_scatter"]
        self.quant_pack, self.quant_dual = plan["quant_pack"], plan["quant_dual"]
        self.shared_fp8_quant = plan["shared_fp8_quant"]
        self._shared_done, self.shared_ends = plan["shared_done"], plan["shared_ends"]
        self.route_state = plan["route_state"]

    def prepare_execution(self, local_tokens, token_counts=None, *, configuration=None):
        """Prepare a graph's host execution width without reallocating tensors."""
        extent = ExecutionExtent.of(self.tokens, self.geometry.world_size,
                                    self.geometry.rank, local_tokens, token_counts)
        return self._execution_plan(extent, configuration=configuration)

    def prewarm_inference(self, routed_weights):
        """Compile every interval with null pointers during server warmup.

        Shared weights must already be registered. No reduce, dispatch or
        scatter runs here, and the model's routed weights are not written.
        The fast-dispatch caches are exactly those used by forward().
        """
        if len(routed_weights) != 4:
            raise ValueError("Routed weights must be (w1, w2, w1_scale, w2_scale)")
        if not getattr(self, "_native_fallbacks_prewarmed", False):
            self._native_fallbacks_prewarmed = prewarm_native_cluster_fallbacks(self.device)
        if (self._routed_prewarmed and self._plans
                and all(plan.get("compiled", False) for plan in self._plans.values())):
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Precompile four-stage intervals during eager server warmup")
        self.prewarm_execution_plans()
        self._prewarm_routed_gemms(self._weights(*routed_weights))
        if not env.compile.compile_only:
            logger.info("unique-comm inference precompiled intervals: %s; capacity=%d",
                        tuple(b for b in EXECUTION_BUCKETS if b <= self.tokens), self.tokens)

    def _empty(self, shape, dtype):
        return torch.empty(shape, dtype=dtype, device=self.device)

    def configure_shared_expert(
        self, *, fuse_dispatch=None, compute_type="a4w4", weights=None, native_weights=None
    ):
        """Select the shared schedule before eager warmup or graph capture."""
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Configure shared experts during eager warmup before capture")
        self._activate_plan(self._default_plan)
        self._plans.clear()
        self._execution_components.clear()
        self._active_plan = None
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
        if self.swiglu_limit and not (native_fusion and fuse_dispatch):
            raise ValueError("Clamped shared experts require the native MXFP8 fused path")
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
            self._remember_default_plan()
            self.prewarm_execution_plans()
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
                from aiter.ops.flydsl.kernels.uniq_comm.shared_mxfp8_gemm import build_shared8_native

                self._shared_native_weights = (
                    self.prepare_native_shared_weights(weights)
                    if native_weights is None else native_weights
                )
                if native_fusion and fuse_dispatch:
                    from aiter.ops.flydsl.kernels.uniq_comm.shared8_dispatch_optimized import (
                        build_shared8_dispatch_optimized,
                    )

                    shared_builder = build_shared8_dispatch_optimized
                else:
                    shared_builder = build_shared8_native
        if fuse_dispatch:
            shared_options = {"swiglu_limit": self.swiglu_limit} if native_fusion else {}
            self.kernels["shared_dispatch"] = shared_builder(
                **self._shared_kernel_config, **shared_options
            )
            if native_fusion:
                kernel = self.kernels["shared_dispatch"]
                self._shared_done = self._shared_completion_view(kernel)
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
            shared_configuration = dict(self._shared_kernel_config)
            shared_configuration.pop("token_capacity", None)
            self.kernels["shared"] = shared_builder(
                **shared_configuration, role_mask=1
            )
        self._remember_default_plan()
        self.prewarm_execution_plans()

    def prepare_native_shared_weights(self, weights):
        """Pack a layer's row-major MXFP8 weights once, before graph capture."""
        from aiter.ops.shuffle import shuffle_scale_n32k4, shuffle_weight

        w1, w2, s1, s2 = (value.view(torch.uint8) for value in weights)
        w1 = w1.reshape(2, self.inter // 16, 16, self.hidden).permute(
            1, 0, 2, 3).contiguous().reshape(2 * self.inter, self.hidden)
        s1 = s1.reshape(2, self.inter // 16, 16, self.hidden // 32).permute(
            1, 0, 2, 3).contiguous().reshape(2 * self.inter, self.hidden // 32)
        return (
            shuffle_weight(w1, layout=(16, 16)),
            shuffle_weight(w2.reshape(self.hidden, self.inter), layout=(16, 16)),
            shuffle_scale_n32k4(s1, experts_cnt=1),
            shuffle_scale_n32k4(s2.reshape(self.hidden, self.inter // 32), experts_cnt=1),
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
                per_expert = raw.numel() // (self.experts + int(not self.routed_only))
                flat = raw.reshape(-1)
                split = self.experts * per_expert
                values.append((flat[:split], flat[split:]))
            self._weight_views = values
            self._weight_key = key
        return self._weight_views

    def _prewarm_routed_gemms(self, weights):
        """Finite GEMM specializations, no tensor writes or communication."""
        for width in ROUTED_GEMM_BUCKETS:
            if width > self.tokens:
                continue
            for stage in (1, 2):
                flydsl_grouped_gemm_a8w4_masked(
                    self.a2 if stage == 1 else self.grouped,
                    self.a1 if stage == 1 else self.a2,
                    weights[0 if stage == 1 else 1][0],
                    self.s1 if stage == 1 else self.s2,
                    weights[2 if stage == 1 else 3][0], self.ends,
                    contiguous_m=self.capacity,
                    N=2 * self.inter if stage == 1 else self.hidden,
                    K=self.hidden if stage == 1 else self.inter,
                    stage1_act=int(stage == 1), quant_scale=self.s2,
                    ep_row_map=self.row_weights if stage == 2 else None,
                    expert_counts=self.counts, configuration_bucket=width,
                    configuration_capacity=self.tokens,
                    swiglu_limit=self.swiglu_limit, precompile=True)
        self._routed_prewarmed = not env.compile.compile_only

    def _gemm(self, stage, weights):
        plan = self._active_plan or self._default_plan
        a, sa = (plan["a1"], plan["s1"]) if stage == 1 else (plan["a2"], plan["s2"])
        # Count-aware routed APRE tiles preserve canonical ends and scales.
        # GEMM2 applies the routed weight before its valid-row BF16 stores.
        flydsl_grouped_gemm_a8w4_masked(
            plan["a2"] if stage == 1 else plan["grouped"],
            a,
            weights[0 if stage == 1 else 1][0],
            sa,
            weights[2 if stage == 1 else 3][0],
            self.ends,
            contiguous_m=plan["routed_rows"],
            N=2 * self.inter if stage == 1 else self.hidden,
            K=self.hidden if stage == 1 else self.inter,
            stage1_act=int(stage == 1),
            quant_scale=plan["s2"],
            ep_row_map=plan["row_weights"] if stage == 2 else None,
            expert_counts=self.counts,
            configuration_bucket=(plan["configuration"].bucket if plan.get("runtime_extent")
                                  else ExecutionConfiguration.of(self.tokens, self.hidden).bucket),
            configuration_capacity=self.tokens,
            swiglu_limit=self.swiglu_limit,
        )

    def _quantize(self, x, ids=None):
        if self.shared_compute_type == "a8w8" and self.hidden == 5120:
            _run_compiled(
                self.quant_dual, ptr_arg(x, fx.BFloat16),
                ptr_arg(self.q), ptr_arg(self.qs),
                ptr_arg(self.shared_fp8_a1), ptr_arg(self.shared_fp8_s1),
                ptr_arg(self.dispatch_ready_storage),
                *([ptr_arg(value) for value in self._shared_native_weights]
                  if getattr(self.quant_dual, "weights_prefetch", False) else []),
                *([ptr_arg(ids, fx.Int32)] if getattr(self, "_inference_input_mask", False) else []),
                *([self._active_plan["extent"].local_tokens] if self._active_plan and self._active_plan.get("runtime_extent") else []),
                current_stream_arg(),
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
            *([self._active_plan["extent"].local_tokens] if self._active_plan and self._active_plan.get("runtime_extent") else []),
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

    def forward(self, x, weights, ids, *, w1, w2, w1_scale, w2_scale, token_counts=None,
                configuration=None):
        if x.ndim != 2 or x.shape[1] != self.hidden:
            raise ValueError("unique-comm input must have the model's hidden width")
        if tuple(ids.shape) != (x.shape[0], self.route_k + 1) or weights.shape != ids.shape:
            raise ValueError("unique-comm routed/shared metadata does not match the input")
        extent = ExecutionExtent.of(self.tokens, self.geometry.world_size,
                                    self.geometry.rank, x.shape[0], token_counts)
        plan = self._execution_plan(extent, configuration=configuration)
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing and not plan.get("warmed", False):
            raise RuntimeError("Execute this EP width once during eager warmup before capture")
        self._activate_plan(plan)
        w = self._weights(w1, w2, w1_scale, w2_scale)
        if not self._routed_prewarmed:
            if capturing:
                raise RuntimeError("Prewarm routed GEMM handles before graph capture")
            self._prewarm_routed_gemms(w)
        self._quantize(x, ids)
        self._shared_dispatch_inputs(ids, weights, w)
        self._route_inputs()
        self._gemm(1, w)
        self._gemm(2, w)
        self._reduce_and_scatter()
        self._final_combine(ids)
        if not capturing:
            plan["warmed"] = True
            plan.get("template", plan)["warmed"] = True
        return self._active_plan["output"]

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
            if self._active_plan and self._active_plan.get("runtime_extent"):
                arguments = (*arguments[:-1], self._active_plan["extent"].local_tokens, arguments[-1])
            _run_compiled(self.kernels["shared_dispatch"], *arguments)
        else:
            if self._active_plan and self._active_plan.get("runtime_extent"):
                arguments = (*arguments[:-1], self._active_plan["extent"].local_tokens, arguments[-1])
            _run_compiled(self.kernels["dispatch"], *arguments)
            if self._shared_done is not None:
                arguments = ((*arguments[:-2], ptr_arg(self._shared_done, fx.Int64), *arguments[-2:])
                             if self._active_plan and self._active_plan.get("runtime_extent")
                             else (*arguments[:-1], ptr_arg(self._shared_done, fx.Int64), arguments[-1]))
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
            *(self._active_plan["extent"].token_counts if self._active_plan and self._active_plan.get("runtime_extent") else ()),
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
            ptr_arg(self.counters), ptr_arg(ids),
            *([self._active_plan["extent"].local_tokens] if self._active_plan and self._active_plan.get("runtime_extent") else []),
            current_stream_arg(),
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
                *(self._active_plan["extent"].token_counts if self._active_plan and self._active_plan.get("runtime_extent") else ()),
                current_stream_arg(),
            )

    def close(self):
        self._sdma.close()
        self.arena.close()
