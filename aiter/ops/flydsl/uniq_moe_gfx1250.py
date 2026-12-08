# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Receive-routed MegaMoE with the accepted single-launch shared/dispatch stage."""

import ctypes
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.kernel_function import CompilationContext
import torch

from aiter import ActivationType, QuantType, logger
from aiter.ops.flydsl.moe_common import GateMode
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.arena import (
    SymmetricArena, _ArenaLayout, _cco_alloc_bytes,
)
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.types import _from_gpu_ptr
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg
from aiter.ops.flydsl.kernels.uniq_comm.pipeline import build_kernels, build_preshuffle
from aiter.ops.flydsl.kernels.uniq_comm.preshuffle import build_flat_preshuffle
from aiter.ops.flydsl.kernels.uniq_comm.route_preshuffle import build_route_preshuffle
from aiter.ops.flydsl.kernels.uniq_comm.route_pack import build_route_pack, supports_route_pack
from aiter.ops.flydsl.kernels.uniq_comm.quant_preshuffle import build_quant_preshuffle
from aiter.ops.flydsl.kernels.uniq_comm.dispatch import build_tdm_dispatch
from aiter.ops.flydsl.kernels.uniq_comm.reduce_scatter import (
    build_ring_reduce_scatter, build_tdm_reduce_scatter,
)
from aiter.ops.flydsl.kernels.uniq_comm.reduce_scatter_sdma import build_sdma_reduce_scatter
from aiter.ops.flydsl.kernels.uniq_comm.reduce_scatter_direct_tdm import (
    build_direct_tdm_reduce_scatter,
)
from aiter.ops.flydsl.kernels.uniq_comm.combine_routed import build_routed_combine
from aiter.ops.flydsl.kernels.uniq_comm.reduce_scatter_sparse import build_sparse_ring_reduce_scatter
from aiter.ops.flydsl.kernels.uniq_comm.reduce_scatter_wave import build_wave_reduce_scatter
from aiter.ops.flydsl.uniq_sdma import SdmaContext, prepare_sdma
from aiter.ops.flydsl.kernels.uniq_comm.dispatch_sdma import (
    build_sdma_dispatch, build_completed_dispatch_boundary,
)
from aiter.ops.flydsl.uniq_grouped_gemm_mxfp4 import flydsl_grouped_gemm_a8w4_masked


@dataclass(frozen=True)
class UniqueCommTuning:
    # Initial controls; accepted combinations live in DEFAULT_TUNING.
    shared_cus: int = 64
    dispatch_threads: int = 128
    reduce_threads: int = 128
    combine_threads: int = 256
    partial_bf16: bool = False
    boundary_rendezvous: bool = False
    reduce_prefetch: bool = False
    system_stores: bool = False
    partial_vector8: bool = False
    reduce_flat: bool = False
    pack_flat: bool = False
    pack_workers: int = 0
    reduce_tdm_m: int = 0
    reduce_ring_h: int = 0
    route_chunk: int = 0
    route_histogram_threads: int = 256
    route_pack_threads: int = 128
    route_pack_workers: int = 512
    route_expert_partitions: int = 0
    route_proportional_workers: bool = False
    route_adaptive_workers: bool = False
    route_coalesced_input: bool = False
    route_tdm_input: bool = False
    route_tdm_pad: int = 0
    route_wave_scan: bool = False
    route_single_launch: bool = False
    quant_threads: int = 256
    quant_tile_h: int = 0
    quant_unroll: bool = False
    quant_shared_pack: bool = False
    quant_shared_tile_h: int = 0
    quant_shared_wave_resident: bool = False
    combine_workers: int = 0
    combine_prefetch: bool = False
    combine_items: int = 1
    combine_local_finish: bool = False
    shared_no_preshuffle: bool = False
    shared_cluster_m: int = 4
    shared_cluster_n: int = 4
    shared_g2_cluster_m: int = 0
    shared_g2_cluster_n: int = 0
    independent_replay: bool = False
    fused_shared_dispatch: bool = False
    dispatch_sdma_queues: int = 0
    dispatch_workers: int = 0
    dispatch_lane_metadata: bool = False
    dispatch_flat: bool = False
    dispatch_tdm_m: int = 0
    reduce_workers: int = 0
    reduce_data_prefetch: bool = False
    reduce_sdma_queues: int = 0
    reduce_sdma_chunk_rows: int = 1024
    reduce_sdma_workers: int = 512
    reduce_sdma_tile_m: int = 8
    reduce_sdma_chunk_h: int = 1024
    reduce_sdma_alias_storage: bool = False
    reduce_sdma_completion_in_combine: bool = False
    reduce_direct_tdm: bool = False
    reduce_fused_rendezvous: bool = False
    combine_routed_rows: int = 0
    combine_routed_h: int = 1792
    reduce_sparse_routes: bool = False
    reduce_mask_oob_routes: bool = False
    reduce_sdma_interleave_origins: bool = False
    reduce_late_tensor_wait: bool = False
    reduce_wave_m: int = 0
    reduce_wave_h_unroll: int = 4
    reduce_wave_interleave_origins: bool = False


# Keep the accepted quant, single-launch route+pack, direct scatter and routed combine.
# S292/D268 replaces the two masked shared/dispatch queues with one complete
# fused launch. Dataclass field defaults retain the recorded unfused controls.
# Keep dataclass field defaults unchanged so recorded controls stay replayable.
# uc93_task5_finite_tasks4096: one WG per accepted M8 scatter task.
DEFAULT_TUNING = UniqueCommTuning(
    boundary_rendezvous=True, partial_bf16=True, pack_flat=True,
    reduce_prefetch=True, system_stores=True, partial_vector8=True,
    reduce_flat=True, route_chunk=2048, route_histogram_threads=128,
    route_pack_threads=256, route_pack_workers=1024,
    route_proportional_workers=True, route_adaptive_workers=True,
    route_tdm_input=True, route_tdm_pad=4, route_wave_scan=True,
    route_single_launch=True,
    quant_shared_pack=True,
    quant_shared_tile_h=3584, quant_threads=512, quant_unroll=True,
    quant_shared_wave_resident=True, dispatch_lane_metadata=True,
    dispatch_flat=True, dispatch_threads=256, dispatch_workers=2048,
    reduce_sdma_queues=4, reduce_sdma_chunk_rows=2048,
    reduce_sdma_workers=4096, reduce_sdma_tile_m=8,
    reduce_sdma_chunk_h=1024, reduce_sdma_interleave_origins=True,
    reduce_sdma_alias_storage=True, reduce_direct_tdm=True,
    reduce_fused_rendezvous=True,
    combine_routed_rows=4, combine_routed_h=1792,
    shared_cluster_m=2, shared_cluster_n=4,
    shared_g2_cluster_m=1, shared_g2_cluster_n=1,
    independent_replay=True, dispatch_sdma_queues=4,
    fused_shared_dispatch=True,
)


def _quant_shared_options(tuning, *, tokens, hidden):
    """Use the accepted profile without changing recorded control defaults."""
    options = dict(threads=tuning.quant_threads, unroll=tuning.quant_unroll,
                   tile_h=tuning.quant_shared_tile_h)
    if tuning.quant_shared_wave_resident:
        if (tokens, hidden) != (8192, 7168):
            raise ValueError("Resident dual-layout quant is validated for T8192/H7168")
        options.update(tile_rows=16, swizzle_lds=True, raw_scale=True,
            input_prefetch=7, input_tdm=False, data_cpol=True, scale_xor=True,
            wave_input=False, input_fragment_h=0, input_fragment_buffers=1,
            dispatch_system_stores=True, dispatch_store_cpol=24)
    return options


def role_cu_masks(cu_count, shared_cus):
    """Interleave the roles equally across the CU numbering and SE/XCCs."""
    if cu_count % 32 or not 0 < shared_cus <= cu_count:
        raise ValueError(f"Invalid CU split: {cu_count} total / {shared_cus} shared")
    chosen = {i for i in range(cu_count)
              if ((i + 1) * shared_cus // cu_count) > (i * shared_cus // cu_count)}
    shared = [sum(1 << bit for bit in range(32) if word * 32 + bit in chosen)
              for word in range(cu_count // 32)]
    return shared, [word ^ 0xFFFFFFFF for word in shared]


def supports_unique_comm(recipe, geometry):
    """The branch's explicit EP4 local-shared profile, not arbitrary E260 MoE."""
    c = recipe.compute
    return (
        geometry.world_size == 4
        and geometry.experts == 260 and geometry.topk == 9
        and geometry.model_dim == 7168 and geometry.inter_dim == 2048
        and geometry.max_tokens_per_rank == 8192
        and recipe.dispatch.value == "compact"
        and recipe.combine.value == "fused_scatter"
        and recipe.dispatch_wire == "fp4"
        and recipe.combine_wires == ("bf16",)
        and c.activation == ActivationType.Silu
        and c.gate_mode == GateMode.INTERLEAVE
        and c.quant_type == QuantType.per_1x32
        and c.hidden_pad == c.intermediate_pad == 0
    )


def unique_arena_layout(geometry, tuning=None):
    tuning = DEFAULT_TUNING if tuning is None else tuning
    rows = geometry.world_size * geometry.max_tokens_per_rank
    hidden = geometry.model_dim
    width = 2 if tuning.partial_bf16 else 4
    regions = [
        ("payload", rows * hidden // 2),
        ("scales", rows * hidden // 32),
        ("ids", rows * 8 * 4),
        ("weights", rows * 8 * 4),
        ("partial", rows * hidden * width),
        ("flags", 3 * geometry.world_size * 8),
    ]
    if tuning.reduce_sdma_queues:
        if not tuning.partial_bf16 or not tuning.boundary_rendezvous:
            raise ValueError("SDMA scatter requires BF16 partials and boundary rendezvous")
        chunk = min(tuning.reduce_sdma_chunk_rows, geometry.max_tokens_per_rank)
        if chunk <= 0:
            raise ValueError("SDMA chunk rows must be positive")
        chunks = (geometry.max_tokens_per_rank + chunk - 1) // chunk
        regions += [("sdma_staging", rows * hidden * 2),
                    ("sdma_ready", geometry.world_size * chunks * 8)]
    return _ArenaLayout.of(regions)


def required_unique_vmm(geometry, granularity):
    if DEFAULT_TUNING.reduce_sdma_queues:
        prepare_sdma(DEFAULT_TUNING.reduce_sdma_queues)
    return _cco_alloc_bytes(unique_arena_layout(geometry).total_bytes, granularity)


class _MaskedStream:
    """Own the HIP stream; torch's ExternalStream does not destroy it."""

    def __init__(self, mask, device):
        self.hip = ctypes.CDLL("libamdhip64.so")
        create = self.hip.hipExtStreamCreateWithCUMask
        create.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32,
                           ctypes.POINTER(ctypes.c_uint32)]
        create.restype = ctypes.c_int
        self.handle = ctypes.c_void_p()
        bits = (ctypes.c_uint32 * len(mask))(*mask)
        status = create(ctypes.byref(self.handle), len(mask), bits)
        if status:
            raise RuntimeError(f"hipExtStreamCreateWithCUMask failed: {status}")
        self.stream = torch.cuda.ExternalStream(self.handle.value, device=device)

    def close(self):
        if self.handle.value:
            destroy = self.hip.hipStreamDestroy
            destroy.argtypes = [ctypes.c_void_p]
            destroy.restype = ctypes.c_int
            status = destroy(self.handle)
            if status:
                raise RuntimeError(f"hipStreamDestroy failed: {status}")
            self.handle = ctypes.c_void_p()


class UniqueCommMoE:
    """Quant -> shared/dispatch -> route -> copied G1/G2
    -> weighted-BF16 reduce + scatter -> final combine.

    Dispatch IDs use E65 per rank: E64 routed followed by the origin-local
    shared replica. The first eight columns are routed; the ninth is shared.
    No dynamic device count is read on the host, including under graph capture.
    """

    def __init__(self, geometry, communicator, tuning=None):
        self.geometry = geometry
        self.tuning = DEFAULT_TUNING if tuning is None else tuning
        g, tune = geometry, self.tuning
        if tune.reduce_fused_rendezvous and not tune.reduce_direct_tdm:
            raise ValueError("Fused scatter-ready requires the direct TDM reduction profile")
        if tune.fused_shared_dispatch and not (
                tune.quant_shared_pack and tune.quant_shared_wave_resident
                and tune.dispatch_sdma_queues == tune.reduce_sdma_queues == 4
                and tune.reduce_direct_tdm and tune.boundary_rendezvous
                and not tune.shared_no_preshuffle
                and (g.world_size, g.max_tokens_per_rank, g.model_dim, g.inter_dim)
                == (4, 8192, 7168, 2048)):
            raise ValueError("Fused shared/dispatch requires the accepted S292/D268 EP4 profile")
        if tune.reduce_sdma_completion_in_combine and (
                not tune.reduce_sdma_queues or not tune.boundary_rendezvous or not tune.partial_bf16):
            raise ValueError("Implicit scatter completion requires dense SDMA and boundary rendezvous")
        if tune.reduce_direct_tdm and (
                not tune.reduce_sdma_queues or not tune.boundary_rendezvous
                or not tune.partial_bf16 or tune.reduce_sdma_completion_in_combine):
            raise ValueError("Direct TDM scatter requires BF16 partials and scatter-ready completion")
        if tune.combine_routed_rows and (
                not tune.boundary_rendezvous or not tune.partial_bf16
                or tune.reduce_sdma_completion_in_combine):
            raise ValueError("Routed combine requires BF16 partials completed by scatter-ready")
        if tune.reduce_wave_m and (tune.reduce_sdma_queues or tune.reduce_late_tensor_wait
                                   or not tune.partial_bf16 or not tune.boundary_rendezvous):
            raise ValueError("Wave reduction requires BF16 partials and boundary rendezvous")
        if tune.reduce_late_tensor_wait and (
                tune.reduce_sdma_queues or not tune.reduce_tdm_m or not tune.reduce_ring_h):
            raise ValueError("Late Tensor retirement requires a TDM H ring candidate")
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.tokens, self.hidden, self.inter = g.max_tokens_per_rank, g.model_dim, g.inter_dim
        self.experts, self.route_k = 64, 8
        rows = self.tokens * g.world_size
        # True worst case: every route in every origin can land on this rank.
        # A 256-aligned prefix adds at most 255 rows per local expert.
        self.capacity = ((rows * self.route_k + self.experts * 255 + 255) // 256) * 256
        layout = unique_arena_layout(g, tune)
        self.arena = SymmetricArena(communicator, layout)
        self.arena.zero("flags")
        self._sdma = None
        if tune.reduce_sdma_queues:
            self.arena.zero("sdma_ready")
            self._sdma = SdmaContext.acquire(
                communicator, self.device, g.world_size, g.rank, tune.reduce_sdma_queues)
        self.counters = torch.zeros(3, dtype=torch.int64, device=self.device)
        self.recv_q = self._view("payload", (rows, self.hidden // 2), torch.uint8)
        self.recv_s = self._view("scales", (rows, self.hidden // 32), torch.uint8)
        self.recv_ids = self._view("ids", (rows, self.route_k), torch.int32)
        self.recv_weights = self._view("weights", (rows, self.route_k), torch.float32)
        self.partial = self._view("partial", (g.world_size, self.tokens, self.hidden),
                                  torch.bfloat16 if tune.partial_bf16 else torch.float32)
        self.q = self._empty((self.tokens, self.hidden // 2), torch.uint8)
        self.qs = self._empty((self.tokens, self.hidden // 32), torch.uint8)
        if tune.dispatch_sdma_queues:
            if not (tune.quant_shared_wave_resident and tune.quant_shared_pack
                    and tune.dispatch_sdma_queues == tune.reduce_sdma_queues == 4
                    and (tune.reduce_sdma_completion_in_combine or tune.reduce_direct_tdm)):
                raise ValueError("Published SDMA dispatch requires dual-layout quant and a validated scatter boundary")
            first = g.rank * self.tokens
            self.q = self.recv_q[first:first + self.tokens]
            self.qs = self.recv_s[first:first + self.tokens]
        self._replay_chains = []
        self.counts = self._empty((self.experts,), torch.int32)
        self.starts = self._empty((self.experts,), torch.int32)
        self.ends = self._empty((self.experts,), torch.int32)
        self.cursors = self._empty((self.experts,), torch.int32)
        self.routes = self._empty((rows, self.route_k), torch.int32)
        self.inverse = self._empty((self.capacity,), torch.int32)
        self.row_weights = self._empty((self.capacity, 2), torch.int32)
        self.a1 = self._empty((1, self.capacity, self.hidden // 2), torch.uint8)
        self.s1 = self._empty((1, self.capacity // 8, self.hidden // 32 * 8), torch.uint8)
        self.a2 = self._empty((1, self.capacity, self.inter // 2), torch.uint8)
        self.s2 = self._empty((1, self.capacity // 8, self.inter // 32 * 8), torch.uint8)
        self.grouped = self._empty((1, self.capacity, self.hidden), torch.bfloat16)
        self.shared_a1 = self._empty((1, self.tokens, self.hidden // 2), torch.uint8)
        self.shared_s1 = self._empty((1, self.tokens // 8, self.hidden // 32 * 8), torch.uint8)
        self.shared_a2 = self._empty((1, self.tokens, self.inter // 2), torch.uint8)
        self.shared_s2 = self._empty((1, self.tokens // 8, self.inter // 32 * 8), torch.uint8)
        self.shared_out = self._empty((1, self.tokens, self.hidden), torch.bfloat16)
        self.shared_ends = torch.full((1,), self.tokens, dtype=torch.int32, device=self.device)
        self.output = self._empty((self.tokens, self.hidden), torch.bfloat16)
        cu_count = torch.cuda.get_device_properties(self.device).multi_processor_count
        if cu_count != 256 or tune.shared_cus not in (16, 32, 64, 96, 128):
            raise ValueError(f"unvalidated CU split: {cu_count} total / {tune.shared_cus} shared")
        # Evenly interleave each role across the CU numbering; MI450 Programming
        # Guide §2.1.13 recommends equal CU counts per SE/XCC.
        shared_mask, dispatch_mask = role_cu_masks(cu_count, tune.shared_cus)
        self._shared = None if tune.fused_shared_dispatch else _MaskedStream(shared_mask, self.device)
        self._dispatch = None if tune.fused_shared_dispatch else _MaskedStream(dispatch_mask, self.device)
        self.shared_event = None if tune.fused_shared_dispatch else torch.cuda.Event()
        self.dispatch_event = None if tune.fused_shared_dispatch else torch.cuda.Event()
        self.kernels = build_kernels(
            rank=g.rank, world=g.world_size, tokens=self.tokens, hidden=self.hidden,
            experts=self.experts, route_k=self.route_k, capacity=self.capacity,
            offsets=layout.offsets, dispatch_threads=tune.dispatch_threads,
            reduce_threads=tune.reduce_threads, combine_threads=tune.combine_threads,
            partial_bf16=tune.partial_bf16,
            boundary_rendezvous=tune.boundary_rendezvous,
            reduce_prefetch=tune.reduce_prefetch,
            system_stores=tune.system_stores,
            partial_vector8=tune.partial_vector8,
            reduce_flat=tune.reduce_flat,
            quant_threads=tune.quant_threads, quant_tile_h=tune.quant_tile_h,
            quant_unroll=tune.quant_unroll, combine_workers=tune.combine_workers,
            combine_prefetch=tune.combine_prefetch,
            combine_items=tune.combine_items,
            combine_local_finish=tune.combine_local_finish,
            dispatch_workers=tune.dispatch_workers,
            dispatch_lane_metadata=tune.dispatch_lane_metadata,
            dispatch_flat=tune.dispatch_flat, reduce_workers=tune.reduce_workers,
            reduce_data_prefetch=tune.reduce_data_prefetch,
            sdma_completion_in_combine=tune.reduce_sdma_completion_in_combine,
        )
        if tune.reduce_direct_tdm:
            self.kernels["reduce_scatter"] = build_direct_tdm_reduce_scatter(
                rank=g.rank, world=g.world_size, tokens=self.tokens, hidden=self.hidden,
                route_k=self.route_k, partial_offset=layout.offsets["partial"],
                staging_offset=layout.offsets["sdma_staging"],
                ready_offset=layout.offsets["sdma_ready"],
                queues=tune.reduce_sdma_queues, chunk_rows=tune.reduce_sdma_chunk_rows,
                workers=tune.reduce_sdma_workers, tile_m=tune.reduce_sdma_tile_m,
                chunk_h=tune.reduce_sdma_chunk_h,
                interleave_origins=tune.reduce_sdma_interleave_origins,
                source_rows=self.capacity, alias_epoch_storage=tune.reduce_sdma_alias_storage,
                input_cpol=22, fast_index=True, direct_tdm=True,
                # The routed consumer never reads a missing rank plane.
                skip_empty_output=bool(tune.combine_routed_rows),
                fused_rendezvous=tune.reduce_fused_rendezvous,
                flag_offset=layout.offsets["flags"],
            )
            self.scatter_ready_fused = bool(
                getattr(self.kernels["reduce_scatter"], "scatter_ready_fused", False)
            )
            if self.scatter_ready_fused:
                self.counters = torch.zeros(
                    self.kernels["reduce_scatter"].completion_state_entries,
                    dtype=torch.int64, device=self.device,
                )
        elif tune.reduce_wave_m:
            self.kernels["reduce_scatter"] = build_wave_reduce_scatter(
                rank=g.rank, world=g.world_size, tokens=self.tokens, hidden=self.hidden,
                route_k=self.route_k, partial_offset=layout.offsets["partial"],
                source_rows=self.capacity,
                tile_m=tune.reduce_wave_m, workers=tune.reduce_workers,
                h_unroll=tune.reduce_wave_h_unroll,
                interleave_origins=tune.reduce_wave_interleave_origins)
        elif tune.reduce_sdma_queues:
            self.kernels["reduce_scatter"] = build_sdma_reduce_scatter(
                rank=g.rank, world=g.world_size, tokens=self.tokens, hidden=self.hidden,
                route_k=self.route_k, partial_offset=layout.offsets["partial"],
                staging_offset=layout.offsets["sdma_staging"],
                ready_offset=layout.offsets["sdma_ready"],
                queues=tune.reduce_sdma_queues, chunk_rows=tune.reduce_sdma_chunk_rows,
                workers=tune.reduce_sdma_workers, tile_m=tune.reduce_sdma_tile_m,
                chunk_h=tune.reduce_sdma_chunk_h,
                interleave_origins=tune.reduce_sdma_interleave_origins,
                mask_oob_routes=tune.reduce_mask_oob_routes, source_rows=self.capacity,
                alias_epoch_storage=tune.reduce_sdma_alias_storage,
                paired_signal_phases=bool(tune.dispatch_sdma_queues))
        elif tune.reduce_tdm_m:
            if not tune.boundary_rendezvous or not tune.partial_bf16:
                raise ValueError("TDM reduce requires BF16 partial and boundary rendezvous")
            if tune.reduce_sparse_routes and tune.reduce_mask_oob_routes:
                raise ValueError("Choose sparse ballots or OOB-predicated route loads")
            reduce_factory = (build_sparse_ring_reduce_scatter if tune.reduce_sparse_routes or tune.reduce_mask_oob_routes else
                              build_ring_reduce_scatter if tune.reduce_ring_h else build_tdm_reduce_scatter)
            reduce_options = {"chunk_h": tune.reduce_ring_h,
                              "data_prefetch": tune.reduce_data_prefetch,
                              "late_tensor_wait": tune.reduce_late_tensor_wait} if tune.reduce_ring_h else {}
            if tune.reduce_sparse_routes or tune.reduce_mask_oob_routes:
                if not tune.reduce_ring_h:
                    raise ValueError("route-predicated reduction requires an H ring tile")
                reduce_options.pop("data_prefetch", None)
                if tune.reduce_mask_oob_routes:
                    reduce_options.update(mask_oob_routes=True, source_rows=self.capacity)
            self.kernels["reduce_scatter"] = reduce_factory(
                rank=g.rank, world=g.world_size, tokens=self.tokens, hidden=self.hidden,
                route_k=self.route_k, partial_offset=layout.offsets["partial"],
                tile_m=tune.reduce_tdm_m,
                **reduce_options,
            )
        if tune.dispatch_tdm_m:
            if not tune.boundary_rendezvous:
                raise ValueError("TDM dispatch requires boundary rendezvous")
            self.kernels["dispatch"] = build_tdm_dispatch(
                rank=g.rank, world=g.world_size, tokens=self.tokens, hidden=self.hidden,
                experts=self.experts, route_k=self.route_k, offsets=layout.offsets,
                tile_m=tune.dispatch_tdm_m)
        self.dispatch_ready_storage = None
        self.scatter_ready_fused = bool(
            getattr(self.kernels["reduce_scatter"], "scatter_ready_fused", False)
        )
        self.dispatch_ready_reset = False
        self.dispatch_ready_chunks = 0
        self.fused_dispatch_state = None
        if tune.dispatch_sdma_queues:
            chunk, stage_rows = (512, 64) if tune.fused_shared_dispatch else (1024, 128)
            self.dispatch_ready_chunks = (self.tokens + chunk - 1) // chunk
            # S292/D268 uses only the first sixteen counters. Retain all sixty-four
            # reserved words without resetting them in quant or either fused role.
            reserved = 64 if tune.fused_shared_dispatch else (self.tokens + stage_rows - 1) // stage_rows
            count = self.dispatch_ready_chunks + reserved
            self.dispatch_ready_storage = torch.zeros(count, dtype=torch.int64, device=self.device)
            # Quant clears only the dense chunk counters on every replay.
            # Other profiles retain the monotonic metadata-ready protocol.
            self.dispatch_ready_reset = bool(
                tune.quant_shared_pack and tune.quant_shared_wave_resident
                and tune.dispatch_sdma_queues == 4 and tune.reduce_direct_tdm
                and (g.world_size, self.tokens, self.hidden) == (4, 8192, 7168))
            if tune.fused_shared_dispatch:
                from aiter.ops.flydsl.kernels.uniq_comm.shared_dispatch import (
                    build_shared128_fused,
                )
                self.fused_dispatch_state = torch.zeros(2, dtype=torch.int64, device=self.device)
                self.kernels["shared_dispatch"] = build_shared128_fused(
                    rank=g.rank, world=g.world_size, tokens=self.tokens, hidden=self.hidden,
                    inter=self.inter, experts=self.experts, route_k=self.route_k,
                    offsets=layout.offsets, mode="sdma_uc48")
                self.kernels.pop("dispatch", None)
                logger.info("unique-comm shared/dispatch: S292/D268 one queue, one launch, "
                            "shared_wg=128 dispatch_wg=128 C512/M64 ready_reset_bytes=128")
            else:
                self.kernels["dispatch"] = build_sdma_dispatch(rank=g.rank, world=g.world_size,
                    tokens=self.tokens, hidden=self.hidden, experts=self.experts, route_k=self.route_k,
                    offsets=layout.offsets, chunk_rows=chunk, queues=4, threads=512, stage_rows=stage_rows,
                    copy_payload=False, boundary_ready=not self.dispatch_ready_reset,
                    dense_chunks=True, warp_comm=True,
                    payload_published=True, scales_published=True, metadata_vector=1,
                    # Direct TDM scatter never increments the shared SDMA epoch.
                    # Dispatch therefore owns one complete signal phase per replay.
                    paired_signal_phases=not tune.reduce_direct_tdm,
                    ready_reset_each_dispatch=self.dispatch_ready_reset)
            if self.dispatch_ready_reset:
                self.kernels.pop("dispatch_ready", None)
            else:
                self.kernels["dispatch_ready"] = build_completed_dispatch_boundary(
                    rank=g.rank, world=g.world_size, flag_offset=layout.offsets["flags"])
            logger.info("unique-comm dispatch readiness: reset_each_quant=%s chunks=%s "
                        "separate_dispatch_ready=%s independent_sdma_phase=%s",
                        self.dispatch_ready_reset, self.dispatch_ready_chunks,
                        not self.dispatch_ready_reset, tune.reduce_direct_tdm)
        if tune.combine_routed_rows:
            self.kernels["combine"] = build_routed_combine(
                world=g.world_size, tokens=self.tokens, hidden=self.hidden,
                experts=self.experts, route_k=self.route_k,
                rows=tune.combine_routed_rows, chunk_h=tune.combine_routed_h,
                skip_empty=True, advance_epoch=False,
            )
        pack_factory = build_flat_preshuffle if tune.pack_flat else build_preshuffle
        pack_options = {"workers": tune.pack_workers} if tune.pack_flat else {}
        self.pack = pack_factory(hidden=self.hidden, capacity=self.capacity, **pack_options)
        self.shared_pack = pack_factory(hidden=self.hidden, capacity=self.tokens,
                                         experts=1, identity=True, **pack_options)
        if tune.quant_shared_pack and tune.shared_no_preshuffle:
            raise ValueError("dual-layout quant requires the shared APRE GEMM1 path")
        self.quant_pack = build_quant_preshuffle(
            tokens=self.tokens, hidden=self.hidden,
            reset_ready_chunks=self.dispatch_ready_chunks if self.dispatch_ready_reset else 0,
            **_quant_shared_options(tune, tokens=self.tokens, hidden=self.hidden)
        ) if tune.quant_shared_pack else None
        if self.quant_pack is not None:
            logger.info("unique-comm dual-layout quant: profile=%s options=%s",
                        "qfinish_syscpol24" if tune.quant_shared_wave_resident else "legacy",
                        _quant_shared_options(tune, tokens=self.tokens, hidden=self.hidden))
        self.route_single = None
        self.route_fused = None
        if tune.route_single_launch and supports_route_pack(
                world=g.world_size, tokens=self.tokens, hidden=self.hidden,
                experts=self.experts, route_k=self.route_k, capacity=self.capacity):
            self.route_single = build_route_pack(
                rank=g.rank, world=g.world_size, tokens=self.tokens,
                hidden=self.hidden, experts=self.experts, route_k=self.route_k,
                capacity=self.capacity)
            # Public placeholder compilation does not launch. Query the actual
            # selected device's residency before any grid-wide ticket wait.
            placeholder = flyc.from_c_void_p(fx.Uint8, 0)
            with CompilationContext.compile_hints(self.route_single["compile_hints"]):
                handle = flyc.compile(self.route_single["run"],
                                      *([placeholder] * 17), fx.Stream(None))
            resident_limit = handle.max_blocks_per_cu() * cu_count
            if self.route_single["workers"] > resident_limit:
                raise ValueError(f"Route+pack cooperative grid {self.route_single['workers']} "
                                 f"exceeds HIP residency {resident_limit}")
            self.route_buckets = self._empty((self.route_single["bucket_entries"],), torch.int32)
            self.route_histogram = self._empty((self.route_single["histogram_entries"],), torch.int32)
            self.route_prefix = self._empty((self.route_single["prefix_entries"],), torch.int32)
            # Serial replays toggle per-WG tickets and publish immutable
            # histogram/bucket flags. Reset only once, before eager/capture.
            self.route_state = torch.zeros(self.route_single["state_entries"],
                                           dtype=torch.int32, device=self.device)
            logger.info("unique-comm receive route: single_launch=%s workers=%s threads=%s "
                        "cooperative_limit=%s lds_bytes=%s",
                        self.route_single["configuration"], self.route_single["workers"],
                        self.route_single["threads"], resident_limit, self.route_single["lds_bytes"])
        elif tune.route_chunk or tune.route_expert_partitions:
            self.route_fused = build_route_preshuffle(
                rank=g.rank, world=g.world_size, tokens=self.tokens,
                hidden=self.hidden, experts=self.experts, route_k=self.route_k,
                capacity=self.capacity, chunk_size=tune.route_chunk,
                histogram_threads=tune.route_histogram_threads,
                pack_threads=tune.route_pack_threads,
                pack_workers=tune.route_pack_workers,
                expert_partitions=tune.route_expert_partitions,
                proportional_workers=tune.route_proportional_workers or tune.route_adaptive_workers,
                adaptive_workers=tune.route_adaptive_workers,
                coalesced_input=tune.route_coalesced_input,
                tdm_input=tune.route_tdm_input, tdm_pad=tune.route_tdm_pad,
                wave_scan=tune.route_wave_scan)
            self.route_buckets = self._empty((self.route_fused["bucket_entries"],), torch.int32)
            self.route_histogram = self._empty(
                (self.route_fused["chunks"], self.experts), torch.int32)
        self._weight_views = None
        if self.route_single is None:
            logger.info("unique-comm receive route: bucket_chunk=%s histogram_threads=%s "
                        "pack_threads=%s pack_workers=%s tdm_input=%s tdm_pad=%s wave_scan=%s",
                        tune.route_chunk, tune.route_histogram_threads, tune.route_pack_threads,
                        tune.route_pack_workers, tune.route_tdm_input, tune.route_tdm_pad,
                        tune.route_wave_scan)

        self._weight_key = None
        assignment = ("fused shared=128 WG dispatch=128 WG, one unmasked queue"
                      if tune.fused_shared_dispatch else
                      f"masked dispatch={cu_count - tune.shared_cus} CU shared={tune.shared_cus} CU")
        logger.info("unique-comm: %s; recv rows=%s grouped capacity=%s; "
                    "copied routed M256/C4x4; partial=%s",
                    assignment, rows, self.capacity,
                    "bf16" if tune.partial_bf16 else "fp32")
        logger.info("unique-comm config: route_single_launch=%s route_chunk=%s route_workers=%s adaptive=%s coalesced=%s "
                    "quant_shared_h=%s dispatch_threads=%s dispatch_workers=%s "
                    "reduce_m=%s reduce_h=%s reduce_route_mode=%s reduce_late_wait=%s sdma_queues=%s "
                    "reduce_wave_m=%s reduce_wave_workers=%s reduce_wave_interleave=%s",
                    self.route_single is not None,
                    self.route_single["chunk_size"] if self.route_single else tune.route_chunk,
                    self.route_single["workers"] if self.route_single else tune.route_pack_workers,
                    False if self.route_single else tune.route_adaptive_workers,
                    True if self.route_single else tune.route_coalesced_input,
                    tune.quant_shared_tile_h if tune.quant_shared_pack else 0,
                    128 if tune.fused_shared_dispatch else tune.dispatch_threads,
                    128 if tune.fused_shared_dispatch else tune.dispatch_workers,
                    tune.reduce_tdm_m, tune.reduce_ring_h,
                    "oob" if tune.reduce_mask_oob_routes else "sparse" if tune.reduce_sparse_routes else "original",
                    tune.reduce_late_tensor_wait,
                    tune.reduce_sdma_queues, tune.reduce_wave_m,
                    tune.reduce_workers, tune.reduce_wave_interleave_origins)
        if tune.reduce_sdma_queues:
            logger.info("unique-comm SDMA: queues=%s chunk_rows=%s producers=%s "
                        "tile_m=%s chunk_h=%s interleave=%s oob=%s alias_lds=%s completion_in_combine=%s",
                        tune.reduce_sdma_queues, tune.reduce_sdma_chunk_rows,
                        tune.reduce_sdma_workers, tune.reduce_sdma_tile_m,
                        tune.reduce_sdma_chunk_h, tune.reduce_sdma_interleave_origins,
                        tune.reduce_mask_oob_routes, tune.reduce_sdma_alias_storage,
                        tune.reduce_sdma_completion_in_combine)
        logger.info("unique-comm output: direct_tdm=%s separate_scatter_ready=%s "
                    "routed_combine_m=%s routed_combine_h=%s dispatch_paired_phases=%s",
                    tune.reduce_direct_tdm,
                    tune.boundary_rendezvous and not tune.reduce_sdma_completion_in_combine
                    and not self.scatter_ready_fused,
                    tune.combine_routed_rows, tune.combine_routed_h,
                    bool(tune.dispatch_sdma_queues and not tune.reduce_direct_tdm))

    def _empty(self, shape, dtype):
        return torch.empty(shape, dtype=dtype, device=self.device)

    def _view(self, region, shape, dtype):
        return _from_gpu_ptr(self.arena.local_ptr(region), shape, dtype)

    def _weights(self, w1, w2, s1, s2):
        key = tuple((w.data_ptr(), tuple(w.shape), tuple(w.stride()), w.dtype, w.device)
                    for w in (w1, w2, s1, s2))
        if key != self._weight_key:
            values = []
            for value in (w1, w2, s1, s2):
                raw = value.view(torch.uint8)
                per_expert = raw.numel() // 65
                flat = raw.reshape(-1)
                values.append((flat[:64 * per_expert], flat[64 * per_expert:]))
            self._weight_views = values
            self._weight_key = key
        return self._weight_views

    def _gemm(self, stage, shared, weights):
        w, scale = weights[0 if stage == 1 else 1], weights[2 if stage == 1 else 3]
        side = 1 if shared else 0
        m = self.tokens if shared else self.capacity
        if shared:
            a, sa, ends = (self.shared_a1, self.shared_s1, self.shared_ends) if stage == 1 else (self.shared_a2, self.shared_s2, self.shared_ends)
            if stage == 1 and self.tuning.shared_no_preshuffle:
                a, sa = self.q, self.qs
            out = self.shared_a2 if stage == 1 else self.shared_out
            qs = self.shared_s2
        else:
            a, sa, ends = (self.a1, self.s1, self.ends) if stage == 1 else (self.a2, self.s2, self.ends)
            out = self.a2 if stage == 1 else self.grouped
            qs = self.s2
        # Frozen at_merge dsr1_tuned_grouped_fmoe.csv E64/topk8/T8192 row:
        # both stages M256/N256/K256, 2x2 waves, b4, CM4/CN4, workers256,
        # WPT2, next-stage prefetch, LDS interleave and A-preshuffle.
        flydsl_grouped_gemm_a8w4_masked(
            out, a, w[side], sa, scale[side], ends,
            n_experts=1 if shared else self.experts, contiguous_m=m,
            N=2 * self.inter if stage == 1 else self.hidden,
            K=self.hidden if stage == 1 else self.inter,
            tile_m=256, tile_n=256, tile_k=256, m_warp=2, n_warp=2,
            num_buffers=4, a_is_fp4=1,
            a_preshuffled=int(not (shared and stage == 1 and self.tuning.shared_no_preshuffle)),
            row_major_ascale=int(shared and stage == 1 and self.tuning.shared_no_preshuffle),
            stage1_act=1 if stage == 1 else 0,
            # The grouped-MoE caller uses an unbounded SiLU gate/up epilogue.
            # The low-level launcher's 7.0 default is for GPT-OSS SwiGLU.
            swiglu_limit=float("inf"),
            stage1_quant_out=1 if stage == 1 else 0,
            quant_payload_preshuffled=1 if stage == 1 else 0,
            quant_scale=qs, quant_wmma_rep=8,
            cluster_m=(self.tuning.shared_g2_cluster_m if stage == 2 and self.tuning.shared_g2_cluster_m
                       else self.tuning.shared_cluster_m) if shared else 4,
            cluster_n=(self.tuning.shared_g2_cluster_n if stage == 2 and self.tuning.shared_g2_cluster_n
                       else self.tuning.shared_cluster_n) if shared else 4,
            waves_per_tensor_tdm=2,
            next_stage_prefetch=1, lds_soa_load_interleave=1,
            persistent_workers=0 if shared else 256,
            local_weight=int(stage == 2 and not shared),
            ep_row_map=self.row_weights if stage == 2 and not shared else None,
        )

    def _quantize(self, x):
        if self.quant_pack is not None:
            arguments = (ptr_arg(x), ptr_arg(self.q), ptr_arg(self.qs),
                         ptr_arg(self.shared_a1), ptr_arg(self.shared_s1))
            if self.dispatch_ready_reset:
                arguments += (ptr_arg(self.dispatch_ready_storage),)
            _run_compiled(self.quant_pack, *arguments, current_stream_arg())
        else:
            _run_compiled(self.kernels["quant"], ptr_arg(x), ptr_arg(self.q),
                          ptr_arg(self.qs), current_stream_arg())

    def forward(self, x, weights, ids, *, w1, w2, w1_scale, w2_scale):
        if x.shape != (self.tokens, self.hidden):
            raise ValueError("unique-comm currently requires the fixed T8192 profile")
        w = self._weights(w1, w2, w1_scale, w2_scale)
        main = torch.cuda.current_stream(self.device)
        self._quantize(x)
        if self.tuning.fused_shared_dispatch:
            self._shared_dispatch_inputs(ids, weights, w)
            self._route_inputs()
            self._gemm(1, False, w)
            self._gemm(2, False, w)
            self._reduce_and_scatter()
            self._final_combine(ids)
            return self.output
        self._shared.stream.wait_stream(main)
        self._dispatch.stream.wait_stream(main)
        with torch.cuda.stream(self._shared.stream):
            if not self.tuning.shared_no_preshuffle and self.quant_pack is None:
                _run_compiled(self.shared_pack, ptr_arg(self.q), ptr_arg(self.qs),
                              ptr_arg(self.shared_a1), ptr_arg(self.shared_s1),
                              ptr_arg(self.inverse), ptr_arg(self.shared_ends), current_stream_arg())
            self._gemm(1, True, w)
            self._gemm(2, True, w)
            self.shared_event.record()
        with torch.cuda.stream(self._dispatch.stream):
            self._dispatch_inputs(ids, weights)
            if self.tuning.boundary_rendezvous and not self.dispatch_ready_reset:
                _run_compiled(self.kernels["dispatch_ready"], self.arena.handle,
                              ptr_arg(self.counters), current_stream_arg())
            self.dispatch_event.record()
        main.wait_event(self.dispatch_event)
        self._route_inputs()
        self._gemm(1, False, w)
        self._gemm(2, False, w)
        self._reduce_and_scatter()
        main.wait_event(self.shared_event)
        self._final_combine(ids)
        return self.output

    def _dispatch_inputs(self, ids, weights):
        arguments = (ptr_arg(self.q), ptr_arg(self.qs), ptr_arg(ids), ptr_arg(weights),
                     self.arena.handle, ptr_arg(self.counters))
        if self.tuning.dispatch_sdma_queues:
            arguments += (ptr_arg(self.dispatch_ready_storage), self._sdma.dev_comm.ptr,
                          ptr_arg(self._sdma.epoch))
        _run_compiled(self.kernels["dispatch"], *arguments, current_stream_arg())

    def _shared_dispatch_inputs(self, ids, weights, w):
        """Quant and this complete fused stage share the caller's unmasked queue."""
        arguments = (
            # Scale words are recast to Int32 inside the copied GEMM body.
            # Keep their natural alignment in PointerJitArg instead of erasing
            # it through the default byte-pointer ABI.
            ptr_arg(self.shared_a1), ptr_arg(self.shared_s1, fx.Int32),
            ptr_arg(w[0][1]), ptr_arg(w[2][1], fx.Int32),
            ptr_arg(self.shared_a2), ptr_arg(self.shared_s2, fx.Int32),
            ptr_arg(w[1][1]), ptr_arg(w[3][1], fx.Int32),
            ptr_arg(self.shared_out, fx.BFloat16), ptr_arg(self.shared_ends, fx.Int32),
            ptr_arg(self.q), ptr_arg(self.qs), ptr_arg(ids, fx.Int32), ptr_arg(weights, fx.Float32),
            self.arena.handle, ptr_arg(self.counters, fx.Int64), ptr_arg(self.fused_dispatch_state, fx.Int64),
            ptr_arg(self.dispatch_ready_storage, fx.Int64), self._sdma.dev_comm.ptr,
            ptr_arg(self._sdma.epoch, fx.Int64),
            current_stream_arg(),
        )
        _run_compiled(self.kernels["shared_dispatch"], *arguments)

    def capture_independent_layer(self, x, weights, ids, *, w1, w2, w1_scale, w2_scale,
                                  input_transform=None, output_transform=None):
        """Capture complete fused stages or the recorded independent-queue control."""
        if not self.tuning.independent_replay or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Independent queue capture must run outside another graph")
        w = self._weights(w1, w2, w1_scale, w2_scale)
        main = torch.cuda.Stream(device=self.device)
        main.wait_stream(torch.cuda.current_stream(self.device))
        if self.tuning.fused_shared_dispatch:
            graphs = [torch.cuda.CUDAGraph() for _ in range(4)]
            with torch.cuda.graph(graphs[0], stream=main):
                normalized = x if input_transform is None else input_transform(x)
                self._quantize(normalized)
            with torch.cuda.graph(graphs[1], stream=main):
                self._shared_dispatch_inputs(ids, weights, w)
            with torch.cuda.graph(graphs[2], stream=main):
                self._route_inputs()
                self._gemm(1, False, w)
                self._gemm(2, False, w)
                self._reduce_and_scatter()
            with torch.cuda.graph(graphs[3], stream=main):
                self._final_combine(ids)
                output = self.output if output_transform is None else output_transform(x, self.output)
            return dict(graphs=graphs, capture_stream=main, input=x,
                        normalized=normalized, output=output, weights=w,
                        fused_shared_dispatch=True)
        graphs = [torch.cuda.CUDAGraph() for _ in range(5)]
        with torch.cuda.graph(graphs[0], stream=main):
            normalized = x if input_transform is None else input_transform(x)
            self._quantize(normalized)
        with torch.cuda.graph(graphs[1], stream=self._shared.stream):
            self._gemm(1, True, w)
            self._gemm(2, True, w)
        with torch.cuda.graph(graphs[2], stream=self._dispatch.stream):
            self._dispatch_inputs(ids, weights)
            if self.tuning.boundary_rendezvous and not self.dispatch_ready_reset:
                _run_compiled(self.kernels["dispatch_ready"], self.arena.handle,
                              ptr_arg(self.counters), current_stream_arg())
        with torch.cuda.graph(graphs[3], stream=main):
            self._route_inputs()
            self._gemm(1, False, w)
            self._gemm(2, False, w)
            self._reduce_and_scatter()
        with torch.cuda.graph(graphs[4], stream=main):
            self._final_combine(ids)
            output = self.output if output_transform is None else output_transform(x, self.output)
        return dict(graphs=graphs, capture_stream=main, input=x,
                    normalized=normalized, output=output, weights=w)

    def make_independent_replay(self, layers):
        from aiter.ops.flydsl.uniq_native import NativeFusedReplayChain, NativeReplayChain
        if self.tuning.fused_shared_dispatch:
            replay = NativeFusedReplayChain(torch.cuda.current_stream(self.device), layers)
        else:
            replay = NativeReplayChain(torch.cuda.current_stream(self.device), self._shared,
                                       self._dispatch, layers)
        self._replay_chains.append(replay)
        logger.info("unique-comm replay: fused_shared_dispatch=%s graphs=%s",
                    self.tuning.fused_shared_dispatch,
                    len(layers) * (4 if self.tuning.fused_shared_dispatch else 5))
        return replay

    def _reduce_and_scatter(self):
        """Use the same scatter completion contract in eager and independent graphs."""
        arguments = (ptr_arg(self.grouped), ptr_arg(self.routes),
                     self.arena.handle, ptr_arg(self.counters))
        if self._sdma is not None:
            arguments += (self._sdma.dev_comm.ptr, ptr_arg(self._sdma.epoch))
        _run_compiled(self.kernels["reduce_scatter"], *arguments, current_stream_arg())
        if (self.tuning.boundary_rendezvous
                and not self.tuning.reduce_sdma_completion_in_combine
                and not self.scatter_ready_fused):
            _run_compiled(self.kernels["scatter_ready"], self.arena.handle,
                          ptr_arg(self.counters), current_stream_arg())

    def _final_combine(self, ids):
        arguments = (ptr_arg(self.partial), ptr_arg(self.shared_out), ptr_arg(self.output))
        if self.tuning.combine_routed_rows:
            # Original E65 IDs have eight routed columns and one shared column.
            # The receive-side T*world x 8 IDs do not have this origin ABI.
            arguments += (ptr_arg(self.counters), ptr_arg(ids))
        else:
            arguments += (self.arena.handle, ptr_arg(self.counters))
        _run_compiled(self.kernels["combine"], *arguments, current_stream_arg())

    def _route_inputs(self):
        if self.route_single is not None:
            with CompilationContext.compile_hints(self.route_single["compile_hints"]):
                _run_compiled(
                    self.route_single["run"], ptr_arg(self.recv_ids),
                    ptr_arg(self.recv_q), ptr_arg(self.recv_s), ptr_arg(self.recv_weights),
                    ptr_arg(self.route_buckets), ptr_arg(self.route_histogram), ptr_arg(self.route_prefix),
                    ptr_arg(self.counts), ptr_arg(self.starts), ptr_arg(self.ends), ptr_arg(self.cursors),
                    ptr_arg(self.routes), ptr_arg(self.inverse), ptr_arg(self.row_weights),
                    ptr_arg(self.a1), ptr_arg(self.s1), ptr_arg(self.route_state), current_stream_arg(),
                )
        elif self.route_fused is not None:
            _run_compiled(self.route_fused["bucket"], ptr_arg(self.recv_ids),
                          ptr_arg(self.routes), ptr_arg(self.inverse),
                          ptr_arg(self.route_buckets), ptr_arg(self.route_histogram),
                          current_stream_arg())
            _run_compiled(self.route_fused["pack"], ptr_arg(self.recv_q), ptr_arg(self.recv_s),
                          ptr_arg(self.recv_weights), ptr_arg(self.route_buckets),
                          ptr_arg(self.route_histogram), ptr_arg(self.counts),
                          ptr_arg(self.starts), ptr_arg(self.ends), ptr_arg(self.cursors),
                          ptr_arg(self.routes), ptr_arg(self.inverse), ptr_arg(self.row_weights),
                          ptr_arg(self.a1), ptr_arg(self.s1), current_stream_arg())
        else:
            self.counts.zero_()
            self.cursors.zero_()
            self.inverse.fill_(-1)
            _run_compiled(self.kernels["count"], ptr_arg(self.recv_ids), ptr_arg(self.counts), current_stream_arg())
            _run_compiled(self.kernels["prefix"], ptr_arg(self.counts), ptr_arg(self.starts), ptr_arg(self.ends), current_stream_arg())
            _run_compiled(self.kernels["assign"], ptr_arg(self.recv_ids), ptr_arg(self.recv_weights),
                          ptr_arg(self.starts), ptr_arg(self.cursors), ptr_arg(self.routes),
                          ptr_arg(self.inverse), ptr_arg(self.row_weights), current_stream_arg())
            _run_compiled(self.pack, ptr_arg(self.recv_q), ptr_arg(self.recv_s),
                          ptr_arg(self.a1), ptr_arg(self.s1), ptr_arg(self.inverse), ptr_arg(self.ends), current_stream_arg())

    def close(self):
        # The owner synchronizes outstanding graphs before releasing the op.
        for replay in self._replay_chains:
            replay.close()
        self._replay_chains.clear()
        if self._shared is not None:
            self._shared.close()
        if self._dispatch is not None:
            self._dispatch.close()
        if self._sdma is not None:
            self._sdma.close()
        self.arena.close()
