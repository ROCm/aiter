# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Accuracy and tuning of unique token dispatch and weighted reduce/P2P scatter.

Run with torch.distributed.run on four gfx1250 GPUs. Routed GEMM1/GEMM2 are
excluded: their already-weighted BF16 outputs are independently synthesized.
By default each candidate includes its production completion boundary.
--components can time dispatch or rendezvous as a single-kernel graph, with
preparation and final completion outside timing. Tail candidates also test
dense SDMA signals followed by combine, without a second rendezvous.
Overlap mode captures one graph per branch and replays each on its own masked
stream, so the default HIP graph executor cannot flatten both branches into
one replay queue.
"""

import argparse
import json
import ctypes
import inspect
import itertools
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace

import aiter
import torch
import torch.distributed as dist
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.arena import (
    SymmetricArena, _ArenaLayout, _cco_alloc_bytes,
)
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.types import _from_gpu_ptr
from aiter.ops.flydsl.kernels.tensor_shim import (
    _run_compiled, current_stream_arg, ptr_arg,
)
from aiter.ops.flydsl.kernels.uniq_comm.reduce_scatter import (
    build_ring_reduce_scatter, build_tdm_reduce_scatter,
)
from aiter.ops.flydsl.kernels.uniq_comm.dispatch import build_tdm_dispatch
from aiter.ops.flydsl.kernels.uniq_comm.dispatch_sdma import build_sdma_dispatch
from aiter.ops.flydsl.kernels.uniq_comm.quant_preshuffle import build_quant_preshuffle
from aiter.ops.flydsl.kernels.uniq_comm.reduce_scatter_sdma import build_sdma_reduce_scatter
from aiter.ops.flydsl.kernels.uniq_comm.reduce_scatter_direct_tdm import build_direct_tdm_reduce_scatter
from aiter.ops.flydsl.kernels.uniq_comm.combine_routed import build_routed_combine
from aiter.ops.flydsl.kernels.uniq_comm.reduce_scatter_sparse import build_sparse_ring_reduce_scatter
from aiter.ops.flydsl.kernels.uniq_comm.reduce_scatter_wave import build_wave_reduce_scatter
from aiter.ops.flydsl.uniq_sdma import SdmaContext, prepare_sdma
from aiter.ops.flydsl.uniq_moe_gfx1250 import (
    DEFAULT_TUNING, UniqueCommTuning, _MaskedStream, _quant_shared_options, build_kernels, role_cu_masks,
    unique_arena_layout,
)
from aiter.test_common import benchmark, checkAllclose, run_perftest
from op_tests.multigpu_tests.bench_mega_moe import Dist, _import_mori_comm
from op_tests.test_mega_moe_uniq_local import (
    CANARY_BYTES, SharedCase, add_metrics, check_canaries, exact, guarded, make_routing,
    timed_component,
    select_candidates, summarize, timed,
)


SUPPORTED_GFX = ["gfx1250"]
DISPATCH_CONFIGS = {
    "baseline": {},
    "production": {name: getattr(DEFAULT_TUNING, name) for name in (
        "dispatch_threads", "dispatch_workers", "dispatch_lane_metadata", "dispatch_flat")},
    "lane_metadata": dict(dispatch_lane_metadata=True, dispatch_flat=True),
    "w1024": dict(dispatch_lane_metadata=True, dispatch_flat=True, dispatch_workers=1024),
    "w2048": dict(dispatch_lane_metadata=True, dispatch_flat=True, dispatch_workers=2048),
    "t256_w1024": dict(dispatch_lane_metadata=True, dispatch_flat=True,
                       dispatch_threads=256, dispatch_workers=1024),
    "t256_w2048": dict(dispatch_lane_metadata=True, dispatch_flat=True,
                       dispatch_threads=256, dispatch_workers=2048),
    "tdm_m2": dict(tdm_m=2), "tdm_m4": dict(tdm_m=4), "tdm_m8": dict(tdm_m=8),
    "sdma_q4_c256": dict(dispatch_sdma_rows=256, dispatch_sdma_queues=4),
    "sdma_q4_c1024": dict(dispatch_sdma_rows=1024, dispatch_sdma_queues=4),
    "sdma_q4_c2048": dict(dispatch_sdma_rows=2048, dispatch_sdma_queues=4),
    "sdma_q4_c8192": dict(dispatch_sdma_rows=8192, dispatch_sdma_queues=4),
}
if "dispatch_register_reuse" in inspect.signature(build_kernels).parameters:
    DISPATCH_CONFIGS['reg_reuse_t128w1024'] = {'dispatch_register_reuse': True, 'dispatch_threads': 128, 'dispatch_workers': 1024}
    DISPATCH_CONFIGS['reg_reuse_t128w2048'] = {'dispatch_register_reuse': True, 'dispatch_threads': 128, 'dispatch_workers': 2048}
    DISPATCH_CONFIGS['reg_reuse_t256w1024'] = {'dispatch_register_reuse': True, 'dispatch_threads': 256, 'dispatch_workers': 1024}
if "metadata_vector" in inspect.signature(build_sdma_dispatch).parameters:
    DISPATCH_CONFIGS['sdma_metavec_v4m128t256'] = {'dispatch_sdma_rows': 1024, 'dispatch_sdma_queues': 4, 'dispatch_separate_ready': True, 'dispatch_dense_chunks': True, 'dispatch_warp_comm': True, 'dispatch_sdma_copy_payload': False, 'dispatch_payload_published': True, 'dispatch_origin_alias': True, 'dispatch_completed_boundary': True, 'dispatch_scales_published': True, 'dispatch_sdma_threads': 256, 'dispatch_sdma_stage_rows': 128, 'dispatch_metadata_vector': 4}
    DISPATCH_CONFIGS['sdma_metavec_v4m256t512'] = {'dispatch_sdma_rows': 1024, 'dispatch_sdma_queues': 4, 'dispatch_separate_ready': True, 'dispatch_dense_chunks': True, 'dispatch_warp_comm': True, 'dispatch_sdma_copy_payload': False, 'dispatch_payload_published': True, 'dispatch_origin_alias': True, 'dispatch_completed_boundary': True, 'dispatch_scales_published': True, 'dispatch_sdma_threads': 512, 'dispatch_sdma_stage_rows': 256, 'dispatch_metadata_vector': 4}
    DISPATCH_CONFIGS['sdma_metavec_v8m256t256'] = {'dispatch_sdma_rows': 1024, 'dispatch_sdma_queues': 4, 'dispatch_separate_ready': True, 'dispatch_dense_chunks': True, 'dispatch_warp_comm': True, 'dispatch_sdma_copy_payload': False, 'dispatch_payload_published': True, 'dispatch_origin_alias': True, 'dispatch_completed_boundary': True, 'dispatch_scales_published': True, 'dispatch_sdma_threads': 256, 'dispatch_sdma_stage_rows': 256, 'dispatch_metadata_vector': 8}
if "submit_batch_mode" in inspect.signature(build_sdma_dispatch).parameters:
    DISPATCH_CONFIGS['sdma_pub_batch1'] = {'dispatch_sdma_rows': 1024, 'dispatch_sdma_queues': 4, 'dispatch_separate_ready': True, 'dispatch_dense_chunks': True, 'dispatch_warp_comm': True, 'dispatch_sdma_copy_payload': False, 'dispatch_payload_published': True, 'dispatch_origin_alias': True, 'dispatch_completed_boundary': True, 'dispatch_scales_published': True, 'dispatch_sdma_threads': 512, 'dispatch_sdma_stage_rows': 128, 'dispatch_submit_batch_mode': 1}
    DISPATCH_CONFIGS['sdma_pub_batch2'] = {'dispatch_sdma_rows': 1024, 'dispatch_sdma_queues': 4, 'dispatch_separate_ready': True, 'dispatch_dense_chunks': True, 'dispatch_warp_comm': True, 'dispatch_sdma_copy_payload': False, 'dispatch_payload_published': True, 'dispatch_origin_alias': True, 'dispatch_completed_boundary': True, 'dispatch_scales_published': True, 'dispatch_sdma_threads': 512, 'dispatch_sdma_stage_rows': 128, 'dispatch_submit_batch_mode': 2}
    DISPATCH_CONFIGS['sdma_pub_batch3'] = {'dispatch_sdma_rows': 1024, 'dispatch_sdma_queues': 4, 'dispatch_separate_ready': True, 'dispatch_dense_chunks': True, 'dispatch_warp_comm': True, 'dispatch_sdma_copy_payload': False, 'dispatch_payload_published': True, 'dispatch_origin_alias': True, 'dispatch_completed_boundary': True, 'dispatch_scales_published': True, 'dispatch_sdma_threads': 512, 'dispatch_sdma_stage_rows': 128, 'dispatch_submit_batch_mode': 3}
if "dense_chunks" in inspect.signature(build_sdma_dispatch).parameters:
    DISPATCH_CONFIGS['sdma_dense_c512'] = {'dispatch_sdma_rows': 512, 'dispatch_sdma_queues': 4, 'dispatch_separate_ready': True, 'dispatch_dense_chunks': True}
    DISPATCH_CONFIGS['sdma_dense_c1024'] = {'dispatch_sdma_rows': 1024, 'dispatch_sdma_queues': 4, 'dispatch_separate_ready': True, 'dispatch_dense_chunks': True}
    DISPATCH_CONFIGS['sdma_dense_c2048'] = {'dispatch_sdma_rows': 2048, 'dispatch_sdma_queues': 4, 'dispatch_separate_ready': True, 'dispatch_dense_chunks': True}
if "scales_published" in inspect.signature(build_sdma_dispatch).parameters:
    DISPATCH_CONFIGS['sdma_metadata_m32t256'] = {'dispatch_sdma_rows': 1024, 'dispatch_sdma_queues': 4, 'dispatch_separate_ready': True, 'dispatch_dense_chunks': True, 'dispatch_warp_comm': True, 'dispatch_sdma_copy_payload': False, 'dispatch_payload_published': True, 'dispatch_origin_alias': True, 'dispatch_completed_boundary': True, 'dispatch_scales_published': True, 'dispatch_sdma_threads': 256, 'dispatch_sdma_stage_rows': 32}
    DISPATCH_CONFIGS['sdma_metadata_m64t256'] = {'dispatch_sdma_rows': 1024, 'dispatch_sdma_queues': 4, 'dispatch_separate_ready': True, 'dispatch_dense_chunks': True, 'dispatch_warp_comm': True, 'dispatch_sdma_copy_payload': False, 'dispatch_payload_published': True, 'dispatch_origin_alias': True, 'dispatch_completed_boundary': True, 'dispatch_scales_published': True, 'dispatch_sdma_threads': 256, 'dispatch_sdma_stage_rows': 64}
    DISPATCH_CONFIGS['sdma_metadata_m128t512'] = {'dispatch_sdma_rows': 1024, 'dispatch_sdma_queues': 4, 'dispatch_separate_ready': True, 'dispatch_dense_chunks': True, 'dispatch_warp_comm': True, 'dispatch_sdma_copy_payload': False, 'dispatch_payload_published': True, 'dispatch_origin_alias': True, 'dispatch_completed_boundary': True, 'dispatch_scales_published': True, 'dispatch_sdma_threads': 512, 'dispatch_sdma_stage_rows': 128}
if "scales_published" in inspect.signature(build_sdma_dispatch).parameters:
    DISPATCH_CONFIGS['sdma_completed_c1024s0'] = {'dispatch_sdma_rows': 1024, 'dispatch_sdma_queues': 4, 'dispatch_separate_ready': True, 'dispatch_dense_chunks': True, 'dispatch_warp_comm': True, 'dispatch_sdma_copy_payload': False, 'dispatch_payload_published': True, 'dispatch_origin_alias': True, 'dispatch_completed_boundary': True, 'dispatch_scales_published': False}
    DISPATCH_CONFIGS['sdma_completed_c2048s0'] = {'dispatch_sdma_rows': 2048, 'dispatch_sdma_queues': 4, 'dispatch_separate_ready': True, 'dispatch_dense_chunks': True, 'dispatch_warp_comm': True, 'dispatch_sdma_copy_payload': False, 'dispatch_payload_published': True, 'dispatch_origin_alias': True, 'dispatch_completed_boundary': True, 'dispatch_scales_published': False}
    DISPATCH_CONFIGS['sdma_completed_c1024s1'] = {'dispatch_sdma_rows': 1024, 'dispatch_sdma_queues': 4, 'dispatch_separate_ready': True, 'dispatch_dense_chunks': True, 'dispatch_warp_comm': True, 'dispatch_sdma_copy_payload': False, 'dispatch_payload_published': True, 'dispatch_origin_alias': True, 'dispatch_completed_boundary': True, 'dispatch_scales_published': True}
if "payload_published" in inspect.signature(build_sdma_dispatch).parameters:
    DISPATCH_CONFIGS['sdma_origin_c1024'] = {'dispatch_sdma_rows': 1024, 'dispatch_sdma_queues': 4, 'dispatch_separate_ready': True, 'dispatch_dense_chunks': True, 'dispatch_warp_comm': True, 'dispatch_sdma_copy_payload': False, 'dispatch_payload_published': True, 'dispatch_origin_alias': True}
    DISPATCH_CONFIGS['sdma_origin_c2048'] = {'dispatch_sdma_rows': 2048, 'dispatch_sdma_queues': 4, 'dispatch_separate_ready': True, 'dispatch_dense_chunks': True, 'dispatch_warp_comm': True, 'dispatch_sdma_copy_payload': False, 'dispatch_payload_published': True, 'dispatch_origin_alias': True}
    DISPATCH_CONFIGS['sdma_origin_c8192'] = {'dispatch_sdma_rows': 8192, 'dispatch_sdma_queues': 4, 'dispatch_separate_ready': True, 'dispatch_dense_chunks': True, 'dispatch_warp_comm': True, 'dispatch_sdma_copy_payload': False, 'dispatch_payload_published': True, 'dispatch_origin_alias': True}
if "stage_prefetch" in inspect.signature(build_sdma_dispatch).parameters:
    DISPATCH_CONFIGS['sdma_stage_t128m16p4'] = {'dispatch_sdma_rows': 2048, 'dispatch_sdma_queues': 4, 'dispatch_separate_ready': True, 'dispatch_dense_chunks': True, 'dispatch_warp_comm': True, 'dispatch_sdma_threads': 128, 'dispatch_sdma_stage_rows': 16, 'dispatch_stage_prefetch': 4}
    DISPATCH_CONFIGS['sdma_stage_t256m16p2'] = {'dispatch_sdma_rows': 2048, 'dispatch_sdma_queues': 4, 'dispatch_separate_ready': True, 'dispatch_dense_chunks': True, 'dispatch_warp_comm': True, 'dispatch_sdma_threads': 256, 'dispatch_sdma_stage_rows': 16, 'dispatch_stage_prefetch': 2}
    DISPATCH_CONFIGS['sdma_stage_t256m32p4'] = {'dispatch_sdma_rows': 2048, 'dispatch_sdma_queues': 4, 'dispatch_separate_ready': True, 'dispatch_dense_chunks': True, 'dispatch_warp_comm': True, 'dispatch_sdma_threads': 256, 'dispatch_sdma_stage_rows': 32, 'dispatch_stage_prefetch': 4}
if "warp_comm" in inspect.signature(build_sdma_dispatch).parameters:
    DISPATCH_CONFIGS['sdma_peerwave_c512'] = {'dispatch_sdma_rows': 512, 'dispatch_sdma_queues': 4, 'dispatch_separate_ready': True, 'dispatch_dense_chunks': True, 'dispatch_warp_comm': True}
    DISPATCH_CONFIGS['sdma_peerwave_c1024'] = {'dispatch_sdma_rows': 1024, 'dispatch_sdma_queues': 4, 'dispatch_separate_ready': True, 'dispatch_dense_chunks': True, 'dispatch_warp_comm': True}
    DISPATCH_CONFIGS['sdma_peerwave_c2048'] = {'dispatch_sdma_rows': 2048, 'dispatch_sdma_queues': 4, 'dispatch_separate_ready': True, 'dispatch_dense_chunks': True, 'dispatch_warp_comm': True}
if "boundary_ready" in inspect.signature(build_sdma_dispatch).parameters:
    DISPATCH_CONFIGS['sdma_boundary_q8c1024'] = {'dispatch_sdma_rows': 1024, 'dispatch_sdma_queues': 8, 'dispatch_separate_ready': True}
    DISPATCH_CONFIGS['sdma_boundary_q8c2048'] = {'dispatch_sdma_rows': 2048, 'dispatch_sdma_queues': 8, 'dispatch_separate_ready': True}
    DISPATCH_CONFIGS['sdma_boundary_q4c512'] = {'dispatch_sdma_rows': 512, 'dispatch_sdma_queues': 4, 'dispatch_separate_ready': True}
    for _chunk in (256, 1024, 8192):
        DISPATCH_CONFIGS[f"sdma_boundary_c{_chunk}"] = dict(
            dispatch_sdma_rows=_chunk, dispatch_sdma_queues=4,
            dispatch_separate_ready=True)
if "lane_metadata" in inspect.signature(build_tdm_dispatch).parameters:
    for _tile in (2, 4, 8):
        DISPATCH_CONFIGS[f"tdm_lane_m{_tile}"] = dict(tdm_m=_tile, tdm_lane_metadata=True)
REDUCE_CONFIGS = {
    "production": dict(
        direct_tdm_production=True,
        fused_rendezvous=DEFAULT_TUNING.reduce_fused_rendezvous,
        completion_group=0, arrival_bits=32, release_only=True,
        sparse_partial=bool(DEFAULT_TUNING.combine_routed_rows),
        sdma_queues=DEFAULT_TUNING.reduce_sdma_queues,
        sdma_chunk_rows=DEFAULT_TUNING.reduce_sdma_chunk_rows,
        sdma_workers=DEFAULT_TUNING.reduce_sdma_workers,
        sdma_tile_m=DEFAULT_TUNING.reduce_sdma_tile_m,
        sdma_chunk_h=DEFAULT_TUNING.reduce_sdma_chunk_h,
        sdma_interleave=DEFAULT_TUNING.reduce_sdma_interleave_origins,
        sdma_alias=DEFAULT_TUNING.reduce_sdma_alias_storage,
        sdma_input_cpol=22, sdma_fast_index=True),
    "legacy_sdma": dict(sdma_queues=4, sdma_chunk_rows=512, sdma_workers=1024,
                        sdma_tile_m=4, sdma_chunk_h=1024, sdma_interleave=True),
    "baseline": {},
    "w1024": dict(reduce_workers=1024),
    "w2048": dict(reduce_workers=2048),
    "w4096": dict(reduce_workers=4096),
    "t64_w2048": dict(reduce_threads=64, reduce_workers=2048),
    "t256_w2048": dict(reduce_threads=256, reduce_workers=2048),
    "tdm_m2": dict(tdm_m=2), "tdm_m4": dict(tdm_m=4), "tdm_m8": dict(tdm_m=8),
    "ring_m2h512": dict(tdm_m=2, ring_h=512),
    "ring_m4h512": dict(tdm_m=4, ring_h=512),
    "ring_m4h1024": dict(tdm_m=4, ring_h=1024),
    "ring_m8h1024": dict(tdm_m=8, ring_h=1024),
    "ring_m4h1792": dict(tdm_m=4, ring_h=1792),
    "ring_m8h1792": dict(tdm_m=8, ring_h=1792),
    "ring_m2h3584": dict(tdm_m=2, ring_h=3584),
    "ring_m4h3584": dict(tdm_m=4, ring_h=3584),
    "data_prefetch": dict(reduce_data_prefetch=True),
    "data_prefetch_w2048": dict(reduce_data_prefetch=True, reduce_workers=2048),
    "prefetch_ring_m8h1024": dict(tdm_m=8, ring_h=1024, reduce_data_prefetch=True),
    "prefetch_ring_m4h512": dict(tdm_m=4, ring_h=512, reduce_data_prefetch=True),
    "sdma_q4c512": dict(sdma_queues=4, sdma_chunk_rows=512),
    "sdma_q4c1024": dict(sdma_queues=4, sdma_chunk_rows=1024),
    "sdma_q4c2048": dict(sdma_queues=4, sdma_chunk_rows=2048),
    "sdma_q4c4096": dict(sdma_queues=4, sdma_chunk_rows=4096),
    "sparse_m8h1024": dict(tdm_m=8, ring_h=1024, sparse_routes=True),
    "sparse_m4h1024": dict(tdm_m=4, ring_h=1024, sparse_routes=True),
    "oob_m4h1024": dict(tdm_m=4, ring_h=1024, mask_oob_routes=True),
    "oob_m8h1024": dict(tdm_m=8, ring_h=1024, mask_oob_routes=True),
    "sparse_m4full": dict(tdm_m=4, full_h=True, sparse_routes=True),
    "oob_m4full": dict(tdm_m=4, full_h=True, mask_oob_routes=True),
    "late_ring_m8h1024": dict(tdm_m=8, ring_h=1024, late_tensor_wait=True),
    "late_sparse_m4h1024": dict(tdm_m=4, ring_h=1024,
                               sparse_routes=True, late_tensor_wait=True),
    "late_oob_m4h1024": dict(tdm_m=4, ring_h=1024,
                            mask_oob_routes=True, late_tensor_wait=True),
    "sdma_interleave_c1024": dict(sdma_queues=4, sdma_chunk_rows=1024,
                                  sdma_interleave=True),
    "sdma_interleave_c1024w1024": dict(sdma_queues=4, sdma_chunk_rows=1024,
                                       sdma_interleave=True, sdma_workers=1024),
    "wave_m4full": dict(wave_m=4),
    "wave_m4w64": dict(wave_m=4, reduce_workers=64),
    "wave_m8w64": dict(wave_m=8, reduce_workers=64),
    "wave_m4w64u1": dict(wave_m=4, reduce_workers=64, wave_unroll=1),
    "wave_m4w64i1": dict(wave_m=4, reduce_workers=64, wave_interleave=True),
    "wave_m8w64i1": dict(wave_m=8, reduce_workers=64, wave_interleave=True),
    "wave_m4w512": dict(wave_m=4, reduce_workers=512),
    "wave_m4w1024": dict(wave_m=4, reduce_workers=1024),
    "wave_m4w2048": dict(wave_m=4, reduce_workers=2048),
    "wave_m8w1024": dict(wave_m=8, reduce_workers=1024),
    "wave_m4w1024u1": dict(wave_m=4, reduce_workers=1024, wave_unroll=1),
    "wave_m4w1024i1": dict(wave_m=4, reduce_workers=1024, wave_interleave=True),
}
REDUCE_CONFIGS["scatter_ready_separate"] = {
    **REDUCE_CONFIGS["production"], "fused_rendezvous": False,
}
for _group in (0, 64, 128):
    REDUCE_CONFIGS[f"fused_ready_g{_group}"] = {
        **REDUCE_CONFIGS["production"],
        "fused_rendezvous": True,
        "completion_group": _group,
    }
for _name, _group, _bits, _pad in (
        ("fused_release64", 0, 64, False),
        ("fused_release32", 0, 32, False),
        ("fused_release32_g64pad", 64, 32, True)):
    REDUCE_CONFIGS[_name] = {
        **REDUCE_CONFIGS["production"], "fused_rendezvous": True,
        "completion_group": _group, "arrival_bits": _bits,
        "release_only": True, "padded_arrivals": _pad,
    }
for _buffers in (2, 4):
    for _group in (0, 64):
        REDUCE_CONFIGS[f"fused_p{_buffers}_g{_group}"] = {
            **REDUCE_CONFIGS["production"], "fused_rendezvous": True,
            "completion_group": _group, "arrival_bits": 32,
            "release_only": True, "padded_arrivals": _group > 0,
            "dense_task_buffers": _buffers,
        }
if "gather_input" in inspect.signature(build_sdma_reduce_scatter).parameters:
    REDUCE_CONFIGS['gather_h1024_tdm'] = {'sdma_queues': 4, 'sdma_chunk_rows': 512, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_gather': True, 'sdma_vmem': False}
    REDUCE_CONFIGS['gather_h1024_vmem'] = {'sdma_queues': 4, 'sdma_chunk_rows': 512, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_gather': True, 'sdma_vmem': True}
    REDUCE_CONFIGS['gather_h512_vmem'] = {'sdma_queues': 4, 'sdma_chunk_rows': 512, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 512, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_gather': True, 'sdma_vmem': True}
if "store_vmem" in inspect.signature(build_sdma_reduce_scatter).parameters:
    for _name, _m, _workers in (("vmem_m4w512", 4, 512),
                                ("vmem_m4w1024", 4, 1024),
                                ("vmem_m8w1024", 8, 1024)):
        REDUCE_CONFIGS[_name] = dict(
            sdma_queues=4, sdma_chunk_rows=512, sdma_workers=_workers,
            sdma_tile_m=_m, sdma_chunk_h=1024, sdma_interleave=True,
            sdma_vmem=True)
if "shared_input" in inspect.signature(build_tdm_dispatch).parameters:
    for _tile_m in (1, 2, 4):
        DISPATCH_CONFIGS[f"shared_input_m{_tile_m}"] = dict(tdm_m=_tile_m, tdm_shared_input=True)
if "warp_comm" in inspect.signature(build_sdma_reduce_scatter).parameters:
    for _chunk in (256, 512, 1024):
        REDUCE_CONFIGS[f"peerwave_c{_chunk}"] = dict(
            sdma_queues=4, sdma_chunk_rows=_chunk, sdma_workers=1024,
            sdma_tile_m=4, sdma_chunk_h=1024, sdma_interleave=True,
            sdma_alias=True, sdma_warp_comm=True)
if "comm_queue_pages" in inspect.signature(build_sdma_reduce_scatter).parameters:
    REDUCE_CONFIGS['m4ready_q8c256'] = {'sdma_queues': 8, 'sdma_chunk_rows': 256, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_queue_pages': 2}
    REDUCE_CONFIGS['m4ready_q8c512'] = {'sdma_queues': 8, 'sdma_chunk_rows': 512, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_queue_pages': 2}
    REDUCE_CONFIGS['m4ready_q8c1024'] = {'sdma_queues': 8, 'sdma_chunk_rows': 1024, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_queue_pages': 2}
if "split_queue_pages" in inspect.signature(build_sdma_reduce_scatter).parameters:
    REDUCE_CONFIGS["production_q8"] = {**REDUCE_CONFIGS["production"], "sdma_queues": 8}
    REDUCE_CONFIGS['m4ready_q8split_c1024'] = {'sdma_queues': 8, 'sdma_chunk_rows': 1024, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_split_queue_pages': 2}
    REDUCE_CONFIGS['m4ready_q8split_c2048'] = {'sdma_queues': 8, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_split_queue_pages': 2}
    REDUCE_CONFIGS['m4ready_q8split_c4096'] = {'sdma_queues': 8, 'sdma_chunk_rows': 4096, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_split_queue_pages': 2}
if "queue_bank" in inspect.signature(build_sdma_reduce_scatter).parameters:
    REDUCE_CONFIGS["production_q8"] = {**REDUCE_CONFIGS["production"], "sdma_queues": 8}
    REDUCE_CONFIGS['reduce_q8bank1_c2048'] = {'sdma_queues': 8, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_queue_bank': 1}
    REDUCE_CONFIGS['reduce_q8bank2_c2048'] = {'sdma_queues': 8, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_queue_bank': 2}
    REDUCE_CONFIGS['reduce_q8bank3_c2048'] = {'sdma_queues': 8, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_queue_bank': 3}
if "direct_peer_xor" in inspect.signature(build_sdma_reduce_scatter).parameters:
    REDUCE_CONFIGS['reduce_hybrid_xor1_c2048'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_direct_peer_xor': 1}
    REDUCE_CONFIGS['reduce_hybrid_xor2_c2048'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_direct_peer_xor': 2}
    REDUCE_CONFIGS['reduce_hybrid_xor3_c2048'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_direct_peer_xor': 3}
if "source_plane_padding" in inspect.signature(build_sdma_reduce_scatter).parameters:
    REDUCE_CONFIGS['reduce_sourcepad8192_c2048'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_source_plane_padding': 8192}
    REDUCE_CONFIGS['reduce_sourcepad65536_c2048'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_source_plane_padding': 65536}
    REDUCE_CONFIGS['reduce_sourcepad262144_c2048'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_source_plane_padding': 262144}
if "producer_pipeline" in inspect.signature(build_sdma_reduce_scatter).parameters:
    REDUCE_CONFIGS['reduce_sdma_source_pipe_m8w512'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 512, 'sdma_tile_m': 8, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': False, 'sdma_tile_ready': False, 'sdma_vmem_output': False, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_direct_tdm': False, 'sdma_direct_pipeline': False, 'sdma_producer_pipeline': True}
    REDUCE_CONFIGS['reduce_sdma_source_pipe_m8w1024'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 8, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': False, 'sdma_tile_ready': False, 'sdma_vmem_output': False, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_direct_tdm': False, 'sdma_direct_pipeline': False, 'sdma_producer_pipeline': True}
    REDUCE_CONFIGS['reduce_sdma_source_pipe_m8w2048'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 2048, 'sdma_tile_m': 8, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': False, 'sdma_tile_ready': False, 'sdma_vmem_output': False, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_direct_tdm': False, 'sdma_direct_pipeline': False, 'sdma_producer_pipeline': True}
if "direct_pipeline" in inspect.signature(build_sdma_reduce_scatter).parameters:
    REDUCE_CONFIGS['reduce_direct_pipe_m8w512'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 512, 'sdma_tile_m': 8, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': False, 'sdma_tile_ready': False, 'sdma_vmem_output': False, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_direct_tdm': True, 'sdma_direct_pipeline': True}
    REDUCE_CONFIGS['reduce_direct_pipe_m8w1024'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 8, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': False, 'sdma_tile_ready': False, 'sdma_vmem_output': False, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_direct_tdm': True, 'sdma_direct_pipeline': True}
    REDUCE_CONFIGS['reduce_direct_pipe_m8w2048'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 2048, 'sdma_tile_m': 8, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': False, 'sdma_tile_ready': False, 'sdma_vmem_output': False, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_direct_tdm': True, 'sdma_direct_pipeline': True}
if "direct_tdm" in inspect.signature(build_sdma_reduce_scatter).parameters:
    REDUCE_CONFIGS['reduce_direct_tdm_m16h512'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 16, 'sdma_chunk_h': 512, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': False, 'sdma_tile_ready': False, 'sdma_vmem_output': False, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_direct_tdm': True}
    REDUCE_CONFIGS['reduce_direct_tdm_m16h1024'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 16, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': False, 'sdma_tile_ready': False, 'sdma_vmem_output': False, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_direct_tdm': True}
    REDUCE_CONFIGS['reduce_direct_tdm_m32h512'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 32, 'sdma_chunk_h': 512, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': False, 'sdma_tile_ready': False, 'sdma_vmem_output': False, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_direct_tdm': True}
    REDUCE_CONFIGS['reduce_direct_tdm_m4h1024'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': False, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_direct_tdm': True}
    REDUCE_CONFIGS['reduce_direct_tdm_m8h1024'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 8, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': False, 'sdma_tile_ready': False, 'sdma_vmem_output': False, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_direct_tdm': True}
    REDUCE_CONFIGS['reduce_direct_tdm_m8h1792'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 8, 'sdma_chunk_h': 1792, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': False, 'sdma_tile_ready': False, 'sdma_vmem_output': False, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_direct_tdm': True}
if "direct_vmem" in inspect.signature(build_sdma_reduce_scatter).parameters:
    REDUCE_CONFIGS['reduce_direct_deferred_w1024'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_direct_vmem': True}
    REDUCE_CONFIGS['reduce_direct_deferred_w2048'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 2048, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_direct_vmem': True}
    REDUCE_CONFIGS['reduce_direct_deferred_w4096'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 4096, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_direct_vmem': True}
if "queue_contiguous" in inspect.signature(build_sdma_reduce_scatter).parameters:
    REDUCE_CONFIGS['reduce_qcontiguous_c1024'] = {'sdma_queues': 4, 'sdma_chunk_rows': 1024, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_queue_contiguous': True}
    REDUCE_CONFIGS['reduce_qcontiguous_c2048'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_queue_contiguous': True}
    REDUCE_CONFIGS['reduce_qcontiguous_c4096'] = {'sdma_queues': 4, 'sdma_chunk_rows': 4096, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_queue_contiguous': True}
if "pull_sdma" in inspect.signature(build_sdma_reduce_scatter).parameters:
    REDUCE_CONFIGS['reduce_sdma_pull_c1024'] = {'sdma_queues': 4, 'sdma_chunk_rows': 1024, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_pull': True}
    REDUCE_CONFIGS['reduce_sdma_pull_c2048'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_pull': True}
    REDUCE_CONFIGS['reduce_sdma_pull_c4096'] = {'sdma_queues': 4, 'sdma_chunk_rows': 4096, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_pull': True}
if "output_cpol" in inspect.signature(build_sdma_reduce_scatter).parameters:
    REDUCE_CONFIGS['reduce_syswrite24_c2048'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_output_cpol': 24}
    REDUCE_CONFIGS['reduce_syswrite26_c2048'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_output_cpol': 26}
    REDUCE_CONFIGS['reduce_syswrite28_c2048'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_output_cpol': 28}
if "output_cpol" in inspect.signature(build_sdma_reduce_scatter).parameters:
    REDUCE_CONFIGS['reduce_syswrite27_c2048'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_output_cpol': 27}
    REDUCE_CONFIGS['reduce_syswrite29_c2048'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_output_cpol': 29}
    REDUCE_CONFIGS['reduce_syswrite31_c2048'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_output_cpol': 31}
if "hybrid_vmem_quarters" in inspect.signature(build_sdma_reduce_scatter).parameters:
    REDUCE_CONFIGS['reduce_hybrid_vmem1of4_c2048'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_hybrid_quarters': 1}
    REDUCE_CONFIGS['reduce_hybrid_vmem2of4_c2048'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_hybrid_quarters': 2}
    REDUCE_CONFIGS['reduce_hybrid_vmem3of4_c2048'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True, 'sdma_hybrid_quarters': 3}
if "diagnostic_mode" in inspect.signature(build_sdma_reduce_scatter).parameters:
    REDUCE_CONFIGS['reduce_privatebanks1_c2048'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True}
    REDUCE_CONFIGS['reduce_privatebanks2_c2048'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True}
    REDUCE_CONFIGS['reduce_privatebanks3_c2048'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True}
if "diagnostic_mode" in inspect.signature(build_sdma_reduce_scatter).parameters:
    REDUCE_CONFIGS['reduce_enginebanks1_c2048'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True}
    REDUCE_CONFIGS['reduce_enginebanks2_c2048'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True}
    REDUCE_CONFIGS['reduce_enginebanks3_c2048'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True}
if "diagnostic_mode" in inspect.signature(build_sdma_reduce_scatter).parameters:
    REDUCE_CONFIGS['reduce_resident_w2048'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 2048, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True}
    REDUCE_CONFIGS['reduce_resident_w4096'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 4096, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True}
    REDUCE_CONFIGS['reduce_resident_w8192'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 8192, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_input_cpol': 22, 'sdma_fast_index': True}
if "specialized_live_count" in inspect.signature(build_sdma_reduce_scatter).parameters:
    REDUCE_CONFIGS['reduce_fixed2prefetch0'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_specialized_live_count': 2, 'sdma_specialized_prefetch': False}
    REDUCE_CONFIGS['reduce_fixed2prefetch1'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_specialized_live_count': 2, 'sdma_specialized_prefetch': True}
    REDUCE_CONFIGS['reduce_fixed3prefetch1'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_specialized_live_count': 3, 'sdma_specialized_prefetch': True}
if "wave_ready" in inspect.signature(build_sdma_reduce_scatter).parameters:
    REDUCE_CONFIGS['wave_ready_m4issue0'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_wave_ready': True, 'sdma_row_ready': False, 'sdma_issue_barrier': False}
    REDUCE_CONFIGS['wave_ready_m1issue0'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_wave_ready': True, 'sdma_row_ready': True, 'sdma_issue_barrier': False}
    REDUCE_CONFIGS['wave_ready_m1issue1'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_wave_ready': True, 'sdma_row_ready': True, 'sdma_issue_barrier': True}
if "vmem_output" in inspect.signature(build_sdma_reduce_scatter).parameters:
    REDUCE_CONFIGS['ready_c2048h1792v0full'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1792, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': False, 'sdma_full_h_walk': True}
    REDUCE_CONFIGS['ready_c2048h1792v1full'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1792, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_full_h_walk': True}
    REDUCE_CONFIGS['ready_c2048h3584v0full'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 3584, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': False, 'sdma_full_h_walk': True}
if "vmem_output" in inspect.signature(build_sdma_reduce_scatter).parameters:
    REDUCE_CONFIGS['ready_c2048h1024v1all0'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_full_h_walk': False}
    REDUCE_CONFIGS['ready_c2048h7168v1all1'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 7168, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': True, 'sdma_full_h_walk': True}
    REDUCE_CONFIGS['ready_c2048h7168v0all1'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 7168, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True, 'sdma_vmem_output': False, 'sdma_full_h_walk': True}
if "tile_ready" in inspect.signature(build_sdma_reduce_scatter).parameters:
    REDUCE_CONFIGS['m4ready_c2048'] = {'sdma_queues': 4, 'sdma_chunk_rows': 2048, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True}
    REDUCE_CONFIGS['m4ready_c4096'] = {'sdma_queues': 4, 'sdma_chunk_rows': 4096, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True}
    REDUCE_CONFIGS['m4ready_c8192'] = {'sdma_queues': 4, 'sdma_chunk_rows': 8192, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True}
    REDUCE_CONFIGS['m4ready_c256'] = {'sdma_queues': 4, 'sdma_chunk_rows': 256, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True}
    REDUCE_CONFIGS['m4ready_c512'] = {'sdma_queues': 4, 'sdma_chunk_rows': 512, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True}
    REDUCE_CONFIGS['m4ready_c1024'] = {'sdma_queues': 4, 'sdma_chunk_rows': 1024, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_warp_comm': True, 'sdma_tile_ready': True}
if "doorbell_batch" in inspect.signature(build_sdma_reduce_scatter).parameters:
    REDUCE_CONFIGS["dbb2c256"] = {'sdma_queues': 4, 'sdma_chunk_rows': 256, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_doorbell_batch': 2}
    REDUCE_CONFIGS["dbb2c512"] = {'sdma_queues': 4, 'sdma_chunk_rows': 512, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_doorbell_batch': 2}
    REDUCE_CONFIGS["dbb4c512"] = {'sdma_queues': 4, 'sdma_chunk_rows': 512, 'sdma_workers': 1024, 'sdma_tile_m': 4, 'sdma_chunk_h': 1024, 'sdma_interleave': True, 'sdma_alias': True, 'sdma_doorbell_batch': 4}
if "cooperative_row" in inspect.signature(build_sdma_reduce_scatter).parameters:
    for _workers in (512, 1024, 2048):
        REDUCE_CONFIGS[f"cooprow_w{_workers}"] = dict(
            sdma_queues=4, sdma_chunk_rows=512, sdma_workers=_workers,
            sdma_tile_m=1, sdma_chunk_h=7168, sdma_interleave=True,
            sdma_alias=True, sdma_cooperative_row=True)
if "mix_bf16" in inspect.signature(build_sdma_reduce_scatter).parameters:
    for _parts in (1, 2, 4):
        REDUCE_CONFIGS[f"mixp{_parts}_q4c512"] = dict(
            sdma_queues=4, sdma_chunk_rows=512, sdma_workers=1024,
            sdma_tile_m=4, sdma_chunk_h=1024, sdma_interleave=True,
            sdma_alias=True, sdma_mix_bf16=True, sdma_group_parts=_parts)
if "fast_live2" in inspect.signature(build_sdma_reduce_scatter).parameters:
    for _name, _q, _chunk, _fast in (
            ("fast2_q4c512", 4, 512, True),
            ("fast2_q8c1024", 8, 1024, True),
            ("alias_q8c2048", 8, 2048, False)):
        REDUCE_CONFIGS[_name] = dict(
            sdma_queues=_q, sdma_chunk_rows=_chunk, sdma_workers=1024,
            sdma_tile_m=4, sdma_chunk_h=1024, sdma_interleave=True,
            sdma_alias=True, sdma_fast_live2=_fast)

# Keep each sweep on one queue bank: every queue's signal epoch advances on
# every replay. Different queue counts run in independent guarded processes.
for _queues in (4, 8):
    for _chunk, _workers, _tile_m, _chunk_h, _oob, _alias in (
            (512, 1024, 8, 1024, False, False),
            (1024, 1024, 8, 1024, False, False),
            (2048, 1024, 8, 1024, False, False),
            (1024, 2048, 8, 1024, False, False),
            (1024, 1024, 4, 1024, False, False),
            (1024, 2048, 4, 1024, False, False),
            (1024, 1024, 8, 512, False, False),
            (1024, 2048, 4, 512, False, False),
            (1024, 1024, 8, 1024, True, False),
            (1024, 1024, 8, 1024, False, True),
            (1024, 1024, 8, 1024, True, True)):
        _label = f"sdma_q{_queues}_c{_chunk}_w{_workers}_m{_tile_m}h{_chunk_h}"
        _label += "_oob" if _oob else ""
        _label += "_alias" if _alias else ""
        REDUCE_CONFIGS[_label] = dict(
            sdma_queues=_queues, sdma_chunk_rows=_chunk, sdma_workers=_workers,
            sdma_tile_m=_tile_m, sdma_chunk_h=_chunk_h, sdma_interleave=True,
            mask_oob_routes=_oob, sdma_alias=_alias)


def weighted_route_result(rows, slot, gids, weights, hidden):
    """Deterministic feature-varying BF16 values after the GEMM2 weight multiply."""
    feature = torch.arange(hidden, dtype=torch.float32, device=rows.device)
    feature = (feature % 41 - 20) / 32
    row_value = (rows % 67 - 33).float() / 32
    expert_value = (gids % 65).float() / 64
    value = row_value[:, None] + feature + expert_value[:, None] + slot / 8
    return (value * weights[:, None]).to(torch.bfloat16)


class CommunicationCase:
    def __init__(self, world, tokens, hidden, experts, topk, routing,
                 sdma_queues=0, sdma_min_chunk_rows=512, sdma_tile_ready=False, sdma_row_ready=False, sdma_source_padding=0):
        if experts != 64 or topk != 8:
            raise ValueError("The production unique-comm profile requires E64/topk8 per rank")
        self.ctx = Dist()
        if world != self.ctx.world:
            raise ValueError(f"Requested EP{world}, launched EP{self.ctx.world}")
        self.rank, self.world = self.ctx.rank, world
        self.tokens, self.hidden, self.experts, self.topk = tokens, hidden, experts, topk
        self.rows = world * tokens
        self.capacity = math.ceil((self.rows * topk + experts * 255) / 256) * 256
        self.device = torch.device("cuda", self.ctx.local_rank)
        geometry = SimpleNamespace(world_size=world, max_tokens_per_rank=tokens,
                                   model_dim=hidden)
        base = unique_arena_layout(geometry, UniqueCommTuning(
            partial_bf16=True, boundary_rendezvous=True,
            reduce_sdma_queues=sdma_queues,
            reduce_sdma_chunk_rows=min(sdma_min_chunk_rows, tokens)))
        if sdma_source_padding:
            base = _ArenaLayout.of([(name, size + world * sdma_source_padding
                if name == "sdma_staging" else size) for name, size in base.regions])
        if sdma_tile_ready:
            # Independent M4 counters occupy the normal ready region and one
            # additional replay counter. This byte is included in the canary ABI.
            base = _ArenaLayout.of([(name, (world * tokens * 8 if sdma_row_ready else size) + 8
                                    if name == "sdma_ready" else size)
                                    for name, size in base.regions])
        # Canary bytes follow each production-shaped region; only the window
        # offsets change. Pointer/stride and transport semantics stay the same.
        layout = _ArenaLayout.of([(name, size + CANARY_BYTES) for name, size in base.regions])
        Communicator = _import_mori_comm()
        uid = self.ctx.bcast_uid(Communicator.get_unique_id() if self.rank == 0 else None)
        self.communicator = Communicator.init(
            world, self.rank, uid, per_rank_vmm=_cco_alloc_bytes(layout.total_bytes, 2 << 20))
        self.arena = SymmetricArena(self.communicator, layout)
        self.arena.zero("flags")
        self.sdma = None
        if sdma_queues:
            self.arena.zero("sdma_ready")
            self.sdma = SdmaContext.acquire(
                self.communicator, self.device, world, self.rank, sdma_queues)
        self.guards = {}
        for name, size in base.regions:
            self.guards[name] = _from_gpu_ptr(self.arena.local_ptr(name) + size,
                                             (CANARY_BYTES,), torch.uint8)
            self.guards[name].fill_(0xA5)
        self.counters = torch.zeros((3,), dtype=torch.int64, device=self.device)
        self.dispatch_guards = {}
        self.recv_q = _from_gpu_ptr(self.arena.local_ptr("payload"),
                                    (self.rows, hidden // 2), torch.uint8)
        self.recv_s = _from_gpu_ptr(self.arena.local_ptr("scales"),
                                    (self.rows, hidden // 32), torch.uint8)
        self.recv_ids = _from_gpu_ptr(self.arena.local_ptr("ids"),
                                      (self.rows, topk), torch.int32)
        self.recv_weights = _from_gpu_ptr(self.arena.local_ptr("weights"),
                                          (self.rows, topk), torch.float32)
        self.partial = _from_gpu_ptr(self.arena.local_ptr("partial"),
                                     (world, tokens, hidden), torch.bfloat16)
        self.partial.fill_(float("nan"))
        torch.manual_seed(0)
        self.all_ids, self.all_weights = make_routing(
            self.rows, experts, world, topk, self.device, routing)
        self.all_q = torch.randint(0, 256, (self.rows, hidden // 2),
                                   dtype=torch.uint8, device=self.device)
        self.all_s = torch.randint(110, 140, (self.rows, hidden // 32),
                                   dtype=torch.uint8, device=self.device)
        first, last = self.rank * tokens, (self.rank + 1) * tokens
        self.q, self.scales = self.all_q[first:last], self.all_s[first:last]
        shared_ids = torch.full((tokens, 1), self.rank * (experts + 1) + experts,
                                dtype=torch.int32, device=self.device)
        self.ids = torch.cat((self.all_ids[first:last], shared_ids), -1)
        self.weights = torch.cat((self.all_weights[first:last],
                                  torch.ones((tokens, 1), device=self.device)), -1)
        self.communicator.barrier()

    def kernels(self, options):
        return build_kernels(
            rank=self.rank, world=self.world, tokens=self.tokens, hidden=self.hidden,
            experts=self.experts, route_k=self.topk, capacity=self.capacity,
            offsets=self.arena.layout.offsets, partial_bf16=True,
            boundary_rendezvous=True, reduce_prefetch=True, system_stores=True,
            partial_vector8=True, reduce_flat=True, **options)

    def dispatch_candidate(self, options):
        options = dict(options)
        tile_m = options.pop("tdm_m", 0)
        tdm_lane_metadata = options.pop("tdm_lane_metadata", False)
        tdm_shared_input = options.pop("tdm_shared_input", False)
        sdma_rows = options.pop("dispatch_sdma_rows", 0)
        sdma_separate_ready = options.pop("dispatch_separate_ready", False)
        sdma_dense_chunks = options.pop("dispatch_dense_chunks", False)
        dispatch_warp_comm = options.pop("dispatch_warp_comm", False)
        sdma_threads = options.pop("dispatch_sdma_threads", 256)
        sdma_stage_rows = options.pop("dispatch_sdma_stage_rows", 16)
        stage_prefetch = options.pop("dispatch_stage_prefetch", 0)
        sdma_copy_payload = options.pop("dispatch_sdma_copy_payload", True)
        payload_published = options.pop("dispatch_payload_published", False)
        scales_published = options.pop("dispatch_scales_published", False)
        submit_batch_mode = options.pop("dispatch_submit_batch_mode", 0)
        metadata_vector = options.pop("dispatch_metadata_vector", 1)
        completed_boundary = options.pop("dispatch_completed_boundary", False)
        options.pop("dispatch_origin_alias", False)
        queues = options.pop("dispatch_sdma_queues", 0)
        kernels = self.kernels(options)
        ready = None
        if sdma_rows:
            if self.sdma is None or self.sdma.queues != queues:
                raise ValueError("Dispatch candidates must share the initialized SDMA queue bank")
            chunk = min(sdma_rows, self.tokens)
            chunks = (self.tokens + chunk - 1) // chunk
            tasks = (self.tokens + sdma_stage_rows - 1) // sdma_stage_rows
            ready_storage, ready = guarded((chunks + tasks,), torch.int64, self.device)
            ready.zero_()
            self.dispatch_guards[f"dispatch_ready_c{sdma_rows}"] = ready_storage
            kernels["dispatch"] = build_sdma_dispatch(
                rank=self.rank, world=self.world, tokens=self.tokens, hidden=self.hidden,
                experts=self.experts, route_k=self.topk, offsets=self.arena.layout.offsets,
                chunk_rows=chunk, queues=queues, threads=sdma_threads, stage_rows=sdma_stage_rows,
                copy_payload=sdma_copy_payload,
                **({"metadata_vector": metadata_vector} if "metadata_vector" in
                   inspect.signature(build_sdma_dispatch).parameters else {}),
                **({"submit_batch_mode": submit_batch_mode} if "submit_batch_mode" in
                   inspect.signature(build_sdma_dispatch).parameters else {}),
                **({"scales_published": scales_published} if "scales_published" in
                   inspect.signature(build_sdma_dispatch).parameters else {}),
                **({"payload_published": payload_published} if "payload_published" in
                   inspect.signature(build_sdma_dispatch).parameters else {}),
                **({"stage_prefetch": stage_prefetch} if "stage_prefetch" in
                   inspect.signature(build_sdma_dispatch).parameters else {}),
                **({"warp_comm": dispatch_warp_comm} if "warp_comm" in
                   inspect.signature(build_sdma_dispatch).parameters else {}),
                **({"dense_chunks": sdma_dense_chunks} if "dense_chunks" in
                   inspect.signature(build_sdma_dispatch).parameters else {}),
                **({"boundary_ready": sdma_separate_ready} if "boundary_ready" in
                   inspect.signature(build_sdma_dispatch).parameters else {}))
        if tile_m:
            kernels["dispatch"] = build_tdm_dispatch(
                rank=self.rank, world=self.world, tokens=self.tokens, hidden=self.hidden,
                experts=self.experts, route_k=self.topk, offsets=self.arena.layout.offsets,
                tile_m=tile_m,
                **({"lane_metadata": tdm_lane_metadata} if "lane_metadata" in
                   inspect.signature(build_tdm_dispatch).parameters else {}),
                **({"shared_input": tdm_shared_input} if "shared_input" in
                   inspect.signature(build_tdm_dispatch).parameters else {}))

        if completed_boundary:
            if not (sdma_rows and sdma_separate_ready and payload_published):
                raise ValueError("Completed boundary requires full incoming SDMA completion")
            module = __import__(build_sdma_dispatch.__module__, fromlist=["build_completed_dispatch_boundary"])
            kernels["dispatch_ready"] = module.build_completed_dispatch_boundary(
                rank=self.rank, world=self.world, flag_offset=self.arena.offset("flags"))

        def run_dispatch():
            arguments = (ptr_arg(self.q), ptr_arg(self.scales), ptr_arg(self.ids),
                         ptr_arg(self.weights), self.arena.handle, ptr_arg(self.counters))
            if sdma_rows:
                arguments += (ptr_arg(ready), self.sdma.dev_comm.ptr, ptr_arg(self.sdma.epoch))
            _run_compiled(kernels["dispatch"], *arguments, current_stream_arg())
            return self.recv_q

        def run_rendezvous():
            _run_compiled(kernels["dispatch_ready"], self.arena.handle,
                          ptr_arg(self.counters), current_stream_arg())
            return self.recv_q

        def run():
            run_dispatch()
            if not sdma_rows or sdma_separate_ready:
                run_rendezvous()
            return self.recv_q

        run.components = {"chain": run}
        if not sdma_rows:
            run.components.update(dispatch=run_dispatch, rendezvous=run_rendezvous)
        if sdma_rows:
            def initialize():
                # Candidate layouts share a fixture's dispatch epoch. Seed
                # counters on the device outside timing; production constructs
                # one zero-initialized layout at epoch 0.
                roles = self.world - 1 if dispatch_warp_comm else 1
                old_roles = getattr(self.sdma, "phase_roles", 1)
                if roles != old_roles:
                    self.sdma.epoch.div_(old_roles, rounding_mode="trunc").mul_(roles)
                    self.sdma.phase_roles = roles
                producers = [(min(chunk, self.tokens - c * chunk) + sdma_stage_rows - 1) // sdma_stage_rows
                             for c in range(chunks)]
                ready[:chunks].copy_(self.counters[0] * torch.tensor(
                    producers, dtype=torch.int64, device=self.device))
            run.initialize = initialize
        return run

    def check_dispatch(self, name):
        expected = (self.all_ids >= 0) & (self.all_ids // (self.experts + 1) == self.rank)
        actual = (self.recv_ids >= 0) & (self.recv_ids // (self.experts + 1) == self.rank)
        exact(expected, actual, f"{name}: owned route validity")
        exact(self.all_ids[expected], self.recv_ids[expected], f"{name}: owned expert IDs")
        exact(self.all_weights[expected], self.recv_weights[expected], f"{name}: routed weights")
        hit = expected.any(-1)
        exact(self.all_q[hit], self.recv_q[hit], f"{name}: deduplicated FP4 payload")
        exact(self.all_s[hit], self.recv_s[hit], f"{name}: deduplicated E8M0 scales")
        self.check_guards()
        return int(hit.sum().item())

    def check_dispatch_epochs(self, name):
        """Check real peer publications; no flags are premarked as completed."""
        epochs = [None] * self.world
        dist.all_gather_object(epochs, int(self.counters[0].item()))
        flags = _from_gpu_ptr(self.arena.local_ptr("flags"),
                              (self.world * 8,), torch.uint8).view(torch.int64)
        expected = torch.tensor(epochs, dtype=torch.int64, device=self.device)
        assert min(epochs) > 0, f"{name}: no rendezvous executed"
        exact(expected, flags, f"{name}: dispatch-ready peer epochs")

    def prepare_reduce(self, row_shift=0.0):
        flat = self.all_ids.flatten()
        valid = (flat >= 0) & (flat // (self.experts + 1) == self.rank)
        source = valid.nonzero().flatten()
        expert = flat[source].long() % (self.experts + 1)
        counts = torch.bincount(expert, minlength=self.experts)
        padded = (counts + 255) // 256 * 256
        starts = padded.cumsum(0) - padded
        compact_starts = counts.cumsum(0) - counts
        order = torch.argsort(expert, stable=True)
        sorted_expert = expert[order]
        destinations = (torch.arange(order.numel(), device=self.device)
                        - compact_starts[sorted_expert] + starts[sorted_expert])
        if not hasattr(self, "routes_storage"):
            self.routes_storage, self.routes = guarded((self.rows, self.topk), torch.int32, self.device)
        self.routes.fill_(-1)
        self.routes.flatten()[source[order]] = destinations.to(torch.int32)
        if not hasattr(self, "grouped_storage"):
            self.grouped_storage, self.grouped = guarded(
                (1, self.capacity, self.hidden), torch.bfloat16, self.device)
        self.grouped.fill_(float("nan"))
        rows = torch.arange(self.rows, device=self.device)
        for slot in range(self.topk):
            mapping = self.routes[:, slot]
            live = mapping >= 0
            values = weighted_route_result(rows[live], slot, self.all_ids[live, slot],
                                           self.all_weights[live, slot], self.hidden)
            if row_shift:
                values = (values.float() + row_shift).to(torch.bfloat16)
            self.grouped[0, mapping[live].long()] = values
        # Independent origin-side reference. It never gathers through routes.
        first, last = self.rank * self.tokens, (self.rank + 1) * self.tokens
        origin_rows = rows[first:last]
        self.reference_partial = torch.zeros_like(self.partial, dtype=torch.float32)
        for slot in range(self.topk):
            gids = self.all_ids[first:last, slot]
            values = weighted_route_result(origin_rows, slot, gids,
                                           self.all_weights[first:last, slot], self.hidden).float()
            if row_shift:
                values = (values + row_shift).to(torch.bfloat16).float()
            for peer in range(self.world):
                live = (gids >= 0) & (gids // (self.experts + 1) == peer)
                self.reference_partial[peer] += values * live[:, None]
        self.reference_partial = self.reference_partial.to(torch.bfloat16)
        self.valid_routes = int(valid.sum().item())
        self.valid_partial_rows = int(valid.reshape(self.rows, self.topk).any(-1).sum().item())

    def reduce_candidate(self, options):
        options = dict(options)
        wave_m = options.pop("wave_m", 0)
        wave_unroll = options.pop("wave_unroll", 4)
        wave_interleave = options.pop("wave_interleave", False)
        tdm_m, ring_h = options.pop("tdm_m", 0), options.pop("ring_h", 0)
        if options.pop("full_h", False):
            ring_h = self.hidden
        queues = options.pop("sdma_queues", 0)
        direct_tdm_production = options.pop("direct_tdm_production", False)
        direct_tdm_factory = options.pop("direct_tdm_factory", build_direct_tdm_reduce_scatter)
        fused_rendezvous = options.pop("fused_rendezvous", False)
        completion_group = options.pop("completion_group", 64)
        arrival_bits = options.pop("arrival_bits", 64)
        release_only = options.pop("release_only", False)
        padded_arrivals = options.pop("padded_arrivals", False)
        dense_task_buffers = options.pop("dense_task_buffers", 1)
        sparse_partial = options.pop("sparse_partial", False)
        sparse = options.pop("sparse_routes", False)
        masked = options.pop("mask_oob_routes", False)
        late_wait = options.pop("late_tensor_wait", False)
        interleave = options.pop("sdma_interleave", False)
        chunk_rows = min(options.pop("sdma_chunk_rows", 1024), self.tokens)
        workers = options.pop("sdma_workers", 512)
        sdma_tile_m = options.pop("sdma_tile_m", 8)
        sdma_chunk_h = options.pop("sdma_chunk_h", 1024)
        sdma_alias = options.pop("sdma_alias", False)
        sdma_vmem = options.pop("sdma_vmem", False)
        sdma_gather = options.pop("sdma_gather", False)
        sdma_fast_live2 = options.pop("sdma_fast_live2", False)
        sdma_mix_bf16 = options.pop("sdma_mix_bf16", False)
        sdma_group_parts = options.pop("sdma_group_parts", 0)
        sdma_cooperative_row = options.pop("sdma_cooperative_row", False)
        sdma_warp_comm = options.pop("sdma_warp_comm", False)
        sdma_doorbell_batch = options.pop("sdma_doorbell_batch", 1)
        sdma_tile_ready = options.pop("sdma_tile_ready", False)
        sdma_vmem_output = options.pop("sdma_vmem_output", False)
        sdma_input_cpol = options.pop("sdma_input_cpol", 0)
        sdma_output_cpol = options.pop("sdma_output_cpol", 25)
        sdma_pull = options.pop("sdma_pull", False)
        sdma_queue_contiguous = options.pop("sdma_queue_contiguous", False)
        sdma_direct_vmem = options.pop("sdma_direct_vmem", False)
        sdma_direct_tdm = options.pop("sdma_direct_tdm", False)
        sdma_direct_pipeline = options.pop("sdma_direct_pipeline", False)
        sdma_producer_pipeline = options.pop("sdma_producer_pipeline", False)
        sdma_source_padding = options.pop("sdma_source_plane_padding", 0)
        sdma_output_cpol = options.pop("sdma_output_cpol", 25)
        sdma_fast_index = options.pop("sdma_fast_index", False)
        sdma_hybrid_quarters = options.pop("sdma_hybrid_quarters", 0)
        sdma_direct_peer_xor = options.pop("sdma_direct_peer_xor", 0)
        sdma_queue_bank = options.pop("sdma_queue_bank", 0)
        sdma_specialized_live_count = options.pop("sdma_specialized_live_count", 0)
        sdma_specialized_prefetch = options.pop("sdma_specialized_prefetch", False)
        sdma_wave_ready = options.pop("sdma_wave_ready", False)
        sdma_row_ready = options.pop("sdma_row_ready", False)
        sdma_issue_barrier = options.pop("sdma_issue_barrier", False)
        sdma_full_h_walk = options.pop("sdma_full_h_walk", False)
        sdma_split_queue_pages = options.pop("sdma_split_queue_pages", 1)
        sdma_queue_pages = options.pop("sdma_queue_pages", 1)
        include_combine = options.pop("include_combine", False)
        completion_in_combine = options.pop("sdma_completion_in_combine", False)
        if completion_in_combine and (not queues or not include_combine):
            raise ValueError("SDMA signal completion requires the full reduce/combine tail")
        if late_wait and (queues or not tdm_m or not ring_h):
            raise ValueError("Late Tensor retirement requires a TDM H ring candidate")
        if wave_m and (queues or tdm_m or late_wait):
            raise ValueError("Choose one wave, TDM or SDMA output path")
        kernels = self.kernels({**options, "sdma_completion_in_combine": completion_in_combine})
        diagnostic_kernels = {}
        if wave_m:
            kernels["reduce_scatter"] = build_wave_reduce_scatter(
                rank=self.rank, world=self.world, tokens=self.tokens, hidden=self.hidden,
                route_k=self.topk, partial_offset=self.arena.offset("partial"),
                source_rows=self.capacity,
                tile_m=wave_m, workers=options.get("reduce_workers", 0),
                h_unroll=wave_unroll, interleave_origins=wave_interleave)
        elif direct_tdm_production:
            supports_sparse = "skip_empty_output" in inspect.signature(direct_tdm_factory).parameters
            sparse_partial = sparse_partial and supports_sparse
            direct_options = {"skip_empty_output": sparse_partial} if supports_sparse else {}
            if dense_task_buffers != 1:
                direct_options["task_buffers"] = dense_task_buffers
            if fused_rendezvous:
                direct_options.update(
                    fused_rendezvous=True, flag_offset=self.arena.offset("flags"),
                    completion_group=completion_group,
                    arrival_bits=arrival_bits, release_only=release_only,
                    padded_arrivals=padded_arrivals,
                )
            # Match uc49's actual factory and defaults, including the unchanged
            # SDMA signal phase and separate scatter-ready rendezvous.
            kernels["reduce_scatter"] = direct_tdm_factory(
                rank=self.rank, world=self.world, tokens=self.tokens, hidden=self.hidden,
                route_k=self.topk, partial_offset=self.arena.offset("partial"),
                staging_offset=self.arena.offset("sdma_staging"),
                ready_offset=self.arena.offset("sdma_ready"), queues=queues,
                chunk_rows=chunk_rows, workers=workers, tile_m=sdma_tile_m,
                chunk_h=sdma_chunk_h, interleave_origins=interleave,
                source_rows=self.capacity, alias_epoch_storage=sdma_alias,
                input_cpol=sdma_input_cpol, fast_index=sdma_fast_index, direct_tdm=True,
                **direct_options)
        elif queues:
            if self.sdma is None or self.sdma.queues != queues:
                raise ValueError("SDMA candidate needs a matching preinitialized transport")
            diagnostic_kernels = {}

            def build_reduce_with_controls(**kwargs):
                if "hybrid_vmem_quarters" in inspect.signature(build_sdma_reduce_scatter).parameters:
                    kwargs["hybrid_vmem_quarters"] = sdma_hybrid_quarters
                if "output_cpol" in inspect.signature(build_sdma_reduce_scatter).parameters:
                    kwargs["output_cpol"] = sdma_output_cpol
                if "pull_sdma" in inspect.signature(build_sdma_reduce_scatter).parameters:
                    kwargs["pull_sdma"] = sdma_pull
                if "queue_contiguous" in inspect.signature(build_sdma_reduce_scatter).parameters:
                    kwargs["queue_contiguous"] = sdma_queue_contiguous
                if "direct_vmem" in inspect.signature(build_sdma_reduce_scatter).parameters:
                    kwargs["direct_vmem"] = sdma_direct_vmem
                if "direct_tdm" in inspect.signature(build_sdma_reduce_scatter).parameters:
                    kwargs["direct_tdm"] = sdma_direct_tdm
                if "direct_pipeline" in inspect.signature(build_sdma_reduce_scatter).parameters:
                    kwargs["direct_pipeline"] = sdma_direct_pipeline
                if "producer_pipeline" in inspect.signature(build_sdma_reduce_scatter).parameters:
                    kwargs["producer_pipeline"] = sdma_producer_pipeline
                if "source_plane_padding" in inspect.signature(build_sdma_reduce_scatter).parameters:
                    kwargs["source_plane_padding"] = sdma_source_padding
                if "output_cpol" in inspect.signature(build_sdma_reduce_scatter).parameters:
                    kwargs["output_cpol"] = sdma_output_cpol
                normal = build_sdma_reduce_scatter(**kwargs)
                if "diagnostic_mode" in inspect.signature(build_sdma_reduce_scatter).parameters:
                    for mode in (1, 2):
                        diagnostic_kernels[mode] = build_sdma_reduce_scatter(**kwargs, diagnostic_mode=mode)
                return normal

            kernels["reduce_scatter"] = build_reduce_with_controls(
                rank=self.rank, world=self.world, tokens=self.tokens, hidden=self.hidden,
                route_k=self.topk, partial_offset=self.arena.offset("partial"),
                staging_offset=self.arena.offset("sdma_staging"),
                ready_offset=self.arena.offset("sdma_ready"), queues=queues,
                chunk_rows=chunk_rows, workers=workers, interleave_origins=interleave,
                tile_m=sdma_tile_m, chunk_h=sdma_chunk_h,
                mask_oob_routes=masked, source_rows=self.capacity,
                alias_epoch_storage=sdma_alias,
                **({"gather_input": sdma_gather} if "gather_input" in
                   inspect.signature(build_sdma_reduce_scatter).parameters else {}),
                **({"store_vmem": sdma_vmem} if "store_vmem" in
                    inspect.signature(build_sdma_reduce_scatter).parameters else {}),
                **({"fast_live2": sdma_fast_live2} if "fast_live2" in
                   inspect.signature(build_sdma_reduce_scatter).parameters else {}),
                **({"mix_bf16": sdma_mix_bf16, "group_parts": sdma_group_parts}
                   if "mix_bf16" in inspect.signature(build_sdma_reduce_scatter).parameters else {}),
                **({"cooperative_row": sdma_cooperative_row} if "cooperative_row" in
                   inspect.signature(build_sdma_reduce_scatter).parameters else {}),
                **({"doorbell_batch": sdma_doorbell_batch} if "doorbell_batch" in
                   inspect.signature(build_sdma_reduce_scatter).parameters else {}),
                **({"comm_queue_pages": sdma_queue_pages} if "comm_queue_pages" in
                   inspect.signature(build_sdma_reduce_scatter).parameters else {}),
                **({"split_queue_pages": sdma_split_queue_pages} if "split_queue_pages" in
                   inspect.signature(build_sdma_reduce_scatter).parameters else {}),
                **({"specialized_live_count": sdma_specialized_live_count,
                    "specialized_prefetch": sdma_specialized_prefetch} if "specialized_live_count" in
                   inspect.signature(build_sdma_reduce_scatter).parameters else {}),
                **({"queue_bank": sdma_queue_bank}
                   if "queue_bank" in inspect.signature(build_sdma_reduce_scatter).parameters else {}),
                **({"direct_peer_xor": sdma_direct_peer_xor}
                   if "direct_peer_xor" in inspect.signature(build_sdma_reduce_scatter).parameters else {}),
                **({"input_cpol": sdma_input_cpol, "fast_index": sdma_fast_index}
                   if "diagnostic_mode" in inspect.signature(build_sdma_reduce_scatter).parameters else {}),
                **({"wave_ready": sdma_wave_ready, "row_ready": sdma_row_ready,
                    "issue_barrier": sdma_issue_barrier} if "wave_ready" in
                   inspect.signature(build_sdma_reduce_scatter).parameters else {}),
                **({"vmem_output": sdma_vmem_output, "full_h_walk": sdma_full_h_walk}
                   if "vmem_output" in inspect.signature(build_sdma_reduce_scatter).parameters else {}),
                **({"tile_ready": sdma_tile_ready} if "tile_ready" in
                   inspect.signature(build_sdma_reduce_scatter).parameters else {}),
                **({"warp_comm": sdma_warp_comm} if "warp_comm" in
                   inspect.signature(build_sdma_reduce_scatter).parameters else {}))
        elif tdm_m:
            factory = (build_sparse_ring_reduce_scatter if sparse or masked else
                       build_ring_reduce_scatter if ring_h else build_tdm_reduce_scatter)
            extra = dict(chunk_h=ring_h,
                         data_prefetch=options.get("reduce_data_prefetch", False),
                         late_tensor_wait=late_wait) if ring_h else {}
            if sparse or masked:
                extra.pop("data_prefetch", None)
                if masked:
                    extra.update(mask_oob_routes=True, source_rows=self.capacity)
            kernels["reduce_scatter"] = factory(
                rank=self.rank, world=self.world, tokens=self.tokens, hidden=self.hidden,
                route_k=self.topk, partial_offset=self.arena.offset("partial"),
                tile_m=tdm_m, **extra)

        fused_ready = bool(getattr(kernels["reduce_scatter"], "scatter_ready_fused", False))
        if fused_rendezvous and not fused_ready:
            raise ValueError("The selected reducer did not fuse scatter-ready")
        state_entries = getattr(kernels["reduce_scatter"], "completion_state_entries", 3)
        if state_entries > self.counters.numel():
            previous = self.counters
            self.counters = torch.zeros(state_entries, dtype=torch.int64, device=self.device)
            self.counters[:previous.numel()].copy_(previous)

        def run_reduce():
            scatter_args = (ptr_arg(self.grouped), ptr_arg(self.routes),
                            self.arena.handle, ptr_arg(self.counters))
            if queues:
                scatter_args += (self.sdma.dev_comm.ptr, ptr_arg(self.sdma.epoch))
            _run_compiled(kernels["reduce_scatter"], *scatter_args, current_stream_arg())

        def run_completion():
            if not completion_in_combine and not fused_ready:
                _run_compiled(kernels["scatter_ready"], self.arena.handle,
                              ptr_arg(self.counters), current_stream_arg())
            if include_combine:
                _run_compiled(kernels["combine"], ptr_arg(self.partial), ptr_arg(self.tail_shared),
                              ptr_arg(self.tail_output), self.arena.handle,
                              ptr_arg(self.counters), current_stream_arg())
                return self.tail_output
            return self.partial

        def run():
            run_reduce()
            return run_completion()

        def initialize():
            # Different chunk layouts share a fixture only for the sweep.
            # Seed from its device-side epoch outside timing; production uses
            # one fixed layout initialized to zero during construction.
            if direct_tdm_production:
                if fused_ready:
                    # Candidate geometries share a fixture only in this test.
                    # Production initializes its immutable arrival grid once.
                    self.counters[3:].zero_()
                    if getattr(kernels["reduce_scatter"], "completion_epoch_based", False):
                        self.counters[kernels["reduce_scatter"].scatter_completion_index].copy_(
                            self.counters[1] * kernels["reduce_scatter"].scatter_completion_grid)
                return
            if queues:
                # A peer-WG kernel increments the shared signal phase once per
                # comm role. Normalize the test-only layout before changing its
                # stride; this work is outside capture/timing and never resets
                # any MORI signal. Production keeps one immutable geometry.
                roles = (self.world - 1) * sdma_split_queue_pages if sdma_warp_comm else 1
                old_roles = getattr(self.sdma, "phase_roles", 1)
                if roles != old_roles:
                    self.sdma.epoch.div_(old_roles, rounding_mode="trunc").mul_(roles)
                    self.sdma.phase_roles = roles
                if sdma_tile_ready:
                    ready = _from_gpu_ptr(self.arena.local_ptr("sdma_ready"),
                        ((self.world * self.tokens // (1 if sdma_row_ready else sdma_tile_m) + 1) * 8,),
                        torch.uint8).view(torch.int64)
                    ready.zero_()
                    return
                chunks = (self.tokens + chunk_rows - 1) // chunk_rows
                rows = [min(chunk_rows, self.tokens - c * chunk_rows) // sdma_tile_m
                        for _ in range(self.world) for c in range(chunks)]
                ready = _from_gpu_ptr(self.arena.local_ptr("sdma_ready"),
                                      (self.world * chunks * 8,), torch.uint8).view(torch.int64)
                ready.copy_(self.counters[1] * torch.tensor(rows, device=self.device))

        def make_control(exe):
            def control():
                _run_compiled(exe, ptr_arg(self.grouped), ptr_arg(self.routes),
                              self.arena.handle, ptr_arg(self.counters),
                              self.sdma.dev_comm.ptr, ptr_arg(self.sdma.epoch), current_stream_arg())
            return control

        run.diagnostics = {mode: make_control(exe) for mode, exe in
                           (diagnostic_kernels.items() if queues else [])}
        run.initialize = initialize
        run.sparse_partial = sparse_partial
        run.scatter_ready_fused = fused_ready
        run.scatter_completion_grid = getattr(kernels["reduce_scatter"], "scatter_completion_grid", 0)
        run.scatter_completion_group = completion_group
        run.scatter_arrival_bits = arrival_bits
        run.scatter_completion_index = getattr(kernels["reduce_scatter"], "scatter_completion_index", 3)
        run.scatter_group_start = getattr(kernels["reduce_scatter"], "scatter_group_start", 4)
        run.scatter_group_stride = getattr(kernels["reduce_scatter"], "scatter_group_stride", 1)
        run.completion_epoch_based = getattr(kernels["reduce_scatter"], "completion_epoch_based", False)
        run.components = {"reduce": run_reduce, "completion": run_completion}
        return run

    def check_reduce(self, name, sparse_partial=False):
        if sparse_partial:
            first, last = self.rank * self.tokens, (self.rank + 1) * self.tokens
            gids = self.all_ids[first:last]
            present = torch.stack([((gids >= 0) & (gids // (self.experts + 1) == peer)).any(-1)
                                   for peer in range(self.world)])
            exact(self.reference_partial[present], self.partial[present],
                  f"{name}: all valid rank contributions")
            # Inactive slots are deliberately left as NaN. This would fail if
            # the producer still wrote zeros or if combine read an old plane.
            assert torch.isnan(self.partial[~present]).all().item(), f"{name}: inactive output was written"
            if not hasattr(self, "_sparse_combine"):
                self._sparse_shared_storage, self._sparse_shared = guarded(
                    (self.tokens, self.hidden), torch.bfloat16, self.device)
                self._sparse_output_storage, self._sparse_output = guarded(
                    (self.tokens, self.hidden), torch.bfloat16, self.device)
                self._sparse_shared.copy_(torch.randn_like(self._sparse_shared))
                self._sparse_combine = build_routed_combine(
                    world=self.world, tokens=self.tokens, hidden=self.hidden,
                    experts=self.experts, route_k=self.topk,
                    rows=DEFAULT_TUNING.combine_routed_rows,
                    chunk_h=DEFAULT_TUNING.combine_routed_h,
                    skip_empty=True, advance_epoch=False)
            self._sparse_output.fill_(float("nan"))
            _run_compiled(self._sparse_combine, ptr_arg(self.partial), ptr_arg(self._sparse_shared),
                          ptr_arg(self._sparse_output), ptr_arg(self.counters),
                          ptr_arg(self.ids), current_stream_arg())
            expected = torch.zeros_like(self._sparse_output, dtype=torch.float32)
            for peer in range(self.world):
                expected += self.reference_partial[peer].float()
            expected = (expected + self._sparse_shared.float()).to(torch.bfloat16)
            exact(expected, self._sparse_output, f"{name}: final combine ignores inactive NaN planes")
            check_canaries({"sparse shared": self._sparse_shared_storage,
                            "sparse output": self._sparse_output_storage})
        else:
            exact(self.reference_partial, self.partial, f"{name}: FP32 reduce/BF16 P2P partial")
        self.check_guards()
        for label, storage in (("routes", self.routes_storage), ("grouped", self.grouped_storage)):
            assert torch.all(storage[-CANARY_BYTES:] == 0xA5).item(), f"{name}: {label} canary"

    def check_guards(self):
        for name, guard in self.guards.items():
            assert torch.all(guard == 0xA5).item(), f"P2P arena {name} canary"
        check_canaries(self.dispatch_guards)

    def check_dispatch_freshness(self, dispatch, name):
        """Changing source bytes verifies DMA visibility when the arena is reused."""
        first, last = self.rank * self.tokens, (self.rank + 1) * self.tokens

        def change_sources(scale):
            self.all_q.bitwise_xor_(0x5A)
            self.all_s.bitwise_xor_(1)
            self.all_weights.mul_(scale)
            # Sources may alias their origin slice or use independent shared
            # input buffers. Copying after the reference changes handles both.
            self.q.copy_(self.all_q[first:last])
            self.scales.copy_(self.all_s[first:last])
            self.weights[:, :self.topk].copy_(self.all_weights[first:last])
            if hasattr(self, "publish_origin"):
                self.publish_origin()

        _log_overlap_stage(name, "freshness_change")
        change_sources(0.5)
        try:
            torch.cuda.synchronize()
            dist.barrier()
            _log_overlap_stage(name, "freshness_dispatch")
            dispatch()
            torch.cuda.synchronize()
            dist.barrier()
            _log_overlap_stage(name, "freshness_check")
            self.check_dispatch(f"{name}: fresh payload/scales/weights")
        finally:
            _log_overlap_stage(name, "freshness_restore")
            change_sources(2)
            torch.cuda.synchronize()
            dist.barrier()

    def close(self):
        torch.cuda.synchronize()
        dist.barrier()
        if self.sdma is not None:
            self.sdma.close()
        self.arena.close()
        self.communicator.destroy()


@benchmark()
def test_dispatch(world, tokens, hidden, experts, topk, routing, dispatch_cus, configs,
                  components=None):
    selected_parts = components if components is not None else ["chain"]
    if set(selected_parts) - {"dispatch", "rendezvous", "chain"}:
        raise ValueError(f"Unknown dispatch components: {selected_parts}")
    selected = select_candidates(DISPATCH_CONFIGS, configs)
    queues = max((option.get("dispatch_sdma_queues", 0)
                  for option in selected.values()), default=0)
    case = CommunicationCase(world, tokens, hidden, experts, topk, routing, sdma_queues=queues)
    mask = [0xFFFFFFFF] * 8 if dispatch_cus == 256 else role_cu_masks(256, 256 - dispatch_cus)[1]
    owner = _MaskedStream(mask, case.device)
    candidates = {name: case.dispatch_candidate(options) for name, options in selected.items()
                  if not options.get("tdm_m") or hidden >= 2048}
    ret = {"gfx": get_gfx_runtime(), "rank": case.rank}
    torch.cuda.synchronize()
    try:
        with torch.cuda.stream(owner.stream):
            for name, fn in select_candidates(candidates, configs).items():
                for part in selected_parts:
                    if part not in fn.components:
                        raise ValueError(f"{name} has no separate {part} kernel")
                    label = name if part == "chain" else f"{name} {part}"
                    case.recv_q.fill_(0xA5)
                    case.recv_s.fill_(0xA5)
                    case.recv_ids.fill_(-1)
                    case.recv_weights.fill_(float("nan"))
                    torch.cuda.synchronize()
                    dist.barrier()
                    if hasattr(fn, "initialize"):
                        fn.initialize()
                        torch.cuda.synchronize()
                        dist.barrier()
                    if part != "chain":
                        # Publish one real dispatch outside component timing. A
                        # rendezvous-only graph excludes producer work, while
                        # retaining real peer launch skew and epoch publication.
                        fn()
                        torch.cuda.synchronize()
                        dist.barrier()
                    print("DISPATCH_COMPONENT", name, part, flush=True)
                    _, us = timed(fn.components[part], stream=owner.stream)
                    if part != "chain":
                        # Repeated dispatch copies use unchanged source bytes.
                        # Finish their real cross-rank boundary outside timing.
                        fn.components["rendezvous"]()
                    torch.cuda.synchronize()
                    dist.barrier()
                    hit = case.check_dispatch(label)
                    if "rendezvous" in fn.components:
                        case.check_dispatch_epochs(label)
                    case.check_dispatch_freshness(fn, label)
                    if part == "rendezvous":
                        # Nominal epoch publication/read traffic; spin-loop reads
                        # depend on rank arrival skew and are not counted here.
                        nbytes = 2 * world * 8 + 16
                    else:
                        nbytes = 2 * hit * hidden * (0.5 + 1 / 32) + world * tokens * topk * 8
                    add_metrics(ret, label, us, 0, nbytes, 0)
                    dist.barrier()
    finally:
        torch.cuda.synchronize()
        owner.close()
        case.close()
    return ret


@benchmark()
def test_reduce_scatter(world, tokens, hidden, experts, topk, routing, configs,
                        components=None):
    if configs is None:
        # Q8 has its own explicit sweep so the default test never changes a
        # live queue bank's signal protocol between Q4 and Q8 candidates.
        configs = [name for name, options in REDUCE_CONFIGS.items()
                   if options.get("sdma_queues", 4) == 4]
    selected = select_candidates(REDUCE_CONFIGS, configs)
    queue_counts = {options["sdma_queues"] for options in selected.values()
                    if options.get("sdma_queues")}
    if len(queue_counts) > 1:
        raise ValueError("Run different SDMA queue counts in independent sweeps")
    queues = max(queue_counts, default=0)
    min_chunk = min((options.get("sdma_chunk_rows", 1024) for options in selected.values()
                     if options.get("sdma_queues")), default=512)
    if queues:
        prepare_sdma(queues)
    tile_ready = any(option.get("sdma_tile_ready") for option in selected.values())
    if tile_ready:
        min_chunk = min(option.get("sdma_tile_m", 4) for option in selected.values()
                        if option.get("sdma_tile_ready"))
    row_ready = any(option.get("sdma_row_ready") for option in selected.values())
    source_padding = max((o.get("sdma_source_plane_padding", 0) for o in selected.values()), default=0)
    case = CommunicationCase(world, tokens, hidden, experts, topk, routing,
                             queues, min_chunk, tile_ready, row_ready, source_padding)
    case.prepare_reduce()
    candidates = {}
    for name, options in selected.items():
        if options.get("sdma_queues") and (
                tokens % options.get("sdma_tile_m", 8)
                or hidden % min(options.get("sdma_chunk_h", 1024), hidden)
                or (options.get("mask_oob_routes")
                    and (case.capacity + 1) * hidden * 2 > 0xFFFFFFFF)):
            aiter.logger.warning("Skipping %s: shape does not support its SDMA reduction layout", name)
            continue
        if options.get("wave_m") and (
                hidden % (256 * options.get("wave_unroll", 4))
                or case.capacity * hidden * 2 > 0xFFFFFFFF
                or options.get("reduce_workers", 0) > case.rows // options["wave_m"]):
            aiter.logger.warning("Skipping %s: shape does not support its wave worker/unroll layout", name)
            continue
        if hidden % options.get("ring_h", hidden):
            aiter.logger.warning("Skipping %s: H is not divisible by its ring tile", name)
            continue
        if options.get("mask_oob_routes") and (case.capacity + 1) * hidden * 2 > 0xFFFFFFFF:
            aiter.logger.warning("Skipping %s: bounded BF16 source exceeds 32-bit buffer offsets", name)
            continue
        candidates[name] = case.reduce_candidate(options)
    ret = {"gfx": get_gfx_runtime(), "rank": case.rank}
    components = ["chain"] if components is None else components
    if set(components) - {"reduce", "chain"}:
        raise ValueError(f"Unknown reduce components: {components}")
    try:
        for name, fn in candidates.items():
            for component in components:
                case.partial.fill_(float("nan"))
                fn.initialize()
                torch.cuda.synchronize()
                dist.barrier()
                if component == "reduce":
                    _, us = timed_component(fn.components["reduce"], fn.components["completion"])
                else:
                    _, us = timed(fn)
                torch.cuda.synchronize()
                dist.barrier()
                label = name if component == "chain" else f"{name} {component}"
                case.check_reduce(label, sparse_partial=fn.sparse_partial)
                output_rows = case.valid_partial_rows if fn.sparse_partial else case.rows
                nbytes = (case.valid_routes + output_rows) * hidden * 2
                add_metrics(ret, label, us, case.valid_routes * hidden, nbytes, 0)
                if fn.diagnostics:
                    # These controls retain the same input/output extents and SDMA
                    # queues. Reduce-only never publishes ready epochs; copy-only
                    # uses already completed S bytes and retains quiet/acquire.
                    control_us = {}
                    for mode, control in fn.diagnostics.items():
                        dist.barrier()
                        _, duration = timed(control)
                        torch.cuda.synchronize()
                        dist.barrier()
                        case.check_reduce(f"{name}: control {mode}")
                        control_us["local_reduce_us" if mode == 1 else "sdma_copy_us"] = duration
                    aiter.logger.info("REDUCE_CONTROLS %s", json.dumps(dict(
                        rank=case.rank, candidate=name, **control_us)))
                dist.barrier()
    finally:
        case.close()
    return ret


@benchmark()
def test_scatter_rendezvous(world, tokens, hidden, experts, topk, routing, configs):
    """Check changed inputs, rank skew and an immediate consumer in one graph."""
    if (world, tokens, hidden, experts, topk) != (4, 8192, 7168, 64, 8):
        raise ValueError("Fused scatter rendezvous requires the audited EP4 shape")
    names = [name for name, options in REDUCE_CONFIGS.items()
             if name in ("production", "scatter_ready_separate") or options.get("fused_rendezvous")]
    selected = select_candidates({name: REDUCE_CONFIGS[name] for name in names}, configs)
    prepare_sdma(4)
    case = CommunicationCase(world, tokens, hidden, experts, topk, routing, 4, 2048)
    shared_storage, shared = guarded((tokens, hidden), torch.bfloat16, case.device)
    output_storage, output = guarded((tokens, hidden), torch.bfloat16, case.device)
    shared.copy_(torch.randn_like(shared))
    consumer = build_routed_combine(
        world=world, tokens=tokens, hidden=hidden, experts=experts, route_k=topk,
        rows=DEFAULT_TUNING.combine_routed_rows,
        chunk_h=DEFAULT_TUNING.combine_routed_h, skip_empty=True, advance_epoch=False,
    )
    case.prepare_reduce()
    candidates = {name: case.reduce_candidate(options) for name, options in selected.items()}
    ret = {"gfx": get_gfx_runtime(), "rank": case.rank}
    graphs = []
    try:
        for name, fn in candidates.items():
            def run_consumer():
                fn()
                _run_compiled(consumer, ptr_arg(case.partial), ptr_arg(shared),
                              ptr_arg(output), ptr_arg(case.counters),
                              ptr_arg(case.ids), current_stream_arg())
                return output

            fn.initialize()
            torch.cuda.synchronize()
            dist.barrier()
            run_consumer()
            torch.cuda.synchronize()
            dist.barrier()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run_consumer()
            graphs.append(graph)
            shifts = (0.0, 0.125, -0.0625, 0.25)
            wrap_test = fn.scatter_ready_fused and (
                fn.scatter_arrival_bits == 32 or fn.completion_epoch_based)
            if wrap_test:
                shifts += (0.5,)
            for replay, shift in enumerate(shifts):
                if wrap_test and replay == len(shifts) - 1:
                    # Private arrivals may wrap without resetting the public
                    # 64-bit phase epoch or the peers' published flags.
                    grid, group = fn.scatter_completion_grid, fn.scatter_completion_group
                    arrivals = grid // group if group else grid
                    if fn.completion_epoch_based:
                        # The independent 64-bit phase stays positive while
                        # a phase-scaled private arrival count wraps at 2**64.
                        assert fn.scatter_arrival_bits == 64 and group == 0
                        cycle = (1 << 64) // grid
                        current_epoch = int(case.counters[1].item())
                        wrap_epoch = (current_epoch // cycle + 1) * cycle - 1
                        # Several geometries share this fixture. Never rewind
                        # public epochs: older peer flags could then satisfy a
                        # new wait before this replay's data has arrived.
                        assert current_epoch <= wrap_epoch < (1 << 63) - 1
                        case.counters[1] = wrap_epoch
                        case.counters[fn.scatter_completion_index] = -grid
                    else:
                        case.counters[fn.scatter_completion_index] = (1 << 32) - arrivals
                    if group:
                        start, stride = fn.scatter_group_start, fn.scatter_group_stride
                        slots = slice(start, start + (grid // group) * stride, stride)
                        case.counters[slots] = (1 << 32) - group
                case.prepare_reduce(row_shift=shift)
                case.partial.fill_(float("nan"))
                output.fill_(float("nan"))
                torch.cuda.synchronize()
                dist.barrier()
                before = case.counters.clone()
                torch.cuda.synchronize()
                # Delaying one rank makes an omitted incoming-ready wait fail
                # on NaN or stale partials in the immediate graph consumer.
                if case.rank == replay % world:
                    time.sleep(0.005)
                graph.replay()
                torch.cuda.synchronize()
                assert int(case.counters[1].item()) == int(before[1].item()) + 1, f"{name}: scatter epoch"
                assert torch.equal(case.counters[[0, 2]], before[[0, 2]]), f"{name}: other epochs changed"
                if fn.scatter_ready_fused:
                    grid, group = fn.scatter_completion_grid, fn.scatter_completion_group
                    arrivals = grid // group if group else grid
                    index = fn.scatter_completion_index
                    mask = (1 << fn.scatter_arrival_bits) - 1
                    # Torch exposes the private uint64 counter through int64.
                    # Compare bit patterns on both sides after its sign bit flips.
                    observed_arrivals = int(case.counters[index].item()) & mask
                    expected_arrivals = (int(before[index].item()) + arrivals) & mask
                    assert observed_arrivals == expected_arrivals, (
                        f"{name}: rank arrivals {observed_arrivals} != {expected_arrivals}"
                    )
                    if group:
                        groups = grid // group
                        start, stride = fn.scatter_group_start, fn.scatter_group_stride
                        slots = slice(start, start + groups * stride, stride)
                        expected_arrivals = before[slots] + group
                        if fn.scatter_arrival_bits == 32:
                            expected_arrivals &= 0xFFFFFFFF
                        assert torch.equal(case.counters[slots], expected_arrivals), f"{name}: group arrivals"
                expected = torch.zeros_like(output, dtype=torch.float32)
                for peer in range(world):
                    expected += case.reference_partial[peer].float()
                expected = (expected + shared.float()).to(torch.bfloat16)
                exact(expected, output, f"{name}: immediate consumer replay {replay}")
                case.check_reduce(name, sparse_partial=True)
                check_canaries({"rendezvous shared": shared_storage,
                                "rendezvous output": output_storage})
                dist.barrier()
            fn.initialize()
            torch.cuda.synchronize()
            dist.barrier()
            _, us = timed(fn)
            torch.cuda.synchronize()
            dist.barrier()
            case.check_reduce(name, sparse_partial=True)
            nbytes = (case.valid_routes + case.valid_partial_rows) * hidden * 2
            add_metrics(ret, name, us, case.valid_routes * hidden, nbytes, 0)
            print("SCATTER_RENDEZVOUS_PASS", json.dumps(dict(
                candidate=name, rank=case.rank, routing=routing,
                fused=fn.scatter_ready_fused, changed_input_replays=len(shifts),
                delayed_rank_replays=len(shifts), private_arrival_wrap_test=wrap_test,
                immediate_consumer_in_graph=True,
                completion_in_timed_region=True)), flush=True)
    finally:
        for graph in graphs:
            graph.reset()
        case.close()
    return ret


@benchmark()
def test_reduce_combine_tail(world, tokens, hidden, experts, topk, routing, configs):
    """Check incoming visibility and epoch reuse with changing weighted rows."""
    options = dict(sdma_queues=4, sdma_workers=1024, sdma_interleave=True,
                   include_combine=True)
    selected = select_candidates({
        "sdma_boundary": options,
        "sdma_signals": {**options, "sdma_completion_in_combine": True},
    }, configs)
    prepare_sdma(4)
    case = CommunicationCase(world, tokens, hidden, experts, topk, routing, 4, 1024)
    case.prepare_reduce()
    shared_storage, case.tail_shared = guarded((tokens, hidden), torch.bfloat16, case.device)
    output_storage, case.tail_output = guarded((tokens, hidden), torch.bfloat16, case.device)
    torch.manual_seed(case.rank + 17)
    case.tail_shared.copy_(torch.randn_like(case.tail_shared))
    candidates = {name: case.reduce_candidate(value) for name, value in selected.items()}
    ret = {"gfx": get_gfx_runtime(), "rank": case.rank}

    def check(name):
        case.check_reduce(name)
        expected = torch.zeros_like(case.tail_output, dtype=torch.float32)
        for peer in range(world):
            expected += case.reference_partial[peer].float()
        expected = (expected + case.tail_shared.float()).to(torch.bfloat16)
        exact(expected, case.tail_output, f"{name}: complete weighted reduce/combine tail")
        for storage in (shared_storage, output_storage):
            assert torch.all(storage[-CANARY_BYTES:] == 0xA5).item(), f"{name}: tail canary"

    try:
        for name, fn in candidates.items():
            # Two changed inputs expose stale S reads or an epoch left fixed
            # across calls. NaN outputs expose an unwritten first invocation.
            for shift in (0.0, 0.125):
                case.prepare_reduce(row_shift=shift)
                case.partial.fill_(float("nan"))
                case.tail_output.fill_(float("nan"))
                fn.initialize()
                torch.cuda.synchronize()
                dist.barrier()
                before = int(case.counters[1].item())
                fn()
                torch.cuda.synchronize()
                dist.barrier()
                assert int(case.counters[1].item()) == before + 1, f"{name}: scatter epoch"
                check(name)
            _, us = timed(fn)
            torch.cuda.synchronize()
            dist.barrier()
            check(name)
            nbytes = ((case.valid_routes + case.rows) * hidden
                      + (world + 2) * tokens * hidden) * 2
            flops = case.valid_routes * hidden + (world + 1) * tokens * hidden
            add_metrics(ret, name, us, flops, nbytes, 0)
            dist.barrier()
    finally:
        case.close()
    return ret


@benchmark()
def test_dispatch_ready_reset_overlap(world, tokens, hidden, inter, experts, topk,
                                      routing, configs):
    """Check reset on every replay and time the production independent queues.

    The start event is after quant, including its reset. The end is after both
    branches join. Empty route/combine graphs preserve the production native
    five-stage submission without adding any unrelated compute kernels.
    """
    from aiter.ops.flydsl.uniq_native import NativeReplayChain
    from op_tests.uniq_gpu_timing import HipEvents

    if (world, tokens, hidden, inter, experts, topk) != (4, 8192, 7168, 2048, 64, 8):
        raise ValueError("Ready-reset overlap regression uses the production EP4 profile")
    selected = select_candidates({"legacy": False, "reset": True}, configs)
    case = CommunicationCase(world, tokens, hidden, experts, topk, routing, sdma_queues=4)
    shared = SharedCase(tokens, hidden, inter)
    first, last = case.rank * tokens, (case.rank + 1) * tokens
    case.q, case.scales = case.recv_q[first:last], case.recv_s[first:last]
    case.all_q = shared.q.repeat(world, 1)
    case.all_s = shared.qs.repeat(world, 1)
    shared_components = shared.components(flat=True,
        cluster_m=DEFAULT_TUNING.shared_cluster_m, cluster_n=DEFAULT_TUNING.shared_cluster_n,
        g2_cluster=(DEFAULT_TUNING.shared_g2_cluster_m, DEFAULT_TUNING.shared_g2_cluster_n))
    shared_mask, dispatch_mask = role_cu_masks(256, DEFAULT_TUNING.shared_cus)
    shared_owner = _MaskedStream(shared_mask, case.device)
    dispatch_owner = _MaskedStream(dispatch_mask, case.device)
    assert shared_owner.handle.value != dispatch_owner.handle.value
    main = torch.cuda.current_stream(case.device)
    capture_main = torch.cuda.Stream(device=case.device)
    capture_main.wait_stream(main)
    hip = HipEvents()
    original_ids, original_weights = case.all_ids.clone(), case.all_weights.clone()
    ret = dict(gfx=get_gfx_runtime(), rank=case.rank, ready_chunks=8, producers_per_chunk=8,
               shared_mask_cus=_check_overlap_mask(shared_owner, shared_mask),
               dispatch_mask_cus=_check_overlap_mask(dispatch_owner, dispatch_mask),
               timing="native GPU events after quant through independent-queue join")
    try:
        for name, reset in selected.items():
            storage, ready = guarded((72,), torch.int64, case.device)
            ready.fill_(0x13579)
            ready[:8].fill_(0 if reset else int(case.counters[0].item()) * 8)
            quant = build_quant_preshuffle(tokens=tokens, hidden=hidden,
                reset_ready_chunks=8 if reset else 0,
                **_quant_shared_options(DEFAULT_TUNING, tokens=tokens, hidden=hidden))
            dispatch = build_sdma_dispatch(rank=case.rank, world=world, tokens=tokens,
                hidden=hidden, experts=experts, route_k=topk, offsets=case.arena.layout.offsets,
                chunk_rows=1024, queues=4, threads=512, stage_rows=128,
                copy_payload=False, boundary_ready=not reset, dense_chunks=True, warp_comm=True,
                payload_published=True, scales_published=True, ready_reset_each_dispatch=reset)
            if not reset:
                from aiter.ops.flydsl.kernels.uniq_comm.dispatch_sdma import build_completed_dispatch_boundary
                boundary = build_completed_dispatch_boundary(
                    rank=case.rank, world=world, flag_offset=case.arena.offset("flags"))

            def quant_body():
                arguments = (ptr_arg(shared.x), ptr_arg(case.q), ptr_arg(case.scales),
                             ptr_arg(shared.out["a1"]), ptr_arg(shared.out["s1"]))
                if reset:
                    arguments += (ptr_arg(ready),)
                _run_compiled(quant, *arguments, current_stream_arg())

            def shared_body():
                shared_components["g1"]()
                shared_components["g2"]()

            def dispatch_body():
                _run_compiled(dispatch, ptr_arg(case.q), ptr_arg(case.scales),
                    ptr_arg(case.ids), ptr_arg(case.weights), case.arena.handle,
                    ptr_arg(case.counters), ptr_arg(ready), case.sdma.dev_comm.ptr,
                    ptr_arg(case.sdma.epoch), current_stream_arg())
                if not reset:
                    _run_compiled(boundary, case.arena.handle, ptr_arg(case.counters), current_stream_arg())

            quant_body()
            shared_owner.stream.wait_stream(main)
            dispatch_owner.stream.wait_stream(main)
            with torch.cuda.stream(shared_owner.stream):
                shared_body()
            with torch.cuda.stream(dispatch_owner.stream):
                dispatch_body()
            torch.cuda.synchronize()
            dist.barrier()
            graphs = [torch.cuda.CUDAGraph(keep_graph=True) for _ in range(5)]
            for index, body, stream in ((0, quant_body, capture_main), (1, shared_body, shared_owner.stream),
                                         (2, dispatch_body, dispatch_owner.stream)):
                with torch.cuda.graph(graphs[index], stream=stream):
                    body()
            for index in (3, 4):
                with torch.cuda.graph(graphs[index], stream=capture_main):
                    pass
            quant_start, quant_end = hip.instrument(graphs[0])
            pair_end, placeholder = ctypes.c_void_p(), ctypes.c_void_p()
            hip.call("hipEventCreateWithFlags", ctypes.byref(pair_end), 0)
            hip.call("hipEventCreateWithFlags", ctypes.byref(placeholder), 2)
            for index, event in ((3, placeholder), (4, pair_end)):
                node = ctypes.c_void_p()
                hip.call("hipGraphAddEventRecordNode", ctypes.byref(node),
                    ctypes.c_void_p(graphs[index].raw_cuda_graph()), None, 0, event)
            for graph in graphs[1:]:
                graph.instantiate()
            assert len(hip.nodes(ctypes.c_void_p(graphs[2].raw_cuda_graph()))) == (1 if reset else 2)
            chain = NativeReplayChain(main, shared_owner, dispatch_owner, [dict(graphs=graphs)])
            samples = []

            def replay():
                chain.replay()
                samples.append(hip.elapsed_us(quant_end, pair_end))
                return case.recv_q

            try:
                run_perftest(replay, num_warmup=5, num_iters=20,
                             num_rotate_args=1, use_cuda_event=True)
                assert len(samples) == 25
                torch.cuda.synchronize()
                dist.barrier()
                hit = case.check_dispatch(name)
                shared.check_pack(name)
                err = shared.check(name)
                duration = sum(samples[5:]) / 20
                nbytes = (3 * tokens * (hidden * (0.5 + 1 / 32) + topk * 8)
                          + tokens * hidden * (0.5 + 1 / 32 + 2)
                          + 3 * hidden * inter * (0.5 + 1 / 32))
                add_metrics(ret, name, duration, 6 * tokens * hidden * inter, nbytes, err)
                ret[f"{name} dispatch kernel nodes"] = 1 if reset else 2
                ret[f"{name} received token rows"] = hit
                print("READY_RESET_OVERLAP_TIMING", json.dumps(dict(
                    rank=case.rank, variant=name, samples_us=samples[5:], mean_us=duration)), flush=True)
                for iteration in range(3):
                    # Changed IDs and weights expose a stale early metadata COPY.
                    local = (original_ids % (experts + 1) + iteration + 1) % experts
                    case.all_ids.copy_(original_ids // (experts + 1) * (experts + 1) + local)
                    case.all_weights.copy_(original_weights * (iteration + 1) / 4)
                    case.ids[:, :topk].copy_(case.all_ids[first:last])
                    case.weights[:, :topk].copy_(case.all_weights[first:last])
                    epoch_before = int(case.sdma.epoch.item())
                    metadata_before = int(case.counters[0].item())
                    chain.replay()
                    torch.cuda.synchronize()
                    dist.barrier()
                    assert int(case.sdma.epoch.item()) == epoch_before + 3
                    expected = 8 if reset else int(case.counters[0].item()) * 8
                    assert torch.all(ready[:8] == expected).item(), f"{name}: per-replay ready count"
                    if reset:
                        assert int(case.counters[0].item()) == metadata_before
                    assert torch.all(ready[8:] == 0x13579).item(), f"{name}: reserved ready entries"
                    check_canaries({"ready": storage})
                    case.check_dispatch(f"{name}: fresh metadata round {iteration}")
                case.all_ids.copy_(original_ids)
                case.all_weights.copy_(original_weights)
                case.ids[:, :topk].copy_(case.all_ids[first:last])
                case.weights[:, :topk].copy_(case.all_weights[first:last])
            finally:
                torch.cuda.synchronize()
                chain.close()
                for graph in graphs:
                    graph.reset()
                for event in (pair_end, placeholder, quant_start, quant_end):
                    hip.call("hipEventDestroy", event)
    finally:
        torch.cuda.synchronize()
        shared_owner.close()
        dispatch_owner.close()
        case.close()
    return ret


OVERLAP_NATIVE_LIBRARY = None
OVERLAP_NATIVE_GRAPH_DONE = False
OVERLAP_DIAGNOSTIC_STAGES = False


def _log_overlap_stage(label, stage):
    if OVERLAP_DIAGNOSTIC_STAGES:
        aiter.logger.info("OVERLAP_DIAGNOSTIC_STAGE %s", json.dumps(dict(
            rank=int(os.environ.get("LOCAL_RANK", "0")), label=label, stage=stage)))


def _capture_overlap_branch(fn, stream):
    """Materialize one branch, then capture only its kernels on its own stream."""
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph(keep_graph=OVERLAP_NATIVE_GRAPH_DONE)
    with torch.cuda.graph(graph, stream=stream):
        fn()
    if OVERLAP_NATIVE_GRAPH_DONE:
        graph.instantiate()
    return graph


def _check_overlap_mask(owner, expected):
    """Query the runtime mask of the stream used for this branch's replay."""
    get_mask = owner.hip.hipExtStreamGetCUMask
    get_mask.argtypes = [ctypes.c_void_p, ctypes.c_uint32,
                         ctypes.POINTER(ctypes.c_uint32)]
    get_mask.restype = ctypes.c_int
    mask = (ctypes.c_uint32 * len(expected))()
    status = get_mask(owner.handle, len(expected), mask)
    assert status == 0, f"hipExtStreamGetCUMask failed: {status}"
    assert list(mask) == expected, f"Unexpected replay-stream CU mask: {list(mask)}"
    return sum(int(word).bit_count() for word in mask)


def _time_overlap_replays(fn):
    """Time the branch replays and their join, without an enclosing graph.

    Capturing this fork/join again lets the default HIP graph executor submit
    every kernel on one queue. The existing single-graph timed() helper is
    intentionally not used for the two-stream completion measurement.
    """
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Two-stream overlap replays must stay outside an outer graph")
    fn()
    torch.cuda.synchronize()
    return run_perftest(fn, num_warmup=5, num_iters=20,
                        num_rotate_args=1, use_cuda_event=True)


@benchmark()
def test_dispatch_shared_overlap(world, tokens, hidden, inter, experts, topk,
                                 routing, shared_cus, shared_cluster_m,
                                 shared_cluster_n, configs, shared_tile=(256, 256, 256),
                                  shared_workers=0, mask_layout="interleaved",
                                  dispatch_first=False, native_replay=False,
                                  shared_geometry=(2, 2, 4), shared_g2_cluster=(0, 0)):
    """Compare serial and concurrent dispatch/shared FFN with real CU masks.

    Dual-layout quant has already produced shared APRE input at this boundary.
    Its pack is materialized before timing, while both GEMMs and the complete
    dispatch rendezvous remain inside their separately captured branch graphs.
    Completion timing includes both replay launches and the final event join.
    """
    selected = select_candidates(DISPATCH_CONFIGS, configs)
    queues = max((option.get("dispatch_sdma_queues", 0)
                  for option in selected.values()), default=0)
    case = CommunicationCase(world, tokens, hidden, experts, topk, routing, sdma_queues=queues)
    shared = SharedCase(tokens, hidden, inter)
    # All ranks construct the same deterministic shared input. Use those bytes
    # in the communication oracle as well, so both streams consume one quant.
    case.q, case.scales = shared.q, shared.qs
    case.all_q = shared.q.repeat(world, 1)
    case.all_s = shared.qs.repeat(world, 1)
    if any(option.get("dispatch_origin_alias") for option in selected.values()):
        # Model the upstream quant's direct SYS-visible symmetric output.
        # This fixture setup remains outside the measured four-kernel boundary.
        first, last = case.rank * tokens, (case.rank + 1) * tokens
        case.q, case.scales = case.recv_q[first:last], case.recv_s[first:last]
        case.q.copy_(shared.q)
        case.scales.copy_(shared.qs)
        module = __import__(build_sdma_dispatch.__module__, fromlist=["build_origin_publication"])
        publication = module.build_origin_publication(tokens=tokens, hidden=hidden)

        def publish_origin():
            _run_compiled(publication, ptr_arg(case.q), ptr_arg(case.scales), current_stream_arg())

        case.publish_origin = publish_origin
        publish_origin()

    components = shared.components(flat=True, cluster_m=shared_cluster_m,
                                    cluster_n=shared_cluster_n,
                                    tile=shared_tile, workers=shared_workers,
                                    geometry=shared_geometry, g2_cluster=shared_g2_cluster)
    components["pack"]()
    torch.cuda.synchronize()
    shared.check_pack("overlap input")
    shared_mask, dispatch_mask = role_cu_masks(256, shared_cus)
    if mask_layout != "interleaved":
        if shared_cus != 64:
            raise ValueError("Experimental mask layouts retain exactly 64/192 CU bits")
        layouts = {
            "blocked8": [0x000000FF] * 8,
            "paired8": [0xC0C0C0C0] * 8,
            "half_alternating": [0x0000FFFF if i % 2 == 0 else 0 for i in range(8)],
            "isolated64": [0xFFFFFFFF, 0xFFFFFFFF] + [0] * 6,
        }
        shared_mask = layouts[mask_layout]
        assert sum(word.bit_count() for word in shared_mask) == 64
        dispatch_mask = [word ^ 0xFFFFFFFF for word in shared_mask]
    shared_owner = _MaskedStream(shared_mask, case.device)
    dispatch_owner = _MaskedStream(dispatch_mask, case.device)
    assert shared_owner.handle.value != dispatch_owner.handle.value
    input_ready = torch.cuda.Event()
    shared_done, dispatch_done = torch.cuda.Event(), torch.cuda.Event()
    graph_launch = shared_owner.hip.hipGraphLaunch
    graph_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    graph_launch.restype = ctypes.c_int
    dispatches = {name: case.dispatch_candidate(options)
                  for name, options in selected.items()
                  if not options.get("tdm_m") or hidden >= 2048}

    graphs = []
    native_contexts = []
    native = None
    if OVERLAP_DIAGNOSTIC_STAGES:
        tensors = {"q": case.q, "scales": case.scales, "ids": case.ids,
                   "weights": case.weights, **shared.out}
        regions = {name: dict(pointer=hex(case.arena.local_ptr(name)), bytes=size)
                   for name, size in case.arena.layout.regions}
        aiter.logger.info("OVERLAP_DIAGNOSTIC_MAP %s", json.dumps(dict(
            rank=case.rank, regions=regions,
            tensors={name: dict(pointer=hex(value.data_ptr()),
                bytes=value.numel() * value.element_size()) for name, value in tensors.items()})))
    if native_replay:
        library = (Path(OVERLAP_NATIVE_LIBRARY) if OVERLAP_NATIVE_LIBRARY else
                   Path(__file__).resolve().parents[1] / ".codex_tmp/uniq_comm_20261204/native_overlap_replay.so")
        native = ctypes.CDLL(str(library))
        native.uniq_overlap_create.argtypes = [ctypes.c_void_p] * 5
        native.uniq_overlap_create.restype = ctypes.c_void_p
        native.uniq_overlap_replay.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        native.uniq_overlap_replay.restype = ctypes.c_int
        native.uniq_overlap_single.argtypes = [ctypes.c_void_p, ctypes.c_int]
        native.uniq_overlap_single.restype = ctypes.c_int
        native.uniq_overlap_destroy.argtypes = [ctypes.c_void_p]
        native.uniq_overlap_destroy.restype = ctypes.c_int

    def shared_branch():
        components["g1"]()
        components["g2"]()

    def candidate(shared_graph, dispatch_graph, parallel):
        main = torch.cuda.current_stream(case.device)
        shared_exec = ctypes.c_void_p(shared_graph.raw_cuda_graph() if OVERLAP_NATIVE_GRAPH_DONE
                                     else shared_graph.raw_cuda_graph_exec())
        dispatch_exec = ctypes.c_void_p(dispatch_graph.raw_cuda_graph() if OVERLAP_NATIVE_GRAPH_DONE
                                       else dispatch_graph.raw_cuda_graph_exec())

        if native is not None:
            handle = native.uniq_overlap_create(
                ctypes.c_void_p(main.cuda_stream), shared_owner.handle,
                dispatch_owner.handle, shared_exec, dispatch_exec)
            if not handle:
                raise RuntimeError("Native overlap event creation failed")
            native_contexts.append(handle)

            def run_native():
                if parallel in (-1, -2):
                    status = native.uniq_overlap_single(handle, -parallel - 1)
                else:
                    status = native.uniq_overlap_replay(handle, int(parallel), int(dispatch_first))
                if status:
                    raise RuntimeError(f"Native overlap replay failed: {status}")
                return case.recv_q, shared.out["y"]

            return run_native

        def run():
            # Reuse one common-start event. wait_stream() allocates a new
            # event on every call, adding CPU overhead to this short subchain.
            input_ready.record(main)
            shared_owner.stream.wait_event(input_ready)
            if parallel:
                dispatch_owner.stream.wait_event(input_ready)
            # These fixed-buffer graphs contain no PyTorch allocation or RNG.
            # The public raw graph-exec handle permits an explicit HIP launch
            # stream without entering two Python stream contexts per replay.
            # Keep both CUDAGraph owners alive until all work is synchronized.
            first_dispatch = parallel and dispatch_first
            if first_dispatch:
                status = graph_launch(dispatch_exec, dispatch_owner.handle)
                if status:
                    raise RuntimeError(f"dispatch hipGraphLaunch failed: {status}")
                dispatch_done.record(dispatch_owner.stream)
            status = graph_launch(shared_exec, shared_owner.handle)
            if status:
                raise RuntimeError(f"shared hipGraphLaunch failed: {status}")
            shared_done.record(shared_owner.stream)
            if not parallel:
                dispatch_owner.stream.wait_event(shared_done)
            if not first_dispatch:
                status = graph_launch(dispatch_exec, dispatch_owner.handle)
                if status:
                    raise RuntimeError(f"dispatch hipGraphLaunch failed: {status}")
                dispatch_done.record(dispatch_owner.stream)
            main.wait_event(dispatch_done)
            main.wait_event(shared_done)
            return case.recv_q, shared.out["y"]

        return run

    ret = {"gfx": get_gfx_runtime(), "rank": case.rank,
           "replay": "separate_branch_graphs",
           "launch": "native_fork_join" if native_replay else "explicit_hipGraphLaunch",
           "dispatch_first": dispatch_first, "mask_layout": mask_layout,
           "shared_g2_cluster": shared_g2_cluster}
    flops = 6 * tokens * hidden * inter
    try:
        ret["shared_mask_cus"] = _check_overlap_mask(shared_owner, shared_mask)
        ret["dispatch_mask_cus"] = _check_overlap_mask(dispatch_owner, dispatch_mask)
        shared_graph = _capture_overlap_branch(shared_branch, shared_owner.stream)
        graphs.append(shared_graph)
        for name, dispatch in select_candidates(dispatches, configs).items():
            if hasattr(dispatch, "initialize"):
                dispatch.initialize()
                torch.cuda.synchronize()
                dist.barrier()
            dispatch_graph = _capture_overlap_branch(dispatch, dispatch_owner.stream)
            graphs.append(dispatch_graph)
            for scheduling in ("serial", "parallel"):
                label = f"{name} {scheduling}"
                _log_overlap_stage(label, "prepare")
                case.recv_q.fill_(0xA5)
                case.recv_s.fill_(0xA5)
                if hasattr(case, "publish_origin"):
                    # Poison only the destination portion of the fixture. Its
                    # local-origin slice is also the published quant source.
                    first, last = case.rank * tokens, (case.rank + 1) * tokens
                    case.q.copy_(case.all_q[first:last])
                    case.scales.copy_(case.all_s[first:last])
                    case.publish_origin()

                case.recv_ids.fill_(-1)
                case.recv_weights.fill_(float("nan"))
                shared.out["a2"].fill_(0xA5)
                shared.out["s2"].fill_(0xA5)
                shared.out["y"].fill_(float("nan"))
                torch.cuda.synchronize()
                dist.barrier()
                if hasattr(dispatch, "initialize"):
                    dispatch.initialize()
                    torch.cuda.synchronize()
                    dist.barrier()
                _log_overlap_stage(label, "timing")
                _, us = _time_overlap_replays(candidate(
                    shared_graph, dispatch_graph, scheduling == "parallel"))
                torch.cuda.synchronize()
                dist.barrier()
                _log_overlap_stage(label, "dispatch_check")
                hit = case.check_dispatch(label)
                case.check_dispatch_freshness(dispatch, label)
                _log_overlap_stage(label, "shared_check")
                err = shared.check(label)
                _log_overlap_stage(label, "checked")
                nbytes = (2 * hit * hidden * (0.5 + 1 / 32)
                          + world * tokens * topk * 8
                          + tokens * hidden * (0.5 + 1 / 32 + 2)
                          + 3 * hidden * inter * (0.5 + 1 / 32)
                          + 2 * tokens * inter * (0.5 + 1 / 32))
                add_metrics(ret, label, us, flops, nbytes, err)
                dist.barrier()
            if native is not None:
                for branch, mode in (("shared branch", -1), ("dispatch branch", -2)):
                    _, us = _time_overlap_replays(candidate(shared_graph, dispatch_graph, mode))
                    torch.cuda.synchronize()
                    dist.barrier()
                    # These controls use the same native event boundaries and
                    # fixed 64/192 masks, but exclude the other branch's work.
                    ret[f"{name} {branch} us"] = us
    finally:
        torch.cuda.synchronize()
        for handle in native_contexts:
            status = native.uniq_overlap_destroy(handle)
            if status:
                raise RuntimeError(f"Native overlap event destruction failed: {status}")
        for graph in graphs:
            graph.reset()
        dispatch_owner.close()
        shared_owner.close()
        case.close()
    return ret


def main():
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning("unique-comm communication unsupported on %s; skipping", get_gfx_runtime())
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-b", "--batch", type=int, nargs="+", default=[4])
    parser.add_argument("-s", "--mnk", type=dtypes.str2tuple, nargs="+", default=[(8192, 7168, 2048)])
    parser.add_argument("--experts", type=int, nargs="+", default=[64])
    parser.add_argument("--topk", type=int, nargs="+", default=[8])
    parser.add_argument("--routing", choices=["uniform", "zipf", "concentrated", "empty"], nargs="+", default=["uniform"])
    parser.add_argument("--modes", choices=["dispatch", "reduce", "rendezvous", "tail", "overlap", "ready_reset_overlap"], nargs="+", default=["dispatch", "reduce", "tail"])
    parser.add_argument("--dispatch-cus", type=int, nargs="+", choices=[128, 160, 192, 224, 256], default=[192])
    parser.add_argument("--shared-cus", type=int, nargs="+", choices=[16, 32, 64, 96, 128], default=[64])
    parser.add_argument("--shared-cluster-m", type=int, nargs="+", choices=[1, 2, 4], default=[4])
    parser.add_argument("--shared-cluster-n", type=int, nargs="+", choices=[1, 2, 4], default=[4])
    parser.add_argument("--shared-tile", type=dtypes.str2tuple, nargs="+", default=[(256, 256, 256)])
    parser.add_argument("--shared-geometry", type=dtypes.str2tuple, nargs="+", default=[(2, 2, 4)],
                        help="Shared GEMM m_warp,n_warp,num_buffers; APRE input uses M128 scales")
    parser.add_argument("--shared-workers", type=int, nargs="+", default=[0])
    parser.add_argument("--shared-g2-cluster", type=dtypes.str2tuple, nargs="+", default=[(0, 0)],
                        help="Independent shared GEMM2 cluster_m,cluster_n; zero follows GEMM1")
    parser.add_argument("--mask-layout", nargs="+", default=["interleaved"],
                        choices=["interleaved", "blocked8", "paired8", "half_alternating", "isolated64"])
    parser.add_argument("--dispatch-first", action="store_true")
    parser.add_argument("--native-replay", action="store_true")
    parser.add_argument("--configs", nargs="+", default=None)
    parser.add_argument("--components", choices=["dispatch", "rendezvous", "reduce", "chain"],
                        nargs="+", default=None,
                        help="Communication components to time; completion boundaries remain active")
    args = parser.parse_args()
    if "dispatch" in args.modes or "overlap" in args.modes:
        selected_dispatch = select_candidates(DISPATCH_CONFIGS, args.configs)
        queues = max((option.get("dispatch_sdma_queues", 0)
                      for option in selected_dispatch.values()), default=0)
        if queues:
            prepare_sdma(queues)
    if "reduce" in args.modes:
        selected = select_candidates(REDUCE_CONFIGS, args.configs)
        queues = max((option.get("sdma_queues", 0) for option in selected.values()), default=0)
        if queues:
            prepare_sdma(queues)
    if "tail" in args.modes or "ready_reset_overlap" in args.modes or "rendezvous" in args.modes:
        prepare_sdma(4)
    context = Dist()
    try:
        for mode in args.modes:
            rows = []
            for world, (tokens, hidden, inter), experts, topk, routing in itertools.product(
                    args.batch, args.mnk, args.experts, args.topk, args.routing):
                if mode == "dispatch":
                    for cus in args.dispatch_cus:
                        rows.append(test_dispatch(world, tokens, hidden, experts, topk,
                                                  routing, cus, args.configs, args.components))
                elif mode == "reduce":
                    rows.append(test_reduce_scatter(world, tokens, hidden, experts, topk,
                                                   routing, args.configs, args.components))
                elif mode == "rendezvous":
                    rows.append(test_scatter_rendezvous(world, tokens, hidden, experts, topk,
                                                       routing, args.configs))
                elif mode == "tail":
                    rows.append(test_reduce_combine_tail(world, tokens, hidden, experts, topk,
                                                        routing, args.configs))
                elif mode == "ready_reset_overlap":
                    rows.append(test_dispatch_ready_reset_overlap(
                        world, tokens, hidden, inter, experts, topk, routing, args.configs))
                else:
                    for cus, cm, cn, tile, workers, mask_layout, geometry, g2_cluster in itertools.product(
                            args.shared_cus, args.shared_cluster_m, args.shared_cluster_n,
                            args.shared_tile, args.shared_workers, args.mask_layout,
                            args.shared_geometry, args.shared_g2_cluster):
                        if (tokens, hidden, inter, cus, cm, cn) == (8192, 7168, 2048, 16, 1, 4):
                            # This sparse CU mask stalled during first launch.
                            # Keep other masks and smaller clusters testable.
                            aiter.logger.warning("Skipping unvalidated T8192 shared16/CM1/CN4 CU mask")
                            continue
                        rows.append(test_dispatch_shared_overlap(
                            world, tokens, hidden, inter, experts, topk, routing,
                            cus, cm, cn, args.configs, tile, workers, mask_layout,
                            args.dispatch_first, args.native_replay, geometry, g2_cluster))
            all_rows = context.gather_objects(rows)
            if context.rank == 0:
                summarize(f"uniq_communication_{mode}", [row for rank_rows in all_rows for row in rank_rows])
    finally:
        context.shutdown()


if __name__ == "__main__":
    main()
