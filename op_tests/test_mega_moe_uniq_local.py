# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Accuracy and tuning of noncommunication unique-comm MoE kernels.

The routed GEMM1/GEMM2 kernels are deliberately excluded. Inputs and output
buffers use the production EP4 receive-row and M256-padded grouped layouts.
This module is importable by the communication test without running a sweep.
"""

import argparse
import json
import inspect
import itertools
import json
import math
import os

import aiter
import pandas as pd
import torch
from aiter import QuantType, dtypes, get_torch_quant
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.kernels.tensor_shim import (
    _run_compiled, current_stream_arg, ptr_arg,
)
from aiter.ops.flydsl.uniq_moe_gfx1250 import (
    DEFAULT_TUNING, _MaskedStream, _quant_shared_options, build_flat_preshuffle, build_kernels, build_preshuffle,
    build_route_preshuffle, role_cu_masks,
)
from aiter.ops.flydsl.uniq_grouped_gemm_mxfp4 import flydsl_grouped_gemm_a8w4_masked
from aiter.ops.flydsl.kernels.uniq_comm.quant_preshuffle import build_quant_preshuffle
from aiter.ops.flydsl.kernels.uniq_comm.combine_routed import build_routed_combine
from aiter.test_common import benchmark, checkAllclose, run_perftest
from aiter.utility import fp4_utils
from op_tests.multigpu_tests.bench_mega_moe import (
    _mxfp4_dequant, raw_quant_weights, shuffle_group,
)


SUPPORTED_GFX = ["gfx1250"]
CANARY_BYTES = 256
COMBINE_BACKEND_FACTORY = None
ROUTED_COMBINE_BACKEND_FACTORY = None
ROUTE_CONFIGS = {
    "current_default": dict(
        chunk_size=DEFAULT_TUNING.route_chunk,
        histogram_threads=DEFAULT_TUNING.route_histogram_threads,
        pack_threads=DEFAULT_TUNING.route_pack_threads,
        pack_workers=DEFAULT_TUNING.route_pack_workers,
        proportional_workers=DEFAULT_TUNING.route_proportional_workers,
        adaptive_workers=DEFAULT_TUNING.route_adaptive_workers,
        coalesced_input=DEFAULT_TUNING.route_coalesced_input,
        tdm_input=getattr(DEFAULT_TUNING, "route_tdm_input", False),
        tdm_pad=getattr(DEFAULT_TUNING, "route_tdm_pad", 0),
        wave_scan=getattr(DEFAULT_TUNING, "route_wave_scan", False)),
    "production": dict(chunk_size=4096, pack_workers=2048,
                       proportional_workers=True, adaptive_workers=True),
    "bucket_c512": dict(chunk_size=512, pack_workers=2048,
                         proportional_workers=True, adaptive_workers=True),
    "bucket_c1024": dict(chunk_size=1024, pack_workers=2048,
                          proportional_workers=True, adaptive_workers=True),
    "bucket_c2048": dict(chunk_size=2048, pack_workers=2048,
                          proportional_workers=True, adaptive_workers=True),
    "bucket_c512h128": dict(chunk_size=512, histogram_threads=128, pack_workers=2048,
                            proportional_workers=True, adaptive_workers=True),
    "bucket_c1024h128": dict(chunk_size=1024, histogram_threads=128, pack_workers=2048,
                             proportional_workers=True, adaptive_workers=True),
    "bucket_c1024h512": dict(chunk_size=1024, histogram_threads=512, pack_workers=2048,
                             proportional_workers=True, adaptive_workers=True),
    "c1024w256": dict(chunk_size=1024, pack_workers=256),
    "c2048w512": dict(chunk_size=2048, pack_workers=512),
    "c4096w512": dict(chunk_size=4096, pack_workers=512),
    "c4096w2048": dict(chunk_size=4096, pack_workers=2048),
    "c4096w2048_proportional": dict(chunk_size=4096, pack_workers=2048, proportional_workers=True),
    "c4096w2048_adaptive": dict(chunk_size=4096, pack_workers=2048,
                               proportional_workers=True, adaptive_workers=True),
    "coalesced_w1024": dict(chunk_size=4096, pack_workers=1024,
                            proportional_workers=True, adaptive_workers=True,
                            coalesced_input=True),
    "coalesced_w2048": dict(chunk_size=4096, pack_workers=2048,
                            proportional_workers=True, adaptive_workers=True,
                            coalesced_input=True),
    "p4h512w1024": dict(expert_partitions=4, histogram_threads=512, pack_workers=1024),
    "p8h256w2048": dict(expert_partitions=8, histogram_threads=256, pack_workers=2048),
}
if "compact_bucket" in inspect.signature(build_route_preshuffle).parameters:
    ROUTE_CONFIGS['compact_c512h512'] = {'chunk_size': 512, 'histogram_threads': 512, 'pack_threads': 256, 'pack_workers': 1024, 'proportional_workers': True, 'adaptive_workers': True, 'tdm_input': True, 'tdm_pad': 4, 'wave_scan': True, 'compact_bucket': True}
    ROUTE_CONFIGS['compact_c1024h512'] = {'chunk_size': 1024, 'histogram_threads': 512, 'pack_threads': 256, 'pack_workers': 1024, 'proportional_workers': True, 'adaptive_workers': True, 'tdm_input': True, 'tdm_pad': 4, 'wave_scan': True, 'compact_bucket': True}
    ROUTE_CONFIGS['compact_c256h256'] = {'chunk_size': 256, 'histogram_threads': 256, 'pack_threads': 256, 'pack_workers': 1024, 'proportional_workers': True, 'adaptive_workers': True, 'tdm_input': True, 'tdm_pad': 4, 'wave_scan': True, 'compact_bucket': True}
if "compact_bucket" in inspect.signature(build_route_preshuffle).parameters:
    ROUTE_CONFIGS['compact_c512h128'] = {'chunk_size': 512, 'histogram_threads': 128, 'pack_threads': 256, 'pack_workers': 1024, 'proportional_workers': True, 'adaptive_workers': True, 'tdm_input': True, 'tdm_pad': 4, 'wave_scan': True, 'compact_bucket': True}
    ROUTE_CONFIGS['compact_c1024h256'] = {'chunk_size': 1024, 'histogram_threads': 256, 'pack_threads': 256, 'pack_workers': 1024, 'proportional_workers': True, 'adaptive_workers': True, 'tdm_input': True, 'tdm_pad': 4, 'wave_scan': True, 'compact_bucket': True}
    ROUTE_CONFIGS['compact_c2048h256'] = {'chunk_size': 2048, 'histogram_threads': 256, 'pack_threads': 256, 'pack_workers': 1024, 'proportional_workers': True, 'adaptive_workers': True, 'tdm_input': True, 'tdm_pad': 4, 'wave_scan': True, 'compact_bucket': True}
if "bucket_unroll" in inspect.signature(build_route_preshuffle).parameters:
    ROUTE_CONFIGS["bucket_legacy_c512h128"] = dict(
        chunk_size=512, histogram_threads=128, pack_threads=256, pack_workers=1024,
        proportional_workers=True, adaptive_workers=True, tdm_input=True, tdm_pad=4, wave_scan=True)
    ROUTE_CONFIGS['bucket_align_c512h128'] = {'chunk_size': 512, 'histogram_threads': 128, 'pack_threads': 256, 'pack_workers': 1024, 'proportional_workers': True, 'adaptive_workers': True, 'tdm_input': True, 'tdm_pad': 4, 'wave_scan': True, 'bucket_vector4': True, 'inverse_vector4': True, 'bucket_relative_ids': True, 'bucket_unroll': False, 'bucket_early_inverse': False, 'bucket_aligned_entries': True}
    ROUTE_CONFIGS['bucket_early_c1024h256'] = {'chunk_size': 1024, 'histogram_threads': 256, 'pack_threads': 256, 'pack_workers': 1024, 'proportional_workers': True, 'adaptive_workers': True, 'tdm_input': True, 'tdm_pad': 4, 'wave_scan': True, 'bucket_vector4': True, 'inverse_vector4': True, 'bucket_relative_ids': True, 'bucket_unroll': False, 'bucket_early_inverse': True, 'bucket_aligned_entries': True}
    ROUTE_CONFIGS['bucket_unroll_c512h128'] = {'chunk_size': 512, 'histogram_threads': 128, 'pack_threads': 256, 'pack_workers': 1024, 'proportional_workers': True, 'adaptive_workers': True, 'tdm_input': True, 'tdm_pad': 4, 'wave_scan': True, 'bucket_vector4': False, 'inverse_vector4': True, 'bucket_relative_ids': True, 'bucket_unroll': True, 'bucket_early_inverse': True, 'bucket_aligned_entries': True}
if "bucket_relative_ids" in inspect.signature(build_route_preshuffle).parameters:
    ROUTE_CONFIGS['bucket_rel_c512h128'] = {'chunk_size': 512, 'histogram_threads': 128, 'pack_threads': 256, 'pack_workers': 1024, 'proportional_workers': True, 'adaptive_workers': True, 'tdm_input': True, 'tdm_pad': 4, 'wave_scan': True, 'bucket_vector4': True, 'inverse_vector4': True, 'bucket_relative_ids': True}
    ROUTE_CONFIGS['bucket_rel_c1024h256'] = {'chunk_size': 1024, 'histogram_threads': 256, 'pack_threads': 256, 'pack_workers': 1024, 'proportional_workers': True, 'adaptive_workers': True, 'tdm_input': True, 'tdm_pad': 4, 'wave_scan': True, 'bucket_vector4': True, 'inverse_vector4': True, 'bucket_relative_ids': True}
    ROUTE_CONFIGS['bucket_rel_c2048h256'] = {'chunk_size': 2048, 'histogram_threads': 256, 'pack_threads': 256, 'pack_workers': 1024, 'proportional_workers': True, 'adaptive_workers': True, 'tdm_input': True, 'tdm_pad': 4, 'wave_scan': True, 'bucket_vector4': True, 'inverse_vector4': True, 'bucket_relative_ids': True}
if "bucket_vector_width" in inspect.signature(build_route_preshuffle).parameters:
    ROUTE_CONFIGS['bucket_c512h256v2inv4'] = {'chunk_size': 512, 'histogram_threads': 256, 'pack_threads': 256, 'pack_workers': 1024, 'proportional_workers': True, 'adaptive_workers': True, 'tdm_input': True, 'tdm_pad': 4, 'wave_scan': True, 'bucket_vector4': True, 'bucket_vector_width': 2, 'bucket_read_cpol': 0, 'bucket_write_cpol': 0, 'inverse_vector4': True}
    ROUTE_CONFIGS['bucket_c1024h256v4inv4'] = {'chunk_size': 1024, 'histogram_threads': 256, 'pack_threads': 256, 'pack_workers': 1024, 'proportional_workers': True, 'adaptive_workers': True, 'tdm_input': True, 'tdm_pad': 4, 'wave_scan': True, 'bucket_vector4': True, 'bucket_vector_width': 4, 'bucket_read_cpol': 0, 'bucket_write_cpol': 0, 'inverse_vector4': True}
    ROUTE_CONFIGS['bucket_c256h128v2inv4'] = {'chunk_size': 256, 'histogram_threads': 128, 'pack_threads': 256, 'pack_workers': 1024, 'proportional_workers': True, 'adaptive_workers': True, 'tdm_input': True, 'tdm_pad': 4, 'wave_scan': True, 'bucket_vector4': True, 'bucket_vector_width': 2, 'bucket_read_cpol': 0, 'bucket_write_cpol': 0, 'inverse_vector4': True}
if "inverse_vector4" in inspect.signature(build_route_preshuffle).parameters:
    ROUTE_CONFIGS['bucket_inv4r17s17'] = {'chunk_size': 512, 'histogram_threads': 128, 'pack_threads': 256, 'pack_workers': 1024, 'proportional_workers': True, 'adaptive_workers': True, 'tdm_input': True, 'tdm_pad': 4, 'wave_scan': True, 'bucket_vector4': True, 'bucket_read_cpol': 17, 'bucket_write_cpol': 17, 'inverse_vector4': True}
    ROUTE_CONFIGS['bucket_inv4r22s23'] = {'chunk_size': 512, 'histogram_threads': 128, 'pack_threads': 256, 'pack_workers': 1024, 'proportional_workers': True, 'adaptive_workers': True, 'tdm_input': True, 'tdm_pad': 4, 'wave_scan': True, 'bucket_vector4': True, 'bucket_read_cpol': 22, 'bucket_write_cpol': 23, 'inverse_vector4': True}
    ROUTE_CONFIGS['bucket_inv4r0s0'] = {'chunk_size': 512, 'histogram_threads': 128, 'pack_threads': 256, 'pack_workers': 1024, 'proportional_workers': True, 'adaptive_workers': True, 'tdm_input': True, 'tdm_pad': 4, 'wave_scan': True, 'bucket_vector4': True, 'bucket_read_cpol': 0, 'bucket_write_cpol': 0, 'inverse_vector4': True}
if "bucket_vector4" in inspect.signature(build_route_preshuffle).parameters:
    ROUTE_CONFIGS['bucket4_v0r22s23'] = {'chunk_size': 512, 'histogram_threads': 128, 'pack_threads': 256, 'pack_workers': 1024, 'proportional_workers': True, 'adaptive_workers': True, 'tdm_input': True, 'tdm_pad': 4, 'wave_scan': True, 'bucket_vector4': False, 'bucket_read_cpol': 22, 'bucket_write_cpol': 23}
    ROUTE_CONFIGS['bucket4_v1r17s17'] = {'chunk_size': 512, 'histogram_threads': 128, 'pack_threads': 256, 'pack_workers': 1024, 'proportional_workers': True, 'adaptive_workers': True, 'tdm_input': True, 'tdm_pad': 4, 'wave_scan': True, 'bucket_vector4': True, 'bucket_read_cpol': 17, 'bucket_write_cpol': 17}
    ROUTE_CONFIGS['bucket4_v1r22s23'] = {'chunk_size': 512, 'histogram_threads': 128, 'pack_threads': 256, 'pack_workers': 1024, 'proportional_workers': True, 'adaptive_workers': True, 'tdm_input': True, 'tdm_pad': 4, 'wave_scan': True, 'bucket_vector4': True, 'bucket_read_cpol': 22, 'bucket_write_cpol': 23}
if "tdm_pad" in inspect.signature(build_route_preshuffle).parameters:
    ROUTE_CONFIGS['bucketpack_c512h128'] = {'chunk_size': 512, 'histogram_threads': 128, 'pack_threads': 256, 'pack_workers': 1024, 'proportional_workers': True, 'adaptive_workers': True, 'tdm_input': True, 'tdm_pad': 4, 'wave_scan': True}
    ROUTE_CONFIGS['bucketpack_c512h256'] = {'chunk_size': 512, 'histogram_threads': 256, 'pack_threads': 256, 'pack_workers': 1024, 'proportional_workers': True, 'adaptive_workers': True, 'tdm_input': True, 'tdm_pad': 4, 'wave_scan': True}
    ROUTE_CONFIGS['bucketpack_c256h128'] = {'chunk_size': 256, 'histogram_threads': 128, 'pack_threads': 256, 'pack_workers': 1024, 'proportional_workers': True, 'adaptive_workers': True, 'tdm_input': True, 'tdm_pad': 4, 'wave_scan': True}
    ROUTE_CONFIGS['bound_bucket_c1024'] = {'chunk_size': 1024, 'histogram_threads': 128, 'pack_threads': 256, 'pack_workers': 1024, 'proportional_workers': True, 'adaptive_workers': True, 'tdm_input': True, 'tdm_pad': 4, 'wave_scan': True}
    ROUTE_CONFIGS['bound_bucket_c2048'] = {'chunk_size': 2048, 'histogram_threads': 128, 'pack_threads': 256, 'pack_workers': 1024, 'proportional_workers': True, 'adaptive_workers': True, 'tdm_input': True, 'tdm_pad': 4, 'wave_scan': True}
    ROUTE_CONFIGS['bound_bucket_c4096'] = {'chunk_size': 4096, 'histogram_threads': 128, 'pack_threads': 256, 'pack_workers': 1024, 'proportional_workers': True, 'adaptive_workers': True, 'tdm_input': True, 'tdm_pad': 4, 'wave_scan': True}
    ROUTE_CONFIGS['tdmpad4_wavescan'] = {'chunk_size': 4096, 'pack_threads': 256, 'pack_workers': 1024, 'proportional_workers': True, 'adaptive_workers': True, 'tdm_input': True, 'tdm_pad': 4, 'wave_scan': True}
    ROUTE_CONFIGS['tdmpad8_wavescan'] = {'chunk_size': 4096, 'pack_threads': 256, 'pack_workers': 1024, 'proportional_workers': True, 'adaptive_workers': True, 'tdm_input': True, 'tdm_pad': 8, 'wave_scan': True}
    ROUTE_CONFIGS['tdmpad16_wavescan'] = {'chunk_size': 4096, 'pack_threads': 256, 'pack_workers': 1024, 'proportional_workers': True, 'adaptive_workers': True, 'tdm_input': True, 'tdm_pad': 16, 'wave_scan': True}
if "cluster_hist" in inspect.signature(build_route_preshuffle).parameters:
    ROUTE_CONFIGS['clusterhist2c2048'] = {'chunk_size': 2048, 'histogram_threads': 128, 'input_splits': 2, 'cluster_hist': True, 'pack_workers': 2048, 'proportional_workers': True, 'adaptive_workers': True}
    ROUTE_CONFIGS['clusterhist4c2048'] = {'chunk_size': 2048, 'histogram_threads': 128, 'input_splits': 4, 'cluster_hist': True, 'pack_workers': 2048, 'proportional_workers': True, 'adaptive_workers': True}
    ROUTE_CONFIGS['clusterhist8c4096'] = {'chunk_size': 4096, 'histogram_threads': 128, 'input_splits': 8, 'cluster_hist': True, 'pack_workers': 2048, 'proportional_workers': True, 'adaptive_workers': True}
if "input_splits" in inspect.signature(build_route_preshuffle).parameters:
    for _split in (2, 4, 8):
        ROUTE_CONFIGS[f"insplit{_split}"] = dict(
            chunk_size=4096, histogram_threads=128, input_splits=_split,
            pack_workers=2048, proportional_workers=True, adaptive_workers=True)
if "bucket_slices" in inspect.signature(build_route_preshuffle).parameters:
    for _slices, _threads in ((2, 256), (4, 256), (8, 128)):
        ROUTE_CONFIGS[f"slice{_slices}_h{_threads}"] = dict(
            chunk_size=4096, histogram_threads=_threads, bucket_slices=_slices,
            pack_workers=2048, proportional_workers=True, adaptive_workers=True)
if "bucket_fast" in inspect.signature(build_route_preshuffle).parameters:
    for _chunk, _threads in ((256, 128), (512, 128), (512, 256)):
        ROUTE_CONFIGS[f"fast_c{_chunk}h{_threads}"] = dict(
            chunk_size=_chunk, histogram_threads=_threads, bucket_fast=True,
            pack_workers=2048, proportional_workers=True, adaptive_workers=True)
if "metadata_width" in inspect.signature(build_route_preshuffle).parameters:
    ROUTE_CONFIGS.update({
        "meta4w2048": dict(chunk_size=4096, pack_workers=2048,
                          proportional_workers=True, adaptive_workers=True,
                          metadata_width=4),
        "meta8w2048": dict(chunk_size=4096, pack_workers=2048,
                          proportional_workers=True, adaptive_workers=True,
                          metadata_width=8),
        "meta8w1024": dict(chunk_size=4096, pack_workers=1024,
                          proportional_workers=True, adaptive_workers=True,
                          metadata_width=8),
    })
if "reg_transpose" in inspect.signature(build_route_preshuffle).parameters:
    for _name, _threads, _workers in (("reg_t128w2048", 128, 2048),
                                     ("reg_t256w2048", 256, 2048),
                                     ("reg_t256w4096", 256, 4096)):
        ROUTE_CONFIGS[_name] = dict(chunk_size=4096, pack_threads=_threads,
                                   pack_workers=_workers, reg_transpose=True,
                                   proportional_workers=True, adaptive_workers=True)
if "reg_prefetch" in inspect.signature(build_route_preshuffle).parameters:
    for prefetch in (2, 4, 8):
        ROUTE_CONFIGS[f"reg_t256w2048_p{prefetch}"] = dict(
            chunk_size=4096, pack_threads=256, pack_workers=2048,
            reg_transpose=True, reg_prefetch=prefetch,
            proportional_workers=True, adaptive_workers=True)
if "wave_prefix" in inspect.signature(build_route_preshuffle).parameters:
    for _prefetch in (0, 4, 8):
        ROUTE_CONFIGS[f"wavescan_cp{_prefetch}"] = dict(
            chunk_size=4096, pack_threads=256, pack_workers=2048,
            proportional_workers=True, adaptive_workers=True,
            reg_transpose=True, reg_prefetch=2, wave_prefix=True, count_prefetch=_prefetch)
if "pack_load_cpol" in inspect.signature(build_route_preshuffle).parameters:
    ROUTE_CONFIGS['copy512w1024p2'] = {'chunk_size': 4096, 'reg_transpose': True, 'wave_prefix': True, 'pack_threads': 512, 'pack_workers': 1024, 'reg_prefetch': 2}
    ROUTE_CONFIGS['copy512w2048p1'] = {'chunk_size': 4096, 'reg_transpose': True, 'wave_prefix': True, 'pack_threads': 512, 'pack_workers': 2048, 'reg_prefetch': 1}
    ROUTE_CONFIGS['copy256w1024cp22'] = {'chunk_size': 4096, 'reg_transpose': True, 'wave_prefix': True, 'pack_threads': 256, 'pack_workers': 1024, 'reg_prefetch': 2, 'pack_load_cpol': 22, 'pack_store_cpol': 23}
if "tdm_input" in inspect.signature(build_route_preshuffle).parameters:
    ROUTE_CONFIGS['tdmin_t256w1024'] = {'chunk_size': 4096, 'proportional_workers': True, 'adaptive_workers': True, 'tdm_input': True, 'pack_threads': 256, 'pack_workers': 1024, 'tdm_output': False}
    ROUTE_CONFIGS['tdmin_t512w1024'] = {'chunk_size': 4096, 'proportional_workers': True, 'adaptive_workers': True, 'tdm_input': True, 'pack_threads': 512, 'pack_workers': 1024, 'tdm_output': False}
    ROUTE_CONFIGS['tdmio_t256w2048'] = {'chunk_size': 4096, 'proportional_workers': True, 'adaptive_workers': True, 'tdm_input': True, 'pack_threads': 256, 'pack_workers': 2048, 'tdm_output': True}
if "reg_rows" in inspect.signature(build_route_preshuffle).parameters:
    for _rows, _prefetch in ((4, 2), (2, 2), (4, 1)):
        ROUTE_CONFIGS[f"reg_r{_rows}p{_prefetch}"] = dict(
            chunk_size=4096, pack_threads=256, pack_workers=2048,
            proportional_workers=True, adaptive_workers=True,
            reg_transpose=True, reg_prefetch=_prefetch, wave_prefix=True, reg_rows=_rows)
if "bucket_vector_init" in inspect.signature(build_route_preshuffle).parameters:
    for _name, _threads, _vector, _unroll in (
            ("bucket_h512", 512, False, False),
            ("bucket_v4u256", 256, True, True),
            ("bucket_v4u512", 512, True, True)):
        ROUTE_CONFIGS[_name] = dict(chunk_size=4096, histogram_threads=_threads,
                                    bucket_vector_init=_vector, bucket_unroll=_unroll,
                                    pack_workers=2048, proportional_workers=True,
                                    adaptive_workers=True)


def guarded(shape, dtype, device):
    nbytes = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
    storage = torch.full((nbytes + CANARY_BYTES,), 0xA5,
                         dtype=torch.uint8, device=device)
    return storage, storage[:nbytes].view(dtype).reshape(shape)


def exact(ref, out, name):
    if ref.numel() == 0:
        assert out.numel() == 0, name
        return 0.0
    error = checkAllclose(ref.to(dtypes.fp32), out.to(dtypes.fp32),
                          rtol=0, atol=0, tol_err_ratio=0, msg=name)
    assert error == 0, f"{name}: {error:.3%} mismatched elements"
    return error


def check_canaries(storages):
    for name, storage in storages.items():
        assert torch.all(storage[-CANARY_BYTES:] == 0xA5).item(), name


def timed(fn, stream=None):
    """GPU events inside the graph avoid CPU launch gaps for short kernels."""
    from op_tests.uniq_gpu_timing import timed_native
    return timed_native(fn, stream=stream)


def timed_component(body, completion):
    """Time one communication body; preserve its untimed completion/epoch."""
    from op_tests.uniq_gpu_timing import timed_native
    return timed_native(body, completion=completion)


def timed_with_producer(producer, body):
    """Refresh overwritten inputs on every replay, then time the consumer.

    Both graphs execute on the same queue. The returned chain duration retains
    the producer; the consumer duration is a screen, pending a real-model run.
    """
    producer()
    body()
    torch.cuda.synchronize()
    graphs = []
    for callback in (producer, body):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = callback()
        graphs.append(graph)
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(25)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(25)]
    sample = 0

    def replay():
        nonlocal sample
        graphs[0].replay()
        starts[sample].record()
        graphs[1].replay()
        ends[sample].record()
        sample += 1
        return result

    output, chain_us = run_perftest(replay, num_warmup=5, num_iters=20,
                                   num_rotate_args=1, use_cuda_event=True)
    torch.cuda.synchronize()
    assert sample == 25
    us = sum(start.elapsed_time(end) for start, end in zip(starts[5:], ends[5:])) * 50
    for graph in graphs:
        graph.reset()
    return output, us, chain_us


@benchmark()
def test_reuse_final_combine(world, tokens, hidden, configs):
    """Measure safe output aliasing with an identical refresh for each control.

    This fixture is not a production performance result. The full chain must
    verify that its real producers refresh the aliased plane before each use.
    """
    module = __import__(build_kernels.__module__, fromlist=["build_split_issue_combine"])
    factory = module.build_split_issue_combine
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(0)
    pstore, partials = guarded((world, tokens, hidden), torch.bfloat16, device)
    sstore, shared = guarded((tokens, hidden), torch.bfloat16, device)
    ostore, output = guarded((tokens, hidden), torch.bfloat16, device)
    partials.copy_(torch.randn_like(partials))
    shared.copy_(torch.randn_like(shared))
    gold_partial = partials[0].clone()
    gold_shared = shared.clone()
    counters = torch.zeros(3, dtype=torch.int64, device=device)
    choices = {
        "reuse_shared_wb23": dict(alias="shared", store_cpol=23),
        "reuse_shared_wb19": dict(alias="shared", store_cpol=19),
        "reuse_partial_wb19": dict(alias="partial", store_cpol=19),
    }
    selected = select_candidates(choices, configs)
    ret = {"gfx": get_gfx_runtime(), "timing": "refreshed input fixture; production acceptance required"}
    nbytes = (world + 2) * tokens * hidden * 2
    flops = world * tokens * hidden
    for name, options in selected.items():
        baseline = factory(world=world, tokens=tokens, hidden=hidden, split=2,
                           store_cpol=23)
        optimized = factory(world=world, tokens=tokens, hidden=hidden, split=2,
                            store_cpol=options["store_cpol"])
        target = shared if options["alias"] == "shared" else partials[0]
        gold_ref = gold_shared if options["alias"] == "shared" else gold_partial
        gold = gold_ref.clone()

        def producer():
            target.copy_(gold)
            return target

        def consumer(exe, destination):
            def run():
                _run_compiled(exe, ptr_arg(partials), ptr_arg(shared), ptr_arg(destination),
                              0, ptr_arg(counters), current_stream_arg())
                return destination
            return run

        # Deliberately change the overwritten input between invocations. A
        # repeated in-place sum without a refreshed producer must fail here.
        for shift in (0.0, 0.125):
            gold.copy_(gold_ref + shift)
            producer()
            ref = run_torch_combine(partials, shared)
            baseline_body = consumer(baseline, output)
            optimized_body = consumer(optimized, target)
            baseline_body()
            exact(ref, output, f"{name}: separate output")
            optimized_body()
            exact(ref, target, f"{name}: aliased output")
            producer()
        # Restore the unshifted data so all three screens use the same input.
        gold.copy_(gold_ref)
        producer()
        ref = run_torch_combine(partials, shared)
        for label, exe, destination in (("production", baseline, output),
                                         (name, optimized, target)):
            out, us, chain_us = timed_with_producer(producer, consumer(exe, destination))
            err = exact(ref, out, f"{name}: {label} refreshed consumer")
            check_canaries({"partials": pstore, "shared": sstore, "out": ostore})
            add_metrics(ret, label + " combine", us, flops, nbytes, err)
            ret[label + " chain us"] = chain_us
            producer()
        aiter.logger.info("COMBINE_REUSE_SCREEN %s", json.dumps(dict(
            candidate=name, alias=options["alias"], store_cpol=options["store_cpol"],
            bytes=nbytes, refresh_bytes=tokens * hidden * 4,
            acceptance="requires real producer/consumer integration")))
    return ret


@benchmark()
def test_routed_final_combine(world, tokens, hidden, experts, topk, routing, configs):
    """Real origin routing determines which rank's BF16 partial can be zero."""
    factory = build_routed_combine
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(0)
    pstore, partials = guarded((world, tokens, hidden), torch.bfloat16, device)
    sstore, shared = guarded((tokens, hidden), torch.bfloat16, device)
    ostore, output = guarded((tokens, hidden), torch.bfloat16, device)
    istore, ids = guarded((tokens, topk + 1), torch.int32, device)
    routed, _ = make_routing(tokens, experts, world, topk, device, routing)
    ids[:, :topk].copy_(routed)
    ids[:, topk].fill_(experts)  # The reserved shared column must be ignored.
    partials.copy_(torch.randn_like(partials))
    shared.copy_(torch.randn_like(shared))
    present = torch.stack([((routed >= peer * (experts + 1)) &
                           (routed < peer * (experts + 1) + experts)).any(-1)
                           for peer in range(world)])
    partials.masked_fill_(~present[..., None], 0)
    ref = run_torch_combine(partials, shared)
    counters = torch.zeros(3, dtype=torch.int64, device=device)
    choices = {
        "production": dict(rows=DEFAULT_TUNING.combine_routed_rows,
                           chunk_h=DEFAULT_TUNING.combine_routed_h),
        "routed_m4h1024": dict(rows=4, chunk_h=1024),
        "routed_m8h1024": dict(rows=8, chunk_h=1024),
        "routed_m4h1792": dict(rows=4, chunk_h=1792),
    }
    if ROUTED_COMBINE_BACKEND_FACTORY is not None:
        choices.update(ROUTED_COMBINE_BACKEND_FACTORY(
            world, tokens, hidden, partials, shared, output, counters, ids))
    selected = select_candidates(choices, configs)
    ret = {"gfx": get_gfx_runtime(), "nonzero_peer_rows": int(present.sum().item())}
    for name, options in selected.items():
        if callable(options):
            run = options
            poison_absent = getattr(run, "skip_empty", True)
        else:
            kernel_options = dict(options)
            poison_absent = kernel_options.pop("skip_empty", True)
            exe = factory(world=world, tokens=tokens, hidden=hidden, experts=experts,
                          route_k=topk, skip_empty=poison_absent, advance_epoch=False, **kernel_options)

            def run():
                _run_compiled(exe, ptr_arg(partials), ptr_arg(shared), ptr_arg(output),
                              ptr_arg(counters), ptr_arg(ids), current_stream_arg())
                return output

        # Poison every absent contribution. Reading a missing plane or the
        # shared metadata column cannot silently pass this exact comparison.
        if poison_absent:
            partials.masked_fill_(~present[..., None], float("nan"))
        output.fill_(float("nan"))
        run()
        exact(ref, output, f"{name}: poisoned absent peer planes")
        partials.masked_fill_(~present[..., None], 0)
        out, us = timed(run)
        err = exact(ref, out, f"{name}: complete ordered combine")
        check_canaries({"partials": pstore, "shared": sstore, "output": ostore, "ids": istore})
        nbytes = (int(present.sum().item()) + 2 * tokens) * hidden * 2 + tokens * topk * 4
        add_metrics(ret, name, us, world * tokens * hidden, nbytes, err)
    return ret


def add_metrics(ret, name, us, flops, nbytes, err):
    ret[f"{name} us"] = float(us)
    ret[f"{name} TFLOPS"] = flops / us / 1e6
    ret[f"{name} TB/s"] = nbytes / us / 1e6
    ret[f"{name} err"] = float(err)


def select_candidates(candidates, configs):
    if configs is None:
        return candidates
    unknown = set(configs) - candidates.keys()
    if unknown:
        raise ValueError(f"Unknown candidates: {sorted(unknown)}")
    return {name: candidates[name] for name in configs}


def make_routing(rows, experts, world, topk, device, routing="uniform"):
    logits = torch.rand((rows, experts * world), device=device)
    if routing == "zipf":
        logits = -torch.log(-torch.log(logits.clamp_min(1e-7)))
        logits = logits - torch.log(torch.arange(1, experts * world + 1, device=device))
    if routing == "concentrated":
        ids = torch.arange(topk, device=device).expand(rows, -1).clone()
    else:
        ids = logits.topk(topk, dim=-1).indices
    ids = (ids // experts * (experts + 1) + ids % experts).to(torch.int32)
    if routing == "empty":
        ids.fill_(-1)
    weights = torch.rand((rows, topk), device=device)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    return ids, weights


def run_torch_quant(x):
    q, scales = get_torch_quant(QuantType.per_1x32)(x, quant_dtype=dtypes.fp4x2)
    return q.view(torch.uint8).reshape(x.shape[0], x.shape[1] // 2), \
        scales.view(torch.uint8).reshape(x.shape[0], x.shape[1] // 32)


def run_torch_combine(partials, shared):
    acc = torch.zeros_like(shared, dtype=torch.float32)
    for peer in partials:
        acc = acc + peer.float()
    return (acc + shared.float()).to(torch.bfloat16)


def unpack_preshuffled(q, scales, rows, hidden):
    q = q.view(torch.uint8).reshape(rows // 16, hidden // 32, 16, 16)
    q = q.transpose(1, 2).contiguous().reshape(1, rows, hidden // 2)
    s = scales.view(torch.uint8).reshape(rows // 128, hidden // 128, 128, 4)
    s = s.transpose(1, 2).contiguous().reshape(1, rows, hidden // 32)
    return q, s


def check_fp4_rounding(reference, decoded, scales, name):
    # E2M1 adjacent values are 0,.5,1,1.5,2,3,4,6. Bound nearest rounding
    # per element using its block scale, including legitimate matmul ties.
    amax = reference.reshape(*reference.shape[:-1], -1, 32).abs().amax(-1)
    lower = fp4_utils.f32_to_mx_e8m0_scale(amax * (1 - 2e-4)).view(torch.uint8).int()
    upper = fp4_utils.f32_to_mx_e8m0_scale(amax * (1 + 2e-4)).view(torch.uint8).int()
    bad_scale = ((scales.int() < lower) | (scales.int() > upper)).float()
    scale_error = checkAllclose(torch.zeros_like(bad_scale), bad_scale,
                                rtol=0, atol=0, tol_err_ratio=0,
                                msg=f"{name}: E8M0 scale bound")
    assert scale_error == 0, f"{name}: invalid E8M0 block scales"
    scale = torch.pow(2.0, scales.float() - 127).repeat_interleave(32, -1)
    magnitude = reference.abs() / scale
    half_step = torch.where(magnitude <= 2, 0.25,
                           torch.where(magnitude <= 4, 0.5, 1.0))
    # The native epilogue rounds its activated f32 source to bf16 before
    # pk8 FP4 conversion. Include bf16's half-ULP as well as f32 math error.
    allowance = scale * half_step + reference.abs() * (1 / 256 + 2e-4) + 1e-6
    ratio = (reference - decoded).abs() / allowance
    error = checkAllclose(torch.zeros_like(ratio), ratio, rtol=0, atol=1,
                          tol_err_ratio=0, msg=name)
    assert error == 0, f"{name}: FP4 rounding bound violated"
    return error


class SharedCase:
    def __init__(self, tokens, hidden, inter):
        device = torch.device("cuda", torch.cuda.current_device())
        self.tokens, self.hidden, self.inter = tokens, hidden, inter
        torch.manual_seed(70000)
        x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device)
        x[0].zero_()
        x[-1].mul_(4)
        self.x = x
        self.q, self.qs = run_torch_quant(x)
        w1 = torch.randn((1, 2 * inter, hidden), dtype=torch.bfloat16, device=device) / 10
        w2 = torch.randn((1, hidden, inter), dtype=torch.bfloat16, device=device) / 10
        raw = raw_quant_weights(w1, w2)
        self.weights = shuffle_group(*raw, {"key": "a4w4_mxfp4"}, 1)
        xd = _mxfp4_dequant(self.q.unsqueeze(0), self.qs.unsqueeze(0), (1, tokens, hidden))[0]
        w1d = _mxfp4_dequant(raw[0], raw[1], (1, 2 * inter, hidden))[0]
        self.w2d = _mxfp4_dequant(raw[2], raw[3], (1, hidden, inter))[0]
        gate, up = (xd @ w1d.t()).chunk(2, -1)
        self.reference_act = torch.nn.functional.silu(gate) * up
        self.ends = torch.full((1,), tokens, dtype=torch.int32, device=device)
        self.inverse = torch.empty((tokens,), dtype=torch.int32, device=device)
        self.storage, self.out = {}, {}
        for name, shape, dtype in (
                ("a1", (1, tokens, hidden // 2), torch.uint8),
                ("s1", (1, tokens // 8, hidden // 32 * 8), torch.uint8),
                ("a2", (1, tokens, inter // 2), torch.uint8),
                ("s2", (1, tokens // 8, inter // 32 * 8), torch.uint8),
                ("y", (1, tokens, hidden), torch.bfloat16)):
            self.storage[name], self.out[name] = guarded(shape, dtype, device)

    def components(self, *, flat=False, row_major=False, cluster_m=4,
                   cluster_n=4, workers=0, tile=(256, 256, 256),
                   geometry=(2, 2, 4), g2_cluster=(0, 0)):
        builder = build_flat_preshuffle if flat else build_preshuffle
        pack = builder(hidden=self.hidden, capacity=self.tokens, experts=1,
                       identity=True)

        def run_pack():
            out = self.out
            _run_compiled(pack, ptr_arg(self.q), ptr_arg(self.qs), ptr_arg(out["a1"]),
                          ptr_arg(out["s1"]), ptr_arg(self.inverse), ptr_arg(self.ends),
                          current_stream_arg())
            return out["a1"]

        def gemm(stage):
            out = self.out
            a = self.q if stage == 1 and row_major else out[f"a{stage}"]
            sa = self.qs if stage == 1 and row_major else out[f"s{stage}"]
            flydsl_grouped_gemm_a8w4_masked(
                out["a2"] if stage == 1 else out["y"], a,
                self.weights[0 if stage == 1 else 1], sa,
                self.weights[2 if stage == 1 else 3], self.ends,
                n_experts=1, contiguous_m=self.tokens,
                N=2 * self.inter if stage == 1 else self.hidden,
                K=self.hidden if stage == 1 else self.inter,
                tile_m=tile[0], tile_n=tile[1], tile_k=tile[2],
                m_warp=geometry[0], n_warp=geometry[1], num_buffers=geometry[2], a_is_fp4=1,
                a_preshuffled=int(not (stage == 1 and row_major)),
                row_major_ascale=int(stage == 1 and row_major),
                stage1_act=int(stage == 1), swiglu_limit=float("inf"),
                stage1_quant_out=int(stage == 1),
                quant_payload_preshuffled=int(stage == 1),
                quant_scale=out["s2"], quant_wmma_rep=8,
                cluster_m=g2_cluster[0] if stage == 2 and g2_cluster[0] else cluster_m,
                cluster_n=g2_cluster[1] if stage == 2 and g2_cluster[1] else cluster_n,
                waves_per_tensor_tdm=2, next_stage_prefetch=1,
                lds_soa_load_interleave=1, persistent_workers=workers)
            return out["a2"] if stage == 1 else out["y"]

        def run_g1():
            return gemm(1)

        def run_g2():
            return gemm(2)

        def run():
            if not row_major:
                run_pack()
            run_g1()
            return run_g2()

        return {"pack": None if row_major else run_pack,
                "g1": run_g1, "g2": run_g2, "chain": run}

    def candidate(self, **options):
        return self.components(**options)["chain"]

    def check_pack(self, name):
        ref_q = self.q.reshape(self.tokens // 16, 16, self.hidden // 32, 16)
        ref_q = ref_q.transpose(1, 2).contiguous().flatten()
        exact(ref_q, self.out["a1"].flatten(), f"{name}: shared pack payload")
        ref_s = self.qs.reshape(self.tokens // 128, 128, self.hidden // 128, 4)
        ref_s = ref_s.transpose(1, 2).contiguous().flatten()
        exact(ref_s, self.out["s1"].flatten(), f"{name}: shared pack scales")
        check_canaries(self.storage)

    def check_g1(self, name):
        q, scales = unpack_preshuffled(self.out["a2"], self.out["s2"], self.tokens, self.inter)
        decoded = _mxfp4_dequant(q, scales, (1, self.tokens, self.inter))[0]
        check_fp4_rounding(self.reference_act, decoded, scales[0], f"{name}: shared G1 activation")
        check_canaries(self.storage)
        return decoded

    def check_g2(self, decoded, name):
        reference = (decoded @ self.w2d.t()).to(torch.bfloat16)
        error = checkAllclose(reference.float(), self.out["y"][0].float(),
                              rtol=1 / 128, atol=1e-3, tol_err_ratio=0,
                              msg=f"{name}: shared G2")
        assert error == 0, f"{name}: shared G2 precision"
        check_canaries(self.storage)
        return error

    def check(self, name):
        return self.check_g2(self.check_g1(name), name)


class RouteCase:
    def __init__(self, world, tokens, hidden, experts, topk, owner, routing):
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.world, self.tokens, self.hidden = world, tokens, hidden
        self.experts, self.topk, self.owner = experts, topk, owner
        rows = world * tokens
        self.capacity = ((rows * topk + experts * 255 + 255) // 256) * 256
        torch.manual_seed(0)
        ids, self.weights = make_routing(rows, experts, world, topk, self.device, routing)
        live = (ids >= 0) & (ids // (experts + 1) == owner) & (ids % (experts + 1) < experts)
        self.ids = ids.masked_fill(~live, -1)
        self.q = torch.randint(0, 256, (rows, hidden // 2), dtype=torch.uint8, device=self.device)
        self.scales = torch.randint(113, 134, (rows, hidden // 32), dtype=torch.uint8, device=self.device)
        self.storages, self.out = {}, {}
        shapes = {
            "counts": ((experts,), torch.int32), "starts": ((experts,), torch.int32),
            "ends": ((experts,), torch.int32), "cursors": ((experts,), torch.int32),
            "routes": ((rows, topk), torch.int32), "inverse": ((self.capacity,), torch.int32),
            "row_weights": ((self.capacity, 2), torch.int32),
            "q": ((1, self.capacity, hidden // 2), torch.uint8),
            "scales": ((1, self.capacity // 8, hidden // 32 * 8), torch.uint8),
        }
        for name, (shape, dtype) in shapes.items():
            self.storages[name], self.out[name] = guarded(shape, dtype, self.device)
        self.kernels = build_kernels(
            rank=owner, world=world, tokens=tokens, hidden=hidden, experts=experts,
            route_k=topk, capacity=self.capacity, offsets={}, boundary_rendezvous=True)
        self.pack = build_flat_preshuffle(hidden=hidden, capacity=self.capacity, experts=experts)

    def baseline(self):
        out = self.out
        out["counts"].zero_()
        out["cursors"].zero_()
        out["inverse"].fill_(-1)
        _run_compiled(self.kernels["count"], ptr_arg(self.ids), ptr_arg(out["counts"]), current_stream_arg())
        _run_compiled(self.kernels["prefix"], ptr_arg(out["counts"]), ptr_arg(out["starts"]),
                      ptr_arg(out["ends"]), current_stream_arg())
        _run_compiled(self.kernels["assign"], ptr_arg(self.ids), ptr_arg(self.weights),
                      ptr_arg(out["starts"]), ptr_arg(out["cursors"]), ptr_arg(out["routes"]),
                      ptr_arg(out["inverse"]), ptr_arg(out["row_weights"]), current_stream_arg())
        _run_compiled(self.pack, ptr_arg(self.q), ptr_arg(self.scales), ptr_arg(out["q"]),
                      ptr_arg(out["scales"]), ptr_arg(out["inverse"]), ptr_arg(out["ends"]), current_stream_arg())
        return out

    def fused(self, options):
        kernels = build_route_preshuffle(
            rank=self.owner, world=self.world, tokens=self.tokens, hidden=self.hidden,
            experts=self.experts, route_k=self.topk, capacity=self.capacity, **options)
        buckets = torch.empty((kernels["bucket_entries"],), dtype=torch.int32, device=self.device)
        histogram = torch.empty((kernels["chunks"], self.experts), dtype=torch.int32, device=self.device)
        out = self.out

        def run_bucket():
            _run_compiled(kernels["bucket"], ptr_arg(self.ids), ptr_arg(out["routes"]),
                          ptr_arg(out["inverse"]), ptr_arg(buckets), ptr_arg(histogram), current_stream_arg())

        def run_pack():
            _run_compiled(kernels["pack"], ptr_arg(self.q), ptr_arg(self.scales), ptr_arg(self.weights),
                          ptr_arg(buckets), ptr_arg(histogram), ptr_arg(out["counts"]),
                          ptr_arg(out["starts"]), ptr_arg(out["ends"]), ptr_arg(out["cursors"]),
                          ptr_arg(out["routes"]), ptr_arg(out["inverse"]), ptr_arg(out["row_weights"]),
                          ptr_arg(out["q"]), ptr_arg(out["scales"]), current_stream_arg())

        def run():
            run_bucket()
            run_pack()
            return out

        run.components = {"bucket": run_bucket, "pack": run_pack, "chain": run}
        return run

    def single_launch(self):
        """Exercise the copied production route factory and persistent tickets."""
        import flydsl.compiler as flyc
        import flydsl.expr as fx
        from flydsl.compiler.kernel_function import CompilationContext
        from aiter.ops.flydsl.kernels.uniq_comm.route_pack import build_route_pack

        kernels = build_route_pack(
            rank=self.owner, world=self.world, tokens=self.tokens, hidden=self.hidden,
            experts=self.experts, route_k=self.topk, capacity=self.capacity)
        placeholder = flyc.from_c_void_p(fx.Uint8, 0)
        with CompilationContext.compile_hints(kernels["compile_hints"]):
            handle = flyc.compile(kernels["run"], *([placeholder] * 17), fx.Stream(None))
        resident_limit = handle.max_blocks_per_cu() * torch.cuda.get_device_properties(
            self.device).multi_processor_count
        if kernels["workers"] > resident_limit:
            raise ValueError(f"Route+pack grid {kernels['workers']} exceeds residency {resident_limit}")
        storage, scratch = {}, {}
        for name, key in (("buckets", "bucket_entries"), ("histogram", "histogram_entries"),
                          ("prefix", "prefix_entries"), ("state", "state_entries")):
            storage[name], scratch[name] = guarded((kernels[key],), torch.int32, self.device)
        scratch["state"].zero_()
        out = self.out

        def run():
            with CompilationContext.compile_hints(kernels["compile_hints"]):
                _run_compiled(
                    kernels["run"], ptr_arg(self.ids), ptr_arg(self.q), ptr_arg(self.scales),
                    ptr_arg(self.weights), ptr_arg(scratch["buckets"]), ptr_arg(scratch["histogram"]),
                    ptr_arg(scratch["prefix"]), ptr_arg(out["counts"]), ptr_arg(out["starts"]),
                    ptr_arg(out["ends"]), ptr_arg(out["cursors"]), ptr_arg(out["routes"]),
                    ptr_arg(out["inverse"]), ptr_arg(out["row_weights"]), ptr_arg(out["q"]),
                    ptr_arg(out["scales"]), ptr_arg(scratch["state"]), current_stream_arg())
            return out

        def check_protocol():
            state = scratch["state"]
            base = kernels["ticket_base"]
            tickets = state[base:base + kernels["workers"]]
            epoch = int(tickets[0].item())
            assert epoch in (0, 1), "Route+pack epoch must toggle between zero and one"
            exact(torch.full_like(tickets, epoch), tickets, "Route+pack WG tickets")
            exact(torch.full_like(state[:base], epoch), state[:base], "Route+pack published gates")
            for key, length in (("atomic_bucket_flags", kernels["atomic_bucket_shards"]),
                                ("early_hist_flags", kernels["chunks"]), ("early_hist_gate", 1)):
                values = state[kernels[key]:kernels[key] + length]
                exact(torch.full_like(values, epoch), values, f"Route+pack {key}")
            check_canaries(storage)

        run.check_protocol = check_protocol
        run.kernels = kernels
        return run

    def check(self, name):
        ids, out = self.ids.flatten(), self.out
        valid = ids >= 0
        experts = ids[valid].long() % (self.experts + 1)
        counts = torch.bincount(experts, minlength=self.experts).to(torch.int32)
        ends = ((counts + 255) // 256 * 256).cumsum(0).to(torch.int32)
        starts = ends - (counts + 255) // 256 * 256
        for field, ref in (("counts", counts), ("cursors", counts), ("starts", starts), ("ends", ends)):
            exact(ref, out[field], f"{name}: {field}")
        routes = out["routes"].flatten()
        exact(valid, routes >= 0, f"{name}: route validity")
        assigned = routes[valid].long()
        assert torch.unique(assigned).numel() == assigned.numel(), f"{name}: duplicate output rows"
        assert torch.all((assigned >= starts[experts]) & (assigned < starts[experts] + counts[experts])).item()
        source = torch.arange(ids.numel(), device=self.device)[valid] // self.topk
        inverse = torch.full_like(out["inverse"], -1)
        inverse[assigned] = source.to(torch.int32)
        exact(inverse, out["inverse"], f"{name}: inverse including padding")
        exact(assigned, out["row_weights"][assigned, 0], f"{name}: output row metadata")
        exact(self.weights.flatten()[valid], out["row_weights"][assigned, 1].contiguous().view(torch.float32),
              f"{name}: routed weight metadata")
        live = int(ends[-1].item())
        if live:
            rows = inverse[:live].long()
            padding = rows < 0
            q = self.q[rows.clamp_min(0)].masked_fill(padding[:, None], 0)
            ref_q = q.reshape(live // 16, 16, self.hidden // 32, 16).transpose(1, 2).contiguous().flatten()
            exact(ref_q, out["q"].flatten()[:ref_q.numel()], f"{name}: all FP4 payload bytes")
            scale = self.scales[rows.clamp_min(0)].masked_fill(padding[:, None], 0x7F)
            ref_s = scale.reshape(live // 128, 128, self.hidden // 128, 4).transpose(1, 2).contiguous().flatten()
            exact(ref_s, out["scales"].flatten()[:ref_s.numel()], f"{name}: all scale bytes")
        check_canaries(self.storages)
        # Logical useful traffic, rather than a hardware DRAM-counter estimate.
        data_bytes = self.hidden // 2 + self.hidden // 32
        nbytes = (int(valid.sum().item()) + live) * data_bytes + ids.numel() * 8
        return nbytes


@benchmark()
def test_route_preshuffle(world, tokens, hidden, experts, topk, owner, routing, configs,
                         components=None):
    case = RouteCase(world, tokens, hidden, experts, topk, owner, routing)
    selected = select_candidates({"baseline": None, **ROUTE_CONFIGS}, configs)
    candidates = {name: case.baseline if name == "baseline" else case.fused(options)
                  for name, options in selected.items()}
    ret = {"gfx": get_gfx_runtime(), "device": torch.cuda.current_device()}
    parts = components if components is not None else ["chain"]
    if set(parts) - {"bucket", "pack", "chain"}:
        raise ValueError(f"Unknown receive-route components: {parts}")
    paired_pack = None
    if "pack" in parts and len(candidates) > 1 and all(hasattr(fn, "components") for fn in candidates.values()):
        # Both kernels are checked before their grouped timing. Large independent
        # torch references stay outside the alternating candidate samples.
        from op_tests.uniq_gpu_timing import timed_native_group
        for name, fn in candidates.items():
            fn()
            torch.cuda.synchronize()
            case.check(name + " pre-timing")
        paired_pack = timed_native_group(
            {name: fn.components["pack"] for name, fn in candidates.items()},
            {name: fn.components["bucket"] for name, fn in candidates.items()})
    for name, fn in candidates.items():
        for part in parts:
            if part != "chain" and not hasattr(fn, "components"):
                aiter.logger.warning("Skipping %s %s: unfused control has no two-kernel boundary", name, part)
                continue
            callback = fn if part == "chain" else fn.components[part]
            if part == "pack" and paired_pack is not None:
                _, us = paired_pack[name]
                # Recheck this candidate's own output after all timed samples.
                fn.components["pack"]()
                torch.cuda.synchronize()
            elif part == "pack":
                fn.components["bucket"]()
                torch.cuda.synchronize()
                _, us = timed(callback)
            else:
                _, us = timed(callback)
            if part == "bucket":
                # Prefix/payload construction validates the bucket output but
                # stays outside this component's measured graph.
                fn.components["pack"]()
                torch.cuda.synchronize()
            label = name if part == "chain" else f"{name} {part}"
            nbytes = case.check(label)
            if part == "bucket":
                valid = int((case.ids >= 0).sum().item())
                nbytes = case.ids.numel() * 8 + case.capacity * 4 + valid * 4
            add_metrics(ret, label, us, 0, nbytes, 0)
    return ret


@benchmark()
def test_route_pack(world, tokens, hidden, experts, topk, owner, routing, configs):
    """Check copied routing, canonical padding and changing-input graph replays."""
    from op_tests.uniq_gpu_timing import timed_native_group

    case = RouteCase(world, tokens, hidden, experts, topk, owner, routing)
    selected = select_candidates({
        "two_kernel": dict(chunk_size=2048, histogram_threads=128, pack_threads=256,
                           pack_workers=1024, proportional_workers=True, adaptive_workers=True,
                           tdm_input=True, tdm_pad=4, wave_scan=True),
        "retained": None,
    }, configs)
    callbacks = {name: case.single_launch() if name == "retained" else case.fused(options)
                 for name, options in selected.items()}
    original = {key: getattr(case, key).clone() for key in ("ids", "q", "scales", "weights")}
    for name, callback in callbacks.items():
        callback()
        torch.cuda.synchronize()
        case.check(name + " eager")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            callback()
        for pattern in ("empty", "restored", "hot", "restored"):
            case.ids.copy_(original["ids"])
            if pattern == "empty":
                case.ids.fill_(-1)
            elif pattern == "hot":
                case.ids.fill_(owner * (experts + 1))
            case.q.copy_(original["q"]).bitwise_xor_(0x5A)
            case.scales.copy_(original["scales"]).bitwise_xor_(7)
            case.weights.copy_(original["weights"]).mul_(0.5)
            graph.replay()
            torch.cuda.synchronize()
            case.check(f"{name} replay {pattern}")
            if hasattr(callback, "check_protocol"):
                callback.check_protocol()
        graph.reset()
        for key, value in original.items():
            getattr(case, key).copy_(value)
    measurements = timed_native_group(callbacks)
    ret = {"gfx": get_gfx_runtime(), "device": torch.cuda.current_device(), "owner": owner}
    for name, (_, duration) in measurements.items():
        callbacks[name]()
        torch.cuda.synchronize()
        nbytes = case.check(name + " final")
        if hasattr(callbacks[name], "check_protocol"):
            callbacks[name].check_protocol()
        add_metrics(ret, name, duration, 0, nbytes, 0)
    return ret


@benchmark()
def test_origin_quant(tokens, hidden, configs):
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(0)
    x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device)
    x[0].zero_()
    x[-1].mul_(256)
    ref_q, ref_s = run_torch_quant(x)
    qs, q = guarded((tokens, hidden // 2), torch.uint8, device)
    ss, s = guarded((tokens, hidden // 32), torch.uint8, device)
    def candidate(options):
        kernels = build_kernels(rank=0, world=4, tokens=tokens, hidden=hidden,
                                experts=64, route_k=8, capacity=256, offsets={},
                                boundary_rendezvous=True, **options)

        def run():
            _run_compiled(kernels["quant"], ptr_arg(x), ptr_arg(q), ptr_arg(s), current_stream_arg())
            return q, s

        return run

    candidates = {name: candidate(options) for name, options in {
        "baseline": {},
        "h1024": dict(quant_tile_h=1024),
        "h1024_unroll": dict(quant_tile_h=1024, quant_unroll=True),
        "h1024_t128": dict(quant_tile_h=1024, quant_threads=128),
        "full_unroll": dict(quant_unroll=True),
        "t128": dict(quant_threads=128),
        "t512": dict(quant_threads=512),
        "t512_unroll": dict(quant_threads=512, quant_unroll=True),
    }.items()}
    ret = {"gfx": get_gfx_runtime(), "device": torch.cuda.current_device()}
    for name, fn in select_candidates(candidates, configs).items():
        _, us = timed(fn)
        err = exact(ref_q, q, f"{name}: origin FP4 payload")
        exact(ref_s, s, f"{name}: origin E8M0 scales")
        check_canaries({"q": qs, "scales": ss})
        add_metrics(ret, name, us, 0, tokens * hidden * (2 + 0.5 + 1 / 32), err)
    return ret


@benchmark()
def test_origin_quant_ready_reset(tokens, hidden, configs):
    """Time dual-layout quant and the exact ready prefix used by its dispatch."""
    from op_tests.uniq_gpu_timing import timed_native_group

    if (tokens, hidden) != (8192, 7168):
        raise ValueError("Ready-reset regression uses the production T8192/H7168 profile")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(0)
    x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device)
    x[0].zero_()
    x[-1].mul_(256)
    ref_q, ref_s = run_torch_quant(x)
    reference = dict(q=ref_q, s=ref_s,
        apre=ref_q.reshape(tokens // 16, 16, hidden // 32, 16).transpose(1, 2).contiguous().flatten(),
        apre_s=ref_s.reshape(tokens // 128, 128, hidden // 128, 4).transpose(1, 2).contiguous().flatten())
    storage, out = {}, {}
    for name, shape in (("q", (tokens, hidden // 2)), ("s", (tokens, hidden // 32)),
                        ("apre", (tokens * hidden // 2,)), ("apre_s", (tokens * hidden // 32,))):
        storage[name], out[name] = guarded(shape, torch.uint8, device)
    default_chunks = 16 if DEFAULT_TUNING.fused_shared_dispatch else 8
    options = _quant_shared_options(DEFAULT_TUNING, tokens=tokens, hidden=hidden)
    candidates = {"legacy": (build_quant_preshuffle, {}, 0),
                  "reset": (build_quant_preshuffle, {}, default_chunks)}
    # Isolated tuning entries can inject a factory while retaining this
    # independent reference, canaries and per-replay ready reset regression.
    candidates.update(globals().get("_QUANT_READY_RESET_CASES", {}))
    selected = select_candidates(candidates, configs)
    ready_entries = max(default_chunks, *(item[2] for item in selected.values()))
    storage["ready"], ready = guarded((ready_entries + 64,), torch.int64, device)
    ready.fill_(0x13579)
    callbacks = {}
    for name, (factory, overrides, chunks) in selected.items():
        probe_chunks = chunks or default_chunks
        launch_options = dict(options, **overrides)
        exe = factory(tokens=tokens, hidden=hidden,
                      reset_ready_chunks=chunks, **launch_options)
        arguments = tuple(ptr_arg(out[key]) for key in ("q", "s", "apre", "apre_s"))
        if chunks:
            arguments += (ptr_arg(ready),)

        def run(executable=exe, launch_args=arguments):
            _run_compiled(executable, ptr_arg(x), *launch_args, current_stream_arg())
            return out["q"]

        callbacks[name] = run
        for initial in (8, 16, 123):
            ready.fill_(0x13579)
            ready[:probe_chunks].fill_(initial)
            run()
            torch.cuda.synchronize()
            expected = torch.zeros_like(ready[:probe_chunks]) if chunks else torch.full_like(ready[:probe_chunks], initial)
            assert torch.equal(ready[:probe_chunks], expected), f"{name}: ready prefix"
            assert torch.all(ready[probe_chunks:] == 0x13579).item(), f"{name}: reserved ready entries"
            for field in out:
                exact(reference[field].flatten(), out[field].flatten(), f"{name}: {field}")
            check_canaries(storage)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        for initial in (8, 16, 123):
            ready.fill_(0x13579)
            ready[:probe_chunks].fill_(initial)
            graph.replay()
            torch.cuda.synchronize()
            expected = torch.zeros_like(ready[:probe_chunks]) if chunks else torch.full_like(ready[:probe_chunks], initial)
            assert torch.equal(ready[:probe_chunks], expected), f"{name}: replay ready prefix"
            assert torch.all(ready[probe_chunks:] == 0x13579).item(), f"{name}: replay reserved entries"
        graph.reset()

    # The regression above poisons before each replay. Timing contains only
    # the quant kernel, including all of its ready stores in the reset variant.
    measurements = timed_native_group(callbacks)
    ret = {"gfx": get_gfx_runtime(), "ready_reset_bytes": max(item[2] for item in selected.values()) * 8,
           "reserved_entries": 64}
    for name, (_, duration) in measurements.items():
        chunks = selected[name][2]
        probe_chunks = chunks or default_chunks
        # Re-poison outside timing when historical overrides clear different
        # prefix lengths while sharing this guarded allocation.
        ready.fill_(0x13579)
        ready[:probe_chunks].fill_(123)
        callbacks[name]()
        torch.cuda.synchronize()
        if chunks:
            assert torch.count_nonzero(ready[:chunks]).item() == 0
        else:
            assert torch.all(ready[:probe_chunks] == 123).item()
        assert torch.all(ready[probe_chunks:] == 0x13579).item()
        for field in out:
            exact(reference[field].flatten(), out[field].flatten(), f"{name}: captured {field}")
        check_canaries(storage)
        add_metrics(ret, name, duration, 0, tokens * hidden * (2 + 2 * (0.5 + 1 / 32))
                    + (selected[name][2] * 8), 0)
    return ret


@benchmark()
def test_origin_quant_pack(tokens, hidden, shared_cus, configs):
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(0)
    x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device)
    x[0].zero_()
    x[-1].mul_(256)
    ref_q, ref_s = run_torch_quant(x)
    ref_apre = ref_q.reshape(tokens // 16, 16, hidden // 32, 16).transpose(1, 2).contiguous()
    ref_as = ref_s.reshape(tokens // 128, 128, hidden // 128, 4).transpose(1, 2).contiguous()
    storage, out = {}, {}
    for name, shape in (("q", (tokens, hidden // 2)), ("s", (tokens, hidden // 32)),
                        ("apre", (1, tokens, hidden // 2)),
                        ("as", (1, tokens // 8, hidden // 32 * 8))):
        storage[name], out[name] = guarded(shape, torch.uint8, device)
    kernels = build_kernels(rank=0, world=4, tokens=tokens, hidden=hidden,
                            experts=64, route_k=8, capacity=256, offsets={},
                            boundary_rendezvous=True)
    pack = build_flat_preshuffle(hidden=hidden, capacity=tokens, experts=1, identity=True)
    mask, _ = role_cu_masks(256, shared_cus)
    owner = _MaskedStream(mask, device)
    packed = torch.cuda.Event()

    def baseline():
        main = torch.cuda.current_stream(device)
        _run_compiled(kernels["quant"], ptr_arg(x), ptr_arg(out["q"]),
                      ptr_arg(out["s"]), current_stream_arg())
        owner.stream.wait_stream(main)
        with torch.cuda.stream(owner.stream):
            _run_compiled(pack, ptr_arg(out["q"]), ptr_arg(out["s"]),
                          ptr_arg(out["apre"]), ptr_arg(out["as"]),
                          ptr_arg(out["q"]), ptr_arg(out["s"]), current_stream_arg())
            packed.record()
        main.wait_event(packed)
        return out["apre"]

    def fused(options):
        exe = None

        def run():
            nonlocal exe
            # Instantiate only selected configurations. Experimental overlays
            # may support different tile shapes from other registered cases.
            if exe is None:
                exe = build_quant_preshuffle(tokens=tokens, hidden=hidden, **options)
            _run_compiled(exe, ptr_arg(x), ptr_arg(out["q"]), ptr_arg(out["s"]),
                          ptr_arg(out["apre"]), ptr_arg(out["as"]), current_stream_arg())
            return out["apre"]

        run.get_executable = lambda: exe
        return run

    candidates = {"baseline": baseline}
    for name, options in {
        "production": dict(threads=256, tile_h=1024),
        "fused256": {}, "fused128": dict(threads=128),
        "fused256_unroll": dict(unroll=True),
        "fused512_unroll": dict(threads=512, unroll=True),
        "lds256t128": dict(threads=128, tile_h=256),
        "lds256t256": dict(threads=256, tile_h=256),
        "lds1024t256": dict(threads=256, tile_h=1024),
        "lds1024t512": dict(threads=512, tile_h=1024),
        "lds1024t512_unroll": dict(threads=512, tile_h=1024, unroll=True),
    }.items():
        if hidden % options.get("tile_h", hidden) == 0:
            candidates[name] = fused(options)
    if "quad_direct" in inspect.signature(build_quant_preshuffle).parameters:
        candidates['quad_raw_t128h1024'] = fused({'threads': 128, 'tile_h': 1024, 'quad_direct': True})
        candidates['quad_raw_t256h1024'] = fused({'threads': 256, 'tile_h': 1024, 'quad_direct': True})
        candidates['quad_raw_t512h1024'] = fused({'threads': 512, 'tile_h': 1024, 'quad_direct': True})
    if "raked" in inspect.signature(build_quant_preshuffle).parameters:
        for name, threads, tile_h in (
                ("quad_t128h1024", 128, 1024),
                ("quad_t256h1024", 256, 1024),
                ("quad_t256h512", 256, 512)):
            if hidden % tile_h == 0:
                candidates[name] = fused(dict(threads=threads, tile_h=tile_h, raked=True))
    if "integer_max" in inspect.signature(build_quant_preshuffle).parameters:
        for name, threads, tile_h in (("u16_t256h1024u", 256, 1024),
                                     ("u16_t512h1024u", 512, 1024),
                                     ("u16_t256h512u", 256, 512)):
            if hidden % tile_h == 0:
                candidates[name] = fused(dict(threads=threads, tile_h=tile_h,
                                              unroll=True, integer_max=True))
    if "swizzle_lds" in inspect.signature(build_quant_preshuffle).parameters:
        for threads in (128, 256, 512):
            candidates[f"swz_t{threads}h1024"] = fused(dict(
                threads=threads, tile_h=1024, swizzle_lds=True))
    if "packed_amax" in inspect.signature(build_quant_preshuffle).parameters:
        for threads, tile_h in ((128, 1024), (256, 1024), (128, 1792)):
            candidates[f"pkamax_t{threads}h{tile_h}"] = fused(dict(
                threads=threads, tile_h=tile_h, swizzle_lds=True, packed_amax=True))
    if "raw_scale" in inspect.signature(build_quant_preshuffle).parameters:
        candidates['rawscale128'] = fused({'tile_h': 1024, 'swizzle_lds': True, 'packed_amax': True, 'input_prefetch': 2, 'tile_rows': 16, 'raw_scale': True, 'threads': 128, 'data_cpol': False})
        candidates['rawscale128cp'] = fused({'tile_h': 1024, 'swizzle_lds': True, 'packed_amax': True, 'input_prefetch': 2, 'tile_rows': 16, 'raw_scale': True, 'threads': 128, 'data_cpol': True})
        candidates['rawscale256cp'] = fused({'tile_h': 1024, 'swizzle_lds': True, 'packed_amax': True, 'input_prefetch': 2, 'tile_rows': 16, 'raw_scale': True, 'threads': 256, 'data_cpol': True})
    if "dispatch_store_cpol" in inspect.signature(build_quant_preshuffle).parameters:
        from aiter.ops.flydsl.uniq_moe_gfx1250 import DEFAULT_TUNING, _quant_shared_options
        candidates["current_default"] = fused(
            _quant_shared_options(DEFAULT_TUNING, tokens=tokens, hidden=hidden))
        candidates['qfinish_syscpol24'] = fused({'threads': 512, 'tile_h': 3584, 'tile_rows': 16, 'unroll': True, 'swizzle_lds': True, 'raw_scale': True, 'input_prefetch': 2, 'input_tdm': True, 'data_cpol': True, 'scale_xor': True, 'wave_input': True, 'input_fragment_h': 512, 'input_fragment_buffers': 1, 'dispatch_system_stores': True, 'dispatch_store_cpol': 24})
        candidates['qfinish_syscpol28'] = fused({'threads': 512, 'tile_h': 3584, 'tile_rows': 16, 'unroll': True, 'swizzle_lds': True, 'raw_scale': True, 'input_prefetch': 2, 'input_tdm': True, 'data_cpol': True, 'scale_xor': True, 'wave_input': True, 'input_fragment_h': 512, 'input_fragment_buffers': 1, 'dispatch_system_stores': True, 'dispatch_store_cpol': 28})
        candidates['qfinish_syscpol30'] = fused({'threads': 512, 'tile_h': 3584, 'tile_rows': 16, 'unroll': True, 'swizzle_lds': True, 'raw_scale': True, 'input_prefetch': 2, 'input_tdm': True, 'data_cpol': True, 'scale_xor': True, 'wave_input': True, 'input_fragment_h': 512, 'input_fragment_buffers': 1, 'dispatch_system_stores': True, 'dispatch_store_cpol': 30})
    if "apre_scale_cpol" in inspect.signature(build_quant_preshuffle).parameters:
        candidates['qfinish_scalecpol23'] = fused({'threads': 512, 'tile_h': 3584, 'tile_rows': 16, 'unroll': True, 'swizzle_lds': True, 'raw_scale': True, 'input_prefetch': 2, 'input_tdm': True, 'data_cpol': True, 'scale_xor': True, 'wave_input': True, 'input_fragment_h': 512, 'input_fragment_buffers': 1, 'dispatch_system_stores': True, 'apre_scale_cpol': 23})
        candidates['qfinish_m32t1024'] = fused({'threads': 1024, 'tile_h': 3584, 'tile_rows': 32, 'unroll': True, 'swizzle_lds': True, 'raw_scale': True, 'input_prefetch': 2, 'input_tdm': True, 'data_cpol': True, 'scale_xor': True, 'wave_input': True, 'input_fragment_h': 512, 'input_fragment_buffers': 1, 'dispatch_system_stores': True, 'apre_scale_cpol': 23})
        candidates['qfinish_h7168f1024'] = fused({'threads': 512, 'tile_h': 7168, 'tile_rows': 16, 'unroll': True, 'swizzle_lds': True, 'raw_scale': True, 'input_prefetch': 4, 'input_tdm': True, 'data_cpol': True, 'scale_xor': True, 'wave_input': True, 'input_fragment_h': 1024, 'input_fragment_buffers': 1, 'dispatch_system_stores': True, 'apre_scale_cpol': 23})
    if "branchless_scale" in inspect.signature(build_quant_preshuffle).parameters:
        candidates['qfinish_select512'] = fused({'threads': 512, 'tile_h': 3584, 'tile_rows': 16, 'unroll': True, 'swizzle_lds': True, 'raw_scale': True, 'input_prefetch': 2, 'input_tdm': True, 'data_cpol': True, 'scale_xor': True, 'wave_input': True, 'input_fragment_h': 512, 'input_fragment_buffers': 1, 'input_reuse_wave_rows': False, 'branchless_scale': True, 'dispatch_system_stores': False})
        candidates['qfinish_sys512'] = fused({'threads': 512, 'tile_h': 3584, 'tile_rows': 16, 'unroll': True, 'swizzle_lds': True, 'raw_scale': True, 'input_prefetch': 2, 'input_tdm': True, 'data_cpol': True, 'scale_xor': True, 'wave_input': True, 'input_fragment_h': 512, 'input_fragment_buffers': 1, 'input_reuse_wave_rows': False, 'branchless_scale': False, 'dispatch_system_stores': True})
        candidates['qfinish_select256reuse'] = fused({'threads': 256, 'tile_h': 3584, 'tile_rows': 16, 'unroll': True, 'swizzle_lds': True, 'raw_scale': True, 'input_prefetch': 2, 'input_tdm': True, 'data_cpol': True, 'scale_xor': True, 'wave_input': True, 'input_fragment_h': 512, 'input_fragment_buffers': 1, 'input_reuse_wave_rows': True, 'branchless_scale': True, 'dispatch_system_stores': False})
    if "input_reuse_wave_rows" in inspect.signature(build_quant_preshuffle).parameters:
        candidates['qresident_h512b1t512reuse0'] = fused({'threads': 512, 'tile_h': 3584, 'tile_rows': 16, 'unroll': True, 'swizzle_lds': True, 'raw_scale': True, 'input_prefetch': 2, 'input_tdm': True, 'data_cpol': True, 'scale_xor': True, 'wave_input': True, 'input_fragment_h': 512, 'input_fragment_buffers': 1, 'input_reuse_wave_rows': False})
        candidates['qresident_h256b1t512reuse0'] = fused({'threads': 512, 'tile_h': 3584, 'tile_rows': 16, 'unroll': True, 'swizzle_lds': True, 'raw_scale': True, 'input_prefetch': 1, 'input_tdm': True, 'data_cpol': True, 'scale_xor': True, 'wave_input': True, 'input_fragment_h': 256, 'input_fragment_buffers': 1, 'input_reuse_wave_rows': False})
        candidates['qresident_h512b2t256reuse1'] = fused({'threads': 256, 'tile_h': 3584, 'tile_rows': 16, 'unroll': True, 'swizzle_lds': True, 'raw_scale': True, 'input_prefetch': 2, 'input_tdm': True, 'data_cpol': True, 'scale_xor': True, 'wave_input': True, 'input_fragment_h': 512, 'input_fragment_buffers': 2, 'input_reuse_wave_rows': True})
    if "input_fragment_h" in inspect.signature(build_quant_preshuffle).parameters:
        candidates['qfragment_h512b2'] = fused({'threads': 512, 'tile_h': 3584, 'tile_rows': 16, 'unroll': True, 'swizzle_lds': True, 'raw_scale': True, 'input_prefetch': 2, 'input_tdm': True, 'data_cpol': True, 'scale_xor': True, 'wave_input': True, 'input_fragment_h': 512, 'input_fragment_buffers': 2})
        candidates['qfragment_h1792b1'] = fused({'threads': 512, 'tile_h': 3584, 'tile_rows': 16, 'unroll': True, 'swizzle_lds': True, 'raw_scale': True, 'input_prefetch': 7, 'input_tdm': True, 'data_cpol': True, 'scale_xor': True, 'wave_input': True, 'input_fragment_h': 1792, 'input_fragment_buffers': 1})
        candidates['qfragment_h256b2'] = fused({'threads': 512, 'tile_h': 3584, 'tile_rows': 16, 'unroll': True, 'swizzle_lds': True, 'raw_scale': True, 'input_prefetch': 1, 'input_tdm': True, 'data_cpol': True, 'scale_xor': True, 'wave_input': True, 'input_fragment_h': 256, 'input_fragment_buffers': 2})
    if "wave_input" in inspect.signature(build_quant_preshuffle).parameters:
        candidates['qwave_h3584t512p2_unroll'] = fused({'threads': 512, 'tile_h': 3584, 'tile_rows': 16, 'unroll': True, 'swizzle_lds': True, 'raw_scale': True, 'input_prefetch': 2, 'input_tdm': True, 'data_cpol': True, 'scale_xor': True, 'wave_input': True})
        candidates['qwave_h3584t512p7_unroll'] = fused({'threads': 512, 'tile_h': 3584, 'tile_rows': 16, 'unroll': True, 'swizzle_lds': True, 'raw_scale': True, 'input_prefetch': 7, 'input_tdm': True, 'data_cpol': True, 'scale_xor': True, 'wave_input': True})
        candidates['qwave_h3584t512p14_unroll'] = fused({'threads': 512, 'tile_h': 3584, 'tile_rows': 16, 'unroll': True, 'swizzle_lds': True, 'raw_scale': True, 'input_prefetch': 14, 'input_tdm': True, 'data_cpol': True, 'scale_xor': True, 'wave_input': True})
    if "wave_input" in inspect.signature(build_quant_preshuffle).parameters:
        candidates['qwave_m8h3584t256p2'] = fused({'threads': 256, 'tile_h': 3584, 'tile_rows': 8, 'swizzle_lds': True, 'raw_scale': True, 'input_prefetch': 2, 'input_tdm': True, 'data_cpol': True, 'scale_xor': True, 'wave_input': True})
        candidates['qwave_m8h3584t128p2'] = fused({'threads': 128, 'tile_h': 3584, 'tile_rows': 8, 'swizzle_lds': True, 'raw_scale': True, 'input_prefetch': 2, 'input_tdm': True, 'data_cpol': True, 'scale_xor': True, 'wave_input': True})
        candidates['qwave_m8h1792t256p1'] = fused({'threads': 256, 'tile_h': 1792, 'tile_rows': 8, 'swizzle_lds': True, 'raw_scale': True, 'input_prefetch': 1, 'input_tdm': True, 'data_cpol': True, 'scale_xor': True, 'wave_input': True})
    if "wave_input" in inspect.signature(build_quant_preshuffle).parameters:
        candidates['qwave_h3584t512'] = fused({'threads': 512, 'tile_h': 3584, 'tile_rows': 16, 'swizzle_lds': True, 'raw_scale': True, 'input_prefetch': 2, 'input_tdm': True, 'data_cpol': True, 'scale_xor': True, 'wave_input': True})
        candidates['qwave_h1792t256'] = fused({'threads': 256, 'tile_h': 1792, 'tile_rows': 16, 'swizzle_lds': True, 'raw_scale': True, 'input_prefetch': 1, 'input_tdm': True, 'data_cpol': True, 'scale_xor': True, 'wave_input': True})
        candidates['qwave_h1024t128'] = fused({'threads': 128, 'tile_h': 1024, 'tile_rows': 16, 'swizzle_lds': True, 'raw_scale': True, 'input_prefetch': 2, 'input_tdm': True, 'data_cpol': True, 'scale_xor': True, 'wave_input': True})
    if "scale_xor" in inspect.signature(build_quant_preshuffle).parameters:
        candidates['qtdm_h3584_scale2'] = fused({'threads': 512, 'tile_h': 3584, 'tile_rows': 16, 'swizzle_lds': True, 'raw_scale': True, 'input_prefetch': 2, 'input_tdm': True, 'data_cpol': True, 'scale_xor': True, 'q_vector': False, 'output_tdm': False})
        candidates['qtdm_h3584_scale2qv4'] = fused({'threads': 512, 'tile_h': 3584, 'tile_rows': 16, 'swizzle_lds': True, 'raw_scale': True, 'input_prefetch': 2, 'input_tdm': True, 'data_cpol': True, 'scale_xor': True, 'q_vector': True, 'output_tdm': False})
        candidates['qtdm_h3584_scale2tdmout'] = fused({'threads': 512, 'tile_h': 3584, 'tile_rows': 16, 'swizzle_lds': False, 'raw_scale': True, 'input_prefetch': 2, 'input_tdm': True, 'data_cpol': True, 'scale_xor': True, 'q_vector': False, 'output_tdm': True})
    if "input_tdm" in inspect.signature(build_quant_preshuffle).parameters:
        candidates['qtdm_r32h1024t256p4'] = fused({'threads': 256, 'tile_h': 1024, 'tile_rows': 32, 'swizzle_lds': True, 'raw_scale': True, 'input_prefetch': 4, 'input_tdm': True, 'data_cpol': True})
        candidates['qtdm_r16h1792t256p1'] = fused({'threads': 256, 'tile_h': 1792, 'tile_rows': 16, 'swizzle_lds': True, 'raw_scale': True, 'input_prefetch': 1, 'input_tdm': True, 'data_cpol': True})
        candidates['qtdm_r16h3584t512p2'] = fused({'threads': 512, 'tile_h': 3584, 'tile_rows': 16, 'swizzle_lds': True, 'raw_scale': True, 'input_prefetch': 2, 'input_tdm': True, 'data_cpol': True})
        candidates['qtdm_t128'] = fused({'threads': 128, 'tile_h': 1024, 'swizzle_lds': True, 'raw_scale': True, 'input_prefetch': 2, 'input_tdm': True, 'data_cpol': True})
        candidates['qtdm_t256'] = fused({'threads': 256, 'tile_h': 1024, 'swizzle_lds': True, 'raw_scale': True, 'input_prefetch': 2, 'input_tdm': True, 'data_cpol': True})
        candidates['qtdm_t512'] = fused({'threads': 512, 'tile_h': 1024, 'swizzle_lds': True, 'raw_scale': True, 'input_prefetch': 2, 'input_tdm': True, 'data_cpol': True})
    if "warp_rows" in inspect.signature(build_quant_preshuffle).parameters:
        for rows, prefetch in ((2, 2), (4, 2), (8, 4)):
            candidates[f"warp_r{rows}p{prefetch}"] = fused(dict(
                threads=128, tile_h=1024, warp_rows=rows, input_prefetch=prefetch))
    if "input_prefetch" in inspect.signature(build_quant_preshuffle).parameters:
        for rows, threads, prefetch in ((16, 128, 2), (32, 256, 2), (16, 128, 4)):
            candidates[f"qpf_m{rows}t{threads}p{prefetch}"] = fused(dict(
                threads=threads, tile_h=1024, swizzle_lds=True, packed_amax=True,
                tile_rows=rows, input_prefetch=prefetch))
    ret = {"gfx": get_gfx_runtime(), "device": torch.cuda.current_device()}
    torch.cuda.synchronize()
    try:
        for name, fn in select_candidates(candidates, configs).items():
            _, us = timed(fn)
            exact(ref_q, out["q"], f"{name}: origin FP4 payload")
            exact(ref_s, out["s"], f"{name}: origin E8M0 scales")
            exact(ref_apre.flatten(), out["apre"].flatten(), f"{name}: shared APRE payload")
            exact(ref_as.flatten(), out["as"].flatten(), f"{name}: shared APRE scales")
            check_canaries(storage)
            qbytes = 0.5 + 1 / 32
            traffic = tokens * hidden * (2 + qbytes * (3 if name == "baseline" else 2))
            add_metrics(ret, name, us, 0, traffic, 0)
            if name.startswith("qfinish_"):
                # Exhaust all finite BF16 bit patterns as constant MX32 blocks.
                # This catches low exponents, signed zero, scale transitions,
                # and largest finite values without changing benchmark input.
                positive = torch.arange(0x7F80, device=device, dtype=torch.int32)
                bits = torch.cat((positive, positive | 0x8000)).to(torch.int16)
                values = bits.view(torch.bfloat16).repeat_interleave(32)
                edge = x.clone()
                edge.flatten()[:values.numel()].copy_(values)
                legacy = build_quant_preshuffle(tokens=tokens, hidden=hidden, tile_h=1024)
                _run_compiled(legacy, ptr_arg(edge), ptr_arg(out["q"]), ptr_arg(out["s"]),
                              ptr_arg(out["apre"]), ptr_arg(out["as"]), current_stream_arg())
                reference = {key: value.clone() for key, value in out.items()}
                _run_compiled(fn.get_executable(), ptr_arg(edge), ptr_arg(out["q"]),
                              ptr_arg(out["s"]), ptr_arg(out["apre"]), ptr_arg(out["as"]),
                              current_stream_arg())
                for field in out:
                    exact(reference[field], out[field], f"{name}: finite BF16 {field}")
                check_canaries(storage)
                aiter.logger.info("QUANT_FINITE_BF16_PASS %s patterns=%d", name, bits.numel())

    finally:
        torch.cuda.synchronize()
        owner.close()
    return ret


@benchmark()
def test_final_combine(world, tokens, hidden, configs):
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(0)
    partials = torch.randn((world, tokens, hidden), dtype=torch.bfloat16, device=device)
    shared = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device)
    storage, output = guarded((tokens, hidden), torch.bfloat16, device)
    counters = torch.zeros(3, dtype=torch.int64, device=device)
    ref = run_torch_combine(partials, shared)
    def candidate(options):
        major_rows = options.get("combine_chunkmajor_rows", 0)
        source_partials = partials
        source_shared = shared
        merged_storage = None
        if options.get("combine_merged_split"):
            merged_storage, merged = guarded((world + 1, tokens, hidden), torch.bfloat16, device)
            merged[:world].copy_(partials)
            merged[world].copy_(shared)
            source_partials, source_shared = merged[:world], merged[world]
            assert source_shared.data_ptr() - source_partials.data_ptr() == world * tokens * hidden * 2
        padding_bytes = options.get("combine_plane_pad_bytes", 0)
        if padding_bytes:
            source_partials = torch.full((world, tokens * hidden + padding_bytes // 2),
                float("nan"), dtype=torch.bfloat16, device=device)
            source_partials[:, :tokens * hidden].copy_(partials.view(world, -1))
        if major_rows:
            source_partials = partials.view(world, tokens // major_rows, major_rows, hidden)
            source_partials = source_partials.permute(1, 0, 2, 3).contiguous()
        kernels = build_kernels(rank=0, world=world, tokens=tokens, hidden=hidden,
                                experts=64, route_k=8, capacity=256, offsets={},
                                partial_bf16=True, boundary_rendezvous=True,
                                partial_vector8=True, **options)

        def run():
            _run_compiled(kernels["combine"], ptr_arg(source_partials), ptr_arg(source_shared), ptr_arg(output),
                          0, ptr_arg(counters), current_stream_arg())
            return output

        run.source_partials = source_partials
        run.source_shared = source_shared
        run.merged_storage = merged_storage
        return run

    candidates = {name: candidate(options) for name, options in {
        "production": dict(sdma_completion_in_combine=True),
        "sdma_w1024v16p": dict(sdma_completion_in_combine=True,
                              combine_workers=1024, combine_items=2,
                              combine_prefetch=True, combine_local_finish=True),
        "sdma_w2048v16p": dict(sdma_completion_in_combine=True,
                              combine_workers=2048, combine_items=2,
                              combine_prefetch=True, combine_local_finish=True),
        "sdma_w4096v32p": dict(sdma_completion_in_combine=True,
                              combine_workers=4096, combine_items=4,
                              combine_prefetch=True, combine_local_finish=True),
        "baseline": {},
        "w1024": dict(combine_workers=1024),
        "w2048": dict(combine_workers=2048),
        "w1024_prefetch": dict(combine_workers=1024, combine_prefetch=True),
        "local_finish": dict(combine_local_finish=True),
        "v16": dict(combine_items=2),
        "v32": dict(combine_items=4),
        "v16_local": dict(combine_items=2, combine_local_finish=True),
        "v32_local": dict(combine_items=4, combine_local_finish=True),
    }.items()}
    if "combine_tdm_h" in inspect.signature(build_kernels).parameters:
        candidates['sdma_tdm_m4h512t128'] = candidate({'sdma_completion_in_combine': True, 'combine_threads': 128, 'combine_tdm_h': 512, 'combine_tdm_rows': 4})
        candidates['sdma_tdm_m4h1024t128'] = candidate({'sdma_completion_in_combine': True, 'combine_threads': 128, 'combine_tdm_h': 1024, 'combine_tdm_rows': 4})
        candidates['sdma_tdm_m8h1024t256'] = candidate({'sdma_completion_in_combine': True, 'combine_threads': 256, 'combine_tdm_h': 1024, 'combine_tdm_rows': 8})
    if "combine_direct" in inspect.signature(build_kernels).parameters:
        for name, options in {
                "sdma_gridv16": dict(combine_items=2),
                "sdma_gridv32p": dict(combine_items=4, combine_prefetch=True),
                "sdma_directv16p": dict(combine_items=2, combine_prefetch=True,
                                        combine_direct=True)}.items():
            candidates[name] = candidate(dict(
                sdma_completion_in_combine=True, combine_local_finish=True, **options))
    if "combine_planar" in inspect.signature(build_kernels).parameters:
        for name, options in {
                "sdma_planar2": dict(combine_items=2, combine_planar=True),
                "sdma_planar4": dict(combine_items=4, combine_planar=True),
                "sdma_mix1": dict(combine_mix_bf16=True)}.items():
            candidates[name] = candidate(dict(
                sdma_completion_in_combine=True, combine_local_finish=True, **options))
    if "combine_peer_groups" in inspect.signature(build_kernels).parameters:
        candidates['sdma_peer4t128w1024'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_peer_groups': 4, 'combine_threads': 128, 'combine_wave_workers': 1024})
        candidates['sdma_peer4t256w1024'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_peer_groups': 4, 'combine_threads': 256, 'combine_wave_workers': 1024})
        candidates['sdma_peer2t256w2048'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_peer_groups': 2, 'combine_threads': 256, 'combine_wave_workers': 2048})
    if "combine_stream_h" in inspect.signature(build_kernels).parameters:
        candidates['sdma_stream_m8h1024out0'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_threads': 256, 'combine_stream_h': 1024, 'combine_stream_rows': 8, 'combine_stream_output': False})
        candidates['sdma_stream_m16h512out0'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_threads': 256, 'combine_stream_h': 512, 'combine_stream_rows': 16, 'combine_stream_output': False})
        candidates['sdma_stream_m16h512out1'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_threads': 256, 'combine_stream_h': 512, 'combine_stream_rows': 16, 'combine_stream_output': True})
    if "combine_multi_prefetch" in inspect.signature(build_kernels).parameters:
        candidates['sdma_multi2t256'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_mix_bf16': True, 'combine_load_cpol': 22, 'combine_store_cpol': 23, 'combine_threads': 256, 'combine_items': 2, 'combine_planar': True, 'combine_multi_prefetch': True})
        candidates['sdma_multi4t128'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_mix_bf16': True, 'combine_load_cpol': 22, 'combine_store_cpol': 23, 'combine_threads': 128, 'combine_items': 4, 'combine_planar': True, 'combine_multi_prefetch': True})
        candidates['sdma_multi4t256'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_mix_bf16': True, 'combine_load_cpol': 22, 'combine_store_cpol': 23, 'combine_threads': 256, 'combine_items': 4, 'combine_planar': True, 'combine_multi_prefetch': True})
    if "combine_plane_wave_private" in inspect.signature(build_kernels).parameters:
        candidates['sdma_private_m8h1024t256mix1'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_mix_bf16': True, 'combine_threads': 256, 'combine_tensor_planes': True, 'combine_plane_rows': 8, 'combine_plane_h': 1024, 'combine_plane_wave_private': True})
        candidates['sdma_private_m8h1792t256mix1'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_mix_bf16': True, 'combine_threads': 256, 'combine_tensor_planes': True, 'combine_plane_rows': 8, 'combine_plane_h': 1792, 'combine_plane_wave_private': True})
        candidates['sdma_private_m4h3584t128mix0'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_mix_bf16': False, 'combine_threads': 128, 'combine_tensor_planes': True, 'combine_plane_rows': 4, 'combine_plane_h': 3584, 'combine_plane_wave_private': True})
    if "combine_tensor_planes" in inspect.signature(build_kernels).parameters:
        candidates['sdma_planes3d_m8h1024t256o0'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_mix_bf16': True, 'combine_threads': 256, 'combine_tensor_planes': True, 'combine_plane_rows': 8, 'combine_plane_h': 1024, 'combine_plane_output': False})
        candidates['sdma_planes3d_m8h512t128o0'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_mix_bf16': True, 'combine_threads': 128, 'combine_tensor_planes': True, 'combine_plane_rows': 8, 'combine_plane_h': 512, 'combine_plane_output': False})
        candidates['sdma_planes3d_m8h512t128o1'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_mix_bf16': True, 'combine_threads': 128, 'combine_tensor_planes': True, 'combine_plane_rows': 8, 'combine_plane_h': 512, 'combine_plane_output': True})
    if "combine_chunkmajor_rows" in inspect.signature(build_kernels).parameters:
        candidates['sdma_major_c1t256'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_chunkmajor_rows': 1, 'combine_threads': 256})
        candidates['sdma_major_c4t256'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_chunkmajor_rows': 4, 'combine_threads': 256})
        candidates['sdma_major_c16t256'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_chunkmajor_rows': 16, 'combine_threads': 256})
    if "combine_chunkmajor_rows" in inspect.signature(build_kernels).parameters:
        candidates['sdma_major_c512t256'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_chunkmajor_rows': 512, 'combine_threads': 256})
        candidates['sdma_major_c1024t512'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_chunkmajor_rows': 1024, 'combine_threads': 512})
        candidates['sdma_major_c2048t256'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_chunkmajor_rows': 2048, 'combine_threads': 256})
    if "combine_plane_pad_bytes" in inspect.signature(build_kernels).parameters:
        candidates['sdma_pad256t512'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_plane_pad_bytes': 256, 'combine_threads': 512})
        candidates['sdma_pad8192t512'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_plane_pad_bytes': 8192, 'combine_threads': 512})
        candidates['sdma_pad131072t512'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_plane_pad_bytes': 131072, 'combine_threads': 512})
    if "combine_pipeline_workers" in inspect.signature(build_kernels).parameters:
        candidates['sdma_pipe_w1024'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_pipeline_workers': 1024})
        candidates['sdma_pipe_w2048'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_pipeline_workers': 2048})
        candidates['sdma_pipe_w4096'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_pipeline_workers': 4096})
    if "combine_block_words" in inspect.signature(build_kernels).parameters:
        candidates['sdma_block_w8'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_block_words': 8})
        candidates['sdma_block_w16'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_block_words': 16})
        candidates['sdma_block_w32'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_block_words': 32})
    if "combine_merged_store_cpol" in inspect.signature(build_kernels).parameters:
        candidates['sdma_onebase_wr16'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_merged_split': 2, 'combine_merged_store_cpol': 16})
        candidates['sdma_onebase_wr19'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_merged_split': 2, 'combine_merged_store_cpol': 19})
        candidates['sdma_onebase_wr25'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_merged_split': 2, 'combine_merged_store_cpol': 25})
    if "combine_merged_split" in inspect.signature(build_kernels).parameters:
        candidates['sdma_onebase_s2'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_merged_split': 2})
        candidates['sdma_onebase_s3'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_merged_split': 3})
        candidates['sdma_onebase_s5'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_merged_split': 5})
    if "combine_issue_split" in inspect.signature(build_kernels).parameters:
        candidates['sdma_issue_s2'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_issue_split': 2})
        candidates['sdma_issue_s3'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_issue_split': 3})
        candidates['sdma_issue_s4'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_issue_split': 4})
    if "combine_global_threads" in inspect.signature(build_kernels).parameters:
        candidates['sdma_global_t256nt0'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_global_threads': 256, 'combine_global_nt': False})
        candidates['sdma_global_t256nt1'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_global_threads': 256, 'combine_global_nt': True})
        candidates['sdma_global_t512nt1'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_global_threads': 512, 'combine_global_nt': True})
    if "combine_cooperative_tile" in inspect.signature(build_kernels).parameters:
        candidates['sdma_coop_e1024t256'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_cooperative_tile': 1024, 'combine_threads': 256})
        candidates['sdma_coop_e2048t256'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_cooperative_tile': 2048, 'combine_threads': 256})
        candidates['sdma_coop_e1280t160'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_cooperative_tile': 1280, 'combine_threads': 160})
    if "combine_dense_swizzle" in inspect.signature(build_kernels).parameters:
        candidates['sdma_swizzle_s7t512'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_dense_threads': 512, 'combine_dense_load_cpol': 22, 'combine_dense_store_cpol': 23, 'combine_dense_swizzle': 7})
        candidates['sdma_swizzle_s32t512'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_dense_threads': 512, 'combine_dense_load_cpol': 22, 'combine_dense_store_cpol': 23, 'combine_dense_swizzle': 32})
        candidates['sdma_swizzle_s256t512'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_dense_threads': 512, 'combine_dense_load_cpol': 22, 'combine_dense_store_cpol': 23, 'combine_dense_swizzle': 256})
    if "combine_dense_load_cpol" in inspect.signature(build_kernels).parameters:
        candidates['sdma_hint_r16t256'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_dense_threads': 256, 'combine_dense_load_cpol': 16, 'combine_dense_store_cpol': 23})
        candidates['sdma_hint_r18t256'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_dense_threads': 256, 'combine_dense_load_cpol': 18, 'combine_dense_store_cpol': 23})
        candidates['sdma_hint_r21t256'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_dense_threads': 256, 'combine_dense_load_cpol': 21, 'combine_dense_store_cpol': 23})
    if "combine_dense_threads" in inspect.signature(build_kernels).parameters:
        candidates['sdma_dense_t64'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_dense_threads': 64})
        candidates['sdma_dense_t512'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_dense_threads': 512})
        candidates['sdma_dense_t1024'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_dense_threads': 1024})
    if "combine_pair_first" in inspect.signature(build_kernels).parameters:
        candidates['sdma_mixpair1t256'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_threads': 256, 'combine_order_mode': 1, 'combine_pair_first': 1})
        candidates['sdma_mixpair2t256'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_threads': 256, 'combine_order_mode': 1, 'combine_pair_first': 2})
        candidates['sdma_mixpair2t128'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_threads': 128, 'combine_order_mode': 1, 'combine_pair_first': 2})
    if "combine_order_mode" in inspect.signature(build_kernels).parameters:
        candidates['sdma_stagger_mode1'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_threads': 256, 'combine_order_mode': 1})
        candidates['sdma_stagger_mode2'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_threads': 256, 'combine_order_mode': 2})
        candidates['sdma_stagger_mode3'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_threads': 256, 'combine_order_mode': 3})
    if "combine_load_batch" in inspect.signature(build_kernels).parameters:
        candidates['sdma_b5w2048'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_mix_bf16': True, 'combine_load_cpol': 22, 'combine_store_cpol': 23, 'combine_threads': 256, 'combine_load_batch': 5, 'combine_workers': 2048})
        candidates['sdma_b5w4096'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_mix_bf16': True, 'combine_load_cpol': 22, 'combine_store_cpol': 23, 'combine_threads': 256, 'combine_load_batch': 5, 'combine_workers': 4096})
        candidates['sdma_b5w8192'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_mix_bf16': True, 'combine_load_cpol': 22, 'combine_store_cpol': 23, 'combine_threads': 256, 'combine_load_batch': 5, 'combine_workers': 8192})
        candidates['sdma_b5t128'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_mix_bf16': True, 'combine_load_cpol': 22, 'combine_store_cpol': 23, 'combine_threads': 128, 'combine_load_batch': 5})
        candidates['sdma_b5t256'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_mix_bf16': True, 'combine_load_cpol': 22, 'combine_store_cpol': 23, 'combine_threads': 256, 'combine_load_batch': 5})
        candidates['sdma_b2planar'] = candidate({'sdma_completion_in_combine': True, 'combine_local_finish': True, 'combine_mix_bf16': True, 'combine_load_cpol': 22, 'combine_store_cpol': 23, 'combine_threads': 256, 'combine_load_batch': 2, 'combine_items': 2, 'combine_planar': True})
    if "combine_vec" in inspect.signature(build_kernels).parameters:
        for name, vec, threads, mixed in (
                ("sdma_cpol22_v8t512", 8, 512, False),
                ("sdma_cpol22_v4t256", 4, 256, False),
                ("sdma_cpol22_mix8", 8, 256, True)):
            candidates[name] = candidate(dict(
                sdma_completion_in_combine=True, combine_local_finish=True,
                combine_vec=vec, combine_threads=threads, combine_mix_bf16=mixed,
                combine_load_cpol=22, combine_store_cpol=23))
    if "combine_load_cpol" in inspect.signature(build_kernels).parameters:
        for read, write in ((17, 17), (20, 23), (22, 23)):
            candidates[f"sdma_cpol{read}_{write}"] = candidate(dict(
                sdma_completion_in_combine=True, combine_local_finish=True,
                combine_load_cpol=read, combine_store_cpol=write))
    if COMBINE_BACKEND_FACTORY is not None:
        candidates.update(COMBINE_BACKEND_FACTORY(world, tokens, hidden, partials,
                                                 shared, output, counters))
    ret = {"gfx": get_gfx_runtime(), "device": torch.cuda.current_device()}
    for name, fn in select_candidates(candidates, configs).items():
        output.fill_(float("nan"))
        counters.zero_()
        _, us = timed(fn)
        err = exact(ref, output, f"{name}: FP32 combine then BF16")
        if name == "production" or name.startswith("sdma_"):
            assert counters[1].item() > 0, "SDMA completion epoch was not advanced"
        check_canaries({"output": storage})
        add_metrics(ret, name, us, (world + 1) * tokens * hidden,
                    (world + 2) * tokens * hidden * 2, err)
        if name.startswith("sdma_major_c"):
            module = __import__(build_kernels.__module__, fromlist=["build_major_combine"])
            chunks, threads = map(int, name.removeprefix("sdma_major_c").split("t"))
            memory_exe = module.build_major_combine(world=world, tokens=tokens,
                hidden=hidden, threads=threads, chunk_rows=chunks, memory_only=True)

            def major_memory_control():
                _run_compiled(memory_exe, ptr_arg(fn.source_partials), ptr_arg(shared),
                              ptr_arg(output), 0, ptr_arg(counters), current_stream_arg())
                return output

            expected_bits = partials[0].view(torch.int32).clone()
            for peer in range(1, world):
                expected_bits.bitwise_xor_(partials[peer].view(torch.int32))
            expected_bits.bitwise_xor_(shared.view(torch.int32))
            _, control_us = timed(major_memory_control)
            exact(expected_bits, output.view(torch.int32), f"{name}: chunk-major five-plane XOR")
            check_canaries({"output": storage})
            aiter.logger.info("COMBINE_MEMORY_CONTROL %s", json.dumps(dict(
                candidate=name, us=control_us, bytes=(world + 2) * tokens * hidden * 2,
                layout="chunk-major producer ABI", conversion_in_timing=False)))
        if name.startswith("sdma_pad"):
            module = __import__(build_kernels.__module__, fromlist=["build_padded_combine"])
            padding, threads = map(int, name.removeprefix("sdma_pad").split("t"))
            memory_exe = module.build_padded_combine(world=world, tokens=tokens,
                hidden=hidden, threads=threads, padding_bytes=padding, memory_only=True)

            def padded_memory_control():
                _run_compiled(memory_exe, ptr_arg(fn.source_partials), ptr_arg(shared),
                              ptr_arg(output), 0, ptr_arg(counters), current_stream_arg())
                return output

            expected_bits = partials[0].view(torch.int32).clone()
            for peer in range(1, world):
                expected_bits.bitwise_xor_(partials[peer].view(torch.int32))
            expected_bits.bitwise_xor_(shared.view(torch.int32))
            _, control_us = timed(padded_memory_control)
            exact(expected_bits, output.view(torch.int32), f"{name}: padded five-plane XOR")
            assert torch.all(torch.isnan(fn.source_partials[:, tokens * hidden:])).item(), "Partial padding was overwritten"
            check_canaries({"output": storage})
            aiter.logger.info("COMBINE_MEMORY_CONTROL %s", json.dumps(dict(
                candidate=name, us=control_us, bytes=(world + 2) * tokens * hidden * 2,
                padding_bytes=padding, conversion_in_timing=False)))
        if name.startswith("sdma_pipe_w"):
            module = __import__(build_kernels.__module__, fromlist=["build_pipeline_combine"])
            workers = int(name.removeprefix("sdma_pipe_w"))
            memory_exe = module.build_pipeline_combine(world=world, tokens=tokens,
                hidden=hidden, workers=workers, memory_only=True)

            def pipeline_memory_control():
                _run_compiled(memory_exe, ptr_arg(partials), ptr_arg(shared), ptr_arg(output),
                              0, ptr_arg(counters), current_stream_arg())
                return output

            expected_bits = partials[0].view(torch.int32).clone()
            for peer in range(1, world):
                expected_bits.bitwise_xor_(partials[peer].view(torch.int32))
            expected_bits.bitwise_xor_(shared.view(torch.int32))
            _, control_us = timed(pipeline_memory_control)
            exact(expected_bits, output.view(torch.int32), f"{name}: five-plane XOR")
            check_canaries({"output": storage})
            aiter.logger.info("COMBINE_MEMORY_CONTROL %s", json.dumps(dict(
                candidate=name, us=control_us, bytes=(world + 2) * tokens * hidden * 2,
                workers=workers, layout="unchanged dense five-plane producer ABI")))
        if name.startswith("sdma_block_w"):
            module = __import__(build_kernels.__module__, fromlist=["build_block_combine"])
            words = int(name.removeprefix("sdma_block_w"))
            memory_exe = module.build_block_combine(world=world, tokens=tokens,
                hidden=hidden, words=words, memory_only=True)

            def block_memory_control():
                _run_compiled(memory_exe, ptr_arg(partials), ptr_arg(shared), ptr_arg(output),
                              0, ptr_arg(counters), current_stream_arg())
                return output

            expected_bits = partials[0].view(torch.int32).clone()
            for peer in range(1, world):
                expected_bits.bitwise_xor_(partials[peer].view(torch.int32))
            expected_bits.bitwise_xor_(shared.view(torch.int32))
            _, control_us = timed(block_memory_control)
            exact(expected_bits, output.view(torch.int32), f"{name}: five-plane XOR")
            check_canaries({"output": storage})
            aiter.logger.info("COMBINE_MEMORY_CONTROL %s", json.dumps(dict(
                candidate=name, us=control_us, bytes=(world + 2) * tokens * hidden * 2,
                words=words, layout="unchanged dense five-plane producer ABI")))
        if name.startswith("sdma_issue_s"):
            module = __import__(build_kernels.__module__, fromlist=["build_split_issue_combine"])
            split = int(name.removeprefix("sdma_issue_s"))
            memory_exe = module.build_split_issue_combine(world=world, tokens=tokens,
                hidden=hidden, split=split, memory_only=True)

            def split_memory_control():
                _run_compiled(memory_exe, ptr_arg(partials), ptr_arg(shared), ptr_arg(output),
                              0, ptr_arg(counters), current_stream_arg())
                return output

            expected_bits = partials[0].view(torch.int32).clone()
            for peer in range(1, world):
                expected_bits.bitwise_xor_(partials[peer].view(torch.int32))
            expected_bits.bitwise_xor_(shared.view(torch.int32))
            _, control_us = timed(split_memory_control)
            exact(expected_bits, output.view(torch.int32), f"{name}: five-plane XOR")
            check_canaries({"output": storage})
            aiter.logger.info("COMBINE_MEMORY_CONTROL %s", json.dumps(dict(
                candidate=name, us=control_us, bytes=(world + 2) * tokens * hidden * 2,
                split=split, layout="unchanged dense five-plane producer ABI")))
        if name.startswith("sdma_global_t"):
            module = __import__(build_kernels.__module__, fromlist=["build_global_combine"])
            threads, nt = map(int, name.removeprefix("sdma_global_t").split("nt"))
            memory_exe = module.build_global_combine(world=world, tokens=tokens,
                hidden=hidden, threads=threads, nontemporal=bool(nt), memory_only=True)

            def global_memory_control():
                _run_compiled(memory_exe, ptr_arg(partials), ptr_arg(shared), ptr_arg(output),
                              0, ptr_arg(counters), current_stream_arg())
                return output

            expected_bits = partials[0].view(torch.int32).clone()
            for peer in range(1, world):
                expected_bits.bitwise_xor_(partials[peer].view(torch.int32))
            expected_bits.bitwise_xor_(shared.view(torch.int32))
            _, control_us = timed(global_memory_control)
            exact(expected_bits, output.view(torch.int32), f"{name}: five-plane XOR")
            check_canaries({"output": storage})
            aiter.logger.info("COMBINE_MEMORY_CONTROL %s", json.dumps(dict(
                candidate=name, us=control_us, bytes=(world + 2) * tokens * hidden * 2,
                layout="unchanged dense five-plane producer ABI")))
        if name.startswith("sdma_coop_e"):
            module = __import__(build_kernels.__module__, fromlist=["build_cooperative_combine"])
            elements, threads = map(int, name.removeprefix("sdma_coop_e").split("t"))
            memory_exe = module.build_cooperative_combine(world=world, tokens=tokens,
                hidden=hidden, threads=threads, tile_elements=elements, memory_only=True)

            def cooperative_memory_control():
                _run_compiled(memory_exe, ptr_arg(partials), ptr_arg(shared), ptr_arg(output),
                              0, ptr_arg(counters), current_stream_arg())
                return output

            expected_bits = partials[0].view(torch.int32).clone()
            for peer in range(1, world):
                expected_bits.bitwise_xor_(partials[peer].view(torch.int32))
            expected_bits.bitwise_xor_(shared.view(torch.int32))
            _, control_us = timed(cooperative_memory_control)
            exact(expected_bits, output.view(torch.int32), f"{name}: five-plane XOR")
            check_canaries({"output": storage})
            aiter.logger.info("COMBINE_MEMORY_CONTROL %s", json.dumps(dict(
                candidate=name, us=control_us, bytes=(world + 2) * tokens * hidden * 2,
                tile_elements=elements, layout="unchanged dense five-plane producer ABI")))
        if name.startswith("sdma_swizzle_s"):
            module = __import__(build_kernels.__module__, fromlist=["build_dense_combine"])
            swizzle, threads = map(int, name.removeprefix("sdma_swizzle_s").split("t"))
            memory_exe = module.build_dense_combine(world=world, tokens=tokens,
                hidden=hidden, threads=threads, memory_only=True, block_swizzle=swizzle)

            def swizzled_memory_control():
                _run_compiled(memory_exe, ptr_arg(partials), ptr_arg(shared), ptr_arg(output),
                              0, ptr_arg(counters), current_stream_arg())
                return output

            expected_bits = partials[0].view(torch.int32).clone()
            for peer in range(1, world):
                expected_bits.bitwise_xor_(partials[peer].view(torch.int32))
            expected_bits.bitwise_xor_(shared.view(torch.int32))
            _, control_us = timed(swizzled_memory_control)
            exact(expected_bits, output.view(torch.int32), f"{name}: five-plane XOR")
            check_canaries({"output": storage})
            aiter.logger.info("COMBINE_MEMORY_CONTROL %s", json.dumps(dict(
                candidate=name, us=control_us, bytes=(world + 2) * tokens * hidden * 2,
                block_swizzle=swizzle, layout="unchanged dense five-plane producer ABI")))
        if name.startswith("sdma_hint_r"):
            module = __import__(build_kernels.__module__, fromlist=["build_dense_combine"])
            hint, threads = map(int, name.removeprefix("sdma_hint_r").split("t"))
            memory_exe = module.build_dense_combine(world=world, tokens=tokens,
                hidden=hidden, threads=threads, memory_only=True, load_cpol=hint, store_cpol=23)

            def hinted_memory_control():
                _run_compiled(memory_exe, ptr_arg(partials), ptr_arg(shared), ptr_arg(output),
                              0, ptr_arg(counters), current_stream_arg())
                return output

            expected_bits = partials[0].view(torch.int32).clone()
            for peer in range(1, world):
                expected_bits.bitwise_xor_(partials[peer].view(torch.int32))
            expected_bits.bitwise_xor_(shared.view(torch.int32))
            _, control_us = timed(hinted_memory_control)
            exact(expected_bits, output.view(torch.int32), f"{name}: five-plane XOR")
            check_canaries({"output": storage})
            aiter.logger.info("COMBINE_MEMORY_CONTROL %s", json.dumps(dict(
                candidate=name, us=control_us, bytes=(world + 2) * tokens * hidden * 2,
                load_cpol=hint, layout="unchanged dense five-plane producer ABI")))
        if name.startswith("sdma_dense_t"):
            module = __import__(build_kernels.__module__, fromlist=["build_dense_combine"])
            threads = int(name.removeprefix("sdma_dense_t"))
            memory_exe = module.build_dense_combine(world=world, tokens=tokens,
                hidden=hidden, threads=threads, memory_only=True)

            def memory_control():
                _run_compiled(memory_exe, ptr_arg(partials), ptr_arg(shared), ptr_arg(output),
                              0, ptr_arg(counters), current_stream_arg())
                return output

            expected_bits = partials[0].view(torch.int32).clone()
            for peer in range(1, world):
                expected_bits.bitwise_xor_(partials[peer].view(torch.int32))
            expected_bits.bitwise_xor_(shared.view(torch.int32))
            _, control_us = timed(memory_control)
            exact(expected_bits, output.view(torch.int32), f"{name}: five-plane XOR control")
            check_canaries({"output": storage})
            aiter.logger.info("COMBINE_MEMORY_CONTROL %s", json.dumps(dict(
                candidate=name, us=control_us, bytes=(world + 2) * tokens * hidden * 2)))
    return ret


@benchmark()
def test_shared_ffn(tokens, hidden, inter, shared_cus, configs, components=None):
    selected_parts = components if components is not None else ["pack", "g1", "g2", "chain"]
    if set(selected_parts) - {"pack", "g1", "g2", "chain"}:
        raise ValueError(f"Unknown shared components: {selected_parts}")
    case = SharedCase(tokens, hidden, inter)
    mask, _ = role_cu_masks(256, shared_cus)
    owner = _MaskedStream(mask, torch.cuda.current_device())
    candidates = {
        # UC05 already uses flat preshuffle for both routed and shared inputs.
        "baseline": case.components(flat=True),
        "rowmajor": case.components(row_major=True),
        "flat_cm1": case.components(flat=True, cluster_m=1),
        "rowmajor_cm1": case.components(row_major=True, cluster_m=1),
        "flat_cm2cn4": case.components(flat=True, cluster_m=2, cluster_n=4),
        "flat_cm4cn2": case.components(flat=True, cluster_m=4, cluster_n=2),
        "flat_cm2cn2": case.components(flat=True, cluster_m=2, cluster_n=2),
    }
    # Keep each wave's M span at 128 rows: the production APRE scale ABI is
    # M128, so shrinking tile_m without changing m_warp changes the input ABI.
    for name, tile, cm, cn in (
            ("short_m128n256k256", (128, 256, 256), 2, 4),
            ("short_m128n512k256", (128, 512, 256), 2, 2),
            ("short_m128n256k128", (128, 256, 128), 2, 4)):
        candidates[name] = case.components(flat=True, tile=tile, cluster_m=cm,
                                          cluster_n=cn, geometry=(1, 4, 3))
    if (tokens, hidden, inter) == (8192, 7168, 2048):
        # The frozen kernel's row-major CM1 schedule fails its k_step
        # prefix-fence assertion for this shape under the current toolchain.
        # APRE CM1 and row-major CM4 both compile; keep them in the sweep.
        candidates.pop("rowmajor_cm1")
        aiter.logger.warning(
            "Skipping rowmajor_cm1 at T8192/H7168/I2048: k_step prefix-fence assertion")
    ret = {"gfx": get_gfx_runtime(), "device": torch.cuda.current_device()}
    flops = 6 * tokens * hidden * inter
    nbytes = (tokens * hidden * (0.5 + 1 / 32 + 2)
              + 3 * hidden * inter * (0.5 + 1 / 32)
              + 2 * tokens * inter * (0.5 + 1 / 32))
    torch.cuda.synchronize()
    try:
        with torch.cuda.stream(owner.stream):
            for name, parts in select_candidates(candidates, configs).items():
                qbytes = 0.5 + 1 / 32
                if parts["pack"] is not None:
                    if "pack" in selected_parts:
                        print("SHARED_COMPONENT", name, "pack", flush=True)
                        _, pack_us = timed(parts["pack"], stream=owner.stream)
                        add_metrics(ret, f"{name} pack", pack_us, 0,
                                    2 * tokens * hidden * qbytes, 0)
                    else:
                        # Build the production APRE input outside component timing.
                        parts["pack"]()
                        torch.cuda.synchronize()
                    case.check_pack(name)
                elif "pack" in selected_parts:
                    ret[f"{name} pack us"] = 0.0  # No pack kernel is launched.
                if not set(selected_parts) & {"g1", "g2", "chain"}:
                    continue
                if "g1" in selected_parts:
                    print("SHARED_COMPONENT", name, "g1", flush=True)
                    _, g1_us = timed(parts["g1"], stream=owner.stream)
                    add_metrics(ret, f"{name} g1", g1_us, 4 * tokens * hidden * inter,
                                (tokens * hidden + 2 * inter * hidden + tokens * inter) * qbytes, 0)
                else:
                    # SG2 consumes SG1's activated/quantized APRE payload and scales.
                    # This prerequisite is materialized once, outside SG2 timing.
                    parts["g1"]()
                    torch.cuda.synchronize()
                decoded = case.check_g1(name)
                if "g2" in selected_parts:
                    print("SHARED_COMPONENT", name, "g2", flush=True)
                    _, g2_us = timed(parts["g2"], stream=owner.stream)
                    g2_err = case.check_g2(decoded, name)
                    add_metrics(ret, f"{name} g2", g2_us, 2 * tokens * hidden * inter,
                                (tokens * inter + hidden * inter) * qbytes
                                + tokens * hidden * 2, g2_err)
                if "chain" in selected_parts:
                    print("SHARED_COMPONENT", name, "chain", flush=True)
                    _, us = timed(parts["chain"], stream=owner.stream)
                    err = case.check(name)
                    traffic = nbytes + (0 if parts["pack"] is None else
                                        2 * tokens * hidden * (0.5 + 1 / 32))
                    add_metrics(ret, name, us, flops, traffic, err)
    finally:
        torch.cuda.synchronize()
        owner.close()
    return ret


def summarize(name, rows):
    aiter.logger.info("%s summary (markdown):\n%s", name, pd.DataFrame(rows).to_markdown(index=False))
    print(json.dumps({"name": name, "rows": rows}, default=str), flush=True)


def main():
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning("unique-comm local kernels unsupported on %s; skipping", get_gfx_runtime())
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-b", "--batch", type=int, nargs="+", default=[4], help="EP world sizes")
    parser.add_argument("-s", "--mnk", type=dtypes.str2tuple, nargs="+", default=[(8192, 7168, 2048)])
    parser.add_argument("--experts", type=int, nargs="+", default=[64], help="routed experts per rank")
    parser.add_argument("--topk", type=int, nargs="+", default=[8])
    parser.add_argument("--rank", type=int, nargs="+", default=[0], help="receive ownership rank")
    parser.add_argument("--routing", choices=["uniform", "zipf", "concentrated", "empty"], nargs="+", default=["uniform"])
    parser.add_argument("--modes", choices=["route", "route_pack", "quant", "quant_pack", "quant_ready_reset", "combine", "combine_reuse", "combine_routed", "shared"], nargs="+", default=["route", "quant", "quant_pack", "combine", "shared"])
    parser.add_argument("--shared-cus", type=int, nargs="+", default=[64],
                        choices=[16, 32, 64, 96, 128, 192, 256])
    parser.add_argument("--configs", nargs="+", default=None, help="candidate names to sweep")
    parser.add_argument("--components", choices=["bucket", "pack", "g1", "g2", "chain"],
                        nargs="+", default=None,
                        help="Shared components to time; prerequisites stay outside timing")
    args = parser.parse_args()
    for mode in args.modes:
        rows = []
        if mode == "route":
            for world, (tokens, hidden, _), experts, topk, owner, routing in itertools.product(
                    args.batch, args.mnk, args.experts, args.topk, args.rank, args.routing):
                rows.append(test_route_preshuffle(world, tokens, hidden, experts, topk, owner, routing,
                                                 args.configs, args.components))
        elif mode == "route_pack":
            for world, (tokens, hidden, _), experts, topk, owner, routing in itertools.product(
                    args.batch, args.mnk, args.experts, args.topk, args.rank, args.routing):
                rows.append(test_route_pack(world, tokens, hidden, experts, topk, owner, routing,
                                           args.configs))
        elif mode == "quant":
            for tokens, hidden, _ in args.mnk:
                rows.append(test_origin_quant(tokens, hidden, args.configs))
        elif mode == "quant_pack":
            for (tokens, hidden, _), cus in itertools.product(args.mnk, args.shared_cus):
                rows.append(test_origin_quant_pack(tokens, hidden, cus, args.configs))
        elif mode == "quant_ready_reset":
            for tokens, hidden, _ in args.mnk:
                rows.append(test_origin_quant_ready_reset(tokens, hidden, args.configs))
        elif mode == "combine":
            for world, (tokens, hidden, _) in itertools.product(args.batch, args.mnk):
                rows.append(test_final_combine(world, tokens, hidden, args.configs))
        elif mode == "combine_reuse":
            for world, (tokens, hidden, _) in itertools.product(args.batch, args.mnk):
                rows.append(test_reuse_final_combine(world, tokens, hidden, args.configs))
        elif mode == "combine_routed":
            for world, (tokens, hidden, _), experts, topk, routing in itertools.product(
                    args.batch, args.mnk, args.experts, args.topk, args.routing):
                rows.append(test_routed_final_combine(world, tokens, hidden, experts,
                                                     topk, routing, args.configs))
        else:
            for (tokens, hidden, inter), cus in itertools.product(args.mnk, args.shared_cus):
                rows.append(test_shared_ffn(tokens, hidden, inter, cus, args.configs, args.components))
        summarize(f"uniq_local_{mode}", rows)


if __name__ == "__main__":
    main()
