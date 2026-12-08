"""
* Copyright (C) Advanced Micro Devices, Inc. All rights reserved.
* Copyright (C) 2024-2026, The vLLM team.
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
*      http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
"""

import ctypes
import functools
import os
import pickle
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from datetime import timedelta
from typing import Any, ClassVar, NamedTuple

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

# import vllm.envs as envs
# from vllm import _custom_ops as ops
import aiter as ops
from aiter import logger
from aiter.dist import ar_rms_quant
from aiter.dist.parallel_state import in_the_same_node_as
from aiter.dist.utils import env_flag
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.sp_head_exchange import all_to_all as a2a_op
from aiter.utility.dtypes import fp8

from .flydsl_backends import (
    FlyDSLAllReduceRMSNorm,
    FlyDSLPullAllReduceRMSNorm,
    all_ranks_agree,
    all_ranks_agree_on_plan,
    preload_fly_engines,
)
from .rocm_version import get_rocm_version

# Importing this pulls in flydsl, an optional dependency whose version is
# checked at import time.
try:
    from aiter.ops.flydsl import allreduce_policy as fly_policy
    from aiter.ops.flydsl.comm_collectives_host_shared import eligible_payload_bytes
    from aiter.ops.flydsl.one_shot_allreduce import OneShotAllReduce

    _FLY_IMPORT_OK = True
except Exception:  # noqa: BLE001
    fly_policy = None
    eligible_payload_bytes = None
    OneShotAllReduce = None
    _FLY_IMPORT_OK = False


def _close_quietly(engine):
    if engine is None:
        return
    try:
        engine.close()
    except (AttributeError, RuntimeError):
        pass


def _detect_gfx1250() -> bool:
    # Escape hatch for validating the old-arch (IPC + old kernel) path on gfx1250
    # hardware: forces the non-gfx1250 code path end to end.
    if env_flag("AITER_CUSTOM_AR_DISABLE_GFX1250"):
        return False
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        return "gfx1250" in getattr(props, "gcnArchName", "")
    except Exception:  # noqa: BLE001
        return False


# PyTorch allocator-config env vars that may carry expandable_segments, in
# PyTorch's own precedence order (the first one that is set wins; they are not
# merged). Used only as a fallback when the allocator snapshot is unavailable.
_ALLOC_CONF_ENV_VARS = (
    "PYTORCH_CUDA_ALLOC_CONF",
    "PYTORCH_HIP_ALLOC_CONF",
    "PYTORCH_ALLOC_CONF",
)


def _parse_expandable_segments(conf: str) -> bool:
    """Extract ``expandable_segments:<bool>`` from a PyTorch alloc-conf string."""
    for field in conf.split(","):
        key, _, value = field.partition(":")
        if key.strip() == "expandable_segments":
            return value.strip().lower() in ("1", "true", "yes", "on")
    return False


def _expandable_segments_enabled() -> bool:
    """Whether PyTorch's caching allocator has expandable segments active.

    Under expandable_segments the allocator hands out virtual-memory-managed
    pointers that cannot be exported through hipIpcGetMemHandle (issue #4174).
    The classic IPC graph-capture path binds the input tensor's own pointer as
    an IPC handle, so it would fail; detecting this lets us force the copy-in
    path instead, which stages into the plain-hipMalloc input pool.

    The allocator snapshot is authoritative — it reflects programmatic changes
    (e.g. torch.cuda.memory._set_allocator_settings) and, importantly, whether
    the platform actually honors the setting. Environment parsing is only a
    fallback for PyTorch builds whose snapshot lacks the field.
    """
    try:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            settings = torch.cuda.memory._snapshot().get("allocator_settings")
        if settings is not None and "expandable_segments" in settings:
            return bool(settings["expandable_segments"])
    except Exception as e:  # noqa: BLE001
        logger.debug("Allocator snapshot unavailable (%s); falling back to env.", e)
    for name in _ALLOC_CONF_ENV_VARS:
        raw = os.environ.get(name, "").strip()
        if raw:
            return _parse_expandable_segments(raw)
    return False


def _ipc_base_ptr(data_ptr: int) -> int:
    """Base address of the device allocation containing *data_ptr*.

    ``hipIpcGetMemHandle`` always returns a handle for the whole allocation
    that contains the pointer, never for the pointer itself, and the importing
    rank maps that allocation at its own base address. A buffer that is a
    sub-block of a larger allocation therefore has to travel with its
    ``data_ptr - base`` offset, or peers address the wrong region -- silently
    reading whatever else lives at the base of that allocation.

    The C++ graph path already does exactly this (``get_graph_buffer_ipc_meta``
    in ``csrc/include/custom_all_reduce.cuh``); this is the Python-side
    equivalent for the named pool buffers.

    Raw ``hipMalloc``/``hipExtMallocWithFlags`` buffers are their own base, so
    this returns *data_ptr* unchanged for them.
    """
    from .vmm_allocator import load_hip_runtime

    hip = load_hip_runtime()
    base = ctypes.c_void_p()
    size = ctypes.c_size_t()
    err = hip.hipMemGetAddressRange(
        ctypes.byref(base), ctypes.byref(size), ctypes.c_void_p(data_ptr)
    )
    if err != 0 or not base.value:
        raise RuntimeError(
            f"hipMemGetAddressRange failed (err={err}) for pointer "
            f"0x{data_ptr:x}; cannot compute the IPC handle offset"
        )
    return base.value


# hip/driver_types.h: hipPointer_attribute
_HIP_POINTER_ATTRIBUTE_RANGE_START_ADDR = 11


class _HipIpcMemHandle(ctypes.Structure):
    """hipIpcMemHandle_t, which hipIpcOpenMemHandle takes by value."""

    _fields_ = [("reserved", ctypes.c_byte * 64)]


_hip_rt = None


def _loaded_hip_runtime():
    """The HIP runtime torch already loaded, or None if it cannot be found.

    Bound by the path mapped into this process: a second copy of the runtime
    would not know about torch's allocations.
    """
    global _hip_rt
    if _hip_rt is None:
        from aiter.dist.cuda_wrapper import find_loaded_library

        path = find_loaded_library("libamdhip64")
        rt = ctypes.CDLL(path) if path else False
        if rt:
            rt.hipPointerGetAttribute.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
            ]
            rt.hipIpcGetMemHandle.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            rt.hipIpcOpenMemHandle.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                _HipIpcMemHandle,
                ctypes.c_uint,
            ]
            rt.hipIpcCloseMemHandle.argtypes = [ctypes.c_void_p]
        _hip_rt = rt
    return _hip_rt or None


def _ipc_exportable(ptr: int) -> bool:
    """Whether flush_graph_buffers will be able to export *ptr* (~1 us).

    Mirrors get_graph_buffer_ipc_meta, which exports the allocation's base
    address and aborts the process (HIP_CALL) if that fails. Checking at the
    call site turns that into a Python error that points at the offending
    collective. Legal while the stream is capturing.
    """
    rt = _loaded_hip_runtime()
    if rt is None:
        return True
    base = ctypes.c_void_p()
    handle = (ctypes.c_char * 64)()  # sizeof(hipIpcMemHandle_t)
    ok = (
        rt.hipPointerGetAttribute(
            ctypes.byref(base), _HIP_POINTER_ATTRIBUTE_RANGE_START_ADDR, ptr
        )
        == 0
        and rt.hipIpcGetMemHandle(handle, base) == 0
    )
    if not ok:
        # A failed HIP call leaves a sticky error that the next kernel launch
        # would report as its own.
        rt.hipGetLastError()
    return ok


# ROCm release at which hipIpc is reported to work on gfx1250. Below this we fall
# back to the HIP VMM transport (i.e. gfx1250 uses VMM only on ROCm < 7.14).
# NOTE: bisect this across ROCm versions on real hardware (use
# AITER_CUSTOM_AR_FORCE_IPC together with AITER_ROCM_VERSION) and update once
# confirmed.
_IPC_MIN_ROCM = (7, 14)

# gfx1250 all-reduces up to this size take the LL kernel (kLLArMaxBytes in
# custom_all_reduce_gfx1250.cuh).
_GFX1250_LL_MAX_BYTES = 4 * 1024 * 1024

# gfx1250 plain all-reduce cutoff (bytes) per world size while
# AITER_CUSTOM_AR_MAX_SIZE is unset: CudaCommunicator.all_reduce runs the custom
# kernels up to it and RCCL above it. It is about where RCCL overtakes the
# meta-buffer kernels, the LL one-shot up to 4 MiB and then the pull, MI455X,
# bf16 in a CUDA graph, us an all-reduce:
# - TP2, one tray: the one-shot is level with RCCL at 4.19 MB (16.0 vs 15.3);
#   past 4 MiB the pull takes 26.6 at 4.59 MB, RCCL 21.9.
# - TP4 and TP8: the pull is far behind RCCL past 4 MiB (10 MiB: 118 vs 38 at
#   TP4 in one tray, 316 vs 43 at TP8 across two trays).
# It never exceeds what the LL one-shot takes (ll_ar_max_bytes). Other world
# sizes, and the fused AR + RMSNorm paths, keep _car_max_size. It does not cap
# the inputs the Lamport all-reduce takes (select_lamport_ar), the two-shot
# among them. See CustomAllreduce.should_custom_plain_ar.
_GFX1250_PLAIN_AR_MAX_SIZE = {
    2: 4 * 1024 * 1024,
    4: 4 * 1024 * 1024,
    8: 4 * 1024 * 1024,
}

# Largest input the gfx1250 Lamport one-shot fused AR + RMSNorm takes, per world
# size; the Lamport all-reduce + add and all-gather share its inbox and cap.
# Above it fused_allreduce_rmsnorm keeps the LL all-reduce + RMSNorm / barrier
# fused kernel route. Timed on 4x gfx1250 (CUDA graphs, bf16, hidden 2048-8192)
# against that route: TP2 1.2-2.4x up to 16 MiB but only 1.04-1.07x at
# 28-57 MiB; TP4 1.27-1.86x up to 8 MiB, 0.95-1.2x at 14-16 MiB.
# TP6/TP8 are not measured and stay off unless the env var below sets a size.
_LAMPORT_AR_RMS_MAX_BYTES = {2: 16 * 1024 * 1024, 4: 8 * 1024 * 1024}
_LAMPORT_AR_RMS_MAX_SIZE_ENV = "AITER_CUSTOM_AR_LAMPORT_RMS_MAX_SIZE"
# gfx1250 plain all-reduce on the same Lamport inbox, per world size: a sender's
# slot of the inbox, which caps the one-shot; the two-shot takes up to
# world_size x it, 32 MiB at TP2, TP4 and TP8. Past 8 MiB at TP8 the fused
# two-shot runs more blocks than CUs and slows, but stays ahead of RCCL (MI455X,
# two trays, symm_mem, bf16: 20.8 vs 41.4 us at 8 MiB, 33.5 vs 43.2 at 10 MiB,
# 66.0 vs 96.6 at 32 MiB). The inbox is sized by the larger of this and the
# RMSNorm cap: 3 x world_size x it, plus a quarter of that for the all-gather's
# escape flags, plus world_size x it for the two-shot's all-gather, 152 MiB a
# rank at each of these. Every transport builds it.
# AITER_CUSTOM_AR_LAMPORT_RMS_MAX_SIZE overrides this cap as it does the
# RMSNorm one; 0 turns every Lamport op off.
_LAMPORT_AR_MAX_BYTES = {2: 16 * 1024 * 1024, 4: 8 * 1024 * 1024, 8: 4 * 1024 * 1024}
# The one-shot up to this many bytes per world size (and the cap), the two-shot
# above it. fp16/bf16 alike, CUDA graphs: the two cross at 9-9.5 MiB at TP2 and
# 1.25-1.375 MiB at TP4 (4x gfx1250), and past 768 KiB at TP8 across two MI455X
# trays over symm_mem, against the split two-shot (8.6 vs 10.0 us at 512 KiB,
# 9.9 vs 10.3 at 768 KiB, 11.1 vs 10.5 at 1 MiB). Unmeasured world sizes take the
# one-shot up to the cap, as the other Lamport ops do.
_LAMPORT_AR_1SHOT_MAX_BYTES = {2: 9 * 1024 * 1024, 4: 1280 * 1024, 8: 768 * 1024}
# The Lamport one-shot takes 2-byte dtypes only: fp32 takes the LL one-shot up
# to this many bytes per world size instead, and the two-shot above it. MI455X,
# CUDA graphs, us an all-reduce, LL one-shot vs two-shot: TP2 7.1 vs 7.7 at
# 512 KiB, level at 1 MiB (8.0 vs 7.9), 11.5 vs 8.0 at 1.25 MiB; TP4 level to
# 256 KiB (7.5 vs 7.3 at 16 KiB), 9.5 vs 8.5 at 384 KiB, 12.2 vs 8.9 at 1 MiB;
# TP8 across two trays 11.1 vs 9.0 at 16 KiB, 14.6 vs 10.1 at 256 KiB (the split
# two-shot, which TP8 takes there). So TP4 and TP8 take none.
# Unmeasured world sizes take the LL one-shot up to the one-shot's bound (and at
# most _GFX1250_LL_MAX_BYTES).
_LAMPORT_AR_FP32_LL_MAX_BYTES = {2: 1024 * 1024, 4: 0, 8: 0}
# The two-shot's layout per world size: split, its lanes in send / reduce /
# gather wave groups, for inputs in (lo, hi]; fused, a lane all three steps,
# elsewhere. MI455X, CUDA graphs, us, split vs fused:
# - TP2 (fp32; fp16/bf16 take the one-shot there): 10.8 vs 8.2 at 2 MiB, 11.9 vs
#   13.2 at 3 MiB, 12.2 vs 13.7 at 4 MiB, 18.0 vs 14.7 at 5 MiB.
# - TP4: 13.7 vs 11.4 at 4 MiB, 15.2 vs 16.3 at 5 MiB, 17.6 vs 19.5 at 8 MiB,
#   32.3 vs 23.7 at 12 MiB.
# - TP8, two trays over symm_mem, where a poll after its own wave's stores waits
#   a fabric round trip: fp32 9.0 vs 9.6 at 16 KiB, 10.1 vs 10.7 at 256 KiB;
#   bf16 10.5 vs 14.0 at 1 MiB, 14.4 vs 16.4 at 4 MiB, 19.5 vs 17.0 at 5 MiB.
_LAMPORT_AR_SPLIT_BYTES = {
    2: (2 * 1024 * 1024, 4 * 1024 * 1024),
    4: (4 * 1024 * 1024, 8 * 1024 * 1024),
    8: (0, 4 * 1024 * 1024),
}
# gfx1250 pushed two-shot AR + residual add + RMSNorm (ar2s_rms_gfx1250) for
# prefill-sized inputs: the largest input one launch takes (larger inputs are
# split by rows into balanced launches); it sizes the per-rank inbox to twice
# this (RS + AG). 160 MiB takes 12288 tokens of hidden 6144 in one launch:
# 246 us against 289 us in two (TP4, 4x MI455X). AITER_AR2S_RMS_MAX_SIZE
# overrides it, 0 turns the path off. The smallest input it takes is
# _AR2S_RMS_MIN_BYTES in communicator_cuda.py.
_AR2S_RMS_MAX_BYTES = {2: 160 * 1024 * 1024, 4: 160 * 1024 * 1024, 8: 160 * 1024 * 1024}
_AR2S_RMS_MAX_SIZE_ENV = "AITER_AR2S_RMS_MAX_SIZE"


def _ar2s_rms_max_bytes_env(world_size: int) -> int:
    """The ar2s per-launch cap for this world size: AITER_AR2S_RMS_MAX_SIZE, else
    the default table; 0 turns the route off (nothing is ever allocated)."""
    default = _AR2S_RMS_MAX_BYTES.get(world_size, 0)
    raw = os.environ.get(_AR2S_RMS_MAX_SIZE_ENV, "").strip()
    try:
        return int(raw) if raw else default
    except ValueError:
        return default
# gfx1250 TP4 one-shot AR + residual add + RMSNorm (+ MXFP8) for decode sizes (k5_fused_ar_rms,
# csrc/kernels/ar_k5_gfx1250.cu), hidden 6144: AITER_K5_AR=1 turns it on (off by default; every
# rank must agree). It takes the calls of up to _K5_AR_MAX_ROWS rows that the Gluon one-shot or
# the Lamport fused kernel would take, with their bits; its inbox (3 x 4 x that many rows, 37.7 MB
# a rank at 256) and counters follow the Lamport inbox in that allocation (no IPC buffer of its own). AITER_K5_AR_MAX_ROWS overrides the row cap, AITER_K5_AR_MAXIT the
# poll bound (iterations, ~0.3 us each; a timeout counts in k5_ar_errors and the result is wrong).
_K5_AR_ENV = "AITER_K5_AR"
_K5_AR_HIDDEN = 6144
_K5_AR_MAX_ROWS = int(os.environ.get("AITER_K5_AR_MAX_ROWS", "256"))
_K5_AR_MAXIT = int(os.environ.get("AITER_K5_AR_MAXIT", "20000000"))
# Each rank owns 16B packs of whole waves of 32 (kLamportWave).
_LAMPORT_AR_RMS_GRAIN = 512
# hidden must be whole waves of 16B packs and a row at most one 1024-thread
# block (kLamportRowMaxThreads), in elements of a 2-byte dtype.
_LAMPORT_AR_RMS_HIDDEN_GRAIN = 256
_LAMPORT_AR_RMS_MAX_HIDDEN = 8192


def _resolve_lamport_ar_rms_max_size(
    world_size: int, defaults: dict[int, int] = _LAMPORT_AR_RMS_MAX_BYTES
) -> int:
    """Lamport fused AR + RMSNorm size cap (bytes) for this world size, or with
    ``defaults=_LAMPORT_AR_MAX_BYTES`` plain all-reduce's.

    ``AITER_CUSTOM_AR_LAMPORT_RMS_MAX_SIZE`` overrides the measured default for
    every world size; 0 turns the path off. The value is rounded down to whole
    waves of packs. It must be the same on every rank.
    """
    default = defaults.get(world_size, 0)
    raw = os.environ.get(_LAMPORT_AR_RMS_MAX_SIZE_ENV, "").strip()
    if raw == "":
        return default
    try:
        v = int(raw)
    except ValueError:
        v = -1
    if v < 0:
        logger.warning(
            "%s=%r is not a non-negative integer; using default %d bytes.",
            _LAMPORT_AR_RMS_MAX_SIZE_ENV,
            raw,
            default,
        )
        return default
    return v // _LAMPORT_AR_RMS_GRAIN * _LAMPORT_AR_RMS_GRAIN


def _lamport_aligned(t: torch.Tensor) -> torch.Tensor:
    """t, or a copy of it at a 16B-aligned address.

    The Lamport kernels load their operands in whole 16B packs, but their gates
    may not look at addresses: a rank whose operand is unaligned would take
    another path than its peers and hang them. So such a rank copies the
    operand instead, which its peers never see. (The all-gather does the same
    in C++, into the registered pool, as that also covers an aliased input.)
    """
    return t if t.data_ptr() % 16 == 0 else t.clone()


# Max input bytes custom_all_reduce_residual fuses, per (arch, TP); None = no
# limit. Larger inputs and unlisted pairs fall back to all-reduce + add.
# Timed end to end on CUDA graphs on MI300X (gfx942) and MI355X (gfx950).
_AR_RESIDUAL_MAX_BYTES = {
    ("gfx942", 2): 10 * 1024 * 1024,
    ("gfx942", 4): 14 * 1024 * 1024,
    ("gfx942", 6): None,
    ("gfx942", 8): None,
    ("gfx950", 2): None,
    ("gfx950", 4): None,
    # The fallback, plain all-reduce, faults at TP6 below 80 KiB, on main too.
    ("gfx950", 6): None,
    ("gfx950", 8): None,
}


# On the gfx9 archs in _LAMPORT_GFX, all_reduce takes the lamport one-shot /
# two-shot kernels for the sizes in CustomAllreduce::lamportKernel unless this
# is set; every rank must match. Read only there: gfx1250 has no lamport path
# and ignores it.
_DISABLE_LAMPORT_ENV = "AITER_CUSTOM_AR_DISABLE_LAMPORT"
# Archs the lamport kernels run on (wave64, uncached inboxes + nontemporal ops).
_LAMPORT_GFX = ("gfx942", "gfx950")


@functools.cache
def _runtime_gfx() -> str | None:
    """The live GPU arch, or None if unknown (never fused)."""
    try:
        return get_gfx_runtime()
    except (KeyError, RuntimeError):
        return None


# Per-op size cutoffs (bytes). Each collective runs on the custom kernels for
# inputs at or below its cutoff and falls back to RCCL above it; 0 turns that op
# off. The three are independent: an unset one takes its own default, never
# another op's value.
#
#   AITER_CUSTOM_AR_MAX_SIZE  all-reduce input bytes.       Default 64 MiB.
#   AITER_CUSTOM_AG_MAX_SIZE  all-gather per-rank input.    Default
#                             max_size / (2 * world_size), i.e. 128 MiB at
#                             world_size 4 with the default 1 GiB max_size.
#   AITER_CUSTOM_RS_MAX_SIZE  reduce-scatter input bytes.   Default 64 MiB;
#                             256 MiB for a first-dim split on gfx950.
#
# All three ops stage their input in the registered input pool on the copy-in
# path, so none can exceed the pool. How that pool is sized depends on the arch
# (see _resolve_custom_sizes):
#
#   gfx1250: the pool grows to max(max_size, the cutoffs set in the env),
#            rounded up to 2 MiB. Its kernels are 1-stage with no tmp region,
#            so the cost is exactly the pool, once per rank. The cutoffs are
#            first capped at what the kernels can index with int32 (see
#            _gfx1250_kernel_caps), so the pool never grows for a size no
#            kernel takes.
#   gfx9:    the pool stays at max_size (1 GiB by default) whatever the env
#            says. The old-arch meta buffer also carries a 2 * max_size tmp
#            region (see _init_ipc), so a pool of N would cost about 3N per
#            rank (16 GiB -> ~48 GiB). A cutoff above what the pool holds is
#            capped there, and inputs above the cap fall back to RCCL.
_DEFAULT_CAR_MAX_SIZE = 8192 * 8192
_DEFAULT_CRS_MAX_SIZE = 8192 * 8192
# First-dim split on gfx950. Timed on MI355X, bf16, up to 256 MiB: the eager
# copy-in path is ahead of RCCL at TP2 / TP4 and level with it at TP8 from
# 192 MiB up; a registered input is ahead at every world size.
_GFX950_CRS_FIRST_DIM_MAX_SIZE = 4 * 8192 * 8192
_CAR_MAX_SIZE_ENV = "AITER_CUSTOM_AR_MAX_SIZE"
_CAG_MAX_SIZE_ENV = "AITER_CUSTOM_AG_MAX_SIZE"
_CRS_MAX_SIZE_ENV = "AITER_CUSTOM_RS_MAX_SIZE"

# gfx1250 rounds a pool grown from the env up to this, the coarse-grained
# allocation granularity (see _init_ipc). VMMBuffer rounds to its own
# granularity on top.
_POOL_ALIGN = 2 * 1024 * 1024

_INT32_MAX = (1 << 31) - 1


def _gfx1250_kernel_caps(world_size: int) -> tuple[int, int, int]:
    """Largest AR / AG / RS input (bytes) the gfx1250 kernels can index.

    They index with int32, and these caps are the C++ checks restated in
    bytes. Keep them in sync with custom_all_reduce_gfx1250.cuh, or the size
    gates admit inputs the kernels then reject with an exception instead of
    falling back to RCCL.

    * AG: allgather_packs counts the output in 16-byte packs, so the output
      can be up to 16 * INT32_MAX bytes whatever the dtype. Per rank that is
      16 * (INT32_MAX // world_size).
    * AR / RS: allreduce() and reduce_scatter() take the element count as
      int, and the kernels' index arithmetic stays within it. 2 bytes is the
      narrowest dtype they take (fp16 / bf16), so 2 * INT32_MAX bytes keeps
      the element count in range for every dtype.
    """
    ar_rs = 2 * _INT32_MAX
    return ar_rs, 16 * (_INT32_MAX // world_size), ar_rs


# Custom-AR lower size bound (bytes), all-reduce only. Inputs at or below this
# run on RCCL instead of the custom kernels; only inputs strictly above it are
# routed to custom AR. Default 0 (no lower bound) — unchanged behavior. Together
# with _CAR_MAX_SIZE_ENV this forms the (min, max] window in which custom AR
# runs. All-gather and reduce-scatter ignore it.
_DEFAULT_CAR_MIN_SIZE = 0

# Env var to override the custom-AR lower size bound (in bytes). See
# _resolve_car_min_size for the semantics.
_CAR_MIN_SIZE_ENV = "AITER_CUSTOM_AR_MIN_SIZE"


def _read_size_env(name: str, default: int) -> tuple[int, bool]:
    """Read a byte count from env var *name*.

    Returns ``(value, from_env)``. Unset or empty gives ``(default, False)``. A
    value that is not an integer, or is negative, warns and also gives
    ``(default, False)``.
    """
    raw = os.environ.get(name, "").strip()
    if raw == "":
        return default, False
    try:
        v = int(raw)
    except ValueError:
        logger.warning(
            "%s=%r is not an integer; using default %d bytes.", name, raw, default
        )
        return default, False
    if v < 0:
        logger.warning("%s=%d is negative; using default %d bytes.", name, v, default)
        return default, False
    return v, True


class _CustomSizes(NamedTuple):
    """Pool size and per-op cutoffs (bytes) resolved by _resolve_custom_sizes."""

    pool: int
    ar: int
    ar_prefill: int
    ag: int
    rs: int
    # Whether AITER_CUSTOM_AR_MAX_SIZE set ar.
    ar_set: bool = False
    # RS cutoff for a first-dim split; rs unless the arch has its own default.
    rs_first_dim: int = 0


def _resolve_custom_sizes(
    is_gfx1250: bool, world_size: int, max_size: int, gfx: str | None = None
) -> _CustomSizes:
    """Resolve the input-pool size and the AR / AG / RS cutoffs from the env.

    ``max_size`` is the constructor's pool size. On gfx1250 it is the floor
    that the env can only raise; on gfx9 it is the pool size, period. See the
    comment above _DEFAULT_CAR_MAX_SIZE for the env vars and the reasoning.

    Every cutoff is capped at what the pool can hold. On gfx1250 each is
    first capped at what its kernel can index (_gfx1250_kernel_caps), before
    the pool is sized from them. The AR prefill cutoff is capped further on
    gfx9, whose 2-stage write mode needs the 2x tmp region, to half the pool,
    as before. gfx1250 has no tmp region and no such cap.
    """
    ar, ar_set = _read_size_env(_CAR_MAX_SIZE_ENV, _DEFAULT_CAR_MAX_SIZE)
    ag, ag_set = _read_size_env(_CAG_MAX_SIZE_ENV, max_size // (2 * world_size))
    rs, rs_set = _read_size_env(_CRS_MAX_SIZE_ENV, _DEFAULT_CRS_MAX_SIZE)
    requested = [
        (name, v)
        for name, v, is_set in (
            (_CAR_MAX_SIZE_ENV, ar, ar_set),
            (_CAG_MAX_SIZE_ENV, ag, ag_set),
            (_CRS_MAX_SIZE_ENV, rs, rs_set),
        )
        if is_set
    ]

    pool = max_size
    if is_gfx1250:
        ar_cap, ag_cap, rs_cap = _gfx1250_kernel_caps(world_size)
        caps = {
            _CAR_MAX_SIZE_ENV: ar_cap,
            _CAG_MAX_SIZE_ENV: ag_cap,
            _CRS_MAX_SIZE_ENV: rs_cap,
        }
        for name, v in requested:
            if v > caps[name]:
                logger.warning(
                    "%s=%d is more than the gfx1250 kernels can index with "
                    "int32 at world_size %d; capped at %d bytes. Inputs above "
                    "it fall back to RCCL.",
                    name,
                    v,
                    world_size,
                    caps[name],
                )
        ar, ag, rs = min(ar, ar_cap), min(ag, ag_cap), min(rs, rs_cap)
        requested = [(name, min(v, caps[name])) for name, v in requested]
        # Grow only for the cutoffs that were set, so with none set the pool
        # stays exactly max_size.
        want = max((v for _, v in requested), default=0)
        if want > pool:
            pool = (want + _POOL_ALIGN - 1) // _POOL_ALIGN * _POOL_ALIGN
    else:
        for name, v in requested:
            if v > pool:
                logger.warning(
                    "%s=%d exceeds the %d-byte custom allreduce pool, which is "
                    "not grown on this arch (its 2x tmp region would cost "
                    "about 3x the pool per rank). Inputs above %d bytes fall "
                    "back to RCCL.",
                    name,
                    v,
                    pool,
                    pool,
                )

    ar = min(ar, pool)
    ag = min(ag, pool)
    rs = min(rs, pool)
    ar_prefill = ar if is_gfx1250 else min(ar, pool // 2)
    for name, v in requested:
        if v == 0:
            logger.info("%s=0: that op always falls back to RCCL.", name)
    rs_first_dim = rs
    if gfx == "gfx950" and not rs_set:
        rs_first_dim = min(_GFX950_CRS_FIRST_DIM_MAX_SIZE, pool)
    return _CustomSizes(pool, ar, ar_prefill, ag, rs, ar_set, rs_first_dim)


def _resolve_plain_ar_max_size(
    is_gfx1250: bool,
    world_size: int,
    sizes: _CustomSizes,
    ll_ar_max_bytes: Callable[[int], int] | None,
) -> int:
    """Cutoff (bytes) for plain all-reduce, i.e. CudaCommunicator.all_reduce.

    ``sizes.ar``, except on gfx1250 at a world size listed in
    _GFX1250_PLAIN_AR_MAX_SIZE with AITER_CUSTOM_AR_MAX_SIZE unset. There it is
    the listed size, capped at ``ll_ar_max_bytes(world_size)``, the largest
    input the LL one-shot takes. Nothing here depends on the rank, so every rank
    takes the same path.
    """
    default = _GFX1250_PLAIN_AR_MAX_SIZE.get(world_size)
    if not is_gfx1250 or sizes.ar_set or default is None:
        return sizes.ar
    return min(sizes.ar, default, ll_ar_max_bytes(world_size))


def _resolve_car_min_size() -> int:
    """Resolve the custom-AR lower size bound (bytes) from
    ``AITER_CUSTOM_AR_MIN_SIZE``.

    Semantics:
      * unset / empty / unparsable -> default (0), i.e. no lower bound.
      * negative                   -> default (0).
      * v >= 0                     -> v: inputs at or below v bytes fall back to
                                      RCCL; only inputs above v run on custom AR.

    Bounds are combined in ``_fits_custom_ar_size`` as a (min, max] window; if
    the resolved min is >= the max cutoff, no size fits and everything falls
    back to RCCL.
    """
    raw = os.environ.get(_CAR_MIN_SIZE_ENV, "").strip()
    if raw == "":
        return _DEFAULT_CAR_MIN_SIZE
    try:
        v = int(raw)
    except ValueError:
        logger.warning(
            "%s=%r is not an integer; using default %d bytes.",
            _CAR_MIN_SIZE_ENV,
            raw,
            _DEFAULT_CAR_MIN_SIZE,
        )
        return _DEFAULT_CAR_MIN_SIZE
    if v < 0:
        logger.warning(
            "%s=%d is negative; using default %d bytes.",
            _CAR_MIN_SIZE_ENV,
            v,
            _DEFAULT_CAR_MIN_SIZE,
        )
        return _DEFAULT_CAR_MIN_SIZE
    if v > 0:
        logger.info(
            "Custom allreduce lower size bound set to %d bytes via %s; "
            "inputs at or below this fall back to RCCL.",
            v,
            _CAR_MIN_SIZE_ENV,
        )
    return v


def _should_use_vmm(is_gfx1250: bool) -> bool:
    """Decide the cross-device buffer transport for gfx1250.

    VMM (fd-based) is used on gfx1250 only while hipIpc is unusable — i.e. on
    ROCm older than ``_IPC_MIN_ROCM`` (or when the version can't be determined).
    On old archs hipIpc always works, so VMM is never used there.
    """
    if not is_gfx1250:
        return False
    if env_flag("AITER_CUSTOM_AR_FORCE_IPC"):
        return False
    if env_flag("AITER_CUSTOM_AR_FORCE_VMM"):
        return True
    v = get_rocm_version()
    if v is None:
        # Unknown version — keep the conservative VMM path (prior behavior).
        logger.warning(
            "Custom allreduce: ROCm version undetectable on gfx1250; "
            "using VMM transport. Set AITER_CUSTOM_AR_FORCE_IPC=1 to override."
        )
        return True
    use_vmm = v[:2] < _IPC_MIN_ROCM
    logger.info(
        "Custom allreduce gfx1250 transport: %s (ROCm %s, IPC threshold %s)",
        "VMM" if use_vmm else "IPC",
        v,
        _IPC_MIN_ROCM,
    )
    return use_vmm


# Env var to request the torch.symm_mem transport (mori backend) instead of
# IPC/VMM. Only a request: the probe can still turn it down.
_USE_SYMM_MEM_ENV = "AITER_CUSTOM_AR_USE_SYMM_MEM"

_is_gfx1250 = _detect_gfx1250()
_use_vmm = _should_use_vmm(_is_gfx1250)
# gfx1250 only. symm_mem gives out raw peer pointers, and init_custom_ar_gfx1250
# is the only op taking a pointer list — the old-arch ops want IPC handles plus
# offsets. symm_mem itself is not arch-specific.
_use_symm_mem = env_flag(_USE_SYMM_MEM_ENV) and _is_gfx1250

try:
    if _is_gfx1250:
        ops.meta_size_gfx1250()
    else:
        ops.meta_size()
    custom_ar = True
except Exception as e:  # noqa: BLE001
    # For CPUs
    custom_ar = False
    logger.warning(f"Custom allreduce is disabled: {e}")


def is_weak_contiguous(inp: torch.Tensor):
    # The custom kernels flatten tensors and do not consume stride metadata.
    # Merely occupying a contiguous storage span is not enough: a transpose of
    # a full allocation has that property but a different logical element
    # order. PyTorch's predicate still accepts contiguous views with a storage
    # offset, which is the useful "weak" case this helper historically covered.
    return inp.is_contiguous()


def can_pack_2d_last_dim_slice(inp: torch.Tensor) -> bool:
    """Mirror the C++ eager-mode packable-layout check.

    The registered-buffer pack path only supports 2-D last-dim slices where
    each row is dense but rows may have extra pitch. Keep this predicate in
    sync with ``_can_pack_2d_last_dim_slice`` in
    ``csrc/kernels/custom_all_reduce.cu`` so Python only routes layouts that
    the C++ copy helper can materialize safely.
    """
    if inp.dim() != 2:
        return False
    n = inp.size(-1)
    return inp.stride(-1) == 1 and inp.stride(0) >= n and not inp.is_contiguous()


# Wavefront width on AMD CDNA / gfx94x / gfx950. ``__shfl_xor`` in the
# fused per-group FP8 quant epilogue is scoped to a single wavefront, so
# ``threads_per_group = group_size / PACK_SIZE`` must fit inside it.
_AITER_AR_WAVEFRONT_SIZE = 64


def _validate_per_group_size(group_size: int, element_size: int, n: int) -> None:
    """Validate ``group_size`` for the fused AR + RMSNorm + per-group FP8
    quant kernel. Mirrors the C++ host dispatcher checks in
    ``dispatchFusedAllReduceRMSNormQuantPerGroup`` so callers fail fast
    with a clear Python-level ``ValueError`` (rather than a generic
    ``RuntimeError`` from the extension, which aborts CUDA-graph capture
    asynchronously).

    The fused epilogue imposes five constraints on ``group_size``:

    (a) ``group_size > 0``
    (b) ``group_size % PACK_SIZE == 0`` with ``PACK_SIZE = 16 // element_size``
        (each thread owns a full 16-byte pack, so a group must be made of
        whole packs).
    (c) ``threads_per_group = group_size / PACK_SIZE`` must be a power of two
        (butterfly ``__shfl_xor`` reduction strides ``{tpg/2, tpg/4, ..., 1}``).
    (d) ``threads_per_group`` must fit inside a wavefront
        (``<= 64`` on AMD CDNA); cross-warp shuffles do not exist on HIP.
    (e) ``n % group_size == 0`` so ``num_groups = n / group_size`` is an
        integer.
    """
    if not isinstance(group_size, int):
        raise TypeError(
            f"per-group quant group_size must be int, got {type(group_size).__name__}"
        )
    if group_size <= 0:
        raise ValueError(
            f"per-group quant requires group_size > 0, got group_size={group_size}"
        )
    if element_size <= 0 or 16 % element_size != 0:
        raise ValueError(
            "per-group quant requires an element_size that divides 16 "
            f"(bf16/fp16: 2), got element_size={element_size}"
        )
    pack_size = 16 // element_size
    if group_size % pack_size != 0:
        raise ValueError(
            f"per-group quant requires group_size divisible by PACK_SIZE="
            f"{pack_size} (16 // element_size), got group_size={group_size}"
        )
    threads_per_group = group_size // pack_size
    if threads_per_group & (threads_per_group - 1) != 0:
        raise ValueError(
            "per-group quant requires group_size/PACK_SIZE to be a power of "
            "two (butterfly __shfl_xor reduction), got "
            f"group_size={group_size} PACK_SIZE={pack_size} "
            f"threads_per_group={threads_per_group}"
        )
    if threads_per_group > _AITER_AR_WAVEFRONT_SIZE:
        raise ValueError(
            "per-group quant requires group_size/PACK_SIZE <= wavefront size "
            f"({_AITER_AR_WAVEFRONT_SIZE}), got group_size={group_size} "
            f"PACK_SIZE={pack_size} threads_per_group={threads_per_group}"
        )
    if n % group_size != 0:
        raise ValueError(
            f"per-group quant requires n divisible by group_size, "
            f"got n={n} group_size={group_size}"
        )


def _validate_mxfp4_hidden_dim(n: int, element_size: int) -> None:
    """Validate hidden-dim constraints for the fused AR+RMSNorm+MXFP4 epilogue."""
    if element_size <= 0 or 16 % element_size != 0:
        raise ValueError(
            "MXFP4 fused quant requires an element_size that divides 16 "
            f"(bf16/fp16: 2), got element_size={element_size}"
        )
    if n <= 0:
        raise ValueError(f"MXFP4 fused quant requires hidden_dim n > 0, got n={n}")
    pack_size = 16 // element_size
    if n % 32 != 0:
        raise ValueError(f"MXFP4 fused quant requires n divisible by 32, got n={n}")
    if n % pack_size != 0:
        raise ValueError(
            f"MXFP4 fused quant requires n divisible by PACK_SIZE={pack_size}, got n={n}"
        )


class IPCBuffer:
    """A single IPC-accessible device buffer.

    Pure data container — owns a pre-allocated GPU allocation with a fixed
    device address.  All IPC handle / broadcast / registration logic lives
    in IPCBufferPool.

    Three allocation modes:
      * uncached=True: raw device memory via hipExtMallocWithFlags with
        hipDeviceMallocUncached, bypassing the cache. Suitable for cross-GPU
        synchronization metadata and signal buffers.
      * raw_cached=True: raw *cached* device memory via a plain hipMalloc. Like
        uncached it is a raw allocation (no torch tensor view), but it keeps the
        cache. Used for the IPC input pool, which must be exportable via
        hipIpcGetMemHandle even under PyTorch expandable segments — where
        torch.empty pointers live in a hipMallocAsync pool and cannot be
        exported (see issue #4174).
      * neither (default): PyTorch's caching allocator (torch.empty).
    """

    def __init__(
        self,
        size: int,
        device: torch.device,
        uncached: bool = False,
        raw_cached: bool = False,
        alloc_fn=None,
        free_fn=None,
    ):
        self._size = size
        self._uncached = uncached
        self._raw_cached = raw_cached
        self._free_fn = free_fn or ops.free_meta_buffer
        if uncached:
            self._buffer = None
            _alloc = alloc_fn or ops.allocate_meta_buffer
            self._raw_ptr = _alloc(size)
        elif raw_cached:
            self._buffer = None
            _alloc = alloc_fn or ops.allocate_data_buffer
            self._raw_ptr = _alloc(size)
        else:
            self._buffer = torch.empty(size, dtype=torch.uint8, device=device)
            self._raw_ptr = self._buffer.data_ptr()

    @property
    def data_ptr(self) -> int:
        return self._raw_ptr

    @property
    def tensor(self) -> torch.Tensor:
        if self._buffer is None:
            raise RuntimeError(
                "Uncached IPCBuffer has no backing tensor; use .data_ptr"
            )
        return self._buffer

    @property
    def max_size(self) -> int:
        return self._size

    @property
    def uncached(self) -> bool:
        return self._uncached

    def close(self):
        if (self._uncached or self._raw_cached) and self._raw_ptr:
            self._free_fn(self._raw_ptr)
            self._raw_ptr = 0
        # Drop the torch.empty backing (default pool) so the caching allocator
        # can reclaim it without waiting for GC of this object.
        self._buffer = None

    def __del__(self):
        self.close()


class IPCBufferPool:
    """Manages a collection of named IPCBuffers and provides IPC broadcast
    infrastructure for cross-GPU communication.

    Buffers are stored in an internal dict and accessed by string key.

    Two sets of operations:

    Eager mode (named internal buffers):
        create(key, size) allocates a buffer and stores it under *key*.
        get_ipc_meta(key) broadcasts IPC handles for that buffer.

    Graph mode (arbitrary external tensors):
        get_external_ipc_meta(tensor) broadcasts IPC handles for any tensor.
        flush_graph_buffers(ar_ptr) batch-registers addresses that the C++
        backend collected during CUDA graph capture.
    """

    _pool_seq: int = 0

    def __init__(
        self,
        device: torch.device,
        group: ProcessGroup,
        ipc_handle_fn=None,
        graph_count_fn=None,
        graph_ipc_meta_fn=None,
        graph_register_fn=None,
        alloc_fn=None,
        free_fn=None,
    ):
        self._device = device
        self._group = group
        self._rank = dist.get_rank(group=group)
        self._world_size = dist.get_world_size(group=group)
        self._buffers: dict[str, IPCBuffer] = {}
        self._ipc_handle_fn = ipc_handle_fn or ops.get_meta_buffer_ipc_handle
        self._graph_count_fn = graph_count_fn or ops.get_graph_buffer_count
        self._graph_ipc_meta_fn = graph_ipc_meta_fn or ops.get_graph_buffer_ipc_meta
        self._graph_register_fn = graph_register_fn or ops.register_graph_buffers
        self._alloc_fn = alloc_fn or ops.allocate_meta_buffer
        self._data_alloc_fn = ops.allocate_data_buffer
        self._free_fn = free_fn or ops.free_meta_buffer

        self._store = dist.distributed_c10d._get_default_store()
        self._assert_backend_free_store(self._store)

        ranks_tag = "_".join(map(str, sorted(dist.get_process_group_ranks(group))))
        self._store_key_prefix = f"aiter_ipc/p{IPCBufferPool._pool_seq}/g{ranks_tag}"
        IPCBufferPool._pool_seq += 1
        self._ipc_seq = 0
        self._peer_bases: list[int] = []  # mapped by open_peer_buffers

    @staticmethod
    def _assert_backend_free_store(store) -> None:
        """Verify the store is a plain KV store (TCPStore or FileStore), free
        from any collective communication backend (RCCL / gloo / MPI)."""
        s = store
        while isinstance(s, dist.PrefixStore):
            s = s.underlying_store
        assert isinstance(s, (dist.TCPStore, dist.FileStore)), (
            f"IPC metadata exchange requires a TCPStore or FileStore KV store "
            f"(tcp:// or file:// init method), got {type(s).__name__}. "
            f"This ensures the exchange is backend-free — no RCCL, "
            f"gloo, or MPI collective is involved."
        )

    # ---- Buffer lifecycle ----

    def create(
        self, key: str, size: int, uncached: bool = False, raw_cached: bool = False
    ) -> IPCBuffer:
        """Allocate a new IPCBuffer and store it under *key*.

        Args:
            key: unique name for this buffer in the pool.
            size: buffer size in bytes.
            uncached: if True, allocate raw uncached device memory
                      (hipDeviceMallocUncached).
            raw_cached: if True, allocate raw cached device memory (hipMalloc),
                      IPC-exportable under expandable segments. Mutually
                      exclusive with uncached.
            (if neither is set, allocate via torch.empty).
        """
        if key in self._buffers:
            raise KeyError(f"IPCBuffer '{key}' already exists in the pool")
        assert not (uncached and raw_cached), "uncached and raw_cached are exclusive"
        buf = IPCBuffer(
            size,
            self._device,
            uncached=uncached,
            raw_cached=raw_cached,
            alloc_fn=self._data_alloc_fn if raw_cached else self._alloc_fn,
            free_fn=self._free_fn,
        )
        self._buffers[key] = buf
        return buf

    def close(self):
        """Free all buffers this pool owns (meta + input)."""
        for buf in self._buffers.values():
            buf.close()
        self._buffers = {}

    def __getitem__(self, key: str) -> IPCBuffer:
        return self._buffers[key]

    def __contains__(self, key: str) -> bool:
        return key in self._buffers

    # ---- Eager mode: named buffer IPC meta ----

    def get_ipc_meta(self, key: str) -> tuple[list, list]:
        """Broadcast IPC handles for the named buffer across all ranks."""
        buf = self._buffers[key]
        return self._broadcast_ipc(buf.data_ptr)

    def open_peer_buffers(self, key: str) -> list[int]:
        """Map the named buffer of every rank into this process.

        Returns the address of the buffer of each rank, by rank: this rank's own
        buffer, and the peers' buffers mapped with hipIpcOpenMemHandle. All ranks
        must call it. close_peer_buffers unmaps the peers' buffers.
        """
        handles, offsets = self.get_ipc_meta(key)
        rt = _loaded_hip_runtime()
        ptrs = []
        for rank, (handle, offset) in enumerate(zip(handles, offsets)):
            if rank == self._rank:
                ptrs.append(self._buffers[key].data_ptr)
                continue
            h = _HipIpcMemHandle.from_buffer_copy(handle.numpy().tobytes())
            base = ctypes.c_void_p()
            # 1 is hipIpcMemLazyEnablePeerAccess.
            err = rt.hipIpcOpenMemHandle(ctypes.byref(base), h, 1)
            if err != 0:
                raise RuntimeError(f"hipIpcOpenMemHandle of rank {rank} failed: {err}")
            self._peer_bases.append(base.value)
            ptrs.append(base.value + offset)
        return ptrs

    def close_peer_buffers(self):
        """Unmap the peers' buffers that open_peer_buffers mapped."""
        rt = _loaded_hip_runtime()
        for base in self._peer_bases:
            err = rt.hipIpcCloseMemHandle(ctypes.c_void_p(base))
            if err != 0:
                raise RuntimeError(f"hipIpcCloseMemHandle failed: {err}")
        self._peer_bases = []

    # ---- Graph mode: external buffer IPC meta ----

    def get_external_ipc_meta(self, tensor: torch.Tensor) -> tuple[list, list]:
        """Broadcast IPC handles for an arbitrary external tensor."""
        return self._broadcast_ipc(tensor.data_ptr())

    def flush_graph_buffers(self, ar_ptr):
        """Batch-register buffer addresses collected during CUDA graph capture.

        During graph capture the C++ backend records addresses of buffers that
        are not yet IPC-registered.  After capture ends this method exchanges
        their IPC handles across all ranks and completes registration.
        """
        count = self._graph_count_fn(ar_ptr)
        counts = self.all_gather_object(count)
        if any(c != count for c in counts):
            raise RuntimeError(
                "custom allreduce: ranks recorded different numbers of CUDA "
                f"graph buffers during capture (per rank: {counts}). They are "
                "registered by position, so every rank must capture the same "
                "collectives in the same order."
            )
        if count == 0:
            return
        handle_sz = 64  # sizeof(hipIpcMemHandle_t)
        # Host memory regardless of torch's default device: the C side writes
        # these through plain pointers, and a GPU tensor pickled to a peer is
        # rebuilt there on this rank's GPU, opening a HIP context on it.
        handle = torch.empty(count * handle_sz, dtype=torch.uint8, device="cpu")
        offset = torch.empty(count, dtype=torch.int64, device="cpu")
        self._graph_ipc_meta_fn(ar_ptr, handle.data_ptr(), offset.data_ptr())
        handles, offsets = self._gather_ipc_meta((handle, offset))
        logger.info("Registering %d cuda graph addresses", count)
        self._graph_register_fn(
            ar_ptr,
            [h.data_ptr() for h in handles],
            [o.data_ptr() for o in offsets],
        )

    # ---- Private IPC primitives ----

    def _broadcast_ipc(self, data_ptr: int) -> tuple[list, list]:
        """Get IPC handle + offset for *data_ptr* and broadcast across ranks.

        The handle covers the whole allocation containing *data_ptr*, so the
        buffer's offset within it travels alongside; see _ipc_base_ptr.
        """
        base_ptr = _ipc_base_ptr(data_ptr)
        # sizeof(hipIpcMemHandle_t); host memory, as in flush_graph_buffers
        handle = torch.empty(64, dtype=torch.uint8, device="cpu")
        self._ipc_handle_fn(base_ptr, handle.data_ptr())
        return self._gather_ipc_meta((handle, data_ptr - base_ptr))

    def all_gather_object(self, obj) -> list:
        """Gather a picklable *obj* from every rank via the default KV store.

        Each rank writes its serialised *obj* under a unique key, then reads
        every other rank's.  ``store.get()`` blocks until the key is
        available, providing natural barrier semantics without involving any
        collective communication backend.
        """
        seq = self._ipc_seq
        self._ipc_seq += 1
        prefix = f"{self._store_key_prefix}/{seq}"

        self._store.set(f"{prefix}/r{self._rank}", pickle.dumps(obj))
        return [
            pickle.loads(self._store.get(f"{prefix}/r{r}"))
            for r in range(self._world_size)
        ]

    def _gather_ipc_meta(self, shard_data) -> tuple[list, list]:
        """Exchange IPC metadata (handle + offset) across all ranks."""
        handles = []
        offsets = []
        for h, o in self.all_gather_object(shard_data):
            handles.append(h)
            offsets.append(o)
        return handles, offsets


class _GFX1250BufferProxy:
    """Minimal proxy that exposes pool-like access for gfx1250's VMM-based
    buffers so the rest of CustomAllreduce can use self._pool["meta"] etc."""

    def __init__(self, vmm_meta, vmm_input, ca):
        self._meta = vmm_meta
        self._input = vmm_input
        self._ca = ca

    class _Entry:
        def __init__(self, vmm_buf):
            self._buf = vmm_buf

        @property
        def data_ptr(self):
            return self._buf.data_ptr

        @property
        def max_size(self):
            return self._buf.alloc_size

    def __getitem__(self, key):
        if key == "meta":
            return self._Entry(self._meta)
        elif key == "input":
            return self._Entry(self._input)
        raise KeyError(key)

    def flush_graph_buffers(self, ar_ptr):
        # The VMM transport cannot export captured buffers, so __init__ keeps
        # it on the copy-in path and nothing is recorded; warn if anything was.
        count = self._ca._ops_get_graph_buffer_count(ar_ptr)
        if count > 0:
            logger.warning(
                "gfx1250: CUDA graph buffer registration not yet "
                "supported (%d buffers skipped)",
                count,
            )

    def get_external_ipc_meta(self, tensor):
        """Exchange a tensor's pointer across ranks using VMM."""
        import torch.distributed as dist

        from .vmm_allocator import VMMBuffer, load_hip_runtime, vmm_exchange

        ca = self._ca
        store = dist.distributed_c10d._get_default_store()
        ranks_tag = "_".join(map(str, sorted(dist.get_process_group_ranks(ca.group))))
        all_device_ids = list(range(ca.world_size))
        vmm_buf = VMMBuffer(tensor.numel() * tensor.element_size(), ca.device.index)
        # Copy tensor data into VMM buffer
        import ctypes

        _hip = load_hip_runtime()
        _hip.hipMemcpyAsync(
            ctypes.c_void_p(vmm_buf.data_ptr),
            ctypes.c_void_p(tensor.data_ptr()),
            tensor.numel() * tensor.element_size(),
            4,
            ctypes.c_void_p(0),  # hipMemcpyDeviceToDevice
        )
        _hip.hipDeviceSynchronize()
        ptrs, imports = vmm_exchange(
            ca.rank,
            ca.world_size,
            f"ext_{id(self)}_{tensor.data_ptr()}",
            vmm_buf,
            store,
            ranks_tag,
            all_device_ids,
        )
        if not hasattr(ca, "_vmm_ext_imports"):
            ca._vmm_ext_imports = []
        ca._vmm_ext_imports.extend(imports)
        ca._vmm_ext_imports.append(vmm_buf)
        return ptrs


class _SymmMemBufferProxy:
    """Pool-like access for torch.symm_mem buffers, so the rest of
    CustomAllreduce can use self._pool["meta"] etc.

    Not a subclass of _GFX1250BufferProxy on purpose. The two look alike today,
    but they own their buffers differently, and inheriting would hand this one
    whatever the VMM path grows next.
    """

    class _Entry:
        def __init__(self, tensor):
            self._tensor = tensor

        @property
        def tensor(self):
            return self._tensor

        @property
        def data_ptr(self):
            return self._tensor.data_ptr()

        @property
        def max_size(self):
            return self._tensor.numel() * self._tensor.element_size()

    def __init__(self, meta_tensor, input_tensor, handles, ca):
        self._meta = meta_tensor
        self._input = input_tensor
        # Nothing reads these after init. They are kept so the peer mappings
        # stay valid while the kernel uses the buffers: whether dropping a
        # handle unmaps its peers is up to the backend.
        self._hdls = handles
        self._ca = ca
        # Further buffers and their handles (the Lamport inbox), the same way.
        self._kept = []

    def keep(self, tensor, handle):
        self._kept.append((tensor, handle))

    def __getitem__(self, key):
        if key == "meta":
            return self._Entry(self._meta)
        elif key == "input":
            return self._Entry(self._input)
        raise KeyError(key)

    def flush_graph_buffers(self, ar_ptr):
        count = self._ca._ops_get_graph_buffer_count(ar_ptr)
        if count > 0:
            logger.warning(
                "symm_mem: CUDA graph buffer registration not yet "
                "supported (%d buffers skipped)",
                count,
            )

    def close(self):
        # torch has no free API: mori frees a buffer on the last reference to
        # its tensor, and deregisters the window on the last one to its handle.
        # This proxy holds the only ones. Dropping _ca also breaks the cycle.
        self._meta = self._input = self._hdls = self._ca = None
        self._kept = []

    def get_external_ipc_meta(self, tensor):
        """Unsupported on this transport.

        The tensor is outside the symmetric heap, so peers could only get a
        copy of it made at registration time. The kernel re-reads peer pointers
        every round, so each rank would reduce its own live data against
        everyone else's stale copy: wrong results, no error.
        """
        raise NotImplementedError(
            "get_external_ipc_meta is not supported on the torch.symm_mem "
            "transport: sharing an external tensor needs a registration-time "
            "copy, which would make peers reduce stale data. "
            "register_input_buffer/register_output_buffer skip it."
        )


class CustomAllreduce:
    defers_capture_registration = True

    _SUPPORTED_WORLD_SIZES: ClassVar[list[Any]] = [2, 4, 6, 8]
    # gfx1250 allgather also runs at 16/32/64 (multi-node symm_mem); all-reduce
    # stays within _SUPPORTED_WORLD_SIZES.
    _SUPPORTED_WORLD_SIZES_GFX1250: ClassVar[list[Any]] = [2, 4, 6, 8, 16, 32, 64]

    def _meta_size(self) -> int:
        """Bytes of shared meta buffer this group needs.

        gfx1250 sizes its LL scratch by world_size (2 banks x world_size
        slots), so its op takes an argument. The old-arch one does not.
        """
        if self._is_gfx1250:
            return self._ops_meta_size(self.world_size)
        return self._ops_meta_size()

    def _select_ops(self):
        """Select the ops backend.

        Two orthogonal dimensions:
          * kernel — gfx1250 vs old, keyed on ``self._is_gfx1250`` (arch).
            Covers meta_size / all_reduce / all_gather / reduce_scatter / dispose
            and the graph-ptr helpers.
          * transport — how peer pointers are shared, keyed on ``self._use_vmm``.
            Covers init_custom_ar and register_input/output_buffer, whose
            argument shape differs (VMM: raw ptr list; IPC: handles + offsets).

        gfx1250 supports both transports: VMM (ptr-list ops) on old ROCm, and
        IPC (the ``*_gfx1250_ipc`` ops, same handle+offset signature as the
        old-arch ops) on ROCm >= 7.15.
        """
        if self._is_gfx1250:
            # kernel ops (arch)
            self._ops_meta_size = ops.meta_size_gfx1250
            self._ops_all_reduce = ops.all_reduce_gfx1250
            self._ops_all_reduce_add = None
            self._ops_all_reduce_residual = None
            self._ops_all_reduce_one_shot = None
            self._ops_all_gather = ops.all_gather_gfx1250
            self._ops_all_gather_lastdim_add = None
            self._ops_reduce_scatter = ops.reduce_scatter_gfx1250
            self._ops_dcp_merge = ops.dcp_merge_gfx1250
            self._ops_fused_ar_rms = ops.fused_allreduce_rmsnorm_gfx1250
            self._ops_fused_ar_rms_quant = ops.fused_allreduce_rmsnorm_quant_gfx1250
            self._ops_dispose = ops.dispose_gfx1250
            self._ops_get_graph_buffer_count = ops.get_graph_buffer_count_gfx1250
            self._ops_get_graph_buffer_ptrs = ops.get_graph_buffer_ptrs_gfx1250
            self._ops_register_graph_buffers = ops.register_graph_buffers_gfx1250
            # transport-coupled ops (init / register)
            # symm_mem provides raw VA pointers (same as VMM), so use ptr-list ops.
            if self._use_symm_mem or self._use_vmm:
                self._ops_init_custom_ar = ops.init_custom_ar_gfx1250
                self._ops_register_input_buffer = ops.register_input_buffer_gfx1250
                self._ops_register_output_buffer = ops.register_output_buffer_gfx1250
            else:
                self._ops_init_custom_ar = ops.init_custom_ar_gfx1250_ipc
                self._ops_register_input_buffer = ops.register_input_buffer_gfx1250_ipc
                self._ops_register_output_buffer = (
                    ops.register_output_buffer_gfx1250_ipc
                )
        else:
            self._ops_meta_size = ops.meta_size
            self._ops_init_custom_ar = ops.init_custom_ar
            self._ops_all_reduce = ops.all_reduce
            self._ops_all_reduce_add = ops.all_reduce_add
            self._ops_all_reduce_residual = ops.all_reduce_residual
            self._ops_all_reduce_one_shot = ops.all_reduce_one_shot
            self._ops_all_gather = None
            self._ops_all_gather_lastdim_add = ops.all_gather_lastdim_add
            self._ops_reduce_scatter = ops.reduce_scatter
            self._ops_dcp_merge = None
            self._ops_fused_ar_rms = ops.fused_allreduce_rmsnorm
            self._ops_fused_ar_rms_quant = ops.fused_allreduce_rmsnorm_quant
            self._ops_dispose = ops.dispose
            self._ops_register_input_buffer = ops.register_input_buffer
            self._ops_register_output_buffer = ops.register_output_buffer
            self._ops_get_graph_buffer_count = ops.get_graph_buffer_count
            self._ops_get_graph_buffer_ptrs = None
            self._ops_register_graph_buffers = ops.register_graph_buffers

    def __init__(
        self,
        group: ProcessGroup,
        device: int | str | torch.device,
        max_size=1024 * 1024 * 1024,
        enable_register_for_capturing: bool = True,
    ) -> None:
        """
        Args:
            group: the process group to work on. If None, it will use the
                default process group.
            device: the device to bind the CustomAllreduce to. If None,
                it will be bind to f"cuda:{local_rank}".
            max_size: registered input pool size in bytes. On gfx1250 the
                pool grows past it when AITER_CUSTOM_{AR,AG,RS}_MAX_SIZE asks
                for more; on gfx9 it is the pool size. See
                _resolve_custom_sizes.
        It is the caller's responsibility to make sure each communicator
        is bind to a unique device, and all communicators in this group
        are in the same node.
        """
        self._IS_CAPTURING = False
        self.disabled = True
        # Whether all_reduce may take the lamport kernels (_initLamport).
        self.lamport_enabled = False
        self._register_for_capturing = False
        self._register_for_capturing_init = False
        self._register_for_capturing_requested = False
        self._register_for_capturing_opt_out = False
        self._is_gfx1250 = _is_gfx1250  # kernel dimension (arch)
        # Lamport fused AR + RMSNorm size cap and plain all-reduce's; 0 until
        # their inbox is set up.
        self._lamport_max_bytes = 0
        self._lamport_ar_max_bytes = 0
        # pushed two-shot AR + RMSNorm (gfx1250): context, 0 until set up
        self._ar2s_ctx = 0
        self._ar2s_max_rows = {}
        # one-shot decode AR + RMSNorm (gfx1250, TP4): context, 0 until set up
        self._k5_ctx = 0
        self._use_vmm = _use_vmm  # transport dimension (arch + ROCm version)
        self._use_symm_mem = _use_symm_mem  # torch.symm_mem transport (mori backend)
        self._select_ops()

        if not custom_ar:
            # disable because of missing custom allreduce library
            # e.g. in a non-cuda environment
            return

        self.group = group

        assert (
            dist.get_backend(group) != dist.Backend.NCCL
        ), "CustomAllreduce should be attached to a non-NCCL group."

        self._same_node = all(in_the_same_node_as(group, source_rank=0))
        if not self._same_node and not self._use_symm_mem:
            logger.warning(
                "Custom allreduce is disabled because this process group"
                " spans across nodes."
            )
            return
        if not self._same_node and self._use_symm_mem:
            logger.info(
                "Custom allreduce: group spans nodes; disabled if symm_mem "
                "cannot map peers on other nodes."
            )

        rank = dist.get_rank(group=self.group)
        world_size = dist.get_world_size(group=self.group)
        if world_size == 1:
            # No need to initialize custom allreduce for single GPU case.
            return

        supported = (
            CustomAllreduce._SUPPORTED_WORLD_SIZES_GFX1250
            if self._is_gfx1250
            else CustomAllreduce._SUPPORTED_WORLD_SIZES
        )
        if world_size not in supported:
            logger.warning(
                "Custom allreduce is disabled due to an unsupported world"
                " size: %d. Supported world sizes: %s. To silence this "
                "warning, specify disable_custom_all_reduce=True explicitly.",
                world_size,
                str(supported),
            )
            return

        # Set before `disabled` goes False so no reader observes a live
        # communicator without them.
        self.rank = rank
        self.world_size = world_size

        if isinstance(device, int):
            device = torch.device(f"cuda:{device}")
        elif isinstance(device, str):
            device = torch.device(device)
        # now `device` is a `torch.device` object
        assert isinstance(device, torch.device)
        self.device = device

        # device_ids = get_cuda_visible_devices()

        # physical_device_id = device_ids[device.index]
        # tensor = torch.tensor([physical_device_id], dtype=torch.int, device="cpu")
        # gather_list = [
        #     torch.tensor([0], dtype=torch.int, device="cpu") for _ in range(world_size)
        # ]
        # dist.all_gather(gather_list, tensor, group=self.group)
        # physical_device_ids = [t.item() for t in gather_list]

        # test nvlink first, this will filter out most of the cases
        # where custom allreduce is not supported
        # this checks hardware and driver support for NVLink
        # assert current_platform.is_cuda() or current_platform.is_rocm()
        # fully_connected = current_platform.is_full_nvlink(physical_device_ids)
        fully_connected = True
        if world_size > 2 and not fully_connected:
            logger.warning(
                "Custom allreduce is disabled because it's not supported on"
                " more than two PCIe-only GPUs. To silence this warning, "
                "specify disable_custom_all_reduce=True explicitly."
            )
            return
        # test P2P capability, this checks software/cudaruntime support
        # this is expensive to compute at the first time
        # then we cache the result
        # On AMD GPU, p2p is always enabled between XGMI connected GPUs
        # if not current_platform.is_rocm() and not _can_p2p(rank, world_size):
        #     logger.warning(
        #         "Custom allreduce is disabled because your platform lacks "
        #         "GPU P2P capability or P2P test failed. To silence this "
        #         "warning, specify disable_custom_all_reduce=True explicitly.")
        #     return

        # Pick the transport before the guards below, which branch on it. This
        # is the last place symm_mem can switch to another transport.
        if self._use_symm_mem and not self._probe_symm_mem():
            logger.warning(
                "symm_mem probe failed, falling back to %s transport",
                "VMM" if self._use_vmm else "IPC",
            )
            self._use_symm_mem = False
            self._select_ops()

        # Only symm_mem can map across nodes; IPC and VMM handles are node-local.
        # Rechecked here because the probe may have just dropped symm_mem.
        if not self._same_node and not self._use_symm_mem:
            logger.warning(
                "Custom allreduce is disabled because this process group"
                " spans across nodes."
            )
            return

        self.disabled = False
        # Only the IPC transport, which never spans nodes, can map a peer's
        # CUDA-graph-captured buffer: the VMM and symm_mem transports cannot
        # export a tensor from PyTorch's caching allocator. On those, capture
        # takes the copy-in path, which stages each input in the pool exchanged
        # at init. Keyed on the transport, not the arch: gfx1250 on IPC
        # registers captured inputs like the old arch does.
        if self._use_vmm or self._use_symm_mem or not self._same_node:
            enable_register_for_capturing = False
        # PyTorch expandable_segments hands out VMM-managed pointers that cannot
        # be exported via hipIpcGetMemHandle (issue #4174). The classic IPC
        # capture path binds the input tensor's own pointer as an IPC handle, so
        # it would fail. Force the copy-in path, which stages into the plain
        # hipMalloc input pool (IPC-exportable). The VMM transport does its own
        # pointer exchange and is unaffected, so only guard the IPC path.
        self._register_for_capturing_requested = enable_register_for_capturing
        if (
            not self._use_vmm
            and not self._use_symm_mem
            and _expandable_segments_enabled()
        ):
            if enable_register_for_capturing:
                logger.warning(
                    "PyTorch expandable_segments is enabled; defaulting custom "
                    "allreduce to copy-in during CUDA graph capture because "
                    "expandable-segment pointers cannot be IPC-exported "
                    "(issue #4174). Re-checked when capture() is entered."
                )
            enable_register_for_capturing = False
        self._register_for_capturing = enable_register_for_capturing
        self._register_for_capturing_init = enable_register_for_capturing
        # This is a buffer for storing the tuples of pointers pointing to
        # IPC buffers from all ranks. Each registered tuple has size of
        # 8*kMaxNgpus bytes (kMaxNgpus is 8 on old arch, 64 on gfx1250).
        # Allocating 8MB is enough for 16384 such tuples even at 64. The
        # largest model I've seen only needs less than 10000 of registered
        # tuples.
        self.rank_data = torch.empty(
            8 * 1024 * 1024, dtype=torch.uint8, device=self.device
        )
        # Input pool size and per-op cutoffs (bytes). Inputs at or below an
        # op's cutoff run on the custom kernels; larger ones fall back to RCCL.
        # Set by AITER_CUSTOM_{AR,AG,RS}_MAX_SIZE; on gfx1250 the pool grows to
        # hold the largest one set. See _resolve_custom_sizes.
        sizes = _resolve_custom_sizes(
            self._is_gfx1250, world_size, max_size, _runtime_gfx()
        )
        self.max_size = sizes.pool
        self._car_max_size = sizes.ar
        self._car_prefill_max_size = sizes.ar_prefill
        self._plain_ar_max_size = _resolve_plain_ar_max_size(
            self._is_gfx1250,
            world_size,
            sizes,
            ops.ll_ar_max_bytes_gfx1250 if self._is_gfx1250 else None,
        )
        self._cag_max_size = sizes.ag
        self._crs_max_size = sizes.rs
        self._crs_first_dim_max_size = sizes.rs_first_dim
        logger.info(
            "Custom allreduce rank %d: input pool %d bytes; cutoffs AR %d "
            "(prefill %d, plain %d), AG %d, RS %d (first dim %d) bytes.",
            rank,
            sizes.pool,
            sizes.ar,
            sizes.ar_prefill,
            self._plain_ar_max_size,
            sizes.ag,
            sizes.rs,
            sizes.rs_first_dim,
        )
        # Custom-AR lower size bound (bytes): inputs at or below this fall back
        # to RCCL. Default 0 (no lower bound). Overridable via
        # AITER_CUSTOM_AR_MIN_SIZE. Custom AR runs only in (min, max].
        self._car_min_size = _resolve_car_min_size()

        self.fully_connected = fully_connected

        # No fallback past here, same as the VMM path, except a cross-node
        # symm_mem group that cannot map its peers. The probe already showed
        # symm_mem is there, so failing now means a broken setup, not an
        # unsupported one, and it raises.
        if self._use_symm_mem:
            self._init_symm_mem(rank, world_size, self.max_size)
        elif self._use_vmm:
            self._init_gfx1250(rank, world_size, self.max_size)
        else:
            self._init_ipc(rank, world_size, self.max_size)

        self._fly_oneshot = None
        self._fly_window = None
        self._init_fly_oneshot()
        self._fly_rms = None
        self._init_fly_rms()
        self._fly_pull = None
        self._init_fly_pull()

        # Rows a source the gfx1250 DCP merge takes, 0 where it does not run
        # (see custom_dcp_merge).
        self._dcp_merge_max_rows = (
            ops.dcp_merge_max_rows_gfx1250(self._ptr)
            if self._is_gfx1250 and not self.disabled
            else 0
        )

    def _init_fly_rms(self):
        """Build the exact FlyDSL fused all-reduce+RMSNorm engine."""

        # Not gated on the local FlyDSL settings: the construction votes, and a
        # rank that skipped the vote would leave its peers waiting in it.
        if self.disabled:
            return
        try:
            rms = FlyDSLAllReduceRMSNorm(
                group=self.group, device=self.device, quantized=False
            )
        except Exception:  # noqa: BLE001
            logger.warning(
                "FlyDSL fused AR+RMSNorm (exact) disabled: construction failed.",
                exc_info=True,
            )
            return
        if rms.disabled:
            rms.close()
            return
        self._fly_rms = rms

    def _init_fly_pull(self):
        """Build the exact Gemma all-reduce + RMSNorm on graph-registered
        inputs (``AITER_FLY_AR_PULL=1``).

        Like ``_init_fly_rms``, the construction votes, so it is not gated on
        the local setting here."""
        if self.disabled:
            return
        try:
            pull = FlyDSLPullAllReduceRMSNorm(group=self.group, device=self.device)
        except Exception:  # noqa: BLE001
            logger.warning(
                "FlyDSL pull AR+Gemma RMSNorm disabled: construction failed.",
                exc_info=True,
            )
            return
        if pull.disabled:
            pull.close()
            return
        self._fly_pull = pull

    def should_fly_pull_rmsnorm(
        self,
        inp: torch.Tensor,
        residual_inp: torch.Tensor,
        weight: torch.Tensor,
        mxfp8: bool = False,
    ) -> bool:
        """Whether the pull Gemma fused AR+RMSNorm serves this call (``mxfp8``:
        with its group-32 MXFP8 output): only inside a graph capture entered
        through ``capture()``. Never raises."""
        if getattr(self, "_fly_pull", None) is None:
            return False
        return self._fly_pull.should_fly_pull_rms(inp, residual_inp, weight, mxfp8)

    def fly_pull_rmsnorm_mxfp8(
        self,
        inp: torch.Tensor,
        residual_inp: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(codes, scales, residual_out)`` of the pull Gemma fused
        AR+RMSNorm: E4M3 codes and row-major E8M0 scales, the bytes of
        ``per_1x32_mx_quant_hip`` of its bf16 output."""
        return self._fly_pull.fly_pull_rms_mxfp8(inp, residual_inp, weight, eps)

    def fly_pull_rmsnorm(
        self,
        inp: torch.Tensor,
        residual_inp: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(out, residual_out)`` of the pull Gemma fused AR+RMSNorm."""
        return self._fly_pull.fly_pull_rms(inp, residual_inp, weight, eps)

    def _init_fly_oneshot(self):
        """Build the FlyDSL exact one-shot that fronts small plain all-reduces,
        and compile the rungs it serves before any graph capture begins.

        Not built at all when ``custom_all_reduce`` would not route any payload
        to it.

        Every rank that gets here votes on its plan before any engine collective.
        Hence, a rank that declines cannot leave its peers waiting."""

        if self.disabled:
            return

        plan = self._fly_oneshot_plan()
        if not all_ranks_agree_on_plan(plan, self.group, owner="FlyDSL one-shot"):
            if isinstance(plan, str):
                logger.debug("FlyDSL one-shot disabled: %s.", plan)
            return

        window = plan["policy"].window(
            fly_policy.AllReduceAlgorithm.OneShot, quantized=False
        )
        link = plan["link"]
        engine = None
        payload_range = plan["payload_range"]
        ok = True
        try:
            # The range is identical on every rank, so all ranks skip together.
            if payload_range[0] <= payload_range[1]:
                engine = OneShotAllReduce(
                    group=self.group,
                    device=self.device,
                    rank=self.rank,
                    world_size=self.world_size,
                    max_bytes=window.inclusive_range()[1],
                    link=link,
                )
        except Exception:  # noqa: BLE001
            logger.warning("FlyDSL one-shot disabled: init failed.", exc_info=True)
            ok = False

        if not all_ranks_agree(ok, self.group):
            if ok:
                logger.warning(
                    "FlyDSL one-shot disabled: a peer rank failed to initialize."
                )
            _close_quietly(engine)
            return

        if engine is None:
            logger.info(
                "FlyDSL one-shot not built: custom all-reduce routes it no "
                "payload (%s / %s leave no overlap with its window).",
                _CAR_MIN_SIZE_ENV,
                _CAR_MAX_SIZE_ENV,
            )
            return

        ok = True
        try:
            preload_fly_engines(((engine, payload_range),))
        except Exception:  # noqa: BLE001
            logger.warning("FlyDSL one-shot disabled: warmup failed.", exc_info=True)
            ok = False

        if not all_ranks_agree(ok, self.group):
            if ok:
                logger.warning(
                    "FlyDSL one-shot disabled: a peer rank failed to warm up."
                )
            _close_quietly(engine)
            return

        self._fly_oneshot = engine
        self._fly_window = window
        logger.info(
            "Custom all-reduce slot: FlyDSL exact one-shot serves plain bf16 "
            "all-reduce in %s (TP%d on %s, %.1f MiB of IPC inbox).",
            window,
            self.world_size,
            link,
            engine.inbox_bytes / 2**20,
        )

    def _fly_oneshot_plan(self) -> dict | str:
        """This rank's inputs to the FlyDSL one-shot build, or why it declines.

        Local to this rank,: it reads the environment and the host, which may
        differ between ranks.
        """

        if not _FLY_IMPORT_OK:
            return "flydsl is not importable"
        if not fly_policy.enabled():
            return "AITER_FLY_AR is not 1"
        if self.world_size not in fly_policy.SUPPORTED_WORLDS:
            return f"no schedule for world size {self.world_size}"

        try:
            from aiter.jit.utils.chip_info import get_gfx_runtime
            from aiter.ops.flydsl import installed_flydsl_version

            arch = get_gfx_runtime()
            if arch not in fly_policy.SUPPORTED_ARCHS:
                return f"unsupported arch {arch}"
            link = fly_policy.detect_link()
            policy = fly_policy.resolve_family_policy(
                world_size=self.world_size, arch=arch, link=link
            )
        except fly_policy.NoPolicyError as e:
            return str(e)
        except Exception as e:  # noqa: BLE001
            logger.warning("FlyDSL one-shot disabled: %s", e)
            return f"{type(e).__name__}: {e}"

        window = policy.window(fly_policy.AllReduceAlgorithm.OneShot, quantized=False)
        if window is None:
            return "disabled by the policy"
        return {
            "flydsl": installed_flydsl_version,
            "arch": arch,
            "link": link,
            "world_size": self.world_size,
            "policy": policy,
            "payload_range": self._fly_oneshot_range(window),
        }

    def _fly_oneshot_range(self, window) -> tuple[int, int]:
        """Payload bytes (inclusive) ``custom_all_reduce`` routes to the
        one-shot: ``should_custom_ar`` on its decode path, then
        ``_should_fly_oneshot``. Empty (``lo > hi``) when it routes none."""

        if self._car_max_size <= 0 or not (
            self.world_size == 2 or self.fully_connected
        ):
            return 1, 0
        first, last = window.inclusive_range()
        return max(first, self._car_min_size + 1), min(last, self._car_max_size)

    def _all_reduce_and(self, value: bool, require: str = "") -> bool:
        """Logical AND of a per-rank verdict across the group (MIN on 0/1).

        Anything that can fail on a single rank goes through this before the
        next collective. Otherwise the ranks that voted True block there,
        waiting for the one that gave up. self.group is gloo, so this is a CPU
        collective.

        With *require*, a False verdict raises on every rank instead of being
        returned. Same reason: one rank raising alone would hang the others.

        The exception is a failure inside another collective (mori's
        rendezvous): the peers are blocked there, not here, so voting cannot
        reach them. See _rendezvous.
        """
        vote = torch.tensor([1 if value else 0], dtype=torch.int32, device="cpu")
        dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=self.group)
        agreed = bool(vote.item())
        if not agreed and require:
            raise RuntimeError(
                f"custom allreduce: symm_mem transport could not {require}. "
                f"Unset {_USE_SYMM_MEM_ENV} to use the default transport instead."
            )
        return agreed

    def _rendezvous(self, tensor, what: str):
        """rendezvous a tensor and check that every rank can reach every peer.

        An exception from mori is not caught, same as vmm_exchange on the VMM
        path. mori runs its own collectives inside rendezvous (ccoCommCreate,
        ccoWindowRegister) over sockets with no receive timeout, so a rank that
        fails there must not move on to a vote: its peers may still be blocked
        in mori, and only this process exiting, which closes its sockets, frees
        them. If the caller catches the exception and keeps the process alive,
        the peers stay blocked (or, if they already got past mori, wait in the
        next vote until the gloo timeout).

        Once mori has returned on every rank, a peer it could not map shows up
        as a null pointer. That is voted on: within a node it raises on every
        rank; across nodes every rank gets None and the caller falls back.
        """
        import torch.distributed._symmetric_memory as symm_mem

        hdl = symm_mem.rendezvous(tensor, self.group)
        # init_custom_ar takes world_size from this list and never null-checks
        # it, so validate it here.
        peers_mapped = len(hdl.buffer_ptrs) == self.world_size and all(hdl.buffer_ptrs)
        if not peers_mapped:
            logger.error("symm_mem rendezvous returned unusable peer pointers")
        if self._same_node:
            self._all_reduce_and(peers_mapped, f"map its {what} buffer across peers")
            return hdl
        return hdl if self._all_reduce_and(peers_mapped) else None

    def _probe_symm_mem(self) -> bool:
        """Is the mori symm_mem backend available? Answered by every rank.

        This is the only symm_mem failure that switches transport, because no
        version check can answer it the way _should_use_vmm answers VMM. After
        it, failures raise, except a cross-node group whose peers cannot be
        mapped, which falls back to RCCL (see _init_symm_mem).

        It only checks that the backend loads and can allocate locally, which
        also test-exports a fabric handle. Mapping peers (cco comm creation,
        handle import, peers on other nodes) is left to _init_symm_mem: symm_mem
        was asked for explicitly, so a failure there is a broken setup and
        raises rather than quietly switching transport.
        """
        buf = None
        prev_backend = None
        # Allocate before the vote: like the import, it can fail on one rank
        # alone, and every rank must see that before the next collective.
        try:
            import mori.allocator  # noqa: F401
            import torch.distributed._symmetric_memory as symm_mem

            # set_backend is process-global, so remember what to put back.
            prev_backend = symm_mem.get_backend(self.device)
            symm_mem.set_backend("MORI")
            buf = symm_mem.empty(64, dtype=torch.uint8, device=self.device)
        except Exception as e:  # noqa: BLE001
            logger.debug("symm_mem unavailable: %s", e)

        available = self._all_reduce_and(buf is not None)
        del buf
        if not available and prev_backend is not None:
            # Leaving MORI installed would re-point other symm_mem users in
            # this process. Best effort: failing here changes nothing.
            try:
                symm_mem.set_backend(prev_backend)
            except Exception as e:  # noqa: BLE001
                logger.debug("could not restore symm_mem backend: %s", e)
        return available

    def _init_symm_mem(self, rank: int, world_size: int, max_size: int):
        """Init using torch.symm_mem (mori allocator backend).

        Raises on every rank if the real buffers cannot be allocated, or if a
        peer within the node cannot be mapped. If a cross-node group cannot map
        its peers, disables custom allreduce on every rank instead. Errors
        inside mori's own rendezvous are raised on the failing rank only; see
        _rendezvous.
        """
        import torch.distributed._symmetric_memory as symm_mem

        # register_*_buffer and flush_graph_buffers are no-ops here, which is
        # only safe while every call goes through the copy-in pool. Allowing
        # registered capture needs both implemented first.
        assert (
            not self.enable_register_for_capturing
        ), "symm_mem transport requires copy-in; see register_input_buffer"

        meta = inp = None
        try:
            meta = symm_mem.empty(
                self._meta_size(), dtype=torch.uint8, device=self.device
            )
            meta.zero_()
            inp = symm_mem.empty(max_size, dtype=torch.uint8, device=self.device)
        except Exception as e:  # noqa: BLE001
            logger.error("symm_mem allocation failed at full size: %s", e)
        # inp is assigned last, so it standing means both buffers are there.
        self._all_reduce_and(inp is not None, "allocate its buffers")

        # zero_() is stream-ordered but rendezvous runs on the host, so drain
        # the stream first. Otherwise peers can map the meta buffer before it
        # is cleared, and LL reads a nonzero flag word as a published line.
        torch.cuda.synchronize()

        meta_hdl = self._rendezvous(meta, "meta")
        inp_hdl = self._rendezvous(inp, "input") if meta_hdl is not None else None
        if inp_hdl is None:
            # Only a cross-node group gets here, and every rank agreed. The
            # buffers and handles go with this frame.
            logger.warning(
                "Custom allreduce is disabled because symm_mem could not map "
                "peers on other nodes."
            )
            self.disabled = True
            return

        logger.info("Custom allreduce: using torch.symm_mem transport (mori backend)")

        self._ptr = self._ops_init_custom_ar(
            meta.data_ptr(),
            self.rank_data.data_ptr(),
            self.rank_data.numel(),
            list(meta_hdl.buffer_ptrs),
            rank,
            self.fully_connected,
        )
        self._ops_register_input_buffer(
            self._ptr, inp.data_ptr(), list(inp_hdl.buffer_ptrs)
        )
        # Sole owner from here on, so its close() releases the buffers.
        self._pool = _SymmMemBufferProxy(meta, inp, (meta_hdl, inp_hdl), self)
        self._init_lamport_ar_rms(world_size)

    def _init_gfx1250(self, rank: int, world_size: int, max_size: int):
        """gfx1250 VMM init: used when hipIpc is unusable (ROCm < 7.15). Shares
        GPU buffers across processes via the HIP VMM API (exported fd + Unix
        socket) instead of IPC handles."""
        from .vmm_allocator import VMMBuffer, load_hip_runtime, vmm_exchange

        meta_sz = self._meta_size()
        # gfx1250 is 1-stage only — no tmp buffer after Signal needed
        total_meta = meta_sz
        device_id = self.device.index

        # Collect all device ids in this group for VMM access permissions
        all_device_ids = list(range(world_size))

        store = dist.distributed_c10d._get_default_store()
        ranks_tag = "_".join(map(str, sorted(dist.get_process_group_ranks(self.group))))

        # Allocate meta buffer via VMM and zero-init
        self._vmm_meta = VMMBuffer(total_meta, device_id)
        import ctypes

        _hip = load_hip_runtime()
        _hip.hipMemsetAsync(
            ctypes.c_void_p(self._vmm_meta.data_ptr),
            0,
            self._vmm_meta.alloc_size,
            ctypes.c_void_p(0),
        )
        _hip.hipDeviceSynchronize()

        # Allocate input buffer via VMM
        self._vmm_input = VMMBuffer(max_size, device_id)

        # Exchange meta buffers across ranks
        all_meta_ptrs, self._vmm_meta_imports = vmm_exchange(
            rank,
            world_size,
            "meta",
            self._vmm_meta,
            store,
            ranks_tag,
            all_device_ids,
        )
        self._ptr = self._ops_init_custom_ar(
            self._vmm_meta.data_ptr,
            self.rank_data.data_ptr(),
            self.rank_data.numel(),
            all_meta_ptrs,
            rank,
            self.fully_connected,
        )

        # Exchange input buffers across ranks
        all_input_ptrs, self._vmm_input_imports = vmm_exchange(
            rank,
            world_size,
            "input",
            self._vmm_input,
            store,
            ranks_tag,
            all_device_ids,
        )
        self._ops_register_input_buffer(
            self._ptr,
            self._vmm_input.data_ptr,
            all_input_ptrs,
        )

        # Expose pool-like interface for the rest of the class
        self._pool = _GFX1250BufferProxy(self._vmm_meta, self._vmm_input, self)
        self._init_lamport_ar_rms(world_size)

    def _init_ipc(self, rank: int, world_size: int, max_size: int):
        """Init path using hipIpc handles.

        Shared by the old-arch kernel and the gfx1250 kernel (ROCm >= 7.15):
        both consume handle+offset init/register ops. Only the meta buffer
        layout differs — the gfx1250 kernel is 1-stage (no trailing 2x tmp
        region), but its meta_size() now also carries the LL fast-path staging
        scratch appended after the Signal struct (see meta_size() in
        custom_all_reduce_gfx1250.cu).
        """
        # Meta/Signal buffer: uncached device memory (cross-GPU sync flags must
        # bypass the cache), zero-initialized by allocate_meta_buffer, exchanged
        # over IPC. Same allocation mode as the old-arch path.
        #
        # hipIpcGetMemHandle on a hipDeviceMallocUncached allocation has two
        # regimes, split at the 2 MB coarse-grained allocation granularity
        # (what hipMemGetAllocationGranularity reports on this GPU):
        #   * size >= 2 MB: backed coarse-grained (2 MB-aligned) -> the handle
        #     always exports, regardless of page-multiple. Verified: 2 MB + 2 KB
        #     (non-page-multiple) succeeds.
        #   * size <  2 MB: backed fine-grained at page granularity -> the handle
        #     exports only if the requested size is a whole number of 4 KB pages.
        #     Verified: 34816 B / 100 KB / 1.5 MB (non-page-multiple) FAIL with
        #     "invalid argument"; 36864 / 65536 (page-multiple) succeed.
        #
        # old arch: meta_size() (Signal + LL scratch) + 2x tmp region (2-stage
        # kernel) is GB-scale, so it lands in the first regime and exports fine
        # even though meta_size() is not a page multiple.
        # gfx1250: meta_size_gfx1250(world_size) is the layout described at
        # kLLScratchOffset in custom_all_reduce_gfx1250.cuh: the Signal struct,
        # then the LL scratch and the AR + RMSNorm shard.
        # It is 48 to 144 MiB (TP2 to TP8), so it lands in the
        # always-safe coarse-grained regime; the round-up to a 2 MB multiple
        # below is a no-op guard that also keeps the allocation 2 MB-aligned.
        _COARSE_GRAIN = 2 * 1024 * 1024
        if self._is_gfx1250:
            meta_size = (
                (self._meta_size() + _COARSE_GRAIN - 1) // _COARSE_GRAIN
            ) * _COARSE_GRAIN
        else:
            meta_size = self._meta_size() + max_size * 2
        # Wire the pool's graph helpers to the kernel-matching ops so that
        # flush_graph_buffers() after capture never reinterpret_casts a gfx1250
        # `fa` through the old-arch graph ops.
        pool_kwargs = {}
        if self._is_gfx1250:
            pool_kwargs["graph_count_fn"] = self._ops_get_graph_buffer_count
            pool_kwargs["graph_ipc_meta_fn"] = ops.get_graph_buffer_ipc_meta_gfx1250
            pool_kwargs["graph_register_fn"] = ops.register_graph_buffers_gfx1250_ipc
        # Create IPC buffer pool and allocate all named buffers.
        self._pool = IPCBufferPool(self.device, self.group, **pool_kwargs)
        self._pool.create("meta", meta_size, uncached=True)
        # The input pool is IPC-exported via hipIpcGetMemHandle. That fails on
        # PyTorch expandable-segment pool pointers (issue #4174), so when
        # expandable_segments is on we back the pool with a plain (cached)
        # hipMalloc allocation, which stays exportable. Otherwise keep the
        # default torch.empty allocation so the pool remains tracked by the
        # PyTorch caching allocator (its memory accounting is what downstream
        # consumers profile against). Gated on the same condition as the
        # capture copy-in path above; _init_ipc only runs for non-VMM.
        # AITER_CUSTOM_AR_RAW_INPUT_POOL also permits opting into a raw pool.
        # It is not needed for ordinary caching-allocator sub-blocks: their
        # allocation offsets are included in _broadcast_ipc.
        raw_cached = _expandable_segments_enabled() or env_flag(
            "AITER_CUSTOM_AR_RAW_INPUT_POOL"
        )
        self._pool.create("input", max_size, raw_cached=raw_cached)
        # One line per rank so every run self-documents which pool it actually
        # got: a silently-inert trigger is indistinguishable from a working one
        # by behaviour alone (both serve fine single-engine), and this class of
        # bug (#4921) was reachable only in specific pool modes.
        logger.info(
            "CustomAllreduce input pool: %s (expandable_segments=%s, "
            "AITER_CUSTOM_AR_RAW_INPUT_POOL=%s)",
            "raw_cached/hipMalloc" if raw_cached else "torch.empty",
            _expandable_segments_enabled(),
            env_flag("AITER_CUSTOM_AR_RAW_INPUT_POOL"),
        )

        handles, offsets = self._pool.get_ipc_meta("meta")
        self._ptr = self._ops_init_custom_ar(
            self._pool["meta"].data_ptr,
            self.rank_data.data_ptr(),
            self.rank_data.numel(),
            [h.data_ptr() for h in handles],
            offsets,
            rank,
            self.fully_connected,
        )

        handles, offsets = self._pool.get_ipc_meta("input")
        self._ops_register_input_buffer(
            self._ptr,
            self._pool["input"].data_ptr,
            [h.data_ptr() for h in handles],
            offsets,
        )
        if self._is_gfx1250:
            self._init_lamport_ar_rms(world_size)
            # The ar2s inbox (2 x the per-launch cap + flags, ~324 MiB a rank at TP4) is
            # allocated on the first call routed to it (_ensure_ar2s), not here: a
            # deployment that never sends an all-reduce that large (DP attention + EP,
            # PP x TP1) does not hold it at all.
            self._ar2s_world = world_size
            self._ar2s_cap = _ar2s_rms_max_bytes_env(world_size)
        else:
            self._initLamport(world_size)

    # TODO: the lamport init is one per arch:
    #   gfx9    -> _initLamport          lamport all_reduce
    #   gfx1250 -> _init_lamport_ar_rms  lamport fused AR + RMSNorm, AR + add,
    #                                    all-gather and all_reduce, one inbox
    # gfx9 is getting lamport AR + RMSNorm, so its init will set up both ops
    # as the gfx1250 one does. Keeping one init per arch is fine
    # (memory type, IPC mapping and C++ state already differ per arch), as is
    # sharing one init. Either way, when the second op lands on an arch:
    #   - both ops create the pool "lamport" today: give the second op its own
    #     key, or let both ops share one inbox,
    #   - keep each op's on/off and size switch, agreed across ranks:
    #     AITER_CUSTOM_AR_DISABLE_LAMPORT / self.lamport_enabled for all_reduce,
    #     AITER_CUSTOM_AR_LAMPORT_RMS_MAX_SIZE / self._lamport_max_bytes for
    #     AR + RMSNorm,
    #   - name the init after the arch, not the op.
    def _init_lamport_ar_rms(self, world_size: int):
        """Set up the Lamport inbox on the meta buffer's transport. The fused
        AR + RMSNorm, AR + add and all-gather take up to the RMSNorm cap, plain
        all-reduce up to its own (_LAMPORT_AR_MAX_BYTES); the inbox fits both.
        """
        rms_max = _resolve_lamport_ar_rms_max_size(world_size)
        ar_max = _resolve_lamport_ar_rms_max_size(world_size, _LAMPORT_AR_MAX_BYTES)
        max_bytes = max(rms_max, ar_max)
        if max_bytes <= 0:
            return
        _COARSE_GRAIN = 2 * 1024 * 1024
        size = ops.lamport_ar_rms_buffer_size_gfx1250(world_size, max_bytes)
        size = (size + _COARSE_GRAIN - 1) // _COARSE_GRAIN * _COARSE_GRAIN
        # AITER_K5_AR=1: the k5 inbox and counters follow the Lamport inbox in the same
        # allocation (no IPC buffer of their own)
        k5_bytes = self._k5_ar_bytes(world_size)
        k5_bytes = (k5_bytes + _COARSE_GRAIN - 1) // _COARSE_GRAIN * _COARSE_GRAIN
        ptrs = self._alloc_lamport_inbox(world_size, size + k5_bytes)
        if ptrs is None:
            return
        ops.init_lamport_ar_rms_gfx1250(self._ptr, ptrs, max_bytes)
        if k5_bytes:
            self._k5_ctx = ops.init_k5_ar_gfx1250(
                self.rank, [p + size for p in ptrs], _K5_AR_MAX_ROWS, _K5_AR_HIDDEN
            )
            logger.info(
                "Custom allreduce gfx1250 one-shot decode AR + RMSNorm (k5): up to %d rows, "
                "%d bytes after the Lamport inbox",
                _K5_AR_MAX_ROWS,
                k5_bytes,
            )
        # every rank's 0xff memset must land before any rank's first push
        dist.barrier(group=self.group)
        self._lamport_max_bytes = rms_max
        self._lamport_ar_max_bytes = ar_max
        logger.info(
            "Custom allreduce gfx1250 Lamport inbox: AR + RMSNorm up to %d bytes, "
            "all-reduce up to %d (inbox %d bytes per rank)",
            rms_max,
            ar_max,
            size,
        )

    def _alloc_lamport_inbox(self, world_size: int, size: int) -> list[int] | None:
        """This rank's Lamport inbox of size bytes, on the meta buffer's
        transport, and every rank's, mapped into this process; None, on every
        rank, where symm_mem cannot map the peers of another node.

        IPC: cached memory, polling it measured 0.3-1.5 us faster than uncached.
        """
        if self._use_symm_mem:
            import torch.distributed._symmetric_memory as symm_mem

            buf = symm_mem.empty(size, dtype=torch.uint8, device=self.device)
            hdl = self._rendezvous(buf, "lamport")
            if hdl is None:
                logger.warning(
                    "Custom allreduce: the Lamport kernels are off because "
                    "symm_mem could not map their inbox on other nodes."
                )
                return None
            self._pool.keep(buf, hdl)
            return list(hdl.buffer_ptrs)
        if self._use_vmm:
            from .vmm_allocator import VMMBuffer, vmm_exchange

            store = dist.distributed_c10d._get_default_store()
            ranks_tag = "_".join(
                map(str, sorted(dist.get_process_group_ranks(self.group)))
            )
            self._vmm_lamport = VMMBuffer(size, self.device.index)
            ptrs, self._vmm_lamport_imports = vmm_exchange(
                self.rank,
                world_size,
                "lamport",
                self._vmm_lamport,
                store,
                ranks_tag,
                list(range(world_size)),
            )
            return ptrs
        self._pool.create("lamport", size, raw_cached=True)
        return self._pool.open_peer_buffers("lamport")

    # TODO: the gfx9 lamport init, lamport all_reduce (and all_reduce_add, the
    # same kernels and inboxes) only for now; it also sets up lamport AR +
    # RMSNorm once gfx9 has it, see the TODO above _init_lamport_ar_rms.
    def _k5_ar_bytes(self, world_size: int) -> int:
        """Bytes the one-shot decode AR + RMSNorm (k5_fused_ar_rms) sets aside at the end of the
        Lamport inbox allocation when AITER_K5_AR=1 (0 otherwise): its inbox and its counters.
        Sharing that allocation adds no IPC buffer, export or peer mapping. TP4 only; every rank
        must set the same environment."""
        if os.environ.get(_K5_AR_ENV, "0") != "1" or world_size != 4 or _K5_AR_MAX_ROWS <= 0:
            return 0
        return ops.k5_ar_buffer_size_gfx1250(world_size, _K5_AR_MAX_ROWS, _K5_AR_HIDDEN)

    def should_k5_ar(self, inp: torch.Tensor, res_inp: torch.Tensor, w: torch.Tensor) -> bool:
        """Whether k5_fused_ar_rms can take this call: bf16 [rows, 6144], 0 < rows <= the cap.
        Shapes and dtypes only, so every rank decides the same."""
        if self.disabled or not self._k5_ctx:
            return False
        return (
            inp.dim() == 2
            and inp.dtype == res_inp.dtype == w.dtype == torch.bfloat16
            and inp.shape[-1] == res_inp.shape[-1] == w.numel() == _K5_AR_HIDDEN
            and res_inp.shape == inp.shape
            and 0 < inp.shape[0] <= _K5_AR_MAX_ROWS
        )

    def k5_fused_ar_rms(
        self,
        inp: torch.Tensor,
        res_inp: torch.Tensor,
        w: torch.Tensor,
        eps: float,
        gemma_norm: bool = False,
        lamport_order: bool = False,
        fp8_out: bool = False,
    ):
        """One-shot all-reduce + residual add + RMSNorm (gfx1250, TP4, decode sizes). Returns
        (out, residual_out), or with fp8_out (E4M3 out, residual_out, row-major E8M0 scale
        [rows, hidden / 32]). lamport_order gives the bits of lamport_fused_ar_rms (and of
        per_1x32_mx_quant_hip of its output), else those of the Gluon one-shot kernels. Check
        should_k5_ar first. Runs the same eager and in a captured graph."""
        from aiter.utility.dtypes import fp8_e8m0

        rows, hidden = inp.shape
        inp = _lamport_aligned(inp.contiguous())
        res_inp = _lamport_aligned(res_inp.contiguous())
        w = _lamport_aligned(w.contiguous())
        res_out = torch.empty_like(inp)
        if fp8_out:
            out = torch.empty(inp.shape, dtype=fp8, device=inp.device)
            scale = torch.empty((rows, hidden // 32), dtype=fp8_e8m0, device=inp.device)
            scale_ptr = scale.data_ptr()
        else:
            out = torch.empty_like(inp)
            scale, scale_ptr = None, 0
        ops.k5_ar_rms_gfx1250(
            self._k5_ctx,
            inp.data_ptr(),
            res_inp.data_ptr(),
            w.data_ptr(),
            out.data_ptr(),
            res_out.data_ptr(),
            scale_ptr,
            rows,
            hidden,
            eps,
            gemma_norm,
            lamport_order,
            fp8_out,
            _K5_AR_MAXIT,
        )
        if fp8_out:
            return out, res_out, scale
        return out, res_out

    def k5_fused_ar_rms_tail(
        self,
        tail,
        res_inp: torch.Tensor,
        w: torch.Tensor,
        eps: float,
        gemma_norm: bool = False,
        lamport_order: bool = False,
        fp8_out: bool = False,
    ):
        """k5_fused_ar_rms of a deferred routed-MoE output (aiter moe_deferred_tail): the
        kernel computes the input rows from the tail's operands (the bits of the
        gather-reduce launch it skips) instead of reading them. Same returns; None when the
        tail's operands do not fit the kernel (the caller materializes it). Runs tail.before
        first (the join of the stream producing its addend)."""
        from aiter.utility.dtypes import fp8_e8m0

        from aiter.ops.flydsl.moe_deferred_tail import _log_once

        operands = tail.k5_operands()
        if tail.gemm2 is not None:
            # The tail carries its GEMM2 launch (8-row decode): GEMM2 + tail +
            # all-reduce + norm in one launch, or GEMM2 launched here as it was.
            from aiter.ops.flydsl.moe_deferred_tail import fused_tail

            got = fused_tail(
                self, tail, operands, res_inp, w, eps, gemma_norm, lamport_order, fp8_out
            )
            if got is not None:
                return got
            tail.run_gemm2()
        if operands is None:
            return None
        g, rows_t, w_t, add = operands
        _log_once(
            f"k5_{int(lamport_order)}{int(fp8_out)}",
            f"k5 one-shot AR computes the deferred MoE tail (lamport_order={lamport_order}, "
            f"fp8_out={fp8_out}, {tail.out.shape[0]} rows)",
        )
        out_t = tail.out
        rows, hidden = out_t.shape
        res_inp = _lamport_aligned(res_inp.contiguous())
        w = _lamport_aligned(w.contiguous())
        tail.run_before()
        res_out = torch.empty_like(res_inp)
        if fp8_out:
            out = torch.empty(out_t.shape, dtype=fp8, device=out_t.device)
            scale = torch.empty((rows, hidden // 32), dtype=fp8_e8m0, device=out_t.device)
            scale_ptr = scale.data_ptr()
        else:
            out = torch.empty_like(res_inp)
            scale, scale_ptr = None, 0
        ops.k5_ar_rms_tail_gfx1250(
            self._k5_ctx,
            res_inp.data_ptr(),
            w.data_ptr(),
            out.data_ptr(),
            res_out.data_ptr(),
            scale_ptr,
            rows,
            hidden,
            eps,
            gemma_norm,
            lamport_order,
            fp8_out,
            _K5_AR_MAXIT,
            rows_t.data_ptr(),
            w_t.data_ptr(),
            g.data_ptr(),
            0 if add is None else add.data_ptr(),
            tail.scale,
        )
        if fp8_out:
            return out, res_out, scale
        return out, res_out

    def k5_ar_errors(self) -> int:
        """Polls of k5_fused_ar_rms that timed out on this rank (synchronizes the device)."""
        return ops.k5_ar_errors_gfx1250(self._k5_ctx) if self._k5_ctx else 0

    def _ensure_ar2s(self) -> bool:
        """Whether the ar2s inbox is ready, allocating it on the first call that
        needs it. Every rank reaches this at the same call -- the routes that
        ask decide from shapes, dtypes and sizes only -- so the allocation and
        its IPC exchange stay collective. Under graph capture it is not
        allocated (the caller takes another route for that call); an eager
        call, such as the warmup forward, allocates it."""
        if self._ar2s_ctx:
            return True
        if self.disabled or getattr(self, "_ar2s_cap", 0) <= 0:
            return False
        if torch.cuda.is_current_stream_capturing():
            return False
        self._init_ar2s_rms(self._ar2s_world)
        return bool(self._ar2s_ctx)

    def _init_ar2s_rms(self, world_size: int):
        """Set up the pushed two-shot AR + RMSNorm (gfx1250, IPC transport):
        an RS + AG inbox of 2 x the per-launch cap and a flag buffer, both
        cached raw memory. The cap must be the same on every rank. Called by
        _ensure_ar2s on the first call routed here."""
        max_bytes = _ar2s_rms_max_bytes_env(world_size)
        if max_bytes <= 0:
            return
        _COARSE_GRAIN = 2 * 1024 * 1024
        rnd = lambda n: (n + _COARSE_GRAIN - 1) // _COARSE_GRAIN * _COARSE_GRAIN
        self._pool.create(
            "ar2s", rnd(ops.ar2s_rms_buffer_size_gfx1250(world_size, max_bytes)), raw_cached=True
        )
        self._pool.create("ar2s_flags", rnd(ops.ar2s_rms_flags_size_gfx1250()), raw_cached=True)
        data_ptrs = self._pool.open_peer_buffers("ar2s")
        flag_ptrs = self._pool.open_peer_buffers("ar2s_flags")
        # two blocks a CU: a row a block, a block waits only for its peers' twin
        grid = 2 * torch.cuda.get_device_properties(self.device).multi_processor_count
        self._ar2s_ctx = ops.init_ar2s_rms_gfx1250(
            self.rank, data_ptrs, flag_ptrs, max_bytes, grid
        )
        # every rank's flag buffer is clear before any rank's first push
        dist.barrier(group=self.group)
        logger.info(
            "Custom allreduce gfx1250 two-shot AR + RMSNorm: up to %d bytes a launch",
            max_bytes,
        )

    def ar2s_available(self) -> bool:
        """Whether the ar2s route can run now, allocating its inbox on first use
        (see _ensure_ar2s). Collective: call it on every rank at the same point."""
        return self._ensure_ar2s()

    def should_ar2s_rms(
        self, inp: torch.Tensor, res_inp: torch.Tensor, w: torch.Tensor, min_bytes: int
    ) -> bool:
        """Whether ar2s_fused_ar_rms takes this call: bf16, contiguous, a hidden
        of whole 256-element groups up to 8192, at least min_bytes. Shapes,
        dtypes and sizes only, so every rank decides the same."""
        if self.disabled or getattr(self, "_ar2s_cap", 0) <= 0:
            return False
        hidden = w.numel()
        nbytes = inp.numel() * inp.element_size()
        return (
            inp.dtype == torch.bfloat16
            and res_inp.dtype == w.dtype == inp.dtype
            and inp.dim() == 2
            and inp.shape[-1] == res_inp.shape[-1] == hidden
            and res_inp.shape == inp.shape
            and inp.is_contiguous()
            and res_inp.is_contiguous()
            and w.is_contiguous()
            and hidden % 256 == 0
            and hidden <= 8192
            and nbytes >= min_bytes
            and self._ensure_ar2s()
        )

    def ar2s_fused_ar_rms(
        self,
        inp: torch.Tensor,
        res_inp: torch.Tensor,
        w: torch.Tensor,
        eps: float,
        gemma_norm: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pushed two-shot all-reduce + residual add + RMSNorm. Returns (out,
        residual_out). Rows beyond one launch's inbox are split into balanced
        launches. Runs the same eager and in a captured graph."""
        rows, hidden = inp.shape
        inp = _lamport_aligned(inp)
        res_inp = _lamport_aligned(res_inp)
        w = _lamport_aligned(w)
        out = torch.empty_like(inp)
        res_out = torch.empty_like(inp)
        mr = self._ar2s_max_rows.get(hidden)
        if mr is None:
            mr = self._ar2s_max_rows[hidden] = ops.ar2s_rms_max_rows_gfx1250(self._ar2s_ctx, hidden)
        n_launch = -(-rows // mr)
        step = -(-rows // n_launch)
        # 16-byte aligned sub-launches: hidden is a multiple of 256
        for s in range(0, rows, step):
            e = min(rows, s + step)
            ops.ar2s_rms_gfx1250(
                self._ar2s_ctx,
                inp[s:e].data_ptr(),
                res_inp[s:e].data_ptr(),
                w.data_ptr(),
                out[s:e].data_ptr(),
                res_out[s:e].data_ptr(),
                e - s,
                hidden,
                eps,
                gemma_norm,
            )
        return out, res_out

    def ar2s_fused_ar_rms_ex(
        self,
        inp: torch.Tensor,
        res_inp: torch.Tensor,
        w: torch.Tensor,
        eps: float,
        gemma_norm: bool = False,
        fp8_out: bool = False,
        sp_residual: bool = False,
        aux_residual: bool = False,
        grid: int = 0,
    ):
        """ar2s_fused_ar_rms with options. ``fp8_out``: return (E4M3 out,
        residual_out, row-major E8M0 scale [rows, hidden // 32]), the bytes of
        per_1x32_mx_quant_hip(fp8, e8m0) over the bf16 out, without writing it.
        ``sp_residual``: each rank reads ``res_inp`` and writes residual_out
        only on the rows it owns (``ar2s_sp_own_rows``); the normed out is whole
        on every rank and bit-identical to the replicated path's.
        ``aux_residual`` (with ``sp_residual``, bf16): no norm; returns the whole
        residual_out ``all_reduce(inp) + res_inp`` on every rank from a
        sequence-parallel ``res_inp`` (only its own rows read), the bits the
        replicated path writes to residual_out. Rows beyond one launch are split as
        ar2s_fused_ar_rms splits them."""
        rows, hidden = inp.shape
        inp = _lamport_aligned(inp)
        res_inp = _lamport_aligned(res_inp)
        w = _lamport_aligned(w)
        res_out = torch.empty_like(inp)
        if aux_residual:
            assert sp_residual and not fp8_out
            out = out_q = out_s = None
        elif fp8_out:
            out = None
            out_q = torch.empty((rows, hidden), dtype=fp8, device=inp.device)
            out_s = torch.empty(
                (rows, hidden // 32), dtype=torch.uint8, device=inp.device
            )
        else:
            out = torch.empty_like(inp)
            out_q = out_s = None
        for s, e in self.ar2s_launch_rows(rows, hidden):
            ops.ar2s_rms_ex_gfx1250(
                self._ar2s_ctx,
                inp[s:e].data_ptr(),
                res_inp[s:e].data_ptr(),
                w.data_ptr(),
                0 if out is None else out[s:e].data_ptr(),
                res_out[s:e].data_ptr(),
                0 if out_q is None else out_q[s:e].data_ptr(),
                0 if out_s is None else out_s[s:e].data_ptr(),
                e - s,
                hidden,
                eps,
                gemma_norm,
                fp8_out,
                sp_residual,
                aux_residual,
                grid,
            )
        if aux_residual:
            return res_out
        if fp8_out:
            from aiter.utility.dtypes import fp8_e8m0

            return out_q, res_out, out_s.view(fp8_e8m0)
        return out, res_out

    def ar2s_fused_ar_rms_moe(
        self,
        inp: torch.Tensor,
        res_inp: torch.Tensor,
        w: torch.Tensor,
        eps: float,
        gemma_norm: bool = False,
        grid: int = 0,
    ):
        """The sequence-parallel AR + residual add + RMSNorm of ``ar2s_fused_ar_rms_ex(
        sp_residual=True)`` for a MiniMax-M3 MoE layer: the owner quantizes its normalized
        rows to the layer's inputs and the all-gather carries those (9600 B a row at hidden
        6144 against 12288 B of bf16). TP2 / TP4, hidden % 512 == 0. Returns

          x_own  [own rows, hidden] bf16: this rank's normalized rows (``ar2s_sp_own_rows``,
                 launch by launch, compact): the router's input
          res    [rows, hidden] bf16: residual_out, the own rows only (as sp_residual)
          q8, s8 [rows, hidden] E4M3, [rows, hidden // 32] E8M0: the shared expert's MXFP8
                 input, ATOM quantize_fp8's bytes (amax floored at 1e-10)
          q4, s4 [rows, hidden // 2] uint8, [rows, hidden // 32] E8M0: the routed experts'
                 MXFP4 A1 (row-major), the bytes the FlyDSL MoE A1 quant writes

        q8 / s8 / q4 / s4 are whole on every rank. Rows beyond one launch are split as
        ar2s_fused_ar_rms splits them."""
        from aiter.utility.dtypes import fp8_e8m0

        rows, hidden = inp.shape
        inp = _lamport_aligned(inp)
        res_inp = _lamport_aligned(res_inp)
        w = _lamport_aligned(w)
        dev = inp.device
        res_out = torch.empty_like(inp)
        q8 = torch.empty((rows, hidden), dtype=fp8, device=dev)
        s8 = torch.empty((rows, hidden // 32), dtype=torch.uint8, device=dev)
        q4 = torch.empty((rows, hidden // 2), dtype=torch.uint8, device=dev)
        s4 = torch.empty((rows, hidden // 32), dtype=torch.uint8, device=dev)
        launches = self.ar2s_launch_rows(rows, hidden)
        own_counts = []
        for s, e in launches:
            r = -(-(e - s) // self.world_size)
            a = s + self.rank * r
            own_counts.append(max(0, min(e, a + r) - a))
        x_own = torch.empty((sum(own_counts), hidden), dtype=inp.dtype, device=dev)
        off = 0
        for (s, e), m in zip(launches, own_counts):
            ops.ar2s_rms_moe_gfx1250(
                self._ar2s_ctx,
                inp[s:e].data_ptr(),
                res_inp[s:e].data_ptr(),
                w.data_ptr(),
                x_own[off : off + m].data_ptr() if m else 0,
                res_out[s:e].data_ptr(),
                q8[s:e].data_ptr(),
                s8[s:e].data_ptr(),
                q4[s:e].data_ptr(),
                s4[s:e].data_ptr(),
                e - s,
                hidden,
                eps,
                gemma_norm,
                grid,
            )
            off += m
        return x_own, res_out, q8, s8.view(fp8_e8m0), q4, s4.view(fp8_e8m0)

    def ar2s_sp_gather_rows(
        self, own_parts: list[torch.Tensor], rows: int, hidden: int, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """All-gather of a per-row tensor computed on this rank's own rows: ``own_parts[i]``
        holds the rows of launch i's own chunk (``ar2s_sp_own_rows``), padded to the launch's
        chunk height ceil(launch rows / world) (the pad rows are dropped). Returns
        [rows, *row_shape], every row from its owner, on every rank: one Lamport one-shot
        all-gather a launch (exact for non-16-bit dtypes; the parts must be contiguous with
        whole 16 B rows). Runs the same eager and in a captured graph."""
        launches = self.ar2s_launch_rows(rows, hidden)
        assert len(own_parts) == len(launches)
        row_shape = tuple(own_parts[0].shape[1:])
        # a launch's gather spans world * chunk >= its rows: up to world - 1 pad rows run into
        # the next launch's first rows, which its own gather (later on the stream) rewrites
        span = max(s + self.world_size * p.shape[0] for (s, _), p in zip(launches, own_parts))
        if out is None or out.shape[0] < span:
            out = torch.empty((max(span, rows),) + row_shape, dtype=own_parts[0].dtype, device=own_parts[0].device)
        for (s, e), p in zip(launches, own_parts):
            assert p.shape[0] == -(-(e - s) // self.world_size) and p.is_contiguous()
            self.lamport_all_gather(p, 0, out=out[s : s + self.world_size * p.shape[0]])
        return out[:rows]

    def ar2s_launch_rows(self, rows: int, hidden: int) -> list[tuple[int, int]]:
        """The [start, end) row ranges of the balanced launches ar2s splits
        ``rows`` into (one when they fit one inbox)."""
        if not self._ensure_ar2s():
            raise RuntimeError("ar2s_launch_rows: the ar2s inbox is not set up (ar2s_available() first)")
        mr = self._ar2s_max_rows.get(hidden)
        if mr is None:
            mr = self._ar2s_max_rows[hidden] = ops.ar2s_rms_max_rows_gfx1250(
                self._ar2s_ctx, hidden
            )
        n_launch = -(-rows // mr)
        step = -(-rows // n_launch)
        return [(s, min(rows, s + step)) for s in range(0, rows, step)]

    def ar2s_sp_own_rows(self, rows: int, hidden: int) -> list[tuple[int, int]]:
        """The rows whose residual this rank keeps under ``sp_residual``: in
        each launch, chunk ``rank`` of ceil(launch rows / world) rows."""
        own = []
        for s, e in self.ar2s_launch_rows(rows, hidden):
            r = -(-(e - s) // self.world_size)
            a, b = s + self.rank * r, min(e, s + (self.rank + 1) * r)
            if a < b:
                own.append((a, b))
        return own

    # TODO: the gfx9 lamport init, lamport all_reduce only for now; it also
    # sets up lamport AR + RMSNorm once gfx9 has it, see the TODO above
    # _init_lamport_ar_rms.
    def _initLamport(self, world_size: int):
        """Set up the lamport one-shot / two-shot path of all_reduce, which
        all_reduce_add also takes with the add fused (lamportAllReduceAdd).

        On by default on the gfx9 archs in _LAMPORT_GFX with 2, 4 or 8 ranks;
        AITER_CUSTOM_AR_DISABLE_LAMPORT=1 keeps the original dispatch there.
        gfx1250 never gets here and never reads the env var. The size ranges
        it covers (one-shot, then two-shot up to 2MB at TP2, 1MB at TP4 / TP8) are
        CustomAllreduce::lamportKernel in custom_all_reduce.cuh. The buffer is
        ops.lamportBufferSize, 16-27MB of uncached IPC memory per rank.
        Every rank must agree: a rank that took the lamport kernel while a peer
        did not would hang both, so the verdict is AND-ed over the group.
        """
        # arch first, so the env var is only read on a lamport arch
        wanted = (
            _runtime_gfx() in _LAMPORT_GFX
            and world_size in (2, 4, 8)
            and not env_flag(_DISABLE_LAMPORT_ENV)
        )
        if not self._all_reduce_and(wanted):
            if wanted:
                logger.warning(
                    "Custom allreduce lamport path is off: another rank has it "
                    "disabled (%s, arch or world size).",
                    _DISABLE_LAMPORT_ENV,
                )
            return
        # Uncached for the same reason as the meta buffer; >= 2 MB (coarse
        # grained) so the IPC handle always exports, see the comment above.
        _COARSE_GRAIN = 2 * 1024 * 1024
        size = ops.lamportBufferSize(world_size)
        size = (size + _COARSE_GRAIN - 1) // _COARSE_GRAIN * _COARSE_GRAIN
        self._pool.create("lamport", size, uncached=True)
        handles, offsets = self._pool.get_ipc_meta("lamport")
        ops.initLamport(
            self._ptr,
            self._pool["lamport"].data_ptr,
            [h.data_ptr() for h in handles],
            offsets,
        )
        # initLamport fills this rank's inboxes with the sentinel; every rank
        # must be done before any rank sends its first round.
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)
        self.lamport_enabled = True
        logger.info(
            "Custom allreduce lamport path on (%d MiB buffer); set %s=1 to disable",
            size >> 20,
            _DISABLE_LAMPORT_ENV,
        )

    def lamportAllReduceAdd(
        self, inp: torch.Tensor, other: torch.Tensor, kernel: int = 0
    ) -> torch.Tensor:
        """gfx9: all-reduce of inp + other with the add fused into the lamport
        kernel (each pack loaded as inp + other rounded to the dtype), bit for
        bit all_reduce(inp + other). all_reduce_add takes it with kernel 0 where
        all_reduce(inp + other) would run a lamport kernel (see
        CudaCommunicator.shouldLamportAllReduceAdd). kernel 0 takes the kernel
        all_reduce would pick for this size (raises outside the lamport
        ranges); 1 one-shot (up to 640KB) and 2 two-shot (up to 2MB, whole 16B
        packs per rank) force one, for tests and tuning. Every rank must make
        the same call; neither operand needs IPC registration, so it runs the
        same eager, in warmup and in a captured graph."""
        if not self.lamport_enabled:
            raise RuntimeError(
                "lamportAllReduceAdd needs the lamport path (_initLamport)"
            )
        if other.shape != inp.shape or other.dtype != inp.dtype:
            raise ValueError(
                "lamportAllReduceAdd: other must match inp's shape and dtype"
            )
        out = torch.empty_like(inp)
        ops.lamportAllReduceAdd(
            self._ptr,
            _lamport_aligned(inp.contiguous()),
            _lamport_aligned(other.contiguous()),
            out,
            kernel,
        )
        return out

    def shouldLamportAllReduceAdd(
        self,
        inp: torch.Tensor,
        other: torch.Tensor,
        use_new: bool = True,
        open_fp8_quant: bool = False,
        prefill_support: bool = False,
    ) -> bool:
        """gfx9: whether custom_all_reduce(inp + other), reached through
        should_custom_plain_ar, would run a lamport kernel, so that
        lamportAllReduceAdd(inp, other) runs that same kernel with the add
        fused. CudaCommunicator.shouldLamportAllReduceAdd adds the paths
        all_reduce tries before this one.

        Shapes, dtypes, sizes and flags only, so every rank decides the same:
        the kernel waits for its peers, a rank taking another path would hang
        them.
        """
        if self.disabled or not self.lamport_enabled:
            return False
        if not (
            inp.dtype in (torch.float16, torch.bfloat16)
            and other.dtype == inp.dtype
            and other.shape == inp.shape
            and inp.is_contiguous()
            and other.is_contiguous()
        ):
            return False
        # the lamport kernels run only with use_new; with open_fp8_quant an
        # fp16 message may take the fp8 kernel instead (useFp8Quant in
        # custom_all_reduce.cu), so fp16 with it is left to all_reduce
        if not use_new or (open_fp8_quant and inp.dtype == torch.float16):
            return False
        # The FlyDSL gates look at the address. all_reduce would see the sum,
        # a fresh 16B-aligned tensor, so they see one too.
        probe = inp if inp.data_ptr() % 16 == 0 else torch.empty_like(inp)
        return (
            self.should_custom_plain_ar(probe, prefill_support)
            and not self._should_fly_oneshot(probe, use_new, open_fp8_quant)
            and ops.lamportKernel(self._ptr, inp.numel()) != 0
        )

    @property
    def enable_register_for_capturing(self) -> bool:
        """Whether a collective captured now binds its input directly (the
        registered path) instead of staging it through the copy-in pool.
        Outside capture() this is the __init__ decision, or False once a host
        has opted out."""
        return self._register_for_capturing

    @enable_register_for_capturing.setter
    def enable_register_for_capturing(self, value: bool) -> None:
        # A host may opt out after __init__; ATOM forces copy-in for PIECEWISE
        # graphs. capture() keeps that choice instead of re-deriving the path
        # from the constructor argument. Setting True only withdraws the
        # opt-out: it cannot enable a path __init__ ruled out.
        if self._IS_CAPTURING:
            raise RuntimeError(
                "Set enable_register_for_capturing before capture(): changing "
                "it inside the capture window would switch this rank's path "
                "without the other ranks."
            )
        self._register_for_capturing_opt_out = not value
        self._register_for_capturing = bool(value) and self._register_for_capturing_init

    @contextmanager
    def capture(self):
        """
        The main responsibility of this context manager is the
        flush_graph_buffers call at the end of the context.
        It records all the buffer addresses used in the CUDA graph.
        """
        prev_register = self._register_for_capturing
        if not self.disabled and not self._use_vmm:
            self._register_for_capturing = self._agree_capture_path()
        try:
            self._IS_CAPTURING = True
            try:
                # The pull schedule reads the graph's inputs in place: it
                # registers them when the capture ends, the same IPC export the
                # registered custom-allreduce path uses. Only take that path when
                # _agree_capture_path() (above) agreed to it on every rank: when
                # expandable_segments is on or the host opted out
                # (enable_register_for_capturing=False, e.g. ATOM's PIECEWISE
                # graphs), self._register_for_capturing is False and pull must
                # decline every call instead of registering unexportable
                # pointers, exactly like the registered path does.
                fly_pull = getattr(self, "_fly_pull", None)
                with (
                    fly_pull.capture()
                    if fly_pull is not None and self._register_for_capturing
                    else nullcontext()
                ):
                    yield
            finally:
                self._IS_CAPTURING = False
            # A failed capture is discarded; registering its buffers would
            # only exchange a partial, possibly rank-dependent set.
            if not self.disabled:
                self._pool.flush_graph_buffers(self._ptr)
        finally:
            self._register_for_capturing = prev_register

    def _agree_capture_path(self) -> bool:
        """Decide the capture path from the live allocator state and any host
        opt-out, on every rank.

        The registered path is used only if every rank can take it: the choice
        changes the kernel's input source and the graph-buffer count, so ranks
        that split would mismatch at flush and read the wrong peer buffers on
        replay. Copy-in is always safe, so any dissent falls back to it.
        """
        # Set from the constructor argument and arch, so every rank takes part
        # in the exchange or none does. A host opt-out is only a vote: ranks
        # that differ on it fall back to copy-in instead of hanging.
        if not self._register_for_capturing_requested:
            return False
        decisions = self._pool.all_gather_object(
            not self._register_for_capturing_opt_out
            and not _expandable_segments_enabled()
        )
        agreed = all(decisions)
        if len(set(decisions)) > 1:
            logger.warning(
                "Ranks disagree on the custom-allreduce capture path "
                "(registered per rank: %s; expandable_segments off and "
                "no host opt-out). Using copy-in on every rank.",
                decisions,
            )
        elif agreed and not self.enable_register_for_capturing:
            logger.info(
                "expandable_segments is off at capture time; using the "
                "registered custom-allreduce capture path (no staging copy)."
            )
        elif not agreed and self.enable_register_for_capturing:
            logger.info(
                "expandable_segments is on at capture time; using the "
                "copy-in custom-allreduce capture path."
            )
        return agreed

    def _capture_registered(self, inp: torch.Tensor) -> bool:
        """Whether a collective captured now may bind *inp* directly.

        Raises if the registered path is on but *inp* cannot be IPC-exported,
        e.g. it was allocated while expandable_segments were still on. Every
        rank then fails at the same collective, since capture() agreed on the
        path and hosts allocate the same way on every rank.
        """
        if not self.enable_register_for_capturing:
            return False
        if not _ipc_exportable(inp.data_ptr()):
            raise RuntimeError(
                "Custom allreduce is capturing on the registered path, but a "
                "collective buffer cannot be IPC-exported. It was most likely "
                "allocated while expandable_segments were on (issue #4174). "
                "Allocate every collective buffer inside the capture window, "
                "after expandable_segments are turned off."
            )
        return True

    def register_input_buffer(self, inp: torch.Tensor):
        """Register an external tensor as an IPC input buffer."""
        # No-op on symm_mem: it cannot share an external tensor (see
        # _SymmMemBufferProxy.get_external_ipc_meta), and symm_mem always
        # reduces through the copy-in pool, which never looks up an externally
        # registered buffer. Callers that register anyway, such as ATOM's
        # signal tensor, keep working.
        if self._use_symm_mem:
            logger.warning("symm_mem: register_input_buffer is a no-op")
            return
        # Branch on transport: VMM returns a raw peer-ptr list; IPC (old-arch
        # and gfx1250 kernels) returns handles + offsets.
        if self._use_vmm:
            all_ptrs = self._pool.get_external_ipc_meta(inp)
            self._ops_register_input_buffer(self._ptr, inp.data_ptr(), all_ptrs)
        else:
            handles, offsets = self._pool.get_external_ipc_meta(inp)
            self._ops_register_input_buffer(
                self._ptr, inp.data_ptr(), [h.data_ptr() for h in handles], offsets
            )

    def register_output_buffer(self, out: torch.Tensor):
        """Register an external tensor as an IPC output buffer."""
        if self._use_symm_mem:  # no-op, see register_input_buffer
            logger.warning("symm_mem: register_output_buffer is a no-op")
            return
        if self._use_vmm:
            all_ptrs = self._pool.get_external_ipc_meta(out)
            self._ops_register_output_buffer(self._ptr, out.data_ptr(), all_ptrs)
        else:
            handles, offsets = self._pool.get_external_ipc_meta(out)
            self._ops_register_output_buffer(
                self._ptr, out.data_ptr(), [h.data_ptr() for h in handles], offsets
            )

    def register_graph_buffers(self):
        """Batch-register graph-captured buffer addresses."""
        self._pool.flush_graph_buffers(self._ptr)

    # Group sizes the all-gather, all-gatherv and reduce-scatter kernels are
    # built for off gfx1250; the all-reduce also runs at 6.
    _GATHER_SCATTER_WORLD_SIZES: ClassVar[tuple[int, ...]] = (2, 4, 8)

    def _has_gather_scatter_kernel(self) -> bool:
        return (
            self._is_gfx1250
            or self.world_size in CustomAllreduce._GATHER_SCATTER_WORLD_SIZES
        )

    def _fits_custom_size(
        self, inp: torch.Tensor, max_bytes: int, min_bytes: int = 0
    ) -> bool:
        """Size gate shared by all-reduce and reduce-scatter: custom kernels
        take inputs in (min_bytes, max_bytes]. max_bytes 0 turns the op off."""
        if self.disabled:
            return False
        inp_size = inp.numel() * inp.element_size()
        # custom allreduce requires input byte size to be multiples of 16
        if inp_size % 16 != 0:
            return False
        if max_bytes <= 0:
            return False
        # gfx1250 groups above 8 ranks are allgather-only.
        if self.world_size not in CustomAllreduce._SUPPORTED_WORLD_SIZES:
            return False
        if inp_size <= min_bytes:
            return False
        # for 4 or more non NVLink-capable GPUs, custom allreduce provides
        # little performance improvement over NCCL.
        if self.world_size == 2 or self.fully_connected:
            return inp_size <= max_bytes
        return False

    def _fits_custom_ar_size(self, inp: torch.Tensor, prefill_support: bool = False):
        # AITER_CUSTOM_AR_MAX_SIZE / AITER_CUSTOM_AR_MIN_SIZE window. Prefill
        # is also bounded by half the pool on gfx9, where the 2-stage write
        # mode uses the 2x tmp region (see _resolve_custom_sizes).
        max_bytes = (
            self._car_prefill_max_size if prefill_support else self._car_max_size
        )
        return self._fits_custom_size(inp, max_bytes, self._car_min_size)

    def _should_fly_oneshot(
        self, inp: torch.Tensor, use_new: bool, open_fp8_quant: bool
    ) -> bool:
        """Whether the FlyDSL one-shot should serve *inp*. Never raises."""

        if self._fly_oneshot is None:
            return False
        if open_fp8_quant or not use_new:
            return False
        nbytes = eligible_payload_bytes(inp, device=self.device)
        if nbytes is None:
            return False
        return self._fly_window.contains(nbytes)

    def should_custom_ar(self, inp: torch.Tensor, prefill_support: bool = False):
        # The all-reduce kernels raise on any other dtype.
        return (
            inp.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and self._fits_custom_ar_size(inp, prefill_support)
            and is_weak_contiguous(inp)
        )

    def should_custom_plain_ar(
        self, inp: torch.Tensor, prefill_support: bool = False
    ) -> bool:
        """should_custom_ar for plain all-reduce (CudaCommunicator.all_reduce).

        On gfx1250 with AITER_CUSTOM_AR_MAX_SIZE unset, inputs above the
        measured RCCL crossover go to RCCL (_resolve_plain_ar_max_size), except
        those the Lamport all-reduce takes (select_lamport_ar): that crossover
        is the meta-buffer kernels' (the LL one-shot, then the pull), and the
        Lamport kernels stay ahead of RCCL up to world_size x the Lamport cap.
        The fused paths keep should_custom_ar.
        """
        if not self.should_custom_ar(inp, prefill_support):
            return False
        return (
            inp.numel() * inp.element_size() <= self._plain_ar_max_size
            or self.select_lamport_ar(inp) is not None
        )

    def can_fuse_ar_rms(
        self, inp: torch.Tensor, hidden_dim: int, out_hidden_dim: int
    ) -> bool:
        """Whether fused_ar_rms (and its per-token quant form) has a kernel here."""
        if not self._is_gfx1250:
            return True
        # gfx1250 has the contiguous, unpadded one-stage kernel only: one thread
        # per 16 bytes of the row, at most 1024 threads.
        row_bytes = hidden_dim * inp.element_size()
        return (
            inp.dtype in (torch.float16, torch.bfloat16)
            and inp.is_contiguous()
            and inp.shape[-1] == hidden_dim == out_hidden_dim
            and row_bytes % 16 == 0
            and row_bytes // 16 <= 1024
        )

    def should_fuse_ar_rms(
        self, inp: torch.Tensor, hidden_dim: int, out_hidden_dim: int
    ) -> bool:
        """Whether fused_ar_rms beats all-reduce followed by RMSNorm here."""
        if not self.can_fuse_ar_rms(inp, hidden_dim, out_hidden_dim):
            return False
        # The gfx1250 fused kernel syncs through the barrier. In the LL range,
        # the LL all-reduce plus a separate RMSNorm is faster.
        return (
            not self._is_gfx1250
            or inp.numel() * inp.element_size() > _GFX1250_LL_MAX_BYTES
        )

    def should_lamport_ar_rms(
        self,
        inp: torch.Tensor,
        res_inp: torch.Tensor,
        w: torch.Tensor,
        out_hidden_dim: int,
    ) -> bool:
        """Whether lamport_fused_ar_rms takes this call (gfx1250, IPC transport).

        Depends only on shapes, dtypes and the size cap, never the operands'
        addresses, so every rank decides the same; the kernel waits for its
        peers, a rank taking another path would hang them.
        """
        if self.disabled or self._lamport_max_bytes <= 0:
            return False
        hidden = w.numel()
        nbytes = inp.numel() * inp.element_size()
        return (
            inp.dtype in (torch.float16, torch.bfloat16)
            and res_inp.dtype == w.dtype == inp.dtype
            and inp.is_contiguous()
            and res_inp.is_contiguous()
            and w.is_contiguous()
            and inp.shape[-1] == res_inp.shape[-1] == hidden == out_hidden_dim
            and res_inp.numel() == inp.numel()
            and hidden % _LAMPORT_AR_RMS_HIDDEN_GRAIN == 0
            and hidden <= _LAMPORT_AR_RMS_MAX_HIDDEN
            and 0 < nbytes <= self._lamport_max_bytes
        )

    def lamport_fused_ar_rms(
        self,
        inp: torch.Tensor,
        res_inp: torch.Tensor,
        w: torch.Tensor,
        eps: float,
        gemma_norm: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Lamport one-shot all-reduce + residual add + RMSNorm.

        Returns (out, residual_out), bit for bit those of fused_ar_rms. Needs
        no registered input, so it runs the same eager, in warmup and in a
        captured graph. Check should_lamport_ar_rms first.
        """
        out = torch.empty_like(inp)
        res_out = torch.empty_like(inp)
        ops.fused_allreduce_rmsnorm_lamport_gfx1250(
            self._ptr,
            _lamport_aligned(inp),
            _lamport_aligned(res_inp),
            res_out,
            out,
            _lamport_aligned(w),
            eps,
            gemma_norm,
        )
        return out, res_out

    def lamport_fused_ar_rms_quant(
        self,
        inp: torch.Tensor,
        res_inp: torch.Tensor,
        w: torch.Tensor,
        eps: float,
        gemma_norm: bool = False,
        emit_bf16: bool = False,
        quant: ar_rms_quant.GroupQuant | None = None,
    ):
        """lamport_fused_ar_rms with a quant in the same kernel.

        ``quant`` None: the per-token FP8 quant. Returns (out, residual_out,
        scale), and the bf16/fp16 output with emit_bf16, bit for bit those of
        custom_fused_ar_rms_quant.

        ``quant`` a group quant (ar_rms_quant.GroupQuant): ``quant.quant_dtype``
        out and row-major ``quant.scale_dtype`` scales (rows, hidden /
        group_size), the bytes of lamport_fused_ar_rms followed by that quant.
        The kernel has the MXFP8 one (the bytes of per_1x32_mx_quant_hip); its
        C++ entry picks the epilogue by the scale's layout, rejects other scales,
        and writes no bf16/fp16 output with it.

        Check should_lamport_ar_rms first.
        """
        if quant is None:  # per-token: one FP32 scale a row
            out_dtype, scale_dtype = fp8, torch.float32
            scale_shape = inp.shape[:-1] + (1,)
        elif emit_bf16:
            raise ValueError("emit_bf16 is per-token only")
        else:
            out_dtype, scale_dtype = quant.quant_dtype, quant.scale_dtype
            scale_shape = ar_rms_quant.scale_shape(quant, inp.shape)
        out = torch.empty(inp.shape, dtype=out_dtype, device=inp.device)
        res_out = torch.empty_like(inp)
        scale_out = torch.empty(scale_shape, dtype=scale_dtype, device=inp.device)
        bf16_out = torch.empty_like(inp) if emit_bf16 else None
        ops.fused_allreduce_rmsnorm_quant_lamport_gfx1250(
            self._ptr,
            _lamport_aligned(inp),
            _lamport_aligned(res_inp),
            res_out,
            out,
            scale_out,
            _lamport_aligned(w),
            eps,
            gemma_norm,
            0 if bf16_out is None else bf16_out.data_ptr(),
        )
        if emit_bf16:
            return out, res_out, scale_out, bf16_out
        return out, res_out, scale_out

    def should_lamport_ar_add(self, inp: torch.Tensor, other: torch.Tensor) -> bool:
        """Whether lamport_ar_add takes this call (gfx1250, IPC transport).

        Shapes, dtypes and the size cap only, never the operands' addresses, so
        every rank decides the same; the kernel waits for its peers, a rank
        taking another path would hang them.
        """
        if self.disabled or self._lamport_max_bytes <= 0:
            return False
        nbytes = inp.numel() * inp.element_size()
        return (
            inp.dtype in (torch.float16, torch.bfloat16)
            and other.dtype == inp.dtype
            and other.shape == inp.shape
            and inp.is_contiguous()
            and other.is_contiguous()
            and nbytes % 16 == 0
            and 0 < nbytes <= self._lamport_max_bytes
        )

    def lamport_ar_add(self, inp: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
        """Lamport one-shot all-reduce of inp + other on the AR + RMSNorm inbox,
        with the bits of all-reducing the materialized sum. Needs no registered
        input, so it runs the same eager and in a captured graph. Check
        should_lamport_ar_add first."""
        out = torch.empty_like(inp)
        ops.allreduce_add_lamport_gfx1250(
            self._ptr, _lamport_aligned(inp), _lamport_aligned(other), out
        )
        return out

    def should_lamport_ar(self, inp: torch.Tensor, two_shot: bool = False) -> bool:
        """Whether lamport_all_reduce(inp, two_shot) can take inp (gfx1250): the
        one-shot (fp16/bf16) up to the size cap, the two-shot (fp16/bf16/fp32)
        up to world_size x the cap. Shapes, dtypes and the size cap only, never
        the address, so every rank decides the same: the kernel waits for its
        peers, a rank taking another path would hang them."""
        if self.disabled or self._lamport_ar_max_bytes <= 0:
            return False
        nbytes = inp.numel() * inp.element_size()
        cap = self._lamport_ar_max_bytes * (self.world_size if two_shot else 1)
        dtypes = (torch.float16, torch.bfloat16)
        if two_shot:
            dtypes += (torch.float32,)
        return (
            inp.dtype in dtypes
            and inp.is_contiguous()
            and nbytes % 16 == 0
            and 0 < nbytes <= cap
        )

    def select_lamport_ar(self, inp: torch.Tensor) -> tuple[bool, bool] | None:
        """The Lamport kernel custom_all_reduce runs for inp: None for none,
        else (two_shot, split). fp16/bf16 take the one-shot up to
        _LAMPORT_AR_1SHOT_MAX_BYTES, fp32 the LL one-shot up to
        _LAMPORT_AR_FP32_LL_MAX_BYTES instead (None). Above that the two-shot,
        split in the world size's _LAMPORT_AR_SPLIT_BYTES range and fused
        elsewhere. Like should_lamport_ar, shapes, dtypes and the cap only, so
        every rank picks the same kernel."""
        if not self.should_lamport_ar(inp, two_shot=True):
            return None
        nbytes = inp.numel() * inp.element_size()
        one_shot_max = min(
            _LAMPORT_AR_1SHOT_MAX_BYTES.get(
                self.world_size, self._lamport_ar_max_bytes
            ),
            self._lamport_ar_max_bytes,
        )
        if inp.dtype == torch.float32:
            ll_max = _LAMPORT_AR_FP32_LL_MAX_BYTES.get(self.world_size, one_shot_max)
            if nbytes <= min(ll_max, _GFX1250_LL_MAX_BYTES):
                return None
        elif nbytes <= one_shot_max:
            return False, False
        lo, hi = _LAMPORT_AR_SPLIT_BYTES.get(self.world_size, (0, 0))
        return True, lo < nbytes <= hi

    def lamport_all_reduce(
        self, inp: torch.Tensor, two_shot: bool = False, split: bool = False
    ) -> torch.Tensor:
        """Lamport all-reduce on the AR + RMSNorm inbox: the one-shot, or with
        two_shot a reduce-scatter and an all-gather, one lane a pack (fused) or
        with split a wave group a step. All sum in fp32 in rank order, with the
        bits of the custom all-reduce. Needs no registered input, so it runs the
        same eager, in warmup and in capture. Check should_lamport_ar first."""
        out = torch.empty_like(inp)
        ops.allreduce_lamport_gfx1250(
            self._ptr, _lamport_aligned(inp), out, two_shot, split
        )
        return out

    def should_lamport_ag(self, inp: torch.Tensor, dim: int = 0) -> bool:
        """Whether custom_all_gather takes lamport_all_gather (gfx1250, IPC
        transport): a gather along dim 0 or the last dim, of whole 16B packs a
        row, up to the Lamport size cap. Timed on 4x gfx1250 in CUDA graphs, it
        beat the LL / barrier all-gather route and RCCL at every size up to the
        cap (TP2 16 MiB, TP4 8 MiB a rank): 1.08x for 16 MiB of int32 at TP2,
        1.3-1.6x at decode sizes, up to 3.6x.

        Shapes, dtypes and the size cap only, never the input's address, so
        every rank decides the same: the kernel waits for its peers, a rank
        taking another path would hang them. lamport_all_gather copies an
        unaligned input into the registered pool instead.
        """
        if self.disabled or self._lamport_max_bytes <= 0 or inp.dim() == 0:
            return False
        nbytes = inp.numel() * inp.element_size()
        row_bytes = nbytes if dim == 0 else inp.shape[-1] * inp.element_size()
        return (
            dim in (0, -1, inp.dim() - 1)
            and inp.is_contiguous()
            and row_bytes % 16 == 0
            and 0 < nbytes <= self._lamport_max_bytes
        )

    def lamport_all_gather(
        self, inp: torch.Tensor, dim: int = 0, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Lamport one-shot all-gather on the AR + RMSNorm inbox (see
        lamport_ag_gfx1250). Needs no registered input, so it runs the same
        eager, in warmup and in a captured graph. Check should_lamport_ag first.

        Bit for bit, except that a 0xffff half-word of an fp16/bf16 input comes
        out 0x7fff on every rank, a NaN either way: the codec follows the dtype,
        and other dtypes take the exact one. Integer or packed data viewed as
        fp16/bf16 can hold a 0xffff that is not a NaN, so gather it in a dtype
        of its own (int16, uint8, ...).
        """
        if out is None:
            out = torch.empty(
                self._allgather_out_shape(inp, dim), dtype=inp.dtype, device=inp.device
            )
        pool = self._pool["input"]
        ops.all_gather_lamport_gfx1250(
            self._ptr, inp, out, dim, pool.data_ptr, pool.max_size
        )
        return out

    def should_fuse_ar_residual(self, inp: torch.Tensor) -> bool:
        """Whether custom_all_reduce_residual beats all-reduce + add here."""
        key = (_runtime_gfx(), self.world_size)
        if key not in _AR_RESIDUAL_MAX_BYTES:
            return False
        max_bytes = _AR_RESIDUAL_MAX_BYTES[key]
        return max_bytes is None or inp.numel() * inp.element_size() <= max_bytes

    @property
    def has_old_arch_fused_kernels(self) -> bool:
        """Whether the per-group / MXFP4 quant and qk-norm fused kernels can run.

        They are built only into the old-arch module, whose ops cast ``_ptr`` to
        the old-arch ``CustomAllreduce``. On gfx1250 ``_ptr`` is the gfx1250
        class, so they would synchronize through the gfx1250 ``Signal`` with
        their own counters and release later gfx1250 barriers early.
        """
        return not self._is_gfx1250

    def _require_old_arch_fused_kernels(self, op: str) -> None:
        if not self.has_old_arch_fused_kernels:
            raise RuntimeError(f"{op} has no gfx1250 kernel")

    def should_custom_ar_bytes(self, inp: torch.Tensor, prefill_support: bool = False):
        """Return whether the tensor size fits custom AR even if it is strided.

        This is used by callers that can explicitly pack non-contiguous inputs
        into the pre-registered IPC buffer before launching the fused kernel.
        """
        return self._fits_custom_ar_size(inp, prefill_support)

    def should_custom_ag(self, inp: torch.Tensor):
        if self.disabled or not self._has_gather_scatter_kernel():
            return False
        inp_size = inp.numel() * inp.element_size()
        if inp_size % 16 != 0:
            return False
        if not is_weak_contiguous(inp):
            return False
        # AITER_CUSTOM_AG_MAX_SIZE caps the per-rank input; 0 turns custom
        # all-gather off. The default, max_size / (2 * world_size), predates
        # the env var and is kept as is.
        if self._cag_max_size <= 0:
            return False
        if self.world_size == 2 or self.fully_connected:
            return inp_size <= self._cag_max_size
        return False

    def all_reduce(
        self,
        inp: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        use_new: bool = True,
        open_fp8_quant: bool = False,
        registered_input: bool = False,
    ):
        """Performs an out-of-place all reduce.

        If registered is True, this assumes inp's pointer is already
        IPC-registered. Otherwise, inp is first copied into a pre-registered
        buffer.
        """
        if out is None:
            out = torch.empty_like(inp)
        elif (
            registered_input
            and not self._is_gfx1250
            and torch.cuda.is_current_stream_capturing()
        ):
            # The old-arch registered path records the output for export at
            # flush too. gfx1250 reads only its peers' inputs.
            self._capture_registered(out)
        assert is_weak_contiguous(out), "output tensor is not weak-contiguous"
        reg_inp = 0 if registered_input else self._pool["input"].data_ptr
        reg_inp_bytes = 0 if registered_input else self._pool["input"].max_size
        self._ops_all_reduce(
            self._ptr,
            inp,
            out,
            use_new,
            open_fp8_quant,
            reg_inp,
            reg_inp_bytes,
        )
        return out

    def uses_1stage_ar(
        self, inp: torch.Tensor, registered_input: bool | None = None
    ) -> bool:
        """Whether custom_all_reduce(inp) runs a one-shot kernel (lamport
        one-shot, LL, LL128 or 1-stage).

        Asks the kernel dispatch itself; gfx1250 has only one-shot kernels (LL
        and naive). ``registered_input`` defaults to what custom_all_reduce
        would pass right now.
        """
        if self.disabled:
            return False
        if self._is_gfx1250:
            return True
        if registered_input is None:
            registered_input = (
                self._IS_CAPTURING
                and torch.cuda.is_current_stream_capturing()
                and self.enable_register_for_capturing
            )
        return self._ops_all_reduce_one_shot(self._ptr, inp, registered_input)

    def all_reduce_residual(
        self,
        inp: torch.Tensor,
        residual: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        registered_input: bool = False,
    ):
        """Out-of-place all reduce followed by ``+ residual``.

        ``residual`` must be identical on every rank. Uses the same kernel
        switches as all_reduce, except LL.
        """
        assert residual.shape == inp.shape, "residual must match the input shape"
        if out is None:
            out = torch.empty_like(inp)
        elif registered_input and torch.cuda.is_current_stream_capturing():
            # Write mode records the output for export at flush, as in all_reduce.
            self._capture_registered(out)
        assert is_weak_contiguous(out), "output tensor is not weak-contiguous"
        assert is_weak_contiguous(residual), "residual tensor is not weak-contiguous"
        if self._ops_all_reduce_residual is None:
            raise NotImplementedError("all_reduce_residual has no gfx1250 kernel")
        reg_inp = 0 if registered_input else self._pool["input"].data_ptr
        reg_inp_bytes = 0 if registered_input else self._pool["input"].max_size
        self._ops_all_reduce_residual(
            self._ptr, inp, out, residual, reg_inp, reg_inp_bytes
        )
        return out

    def custom_all_reduce_residual(
        self, input: torch.Tensor, residual: torch.Tensor
    ) -> torch.Tensor | None:
        # None when custom allreduce is disabled, has no residual kernel
        # (gfx1250), the input is not contiguous (the kernels read it densely),
        # or fusing is not faster here (_AR_RESIDUAL_MAX_BYTES)
        if (
            self.disabled
            or self._ops_all_reduce_residual is None
            or not self.should_custom_ar(input)
            or not input.is_contiguous()
            or not self.should_fuse_ar_residual(input)
        ):
            return None
        if self._IS_CAPTURING:
            if torch.cuda.is_current_stream_capturing():
                return self.all_reduce_residual(
                    input,
                    residual,
                    registered_input=self._capture_registered(input),
                )
            return torch.zeros_like(input)
        return self.all_reduce_residual(input, residual, registered_input=False)

    def custom_all_reduce(
        self, input: torch.Tensor, use_new: bool = True, open_fp8_quant: bool = False
    ) -> torch.Tensor | None:
        # when custom allreduce is disabled, this will be None
        if self.disabled or not self.should_custom_ar(input):
            return None
        # gfx1250 within the custom window, up to world_size x the Lamport cap:
        # the Lamport one-shot (fp16/bf16) or two-shot, the same eager, in
        # warmup and in capture (the gfx1250 kernels ignore use_new and
        # open_fp8_quant, so does this)
        route = self.select_lamport_ar(input)
        if route is not None:
            return self.lamport_all_reduce(input, *route)
        if self._should_fly_oneshot(input, use_new, open_fp8_quant):
            out = torch.empty_like(input)
            self._fly_oneshot.allreduce(input, out)
            return out
        if self._IS_CAPTURING:
            if torch.cuda.is_current_stream_capturing():
                return self.all_reduce(
                    input,
                    use_new=use_new,
                    open_fp8_quant=open_fp8_quant,
                    registered_input=self._capture_registered(input),
                )
            else:
                # if warm up, mimic the allocation pattern
                # since custom allreduce is out-of-place
                return torch.zeros_like(input)
        else:
            # note: outside of cuda graph context,
            # custom allreduce incurs a cost of cudaMemcpy, which should
            # be small(<=1% of overall latency) compared to the performance
            # gains of using custom kernels
            return self.all_reduce(
                input,
                use_new=use_new,
                open_fp8_quant=open_fp8_quant,
                registered_input=False,
            )

    @property
    def supports_all_reduce_add(self) -> bool:
        return self._ops_all_reduce_add is not None

    def should_custom_ar_add(self, inp: torch.Tensor, addend: torch.Tensor) -> bool:
        # The kernels index both inputs by flat offset, so their layouts must
        # match; weak contiguity would admit e.g. a transposed addend.
        return (
            self.supports_all_reduce_add
            and self.should_custom_ar(inp)
            and addend.shape == inp.shape
            and addend.dtype == inp.dtype
            and inp.is_contiguous()
            and addend.is_contiguous()
            and inp.data_ptr() % 16 == 0
            and addend.data_ptr() % 16 == 0
        )

    def all_reduce_add(
        self,
        inp: torch.Tensor,
        addend: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        use_new: bool = True,
        open_fp8_quant: bool = False,
    ) -> torch.Tensor:
        """Out-of-place all-reduce of (inp + addend).

        Neither input needs to be IPC-registered: the small-message kernels
        read them locally, and the other paths stage the sum into the
        pre-registered input buffer. inp, addend and out must be contiguous.
        """
        if out is None:
            out = torch.empty_like(inp, memory_format=torch.contiguous_format)
        for name, t in (("inp", inp), ("addend", addend), ("out", out)):
            if not t.is_contiguous():
                raise ValueError(f"all_reduce_add: {name} must be contiguous")
        if any(t.shape != inp.shape or t.dtype != inp.dtype for t in (addend, out)):
            raise ValueError(
                "all_reduce_add: inp, addend and out shapes and dtypes must match"
            )
        self._ops_all_reduce_add(
            self._ptr,
            inp,
            addend,
            out,
            use_new,
            open_fp8_quant,
            self._pool["input"].data_ptr,
            self._pool["input"].max_size,
        )
        return out

    def custom_all_reduce_add(
        self,
        input: torch.Tensor,
        addend: torch.Tensor,
        use_new: bool = True,
        open_fp8_quant: bool = False,
    ) -> torch.Tensor | None:
        if self.disabled or not self.should_custom_ar_add(input, addend):
            return None
        if self._IS_CAPTURING and not torch.cuda.is_current_stream_capturing():
            # warm up: mimic the allocation pattern
            return torch.zeros_like(input)
        return self.all_reduce_add(
            input, addend, use_new=use_new, open_fp8_quant=open_fp8_quant
        )

    # reduce_scatter split_dim enum — must match `aiter::ReduceScatterSplitDim`
    # in csrc/include/custom_all_reduce.cuh.
    _RS_SPLIT_FIRST = 0
    _RS_SPLIT_LAST = 1
    _RS_SPLIT_MID = 2

    @staticmethod
    def _compute_rs_args(shape, dim: int, numel: int):
        """Collapse `shape` around the scatter dim into the canonical
        (m, n, k, split_dim) the C++ dispatcher expects. `dim` must be
        already normalized to [0, len(shape))."""
        ndim = len(shape)
        if dim == 0:
            return 0, 0, numel, CustomAllreduce._RS_SPLIT_FIRST
        if dim == ndim - 1:
            n = 1
            for s in shape[:-1]:
                n *= s
            return 0, n, shape[-1], CustomAllreduce._RS_SPLIT_LAST
        m = 1
        for s in shape[:dim]:
            m *= s
        k = 1
        for s in shape[dim + 1 :]:
            k *= s
        return m, shape[dim], k, CustomAllreduce._RS_SPLIT_MID

    def should_custom_rs(self, inp: torch.Tensor, dim: int) -> bool:
        """Return True iff the custom reduce_scatter kernel can handle
        (inp, dim). Mirrors the C++ dispatch's hard requirements:

          - the custom size gates, with AITER_CUSTOM_RS_MAX_SIZE as the cap,
            and a weak-contiguous input
          - inp.shape[dim_normalized] % world_size == 0
          - for dim == 0 (first-dim split) the flattened input must be
            vectorizable: numel % (world_size * pack_size) == 0; there is
            no naive fallback for the first-dim kernel and the framework is
            expected to route to an external lib in that case.
            (last/mid-dim kernels have naive fallbacks built in.)
        """
        if not self._has_gather_scatter_kernel():
            return False
        # AITER_CUSTOM_RS_MAX_SIZE; the AR cutoffs do not apply.
        first_dim = dim in (0, -inp.dim())
        max_size = self._crs_first_dim_max_size if first_dim else self._crs_max_size
        if not self._fits_custom_size(inp, max_size):
            return False
        if not is_weak_contiguous(inp):
            return False
        ndim = inp.dim()
        if dim < 0:
            dim += ndim
        if dim < 0 or dim >= ndim:
            return False
        if inp.shape[dim] % self.world_size != 0:
            return False
        if dim == 0:
            pack_size = 16 // inp.element_size()
            if inp.numel() % (self.world_size * pack_size) != 0:
                return False
        return True

    def reduce_scatter(
        self,
        inp: torch.Tensor,
        out: torch.Tensor,
        dim: int = 0,
        *,
        registered: bool = False,
    ):
        assert is_weak_contiguous(out), "output tensor is not weak-contiguous"
        ndim = inp.dim()
        if dim < 0:
            dim += ndim
        m, n, k, split_dim = self._compute_rs_args(tuple(inp.shape), dim, inp.numel())
        reg = 0 if registered else self._pool["input"].data_ptr
        reg_bytes = 0 if registered else self._pool["input"].max_size
        self._ops_reduce_scatter(
            self._ptr,
            inp,
            out,
            m,
            n,
            k,
            split_dim,
            reg,
            reg_bytes,
        )

    def custom_reduce_scatter(
        self, input: torch.Tensor, output: torch.Tensor, dim: int = 0
    ) -> torch.Tensor | None:
        # when custom allreduce is disabled or this shape/dim is unsupported,
        # this will be None and the caller is expected to fall back to an
        # external reduce_scatter implementation (NCCL / pynccl / torch.dist).
        if self.disabled or not self.should_custom_rs(input, dim):
            return None
        if self._IS_CAPTURING:
            if torch.cuda.is_current_stream_capturing():
                # Peers read the input in place if capture() agreed on the
                # registered path; otherwise it is staged in the pre-registered
                # pool (see enable_register_for_capturing in __init__).
                return self.reduce_scatter(
                    input, output, dim, registered=self._capture_registered(input)
                )
            else:
                # Warmup forward (pre-capture): run the REAL reduce_scatter via
                # the copy-in path. Unlike custom_all_reduce, returning zeros
                # here corrupts DeepSeek-V4 hash-routed MoE accuracy (~5pp GSM8K
                # drop) — the warmup result feeds downstream state baked into the
                # captured graph. Out-of-place collective, so allocation pattern
                # still matches the captured all_gather_reg path.
                return self.reduce_scatter(input, output, dim, registered=False)
        else:
            return self.reduce_scatter(input, output, dim, registered=False)

    def _allgather_out_shape(self, inp: torch.Tensor, dim: int):
        ndim = inp.dim()
        if dim == 0:
            return (inp.shape[0] * self.world_size,) + inp.shape[1:]
        if dim == -1 or dim == ndim - 1:
            return inp.shape[:-1] + (inp.shape[-1] * self.world_size,)
        print(
            f"[aiter] allgather does not support dim={dim}, falling back to 1-D output"
        )
        return (inp.numel() * self.world_size,)

    def all_gather_reg(self, inp: torch.Tensor, out: torch.Tensor = None, dim: int = 0):
        if out is None:
            out = torch.empty(
                self._allgather_out_shape(inp, dim),
                dtype=inp.dtype,
                device=inp.device,
            )
        assert is_weak_contiguous(out), "output tensor is not weak-contiguous"
        if self._ops_all_gather is not None:
            self._ops_all_gather(
                self._ptr,
                inp,
                out,
                dim,
                0,  # reg_inp_ptr: 0 = already registered
                0,  # reg_inp_bytes
            )
        else:
            ops.all_gather_reg(
                self._ptr,
                inp,
                out,
                dim,
            )
        return out

    def should_custom_ag_lastdim_add(self, inp: torch.Tensor) -> bool:
        """Whether all_gather_lastdim_add can run on this [rows, n] shard."""
        if self.disabled or self._ops_all_gather_lastdim_add is None:
            return False
        if self.world_size not in (2, 4, 8):
            return False
        if not (self.world_size == 2 or self.fully_connected):
            return False
        if inp.dtype not in (torch.bfloat16, torch.float16):
            return False
        if inp.dim() != 2 or not inp.is_contiguous():
            return False
        if inp.shape[1] % 8 != 0 or inp.data_ptr() % 16 != 0:
            return False
        return inp.numel() * inp.element_size() <= self.max_size

    def all_gather_lastdim_add(
        self,
        inp: torch.Tensor,
        add_b: torch.Tensor,
        add_c: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """out = bf16(bf16(allgather(inp, dim=-1) + add_b) [+ add_c]) in one
        launch (the add3 double rounding), for 2D [rows, n] shards. Under graph
        capture with enable_register_for_capturing, inp is read in place
        (capture registers it); otherwise it is staged into the registered
        input pool first."""
        if self.disabled or self._ops_all_gather_lastdim_add is None:
            raise RuntimeError(
                "all_gather_lastdim_add is unavailable on this communicator; "
                "check should_custom_ag_lastdim_add first"
            )
        assert inp.dim() == 2, "all_gather_lastdim_add only supports 2D tensors"
        assert inp.is_contiguous(), "all_gather_lastdim_add expects a contiguous inp"
        shape = (inp.shape[0], inp.shape[1] * self.world_size)
        if out is None:
            out = torch.empty(shape, dtype=inp.dtype, device=inp.device)
        for t in (add_b, add_c, out):
            assert t is None or (
                t.shape == shape
                and t.is_contiguous()
                and t.dtype == inp.dtype
                and t.device == inp.device
            ), (
                f"all_gather_lastdim_add expects contiguous {shape} add/out "
                f"tensors with inp's dtype ({inp.dtype}) and device ({inp.device})"
            )
        if inp.numel() == 0:
            return out
        for t in (inp, add_b, add_c, out):
            assert (
                t is None or t.data_ptr() % 16 == 0
            ), "all_gather_lastdim_add expects 16-byte aligned tensors"
        assert out.data_ptr() not in (
            add_b.data_ptr(),
            add_c.data_ptr() if add_c is not None else None,
        ), "all_gather_lastdim_add does not support out aliasing add_b or add_c"
        registered = (
            self._IS_CAPTURING
            and torch.cuda.is_current_stream_capturing()
            and self._capture_registered(inp)
        )
        reg = 0 if registered else self._pool["input"].data_ptr
        reg_bytes = 0 if registered else self._pool["input"].max_size
        self._ops_all_gather_lastdim_add(
            self._ptr, inp, out, add_b, add_c, reg, reg_bytes
        )
        return out

    def all_gather_unreg(
        self, inp: torch.Tensor, out: torch.Tensor = None, dim: int = 0
    ):
        if out is None:
            out = torch.empty(
                self._allgather_out_shape(inp, dim),
                dtype=inp.dtype,
                device=inp.device,
            )
        assert is_weak_contiguous(out), "output tensor is not weak-contiguous"
        if self._ops_all_gather is not None:
            self._ops_all_gather(
                self._ptr,
                inp,
                out,
                dim,
                self._pool["input"].data_ptr,
                self._pool["input"].max_size,
            )
        else:
            ops.all_gather_unreg(
                self._ptr,
                inp,
                self._pool["input"].data_ptr,
                out,
                self._pool["input"].max_size,
                dim,
            )
        return out

    # Int dtypes have no fp counterpart in the C++ dispatch enum, but the
    # all-gather kernel is pure memcpy parametrized only by sizeof(T). View
    # ints as same-size floats so callers gathering token-id tensors work
    # (e.g. DeepSeek-V4-Pro hash-gate gathers int32 across DP ranks).
    _INT_TO_FP_VIEW: ClassVar[dict[str, Any]] = {
        torch.int64: torch.float64,
        torch.int32: torch.float32,
        torch.int16: torch.float16,
    }

    def custom_all_gather(self, inp: torch.Tensor, dim: int = 0) -> torch.Tensor | None:
        # gfx1250 up to the Lamport cap: the Lamport one-shot, the same eager,
        # in warmup and in capture. In the input's own dtype: an int16 viewed
        # as fp16 would take the 0xffff -> 0x7fff codec (see lamport_all_gather).
        if self.should_lamport_ag(inp, dim):
            return self.lamport_all_gather(inp, dim)
        orig_dtype = inp.dtype
        view_dtype = self._INT_TO_FP_VIEW.get(orig_dtype) or orig_dtype

        if self._IS_CAPTURING:
            if torch.cuda.is_current_stream_capturing():
                # Peers read the input in place if capture() agreed on the
                # registered path; otherwise it is staged in the pre-registered
                # pool (see enable_register_for_capturing in __init__).
                if self._capture_registered(inp):
                    out = self.all_gather_reg(inp.view(view_dtype), dim=dim)
                else:
                    out = self.all_gather_unreg(inp.view(view_dtype), dim=dim)
            else:
                # Warmup forward (pre-capture): run the REAL all_gather via the
                # copy-in (unreg) path. Returning zeros here corrupts V4 MoE
                # accuracy — see custom_reduce_scatter for the rationale.
                out = self.all_gather_unreg(inp.view(view_dtype), dim=dim)
        else:
            out = self.all_gather_unreg(inp.view(view_dtype), dim=dim)

        if view_dtype is not None and out is not None:
            out = out.view(orig_dtype)
        return out

    # ---- all-to-all -------------------------------------------------------
    # Sync blocks of one all-to-all launch (one block per CU). Timed on MI355X
    # TP4, see op_tests/multigpu_tests/test_custom_all_to_all.py.
    _A2A_BLOCKS: ClassVar[int] = 32

    def _a2a_transport_ok(self) -> bool:
        """The all-to-all kernel runs on the IPC transport of gfx9 only."""
        return (
            not self.disabled
            and not self._is_gfx1250
            and not self._use_vmm
            and not self._use_symm_mem
            and self.world_size in CustomAllreduce._GATHER_SCATTER_WORLD_SIZES
            and (self.world_size == 2 or self.fully_connected)
        )

    @staticmethod
    def _a2a_matrix_ok(t: torch.Tensor, world_size: int) -> bool:
        return (
            t.dim() == 2
            and t.is_contiguous()
            and t.shape[0] % world_size == 0
            and t.shape[1] * t.element_size() % 16 == 0
            and t.numel() > 0
        )

    def should_custom_a2a(
        self,
        inp: torch.Tensor,
        scales: torch.Tensor | None = None,
        registered: bool = False,
    ) -> bool:
        """True iff `custom_all_to_all` can take (inp, scales): contiguous 2D
        matrices of the same row count, a multiple of world_size, with 16-byte
        rows, that fit the registered pool (staged one after the other at 16-byte
        boundaries)."""
        if not self._a2a_transport_ok():
            return False
        mats = [inp] if scales is None else [inp, scales]
        if any(not self._a2a_matrix_ok(t, self.world_size) for t in mats):
            return False
        if scales is not None and scales.shape[0] != inp.shape[0]:
            return False
        if registered:
            return all(t.data_ptr() % 16 == 0 for t in mats)
        staged = sum((t.numel() * t.element_size() + 15) // 16 * 16 for t in mats)
        return staged <= self._pool["input"].max_size

    def input_buffer(
        self, shape: tuple[int, ...], dtype: torch.dtype, byte_offset: int = 0
    ) -> torch.Tensor:
        """A tensor over the registered IPC pool, for a producer (a quantizer or
        a GEMM epilogue) to write straight into the buffer an all-to-all pulls
        from: pass it to `custom_all_to_all(..., registered=True)`.

        Every rank must place the same tensors at the same offsets, 16-byte
        aligned. The view stays valid until the next collective that stages
        through the pool (any copy-in all-reduce, all-gather, reduce-scatter or
        all-to-all), so write it right before the all-to-all. When the call has
        returned on a rank, no peer reads the buffer any more.
        """
        import types

        nbytes = dtype.itemsize
        for s in shape:
            nbytes *= int(s)
        pool = self._pool["input"]
        if byte_offset < 0 or byte_offset % 16 or byte_offset + nbytes > pool.max_size:
            raise ValueError(
                "input_buffer view outside the registered pool or not 16-byte aligned"
            )
        holder = types.SimpleNamespace()
        holder.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (pool.data_ptr + byte_offset, False),
            "version": 3,
        }
        flat = torch.as_tensor(holder, device=self.device)
        return flat.view(dtype).view(*shape)

    def custom_all_to_all(
        self,
        inp: torch.Tensor,
        gather_last: bool = True,
        scales: torch.Tensor | None = None,
        registered: bool = False,
    ):
        """All-to-all of the row blocks of a 2D matrix (and of `scales`, in the
        same launch): block j of the world_size row blocks of `inp` goes to rank
        j. Returns `out`, or `(out, scales_out)`, or None when this shape or
        transport is not served (the caller falls back to NCCL).

        gather_last=True : out[row, r * C + c] = block `rank` of rank r's inp,
                           shape [rows, world_size * C].
        gather_last=False: out[r * rows + row, c], shape [world_size * rows, C].
        `registered=True`: the inputs are views from `input_buffer` (or other
        registered tensors) and are not copied.
        """
        if not self.should_custom_a2a(inp, scales, registered):
            return None
        w = self.world_size
        rows = inp.shape[0] // w

        def out_for(t):
            shape = (rows, w * t.shape[1]) if gather_last else (t.shape[0], t.shape[1])
            return torch.empty(shape, dtype=t.dtype, device=t.device)

        out = out_for(inp)
        scales_out = out_for(scales) if scales is not None else None
        stage = not registered
        if (
            self._IS_CAPTURING
            and torch.cuda.is_current_stream_capturing()
            and not registered
        ):
            # Peers read the input in place if capture() agreed on the
            # registered path; otherwise it is staged in the pre-registered pool.
            stage = not (
                self._capture_registered(inp)
                and (scales is None or self._capture_registered(scales))
            )
        pool = self._pool["input"]

        # The kernel moves raw bytes (16-byte uint4 packs; the dtype only enters
        # through element_size to get the row width), so pass uint8 byte views.
        # That keeps the fast path for every dtype whose aiter-pybind id is not
        # registered -- non arch-native fp8 (e4m3fn on gfx942), float8_e5m2,
        # bool, float64, uint16, ... -- which torch_to_aiter_pybind would
        # otherwise reject with "Unsupported dtype" instead of letting the caller
        # fall back to NCCL. should_custom_a2a guarantees 16-byte rows, so the
        # uint8 last dim stays contiguous and 16-aligned; out/scales_out are
        # viewed back to the original dtype on return.
        def _bytes(t):
            return None if t is None else t.view(torch.uint8)

        a2a_op(
            self._ptr,
            _bytes(inp),
            _bytes(out),
            pool.data_ptr,
            pool.max_size,
            stage,
            gather_last,
            self._A2A_BLOCKS,
            _bytes(scales),
            _bytes(scales_out),
        )
        return out if scales is None else (out, scales_out)

    def should_custom_dcp_merge(self, o: torch.Tensor, lse: torch.Tensor) -> bool:
        """Whether custom_dcp_merge takes these decode context parallel partials.

        gfx1250 only: o [B, H, 128] bf16 whose batch and head strides are
        multiples of 4 elements, lse [B, H] fp32, H divisible by the group, and
        B * H / world_size rows a source within what the LL scratch holds.

        The answer depends only on shapes, dtypes and strides, never on an
        address or other rank-local state: a caller chooses between this kernel
        and a collective of its own from it, so every rank of the group must get
        the same answer. (The C++ entry still rejects an o whose rows are not
        8-byte aligned.)
        """
        if self.disabled or not getattr(self, "_dcp_merge_max_rows", 0):
            return False
        if o.dim() != 3 or o.dtype != torch.bfloat16 or o.shape[2] != 128:
            return False
        if o.stride(2) != 1 or o.stride(0) % 4 or o.stride(1) % 4:
            return False
        if lse.dtype != torch.float32 or lse.shape != o.shape[:2]:
            return False
        b, h, _ = o.shape
        if h % self.world_size:
            return False
        return b * (h // self.world_size) <= self._dcp_merge_max_rows

    def custom_dcp_merge(
        self,
        o: torch.Tensor,
        lse: torch.Tensor,
        owned_counts: torch.Tensor | None = None,
        return_lse: bool = False,
    ):
        """Merge decode context parallel partials across the group, in one kernel.

        Every rank holds o [B, H, 128] and lse [B, H] over its own KV shard.
        Rank r gets heads r * H / n .. (r + 1) * H / n - 1 merged over all the
        shards by their LSE: [B, H / n, 128] bf16, and with return_lse also the
        merged LSE [B, H / n] fp32. owned_counts ([B], optional): a row with 0
        owned KV slots on a rank contributes nothing from that rank. The math
        is ATOM's cp_lse_a2a (pack, all-to-all, LSE combine).
        should_custom_dcp_merge(o, lse) must hold.

        It reads o and lse in place, so it needs no registered buffer and is
        the same inside and outside CUDA graph capture. Like the LL all-reduce
        and all-gather, whose scratch and epochs it shares, it expects no other
        LL kernel of this communicator to run at the same time on another stream.
        """
        b, h, d = o.shape
        hl = h // self.world_size
        out = torch.empty((b, hl, d), dtype=o.dtype, device=o.device)
        out_lse = (
            torch.empty((b, hl), dtype=torch.float32, device=o.device)
            if return_lse
            else None
        )
        owned_ptr = 0
        if owned_counts is not None:
            if owned_counts.dtype != torch.int32 or not owned_counts.is_contiguous():
                owned_counts = owned_counts.to(torch.int32).contiguous()
            assert owned_counts.numel() >= b
            owned_ptr = owned_counts.data_ptr()
        self._ops_dcp_merge(
            self._ptr,
            o,
            lse,
            owned_ptr,
            out,
            out_lse.data_ptr() if out_lse is not None else 0,
        )
        return (out, out_lse) if return_lse else out

    # Tensors one `all_gatherv` launch takes (kAllGatherVMax).
    _ALL_GATHERV_MAX: ClassVar[int] = 4
    # Past this many bytes per rank, times the group size, NCCL's grouped
    # all-gather is faster. Measured on MI355X gathering MoE routed rows
    # in a replayed graph: the two cross near 4.5 / 9 / 21 MB a rank at
    # 2 / 4 / 8 ranks.
    _ALL_GATHERV_BYTES_PER_RANK: ClassVar[int] = 2 << 20

    def custom_all_gatherv(
        self, inps: list[torch.Tensor], sizes: list[int] | None = None
    ) -> list[torch.Tensor] | None:
        """First-dim all-gather of every tensor in `inps`, rank r holding
        `sizes[r]` rows of each (every rank this one's count when None), in
        one launch and one rank barrier. Each output is a contiguous
        `[sum(sizes), ...]` of its input's dtype.

        None where one launch cannot take them -- the gfx1250 path, a group
        size with no kernel, too many tensors, rows not a multiple of 4 bytes,
        a non-contiguous input, more than the registered pool holds -- or where
        NCCL is the faster (more than `_ALL_GATHERV_BYTES_PER_RANK` times the
        group's size a rank), so the caller gathers another way.
        Every condition reads only what all ranks share (row widths, `sizes`),
        so all ranks decide alike.

        Binds the inputs as `custom_all_gather` does: read in place while
        capturing on the registered path, copied into the registered pool
        otherwise.
        """
        if self._ops_all_gather is not None:
            return None
        if not self._has_gather_scatter_kernel():
            return None
        if not 0 < len(inps) <= self._ALL_GATHERV_MAX:
            return None
        if sizes is None:
            sizes = [inps[0].shape[0]] * self.world_size
        # From the row shape, not a row: this rank may hold none.
        row_bytes = [
            t.shape[1:].numel() * t.element_size() if t.dim() else 0 for t in inps
        ]
        if any(
            b == 0 or b % 4 or not t.is_contiguous() for b, t in zip(row_bytes, inps)
        ):
            return None
        rank_bytes = max(sizes) * sum(row_bytes)
        if rank_bytes > self._ALL_GATHERV_BYTES_PER_RANK * self.world_size:
            return None
        registered = (
            self._IS_CAPTURING
            and torch.cuda.is_current_stream_capturing()
            and all(self._capture_registered(t) for t in inps)
        )
        pool = self._pool["input"]
        if not registered and pool.max_size < sum(
            (max(sizes) * b + 15) // 16 * 16 for b in row_bytes
        ):
            return None
        total = sum(sizes)
        outs = [
            torch.empty((total, *t.shape[1:]), dtype=t.dtype, device=t.device)
            for t in inps
        ]
        if total:
            reg, reg_bytes = (0, 0) if registered else (pool.data_ptr, pool.max_size)
            ops.all_gatherv(self._ptr, inps, outs, list(sizes), reg, reg_bytes)
        return outs

    def fused_ar_rms(
        self,
        inp: torch.Tensor,
        res_inp: torch.Tensor,
        *,
        res_out: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        scale_out: torch.Tensor | None = None,
        w: torch.Tensor,
        eps: float,
        registered: bool = False,
        use_1stage: bool = False,
        post_per_token_quant: bool = False,
        out_hidden_dim: int = 0,
        gemma_norm: bool = False,
        emit_bf16: bool = False,
        num_norm_rows: int = -1,
        skip_residual: bool = False,
    ):
        valid_dim = w.numel()
        rows = inp.numel() // inp.shape[-1]
        # Width of the output the call writes, including one it allocates below;
        # a padded width takes the pad kernel, which has no row options.
        out_dim = (
            out.shape[-1] if out is not None else (out_hidden_dim or inp.shape[-1])
        )
        if skip_residual or 0 <= num_norm_rows < rows:
            # Only the plain 2-stage kernels implement these options.
            if self._is_gfx1250:
                raise ValueError(
                    "skip_residual and num_norm_rows < rows are not supported on gfx1250"
                )
            if use_1stage:
                raise ValueError(
                    "skip_residual and num_norm_rows < rows require use_1stage=False"
                )
            if (
                post_per_token_quant
                or inp.shape[-1] != valid_dim
                or out_dim != valid_dim
            ):
                raise ValueError(
                    "skip_residual and num_norm_rows are not supported with "
                    "quant or padded fused allreduce rmsnorm"
                )
        # Check the width the call writes: a padded caller-provided out takes the
        # pad kernel, which gfx1250 does not have.
        if not self.can_fuse_ar_rms(inp, valid_dim, out_dim):
            raise RuntimeError(
                "gfx1250 fused_ar_rms needs a contiguous, unpadded row of at most "
                "1024 16-byte packs"
            )
        if res_out is None:
            res_out = torch.empty(
                inp.shape[:-1] + (valid_dim,), dtype=inp.dtype, device=inp.device
            )
        reg = 0 if registered else self._pool["input"].data_ptr
        reg_bytes = 0 if registered else self._pool["input"].max_size
        if not post_per_token_quant:
            if out is None:
                out = torch.empty(
                    inp.shape[:-1] + (out_dim,), dtype=inp.dtype, device=inp.device
                )
            assert is_weak_contiguous(out), "output tensor is not weak-contiguous"
            if inp.shape[-1] == valid_dim and out.shape[-1] == inp.shape[-1]:
                self._ops_fused_ar_rms(
                    self._ptr,
                    inp,
                    res_inp,
                    res_out,
                    out,
                    w,
                    eps,
                    reg,
                    reg_bytes,
                    use_1stage,
                    gemma_norm,
                    # The gfx1250 op has no row options.
                    *(() if self._is_gfx1250 else (num_norm_rows, skip_residual)),
                )
            else:
                ops.fused_allreduce_rmsnorm_pad(
                    self._ptr,
                    inp,
                    res_inp,
                    res_out,
                    out,
                    w,
                    eps,
                    reg,
                    reg_bytes,
                    use_1stage,
                    gemma_norm,
                )
            return out, res_out
        else:
            if out is None:
                out = torch.empty(inp.shape, dtype=fp8, device=inp.device)
            assert is_weak_contiguous(out), "output tensor is not weak-contiguous"
            if scale_out is None:
                scale_out = torch.empty(
                    inp.shape[:-1] + (1,), dtype=torch.float32, device=inp.device
                )
            # Optional pre-quantization bf16/fp16 mirror of the normed output.
            # Requested by v32 DSA models (e.g. GLM-5.2) whose indexer GEMMs run
            # in bf16 while attention QKV keeps per-token FP8. Zero-overhead when
            # not requested because the kernel branches on the pointer being null.
            bf16_out = None
            bf16_ptr = 0
            if emit_bf16:
                bf16_out = torch.empty_like(inp)
                bf16_ptr = int(bf16_out.data_ptr())
            self._ops_fused_ar_rms_quant(
                self._ptr,
                inp,
                res_inp,
                res_out,
                out,
                scale_out,
                w,
                eps,
                reg,
                reg_bytes,
                use_1stage,
                gemma_norm,
                bf16_ptr,
            )
            if emit_bf16:
                return out, res_out, scale_out, bf16_out
            return out, res_out, scale_out

    def should_fly_allreduce_rmsnorm(
        self,
        inp: torch.Tensor,
        residual_inp: torch.Tensor,
        weight: torch.Tensor,
    ) -> bool:
        """Whether the exact FlyDSL fused AR+RMSNorm backend can serve this
        call.

        Never raises; delegates the geometry/capture checks to the backend."""
        if self._fly_rms is None:
            return False
        return self._fly_rms.should_fly_fused_ar_rms(inp, residual_inp, weight)

    def fly_allreduce_rmsnorm(
        self,
        inp: torch.Tensor,
        residual_inp: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(out, residual_out)`` on the exact FlyDSL fused backend."""
        return self._fly_rms.fly_fused_ar_rms(inp, residual_inp, weight, eps)

    def custom_fused_ar_rms(
        self,
        input: torch.Tensor,
        residual_inp: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        use_1stage: bool,
        out_hidden_dim: int = 0,
        gemma_norm: bool = False,
        residual_out: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        num_norm_rows: int = -1,
        skip_residual: bool = False,
    ) -> torch.Tensor | None:
        # when custom allreduce is disabled, this will be None
        if self.disabled or not self.should_custom_ar(input):
            return None
        if self._IS_CAPTURING:
            if torch.cuda.is_current_stream_capturing():
                return self.fused_ar_rms(
                    input,
                    residual_inp,
                    res_out=residual_out,
                    out=out,
                    w=weight,
                    eps=eps,
                    registered=self._capture_registered(input),
                    use_1stage=use_1stage,
                    out_hidden_dim=out_hidden_dim,
                    gemma_norm=gemma_norm,
                    num_norm_rows=num_norm_rows,
                    skip_residual=skip_residual,
                )
            else:
                # Warmup: hand back the caller's buffers, as the eager and
                # captured calls do, so their shapes (e.g. num_norm_rows rows
                # of out) carry through. Zero them, as the allocated ones are.
                out_dim = out_hidden_dim or input.shape[-1]
                if out is None:
                    out = torch.zeros(
                        input.shape[:-1] + (out_dim,),
                        dtype=input.dtype,
                        device=input.device,
                    )
                else:
                    out.zero_()
                if residual_out is None:
                    residual_out = torch.zeros(
                        input.shape[:-1] + (weight.numel(),),
                        dtype=input.dtype,
                        device=input.device,
                    )
                else:
                    residual_out.zero_()
                return out, residual_out
        else:
            return self.fused_ar_rms(
                input,
                residual_inp,
                res_out=residual_out,
                out=out,
                w=weight,
                eps=eps,
                registered=False,
                use_1stage=use_1stage,
                out_hidden_dim=out_hidden_dim,
                gemma_norm=gemma_norm,
                num_norm_rows=num_norm_rows,
                skip_residual=skip_residual,
            )

    def custom_fused_ar_rms_packed_input(
        self,
        input: torch.Tensor,
        residual_inp: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        use_1stage: bool,
        out_hidden_dim: int = 0,
        prefill_support: bool = False,
        gemma_norm: bool = False,
    ) -> torch.Tensor | None:
        # Let the C++ wrapper pack supported last-dim sliced views directly
        # into the registered IPC buffer so eager and graph paths both avoid
        # materializing an intermediate contiguous tensor in Python.
        if self.disabled or not self.should_custom_ar_bytes(input, prefill_support):
            return None
        if self._IS_CAPTURING:
            if torch.cuda.is_current_stream_capturing():
                return self.fused_ar_rms(
                    input,
                    residual_inp,
                    w=weight,
                    eps=eps,
                    registered=False,
                    use_1stage=use_1stage,
                    out_hidden_dim=out_hidden_dim,
                    gemma_norm=gemma_norm,
                )
            else:
                out_dim = out_hidden_dim or input.shape[-1]
                return (
                    torch.zeros(
                        input.shape[:-1] + (out_dim,),
                        dtype=input.dtype,
                        device=input.device,
                    ),
                    torch.zeros(
                        input.shape[:-1] + (weight.numel(),),
                        dtype=input.dtype,
                        device=input.device,
                    ),
                )
        return self.fused_ar_rms(
            input,
            residual_inp,
            w=weight,
            eps=eps,
            registered=False,
            use_1stage=use_1stage,
            out_hidden_dim=out_hidden_dim,
            gemma_norm=gemma_norm,
        )

    def custom_fused_ar_rms_quant(
        self,
        input: torch.Tensor,
        residual_inp: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        use_1stage: bool,
        prefill_support: bool = False,
        gemma_norm: bool = False,
        emit_bf16: bool = False,
    ):
        # when custom allreduce is disabled, this will be None
        if self.disabled or not self.should_custom_ar(input, prefill_support):
            return None
        if self._IS_CAPTURING:
            if torch.cuda.is_current_stream_capturing():
                return self.fused_ar_rms(
                    input,
                    residual_inp,
                    w=weight,
                    eps=eps,
                    registered=self._capture_registered(input),
                    use_1stage=use_1stage,
                    post_per_token_quant=True,
                    gemma_norm=gemma_norm,
                    emit_bf16=emit_bf16,
                )
            else:
                dummy_out = torch.zeros(input.shape, dtype=fp8, device=input.device)
                dummy_scale_out = torch.zeros(
                    input.shape[:-1] + (1,), dtype=torch.float32, device=input.device
                )
                if emit_bf16:
                    return (
                        dummy_out,
                        torch.zeros_like(input),
                        dummy_scale_out,
                        torch.zeros_like(input),
                    )
                return dummy_out, torch.zeros_like(input), dummy_scale_out
        else:
            return self.fused_ar_rms(
                input,
                residual_inp,
                w=weight,
                eps=eps,
                registered=False,
                use_1stage=use_1stage,
                post_per_token_quant=True,
                gemma_norm=gemma_norm,
                emit_bf16=emit_bf16,
            )

    def fused_ar_rms_per_group_quant(
        self,
        inp: torch.Tensor,
        res_inp: torch.Tensor,
        *,
        w: torch.Tensor,
        eps: float,
        group_size: int = 128,
        registered: bool = False,
        use_1stage: bool = False,
        emit_bf16: bool = False,
        transpose_scale: bool = False,
        gemma_norm: bool = False,
    ):
        self._require_old_arch_fused_kernels("fused_ar_rms_per_group_quant")
        K = inp.shape[-1]
        # Fail fast on bad ``group_size`` at the Python boundary. Mirrors
        # the C++ host dispatcher checks; catching it here surfaces a
        # synchronous ``ValueError`` instead of a post-launch
        # ``RuntimeError`` that would only fire at CUDA-graph replay and
        # would be much harder to attribute to the offending call site.
        _validate_per_group_size(group_size, inp.element_size(), K)
        res_out = torch.empty_like(inp)
        num_groups = K // group_size
        out = torch.empty(inp.shape, dtype=fp8, device=inp.device)
        if transpose_scale:
            M = inp.shape[0]
            scale_out = torch.empty(
                (num_groups, M), dtype=torch.float32, device=inp.device
            ).transpose(0, 1)
        else:
            scale_out = torch.empty(
                inp.shape[:-1] + (num_groups,), dtype=torch.float32, device=inp.device
            )
        # Optional bf16/fp16 mirror of the pre-quantization normed output.
        # Requested by GDN-style layers that also need an unquantized view
        # (e.g. Qwen3.5 in_proj_ba). Zero-overhead when not requested
        # because the kernel branches on the pointer being non-null.
        bf16_out = None
        bf16_ptr = 0
        if emit_bf16:
            bf16_out = torch.empty_like(inp)
            bf16_ptr = int(bf16_out.data_ptr())
        reg = 0 if registered else self._pool["input"].data_ptr
        reg_bytes = 0 if registered else self._pool["input"].max_size
        ops.fused_allreduce_rmsnorm_quant_per_group(
            self._ptr,
            inp,
            res_inp,
            res_out,
            out,
            scale_out,
            w,
            eps,
            group_size,
            reg,
            reg_bytes,
            use_1stage,
            bf16_ptr,
            transpose_scale,
            gemma_norm,
        )
        if emit_bf16:
            return out, res_out, scale_out, bf16_out
        return out, res_out, scale_out

    def fused_qknorm_ar(
        self,
        qkv_in: torch.Tensor,
        q_w: torch.Tensor,
        k_w: torch.Tensor,
        eps: float,
        registered: bool = False,
    ):
        self._require_old_arch_fused_kernels("fused_qknorm_ar")
        dtype = qkv_in.dtype
        device = qkv_in.device
        hidden_dim_q = q_w.shape[-1]
        hidden_dim_k = k_w.shape[-1]
        token_num = qkv_in.shape[0]
        hidden_dim_v = qkv_in.shape[1] - (hidden_dim_q + hidden_dim_k)
        q_out = torch.empty((token_num, hidden_dim_q), dtype=dtype, device=device)
        k_out = torch.empty((token_num, hidden_dim_k), dtype=dtype, device=device)
        v_out = torch.empty((token_num, hidden_dim_v), dtype=dtype, device=device)
        reg = 0 if registered else self._pool["input"].data_ptr
        reg_bytes = 0 if registered else self._pool["input"].max_size
        ops.fused_qknorm_allreduce(
            self._ptr,
            qkv_in,
            q_w,
            k_w,
            q_out,
            k_out,
            v_out,
            eps,
            reg,
            reg_bytes,
        )
        return q_out, k_out, v_out

    def fused_qknorm_ar_rope(
        self,
        qkv_in: torch.Tensor,
        q_w: torch.Tensor,
        k_w: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        position_ids: torch.Tensor,
        head_dim: int,
        rotary_dim: int,
        eps: float,
        registered: bool = False,
    ):
        self._require_old_arch_fused_kernels("fused_qknorm_ar_rope")
        dtype = qkv_in.dtype
        device = qkv_in.device
        hidden_dim_q = q_w.shape[-1]
        hidden_dim_k = k_w.shape[-1]
        token_num = qkv_in.shape[0]
        hidden_dim_v = qkv_in.shape[1] - (hidden_dim_q + hidden_dim_k)
        q_out = torch.empty((token_num, hidden_dim_q), dtype=dtype, device=device)
        k_out = torch.empty((token_num, hidden_dim_k), dtype=dtype, device=device)
        v_out = torch.empty((token_num, hidden_dim_v), dtype=dtype, device=device)
        reg = 0 if registered else self._pool["input"].data_ptr
        reg_bytes = 0 if registered else self._pool["input"].max_size
        ops.fused_qknorm_allreduce_rope(
            self._ptr,
            qkv_in,
            q_w,
            k_w,
            q_out,
            k_out,
            v_out,
            cos_sin_cache,
            position_ids,
            head_dim,
            rotary_dim,
            eps,
            reg,
            reg_bytes,
        )
        return q_out, k_out, v_out

    def custom_fused_qknorm_ar(
        self,
        qkv_in: torch.Tensor,
        q_w: torch.Tensor,
        k_w: torch.Tensor,
        eps: float,
    ) -> [torch.Tensor, torch.Tensor, torch.Tensor]:
        dtype = qkv_in.dtype
        if self.disabled:
            return (
                torch.empty(
                    (qkv_in.shape[0], q_w.shape[-1]), dtype=dtype, device=qkv_in.device
                ),
                torch.empty(
                    (qkv_in.shape[0], k_w.shape[-1]), dtype=dtype, device=qkv_in.device
                ),
                torch.empty(
                    (qkv_in.shape[0], qkv_in.shape[1] - q_w.shape[-1] - k_w.shape[-1]),
                    dtype=dtype,
                    device=qkv_in.device,
                ),
            )
        if self._IS_CAPTURING:
            if torch.cuda.is_current_stream_capturing():
                return self.fused_qknorm_ar(
                    qkv_in,
                    q_w,
                    k_w,
                    eps,
                    registered=self._capture_registered(qkv_in),
                )
            else:
                return (
                    torch.empty(
                        (qkv_in.shape[0], q_w.shape[-1]),
                        dtype=dtype,
                        device=qkv_in.device,
                    ),
                    torch.empty(
                        (qkv_in.shape[0], k_w.shape[-1]),
                        dtype=dtype,
                        device=qkv_in.device,
                    ),
                    torch.empty(
                        (
                            qkv_in.shape[0],
                            qkv_in.shape[1] - q_w.shape[-1] - k_w.shape[-1],
                        ),
                        dtype=dtype,
                        device=qkv_in.device,
                    ),
                )
        else:
            return self.fused_qknorm_ar(
                qkv_in,
                q_w,
                k_w,
                eps,
                registered=False,
            )

    def custom_fused_qknorm_ar_rope(
        self,
        qkv_in: torch.Tensor,
        q_w: torch.Tensor,
        k_w: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        position_ids: torch.Tensor,
        head_dim: int,
        rotary_dim: int,
        eps: float,
    ) -> [torch.Tensor, torch.Tensor, torch.Tensor]:
        dtype = qkv_in.dtype
        if self.disabled:
            return (
                torch.empty(
                    (qkv_in.shape[0], q_w.shape[-1]), dtype=dtype, device=qkv_in.device
                ),
                torch.empty(
                    (qkv_in.shape[0], k_w.shape[-1]), dtype=dtype, device=qkv_in.device
                ),
                torch.empty(
                    (qkv_in.shape[0], qkv_in.shape[1] - q_w.shape[-1] - k_w.shape[-1]),
                    dtype=dtype,
                    device=qkv_in.device,
                ),
            )
        if self._IS_CAPTURING:
            if torch.cuda.is_current_stream_capturing():
                return self.fused_qknorm_ar_rope(
                    qkv_in,
                    q_w,
                    k_w,
                    cos_sin_cache,
                    position_ids,
                    head_dim,
                    rotary_dim,
                    eps,
                    registered=self._capture_registered(qkv_in),
                )
            else:
                return (
                    torch.empty(
                        (qkv_in.shape[0], q_w.shape[-1]),
                        dtype=dtype,
                        device=qkv_in.device,
                    ),
                    torch.empty(
                        (qkv_in.shape[0], k_w.shape[-1]),
                        dtype=dtype,
                        device=qkv_in.device,
                    ),
                    torch.empty(
                        (
                            qkv_in.shape[0],
                            qkv_in.shape[1] - q_w.shape[-1] - k_w.shape[-1],
                        ),
                        dtype=dtype,
                        device=qkv_in.device,
                    ),
                )
        else:
            return self.fused_qknorm_ar_rope(
                qkv_in,
                q_w,
                k_w,
                cos_sin_cache,
                position_ids,
                head_dim,
                rotary_dim,
                eps,
                registered=False,
            )

    def fused_ar_rms_mxfp4_quant(
        self,
        inp: torch.Tensor,
        res_inp: torch.Tensor,
        *,
        w: torch.Tensor,
        eps: float,
        registered: bool = False,
        use_1stage: bool = False,
        emit_bf16: bool = False,
        gemma_norm: bool = False,
        hadamard_rotate: bool = False,
    ):
        self._require_old_arch_fused_kernels("fused_ar_rms_mxfp4_quant")
        K = inp.shape[-1]
        _validate_mxfp4_hidden_dim(K, inp.element_size())
        res_out = torch.empty_like(inp)
        out = torch.empty(
            inp.shape[:-1] + (K // 2,), dtype=torch.uint8, device=inp.device
        )
        scale_out = torch.empty(
            inp.shape[:-1] + (K // 32,), dtype=torch.uint8, device=inp.device
        )
        bf16_out = None
        bf16_ptr = 0
        if emit_bf16:
            bf16_out = torch.empty_like(inp)
            bf16_ptr = int(bf16_out.data_ptr())
        reg = 0 if registered else self._pool["input"].data_ptr
        reg_bytes = 0 if registered else self._pool["input"].max_size
        ops.fused_allreduce_rmsnorm_mxfp4_quant(
            self._ptr,
            inp,
            res_inp,
            res_out,
            out,
            scale_out,
            w,
            eps,
            reg,
            reg_bytes,
            use_1stage,
            bf16_ptr,
            gemma_norm,
            hadamard_rotate,
        )
        if emit_bf16:
            return out, res_out, scale_out, bf16_out
        return out, res_out, scale_out

    def custom_fused_ar_rms_per_group_quant(
        self,
        input: torch.Tensor,
        residual_inp: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        group_size: int = 128,
        use_1stage: bool = False,
        emit_bf16: bool = False,
        transpose_scale: bool = False,
        gemma_norm: bool = False,
    ):
        if (
            self.disabled
            or not self.has_old_arch_fused_kernels
            or not self.should_custom_ar(input)
        ):
            return None
        if self._IS_CAPTURING:
            if torch.cuda.is_current_stream_capturing():
                return self.fused_ar_rms_per_group_quant(
                    input,
                    residual_inp,
                    w=weight,
                    eps=eps,
                    group_size=group_size,
                    registered=self._capture_registered(input),
                    use_1stage=use_1stage,
                    emit_bf16=emit_bf16,
                    transpose_scale=transpose_scale,
                    gemma_norm=gemma_norm,
                )
            else:
                K = input.shape[-1]
                num_groups = K // group_size
                dummy_out = torch.zeros(input.shape, dtype=fp8, device=input.device)
                if transpose_scale:
                    M = input.shape[0]
                    dummy_scale = torch.zeros(
                        (num_groups, M), dtype=torch.float32, device=input.device
                    ).transpose(0, 1)
                else:
                    dummy_scale = torch.zeros(
                        input.shape[:-1] + (num_groups,),
                        dtype=torch.float32,
                        device=input.device,
                    )
                if emit_bf16:
                    return (
                        dummy_out,
                        torch.zeros_like(input),
                        dummy_scale,
                        torch.zeros_like(input),
                    )
                return dummy_out, torch.zeros_like(input), dummy_scale
        else:
            return self.fused_ar_rms_per_group_quant(
                input,
                residual_inp,
                w=weight,
                eps=eps,
                group_size=group_size,
                registered=False,
                use_1stage=use_1stage,
                emit_bf16=emit_bf16,
                transpose_scale=transpose_scale,
                gemma_norm=gemma_norm,
            )

    def custom_fused_ar_rms_mxfp4_quant(
        self,
        input: torch.Tensor,
        residual_inp: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        use_1stage: bool = False,
        emit_bf16: bool = False,
        gemma_norm: bool = False,
        hadamard_rotate: bool = False,
    ):
        if self.disabled or not self.should_custom_ar(input):
            return None
        if self._IS_CAPTURING:
            if torch.cuda.is_current_stream_capturing():
                return self.fused_ar_rms_mxfp4_quant(
                    input,
                    residual_inp,
                    w=weight,
                    eps=eps,
                    registered=self._capture_registered(input),
                    use_1stage=use_1stage,
                    emit_bf16=emit_bf16,
                    gemma_norm=gemma_norm,
                    hadamard_rotate=hadamard_rotate,
                )
            else:
                K = input.shape[-1]
                dummy_out = torch.zeros(
                    input.shape[:-1] + (K // 2,), dtype=torch.uint8, device=input.device
                )
                dummy_scale = torch.zeros(
                    input.shape[:-1] + (K // 32,),
                    dtype=torch.uint8,
                    device=input.device,
                )
                if emit_bf16:
                    return (
                        dummy_out,
                        torch.zeros_like(input),
                        dummy_scale,
                        torch.zeros_like(input),
                    )
                return dummy_out, torch.zeros_like(input), dummy_scale
        return self.fused_ar_rms_mxfp4_quant(
            input,
            residual_inp,
            w=weight,
            eps=eps,
            registered=False,
            use_1stage=use_1stage,
            emit_bf16=emit_bf16,
            gemma_norm=gemma_norm,
            hadamard_rotate=hadamard_rotate,
        )

    def _sync_peers_before_free(self):
        # gfx1250 two-stage fused AR + RMSNorm has no end barrier, so a slower
        # peer's stage 2 may still read this rank's meta buffer after this
        # stream drains. Free it only after every rank has synchronized. The
        # barrier is bounded (60 s) and skipped once the group is gone, but
        # torch.cuda.synchronize is not: close() can still hang if a peer died
        # in the middle of a collective.
        try:
            if not dist.is_initialized():
                return
            dist.get_rank(self.group)  # raises once the group is destroyed
            torch.cuda.synchronize(self.device)
            dist.monitored_barrier(self.group, timeout=timedelta(seconds=60))
        except Exception as e:  # noqa: BLE001 - close() and __del__ never raise
            logger.warning("custom allreduce: no teardown barrier (%s)", e)

    def close(self, sync_peers=True):
        # sync_peers=False from __del__: a collective on cpu_group at an
        # arbitrary GC point could mismatch what the peers run on it.
        if sync_peers and self._is_gfx1250 and getattr(self, "_ptr", 0):
            self._sync_peers_before_free()
        # Not gated on self.disabled: the one-shots hold IPC inboxes opened
        # against every peer, and those handles have to be released before the
        # process group goes away regardless of the slot's state.
        _close_quietly(getattr(self, "_fly_oneshot", None))
        self._fly_oneshot = None
        _close_quietly(getattr(self, "_fly_rms", None))
        self._fly_rms = None
        _close_quietly(getattr(self, "_fly_pull", None))
        self._fly_pull = None
        if getattr(self, "_ptr", 0):
            try:
                self._ops_dispose(self._ptr)
            except (AttributeError, RuntimeError):
                pass
            self._ptr = 0
        # Free the meta + input (max_size) buffers deterministically
        # instead of leaving them for GC to reclaim via IPCBuffer.__del__.
        pool = getattr(self, "_pool", None)
        if pool is not None and hasattr(pool, "close_peer_buffers"):
            try:
                pool.close_peer_buffers()  # the Lamport inboxes of the peers
            except (OSError, RuntimeError):
                pass
        if pool is not None and hasattr(pool, "close"):
            pool.close()

    def __del__(self):
        self.close(sync_peers=False)
