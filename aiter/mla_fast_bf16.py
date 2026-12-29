# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Opt-in gfx942 MLA decode, bf16 KV (AITER_MLA_DECODE_GFX942_FAST=1), not bit-identical; the first eager call on a stream makes the workspace."""

import contextlib
import ctypes
import math
import os

import torch

from aiter import dtypes
from aiter.jit.core import AITER_ASM_DIR
from aiter.ops.asm.asm_utils import (
    _get_hip,
    current_raw_stream,
    device_guard,
    get_function,
    get_gfx_from_device,
    hip_check,
    launch_co,
)

_DIR = os.path.join(AITER_ASM_DIR, "gfx942", "mla")
_CO = os.path.join(_DIR, "mla_decode_a16w16_qh16_gfx942_fast.co")
_PLAN_CO = os.path.join(_DIR, "mla_decode_a16w16_plan_gfx942_fast.co")
NHEAD, NUM_CU, BATCHES = 16, 304, (64, 80, 112)
QK_DIM, V_DIM = 576, 512
PARTIAL_BYTES, LSE_BYTES = 1 << 27, 1 << 21
LOG2_MERGE_GROUPS, PLAN_GROUPS = 2, 152
MAX_KV_ROWS = (1 << 32) // 72
_on = os.environ.get("AITER_MLA_DECODE_GFX942_FAST", "0") == "1"
_tables = {}
_workspaces = {}


class _PlanArgs(ctypes.Structure):
    _fields_ = [
        ("kv_indptr", ctypes.c_void_p),
        ("kv_indices", ctypes.c_void_p),
        ("work", ctypes.c_void_p),
        ("batch", ctypes.c_int32),
        ("num_cu", ctypes.c_int32),
    ]


class _DecodeArgs(ctypes.Structure):
    _fields_ = [
        ("kv", ctypes.c_void_p),
        ("kv_indices", ctypes.c_void_p),
        ("q", ctypes.c_void_p),
        ("work", ctypes.c_void_p),
        ("partial", ctypes.c_void_p),
        ("lse", ctypes.c_void_p),
        ("reserved0", ctypes.c_void_p),
        ("o", ctypes.c_void_p),
        ("sm_scale_log2e", ctypes.c_float),
        ("one", ctypes.c_float),
        ("reserved1", ctypes.c_void_p),
        ("log2_merge_groups", ctypes.c_uint32),
        ("num_requests_8", ctypes.c_uint32),
        ("reserved2", ctypes.c_uint32 * 2),
    ]


def enabled():
    return _on


def set_enabled(on):
    global _on
    _on = bool(on)
    _tables.clear()


def _launch(co, symbol, dev, groups, threads, args):
    with device_guard(dev):
        launch_co(
            get_function(co, symbol, dev),
            (groups, 1, 1),
            (threads, 1, 1),
            args,
            stream=current_raw_stream(dev),
        )


def _capture_id(dev):
    if not torch.cuda.is_current_stream_capturing():
        return 0
    status, uid = ctypes.c_int(), ctypes.c_ulonglong()
    stream = ctypes.c_void_p(current_raw_stream(dev))
    err = _get_hip().hipStreamGetCaptureInfo(
        stream, ctypes.byref(status), ctypes.byref(uid)
    )
    hip_check(err, "hipStreamGetCaptureInfo")
    return uid.value


def _supported(batch, dev):
    return (
        batch in BATCHES
        and get_gfx_from_device(dev) == "gfx942"
        and torch.cuda.get_device_properties(dev).multi_processor_count == NUM_CU
    )


def _workspace(dev):
    key = (dev.index, current_raw_stream(dev.index))
    if key not in _workspaces:
        if torch.cuda.is_current_stream_capturing():
            return None
        size = (PARTIAL_BYTES + LSE_BYTES) // 4
        _workspaces[key] = torch.zeros(size, dtype=torch.int32, device=dev)
    return _workspaces[key]


def plan(kv_indptr, kv_indices):
    dev, batch = kv_indptr.device, kv_indptr.numel() - 1
    size = NUM_CU * 144 + 2 * batch
    work = torch.empty(size, dtype=torch.int32, device=dev)
    args = _PlanArgs(
        kv_indptr.data_ptr(), kv_indices.data_ptr(), work.data_ptr(), batch, NUM_CU
    )
    _launch(_PLAN_CO, "mla_decode_a16w16_plan", dev.index, PLAN_GROUPS, 64, args)
    return work


def _key(kv_indptr, kv_indices):
    return kv_indptr.data_ptr(), kv_indices.data_ptr(), kv_indptr.numel() - 1


def _version(tensor):
    if tensor.is_inference():
        return None
    base = tensor._base if tensor._is_view() else tensor
    return id(base), tensor._version


def _versions(kv_indptr, kv_indices):
    return _version(kv_indptr), _version(kv_indices)


@contextlib.contextmanager
def planned(kv_indptr, kv_indices):
    versions = _versions(kv_indptr, kv_indices)
    if (
        not _on
        or None in versions
        or kv_indptr.device != kv_indices.device
        or not _supported(kv_indptr.numel() - 1, kv_indptr.device)
    ):
        yield
        return
    key = _key(kv_indptr, kv_indices)
    held = (kv_indptr, kv_indices)
    _tables[key] = (0, held, plan(kv_indptr, kv_indices), versions)
    try:
        yield
    finally:
        _tables.pop(key, None)


def _table(kv_indptr, kv_indices):
    key = _key(kv_indptr, kv_indices)
    capture = _capture_id(kv_indptr.device.index)
    entry, versions = _tables.get(key), _versions(kv_indptr, kv_indices)
    if entry is None or entry[0] != capture:
        if not capture or None in versions:
            return None
        held = (kv_indptr, kv_indices)
        entry = (capture, held, plan(kv_indptr, kv_indices), versions)
        _tables[key] = entry
    elif entry[3] != versions:
        _tables[key] = (*entry[:3], ())
        return None
    return entry[2]


def launch(work, q, kv, kv_indices, o, sm_scale, workspace):
    batch, partial = q.shape[0], workspace.data_ptr()
    args = _DecodeArgs(
        kv=kv.data_ptr(),
        kv_indices=kv_indices.data_ptr(),
        q=q.data_ptr(),
        work=work.data_ptr(),
        partial=partial,
        lse=partial + PARTIAL_BYTES,
        o=o.data_ptr(),
        sm_scale_log2e=float(sm_scale) * math.log2(math.e),
        one=1.0,
        log2_merge_groups=LOG2_MERGE_GROUPS,
        num_requests_8=max(batch // 8, 1),
    )
    groups = NUM_CU + (batch << LOG2_MERGE_GROUPS)
    _launch(_CO, "mla_decode_a16w16_qh16_fast", q.device.index, groups, 256, args)


def decode(q, kv, o, qo_indptr, kv_indptr, kv_indices, max_seqlen_q, sm_scale):
    if not _on:
        return False
    batch = q.shape[0]
    if not (
        q.dtype == kv.dtype == o.dtype == dtypes.bf16
        and (q.device == kv.device == o.device == kv_indptr.device == kv_indices.device)
        and max_seqlen_q == 1
        and q.shape == (batch, NHEAD, QK_DIM)
        and o.shape == (batch, NHEAD, V_DIM)
        and kv.shape[-1] == QK_DIM
        and kv.numel() <= MAX_KV_ROWS * QK_DIM
        and q.is_contiguous()
        and kv.is_contiguous()
        and o.is_contiguous()
        and kv_indptr.dtype == kv_indices.dtype == torch.int32
        and kv_indptr.is_contiguous()
        and kv_indices.is_contiguous()
        and kv_indices.numel() > 0
        and qo_indptr.numel() == kv_indptr.numel() == batch + 1
        and _supported(batch, q.device)
    ):
        return False
    with device_guard(q.device.index):
        workspace = _workspace(q.device)
        work = None if workspace is None else _table(kv_indptr, kv_indices)
        if work is None:
            return False
        launch(work, q, kv, kv_indices, o, sm_scale, workspace)
    return True
