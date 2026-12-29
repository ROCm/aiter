# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Opt-in gfx942 MLA decode, bf16 Q and fp8 KV (AITER_MLA_DECODE_GFX942_FAST=1); tables are keyed by the address of work_info_set."""

import ctypes
import math
import os

import torch

from aiter import dtypes
from aiter.jit.core import AITER_ASM_DIR
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.ops.asm.asm_utils import (
    current_raw_stream,
    device_guard,
    get_function,
    launch_co,
)

_CO = os.path.join(
    AITER_ASM_DIR, "gfx942", "mla", "mla_decode_a16w8_qh16_gfx942_fast.co"
)
_B64_CO = os.path.join(
    AITER_ASM_DIR, "gfx942", "mla", "mla_decode_a16w8_qh16_b64_gfx942_fast.co"
)
_PLAN_CO = os.path.join(
    AITER_ASM_DIR, "gfx942", "mla", "mla_decode_plan_gfx942_fast.co"
)
NHEAD, NUM_CU, MIN_BATCH, MAX_BATCH = 16, 304, 24, 128
SLOT_BATCH, SLOTS = 64, 6
MAX_KV_BYTES = (1 << 32) - (1 << 16)
_on = os.environ.get("AITER_MLA_DECODE_GFX942_FAST", "0") == "1"
_tables = {}
_live = {}
_topk = set()


class _PlanArgs(ctypes.Structure):
    _fields_ = [
        ("kv_indptr", ctypes.c_void_p),
        ("work", ctypes.c_void_p),
        ("merge", ctypes.c_void_p),
        ("batch", ctypes.c_int32),
        ("num_cu", ctypes.c_int32),
        ("slots", ctypes.c_int32),
    ]


class _Stage1Args(ctypes.Structure):
    _fields_ = [
        ("kv", ctypes.c_void_p),
        ("kv_indices", ctypes.c_void_p),
        ("q", ctypes.c_void_p),
        ("work", ctypes.c_void_p),
        ("logits", ctypes.c_void_p),
        ("attn_lse", ctypes.c_void_p),
        ("reserved0", ctypes.c_void_p),
        ("reserved1", ctypes.c_void_p),
        ("sm_scale_log2e", ctypes.c_float),
        ("reserved2", ctypes.c_float),
        ("kv_scale", ctypes.c_void_p),
    ]


class _ReduceArgs(ctypes.Structure):
    _fields_ = [
        ("logits", ctypes.c_void_p),
        ("attn_lse", ctypes.c_void_p),
        ("merge", ctypes.c_void_p),
        ("o", ctypes.c_void_p),
        ("reserved", ctypes.c_uint64 * 6),
    ]


class _Table:
    def __init__(self, batch, device):
        self.batch = batch
        self.captured = False
        self.slots = SLOTS if batch == SLOT_BATCH else 0
        self.num_partials = max(2 * NUM_CU, NUM_CU + batch * (self.slots + 1))
        self.work = torch.empty((NUM_CU, 16), dtype=torch.int32, device=device)
        self.merge = torch.empty((batch, 16), dtype=torch.int32, device=device)


def enabled():
    return _on


def set_enabled(on):
    global _on
    _on = bool(on)
    _tables.clear()
    _live.clear()
    _topk.clear()


def _launch(co, symbol, dev, groups, threads, args):
    with device_guard(dev):
        launch_co(
            get_function(co, symbol, dev),
            (groups, 1, 1),
            (threads, 1, 1),
            args,
            stream=current_raw_stream(dev),
        )


def plan(kv_indptr, work_info_set, qualifies, topk=None):
    if not _on:
        return
    key, batch = work_info_set.data_ptr(), kv_indptr.numel() - 1
    if topk is not None:
        (_topk.discard if topk < 0 else _topk.add)(key)
    qualifies = qualifies and key not in _topk
    old = _live.pop(key, None)
    if old is not None and old.batch != batch and not old.captured:
        del _tables[key, old.batch]
    if kv_indptr.device != work_info_set.device:
        return
    tab = _tables.get((key, batch))
    if tab is None:
        if not (
            qualifies
            and MIN_BATCH <= batch <= MAX_BATCH
            and get_gfx_runtime() == "gfx942"
            and get_cu_num() == NUM_CU
        ):
            return
        tab = _tables[key, batch] = _Table(batch, work_info_set.device)
    if qualifies:
        _live[key] = tab
    args = _PlanArgs(
        kv_indptr.data_ptr(),
        tab.work.data_ptr(),
        tab.merge.data_ptr(),
        batch,
        NUM_CU,
        tab.slots,
    )
    _launch(_PLAN_CO, "dplan", work_info_set.device.index, 1, NUM_CU, args)


def table(
    work_info_set,
    q,
    kv,
    o,
    nhead,
    nhead_kv,
    max_seqlen_q,
    page_size,
    kv_scale,
    cp_world_size,
    kv_indices,
):
    if not _on or work_info_set is None:
        return None
    tab = _live.get(work_info_set.data_ptr())
    if tab is None or not (
        q.dtype == dtypes.bf16
        and kv.dtype == dtypes.fp8
        and nhead == NHEAD
        and nhead_kv == 1
        and max_seqlen_q == 1
        and page_size == 1
        and isinstance(kv_scale, torch.Tensor)
        and kv_scale.dtype == torch.float32
        and kv_scale.numel() == 1
        and (
            work_info_set.device
            == q.device
            == kv.device
            == o.device
            == kv_scale.device
            == kv_indices.device
        )
        and cp_world_size <= 1
        and q.shape == (tab.batch, NHEAD, 576)
        and o.shape == (tab.batch, NHEAD, 512)
        and o.dtype == dtypes.bf16
        and kv.shape[-1] == 576
        and kv.numel() == kv.shape[0] * 576
        and q.is_contiguous()
        and kv.is_contiguous()
        and o.is_contiguous()
        and kv.numel() <= MAX_KV_BYTES
    ):
        return None
    tab.captured |= torch.cuda.is_current_stream_capturing()
    return tab


def stage1(tab, q, kv, kv_indices, sm_scale, kv_scale, logits, attn_lse):
    args = _Stage1Args(
        kv.data_ptr(),
        kv_indices.data_ptr(),
        q.data_ptr(),
        tab.work.data_ptr(),
        logits.data_ptr(),
        attn_lse.data_ptr(),
        None,
        None,
        float(sm_scale) * math.log2(math.e),
        0.0,
        kv_scale.data_ptr(),
    )
    co, symbol = (
        (_B64_CO, "mla_decode_a16w8_qh16_b64_fast")
        if tab.slots
        else (_CO, "mla_decode_a16w8_qh16_fast")
    )
    _launch(co, symbol, q.device.index, NUM_CU, 256, args)


def reduce(tab, logits, attn_lse, o):
    args = _ReduceArgs(
        logits.data_ptr(), attn_lse.data_ptr(), tab.merge.data_ptr(), o.data_ptr()
    )
    co, symbol = (
        (_B64_CO, "mla_reduce_qh16_b64_fast")
        if tab.slots
        else (_CO, "mla_reduce_qh16_fast")
    )
    _launch(co, symbol, o.device.index, NHEAD * tab.batch, 64, args)
