# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import ctypes
import functools
import os

import torch

from aiter.jit.core import AITER_ASM_DIR
from aiter.ops.asm.asm_utils import (
    current_raw_stream,
    device_guard,
    get_function,
    launch_co,
    load_asm_cfg_csv,
)

_P = ctypes.c_void_p
_I = ctypes.c_int
_DIR = os.path.join(AITER_ASM_DIR, "gfx942", "mla_a16w16_qh16")

MAX_SPLITS = 32


class _Stage1Args(ctypes.Structure):
    _fields_ = [
        ("kv", _P),
        ("kv_indptr", _P),
        ("kv_indices", _P),
        ("q", _P),
        ("q_bstride", _I),
        ("kv_stride", _I),
        ("logits", _P),
        ("lse", _P),
        ("sm_scale", ctypes.c_float),
        ("num_splits", _I),
    ]


class _Stage1UnevenArgs(_Stage1Args):
    _fields_ = [("scratch", _P)]


class _Stage2Args(ctypes.Structure):
    _fields_ = [
        ("logits", _P),
        ("lse", _P),
        ("kv_indptr", _P),
        ("qo_indptr", _P),
        ("out", _P),
        ("o_sb", _I),
        ("o_sh", _I),
        ("num_splits", _I),
        ("batch", _I),
    ]


@functools.cache
def _kernels():
    return {
        r["ns"]: (os.path.join(_DIR, r["co_name"]), r["knl_name"])
        for r in load_asm_cfg_csv(os.path.join(_DIR, "mla_a16w16_qh16.csv"))
    }


@functools.cache
def _ranges():
    out = {}
    for r in load_asm_cfg_csv(os.path.join(_DIR, "mla_a16w16_qh16_select.csv")):
        for b in range(r["bs_min"], r["bs_max"] + 1):
            out.setdefault(b, []).append(
                (r["kv_min"] * b, r["kv_max"] * b, r["ns_max"])
            )
    return out


def supported(batch, total_kv):
    """Highest first-stage kernel to use for this call, 0 for none."""
    for lo, hi, ns_max in _ranges().get(batch, ()):
        if lo <= total_kv <= hi:
            return ns_max
    return 0


def fwd(
    q,
    kv_buffer,
    qo_indptr,
    kv_indptr,
    kv_indices,
    sm_scale,
    num_kv_splits,
    logits,
    attn_lse,
    out,
):
    batch = q.shape[0]
    if batch == 0:
        return
    k = _kernels()
    co2, n2 = k[16] if num_kv_splits <= 16 else k[MAX_SPLITS]
    args = (
        kv_buffer.data_ptr(),
        kv_indptr.data_ptr(),
        kv_indices.data_ptr(),
        q.data_ptr(),
        q.stride(0),
        kv_buffer.stride(0),
        logits.data_ptr(),
        attn_lse.data_ptr(),
        sm_scale,
        num_kv_splits,
    )
    total_kv = kv_indices.shape[0]
    if total_kv <= 896 * num_kv_splits:
        co1, n1 = k[0]
        rows, a1 = num_kv_splits, _Stage1Args(*args)
    else:
        num_cu = torch.cuda.get_device_properties(q.device).multi_processor_count
        co1, n1 = k[supported(batch, total_kv) if batch * num_kv_splits > num_cu else 1]
        rows = max(num_kv_splits, -(-num_cu // batch)) if batch >= 12 else num_kv_splits
        scratch = torch.empty(
            512 * batch * rows + 4352 * (total_kv // 64 + batch),
            dtype=torch.uint8,
            device=q.device,
        )
        # num_splits holds splits, batch and rows.
        a1 = _Stage1UnevenArgs(
            *args[:-1], num_kv_splits | batch << 8 | rows << 16, scratch.data_ptr()
        )
    a2 = _Stage2Args(
        logits.data_ptr(),
        attn_lse.data_ptr(),
        kv_indptr.data_ptr(),
        qo_indptr.data_ptr(),
        out.data_ptr(),
        out.stride(0),
        out.stride(1),
        num_kv_splits,
        batch,
    )
    dev = q.device.index
    with device_guard(dev):
        s = current_raw_stream(dev)
        launch_co(
            get_function(co1, n1, dev), (batch, rows, 1), (256, 1, 1), a1, stream=s
        )
        launch_co(
            get_function(co2, n2, dev), (8 * batch, 1, 1), (256, 1, 1), a2, stream=s
        )
