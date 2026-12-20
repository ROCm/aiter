# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import ctypes
import functools
import os

from aiter.jit.core import AITER_ASM_DIR
from aiter.ops.asm.asm_utils import current_raw_stream, device_guard, get_function, launch_co, load_asm_cfg_csv

_P = ctypes.c_void_p
_I = ctypes.c_int
_DIR = os.path.join(AITER_ASM_DIR, "gfx942", "mla_a16w16_qh16")

MAX_SPLITS = 32


class _Stage1Args(ctypes.Structure):
    _fields_ = [("kv", _P), ("kv_indptr", _P), ("kv_indices", _P), ("q", _P), ("q_bstride", _I), ("kv_stride", _I), ("logits", _P), ("lse", _P),
                ("sm_scale", ctypes.c_float), ("num_splits", _I)]


class _Stage2Args(ctypes.Structure):
    _fields_ = [("logits", _P), ("lse", _P), ("kv_indptr", _P), ("qo_indptr", _P), ("out", _P), ("o_sb", _I), ("o_sh", _I), ("num_splits", _I),
                ("batch", _I)]


@functools.cache
def _kernels():
    return {r["ns"]: (os.path.join(_DIR, r["co_name"]), r["knl_name"]) for r in load_asm_cfg_csv(os.path.join(_DIR, "mla_a16w16_qh16.csv"))}


@functools.cache
def _ranges():
    return tuple((r["bs_min"], r["bs_max"], r["kv_min"], r["kv_max"]) for r in load_asm_cfg_csv(os.path.join(_DIR, "mla_a16w16_qh16_select.csv")))


def supported(batch, total_kv):
    return any(lo <= batch <= hi and kmin * batch <= total_kv <= kmax * batch for lo, hi, kmin, kmax in _ranges())


def fwd(q, kv_buffer, qo_indptr, kv_indptr, kv_indices, sm_scale, num_kv_splits, logits, attn_lse, out):
    batch = q.shape[0]
    if batch == 0:
        return
    k = _kernels()
    co1, n1 = k[0]
    co2, n2 = k[16] if num_kv_splits <= 16 else k[MAX_SPLITS]
    a1 = _Stage1Args(kv_buffer.data_ptr(), kv_indptr.data_ptr(), kv_indices.data_ptr(), q.data_ptr(), q.stride(0), kv_buffer.stride(0),
                     logits.data_ptr(), attn_lse.data_ptr(), sm_scale, num_kv_splits)
    a2 = _Stage2Args(logits.data_ptr(), attn_lse.data_ptr(), kv_indptr.data_ptr(), qo_indptr.data_ptr(), out.data_ptr(), out.stride(0), out.stride(1),
                     num_kv_splits, batch)
    dev = q.device.index
    with device_guard(dev):
        s = current_raw_stream(dev)
        launch_co(get_function(co1, n1, dev), (batch, num_kv_splits, 1), (256, 1, 1), a1, stream=s)
        launch_co(get_function(co2, n2, dev), (8 * batch, 1, 1), (256, 1, 1), a2, stream=s)
