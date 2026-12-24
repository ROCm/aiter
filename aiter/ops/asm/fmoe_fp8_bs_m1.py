# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""One-token fp8 per-1x128 fused MoE on gfx942 (DeepSeek-V3/R1 TP8 shard): launches the two shipped kernels in hsa/gfx942/fmoe_m1."""

import ctypes
import functools
import os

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


class _Stage1Args(ctypes.Structure):
    _fields_ = [
        ("x", _P),
        ("ids", _P),
        ("w1", _P),
        ("s1", _P),
        ("act", _P),
        ("part", _P),
        ("tick", _P),
        ("dbg", _P),
        ("y1", _P),
        ("routes", _I),
        ("split_k", _I),
        ("var", _I),
    ]


class _Stage2Args(ctypes.Structure):
    _fields_ = [
        ("act", _P),
        ("ids", _P),
        ("tw", _P),
        ("w2", _P),
        ("s2", _P),
        ("out", _P),
        ("dbg", _P),
        ("acc", _P),
        ("routes", _I),
        ("var", _I),
    ]


@functools.cache
def _rows(model_dim, inter_dim, topk):
    d = os.path.join(AITER_ASM_DIR, "gfx942", "fmoe_m1")
    rows = {
        r["stage"]: r
        for r in load_asm_cfg_csv(os.path.join(d, "fmoe_fp8_bs_m1.csv"))
        if (r["model_dim"], r["inter_dim"], r["topk"]) == (model_dim, inter_dim, topk)
    }
    return tuple((os.path.join(d, rows[s]["co_name"]), rows[s]) for s in (1, 2))


def fmoe_fp8_bs_m1(
    out,
    x,
    w1,
    w2,
    w1_scale,
    w2_scale,
    topk_ids,
    topk_weight,
    act_ws,
    part_ws,
    tick_ws,
    dbg_flags=0,
):
    (co1, r1), (co2, r2) = _rows(x.shape[1], w2.shape[2], topk_ids.numel())
    dev = x.device.index
    part = part_ws.data_ptr()
    part_n = r1["topk"] * 16 * r1["split_k"] * 32
    experts = w1.shape[0] << 8  # above the flags: an id outside [0, E) adds nothing
    a1 = _Stage1Args(
        x.data_ptr(),
        topk_ids.data_ptr(),
        w1.data_ptr(),
        w1_scale.data_ptr(),
        act_ws.data_ptr(),
        part,
        tick_ws.data_ptr(),
        None,
        part + 4 * part_n if dbg_flags & 8 else None,
        r1["topk"],
        r1["split_k"],
        dbg_flags & (2 | 8) | experts,
    )
    a2 = _Stage2Args(
        act_ws.data_ptr(),
        topk_ids.data_ptr(),
        topk_weight.data_ptr(),
        w2.data_ptr(),
        w2_scale.data_ptr(),
        out.data_ptr(),
        None,
        part if dbg_flags & 16 else None,
        r2["topk"],
        dbg_flags & (4 | 16) | experts,
    )
    with device_guard(dev):
        s = current_raw_stream(dev)
        launch_co(
            get_function(co1, r1["knl_name"], dev),
            (r1["grid_x"], 1, 1),
            (r1["block_x"], 1, 1),
            a1,
            stream=s,
        )
        launch_co(
            get_function(co2, r2["knl_name"], dev),
            (r2["grid_x"], 1, 1),
            (r2["block_x"], 1, 1),
            a2,
            stream=s,
        )
    return out
