# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# gfx942 fp8 per_1x128 MoE expert chain for Qwen3.5 MoE decode; AITER_MOE_FP8_EXPERT_CHAIN=0 is a temporary rollback, to go after a release.

import ctypes
import functools
import os

import torch

from aiter import dtypes
from aiter.jit.core import AITER_ASM_DIR
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.ops.asm.asm_utils import (
    DEFAULT_ASM_CSV_STR_COLS,
    device_guard,
    get_function,
    launch_co,
    load_asm_cfg_csv,
)

_DIR = os.path.join(AITER_ASM_DIR, "gfx942", "moe_expert_chain")
_CSV = os.path.join(_DIR, "moe_expert_chain.csv")
_STR_COLS = DEFAULT_ASM_CSV_STR_COLS | {"knl_epi", "co_epi", "knl_st2", "co_st2"}
ENABLED = os.environ.get("AITER_MOE_FP8_EXPERT_CHAIN", "1") != "0"


class _S1Args(ctypes.Structure):
    _pack_ = 4
    _fields_ = [
        (n, ctypes.c_void_p)
        for n in ("a1", "a1_scale", "topk_ids", "w1", "w1_scale", "ws", "cnt")
        + ("out", "q", "s", "tmp")
    ] + [(n, ctypes.c_int) for n in ("rows", "nsp", "mode", "gsz", "mp", "xl", "pre")]


class _S1EpiArgs(ctypes.Structure):
    _pack_ = 4
    _fields_ = [(n, ctypes.c_void_p) for n in ("ws", "q", "s")] + [
        (n, ctypes.c_int) for n in ("rows", "reserved")
    ]


class _S2Args(ctypes.Structure):
    _pack_ = 4
    _fields_ = [
        (n, ctypes.c_void_p)
        for n in ("q", "s", "topk_ids", "topk_weights", "w2", "w2_scale", "out")
    ] + [("reserved", ctypes.c_int)]


@functools.cache
def _cfgs():
    return tuple(load_asm_cfg_csv(_CSV, _STR_COLS)) if os.path.isfile(_CSV) else ()


@functools.cache
def _shapes():
    if get_gfx_runtime() != "gfx942" or get_cu_num() != 304:
        return frozenset()
    return frozenset((c["E"], c["m"]) for c in _cfgs())


def has_row(num_experts, num_tokens):
    return ENABLED and (num_experts, num_tokens) in _shapes()


def _on_device(ts, dev):
    return all(
        isinstance(t, torch.Tensor)
        and t.is_cuda
        and t.device == dev
        and t.is_contiguous()
        for t in ts
    )


def _stage1_ok(cfg, a1, a1_scale, topk_ids, w1, w1_scale, splitk):
    E, H, inter = cfg["E"], cfg["hidden"], cfg["inter"]
    M = cfg["m"]
    return (
        _on_device((a1, a1_scale, topk_ids, w1, w1_scale), topk_ids.device)
        and (a1.dtype, a1_scale.dtype, topk_ids.dtype, w1.dtype, w1_scale.dtype)
        == (dtypes.fp8, dtypes.fp32, dtypes.i32, dtypes.fp8, dtypes.fp32)
        and topk_ids.shape == (M, cfg["topk"])
        and a1.shape == (M, H)
        and a1_scale.shape == (M, H // 128)
        and w1.shape == (E, 2 * inter, H)
        and w1_scale.numel() == E * (2 * inter // 128) * (H // 128)
        and all(t.data_ptr() % 16 == 0 for t in (a1, w1))
        and min(int(splitk), 8) in (2, 4, 8)
    )


def _stage2_ok(cfg, topk_ids, topk_weights, w2, w2_scale, out):
    E, H, inter = cfg["E"], cfg["hidden"], cfg["inter"]
    M = cfg["m"]
    return (
        _on_device((topk_ids, topk_weights, w2, w2_scale, out), topk_ids.device)
        and (topk_ids.dtype, topk_weights.dtype, w2.dtype, w2_scale.dtype, out.dtype)
        == (dtypes.i32, dtypes.fp32, dtypes.fp8, dtypes.fp32, dtypes.bf16)
        and topk_ids.shape == topk_weights.shape == (M, cfg["topk"])
        and w2.shape == (E, H, inter)
        and w2_scale.numel() == E * (H // 128)
        and out.shape == (M, H)
        and w2.data_ptr() % 16 == 0
        and out.data_ptr() % 4 == 0
    )


def find_cfg(metadata, inputs, weights, out, *, block_m, ck_silu, absent, off):
    a1, a1_scale, topk_ids, topk_weights = inputs
    w1, w1_scale, w2, w2_scale = weights
    if (
        topk_ids is None
        or topk_weights is None
        or not has_row(w1.shape[0], topk_ids.shape[0])
        or not ck_silu
        or block_m != 16
        or any(x is not None for x in absent)
        or any(off)
        or metadata.stage1.keywords.get("kernelName")
        or metadata.stage2.keywords.get("kernelName")
        or metadata.skip_inter_quant
        or metadata.fuse_quant
    ):
        return None
    m, splitk = topk_ids.shape[0], int(metadata.stage1.keywords.get("splitk", 0))
    for cfg in _cfgs():
        if (
            cfg["m"] == m
            and _stage1_ok(cfg, a1, a1_scale, topk_ids, w1, w1_scale, splitk)
            and _stage2_ok(cfg, topk_ids, topk_weights, w2, w2_scale, out)
        ):
            return cfg
    return None


def stage1(cfg, a1, a1_scale, topk_ids, w1, w1_scale, splitk):
    if not _stage1_ok(cfg, a1, a1_scale, topk_ids, w1, w1_scale, splitk):
        raise ValueError("moe_expert_chain.stage1: inputs do not match the kernel row")
    M, topk = topk_ids.shape
    rows, inter, dev = M * topk, cfg["inter"], a1.device
    nsp = min(int(splitk), 8)
    gsz = cfg["G"]
    spw = 32 // nsp // 4
    G = min(gsz, 16 // spw)
    ws = torch.empty(rows * nsp * 2 * inter, dtype=dtypes.fp32, device=dev)
    q = torch.empty((M, topk, inter), dtype=dtypes.fp8, device=dev)
    s = torch.empty((M, topk, 1), dtype=dtypes.fp32, device=dev)
    p = [t.data_ptr() for t in (a1, a1_scale, topk_ids, w1, w1_scale, ws)]
    args = _S1Args(*p, 0, 0, q.data_ptr(), s.data_ptr(), 0)
    args.rows, args.nsp, args.mode, args.gsz, args.mp, args.xl, args.pre = (
        rows,
        nsp,
        10,
        gsz,
        0,
        0,
        1,
    )
    co = os.path.join(_DIR, cfg["co_name"])
    epi = _S1EpiArgs(ws.data_ptr(), q.data_ptr(), s.data_ptr(), rows, 0)
    with device_guard(dev.index):
        launch_co(
            get_function(co, cfg["knl_name"]),
            (rows * (8 // G) * nsp, 1, 1),
            (64 * G * spw, 1, 1),
            args,
        )
        launch_co(
            get_function(os.path.join(_DIR, cfg["co_epi"]), f"{cfg['knl_epi']}{nsp}"),
            (rows, 1, 1),
            (64, 1, 1),
            epi,
        )
    return q, s


def stage2(cfg, a2, a2_scale, topk_ids, topk_weights, w2, w2_scale, out):
    M, topk = topk_ids.shape
    ts = (a2, a2_scale, topk_ids, topk_weights, w2, w2_scale, out)
    if not (
        _stage2_ok(cfg, topk_ids, topk_weights, w2, w2_scale, out)
        and _on_device((a2, a2_scale), topk_ids.device)
        and (a2.dtype, a2_scale.dtype) == (dtypes.fp8, dtypes.fp32)
        and a2.numel() == M * topk * cfg["inter"]
        and a2_scale.numel() == M * topk
        and a2.data_ptr() % 16 == 0
    ):
        raise ValueError("moe_expert_chain.stage2: inputs do not match the kernel row")
    args = _S2Args(*[t.data_ptr() for t in ts], 0)
    co = os.path.join(_DIR, cfg["co_st2"])
    waves = (topk + cfg["spw"] - 1) // cfg["spw"]
    with device_guard(topk_ids.device.index):
        launch_co(
            get_function(co, cfg["knl_st2"]),
            (M * (cfg["hidden"] // 16), 1, 1),
            (64 * waves, 1, 1),
            args,
        )
    return out
