# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Shared helpers: bf16x3 weight split, the DPP butterfly, the bit casts and the Quark-even e8m0 / FP4 / FP8-amax arithmetic of the decode-shape (1-128 row) MoE router chain.

Ported from amd-kernels' ``moe/mxfp4_h6144_i768_e128_top4`` (``router_gemm.py``, ``router_topk.py``,
``common/loaders.py``, ``i3072/gemm1_prefill_h6144_i3072_persistent.py``, ``mxfp8/gemm1_prefill_h6144_i3072.py``),
Apache-2.0, "Copyright contributors to the amd-kernels project".
"""

import functools

import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import T as _T

from aiter.jit.utils.chip_info import get_gfx_runtime_for_device
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from aiter.ops.flydsl.kernels.topk.topk_launch import _launcher_on

from .decode_tile_primitives import _buf, _buf_load

PRELOAD_HINTS = {
    "llvm_options": {
        "amdgpu-kernarg-preload": True,
        "amdgpu-kernarg-preload-count": 16,
    }
}


# The kernels issue ``mfma_f32_16x16x32_bf16`` (gfx950 only, gfx942 has the 16x16x16 form) on 64-lane waves, and the
# 128-row tier's LDS (69632 B) exceeds gfx942's 64 KiB.
SUPPORTED_ARCH = "gfx950"
# a byte extent the kernels address through a 32-bit buffer descriptor
MAX_BUFFER_BYTES = 2**31 - 1


@functools.cache
def _arch_of(index: int) -> str:
    return get_gfx_runtime_for_device(index)


def on_supported_device(*tensors) -> bool:
    """True when every tensor is CUDA storage on one device whose arch the kernels target. A launch on anything else
    would hand a host or foreign-device address to the GPU, or issue an instruction the arch lacks.
    """
    dev = tensors[0].device
    return (
        dev.type == "cuda"
        and all(t.device == dev for t in tensors)
        and _arch_of(dev.index) == SUPPORTED_ARCH
    )


def run_on_device(exe, device: torch.device, *args):
    """``_run_compiled`` on ``device`` with that device's stream: one launcher (and compiled handle) per GPU, since
    a handle built on one GPU does not launch on another (see aiter/ops/flydsl/AGENTS.md, compiled-handle caches).
    """
    with torch.cuda.device(device):
        _run_compiled(
            _launcher_on(exe, device.index), *args, torch.cuda.current_stream(device)
        )


def _pk_bf16(a, b):
    return fx.Int32(
        fx.rocdl.cvt_pk_bf16_f32(
            fx.as_ir_value(fx.Float32(a)), fx.as_ir_value(fx.Float32(b))
        )
    )


def _split3(w):
    """4 fp32 (i32 bits) -> three terms of 2 bf16-pair dwords: RN(w), RN(w - w0), RN(w - w0 - w1), exact remainders."""
    parts = [[], [], []]
    for i in range_constexpr(2):
        a = fx.Int32(w[2 * i]).bitcast(fx.Float32)
        b = fx.Int32(w[2 * i + 1]).bitcast(fx.Float32)
        for p in range_constexpr(3):
            pk = _pk_bf16(a, b)
            parts[p].append(pk)
            if p < 2:
                a = a - (pk << 16).bitcast(fx.Float32)
                b = b - (pk & -65536).bitcast(fx.Float32)
    return parts


# one token (wave) per workgroup spreads the partial loads over more CUs: 172 rows 3.75 -> 3.33 us after the router
NW = 1


NEG_LOG2E = -1.44269504088896340736


# AITER's wave_reduce on gfx9: quad_perm [1,0,3,2], quad_perm [2,3,0,1],
# row_half_mirror, row_mirror, row_bcast:15, row_bcast:31
DPP_TREE = (0xB1, 0x4E, 0x141, 0x140, 0x142, 0x143)


def _ir(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


def _dpp(v, ctrl):
    """v_mov_b32_dpp, all rows / banks: an invalid source lane keeps its value (the lane-63 result never reads one)."""
    return fx.Int32(_rocdl_ops.update_dpp(T.i32, _ir(v), _ir(v), ctrl, 0xF, 0xF, False))


def _bits(f):
    return fx.Float32(f).bitcast(fx.Int32)


def _as_f32(i):
    return fx.Int32(i).bitcast(fx.Float32)


def _cvt_pk_fp4(old, a, b, scale_f32, sel):
    """v_cvt_scalef32_pk_fp4_f32: two f32 / scale -> 2 e2m1 into byte ``sel`` (FlyDSL's rocdl wrapper, as
    ``decode_tile_primitives._fp4``)."""
    return fx.Int32(
        fx.rocdl.cvt_scalef32_pk_fp4_f32(
            _T.i32,
            fx.as_ir_value(old),
            fx.as_ir_value(a),
            fx.as_ir_value(b),
            fx.as_ir_value(scale_f32),
            sel,
        )
    )


def _e8m0_even_e2m1(amax):
    """Quark FP4 even scale of a nonnegative f32 amax, exponent byte >= 1: exponent(amax + half an e2m1 mantissa ulp,
    0x200000) - 2, the subtraction folded into the bias (a signed shift for tiny inputs).
    """
    t = (_bits(amax) - fx.Int32(0xE00000)) >> 23
    return (t > fx.Int32(1)).select(t, fx.Int32(1))


def _fmax3_abs(a, b, c):
    """Max of 3 absolute values by v_max3_f32 with |.| source modifiers (asm: the MLIR bridge lacks amdgcn.fmax3)."""
    return fx.Float32(
        _llvm.inline_asm(
            _T.f32,
            [fx.as_ir_value(fx.Float32(v)) for v in (a, b, c)],
            "v_max3_f32 $0, |$1|, |$2|, |$3|",
            "=v,v,v,v",
            has_side_effects=False,
        )
    )


def load_valid_rows(arg_valid):
    """The pad-row bound of a ``masked`` kernel: the int32 at ``arg_valid`` on the device, read by the launch itself
    (a CUDA-graph replay changes the value without re-running the host code). Rows from it on are pad rows.
    """
    vr = _buf(arg_valid, 4)
    return fx.Int32(_buf_load(vr, fx.Int32(0)))


def valid_rows_arg(x, num_valid_rows):
    """``num_valid_rows`` as the int32 [1] view a ``masked`` kernel reads (an int64 by its low word: row counts
    are < 2**31), None when it is not a one-element int32 / int64 tensor on x's device.
    """
    if not (
        isinstance(num_valid_rows, torch.Tensor)
        and num_valid_rows.numel() == 1
        and num_valid_rows.dtype in (torch.int32, torch.int64)
        and num_valid_rows.device == x.device
    ):
        return None
    # a stride-1 alias of the caller's element (a 0-dim or strided singleton stays the storage a graph replay reads)
    return num_valid_rows.as_strided((1,), (1,)).view(torch.int32)[:1]
