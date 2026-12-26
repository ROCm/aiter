# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""MXFP4 (W4A4) linear for gfx942, BF16 in and out. One stream per packed weight."""

import ctypes
import functools
import math
import os

import torch

from aiter.jit.core import AITER_ASM_DIR
from aiter.ops.asm.asm_utils import (
    current_raw_stream,
    device_guard,
    get_function,
    get_gfx_from_device,
    launch_co,
)
from aiter.ops.asm.gemm_a16w4_mxfp4_table import LARGE_M, SMALL_M, TUNED
from aiter.utility import dtypes

_DIR = os.path.join(AITER_ASM_DIR, "gfx942", "gemm_a16w4_mxfp4")
_CO = os.path.join(_DIR, "gemm_a16w4_mxfp4.co")
_SMALL_CO = os.path.join(_DIR, "gemm_a16w4_mxfp4_small_m.co")
_PACK_CO = os.path.join(_DIR, "gemm_a16w4_mxfp4_pack.co")

_P, _U = ctypes.c_void_p, ctypes.c_uint32
_DIES, _DIE_CUS = 8, 38
_SYNC_BYTES = 4096
_MIN_K, _MAX_K = 256, 16384
_MAX_SCRATCH_BYTES = 256 << 20


def _div_up(v: int, by: int) -> int:
    return -(-v // by)


def _packed_bytes(n: int, k: int) -> int:
    kp = _div_up(k, 256) * 256
    return _SYNC_BYTES + n * (kp // 2 + kp // 32 + 4) + k // 32


def _args(*pairs):
    class Args(ctypes.Structure):
        _fields_ = [(f"a{i}", t) for i, (t, _) in enumerate(pairs)]

    return Args(*(v for _, v in pairs))


def _magic(d: int) -> int:
    return 0 if d == 1 else (1 << 32) // d + 1


def _tuned(m: int, n: int, k: int) -> str:
    near = min(
        TUNED, key=lambda s: abs(math.log(s[0] / n)) + 1.5 * abs(math.log(s[1] / k))
    )
    return next((name for top, name in TUNED[near] if m <= top), TUNED[near][-1][1])


def _small_plan(name: str, m: int, n: int, k: int):
    cols, rows = map(int, name.split("r"))
    rows = min(rows, 1 << (m - 1).bit_length())
    steps = _div_up(k // 128, {16: 4, 32: 4, 64: 2, 128: 1}[cols])
    have = [s for s in SMALL_M[cols] if s >= steps]
    if not have or rows * k > 32768:
        return None
    bands = _div_up(n, cols)
    return f"mxfp4_small_{cols}_{have[0]}", bands * _div_up(m, rows), rows, bands


def _large_plan(name: str, m: int, n: int, k: int):
    name, split = name.split("/")
    rows, cols, parts, waves = LARGE_M[name]
    split = int(split)
    cap = min(32768, 8192 * waves) // k
    if parts > k // 256 or not cap:
        return None
    tm = _div_up(_div_up(m, rows), _DIES >> split)
    tn = _div_up(_div_up(n, cols), 1 << split)
    share = min(tm * rows, m)
    per = min(
        (r for r in (16, 8, 4, 2, 1) if r <= cap),
        key=lambda r: (r * _div_up(share, 32 * r), -r),
    )
    quant = min(32, _div_up(share, per))
    cfg = split | (per.bit_length() - 1) << 4 | quant << 8
    cfg |= (waves.bit_length() - 1) << 16 | quant << 25
    groups = _DIES * max(tm * tn, quant)
    return (
        f"mxfp4_{name}",
        groups,
        64 * waves,
        (_magic(tn), tn | tm << 16, cfg, tm * rows),
    )


@functools.lru_cache(maxsize=4096)
def _plan(m: int, n: int, k: int):
    kp = _div_up(k, 256) * 256
    name = _tuned(m, n, k)
    small = "r" in name
    plan = (_small_plan if small else _large_plan)(name, m, n, kp)
    if plan is None:
        small, plan = False, _large_plan("64x256_k1/0", m, n, kp)
    return small, plan


def gemm_a16w4_mxfp4_supports(n: int, k: int) -> bool:
    cus = torch.cuda.get_device_properties(torch.cuda.current_device())
    return (
        get_gfx_from_device() == "gfx942"
        and cus.multi_processor_count == _DIES * _DIE_CUS
        and 0 < n < 65536
        and n % 32 == 0
        and _MIN_K <= k <= _MAX_K
        and k % 32 == 0
    )


def gemm_a16w4_mxfp4_pack(
    weight: torch.Tensor, weight_scale: torch.Tensor
) -> torch.Tensor:
    n, k = weight.shape[0], weight.shape[1] * 2
    if not (
        weight.is_cuda
        and weight_scale.device == weight.device
        and weight.dtype == weight_scale.dtype == torch.uint8
        and tuple(weight_scale.shape) == (n, k // 32)
        and gemm_a16w4_mxfp4_supports(n, k)
    ):
        raise RuntimeError(
            f"gemm_a16w4_mxfp4_pack: unsupported weight {tuple(weight.shape)} "
            f"{weight.dtype}, weight_scale {tuple(weight_scale.shape)} {weight_scale.dtype}"
        )
    weight, weight_scale = weight.contiguous(), weight_scale.contiguous()
    kp, dev = _div_up(k, 256) * 256, weight.device.index
    out = torch.zeros(_packed_bytes(n, k), dtype=torch.uint8, device=weight.device)
    w = out.data_ptr() + _SYNC_BYTES
    e = w + n * (kp // 2)
    with device_guard(dev):
        launch_co(
            get_function(_PACK_CO, "mxfp4_pack", dev),
            (n, 1, 1),
            (256, 1, 1),
            _args(
                (_P, weight.data_ptr()),
                (_P, weight_scale.data_ptr()),
                (_P, w),
                (_P, e),
                (_P, e + n * (kp // 32)),
                (_U, k),
            ),
            stream=current_raw_stream(dev),
        )
    return out


def gemm_a16w4_mxfp4(x: torch.Tensor, weight: torch.Tensor, n: int) -> torch.Tensor:
    m, k = x.shape
    kp = _div_up(k, 256) * 256
    if not (
        x.dtype == dtypes.bf16
        and x.is_cuda
        and x.device == weight.device
        and _MIN_K <= k <= _MAX_K
        and k % 32 == 0
        and weight.numel() == _packed_bytes(n, k)
    ):
        raise RuntimeError(
            f"gemm_a16w4_mxfp4: unsupported x {tuple(x.shape)} {x.dtype} for a "
            f"packed weight of {weight.numel()} bytes, N = {n}"
        )
    x = x.contiguous()
    y = torch.empty((m, n), dtype=x.dtype, device=x.device)
    if m == 0:
        return y
    dev = x.device.index
    pw = weight.data_ptr() + _SYNC_BYTES
    a = None
    with device_guard(dev):
        stream = current_raw_stream(dev)
        step = _MAX_SCRATCH_BYTES // (kp + 4) // 32 * 32
        for lo in range(0, m, step):
            mc = min(m - lo, step)
            px, py = x.data_ptr() + lo * k * 2, y.data_ptr() + lo * n * 2
            small, plan = _plan(mc, n, k)
            if small:
                name, groups, rows, bands = plan
                launch_co(
                    get_function(_SMALL_CO, name, dev),
                    (groups, 1, 1),
                    (256, 1, 1),
                    _args(
                        (_P, px),
                        (_P, pw),
                        (_P, pw + n * (kp // 2)),
                        (_P, py),
                        (_U, mc),
                        (_U, n),
                        (_U, k),
                        (_U, rows | 1 << 16),
                        (_U, _magic(bands)),
                        (ctypes.c_float, 1.0 / k),
                    ),
                    stream=stream,
                )
                continue
            if a is None:
                rows = _div_up(mc, 32) * 32
                a = torch.empty(rows * (kp + 4), dtype=torch.uint8, device=x.device)
            name, groups, size, rest = plan
            launch_co(
                get_function(_CO, name, dev),
                (groups, 1, 1),
                (size, 1, 1),
                _args(
                    (_P, px),
                    (_P, a.data_ptr()),
                    (_P, pw),
                    (_P, py),
                    (_U, mc),
                    (_U, n | k << 16),
                    *((_U, v) for v in rest),
                ),
                stream=stream,
            )
    return y
