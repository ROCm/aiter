# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Exact-M Kimi-K3 FP8 configurations for the measured gfx1250 operand contract.

This table is separate from padded-M tuning tables: a miss leaves their lookup
unchanged. Call only from the native bpreshuffle entry points. Their contract
establishes the 16x16 shuffled weight and, for E8M0 1x128 scales, column-major
scale bytes; tensor strides alone cannot distinguish those physical layouts.
"""

import csv
import functools
import os
from pathlib import Path

_TABLE = Path(__file__).resolve().parents[1] / "configs/kimik3_fp8_exact_gemm.csv"
_CONFIG_ENV = {
    "e8m0": "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE",
    "ptpc": "AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE",
}


@functools.lru_cache(maxsize=1)
def _load_exact_configs():
    rows = {}
    with _TABLE.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = (
                row["scheme"],
                row["gfx"],
                *(int(row[k]) for k in ("cu_num", "M", "N", "K")),
            )
            if key in rows:
                raise ValueError(f"Duplicate exact FP8 configuration: {key}")
            if (
                row["scheme"] not in _CONFIG_ENV
                or row["libtype"] != "flydsl"
                or row["provenance"] not in ("retuned", "c997_default")
            ):
                raise ValueError(f"Invalid exact FP8 configuration: {key}")
            rows[key] = {
                "libtype": "flydsl",
                "splitK": int(row["splitK"]),
                "kernelName": row["kernelName"],
            }
    return rows


def get_kimik3_fp8_exact_config(scheme, XQ, WQ, x_scale, w_scale, Y, *, gfx, cu_num):
    """Return a private configuration dict only for an exact measured call.

    No tensors are read, copied or allocated. Explicit user tuning files and
    power selection retain precedence. The caller supplies the runtime arch/CU
    query already used by GEMM dispatch; gfx1250 A0 aliases are not promoted.
    """
    if scheme not in _CONFIG_ENV or gfx != "gfx1250" or cu_num != 256:
        return None
    if os.environ.get(_CONFIG_ENV[scheme], "").strip():
        return None
    if os.environ.get("AITER_SELECT", "latency").strip().lower() == "power":
        return None
    if (
        str(XQ.dtype) != "torch.float8_e4m3fn"
        or str(WQ.dtype) != "torch.float8_e4m3fn"
        or str(Y.dtype) != "torch.bfloat16"
        or len(XQ.shape) != 2
        or len(WQ.shape) != 2
    ):
        return None
    m, k = XQ.shape
    n, w_k = WQ.shape
    if w_k != k or tuple(Y.shape) != (m, n):
        return None
    if not all(t.is_contiguous() for t in (XQ, WQ, x_scale, w_scale, Y)):
        return None
    if scheme == "e8m0":
        supported_scales = (
            str(x_scale.dtype) == str(w_scale.dtype) == "torch.float8_e8m0fnu"
            and k % 128 == n % 128 == 0
            and tuple(x_scale.shape) == (m, k // 128)
            and tuple(w_scale.shape) == (n // 128, k // 128)
        )
    else:
        supported_scales = (
            str(x_scale.dtype) == str(w_scale.dtype) == "torch.float32"
            and tuple(x_scale.shape) == (m, 1)
            and tuple(w_scale.shape) == (n, 1)
        )
    if not supported_scales:
        return None
    row = _load_exact_configs().get((scheme, gfx, cu_num, m, n, k))
    return None if row is None else dict(row)
