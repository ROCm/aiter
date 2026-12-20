#!/usr/bin/env python3

# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""AOT pre-compilation for the FlyDSL kernels of tuned GEMM configs.

Each tuned row is replayed through the GEMM's own public entry --
``gemm_a8w8_bpreshuffle``, ``gemm_a16w16``, ``gemm_a4w4`` and so on, one per
table (see ``TABLES``) -- on FakeTensors inside
:func:`aiter.aot.flydsl.dry_run.dry_run`. The runtime looks the row up (at M
or a padded M), takes its libtype branch, picks and parameterizes the FlyDSL
kernel, sizes its workspaces and launches it as at inference, and the launch
compiles into the cache instead. This module only builds what a caller passes
in, so a kernel, its name parser or its launcher can change without an AOT
change.

A row tuned at M also serves the M between the previous tuned M of its shape
and M, and the kernels the runtime requests follow the actual M (the row the
padded-M lookup finds, the untuned-shape heuristics' size classes, and on
gfx1250 whether a cluster_m divides M's tile count: a compute kernel is one
binary for every cluster_m, but a launch that fits to one workgroup runs the
plain kernel), so every row is replayed at its M and at the smaller M it
serves. On gfx1250 those M are identified without compiling at the sizes
where the runtime's choice can change (:func:`scan_sizes`: tile-count edges,
padded-M lookup pieces, the heuristics' size classes), and one M per set of
kernels they request is replayed (``SCAN_ARCHS``, ``replay.py``): bisecting
between the two ends would not do there, as the choices are not monotonic in
M. Rows of other archs
are replayed at the smallest M they serve and bisected between the two ends
where they request different kernels. Either way that also reaches the FlyDSL
heuristic kernels the runtime falls back to below a shape's smallest tuned M.

FP32-scale blockscale rows (``a8w8_blockscale[_bpreshuffle]_tuned_gemm``)
name a kernel of ``ops/flydsl/gemm_tune/flydsl_gemm_a8w8_blockscale_common.py``:
``flydsl_blockscale_8w_*`` (gfx950, kernelId 0/1, K % 256 == 0) or
``flydsl_blockscale_8w_2x4lds_pf1_*`` (gfx942, kernelId 2/3, N % 16 == 0,
K % 128 == 0, any M). Both write BF16 or FP16 output, and each row is replayed
for both output dtypes.

Rows are replayed for the arch their ``gfx`` column names (``cu_num`` for
legacy rows); with ``GPU_ARCHS`` naming targets, only those archs. The
runtime reads the tables the replay processes point it at: the ``--csv``
paths, grouped by table, or by default the tables the runtime itself merges.

Usage:
    python -m aiter.aot.flydsl.gemm
    python -m aiter.aot.flydsl.gemm --csv /path/to/a8w8_bpreshuffle_tuned_gemm.csv
    python -m aiter.aot.flydsl.gemm --check     # verify a cache, compile nothing

Environment variables:
    FLYDSL_RUNTIME_CACHE_DIR  Cache directory (default: ~/.flydsl/cache)
    GPU_ARCHS                 Archs to replay (default: every arch the tables have)
"""

from __future__ import annotations

import csv
import itertools
import math
import os
import re
from collections.abc import Callable
from dataclasses import dataclass

from aiter.aot.flydsl import replay as _replay
from aiter.jit.core import AITER_CONFIGS

LABEL = "GEMM"
AOT_ARCH_DEFAULT = "gfx950"
# Archs whose GEMMs pick kernels non-monotonically in M: the heuristics follow
# M's tile counts, and a cluster launch that fits to one workgroup runs the
# plain kernel. Their rows are scanned at the sizes scan_sizes() names.
SCAN_ARCHS = ("gfx1250",)
# The runtime's own limits at an M inside a row's range (``replay.py``): for
# some untuned M, gemm_a8w8_blockscale_abpreshuffle has no FlyDSL kernel that
# fits, a shuffled-weight (bpreshuffle) BF16 GEMM has no default backend
# below the smallest M its shape is tuned at, and an OPUS row writes BF16
# only, so the FP16 output a blockscale replay also asks for (``_variants``)
# is refused where the lookup pads M up to such a row. Only a replay that
# visits the sizes rows of other backends serve meets that one
# (``probe_jobs``: a warm-up of a shape with rows of both, or of a whole
# table), and must not fail for it. The sizes an error quotes may be masked
# (``N``) by the time it is compared.
REFUSALS = (
    r"^RuntimeError: gemm_a\w+_blockscale_abpreshuffle: no FlyDSL config for M=",
    r"^AssertionError: no solution for M=\w+ N=\w+ K=\w+ .*bpreshuffle=True$",
    (
        r"^ValueError: OPUS kid \w+ does not support Y\.dtype=torch\.float\w+; "
        r"expected torch\.bfloat\w+"
    ),
)
# Tables without a cu_num column were tuned on a full part of their gfx.
_DEFAULT_CU_NUM = 256


def _empty(*shape, dtype):
    import torch

    return torch.empty(shape, dtype=dtype, device="cuda")


def _dtype(name: str):
    import torch

    return getattr(torch, str(name).strip().split(".")[-1])


def _int(value, default: int = 0) -> int:
    value = str(value or "").strip()
    return int(float(value)) if value else default


def _flag(value) -> bool:
    return str(value or "").strip().lower() in ("1", "true", "yes")


def _blocks(w_scale_block: str, default: str) -> tuple[int, int]:
    """(rows, cols) of a w_scale_block cell; a blank or 0 cell reads as
    ``default``, as the runtime's loader of that table reads it."""
    from aiter.ops.gemm_op_common import mxscale_w_scale_block_cell

    cell = mxscale_w_scale_block_cell(w_scale_block, default)
    rows, cols = (int(v) for v in cell.split("x"))
    return rows, cols


_PRESHUFFLE_OUT = re.compile(r"_(?:F8|I8)_(?:F8|I8)_(B16|F16)_")


def _out_dtype(kernel_name: str):
    """The output dtype a caller asks for: bf16, or the fp16 a preshuffle
    kernelName was tuned for."""
    from aiter.utility import dtypes

    match = _PRESHUFFLE_OUT.search(kernel_name)
    return dtypes.fp16 if match and match.group(1) == "F16" else dtypes.bf16


# --------------------------------------------------------------------------
# Callers, one per table: the inputs serving passes the public entry.
# --------------------------------------------------------------------------
def _a8w8_bpreshuffle(job: dict) -> None:
    from aiter.ops.gemm_op_a8w8 import gemm_a8w8_bpreshuffle
    from aiter.utility import dtypes

    m, n, k = job["m"], job["n"], job["k"]
    q_dtype = dtypes.i8 if job["q_dtype_w"] == "torch.int8" else dtypes.fp8
    # A one-element scale offset exercises the generic BF16 layout fallback.
    scale = (
        _empty(m + 1, 1, dtype=dtypes.fp32)[1:]
        if job.get("offset_scale")
        else _empty(m, 1, dtype=dtypes.fp32)
    )
    gemm_a8w8_bpreshuffle(
        _empty(m, k, dtype=q_dtype),
        _empty(n, k, dtype=q_dtype),
        scale,
        _empty(n, 1, dtype=dtypes.fp32),
        _empty(n, dtype=dtypes.fp32) if job.get("bias") else None,
        dtype=(
            _dtype(job["outdtype"])
            if "outdtype" in job
            else _out_dtype(job["kernel_name"])
        ),
    )


def _a8w8_blockscale(job: dict) -> None:
    """FP32 128x128 block scales, the x_scale row-major (M, K/128)."""
    # The op's body, not the routed custom op, whose fake would run under
    # the dry run and launch nothing.
    from aiter.ops.gemm_op_a8w8 import _gemm_a8w8_blockscale_native
    from aiter.utility import dtypes

    m, n, k = job["m"], job["n"], job["k"]
    _gemm_a8w8_blockscale_native(
        _empty(m, k, dtype=dtypes.fp8),
        _empty(n, k, dtype=dtypes.fp8),
        _empty(m, k // 128, dtype=dtypes.fp32),
        _empty(-(-n // 128), k // 128, dtype=dtypes.fp32),
        dtype=_dtype(job["outdtype"]),
    )


def _a8w8_blockscale_bpreshuffle(job: dict) -> None:
    """FP32 128x128 block scales on (16, 16)-preshuffled weights, the x_scale
    column-major bytes of the same shape."""
    from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale_bpreshuffle
    from aiter.utility import dtypes

    m, n, k = job["m"], job["n"], job["k"]
    dtype = _dtype(job["outdtype"])
    # Passing out= skips the routed op, whose fake would run under the dry run.
    gemm_a8w8_blockscale_bpreshuffle(
        _empty(m, k, dtype=dtypes.fp8),
        _empty(n, k, dtype=dtypes.fp8),
        _empty(m, k // 128, dtype=dtypes.fp32),
        _empty(-(-n // 128), k // 128, dtype=dtypes.fp32),
        dtype=dtype,
        out=_empty(m, n, dtype=dtype),
    )


def _a8w8_blockscale_abpreshuffle(job: dict) -> None:
    from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale_abpreshuffle
    from aiter.utility import dtypes

    m, n, k = job["m"], job["n"], job["k"]
    dtype = _dtype(job.get("outdtype", "bfloat16"))
    k_blocks = k // 128
    x_scale = (
        _empty(m * k_blocks + 1, dtype=dtypes.fp8_e8m0)[1:].view(m, k_blocks)
        if job.get("offset_scale")
        else _empty(m, k_blocks, dtype=dtypes.fp8_e8m0)
    )
    # shuffle_mxfp8fp4_a packs row pairs, so an odd M arrives padded by one.
    gemm_a8w8_blockscale_abpreshuffle(
        _empty(m + (m & 1), k, dtype=dtypes.fp8),
        _empty(n, k, dtype=dtypes.fp8),
        x_scale,
        _empty(-(-n // 128), k // 128, dtype=dtypes.fp8_e8m0),
        dtype=dtype,
    )


def _a8w8_mxfp8_bpreshuffle(job: dict) -> None:
    from aiter.ops.gemm_op_a8w8 import gemm_a8w8_mxfp8_bpreshuffle
    from aiter.utility import dtypes

    m, n, k = job["m"], job["n"], job["k"]
    rows, cols = _blocks(job["w_scale_block"], "1x32")
    x_block = 128 if cols == 128 else 32
    gemm_a8w8_mxfp8_bpreshuffle(
        _empty(m, k, dtype=dtypes.fp8),
        _empty(n, k, dtype=dtypes.fp8),
        _empty(m, k // x_block, dtype=dtypes.fp8_e8m0),
        _empty(n // rows, k // cols, dtype=dtypes.fp8_e8m0),
        dtype=dtypes.bf16,
    )


def _a8w8_blockscale_mxscale_bpreshuffle(job: dict) -> None:
    """E8M0 block scales on (16, 16)-preshuffled weights, with the x_scale
    block ``x_block``: 1x128 (blockscale, column-major bytes of the same shape)
    or 1x32 (group32/MX). With ``scales_preshuffled`` (a 1x32 8-wave row,
    :func:`_variants`), both scales in ``shuffle_scale``'s 1-D layout: the
    row's 8-wave kernel as another kernel (scale_preshuffled)."""
    if job.get("a_preshuffle"):
        _a8w8_blockscale_abpreshuffle(job)
        return

    from aiter.ops.gemm_op_a8w8 import (
        gemm_a8w8_blockscale_bpreshuffle,
        mxscale_bpreshuffle_8wave_kernel,
    )
    from aiter.utility import dtypes

    m, n, k = job["m"], job["n"], job["k"]
    preshuffled = bool(job.get("scales_preshuffled"))
    # The lookup at this M may name no 8-wave kernel (past its 32-bit
    # indexing): the public GEMM refuses the layout there, so build none.
    if preshuffled and not mxscale_bpreshuffle_8wave_kernel(m, n, k):
        return
    x, w = _empty(m, k, dtype=dtypes.fp8), _empty(n, k, dtype=dtypes.fp8)
    if preshuffled:
        pad = lambda rows: -(-rows // 256) * 256
        x_scale = _empty(pad(m) * k // 32, dtype=dtypes.fp8_e8m0)
        w_scale = _empty(pad(n) * k // 32, dtype=dtypes.fp8_e8m0)
    else:
        rows, cols = _blocks(job["w_scale_block"], "128x128")
        k_blocks = k // job["x_block"]
        x_scale = (
            _empty(m * k_blocks + 1, dtype=dtypes.fp8_e8m0)[1:].view(m, k_blocks)
            if job.get("offset_scale")
            else _empty(m, k_blocks, dtype=dtypes.fp8_e8m0)
        )
        w_scale = _empty(-(-n // rows), k // cols, dtype=dtypes.fp8_e8m0)
    dtype = _dtype(job.get("outdtype", "bfloat16"))
    # Passing out= skips the routed op, whose fake would run under the dry run.
    out = (
        _empty(m, n + 16, dtype=dtype)[:, :n]
        if job.get("padded_out")
        else _empty(m, n, dtype=dtype)
    )
    gemm_a8w8_blockscale_bpreshuffle(
        x,
        w,
        x_scale,
        w_scale,
        dtype=dtype,
        out=out,
        scales_preshuffled=preshuffled,
    )


def _batched_a8w8_mxscale_bpreshuffle(job: dict) -> None:
    """The bf16 entry, or with ``fused_quant`` the entry that fuses the
    output's group-32 MXFP8 quant into the epilogue: another kernel of the
    same row."""
    from aiter.ops import batched_gemm_op_a8w8 as ops
    from aiter.utility import dtypes

    b, m, n, k = job["b"], job["m"], job["n"], job["k"]
    rows, cols = _blocks(job["w_scale_block"], "128x128")
    tensors = (
        _empty(m, b, k, dtype=dtypes.fp8),
        _empty(b, n, k, dtype=dtypes.fp8),
        _empty(m, b, k // cols, dtype=dtypes.fp8_e8m0),
        _empty(b, n // rows, k // cols, dtype=dtypes.fp8_e8m0),
    )
    if job.get("fused_quant"):
        ops.batched_gemm_a8w8_mxscale_bpreshuffle_fused_quant(*tensors)
    else:
        ops.batched_gemm_a8w8_mxscale_bpreshuffle(*tensors, dtype=dtypes.bf16)


def _a16w16(job: dict) -> None:
    from aiter.tuned_gemm import gemm_a16w16

    m, n, k = job["m"], job["n"], job["k"]
    dtype, otype = _dtype(job["dtype"]), _dtype(job["outdtype"])
    weight = _empty(n, k, dtype=dtype)
    if _flag(job["bpreshuffle"]):
        weight.is_shuffled = True
    gemm_a16w16(
        _empty(m, k, dtype=dtype),
        weight,
        bias=_empty(n, dtype=dtype) if _flag(job["bias"]) else None,
        otype=otype,
    )


def _a4w4_mxscale_bpreshuffle(job: dict) -> None:
    from aiter.ops.gemm_op_a4w4 import gemm_a4w4
    from aiter.utility import dtypes

    m, n, k = job["m"], job["n"], job["k"]
    gemm_a4w4(
        _empty(m, k // 2, dtype=dtypes.fp4x2),
        _empty(n, k // 2, dtype=dtypes.fp4x2),
        _empty(-(-m // 32) * 32, k // 32, dtype=dtypes.fp8_e8m0),
        _empty(n, k // 32, dtype=dtypes.fp8_e8m0),
        dtype=dtypes.bf16,
    )


def _a4w4_blockscale(job: dict) -> None:
    """Preshuffled MXFP4 weights and shuffled per-1x32 scales padded to 256 rows."""
    from aiter.ops.gemm_op_a4w4 import gemm_a4w4
    from aiter.utility import dtypes

    m, n, k = job["m"], job["n"], job["k"]
    gemm_a4w4(
        _empty(m, k // 2, dtype=dtypes.fp4x2),
        _empty(n, k // 2, dtype=dtypes.fp4x2),
        _empty(-(-m // 256) * 256, k // 32, dtype=dtypes.fp8_e8m0),
        _empty(-(-n // 256) * 256, k // 32, dtype=dtypes.fp8_e8m0),
        dtype=dtypes.bf16,
    )


def _a6w6(job: dict) -> None:
    """MXFP6 codes and scales as quant_mxfp6_gemm packs them: flat uint8
    buffers of 256-row tiles."""
    from aiter.ops.gemm_op_a6w6 import gemm_a6w6, mxfp6_gemm_pack_size
    from aiter.utility import dtypes

    m, n, k = job["m"], job["n"], job["k"]
    a, a_scale = mxfp6_gemm_pack_size(m, k)
    b, b_scale = mxfp6_gemm_pack_size(n, k)
    gemm_a6w6(
        _empty(a, dtype=dtypes.u8),
        _empty(b, dtype=dtypes.u8),
        _empty(a_scale, dtype=dtypes.u8),
        _empty(b_scale, dtype=dtypes.u8),
        m,
        n,
        k,
    )


@dataclass(frozen=True)
class Table:
    """One tuned GEMM table: the runtime's name for it (``tuned_file_name``,
    which the runtime's merged and per-model files carry too), the variable
    that points the runtime at it, the columns that pick a row besides M, and
    the caller that replays one."""

    name: str
    env: str
    keys: tuple[str, ...]
    caller: Callable[[dict], None]
    # Replay every row, not only FlyDSL ones: M below a shape's smallest tuned
    # row, or a row the runtime cannot launch, falls back to a FlyDSL kernel.
    all_rows: bool = False
    # Some tables select by kernelName rather than a libtype column.
    kernel_prefix: str = ""


TABLES = (
    Table(
        "a4w4_blockscale_tuned_gemm",
        "AITER_CONFIG_GEMM_A4W4",
        ("gfx", "cu_num", "N", "K"),
        _a4w4_blockscale,
        kernel_prefix="flydsl_mxpsh_",
    ),
    Table(
        "a8w8_bpreshuffle_tuned_gemm",
        "AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE",
        ("gfx", "cu_num", "N", "K", "q_dtype_w"),
        _a8w8_bpreshuffle,
    ),
    Table(
        "a8w8_blockscale_tuned_gemm",
        "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE",
        ("gfx", "cu_num", "N", "K"),
        _a8w8_blockscale,
    ),
    Table(
        "a8w8_blockscale_bpreshuffle_tuned_gemm",
        "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE",
        ("gfx", "cu_num", "N", "K"),
        _a8w8_blockscale_bpreshuffle,
    ),
    Table(
        "a8w8_blockscale_abpreshuffle_tuned_gemm",
        "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_ABPRESHUFFLE",
        ("gfx", "cu_num", "N", "K"),
        _a8w8_blockscale_abpreshuffle,
    ),
    Table(
        "a8w8_mxfp8_bpreshuffle_tuned_gemm",
        "AITER_CONFIG_GEMM_A8W8_MXFP8_BPRESHUFFLE",
        ("gfx", "cu_num", "N", "K", "w_scale_block"),
        _a8w8_mxfp8_bpreshuffle,
    ),
    Table(
        "a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm",
        "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE",
        ("gfx", "cu_num", "N", "K", "w_scale_block"),
        _a8w8_blockscale_mxscale_bpreshuffle,
    ),
    Table(
        "batched_gemm_a8w8_blockscale_mxscale_bpreshuffle_tuned",
        "AITER_CONFIG_BATCHED_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE",
        ("gfx", "b", "n", "k", "w_scale_block"),
        _batched_a8w8_mxscale_bpreshuffle,
    ),
    Table(
        "bf16_tuned_gemm",
        "AITER_CONFIG_GEMM_BF16",
        ("gfx", "cu_num", "N", "K", "bias", "dtype", "outdtype", "scaleAB")
        + ("bpreshuffle",),
        _a16w16,
    ),
    Table(
        "a4w4_mxscale_bpreshuffle_tuned_gemm",
        "AITER_CONFIG_GEMM_A4W4_MXSCALE_BPRESHUFFLE",
        ("gfx", "cu_num", "N", "K"),
        _a4w4_mxscale_bpreshuffle,
        all_rows=True,
    ),
    Table(
        "a6w6_blockscale_tuned_gemm",
        "AITER_CONFIG_GEMM_A6W6",
        ("gfx", "cu_num", "N", "K"),
        _a6w6,
        kernel_prefix="flydsl_a6w6_",
    ),
)
_TABLES = {table.name: table for table in TABLES}


def _runtime_file(table: Table) -> str:
    """The file the runtime's lookup of ``table`` reads: the one its variable
    names, of any name, else the merged default."""
    return getattr(AITER_CONFIGS, f"{table.env}_FILE")


def __getattr__(name: str):
    # Naming a table's runtime file merges its per-model files, so the
    # defaults are named when a replay without ``--csv`` asks for them, not
    # at import: the runtime imports this module to warm one shape up.
    if name == "DEFAULT_CSVS":
        return [_runtime_file(table) for table in TABLES]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def table_of(csv_path: str) -> Table | None:
    """The table a CSV belongs to: the one whose runtime lookup reads it, else
    the one whose name (the runtime's, which its merged and per-model files
    carry too) the file name holds, the longest that matches:
    ``bf16_tuned_gemm`` must not claim a batched table."""
    path = os.path.realpath(csv_path)
    base = os.path.basename(csv_path)
    names = [name for name in _TABLES if name in base]
    named = _TABLES[max(names, key=len)] if names else None
    # Naming a table's runtime file merges its per-model files: ask the table
    # the name suggests first, which is the answer for a merged file.
    for table in sorted(TABLES, key=lambda table: table is not named):
        if os.path.realpath(_runtime_file(table)) == path:
            return table
    return named


def _column(row: dict, name: str) -> str:
    """A cell by name, M/N/K read case-blind (the batched table is lowercase)."""
    if name in row:
        return str(row[name] or "").strip()
    return str(row.get(name.lower(), row.get(name.upper(), "")) or "").strip()


def parse_csv(csv_path: str) -> list[dict]:
    """One job per FlyDSL row of a tuned GEMM table and variant of its caller
    (:func:`_variants`): its shape and key cells,
    ``m`` its tuned M, ``m_low`` the smallest M it serves (the previous
    tuned M of its shape, plus one) and ``tuned``, every tuned M of its shape
    with its kernel's (tile_m, cluster_m)."""
    return _row_jobs(csv_path, probe=False)


def probe_jobs(csv_path: str) -> list[dict]:
    """A job per row of another backend (and variant of its caller), marked
    ``probe_only``: the row itself launches no FlyDSL kernel, but the M it
    serves may. A lookup pads M up to such a row, the row's kernel does not
    take that M (an OPUS kernel's M alignment), and the runtime falls back to
    a FlyDSL kernel no FlyDSL row names. A replay that only fills the AOT
    cache asks which entries those M request (``replay._entries_below``); a
    build's replay has no job for them."""
    return _row_jobs(csv_path, probe=True)


def _row_jobs(csv_path: str, probe: bool) -> list[dict]:
    table = table_of(csv_path)
    if table is None:
        raise ValueError(
            f"{csv_path} is no FlyDSL GEMM table: no table's AITER_CONFIG_* "
            f"variable names it, and its file name holds none of {sorted(_TABLES)}"
        )
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    shapes: dict[tuple, dict[int, str]] = {}
    for row in rows:
        key = tuple(_column(row, c) for c in table.keys)
        shapes.setdefault(key, {})[_int(_column(row, "M"))] = _column(row, "kernelName")
    # One tuple per shape, shared by its rows: built per row, a shape of n rows
    # holds n**2 entries, which every replay process and its workers then carry.
    tuned = {
        key: tuple((tm, *_tiling(name)) for tm, name in by_m.items())
        for key, by_m in shapes.items()
    }

    jobs = []
    for row in rows:
        kernel_name = _column(row, "kernelName")
        flydsl = table.all_rows or (
            kernel_name.startswith(table.kernel_prefix)
            if table.kernel_prefix
            else _column(row, "libtype") == "flydsl"
        )
        key = tuple(_column(row, c) for c in table.keys)
        m = _int(_column(row, "M"))
        smaller = [other for other in shapes[key] if other < m]
        job = {
            "table": table.name,
            "kernel_name": kernel_name or _column(row, "libtype"),
            "gfx": _column(row, "gfx"),
            "cu_num": _int(_column(row, "cu_num"), _DEFAULT_CU_NUM),
            "m": m,
            "m_low": max(smaller, default=0) + 1,
            "tuned": tuned[key],
            "n": _int(_column(row, "N")),
            "k": _int(_column(row, "K")),
        }
        for name in table.keys:
            job.setdefault(name, _column(row, name))
        if "b" in table.keys:
            job["b"] = _int(job["b"])
        own = _variants(table, job, flydsl)
        if not probe:
            jobs += [{**job, **variant} for variant in own]
            continue
        jobs += [
            {**job, **variant, "probe_only": True}
            for variant in _variants(table, job, True)
            if variant not in own
        ]
    return jobs


def _unsplit_8wave(kernel_name: str) -> bool:
    from aiter.ops.flydsl.gemm_a8w8_mxfp8_8wave import parse_mxfp8_8wave_kernel_name

    parsed = parse_mxfp8_8wave_kernel_name(kernel_name)
    return parsed is not None and parsed["n_split"] == 1


def _variants(table: Table, job: dict, flydsl: bool) -> list[dict]:
    """Caller-side choices a row leaves open: the x_scale block of an e8m0
    blockscale GEMM, which pairs with the weight's (1x128 blockscale with
    128x128 blocks, 1x32 group32 with 32x32 and 1x32 ones), the output
    dtype of an FP32-scale blockscale GEMM, whose rows serve bf16 and fp16
    alike and whose FlyDSL kernels specialize on it, the fused output
    quant of a batched GEMM, and the fused bias of an INT8 bpreshuffle GEMM,
    which its 4-wave kernel compiles as a variant of its own. The fused quant
    runs FlyDSL at every row, ``flydsl`` (one the table's own entry runs with
    FlyDSL) or not; any other row has no variant. A 1x32 row of gfx950's
    unsplit 8-wave kernel also takes both scales pre-shuffled
    (``scales_preshuffled``), another kernel of the row."""
    if table.caller is _batched_a8w8_mxscale_bpreshuffle:
        return ([{}] if flydsl else []) + [{"fused_quant": True}]
    if not flydsl:
        return []
    if table.caller is _a8w8_bpreshuffle and job["k"] == 512:
        from aiter.ops.flydsl.bpreshuffle_gemm_gfx1250 import K512_SWEEPS

        if job["kernel_name"] in K512_SWEEPS:
            # The same row serves generic BF16 layouts and FP16 output.
            return [{}, {"offset_scale": True}, {"outdtype": "float16"}]
    if table.caller is _a8w8_bpreshuffle and job["q_dtype_w"] == "torch.int8":
        return [{}, {"bias": True}]
    if table.caller is _a8w8_blockscale_mxscale_bpreshuffle:
        rows, cols = _blocks(job["w_scale_block"], "128x128")
        dense = {"x_block": 128 if cols == 128 else 32}
        if cols == 128 and job["k"] == 128:
            from aiter.ops.flydsl.mxfp8_bpreshuffle_gemm_gfx1250 import (
                is_k128_sweep_kernel_name,
            )

            if is_k128_sweep_kernel_name(job["kernel_name"]):
                # The sweep row can also serve outputs the sweep cannot write,
                # or be borrowed by the public A-preshuffle entry.
                return [
                    dense,
                    {**dense, "outdtype": "float16"},
                    {**dense, "padded_out": True},
                    {**dense, "a_preshuffle": True},
                    {**dense, "a_preshuffle": True, "outdtype": "float16"},
                ]
        variants = [dense]
        if cols == 128:
            from aiter.ops.flydsl.mxfp8_bpreshuffle_gemm_gfx1250 import (
                is_compute_wmma_kernel_name,
                parse_wmma_kernel_name,
            )

            if is_compute_wmma_kernel_name(job["kernel_name"]):
                variants.append({**dense, "offset_scale": True})
                cfg = parse_wmma_kernel_name(job["kernel_name"])
                if (
                    cfg is not None
                    and job["n"]
                    % (cfg["tile_n"] * cfg["cluster_n"] * cfg["persistent_n_tiles"])
                    != 0
                ):
                    for extra in (
                        {"outdtype": "float16"},
                        {"outdtype": "float16", "offset_scale": True},
                        {"a_preshuffle": True},
                        {"a_preshuffle": True, "offset_scale": True},
                        {"a_preshuffle": True, "outdtype": "float16"},
                        {
                            "a_preshuffle": True,
                            "outdtype": "float16",
                            "offset_scale": True,
                        },
                    ):
                        variants.append({**dense, **extra})
        if (rows, cols) == (1, 32) and _unsplit_8wave(job["kernel_name"]):
            variants.append({"x_block": 32, "scales_preshuffled": True})
        return variants
    if table.caller is _a8w8_blockscale_abpreshuffle:
        from aiter.ops.flydsl.mxfp8_bpreshuffle_gemm_gfx1250 import (
            is_compute_wmma_kernel_name,
        )

        if is_compute_wmma_kernel_name(job["kernel_name"]):
            return [{}, {"offset_scale": True}]
    if table.caller in (_a8w8_blockscale, _a8w8_blockscale_bpreshuffle):
        return [{"outdtype": f"torch.{name}"} for name in ("bfloat16", "float16")]
    return [{}]


def replays_row(table: Table, flydsl: bool) -> bool:
    """Whether a replay has a job for a row of ``table``, ``flydsl`` (one the
    table's own entry runs with FlyDSL) or not: every row of a table that
    replays them all, and of the batched table, whose fused-quant entry runs
    FlyDSL at every row (:func:`_variants`)."""
    return flydsl or table.all_rows or table.caller is _batched_a8w8_mxscale_bpreshuffle


# tile_m and cluster_m of a kernelName, as the gfx1250 name parsers read them.
_TILING = re.compile(r"_t(\d+)x\d+x\d+_.*_cm(\d+)_cn")
# The untuned-shape heuristics' tile_m range, and the M tiles a tile below the
# largest may span (_MAX_M_BLOCKS of the gfx1250 WMMA tuning lists).
_HEURISTIC_TILE_M = (16, 256)
_HEURISTIC_MAX_M_TILES = 32


def _tiling(kernel_name: str) -> tuple[int, int]:
    """(tile_m, cluster_m) of a kernelName, (0, 0) for one without them."""
    match = _TILING.search(kernel_name)
    return (int(match[1]), int(match[2])) if match else (0, 0)


def scan_sizes(job: dict, low: int) -> list[int]:
    """The M in [low, job's M) where the runtime's kernel choice can change."""
    from aiter.ops.gemm_op_common import get_padded_m

    high, n, k = job["m"], job["n"], job["k"]
    tuned = {m: (tile_m, cluster_m) for m, tile_m, cluster_m in job["tuned"]}
    padded_m = lambda m, gl: get_padded_m(m, n, k, gl)
    sizes = {low}
    sizes |= {
        v
        for bit in range(high.bit_length())
        for v in (1 << bit, (1 << bit) + 1)
        if low <= v < high
    }
    for start, end in _lookup_pieces(padded_m, low, high):
        sizes.add(start)
        # The rows the padded-M lookup finds on this piece.
        hits = [
            tuned[m] for m in {padded_m(start, 0), padded_m(start, 1)} if m in tuned
        ]
        for tile_m, cluster_m in {_tiling(job["kernel_name"]), *hits}:
            if tile_m:
                window = math.lcm(*range(1, cluster_m + 1))
                sizes |= _tile_sizes(start, end, tile_m, window)
        # The heuristics pick where no row is found, or a found row may not launch.
        if not hits or _TABLES[job["table"]].all_rows:
            sizes |= _heuristic_sizes(start, end)
    return sorted(size for size in sizes if low <= size < high)


def _heuristic_sizes(start: int, end: int) -> set[int]:
    """Smallest, next and largest M of each ceil(M / tile_m) class of the
    smallest heuristic tile still in play, per octave of [start, end)."""
    smallest, largest = _HEURISTIC_TILE_M
    sizes = set()
    for bit in range((end - 1).bit_length()):
        first, stop = max(start, (1 << bit) + (bit > 0)), min(end, (2 << bit) + 1)
        if first < stop:
            top = 2 << bit
            block = top // _HEURISTIC_MAX_M_TILES
            block = 1 if top <= smallest else min(largest, max(smallest, block))
            sizes |= _tile_sizes(first, stop, block, stop)
    return sizes


def _lookup_pieces(padded_m, low: int, high: int) -> list[tuple[int, int]]:
    """[start, end) pieces of [low, high) on which the padded-M lookup finds the same row."""
    cuts = {low, high}

    def split(a: int, pa: int, b: int, pb: int) -> None:
        if pa != pb and b - a == 1:
            cuts.add(b)
        elif pa != pb:
            mid = (a + b) // 2
            pm = padded_m(mid, 1)
            split(a, pa, mid, pm)
            split(mid, pm, b, pb)

    if high - low >= 2:
        split(low, padded_m(low, 1), high - 1, padded_m(high - 1, 1))
    if padded_m(high - 1, 0) >= high:
        first, last = low, high - 1
        while first < last:
            mid = (first + last) // 2
            if padded_m(mid, 0) >= high:
                last = mid
            else:
                first = mid + 1
        cuts.add(first)
    return list(itertools.pairwise(sorted(cuts)))


def _tile_sizes(start: int, end: int, tile: int, window: int) -> set[int]:
    """Smallest, next and largest M of the first ``window`` tile counts and the last."""
    first, last = -(-start // tile), -(-(end - 1) // tile)
    sizes = set()
    if start > (first - 1) * tile + 1:
        window += 1
    for count in {*range(first, min(last, first + window - 1) + 1), last}:
        lo, hi = max(start, (count - 1) * tile + 1), min(end - 1, count * tile)
        sizes |= {lo, min(lo + 1, hi), hi}
    return sizes


def replay(job: dict) -> None:
    _TABLES[job["table"]].caller(job)


def describe(job: dict) -> str:
    shape = f"M={job['m']} N={job['n']} K={job['k']}"
    if "b" in job:
        shape = f"B={job['b']} {shape}"
    extra = [
        f"{name}={job[name]}"
        for name in (
            "w_scale_block",
            "x_block",
            "fused_quant",
            "scales_preshuffled",
            "dtype",
            "outdtype",
            "padded_out",
            "a_preshuffle",
            "bias",
            "bpreshuffle",
        )
        if job.get(name) not in (None, "", "False")
    ]
    return f"{job['table']} {job['kernel_name']}  {shape} {' '.join(extra)}".rstrip()


def config_env(csv_paths: list[str]) -> dict[str, str]:
    """Point each table's runtime lookup at the given CSVs of that table (it
    merges them as it does the per-model files). Tables none of them belong
    to keep the runtime's default."""
    paths: dict[str, list[str]] = {}
    for csv_path in csv_paths:
        table = table_of(csv_path)
        if table is not None:
            paths.setdefault(table.env, []).append(csv_path)
    return {env: os.pathsep.join(found) for env, found in paths.items()}


def main() -> None:
    _replay.main(
        "aiter.aot.flydsl.gemm",
        "AOT pre-compile the FlyDSL kernels of tuned GEMM configs",
    )


if __name__ == "__main__":
    main()
