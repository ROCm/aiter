# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Configs of the gate-only ReLU² MXFP4 MoE route stages.

The route stages are ``flydsl_moe_stage1`` with ``act="relu2"`` and
``gate_mode="gate_only"`` (W1 is ``[E, inter_dim, model_dim]``), and
``flydsl_moe_stage2`` with ``mode="reduce"`` and ``return_per_slot=True``: one
unweighted output row per route. Stage 1 reads bf16 activations (a16w4) or MXFP8
activations quantized by ``fused_dynamic_mxfp8_quant_moe_sort`` (a8w4).

``relu2_routes_config`` reads ``tuned_flydsl_relu2_routes.csv``, laid out like
``tuned_flydsl_moe_a16w4.csv``: per shape, token tier and activation type, the sort
block, one column per stage option and the route pipeline's time in microseconds
(sort, MXFP8 quant and both stages). Rows are timed on captured EP routing with cold
weights; ``gemm_moe_tune.py`` times balanced EP routing, which picks different tiles.
"""

import csv
import functools
import os
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple

_KEY = ("gfx", "cu_num", "hidden_dim", "inter_dim", "experts", "topk", "a_dtype")
# Per stage: (column, kwarg, default). Defaults are those of the stage functions;
# the configs carry only the kwargs that differ from them.
_STAGE_COLUMNS = {
    1: (
        ("stage1_n", "tile_n", None),
        ("stage1_k", "tile_k", None),
        ("stage1_b_nt", "b_nt", 0),
        ("stage1_xcd_swizzle", "xcd_swizzle", 0),
        ("stage1_k_wave", "k_wave", 1),
        ("stage1_async_copy", "use_async_copy", 0),
    ),
    2: (
        ("stage2_n", "tile_n", None),
        ("stage2_k", "tile_k", None),
        ("stage2_b_nt", "b_nt", 0),
        ("stage2_xcd_swizzle", "xcd_swizzle", 0),
        ("stage2_k_wave", "k_wave", 1),
        ("stage2_prefetch", "prefetch", 0),
        ("stage2_async_copy", "use_async_copy", 0),
    ),
}

TABLE_ENV = "AITER_CONFIG_FLYDSL_RELU2_ROUTES"
_CONFIGS = Path(__file__).resolve().parents[2] / "configs"
DEFAULT_TABLE = _CONFIGS / "tuned_flydsl_relu2_routes.csv"


class RouteConfig(NamedTuple):
    """A route config: ``a_dtype`` ("bf16" or "fp8") selects the stage-1
    input, ``block_m`` is the sort block and both stages' ``tile_m``, and
    ``stage1`` / ``stage2`` are the remaining stage kwargs."""

    a_dtype: str
    block_m: int
    stage1: MappingProxyType
    stage2: MappingProxyType
    us: float


def _stage_kwargs(row: dict, stage: int) -> MappingProxyType:
    kwargs = {}
    for column, kwarg, default in _STAGE_COLUMNS[stage]:
        value = int(row[column])
        if value != default:
            kwargs[kwarg] = bool(value) if kwarg == "use_async_copy" else value
    return MappingProxyType(kwargs)


@functools.cache
def _load(path: str) -> dict[tuple, list[tuple[int, RouteConfig]]]:
    """{(gfx, cu_num, hidden_dim, inter_dim, experts, topk, a_dtype): [(token,
    config)]}, token-sorted."""
    table: dict[tuple, list[tuple[int, RouteConfig]]] = {}
    try:
        with open(path, newline="", encoding="utf-8") as source:
            rows = list(csv.DictReader(source))
    except FileNotFoundError:
        if path != str(DEFAULT_TABLE):
            raise
        return table
    for row in rows:
        if row["a_dtype"] not in ("bf16", "fp8"):
            raise ValueError(f"ReLU² route row with a_dtype {row['a_dtype']!r}")
        key = tuple(row[c] if c in ("gfx", "a_dtype") else int(row[c]) for c in _KEY)
        config = RouteConfig(
            row["a_dtype"],
            int(row["block_m"]),
            _stage_kwargs(row, 1),
            _stage_kwargs(row, 2),
            float(row["us"]),
        )
        table.setdefault(key, []).append((int(row["token"]), config))
    for key, rows in table.items():
        rows.sort(key=lambda r: r[0])
        tokens = [token for token, _ in rows]
        if len(set(tokens)) != len(tokens):
            raise ValueError(f"duplicate ReLU² route rows in {path} for {key}")
    return table


# MXFP8 rounds the inputs of both GEMMs: with both types accepted, take it only
# when its row is this much faster than bf16's, not on a tie.
FP8_MIN_GAIN = 0.01


def _tier(tokens: set[int], token: int) -> int | None:
    """The smallest token count in the table >= ``token`` (else the largest)."""
    if not tokens:
        return None
    above = [t for t in tokens if t >= token]
    return min(above) if above else max(tokens)


def relu2_routes_config(
    token: int,
    model_dim: int,
    inter_dim: int,
    experts: int,
    topk: int,
    *,
    a_dtypes: tuple[str, ...],
) -> RouteConfig | None:
    """Route config for ``token`` tokens routed ``topk`` ways over
    ``experts`` local experts, or None when the table has no row for the shape.

    ``a_dtypes`` are the activation types the caller accepts: ``("bf16",)`` or
    ``("fp8",)`` forces one, ``("bf16", "fp8")`` takes MXFP8 at the token tier
    only when its row is at least ``FP8_MIN_GAIN`` faster than bf16's (the MXFP8
    row's time includes the input quantization). MXFP8 changes the inputs of both
    GEMMs, so accept it only for experts trained with MXFP8 activations or on the
    user's request. The table is ``$AITER_CONFIG_FLYDSL_RELU2_ROUTES`` (which must
    exist), else the shipped one; edits to a table already read need
    ``clear_cache()``.
    """
    path = os.environ.get(TABLE_ENV) or str(DEFAULT_TABLE)
    return _config(path, token, model_dim, inter_dim, experts, topk, tuple(a_dtypes))


@functools.lru_cache(maxsize=4096)
def _config(
    path: str,
    token: int,
    model_dim: int,
    inter_dim: int,
    experts: int,
    topk: int,
    a_dtypes: tuple[str, ...],
) -> RouteConfig | None:
    from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime

    if not a_dtypes or not set(a_dtypes) <= {"bf16", "fp8"}:
        raise ValueError(f"a_dtypes must be bf16 and/or fp8, got {a_dtypes!r}")
    table = _load(path)
    shape = (get_gfx_runtime(), get_cu_num(), model_dim, inter_dim, experts, topk)
    # One token tier for all accepted types, so that only rows timed at the same
    # token count are compared.
    rows = [r for a_dtype in a_dtypes for r in table.get((*shape, a_dtype), [])]
    tier = _tier({t for t, _ in rows}, token)
    configs = {c.a_dtype: c for t, c in rows if t == tier}
    bf16, fp8 = configs.get("bf16"), configs.get("fp8")
    if bf16 is None or fp8 is None:
        return bf16 or fp8
    return fp8 if fp8.us < bf16.us * (1 - FP8_MIN_GAIN) else bf16


def clear_cache():
    """Re-read the table on the next lookup."""
    _load.cache_clear()
    _config.cache_clear()
