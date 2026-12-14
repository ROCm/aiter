# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tuned configs of the gate-only ReLU² MXFP4 MoE route stages.

The route stages are ``flydsl_moe_stage1`` with ``act="relu2"`` and
``gate_mode="gate_only"`` (W1 is ``[E, inter_dim, model_dim]``), and
``flydsl_moe_stage2`` with ``mode="reduce"`` and ``return_per_slot=True``: one
unweighted output row per route. Stage 1 reads bf16 activations (a16w4) or MXFP8
activations quantized by ``fused_dynamic_mxfp8_quant_moe_sort`` (a8w4); with MXFP8 it
writes an MXFP8 intermediate with the ``ceil448`` scale rule.

``gemm_moe_tune.py`` tunes these stages for ``use_g1u1=0`` / ``ActivationType.Relu2``
rows (``untuned_flydsl_relu2_routes.csv``) into ``tuned_flydsl_relu2_routes.csv``,
whose kernel names (``stage_name``) list the stage kwargs that differ from the
stage functions' defaults. ``relu2_routes_config`` reads that table.
"""

import csv
import functools
import os
import re
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple

# Stage kwargs a name can carry: (name tag, kwarg). A tag is written when the kwarg
# differs from the stage function's default (0 for these, 1 for k_wave).
_INT_KNOBS = (
    ("bnt", "b_nt"),
    ("xcd", "xcd_swizzle"),
    ("kw", "k_wave"),
    ("pf", "prefetch"),
)
_DEFAULTS = {"b_nt": 0, "xcd_swizzle": 0, "k_wave": 1, "prefetch": 0}
_ASYNC = "ac"
_STAGE_TAG = {1: "gonly", 2: "routes"}
_NAME = re.compile(
    r"flydsl_moe(?P<stage>[12])_a(?P<a>bf16|fp8)_wfp4_(?P<out>bf16|fp8)_"
    r"t(?P<tile_m>\d+)x(?P<tile_n>\d+)x(?P<tile_k>\d+)_(?:gonly|routes)"
    r"(?P<opts>(?:_[a-z]+\d*)*)"
)

TABLE_ENV = "AITER_CONFIG_FLYDSL_RELU2_ROUTES"
_CONFIGS = Path(__file__).resolve().parents[2] / "configs"
DEFAULT_TABLE = _CONFIGS / "tuned_flydsl_relu2_routes.csv"
UNTUNED_TABLE = _CONFIGS / "untuned_flydsl_relu2_routes.csv"


def stage_name(stage: int, a_dtype: str, tile_m: int, **kwargs) -> str:
    """Kernel name of a route stage; ``kwargs`` are the stage kwargs besides
    ``tile_m`` (``tile_n``, ``tile_k`` and any of the tunable knobs)."""
    out = a_dtype if stage == 1 else "bf16"
    name = (
        f"flydsl_moe{stage}_a{a_dtype}_wfp4_{out}_"
        f"t{tile_m}x{kwargs['tile_n']}x{kwargs['tile_k']}_{_STAGE_TAG[stage]}"
    )
    for tag, key in _INT_KNOBS:
        value = kwargs.get(key, _DEFAULTS[key])
        if value != _DEFAULTS[key]:
            name += f"_{tag}{value}"
    if kwargs.get("use_async_copy"):
        name += f"_{_ASYNC}"
    return name


def stage_kwargs(name: str) -> tuple[int, str, int, dict]:
    """``(stage, a_dtype, tile_m, kwargs)`` of a ``stage_name`` name."""
    match = _NAME.fullmatch(name)
    if match is None:
        raise ValueError(f"not a ReLU² route stage name: {name!r}")
    kwargs = {"tile_n": int(match["tile_n"]), "tile_k": int(match["tile_k"])}
    tags = dict(_INT_KNOBS)
    for opt in match["opts"].split("_")[1:]:
        if opt == _ASYNC:
            kwargs["use_async_copy"] = True
            continue
        tag = opt.rstrip("0123456789")
        if tag not in tags or tag == opt:
            raise ValueError(f"unknown option {opt!r} in {name!r}")
        kwargs[tags[tag]] = int(opt[len(tag) :])
    return int(match["stage"]), match["a"], int(match["tile_m"]), kwargs


def block_ms(a_dtype: str) -> tuple[int, ...]:
    """Sort block sizes the tuner tries (a16w4 spills from block_m 128 on)."""
    return (16, 32, 64) if a_dtype == "bf16" else (16, 32, 64, 128)


def stage1_candidates(a_dtype: str, block_m: int, model_dim: int, inter_dim: int):
    """Stage-1 kwargs (besides ``tile_m=block_m``) worth timing for a shape."""
    from aiter.ops.flydsl.moe_kernels import _MAX_LDS_BYTES, _gemm1_lds_bytes

    bf16 = a_dtype == "bf16"
    for tile_n in (32, 64, 128, 256) if bf16 else (64, 128, 256):
        for tile_k in (128, 256) if bf16 else (256,):
            # The K-slice waves are a small-M tool, as in get_flydsl_stage1_kernels.
            for k_wave in (1, 2, 4) if block_m <= 32 else (1,):
                n_waves = 4 // k_wave if bf16 else min(4, tile_n // 32)
                if (
                    inter_dim % tile_n
                    or model_dim % (k_wave * tile_k)
                    or (bf16 and tile_n % (16 * n_waves))
                    or (
                        bf16
                        and _gemm1_lds_bytes(block_m, tile_n, tile_k, k_wave)
                        > _MAX_LDS_BYTES
                    )
                    or (
                        not bf16 and k_wave > 1 and (n_waves < 2 or 4 * tile_n > tile_k)
                    )
                    # The fp32 MXFP8-quant C-shuffle plus the A tile must fit in
                    # LDS: the split C-shuffle epilogue fails to trace.
                    or (not bf16 and block_m * (4 * tile_n + tile_k + 4) > 160 * 1024)
                ):
                    continue
                for b_nt in (0, 2):
                    for xcd_swizzle in (0, 1, 4) if bf16 else (0, 4):
                        # use_async_copy only reaches the mixed (fp8) kernels.
                        for use_async_copy in (False,) if bf16 else (False, True):
                            yield {
                                "tile_n": tile_n,
                                "tile_k": tile_k,
                                "k_wave": k_wave,
                                "b_nt": b_nt,
                                "xcd_swizzle": xcd_swizzle,
                                "use_async_copy": use_async_copy,
                            }


def stage2_candidates(a_dtype: str, block_m: int, model_dim: int, inter_dim: int):
    """Stage-2 kwargs (besides ``tile_m=block_m``) worth timing for a shape."""
    bf16 = a_dtype == "bf16"
    for tile_n in (64, 128, 256) if bf16 else (128, 256):
        for tile_k in (128, 256):
            if model_dim % tile_n or inter_dim % tile_k:
                continue
            if bf16 and block_m * (tile_k * 2 + tile_n * 4) > 160 * 1024:
                continue
            # k_wave and prefetch are a16w4 only.
            for k_wave in (1, 2) if bf16 else (1,):
                if inter_dim % (k_wave * tile_k):
                    continue
                for prefetch in (0, 2) if bf16 else (0,):
                    for b_nt in (0, 2):
                        for xcd_swizzle in (0, 1, 4) if bf16 else (0, 4):
                            for use_async_copy in (False,) if bf16 else (False, True):
                                yield {
                                    "tile_n": tile_n,
                                    "tile_k": tile_k,
                                    "k_wave": k_wave,
                                    "prefetch": prefetch,
                                    "b_nt": b_nt,
                                    "xcd_swizzle": xcd_swizzle,
                                    "use_async_copy": use_async_copy,
                                }


class RouteConfig(NamedTuple):
    """A tuned route config: ``a_dtype`` ("bf16" or "fp8") selects the stage-1
    input, ``block_m`` is the sort block and both stages' ``tile_m``, and
    ``stage1`` / ``stage2`` are the remaining stage kwargs."""

    a_dtype: str
    block_m: int
    stage1: MappingProxyType
    stage2: MappingProxyType
    us: float


def _a_dtype(q_dtype_a: str) -> str | None:
    if q_dtype_a == "torch.bfloat16":
        return "bf16"
    if q_dtype_a.startswith("torch.float8_e4m3"):
        return "fp8"
    return None


@functools.cache
def _load(path: str) -> dict[tuple, list[tuple[int, RouteConfig]]]:
    """{(gfx, cu_num, model_dim, inter_dim, expert, topk, a_dtype): [(token, config)]},
    token-sorted, from a tuned table's ReLU² route rows."""
    table: dict[tuple, list[tuple[int, RouteConfig]]] = {}
    try:
        with open(path, newline="", encoding="utf-8") as source:
            rows = list(csv.DictReader(source))
    except FileNotFoundError:
        return table
    for row in rows:
        a_dtype = _a_dtype(row["q_dtype_a"])
        if (
            row["act_type"] != "ActivationType.Relu2"
            or int(row["use_g1u1"])
            or a_dtype is None
            or not row["kernelName1"]
            or float(row["us"]) <= 0
        ):
            continue
        stages = [stage_kwargs(row[f"kernelName{i}"]) for i in (1, 2)]
        block_m = int(row["block_m"])
        if any(s[1] != a_dtype or s[2] != block_m for s in stages):
            raise ValueError(f"ReLU² route row with mismatched kernels: {row}")
        key = (
            row["gfx"],
            int(row["cu_num"]),
            *(int(row[c]) for c in ("model_dim", "inter_dim", "expert", "topk")),
            a_dtype,
        )
        config = RouteConfig(
            a_dtype,
            block_m,
            MappingProxyType(stages[0][3]),
            MappingProxyType(stages[1][3]),
            float(row["us"]),
        )
        table.setdefault(key, []).append((int(row["token"]), config))
    for key, rows in table.items():
        rows.sort(key=lambda r: r[0])
        tokens = [token for token, _ in rows]
        if len(set(tokens)) != len(tokens):
            raise ValueError(f"duplicate ReLU² route rows in {path} for {key}")
    return table


def _tier(tokens: set[int], token: int) -> int | None:
    """The smallest tuned token count >= ``token`` (else the largest)."""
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
    """Tuned route config for ``token`` tokens routed ``topk`` ways over
    ``experts`` local experts, or None when the table has no row for the shape.

    ``a_dtypes`` are the activation types the caller accepts: ``("bf16",)`` or
    ``("fp8",)`` forces one, ``("bf16", "fp8")`` takes the faster row (the MXFP8
    row's time includes the input quantization). MXFP8 changes the inputs of both
    GEMMs, so accept it only for experts trained with MXFP8 activations or on the
    user's request. The table is ``$AITER_CONFIG_FLYDSL_RELU2_ROUTES``, else the
    shipped one; edits to a table already read need ``clear_cache()``.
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
    configs = [c for t, c in rows if t == tier]
    return min(configs, key=lambda c: c.us) if configs else None


def clear_cache():
    """Re-read the table on the next lookup."""
    _load.cache_clear()
    _config.cache_clear()
