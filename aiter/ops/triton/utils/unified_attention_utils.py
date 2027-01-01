# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Loads tuning configs for unified attention.

Each op is a flat table of configs, keyed by the case it covers. A key lists
only the axes that matter, joined by '.':

    {
      "schema": {"attn_2d": ["D", "Q", "SW", "DT"]},

      "attn_2d": {
        "D_LEQ_128.Q_LEQ_1.SW": {...},   # head_size <= 128, decode, sliding window
        "D_LEQ_128.Q_LEQ_1":    {...},   # head_size <= 128, decode
        "D_EQ_192":             {...},   # head_size == 192 and nothing else
        "D_GEQ_512":            {...},   # head_size >= 512, any query length
        "DT_fp8_fp8":           {...},   # fp8 query and KV cache
        "any":                  {...}
      },

      "reduce": {"num_warps": 2, "num_stages": 1, "waves_per_eu": 2}
    }

Lookup walks the axes in the order "schema" lists them and takes the first key
that exists: an exact EQ first, then inclusive RANGE bounds from narrow to wide,
then LEQ bounds ascending, then GEQ
descending, then "any". So the leftmost axis wins: D before Q is what makes
head_size outrank max_seqlen_q.
Dtypes fall back too: DT_fp8_fp8, then DT_fp8_any, DT_any_fp8, then "any". The second dtype is the K
cache's; a V cache of another dtype (A8K4V8: NVFP4 K, fp8 V; A8K4V4PT: NVFP4 K, fp4pt V) first tries
DT_<q>_<k>_<v>, e.g. DT_fp8_nvfp4_fp8 or DT_fp8_nvfp4_fp4pt, then that same chain.
SW is the keys a row can see, min(window, max_seqlen_k), and 0 with no window:
SW_GEQ_<n> targets a window size, a bare SW matches any window, and a table
may not mix SW_LEQ and SW_GEQ keys.
KV (Triton only) bounds the KV rows a call reads, num_seqs * max_seqlen_k * KV
heads: the work a split-KV launch can spread over the GPU.
DV (Triton only) is the V head size. D is the wider of the Q/K and V heads, so
D_EQ_192.DV_EQ_128 matches only Q/K head 192 with V head 128.

A section with no axes, like reduce above, is just a config.

Tile size and number of splits (segments) are derived from the following parameters:
TILE_SIZE_MIN/MAX, and MIN_SEGMENTS/MAX_SEGMENTS/SEGMENTS_PER_CU, plus MFMA_DIM
and the SPLIT_MIN_* floors; see compute_segment_params.
SPLIT_PROGRAMS_PER_CU in a kv_split entry splits KV by each sequence's real length
(bf16 Q, head size 64, up to 4 query heads per KV head). The split also needs
its other SPLIT_* keys in the kv_split, attn_3d and reduce entries; see
_length_aware_split.
"""

import copy
import functools
import itertools

import torch
import triton

from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.config_utils import (
    USE_LRU_CACHE,
    load_config_json,
    resolve_config_dir,
)
from aiter.ops.triton.utils.types import e4m3_dtype

_CONFIG_NAME = "UNIFIED-ATTENTION"
_OPS = (
    "attn_2d",
    "attn_2d_deterministic",
    "attn_3d",
    "reduce",
    "kv_split",
    "attn_decode_2h",
)

# Groups of RDNA GPUs have similar hardware. Use the same config file until further investigation shows they diverge.
_ARCH_ALIAS = {
    "gfx1101": "gfx1100",
    "gfx1102": "gfx1100",
}

_SEP = "."

_AXIS_KIND = {
    "D": "num",  # head_size
    "G": "num",  # num_queries_per_kv, the query heads sharing a KV head (GQA group)
    "Q": "num",  # max_seqlen_q; Q_LEQ_1 is decode
    "BS": "num",  # block_size, the KV page size
    "SW": "opt_num",  # keys a row can see, 0 when off; bare SW = any window
    "SKLT": "bool",  # max_seqlen_k < 2048
    "KV": "num",  # Triton only: num_seqs * max_seqlen_k * KV heads
    "DV": "num",  # Triton only: head_size_v, the V head size
    "SHUF": "bool",  # shuffled_kv_cache
    "DT": "enum",  # (q dtype tag, K cache dtype tag[, V cache dtype tag when it differs])
    # 2d programs per CU, rounded up to a power of 2, so P bounds must be powers of 2
    "P": "num",
    "C": "num",  # CU count
    "H": "num",  # query heads
    "K": "num",  # maximum KV length
    "SIMPLE": "bool",  # single-sequence, plain causal MHA prefill
    "EQ": "bool",  # equal query and KV lengths
}


def get_dtype_str(dtype: torch.dtype) -> str:
    if dtype == torch.uint8:
        return "nvfp4"
    if dtype == torch.float4_e2m1fn_x2:
        # A8K4V4PT's V cache: e2m1 with one fp32 scale per token (see unified_attention.FP4PT_V_DTYPE)
        return "fp4pt"
    if dtype == e4m3_dtype:
        return "fp8"
    if dtype in (torch.bfloat16, torch.float16):
        return "bf16"
    raise ValueError(f"No unified attention config tag for dtype: {dtype}")


def _axis_of(component: str) -> str:
    """``D_LEQ_128`` -> ``D``, ``DT_fp8_fp8`` -> ``DT``, ``SW`` -> ``SW``."""
    return "DT" if component.startswith("DT_") else component.split("_")[0]


def _canonical(key: str, axes: tuple) -> tuple:
    """Expand a key to one slot per axis, ``any`` where it says nothing."""
    slot = dict.fromkeys(axes, "any")
    if key != "any":
        for part in key.split(_SEP):
            slot[_axis_of(part)] = part
    return tuple(slot[a] for a in axes)


@functools.lru_cache(maxsize=256)
def _index(keys: tuple, axes: tuple) -> tuple:
    """Build ``(slots -> key, components used per axis)``.

    Cached on the key names, which is all it depends on.
    """
    parts = {a: set() for a in axes}
    for key in keys:
        if key != "any":
            for part in key.split(_SEP):
                parts[_axis_of(part)].add(part)
    # every matching LEQ key outranks every GEQ key, so one direction per axis
    for a in axes:
        if _AXIS_KIND[a] == "opt_num":
            dirs = {p.split("_")[1] for p in parts[a] if "_" in p}
            assert not {"LEQ", "GEQ"} <= dirs, (
                f"{_CONFIG_NAME}: {a} keys mix LEQ and GEQ "
                f"({sorted(parts[a])}); use one direction"
            )
    return {_canonical(k, axes): k for k in keys}, parts


def _bound(component: str) -> int:
    return int(component.rsplit("_", 1)[1])


def _range_bounds(component: str) -> tuple[int, int]:
    lo, hi = (int(v) for v in component.rsplit("_", 2)[1:])
    assert lo <= hi, f"Invalid config range: {component}"
    return lo, hi


def _candidates(axis: str, value, parts: set) -> list[str]:
    """Components of `axis` matching `value`, most specific first."""
    kind = _AXIS_KIND[axis]
    if kind == "bool":
        return ([axis] if value else []) + ["any"]
    if kind == "enum":
        q, kv = value[:2]
        # a V cache dtype unlike K's (A8K4V8) tries its own DT_q_k_v first
        own = (
            [f"{axis}_{q}_{kv}_{value[2]}"] if len(value) > 2 and value[2] != kv else []
        )
        return own + [f"{axis}_{q}_{kv}", f"{axis}_{q}_any", f"{axis}_any_{kv}", "any"]
    if kind == "opt_num" and not value:
        return ["any"]

    eq = sorted(c for c in parts if c.startswith(f"{axis}_EQ_"))
    ranges = sorted(
        (c for c in parts if c.startswith(f"{axis}_RANGE_")),
        key=lambda c: (_range_bounds(c)[1] - _range_bounds(c)[0], _range_bounds(c)),
    )
    leq = sorted((c for c in parts if c.startswith(f"{axis}_LEQ_")), key=_bound)
    geq = sorted(
        (c for c in parts if c.startswith(f"{axis}_GEQ_")), key=_bound, reverse=True
    )
    return (
        [c for c in eq if value == _bound(c)]
        + [c for c in ranges if _range_bounds(c)[0] <= value <= _range_bounds(c)[1]]
        + [c for c in leq if value <= _bound(c)]
        + [c for c in geq if value >= _bound(c)]
        + ([axis] if kind == "opt_num" else [])
        + ["any"]
    )


def _lookup(table: dict, axes: tuple, values: dict) -> tuple:
    """Return ``(key, config)`` for this call."""
    if not axes:
        return None, dict(table)
    index, parts = _index(tuple(table), axes)
    per_axis = [_candidates(a, values[a], parts[a]) for a in axes]
    for slots in itertools.product(*per_axis):
        if slots in index:
            key = index[slots]
            return key, dict(table[key])
    raise KeyError(
        "no entry for "
        + " ".join(f"{a}={values[a]!r}" for a in axes)
        + f"; every table needs an 'any' entry (keys: {sorted(table)[:8]})"
    )


def compute_tile_params(config: dict, block_size: int) -> dict:
    """Derive TILE_SIZE from the tuned bounds and the runtime page size."""
    if "TILE_SIZE_MIN" not in config and "TILE_SIZE_MAX" not in config:
        return config
    hi = config.pop("TILE_SIZE_MAX", None)
    lo = config.pop("TILE_SIZE_MIN", 1)
    tile = triton.next_power_of_2(block_size)
    config["TILE_SIZE"] = max(lo, tile if hi is None else min(hi, tile))
    return config


def compute_segment_params(config: dict, params) -> dict:
    """Derive NUM_SEGMENTS: how many ways to split the KV range for one query.

    The reduce section carries the same parameters plus SMALL_SPLIT_MAX, and
    gets num_warps out of this instead of a segment count: one warp is enough
    when the split landed on its floor.
    """
    if "SEGMENTS_PER_CU" not in config:
        return config
    small_split_max = config.pop("SMALL_SPLIT_MAX", None)
    per_cu = config.pop("SEGMENTS_PER_CU")
    split_per_cu = config.pop("SPLIT_SEGMENTS_PER_CU", None)
    lo = config.pop("MIN_SEGMENTS", 1)
    cap = config.pop("MAX_SEGMENTS", None)
    tile_lo = config.pop("SEGMENT_TILE_MIN", 1)
    tile_hi = config.pop("SEGMENT_TILE_MAX", None)
    mfma_dim = config.pop("MFMA_DIM", None)
    min_tiles = config.pop("SPLIT_MIN_TILES", 0)
    min_share = config.pop("SPLIT_MIN_SHARE", 0)
    min_fill = config.pop("SPLIT_MIN_FILL", 0)
    fit_budget = config.pop("SPLIT_FIT_BUDGET", False)
    seqs_per_tile = config.pop("SPLIT_SEQS_PER_TILE", 0)

    # tokens one segment must cover, so the split never outruns the context
    tile = triton.next_power_of_2(params.block_size)
    tile = max(tile_lo, tile if tile_hi is None else min(tile_hi, tile))
    kv_len = params.max_seqlen_k
    # a sliding-window split carves only the window: rows see at most
    # window + q - 1 keys
    if params.sliding_window > 0:
        kv_len = min(kv_len, params.sliding_window + params.max_seqlen_q - 1)
    limit = triton.cdiv(kv_len, tile)
    too_many_seqs = seqs_per_tile and params.num_seqs > seqs_per_tile * limit
    if cap is not None:
        limit = min(cap, limit)

    def num_segments(per_cu):
        budget = params.num_sms * per_cu
        prgms = max(1, params.num_2d_prgms)
        # this is specific to gfx950 gluon as the num waves depends on mfma dim there
        if mfma_dim:
            num_waves = max(
                1, triton.next_power_of_2(params.num_queries_per_kv) // mfma_dim
            )
            budget //= num_waves
        share = triton.cdiv(budget, prgms)
        if fit_budget:
            share = 1 << ((budget // prgms).bit_length() - 1) if budget >= prgms else 0
        too_full = budget < min_fill * prgms
        if limit <= min_tiles or share < min_share or too_full or too_many_seqs:
            return 1
        claim = max(min(lo, limit), min(limit, max(1, share)))
        return triton.next_power_of_2(claim)

    segments = num_segments(per_cu)
    if split_per_cu is not None:
        # the length-aware split's cap; NUM_SEGMENTS stays the uniform split
        config["SPLIT_NUM_SEGMENTS"] = num_segments(split_per_cu)
    if small_split_max is None:
        config["NUM_SEGMENTS"] = segments
    elif segments <= min(small_split_max, limit):
        # the split landed on its floor: too few segments to be worth 2 warps
        config["num_warps"] = 1
    return config


def _axis_values(
    head_size,
    max_seqlen_q,
    max_seqlen_k,
    sliding_window,
    shuffled_kv_cache,
    block_size,
    q_dtype,
    kv_dtype,
    programs_per_cu,
    num_queries_per_kv=1,
    v_dtype=None,
    extra_axes=(),
) -> dict:
    return {
        "D": head_size,
        "G": num_queries_per_kv,
        "Q": max_seqlen_q,
        "BS": block_size,
        "SW": max(1, min(sliding_window, max_seqlen_k)) if sliding_window > 0 else 0,
        "SKLT": max_seqlen_k < 2048,
        "SHUF": shuffled_kv_cache,
        "DT": (get_dtype_str(q_dtype), get_dtype_str(kv_dtype))
        + ((get_dtype_str(v_dtype),) if v_dtype is not None else ()),
        "P": programs_per_cu,
        **dict(extra_axes),
    }


def _prefill_axes(params) -> tuple:
    table = getattr(params, "block_table", None)
    out = getattr(params, "out", None)
    simple = (
        getattr(params, "num_seqs", 0) == 1
        and getattr(params, "num_queries_per_kv", 0) == 1
        and getattr(params, "num_tokens", 0) == params.max_seqlen_q
        and params.max_seqlen_k >= params.max_seqlen_q > 1
        and getattr(params, "causal", False)
        and not getattr(params, "all_decode", True)
        and not params.shuffled_kv_cache
        and params.sliding_window <= 0
        and getattr(params, "softcap", 0) == 0
        and not getattr(params, "use_alibi_slopes", False)
        and not getattr(params, "use_qq_bias", False)
        and params.head_size == params.head_size_v
        and params.q_dtype == params.kv_cache_dtype == torch.bfloat16
        and getattr(params, "v_cache_dtype", params.kv_cache_dtype) == torch.bfloat16
        and out is not None
        and out.dtype == params.q_dtype
        and all(
            getattr(params, name, None) is None
            for name in (
                "sinks",
                "q_scales",
                "q_descale",
                "k_descale",
                "v_descale",
                "output_scale",
            )
        )
        and table is not None
        and table.stride(1) == 1
        and table.stride(0) == table.shape[1]
        and table.shape[1] == triton.cdiv(params.max_seqlen_k, params.block_size)
    )
    return (
        ("C", getattr(params, "num_sms", 0)),
        ("H", getattr(params, "num_query_heads", 0)),
        ("K", params.max_seqlen_k),
        ("SIMPLE", simple),
        ("EQ", params.max_seqlen_q == params.max_seqlen_k),
    )


def _extra_axes(op: str, params, backend: str) -> tuple:
    if backend == "gluon":
        return _prefill_axes(params) if op == "attn_2d" else ()
    kv_rows = (
        getattr(params, "num_seqs", 0)
        * params.max_seqlen_k
        * getattr(params, "num_kv_heads", 0)
    )
    return (("KV", kv_rows), ("DV", params.head_size_v))


def _programs_per_cu(params) -> int:
    return triton.next_power_of_2(triton.cdiv(params.num_2d_prgms, params.num_sms))


def _read_config(backend: str, arch: str | None):
    if arch is None:
        arch = arch_info.get_arch()
    cfg_dir = resolve_config_dir(
        "attention", _CONFIG_NAME, backend=backend, arch=_ARCH_ALIAS.get(arch, arch)
    )
    return load_config_json(f"{cfg_dir}/DEFAULT.json", required=False), cfg_dir


def _load(op: str, backend, arch: str | None) -> tuple:
    """Return ``(table, axes, cfg_dir)`` for one op."""
    config, cfg_dir = _read_config(backend, arch)
    if config is None:
        raise AssertionError(
            f"Required config file doesn't exist: {cfg_dir}/DEFAULT.json"
        )

    if op not in config:
        raise KeyError(f"{_CONFIG_NAME}[{op}] in {cfg_dir}: file has no {op} section")
    axes = tuple(config.get("schema", {}).get(op, []))
    unknown = [a for a in axes if a not in _AXIS_KIND]
    assert not unknown, (
        f"{_CONFIG_NAME}[{op}] in {cfg_dir}: schema names unknown axes {unknown} "
        f"(known: {sorted(_AXIS_KIND)})"
    )
    return config[op], axes, cfg_dir


@functools.lru_cache(maxsize=64 if USE_LRU_CACHE else 0)
def has_unified_attention_config(
    op: str, backend: str = "triton", arch: str | None = None
) -> bool:
    """Return whether the arch opts into this mode through its config section."""
    config, _ = _read_config(backend, arch)
    return config is not None and op in config


@functools.lru_cache(maxsize=1024 if USE_LRU_CACHE else 0)
def _get_unified_attention_config_cached(
    op: str,
    head_size: int,
    max_seqlen_q: int,
    max_seqlen_k: int,
    sliding_window: int,
    shuffled_kv_cache: bool,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    block_size: int,
    programs_per_cu: int,
    backend: str,
    arch: str | None,
    num_queries_per_kv: int = 1,
    v_cache_dtype: torch.dtype | None = None,
    extra_axes: tuple = (),
) -> dict:
    assert op in _OPS, f"Unknown config op {op!r}, expected one of {_OPS}"
    assert head_size > 0, "head_size must be positive"
    assert block_size > 0, "block_size must be positive"

    table, axes, _ = _load(op, backend, arch)
    values = _axis_values(
        head_size,
        max_seqlen_q,
        max_seqlen_k,
        sliding_window,
        shuffled_kv_cache,
        block_size,
        q_dtype,
        kv_dtype,
        programs_per_cu,
        num_queries_per_kv,
        v_dtype=v_cache_dtype,
        extra_axes=extra_axes,
    )
    _, config = _lookup(table, axes, values)
    return compute_tile_params(config, block_size)


def get_unified_attention_config(
    op: str,
    params,
    backend: str = "triton",
    arch: str | None = None,
) -> dict:
    """Load the config for one op.

    Args:
        op: attn_2d | attn_2d_deterministic | attn_3d | reduce | kv_split | attn_decode_2h.
        params: the _UAParams for this call; every axis is read from it.
        backend: "triton" or "gluon". The two take disjoint config
            params, so a config from the wrong backend is not usable.
        arch: resolve another arch's table, for tooling and tests. Leave None
            in kernels.

    Returns:
        The config, as a fresh deep copy that is safe to mutate.
    """
    config = _get_unified_attention_config_cached(
        op,
        # no asymmetric-head configs yet, pick by the wider of the two heads
        max(params.head_size, params.head_size_v),
        params.max_seqlen_q,
        params.max_seqlen_k,
        params.sliding_window,
        params.shuffled_kv_cache,
        params.q_dtype,
        params.kv_cache_dtype,
        params.block_size,
        _programs_per_cu(params),
        backend,
        arch,
        params.num_queries_per_kv,
        v_cache_dtype=getattr(params, "v_cache_dtype", None),
        extra_axes=_extra_axes(op, params, backend),
    )
    # NUM_SEGMENTS is derived out here rather than in the cached lookup: it
    # reads the launch's program count, which is not part of the cache key.
    return compute_segment_params(copy.deepcopy(config), params)


def explain(op: str, params, backend: str = "triton", arch: str | None = None) -> str:
    """Report which entry a lookup lands on, and the config it yields."""
    table, axes, cfg_dir = _load(op, backend, arch)
    values = _axis_values(
        max(params.head_size, params.head_size_v),
        params.max_seqlen_q,
        params.max_seqlen_k,
        params.sliding_window,
        params.shuffled_kv_cache,
        params.block_size,
        params.q_dtype,
        params.kv_cache_dtype,
        _programs_per_cu(params),
        params.num_queries_per_kv,
        v_dtype=getattr(params, "v_cache_dtype", None),
        extra_axes=_extra_axes(op, params, backend),
    )
    key, config = _lookup(table, axes, values)
    derived = compute_segment_params(
        compute_tile_params(dict(config), params.block_size), params
    )

    lines = [
        f"{_CONFIG_NAME}[{op}]  {cfg_dir}",
        f"  axes {list(axes)}",
        "  " + "  ".join(f"{a}={values[a]!r}" for a in axes),
        f"  matched: {key or '(flat config, no axes)'}",
        "  leaf:",
    ]
    lines += [f"    {k:22} = {v}" for k, v in sorted(config.items())]
    for name, value in sorted(derived.items()):
        if config.get(name) != value:
            lines.append(f"    {name:22} = {value}   (derived)")
    return "\n".join(lines)
