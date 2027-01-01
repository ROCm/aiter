# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The legacy tuned tables' columns and reader, and v2 dispatch's caches.

`read_table` is the CSV reader of the legacy `get_2stage_cfgs`; v2 reads a legacy table
with it only to convert it (`convert`, and `tuned_table` for a legacy table in
`AITER_MOEV2_TUNED_TABLE`). For `tuned_token` (the token both legacy and v2 key a call
on), the tier rows' keys are read straight from the shipped legacy default table's
files. v2 dispatch looks its rows up in `tuned_table`.

Every cache in v2 dispatch that depends on tuned tables, environment variables or the
arch is declared with `@cached` (the default-parameter helpers in `segments/defaults.py`
are cleared by name), so `clear_cache()` resets all of them at once; tests call it after
changing AITER_MOEV2_TUNED_TABLE or patching the arch, and legacy's
`get_2stage_cfgs.cache_clear` calls it. It does not re-read the shipped converted tables
(`tuned_table._shipped`), read once per process: a table rewritten (by a tuner, say)
reaches v2 in the next process, once reconverted.

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
The legacy MoE path calls `read_table` and `index_columns` (factored out of its
`get_cfg_2stages`), `tuned_token` and `clear_cache` through `moev2_tuned`:
changes to them must keep legacy behavior
(`python tests/moe_dispatch/snapshot.py --check`). Please coordinate any change in this
module with the moev2 owners (@qli88). See aiter/moev2/README.md.
"""

import bisect
import csv
import functools
import os

from aiter import logger
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime, gfx_from_cu_num
from aiter.ops.flydsl.mxfp4_kname import _is_mxfp4_kname

from .. import envs
from ..shapes import _PADDED_M_TIERS, get_padded_M

_CACHES: list = []
# `gfx` cells that mean "no arch" (a merge fills 0): backfilled from `cu_num`.
_GFX_PLACEHOLDERS = ("", "0", "nan", "None")


def cached(fn=None, *, maxsize=None):
    """`functools.lru_cache` that `clear_cache()` also clears."""

    def wrap(f):
        wrapped = functools.lru_cache(maxsize=maxsize)(f)
        _CACHES.append(wrapped)
        return wrapped

    return wrap(fn) if fn is not None else wrap


def clear_cache():
    """Clear every v2 dispatch cache and re-read the moev2 environment variables."""
    from .. import envs
    from ..segments import defaults

    for cache in _CACHES:
        cache.cache_clear()
    # Plain lru_caches: moved verbatim from the legacy code, which shares them.
    for helper in (defaults.get_block_size_M, defaults.use_nt, defaults.get_ksplit):
        helper.cache_clear()
    envs.reload()


_ACT_TYPE_DISABLED_KEY = "__ignore__"
# `_tag` of a row a FlyDSL row replaced, kept next to it (legacy `flydsl_fallback_tag`).
FLYDSL_FALLBACK_TAG = "flydsl_fallback"

# The columns a tuned-table row is keyed on.
INDEX_COLUMNS = (
    "gfx",
    "cu_num",
    "token",
    "model_dim",
    "inter_dim",
    "expert",
    "topk",
    "act_type",
    "dtype",
    "q_dtype_a",
    "q_dtype_w",
    "q_type",
    "use_g1u1",
    "doweight_stage1",
)
# A dedicated table (`config_file=`, the FHMoE path) is also keyed on these.
DEDICATED_INDEX_COLUMNS = (
    "shared_expert_id",
    "hidden_pad",
    "intermediate_pad",
    "gate_mode",
)


def index_columns(dedicated: bool) -> list:
    return list(INDEX_COLUMNS + (DEDICATED_INDEX_COLUMNS if dedicated else ()))


def ensure_gfx_column(df):
    """Guarantee a usable `gfx` column, migrating legacy cu_num-only CSVs."""
    if "gfx" not in df.columns:
        df = df.copy()
        df["gfx"] = df["cu_num"].map(gfx_from_cu_num)
        return df
    # Backfill placeholder/missing gfx (e.g. 0 filled when merging a config
    # that lacks the column against ones that have it).
    bad = df["gfx"].isna() | df["gfx"].astype(str).isin(_GFX_PLACEHOLDERS)
    if bad.any():
        df = df.copy()
        df.loc[bad, "gfx"] = df.loc[bad, "cu_num"].map(gfx_from_cu_num)
    return df


def read_table(tune_file, _INDEX_COLS, dedicated, tag=None):
    """Read one tuned CSV into `(primary, fallback)` dicts keyed on `_INDEX_COLS`.

    `fallback` ignores `act_type` and is empty for a dedicated table. A `tag` keeps
    only the rows with that `_tag` (rows tuned with a swiglu_limit, or the rows FlyDSL
    rows replaced); without one, the replaced rows are left out.
    """
    import pandas as pd

    df = pd.read_csv(tune_file)
    df = ensure_gfx_column(df)
    if tag is not None:
        tags = df["_tag"] if "_tag" in df.columns else pd.Series("", index=df.index)
        df = df[tags.fillna("").astype(str) == tag]
    elif "_tag" in df.columns:
        df = df[df["_tag"].fillna("") != FLYDSL_FALLBACK_TAG]
    if dedicated or "intermediate_pad" not in df.columns:
        result = _table_dicts(df, _INDEX_COLS, dedicated, tune_file)
    else:
        # A default-table row with a nonzero intermediate_pad is keyed on
        # `_INDEX_COLS` plus that pad and only matches calls with it. Other rows
        # (blank or 0) keep the `_INDEX_COLS` key and match any pad.
        pad = pd.to_numeric(df["intermediate_pad"], errors="coerce").fillna(0)
        pad = pad.astype(int)
        df = df.drop(columns="intermediate_pad")
        result = _table_dicts(df[pad == 0], _INDEX_COLS, dedicated, tune_file)
        padded = df[pad != 0].assign(intermediate_pad=pad[pad != 0])
        if not padded.empty:
            padded = _table_dicts(
                padded, _INDEX_COLS + ["intermediate_pad"], dedicated, tune_file
            )
            for table, rows in zip(result, padded):
                table.update(rows)
    return result


def _table_dicts(df, _INDEX_COLS, dedicated, tune_file):
    # Primary dict: keep original act_type for exact-match lookup.
    df_primary = df.copy()
    dup_mask = df_primary.duplicated(subset=_INDEX_COLS, keep="first")
    if dup_mask.any():
        if dedicated:
            raise ValueError(f"Duplicate dedicated FHMoE rows in {tune_file}")
        logger.warning(
            f"[fused_moe] duplicate tuned rows (primary) in {tune_file}; "
            f"keeping first match for {int(dup_mask.sum())} rows"
        )
        df_primary = df_primary.loc[~dup_mask]
    primary = df_primary.set_index(_INDEX_COLS).to_dict("index")

    if dedicated:
        return primary, {}

    # Fallback dict: disable act_type so any activation can match.
    df_fallback = df.copy()
    if "kernelName1" in df_fallback.columns:
        is_ck2stages = (
            df_fallback["kernelName1"]
            .fillna("")
            .astype(str)
            .str.contains("moe_ck2stages")
        )
        df_fallback = df_fallback.loc[~is_ck2stages]
    for column in ("kernelName1", "kernelName2"):
        if column in df_fallback.columns:
            is_mxfp4 = df_fallback[column].map(_is_mxfp4_kname)
            df_fallback = df_fallback.loc[~is_mxfp4]
    if "act_type" in df_fallback.columns:
        df_fallback["act_type"] = _ACT_TYPE_DISABLED_KEY
    dup_mask = df_fallback.duplicated(subset=_INDEX_COLS, keep="first")
    if dup_mask.any():
        logger.warning(
            f"[fused_moe] duplicate tuned rows after disabling act_type in {tune_file}; "
            f"keeping first match for {int(dup_mask.sum())} rows"
        )
        df_fallback = df_fallback.loc[~dup_mask]
    fallback = df_fallback.set_index(_INDEX_COLS).to_dict("index")

    return primary, fallback


def exact_key(problem):
    """The legacy-typed key of `problem`'s exact row."""
    keys = problem.log_keys()
    return keys[:7] + (str(problem.activation.activation),) + keys[8:]


# A default-table row at a token count off the get_padded_M buckets, above this many
# tokens, is a tier of its shape (Kimi-K3.1's A4W4 row at 3584) unless it is keyed on a
# nonzero intermediate_pad (`_tier_keys` skips it). Off-bucket rows at or below it
# (decode-size rows of other models) stay unreachable, and decode calls never read the
# table.
EXTRA_TIER_MIN_TOKENS = 1024


def tuned_token(M, *shape, config_file=None):
    """The token a lookup for M rows keys on, the one place it is decided: the smallest
    tier in [M, get_padded_M(M)), else get_padded_M(M).

    `shape`: `get_2stage_cfgs`'s positional arguments after the token, model_dim ..
    doweight_stage1, flat; its tiers are the default table's rows of that exact shape
    and activation, less any keyed on a nonzero intermediate_pad. No `shape` (the call
    cache's row key, never a lookup's) takes the tiers of every shape, so calls that
    share it share the token of any shape. A dedicated table (`config_file`) and the
    swiglu-limit and STAGE2_FP8 tables have no tiers, and none apply while
    `AITER_MOEV2_TUNED_TABLE` names a user's table (which may lack the shipped tier row
    v2 would then key on; `clear_cache()` re-reads it). A prefill call pays cache hits
    only: `_shape_tiers`, plus `_tiers` when one of its dims' tiers lies in
    [M, get_padded_M(M)); a call of up to `EXTRA_TIER_MIN_TOKENS` rows, `get_padded_M`
    only.
    """
    padded = get_padded_M(M)
    if M <= EXTRA_TIER_MIN_TOKENS or config_file is not None:
        return padded
    if not shape:
        tiers = _all_tiers()
    else:
        # dims first: ints hash fast, the full shape's enums do not
        by_dims = _shape_tiers().get(shape[:4])
        if by_dims is None:
            return padded
        # no tier of these dims in [M, padded): skip the full shape's hit
        union = by_dims[0]
        i = bisect.bisect_left(union, M)
        if i == len(union) or union[i] >= padded:
            return padded
        tiers = _tiers(shape)
    for t in tiers:
        if M <= t < padded:
            return t
    return padded


@cached
def _tiers(shape):
    """The sorted tier tokens of `shape` (`tuned_token`'s), as a tuple."""
    by_dims = _shape_tiers().get(shape[:4])
    if by_dims is None:
        return ()
    dtype, q_a, q_w, q_type, g1u1, act, dw1 = shape[4:11]
    key = (str(act), str(dtype), str(q_a), str(q_w), str(q_type), g1u1, dw1)
    return tuple(by_dims[1].get(key + (get_gfx_runtime(), get_cu_num()), ()))


def _is_tier_token(token) -> bool:
    """A prefill token count off the buckets: above `EXTRA_TIER_MIN_TOKENS`, below
    `_PADDED_M_TIERS[0]`, not a power of two."""
    return (
        EXTRA_TIER_MIN_TOKENS < token < _PADDED_M_TIERS[0] and token & (token - 1) != 0
    )


@cached
def _tier_keys():
    """The keys, typed as `read_table` types them, of the shipped default table's
    rows at a tier token (`_is_tier_token`), read straight from the files legacy's
    `AITER_CONFIG_FMOE_FILE` merges: no merge, no log, no read of the whole table.
    A row keyed on a nonzero intermediate_pad is no tier, so its key is not here.
    Empty while `AITER_CONFIG_FMOE` names a user's table."""
    from aiter.jit.core import AITER_CONFIG_FMOE, model_config_files

    if os.environ.get("AITER_CONFIG_FMOE", "").strip():
        return set()
    keys = set()
    for path in [AITER_CONFIG_FMOE, *model_config_files("tuned_fmoe")]:
        if not path or not os.path.isfile(path):
            continue  # as the merge skips it
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                token = int(float(row["token"]))
                # A row keyed on a nonzero intermediate_pad (`read_table`) only
                # matches calls with that pad, which `tuned_token` does not see.
                if (
                    not _is_tier_token(token)
                    or (row.get("_tag") or "") == FLYDSL_FALLBACK_TAG
                    or _pad(row.get("intermediate_pad")) != 0
                ):
                    continue
                cu_num = int(float(row["cu_num"]))
                gfx = (row.get("gfx") or "").strip()
                if gfx in _GFX_PLACEHOLDERS:
                    gfx = gfx_from_cu_num(cu_num)
                dims = tuple(int(float(row[c])) for c in INDEX_COLUMNS[3:7])
                names = tuple(row[c] for c in INDEX_COLUMNS[7:12])
                flags = tuple(_flag(row[c]) for c in INDEX_COLUMNS[12:])
                keys.add((gfx, cu_num, token, *dims, *names, *flags))
    return keys


def _pad(text) -> int:
    """An intermediate_pad cell as `read_table` reads it: not a number reads 0."""
    try:
        return int(float(text))
    except (TypeError, ValueError):
        return 0


def _flag(text) -> bool:
    """A 0/1 or False/True key cell, as the pandas reader's value compares."""
    return text.strip() not in ("0", "0.0", "False", "false", "")


@cached
def _shape_tiers():
    """The default table's tiers: {(model_dim, inter_dim, expert, topk): (the
    sorted tier tokens of any key of those dims, {the rest of the lookup key, then gfx
    and cu_num: sorted tier tokens})}; none while
    `AITER_MOEV2_TUNED_TABLE` names a user's table (`clear_cache()` re-reads it)."""
    if envs.tuned_table_files():
        return {}
    tiers = {}
    for key in _tier_keys():
        by_dims = tiers.setdefault(key[3:7], {})
        by_dims.setdefault(key[7:] + key[:2], set()).add(int(key[2]))
    return {
        dims: (
            tuple(sorted(set().union(*by_dims.values()))),
            {key: sorted(tokens) for key, tokens in by_dims.items()},
        )
        for dims, by_dims in tiers.items()
    }


@cached
def _all_tiers():
    return sorted({t for union, _ in _shape_tiers().values() for t in union})
