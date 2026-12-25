# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Caller-side selection policy for OPUS A16W16, MXFP8 BMM and A4W4 (plain).

This module runs before the exact-kid :func:`opus_gemm` or :func:`opus_bmm`
entry. A16W16 policy validates tuned candidates and supplies explicit
per-architecture heuristic candidates. The gfx950 MXFP8 BMM policy owns tuned
CSV discovery, local-id lookup and its fallback kid/split selection. The gfx950
A4W4 ``layout="plain"`` policy is a shape heuristic over its kids.
Exact launch, workspace materialization and C++ dispatch remain outside this
module; no policy path replaces a caller-supplied exact kid inside the public
launcher.
"""

from __future__ import annotations

import math
from functools import cache, lru_cache

import pandas as pd

from aiter import logger
from csrc.opus_gemm.opus_gemm_common import (
    DEFAULT_COMPILED_KIDS_BY_NAMESPACE,
    GFX942_BF16WS_EXACT_N,
    MX32_KID_STRIDE,
    canonical_output_dtype,
    get_kernel_instance,
    get_registry,
    parse_integer,
)

from ...jit.core import AITER_CONFIGS, AITER_LOG_TUNED_CONFIG
from ...jit.utils.build_targets import base_gfx_arch
from ...jit.utils.chip_info import get_cu_num
from ...jit.utils.chip_info import get_gfx_runtime as get_gfx
from ..gemm_op_common import (
    get_padded_m,
    mxscale_bmm_groups_of_block,
    with_mxscale_w_scale_block,
)
from ._arch import GFX942, GFX950, GFX1250
from .gemm_op_a4w4 import (
    _GRID_DIM_MAX,
    _SPLITK_REDUCE_ROWS_MAX,
    _a4w4_plain_kids,
    _check_a4w4_shape,
    _small_grid_fits,
    _splitk_partials_fit,
    _tile_ranges_fit,
)
from .launch_plan import (
    A16W16LaunchPlan,
    _get_cached_a8w8_mxscale_bmm_plan,
    _get_cached_a16w16_launch_plan,
)

# ---- A16W16 tuned-candidate and heuristic policy -------------------------

_A16W16_TUNED_KEY_COLUMNS = (
    "gfx",
    "cu_num",
    "M",
    "N",
    "K",
    "bias",
    "dtype",
    "outdtype",
    "scaleAB",
    "bpreshuffle",
)


@cache
def _load_a16w16_opus_tuned() -> dict:
    """Load only OPUS rows from the merged A16W16 tuned config."""
    path = AITER_CONFIGS.AITER_CONFIG_GEMM_BF16_FILE
    try:
        df = pd.read_csv(path).drop_duplicates()
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return {}
    except (OSError, UnicodeDecodeError, pd.errors.ParserError) as exc:
        logger.warning(
            "Ignoring unreadable A16W16 tuned CSV %r; OPUS will use its "
            "heuristic fallback: %s",
            path,
            exc,
        )
        return {}

    required = set(_A16W16_TUNED_KEY_COLUMNS) | {"libtype", "solidx", "splitK"}
    missing = required.difference(df.columns)
    if missing:
        logger.warning(
            "Ignoring A16W16 tuned CSV %r; missing columns %s",
            path,
            sorted(missing),
        )
        return {}

    df = df[df["libtype"].eq("opus")]
    if df.empty:
        return {}

    integer_columns = ["solidx", "splitK"]
    numeric = df[integer_columns].apply(pd.to_numeric, errors="coerce")
    valid = (
        numeric.notna().all(axis=1)
        & numeric.ge(0).all(axis=1)
        & numeric.lt(float("inf")).all(axis=1)
        & numeric.eq(numeric.round()).all(axis=1)
    )
    invalid_rows = int((~valid).sum())
    if invalid_rows:
        logger.warning(
            "Skipping %d malformed OPUS row(s) in A16W16 tuned CSV %r: "
            "solidx and splitK must be non-negative integers",
            invalid_rows,
            path,
        )
    df = df.loc[valid].copy()
    if df.empty:
        return {}
    df[integer_columns] = numeric.loc[valid].astype("int64")
    valid_symbols = []
    for row in df.to_dict("records"):
        try:
            cu_num = parse_integer(row["cu_num"], name="saved CU count", minimum=1)
            instance = get_kernel_instance(
                row["gfx"], "a16w16", row["solidx"], cu_num=cu_num
            )
            name = str(row.get("kernelName", ""))
            valid_symbols.append(
                instance is not None
                and (name in ("", "nan", "None") or name == instance.name)
            )
        except (ValueError, KeyError, TypeError):
            valid_symbols.append(False)
    df = df.loc[valid_symbols]
    if df.empty:
        return {}

    if "us" in df.columns:
        df["_opus_sort_us"] = pd.to_numeric(df["us"], errors="coerce")
        df = df.sort_values("_opus_sort_us", kind="stable", na_position="last").drop(
            columns="_opus_sort_us"
        )
    keys = list(_A16W16_TUNED_KEY_COLUMNS)
    return df.drop_duplicates(keys).set_index(keys).to_dict("index")


@lru_cache(maxsize=4096)
def lookup_a16w16_opus_config(
    *,
    arch: str,
    cu_num: int,
    M: int,
    N: int,
    K: int,
    has_bias: bool,
    input_dtype: object,
    output_dtype: object,
) -> dict | None:
    """Return the exact-shape OPUS tuned row used by the legacy OPUS caller."""
    key = (
        str(arch).lower().split(":", 1)[0],
        int(cu_num),
        int(M),
        int(N),
        int(K),
        bool(has_bias),
        str(input_dtype),
        str(output_dtype),
        False,
        False,
    )
    config = _load_a16w16_opus_tuned().get(key)
    return None if config is None else dict(config)


def _heuristic_a16w16_kid_gfx950(
    M: int,
    N: int,
    K: int,
    batch: int = 1,
    has_bias: bool = False,
    output_dtype: object = "bf16",
) -> int:
    """Return the original gfx950 no-tuned-row fallback kid."""
    del batch, output_dtype
    M, N, K = map(int, (M, N, K))
    split_barrier_ok = N % 16 == 0 and K % 64 == 0 and (K // 64) % 2 == 0

    if M <= 4:
        if M % 64 == 0 and N % 64 == 0 and K % 128 == 0:
            return 60
        return 14
    if M <= 64:
        if M % 64 == 0 and N % 32 == 0 and K % 128 == 0:
            return 58
        return 12
    if M <= 128:
        if M % 64 == 0 and N % 64 == 0 and K % 64 == 0:
            return 52
        return 6
    if split_barrier_ok and not has_bias:
        if M % 256 == 0 and N % 256 == 0 and K % 64 == 0:
            return 76
        return 30
    if M % 64 == 0 and N % 64 == 0 and K % 64 == 0:
        return 52
    return 6


def _heuristic_a16w16_kid_gfx1250(
    M: int,
    N: int,
    K: int,
    batch: int = 1,
    has_bias: bool = False,
    output_dtype: object = "bf16",
) -> int:
    """Return the original gfx1250 no-tuned-row fallback kid."""
    del K, batch, has_bias, output_dtype
    M, N = map(int, (M, N))
    if M % 32 == 0:
        if N % 128 == 0:
            return 7
        if N % 64 == 0:
            return 6
        if N % 32 == 0:
            return 5
    if N % 128 == 0:
        return 4
    if N % 64 == 0:
        return 3
    return 0


@lru_cache(maxsize=8)
def _gfx942_heuristic_symbol_to_kid(cu_num=None) -> dict[str, int]:
    """Build the canonical gfx942 launcher-symbol mapping from the registry."""
    cu_num = get_cu_num() if cu_num is None else cu_num
    result: dict[str, int] = {}
    for kid in DEFAULT_COMPILED_KIDS_BY_NAMESPACE.get((GFX942, cu_num), ()):
        instance = get_kernel_instance(GFX942, "a16w16", kid, cu_num=cu_num)
        if instance is None:
            raise RuntimeError(f"gfx942 heuristic kid {kid} has no a16w16 instance")
        previous = result.setdefault(instance.name, int(kid))
        if previous != kid:
            raise RuntimeError(
                f"duplicate gfx942 launcher symbol {instance.name!r}: "
                f"kids {previous} and {kid}"
            )
    return result


def _gfx942_heuristic_kid_for_symbol(symbol: str, cu_num=None) -> int:
    try:
        return _gfx942_heuristic_symbol_to_kid(cu_num)[symbol]
    except KeyError as exc:
        raise RuntimeError(
            f"gfx942 heuristic returned unknown launcher symbol {symbol!r}"
        ) from exc


def _gfx942_heuristic_split_barrier_ok(N: int, K: int) -> bool:
    loops = (K + 63) // 64
    return N % 16 == 0 and K % 64 == 0 and loops >= 2 and loops % 2 == 0


def _gfx942_heuristic_bf16ws_band(M: int, N: int, K: int) -> bool:
    return (
        K >= 4096 and K % 64 == 0 and 104 <= M <= 608 and (N == 256 or 512 <= N <= 2048)
    )


def _gfx942_heuristic_bf16_symbol(M: int, N: int, K: int) -> str:
    """Port of the original gfx942 BF16 launcher-choice ordering."""
    k64_ok = K % 64 == 0
    k32_ok = K % 32 == 0
    wkc_bk64_ok = K >= 4096 and K % 512 == 0
    p1_ok = K % 128 == 0
    sb_ok = _gfx942_heuristic_split_barrier_ok(N, K)

    if K == 4096:
        if p1_ok and (M in (48, 64) and N == 1024):
            return "opus_gemm_gfx942_splitk_p1_bk128_bf16ws_256x64x64x128_2x2_16x16x16_0x0x0"
        if p1_ok and ((M == 128 and N == 512) or (M == 256 and N == 256)):
            return "opus_gemm_gfx942_splitk_p1_bk128_bf16ws_256x64x64x128_2x2_16x16x16_0x0x0"
        if p1_ok and M == 512 and N == 256:
            return "opus_gemm_gfx942_splitk_p1_bk128_256x64x64x128_2x2_16x16x16_0x0x0"
        if M in (48, 64) and 1536 <= N <= 2048:
            return "opus_gemm_gfx942_splitk_legacy_512x64x128x64_2x4_16x16x16_0x0x0"
        if (M == 128 and N == 1024) or (M == 256 and N == 512):
            return "opus_gemm_gfx942_splitk_legacy_512x64x128x64_2x4_16x16x16_0x0x0"
        if (
            (M == 128 and 1536 <= N <= 2048)
            or (M == 256 and N == 1024)
            or (M == 512 and N == 512)
        ):
            return "opus_gemm_gfx942_splitk_legacy_512x128x128x64_2x4_16x16x16_0x0x0"

    if K >= 1024 and k32_ok and N >= 1536 and M <= 32:
        if M <= 4 and N >= 4096:
            return "opus_gemm_gfx942_wkc_512x16x16x64_1x1_16x16x16_0x0x0"
        if M <= 16:
            if wkc_bk64_ok:
                return "opus_gemm_gfx942_wkc_512x16x32x64_1x1_16x16x16_0x0x0"
            return "opus_gemm_gfx942_wkc_512x16x32x32_1x1_16x16x16_0x0x0"
        if M == 32 and K == 4096 and wkc_bk64_ok:
            return "opus_gemm_gfx942_wkc_512x16x32x64_1x1_16x16x16_0x0x0"
        return "opus_gemm_gfx942_wkc_256x32x32x64_1x1_16x16x16_0x0x0"

    if (
        K >= 512
        and k64_ok
        and (N <= 64 or (M <= 128 and N <= 1024) or (M <= 8 and N <= 1536))
    ):
        if N <= 64 and M > 128:
            return "opus_gemm_gfx942_wkc_512x32x16x64_1x1_16x16x16_0x0x0"
        if N <= 256 or M <= 8 or (M <= 16 and N <= 800):
            return "opus_gemm_gfx942_wkc_512x16x16x64_1x1_16x16x16_0x0x0"
        return "opus_gemm_gfx942_wkc_512x32x16x64_1x1_16x16x16_0x0x0"

    if _gfx942_heuristic_bf16ws_band(M, N, K):
        return "opus_gemm_gfx942_splitk_legacy_bf16ws_512x128x128x64_2x4_16x16x16_0x0x0"

    if N == 384 and K >= 4096:
        if M <= 128:
            return "opus_gemm_gfx942_wkc_512x32x16x64_1x1_16x16x16_0x0x0"
        if M <= 224:
            return "opus_gemm_gfx942_splitk_p1_256x64x64x64_2x2_16x16x16_0x0x0"
        if 392 <= M <= 512:
            return "opus_gemm_gfx942_splitk_em3en4_lds1_pgr2_256x128x96x128_2x2_16x16x16_0x0x0"
        return "opus_gemm_gfx942_splitk_legacy_512x128x128x64_2x4_16x16x16_0x0x0"

    if k64_ok and N >= 4096 and K <= 3200:
        if K <= 640 and M <= 128:
            return "opus_gemm_gfx942_p1_256x64x64x64_2x2_16x16x16_0x0x0"
        return "opus_gemm_gfx942_512x128x128x64_2x4_16x16x16_0x0x0"

    if sb_ok and M >= 128:
        return "opus_gemm_gfx942_512x128x128x64_2x4_16x16x16_0x0x0"
    if N <= 256 and p1_ok:
        return "opus_gemm_gfx942_splitk_p1_256x64x64x64_2x2_16x16x16_0x0x0"
    return "opus_gemm_gfx942_splitk_legacy_512x128x128x64_2x4_16x16x16_0x0x0"


def _heuristic_a16w16_kid_gfx942(
    M: int,
    N: int,
    K: int,
    batch: int = 1,
    has_bias: bool = False,
    output_dtype: object = "bf16",
    *,
    cu_num: int | None = None,
) -> int:
    """Return the original gfx942 no-tuned-row fallback kid."""
    del batch
    M, N, K = map(int, (M, N, K))
    if canonical_output_dtype(output_dtype) == "bf16_t" and not has_bias:
        symbol = _gfx942_heuristic_bf16_symbol(M, N, K)
    elif N <= 256 and K % 128 == 0:
        symbol = "opus_gemm_gfx942_splitk_p1_256x64x64x64_2x2_16x16x16_0x0x0"
    else:
        symbol = "opus_gemm_gfx942_splitk_legacy_512x128x128x64_2x4_16x16x16_0x0x0"
    return _gfx942_heuristic_kid_for_symbol(symbol, cu_num)


_A16W16_HEURISTICS = {
    GFX942: _heuristic_a16w16_kid_gfx942,
    GFX950: _heuristic_a16w16_kid_gfx950,
    GFX1250: _heuristic_a16w16_kid_gfx1250,
}

_UINT32_MAX_BYTES = (1 << 32) - 1


def _check_a16w16_heuristic_4g(
    *,
    arch: str,
    M: int,
    N: int,
    K: int,
    output_dtype: object,
) -> None:
    """Mirror the legacy C++ heuristic guard for 32-bit buffer descriptors."""
    if arch not in (GFX950, GFX1250):
        return

    output_itemsize = {"bf16_t": 2, "fp32_t": 4}.get(
        canonical_output_dtype(output_dtype)
    )
    if output_itemsize is None:
        return

    M, N, K = map(int, (M, N, K))
    if max(M * K * 2, N * K * 2, M * N * output_itemsize) <= _UINT32_MAX_BYTES:
        return

    reason = (
        "legacy kids require a tuned 4g_safe kid"
        if arch == GFX950
        else "launcher gmem descriptors are 32-bit"
    )
    raise RuntimeError(
        f"opus {arch} a16w16 heuristic refuses >4 GiB shape "
        f"(M={M} N={N} K={K}): {reason}"
    )


def select_a16w16_heuristic_kid(
    *,
    arch: str,
    M: int,
    N: int,
    K: int,
    batch: int,
    has_bias: bool,
    output_dtype: object,
    cu_num: int | None = None,
) -> int:
    """Select one baseline-parity A16 kid before the exact public call."""
    arch = str(arch).lower().split(":", 1)[0]
    heuristic = _A16W16_HEURISTICS.get(arch)
    if heuristic is None:
        raise ValueError(f"no OPUS a16w16 heuristic for runtime arch {arch}")
    cu_num = get_cu_num() if cu_num is None else cu_num
    args = (M, N, K, batch, has_bias, output_dtype)
    kid = int(heuristic(*args, cu_num=cu_num) if arch == GFX942 else heuristic(*args))
    if kid not in DEFAULT_COMPILED_KIDS_BY_NAMESPACE.get((arch, cu_num), ()):
        raise RuntimeError(
            f"{arch}/{cu_num} a16w16 heuristic returned kid {kid} outside its default compile set"
        )
    instance = get_kernel_instance(arch, "a16w16", kid, cu_num=cu_num)
    if instance is None:
        raise ValueError(f"unknown OPUS a16w16 kernel {arch}/{cu_num}/{kid}")
    if instance.max_m is not None and int(M) > instance.max_m:
        raise RuntimeError(
            f"opus {arch} a16w16 heuristic refuses M={M}: "
            f"kid {kid} requires M <= {instance.max_m}. "
            "Tune this shape for a non-split-K kernel."
        )
    return kid


def _resolve_a16w16_candidate(
    *,
    arch: str,
    M: int,
    N: int,
    K: int,
    batch: int,
    cu_num: int,
    has_bias: bool,
    input_dtype: object,
    output_dtype: object,
    kid: int,
    split_k: int,
) -> A16W16LaunchPlan | None:
    """Apply caller-only redirects, then validate one exact candidate."""
    if arch == GFX942 and N not in GFX942_BF16WS_EXACT_N:
        if kid == 9:
            kid = 4
        elif kid == 10:
            kid = 6
        elif kid == 11:
            return None

    try:
        return _get_cached_a16w16_launch_plan(
            arch,
            M,
            N,
            K,
            batch,
            cu_num,
            has_bias,
            input_dtype,
            output_dtype,
            kid,
            split_k,
        )
    except (ValueError, OverflowError):
        return None


def resolve_a16w16_tuned_candidate(
    *,
    arch: str,
    M: int,
    N: int,
    K: int,
    batch: int,
    cu_num: int,
    has_bias: bool,
    input_dtype: object,
    output_dtype: object,
    requested_kid: object,
    requested_split_k: object = 0,
) -> A16W16LaunchPlan | None:
    """Validate one tuned candidate without invoking a heuristic."""
    arch = str(arch).lower().split(":", 1)[0]
    try:
        split_k = int(requested_split_k)
        kid = int(requested_kid)
    except (TypeError, ValueError):
        return None
    return _resolve_a16w16_candidate(
        arch=arch,
        M=M,
        N=N,
        K=K,
        batch=batch,
        cu_num=cu_num,
        has_bias=has_bias,
        input_dtype=input_dtype,
        output_dtype=output_dtype,
        kid=kid,
        split_k=split_k,
    )


def resolve_a16w16_heuristic_candidate(
    *,
    arch: str,
    M: int,
    N: int,
    K: int,
    batch: int,
    cu_num: int,
    has_bias: bool,
    input_dtype: object,
    output_dtype: object,
    requested_split_k: object = 0,
) -> A16W16LaunchPlan | None:
    """Select and validate one per-architecture heuristic candidate."""
    arch = str(arch).lower().split(":", 1)[0]
    try:
        split_k = int(requested_split_k)
        _check_a16w16_heuristic_4g(
            arch=arch,
            M=M,
            N=N,
            K=K,
            output_dtype=output_dtype,
        )
        preferred = select_a16w16_heuristic_kid(
            arch=arch,
            M=M,
            N=N,
            K=K,
            batch=batch,
            has_bias=has_bias,
            output_dtype=output_dtype,
            cu_num=cu_num,
        )
    except (TypeError, ValueError):
        return None
    return _resolve_a16w16_candidate(
        arch=arch,
        M=M,
        N=N,
        K=K,
        batch=batch,
        cu_num=cu_num,
        has_bias=has_bias,
        input_dtype=input_dtype,
        output_dtype=output_dtype,
        kid=preferred,
        split_k=split_k,
    )


def resolve_a16w16_caller_candidate(
    *,
    arch: str,
    M: int,
    N: int,
    K: int,
    batch: int,
    cu_num: int,
    has_bias: bool,
    input_dtype: object,
    output_dtype: object,
    requested_kid: object | None,
    requested_split_k: object = 0,
) -> A16W16LaunchPlan | None:
    """Resolve a tuned kid when supplied, otherwise use the arch heuristic."""
    if requested_kid is None:
        return resolve_a16w16_heuristic_candidate(
            arch=arch,
            M=M,
            N=N,
            K=K,
            batch=batch,
            cu_num=cu_num,
            has_bias=has_bias,
            input_dtype=input_dtype,
            output_dtype=output_dtype,
            requested_split_k=requested_split_k,
        )
    return resolve_a16w16_tuned_candidate(
        arch=arch,
        M=M,
        N=N,
        K=K,
        batch=batch,
        cu_num=cu_num,
        has_bias=has_bias,
        input_dtype=input_dtype,
        output_dtype=output_dtype,
        requested_kid=requested_kid,
        requested_split_k=requested_split_k,
    )


# ---- gfx950 MXFP8 BMM tuned-row and heuristic policy ---------------------

_TUNED_PERF_COLUMNS = ("us", "tflops", "bw", "errRatio")
_C_INT_MAX = (1 << 31) - 1


def _parse_mxscale_bmm_tuned_split_k(value: object) -> int:
    """Require one saved split-K value that can cross the C++ int ABI."""
    if isinstance(value, bool):
        raise TypeError(f"splitK must be a positive integer, got {value!r}")
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"splitK must be a positive integer, got {value!r}") from exc
    if (
        not math.isfinite(numeric)
        or not numeric.is_integer()
        or numeric < 1
        or numeric > _C_INT_MAX
    ):
        raise ValueError(f"splitK must be a positive integer, got {value!r}")
    return int(numeric)


@cache
def _load_mxscale_bmm_tuned(
    libtype: str | None = None, bpreshuffle: bool = False
) -> dict:
    # One table per B layout, never merged, and never one table plus an env var:
    # a row's kernelId is only meaningful for the layout it was tuned on, and a
    # process-wide switch would make a preshuffled table shadow the row-major one
    # for every caller. Letting the layout the caller declares pick the file also
    # makes the failure mode benign -- a caller that forgets `bpreshuffle` gets a
    # missing row and the heuristic, not a kid that reads the right bytes in the
    # wrong order and returns a plausible wrong answer.
    path = (
        AITER_CONFIGS.AITER_CONFIG_BATCHED_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE_FILE
        if bpreshuffle
        else AITER_CONFIGS.AITER_CONFIG_BATCHED_GEMM_A8W8_BLOCKSCALE_MXSCALE_FILE
    )
    try:
        df = pd.read_csv(path).drop_duplicates()
    except FileNotFoundError:
        logger.warning("MXFP8 BMM tuned CSV was not found at %s", path)
        return {}

    required = {"gfx", "cu_num", "b", "m", "n", "k", "kernelId", "splitK"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"MXFP8 BMM tuned CSV is missing columns {sorted(missing)}")
    df = with_mxscale_w_scale_block(df, path)

    if libtype is not None and "libtype" in df.columns:
        df = df[df["libtype"] == libtype].copy()

    opus_rows = (
        df["libtype"].eq("opus")
        if "libtype" in df.columns
        else pd.Series(True, index=df.index, dtype=bool)
    )

    # Validate each complete saved launch in its gfx/CU table.
    opus_kids = pd.to_numeric(df.loc[opus_rows, "kernelId"], errors="coerce")
    integer_kids = (
        opus_kids.notna() & opus_kids.lt(float("inf")) & opus_kids.eq(opus_kids.round())
    )
    valid_opus_rows = pd.Series(False, index=opus_kids.index, dtype=bool)
    for index in opus_kids.index[integer_kids]:
        kid = int(opus_kids.at[index])
        arch = str(df.at[index, "gfx"]).lower().split(":", 1)[0]
        try:
            cu_num = parse_integer(
                df.at[index, "cu_num"], name="saved CU count", minimum=1
            )
            instance = get_kernel_instance(arch, "a8w8_mxscale_bmm", kid, cu_num=cu_num)
            name = str(df.at[index, "kernelName"]) if "kernelName" in df else ""
            if instance is None or (
                name not in ("", "nan", "None") and name != instance.name
            ):
                raise ValueError("saved kernel symbol disagrees with the catalog")
            if (
                mxscale_bmm_kid_block(kid, gfx=arch, cu_num=cu_num)
                != df.at[index, "w_scale_block"]
            ):
                raise ValueError("kid and weight-scale block disagree")
            split_k = _parse_mxscale_bmm_tuned_split_k(df.at[index, "splitK"])
            batch, m, n, k = (
                int(df.at[index, column]) for column in ("b", "m", "n", "k")
            )
            _get_cached_a8w8_mxscale_bmm_plan(
                arch,
                kid,
                "bf16",
                m,
                batch,
                n,
                k,
                split_k,
                cu_num,
            )
        except (TypeError, ValueError, OverflowError):
            continue
        else:
            df.at[index, "kernelId"] = kid
            df.at[index, "splitK"] = split_k
            valid_opus_rows.at[index] = True

    invalid_opus_rows = opus_rows.copy()
    invalid_opus_rows.loc[opus_rows] = ~valid_opus_rows
    if invalid_opus_rows.any():
        logger.warning(
            "Skipping %d invalid OPUS row(s) in MXFP8 BMM tuned CSV %r: "
            "kernelId, splitK and shape must form a compatible registered "
            "MXFP8 BMM launch",
            int(invalid_opus_rows.sum()),
            path,
        )
        df = df.loc[~invalid_opus_rows].copy()

    # w_scale_block is part of the key, not a note on the row: the same shape
    # has a best 128x128 kid and a best 32x32 kid, and they are different
    # kernels. Without it the two collide as duplicate shapes, and a lookup
    # could hand a 128 kid a scale buffer with sixteen times the entries -- not
    # a shape error downstream, just the wrong stride, so a plausible wrong
    # answer at full speed.
    shape_keys = ["gfx", "cu_num", "b", "m", "n", "k", "w_scale_block"]
    duplicate_shapes = df.duplicated(subset=shape_keys, keep=False)
    if duplicate_shapes.any():
        rows = df.loc[duplicate_shapes, shape_keys].drop_duplicates().to_dict("records")
        raise RuntimeError(f"duplicate shapes across MXFP8 BMM tuned CSV files: {rows}")
    return df.set_index(shape_keys).to_dict("index")


@lru_cache(maxsize=1024)
def lookup_mxscale_bmm_config(
    b: int,
    m: int,
    n: int,
    k: int,
    *,
    w_scale_block: str = "128x128",
    libtype: str | None = None,
    bpreshuffle: bool = False,
    gfx: str | None = None,
    cu_num: int | None = None,
):
    """Return the exact or existing padded-M tuned row for one shape.

    ``bpreshuffle`` picks the table, and therefore B's layout; see
    _load_mxscale_bmm_tuned for why the two are separate files.

    ``w_scale_block`` is the caller's weight-scale block ("128x128" or "32x32"
    for OPUS), and it selects among rows rather than describing them: a row
    tuned for one block is meaningless for the other.
    """
    if gfx is None:
        gfx = get_gfx()
    if cu_num is None:
        cu_num = get_cu_num()
    tuned = _load_mxscale_bmm_tuned(libtype, bpreshuffle)
    # A0 bring-up: reuse gfx1250 family tuned rows when strict has none.
    if base_gfx_arch(gfx) != gfx and gfx not in {key[0] for key in tuned}:
        gfx = base_gfx_arch(gfx)
    row, padded_m = None, m
    for gl in (None, 0, 1):
        padded_m = m if gl is None else get_padded_m(m, n, k, gl)
        row = tuned.get((gfx, cu_num, b, padded_m, n, k, w_scale_block))
        if row is not None:
            break

    if row is None:
        logger.info(
            "shape B:%s M:%s N:%s K:%s w_scale %s has no MXFP8 BMM tuned row",
            b,
            m,
            n,
            k,
            w_scale_block,
        )
        return None
    if AITER_LOG_TUNED_CONFIG:
        cfg = {
            key: value for key, value in row.items() if key not in _TUNED_PERF_COLUMNS
        }
        logger.info(
            "shape B:%s M:%s N:%s K:%s uses padded_M:%s MXFP8 config %s",
            b,
            m,
            n,
            k,
            padded_m,
            cfg,
        )
    return row


def _validate_mxscale_bmm_group_size(group_size: int) -> None:
    if group_size not in (32, 128):
        raise ValueError(f"group_size must be 32 or 128, got {group_size!r}")


def mxscale_bmm_group_of_block(w_scale_block: str) -> int:
    """Return K grouping; use groups_of_block for weight-scale addressing."""
    return mxscale_bmm_groups_of_block(w_scale_block)[1]


def _heuristic_mxscale_bmm_kid(
    g: int, m: int, n: int, k: int, *, group_size: int = 128, gfx=None, cu_num=None
) -> int:
    """Choose a final local row-major kid when the tuned table has no usable row.

    GROUP_K=32 takes each pick's twin (kid + 1000).
    """
    _validate_mxscale_bmm_group_size(group_size)
    offset = 1000 if group_size == 32 else 0

    def divisible(value: int, divisor: int) -> bool:
        return value % divisor == 0

    if (
        divisible(n, 256)
        and divisible(k, 256)
        and (m >= 2048 or (m >= 1024 and g >= 8))
    ):
        seed = offset + (16 if 4096 <= k <= 8192 else 154 if k > 8192 else 15)
    elif m < 64:
        seed = offset + (140 if divisible(n, 64) and divisible(k, 256) else 144)
    elif m <= 256 and k <= 1024 and divisible(n, 32) and divisible(k, 256):
        seed = offset + 71
    elif divisible(n, 64) and divisible(k, 128):
        seed = offset + 144
    else:
        seed = offset
    gfx = gfx or get_gfx()
    cu_num = get_cu_num() if cu_num is None else cu_num
    if get_kernel_instance(gfx, "a8w8_mxscale_bmm", seed, cu_num=cu_num) is None:
        raise ValueError(f"no OPUS MXFP8 BMM heuristic for {gfx}")
    return seed


# (B_M, B_N, workgroups per CU) of the flatmm split-K tiles the untuned plan
# picks among, in 128x128 numbering; the GROUP_K=32 twins are kid + 1000.
_MX_PLAN_TILES = {
    66: (16, 32, 2),
    70: (16, 32, 4),
    71: (64, 32, 2),
    72: (32, 32, 2),
    144: (64, 64, 2),
    8: (128, 128, 1),
}


def _heuristic_mxscale_bmm_plans(
    g: int, m: int, n: int, k: int, offset: int, cu_num: int
):
    """Untuned (kid, split) candidates, best first.

    The tile follows the output size E = G*M*N, measured on gfx950 over
    G 1-16, M 1-2048, N 512-7168, K 1024-16384. Below M 64 the tile is as
    tall as M needs, since every padded row is weight bandwidth spent for
    nothing. The 256x256 pipeline needs about 2**23 outputs to fill the GPU
    from K 4096 up (past 8192 on the sliding-panel 154); at short K it is
    prologue bound and wants twice that. Split-K only pays at
    K >= 8192, and only while the tiles leave the CUs half empty, keeping at
    least 2048 of K per split.
    """
    e = g * m * n
    if m < 64:
        if m <= 16 or (m <= 48 and e < 1 << 16):
            kid = 70
        elif m <= 32:
            kid = 72
        elif n % 64 == 0 and e >= 1 << 19:
            kid = 144
        else:
            kid = 71
    else:
        big_log2 = 23 + (2 if k <= 1024 else 1 if k < 4096 else 0)
        if n % 256 == 0 and k % 256 == 0 and e >= 1 << big_log2:
            yield offset + (16 if k <= 8192 else 154), 1
        if m > 64 and k >= 2048 and n % 128 == 0 and e >= 1 << (20 if k > 8192 else 21):
            kid = 8
        elif e <= 1 << 16 and k % 512 == 0:
            kid = 66
        elif n % 64 == 0 and (e >= 1 << 19 or k >= 8192):
            kid = 144
        else:
            kid = 72
    block_m, block_n, wg_per_cu = _MX_PLAN_TILES[kid]
    tiles = g * -(-m // block_m) * -(-n // block_n)
    split_k = 1
    while (
        split_k < 8
        and k >= 8192
        and k // (2 * split_k) >= 2048
        and tiles * 4 * split_k <= 2 * cu_num * wg_per_cu
    ):
        split_k *= 2
    yield offset + kid, split_k
    if split_k > 1:
        yield offset + kid, 1


# Row-major-weight 1x32 fallback candidates, most to least preferred; each
# later one needs less N/K alignment.
_MX1X32_FALLBACK = (2144, 2140, 2071, 2000, 2069)


@cache
def _mx1x32_twins(gfx: str, cu_num: int) -> dict[int, int]:
    """{32x32 kid: the row-major 1x32 kid of the same tile}, matched by name."""
    registry = get_registry("a8w8_mxscale_bmm", gfx, cu_num)

    by_name = {
        inst.name: int(kid)
        for kid, inst in registry.items()
        if inst.GROUP_N == 1 and not inst.needs_preshuffled_b
    }
    return {
        int(kid): by_name[inst.name.replace("_1x32x32", "_1x1x32")]
        for kid, inst in registry.items()
        if inst.GROUP_N == 32
        and inst.GROUP_K == 32
        and inst.name.replace("_1x32x32", "_1x1x32") in by_name
    }


def _mx1x32_twin(
    kid32: int, g: int, m: int, n: int, k: int, *, gfx: str, cu_num: int
) -> int | None:
    """The 1x32 kid of a 32x32 pick: same tile, per-row B scales.

    The 256x256 pipeline tiles stage a sliding B-row window next to the A panel
    (2154), which takes a narrower window than the 32x32 tile; below 2**24
    output elements a flatmm tile is still ahead of it: the 256-wide 2076
    up to its 64 K-tiles, the 128x128 2008 past them.
    """
    if kid32 in (1015, 1154, 1016):
        if g * m * n >= 1 << 24:
            return 2154
        return 2076 if k <= 8192 else 2008
    return _mx1x32_twins(gfx, cu_num).get(kid32)


def _heuristic_mxscale_bmm_1x32_kid(
    g: int, m: int, n: int, k: int, *, gfx: str, cu_num: int
) -> tuple[int, int]:
    """The 1x32 twin of the 32x32 plan, else the first fallback that runs.

    The row-major 1x32 tiles measure within a few percent of their 32x32 twins, so the
    32x32 table (and heuristic) already ranks them for the shape.
    """
    candidates = []
    try:
        kid32, split32 = resolve_a8w8_mxscale_bmm_plan(
            g, m, n, k, w_scale_block="32x32", gfx=gfx, cu_num=cu_num
        )
    except (TypeError, ValueError, OverflowError):
        kid32, split32 = None, 1
    twin = (
        None
        if kid32 is None
        else _mx1x32_twin(kid32, g, m, n, k, gfx=gfx, cu_num=cu_num)
    )
    if twin is not None:
        candidates += [(twin, split32), (twin, 1)]
    candidates += [(kid, 1) for kid in _MX1X32_FALLBACK]
    for kid, split_k in dict.fromkeys(candidates):
        try:
            plan = _get_cached_a8w8_mxscale_bmm_plan(
                gfx, kid, "bf16", m, g, n, k, split_k, cu_num=cu_num
            )
        except (TypeError, ValueError, OverflowError):
            continue
        return plan.resolved_kid, plan.abi_split_k
    raise ValueError(
        f"no row-major 1x32 OPUS MXFP8 BMM kid runs B:{g} M:{m} N:{n} K:{k}"
    )


# Preshuffled-B fallback candidates by M band, in local ids (GROUP_K=32 adds
# MX32_KID_STRIDE). The first of each band is what the tuned table picks
# there most often at K=4096; the later ones only have to run where it cannot,
# which is why each band ends in the 32-wide, 128-deep tiles that divide any N
# and K the family accepts at all, and then in the compact tiles.
#
# K-tile sufficiency is not screened here. Every band family is in
# launch_plan._A8W8_MXSCALE_BMM_PREFETCH_TAGS, so the plan call below already
# rejects a candidate whose K cannot feed that instance's own prefetch depth.
# Screening on a blanket bound instead denied a fallback to every K below four
# of the shallowest band tile's 128, so K=128, 256 and 384 raised even where a
# tile ran. The compact family sits outside that tag set because it consumes a
# single K tile, which is what leaves it as the only candidate for a K no band
# tile can prefetch; it goes last so it only answers shapes the bands drop.
# GROUP_K=32 has no compact twin and so keeps the band tiles' K floor.
_BPRESHUFFLE_FALLBACK_BANDS = (
    (64, (28, 88, 24, 80, 138, 139)),
    (512, (24, 27, 80, 88, 138, 139)),
    (None, (34, 83, 27, 80, 88, 139, 138)),
)


def _heuristic_mxscale_bmm_bpreshuffle_kid(
    g: int,
    m: int,
    n: int,
    k: int,
    *,
    group_size: int = 128,
    group_n: int | None = None,
    output_dtype="bf16",
    gfx: str | None = None,
    cu_num: int | None = None,
) -> int | None:
    """A preshuffled-B kid that runs this shape, for a shape the table lacks.

    Per-row K32 scales prefer larger tiles for sufficiently large output grids.
    Every candidate is checked for admissibility; None when no candidate runs.
    """
    gfx = gfx or get_gfx()
    cu_num = get_cu_num() if cu_num is None else cu_num
    scope = {"gfx": gfx, "cu_num": cu_num}
    _validate_mxscale_bmm_group_size(group_size)
    group_n = group_size if group_n is None else group_n
    block = f"{group_n}x{group_size}"
    mxscale_bmm_groups_of_block(block)

    if block == "1x32":
        # The 64x64 tile amortizes operand/scale loads once there are enough
        # output tiles. Smaller grids retain the decode tiles; tuned rows can
        # additionally choose split-K. Keep K128/N16 alignment fallbacks.
        wide_tiles = g * ((m + 63) // 64) * (n // 64)
        preferred = (242,) if m >= 64 and wide_tiles >= 256 else ()
        if m >= 256:
            preferred += (234,)
        candidates = (*preferred, 231, 235, 239, 241)
    else:
        candidates = next(
            c for bound, c in _BPRESHUFFLE_FALLBACK_BANDS if bound is None or m <= bound
        )
    for kid in candidates:
        if block != "1x32" and group_size == 32:
            kid += MX32_KID_STRIDE
        if not (
            mxscale_bmm_kid_block(kid, **scope) == block
            and mxscale_bmm_kid_takes_b_layout(kid, True, **scope)
            and mxscale_bmm_kid_takes_plain_scales(kid, **scope)
        ):
            continue
        try:
            _get_cached_a8w8_mxscale_bmm_plan(
                gfx, kid, output_dtype, m, g, n, k, 1, cu_num=cu_num
            )
        except (TypeError, ValueError, OverflowError):
            continue
        return kid
    return None


# Read kernel layout, scale grouping and M alignment from the registry.


@cache
def _mxscale_bmm_kid_table(
    gfx=None, cu_num=None
) -> dict[int, tuple[int, bool, bool, int, int]]:
    """kid -> (m_align, needs_preshuffled_b, needs_host_rearranged_scales, GROUP_K)."""
    gfx = gfx or get_gfx()
    cu_num = get_cu_num() if cu_num is None else cu_num

    return {
        int(kid): (
            int(inst.m_align),
            bool(inst.needs_preshuffled_b),
            bool(inst.needs_mpacked_sfa or inst.needs_shuffle_scale),
            int(inst.GROUP_K),
            int(inst.GROUP_N),
        )
        for kid, inst in get_registry("a8w8_mxscale_bmm", gfx, cu_num).items()
    }


def mxscale_bmm_kid_runs_m(kid: int, m: int, *, gfx=None, cu_num=None) -> bool:
    """True iff kid's launcher accepts this M. Unknown kid -> False."""
    entry = _mxscale_bmm_kid_table(gfx, cu_num).get(int(kid))
    return entry is not None and m % entry[0] == 0


def mxscale_bmm_kid_takes_b_layout(
    kid: int, b_preshuffled: bool, *, gfx=None, cu_num=None
) -> bool:
    """True iff kid wants B in the layout the caller says it has."""
    entry = _mxscale_bmm_kid_table(gfx, cu_num).get(int(kid))
    return entry is not None and entry[1] == bool(b_preshuffled)


def mxscale_bmm_kid_takes_plain_scales(kid: int, *, gfx=None, cu_num=None) -> bool:
    """True iff kid reads x_scale / w_scale as the public entry passes them."""
    entry = _mxscale_bmm_kid_table(gfx, cu_num).get(int(kid))
    return entry is not None and not entry[2]


def mxscale_bmm_kid_group(kid: int, *, gfx=None, cu_num=None) -> int | None:
    """The kid's quantisation block (GROUP_K), or None for an unknown kid."""
    entry = _mxscale_bmm_kid_table(gfx, cu_num).get(int(kid))
    return None if entry is None else entry[3]


def mxscale_bmm_kid_block(kid: int, *, gfx=None, cu_num=None) -> str | None:
    """Complete weight-scale block, including independent N grouping."""
    entry = _mxscale_bmm_kid_table(gfx, cu_num).get(int(kid))
    return None if entry is None else f"{entry[4]}x{entry[3]}"


def resolve_a8w8_mxscale_bmm_plan(
    g: int,
    m: int,
    n: int,
    k: int,
    *,
    w_scale_block: str = "128x128",
    gfx: str | None = None,
    cu_num: int | None = None,
) -> tuple[int, int]:
    """Resolve one final local kid/split pair for the caller's scale blocks."""
    gfx = gfx or get_gfx()
    cu_num = get_cu_num() if cu_num is None else cu_num
    scope = {"gfx": gfx, "cu_num": cu_num}
    group_size = mxscale_bmm_group_of_block(w_scale_block)
    config = lookup_mxscale_bmm_config(g, m, n, k, w_scale_block=w_scale_block, **scope)
    libtype = config.get("libtype", "opus") if config is not None else "opus"
    if libtype != "opus":
        raise NotImplementedError(
            f"MXFP8 BMM tuned row requests unsupported backend {libtype!r}"
        )

    if config is not None:
        try:
            kid = int(config["kernelId"])
            if not (
                mxscale_bmm_kid_takes_b_layout(kid, False, **scope)
                and mxscale_bmm_kid_takes_plain_scales(kid, **scope)
            ):
                raise ValueError(
                    f"kid {kid} wants a preshuffled B or host-rearranged scales"
                )
            if mxscale_bmm_kid_block(kid, **scope) != w_scale_block:
                raise ValueError(
                    f"kid {kid} does not take w_scale_block={w_scale_block}"
                )
            split_k = _parse_mxscale_bmm_tuned_split_k(config["splitK"])
            plan = _get_cached_a8w8_mxscale_bmm_plan(
                gfx,
                kid,
                "bf16",
                m,
                g,
                n,
                k,
                split_k,
                cu_num,
            )
        except (TypeError, ValueError, OverflowError) as exc:
            logger.warning(
                "Ignoring invalid OPUS MXFP8 BMM tuned row for "
                "B:%s M:%s N:%s K:%s (kernelId=%r, splitK=%r): %s; "
                "using heuristic fallback",
                g,
                m,
                n,
                k,
                config.get("kernelId"),
                config.get("splitK"),
                exc,
            )
        else:
            return plan.resolved_kid, plan.abi_split_k

    if w_scale_block == "1x32":
        return _heuristic_mxscale_bmm_1x32_kid(g, m, n, k, **scope)
    offset = 1000 if group_size == 32 else 0
    for kid, split_k in _heuristic_mxscale_bmm_plans(g, m, n, k, offset, cu_num):
        try:
            plan = _get_cached_a8w8_mxscale_bmm_plan(
                gfx, kid, "bf16", m, g, n, k, split_k, cu_num=cu_num
            )
        except (TypeError, ValueError, OverflowError):
            continue
        return plan.resolved_kid, plan.abi_split_k
    kid = _heuristic_mxscale_bmm_kid(g, m, n, k, group_size=group_size, **scope)
    return kid, 1


# ---- gfx950 A4W4 (layout="plain") heuristic ------------------------------


@lru_cache(maxsize=4096)
def a4w4_heuristic_kid(
    M: int, N: int, K: int, batch: int, *, gfx: str, cu_num: int, split_k: int = 0
) -> int:
    """Kid the OPUS a4w4 layout="plain" (row-major MXFP4) GEMM runs for a shape.

    The shape must be one the entry takes (M >= 1, N % 8 == 0, K % 256 == 0):
    anything else raises here, before a kid is picked. Only kids that run the
    shape are candidates: a kid whose tile is over its 2 GiB buffer range, a
    small-tile kid whose launch grid does not fit, and the "nob" kid (130) on M / N
    that are not tile multiples are left out.

    M <= 64: the small-tile pipeline (B_M need not cover M; more M blocks beat a
    taller tile): 16x32 KS2 (500) for M <= 32, else 32x32 KS2 (501).
    Otherwise the cheaper of two estimates, both calibrated on gfx950 (CU256):
    * 2x2 .co (tile, variant):
        t = 3.2 us + rounds * B_M * B_N * K * R(tile) * (1 + 0.5 * util),
        R: 256x256 6.7e-8, 192x256 / 256x192 7.35e-8, 256x128 / 128x256 7.5e-8,
        128x128 8.3e-8 us per MAC-element.
    * 1x4 small-tile kids 501-504 (one block per CU, so time steps per round of
      cu_num tiles): t = 2.0 us + rounds * (B_M + B_N) * K * S(tile),
        S: 32x32 9.95e-6, 32x64 1.04e-5, 64x64 1.07e-5, 64x128 1.17e-5.
      The .co model underestimates by ~30-40% at one round, so the small-tile
      estimate is compared against 1.4x the .co one (fit over M = 80..1024 and
      six (N, K): regret vs the fastest kid mean 1.003, max 1.06).

    ``split_k`` > 1 (the caller splits K that many ways): only the small-tile kids
    split K, so the .co kids are not candidates. Their estimate then counts
    split_k blocks per tile, each over K / split_k; this extension of the model is
    not calibrated (the fit above is for unsplit launches). They share one split-K
    reduce kernel, which takes batch * M <= 65535 rows and under 4 GiB of fp32
    partials (padded to whole tiles): a kid over that is left out, and a shape no
    kid fits raises here.
    """
    _check_a4w4_shape(M, N, K, batch)
    if split_k > 1 and batch * M > _SPLITK_REDUCE_ROWS_MAX:
        raise ValueError(
            f"no OPUS a4w4 kid splits K for M={M} batch={batch}: split_k={split_k} "
            f"needs batch * M <= {_SPLITK_REDUCE_ROWS_MAX} (one split-K reduce "
            "block per output row); do not split K"
        )
    # The a4w4 namespace also holds the layout="bpreshuffle" kids.
    kids = _a4w4_plain_kids(gfx, cu_num)
    if not kids:
        raise ValueError(
            f"no OPUS a4w4 plain kernels are enabled on {gfx} with {cu_num} CUs: "
            "the layout is built and its heuristic calibrated for gfx950 CU256 only"
        )
    # A kid addresses one tile of A / B / C through a 32-bit buffer range.
    kids = {k: i for k, i in kids.items() if _tile_ranges_fit(i.B_M, i.B_N, N, K)}
    if not kids:
        raise ValueError(
            f"no OPUS a4w4 kid addresses N={N} K={K} on {gfx}/{cu_num}: one tile of "
            "the operands is over the 2 GiB buffer range of every kid"
        )
    S = max(1, split_k)
    # A small-tile kid splits K at most K / B_K ways.
    smalls = {
        k: i
        for k, i in kids.items()
        if i.kernel_tag == "a4w4_mxfp4_nt_small" and K // i.B_K >= S
    }
    if S > 1 and not smalls:
        raise ValueError(
            f"no OPUS a4w4 kid splits K={K} {S} ways on {gfx}/{cu_num} "
            "(a kid splits K at most K / 256 ways)"
        )
    # ... and its launch grid (tiles of N, tiles of M, batch * S) is limited in y / z.
    smalls = {k: i for k, i in smalls.items() if _small_grid_fits(i.B_M, M, batch, S)}
    if S > 1 and not smalls:
        raise ValueError(
            f"no OPUS a4w4 kid splits K for batch={batch} split_k={split_k}: the "
            f"launch grid needs batch * split_k <= {_GRID_DIM_MAX}; do not split K"
        )
    if S > 1:
        # ... and its fp32 partials, padded to whole tiles, stay in the range the
        # split-K reduce kernel addresses (a smaller tile can pad less).
        smalls = {
            k: i
            for k, i in smalls.items()
            if _splitk_partials_fit(i.B_M, i.B_N, M, N, batch, S)
        }
        if not smalls:
            raise ValueError(
                f"no OPUS a4w4 kid splits K for M={M} N={N} batch={batch} "
                f"split_k={split_k}: the fp32 partials are over the 4 GiB the "
                "split-K reduce kernel addresses; lower split_k or do not split K"
            )
    if M <= 64:
        want = 500 if M <= 32 else 501
        if want in smalls:
            return want
        if smalls:
            return min(smalls)
    best, best_cost = None, float("inf")
    spare = {}  # .co kids the round rule below leaves out: rounds * tile area
    for kid, inst in sorted(kids.items()):
        if inst.kernel_tag != "a4w4_mxfp4_nt_co" or S > 1:
            continue
        # "np": one tile per block; "" / "nob": persistent ("nob": no M/N boundary).
        boundary = inst.co_variant != "nob"
        if not boundary and (M % inst.B_M or N % inst.B_N):
            continue
        tiles = -(-M // inst.B_M) * -(-N // inst.B_N) * batch
        area = inst.B_M * inst.B_N
        R = (
            6.7e-8
            if area >= 65536
            else 7.35e-8 if area >= 49152 else 7.5e-8 if area >= 32768 else 8.3e-8
        )
        if inst.co_variant != "np":
            # One round: the one-tile-per-block variant does it without cross-tile code.
            if tiles <= cu_num:
                spare[kid] = area
                continue
            cost = 3.2 + -(-tiles // cu_num) * area * K * R * 1.5
            if boundary:
                cost *= 1.003  # prefer the no-boundary variant when it applies
        else:
            if tiles > cu_num:
                spare[kid] = -(-tiles // cu_num) * area
                continue
            cost = 3.2 + area * K * R * (1.0 + 0.5 * tiles / cu_num)
        if cost < best_cost:
            best, best_cost = kid, cost
    best_cost *= _A4W4_PLAIN_CO_COST_SCALE
    for kid, inst in sorted(smalls.items()):
        slope = _A4W4_PLAIN_SMALL_SLOPE.get((inst.B_M, inst.B_N))
        if slope is None:
            continue
        blocks = -(-M // inst.B_M) * -(-N // inst.B_N) * batch * S
        k_per = -(-(K // inst.B_K) // S) * inst.B_K  # K of one block
        cost = 2.0 + -(-blocks // cu_num) * (inst.B_M + inst.B_N) * k_per * slope
        if cost < best_cost:
            best, best_cost = kid, cost
    if best is None and smalls:
        # Only an uncalibrated small-tile kid is left (e.g. the others do not
        # address this N / K): the smallest tile.
        best = min(smalls)
    if best is None and spare:
        # The variant the round rule prefers has no image (an incomplete .co
        # inventory): the other variant runs the shape, least padded work first.
        best = min(spare, key=lambda kid: (spare[kid], kid))
    if best is None:
        raise ValueError(
            f"no OPUS a4w4 plain kernel applies to M={M} N={N} K={K} split_k={split_k}"
        )
    return best


# a4w4 plain small-tile cost per round, us per (B_M + B_N) * K, keyed by (B_M, B_N);
# see a4w4_heuristic_kid.
_A4W4_PLAIN_SMALL_SLOPE = {
    (32, 32): 9.95e-6,
    (32, 64): 1.04e-5,
    (64, 64): 1.07e-5,
    (64, 128): 1.17e-5,
}
_A4W4_PLAIN_CO_COST_SCALE = 1.4


__all__ = [
    "a4w4_heuristic_kid",
    "lookup_a16w16_opus_config",
    "lookup_mxscale_bmm_config",
    "mxscale_bmm_group_of_block",
    "mxscale_bmm_groups_of_block",
    "mxscale_bmm_kid_block",
    "mxscale_bmm_kid_group",
    "mxscale_bmm_kid_runs_m",
    "mxscale_bmm_kid_takes_b_layout",
    "mxscale_bmm_kid_takes_plain_scales",
    "resolve_a8w8_mxscale_bmm_plan",
    "resolve_a16w16_caller_candidate",
    "resolve_a16w16_heuristic_candidate",
    "resolve_a16w16_tuned_candidate",
    "select_a16w16_heuristic_kid",
]
