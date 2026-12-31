# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import contextlib
import functools
import hashlib
import importlib
import json
import logging
import multiprocessing
import os
import re
import shutil
import sys
import tempfile
import time
import traceback
import types
import typing
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional

from packaging.version import Version, parse

from .utils import torch_guard as _torch_guard
from .utils.arch_fallback import RECORD_NAME as UNSUPPORTED_ARCHS_NAME
from .utils.build_targets import base_gfx_arch, is_gfx1250_family
from .utils.chip_info import (
    _detect_native,
    clear_build_arch_cache,
    get_gfx,
    get_gfx_list,
    get_gfx_runtime,
)
from .utils.cpp_extension import _jit_compile, executable_path, get_hip_version
from .utils.file_baton import FileBaton
from .utils.jit_cache import (
    atomic_copy,
    publish_blob_sources,
    publish_compiled_kids,
    require_blob_generation,
    snapshot_compiled_kids,
    stage_blob_sources,
)

# Used by the eval() of the optCompilerConfig.json strings in get_args_of_build().
from .utils.mha_recipes import _ck_targets_flag  # noqa: F401
from .utils.torch_guard import torch_compile_guard

# Keep the top-level alias for tools that share the eager dispatch switches.
sys.modules.setdefault("torch_guard", _torch_guard)

AITER_REBUILD = int(os.environ.get("AITER_REBUILD", "0"))
ENABLE_CK = int(os.environ.get("ENABLE_CK", "1")) != 0
AITER_DISABLE_KERNARG_PRELOAD = (
    int(os.environ.get("AITER_DISABLE_KERNARG_PRELOAD", "0")) != 0
)


@functools.lru_cache(maxsize=256)
def _atoi_flag(raw: str) -> bool:
    m = re.match(r"\s*([+-]?\d+)", raw)
    return m is not None and int(m.group(1)) != 0


def env_flag_atoi(name: str, default: str = "") -> bool:
    return _atoi_flag(os.environ.get(name, default))


def is_experimental_enabled() -> bool:
    return env_flag_atoi("AITER_ENABLE_EXPERIMENTAL")


aiter_lib = None


def mp_lock(
    lockPath: str,
    MainFunc: Callable,
    FinalFunc: Callable | None = None,
    WaitFunc: Callable | None = None,
    build_after_wait: bool = False,
):
    """
    Using FileBaton for multiprocessing.

    With build_after_wait, a peer completing does not satisfy this invocation:
    acquire the lock and run MainFunc with our request-specific arguments.
    """
    baton = FileBaton(lockPath)
    while True:
        if baton.try_acquire():
            try:
                ret = MainFunc()
            finally:
                if FinalFunc is not None:
                    FinalFunc()
                baton.release()
            return ret
        # Could not acquire: another process holds the lock. Wait for it.
        # wait() returns True if the holder released normally (work done),
        # or False if it broke a stale lock left by a dead/abandoned holder --
        # in which case we loop and try to acquire + build ourselves.
        if baton.wait() and not build_after_wait:
            if WaitFunc is not None:
                return WaitFunc()
            return None


logger = logging.getLogger("aiter")

PY = sys.executable
this_dir = os.path.dirname(os.path.abspath(__file__))

# Platform helpers to keep aiter importable and buildable on Windows.
IS_WINDOWS = sys.platform == "win32"
NULL_DEVICE = "NUL" if IS_WINDOWS else "/dev/null"
# Suffix for built JIT modules. Linux extensions ship as `.so`; on Windows
# Python loads `.pyd` (which is just a renamed `.dll`).
JIT_LIB_EXT = ".pyd" if IS_WINDOWS else ".so"

AITER_ROOT_DIR = os.path.abspath(f"{this_dir}/../../")
AITER_LOG_MORE = int(os.getenv("AITER_LOG_MORE", "0"))
AITER_LOG_TUNED_CONFIG = int(os.getenv("AITER_LOG_TUNED_CONFIG", "0"))


# config_env start here
AITER_CONFIG_GEMM_A4W4 = os.getenv(
    "AITER_CONFIG_GEMM_A4W4",
    f"{AITER_ROOT_DIR}/aiter/configs/a4w4_blockscale_tuned_gemm.csv",
)

AITER_CONFIG_GEMM_A6W6 = os.getenv(
    "AITER_CONFIG_GEMM_A6W6",
    f"{AITER_ROOT_DIR}/aiter/configs/a6w6_blockscale_tuned_gemm.csv",
)

AITER_CONFIG_GEMM_A6W4_ASM = (
    os.getenv("AITER_CONFIG_GEMM_A6W4_ASM", "").strip()
    or f"{AITER_ROOT_DIR}/aiter/configs/a6w4_asm_tuned_gemm.csv"
)

AITER_CONFIG_GEMM_A4W6_ASM = (
    os.getenv("AITER_CONFIG_GEMM_A4W6_ASM", "").strip()
    or f"{AITER_ROOT_DIR}/aiter/configs/a4w6_asm_tuned_gemm.csv"
)

AITER_CONFIG_GEMM_A8W8 = os.getenv(
    "AITER_CONFIG_GEMM_A8W8",
    f"{AITER_ROOT_DIR}/aiter/configs/a8w8_tuned_gemm.csv",
)

AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE = os.getenv(
    "AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE",
    f"{AITER_ROOT_DIR}/aiter/configs/a8w8_bpreshuffle_tuned_gemm.csv",
)

AITER_CONFIG_GEMM_A8W8_BLOCKSCALE = os.getenv(
    "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE",
    f"{AITER_ROOT_DIR}/aiter/configs/a8w8_blockscale_tuned_gemm.csv",
)

# Native E8M0 group32 scales have a different operand contract from the
# FP32 128x128 blockscale family, so shape-identical rows must stay separate.
AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_GROUP32 = os.getenv(
    "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_GROUP32",
    f"{AITER_ROOT_DIR}/aiter/configs/a8w8_blockscale_group32_tuned_gemm.csv",
)
# E8M0 block-scale GEMM rows (1x32/32x32 and 1x128/128x128) for (16, 16)-
# preshuffled weights, keyed on the w_scale block as well.
AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE = os.getenv(
    "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE",
    f"{AITER_ROOT_DIR}/aiter/configs/a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv",
)

AITER_CONFIG_FMOE = os.getenv(
    "AITER_CONFIG_FMOE",
    f"{AITER_ROOT_DIR}/aiter/configs/tuned_fmoe.csv",
)

AITER_CONFIG_FMOE_SWIGLU_LIMIT = os.getenv(
    "AITER_CONFIG_FMOE_SWIGLU_LIMIT",
    f"{AITER_ROOT_DIR}/aiter/configs/tuned_swiglu_limit_fmoe.csv",
)

AITER_CONFIG_FMOE_STAGE2_FP8 = os.getenv(
    "AITER_CONFIG_FMOE_STAGE2_FP8",
    f"{AITER_ROOT_DIR}/aiter/configs/tuned_stage2_fp8_fmoe.csv",
)

# NVFP4 MoE kernel rows (aiter/ops/moe_nvfp4_dispatch.py)
AITER_CONFIG_MOE_NVFP4 = os.getenv(
    "AITER_CONFIG_MOE_NVFP4",
    f"{AITER_ROOT_DIR}/aiter/configs/tuned_moe_nvfp4.csv",
)

AITER_CONFIG_FHMOE = os.getenv(
    "AITER_CONFIG_FHMOE",
    f"{AITER_ROOT_DIR}/aiter/configs/tuned_fhmoe.csv",
)

AITER_CONFIG_GROUPED_FMOE = os.getenv(
    "AITER_CONFIG_GROUPED_FMOE",
    f"{AITER_ROOT_DIR}/aiter/configs/tuned_grouped_fmoe.csv",
)

AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE = os.getenv(
    "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE",
    f"{AITER_ROOT_DIR}/aiter/configs/a8w8_blockscale_bpreshuffle_tuned_gemm.csv",
)

AITER_CONFIG_GEMM_A8W8_MXFP8_BPRESHUFFLE = os.getenv(
    "AITER_CONFIG_GEMM_A8W8_MXFP8_BPRESHUFFLE",
    f"{AITER_ROOT_DIR}/aiter/configs/a8w8_mxfp8_bpreshuffle_tuned_gemm.csv",
)

AITER_CONFIG_GEMM_A4W4_MXSCALE_BPRESHUFFLE = os.getenv(
    "AITER_CONFIG_GEMM_A4W4_MXSCALE_BPRESHUFFLE",
    f"{AITER_ROOT_DIR}/aiter/configs/a4w4_mxscale_bpreshuffle_tuned_gemm.csv",
)

AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_ABPRESHUFFLE = os.getenv(
    "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_ABPRESHUFFLE",
    f"{AITER_ROOT_DIR}/aiter/configs/a8w8_blockscale_abpreshuffle_tuned_gemm.csv",
)

AITER_CONFIG_A8W8_BATCHED_GEMM = os.getenv(
    "AITER_CONFIG_A8W8_BATCHED_GEMM",
    f"{AITER_ROOT_DIR}/aiter/configs/a8w8_tuned_batched_gemm.csv",
)

AITER_CONFIG_BF16_BATCHED_GEMM = os.getenv(
    "AITER_CONFIG_BF16_BATCHED_GEMM",
    f"{AITER_ROOT_DIR}/aiter/configs/bf16_tuned_batched_gemm.csv",
)

# fp8 e8m0 mxscale (block-scale) batched-GEMM tuned config. Its own family
# (scale type baked into the filename, matching the a8w8_/bf16_ split) so a
# future fp32 rowwise-scale variant lands in a separate CSV and never collides
# on key. Within the family the e8m0 weight-scale block (32x32, 128x128, 1x32
# or 1x128) is the w_scale_block key column. The per-model tuned data
# currently lives under model_configs/ (e.g.
# dsv4_batched_gemm_a8w8_blockscale_mxscale_tuned.csv), merged in at runtime by
# get_config_file; this canonical path may not exist on disk.
AITER_CONFIG_BATCHED_GEMM_A8W8_BLOCKSCALE_MXSCALE = os.getenv(
    "AITER_CONFIG_BATCHED_GEMM_A8W8_BLOCKSCALE_MXSCALE",
    f"{AITER_ROOT_DIR}/aiter/configs/batched_gemm_a8w8_blockscale_mxscale_tuned.csv",
)

# Separate configs for (16,16)-preshuffled B let both weight layouts coexist.
AITER_CONFIG_BATCHED_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE = os.getenv(
    "AITER_CONFIG_BATCHED_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE",
    f"{AITER_ROOT_DIR}/aiter/configs/"
    "batched_gemm_a8w8_blockscale_mxscale_bpreshuffle_tuned.csv",
)

AITER_CONFIG_GEMM_BF16 = os.getenv(
    "AITER_CONFIG_GEMM_BF16",
    f"{AITER_ROOT_DIR}/aiter/configs/bf16_tuned_gemm.csv",
)

# Per-model tuned rows live under model_configs/
# (qwenimage_vae_bf16_tuned_conv3d.csv, wan21_vae_bf16_tuned_conv3d.csv) and
# get merged into this canonical file by get_config_file. It ships header-only.
AITER_CONFIG_CONV3D_BF16 = os.getenv(
    "AITER_CONFIG_CONV3D_BF16",
    f"{AITER_ROOT_DIR}/aiter/configs/bf16_tuned_conv3d.csv",
)

AITER_CONFIG_MQA_LOGITS = os.getenv(
    "AITER_CONFIG_MQA_LOGITS",
    f"{AITER_ROOT_DIR}/aiter/configs/tuned_mqa_logits.csv",
)

# K5 opt BV tuned config. Per-model tuned rows live under model_configs/
# (qwen3_5_*_chunk_gdn_h_opt_tuned.csv) and get merged into this canonical file by
# get_config_file. It ships header-only: with no per-model table present
# get_config_file returns this path as-is, and the opt AOT reads it, so it has to
# be a readable csv rather than a missing path.
AITER_CONFIG_GDN_K5_OPT = os.getenv(
    "AITER_CONFIG_GDN_K5_OPT",
    f"{AITER_ROOT_DIR}/aiter/configs/chunk_gdn_h_opt_tuned.csv",
)

AITER_CONFIG_IQ2R_GLM53 = os.getenv(
    "AITER_CONFIG_IQ2R_GLM53",
    f"{AITER_ROOT_DIR}/aiter/configs/iq2r_glm53_tuned.csv",
)

AITER_CONFIG_DISPATCH_COMBINE_INTRANODE = os.getenv(
    "AITER_CONFIG_DISPATCH_COMBINE_INTRANODE",
    f"{AITER_ROOT_DIR}/aiter/configs/tuned_dispatch_combine_intranode.csv",
)

# MegaMoE TP (aiter/ops/flydsl/mega_moe_tp.py): the small-batch engine's launch configs and
# the big-M kernel's chunk plans
AITER_CONFIG_MEGA_MOE_TP = os.getenv(
    "AITER_CONFIG_MEGA_MOE_TP",
    f"{AITER_ROOT_DIR}/aiter/configs/mega_moe_tp_tuned.csv",
)

# the small-M schedule's per-batch launch configs (row tile, CTAs, two-shot all-reduce)
AITER_CONFIG_MEGA_MOE_TP_SM = os.getenv(
    "AITER_CONFIG_MEGA_MOE_TP_SM",
    f"{AITER_ROOT_DIR}/aiter/configs/mega_moe_tp_sm_tuned.csv",
)

AITER_CONFIG_MEGA_MOE_TP_BIGM = os.getenv(
    "AITER_CONFIG_MEGA_MOE_TP_BIGM",
    f"{AITER_ROOT_DIR}/aiter/configs/mega_moe_tp_bigm_tuned.csv",
)

# the chain of launches for decode-size steps (MegaMoeTP.forward_small): expert tiles and
# router launch per padded row count
AITER_CONFIG_MEGA_MOE_TP_CHAIN = os.getenv(
    "AITER_CONFIG_MEGA_MOE_TP_CHAIN",
    f"{AITER_ROOT_DIR}/aiter/configs/mega_moe_tp_chain_tuned.csv",
)

AITER_CONFIG_PAGED_MQA_LOGITS = os.getenv(
    "AITER_CONFIG_PAGED_MQA_LOGITS",
    f"{AITER_ROOT_DIR}/aiter/configs/paged_mqa_logits_tuned.csv",
)


def _runtime_power_selection() -> bool:
    """True when a running ``import aiter`` asked for power tables (AITER_SELECT).

    setup.py loads this file as ``jit.core`` and evaluates config properties
    while building the wheel. Importing ``aiter.utility`` from that copy runs
    ``aiter/__init__.py`` and requests ``module_aiter_core`` before the build
    has registered it. Power selection only changes which CSV rows dispatch
    reads, so the prebuild keeps the latency tables and the latency dedup.
    """
    raw = os.environ.get("AITER_SELECT", "latency").strip().lower()
    if raw not in {"power", "efficiency", "power_efficiency"}:
        return False
    return "aiter" in sys.modules


def model_config_files(tuned_file_name: str) -> list[str]:
    """Per-model tuned CSVs merged with the default one when no env var is set, in
    name order: readers keep the first of a repeated key, and the merged columns
    follow the files' order, so the filesystem's order must not decide them."""
    from pathlib import Path

    model_config_dir = Path(f"{AITER_ROOT_DIR}/aiter/configs/model_configs/")
    return sorted(
        str(p)
        for p in model_config_dir.glob(f"*{tuned_file_name}*.csv")
        if (p.is_file() and "untuned" not in p.name)
    )


class AITER_CONFIG:
    # Process-level model scope, shared by AITER_CONFIGS and subclasses.
    _model_key: str | None = None
    _cache_clearers: list[tuple[str, Callable]] = []  # noqa: RUF012

    @property
    def model_key(self) -> str | None:
        return AITER_CONFIG._model_key

    def register_cache_clearer(self, name: str, fn: Callable) -> None:
        self._cache_clearers[:] = [(n, f) for n, f in self._cache_clearers if n != name]
        self._cache_clearers.append((name, fn))

    def set_model_key(self, key: str | None) -> list[str]:
        normalized = key.strip() if isinstance(key, str) else None
        if key is not None and (
            not normalized
            or normalized in (".", "..")
            or not re.fullmatch(r"[A-Za-z0-9._-]+", normalized)
        ):
            raise ValueError(f"invalid model_key {key!r}")
        AITER_CONFIG._model_key = normalized
        self.get_config_file.cache_clear()
        cleared = [f"{__name__}.AITER_CONFIGS.get_config_file"]
        first_error = None
        for name, fn in list(self._cache_clearers):
            try:
                fn()
                cleared.append(name)
            except Exception as exc:  # noqa: BLE001 - finish invalidating other caches
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error
        return cleared

    def _model_overlay_files(self, model_key: str, tuned_file_name: str) -> list[str]:
        model_dir = Path(f"{AITER_ROOT_DIR}/aiter/configs/model_configs/models")
        model_dir = model_dir / model_key
        if not model_dir.is_dir():
            return []
        return sorted(
            str(p)
            for p in model_dir.glob(f"*{tuned_file_name}*.csv")
            if p.is_file() and "untuned" not in p.name
        )

    def _apply_model_overlay(
        self,
        base_file: str,
        overlay_files: list[str],
        tuned_file_name: str,
        env_name: str | None,
        model_key: str,
    ) -> str:
        import pandas as pd

        fill_defaults = {"xbf16": 0, "run_1stage": 0, "ksplit": 0}
        valid_overlays = [
            path
            for path in overlay_files
            if os.path.exists(path) and os.path.getsize(path) > 0
        ]
        overlay_pairs = [
            (path, pd.read_csv(path, dtype=str, keep_default_na=False))
            for path in valid_overlays
        ]
        if not overlay_pairs:
            return base_file
        base_df = None
        has_base = bool(
            base_file and os.path.exists(base_file) and os.path.getsize(base_file) > 0
        )
        if has_base:
            base_df = pd.read_csv(base_file, dtype=str, keep_default_na=False)
        frames = [df for _, df in overlay_pairs]
        if base_df is not None:
            frames.append(base_df)
        all_cols = list(frames[0].columns)
        for df in frames:
            for column in df.columns:
                if column not in all_cols:
                    insert_before = "tflops" if "tflops" in all_cols else all_cols[-1]
                    all_cols.insert(all_cols.index(insert_before), column)

        def align(df):
            for column in all_cols:
                if column not in df.columns:
                    if column == "gfx" and "cu_num" in df.columns:
                        from aiter.jit.utils.chip_info import gfx_from_cu_num

                        cu_num = pd.to_numeric(df["cu_num"], errors="coerce")
                        df[column] = cu_num.map(gfx_from_cu_num)
                    elif tuned_file_name == "tuned_grouped_fmoe":
                        df[column] = ""
                    else:
                        df[column] = str(fill_defaults.get(column, 0))
            return df[all_cols]

        aligned = [(path, align(df)) for path, df in overlay_pairs]
        non_empty = [(path, df) for path, df in aligned if not df.empty]
        overlay_df = (
            pd.concat([df for _, df in non_empty], ignore_index=True)
            if non_empty
            else aligned[0][1].iloc[0:0].copy()
        )
        self._raise_on_duplicate_shapes(
            overlay_df, non_empty, tuned_file_name, env_name
        )
        if base_df is not None:
            merged = pd.concat([overlay_df, align(base_df)], ignore_index=True)
        else:
            merged = overlay_df
        dedup_keys = self._shape_dedup_keys(merged, tuned_file_name)
        if dedup_keys:
            merged = merged.drop_duplicates(dedup_keys, keep="first")
            merged = merged.reset_index(drop=True)
        hasher = hashlib.sha256()
        if has_base:
            hasher.update(b"base\0")
            hasher.update(Path(base_file).read_bytes())
        for path in valid_overlays:
            hasher.update(b"\0overlay\0")
            hasher.update(Path(path).read_bytes())
        digest = hasher.hexdigest()[:12]
        config_path = Path(tempfile.gettempdir()) / "aiter_configs/models" / model_key
        config_path.mkdir(parents=True, exist_ok=True)
        new_file_path = str(config_path / f"{tuned_file_name}_{digest}.csv")
        lock_path = f"{new_file_path}.lock"
        tmp_file_path = f"{new_file_path}.tmp"

        def write_config():
            merged.to_csv(tmp_file_path, index=False)
            os.replace(tmp_file_path, new_file_path)

        mp_lock(lock_path, write_config)
        return new_file_path

    @property
    def AITER_CONFIG_GEMM_A4W4_FILE(self):
        return self.get_config_file(
            "AITER_CONFIG_GEMM_A4W4",
            AITER_CONFIG_GEMM_A4W4,
            "a4w4_blockscale_tuned_gemm",
        )

    @property
    def AITER_CONFIG_GEMM_A6W6_FILE(self):
        return self.get_config_file(
            "AITER_CONFIG_GEMM_A6W6",
            AITER_CONFIG_GEMM_A6W6,
            "a6w6_blockscale_tuned_gemm",
        )

    @property
    def AITER_CONFIG_GEMM_A6W4_ASM_FILE(self):
        return self.get_config_file(
            "AITER_CONFIG_GEMM_A6W4_ASM",
            AITER_CONFIG_GEMM_A6W4_ASM,
            "a6w4_asm_tuned_gemm",
        )

    @property
    def AITER_CONFIG_GEMM_A4W6_ASM_FILE(self):
        return self.get_config_file(
            "AITER_CONFIG_GEMM_A4W6_ASM",
            AITER_CONFIG_GEMM_A4W6_ASM,
            "a4w6_asm_tuned_gemm",
        )

    @property
    def AITER_CONFIG_GEMM_A8W8_FILE(self):
        return self.get_config_file(
            "AITER_CONFIG_GEMM_A8W8", AITER_CONFIG_GEMM_A8W8, "a8w8_tuned_gemm"
        )

    @property
    def AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE_FILE(self):
        return self.get_config_file(
            "AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE",
            AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE,
            "a8w8_bpreshuffle_tuned_gemm",
        )

    @property
    def AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_FILE(self):
        return self.get_config_file(
            "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE",
            AITER_CONFIG_GEMM_A8W8_BLOCKSCALE,
            "a8w8_blockscale_tuned_gemm",
        )

    @property
    def AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_GROUP32_FILE(self):
        return self.get_config_file(
            "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_GROUP32",
            AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_GROUP32,
            "a8w8_blockscale_group32_tuned_gemm",
        )

    @property
    def AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE_FILE(self):
        return self.get_config_file(
            "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE",
            AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE,
            "a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm",
        )

    @property
    def AITER_CONFIG_FMOE_FILE(self):
        return self.get_config_file(
            "AITER_CONFIG_FMOE", AITER_CONFIG_FMOE, "tuned_fmoe"
        )

    @property
    def AITER_CONFIG_FMOE_SWIGLU_LIMIT_FILE(self):
        return self.get_config_file(
            "AITER_CONFIG_FMOE_SWIGLU_LIMIT",
            AITER_CONFIG_FMOE_SWIGLU_LIMIT,
            "tuned_swiglu_limit_fmoe",
        )

    @property
    def AITER_CONFIG_FMOE_STAGE2_FP8_FILE(self):
        return self.get_config_file(
            "AITER_CONFIG_FMOE_STAGE2_FP8",
            AITER_CONFIG_FMOE_STAGE2_FP8,
            "tuned_stage2_fp8_fmoe",
        )

    @property
    def AITER_CONFIG_FHMOE_FILE(self):
        return self.get_config_file(
            "AITER_CONFIG_FHMOE", AITER_CONFIG_FHMOE, "tuned_fhmoe"
        )

    @property
    def AITER_CONFIG_GROUPED_FMOE_FILE(self):
        return self.get_config_file(
            "AITER_CONFIG_GROUPED_FMOE",
            AITER_CONFIG_GROUPED_FMOE,
            "tuned_grouped_fmoe",
        )

    @property
    def AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE_FILE(self):
        return self.get_config_file(
            "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE",
            AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE,
            "a8w8_blockscale_bpreshuffle_tuned_gemm",
        )

    @property
    def AITER_CONFIG_GEMM_A8W8_MXFP8_BPRESHUFFLE_FILE(self):
        return self.get_config_file(
            "AITER_CONFIG_GEMM_A8W8_MXFP8_BPRESHUFFLE",
            AITER_CONFIG_GEMM_A8W8_MXFP8_BPRESHUFFLE,
            "a8w8_mxfp8_bpreshuffle_tuned_gemm",
        )

    @property
    def AITER_CONFIG_GEMM_A4W4_MXSCALE_BPRESHUFFLE_FILE(self):
        return self.get_config_file(
            "AITER_CONFIG_GEMM_A4W4_MXSCALE_BPRESHUFFLE",
            AITER_CONFIG_GEMM_A4W4_MXSCALE_BPRESHUFFLE,
            "a4w4_mxscale_bpreshuffle_tuned_gemm",
        )

    @property
    def AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_ABPRESHUFFLE_FILE(self):
        return self.get_config_file(
            "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_ABPRESHUFFLE",
            AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_ABPRESHUFFLE,
            "a8w8_blockscale_abpreshuffle_tuned_gemm",
        )

    @property
    def AITER_CONFIG_A8W8_BATCHED_GEMM_FILE(self):
        return self.get_config_file(
            "AITER_CONFIG_A8W8_BATCHED_GEMM",
            AITER_CONFIG_A8W8_BATCHED_GEMM,
            "a8w8_tuned_batched_gemm",
        )

    @property
    def AITER_CONFIG_BF16_BATCHED_GEMM_FILE(self):
        return self.get_config_file(
            "AITER_CONFIG_BF16_BATCHED_GEMM",
            AITER_CONFIG_BF16_BATCHED_GEMM,
            "bf16_tuned_batched_gemm",
        )

    @property
    def AITER_CONFIG_GEMM_BF16_FILE(self):
        return self.get_config_file(
            "AITER_CONFIG_GEMM_BF16", AITER_CONFIG_GEMM_BF16, "bf16_tuned_gemm"
        )

    @property
    def AITER_CONFIG_CONV3D_BF16_FILE(self):
        return self.get_config_file(
            "AITER_CONFIG_CONV3D_BF16", AITER_CONFIG_CONV3D_BF16, "bf16_tuned_conv3d"
        )

    @property
    def AITER_CONFIG_MQA_LOGITS_FILE(self):
        return self.get_config_file(
            "AITER_CONFIG_MQA_LOGITS",
            AITER_CONFIG_MQA_LOGITS,
            "tuned_mqa_logits",
        )

    @property
    def AITER_CONFIG_GDN_K5_OPT_FILE(self):
        return self.get_config_file(
            "AITER_CONFIG_GDN_K5_OPT",
            AITER_CONFIG_GDN_K5_OPT,
            "chunk_gdn_h_opt_tuned",
        )

    @property
    def AITER_CONFIG_IQ2R_GLM53_FILE(self):
        return self.get_config_file(
            "AITER_CONFIG_IQ2R_GLM53", AITER_CONFIG_IQ2R_GLM53, "iq2r_glm53_tuned"
        )

    @property
    def AITER_CONFIG_DISPATCH_COMBINE_INTRANODE_FILE(self):
        return self.get_config_file(
            "AITER_CONFIG_DISPATCH_COMBINE_INTRANODE",
            AITER_CONFIG_DISPATCH_COMBINE_INTRANODE,
            "tuned_dispatch_combine_intranode",
        )

    @property
    def AITER_CONFIG_MEGA_MOE_TP_FILE(self):
        return self.get_config_file(
            "AITER_CONFIG_MEGA_MOE_TP", AITER_CONFIG_MEGA_MOE_TP, "mega_moe_tp_tuned"
        )

    @property
    def AITER_CONFIG_MEGA_MOE_TP_SM_FILE(self):
        return self.get_config_file(
            "AITER_CONFIG_MEGA_MOE_TP_SM",
            AITER_CONFIG_MEGA_MOE_TP_SM,
            "mega_moe_tp_sm_tuned",
        )

    @property
    def AITER_CONFIG_MEGA_MOE_TP_BIGM_FILE(self):
        return self.get_config_file(
            "AITER_CONFIG_MEGA_MOE_TP_BIGM",
            AITER_CONFIG_MEGA_MOE_TP_BIGM,
            "mega_moe_tp_bigm_tuned",
        )

    @property
    def AITER_CONFIG_MEGA_MOE_TP_CHAIN_FILE(self):
        return self.get_config_file(
            "AITER_CONFIG_MEGA_MOE_TP_CHAIN",
            AITER_CONFIG_MEGA_MOE_TP_CHAIN,
            "mega_moe_tp_chain_tuned",
        )

    @property
    def AITER_CONFIG_PAGED_MQA_LOGITS_FILE(self):
        return self.get_config_file(
            "AITER_CONFIG_PAGED_MQA_LOGITS",
            AITER_CONFIG_PAGED_MQA_LOGITS,
            "paged_mqa_logits_tuned",
        )

    @property
    def AITER_CONFIG_BATCHED_GEMM_A8W8_BLOCKSCALE_MXSCALE_FILE(self):
        return self.get_config_file(
            "AITER_CONFIG_BATCHED_GEMM_A8W8_BLOCKSCALE_MXSCALE",
            AITER_CONFIG_BATCHED_GEMM_A8W8_BLOCKSCALE_MXSCALE,
            "batched_gemm_a8w8_blockscale_mxscale_tuned",
        )

    @property
    def AITER_CONFIG_BATCHED_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE_FILE(self):
        # The name carries _bpreshuffle_ between mxscale and tuned, so the glob
        # above cannot pick these files up and this one cannot pick those up.
        return self.get_config_file(
            "AITER_CONFIG_BATCHED_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE",
            AITER_CONFIG_BATCHED_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE,
            "batched_gemm_a8w8_blockscale_mxscale_bpreshuffle_tuned",
        )

    def _raise_on_duplicate_shapes(
        self,
        merge_df,
        source_pairs,
        merge_name: str,
        env_name: str | None = None,
        power_rank: bool | None = None,
    ):
        """Reject duplicate shapes in `merge_df`, keyed on the columns of the
        family's *untuned* CSV. On collision, rewrite each source file keeping
        the best (lowest `us`) row per key and raise so the caller re-runs.
        `power_rank`: rank by energy where a power tune wrote watts; None: only
        under AITER_SELECT=power.

        `source_pairs` is [(path, df)] in the same row order as `merge_df`, so
        the write-back can map merged rows back to their originating file.

        Shared by the multi-file merge and the single-file path: one CSV on its
        own can carry duplicate shapes too (e.g. a retune appended instead of
        replacing), and no other check looks at it."""
        import pandas as pd

        has_tag = "_tag" in merge_df.columns
        if has_tag:
            merge_df["_tag"] = merge_df["_tag"].fillna("")

        dedup_keys = self._shape_dedup_keys(merge_df, merge_name)
        if not dedup_keys:
            return

        def as_numbers(column):
            values = pd.to_numeric(column, errors="coerce")
            written = column.astype(str).str.strip() != ""
            return values if values[written].notna().all() else column

        # Numeric columns compare as numbers, so 256 and 256.0 are one shape.
        comparable = merge_df.apply(as_numbers)
        # A blank pad means no pad, as in fused_moe.
        if "intermediate_pad" in comparable.columns:
            comparable["intermediate_pad"] = pd.to_numeric(
                comparable["intermediate_pad"], errors="coerce"
            ).fillna(0)
        duplicated_mask = comparable.duplicated(subset=dedup_keys, keep=False)
        if not duplicated_mask.any():
            return

        dup_count = int(duplicated_mask.sum())
        dup_rows = merge_df[duplicated_mask].sort_values(dedup_keys)
        dup_header = (
            f"Found {dup_count} duplicate shape entries during merge of "
            f"'{merge_name}' (dedup key: {dedup_keys}).\n"
        )
        env_hint = (
            f"To use only specific tables, set {env_name or 'the matching AITER_CONFIG_* env var'} "
            f"to their paths, separated by '{os.pathsep}'; this also skips the "
            f"model_configs/ scan.\n"
        )
        # A latency table has no ``select`` column, and power_merge_conflict
        # would return None. Skip the import in that case. setup.py loads this
        # module as ``jit.core`` before the aiter package exists; importing
        # ``aiter.utility`` from there runs aiter/__init__.py while
        # module_aiter_core is still being registered.
        conflict = None
        if "select" in dup_rows.columns and "aiter" in sys.modules:
            from aiter.utility.power_configs import power_merge_conflict

            conflict = power_merge_conflict(dup_rows, dedup_keys)
        if conflict:
            # Ranking these rows against each other would compare watts from
            # different clocks or caps, or energy against latency. Keep every
            # source file as it is and let the user choose the table.
            raise RuntimeError(
                dup_header
                + conflict
                + "No config file was rewritten.\n"
                + env_hint
                + f"Duplicate rows:\n{dup_rows.to_string(index=False)}"
            )
        if "us" not in merge_df.columns:
            raise RuntimeError(
                dup_header + "No 'us' column to determine best performing entry. "
                "Please remove duplicates manually.\n"
                + env_hint
                + f"Duplicate rows:\n{dup_rows.to_string(index=False)}"
            )

        # Auto-dedup: keep the preferred row per shape. Latency mode uses the
        # lowest 'us'. AITER_SELECT=power uses the shared energy rank when a
        # power tune wrote watts. One unparseable cell (e.g. nan) leaves a
        # column textual in `comparable`, where "10.5" sorts before "9.5", so
        # coerce the ranking columns alone.
        ranked = comparable.assign(us=pd.to_numeric(merge_df["us"], errors="coerce"))
        if power_rank is None:
            power_rank = _runtime_power_selection()
        power_rank = power_rank and (
            "watts" in merge_df.columns or "tflops_per_w" in merge_df.columns
        )
        if power_rank:
            from aiter.utility.tune_result import sort_frame_for_selection

            for column in ("watts", "tflops_per_w"):
                if column in merge_df.columns:
                    ranked[column] = pd.to_numeric(merge_df[column], errors="coerce")
            ranked = sort_frame_for_selection(ranked, True)
        else:
            ranked = ranked.sort_values("us", kind="stable")
        best_row_index = set(
            ranked.drop_duplicates(subset=dedup_keys, keep="first").index
        )

        saved_files = []
        failed_files = []
        offset = 0
        for src_path, src_df in source_pairs:
            start, end = offset, offset + len(src_df)
            offset = end
            file_rows = merge_df.iloc[start:end]
            new_src_df = file_rows[file_rows.index.isin(best_row_index)].reset_index(
                drop=True
            )
            if len(new_src_df) < len(src_df):
                try:
                    new_src_df.to_csv(src_path, index=False)
                except OSError as exc:
                    # A read-only install or container cannot take the rewrite.
                    # Letting that escape would replace the diagnostic below
                    # with a bare PermissionError, dropping the dedup key and
                    # the env var hint exactly where they are needed most, and
                    # would also abandon any remaining source half-rewritten.
                    failed_files.append(f"  {src_path}: {exc}")
                    continue
                saved_files.append(
                    f"  {src_path}: {len(src_df)} -> {len(new_src_df)} rows"
                )
        kept = "lowest package energy (us * watts)" if power_rank else "lowest 'us'"
        if failed_files:
            outcome = (
                f"Resolved by keeping best performing ({kept}) for each key, "
                "but not every source config file could be rewritten.\n"
            )
        else:
            outcome = (
                f"Auto-resolved by keeping best performing ({kept}) for each "
                "key and saved back to source config files.\n"
            )
        saved_info = "\n".join(saved_files) if saved_files else "  (no files updated)"
        failed_info = (
            "\nNot updated:\n" + "\n".join(failed_files) if failed_files else ""
        )
        raise RuntimeError(
            dup_header
            + outcome
            + "In a source checkout, re-run and commit the updated files. "
            "In an installed package or container the rewritten files may not "
            "persist, so re-running can hit the same duplicates.\n"
            + env_hint
            + f"Duplicate rows:\n{dup_rows.to_string(index=False)}\n"
            f"Updated files:\n{saved_info}" + failed_info
        )

    @staticmethod
    def _shape_dedup_keys(merge_df, merge_name: str):
        """Shape key columns for a tuned family, or None if they cannot be found."""
        import pandas as pd

        ## get keys from untuned file to drop_duplicates
        # Turn the tuned-file base name into its untuned sibling by rewriting the
        # LAST "tuned" token (handles both mid-string names like
        # "a8w8_tuned_gemm" and trailing ones like "..._mxscale_tuned").
        untuned_name = "untuned".join(merge_name.rsplit("tuned", 1))
        untuned_path = f"{AITER_ROOT_DIR}/aiter/configs/{untuned_name}.csv"
        if not os.path.exists(untuned_path):
            logger.warning(
                f"Untuned config file not found: {untuned_path}. "
                "Skipping duplicate-shape check."
            )
            return None

        untunedf = pd.read_csv(untuned_path)
        keys = untunedf.columns.to_list()
        if "cu_num" not in keys:
            keys.append("cu_num")
        if "gfx" in merge_df.columns and "gfx" not in keys:
            keys.append("gfx")
        if "_tag" in merge_df.columns:
            keys.append("_tag")
        # fused_moe matches rows with a nonzero intermediate_pad only to that pad.
        if "intermediate_pad" in merge_df.columns and "intermediate_pad" not in keys:
            keys.append("intermediate_pad")
        # Only key on columns actually present in the merged frame. Most
        # families carry cu_num, but some (e.g. the mxscale batched-GEMM
        # table) key on gfx and never carry cu_num; keeping a missing column
        # in the subset would raise inside pandas' duplicated().
        return [k for k in keys if k in merge_df.columns] or None

    def update_config_files(
        self, file_path: str, merge_name: str, env_name: str | None = None
    ):
        path_list = file_path.split(os.pathsep) if file_path else []
        if len(path_list) <= 1:
            # Nothing to merge, but the lone CSV can still hold two rows with
            # the same shape key. The merge is the only other place this is
            # caught, so families that never grow a model_configs/ sibling
            # would otherwise never have their tuned data validated at all.
            import pandas as pd

            single = path_list[0] if path_list else None
            if single and os.path.exists(single):
                try:
                    # As text, like the merge below, so a dedup rewrite keeps
                    # every cell as written.
                    df = pd.read_csv(single, dtype=str, keep_default_na=False)
                except (OSError, UnicodeError, ValueError, pd.errors.ParserError):
                    # This path previously handed the file back unread, so an
                    # unparseable CSV surfaced from the op's own loader. Keep
                    # that: the duplicate check must not turn into a new way
                    # for a malformed table to fail, and earlier.
                    logger.warning(
                        f"Could not parse {single} for the duplicate-shape "
                        "check; leaving it to the caller."
                    )
                    df = None
                if df is not None and not df.empty:
                    self._raise_on_duplicate_shapes(
                        df, [(single, df)], merge_name, env_name
                    )
            return file_path
        source_pairs = []
        ## merge config files
        ##example: AITER_CONFIG_GEMM_A4W4="/path1:/path2"
        import pandas as pd

        for i, path in enumerate(path_list):
            if not os.path.exists(path):
                logger.info(f"path {i + 1}: {path} (not exist)")
                continue

            # Kept as text so the merged file reproduces every cell as written:
            # parsed, a column with a blank cell turns 64 into 64.0, which
            # readers that take integers from the text reject.
            df = pd.read_csv(path, dtype=str, keep_default_na=False)
            source_pairs.append((path, df))

        if not source_pairs:
            raise FileNotFoundError(
                f"No existing config files found in '{file_path}' "
                f"when merging '{merge_name}'."
            )

        _FILL_DEFAULTS = {"xbf16": 0, "run_1stage": 0, "ksplit": 0}
        all_cols = list(source_pairs[0][1].columns)
        for _, df in source_pairs[1:]:
            for c in df.columns:
                if c not in all_cols:
                    insert_before = "tflops" if "tflops" in all_cols else all_cols[-1]
                    all_cols.insert(all_cols.index(insert_before), c)
        for i, (path, df) in enumerate(source_pairs):
            for c in all_cols:
                if c not in df.columns:
                    if c == "gfx" and "cu_num" in df.columns:
                        # Legacy config without a gfx column: infer the arch from
                        # cu_num (256->gfx950, 80/304->gfx942) so archs that share
                        # a cu_num stay distinguishable after the merge.
                        from aiter.jit.utils.chip_info import gfx_from_cu_num

                        cu_num = pd.to_numeric(df["cu_num"], errors="coerce")
                        df[c] = cu_num.map(gfx_from_cu_num)
                    elif merge_name == "tuned_grouped_fmoe":
                        # Grouped-MoE readers treat a blank cell as "use the
                        # default"; "0" would override defaults that are not 0.
                        df[c] = ""
                    else:
                        df[c] = str(_FILL_DEFAULTS.get(c, 0))
            source_pairs[i] = (path, df[all_cols])

        non_empty = [df for _, df in source_pairs if not df.empty]
        merge_df = (
            pd.concat(non_empty, ignore_index=True)
            if non_empty
            else source_pairs[0][1].iloc[0:0].copy()
        )
        # Empty sources were dropped from `non_empty` above, so pass only those
        # to keep merge_df's row order aligned with the per-file slices.
        self._raise_on_duplicate_shapes(
            merge_df,
            [(p, d) for p, d in source_pairs if not d.empty],
            merge_name,
            env_name,
        )
        import tempfile
        from pathlib import Path

        config_path = Path(tempfile.gettempdir()) / "aiter_configs"
        if not config_path.exists():
            config_path.mkdir(parents=True, exist_ok=True)
        new_file_path = str(config_path / f"{merge_name}.csv")
        lock_path = f"{new_file_path}.lock"
        tmp_file_path = f"{new_file_path}.tmp"

        def write_config():
            merge_df.to_csv(tmp_file_path, index=False)
            os.replace(tmp_file_path, new_file_path)

        mp_lock(lock_path, write_config)
        return new_file_path

    # Cache is keyed on (self, env_name, ...); this object is a
    # process-lifetime singleton, so the retained reference is not a leak.
    @functools.lru_cache(maxsize=64)  # noqa: B019
    def get_config_file(self, env_name, default_file, tuned_file_name):
        config_env_file = (os.getenv(env_name) or "").strip()
        # default_file = f"{AITER_ROOT_DIR}/aiter/configs/{tuned_file_name}.csv"
        if not config_env_file:
            op_tuned_file_list = model_config_files(tuned_file_name)

            if not op_tuned_file_list:
                # No per-model table to merge with, so the canonical CSV is used
                # as-is -- still run the duplicate-shape check on it, otherwise
                # families that never grow a model_configs/ sibling are the only
                # ones whose tuned data is never validated.
                config_file = self.update_config_files(
                    default_file, tuned_file_name, env_name
                )
            else:
                tuned_files = os.pathsep.join([default_file] + op_tuned_file_list)
                logger.info(
                    f"merge tuned file under model_configs/ and configs/ {tuned_files}"
                )
                config_file = self.update_config_files(
                    tuned_files, tuned_file_name, env_name
                )
            model_key = self.model_key
            if model_key:
                overlay_files = self._model_overlay_files(model_key, tuned_file_name)
                if overlay_files:
                    config_file = self._apply_model_overlay(
                        config_file,
                        overlay_files,
                        tuned_file_name,
                        env_name,
                        model_key,
                    )
            # Overlay only at runtime. The wheel build evaluates these
            # properties from ``jit.core`` with the aiter package not yet
            # imported, and apply_power_overlay is a no-op unless
            # AITER_SELECT asks for power.
            if _runtime_power_selection():
                from aiter.utility.power_configs import apply_power_overlay

                config_file = apply_power_overlay(
                    self, config_file, tuned_file_name, env_name
                )
        else:
            config_file = self.update_config_files(
                config_env_file, tuned_file_name, env_name
            )
            # print(f"get config file from environment ", config_file)
        return config_file


AITER_CONFIGS = AITER_CONFIG()
# config_env end here

find_aiter = importlib.util.find_spec("aiter")
if find_aiter is not None:
    if find_aiter.submodule_search_locations:
        package_path = find_aiter.submodule_search_locations[0]
    elif find_aiter.origin:
        package_path = find_aiter.origin
    package_path = os.path.dirname(package_path)
    package_parent_path = os.path.dirname(package_path)

    try:
        with open(f"{this_dir}/../install_mode", "r") as f:
            # develop mode
            isDevelopMode = f.read().strip() == "develop"
    except FileNotFoundError:
        # pip install -e
        isDevelopMode = True

    if isDevelopMode:
        AITER_META_DIR = AITER_ROOT_DIR
    else:
        AITER_META_DIR = os.path.abspath(f"{AITER_ROOT_DIR}/aiter_meta/")
else:
    AITER_META_DIR = AITER_ROOT_DIR
    logger.warning("aiter is not installed.")

# honor environment override and fallback if missing
env_meta = os.environ.get("AITER_META_DIR")
if env_meta:
    AITER_META_DIR = os.path.abspath(env_meta)
if not os.path.exists(os.path.join(AITER_META_DIR, "csrc")):
    AITER_META_DIR = AITER_ROOT_DIR

sys.path.insert(0, AITER_META_DIR)
AITER_CSRC_DIR = f"{AITER_META_DIR}/csrc"
AITER_GRADLIB_DIR = f"{AITER_META_DIR}/gradlib"
gfxs = get_gfx_list()
AITER_ASM_DIR = f"{AITER_META_DIR}/hsa/"
os.environ["AITER_ASM_DIR"] = AITER_ASM_DIR
# Pre-compiled opus code objects (csrc/opus_gemm/gen_co/<arch>/<symbol>.co).
# Resolved HERE, at import time, for the same reason AITER_ASM_DIR is: the
# module also carries -DOPUS_GEN_CO_DIR, but that macro is baked when the module
# is COMPILED, which for a prebuilt wheel is the build tree's aiter_meta/ (a
# directory setup.py deletes when it is done). Only an import-time value knows
# where the files ended up after install. The C++ loader prefers this env var
# over the macro. The CO loader resolves the current HIP device's ASIC Revision:
# A0 uses this root's gfx1250-strict directory, B0+ uses gfx1250. A direct profile
# override is accepted only when the ELF processor matches the detected stepping.
OPUS_GEN_CO_DIR = f"{AITER_CSRC_DIR}/opus_gemm/gen_co"
os.environ.setdefault("OPUS_GEN_CO_DIR", OPUS_GEN_CO_DIR)

CK_3RDPARTY_DIR = os.environ.get(
    "CK_DIR", f"{AITER_META_DIR}/3rdparty/composable_kernel"
)
CK_HELPER_DIR = f"{AITER_META_DIR}/3rdparty/ck_helper"
CK_DIR = CK_3RDPARTY_DIR
HIP_KITTENS_DIR = os.environ.get(
    "HIP_KITTENS_DIR", f"{AITER_META_DIR}/3rdparty/HipKittens"
)


@functools.lru_cache(maxsize=1)
def get_asm_dir():
    return os.path.join(AITER_ASM_DIR, get_gfx())


@functools.lru_cache(maxsize=1)
def get_user_jit_dir() -> str:
    if "AITER_JIT_DIR" in os.environ:
        path = os.getenv("AITER_JIT_DIR", "")
        os.makedirs(path, exist_ok=True)
        sys.path.insert(0, path)
        return path
    else:
        if os.access(this_dir, os.W_OK):
            return this_dir
    home_jit_dir = f"{os.path.expanduser('~')}/.aiter/{os.path.basename(this_dir)}"
    if not os.path.exists(home_jit_dir):
        shutil.copytree(this_dir, home_jit_dir)
    return home_jit_dir


bd_dir = f"{get_user_jit_dir()}/build"
# copy ck to build, thus hippify under bd_dir
if multiprocessing.current_process().name == "MainProcess":
    os.makedirs(bd_dir, exist_ok=True)
    # if os.path.exists(f"{bd_dir}/ck/library"):
    #     shutil.rmtree(f"{bd_dir}/ck/library")
# CK_DIR = f"{bd_dir}/ck"


def validate_and_update_archs():
    archs = os.getenv("GPU_ARCHS", "native").split(";")
    archs = [arch.strip() for arch in archs]

    # clang's `--offload-arch=native` shells out to offload-arch, which cannot
    # detect the GPU on Windows, so resolve the arch ourselves instead.
    if IS_WINDOWS and archs == ["native"]:
        archs = _detect_native()

    # List of allowed architectures
    allowed_archs = [
        "native",
        "gfx90a",
        "gfx940",
        "gfx941",
        "gfx942",
        "gfx1100",
        "gfx1101",
        "gfx1102",
        "gfx1103",
        "gfx1150",
        "gfx1151",
        "gfx1152",
        "gfx1153",
        "gfx1170",
        "gfx1171",
        "gfx1200",
        "gfx1201",
        "gfx1250",
        "gfx1250-strict",
        "gfx950",
    ]

    # Validate if each element in archs is in allowed_archs
    assert all(
        arch in allowed_archs for arch in archs
    ), f"One of GPU archs of {archs} is invalid or not supported"
    return archs


@functools.lru_cache
def hip_flag_checker(flag_hip: str) -> bool:
    import subprocess

    cmd = (
        [executable_path("hipcc")]
        + flag_hip.split()
        + ["-x", "hip", "-E", "-P", NULL_DEVICE, "-o", NULL_DEVICE]
    )
    try:
        subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
    except (subprocess.CalledProcessError, FileNotFoundError):
        logger.warning(f"Current hipcc not support: {flag_hip}, skip it.")
        return False
    return True


@functools.lru_cache
def check_LLVM_MAIN_REVISION():
    # for https://github.com/ROCm/ROCm/issues/5646 and https://github.com/ROCm/composable_kernel/pull/3469
    # ck using following logic...
    """#if LLVM_MAIN_REVISION < 554785
    #define CK_TILE_HOST_DEVICE_EXTERN __host__ __device__
    #else
    #define CK_TILE_HOST_DEVICE_EXTERN"""
    import subprocess
    import tempfile

    # Compile a probe file rather than piping the source through the shell:
    # the `echo ... | hipcc -` idiom quotes differently under cmd.exe, so the
    # probe silently always failed on Windows. The standard is pinned to the
    # one the modules are built with, otherwise the compiler default decides
    # whether the probe's CTAD is even legal and the answer stops being about
    # __host__ __device__ at all.
    probe_src = (
        "#include <tuple>\n"
        "__host__ __device__ void func(){"
        "std::tuple<int, int> t = std::tuple(1, 1);"
        "}\n"
    )
    with tempfile.NamedTemporaryFile(mode="w", suffix=".cpp", delete=False) as tf:
        tf.write(probe_src)
        probe_path = tf.name
    try:
        subprocess.check_output(
            [
                executable_path("hipcc"),
                "-x",
                "hip",
                "-std=c++20",
                "-P",
                "-c",
                "-Wno-unused-command-line-argument",
                "-o",
                NULL_DEVICE,
                probe_path,
            ],
            stderr=subprocess.STDOUT,
        )
    except (subprocess.CalledProcessError, AssertionError):
        return 554785
    finally:
        try:
            os.remove(probe_path)
        except OSError:
            pass
    return 554785 - 1


@functools.lru_cache
def check_hipblaslt_has_w4a16() -> bool:
    """Whether the hipBLASLt headers declare the w4a16 API.

    The version number cannot tell: hipBLASLt develop reported 1.5.0 before the
    API existed. So compile the declarations module_hipbsolgemm uses instead.
    """
    import subprocess
    import tempfile

    probe_src = (
        "#include <hipblaslt/hipblaslt.h>\n"
        "int main() {\n"
        "  hipblasLtInt4Encoding_t e = HIPBLASLT_INT4_ENCODING_UNSIGNED_BIAS8_EXT;\n"
        "  return (int)e + (int)HIPBLASLT_MATMUL_DESC_A_INT4_ENCODING_EXT\n"
        "         + (int)HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_16F_ZP_EXT;\n"
        "}\n"
    )
    with tempfile.NamedTemporaryFile(mode="w", suffix=".cpp", delete=False) as tf:
        tf.write(probe_src)
        probe_path = tf.name
    try:
        subprocess.check_output(
            [
                executable_path("hipcc"),
                "-x",
                "hip",
                "-std=c++20",
                "-fsyntax-only",
                "-Wno-unused-command-line-argument",
                probe_path,
            ],
            stderr=subprocess.STDOUT,
        )
    except (subprocess.CalledProcessError, AssertionError, FileNotFoundError):
        return False
    finally:
        try:
            os.remove(probe_path)
        except OSError:
            pass
    return True


def rename_cpp_to_cu(els, dst, hipify, recursive=False):
    def do_rename_and_mv(name, src, dst, ret):
        newName = name
        if hipify:
            if name.endswith((".cpp", ".cu")):
                newName = name.replace(".cpp", ".cu")
                ret.append(os.path.join(dst, newName))
            shutil.copy(os.path.join(src, name), os.path.join(dst, newName))
        else:
            if name.endswith((".cpp", ".cu")):
                ret.append(os.path.join(src, newName))

    ret = []
    for el in els:
        if not os.path.exists(el):
            logger.warning(f"---> {el} not exists!!!!!!")
            continue
        if os.path.isdir(el):
            for entry in os.listdir(el):
                child = os.path.join(el, entry)
                if os.path.isdir(child):
                    if recursive:
                        ret += rename_cpp_to_cu([child], dst, hipify, recursive)
                    continue
                do_rename_and_mv(entry, el, dst, ret)
        else:
            do_rename_and_mv(os.path.basename(el), os.path.dirname(el), dst, ret)
    return ret


def _short_source(path, dst, max_name=128):
    # ROCm 10.3's clang-linker-wrapper names its temporary files after the
    # source, which fails past the 255-byte file name limit.
    name = os.path.basename(path)
    if len(name) <= max_name:
        return path
    stem, ext = os.path.splitext(name)
    digest = hashlib.sha256(name.encode()).hexdigest()[:12]
    short = os.path.join(dst, f"{stem[:100]}_{digest}{ext}")
    shutil.copy(path, short)
    return short


def _stage_blob_sources(
    blob_gen_cmd, op_dir, src_dir, sources, hipify, seed_files=None
):
    """Generate JIT sources in a deterministic transactional working tree."""
    staging_dir, token = stage_blob_sources(
        blob_gen_cmd,
        op_dir,
        PY,
        logger=logger,
        log_commands=AITER_LOG_MORE > 0,
        seed_files=seed_files,
        return_token=True,
    )
    if staging_dir is None:
        return sources, None, None
    generated_sources = [
        _short_source(path, src_dir)
        for path in rename_cpp_to_cu([staging_dir], src_dir, hipify, recursive=True)
    ]
    require_blob_generation(staging_dir, token)
    return sources + generated_sources, staging_dir, token


@torch_compile_guard()
def check_numa_custom_op() -> None:
    # /proc/sys/kernel/numa_balancing is Linux-only.
    if not sys.platform.startswith("linux"):
        return
    try:
        with open("/proc/sys/kernel/numa_balancing") as f:
            numa_balance_set = f.read().strip()
    except OSError:
        return
    if numa_balance_set == "1":
        logger.warning(
            "WARNING: NUMA balancing is enabled, which may cause errors. "
            "It is recommended to disable NUMA balancing by running \"sudo sh -c 'echo 0 > /proc/sys/kernel/numa_balancing'\" "
            "for more details: https://rocm.docs.amd.com/en/latest/how-to/system-optimization/mi300x.html#disable-numa-auto-balancing"
        )


@functools.lru_cache
def check_numa():
    check_numa_custom_op()


__mds = {}


@torch_compile_guard()
def get_module_custom_op(md_name: str) -> None:
    if md_name not in __mds:
        if "AITER_JIT_DIR" in os.environ:
            __mds[md_name] = importlib.import_module(md_name)
        else:
            __mds[md_name] = importlib.import_module(f"{__package__}.{md_name}")
        logger.info(f"import [{md_name}] under {__mds[md_name].__file__}")


def _so_offload_archs(so_path):
    # parse the gfx targets embedded in a built module .so from its clang
    # offload-bundle entry ids (e.g. the 'gfx942' in '...amdhsa--gfx942').
    # the .so is mmap'd, not read whole, since CK modules can be hundreds of MB.
    # an empty set means host-only module, missing file, or unreadable.
    import mmap

    archs = set()
    try:
        with open(so_path, "rb") as f, mmap.mmap(
            f.fileno(), 0, access=mmap.ACCESS_READ
        ) as mm:
            for m in re.finditer(rb"amdhsa--(gfx[0-9a-z]+(?:-[0-9a-z]+)*)", mm):
                archs.add(m.group(1).decode())
    except (OSError, ValueError, OverflowError):
        pass
    return archs


_PYBIND11_ABI_KEY_RE = re.compile(rb"__pybind11_internals_v[0-9A-Za-z_]+__")


def _so_pybind11_abi_key(so_path):
    # the key of pybind11's cross-module type registry, as embedded in a built
    # .so. two extensions see the same registry only when this string matches
    # byte for byte; it encodes the pybind11 internals version plus the compiler
    # / stdlib / C++ ABI the module was built with. None means missing file or a
    # module built without pybind11.
    # find() first, then the regex: a plain scan over a several-hundred-MB CK
    # module would otherwise touch every page just to reach one short string.
    import mmap

    try:
        with open(so_path, "rb") as f, mmap.mmap(
            f.fileno(), 0, access=mmap.ACCESS_READ
        ) as mm:
            pos = mm.find(b"__pybind11_internals_v")
            if pos < 0:
                return None
            m = _PYBIND11_ABI_KEY_RE.match(mm, pos)
            return m.group(0).decode() if m else None
    except (OSError, ValueError, OverflowError):
        return None


@functools.lru_cache(maxsize=1024)
def _pybind11_abi_keys(md_name, so_path, core_so_path):
    # (module key, core key) when the two disagree, else None. lru_cached on the
    # paths, so each .so is read at most once per process and the healthy answer
    # costs one dict lookup. A module with no key at all (host-only, or built
    # without pybind11) counts as agreeing: there is nothing to mismatch.
    core_key = _so_pybind11_abi_key(core_so_path)
    mod_key = _so_pybind11_abi_key(so_path)
    if not core_key or not mod_key or core_key == mod_key:
        return None
    return (mod_key, core_key)


def _raise_on_pybind11_abi_split(md_name, so_path, core_so_path, has_tensor_arg):
    # aiter_tensor_t is registered exactly once, by module_aiter_core, and
    # develop=True ops hand one of those objects to a different .so. That
    # resolves only if both modules landed in the same pybind11 type registry,
    # i.e. share the key above. When they do not, pybind11 sees an unregistered
    # type and rejects the tensor arguments with a bare "incompatible function
    # arguments", naming neither cause nor cure -- which is what PR #4847 hit and
    # worked around by reverting a module to at::Tensor.
    #
    # The call is going to fail either way, so fail it here with the reason
    # attached instead. Gated on an argument actually being a tensor: a mismatch
    # only bites when an aiter_tensor_t has to cross, and a develop op called
    # with none would otherwise still work.
    keys = _pybind11_abi_keys(md_name, so_path, core_so_path)
    if keys is None:
        return True
    if not has_tensor_arg():
        return False
    mod_key, core_key = keys
    raise RuntimeError(
        f"[{md_name}] was built against a different pybind11 ABI than "
        f"module_aiter_core, so it cannot see the aiter_tensor_t registration "
        f"and every tensor argument would be rejected:\n"
        f"    {md_name}: {mod_key}\n"
        f"      ({so_path})\n"
        f"    module_aiter_core: {core_key}\n"
        f"      ({core_so_path})\n"
        f"The two .so files come from different build environments -- differing "
        f"pybind11 version, C++ ABI, or one built against torch and one not. "
        f"Rebuild both in one environment: AITER_REBUILD=1, or remove "
        f"{get_user_jit_dir()} and let them rebuild."
    )


def _missing_runtime_arch(md_name):
    # a prebuilt .so is a valid host extension on any GPU, so importing one
    # built for the wrong arch succeeds and only faults later at kernel launch.
    # return the running arch if the .so carries device code only for others.
    try:
        cur = get_gfx_runtime()
    except Exception:  # noqa: BLE001
        # running arch undetectable (e.g. no GPU) -> keep normal behaviour
        return None
    so_path = os.path.join(get_user_jit_dir(), f"{md_name}{JIT_LIB_EXT}")
    built = _so_offload_archs(so_path)
    return cur if built and cur not in built else None


def _needs_arch_rebuild(md_name):
    # force a JIT rebuild for the native arch if the .so does not have it.
    cur = _missing_runtime_arch(md_name)
    if cur is None:
        return False
    logger.warning(f"[{md_name}] prebuilt .so does not target the running arch {cur}")
    return True


@functools.lru_cache(maxsize=1)
def _unsupported_archs():
    # {module: {arch: reason}}, written by the prebuild in setup.py.
    try:
        with open(os.path.join(this_dir, UNSUPPORTED_ARCHS_NAME)) as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


_failed_jit_builds = {}


def _jit_build_module(md_name, *args, **kwargs):
    """Build a module on first use, or say clearly why it cannot be used.

    An arch that the prebuild found unsupported is rejected without compiling,
    unless AITER_REBUILD is set. A failed build is not repeated in this process.
    """
    reasons = {} if AITER_REBUILD else _unsupported_archs().get(md_name, {})
    if reasons:
        cur = get_gfx_runtime()
        # What gfx1250 lacks, gfx1250-strict lacks too.
        reason = reasons.get(cur) or reasons.get(base_gfx_arch(cur))
        if reason:
            so_path = os.path.join(get_user_jit_dir(), f"{md_name}{JIT_LIB_EXT}")
            built = ", ".join(sorted(_so_offload_archs(so_path))) or "none"
            raise RuntimeError(
                f"[aiter] {md_name} does not support {cur}: {reason} for this "
                f"arch (built for: {built}). Set AITER_REBUILD=1 to try to build it."
            ) from None
    if md_name in _failed_jit_builds:
        raise RuntimeError(_failed_jit_builds[md_name]) from None
    try:
        build_module(md_name, *args, **kwargs)
    except Exception as error:
        _failed_jit_builds[md_name] = f"{error} (not retried in this process)"
        raise
    # If another process held the build lock, build_module() only waited for it.
    # Its build may have failed, which leaves no .so or one without this arch.
    so_path = os.path.join(get_user_jit_dir(), f"{md_name}{JIT_LIB_EXT}")
    if not os.path.exists(so_path) or _missing_runtime_arch(md_name):
        _failed_jit_builds[md_name] = (
            f"[aiter] the JIT build of {md_name} failed in another process; "
            "see the log of that process"
        )
        raise RuntimeError(_failed_jit_builds[md_name]) from None


@functools.lru_cache(maxsize=1024)
def get_module(md_name):
    check_numa()
    if _needs_arch_rebuild(md_name):
        raise ModuleNotFoundError(md_name)
    get_module_custom_op(md_name)
    return __mds[md_name]


rebuilded_list = []


def clone_3rdparty(third_party: str) -> None:
    def MainFunc():
        if not os.path.exists(dir_path):
            import subprocess

            def check_git_version(required_major, required_minor):
                try:
                    output = subprocess.check_output(
                        ["git", "--version"], text=True
                    ).strip()
                    import re

                    m = re.search(r"(\d+)\.(\d+)", output)
                    if m:
                        major, minor = int(m.group(1)), int(m.group(2))
                        return (major > required_major) or (
                            major == required_major and minor >= required_minor
                        )
                except Exception as e:  # noqa: BLE001
                    logger.warning(f"Failed to check git version: {e}")
                return False

            logger.info(f"Cloning 3rdparty {third_party} to {dir_path}")
            # Check git version for --revision flag support (>=2.49)
            if not check_git_version(2, 49):
                logger.warning(
                    "Your git version does not support the --revision flag (requires >=2.49). Slow path is used for cloning 3rdparty."
                )
                subprocess.call(
                    [
                        "git",
                        "clone",
                        "-q",
                        third_party_info["url"],
                        dir_path,
                    ]
                )
                subprocess.call(
                    [
                        "git",
                        "-C",
                        dir_path,
                        "reset",
                        "-q",
                        "--hard",
                        third_party_info["commit"],
                    ]
                )
                subprocess.call(
                    [
                        "git",
                        "-C",
                        dir_path,
                        "submodule",
                        "update",
                        "-q",
                        "--init",
                        "--recursive",
                    ]
                )
            else:
                # Keep the detached-HEAD advice setting local to this clone.
                subprocess.call(
                    [
                        "git",
                        "-c",
                        "advice.detachedHead=false",
                        "clone",
                        "-q",
                        f"--revision={third_party_info['commit']}",
                        "--depth=1",
                        "--recurse-submodules",
                        third_party_info["url"],
                        dir_path,
                    ]
                )

    if third_party == "HipKittens":
        dir_path = HIP_KITTENS_DIR
        third_party_info = {
            "url": "https://github.com/HazyResearch/HipKittens.git",
            "commit": "d3cd9b31cb0ff611ff64b5701f57ccdeb7712f39",
        }
    elif third_party == "ComposableKernel":
        # TODO: ComposableKernel will be supported in the future
        pass

    if "third_party_info" in locals():
        lock_path = f"{bd_dir}/lock_3rdparty_clone_{third_party}"
        mp_lock(lockPath=lock_path, MainFunc=MainFunc)


def rm_module(md_name):
    path = os.path.join(get_user_jit_dir(), f"{md_name}{JIT_LIB_EXT}")
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except OSError as e:
        logger.warning(f"Failed to remove {path}: {e}")


def clear_build(md_name):
    path = os.path.join(bd_dir, md_name)
    if os.path.isdir(path):
        shutil.rmtree(path, ignore_errors=True)


def _build_archs_from_env(detect_gfx) -> list[str]:
    """Architectures this build targets, from GPU_ARCHS with a native fallback.

    Mirrors aiter/ops/opus/_arch.py: an unset, empty, blank or "native"
    GPU_ARCHS falls back to the detected arch and never raises.  Routing the
    value through build_targets._parse_gpu_archs_env instead would turn a
    Dockerfile's `ENV GPU_ARCHS=` into a RuntimeError on every JIT build.
    """
    gpu_archs_env = os.environ.get("GPU_ARCHS", "native").strip()
    explicit = [
        a.strip()
        for a in gpu_archs_env.split(";")
        if a.strip() and a.strip().lower() != "native"
    ]
    return explicit or [detect_gfx()]


def _targets_gfx1250(detect_gfx) -> bool:
    """True when any targeted arch is gfx1250 or gfx1250-strict."""
    return any(
        arch in ("gfx1250", "gfx1250-strict")
        for arch in _build_archs_from_env(detect_gfx)
    )


def _fp4x2_target(detect_gfx) -> bool:
    """True when any targeted arch has FP4, which gfx942 lacks."""
    return any(arch != "gfx942" for arch in _build_archs_from_env(detect_gfx))


def _cluster_launch_target(detect_gfx) -> bool:
    """True when any targeted arch wants -DAITER_ENABLE_CLUSTER_LAUNCH."""
    return _targets_gfx1250(detect_gfx)


def build_module(
    md_name,
    srcs,
    flags_extra_cc,
    flags_extra_hip,
    blob_gen_cmd,
    extra_include,
    extra_ldflags,
    verbose,
    is_python_module,
    is_standalone,
    torch_exclude,
    third_party,
    hipify=False,
    flags_extra_hip_per_source=None,
    build_after_wait=False,
):
    os.makedirs(bd_dir, exist_ok=True)
    lock_path = f"{bd_dir}/lock_{md_name}"
    startTS = time.perf_counter()
    target_name = f"{md_name}{JIT_LIB_EXT}" if not is_standalone else md_name

    for tp in third_party:
        clone_3rdparty(tp)

    def MainFunc():
        if AITER_REBUILD == 1:
            rm_module(md_name)
            clear_build(md_name)
        elif AITER_REBUILD >= 2:
            rm_module(md_name)
        op_dir = f"{bd_dir}/{md_name}"
        logger.info(
            f"[pid={os.getpid()} pname={multiprocessing.current_process().name}] "
            f"start build [{md_name}] under {op_dir}"
        )

        opbd_dir = f"{op_dir}/build"
        src_dir = f"{op_dir}/build/srcs"
        os.makedirs(src_dir, exist_ok=True)

        def raise_build_error(error):
            tag = f"\033[31mfailed jit build [{md_name}]\033[0m"
            logger.error(
                f"{tag}\u2193\u2193\u2193\u2193\u2193\u2193\u2193\u2193\u2193\u2193\n-->[History]: {{}}{tag}\u2191\u2191\u2191\u2191\u2191\u2191\u2191\u2191\u2191\u2191".format(
                    re.sub(
                        "error:",
                        "\033[31merror:\033[0m",
                        "-->".join(traceback.format_exception(*sys.exc_info())),
                        flags=re.IGNORECASE,
                    ),
                )
            )
            raise RuntimeError(
                f"[aiter] build [{md_name}] under {opbd_dir} failed !!!!!!"
            ) from error

        sources = rename_cpp_to_cu(srcs, src_dir, hipify)

        flags_cc = ["-O3", "-std=c++20", "-Wno-unknown-warning-option"]
        flags_hip = [
            "-DLEGACY_HIPBLAS_DIRECT",
            "-DUSE_PROF_API=1",
            "-D__HIP_PLATFORM_HCC__=1",
            "-D__HIP_PLATFORM_AMD__=1",
            "-U__HIP_NO_HALF_CONVERSIONS__",
            "-U__HIP_NO_HALF_OPERATORS__",
            # "-v --save-temps",
            "-Wno-unused-result",
            "-Wno-switch-bool",
            "-Wno-vla-cxx-extension",
            "-Wno-undefined-func-template",
            "-Wno-macro-redefined",
            "-Wno-missing-template-arg-list-after-template-kw",
            "-fgpu-flush-denormals-to-zero",
            f"-DDLLVM_MAIN_REVISION={check_LLVM_MAIN_REVISION()}",
        ]
        if not AITER_DISABLE_KERNARG_PRELOAD:
            flags_hip += ["-mllvm --amdgpu-kernarg-preload-count=32"]

        # Imitate https://github.com/ROCm/composable_kernel/blob/c8b6b64240e840a7decf76dfaa13c37da5294c4a/CMakeLists.txt#L190-L214
        hip_version = parse(get_hip_version().split()[-1].rstrip("-").replace("-", "+"))
        if hip_version <= Version("6.3.42132"):
            flags_hip += ["-mllvm --amdgpu-enable-max-ilp-scheduling-strategy=1"]
        if hip_version > Version("5.5.00000"):
            flags_hip += ["-mllvm --lsr-drop-solution=1"]
        if hip_version > Version("5.7.23302"):
            flags_hip += ["-fno-offload-uniform-block"]
        if hip_version > Version("6.1.40090"):
            flags_hip += ["-mllvm -enable-post-misched=0"]
        if hip_version > Version("6.2.41132"):
            flags_hip += [
                "-mllvm -amdgpu-early-inline-all=true",
                "-mllvm -amdgpu-function-calls=false",
            ]
        if hip_version > Version("6.2.41133"):
            flags_hip += ["-mllvm -amdgpu-coerce-illegal-types=1"]
        # Starting with ROCm 10.1 (HIP 7.16), LLVM won't inline across differing target features,
        # as in CK-tile's target("no-packed-fp32-ops") kentry. This flag restores the inlining.
        if hip_version >= Version("7.16"):
            flags_hip += ["-mllvm -ignore-tti-inline-compatible=true"]
        if _fp4x2_target(get_gfx) and int(os.getenv("AITER_FP4x2", "1")) > 0:
            flags_hip += ["-D__Float4_e2m1fn_x2"]
        # Cluster launch is a HOST-side API question (hipDrvLaunchKernelEx +
        # HIP_LAUNCH_CONFIG appear in ROCm 7.0), not a question about which GPU
        # this machine has -- so the arch test must accept a cross-compile for
        # gfx1250 the way the gfx1250 flags in optCompilerConfig.json already do.
        # get_gfx() alone reads the LAST entry of a multi-arch GPU_ARCHS, which
        # left "gfx1250;gfx942" building gfx1250 kernels whose cluster launch
        # path was compiled out (AiterAsmKernelFast then rejects them at launch).
        if _cluster_launch_target(get_gfx) and hip_version >= Version("7.0.0"):
            flags_hip += ["-DAITER_ENABLE_CLUSTER_LAUNCH"]
        # CK's CMakeLists forces the unified ck_tile framework off for any build that
        # targets gfx1250, which it does not support yet; the JIT bypasses that CMake.
        # It has to be a whole-TU define so the host and device passes agree.
        if _targets_gfx1250(get_gfx):
            flags_hip += ["-DUSE_NEW_UNIFIED_FRAMEWORK=0"]

        if not torch_exclude:
            import torch

            if hasattr(torch, "float4_e2m1fn_x2"):
                flags_hip += ["-DTORCH_Float4_e2m1fn_x2"]

        enable_ck = int(os.environ.get("ENABLE_CK", "1"))
        if not any("ENABLE_CK" in f for f in flags_extra_cc):
            flags_cc.append(f"-DENABLE_CK={enable_ck}")

        enable_rope_positions_int32 = int(
            os.environ.get("ENABLE_ROPE_POSITIONS_INT32", "0")
        )
        if not any("ENABLE_ROPE_POSITIONS_INT32" in f for f in flags_extra_cc):
            flags_cc.append(
                f"-DENABLE_ROPE_POSITIONS_INT32={enable_rope_positions_int32}"
            )
            flags_hip.append(
                f"-DENABLE_ROPE_POSITIONS_INT32={enable_rope_positions_int32}"
            )

        # ASM kernel debug instrumentation (host prints + post-launch sync) in
        # *.cu is compiled only when AITER_ASM_DEBUG=1, mirroring poc_kl's
        # `compile-dbg` / -DASM_DEBUG. Default builds stay free of debug code.
        if int(os.environ.get("AITER_ASM_DEBUG", "0")) != 0 and not any(
            "ASM_DEBUG" in f for f in flags_extra_hip
        ):
            flags_hip.append("-DASM_DEBUG")

        flags_cc += flags_extra_cc
        flags_hip += flags_extra_hip
        archs = validate_and_update_archs()
        # If GPU_ARCHS has gfx1250 but the GPU is gfx1250-strict, also build for gfx1250-strict.
        if "native" not in archs:
            try:
                runtime_arch = get_gfx_runtime()
            except Exception:  # noqa: BLE001 -- no GPU visible: keep GPU_ARCHS
                runtime_arch = None
            if (
                runtime_arch
                and runtime_arch not in archs
                and base_gfx_arch(runtime_arch) != runtime_arch
                and base_gfx_arch(runtime_arch) in archs
            ):
                archs = archs + [runtime_arch]
        flags_hip += [f"--offload-arch={arch}" for arch in archs]
        flags_hip = sorted(set(flags_hip))  # remove same flags
        flags_hip = [el for el in flags_hip if hip_flag_checker(el)]
        blob_dir = f"{op_dir}/blob"
        staged_blob_dir = None
        staged_token = None
        compiled_kids_snapshot = None
        seed_files = None
        if md_name == "module_deepgemm_opus":
            seed_files = [
                (
                    f"{bd_dir}/compiled_kids_opus.json",
                    "compiled_kids_opus.json",
                )
            ]
        try:
            sources, staged_blob_dir, staged_token = _stage_blob_sources(
                blob_gen_cmd,
                op_dir,
                src_dir,
                sources,
                hipify,
                seed_files=seed_files,
            )
            if staged_blob_dir is not None and md_name == "module_deepgemm_opus":
                compiled_kids_snapshot = snapshot_compiled_kids(
                    f"{staged_blob_dir}/compiled_kids_opus.json"
                )
                require_blob_generation(staged_blob_dir, staged_token)
        except Exception as error:  # noqa: BLE001
            raise_build_error(error)
        active_blob_dir = staged_blob_dir or blob_dir

        extra_include_paths = []

        _is_ckfree = not os.path.isdir(CK_3RDPARTY_DIR)
        if not _is_ckfree:
            extra_include_paths += [
                f"{CK_HELPER_DIR}",
                f"{CK_3RDPARTY_DIR}/include",
                f"{CK_3RDPARTY_DIR}/library/include",
            ]
        else:
            # When CK is not available, define AITER_CK_FREE for all modules
            # so headers use lightweight shims instead of ck_tile/core.hpp
            flags_cc.append("-DAITER_CK_FREE=1")

        if os.path.isdir(HIP_KITTENS_DIR):
            extra_include_paths += [
                f"{HIP_KITTENS_DIR}/include",
            ]

        extra_include_paths = [p for p in extra_include_paths if os.path.isdir(str(p))]

        if not hipify:
            _extra_inc = extra_include
            if _is_ckfree:
                _extra_inc = [p for p in extra_include if os.path.isdir(str(p))]
            extra_include_paths += [
                f"{AITER_CSRC_DIR}/include",
                active_blob_dir,
            ] + _extra_inc
            if not is_standalone and not torch_exclude:
                extra_include_paths += [f"{AITER_CSRC_DIR}/include/torch"]
        else:
            old_bd_include_dir = f"{op_dir}/build/include"
            extra_include_paths.append(old_bd_include_dir)
            os.makedirs(old_bd_include_dir, exist_ok=True)
            rename_cpp_to_cu(
                [f"{AITER_CSRC_DIR}/include"] + extra_include,
                old_bd_include_dir,
                hipify,
            )

            if not is_standalone and not torch_exclude:
                bd_include_dir = f"{op_dir}/build/include/torch"
                os.makedirs(bd_include_dir, exist_ok=True)
                rename_cpp_to_cu(
                    [f"{AITER_CSRC_DIR}/include/torch"],
                    bd_include_dir,
                    hipify,
                )

        try:

            def validate_generation():
                if staged_blob_dir is not None:
                    require_blob_generation(staged_blob_dir, staged_token)

            validate_generation()
            _jit_compile(
                md_name,
                sorted(set(sources)),
                extra_cflags=flags_cc,
                extra_cuda_cflags=flags_hip,
                extra_ldflags=extra_ldflags,
                extra_include_paths=extra_include_paths,
                build_directory=opbd_dir,
                verbose=verbose or AITER_LOG_MORE > 0,
                with_cuda=True,
                is_python_module=is_python_module,
                is_standalone=is_standalone,
                torch_exclude=torch_exclude,
                hipify=hipify,
                extra_cuda_cflags_per_source=flags_extra_hip_per_source,
                # We install a stable module name. Let Ninja check incremental
                # dependencies and retry failures, not the Python loader cache.
                use_versioner=False,
            )
            validate_generation()
            if is_python_module and not is_standalone:
                artifact_path = f"{get_user_jit_dir()}/{target_name}"
            else:
                artifact_path = f"{AITER_ROOT_DIR}/op_tests/cpp/mha/{target_name}"
            installed_identity = atomic_copy(
                f"{opbd_dir}/{target_name}",
                artifact_path,
                validate=validate_generation,
            )
        except Exception as error:  # noqa: BLE001
            raise_build_error(error)

        if staged_blob_dir is not None:
            if md_name == "module_deepgemm_opus":
                try:
                    publish_compiled_kids(
                        compiled_kids_snapshot,
                        f"{bd_dir}/compiled_kids_opus.json",
                        artifact_path,
                        installed_identity,
                    )
                except Exception:
                    # A stale receipt cannot validate the newly installed .so.
                    # Do not make a successful build fail because of metadata.
                    logger.warning(
                        "JIT build [%s] succeeded, but publishing its compiled-kid "
                        "metadata failed; the tuner will revalidate by rebuilding",
                        md_name,
                        exc_info=AITER_LOG_MORE > 0,
                    )
            try:
                publish_blob_sources(
                    staged_blob_dir, blob_dir, expected_token=staged_token
                )
            except Exception:
                logger.warning(
                    "JIT build [%s] succeeded, but publishing its generated-source "
                    "cache failed; keeping the installed artifact",
                    md_name,
                    exc_info=AITER_LOG_MORE > 0,
                )

    def FinalFunc():
        logger.info(
            f"[pid={os.getpid()} pname={multiprocessing.current_process().name}] "
            f"\033[32mfinish build [{md_name}], cost {time.perf_counter() - startTS:.1f}s \033[0m"
        )

    mp_lock(
        lockPath=lock_path,
        MainFunc=MainFunc,
        FinalFunc=FinalFunc,
        build_after_wait=build_after_wait,
    )


# What the config of a module built from CK sources or CK generators refers to.
# csrc/include/ck_tile and ck_tile_shim.h do not count: they are AITER headers.
_CK_SOURCE_RE = re.compile(r"CK_DIR|/py_itfs_ck/|/ck_\w*gemm|/cktile_")


@functools.lru_cache(maxsize=1)
def _ck_modules() -> frozenset[str]:
    """Modules whose kernels come from CK.

    _get_ck_exclude_modules() also lists AITER and OPUS modules that only use the
    shim headers or have a generator. gfx1250 needs those, so leave them out.
    """
    with open(os.path.join(this_dir, "optCompilerConfig.json")) as f:
        config = json.load(f)
    return frozenset(
        m
        for m in _get_ck_exclude_modules()
        if _CK_SOURCE_RE.search(json.dumps(config.get(m)))
    )


def _ck_archs(archs) -> list[str]:
    """The archs to build CK modules for: all but the gfx1250 family."""
    return [a for a in archs if not is_gfx1250_family(a.split(":")[0])]


@functools.lru_cache(maxsize=1024)
def _reject_ck_on_gfx1250(md_name: str) -> None:
    """Raise if md_name is a CK module and the running GPU is gfx1250.

    CK is not supported there, so do not load the module or start a JIT build.
    """
    if md_name not in _ck_modules():
        return
    try:
        cur = get_gfx_runtime()
    except Exception:  # noqa: BLE001 -- no GPU: keep the normal behaviour
        return
    if is_gfx1250_family(cur):
        raise RuntimeError(
            f"[aiter] {md_name} is a CK module, and CK is not supported on {cur}. "
            "Use the FlyDSL, Triton, OPUS or ASM version of this op."
        )


@contextlib.contextmanager
def _ck_build_archs(md_name: str):
    """Leave gfx1250 out of GPU_ARCHS while a CK module is built."""
    before = os.environ.get("GPU_ARCHS", "native")
    archs = [a.strip() for a in before.split(";") if a.strip()]
    kept = _ck_archs(archs)
    if md_name not in _ck_modules() or not kept or kept == archs:
        yield
        return
    os.environ["GPU_ARCHS"] = ";".join(kept)
    clear_build_arch_cache()
    try:
        yield
    finally:
        os.environ["GPU_ARCHS"] = before
        clear_build_arch_cache()


def _get_ck_exclude_modules():
    """Return set of module names that require CK and should be excluded in CK-free builds.

    Combines two detection methods:
    1. Config pattern matching -- modules whose optCompilerConfig.json entry references
       CK_DIR, py_itfs_ck, gen_instances, or generate.py
    2. Hardcoded list -- modules with deep ck_tile:: source-level dependencies that
       aren't caught by config pattern matching

    V3 ASM modules are exempted because they build with shim headers only.
    """
    cfg_path = os.path.join(this_dir, "optCompilerConfig.json")
    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            config_data = json.load(f)
    except Exception:  # noqa: BLE001
        config_data = {}

    # Pattern-matched CK modules
    ck_patterns = ["CK_DIR", "py_itfs_ck", "gen_instances", "generate.py"]
    ck_modules = set()
    for mod_name, mod_cfg in config_data.items():
        mod_str = json.dumps(mod_cfg)
        if any(p in mod_str for p in ck_patterns):
            ck_modules.add(mod_name)

    # V3 ASM modules can build with shim headers -- exempt them
    v3_flags = ["FAV3_ON", "ONLY_FAV3"]
    for mod_name, mod_cfg in config_data.items():
        flags_str = json.dumps(mod_cfg.get("flags_extra_cc", []))
        if any(f in flags_str for f in v3_flags):
            ck_modules.discard(mod_name)

    # Modules with deep ck_tile:: source-level deps not caught by config patterns
    ck_modules |= {
        "module_activation",
        "module_cache",
        "module_fused_qk_norm_mrope_cache_quant_shuffle",
        "module_fused_qk_norm_rope_cache_quant_shuffle",
        "module_inverse_rope_group_quant",
        "module_mla_metadata",
        "module_mla_reduce",
        "module_moe_asm",
        "module_pa_metadata",
        "module_ps_metadata",
        "module_quant",
        "module_rmsnorm_quant",
        "module_rope_1c_uncached_fwd",
        "module_rope_1c_uncached_bwd",
        "module_rope_2c_uncached_fwd",
        "module_rope_2c_uncached_bwd",
        "module_rope_1c_cached_fwd",
        "module_rope_1c_cached_bwd",
        "module_rope_2c_cached_fwd",
        "module_rope_2c_cached_bwd",
        "module_rope_1c_thd_fwd",
        "module_rope_1c_thd_bwd",
        "module_rope_1c_2d_fwd",
        "module_rope_1c_2d_bwd",
        "module_rope_1c_cached_positions_fwd",
        "module_rope_2c_cached_positions_fwd",
        "module_rope_1c_cached_positions_offsets_fwd",
        "module_rope_2c_cached_positions_offsets_fwd",
        "module_sample",
        "module_topk_plain",
    }

    return ck_modules


def get_args_of_build(ops_name: str, exclude=None):
    if exclude is None:
        exclude = []
    d_opt_build_args = {
        "srcs": [],
        "md_name": "",
        "flags_extra_cc": [],
        "flags_extra_hip": [],
        "extra_ldflags": None,
        "extra_include": [],
        "verbose": False,
        "is_python_module": True,
        "is_standalone": False,
        "torch_exclude": False,
        "hip_clang_path": None,
        "blob_gen_cmd": "",
        "third_party": [],
        # Optional per-source HIP flags. Maps a source path or fnmatch
        # glob (e.g. "*_device.cu") to a list of additional flags that
        # ninja will append to that single TU's $cuda_post_cflags. Used
        # by opus_gemm to apply -D__HIPCC_RTC__ to kernel-only TUs while
        # leaving dispatcher / pybind TUs untouched.
        "flags_extra_hip_per_source": {},
    }

    def convert(d_ops: dict):
        for k, val in d_ops.items():
            # `flags_extra_hip_per_source` is a dict-valued field
            # whose string elements are plain compile flags (no env-var
            # interpolation, no `eval`). Pass it through unchanged.
            if k == "flags_extra_hip_per_source":
                continue
            if isinstance(val, list):
                for idx, el in enumerate(val):
                    if isinstance(el, str):
                        if "torch" in el:
                            # Bound solely for the eval() below: these config
                            # strings can reference torch (e.g.
                            # torch.utils.cmake_prefix_path). Static analysis
                            # cannot see that use, hence the noqa.
                            import torch  # noqa: F401
                        val[idx] = eval(el)
                d_ops[k] = val
            elif isinstance(val, str):
                d_ops[k] = eval(val)
            else:
                pass

        # Use a fresh copy so keys from previous modules don't leak
        result = dict(d_opt_build_args)
        result.update(d_ops)
        return result

    with open(this_dir + "/optCompilerConfig.json", "r") as file:
        data = json.load(file)
        if isinstance(data, dict):
            # parse all ops, return list
            if ops_name == "all":
                # Auto-exclude CK-dependent modules in CK-free builds
                if not os.path.isdir(CK_3RDPARTY_DIR):
                    ck_excludes = _get_ck_exclude_modules()
                    exclude = list(set(exclude) | ck_excludes)
                    logger.info(
                        f"[CK-free] Auto-excluding {len(ck_excludes)} CK-dependent modules"
                    )
                all_ops_list = []
                d_all_ops = {
                    "flags_extra_cc": [],
                    "flags_extra_hip": [],
                    "extra_include": [],
                    "blob_gen_cmd": [],
                }
                # traverse opts
                for op_name, d_ops in data.items():
                    # Cannot contain tune ops
                    if op_name.endswith("tune"):
                        continue
                    # exclude
                    if op_name in exclude:
                        continue
                    single_ops = convert(d_ops)
                    # exclude experimental ops if AITER_ENABLE_EXPERIMENTAL is not set
                    if not is_experimental_enabled() and single_ops.get(
                        "is_experimental", False
                    ):
                        continue
                    d_single_ops = {
                        "md_name": op_name,
                        "srcs": single_ops["srcs"],
                        "flags_extra_cc": single_ops["flags_extra_cc"],
                        "flags_extra_hip": single_ops["flags_extra_hip"],
                        "flags_extra_hip_per_source": single_ops[
                            "flags_extra_hip_per_source"
                        ],
                        "extra_ldflags": single_ops["extra_ldflags"],
                        "extra_include": single_ops["extra_include"],
                        "blob_gen_cmd": single_ops["blob_gen_cmd"],
                        "third_party": single_ops["third_party"],
                        "torch_exclude": single_ops["torch_exclude"],
                    }
                    for (  # noqa: PLC0206  loop mutates d_all_ops[k] by key while reading single_ops[k]; .items() does not help
                        k
                    ) in d_all_ops:
                        if isinstance(single_ops[k], list):
                            d_all_ops[k] += single_ops[k]
                        elif isinstance(single_ops[k], str) and single_ops[k] != "":
                            d_all_ops[k].append(single_ops[k])
                    all_ops_list.append(d_single_ops)

                return all_ops_list, d_all_ops
            # no find opt_name in json.
            elif data.get(ops_name) is None:
                logger.warning(
                    "Not found this operator ("
                    + ops_name
                    + ") in 'optCompilerConfig.json'. "
                )
                return d_opt_build_args
            # parser single opt
            else:
                compile_ops_ = data.get(ops_name)
                return convert(compile_ops_)
        else:
            logger.warning(
                "ERROR: pls use dict_format to write 'optCompilerConfig.json'! "
            )


def _is_union(origin):
    """Check for both typing.Union (Optional[X]) and types.UnionType (X | None)."""
    return origin is typing.Union or origin is types.UnionType


# Per-parameter conversion kinds, resolved once per op from the type hints (see
# _ensure_loaded) so the per-call loop is an int compare instead of a fresh
# typing.get_origin/get_args round trip. _ARG_SCALAR covers int/float/anything
# else: with c_func.argtypes declared, ctypes converts the raw Python value.
(
    _ARG_TENSOR,
    _ARG_OPT_TENSOR,
    _ARG_OPT_INT,
    _ARG_OPT_STR,
    _ARG_STR,
    _ARG_BOOL,
    _ARG_SCALAR,
) = range(7)


def build_ctypes_module(md_name: str) -> str:
    so_path = os.path.join(get_user_jit_dir(), f"{md_name}{JIT_LIB_EXT}")
    if not os.path.exists(so_path) or _needs_arch_rebuild(md_name):
        d_args = get_args_of_build(md_name)
        d_args["torch_exclude"] = True
        _jit_build_module(
            md_name,
            d_args["srcs"],
            d_args["flags_extra_cc"],
            d_args["flags_extra_hip"],
            d_args["blob_gen_cmd"],
            d_args["extra_include"],
            d_args["extra_ldflags"],
            d_args["verbose"],
            d_args["is_python_module"],
            d_args["is_standalone"],
            d_args["torch_exclude"],
            d_args.get("third_party", []),
            flags_extra_hip_per_source=d_args.get("flags_extra_hip_per_source", {}),
        )
    return so_path


def _ctypes_call(func, fc_name, md_name):
    """Build a ctypes-based caller for a torch-free .so module.

    Type-hint to C ABI mapping
    -------------------------------------------------------
    Python annotation     | ctypes type          | C type
    ----------------------|----------------------|---------
    Tensor                | POINTER(aiter_tensor_t) | aiter_tensor_t*
    Optional[Tensor]      | POINTER(aiter_tensor_t) | aiter_tensor_t* (NULL if None)
    int                   | c_int64              | int64_t
    Optional[int]         | c_int64              | int64_t (-1 if None)
    str                   | c_char_p             | char* (.encode())
    Optional[str]         | c_char_p             | char* (NULL if None)
    bool                  | c_int                | int   (0 / 1)
    float                 | c_float              | float
    (other)               | c_void_p             | void*
    (auto-appended)       | c_void_p             | hipStream_t
    -------------------------------------------------------
    """
    import ctypes
    import inspect

    import torch

    from ..utility.dtypes import aiter_tensor_t, torch_to_aiter

    _cache = {}
    _arg_checked = False
    _sig = inspect.signature(func)
    _hints = typing.get_type_hints(func)

    def _ensure_loaded():
        if _cache:
            return
        so_path = build_ctypes_module(md_name)
        lib = ctypes.CDLL(so_path)
        c_func = getattr(lib, fc_name)

        def _opt_sym(name, argtypes=(), restype=None):
            fn = getattr(lib, name, None)
            if fn is not None:
                fn.argtypes = list(argtypes)
                fn.restype = restype
            return fn

        abi_fn = _opt_sym("aiter_ctypes_abi_version", restype=ctypes.c_int)
        ctypes_abi_version = abi_fn() if abi_fn else 1
        ctypes_status_mode = ctypes_abi_version >= 2
        err_getter = _opt_sym("aiter_get_last_error", restype=ctypes.c_char_p)
        err_clear = _opt_sym("aiter_clear_last_error")

        ret_hint = _hints.get("return")
        ctypes_data_return = ctypes_status_mode and ret_hint is int

        if ctypes_status_mode or ret_hint is int:
            c_func.restype = ctypes.c_int
        elif ret_hint is float:
            c_func.restype = ctypes.c_float
        else:
            c_func.restype = None

        # `argtypes` and `kinds` are produced by the SAME pass over the type
        # hints, so the ctypes type a parameter is declared as and the branch
        # caller() takes for it can never drift apart. Hints are static, so this
        # runs once per op instead of on every call.
        argtypes = []
        kinds = []
        has_tensor = False
        for pname in _sig.parameters:
            hint = _hints.get(pname)
            origin = typing.get_origin(hint)
            type_args = typing.get_args(hint)
            if hint is torch.Tensor:
                argtypes.append(ctypes.POINTER(aiter_tensor_t))
                kinds.append(_ARG_TENSOR)
                has_tensor = True
            elif _is_union(origin) and torch.Tensor in type_args:
                argtypes.append(ctypes.POINTER(aiter_tensor_t))
                kinds.append(_ARG_OPT_TENSOR)
                has_tensor = True
            elif _is_union(origin) and int in type_args:
                argtypes.append(ctypes.c_int64)
                kinds.append(_ARG_OPT_INT)
            elif _is_union(origin) and str in type_args:
                argtypes.append(ctypes.c_char_p)
                kinds.append(_ARG_OPT_STR)
            elif hint is str:
                argtypes.append(ctypes.c_char_p)
                kinds.append(_ARG_STR)
            elif hint is bool:
                argtypes.append(ctypes.c_int)
                kinds.append(_ARG_BOOL)
            elif hint is int:
                argtypes.append(ctypes.c_int64)
                kinds.append(_ARG_SCALAR)
            elif hint is float:
                argtypes.append(ctypes.c_float)
                kinds.append(_ARG_SCALAR)
            else:
                argtypes.append(ctypes.c_void_p)
                kinds.append(_ARG_SCALAR)
        # hipStream_t: the caller always appends the current stream to the args, so the
        # argtypes must always declare it -- otherwise ctypes takes the variadic path
        # (ffi_prep_cif_var) for torch-free modules whose params are all non-tensor, which
        # fails on stricter libffi builds.
        argtypes.append(ctypes.c_void_p)  # hipStream_t
        c_func.argtypes = argtypes

        # Positional fast path in caller(): with no *args/**kwargs/keyword-only
        # parameters, the values are already in parameter order, so inspect's
        # binding machinery has nothing to figure out. Anything else (kwargs,
        # too few args) falls back to _sig.bind so error messages and binding
        # semantics stay exactly as they were.
        params = list(_sig.parameters.values())
        fast_ok = all(p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD for p in params)
        empty = inspect.Parameter.empty

        _cache["lib"] = lib
        _cache["c_func"] = c_func
        _cache["err_getter"] = err_getter
        _cache["err_clear"] = err_clear
        _cache["ctypes_status_mode"] = ctypes_status_mode
        _cache["ctypes_data_return"] = ctypes_data_return
        _cache["has_tensor"] = has_tensor
        _cache["kinds"] = tuple(kinds)
        _cache["names"] = tuple(_sig.parameters)
        _cache["defaults"] = tuple(
            None if p.default is empty else p.default for p in params
        )
        _cache["n_params"] = len(params)
        _cache["n_required"] = sum(1 for p in params if p.default is empty)
        _cache["fast_ok"] = fast_ok
        # A NULL aiter_tensor_t* carries no state, so one instance is reused for
        # every omitted Optional[Tensor] instead of allocating per call.
        _cache["null_tensor"] = ctypes.POINTER(aiter_tensor_t)()

    def _check_args_before_convert(bound_args, hints):
        for pname, value in bound_args.items():
            hint = hints.get(pname)
            origin = typing.get_origin(hint)
            type_args = typing.get_args(hint)

            if hint is torch.Tensor:
                if not isinstance(value, torch.Tensor):
                    raise TypeError(
                        f"{fc_name}: '{pname}' expects torch.Tensor, "
                        f"got {type(value).__name__}"
                    )
            elif _is_union(origin) and torch.Tensor in type_args:
                if value is not None and not isinstance(value, torch.Tensor):
                    raise TypeError(
                        f"{fc_name}: '{pname}' expects Optional[torch.Tensor], "
                        f"got {type(value).__name__}"
                    )
            elif _is_union(origin) and int in type_args:
                if value is not None and not isinstance(value, int):
                    raise TypeError(
                        f"{fc_name}: '{pname}' expects Optional[int], "
                        f"got {type(value).__name__}"
                    )
            elif _is_union(origin) and str in type_args:
                if value is not None and not isinstance(value, str):
                    raise TypeError(
                        f"{fc_name}: '{pname}' expects Optional[str], "
                        f"got {type(value).__name__}"
                    )
            elif hint is str:
                if not isinstance(value, str):
                    raise TypeError(
                        f"{fc_name}: '{pname}' expects str, got {type(value).__name__}"
                    )
            elif hint is bool:
                if not isinstance(value, (bool, int)):
                    raise TypeError(
                        f"{fc_name}: '{pname}' expects bool, got {type(value).__name__}"
                    )
            elif hint is int:
                if not isinstance(value, int):
                    raise TypeError(
                        f"{fc_name}: '{pname}' expects int, got {type(value).__name__}"
                    )
            elif hint is float and not isinstance(value, (float, int)):
                raise TypeError(
                    f"{fc_name}: '{pname}' expects float, "
                    f"got {type(value).__name__}"
                )

    def caller(*args, **kwargs):
        nonlocal _arg_checked
        _ensure_loaded()
        c_func = _cache["c_func"]
        err_getter = _cache.get("err_getter")
        err_clear = _cache.get("err_clear")
        ctypes_status_mode = _cache.get("ctypes_status_mode", False)
        ctypes_data_return = _cache.get("ctypes_data_return", False)

        if AITER_LOG_MORE == 2:
            from ..test_common import log_args

            log_args(func, *args, **kwargs)

        kinds = _cache["kinds"]
        n_params = _cache["n_params"]
        n_args = len(args)
        if (
            _cache["fast_ok"]
            and not kwargs
            and _cache["n_required"] <= n_args <= n_params
        ):
            # Already in parameter order; only the omitted tail needs defaults.
            defaults = _cache["defaults"]
            values = args if n_args == n_params else args + defaults[n_args:]
        else:
            # kwargs, a missing required arg, or an exotic signature -- let
            # inspect do the binding (and raise the usual TypeError).
            bound = _sig.bind(*args, **kwargs)
            bound.apply_defaults()
            values = tuple(bound.arguments.values())

        if not _arg_checked:
            _check_args_before_convert(dict(zip(_cache["names"], values)), _hints)
            _arg_checked = True

        c_args = []
        aiter_refs = []
        tensor_device = None
        add_arg = c_args.append
        keep_alive = aiter_refs.append

        null_tensor = _cache["null_tensor"]

        for kind, value in zip(kinds, values):
            if kind == _ARG_SCALAR:
                # int / float / anything else: c_func.argtypes drives the
                # conversion, so the raw Python value goes straight through.
                add_arg(value)
            elif kind == _ARG_TENSOR:
                if tensor_device is None:
                    tensor_device = value.get_device()
                at = torch_to_aiter(value)
                keep_alive(at)
                add_arg(ctypes.byref(at))
            elif kind == _ARG_OPT_TENSOR:
                if value is not None:
                    if tensor_device is None:
                        tensor_device = value.get_device()
                    at = torch_to_aiter(value)
                    keep_alive(at)
                    add_arg(ctypes.byref(at))
                else:
                    add_arg(null_tensor)
            elif kind == _ARG_OPT_INT:
                add_arg(value if value is not None else -1)
            elif kind == _ARG_OPT_STR:
                add_arg(value.encode() if value is not None else None)
            elif kind == _ARG_STR:
                add_arg(value.encode())
            else:  # _ARG_BOOL
                add_arg(1 if value else 0)

        # The same stream/device getters as the develop pybind path (no Python
        # Stream object per call), read per call so an AOT dry run can swap
        # them; the first tensor's device still selects the stream.
        _, _, raw_stream, current_device = (
            _pybind_develop_hooks_cache or _pybind_develop_hooks()
        )
        if tensor_device is None:
            tensor_device = current_device()
        c_args.append(ctypes.c_void_p(raw_stream(tensor_device)))
        if err_clear is not None:
            err_clear()
        ret = c_func(*c_args)

        err_msg = None
        if ctypes_status_mode and not ctypes_data_return and ret != 0:
            err_msg = f"ctypes status={ret}"
        if err_getter is not None:
            raw = err_getter()
            if raw:
                err_msg = raw.decode(errors="replace")
        if err_msg is not None:
            if err_clear is not None:
                err_clear()
            raise RuntimeError(f"{fc_name} failed: {err_msg}")

        if ctypes_data_return:
            return ret
        if ctypes_status_mode:
            return None
        return ret

    return caller


_pybind_develop_hooks_cache = None


def _pybind_develop_hooks():
    """Everything the develop=True pybind path needs, resolved once.

    All four are per-call on that path -- the converter runs once per tensor
    argument -- and importing them inside the wrapper meant a sys.modules round
    trip each time for names that never change. aiter.utility.dtypes imports back
    into this module, so binding them at import time is not an option either.
    """
    global _pybind_develop_hooks_cache
    if _pybind_develop_hooks_cache is None:
        import torch

        from ..utility.dtypes import torch_to_aiter_pybind

        # Hands back the same handle as current_stream().cuda_stream without
        # building the Python Stream object to carry it. Private, so fall back to
        # the public spelling rather than assume a torch version floor.
        raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
        if raw_stream is None:

            def raw_stream(device_index):
                return torch.cuda.current_stream(device_index).cuda_stream

        _pybind_develop_hooks_cache = (
            torch_to_aiter_pybind,
            torch.Tensor,
            raw_stream,
            torch.cuda.current_device,
        )
    return _pybind_develop_hooks_cache


def _develop_device(args, kwargs, tensor_cls):
    """Device of the first GPU tensor argument (list elements included), or -1.

    develop=True C++ entries must guard to that device; the op gets that
    device's current stream, as a torch op on those tensors would.
    """
    for a in (*args, *kwargs.values()) if kwargs else args:
        if isinstance(a, tensor_cls):
            device = a.get_device()
            if device >= 0:
                return device
        elif isinstance(a, (list, tuple)):
            for x in a:
                if isinstance(x, tensor_cls):
                    device = x.get_device()
                    if device >= 0:
                        return device
    return -1


def _develop_arg(a, convert, tensor_cls):
    """`a` as a develop=True pybind op takes it: a tensor converted, and so is
    every tensor of a list (a std::vector<aiter_tensor_t> argument)."""
    if isinstance(a, tensor_cls):
        return convert(a)
    if isinstance(a, (list, tuple)) and any(isinstance(x, tensor_cls) for x in a):
        return [convert(x) if isinstance(x, tensor_cls) else x for x in a]
    return a


def compile_ops(
    _md_name: str,
    fc_name: str | None = None,
    gen_func: Callable[..., dict[str, Any]] | None = None,
    gen_fake: Callable[..., Any] | None = None,
    ffi_type: str = "pybind",
    develop: bool = False,
    mutates_args: list[str] | str = "unknown",
    direct_eager: bool = False,
):
    def decorator(func):
        loadName = fc_name if fc_name is not None else func.__name__

        if ffi_type == "ctypes":
            ctypes_caller = _ctypes_call(func, loadName, _md_name)

            @functools.wraps(func)
            def ctypes_wrapper(*args, **kwargs):
                return ctypes_caller(*args, **kwargs)

            @torch_compile_guard(
                device="cuda",
                calling_func_=func,
                mutates_args=mutates_args,
                direct_eager=direct_eager,
            )
            def ctypes_custom_wrapper(*args, **kwargs):
                return ctypes_wrapper(*args, **kwargs)

            return ctypes_custom_wrapper

        elif ffi_type == "pybind":
            func.arg_checked = False
            cacheable = direct_eager and gen_func is None
            bound = None

            @functools.wraps(func)
            def wrapper(*args, custom_build_args=None, **kwargs):
                nonlocal bound
                if (
                    bound is not None
                    and custom_build_args is None
                    and not AITER_REBUILD
                    and AITER_LOG_MORE != 2
                    and __mds.get(_md_name) is bound[0]
                    and (not develop or __mds.get("module_aiter_core") is bound[2])
                ):
                    if not develop:
                        return bound[1](*args, **kwargs)
                    (
                        _mod,
                        op,
                        _core,
                        set_stream,
                        convert,
                        tensor_cls,
                        raw_stream,
                    ) = bound
                    device = _develop_device(args, kwargs, tensor_cls)
                    args = [
                        (
                            convert(a)
                            if type(a) is tensor_cls or isinstance(a, tensor_cls)
                            else (
                                _develop_arg(a, convert, tensor_cls)
                                if isinstance(a, (list, tuple))
                                else a
                            )
                        )
                        for a in args
                    ]
                    if kwargs:
                        kwargs = {
                            k: _develop_arg(v, convert, tensor_cls)
                            for k, v in kwargs.items()
                        }
                    set_stream(raw_stream(device))
                    return op(*args, **kwargs)
                else:
                    _reject_ck_on_gfx1250(_md_name)
                    if custom_build_args is None:
                        custom_build_args = {}
                    md_name = _md_name
                    try:
                        module = None
                        if gen_func is not None:
                            custom_build_args.update(gen_func(*args, **kwargs))
                        elif AITER_REBUILD and md_name not in rebuilded_list:
                            rebuilded_list.append(md_name)
                            raise ModuleNotFoundError("start rebuild")
                        if module is None:
                            md = custom_build_args.get("md_name", md_name)
                            module = get_module(md)
                    except ModuleNotFoundError:
                        with _ck_build_archs(_md_name):
                            if gen_func is not None:
                                custom_build_args.update(gen_func(*args, **kwargs))
                            d_args = get_args_of_build(md_name)
                        d_args.update(custom_build_args)

                        md_name = custom_build_args.get("md_name", md_name)

                        srcs = d_args["srcs"]
                        flags_extra_cc = d_args["flags_extra_cc"]
                        flags_extra_hip = d_args["flags_extra_hip"]
                        blob_gen_cmd = d_args["blob_gen_cmd"]
                        extra_include = d_args["extra_include"]
                        extra_ldflags = d_args["extra_ldflags"]
                        verbose = d_args["verbose"]
                        is_python_module = d_args["is_python_module"]
                        is_standalone = d_args["is_standalone"]
                        torch_exclude = d_args["torch_exclude"]
                        hipify = d_args.get("hipify", False)
                        hip_clang_path = d_args.get("hip_clang_path", None)
                        third_party = d_args.get("third_party", [])
                        prev_hip_clang_path = None
                        if hip_clang_path is not None and os.path.exists(
                            hip_clang_path
                        ):
                            prev_hip_clang_path = os.environ.get("HIP_CLANG_PATH", None)
                            os.environ["HIP_CLANG_PATH"] = hip_clang_path

                        flags_extra_hip_per_source = d_args.get(
                            "flags_extra_hip_per_source", {}
                        )
                        build = _jit_build_module if is_python_module else build_module
                        with _ck_build_archs(_md_name):
                            build(
                                md_name,
                                srcs,
                                flags_extra_cc,
                                flags_extra_hip,
                                blob_gen_cmd,
                                extra_include,
                                extra_ldflags,
                                verbose,
                                is_python_module,
                                is_standalone,
                                torch_exclude,
                                third_party,
                                hipify,
                                flags_extra_hip_per_source=flags_extra_hip_per_source,
                            )

                        if hip_clang_path is not None:
                            if prev_hip_clang_path is not None:
                                os.environ["HIP_CLANG_PATH"] = prev_hip_clang_path
                            else:
                                os.environ.pop("HIP_CLANG_PATH", None)

                        if is_python_module:
                            module = get_module(md_name)
                        if md_name not in __mds:
                            __mds[md_name] = module

                    if isinstance(module, types.ModuleType):
                        op = getattr(module, loadName)
                    else:
                        return None

                def check_args():
                    import inspect
                    import re

                    import torch

                    enum_types = ["ActivationType", "QuantType", "MlaVersion"]

                    if not op.__doc__.startswith("Members:"):
                        doc_str = op.__doc__.split("\n")[0]
                        doc_str = re.sub(r"<(.*?)\:.*?>", r"\g<1>", doc_str)
                        doc_str = doc_str.replace("list[", "List[")
                        doc_str = doc_str.replace("tuple[", "Tuple[")
                        doc_str = doc_str.replace("collections.abc.Sequence[", "List[")
                        doc_str = doc_str.replace("typing.SupportsInt", "int")
                        doc_str = doc_str.replace("typing.SupportsFloat", "float")
                        doc_str = re.sub(r"\s*\|\s*typing\.SupportsIndex", "", doc_str)
                        pattern = r"([\w\.]+(?:\[[^\]]+\])?)\s*\|\s*None"
                        doc_str = re.sub(pattern, r"Optional[\1]", doc_str)
                        for el in enum_types:
                            doc_str = re.sub(
                                f" (module_)?aiter.*{el} ", f" {el} ", doc_str
                            )
                        doc_str = re.sub(
                            r"(?:[\w.]+\.)?aiter_tensor_t",
                            "aiter_tensor_t",
                            doc_str,
                        )
                        try:
                            aiter_tensor_t = get_module(
                                "module_aiter_core"
                            ).aiter_tensor_t
                        except (
                            Exception  # noqa: BLE001  blanket catch is intentional here
                        ):
                            aiter_tensor_t = object
                        # Every name the doc_str rewriting above can emit has to
                        # be bound here. `from aiter import *` in the exec below
                        # is not a reliable source: it only ever supplied these
                        # by accident, via submodules that happened to do
                        # `from typing import ...` at module scope.
                        namespace = {
                            "List": list,
                            "Tuple": tuple,
                            "Optional": Optional,
                            "torch": torch,
                            "typing": typing,
                            "aiter_tensor_t": aiter_tensor_t,
                        }

                        exec(  # noqa: S102
                            f"from aiter import*\ndef {doc_str}: pass",
                            namespace,
                        )
                        foo = namespace[doc_str.split("(")[0]]
                        sig = inspect.signature(foo)
                        func.__signature__ = sig
                        ann = {k: v.annotation for k, v in sig.parameters.items()}
                        ann["return"] = sig.return_annotation
                        _tensor_types = (torch.Tensor,)
                        if aiter_tensor_t is not object:
                            _tensor_types = (torch.Tensor, aiter_tensor_t)

                        def _is_tensor_like(obj):
                            return isinstance(obj, _tensor_types)

                        def _is_tensor_type(tp):
                            return tp is torch.Tensor or (
                                aiter_tensor_t is not object and tp is aiter_tensor_t
                            )

                        callargs = inspect.getcallargs(func, *args, **kwargs)
                        for el, arg in callargs.items():
                            expected_type = ann[el]
                            got_type = type(arg)
                            origin = typing.get_origin(expected_type)
                            sub_t = typing.get_args(expected_type)

                            if origin is None:
                                if _is_tensor_type(expected_type) and _is_tensor_like(
                                    arg
                                ):
                                    pass
                                elif not isinstance(arg, expected_type) and not (
                                    any(el in str(expected_type) for el in enum_types)
                                    and isinstance(arg, int)
                                ):
                                    raise TypeError(
                                        f"{loadName}: {el} needs to be {expected_type} but got {got_type}"
                                    )
                            elif origin is list:
                                if not isinstance(arg, list):
                                    raise TypeError(
                                        f"{loadName}: {el} needs to be List[{sub_t}] but got {arg}"
                                    )
                            elif origin is typing.Union or origin is types.UnionType:
                                if (
                                    arg is not None
                                    and not _is_tensor_like(arg)
                                    and not isinstance(arg, sub_t)
                                ):
                                    raise TypeError(
                                        f"{loadName}: {el} needs to be Optional[{sub_t}] but got {arg}"
                                    )
                            else:
                                raise TypeError(f"Unsupported type: {expected_type}")

                        func_hints = typing.get_type_hints(func)
                        if ann["return"] is None:
                            func_hints["return"] = None

                        tensor_like_types = {torch.Tensor}
                        if aiter_tensor_t is not object:
                            tensor_like_types.add(aiter_tensor_t)

                        enum_type_objs = tuple(
                            namespace[el] for el in enum_types if el in namespace
                        )

                        def canonicalize_hint(hint):
                            if hint in tensor_like_types:
                                return ("tensor",)
                            if hint in enum_type_objs:
                                return int

                            origin = typing.get_origin(hint)
                            if origin in (list, list):
                                return (
                                    "list",
                                    tuple(
                                        canonicalize_hint(arg)
                                        for arg in typing.get_args(hint)
                                    ),
                                )
                            if origin is tuple:
                                return (
                                    "tuple",
                                    tuple(
                                        canonicalize_hint(arg)
                                        for arg in typing.get_args(hint)
                                    ),
                                )
                            if origin in (typing.Union, types.UnionType):
                                return (
                                    "union",
                                    tuple(
                                        sorted(
                                            (
                                                canonicalize_hint(arg)
                                                for arg in typing.get_args(hint)
                                            ),
                                            key=repr,
                                        )
                                    ),
                                )
                            return hint

                        canonical_ann = {
                            key: canonicalize_hint(value) for key, value in ann.items()
                        }
                        canonical_func_hints = {
                            key: canonicalize_hint(value)
                            for key, value in func_hints.items()
                        }

                        if canonical_ann != canonical_func_hints:
                            logger.warning(
                                f"type hints mismatch, override to --> {doc_str}"
                            )
                    return True

                if not func.arg_checked:
                    func.arg_checked = check_args()

                if AITER_LOG_MORE == 2:
                    from ..test_common import log_args

                    log_args(func, *args, **kwargs)
                # develop=True: torch.Tensor -> pybind aiter_tensor_t before C++ (activation, CAR, ...).
                if develop:
                    convert, tensor_cls, raw_stream, _ = _pybind_develop_hooks()

                    # Both .so files are loaded by now, so their real paths are
                    # known (a prebuilt module lives in the package dir, a JIT
                    # one under the user jit dir; only __file__ tells them
                    # apart). The scan of each .so happens once per process; the
                    # tensor-argument sweep is passed as a thunk so it only runs
                    # on the broken path.
                    core_mod = __mds.get("module_aiter_core")
                    abi_ok = (
                        _raise_on_pybind11_abi_split(
                            md_name,
                            getattr(module, "__file__", "") or "",
                            getattr(core_mod, "__file__", "") or "",
                            lambda: any(
                                isinstance(a, tensor_cls)
                                for a in (*args, *kwargs.values())
                            ),
                        )
                        if core_mod is not None
                        else False
                    )

                    device = _develop_device(args, kwargs, tensor_cls)
                    args = tuple(_develop_arg(a, convert, tensor_cls) for a in args)
                    if kwargs:
                        kwargs = {
                            k: _develop_arg(v, convert, tensor_cls)
                            for k, v in kwargs.items()
                        }

                    # -1 (no GPU tensor) selects the current device's stream.
                    module._set_current_hip_stream(raw_stream(device))
                    if (
                        cacheable
                        and not custom_build_args
                        and func.arg_checked
                        and abi_ok
                    ):
                        bound = (
                            module,
                            op,
                            core_mod,
                            module._set_current_hip_stream,
                            convert,
                            tensor_cls,
                            raw_stream,
                        )
                elif cacheable and not custom_build_args and func.arg_checked:
                    bound = (module, op)
                return op(*args, **kwargs)

            @torch_compile_guard(
                device="cuda",
                gen_fake=gen_fake,
                calling_func_=func,
                mutates_args=mutates_args,
                direct_eager=direct_eager,
            )
            def custom_wrapper(*args, **kwargs):
                return wrapper(*args, **kwargs)

            return custom_wrapper

        else:
            raise ValueError(
                f"Unknown ffi_type: {ffi_type!r}, expected 'ctypes' or 'pybind'"
            )

    return decorator
