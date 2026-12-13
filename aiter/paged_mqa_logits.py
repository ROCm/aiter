# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""FP8 paged MQA logits (DSA indexer decode scores), dispatched per call shape.

``paged_mqa_logits`` writes, for each query row, the indexer score of every
cached token inside that row's causal bound. It takes:

- ``q_fp8``: ``[B, next_n, H, D]`` FP8 E4M3 queries (``float8_e4m3fn`` on
  gfx950, ``float8_e4m3fnuz`` on gfx942). The ``triton`` backend also takes
  ``float8_e4m3fn`` on gfx942, so vLLM's e4m3fn indexer cache needs no
  conversion.
- ``kv_cache``: ``[num_blocks, KVBlockSize, 1, D + 4]`` uint8. Each block holds
  its ``KVBlockSize x D`` FP8 keys followed by ``KVBlockSize`` FP32 scales; the
  keys are 16x16-preshuffled when ``Preshuffle``.
- ``weights``: ``[B * next_n, H]`` float32 head weights.
- ``out_logits``: ``[B * next_n, >= max_model_len]`` float32, written in place.
  Columns outside a row's causal bound are left as they are.
- ``context_lens``: contiguous int32 on the GPU, either ``[B]`` (the length of
  each sequence) or ``(B, next_n)`` (the table vLLM builds with MTP; both
  kernels read its last column).
- ``kv_indices``: ``[B, max_blocks]`` int32 block table.
- ``max_model_len``: logical row width.

It never reads device memory on the host, so it can be captured in a CUDA
graph.

The backend (Gluon, FlyDSL or Triton) and its launch knobs come from the tuned
table ``AITER_CONFIG_PAGED_MQA_LOGITS`` (``aiter/configs/paged_mqa_logits_tuned.csv``,
plus any ``model_configs/*paged_mqa_logits_tuned*.csv``). Tune new shapes with
``csrc/paged_mqa_logits/paged_mqa_logits_tune.py``. The Triton backend
(``pa_mqa_logits_shared_pages``) serves 4 to 16 heads; its tiles live in its
own JSON config.

Rows are keyed on ``(gfx, cu_num, batch_size, next_n, heads, head_dim,
kv_block_size, preshuffle)``: everything a decode CUDA graph fixes at capture.

Context length is deliberately not a dispatch key. The lengths live
in a GPU tensor, so reading them on the host would sync and break graph capture.
The ``context_len`` column only records which lengths a row was tuned over
(provenance): one config per shape is picked by the geomean over them.

A batch size with no row uses the row of the largest tuned batch size below it;
a shape with no row at all uses Gluon with ``ChunkK=256, WavePerEU=2``. A
FlyDSL or Triton row the kernel cannot run uses that row's Gluon knobs, and
those defaults when the row stored zeros. On gfx942, non-preshuffle Gluon also accepts ``float8_e4m3fn`` queries.
"""

from __future__ import annotations

import csv
import functools
import math

import torch

from aiter import dtypes, logger
from aiter.jit.core import AITER_CONFIGS, AITER_LOG_TUNED_CONFIG
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime

__all__ = ["get_paged_mqa_logits_config", "paged_mqa_logits"]

BACKENDS = ("gluon", "flydsl", "triton")
DEFAULT_CONFIG = {"backend": "gluon", "ChunkK": 256, "WavePerEU": 2, "wg_per_cu": 0}
TRITON_CONFIG = {"backend": "triton", "ChunkK": 0, "WavePerEU": 0, "wg_per_cu": 0}
# FlyDSL kernel: 50 KiB of LDS per CTA, so three CTAs fit on a CU.
FLYDSL_DEFAULT_WG_PER_CU = 3

_SHAPE_KEYS = (
    "batch_size",
    "next_n",
    "heads",
    "head_dim",
    "kv_block_size",
    "preshuffle",
)


def _bool_cell(value) -> bool:
    return str(value).strip() in ("True", "true", "1")


def _int_cell(value, default=0) -> int:
    value = (value or "").strip()
    return int(float(value)) if value else default


@functools.lru_cache(maxsize=1)
def _load_tuned_table() -> dict[tuple, dict]:
    """``{(gfx, cu_num, next_n, heads, head_dim, kvb, preshuffle): {batch: cfg}}``."""
    table: dict[tuple, dict] = {}
    path = AITER_CONFIGS.AITER_CONFIG_PAGED_MQA_LOGITS_FILE
    try:
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(
                line for line in f if not line.lstrip().startswith("#")
            ):
                backend = (row.get("backend") or "").strip()
                if backend not in BACKENDS:
                    continue
                # Not keyed on context_len (see module docstring). That column is
                # free-text provenance such as "8192;60000" and is never parsed
                # here; only the tuner reads it, as the lengths to time.
                key = (
                    row["gfx"].strip(),
                    int(row["cu_num"]),
                    int(row["next_n"]),
                    int(row["heads"]),
                    int(row["head_dim"]),
                    int(row["kv_block_size"]),
                    _bool_cell(row["preshuffle"]),
                )
                table.setdefault(key, {})[int(row["batch_size"])] = {
                    "backend": backend,
                    "ChunkK": _int_cell(row.get("ChunkK"), DEFAULT_CONFIG["ChunkK"]),
                    "WavePerEU": _int_cell(
                        row.get("WavePerEU"), DEFAULT_CONFIG["WavePerEU"]
                    ),
                    "wg_per_cu": _int_cell(row.get("wg_per_cu")),
                }
    except FileNotFoundError:
        return {}
    except (KeyError, ValueError) as exc:
        logger.warning(
            f"[paged_mqa_logits] ignoring malformed tuned table {path}: {exc}"
        )
        return {}
    return table


@functools.lru_cache(maxsize=1024)
def get_paged_mqa_logits_config(
    batch_size: int,
    next_n: int,
    heads: int,
    head_dim: int,
    kv_block_size: int,
    preshuffle: bool,
) -> dict:
    """Tuned backend and knobs for one call shape on the current GPU."""
    gfx, cu_num = get_gfx_runtime(), get_cu_num()
    rows = _load_tuned_table().get(
        (gfx, cu_num, next_n, heads, head_dim, kv_block_size, bool(preshuffle)), {}
    )
    tuned_batch = max((b for b in rows if b <= batch_size), default=None)
    config = rows[tuned_batch] if tuned_batch is not None else DEFAULT_CONFIG
    if AITER_LOG_TUNED_CONFIG:
        shape = dict(
            zip(
                _SHAPE_KEYS,
                (batch_size, next_n, heads, head_dim, kv_block_size, preshuffle),
            )
        )
        source = (
            f"tuned row batch_size={tuned_batch}"
            if tuned_batch is not None
            else "default (no tuned row)"
        )
        logger.info(
            f"[paged_mqa_logits] {gfx} cu_num={cu_num} {shape}: {config} from {source} "
            f"in {AITER_CONFIGS.AITER_CONFIG_PAGED_MQA_LOGITS_FILE}"
        )
    return dict(config)


def reload_tuned_table() -> None:
    """Re-read the tuned table after ``AITER_CONFIG_PAGED_MQA_LOGITS`` changes."""
    AITER_CONFIGS.get_config_file.cache_clear()
    _load_tuned_table.cache_clear()
    get_paged_mqa_logits_config.cache_clear()


@functools.lru_cache(maxsize=1)
def _flydsl_kernel():
    try:
        from aiter.ops.flydsl.kernels.mqa_logits import fp8_paged_mqa_logits_gfx950
    except ImportError:
        return None
    return fp8_paged_mqa_logits_gfx950


def flydsl_supports(q_fp8, kv_cache, weights, Preshuffle, KVBlockSize) -> bool:
    """Whether the gfx950 FlyDSL kernel can serve this call."""
    if get_gfx_runtime() != "gfx950" or not Preshuffle or q_fp8.dim() != 4:
        return False
    mod = _flydsl_kernel()
    if mod is None:
        return False
    _, next_n, heads, head_dim = q_fp8.shape
    return (
        1 <= next_n <= mod.MAX_NN
        and (heads, head_dim, KVBlockSize)
        == (mod.NUM_HEADS, mod.HEAD_DIM, mod.KV_BLOCK_SIZE)
        and tuple(kv_cache.shape[1:]) == (mod.KV_BLOCK_SIZE, 1, mod.INDEX_DIM)
        and kv_cache.dtype == torch.uint8
        and kv_cache.numel() < 2**31
        and kv_cache.is_contiguous()
        and q_fp8.is_contiguous()
        and weights.is_contiguous()
        and weights.dtype == torch.float32
    )


def flydsl_split_kv(batch_size: int, max_model_len: int, wg_per_cu: int, device) -> int:
    # Bounded by max_model_len rather than the live context lengths, so the
    # launch never reads device memory on the host and stays graph-capturable.
    mod = _flydsl_kernel()
    pages = math.ceil(max_model_len / mod.KV_BLOCK_SIZE)
    total_cu = mod.device_cu_count(device.index)
    wg_per_cu = wg_per_cu or FLYDSL_DEFAULT_WG_PER_CU
    return max(1, min(pages, math.ceil(total_cu * wg_per_cu / batch_size)))


def gluon_supports(q_fp8, kv_cache, weights, Preshuffle, KVBlockSize) -> bool:
    """Whether Gluon ``deepgemm_fp8_paged_mqa_logits`` can serve this call."""
    if q_fp8.dim() != 4:
        return False
    gfx = get_gfx_runtime()
    if q_fp8.dtype == dtypes.fp8:
        return True
    # On gfx942, non-preshuffle Gluon also handles float8_e4m3fn for few heads (4/8/16).
    from aiter.ops.triton.attention import pa_mqa_logits_shared_pages as shared

    _, _, heads, head_dim = q_fp8.shape
    return (
        gfx == "gfx942"
        and not Preshuffle
        and q_fp8.dtype == torch.float8_e4m3fn
        and heads in shared.SUPPORTED_HEADS
        and head_dim in shared.SUPPORTED_HEAD_DIMS
    )


def triton_supports(q_fp8, kv_cache, weights, Preshuffle, KVBlockSize) -> bool:
    """Whether the Triton ``pa_mqa_logits_shared_pages`` kernel can serve this call."""
    if Preshuffle or q_fp8.dim() != 4:
        return False
    from aiter.ops.triton.attention import pa_mqa_logits_shared_pages as shared

    _, _, heads, head_dim = q_fp8.shape
    gfx = get_gfx_runtime()
    return (
        gfx in ("gfx942", "gfx950")
        and shared.has_launch_config()
        and heads in shared.SUPPORTED_HEADS
        and head_dim in shared.SUPPORTED_HEAD_DIMS
        and (
            q_fp8.dtype == torch.float8_e4m3fn
            or (gfx == "gfx942" and q_fp8.dtype == torch.float8_e4m3fnuz)
        )
        and q_fp8.stride(-1) == 1
        and tuple(kv_cache.shape[1:]) == (KVBlockSize, 1, head_dim + 4)
        and kv_cache.dtype == torch.uint8
        and kv_cache.is_contiguous()
        and weights.dtype == torch.float32
    )


def run_paged_mqa_logits(
    config: dict,
    q_fp8: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    out_logits: torch.Tensor,
    context_lens: torch.Tensor,
    kv_indices: torch.Tensor,
    max_model_len: int,
    Preshuffle: bool,
    KVBlockSize: int,
) -> torch.Tensor:
    """Launch one explicit config. ``paged_mqa_logits`` and the tuner share it."""
    # Both kernels read context_lens as packed int32: Gluon rejects a strided
    # view and FlyDSL would read it as dense, so reject it for both here.
    if not context_lens.is_contiguous():
        raise ValueError(
            f"context_lens must be contiguous, got strides {context_lens.stride()}"
        )
    if config["backend"] == "flydsl":
        _flydsl_kernel().flydsl_fp8_paged_mqa_logits(
            q_fp8,
            kv_cache,
            weights,
            out_logits,
            context_lens,
            kv_indices,
            max_model_len,
            Preshuffle=Preshuffle,
            KVBlockSize=KVBlockSize,
            SplitKV=flydsl_split_kv(
                q_fp8.shape[0], max_model_len, config["wg_per_cu"], q_fp8.device
            ),
        )
        return out_logits

    if config["backend"] == "triton":
        from aiter.ops.triton.attention.pa_mqa_logits_shared_pages import (
            pa_mqa_logits_shared_pages,
        )

        return pa_mqa_logits_shared_pages(
            q_fp8,
            kv_cache,
            weights,
            out_logits,
            context_lens,
            kv_indices,
            max_model_len,
        )

    from aiter.ops.triton.attention.pa_mqa_logits import deepgemm_fp8_paged_mqa_logits

    deepgemm_fp8_paged_mqa_logits(
        q_fp8,
        kv_cache,
        weights,
        out_logits,
        context_lens,
        kv_indices,
        max_model_len,
        Preshuffle=Preshuffle,
        KVBlockSize=KVBlockSize,
        ChunkK=config["ChunkK"],
        WavePerEU=config["WavePerEU"],
    )
    return out_logits


def paged_mqa_logits(
    q_fp8: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    out_logits: torch.Tensor,
    context_lens: torch.Tensor,
    kv_indices: torch.Tensor,
    max_model_len: int,
    Preshuffle: bool = False,
    KVBlockSize: int = 1,
) -> torch.Tensor:
    """FP8 paged MQA logits with the tuned backend for this shape.

    Args:
        q_fp8: ``[B, next_n, H, D]`` FP8 E4M3 queries. On gfx942 an
            ``float8_e4m3fn`` query needs the Triton backend (4 to 16 heads,
            ``D`` 128 or 256, no ``Preshuffle``).
        kv_cache: ``[num_blocks, KVBlockSize, 1, D + 4]`` uint8, FP8 keys
            co-packed with their FP32 per-token scales (16x16 preshuffled when
            ``Preshuffle``).
        weights: ``[B * next_n, H]`` float32 head weights.
        out_logits: ``[B * next_n, >= max_model_len]`` float32 output. Only
            columns inside each row's causal bound are written.
        context_lens: contiguous int32, ``[B]`` or ``(B, next_n)``.
        kv_indices: ``[B, max_blocks]`` int32 block table.
        max_model_len: Logical row width.

    Returns:
        ``out_logits``.
    """
    batch_size, next_n, heads, head_dim = q_fp8.shape
    args = (q_fp8, kv_cache, weights, Preshuffle, KVBlockSize)
    if q_fp8.dtype != dtypes.fp8:
        if not gluon_supports(*args) and not triton_supports(*args):
            raise ValueError(
                f"paged_mqa_logits: no backend takes a {q_fp8.dtype} query of "
                f"shape {tuple(q_fp8.shape)} on {get_gfx_runtime()}"
            )
        # Prefer Triton shared-pages for large prefill chunks; use Gluon for decode.
        if triton_supports(*args) and batch_size * next_n > 1024:
            config = dict(TRITON_CONFIG)
        elif gluon_supports(*args):
            config = get_paged_mqa_logits_config(
                batch_size, next_n, heads, head_dim, KVBlockSize, bool(Preshuffle)
            )
        else:
            config = dict(TRITON_CONFIG)
    else:
        config = get_paged_mqa_logits_config(
            batch_size, next_n, heads, head_dim, KVBlockSize, bool(Preshuffle)
        )
    supports = {"flydsl": flydsl_supports, "triton": triton_supports}
    if config["backend"] in supports and not supports[config["backend"]](*args):
        # 0 means this row has no stored Gluon candidate.
        config = {
            "backend": "gluon",
            "ChunkK": config["ChunkK"] or DEFAULT_CONFIG["ChunkK"],
            "WavePerEU": config["WavePerEU"] or DEFAULT_CONFIG["WavePerEU"],
            "wg_per_cu": 0,
        }
    return run_paged_mqa_logits(
        config,
        q_fp8,
        kv_cache,
        weights,
        out_logits,
        context_lens,
        kv_indices,
        max_model_len,
        Preshuffle,
        KVBlockSize,
    )
