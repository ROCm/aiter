# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""High-level FlyDSL HSTU Attention Forward API."""

from __future__ import annotations

import csv
import functools
from collections.abc import Callable
from pathlib import Path

import flydsl.expr as fx
import torch
from flydsl.runtime.device import get_rocm_arch

from aiter import logger
from aiter.ops.flydsl.kernels.hstu.hstu_attention_bwd import (
    NUM_GRID_GROUPS,
    build_hstu_attention_bwd_dvdk,
    validate_hstu_attention_bwd,
)
from aiter.ops.flydsl.kernels.hstu.hstu_attention_bwd_dq import (
    build_hstu_attention_bwd_dq,
)
from aiter.ops.flydsl.kernels.hstu.hstu_attention_fwd import (
    build_hstu_attention_fwd,
    validate_hstu_attention_fwd,
)
from aiter.ops.flydsl.kernels.hstu.hstu_attention_fwd_pp import (
    build_hstu_attention_fwd_pp,
    validate_hstu_attention_fwd_pp,
)
from aiter.ops.triton.utils.common_utils import prev_power_of_2

from .kernels.tensor_shim import _run_compiled, get_dtype_str

__all__ = [
    "FlydslHstuAttention",
    "flydsl_hstu_attention",
    "flydsl_hstu_attention_bwd",
    "flydsl_hstu_attention_fwd",
]


def _str2bool(v: bool | str) -> bool:
    # Local copy to avoid importing aiter.utility.dtypes at module load: that
    # pulls in aiter.ops.enum, which triggers a JIT get_module() during the AOT
    # build (setup.py run_aot) before the module exists -> import-time failure.
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    if v.lower() in ("no", "false", "f", "n", "0"):
        return False
    raise ValueError(f"Boolean value expected, got {v!r}.")


# Tuned kernel configs
# list of column names in the tuned csv file
_CSV_COLUMNS: list[str] = [
    "arch",
    "dtype",
    "num_heads",
    "head_dim",
    "hidden_dim",
    "batch",
    "max_seq_len",
    "has_window",
    "has_contextual",
    "has_targets",
    "kernel",
    "block_m",
    "block_n",
    "num_waves",
    "waves_per_eu",
    "duration",
]

# Forward kernels, as tagged in the tuned CSV's `kernel` column: the ping-pong
# kernel (hstu_attention_fwd_pp.py; gfx942, bf16, head_dim == hidden_dim in
# (64, 128)) and the fallback (hstu_attention_fwd.py), which serves the rest.
_FWD_KERNEL_PP = "pingpong"
_FWD_KERNEL_FALLBACK = "fallback"
_FWD_KERNELS = (_FWD_KERNEL_PP, _FWD_KERNEL_FALLBACK)


def _problem_key(
    arch: str,
    dtype: str,
    num_heads: int,
    head_dim: int,
    hidden_dim: int,
    batch: int,
    max_seq_len: int,
    has_window: bool | str,
    has_contextual: bool | str,
    has_targets: bool | str,
) -> tuple:
    return (
        arch.strip().lower(),
        dtype.strip().lower(),
        int(num_heads),
        int(head_dim),
        int(hidden_dim),
        prev_power_of_2(int(batch)),
        prev_power_of_2(int(max_seq_len)),
        _str2bool(has_window),
        _str2bool(has_contextual),
        _str2bool(has_targets),
    )


@functools.lru_cache
def _tuned_config_map(tuned_file: str | None = None) -> dict[tuple, dict]:
    """problem key -> {kernel: tiles}, fastest kernel first.

    Each kernel keeps its own lowest-duration row, so an override of the
    default kernel still gets tuned tiles.
    """

    def _parse_row(row: dict) -> tuple[tuple, float, str, dict]:
        if set(row.keys()) != set(_CSV_COLUMNS):
            raise KeyError(f"unexpected columns: {set(row.keys()) ^ set(_CSV_COLUMNS)}")

        duration = float(row["duration"])

        problem_key = _problem_key(
            row["arch"],
            row["dtype"],
            row["num_heads"],
            row["head_dim"],
            row["hidden_dim"],
            row["batch"],
            row["max_seq_len"],
            (row["has_window"]),
            row["has_contextual"],
            row["has_targets"],
        )
        kernel = row["kernel"].strip().lower()
        if kernel not in _FWD_KERNELS:
            raise ValueError(
                f"unknown kernel {kernel!r}, expected one of {_FWD_KERNELS}"
            )
        kernel_config = {
            "block_m": int(row["block_m"]),
            "block_n": int(row["block_n"]),
            "num_waves": int(row["num_waves"]),
            "waves_per_eu": int(row["waves_per_eu"]),
        }
        return problem_key, duration, kernel, kernel_config

    default_tuned_file = (
        Path(__file__).resolve().parents[2]
        / "configs"
        / "model_configs"
        / "hstu_attention_tuned.csv"
    )

    tuned_file: Path = Path(tuned_file) if tuned_file else default_tuned_file
    if not tuned_file.is_file():
        return {}

    config_map: dict = {}
    with tuned_file.open(mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        # A wrong header would fail every row; say so once, and name the
        # pre-`kernel` schema, the likely cause.
        columns = set(reader.fieldnames or ())
        if columns != set(_CSV_COLUMNS):
            hint = ""
            if columns == set(_CSV_COLUMNS) - {"kernel"}:
                hint = " It predates the `kernel` column: tag each row pingpong or fallback."
            logger.warning(
                f"[FlyDSL HSTU Fwd] ignoring tuned CSV {tuned_file}: columns "
                f"missing {sorted(set(_CSV_COLUMNS) - columns)}, unexpected "
                f"{sorted(columns - set(_CSV_COLUMNS))}.{hint}"
            )
            return {}
        for row_idx, row in enumerate(reader):
            try:
                problem_key, duration, kernel, kernel_config = _parse_row(row)
            except (KeyError, ValueError, TypeError) as exc:
                logger.warning(
                    f"[FlyDSL HSTU Fwd] skipping invalid tuned row {row_idx} in {tuned_file}: {exc}"
                )
                continue

            if duration <= 0.0:
                continue

            rows = config_map.setdefault(problem_key, {})
            if kernel not in rows or duration < rows[kernel][0]:
                rows[kernel] = (duration, kernel_config)

    return {
        problem_key: {
            kernel: kernel_config
            for kernel, (_, kernel_config) in sorted(
                rows.items(), key=lambda item: item[1][0]
            )
        }
        for problem_key, rows in config_map.items()
    }


def _get_tuned_config(
    *,
    dtype_str: str,
    num_heads: int,
    head_dim: int,
    hidden_dim: int,
    batch: int,
    max_seq_len: int,
    max_attn_len: int,
    contextual_seq_len: int,
    has_targets: bool,
) -> dict:
    """
    Returns the tuned kernel config if it exists for the given parameters.
    """

    problem_key = _problem_key(
        get_rocm_arch(),
        dtype_str,
        num_heads,
        head_dim,
        hidden_dim,
        batch,
        max_seq_len,
        max_attn_len > 0,
        contextual_seq_len > 0,
        has_targets,
    )

    return _tuned_config_map().get(problem_key, {})


def _get_default_config(
    *,
    head_dim: int,
    hidden_dim: int,
) -> dict:
    """
    Heuristic config for when tuning is unavailable.
    Derived from a device sweep over shapes on MI300X.
    """

    def as_dict(
        block_m: int,
        block_n: int,
        num_waves: int,
        waves_per_eu: int,
        /,
    ) -> dict:
        return {
            "block_m": block_m,
            "block_n": block_n,
            "num_waves": num_waves,
            "waves_per_eu": waves_per_eu,
        }

    # hidden_dims 96/160/192 don't divide the K/V DMA pass with num_waves=4
    # This map is required so the kernel still runs for these values.
    non_64_divisible_map = {
        96: (96, 48, 3, 0),
        160: (160, 80, 5, 0),
        192: (96, 48, 3, 0),
    }
    if hidden_dim in non_64_divisible_map:
        return as_dict(*non_64_divisible_map[hidden_dim])

    # Key on the K stride the kernel actually processes: head_dim is rounded up to a
    # multiple of 64 (HEAD_DIM_K) for the swizzled K LDS tile. Using the unrounded
    # head_dim here picks too-large a block_n for non-64-aligned dims in the 128-192
    # (and 192-256) band, which measured ~34% slower on gfx942 (144/176 head dims).
    head_dim_k = ((head_dim + 63) // 64) * 64
    dim = max(hidden_dim, head_dim_k)
    if dim >= 256:
        return as_dict(128, 16, 4, 0)
    if dim >= 192:
        return as_dict(128, 32, 4, 2)
    if dim >= 128:
        return as_dict(128, 64, 4, 2)
    return as_dict(128, 32, 4, 2)


# Ping-pong tile at head_dim 64 without a window: 256 is ~12% slower (shorter
# phases per barrier), and block_m=128 is refused by the gate.
_FWD_PP_TILES = {
    "block_m": 512,
    "block_n": 32,
    "num_waves": 8,
    "waves_per_eu": 2,
}

# block_m=256 elsewhere. Under a window a taller tile sweeps more out-of-band
# KV: at d=64 W=512 (B=1024 H=4 N=16384), 256/384/512 measure 1.115x/1.086x/
# 0.93x over the fallback. At d=128, 512 spills 456 VGPRs (0.43x) and 256 runs
# at 2.2x.
_FWD_PP_TILES_256 = {**_FWD_PP_TILES, "block_m": 256}

# Where the ping-pong is the default without a tuned row. Speed over the
# fallback on MI300X (bf16, H 4/8, B 16-1024, N 1024-16384, flydsl 0.5.5):
#   d=128, any mask:                   1.25-3.15x everywhere
#   d=64, causal, no window:           0.80-1.15x below N=4096, 1.09-1.70x from 4096
#   d=64, causal, W >= 512:            0.71-1.32x below N=4096, 1.02-1.44x from 4096
#   d=64, causal, W < 512:             0.66-1.03x
#   d=64, causal, contextual prefix:   0.63-1.07x
#   d=64, non-causal, no window:       0.75-1.03x below N=4096, 0.98-1.23x from 4096
#   d=64, non-causal, window:          0.68-1.00x
#   d=64, non-causal, contextual:      0.73-1.08x below N=16384, 1.11-1.16x at 16384
# Below N=4096 the ping-pong wins by >= 1.1x only at B=16: under a causal
# window spanning the sequence (W=2048 at N <= 2048: 1.06-1.32x), and on
# four unwindowed causal shapes, which are tuned-CSV rows since their CSV key
# also covers every window size. Non-causal at B=16 with 8 heads and N=4096 is
# 0.98x (1.06x with 4 heads, 1.13x at N=8192), so it stays on the fallback; a
# tuned row would also catch its causal twin, at 1.22x.
_FWD_PP_MIN_SEQ_LEN_D64 = 4096
_FWD_PP_MIN_WINDOW_D64 = 512
_FWD_PP_MIN_SEQ_LEN_D64_NC_CTX = 16384
_FWD_PP_SMALL_BATCH = 32  # measured at B=16
_FWD_PP_MIN_SEQ_LEN_D64_NC_SMALL = 8192  # non-causal, small batch, 8+ heads


def fwd_pp_tiles(head_dim: int, max_attn_len: int) -> dict:
    """The ping-pong kernel's default tile for this head_dim and window."""
    if head_dim == 64 and max_attn_len == 0:
        return dict(_FWD_PP_TILES)
    return dict(_FWD_PP_TILES_256)


def _fwd_pp_preferred(
    *,
    head_dim: int,
    num_heads: int,
    batch: int,
    max_seq_len: int,
    causal: bool,
    max_attn_len: int,
    contextual_seq_len: int,
) -> bool:
    """Whether the ping-pong is faster here, absent a tuned row."""
    if head_dim != 64:
        return True
    if contextual_seq_len > 0:
        return not causal and max_seq_len >= _FWD_PP_MIN_SEQ_LEN_D64_NC_CTX
    if max_seq_len < _FWD_PP_MIN_SEQ_LEN_D64:
        return causal and batch < _FWD_PP_SMALL_BATCH and max_attn_len >= max_seq_len
    if not causal:
        small = batch < _FWD_PP_SMALL_BATCH and num_heads >= 8
        if small and max_seq_len < _FWD_PP_MIN_SEQ_LEN_D64_NC_SMALL:
            return False
        return max_attn_len == 0
    return max_attn_len == 0 or max_attn_len >= _FWD_PP_MIN_WINDOW_D64


def _resolve_fwd_pp_config(
    *,
    pingpong: bool | None,
    tuned_rows: dict,
    custom_config: dict,
    batch: int,
    max_seq_len: int,
    **problem,
) -> dict | None:
    """The ping-pong kernel's tiles for this problem, or None for the fallback.

    pingpong=None: the ping-pong if the fastest tuned row is a ping-pong row
    (or, with no row, `_fwd_pp_preferred`) and its gate accepts the shape;
    explicit tiles mean the fallback. True: always the ping-pong, re-raising
    the gate's error. False: never.
    """
    if pingpong is False:
        return None
    if pingpong is None:
        if custom_config:
            return None
        if tuned_rows and next(iter(tuned_rows)) != _FWD_KERNEL_PP:
            return None
        if not tuned_rows and not _fwd_pp_preferred(
            head_dim=problem["head_dim"],
            num_heads=problem["num_heads"],
            batch=batch,
            max_seq_len=max_seq_len,
            causal=problem["causal"],
            max_attn_len=problem["max_attn_len"],
            contextual_seq_len=problem["contextual_seq_len"],
        ):
            return None

    config = {
        **fwd_pp_tiles(problem["head_dim"], problem["max_attn_len"]),
        **tuned_rows.get(_FWD_KERNEL_PP, {}),
        **custom_config,
    }
    try:
        validate_hstu_attention_fwd_pp(**problem, **config)
    except ValueError as exc:
        if pingpong is True:
            raise
        logger.debug("hstu fwd ping-pong not applicable, using fallback: %s", exc)
        return None
    return config


@functools.lru_cache(maxsize=16384)
def _compile_launcher(
    *,
    batch: int,
    max_seq_len: int,
    num_heads: int,
    head_dim: int,
    hidden_dim: int,
    causal: bool,
    has_targets: bool,
    alpha: float,
    max_attn_len: int,
    contextual_seq_len: int,
    dtype_str: str,
    block_m: int | None,
    block_n: int | None,
    num_waves: int | None,
    waves_per_eu: int | None,
    pingpong: bool | None = None,
) -> Callable:
    #  Config overrides (if provided)
    custom_config: dict = {
        "block_m": block_m,
        "block_n": block_n,
        "num_waves": num_waves,
        "waves_per_eu": waves_per_eu,
    }
    custom_config = {k: v for k, v in custom_config.items() if v is not None}

    # Tuned config entry
    tuned_config = _get_tuned_config(
        dtype_str=dtype_str,
        num_heads=num_heads,
        head_dim=head_dim,
        hidden_dim=hidden_dim,
        batch=batch,
        max_seq_len=max_seq_len,
        max_attn_len=max_attn_len,
        contextual_seq_len=contextual_seq_len,
        has_targets=has_targets,
    )

    # Default heuristic config
    default_config = _get_default_config(
        hidden_dim=hidden_dim,
        head_dim=head_dim,
    )

    kernel_config = {
        **default_config,
        **tuned_config.get(_FWD_KERNEL_FALLBACK, {}),
        **custom_config,
    }

    kwargs: dict = dict(
        num_heads=num_heads,
        head_dim=head_dim,
        hidden_dim=hidden_dim,
        causal=causal,
        max_attn_len=max_attn_len,
        has_targets=has_targets,
        alpha=alpha,
        dtype_str=dtype_str,
        contextual_seq_len=contextual_seq_len,
        **kernel_config,
    )
    # `tuned_config` holds one tile set per kernel, fastest first.
    problem = {k: v for k, v in kwargs.items() if k not in kernel_config}
    pp_config = _resolve_fwd_pp_config(
        pingpong=pingpong,
        tuned_rows=tuned_config,
        custom_config=custom_config,
        batch=batch,
        max_seq_len=max_seq_len,
        **problem,
    )
    if pp_config is not None:
        return build_hstu_attention_fwd_pp(**problem, **pp_config)

    validate_hstu_attention_fwd(**kwargs)
    launcher = build_hstu_attention_fwd(**kwargs)
    return launcher


def _validate_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_offsets: torch.Tensor,
    num_targets: torch.Tensor | None,
    max_seq_len: int,
) -> tuple[int, int, int, int, str]:
    tensors: dict[str, torch.Tensor] = {
        "q": q,
        "k": k,
        "v": v,
        "seq_offsets": seq_offsets,
    }
    if num_targets is not None:
        tensors["num_targets"] = num_targets

    if not all(t.is_cuda for t in tensors.values()):
        raise ValueError("flydsl_hstu_attention_fwd requires device tensors")
    if not all(t.device == tensors["q"].device for t in tensors.values()):
        raise ValueError("tensors must reside on the same device")

    if q.dim() != 3 or k.dim() != 3 or v.dim() != 3:
        raise ValueError(
            "q/k/v must be rank 3, got "
            f"q={tuple(q.shape)} k={tuple(k.shape)} v={tuple(v.shape)}"
        )
    if q.shape != k.shape:
        raise ValueError(
            "q and k must have the same shape, got "
            f"q={tuple(q.shape)} k={tuple(k.shape)}"
        )
    if v.shape[0] != q.shape[0] or v.shape[1] != q.shape[1]:
        raise ValueError(
            "v must share q's token count and head count, got "
            f"q={tuple(q.shape)} v={tuple(v.shape)}"
        )
    if not (q.dtype == k.dtype == v.dtype):
        raise ValueError(
            f"q/k/v must share the same dtype, got q={q.dtype} k={k.dtype} v={v.dtype}"
        )

    dtype_str = get_dtype_str(q.dtype)
    num_heads, head_dim = q.shape[-2:]
    hidden_dim = v.shape[2]
    batch = seq_offsets.numel() - 1

    if batch <= 0:
        raise ValueError(
            f"batch (seq_offsets.numel() - 1) must be positive, got {batch}"
        )
    if max_seq_len <= 0:
        raise ValueError(f"max_seq_len (N) must be positive, got {max_seq_len}")
    if dtype_str is None:
        raise ValueError(f"Unsupported dtype: get_dtype_str({q.dtype}) is None")
    if num_targets is not None:
        if num_targets.device != q.device:
            raise ValueError(
                f"num_targets must be on q's device ({q.device}), got {num_targets.device}"
            )
        if num_targets.numel() != batch:
            raise ValueError(
                f"num_targets length ({num_targets.numel()}) must equal batch ({batch})"
            )

    return (
        batch,
        num_heads,
        head_dim,
        hidden_dim,
        dtype_str,
    )


def flydsl_hstu_attention_fwd(
    N: int,
    alpha: float,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_offsets: torch.Tensor,
    causal: bool,
    num_targets: torch.Tensor | None,
    max_attn_len: int,
    contextual_seq_len: int,
    *,
    block_m: int | None = None,
    block_n: int | None = None,
    num_waves: int | None = None,
    waves_per_eu: int | None = None,
    pingpong: bool | None = None,
    stream: torch.cuda.Stream | None = None,
) -> torch.Tensor:
    """HSTU attention forward over jagged sequences.

    Runs the ping-pong kernel where it is faster and supported, else the
    fallback (see `_resolve_fwd_pp_config`). Explicit tiles select the
    fallback. pingpong=True requires the ping-pong (tiles then apply to it)
    and raises if the shape is unsupported; pingpong=False forces the fallback.
    """
    batch, num_heads, head_dim, hidden_dim, dtype_str = _validate_inputs(
        q=q,
        k=k,
        v=v,
        seq_offsets=seq_offsets,
        num_targets=num_targets,
        max_seq_len=N,
    )

    launcher = _compile_launcher(
        batch=batch,
        max_seq_len=N,
        num_heads=num_heads,
        head_dim=head_dim,
        hidden_dim=hidden_dim,
        causal=causal,
        has_targets=num_targets is not None,
        alpha=alpha,
        max_attn_len=max_attn_len,
        contextual_seq_len=contextual_seq_len,
        dtype_str=dtype_str,
        block_m=block_m,
        block_n=block_n,
        num_waves=num_waves,
        waves_per_eu=waves_per_eu,
        pingpong=pingpong,
    )

    # Contiguous whatever v's layout: the kernels store whole rows, and a cached
    # compiled handle is only valid for the out layout it was compiled with.
    out = torch.empty_like(v, memory_format=torch.contiguous_format)
    if num_targets is None:
        num_targets = torch.zeros(1, dtype=seq_offsets.dtype, device=out.device)

    launch_stream = torch.cuda.current_stream(q.device) if stream is None else stream
    if launch_stream.device != q.device:
        raise ValueError(f"`stream` must be on {q.device}, got {launch_stream.device}")
    with torch.cuda.device(q.device.index):
        _run_compiled(
            launcher,
            N,
            batch,
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            seq_offsets.contiguous(),
            num_targets.contiguous(),
            out,
            fx.Stream(launch_stream),
        )
    return out


def _validate_bwd_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dout: torch.Tensor,
    seq_offsets: torch.Tensor,
    num_targets: torch.Tensor | None,
    max_seq_len: int,
) -> tuple[int, int, int, int, str]:
    """Validate backward inputs, reusing the forward's q/k/v checks.

    dout is the upstream gradient of the forward output O, so it must match v's
    (total_tokens, num_heads, hidden_dim) shape and dtype exactly.
    """
    batch, num_heads, head_dim, hidden_dim, dtype_str = _validate_inputs(
        q=q,
        k=k,
        v=v,
        seq_offsets=seq_offsets,
        num_targets=num_targets,
        max_seq_len=max_seq_len,
    )

    if not dout.is_cuda:
        raise ValueError("flydsl_hstu_attention_bwd requires device tensors")
    if dout.device != q.device:
        raise ValueError("dout must reside on q's device")
    if dout.dim() != 3:
        raise ValueError(f"dout must be rank 3, got {tuple(dout.shape)}")
    if dout.shape != v.shape:
        raise ValueError(
            "dout must share v's shape (it is dO), got "
            f"dout={tuple(dout.shape)} v={tuple(v.shape)}"
        )
    if dout.dtype != v.dtype:
        raise ValueError(
            f"dout must share v's dtype, got dout={dout.dtype} v={v.dtype}"
        )

    return batch, num_heads, head_dim, hidden_dim, dtype_str


# Backward tuned-config plumbing. The backward is two single-writer, fully
# tile-parallel kernels: a fused dV+dK kernel (KV-owned, both reduce over the query
# index and share one S recompute) and dQ (Q-owned, reduces over the key index).
# The two kernels have *different* optimal tile configs, so the tuned CSV carries a `kernel`
# discriminator column ("dvdk" | "dq") and each resolves its own config independently.
# There is no dQ read-modify-write to synchronize and thus no sequence-parallel knob
# to tune.
_BWD_KERNEL_DVDK = "dvdk"
_BWD_KERNEL_DQ = "dq"
_BWD_KERNELS = (_BWD_KERNEL_DVDK, _BWD_KERNEL_DQ)

_BWD_CSV_COLUMNS: list[str] = [
    "arch",
    "dtype",
    "num_heads",
    "head_dim",
    "hidden_dim",
    "batch",
    "max_seq_len",
    "has_window",
    "has_contextual",
    "has_targets",
    "kernel",
    "block_m",
    "block_n",
    "num_waves",
    "waves_per_eu",
    "duration_us",
]

# Columns that identify the *problem* (everything except the tuned tile params +
# duration_us).
_BWD_TILE_COLUMNS = ("block_m", "block_n", "num_waves", "waves_per_eu")


@functools.lru_cache
def _bwd_tuned_config_map(tuned_file: str | None = None) -> dict[tuple, dict]:
    def _parse_row(row: dict) -> tuple[tuple, float, dict]:
        required = set(_BWD_CSV_COLUMNS)
        if not required.issubset(row.keys()):
            raise KeyError(f"missing columns: {required - set(row.keys())}")

        duration = float(row["duration_us"])

        problem_key = _problem_key(
            row["arch"],
            row["dtype"],
            row["num_heads"],
            row["head_dim"],
            row["hidden_dim"],
            row["batch"],
            row["max_seq_len"],
            row["has_window"],
            row["has_contextual"],
            row["has_targets"],
        )
        kernel = row["kernel"].strip().lower()
        if kernel not in _BWD_KERNELS:
            raise ValueError(
                f"unknown kernel discriminator {kernel!r} (expected one of {_BWD_KERNELS})"
            )
        kernel_config = {
            "block_m": int(row["block_m"]),
            "block_n": int(row["block_n"]),
            "num_waves": int(row["num_waves"]),
            "waves_per_eu": int(row["waves_per_eu"]),
        }
        # Key on (problem, kernel) so dVdK and dQ tune independently.
        return (problem_key, kernel), duration, kernel_config

    default_tuned_file = (
        Path(__file__).resolve().parents[2]
        / "configs"
        / "model_configs"
        / "hstu_attention_bwd_tuned.csv"
    )
    tuned_file_path: Path = Path(tuned_file) if tuned_file else default_tuned_file
    if not tuned_file_path.is_file():
        return {}

    config_map: dict = {}
    with tuned_file_path.open(mode="r", encoding="utf-8") as f:
        for row_idx, row in enumerate(csv.DictReader(f)):
            try:
                parsed = _parse_row(row)
            except (KeyError, ValueError, TypeError) as exc:
                logger.warning(
                    f"[FlyDSL HSTU Bwd] skipping invalid tuned row {row_idx} in {tuned_file_path}: {exc}"
                )
                continue

            problem_key, duration, kernel_config = parsed

            if duration <= 0.0:
                continue

            if problem_key not in config_map or duration < config_map[problem_key][0]:
                config_map[problem_key] = (duration, kernel_config)

    return {
        problem_key: kernel_config
        for problem_key, (_, kernel_config) in config_map.items()
    }


def _get_bwd_tuned_config(
    *,
    kernel: str,
    dtype_str: str,
    num_heads: int,
    head_dim: int,
    hidden_dim: int,
    batch: int,
    max_seq_len: int,
    max_attn_len: int,
    contextual_seq_len: int,
    has_targets: bool,
) -> dict:
    """Returns the tuned config for one backward kernel ("dvdk" | "dq"), if the
    CSV has an entry for this (problem, kernel)."""
    problem_key = _problem_key(
        get_rocm_arch(),
        dtype_str,
        num_heads,
        head_dim,
        hidden_dim,
        batch,
        max_seq_len,
        max_attn_len > 0,
        contextual_seq_len > 0,
        has_targets,
    )
    return _bwd_tuned_config_map().get((problem_key, kernel), {})


def _build_balance_perm(
    seq_offsets: torch.Tensor, groups: int = NUM_GRID_GROUPS
) -> torch.Tensor:
    """Group-aware sort-by-length permutation for the bwd grid.

    FlyDSL's grid uses `grid_group = block_id % NUM_GRID_GROUPS`, which partitions
    the batch into `groups` contiguous chunks. A *naive* descending sort would pile
    all the long sequences into one group and starve the rest (measured ~2.5x
    slower). Instead, deal the length-sorted sequences round-robin across the
    groups so every group gets a Sum(n^2)-balanced, longest-first (LPT) set. The
    kernel remaps `batch_idx = perm[batch_idx]`.

    Returns an int32 tensor `perm` of length B where `perm[slot]` is the sequence
    that grid slot should process. Falls back to identity when the group
    boundaries don't align to whole batches (B not divisible by `groups`).
    """
    lengths = seq_offsets[1:] - seq_offsets[:-1]
    B = int(lengths.numel())
    device = seq_offsets.device
    if B % groups != 0:
        return torch.arange(B, dtype=torch.int32, device=device)
    per = B // groups
    order = torch.argsort(lengths, descending=True)  # sequence indices, longest first
    rank = torch.arange(B, device=device)
    slot = (rank % groups) * per + (rank // groups)
    perm = torch.empty(B, dtype=torch.int32, device=device)
    perm[slot] = order.to(torch.int32)
    return perm


# Fallback tiles tried after the per-kernel pick, in descending size order. A
# hidden_dim that is not a multiple of 64 constrains the V DMA (the hidden_dim /
# vec_v lanes per row must divide the thread block), and on gfx950 the wider dwordx4
# DMA makes the dO tile divide a 4x larger pass -- num_waves is what buys back both,
# so these trade block size for a wave count that fits. The forward's equivalent map
# only has to cover 96/160/192; the backward streams a second (dO) tile, so more of
# the dim space needs a non-default wave count.
_BWD_FALLBACK_TILES = (
    (96, 48, 3, 0),
    (160, 80, 5, 0),
    (96, 64, 3, 0),
    (64, 64, 2, 0),
    (112, 112, 7, 0),
    (48, 96, 3, 0),
    (32, 32, 2, 0),
    (16, 16, 1, 0),
)


@functools.lru_cache(maxsize=1024)
def _get_bwd_default_config(
    kernel: str, *, head_dim: int, hidden_dim: int, arch: str | None = None
) -> dict:
    """Conservative heuristic default when no tuned entry exists.

    Picks the first candidate tile this (head_dim, hidden_dim, arch) actually
    validates for, so the fallback cannot advertise a config the kernel refuses to
    build. Per-kernel tuned CSV entries override the result; the per-kernel win
    comes from the tuned CSV, whose entries are validated per shape.

    The probe passes neutral values for the args that do not enter the tile
    geometry (head/batch counts, mask extents, alpha, seq len) -- only the dims,
    the tile, and the arch's DMA width and LDS budget do.
    """
    base = (
        (128, 32, 4, 0) if kernel == _BWD_KERNEL_DVDK else (64, 32, 4, 0)
    )  # historical pick, kept first so 64-aligned dims are unaffected
    candidates = (base, *_BWD_FALLBACK_TILES)
    last_error = None
    for block_m, block_n, num_waves, waves_per_eu in candidates:
        config = {
            "block_m": block_m,
            "block_n": block_n,
            "num_waves": num_waves,
            "waves_per_eu": waves_per_eu,
        }
        try:
            validate_hstu_attention_bwd(
                1,
                head_dim,
                hidden_dim,
                True,
                0,
                0,
                False,
                1.0,
                "bf16",
                512,
                arch=arch,
                **config,
            )
        except ValueError as e:
            last_error = e
            continue
        return config
    raise ValueError(
        f"no valid backward tile for head_dim={head_dim}, hidden_dim={hidden_dim} on "
        f"{arch or get_rocm_arch()}: none of the {len(candidates)} fallback tiles "
        f"validate (last: {last_error}). Pass an explicit block_m / block_n / "
        f"num_waves, or use a hidden_dim that is a multiple of 64."
    )


@functools.lru_cache(maxsize=16384)
def _compile_bwd_launcher(
    *,
    batch: int,
    max_seq_len: int,
    num_heads: int,
    head_dim: int,
    hidden_dim: int,
    causal: bool,
    has_targets: bool,
    alpha: float,
    max_attn_len: int,
    contextual_seq_len: int,
    dtype_str: str,
    block_m: int | None,
    block_n: int | None,
    num_waves: int | None,
    waves_per_eu: int | None,
    has_perm: bool = False,
) -> tuple[Callable, Callable]:
    """Builds the (dV+dK, dQ) launcher pair, resolving tuned -> default -> custom
    per kernel.

    Returns two launchers: the fused KV-owned kernel producing BOTH dV and dK from
    one S recompute (reducing over the query index) and the Q-owned kernel producing
    dQ. Each resolves its own tile config independently.
    """
    # Explicit overrides apply to BOTH kernels (this is what the block-size
    # override tests and the tuner's per-kernel timing rely on).
    custom_config: dict = {
        "block_m": block_m,
        "block_n": block_n,
        "num_waves": num_waves,
        "waves_per_eu": waves_per_eu,
    }
    custom_config = {k: v for k, v in custom_config.items() if v is not None}

    def _resolve(kernel: str) -> dict:
        # Precedence per kernel: explicit override > tuned CSV entry > default.
        tuned_config = _get_bwd_tuned_config(
            kernel=kernel,
            dtype_str=dtype_str,
            num_heads=num_heads,
            head_dim=head_dim,
            hidden_dim=hidden_dim,
            batch=batch,
            max_seq_len=max_seq_len,
            max_attn_len=max_attn_len,
            contextual_seq_len=contextual_seq_len,
            has_targets=has_targets,
        )
        return {
            **_get_bwd_default_config(kernel, head_dim=head_dim, hidden_dim=hidden_dim),
            **tuned_config,
            **custom_config,
        }

    common_kwargs = {
        "num_heads": num_heads,
        "head_dim": head_dim,
        "hidden_dim": hidden_dim,
        "causal": causal,
        "max_attn_len": max_attn_len,
        "contextual_seq_len": contextual_seq_len,
        "has_targets": has_targets,
        "alpha": alpha,
        "dtype_str": dtype_str,
        "max_seq_len": max_seq_len,
        "has_perm": has_perm,
    }
    dvdk_config = _resolve(_BWD_KERNEL_DVDK)
    dq_config = _resolve(_BWD_KERNEL_DQ)

    dvdk_launcher = build_hstu_attention_bwd_dvdk(**common_kwargs, **dvdk_config)
    dq_launcher = build_hstu_attention_bwd_dq(**common_kwargs, **dq_config)
    return dvdk_launcher, dq_launcher


def flydsl_hstu_attention_bwd(
    N: int,
    alpha: float,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dout: torch.Tensor,
    seq_offsets: torch.Tensor,
    causal: bool,
    num_targets: torch.Tensor | None,
    max_attn_len: int,
    contextual_seq_len: int,
    *,
    block_m: int | None = None,
    block_n: int | None = None,
    num_waves: int | None = None,
    waves_per_eu: int | None = None,
    sort_by_length: bool = True,
    stream: torch.cuda.Stream | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """HSTU attention backward: returns (dq, dk, dv).

    Recomputes S = alpha*Q*K^T and sigma from Q,K (nothing is stashed by the
    forward), then dV = A^T dO, dS = M .* (1/N) sigma(1+S(1-sigma)) .* (dO V^T),
    dQ = alpha dS K, dK = alpha dS^T Q. Mirrors the forward's conventions
    (causal-only, {f16,bf16}, alpha-in-score, 1/N on dS, fast-math SiLU).
    """
    batch, num_heads, head_dim, hidden_dim, dtype_str = _validate_bwd_inputs(
        q=q,
        k=k,
        v=v,
        dout=dout,
        seq_offsets=seq_offsets,
        num_targets=num_targets,
        max_seq_len=N,
    )

    # Two single-writer kernels (no atomics): the fused dV+dK kernel reduces over
    # the query index (KV-owned) and produces both families from one S recompute;
    # dQ reduces over the key index (Q-owned).
    # Config precedence: explicit overrides > per-kernel tuned CSV > default heuristic.
    dvdk_launcher, dq_launcher = _compile_bwd_launcher(
        batch=batch,
        max_seq_len=N,
        num_heads=num_heads,
        head_dim=head_dim,
        hidden_dim=hidden_dim,
        causal=causal,
        has_targets=num_targets is not None,
        alpha=alpha,
        max_attn_len=max_attn_len,
        contextual_seq_len=contextual_seq_len,
        dtype_str=dtype_str,
        block_m=block_m,
        block_n=block_n,
        num_waves=num_waves,
        waves_per_eu=waves_per_eu,
        has_perm=sort_by_length,
    )

    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)

    nt = num_targets
    if nt is None:
        nt = torch.zeros(1, dtype=seq_offsets.dtype, device=v.device)

    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    do_c = dout.contiguous()
    so_c = seq_offsets.contiguous()
    nt_c = nt.contiguous()

    # Optional group-aware sort-by-length load balancing (see _build_balance_perm).
    # A dummy 1-elem perm is passed (and never indexed) when disabled.
    if sort_by_length:
        perm_c = _build_balance_perm(so_c).contiguous()
    else:
        perm_c = torch.zeros(1, dtype=torch.int32, device=v.device)

    launch_stream = torch.cuda.current_stream(q.device) if stream is None else stream
    if launch_stream.device != q.device:
        raise ValueError(f"`stream` must be on {q.device}, got {launch_stream.device}")
    with torch.cuda.device(q.device.index):
        _run_compiled(
            dvdk_launcher,
            batch,
            q_c,
            k_c,
            v_c,
            do_c,
            so_c,
            nt_c,
            perm_c,
            dv,
            dk,
            fx.Stream(launch_stream),
        )
        _run_compiled(
            dq_launcher,
            batch,
            q_c,
            k_c,
            v_c,
            do_c,
            so_c,
            nt_c,
            perm_c,
            dq,
            fx.Stream(launch_stream),
        )
    return dq, dk, dv


def _make_bwd_kernel_runners(
    N: int,
    alpha: float,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dout: torch.Tensor,
    seq_offsets: torch.Tensor,
    causal: bool,
    num_targets: torch.Tensor | None,
    max_attn_len: int,
    contextual_seq_len: int,
    *,
    block_m: int | None = None,
    block_n: int | None = None,
    num_waves: int | None = None,
    waves_per_eu: int | None = None,
    sort_by_length: bool = True,
    stream: torch.cuda.Stream | None = None,
) -> dict:
    """Tuning/profiling helper: build the (dV+dK, dQ) launcher pair with an
    explicit tile config forced on both, and return, per kernel, a zero-arg
    callable that launches ONLY that kernel plus the output tensors it writes:
    {"dvdk": (fn, (dv, dk)), "dq": (fn, (dq,))}.

    This lets the tuner time the two backward kernels independently (they have
    different optimal configs) without going through the public entry point,
    which always launches both, and read back each kernel's output so a config
    that compiles but computes garbage can be rejected before it is timed. Not
    part of the public API.
    """
    batch, num_heads, head_dim, hidden_dim, dtype_str = _validate_bwd_inputs(
        q=q,
        k=k,
        v=v,
        dout=dout,
        seq_offsets=seq_offsets,
        num_targets=num_targets,
        max_seq_len=N,
    )
    dvdk_launcher, dq_launcher = _compile_bwd_launcher(
        batch=batch,
        max_seq_len=N,
        num_heads=num_heads,
        head_dim=head_dim,
        hidden_dim=hidden_dim,
        causal=causal,
        has_targets=num_targets is not None,
        alpha=alpha,
        max_attn_len=max_attn_len,
        contextual_seq_len=contextual_seq_len,
        dtype_str=dtype_str,
        block_m=block_m,
        block_n=block_n,
        num_waves=num_waves,
        waves_per_eu=waves_per_eu,
        has_perm=sort_by_length,
    )

    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)

    nt = num_targets
    if nt is None:
        nt = torch.zeros(1, dtype=seq_offsets.dtype, device=v.device)

    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    do_c = dout.contiguous()
    so_c = seq_offsets.contiguous()
    nt_c = nt.contiguous()

    if sort_by_length:
        perm_c = _build_balance_perm(so_c).contiguous()
    else:
        perm_c = torch.zeros(1, dtype=torch.int32, device=v.device)

    launch_stream = torch.cuda.current_stream(q.device) if stream is None else stream
    if launch_stream.device != q.device:
        raise ValueError(f"`stream` must be on {q.device}, got {launch_stream.device}")

    def run_dvdk():
        with torch.cuda.device(q.device.index):
            _run_compiled(
                dvdk_launcher,
                batch,
                q_c,
                k_c,
                v_c,
                do_c,
                so_c,
                nt_c,
                perm_c,
                dv,
                dk,
                fx.Stream(launch_stream),
            )

    def run_dq():
        with torch.cuda.device(q.device.index):
            _run_compiled(
                dq_launcher,
                batch,
                q_c,
                k_c,
                v_c,
                do_c,
                so_c,
                nt_c,
                perm_c,
                dq,
                fx.Stream(launch_stream),
            )

    return {
        _BWD_KERNEL_DVDK: (run_dvdk, (dv, dk)),
        _BWD_KERNEL_DQ: (run_dq, (dq,)),
    }


class FlydslHstuAttention(torch.autograd.Function):
    """Differentiable HSTU attention: FlyDSL forward + backward as one autograd op.

    Mirrors the Triton `_AttentionFunction`. forward calls
    `flydsl_hstu_attention_fwd`; backward calls `flydsl_hstu_attention_bwd` (which
    launches the KV-owned dV/dK kernel and the Q-owned dQ kernel) and returns grads
    for (q, k, v) only, with None for the non-tensor / non-differentiable args.
    """

    @staticmethod
    def forward(
        ctx,
        N: int,
        alpha: float,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        seq_offsets: torch.Tensor,
        causal: bool,
        num_targets: torch.Tensor | None,
        max_attn_len: int,
        contextual_seq_len: int,
    ) -> torch.Tensor:
        # Supports only the causal and hstu (causal + targets) masks; reject here
        # rather than in backward.
        if not causal:
            raise ValueError("flydsl_hstu_attention requires causal=True")

        saved_tensors = [q, k, v, seq_offsets]
        if num_targets is not None:
            saved_tensors.append(num_targets)
        ctx.save_for_backward(*saved_tensors)
        ctx.N = N
        ctx.alpha = alpha
        ctx.causal = causal
        ctx.has_targets = num_targets is not None
        ctx.max_attn_len = max_attn_len
        ctx.contextual_seq_len = contextual_seq_len
        return flydsl_hstu_attention_fwd(
            N,
            alpha,
            q,
            k,
            v,
            seq_offsets,
            causal,
            num_targets,
            max_attn_len,
            contextual_seq_len,
        )

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        with torch.inference_mode():
            q, k, v, seq_offsets = ctx.saved_tensors[:4]
            num_targets = ctx.saved_tensors[4] if ctx.has_targets else None
            dq, dk, dv = flydsl_hstu_attention_bwd(
                ctx.N,
                ctx.alpha,
                q,
                k,
                v,
                dout,
                seq_offsets,
                ctx.causal,
                num_targets,
                ctx.max_attn_len,
                ctx.contextual_seq_len,
            )
        # Grad positions match forward args:
        # (N, alpha, q, k, v, seq_offsets, causal, num_targets, max_attn_len, contextual_seq_len)
        return None, None, dq, dk, dv, None, None, None, None, None


def flydsl_hstu_attention(
    N: int,
    alpha: float,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_offsets: torch.Tensor,
    causal: bool,
    num_targets: torch.Tensor | None = None,
    max_attn_len: int = 0,
    contextual_seq_len: int = 0,
) -> torch.Tensor:
    """Drop-in differentiable HSTU attention (FlyDSL fwd + bwd via autograd)."""
    return FlydslHstuAttention.apply(
        N,
        alpha,
        q,
        k,
        v,
        seq_offsets,
        causal,
        num_targets,
        max_attn_len,
        contextual_seq_len,
    )
