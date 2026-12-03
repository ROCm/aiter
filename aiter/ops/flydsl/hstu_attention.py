# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""High-level FlyDSL HSTU attention API."""

from __future__ import annotations

import csv
import functools
import os
import weakref
from collections.abc import Callable
from pathlib import Path

import flydsl.expr as fx
import torch
from flydsl.runtime.device import get_rocm_arch

from aiter import logger
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.ops.flydsl.kernels.hstu.hstu_attention_bwd import (
    balanced_tile_groups,
    build_hstu_attention_bwd,
    build_hstu_attention_bwd_dq_reduce,
    build_partial_offsets,
    build_reduce_map,
    reduce_blocks_per_seq,
    slot_rows,
    span_scratch_rows,
    validate_hstu_attention_bwd,
)
from aiter.ops.flydsl.kernels.hstu.hstu_attention_bwd_fallback_dq import (
    build_hstu_attention_bwd_dq,
)
from aiter.ops.flydsl.kernels.hstu.hstu_attention_bwd_fallback_dvdk import (
    NUM_GRID_GROUPS,
    build_hstu_attention_bwd_dvdk,
    validate_hstu_attention_bwd_fallback,
)
from aiter.ops.flydsl.kernels.hstu.hstu_attention_fwd import (
    build_hstu_attention_fwd,
    validate_hstu_attention_fwd,
)
from aiter.ops.triton.utils.common_utils import prev_power_of_2

from .kernels.tensor_shim import _run_compiled, get_dtype_str

__all__ = [
    "FlydslHstuAttention",
    "flydsl_hstu_attention",
    "flydsl_hstu_attention_bwd",
    "flydsl_hstu_attention_fwd",
]


_GPU_ARCH = get_rocm_arch()


def _str2bool(v: bool | str) -> bool:
    # Avoid utility.dtypes here because its imports require the AOT module to exist.
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    if v.lower() in ("no", "false", "f", "n", "0"):
        return False
    raise ValueError(f"Boolean value expected, got {v!r}.")


# Tuned forward-kernel CSV schema.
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
    "block_m",
    "block_n",
    "num_waves",
    "waves_per_eu",
    "duration",
]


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
    def _parse_row(row: dict) -> tuple[tuple, float, dict]:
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
        kernel_config = {
            "block_m": int(row["block_m"]),
            "block_n": int(row["block_n"]),
            "num_waves": int(row["num_waves"]),
            "waves_per_eu": int(row["waves_per_eu"]),
        }
        return (
            problem_key,
            duration,
            kernel_config,
        )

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
        for row_idx, row in enumerate(csv.DictReader(f)):
            try:
                problem_key, duration, kernel_config = _parse_row(row)
            except (KeyError, ValueError, TypeError) as exc:
                logger.warning(
                    f"[FlyDSL HSTU Fwd] skipping invalid tuned row {row_idx} in {tuned_file}: {exc}"
                )
                continue

            if duration <= 0.0:
                continue

            if problem_key not in config_map or duration < config_map[problem_key][0]:
                config_map[problem_key] = (duration, kernel_config)

    return {
        problem_key: kernel_config
        for problem_key, (_, kernel_config) in config_map.items()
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
    """Return the tuned forward config for this problem, if present."""

    problem_key = _problem_key(
        _GPU_ARCH,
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
    """Return a forward config for problems without a tuned entry."""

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

    # These dimensions need non-default wave counts to divide the K/V DMA pass.
    non_64_divisible_map = {
        96: (96, 48, 3, 0),
        160: (160, 80, 5, 0),
        192: (96, 48, 3, 0),
    }
    if hidden_dim in non_64_divisible_map:
        return as_dict(*non_64_divisible_map[hidden_dim])

    # Select by the padded K stride used by the swizzled LDS tile.
    head_dim_k = ((head_dim + 63) // 64) * 64
    dim = max(hidden_dim, head_dim_k)
    if dim >= 256:
        return as_dict(128, 16, 4, 0)
    if dim >= 192:
        return as_dict(128, 32, 4, 2)
    if dim >= 128:
        return as_dict(128, 64, 4, 2)
    return as_dict(128, 32, 4, 2)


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
) -> Callable:
    custom_config: dict = {
        "block_m": block_m,
        "block_n": block_n,
        "num_waves": num_waves,
        "waves_per_eu": waves_per_eu,
    }
    custom_config = {k: v for k, v in custom_config.items() if v is not None}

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

    default_config = _get_default_config(
        hidden_dim=hidden_dim,
        head_dim=head_dim,
    )

    kernel_config = {
        **default_config,
        **tuned_config,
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


def _enter_launch_stream(
    stream: torch.cuda.Stream | None, *inputs: torch.Tensor | None
) -> torch.cuda.Stream:
    """Return the stream to launch on, ordered after the caller's current stream.

    Callers must allocate every temporary and output under
    `torch.cuda.stream(<returned stream>)`. The caching allocator recycles a
    freed block on the stream it was allocated on, so a temporary allocated on
    the current stream could be reused while the launch stream still reads it.
    """
    device = inputs[0].device
    current_stream = torch.cuda.current_stream(device)
    launch_stream = current_stream if stream is None else stream
    if launch_stream.device != device:
        raise ValueError(f"`stream` must be on {device}, got {launch_stream.device}")
    if launch_stream != current_stream:
        # The inputs may still be being produced on the caller's stream, and
        # the caller may free them while `launch_stream` still reads them.
        launch_stream.wait_stream(current_stream)
        for t in inputs:
            if t is not None:
                t.record_stream(launch_stream)
    return launch_stream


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
    stream: torch.cuda.Stream | None = None,
) -> torch.Tensor:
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
    )

    launch_stream = _enter_launch_stream(stream, q, k, v, seq_offsets, num_targets)
    with torch.cuda.device(q.device.index), torch.cuda.stream(launch_stream):
        out = torch.empty_like(v)
        if num_targets is None:
            num_targets = torch.zeros(1, dtype=seq_offsets.dtype, device=out.device)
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
    """Validate backward inputs with the shared q/k/v checks.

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

    metadata = {"seq_offsets": seq_offsets}
    if num_targets is not None:
        metadata["num_targets"] = num_targets
    for name, t in metadata.items():
        if t.dim() != 1:
            raise ValueError(f"{name} must be rank 1, got {tuple(t.shape)}")
        if t.dtype not in _BWD_METADATA_DTYPES:
            raise ValueError(f"{name} must be int32 or int64, got {t.dtype}")
    # The kernels address token rows with 32-bit positions.
    if q.shape[0] > torch.iinfo(torch.int32).max:
        raise ValueError(f"total tokens must fit in int32, got {q.shape[0]}")

    if os.environ.get("AITER_HSTU_VALIDATE", "0").lower() in ("1", "true"):
        _validate_bwd_metadata_values(
            seq_offsets, num_targets, total_tokens=q.shape[0], max_seq_len=max_seq_len
        )

    return batch, num_heads, head_dim, hidden_dim, dtype_str


_BWD_METADATA_DTYPES = (torch.int32, torch.int64)


def _validate_bwd_metadata_values(
    seq_offsets: torch.Tensor,
    num_targets: torch.Tensor | None,
    *,
    total_tokens: int,
    max_seq_len: int,
) -> None:
    """Check the metadata VALUES the kernels trust, behind AITER_HSTU_VALIDATE=1.

    Off by default: reading the verdict back synchronises the host with the
    device, which costs ~100 us per call (several times a small inference
    call) and is illegal during CUDA graph capture.
    """
    # int64 throughout: the two tensors may differ in width, and narrowing an
    # int64 to int32 would wrap an out-of-range value into a valid-looking one.
    seq_offsets = seq_offsets.to(torch.int64)
    lengths = seq_offsets.diff()
    checks = {
        "seq_offsets[0] must be 0": seq_offsets[0] != 0,
        f"seq_offsets[-1] must equal the token count ({total_tokens})": (
            seq_offsets[-1] != total_tokens
        ),
        "seq_offsets must be non-decreasing": (lengths < 0).any(),
        f"sequence lengths must not exceed max_seq_len ({max_seq_len})": (
            lengths > max_seq_len
        ).any(),
    }
    if num_targets is not None:
        targets = num_targets.to(torch.int64)
        checks["num_targets must be non-negative"] = (targets < 0).any()
        checks["num_targets must not exceed each sequence's length"] = (
            targets > lengths
        ).any()
    failed = torch.stack(list(checks.values())).tolist()
    errors = [msg for msg, bad in zip(checks, failed) if bad]
    if errors:
        raise ValueError("invalid hstu metadata: " + "; ".join(errors))


# The default backward is the fused dV/dK/dQ ping-pong kernel: all three
# gradients in one KV-owned pass, with dQ as a split-K partial that `dq_reduce`
# then sums. It runs whenever its gate accepts the shape and its scratch fits;
# AITER_HSTU_BWD_FUSED=0 or `fused=False` opts out.
#
# Everything else -- fp16, gfx950, head_dim != 64, a contextual prefix, more
# heads than the reduction serves, explicit fallback tiles, or a scratch that
# does not fit -- runs the fallback pair: dV/dK owns KV rows, dQ owns query
# rows, and each single-writer kernel has an independent tuned configuration.
# CSV tags identify the two kernels.
_BWD_KERNEL_DVDK = "dvdk"
_BWD_KERNEL_DQ = "dq"
_BWD_KERNELS = (
    _BWD_KERNEL_DVDK,
    _BWD_KERNEL_DQ,
)
# The only tile the fused kernel is built for: 8 waves give 2 per SIMD inside
# one barrier domain, and BLOCK_M quantises to 128 (8 waves x MFMA_M 16), so 256
# and 384 are the only candidates -- and 384 spills.
_BWD_FUSED_TILES = {
    "block_m": 256,
    "block_n": 16,
    "num_waves": 8,
    "waves_per_eu": 2,
}
# Fraction of the reachable memory (`_fused_scratch_budget`) the fp32 split-K
# scratch and its carry may claim; the remainder is torch's allocator slack.
_BWD_FUSED_MEM_BUDGET = 0.8
# Fraction of the device's TOTAL memory the scratch and carry may claim however
# much is free (`_fused_scratch_cap`). On an idle MI300X this keeps the G that
# the free-memory budget alone picks at N=16384, d=64, B=1024: G=2 at H=4 and
# G=5 at H=8, so the default timings do not change.
_BWD_FUSED_SCRATCH_CAP = 0.5
# Most kv-chunking passes the automatic plan uses. Every pass adds a serialised
# reduction, and on MI300X (N=16384, d=64) the fused path stops beating the
# fallback pair between G=16 and G=24 at B=1024 and near G=16 at B=120; up to
# G=12 it stays at least 5% ahead. Past this, the dispatch runs the pair.
_BWD_FUSED_MAX_GROUPS = 12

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

# Tile columns are excluded from the backward problem key.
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
    """Return a backward kernel's tuned config, if present."""
    problem_key = _problem_key(
        _GPU_ARCH,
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
    """Balance quadratic sequence work across contiguous grid groups.

    Sequences are sorted by length, then dealt across groups in alternating
    directions, so long and short sequences spread across the hardware groups.
    `perm[slot]` is the sequence processed by that grid slot. Unaligned batches
    use identity order because group boundaries split the deal.
    """
    lengths = seq_offsets[1:] - seq_offsets[:-1]
    B = int(lengths.numel())
    if B % groups != 0:
        return torch.arange(B, dtype=torch.int32, device=seq_offsets.device)
    # Row r of the deal is round r, longest first; odd rounds run backwards.
    deal = torch.argsort(lengths, descending=True).to(torch.int32).view(-1, groups)
    deal[1::2] = deal[1::2].flip(1)
    return deal.t().reshape(-1)


# Fallbacks trade tile size for wave counts that satisfy K/V and dO DMA divisibility.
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
    """Return the first fallback tile valid for these dimensions and architecture."""
    base = (128, 32, 4, 0) if kernel == _BWD_KERNEL_DVDK else (64, 32, 4, 0)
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
            validate_hstu_attention_bwd_fallback(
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
    """Build dV/dK and dQ launchers with independent kernel configurations.

    Explicit overrides take precedence over tuned entries and defaults.
    """
    # Explicit overrides apply to both kernels.
    custom_config: dict = {
        "block_m": block_m,
        "block_n": block_n,
        "num_waves": num_waves,
        "waves_per_eu": waves_per_eu,
    }
    custom_config = {k: v for k, v in custom_config.items() if v is not None}

    def _resolve(kernel: str) -> dict:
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
    dvdk_launcher = build_hstu_attention_bwd_dvdk(
        **common_kwargs, **_resolve(_BWD_KERNEL_DVDK)
    )
    dq_launcher = build_hstu_attention_bwd_dq(
        **common_kwargs, **_resolve(_BWD_KERNEL_DQ)
    )
    return dvdk_launcher, dq_launcher


@functools.cache
def _fused_arch_and_cus() -> tuple[str, int]:
    """(arch, CU count) for the fused gate, from aiter's chip_info.

    `get_cu_num` asserts one CU count per node, so a node mixing gfx942
    products reports 0 CUs here and the gate keeps it on the fallback pair.
    """
    try:
        num_cus = get_cu_num()
    except (AssertionError, RuntimeError):
        num_cus = 0
    return get_gfx_runtime(), num_cus


def _resolve_bwd_fused_config(
    *,
    dtype_str: str,
    num_heads: int,
    head_dim: int,
    hidden_dim: int,
    max_seq_len: int,
    causal: bool,
    has_targets: bool,
    alpha: float,
    max_attn_len: int,
    contextual_seq_len: int,
    custom_config: dict,
    fused: bool | None,
) -> dict | None:
    """The fused kernel's config for this problem, or None to use dvdk + dq.

    `fused` is the caller's explicit request: None uses the fused kernel
    wherever its gate accepts the shape (unless AITER_HSTU_BWD_FUSED=0), True
    *requires* it and re-raises the gate's error rather than falling back, False
    never uses it. True exists because the default degrades to the fallback pair
    silently, which is how a benchmark ends up timing a kernel it did not ask
    for.

    Under CUDA graph capture the fallback pair runs: the fused path plans its
    scratch from sequence lengths read back to the host, which a capture
    cannot do.
    """
    if fused is False:
        return None
    if fused is None and os.environ.get("AITER_HSTU_BWD_FUSED", "").lower() in (
        "0",
        "false",
    ):
        return None
    if torch.cuda.is_current_stream_capturing():
        if fused is True:
            raise RuntimeError(
                "hstu bwd fused cannot run under CUDA graph capture: it reads "
                "the sequence lengths back to the host to plan its scratch. "
                "Use fused=None or fused=False to capture the fallback pair."
            )
        return None

    # The fused kernel has exactly one tile, so it takes no tuned-CSV rows.
    # Explicit tiles are the fallback pair's, so any that differ fail the gate.
    config = {**_BWD_FUSED_TILES, **custom_config}
    arch, num_cus = _fused_arch_and_cus()
    try:
        validate_hstu_attention_bwd(
            num_heads,
            head_dim,
            hidden_dim,
            causal,
            max_attn_len,
            contextual_seq_len,
            has_targets,
            alpha,
            dtype_str,
            max_seq_len,
            **config,
            arch=arch,
            num_cus=num_cus,
        )
    except ValueError as exc:
        if fused is True:
            raise
        logger.debug("hstu bwd fused not applicable, using dvdk + dq: %s", exc)
        return None
    return config


def _fused_scratch_budget(device: torch.device) -> float:
    """Bytes the split-K scratch and carry may plan for on `device`.

    Free device memory plus the cached segments with nothing live in them,
    which an allocation can reuse whole or the allocator can hand back. The free
    pieces of a partly-used segment are neither: they fit the scratch only if a
    single piece already does, and they never return to the driver.
    """
    free, _total = torch.cuda.mem_get_info(device)
    stats = torch.cuda.memory_stats(device)
    releasable = (
        stats.get("reserved_bytes.all.current", 0)
        - stats.get("allocated_bytes.all.current", 0)
        - stats.get("inactive_split_bytes.all.current", 0)
    )
    return (free + max(releasable, 0)) * _BWD_FUSED_MEM_BUDGET


def _fused_scratch_cap(device: torch.device) -> float:
    """Most bytes the split-K scratch and carry may ever take on `device`.

    AITER_HSTU_BWD_FUSED_SCRATCH_GB sets it in GB (1e9 bytes); otherwise it is
    `_BWD_FUSED_SCRATCH_CAP` of the device's total memory.
    """
    cap_gb = os.environ.get("AITER_HSTU_BWD_FUSED_SCRATCH_GB")
    if cap_gb:
        return float(cap_gb) * 1e9
    total = torch.cuda.get_device_properties(device).total_memory
    return total * _BWD_FUSED_SCRATCH_CAP


def _plan_fused_groups(
    counts: list[int],
    *,
    block_m: int,
    num_heads: int,
    head_dim: int,
    max_seq_len: int,
    total_tokens: int,
    groups: int | str,
    device: torch.device,
) -> tuple[int, list, torch.Tensor, torch.Tensor]:
    """Chunk the kv tiles into passes that fit, and allocate the scratch.

    `counts` holds each kv tile's scratch rows on the host. Returns
    `(G, spans, dq_part, dq_carry)`.

    The fp32 partials dominate the fused path's memory, so the kv tiles are
    chunked into G passes over ONE reused buffer. `groups="auto"` takes the
    SMALLEST G that fits: every extra pass adds a fully serialised reduction
    (reduce(g) must finish before fused(g+1) overwrites the scratch) plus carry
    traffic, which exists only at G > 1 and costs 2*(G-1) passes over L*H*D
    fp32.

    The footprint is bounded by `_fused_scratch_cap`, a fixed share of the
    device, so it does not grow with whatever memory happens to be free. If
    no G up to `_BWD_FUSED_MAX_GROUPS` fits, this raises MemoryError and the
    dispatch runs the fallback pair, which beats the fused path from there on.

    Below the cap, memory is settled by ATTEMPTING, not by predicting: the
    estimate cannot see how the reachable memory is laid out, while the scratch
    is one large contiguous block. So: estimate, try, and on OOM step G up.

    The estimate has to stay on the safe side, because a failed attempt is far
    from free: the allocator first releases every whole cached segment --
    including the previous call's scratch, the one block this call could have
    reused -- and the planner then reallocates it, several hundred ms per call
    at deployment sizes. Hence `_fused_scratch_budget` ignores the free pieces
    of partly-used segments.
    """
    n_kv_tiles = len(counts)
    elems = num_heads * head_dim
    if groups != "auto" and not 1 <= int(groups) <= n_kv_tiles:
        # Past n_kv_tiles the split cannot give every group a tile, and the
        # spans come back overlapping rather than empty -- a silently wrong
        # reduction instead of a failed one.
        raise ValueError(
            f"fused_groups must be in 1..{n_kv_tiles} (kv tiles at "
            f"max_seq_len={max_seq_len}, block_m={block_m}), got {groups}"
        )

    def _plan(g):
        spans = balanced_tile_groups(counts, g)
        rows = span_scratch_rows(counts, spans)
        carry_rows = 0 if g == 1 else total_tokens
        return spans, rows, (rows + carry_rows) * elems * 4

    if groups != "auto":
        candidates = [int(groups)]
    else:
        max_groups = min(n_kv_tiles, _BWD_FUSED_MAX_GROUPS)
        cap = _fused_scratch_cap(device)
        budget = min(cap, _fused_scratch_budget(device))
        first = next(
            (g for g in range(1, max_groups + 1) if _plan(g)[2] <= budget),
            None,
        )
        if first is None:
            smallest = _plan(max_groups)[2]
            if smallest > cap:
                raise MemoryError(
                    f"hstu bwd fused: {max_groups} passes still need "
                    f"{smallest / 1e9:.1f} GB, over the {cap / 1e9:.1f} GB "
                    f"scratch cap (AITER_HSTU_BWD_FUSED_SCRATCH_GB); more "
                    f"passes would be slower than the fallback pair"
                )
            first = max_groups
        candidates = list(range(first, max_groups + 1))

    last_error = None
    for g in candidates:
        spans, rows, _nbytes = _plan(g)
        dq_part = dq_carry = None
        try:
            # `empty`, not `zeros`: the reduction reads only rows the fused
            # kernel wrote. Each slot is sized to exactly the q rows its tile
            # serves and the kernel stores every one of them; the reduction
            # clamps row indices to seq_len-1 and, under a window, never
            # reads past a slot. Keep the two in step or restore the memset.
            dq_part = torch.empty(rows, elems, dtype=torch.float32, device=device)
            # The carry needs no memset either: pass 0 (`first_pass`) never
            # reads it and writes every token row before a later pass does.
            dq_carry = torch.empty(
                1 if g == 1 else total_tokens,
                1 if g == 1 else elems,
                dtype=torch.float32,
                device=device,
            )
        except torch.cuda.OutOfMemoryError as exc:
            # The allocator has already released its free cached segments
            # before raising, so stepping G up is the only thing left to do.
            last_error = str(exc)
            dq_part = dq_carry = None
            continue
        return g, spans, dq_part, dq_carry

    raise MemoryError(
        f"hstu bwd fused: no kv-chunking in {candidates[0]}..{candidates[-1]} "
        f"fits -- the smallest pass still needs "
        f"{_plan(candidates[-1])[2] / 1e9:.1f} GB "
        f"({last_error})"
    )


# The fused planner's host copy of the per-tile row counts and the reduction
# grid, cached so that only the FIRST backward of a training step reads the
# sequence lengths back. Every HSTU layer of a step shares the same metadata
# tensors, so later layers queue their work without waiting for the GPU. The
# key includes the tensors' ids, so several metadata sets in flight at once
# (microbatches, sequence streams) each keep their own entry.
#
# An entry is valid only for the very tensor objects it was read from, at the
# version they had then: a weak reference rules out a freed tensor whose
# address was reused, and the version counter rules out an in-place update.
# Inference tensors have no version counter, so they are never cached.
_HOST_PLAN_CACHE: dict[tuple, tuple] = {}
_HOST_PLAN_CACHE_SIZE = 8


def _plan_stamp(t: torch.Tensor | None):
    return None if t is None else (t.data_ptr(), t._version)


def _plan_cacheable(*tensors: torch.Tensor | None) -> bool:
    return not any(t is not None and t.is_inference() for t in tensors)


def _cached_host_plan(key, seq_offsets, num_targets) -> list | None:
    entry = _HOST_PLAN_CACHE.get(key)
    if entry is None or not _plan_cacheable(seq_offsets, num_targets):
        return None
    so_ref, nt_ref, stamps, host = entry
    same_targets = num_targets is None if nt_ref is None else nt_ref() is num_targets
    if (
        so_ref() is seq_offsets
        and same_targets
        and stamps == (_plan_stamp(seq_offsets), _plan_stamp(num_targets))
    ):
        return host
    return None


def _store_host_plan(key, seq_offsets, num_targets, host: list) -> None:
    if not _plan_cacheable(seq_offsets, num_targets):
        return
    _HOST_PLAN_CACHE.pop(key, None)
    while len(_HOST_PLAN_CACHE) >= _HOST_PLAN_CACHE_SIZE:
        _HOST_PLAN_CACHE.pop(next(iter(_HOST_PLAN_CACHE)))
    _HOST_PLAN_CACHE[key] = (
        weakref.ref(seq_offsets),
        None if num_targets is None else weakref.ref(num_targets),
        (_plan_stamp(seq_offsets), _plan_stamp(num_targets)),
        host,
    )


def _make_bwd_fused_runners(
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
    config: dict | None = None,
    sort_by_length: bool = True,
    groups: int | str = "auto",
    stream: torch.cuda.Stream | None = None,
) -> dict:
    """Build the fused kernel's phase runners, for the dispatch and for tuning.

    Returns ``{"fused": fn, "dq_reduce": fn, "all": fn, "fused_pass": fn(g),
    "reduce_pass": fn(g), "outputs": (dq, dk, dv), "groups": G,
    "spans": [(lo, hi), ...], "scratch": tensor, "offsets": [tensor, ...],
    "scratch_bytes": int, "carry_bytes": int, "reduce_bytes": int}``.

    `all` interleaves the passes -- fused(0), reduce(0), fused(1), ... -- which
    is the only order that produces correct gradients: reduce(g) must finish
    before fused(g+1) overwrites the shared scratch. `fused` and `dq_reduce`
    run every pass of ONE phase back to back. At G > 1 that is only meaningful
    for timing, and leaves `outputs` wrong until `all` runs again.

    All work, including this function's own preparation, is queued on `stream`
    (default: the current stream), after the work already queued on the
    current stream. The outputs and temporaries are allocated on `stream`; a
    caller consuming the outputs on another stream must synchronise first.

    dV/dK come straight out of the fused kernel. dQ is accumulated over each
    workgroup's KV range into an fp32 HBM scratch and summed by the reduction.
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
    has_targets = num_targets is not None
    if config is None:
        # A direct caller asked for this kernel by name, so the gate raises
        # rather than silently handing back the dvdk + dq pair.
        config = _resolve_bwd_fused_config(
            dtype_str=dtype_str,
            num_heads=num_heads,
            head_dim=head_dim,
            hidden_dim=hidden_dim,
            max_seq_len=N,
            causal=causal,
            has_targets=has_targets,
            alpha=alpha,
            max_attn_len=max_attn_len,
            contextual_seq_len=contextual_seq_len,
            custom_config={},
            fused=True,
        )

    arch, num_cus = _fused_arch_and_cus()
    fused_launcher = build_hstu_attention_bwd(
        num_heads,
        head_dim,
        hidden_dim,
        causal,
        max_attn_len,
        contextual_seq_len,
        has_targets,
        alpha,
        dtype_str,
        max_seq_len=N,
        has_perm=sort_by_length,
        **config,
        arch=arch,
        num_cus=num_cus,
    )

    launch_stream = _enter_launch_stream(
        stream, q, k, v, dout, seq_offsets, num_targets
    )
    with torch.cuda.stream(launch_stream):
        return _prepare_bwd_fused_runners(
            fused_launcher,
            q,
            k,
            v,
            dout,
            seq_offsets,
            num_targets,
            batch=batch,
            num_heads=num_heads,
            head_dim=head_dim,
            dtype_str=dtype_str,
            max_seq_len=N,
            max_attn_len=max_attn_len,
            block_m=config["block_m"],
            sort_by_length=sort_by_length,
            groups=groups,
            launch_stream=launch_stream,
        )


def _prepare_bwd_fused_runners(
    fused_launcher,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dout: torch.Tensor,
    seq_offsets: torch.Tensor,
    num_targets: torch.Tensor | None,
    *,
    batch: int,
    num_heads: int,
    head_dim: int,
    dtype_str: str,
    max_seq_len: int,
    max_attn_len: int,
    block_m: int,
    sort_by_length: bool,
    groups: int | str,
    launch_stream: torch.cuda.Stream,
) -> dict:
    """Body of `_make_bwd_fused_runners`, run with `launch_stream` current."""
    device = q.device
    elems = num_heads * head_dim
    has_targets = num_targets is not None

    nt = num_targets
    if nt is None:
        nt = torch.zeros(1, dtype=seq_offsets.dtype, device=device)
    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    do_c = dout.contiguous()
    so_c = seq_offsets.contiguous()
    nt_c = nt.contiguous()
    if sort_by_length:
        perm_c = _build_balance_perm(so_c).contiguous()
    else:
        perm_c = torch.zeros(1, dtype=torch.int32, device=device)
    total_tokens = q_c.shape[0]

    dv = torch.empty_like(v_c)
    dk = torch.empty_like(k_c)
    dq = torch.empty_like(q_c)

    # The tables depend on the sequence lengths, which change every training
    # step, so they are rebuilt per call. The planner needs only the per-tile
    # row counts and the reduction grid, copied to the host together.
    rows = slot_rows(
        so_c,
        block_m,
        max_seq_len=max_seq_len,
        max_attn_len=max_attn_len,
        num_targets=num_targets,
    )
    blocks_per_seq = reduce_blocks_per_seq(so_c)
    plan_key = (
        device.index,
        block_m,
        max_seq_len,
        max_attn_len,
        id(seq_offsets),
        None if num_targets is None else id(num_targets),
    )
    host = _cached_host_plan(plan_key, seq_offsets, num_targets)
    if host is None:
        host = torch.cat([rows.sum(0), blocks_per_seq.sum().reshape(1)]).tolist()
        _store_host_plan(plan_key, seq_offsets, num_targets, host)
    counts, n_blocks = host[:-1], host[-1]

    if n_blocks == 0:
        # No tokens at all: nothing to compute, and a zero-size grid is not
        # launchable.
        def _noop(*_args) -> None:
            return None

        return {
            "fused": _noop,
            "dq_reduce": _noop,
            "all": _noop,
            "fused_pass": _noop,
            "reduce_pass": _noop,
            "outputs": (dq, dk, dv),
            "groups": 0,
            "spans": [],
            "scratch": None,
            "offsets": [],
            "scratch_bytes": 0,
            "carry_bytes": 0,
            "reduce_bytes": 0,
        }

    n_groups, spans, dq_part, dq_carry = _plan_fused_groups(
        counts,
        block_m=block_m,
        num_heads=num_heads,
        head_dim=head_dim,
        max_seq_len=max_seq_len,
        total_tokens=total_tokens,
        groups=groups,
        device=device,
    )
    max_tiles = len(counts)
    offs = [build_partial_offsets(rows, tile_lo=lo, tile_hi=hi) for lo, hi in spans]
    red_map = build_reduce_map(blocks_per_seq, n_blocks)

    reduce_launchers = [
        build_hstu_attention_bwd_dq_reduce(
            num_heads,
            head_dim,
            block_m,
            max_tiles,
            dtype_str,
            max_attn_len=max_attn_len,
            has_targets=has_targets,
            first_pass=(g == 0),
            last_pass=(g == n_groups - 1),
            arch=_fused_arch_and_cus()[0],
        )
        for g in range(n_groups)
    ]

    def run_fused(g: int) -> None:
        lo, hi = spans[g]
        with torch.cuda.device(device.index):
            _run_compiled(
                fused_launcher, batch, q_c, k_c, v_c, do_c, so_c, nt_c, perm_c,
                dv, dk, dq_part, offs[g],
                fx.Int32(lo), fx.Int32(hi), fx.Stream(launch_stream),
            )  # fmt: skip

    def run_reduce(g: int) -> None:
        lo, hi = spans[g]
        with torch.cuda.device(device.index):
            _run_compiled(
                reduce_launchers[g], fx.Int32(n_blocks), dq_part, offs[g],
                red_map, so_c, nt_c, dq_carry, dq,
                fx.Int32(lo), fx.Int32(hi), fx.Stream(launch_stream),
            )  # fmt: skip

    def run_all() -> None:
        # Serialised by construction: reduce(g) must finish before fused(g+1)
        # overwrites the scratch. Double-buffering would overlap them but
        # restores the footprint chunking exists to avoid.
        for g in range(n_groups):
            run_fused(g)
            run_reduce(g)

    # Bytes the reduction must move: every partial read once, dq written once,
    # PLUS the fp32 carry, which only exists at G > 1 -- every pass but the
    # first reads it and every pass but the last writes it.
    carry_bytes = 2 * (n_groups - 1) * total_tokens * elems * 4
    return {
        "fused": lambda: [run_fused(g) for g in range(n_groups)],
        "dq_reduce": lambda: [run_reduce(g) for g in range(n_groups)],
        "all": run_all,
        # Single-pass variants, for a profiler that has to pin ONE dispatch:
        # the passes have different grids, so their traces are not comparable.
        "fused_pass": run_fused,
        "reduce_pass": run_reduce,
        "outputs": (dq, dk, dv),
        "groups": n_groups,
        "spans": spans,
        # The scratch is allocated ONCE and reused by every pass, so its size
        # is the footprint at any instant, not the sum over passes.
        "scratch": dq_part,
        "offsets": offs,
        "scratch_bytes": dq_part.numel() * dq_part.element_size(),
        "carry_bytes": dq_carry.numel() * dq_carry.element_size(),
        "reduce_bytes": (
            sum(counts) * elems * 4 + q_c.numel() * q_c.element_size() + carry_bytes
        ),
    }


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
    fused: bool | None = None,
    fused_groups: int | str = "auto",
    stream: torch.cuda.Stream | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """HSTU attention backward: returns (dq, dk, dv).

    Recomputes `Z = alpha * Q * K^T`, then applies the mask, SiLU derivative,
    and `1/N` normalization.

    The default kernel computes dV, dK and dQ in one pass. It is specialized for
    gfx942 / bf16 / head_dim == hidden_dim == 64 / no contextual prefix and its
    own tile, and trades a large fp32 split-K scratch for the latency win, so
    `fused_groups` chunks the kv tiles into passes over one reused buffer
    ("auto" picks the smallest G that fits both the free memory and a cap of
    half the device's memory, which AITER_HSTU_BWD_FUSED_SCRATCH_GB overrides
    in GB). Any other shape, explicit tile overrides, or a scratch that does
    not fit run the fallback pair instead, which computes dV/dK in one kernel
    and dQ in a second.

    `fused` overrides the choice: None picks as above (AITER_HSTU_BWD_FUSED=0
    forces the fallback), True requires the single-pass kernel and raises
    instead of falling back, False always uses the fallback pair.

    The fused path plans its scratch from the sequence lengths, which it copies
    to the host the first time it sees a given `seq_offsets` / `num_targets`
    tensor (and again after any in-place change to them). That call returns
    only once the work already queued on the stream has finished; later calls
    with the same tensors, such as the other layers of a training step, do
    not wait. Under CUDA graph capture the default dispatch runs the fallback
    pair instead.

    All work is queued on `stream` (default: the current stream), after the
    work already queued on the current stream. The returned gradients are
    allocated on `stream` and are complete only once that stream reaches this
    point: a caller consuming them on another stream must synchronise first,
    e.g. `torch.cuda.current_stream().wait_stream(stream)`, and call
    `record_stream` if it frees them there.

    `seq_offsets` must start at 0, be non-decreasing, and end at the token
    count. Each sequence must be at most `N` long, and each `num_targets`
    entry between 0 and its sequence's length. Those values are not checked
    by default, because doing so synchronises the host with the device; set
    AITER_HSTU_VALIDATE=1 to check them.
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
    if q.shape[0] == 0:
        # No tokens: nothing to launch, and every kernel's out-of-bounds lanes
        # rely on global row 0 existing.
        launch_stream = _enter_launch_stream(
            stream, q, k, v, dout, seq_offsets, num_targets
        )
        with torch.cuda.stream(launch_stream):
            return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)

    custom_config = {
        key: value
        for key, value in (
            ("block_m", block_m),
            ("block_n", block_n),
            ("num_waves", num_waves),
            ("waves_per_eu", waves_per_eu),
        )
        if value is not None
    }
    fused_config = _resolve_bwd_fused_config(
        dtype_str=dtype_str,
        num_heads=num_heads,
        head_dim=head_dim,
        hidden_dim=hidden_dim,
        max_seq_len=N,
        causal=causal,
        has_targets=num_targets is not None,
        alpha=alpha,
        max_attn_len=max_attn_len,
        contextual_seq_len=contextual_seq_len,
        custom_config=custom_config,
        fused=fused,
    )

    if fused_config is not None:
        try:
            runners = _make_bwd_fused_runners(
                N,
                alpha,
                q,
                k,
                v,
                dout,
                seq_offsets,
                causal,
                num_targets,
                max_attn_len,
                contextual_seq_len,
                config=fused_config,
                sort_by_length=sort_by_length,
                groups=fused_groups,
                stream=stream,
            )
            runners["all"]()
            return runners["outputs"]
        except (MemoryError, torch.cuda.OutOfMemoryError) as exc:
            # An explicit `fused=True` asked for this kernel specifically, so a
            # scratch that does not fit is an error, not a reason to quietly
            # run something else. Otherwise the pair below is always correct.
            if fused is True:
                raise
            logger.warning(
                "hstu bwd fused scratch does not fit, using dvdk + dq: %s", exc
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

    launch_stream = _enter_launch_stream(
        stream, q, k, v, dout, seq_offsets, num_targets
    )
    with torch.cuda.device(q.device.index), torch.cuda.stream(launch_stream):
        nt = num_targets
        if nt is None:
            nt = torch.zeros(1, dtype=seq_offsets.dtype, device=v.device)

        q_c = q.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()
        do_c = dout.contiguous()
        so_c = seq_offsets.contiguous()
        nt_c = nt.contiguous()

        # Disabled kernels receive a dummy permutation that compile-time guards
        # never read.
        if sort_by_length:
            perm_c = _build_balance_perm(so_c).contiguous()
        else:
            perm_c = torch.zeros(1, dtype=torch.int32, device=v.device)

        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)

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
    """Build independent runners for tuning and validating each backward kernel.

    Returns `{"dvdk": (runner, (dv, dk)), "dq": (runner, (dq,))}`.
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

    launch_stream = _enter_launch_stream(
        stream, q, k, v, dout, seq_offsets, num_targets
    )
    with torch.cuda.device(q.device.index), torch.cuda.stream(launch_stream):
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
    """Differentiable FlyDSL HSTU attention with gradients for q, k, and v."""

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
        # Reject unsupported masks before saving autograd state.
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
        # Gradient positions match the forward arguments.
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
