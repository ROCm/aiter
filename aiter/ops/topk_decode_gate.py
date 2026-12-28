# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Which decode top-k kernel a call goes to, and the measured tables behind it.

Imports nothing from the kernel modules, so both entry points can import it at
load time; a re-tune edits the tuned CSV and no dispatch code.
"""

import functools
import os

import torch

from ..jit.utils.chip_info import get_cu_num_device, get_gfx_runtime

_FLYDSL_TOPK_DECODE_DISABLED = os.environ.get(
    "AITER_DISABLE_FLYDSL_TOPK_DECODE", "0"
) in ("1", "true", "True", "yes", "YES")

# Dispatch uses physical width because seq_lens is device-resident; padded rows
# with short effective lengths may therefore enter a long-row gate.
# (minimum width, maximum width, maximum rows), with inclusive bounds.
_FLYDSL_TOPK_DECODE_GATES = {
    "gfx942": {
        True: (
            (0, 20_000, 64),
            (131_072, None, 16),
        ),
        False: ((524_288, None, 32),),
    },
    "gfx950": {
        True: (
            # Stable planes 8193..20000 wide go to the FlyDSL one-block
            # kernel, which sorts a row's selected indices from 4096 keys
            # (8192 for 1024 < k <= 2048; k=4096 keeps the ordered re-scan),
            # rather than to the one-workgroup kernel:
            # 1..128 rows, full or mixed lengths, k=512 / 1024 / 2048 run
            # 0.66-0.98x the time (16384 keys, k=512: 17 -> 12-13 us); k=4096
            # 0.90-1.05x. At 8192 and below the one-workgroup kernel keeps
            # k=2048 (up to 1.08x slower there). Same selection.
            (0, 8_192, 128),
            (32_768, 65_535, 16),
            (65_536, 131072, 32),
            (131072, 200_000, 48),
            (200_000, None, 128),
        ),
        False: ((131_072, None, 32),),
    },
}
_FLYDSL_TOPK_DECODE_KS = (512, 1024, 2048, 4096)

# What the gate answers. `default` names no kernel: the call keeps its entry
# point's own dispatch, which runs the FlyDSL one-block kernel where that is
# enabled and the C++ one-block kernel elsewhere.
BACKEND_DEFAULT = "default"
BACKEND_SINGLE = "single"
BACKEND_ADAPTIVE = "adaptive"

# The tuned table: one row per (gfx, cu_num, stable, k, width, rows), read at
# the call's width and row count rounded up. Its `order` lists the backends
# never measurably slower than the untuned dispatch there, fastest first; an
# empty order, an untuned card or a shape past the range keeps that dispatch.
_TUNED_ROWS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
_TUNED_BACKENDS = (BACKEND_ADAPTIVE, BACKEND_SINGLE, BACKEND_DEFAULT)


@functools.lru_cache(maxsize=1)
def _load_tuned_table() -> dict:
    """``{(gfx, cu_num): {(stable, k, width, rows): backends, best first}}``."""
    import csv

    from ..jit.core import AITER_CONFIGS

    table: dict = {}
    path = AITER_CONFIGS.AITER_CONFIG_TOPK_PER_ROW_DECODE_FILE
    try:
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(
                line for line in f if not line.lstrip().startswith("#")
            ):
                order = tuple(b for b in (row["order"] or "").split(";") if b)
                if any(b not in _TUNED_BACKENDS for b in order) or (
                    (row["backend"] or "").strip() != (order[0] if order else "")
                ):
                    raise ValueError(f"backend {row['backend']!r}, order {order}")
                if not order:
                    continue
                key = (
                    row["stable"].strip() in ("1", "True", "true"),
                    int(row["k"]),
                    int(row["width"]),
                    int(row["rows"]),
                )
                table.setdefault((row["gfx"].strip(), int(row["cu_num"])), {})[
                    key
                ] = order
    except FileNotFoundError:
        return {}
    except (KeyError, ValueError) as exc:
        import logging

        logging.getLogger("aiter").warning(
            f"[top_k_per_row_decode] ignoring malformed tuned table {path}: {exc}"
        )
        return {}
    return table


def reload_tuned_table() -> None:
    """Re-read the tuned table after ``AITER_CONFIG_TOPK_PER_ROW_DECODE`` changes."""
    from ..jit.core import AITER_CONFIGS

    AITER_CONFIGS.get_config_file.cache_clear()
    _load_tuned_table.cache_clear()
    _decode_backend.cache_clear()


def _tuned_key(stable: bool, width: int, num_rows: int, k: int):
    """The tuned row a call reads, or None past the tuned widths and rows."""
    gate_width = decode_adaptive_gate_width(width, width)
    rows = next((r for r in _TUNED_ROWS if r >= num_rows), None)
    if gate_width is None or rows is None:
        return None
    return (stable, k, gate_width, rows)


def _in_bands(bands, width: int, num_rows: int) -> bool:
    return any(
        min_width <= width
        and (max_width is None or width <= max_width)
        and min_rows <= num_rows <= max_rows
        for min_width, max_width, min_rows, max_rows in bands
    )


@functools.lru_cache(maxsize=256)
def _decode_backend(
    arch: str,
    cu_count: int,
    stable: bool,
    width: int,
    num_rows: int,
    k: int,
    adaptive_width: int | None,
) -> str:
    """Which decode kernel is fastest for this shape.

    The tuned row is read at the physical `width`: it was timed with the bound
    at the buffer width, as under graph capture. `adaptive_width` is None when
    the adaptive kernel cannot run (no `seq_lens`), and the row's next backend
    answers. Both entry points ask this one function, which keeps them agreeing.
    """
    tuned = _load_tuned_table().get((arch, cu_count))
    key = _tuned_key(stable, width, num_rows, k) if tuned else None
    if key is not None and key in tuned:
        for b in tuned[key]:
            if b != BACKEND_ADAPTIVE or adaptive_width is not None:
                return b
    return untuned_backend(arch, stable, width, num_rows, k)


def untuned_backend(arch: str, stable: bool, width: int, num_rows: int, k: int) -> str:
    """The dispatch a shape gets without a tuned row; the tuner's baseline."""
    if (
        arch in _FLYDSL_TOPK_DECODE_GATES
        and k in _FLYDSL_TOPK_DECODE_KS
        and _in_bands(
            (
                (lo, hi, 1, rows)
                for lo, hi, rows in _FLYDSL_TOPK_DECODE_GATES[arch][stable]
            ),
            width,
            num_rows,
        )
    ):
        return BACKEND_SINGLE
    return BACKEND_DEFAULT


# The widths the tuned table and the adaptive configs are keyed on, ascending.
# A tuned row speaks for every width that rounds up to its own.
_ADAPTIVE_WIDTHS = (
    4_096, 8_192, 16_384, 20_000, 32_768, 65_536,
    131_072, 262_144, 524_288, 1_048_576,
)  # fmt: skip


def decode_adaptive_gate_width(width: int, max_row_len: int) -> int | None:
    """The tuned width this bound rounds up to, or None below the narrowest.

    Past the widest the widest stands in: its config runs a longer row
    correctly, only past the measured range.
    """
    bound = min(width, max_row_len)
    if bound < _ADAPTIVE_WIDTHS[0]:
        return None
    return next((w for w in _ADAPTIVE_WIDTHS if w >= bound), _ADAPTIVE_WIDTHS[-1])


def _decode_row_bound(width: int, max_row_len: int | None) -> int:
    """The row length bound the adaptive path is sized for.

    `None`, or a bound below 1, is no bound, and the buffer width stands in.
    """
    return width if max_row_len is None or max_row_len < 1 else max_row_len


def decode_adaptive_width(width: int, max_row_len: int | None) -> int:
    """The row length the adaptive path is configured on.

    A decode buffer is allocated once at the model's maximum context, so its
    physical width says what a row *could* hold and `seq_lens` says what it
    does. `seq_lens` is device-resident and this runs on the host, so the host
    learns no more than the width unless the caller states a tighter bound.

    The config takes the bound rounded up to a tuned width, so an unbounded
    call runs the config its tuned row was timed with, but never past the
    buffer: a config sized beyond the rows the buffer can hold launches
    workgroups that find nothing to read. A bound below the narrowest tuned
    width is configured on itself.
    """
    bound = _decode_row_bound(width, max_row_len)
    gated = decode_adaptive_gate_width(width, bound)
    return min(width, bound if gated is None else gated)


def decode_backend_for_shape(
    logits: torch.Tensor,
    seq_lens: torch.Tensor | None,
    num_rows: int,
    k: int,
    stable: bool,
    values: torch.Tensor | None = None,
    max_row_len: int | None = None,
    *,
    width: int | None = None,
) -> str:
    """The backend for this call's shape, before the FlyDSL tensor contract.

    `width` is the plane width packed rows stand for, and defaults to the
    logits' own. `topk.decode_backend_for_call` adds the tensor contract.
    """
    if (
        _FLYDSL_TOPK_DECODE_DISABLED
        or not isinstance(logits, torch.Tensor)
        or logits.ndim != 2
    ):
        return BACKEND_DEFAULT

    width = logits.shape[1] if width is None else width
    return _decode_backend(
        get_gfx_runtime(),
        get_cu_num_device(logits.device.index),
        stable,
        width,
        num_rows,
        k,
        # No `seq_lens` leaves the adaptive kernel nothing to read row lengths
        # from, so it declines; the single-launch bands still see the width.
        (
            None
            if seq_lens is None
            else decode_adaptive_gate_width(
                width, _decode_row_bound(width, max_row_len)
            )
        ),
    )
