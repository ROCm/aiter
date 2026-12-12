# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Which decode top-k kernel a call goes to, and the measured tables behind it.

Imports nothing from the kernel modules, so both entry points can import it at
load time; a band re-fit edits this file and no dispatch code.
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

# Which shapes go to the adaptive kernel. One entry, with names in place of the
# numbers:
#
#   (arch, cu_count): {
#       stable: {
#           (k, ...): (
#               (min_width, max_width, min_rows, max_rows),
#               ...
#           ),
#       },
#   },
#
# Every k in a group shares its bands. Bounds are inclusive, and a max_width of
# None means no upper bound: (4_096, 4_096, 128, 512) admits width 4096 at 128
# to 512 rows. Bands of one group may share a width but never a (width, rows)
# point. The row minimum is not decoration: on a few rows of a narrow buffer a
# one-block kernel, which has no grid to fill, can beat the adaptive kernel.
#
# Keyed by CU count as well as arch: one arch name spans several, and the grid
# these were measured against is built from that count. A pair the table does
# not name is routed by the single-launch gate below alone.
#
# A point (measured width, row count, k group) stays only while this kernel is
# not slower than the kernel the gate would pick without it, at any live length,
# on every buffer that rounds up to that width (`decode_adaptive_gate_width`),
# with the bound at the buffer width as under graph capture: the gate sees
# neither the live length nor the exact width, and that kernel can change
# between two measured widths. A point joins only if each such buffer, full,
# also wins by 1.05x. A caller that states no bound is looked up at its buffer
# width, which is that case.
_ADAPTIVE_BANDS_BY_K_GROUP = {
    ("gfx942", 80): {
        True: {
            (256,): (
                (4_096, 32_768, 1, 512),
                (65_536, 65_536, 1, 16),
                (65_536, 65_536, 64, 512),
                (131_072, 1_048_576, 1, 512),
            ),
            (512, 1024, 2048): (
                (16_384, 32_768, 1, 512),
                (65_536, 65_536, 1, 16),
                (65_536, 65_536, 64, 512),
                (131_072, 131_072, 1, 512),
                (262_144, 262_144, 1, 8),
                (262_144, 1_048_576, 32, 512),
                (524_288, 1_048_576, 1, 4),
            ),
            (4096,): (
                (8_192, 8_192, 256, 256),
                (16_384, 16_384, 256, 256),
                (20_000, 20_000, 256, 256),
                (32_768, 32_768, 32, 64),
                (32_768, 32_768, 256, 256),
                (65_536, 65_536, 64, 64),
                (65_536, 65_536, 256, 256),
                (131_072, 131_072, 256, 256),
                (262_144, 262_144, 64, 64),
                (262_144, 262_144, 256, 256),
                (262_144, 1_048_576, 1, 16),
            ),
        },
        False: {
            (256,): (
                (4_096, 32_768, 1, 512),
                (65_536, 131_072, 1, 16),
                (65_536, 131_072, 64, 512),
                (262_144, 262_144, 1, 16),
                (262_144, 262_144, 64, 512),
                (524_288, 1_048_576, 1, 512),
            ),
            (512, 1024, 2048): (
                (4_096, 8_192, 1, 1),
                (4_096, 8_192, 4, 64),
                (16_384, 16_384, 1, 2),
                (16_384, 16_384, 8, 512),
                (20_000, 20_000, 1, 1),
                (20_000, 20_000, 4, 4),
                (20_000, 20_000, 32, 512),
                (32_768, 32_768, 1, 2),
                (32_768, 32_768, 32, 512),
                (65_536, 65_536, 1, 4),
                (65_536, 65_536, 16, 16),
                (65_536, 65_536, 64, 128),
                (65_536, 65_536, 512, 512),
                (131_072, 131_072, 64, 64),
                (131_072, 131_072, 512, 512),
                (262_144, 262_144, 1, 1),
                (262_144, 262_144, 64, 64),
                (262_144, 262_144, 512, 512),
                (524_288, 524_288, 1, 2),
                (524_288, 1_048_576, 64, 512),
                (1_048_576, 1_048_576, 1, 4),
            ),
            (4096,): (
                (4_096, 4_096, 32, 64),
                (8_192, 8_192, 8, 64),
                (8_192, 20_000, 1, 1),
                (16_384, 16_384, 8, 64),
                (20_000, 20_000, 4, 64),
                (32_768, 32_768, 64, 64),
                (1_048_576, 1_048_576, 1, 16),
            ),
        },
    },
    ("gfx942", 228): {
        True: {
            (256,): (
                (4_096, 65_536, 1, 512),
                (131_072, 131_072, 1, 32),
                (131_072, 131_072, 128, 512),
                (262_144, 1_048_576, 1, 512),
            ),
            (512, 1024, 2048): (
                (16_384, 32_768, 1, 512),
                (65_536, 65_536, 1, 32),
                (65_536, 65_536, 128, 512),
                (131_072, 131_072, 1, 8),
                (131_072, 131_072, 32, 512),
                (262_144, 262_144, 32, 32),
                (262_144, 262_144, 128, 512),
                (262_144, 1_048_576, 1, 4),
                (524_288, 1_048_576, 32, 512),
            ),
            (4096,): (
                (8_192, 1_048_576, 128, 128),
                (262_144, 1_048_576, 1, 16),
            ),
        },
        False: {
            (256,): (
                (4_096, 65_536, 1, 512),
                (131_072, 131_072, 1, 32),
                (131_072, 131_072, 128, 512),
                (262_144, 524_288, 1, 512),
                (1_048_576, 1_048_576, 1, 16),
                (1_048_576, 1_048_576, 64, 512),
            ),
            (512, 1024, 2048): (
                (4_096, 4_096, 2, 8),
                (4_096, 8_192, 64, 128),
                (8_192, 8_192, 1, 8),
                (16_384, 16_384, 1, 4),
                (16_384, 16_384, 16, 512),
                (20_000, 20_000, 2, 4),
                (20_000, 20_000, 16, 512),
                (32_768, 32_768, 1, 2),
                (32_768, 32_768, 64, 512),
                (65_536, 65_536, 1, 2),
                (65_536, 1_048_576, 128, 512),
                (262_144, 262_144, 1, 2),
                (524_288, 524_288, 1, 8),
                (1_048_576, 1_048_576, 1, 4),
            ),
            (4096,): (
                (8_192, 20_000, 1, 4),
                (8_192, 32_768, 64, 128),
                (1_048_576, 1_048_576, 1, 4),
            ),
        },
    },
    ("gfx950", 256): {
        True: {
            (256,): (
                (4_096, 8_192, 1, 256),
                (16_384, 16_384, 32, 32),
            ),
            (512, 1024, 2048): (
                (262_144, 262_144, 1, 4),
                (524_288, 1_048_576, 1, 2),
            ),
            (4096,): (
                (262_144, 262_144, 1, 32),
                (524_288, 1_048_576, 1, 128),
            ),
        },
        False: {
            (256,): (
                (4_096, 4_096, 1, 1),
                (4_096, 4_096, 64, 256),
                (8_192, 8_192, 1, 1),
                (8_192, 8_192, 16, 512),
                (16_384, 16_384, 1, 512),
                (20_000, 20_000, 1, 2),
                (20_000, 20_000, 64, 64),
                (32_768, 32_768, 1, 256),
                (65_536, 65_536, 64, 128),
                (65_536, 65_536, 512, 512),
                (65_536, 131_072, 1, 16),
                (262_144, 262_144, 1, 4),
                (524_288, 524_288, 1, 16),
                (1_048_576, 1_048_576, 1, 4),
                (1_048_576, 1_048_576, 512, 512),
            ),
            (512, 1024, 2048): (
                (262_144, 524_288, 1, 16),
                (1_048_576, 1_048_576, 1, 8),
            ),
            (4096,): (
                (262_144, 1_048_576, 1, 16),
            ),
        },
    },
}

_ADAPTIVE_BANDS = {
    device: {
        stable: {k: bands for ks, bands in per_group.items() for k in ks}
        for stable, per_group in per_emit.items()
    }
    for device, per_emit in _ADAPTIVE_BANDS_BY_K_GROUP.items()
}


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
    indices_only: bool,
    adaptive_width: int | None,
) -> str:
    """Which of the four decode kernels is fastest for this shape.

    The two tables read different lengths and must keep doing so. The adaptive
    bands read `adaptive_width`, the caller's bound (the width when none is
    stated) rounded up to a measured width, because that kernel is configured
    from it; `None` means no band can speak for it, and declines them. The
    single-launch bands read the physical `width` they were fitted on, so a
    bound never moves a call between the single-launch kernel and the one-block
    path.

    Both entry points ask this one function rather than deciding again further
    down, which is what keeps them from disagreeing.
    """
    if indices_only and adaptive_width is not None:  # adaptive emits no values
        per_k = _ADAPTIVE_BANDS.get((arch, cu_count), {}).get(stable, {})
        if _in_bands(per_k.get(k, ()), adaptive_width, num_rows):
            return BACKEND_ADAPTIVE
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


# The widths the adaptive bands were measured at, ascending. A band speaks for
# every bound that rounds up to one of its widths.
_ADAPTIVE_WIDTHS = (
    4_096, 8_192, 16_384, 20_000, 32_768, 65_536,
    131_072, 262_144, 524_288, 1_048_576,
)  # fmt: skip


def decode_adaptive_gate_width(width: int, max_row_len: int) -> int | None:
    """The measured width the adaptive bands are looked up at for this bound.

    A bound between two measured widths takes the next one up, and a band was
    fitted on every buffer that rounds to it, so an off-grid bound is admitted
    only where all of them win. Past the widest the widest stands in: a row longer
    than a band's width runs that band's config correctly, only past its
    measured range. Below the narrowest there is no band to round to, and the
    adaptive path is declined.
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

    The config takes the gate's width, so an admitted shape runs the config its
    band was measured with, but never past the buffer: a config sized beyond
    the rows the buffer can hold launches workgroups that find nothing to read.
    A bound the gate declines, reached only by forcing the backend, is
    configured on itself.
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
        values is None,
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
