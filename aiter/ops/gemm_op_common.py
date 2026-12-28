# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools

from aiter import logger

from ..jit.core import compile_ops
from ..jit.utils.gemm_recipes import ck_gemm_variant


def _ck_gemm_prebuilt(module, registry=None):
    """Use the wheel's BF16-only build and its FP16-only JIT counterpart.

    registry names the recipe both variants come from, by default module. The
    selector returns None to use the full module, which a wheel with variants
    omits. If this package has built it anyway, a rebuild replaced the variants.
    """
    import torch

    from ..jit import core

    registry = registry or module

    @functools.cache
    def has_variants():
        try:
            core.get_module(registry + "_bf16")
        except ModuleNotFoundError:
            return False
        return not core._is_current_build(module)

    @functools.cache
    def fp16_recipe():
        return ck_gemm_variant(
            registry, core.get_args_of_build(registry), "fp16", core.AITER_CONFIGS
        )

    def select(XQ, WQ, x_scale, w_scale, Out, *args, **kwargs):
        if core.AITER_REBUILD or module in core.rebuilded_list or not has_variants():
            return None
        if Out.dtype == torch.float16:
            return fp16_recipe()
        return {"md_name": registry + "_bf16"}

    return select


@compile_ops("module_gemm_common", fc_name="getPaddedM", ffi_type="ctypes")
def get_padded_m(M: int, N: int, K: int, gl: int) -> int: ...


def find_padded_m_row(tuned: dict, key, m: int, n: int, k: int):
    """(row, M it was tuned at): the row for M itself, else for M padded at the
    two getPaddedM granularities, the walk the CK / asm lookups make. ``key``
    maps an M to the table key; row is None when no level hits."""
    padded_m = m
    for gl in (None, 0, 1):
        padded_m = m if gl is None else get_padded_m(m, n, k, gl)
        row = tuned.get(key(padded_m))
        if row is not None:
            return row, padded_m
    return None, padded_m


# Weight-scale block (rows x K) of an e8m0 mxscale GEMM. Tuned mxscale tables key
# on it, so kernels that read the same weight layout with different scale blocks
# never share a row.
MXSCALE_W_SCALE_BLOCKS = ("32x32", "128x128", "1x32", "1x128")


def mxscale_w_scale_block(w_scale_shape: tuple[int, ...], n: int, k: int) -> str:
    """The w_scale block of a [..., N / rows, K / cols] scale for an N x K weight."""
    n_blocks, k_blocks = w_scale_shape[-2], w_scale_shape[-1]
    if n_blocks == 0 or k_blocks == 0:
        raise ValueError(
            f"w_scale {tuple(w_scale_shape)} of a {n} x {k} weight has no blocks"
        )
    block = f"{n // n_blocks}x{k // k_blocks}"
    if n % n_blocks or k % k_blocks or block not in MXSCALE_W_SCALE_BLOCKS:
        raise ValueError(
            f"w_scale {tuple(w_scale_shape)} is no {MXSCALE_W_SCALE_BLOCKS} block "
            f"of a {n} x {k} weight"
        )
    return block


def mxscale_bmm_groups_of_block(w_scale_block: str) -> tuple[int, int]:
    """(rows, cols) of a batched e8m0 GEMM's w_scale block."""
    groups = {"1x32": (1, 32), "32x32": (32, 32), "128x128": (128, 128)}
    if w_scale_block not in groups:
        raise ValueError(f"unsupported mxscale BMM w_scale block {w_scale_block!r}")
    return groups[w_scale_block]


def mxscale_w_scale_block_cell(cell, default: str | None = "128x128") -> str | None:
    """A tuned table's w_scale_block cell; a blank one, or the 0 a config merge
    fills a missing column with, reads as ``default``."""
    cell = "" if cell is None else str(cell).strip()
    return default if cell in ("", "0", "0.0", "nan") else cell


def with_mxscale_w_scale_block(df, path: str, default: str = "128x128"):
    """A tuned mxscale table with a checked w_scale_block column; a table from
    before the column holds only ``default`` rows, and so do the blank / 0 cells
    a merge of such a table with a newer one leaves."""
    if "w_scale_block" not in df.columns:
        logger.warning(
            "%s has no 'w_scale_block' column; reading its rows as %s. "
            "Re-run the tuner or migrate the CSV.",
            path,
            default,
        )
        df = df.assign(w_scale_block=default)
    else:
        cells = df["w_scale_block"].map(lambda c: mxscale_w_scale_block_cell(c, None))
        if cells.isna().any():
            logger.warning(
                "%s has rows without a w_scale_block; reading them as %s.",
                path,
                default,
            )
        df = df.assign(w_scale_block=cells.fillna(default))
    unknown = set(df["w_scale_block"]) - set(MXSCALE_W_SCALE_BLOCKS)
    if unknown:
        raise ValueError(
            f"{path}: w_scale_block {sorted(unknown)} not in {MXSCALE_W_SCALE_BLOCKS}"
        )
    return df
