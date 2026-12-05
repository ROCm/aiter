# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
import os

from aiter import logger

from ..jit.core import compile_ops


@functools.lru_cache(maxsize=32)
def _tuned_shapes(tuned_file: str) -> dict:
    """{(N, K): the distinct rows of that shape, without M} of a tuned table,
    read once: a warm-up starts a process, which a shape with no row does not
    need."""
    import csv

    shapes: dict = {}
    with open(tuned_file, newline="") as f:
        for row in csv.DictReader(line for line in f if not line.startswith("#")):
            try:
                n = int(float(row.get("N") or row["n"]))
                k = int(float(row.get("K") or row["k"]))
            except (KeyError, TypeError, ValueError):
                continue
            cells = tuple(sorted((c, v or "") for c, v in row.items() if c != "M"))
            shapes.setdefault((n, k), set()).add(cells)
    return shapes


def _has_tuned_rows(tuned_file: str, n: int, k: int, cells: dict) -> bool:
    """Whether the table has a row of the shape, as the replay's ``--only``
    will select them (``replay.cell_matches``)."""
    from aiter.aot.flydsl.replay import cell_matches

    return any(
        all(cell_matches(dict(row).get(name), value) for name, value in cells.items())
        for row in _tuned_shapes(tuned_file).get((n, k), ())
    )


# (tuned_file, gfx, cu_num, shape) whose warm-up is settled for this process.
_WARMED_SHAPES: set = set()


def warm_up_tuned_shape(
    tuned_file: str, n: int, k: int, gfx=None, cu_num=None, **cells
) -> None:
    """With ``AITER_FLYDSL_AOT_WARM_UP=1``, build the FlyDSL AOT entries of
    the shape a tuned GEMM lookup asks for the first time this process looks
    it up (``aiter.ops.flydsl.aot_warm_up``): the table's rows of that N and
    K and of the other key columns the lookup has (``cells``: ``q_dtype_w``,
    ``w_scale_block``, ``bias``, ...), at every tuned M, for the arch and CU
    count the lookup reads (``gfx``, ``cu_num``; the current GPU's by
    default). Not the table's other shapes: by default the runtime reads the
    merged table of every model.

    A table with no FlyDSL replay (``aiter.aot.flydsl.gemm.TABLES``) has
    none. The lookups call this at every M, so a settled shape returns at
    once, and a thread that meets a shape being warmed up waits for it;
    nothing here raises into a lookup."""
    if os.environ.get("AITER_FLYDSL_AOT_WARM_UP") != "1":
        return
    cells = {name: str(value) for name, value in cells.items()}
    shape = (tuned_file, int(n), int(k), gfx, cu_num, tuple(sorted(cells.items())))
    if shape in _WARMED_SHAPES:
        return
    try:
        from aiter.aot.flydsl import gemm

        # By name first: table_of() names every table's runtime file, which
        # merges the per-model files of tables this process may never read.
        base = os.path.basename(tuned_file)
        named = [t for t in gemm.TABLES if t.name in base]
        table = max(named, key=lambda t: len(t.name), default=None)
        if table is None:
            table = gemm.table_of(tuned_file)
        if (
            table is None
            or not table.warm_up
            or not _has_tuned_rows(tuned_file, shape[1], shape[2], cells)
        ):
            # No replay, or no row of the shape: an untuned shape runs a
            # heuristic's kernel, which its first launch builds.
            settled = True
        else:
            from .flydsl.aot_warm_up import warm_up_shape

            # None under COMPILE_ONLY: a later lookup may still warm it up.
            settled = (
                warm_up_shape(
                    gemm.__name__,
                    tuned_file,
                    gfx=gfx,
                    cu_num=cu_num,
                    n=shape[1],
                    k=shape[2],
                    **cells,
                )
                is not None
            )
    except Exception as error:  # noqa: BLE001  e.g. FlyDSL is not installed
        logger.warning(
            f"FlyDSL AOT warm-up of N={n} K={k} in {tuned_file} skipped: "
            f"{type(error).__name__}: {error}"
        )
        settled = True
    if settled:
        _WARMED_SHAPES.add(shape)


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
