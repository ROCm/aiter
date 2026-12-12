# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
import os

from aiter import logger

from ..jit.core import compile_ops

_TRUE_STRINGS = frozenset({"1", "true", "yes", "on"})


def gemm_deterministic(deterministic: bool | None = None) -> bool:
    """Whether a tuned GEMM must not accumulate K splits with atomics.

    The tuned split-K rows of the CK per-token ``gemm_a8w8_CK`` and the ASM
    ``gemm_a8w8_ASM`` and ``gemm_a8w8_blockscale_bpreshuffle`` kernels add their
    partial sums into the bf16/fp16 output with atomics, so the result depends
    on the order in which the K splits arrive. With this switch on those
    dispatchers run the same kernel with one K split instead (no atomics, one
    rounding), which is bit-reproducible.

    ``deterministic`` wins when given. Otherwise ``AITER_GEMM_DETERMINISTIC``
    (``1``/``true``/``yes``/``on`` turn it on, any other value turns it off)
    wins over ``torch.use_deterministic_algorithms``. The switch is read at
    dispatch time, so a HIP graph captured with it on replays the one-split
    launch.
    """
    if deterministic is not None:
        return bool(deterministic)
    env = os.environ.get("AITER_GEMM_DETERMINISTIC")
    if env is not None:
        return env.strip().lower() in _TRUE_STRINGS
    import torch

    return torch.are_deterministic_algorithms_enabled()


@functools.lru_cache(maxsize=32)
def _tuned_shapes(tuned_file: str) -> dict:
    """{(N, K): the distinct rows of that shape, without M} of a tuned table,
    read once: a warm-up starts a process, which a shape with nothing to
    build does not need. No table, no rows."""
    import csv

    shapes: dict = {}
    try:
        with open(tuned_file, newline="") as f:
            rows = list(csv.DictReader(ln for ln in f if not ln.startswith("#")))
    except OSError:
        return shapes
    for row in rows:
        try:
            n = int(float(row.get("N") or row["n"]))
            k = int(float(row.get("K") or row["k"]))
        except (KeyError, TypeError, ValueError):
            continue
        # A ragged row has a None column (its extra cells) and None cells.
        cells = tuple(
            sorted((c, v or "") for c, v in row.items() if c not in (None, "M"))
        )
        shapes.setdefault((n, k), set()).add(cells)
    return shapes


def _replay_table(tuned_file: str):
    """The FlyDSL replay table (``aiter.aot.flydsl.gemm.TABLES``) whose name
    a tuned file's name holds, the longest that matches, or None: the merged
    table the runtime reads, and a model's own, carry it. (Not
    ``gemm.table_of``, which also asks each table for its runtime file: that
    merges the per-model files of tables this process may never read.)"""
    from aiter.aot.flydsl import gemm

    base = os.path.basename(tuned_file)
    named = [table for table in gemm.TABLES if table.name in base]
    return max(named, key=lambda table: len(table.name), default=None)


def _has_tuned_rows(
    table, tuned_file: str, n: int, k: int, cells: dict, gfx: str, cu_num: int
) -> bool:
    """Whether a replay of the shape has a FlyDSL kernel to build for the
    device: a FlyDSL row of the shape, of the device's arch family and CU
    count, as the replay's ``--arch``, ``--cu-num`` and ``--only`` select
    them. A shape tuned for another device, or one whose rows here are all of
    other backends, would only make the lookup wait for a replay that builds
    nothing."""
    from aiter.aot.flydsl import gemm
    from aiter.aot.flydsl.replay import cell_matches
    from aiter.jit.utils.build_targets import base_gfx_arch

    def flydsl(row: dict) -> bool:
        name = row.get("kernelName") or ""
        if table.kernel_prefix:
            return name.startswith(table.kernel_prefix)
        return gemm.replays_row(table, row.get("libtype") == "flydsl")

    def here(row: dict) -> bool:
        row_gfx = row.get("gfx") or ""
        if row_gfx and base_gfx_arch(row_gfx) != base_gfx_arch(gfx):
            return False
        # As the replay reads it: a table without the column was tuned on a
        # full part (``gemm._DEFAULT_CU_NUM``).
        try:
            return int(float(row.get("cu_num") or gemm._DEFAULT_CU_NUM)) == cu_num
        except ValueError:
            return False

    return any(
        flydsl(row)
        and here(row)
        and all(cell_matches(row.get(name), value) for name, value in cells.items())
        for row in map(dict, _tuned_shapes(tuned_file).get((n, k), ()))
    )


def has_device_rows(tuned_file: str, gfx: str, cu_num: int) -> bool:
    """Whether a replay of the whole table has a FlyDSL kernel to build for
    the device: some shape of it has (:func:`_has_tuned_rows`)."""
    table = _replay_table(tuned_file)
    return table is not None and any(
        _has_tuned_rows(table, tuned_file, n, k, {}, gfx, cu_num)
        for n, k in _tuned_shapes(tuned_file)
    )


# The variables that turn the warm-up of a tuned shape off, read before
# anything else: a lookup must not import FlyDSL to find that out.
_WARM_UP_SWITCHES = ("AITER_FLYDSL_AOT_WARM_UP", "AITER_FLYDSL_AOT_WARM_UP_SHAPES")
# (tuned_file, gfx, cu_num, shape) whose warm-up is settled for this process.
_WARMED_SHAPES: set = set()
# Tuned files whose warm-up raised: reported once, not at every shape.
_WARM_UP_ERRORS: set = set()


def warm_up_tuned_shape(
    tuned_file: str, n: int, k: int, gfx=None, cu_num=None, **cells
) -> bool:
    """Unless ``AITER_FLYDSL_AOT_WARM_UP=0`` (or
    ``AITER_FLYDSL_AOT_WARM_UP_SHAPES=0``, which leaves the warm-up of the
    other ops on), build the FlyDSL AOT entries of
    the shape a tuned GEMM lookup asks for the first time this process looks
    it up (``aiter.ops.flydsl.aot_warm_up``): the table's rows of that N and
    K and of the other key columns the lookup has (``cells``: ``q_dtype_w``,
    ``w_scale_block``, ``bias``, ...), at every tuned M, for the current GPU.
    Not the table's other shapes: by default the runtime reads the merged
    table of every model. ``gfx`` and ``cu_num`` are what the lookup reads
    rows for: a lookup for another device than the current GPU warms nothing
    up, as the entries of a device are filed under its own arch and CU count.

    A table with no FlyDSL replay (``aiter.aot.flydsl.gemm.TABLES``) has
    none, nor has a shape with no FlyDSL row for the device. The lookups call
    this at every M, so a settled shape returns at once, and a thread that
    meets a shape being warmed up waits for it; nothing here raises into a
    lookup. Returns whether the shape is settled for this process (a lookup
    that is not cached need not ask again): not while the warm-up is off,
    which a tuner may turn on again."""
    for switch in _WARM_UP_SWITCHES:
        if os.environ.get(switch, "").strip() == "0":
            return False
    cells = {name: str(value) for name, value in cells.items()}
    shape = (tuned_file, int(n), int(k), gfx, cu_num, tuple(sorted(cells.items())))
    if shape in _WARMED_SHAPES:
        return True
    try:
        from aiter.jit.utils.build_targets import base_gfx_arch

        from .flydsl import aot_warm_up
        from .flydsl.aot_cache import _cu_num, _target_arch

        # Off for now (a prebuild, a tuner): nothing to read the table for.
        if not aot_warm_up.shapes_enabled():
            return False
        table = _replay_table(tuned_file)
        arch, cu = _target_arch(), _cu_num()
        if (
            table is None
            or (gfx is not None and base_gfx_arch(gfx) != base_gfx_arch(arch))
            or (cu_num is not None and int(cu_num) != cu)
            or not _has_tuned_rows(
                table, tuned_file, shape[1], shape[2], cells, arch, cu
            )
        ):
            # No replay, another device's lookup, or no FlyDSL row of the
            # shape here: an untuned shape runs a heuristic's kernel, which
            # its first launch builds.
            settled = True
        else:
            outcome = aot_warm_up.warm_up_shape(
                "aiter.aot.flydsl.gemm", tuned_file, n=shape[1], k=shape[2], **cells
            )
            # None under COMPILE_ONLY, and off for now (a tuner turns the
            # builds off after aiter is imported): a later lookup asks again.
            settled = outcome is not None and outcome != aot_warm_up.OFF
    except ImportError as error:
        # No FlyDSL (it is optional on some installs): no kernel to warm up,
        # and nothing to tell at every table of another backend.
        logger.debug(f"FlyDSL AOT warm-up of tuned GEMM shapes is off: {error}")
        settled = True
    except Exception as error:  # noqa: BLE001  a lookup goes on without it
        if tuned_file not in _WARM_UP_ERRORS:
            _WARM_UP_ERRORS.add(tuned_file)
            logger.warning(
                f"FlyDSL AOT warm-up of the shapes of {tuned_file} skipped: "
                f"{type(error).__name__}: {error}"
            )
        settled = True
    if settled:
        _WARMED_SHAPES.add(shape)
    return settled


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
