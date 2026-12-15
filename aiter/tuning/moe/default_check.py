# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Check a tuned fmoe row against the default config on unseen routings.

The winner and the default config (no tuned row) run the whole ``fused_moe``
on routings the tuner never times. A row slower than the default by more than
``CHECK_TOLERANCE`` is dropped, and so is one with an incorrect output when
``fused_moe`` ran it. If the shape already has a row on file with another
config, that row is timed too: when the winner is dropped, the shape keeps it
if it passes or falls back to the default; when both pass, the faster stays.

A run counts only if ``fused_moe`` dispatched the row: its lookup key can
differ from the row's (padded token, runtime activation dtype), and it
discards rows a call cannot run. A row that does not run, or whose result
cannot be put down to it, leaves the CSV as it was and the shape untuned; an
incorrect output is never written.
"""

import dataclasses
import enum
import functools
import math

import pandas as pd

CHECK_ROUTINGS = (10, 11, 12)
CHECK_TOLERANCE = 0.01
_STR_COLS = ("act_type", "dtype", "q_dtype_a", "q_dtype_w", "q_type")
_INT_COLS = ("run_1stage", "xbf16", "flat", "nt")
# A CSV column with a blank cell reads back as floats, and the kernel bindings
# take no float block_m or ksplit. A blank stays blank: 0 is a valid ksplit.
_WHOLE_COLS = ("block_m", "ksplit")
# What fused_moe runs for a row; the rest are its keys and measurements.
CONFIG_COLS = (
    "block_m",
    "ksplit",
    "kernelName1",
    "kernelName2",
    "run_1stage",
    "xbf16",
    "flat",
    "nt",
)


def shape_frame(keys, key):
    """One untuned row for ``run_config``: the shape ``key`` with ``keys``."""
    frame = pd.DataFrame([dict(zip(keys, key))])
    for col in _STR_COLS:
        if col in frame.columns:
            frame[col] = frame[col].astype(str)
    return frame


def table_frame(columns, rows):
    """A tuned table with ``rows`` that ``fused_moe`` reads like ``result_to_csv``'s."""
    frame = pd.DataFrame(rows, columns=columns)
    for col in _STR_COLS:
        if col in frame.columns:
            frame[col] = frame[col].astype(str)
    for col in _INT_COLS:
        if col in frame.columns:
            frame[col] = frame[col].fillna(0).astype(int)
    for col in _WHOLE_COLS:
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col]).astype("Int64")
    return frame


def _cell(value):
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return ""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value).strip()


def same_config(row, other):
    """Whether two tuned rows (Series or dicts) run the same kernels: a CSV
    cell read back as NaN, 16.0 or "16" matches the winner's None or 16."""
    return all(_cell(row.get(c)) == _cell(other.get(c)) for c in CONFIG_COLS)


def dispatch_signature(metadata):
    """What ``fused_moe`` launches for ``metadata`` (a ``get_2stage_cfgs``
    result), comparable across lookups, which build new partials each time."""
    return None if metadata is None else _signature(metadata)


def _signature(value):
    if value is None or isinstance(value, (bool, int, float, str, enum.Enum)):
        return value
    if isinstance(value, functools.partial):
        return (
            "partial",
            _signature(value.func),
            _signature(value.args),
            _signature(value.keywords),
        )
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return (
            type(value).__qualname__,
            tuple(
                (f.name, _signature(getattr(value, f.name)))
                for f in dataclasses.fields(value)
            ),
        )
    if isinstance(value, (list, tuple)):
        return tuple(_signature(v) for v in value)
    if isinstance(value, dict):
        return tuple(sorted((str(k), _signature(v)) for k, v in value.items()))
    if callable(value) and hasattr(value, "__qualname__"):
        return f"{getattr(value, '__module__', '')}.{value.__qualname__}"
    # Not repr: one with an address would tell two equal lookups apart.
    return type(value).__qualname__


def attribution(run, default):
    """How ``run`` (a table with one row) relates to the default run: "row"
    when ``fused_moe`` launched something else, so it used the row, "same"
    when it launched the same, "unknown" when either lookup is missing (the
    run failed before it)."""
    ours, theirs = run.get("dispatch"), default.get("dispatch")
    if ours is None or theirs is None:
        return "unknown"
    return "same" if ours == theirs else "row"


# run_config statuses of a run that finished with an incorrect output.
_WRONG_OUTPUT = ("mismatch", "error:output is all zeros", "error:nonfinite output")


def run_outcome(result):
    """ "ok", "wrong" (it ran and the output is incorrect) or "failed" (it
    did not run: a build, an unsupported call, memory, a nonfinite
    reference...)."""
    us = result.get("e2e_us", -1)
    status = str(result.get("status", ""))
    if status == "ok" and math.isfinite(us) and us > 0:
        return "ok"
    return "wrong" if status.startswith(_WRONG_OUTPUT) else "failed"


def ran_without_lookup(*results):
    """Whether a ``run_config`` result finished without a ``get_2stage_cfgs``
    lookup: ``fused_moe`` took a path that skips it (``AITER_MOEV2``, bf16
    with a small M on gfx1201), so the check cannot tell what it ran."""
    return any(
        r.get("dispatch") is None and run_outcome(r) != "failed" for r in results
    )


def judge_row(row, default, tolerance=CHECK_TOLERANCE):
    """What the check does with a row, from its ``run_config`` result and the
    default's:

    - "drop": its output is incorrect and ``fused_moe`` ran the row, or it is
      slower than the default by more than ``tolerance``;
    - "keep": it is not slower, or it runs after its lookup and the default
      does not;
    - "unused": it runs correctly, but ``fused_moe`` launched the same as
      with no row;
    - "inconclusive": it did not run, or the result cannot be put down to
      the row (an incorrect output, a time without both lookups, or a run
      without its lookup against a default that fails).
    """
    outcome = run_outcome(row)
    source = attribution(row, default)
    if outcome == "failed":
        return "inconclusive"
    if outcome == "wrong":
        return "drop" if source == "row" else "inconclusive"
    if source == "same":
        return "unused"
    if run_outcome(default) != "ok":
        return "inconclusive" if row.get("dispatch") is None else "keep"
    if source == "unknown":
        return "inconclusive"
    return "keep" if row["e2e_us"] <= default["e2e_us"] * (1 + tolerance) else "drop"
