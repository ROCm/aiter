# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Backend tuner for ``aiter.top_k_per_row_decode``.

Times the three backends decode dispatch can route to -- the adaptive kernel,
the single-launch kernel, and the default path (the FlyDSL one-block kernel
where the host runs it, else the C++ one) -- with the decode benchmark's
inputs, check and graph-replay timer, and writes one row per shape::

    python3 csrc/topk_per_row_decode/topk_per_row_decode_tune.py \\
        -i aiter/configs/topk_per_row_decode_untuned.csv \\
        -o aiter/configs/topk_per_row_decode_tuned.csv

The host sees neither a row's live length nor the exact width and row count
inside a tuned row's range, so each shape is timed at four widths and two row
counts across that range, each at six live-length patterns. A backend is eligible only if no condition runs it
more than 2% slower than the untuned dispatch; the eligible ones are ordered by
geomean. ``--records`` keeps every timing as jsonl.
"""

from __future__ import annotations

import contextlib
import functools
import importlib.util
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, ClassVar

import pandas as pd
import torch

from aiter import logger
from aiter.jit.core import AITER_CONFIG_TOPK_PER_ROW_DECODE, AITER_ROOT_DIR
from aiter.ops import topk_decode_gate as gate
from aiter.utility.base_tuner import TunerCommon

LOOKUP_KEYS = ["gfx", "cu_num", "stable", "k", "width", "rows"]
ROUTES = ("adaptive", "single", "default")
RESULT_COLS = [
    "backend",
    "order",
    "us",
    *(f"{r}_us" for r in ROUTES),
]
# Live length of a short row: a chat-length context, well under every tuned width.
SHORT_LIVE = 1024
# Worst ratio to the untuned dispatch's time a backend may reach on a condition.
FLOOR = 0.98
_BENCH_PATH = (
    Path(AITER_ROOT_DIR)
    / "op_tests"
    / "op_benchmarks"
    / "flydsl"
    / "bench_topk_per_row_decode.py"
)


def _load_bench():
    """Inputs, check, timer and arms shared with the decode benchmark."""
    spec = importlib.util.spec_from_file_location("_topk_decode_bench", _BENCH_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


B = _load_bench()


def _geomean(values) -> float:
    values = list(values)
    return math.exp(sum(math.log(v) for v in values) / len(values))


def _widths(width: int) -> list[int]:
    """The key's width range (below, width] at its quarters; 4096 has no range."""
    below = max((w for w in gate._ADAPTIVE_WIDTHS if w < width), default=0)
    if not below:
        return [width]
    return [below + (width - below) * j // 4 for j in range(1, 5)]


def _rows(rows: int) -> list[int]:
    """The middle and the end of the key's row range (rows/2, rows]."""
    return [rows] if rows <= 2 else [rows * 3 // 4, rows]


def _profiles(width: int, rows: int) -> list[str]:
    short = SHORT_LIVE
    ps = [f"u{short}", f"u{width // 2}", "full"]
    if rows >= 2:
        ps.append(f"b1x{width}+{rows - 1}x{short}")
    if rows // 2 >= 2:
        ps.append(f"b{rows // 2}x{width}+{rows - rows // 2}x{short}")
    return ps + ["logspread"]


def conditions(stable: int, k: int, width: int, rows: int) -> list:
    """Every cell the tuned row (width, rows) speaks for at k."""
    return [
        B.Cell("T", w, r, k, stable, p)
        for w in _widths(width)
        if k <= w
        for r in _rows(rows)
        for p in _profiles(w, r)
    ]


def pick_route(med: dict[str, list[float]], main: list[str]) -> dict:
    """The eligible routes fastest first, and each route's worst ratio to the
    untuned dispatch (`main`, the route it takes per condition), regret and geomean."""
    best = [min(ts) for ts in zip(*med.values())]
    main_t = [med[m][i] if m in med else None for i, m in enumerate(main)]
    vs_main = {
        r: min(m / t for m, t in zip(main_t, ts) if m is not None)
        for r, ts in med.items()
    }
    us = {r: _geomean(ts) for r, ts in med.items()}
    order = sorted((r for r in med if vs_main[r] >= FLOOR), key=us.get)
    if None in main_t:
        order = []
    return {
        "order": order,
        "vs_main": vs_main,
        "regret": {r: max(t / b for t, b in zip(ts, best)) for r, ts in med.items()},
        "us": us,
    }


def tuned_row(row, p) -> dict:
    """One tuned CSV row from `pick_route`'s answer."""
    order = p["order"]
    return {
        **{c: row[c] for c in LOOKUP_KEYS},
        "backend": order[0] if order else "",
        "order": ";".join(order),
        "us": round(p["us"][order[0]], 2) if order else pd.NA,
        **{f"{r}_us": round(p["us"][r], 2) if r in p["us"] else pd.NA for r in ROUTES},
    }


def main_route(gfx: str, cell) -> str:
    backend = gate.untuned_backend(
        gfx, bool(cell.stable), cell.width, cell.rows, cell.k
    )
    return "single" if backend == gate.BACKEND_SINGLE else "default"


def _time_op(cell) -> tuple[float, bool]:
    """The production op's graph-replay time on `cell`, seed 0, and its check."""
    from aiter.ops.topk import top_k_per_row_decode

    x, sl = B.make_inputs(cell, 0)
    out = torch.empty(cell.rows, cell.k, dtype=torch.int32, device="cuda")
    call = functools.partial(
        top_k_per_row_decode, x, 1, sl, out, cell.rows, x.stride(0), x.stride(1),
        cell.k, bool(cell.stable),
    )  # fmt: skip
    call()
    torch.cuda.synchronize()
    return statistics.median(B.timer1(call)), B.check(x, sl, out, cell.k)


class TopkPerRowDecodeTuner(TunerCommon):
    ARG_DEFAULTS: ClassVar[dict[str, Any]] = {
        **TunerCommon.ARG_DEFAULTS,
        "untune_file": f"{AITER_ROOT_DIR}/aiter/configs/topk_per_row_decode_untuned.csv",
        "tune_file": AITER_CONFIG_TOPK_PER_ROW_DECODE,
        "config_env_name": "AITER_CONFIG_TOPK_PER_ROW_DECODE",
        "batch": 10,
    }

    def __init__(self):
        super().__init__(
            "topk_per_row_decode_tuned",
            LOOKUP_KEYS,
            RESULT_COLS,
            "aiter.top_k_per_row_decode backend tuner",
        )
        self._arms = None
        self._default_arm = {}

    def _setup_specific_arguments(self):
        self.parser.add_argument(
            "--seeds",
            type=int,
            nargs="+",
            default=[0, 1],
            help="Input seeds; each condition takes the median over them",
        )
        self.parser.add_argument(
            "--records", default=None, help="jsonl of every timing, appended"
        )

    def _clear_op_caches(self):
        gate.reload_tuned_table()

    def _restore_config_env(self, env_name, old_val, old_rebuild=0):
        super()._restore_config_env(env_name, old_val, old_rebuild)
        self._clear_op_caches()

    @property
    def arms(self):
        if self._arms is None:
            self._arms = B.Arms()
        return self._arms

    def default_arm(self, cell) -> str:
        """The kernel the default path runs for this shape: oneblock or hip."""
        key = (cell.width, cell.rows, cell.k)
        if key not in self._default_arm:
            host = self.arms.host
            x = torch.empty(cell.rows, cell.width, device="cuda")
            sl = torch.empty(cell.rows, dtype=torch.int32, device="cuda")
            out = torch.empty(cell.rows, cell.k, dtype=torch.int32, device="cuda")
            one_block = host._is_flydsl_radix_topk_one_block_supported(
                x, None, sl, out, None, cell.rows, x.stride(0), x.stride(1),
                cell.k, is_decode=True, next_n=1,
            )  # fmt: skip
            self._default_arm[key] = "oneblock" if one_block else "hip"
            del x, sl, out
        return self._default_arm[key]

    def pre_process(self, args):
        gfx, cu_num = self.get_gfx(), self.get_cu_num()
        untunedf = self.get_untuned_gemm_list(args.untune_file)
        untunedf["gfx"], untunedf["cu_num"] = gfx, cu_num
        self.untunedf = untunedf[LOOKUP_KEYS].drop_duplicates().reset_index(drop=True)
        self.tunedf = self.get_tuned_gemm_list(args.tune_file)
        if args.all or self.tunedf.empty:
            return
        tuned = {
            tuple(str(r[c]) for c in LOOKUP_KEYS) for _, r in self.tunedf.iterrows()
        }
        keep = [
            tuple(str(r[c]) for c in LOOKUP_KEYS) not in tuned
            for _, r in self.untunedf.iterrows()
        ]
        self.untunedf = self.untunedf[keep].reset_index(drop=True)

    def tune_shape(self, row, args) -> dict | None:
        shape = tuple(int(row[c]) for c in ("stable", "k", "width", "rows"))
        cells = conditions(*shape)
        if not cells:
            return None
        times = {r: [[] for _ in cells] for r in ROUTES}
        bad = set()
        with (
            open(args.records, "a") if args.records else contextlib.nullcontext()
        ) as sink:
            for i, cell in enumerate(cells):
                default = self.default_arm(cell)
                for j, seed in enumerate(args.seeds):
                    for rec in B.run_cell(
                        self.arms,
                        cell,
                        ("adaptive", "single", default),
                        seed,
                        i + j,
                        ("t1",),
                    ):
                        route = "default" if rec["arm"] == default else rec["arm"]
                        if sink:
                            print(json.dumps({**rec, "route": route}), file=sink)
                        if not rec["supported"]:
                            bad.add(route)
                        elif not rec["correct"]:
                            bad.add(route)
                            logger.warning(f"{cell} {route} wrong: {rec.get('error')}")
                        else:
                            times[route][i].append(rec["t1"])
        med = {
            r: [statistics.median(t) for t in ts]
            for r, ts in times.items()
            if r not in bad
        }
        if not med:
            return None
        main = [main_route(row["gfx"], c) for c in cells]
        p = pick_route(med, main)
        result = tuned_row(row, p)
        vs_main = ", ".join(f"{r} {p['vs_main'][r]:.4f}" for r in med)
        print(
            f"{shape}: order [{result['order']}] over {len(cells)} conditions,"
            f" vs main {vs_main}",
            flush=True,
        )
        return result

    def tune(self, untunedf, tunedf, args):
        rows = []
        for _, row in untunedf.iterrows():
            result = self.tune_shape(row, args)
            if result is None:
                self.failed = pd.concat(
                    [self.failed, pd.DataFrame([row.to_dict()])], ignore_index=True
                )
            else:
                rows.append(result)
            torch.cuda.empty_cache()
        return rows

    def post_process(self, results, args, topk=-1, fast_mode=False):
        return pd.DataFrame(results, columns=self.columns)

    def result_to_csv(self, results, file, concat=False):
        old = self.get_tuned_gemm_list(file)
        merged = self.update_tunedf(old, results.loc[:, self.columns])
        merged = merged.drop_duplicates(subset=self.keys, keep="last")
        merged.to_csv(file, index=False)
        self.success = pd.concat([self.success, results], ignore_index=True)

    def run_config(self, args):
        """The production op on each tuned row's own width, full rows, seed 0."""
        results = []
        for _, row in self.untunedf.iterrows():
            stable, k, width, rows = (
                int(row[c]) for c in ("stable", "k", "width", "rows")
            )
            cell = B.Cell("T", width, rows, k, stable, "full")
            label = f"stable={stable} k={k} width={width} rows={rows}"
            try:
                us, ok = _time_op(cell)
                status = "ok" if ok else "wrong"
            except Exception as exc:  # noqa: BLE001
                us, status = -1.0, f"error: {exc}"
            results.append(
                {"shape": label, "e2e_us": us, "kernel_us": us, "status": status}
            )
            torch.cuda.empty_cache()
        return results

    def tune_summary(self, status):
        logger.info(
            f"Tuning {status}: {len(self.success)} shapes tuned, "
            f"{len(self.failed)} without a correct backend"
        )
        if not self.failed.empty:
            print(self.failed.to_string(index=False), flush=True)
            sys.exit(1)
        if status != "Finished":
            sys.exit(1)

    def result_to_df(self, results):
        return pd.DataFrame(results, columns=self.columns)


if __name__ == "__main__":
    tuner = TopkPerRowDecodeTuner()
    tuner.run(tuner.parse_args())
