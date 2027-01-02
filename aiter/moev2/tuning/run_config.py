# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""`python -m aiter.moev2.tuning --run-config TABLE ...`: time the rows of tuned tables
through v2 dispatch, as the legacy tuner's `--run_config` times `fused_moe` per row.

The tables (v2 plan files or legacy tuned CSVs) are read as `AITER_MOEV2_TUNED_TABLE`
names them in replace mode (`replace_tables`), by this process and the workers it
starts, so dispatch reads their rows and no shipped one. `--run-config` without a table
times the keys of the input CSVs (`inputs`, `--keys-from`) with the tables dispatch
reads today instead. Each key of the rows of this GPU's gfx and CU count (`read_rows`)
runs once, in a worker of `tuning.pool` (`run`): the tuner's inputs (`inputs.build`:
the call and its torch reference), the call through `api.fused_moe`, its output checked
(`measure.check_output`: an error ratio at most `--err-ratio`, or a cosine distance at
most `--cos-tol`, the limits of the legacy run), then timed in the key's deployment mode
(`measure.deploy_mode`, or `--mode`) over rotating copies of the call, the output of
each copy checked again (`measure.time_calls`). An eager time includes the host work of
the call, `api.fused_moe`'s dispatch decision among it (the legacy entries cache it per
call signature, `call_cache`; `api.fused_moe` decides each call); `--mode graph` times
the device work, as the legacy run's profiler does. `--swiglu-limit` runs every call and
its reference with that limit (legacy's AITER_MXFP4_TUNE_SWIGLU_LIMIT); as in dispatch,
a clamped SiLU call of the FP8 quant types then reads the shipped swiglu_limit table.

A row reports the path and plan its call runs (`executed`: the first claiming path that
resolves the call, with the call's own facts, as `api.fused_moe` tries them), how the
lookup reads the key's row (`lookup`: exact, at a smaller token tier, the
activation-agnostic row, a tuner row, or none), the warnings dispatch logs for the key
(a row it discards), the time the row records, the time measured, the error ratio, the
cosine distance and the status: `ok`; `unused` (a named table's row whose call passes,
but the call runs another plan than the row's: `uses_row`); `mismatch` (a wrong output);
`error` (the call raises, no input builder or path takes the key, or the row is not
run). A row is not left out: a later row of a key already read (dispatch reads the
first) is `unused`, an FHMoE row or a TP row (path comm_fused), which this does not
time, and a row whose key does not read, are `error`s with the reason. Rows of another
gfx or CU count are skipped, and counted; a legacy table's `flydsl_fallback` rows and a
plan file's `legacy_replaced` rows are read with their key's row, and a plan file's rows
of a key on several paths are one call.

The report goes to stdout (and with `-o` to a CSV of `REPORT_COLUMNS`), with the keys
of the rows not `ok` in the untuned format, to tune them again. The exit status is 1
when a row is not `ok`, else 0.
"""

import contextlib
import csv
import functools
import inspect
import logging
import os
import pathlib
from dataclasses import dataclass, replace

import torch

from aiter.ops.moe_limits import activation_clamp

from .. import api, envs, paths
from ..dispatch import resolver, tuned, tuned_plans, tuned_table
from ..dispatch.convert import KEY_FIELDS, paths_taking, problem_of
from . import inputs as tuning_inputs
from . import measure
from .pool import Failed, Pool, Restart
from .task import DEVICE_UNUSABLE, device_usable

OK, UNUSED, MISMATCH, ERROR = "ok", "unused", "mismatch", "error"
REPORT_COLUMNS = tuned_plans.KEY_COLUMNS + (
    "table_row",
    "path",
    "plan",
    "lookup",
    "table_us",
    "e2e_us",
    "mode",
    "cov",
    "err_ratio",
    "cos_dist",
    "status",
    "reason",
    "notes",
)


class TableError(ValueError):
    """The tables named cannot be read alone."""


@contextlib.contextmanager
def replace_tables(files):
    """This process, and the workers it starts meanwhile, read the tuned tables `files`
    alone (`AITER_MOEV2_TUNED_TABLE` in replace mode). Raises `TableError` for a missing
    file, while `AITER_MOEV2_TUNED_TABLE` is set already, or while a legacy table
    variable is (`envs.legacy_tuned_tables`)."""
    missing = [f for f in files if not os.path.isfile(f)]
    if missing:
        raise TableError(f"--run-config {', '.join(missing)}: no such file")
    if envs.tuned_table_files():
        raise TableError(
            f"--run-config tables and {envs.AITER_MOEV2_TUNED_TABLE} are both set: "
            "unset it"
        )
    names = (envs.AITER_MOEV2_TUNED_TABLE, envs.AITER_MOEV2_TUNED_TABLE_MODE)
    saved = {name: os.environ.get(name) for name in names}
    os.environ[envs.AITER_MOEV2_TUNED_TABLE] = os.pathsep.join(
        os.path.abspath(f) for f in files
    )
    os.environ[envs.AITER_MOEV2_TUNED_TABLE_MODE] = "replace"
    envs.reload()
    tuned.clear_cache()
    try:
        legacy = envs.legacy_tuned_tables()
        if legacy:
            raise TableError(
                f"{', '.join(legacy)} set: v2 reads only the --run-config tables, "
                f"unset {', '.join(legacy)}"
            )
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        envs.reload()
        tuned.clear_cache()


@dataclass(frozen=True)
class Row:
    """A key to time: `label` (the file and line of its row), its key columns'
    values (`keys`, over `tuned_plans.KEY_COLUMNS`), its `problem`, the time its row
    records (`table_us`) and whether it is a named table's row (`tuned`); or, with
    `status`, why it does not run (`reason`)."""

    label: str
    keys: tuple
    problem: object = None
    table_us: float | None = None
    tuned: bool = False
    status: str | None = None
    reason: str | None = None


def _blank(row, column) -> bool:
    return not str(row.get(column) or "").strip()


def _recorded_us(row) -> float | None:
    for column in ("us", "e2e_us"):
        try:
            return float(row[column])
        except (KeyError, TypeError, ValueError):
            continue
    return None


def with_swiglu_limit(problem, limit):
    """`problem` called with the caller's `swiglu_limit` `limit`."""
    act = problem.activation
    clamp = activation_clamp(act.activation, limit, problem.is_g1u1)
    return replace(problem, activation=replace(act, swiglu_limit=clamp))


def read_rows(files, arch, cu_num, tuned_rows=True, swiglu_limit=None, log=print):
    """A `Row` per row of `files` of `arch` and `cu_num` (an empty `gfx` or `cu_num` is
    this GPU's) but the replaced rows, the rows of a key a plan file holds on several
    paths after the first, and the rows of another gfx or CU count, which are counted
    in `log`. `tuned_rows`: the files are the tables dispatch reads."""
    rows, first, other = [], {}, 0
    for name in files:
        with open(name, newline="") as f:
            reader = csv.DictReader(f)
            plan_file = tuned_plans.is_plan_file(reader.fieldnames)
            columns = set(reader.fieldnames or ())
            fhmoe_table = (
                not plan_file and set(tuned.DEDICATED_INDEX_COLUMNS) <= columns
            )
            for n, row in enumerate(reader, 2):
                label = f"{name}:{n}"
                raw = tuple(str(row.get(c) or "") for c in tuned_plans.KEY_COLUMNS)

                def failed(reason, status=ERROR, keys=raw, label=label):
                    rows.append(Row(label, keys, status=status, reason=reason))

                if (
                    str(row.get("_tag") or "").strip() == tuned.FLYDSL_FALLBACK_TAG
                    or row.get("mode") == tuned_plans.REPLACED_MODE
                ):
                    continue
                try:
                    gfx, cus = row.get("gfx") or arch, int(row.get("cu_num") or cu_num)
                except ValueError as error:
                    failed(f"the key is not read: {error}")
                    continue
                if gfx != arch or cus != cu_num:
                    other += 1
                    continue
                if fhmoe_table or not _blank(row, "shared_expert_id"):
                    failed("an FHMoE row: --run-config does not time FHMoE calls")
                    continue
                if not _blank(row, "tp"):
                    failed(
                        f"a TP row (path {row.get('path')}): --run-config does not "
                        "time collectives"
                    )
                    continue
                try:
                    problem = problem_of(row, arch, cu_num)
                except (AttributeError, KeyError, TypeError, ValueError) as error:
                    failed(f"the key is not read: {error}")
                    continue
                if swiglu_limit is not None:
                    problem = with_swiglu_limit(problem, swiglu_limit)
                keys = tuned_plans.key_values(problem)
                held = first.setdefault(keys, (name, label, plan_file))
                if held[1] != label:
                    if plan_file and held[0] == name:
                        continue
                    failed(f"the row of {held[1]} of this key is read first", UNUSED)
                    continue
                us = _recorded_us(row)
                rows.append(Row(label, keys, problem, us, tuned_rows))
    if other:
        log(f"skipped {other} rows of another gfx or CU count")
    return rows


@dataclass(frozen=True)
class Timed:
    """A key `run` times, with the settings of the run."""

    problem: object
    mode: str | None = None  # "graph" or "eager"; None: `measure.deploy_mode`
    iters: int = 50
    warmup: int = 3
    seed: int = 0
    err_ratio: float = measure.ERR_RATIO
    cos_tol: float = measure.COS_TOL


@dataclass
class Measured:
    """What `run` finds for a key: see the module docstring. `path` and `plan`: what
    the call runs (`executed`); `used`: that plan is the row's (`uses_row`); `reason`:
    None when the call passed every check."""

    path: str = ""
    plan: str = ""
    lookup: str = ""
    used: bool = False
    notes: str = ""
    e2e: object = None  # measure.Timing
    err_ratio: float | None = None
    cos: float | None = None
    reason: str | None = None

    @property
    def ok(self) -> bool:
        return self.reason is None


def dispatched(problem):
    """`(path, resolution)`: the first path taking `problem` whose resolution has a
    plan, in the order `api.fused_moe` tries them; else `(None, why not)`."""
    names = paths_taking(problem)
    if not names:
        return None, "no registered path takes the key"
    declines = []
    for name in names:
        resolution = resolver.resolve(problem, paths.registered()[name].segments)
        if resolution.plan is not None:
            return name, resolution
        declines.append(f"{name}: {resolution.declined}")
    return None, "declined: " + "; ".join(declines)


def executed(call):
    """`(path, resolution)` of what `api.fused_moe(**call)` runs, resolved with the
    call's own facts (`Path.resolve`: the first claiming path that does not decline
    it), or `(None, None)`; a path without `resolve` gives `(name, None)`."""
    bound = inspect.signature(api.fused_moe).bind(**call)
    bound.apply_defaults()
    for path, path_call in api.claiming_paths(dict(bound.arguments)):
        if path.resolve is None:
            return path.name, None
        resolution = path.resolve(path_call)
        if resolution is not None:
            return path.name, resolution
    return None, None


def reads_row(problem) -> bool:
    """Whether dispatch reads the tables' own row of `problem`'s key: its tuner row,
    which a clamped call does not read, or its exact row, which `resolver.select_row`
    keeps (it can pick the swiglu_limit table's row or the stage-2 FP8 row instead)."""
    found = tuned_table.lookup(problem)
    if found.tuner:
        return not tuned_table.limit_tag(problem)
    if found.cells is None or not found.exact or found.tier != problem.shape.m:
        return False
    return resolver.select_row(problem, [], found) is found.cells


def uses_row(problem, key, run) -> bool:
    """Whether the call of `problem` runs its row: the key's plan is tuned from the
    row (`key`: `dispatched`; `reads_row`) and the call runs that plan (`run`:
    `executed`), which its call facts can change."""
    (path, resolution), (run_path, run_resolution) = key, run
    return (
        resolution.plan.source == "tuned"
        and run_path == path
        and run_resolution is not None
        and run_resolution.plan == resolution.plan
        and reads_row(problem)
    )


def lookup(problem) -> str:
    """How dispatch's lookup reads `problem`'s row (`tuned_table.lookup`)."""
    found = tuned_table.lookup(problem)
    if found.tuner:
        return "tuner row"
    if found.cells is None:
        return "none"
    if not found.exact:
        return f"activation-agnostic at M={found.tier}"
    if found.tier != problem.shape.m:
        return f"at M={found.tier}"
    return "exact"


def _errors(out, ref) -> tuple:
    if tuple(out.shape) != tuple(ref.shape):
        return None, None
    return measure.errors(out, ref)


def _measure(measured, task):
    problem = task.problem
    path, resolution = dispatched(problem)
    if path is None:
        measured.reason = resolution
        return
    measured.path, measured.plan = path, resolution.plan.describe()
    measured.lookup = lookup(problem)
    measured.notes = "; ".join(
        str(message) for level, message in resolution.logs if level >= logging.WARNING
    )
    inputs = tuning_inputs.build(problem, task.seed)
    call, ref = inputs.call, inputs.reference
    run_path, run_resolution = executed(call)
    if run_resolution is not None:
        measured.path, measured.plan = run_path, run_resolution.plan.describe()
    measured.used = uses_row(problem, (path, resolution), (run_path, run_resolution))
    out = api.fused_moe(**call)
    torch.cuda.synchronize()
    measured.err_ratio, measured.cos = _errors(out, ref)
    measured.reason = measure.check_output(out, ref, task.err_ratio, task.cos_tol)
    del out
    if measured.reason is not None:
        return
    copies = measure.copy_count(call, torch.cuda.mem_get_info()[0])
    runs = [
        functools.partial(api.fused_moe, **c) for c in measure.rotations(call, *copies)
    ]
    measured.e2e, measured.reason = measure.time_calls(
        runs,
        task.mode or measure.deploy_mode(problem),
        task.iters,
        task.warmup,
        lambda out: measure.check_output(out, ref, task.err_ratio, task.cos_tol),
    )


# What a call, its inputs or its check raise is the row's failure; anything else the
# pool reports (`pool.Failed`).
_CALL_ERRORS = (
    ArithmeticError,
    AssertionError,
    AttributeError,
    LookupError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
)


def run(task) -> Measured:
    """Time `task`'s key (a `Timed`) as the module docstring says; restarts the worker
    (`pool.Restart`) when a failure left the device unusable."""
    measured = Measured()
    try:
        _measure(measured, task)
    except tuning_inputs.Unsupported as error:
        measured.reason = f"unsupported: {error}"
    except _CALL_ERRORS as error:
        measured.reason = f"{type(error).__name__}: {str(error)[:500]}"
    if not measured.ok and not device_usable():
        measured.reason += DEVICE_UNUSABLE
        raise Restart(measured)
    return measured


def status(row, measured) -> tuple:
    """`(status, reason)` of `row` timed as `measured` (a `Measured`, or the pool's
    `Failed`)."""
    if row.status is not None:
        return row.status, row.reason
    if isinstance(measured, Failed):
        return ERROR, measured.reason
    reason = measured.reason
    if reason is not None:
        wrong = measure.correctness_failure(reason) and "declined: " not in reason
        return (MISMATCH if wrong else ERROR), reason
    if row.tuned and not measured.used:
        return UNUSED, f"dispatch runs {measured.plan}, not the row ({measured.lookup})"
    return OK, ""


def _number(value, spec) -> str:
    return "" if value is None else format(value, spec)


def report_row(row, measured) -> dict:
    """`row`'s line of the report, over `REPORT_COLUMNS`."""
    out = dict(zip(tuned_plans.KEY_COLUMNS, row.keys))
    out["table_row"] = row.label
    out["table_us"] = _number(row.table_us, ".3f")
    out["status"], out["reason"] = status(row, measured)
    if isinstance(measured, Measured):
        e2e = measured.e2e
        out.update(
            path=measured.path,
            plan=measured.plan,
            lookup=measured.lookup,
            e2e_us=_number(None if e2e is None else e2e.median_us, ".3f"),
            mode="" if e2e is None else e2e.mode,
            cov=_number(None if e2e is None else e2e.cov, ".4f"),
            err_ratio=_number(measured.err_ratio, ".4g"),
            cos_dist=_number(measured.cos, ".4g"),
            notes=measured.notes,
        )
    return {c: out.get(c, "") for c in REPORT_COLUMNS}


def _shape(line) -> str:
    return ", ".join(
        f"{c}={line[c]}" for c in tuned_plans.KEY_COLUMNS if line[c] and c != "gfx"
    )


def summary(lines) -> list:
    """The text lines of the report `lines` (`report_row`s): a line per row, then the
    counts, then the keys of the rows not `ok` in the untuned format."""
    text = ["============= moev2 run-config results ============="]
    header = f"{'Row':<48} | {'Table(us)':>10} | {'E2E(us)':>10} | {'Status':>8}"
    text += [header, "-" * len(header)]
    for line in lines:
        text.append(
            f"{line['table_row'][-48:]:<48} | {line['table_us'] or 'N/A':>10} | "
            f"{line['e2e_us'] or 'N/A':>10} | {line['status'].upper():>8}"
        )
        text.append(f"keys: {_shape(line)}")
        if line["plan"]:
            text.append(f"plan ({line['path']}, row {line['lookup']}): {line['plan']}")
        for field in ("reason", "notes"):
            if line[field]:
                text.append(f"{field}: {line[field]}")
    counts = {}
    for line in lines:
        counts[line["status"]] = counts.get(line["status"], 0) + 1
    text.append(
        f"{len(lines)} rows: "
        + ", ".join(f"{n} {s}" for s, n in sorted(counts.items()))
    )
    failed = [line for line in lines if line["status"] != OK]
    if failed:
        columns = ("gfx", "cu_num") + KEY_FIELDS
        title = f"the {len(failed)} keys not ok (untuned format)"
        text += [f"============= {title} =============", ",".join(columns)]
        text += [",".join(line[c] for c in columns) for line in failed]
    return text


def main(args, arch, cu_num, devices, log) -> int:
    """`--run-config`: see the module docstring. `args`: the CLI's."""
    tables = args.run_config
    files = tables or args.inputs + args.keys_from
    settings = {
        "mode": args.mode,
        "iters": args.iters,
        "warmup": args.warmup,
        "seed": args.seed,
        "err_ratio": args.err_ratio,
        "cos_tol": args.cos_tol,
    }
    named = replace_tables(tables) if tables else contextlib.nullcontext()
    with named:
        rows = read_rows(files, arch, cu_num, bool(tables), args.swiglu_limit, log)
        timed = [r for r in rows if r.status is None]
        log(f"{arch} cu{cu_num}: {len(timed)} of {len(rows)} rows to time, {devices}")
        results = {}
        if timed:
            with Pool(run, devices=devices, timeout=args.timeout) as pool:
                tasks = [Timed(r.problem, **settings) for r in timed]
                for i, measured in pool.map(tasks):
                    results[timed[i].label] = measured
                    line = report_row(timed[i], measured)
                    log(
                        f"{timed[i].label}: {line['status']} "
                        f"{line['e2e_us'] or '-'} us {line['reason']}"
                    )
    if not rows:
        log(f"no rows for {arch}/cu{cu_num} in {', '.join(files)}: nothing was timed")
    lines = [report_row(r, results.get(r.label)) for r in rows]
    if args.output:
        pathlib.Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", newline="") as f:
            writer = csv.DictWriter(f, REPORT_COLUMNS)
            writer.writeheader()
            writer.writerows(lines)
    print("\n".join(summary(lines)), flush=True)
    return 0 if all(line["status"] == OK for line in lines) else 1
