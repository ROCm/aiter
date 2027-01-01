# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Differential test of aiter.moev2 against the legacy MoE code.

CPU (`--check`): for every key of the legacy snapshot that a registered v2 path claims,
the v2 plan (in the snapshot record format) must equal the legacy golden record, and the
log lines v2 dispatch emits must equal the ones `get_2stage_cfgs` emits for the key. A
claimed key may differ only where v2 differs by design, as `intended_differences.py`
lists (checked on GPU against the torch reference instead); otherwise a bug fix lands
in the legacy code first, with the snapshot regenerated. A key a path takes and declines
although legacy runs it must be listed in `known_declines.py`.

    python tests/moe_dispatch/differential.py --check [--arch gfx950]
    python tests/moe_dispatch/differential.py --check --env AITER_FLYDSL_FORCE=0

`--env NAME=VALUE` sets a dispatch-affecting variable for legacy and v2 alike; the legacy
records are then generated live rather than read from the golden files (which hold the
default environment). The keys are split across `--jobs` processes.

The call-only archs (gfx1250, `arch_sim.CALL_ONLY_ARCHS`), which the snapshot does not
cover, are checked the same way on the keys their calls reach past the grouped branch
(`keys.call_only_keys`), against live legacy records of the frozen tables.

Each model with overlay tables (`model_configs/models/<key>/`) is checked after that
(`--model-key <key>` alone checks one): with `AITER_CONFIGS.set_model_key` naming it,
the keys its overlay changes on the archs it has rows for (`keys.model_keys`), against
live legacy records of the shipped tables, which the snapshot does not freeze.

    python tests/moe_dispatch/differential.py --check --model-key muse_spark_open

GPU: `run_differential(path_name, call)` runs one call through AITER_MOEV2=off and
AITER_MOEV2=<path> and compares the kernel launches and outputs (see
tests/moe_dispatch/gpu_differential.py); `run_staged_differential` does the same for
the call through `fused_moe_prepare_stage2` and `fused_moe_run_stage2`.

NOTE: part of the aiter.moev2 migration (under active development, not graduated).
Please coordinate changes with the moev2 owners (@qli88). See aiter/moev2/README.md.

Golden snapshots: after an intended change to legacy MoE dispatch, run
`python tests/moe_dispatch/snapshot.py --update` and paste the changes it prints into
the PR.
"""

import argparse
import contextlib
import dataclasses
import functools
import importlib
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
from collections import Counter

_HERE = pathlib.Path(__file__).resolve().parent


@functools.cache
def _collector():
    import logging

    from aiter.moev2.paths import SELECTION_RECORD

    class _Collect(logging.Handler):
        records = None

        def emit(self, record):
            # The selection line, not a dispatch line; see `captured_logs`.
            if not getattr(record, SELECTION_RECORD, False):
                self.records.append((record.levelno, record.getMessage()))

    return _Collect(logging.DEBUG)


@contextlib.contextmanager
def captured_logs():
    """Collect `(level, message)` of the aiter logger at INFO, printing nothing.

    Every record is kept except one: the AITER_MOEV2 selection line that
    `aiter.moev2.paths` logs once per selection (after start-up or a reload), e.g.
    "AITER_MOEV2='a8w8_pt': a8w8_pt on aiter.moev2, every other call on the legacy
    code ...". `paths` tags that record with the attribute `SELECTION_RECORD`.

    The differential compares the lines of a legacy run (AITER_MOEV2=off) with those of
    a v2 run (AITER_MOEV2=<path>). The selection line names the AITER_MOEV2 value, so it
    can never match between the two, and it says nothing about how a call was
    dispatched. Compared, it fails every case. Dispatch lines ("using 2stage ...",
    "run_1stage = ...", warnings) are still compared exactly. Lines logged under
    AITER_MOE_EXPLAIN=1 are not tagged and are kept; the harness does not set it.
    """
    import logging

    logger = logging.getLogger("aiter")
    handler = _collector()
    records = []
    saved = logger.handlers[:], logger.level, logger.propagate, handler.records
    handler.records = records
    logger.handlers[:] = [handler]
    # `setLevel` clears the cache of every logger, too slow for the millions of
    # captures of `compare`.
    if logger.level != logging.INFO:
        logger.setLevel(logging.INFO)
    logger.propagate = False
    try:
        yield records
    finally:
        logger.handlers[:], level, logger.propagate, handler.records = saved
        if logger.level != level:
            logger.setLevel(level)


def forget_untuned_reports():
    """Compare each key's lines as a fresh process logs them. Legacy and v2 report an
    untuned FlyDSL fallback once per shape, and the harness also runs keys only one
    side takes, so their records of the shapes reported drift apart."""
    import aiter.fused_moe as fm
    from aiter.moev2.segments import base

    fm._untuned_flydsl_reported.clear()
    base._untuned_reported.clear()


# v2 holds a 1-stage row without its kernelName2 (`convert.cells`), which legacy logs as
# the table reads it: "Null", a blank cell (nan) or empty.
_ONE_STAGE_KERNEL2 = re.compile(
    r"(using 1stage(?: xbf16)? \(kernelName1='[^']*', kernelName2=)(?:'Null'|nan|'')\)"
)


def legacy_stage1_as_v2(kernel_name1, kernel_name2) -> str:
    """The stage 1 name v2 runs where legacy runs `kernel_name1` before the GEMM2
    `kernel_name2` it launches: `convert.v2_kernel1` of the tuned names (an fp8 GEMM2
    input renames an fp4 layout GEMM2 after an fp4 stage 1, `stage2_kernel`)."""
    from aiter.moev2.dispatch.convert import v2_kernel1

    if kernel_name1.startswith("flydsl_moe1_afp4_"):
        kernel_name2 = kernel_name2.replace(
            "flydsl_moe2_layout_afp8_", "flydsl_moe2_layout_afp4_", 1
        )
    return v2_kernel1(kernel_name1, kernel_name2)


# A 2-stage row's names as both log them.
_TWO_STAGE_KERNELS = re.compile(
    r"(using 2stage \(kernelName1=')([^']*)(', kernelName2=')([^']*)('\))"
)


def _two_stage_as_v2(match):
    head, kernel1, middle, kernel2, tail = match.groups()
    return head + legacy_stage1_as_v2(kernel1, kernel2) + middle + kernel2 + tail


def _as_v2_logs(logs):
    """Legacy's log lines `logs` with a 1-stage row's kernelName2 and a 2-stage
    row's kernelName1 (`legacy_stage1_as_v2`) as v2 logs them."""
    return [
        (
            level,
            _TWO_STAGE_KERNELS.sub(
                _two_stage_as_v2, _ONE_STAGE_KERNEL2.sub(r"\1'')", line)
            ),
        )
        for level, line in logs
    ]


def as_v2_record(record):
    """Legacy's dispatch record with its stage 1 name as v2 runs it
    (`legacy_stage1_as_v2`)."""
    stage1, stage2 = record.get("stage1"), record.get("stage2")
    if not (isinstance(stage1, dict) and isinstance(stage2, dict)):
        return record
    kernel1 = stage1.get("kw", {}).get("kernelName")
    kernel2 = stage2.get("kw", {}).get("kernelName")
    if not (isinstance(kernel1, str) and isinstance(kernel2, str)):
        return record
    renamed = legacy_stage1_as_v2(kernel1, kernel2)
    if renamed == kernel1:
        return record
    kw = {**stage1["kw"], "kernelName": renamed}
    return {**record, "stage1": {**stage1, "kw": kw}}


# The stage-1 callables of the gfx942 FlyDSL pipelines' plans: the segments module
# (`flydsl_gfx942`, `flydsl_gfx942_blockscale`) and the backend legacy runs.
_GFX942_STAGE1 = {
    "moev2.segments.flydsl_gfx942.gate_up": "flydsl_gfx942",
    "moev2.segments.flydsl_gfx942.decode_gate_up": "flydsl_gfx942",
    "moev2.segments.flydsl_gfx942_blockscale.gate_up": "flydsl_gfx942_blockscale",
}
_GFX942_BACKENDS = {
    "flydsl_gfx942": "ops.flydsl.fused_moe_gfx942.run_flydsl_moe_gfx942_impl",
    "flydsl_gfx942_blockscale": (
        "ops.flydsl.fused_moe_fp8_blockscale_gfx942."
        "run_flydsl_moe_fp8_blockscale_gfx942_impl"
    ),
}


def as_legacy_whole_graph(record):
    """v2's record of a gfx942 FlyDSL pipeline plan as legacy records the whole graph
    it runs as: the backend at the config of the plan's two kernels (`config_of` of
    `flydsl_gfx942` or `flydsl_gfx942_blockscale`), with the plan's block_m and ksplit;
    any other record as it is."""
    stage1, stage2 = record.get("stage1"), record.get("stage2")
    if not (isinstance(stage1, dict) and stage1.get("fn") in _GFX942_STAGE1):
        return record
    module = _GFX942_STAGE1[stage1["fn"]]
    segments = importlib.import_module(f"aiter.moev2.segments.{module}")
    config = segments.config_of(stage1["kw"]["kernelName"], stage2["kw"]["kernelName"])
    return {
        **record,
        "stage1": None,
        "stage2": None,
        "full_impl": {
            "config": config,
            "implementation": _GFX942_BACKENDS[module],
            "type": "ResolvedFusedMoeImpl",
        },
    }


def _legacy_logs(key):
    import aiter.fused_moe as fm

    with captured_logs() as logs:
        try:
            fm.get_2stage_cfgs.__wrapped__(*key.args, **key.call_kwargs())
        except Exception:  # noqa: BLE001, S110
            pass
    return _as_v2_logs(logs)


# The stage-1 functions of the legacy 2-stage branches a ranking region hands back.
_CKTILE = "fused_moe.cktile_moe_stage1"
_LEGACY_2STAGE = {
    "CK-Tile split-K MXFP4 or CK 2-stage SiTUv2": (_CKTILE, "fused_moe.ck_moe_stage1"),
    "CK 2-stage, padding ignored": ("fused_moe.ck_moe_stage1",),
    "CK 2-stage a16w4": ("fused_moe.ck_moe_stage1",),
    "CK-Tile split-K GELU": (_CKTILE,),
    "CK-Tile split-K SiLU on MXFP4 activations": (_CKTILE,),
    "CK-Tile with doweight_stage1": (_CKTILE,),
    "CK 2-stage g1u0": ("fused_moe.ck_moe_stage1",),
    "ASM stage 1 + CK stage 2 g1u0": ("fused_moe.asm_stage1",),
    "FlyDSL 2-stage, interleaved gate/up": ("fused_moe._flydsl_stage1_wrapper",),
    "CK-Tile or CK 2-stage, interleaved gate/up": (_CKTILE, "fused_moe.ck_moe_stage1"),
    "CK or CK-Tile a8w4 on gfx942": ("fused_moe.ck_moe_stage1", _CKTILE),
}


def v2_decline(path, key, fhmoe=False):
    """`(problem, reason)` when `path` takes `key` (as `fhmoe_` dispatches it if
    `fhmoe`), else None; `reason` is why v2 declines it (the resolver, or the second
    lookup after the sort as `dispatch_record` checks it), None when it runs it."""
    from aiter.moev2 import api
    from aiter.moev2.dispatch import resolver

    if path.takes is None:
        return None
    try:
        problem = api.problem_from_key(key.args, key.call_kwargs(), fhmoe=fhmoe)
    except Exception:  # noqa: BLE001 - key_checks.py reports these
        return None
    if not path.takes(problem):
        return None
    reason = resolver.resolve(problem, path.segments).declined
    # `dispatch_record` is bound to the path's `LocalDispatch`.
    relookup = getattr(
        getattr(path.dispatch_record, "__self__", None), "relookup_decline", None
    )
    if reason is None and relookup is not None:
        reason = relookup(problem, problem.shape.m)
    return problem, reason


def legacy_decline(path, key, declined=None):
    """`(reason, stage-1 functions)` when `path` hands `key` back to a named legacy
    branch, else None; the functions are None for a 1-stage branch.

    A 1-stage tuned row the path does not run and a ranking region marked `legacy=`
    name the branch. Under AITER_BYPASS_TUNE_CONFIG legacy runs no tuned row, so such a
    row names none. `declined`: `v2_decline(path, key)`, if already known.
    """
    from aiter.moev2.dispatch import overrides

    declined = declined or v2_decline(path, key)
    reason = None if declined is None else declined[1]
    if reason is None:
        return None
    if reason.startswith(("1-stage row with ", "no segment runs 1-stage ")):
        return None if overrides.bypass_tuned() else (reason, None)
    if reason.startswith("ranking ") and reason.endswith(" is not ported"):
        legacy = reason.split(": ", 1)[1].removesuffix(" is not ported")
        if legacy.startswith("1-stage "):
            return reason, None
        if legacy == "CK 2-stage a16w4" and _relu2_raises_not_ck(declined[0]):
            # #7139: legacy raises `NotImplementedError` for this Relu2 config
            # instead of running `ck_moe_stage1`, unlike every other call this
            # branch name covers. None here reads as "legacy does not run a
            # named 2-stage branch", which `compare()` checks against the
            # golden record's own "error" field instead.
            return None
        if legacy.endswith("(legacy raises)"):
            # Legacy raises where this region hands the problem back; compare()
            # checks the golden record's "error" field, as above.
            return None
        # An unlisted branch matches no stage 1: compare() reports it.
        return reason, _LEGACY_2STAGE.get(legacy, ())
    return None


def _relu2_raises_not_ck(problem) -> bool:
    """Whether `aiter/fused_moe.py`'s per_1x32 Relu2 guard (#7139) raises for
    `problem` instead of reaching the CK 2-stage a16w4 branch `legacy_decline`
    otherwise assumes for an `a16w4_relu2` ranking decline."""
    from aiter import ActivationType, QuantType
    from aiter.moev2.segments.ck_tile import cktile_relu2_instance_exists

    return (
        problem.activation.activation == ActivationType.Relu2
        and problem.quant_type == QuantType.per_1x32
        and not cktile_relu2_instance_exists(problem)
    )


def fhmoe_refusal(key):
    """Why `fhmoe_` raises for `key` before its dispatch, or None: a check of
    `_validate_fhmoe_contract` the key decides (gfx950, per_1x32, SiLU, no expert mask
    or bias, MXFP4 or MXFP8 weights, MXFP8 ones interleaved, gate and up), or a key it
    never dispatches: a stage 2 scatter, which it takes no argument for, activations of
    another format than the one it picks from the gate layout (fp8 interleaved, fp4
    separated), or the lookup without MXMOE rows, which follows an MXMOE first lookup
    (`_use_fhmoe_wrappers` raises on that one)."""
    from aiter import ActivationType, QuantType, dtypes
    from aiter.jit.utils.chip_info import get_gfx_runtime
    from aiter.ops.flydsl.moe_common import GateMode

    kw = key.call_kwargs()
    q_dtype_a, q_dtype_w, q_type, g1u1, activation = key.args[6:11]
    interleave = (
        GateMode(kw.get("gate_mode", GateMode.SEPARATED)) == GateMode.INTERLEAVE
    )
    checks = (
        (kw.get("has_stage2_scatter"), "a stage 2 scatter"),
        (kw.get("_exclude_mxmoe"), "a lookup without MXMOE rows"),
        (get_gfx_runtime() != "gfx950", "an arch other than gfx950"),
        (q_type != QuantType.per_1x32, "a quant type other than per_1x32"),
        (activation != ActivationType.Silu, "an activation other than SiLU"),
        (kw.get("is_ep"), "an expert mask"),
        (kw.get("has_stage1_bias") or kw.get("has_stage2_bias"), "expert biases"),
        (q_dtype_w not in (dtypes.fp4x2, dtypes.fp8), "weights not MXFP4 or MXFP8"),
        (q_dtype_w == dtypes.fp8 and not interleave, "MXFP8 weights not interleaved"),
        (not g1u1, "a gate-only w1"),
        (
            q_dtype_a != (dtypes.fp8 if interleave else dtypes.fp4x2),
            "activations of another format than the gate layout's",
        ),
    )
    return next((why for holds, why in checks if holds), None)


def legacy_fhmoe(key):
    """`(record, logs)` of `key` as `fhmoe_` dispatches it: `get_2stage_cfgs`, then
    `_use_fhmoe_wrappers` (an error record where either raises, or where `fhmoe_`
    raises before its dispatch: `fhmoe_refusal`)."""
    import aiter.fused_moe as fm
    from aiter.fhmoe import _use_fhmoe_wrappers
    from moe_dispatch import record

    refusal = fhmoe_refusal(key)
    if refusal is not None:
        return record.error_record(ValueError(f"fhmoe_ refuses {refusal}")), []
    with captured_logs() as logs:
        try:
            metadata = fm.get_2stage_cfgs.__wrapped__(*key.args, **key.call_kwargs())
            got = as_v2_record(record.normalize(_use_fhmoe_wrappers(metadata)))
        except Exception as exc:  # noqa: BLE001
            got = record.error_record(exc)
    return got, _as_v2_logs(logs)


def compare_fhmoe(path, key, check_logs=True):
    """`(outcome, problem)` of a path of the `fhmoe` entry for `key` as `fhmoe_`
    dispatches it (the shared expert added): outcome None when the path does not take
    it, "claimed" when its plan must equal the legacy one, "raises" when it declines a
    key legacy raises on, "declined" when it hands back a key legacy runs."""
    from aiter.moev2 import api
    from moe_dispatch import record

    try:
        problem = api.problem_from_key(key.args, key.call_kwargs(), fhmoe=True)
    except Exception:  # noqa: BLE001 - key_checks.py reports these
        return None, None
    if not path.takes(problem):
        return None, None
    forget_untuned_reports()
    with captured_logs() as v2_logs:
        try:
            plan = path.dispatch_record(key.args, key.call_kwargs())
        except Exception as exc:  # noqa: BLE001
            plan = record.error_record(exc)
    expected, legacy_logs = legacy_fhmoe(key)
    if plan is None:
        return ("raises" if "error" in expected else "declined"), None
    label = f"{key.label()}|fhmoe"
    if check_logs and v2_logs != legacy_logs:
        return "claimed", (
            f"{label} [{path.name}] log lines differ\n"
            f"    legacy: {legacy_logs}\n"
            f"    v2:     {v2_logs}"
        )
    got = plan if isinstance(plan, dict) else record.normalize(plan)
    if got != expected:
        return "claimed", (
            f"{label} [{path.name}]\n"
            f"    legacy: {json.dumps(expected, sort_keys=True)}\n"
            f"    v2:     {json.dumps(got, sort_keys=True)}"
        )
    return "claimed", None


OUTCOMES = {
    "claimed": "claimed by v2",
    "one_stage": "handed back as legacy 1-stage",
    "two_stage": "as a legacy 2-stage branch",
    "raises": "declined where legacy raises",
    "declined": "otherwise declined where legacy runs",
}
# The outcomes of keys legacy runs and v2 declines: each must be in known_declines.py.
_LEGACY_RUNS = ("one_stage", "two_stage", "declined")


def compare(arch, check_logs=True, live=False, shard=None, model=None):
    """`(outcomes, problems, known, intended)`: `{outcome: {label: path name}}` for each
    of `OUTCOMES`, a list of strings, the count of declines per `known_declines.py`
    entry, and the count of claimed keys that differ per `intended_differences.py`
    entry. `live`: generate the legacy records instead of reading golden/. `shard`:
    `(index, count)` to check only every count-th distinct key from the index-th; the
    shards of all indexes together check every key. `model`: only the keys model
    `model`'s overlay changes (`keys.model_keys`), live, with
    `AITER_CONFIGS.set_model_key` naming it (the caller sets it).

    `one_stage`: keys a path hands back as legacy 1-stage keys, which must be 1-stage
    in the legacy record. `two_stage`: keys a ranking region hands back to a named legacy
    2-stage branch, whose stage 1 the legacy record must run. Paths of the `fhmoe` entry
    see every key with the shared expert added (`compare_fhmoe`; labels end in `|fhmoe`,
    the legacy records are generated). Every decline of a key legacy runs must be in
    `known_declines.py`.
    """
    from aiter.moev2 import api, paths
    from moe_dispatch import (
        arch_sim,
        intended_differences,
        known_declines,
        record,
        snapshot,
    )

    if live or arch in arch_sim.CALL_ONLY_ARCHS:
        import logging

        import aiter.fused_moe as fm

        logger = logging.getLogger("aiter")
        level = logger.level
        golden = snapshot.generate(arch, model)
        logger.setLevel(level)
        fm.get_2stage_cfgs.cache_clear()
    else:
        golden = snapshot.read(arch)
    checkers = [p for p in paths.registered().values() if p.dispatch_record is not None]
    fhmoe_paths = [p for p in checkers if p.entry == "fhmoe"]
    checkers = [p for p in checkers if p.entry != "fhmoe"]
    outcomes = {name: {} for name in OUTCOMES}
    claimed = outcomes["claimed"]
    one_stage, two_stage = outcomes["one_stage"], outcomes["two_stage"]
    problems = []
    known, intended = Counter(), Counter()
    seen = set()

    def check_intended(label, path, key, differences):
        if not differences:
            return
        try:
            problem = api.problem_from_key(key.args, key.call_kwargs())
        except Exception:  # noqa: BLE001 - key_checks.py reports these
            problem = None
        limit = key.call_kwargs().get("swiglu_limit")
        entry = problem and intended_differences.find(problem, limit)
        if entry is None:
            problems.extend(differences)
        else:
            intended[entry.name] += 1

    def check_known(label, path, declined):
        problem, reason = declined
        if reason is None:
            problems.append(
                f"{label} [{path.name}] declined without a reason where legacy runs "
                "it; known_declines.py cannot list it"
            )
            return
        entry = known_declines.find(path.name, problem, reason)
        if entry is None:
            problems.append(
                f"{label} [{path.name}] declined ({reason}) where legacy runs it, and "
                "known_declines.py does not list it"
            )
        else:
            known[entry.name] += 1

    with arch_sim.simulated_arch(arch) as (gfx, cu_num):
        if model is None:
            keys = snapshot.dispatch_keys(gfx, cu_num)
        else:
            keys = snapshot.dispatch_keys(gfx, cu_num, model)
        # Load legacy's tuned tables once up front so no key's logs include their load
        # lines: one key per variant, quant type, activation and limit, as the
        # swiglu_limit table loads one limit at a time for a SiLU limit of a quant type
        # that reads it only.
        with captured_logs():
            firsts = {
                (
                    key.variant,
                    key.args[8],
                    key.args[10],
                    key.call_kwargs().get("swiglu_limit"),
                ): key
                for key in reversed(keys)
            }
            for key in firsts.values():
                _legacy_logs(key)
        for key in keys:
            label = key.label()
            if label in seen:  # a row repeated in the tuned table
                continue
            seen.add(label)
            if shard is not None and (len(seen) - 1) % shard[1] != shard[0]:
                continue
            for path in checkers:
                forget_untuned_reports()
                raised = False
                with captured_logs() as v2_logs:
                    try:
                        plan = path.dispatch_record(key.args, key.call_kwargs())
                    except Exception as exc:  # noqa: BLE001
                        plan, raised = record.error_record(exc), True
                if plan is None:
                    with captured_logs():
                        declined = v2_decline(path, key)
                        handed_back = legacy_decline(path, key, declined)
                    if declined is None:
                        continue
                    expected = snapshot.resolve_same_as_base(golden, label)
                    if handed_back is None:
                        if "error" in expected:
                            outcomes["raises"][label] = path.name
                        else:
                            outcomes["declined"][label] = path.name
                            check_known(label, path, declined)
                        continue
                    reason, stage1 = handed_back
                    if stage1 is None:
                        one_stage[label] = path.name
                        if not expected.get("run_1stage"):
                            difference = (
                                f"{label} [{path.name}] declined ({reason}) but legacy "
                                f"runs it 2-stage: {json.dumps(expected, sort_keys=True)}"
                            )
                            check_intended(label, path, key, [difference])
                            continue
                    else:
                        two_stage[label] = path.name
                        got = expected.get("stage1")
                        got = got.get("fn") if isinstance(got, dict) else got
                        if expected.get("run_1stage") or got not in stage1:
                            difference = (
                                f"{label} [{path.name}] declined ({reason}) but legacy "
                                f"does not run {stage1}: "
                                f"{json.dumps(expected, sort_keys=True)}"
                            )
                            check_intended(label, path, key, [difference])
                            continue
                    check_known(label, path, declined)
                    continue
                differences = []
                if check_logs:
                    legacy_logs = _legacy_logs(key)
                    if v2_logs != legacy_logs:
                        differences.append(
                            f"{label} [{path.name}] log lines differ\n"
                            f"    legacy: {legacy_logs}\n"
                            f"    v2:     {v2_logs}"
                        )
                if label in claimed:
                    problems.append(
                        f"{label}: claimed by {claimed[label]} and {path.name}"
                    )
                    problems.extend(differences)
                    continue
                claimed[label] = path.name
                got = as_legacy_whole_graph(
                    plan if isinstance(plan, dict) else record.normalize(plan)
                )
                expected = as_v2_record(snapshot.resolve_same_as_base(golden, label))
                if got != expected:
                    differences.append(
                        f"{label} [{path.name}]\n"
                        f"    legacy: {json.dumps(expected, sort_keys=True)}\n"
                        f"    v2:     {json.dumps(got, sort_keys=True)}"
                    )
                # Intended differences waive plan and log changes, not a v2 exception
                # where legacy builds a plan.
                if raised and "error" not in expected:
                    problems.extend(differences)
                else:
                    check_intended(label, path, key, differences)
            fhmoe_label = f"{label}|fhmoe"
            for path in fhmoe_paths:
                if any(fhmoe_label in by_label for by_label in outcomes.values()):
                    break
                outcome, problem = compare_fhmoe(path, key, check_logs)
                if outcome is not None:
                    outcomes[outcome][fhmoe_label] = path.name
                if problem is not None:
                    problems.append(problem)
                if outcome == "declined":
                    with captured_logs():
                        declined = v2_decline(path, key, fhmoe=True)
                    check_known(fhmoe_label, path, declined)
    return outcomes, problems, known, intended


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", required=True)
    parser.add_argument("--arch", action="append", help="simulated arch (default: all)")
    parser.add_argument(
        "--no-logs", action="store_true", help="skip the log comparison"
    )
    parser.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="set for legacy and v2; compares with live legacy records",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=min(len(os.sched_getaffinity(0)), 16),
        help="processes the keys are split across (default: the CPUs, at most 16)",
    )
    parser.add_argument(
        "--model-key",
        help=(
            "check the keys this model's overlay changes, with "
            "AITER_CONFIGS.set_model_key naming it, against live legacy records of the "
            "shipped tables (default: each model after the frozen check)"
        ),
    )
    # A worker of --jobs: checks shard I/N and writes the results to --out.
    parser.add_argument("--shard", help=argparse.SUPPRESS)
    parser.add_argument("--out", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    environ = dict(os.environ)

    # `tests` so `moe_dispatch` imports, and the repository root so `aiter` is
    # this checkout rather than an installed copy, even one earlier on the path.
    front = [str(_HERE.parent), str(_HERE.parents[1])]
    sys.path[:] = front + [p for p in sys.path if p not in front]
    from moe_dispatch import snapshot

    model = args.model_key
    if model is None:
        snapshot._setup(env=args.env)
    else:
        # A model's overlay is laid over the shipped tables, not the frozen ones.
        snapshot._setup(frozen=False, env=args.env)
    from moe_dispatch import arch_sim, keys, known_declines

    every = {**arch_sim.ARCHS, **arch_sim.CALL_ONLY_ARCHS}
    archs = args.arch or list(every)

    def overlaid(name):
        """The archs of `archs` model `name`'s overlay has rows of."""
        return [a for a in archs if not keys.model_overlay_rows(name, *every[a]).empty]

    if model is not None:
        from aiter.jit.core import AITER_CONFIGS

        AITER_CONFIGS.set_model_key(model)
        archs = overlaid(model)
    live = bool(args.env) or model is not None
    if args.shard:
        shard = tuple(int(n) for n in args.shard.split("/"))
        results = {
            arch: compare(
                arch,
                check_logs=not args.no_logs,
                live=live,
                shard=shard,
                model=model,
            )
            for arch in archs
        }
        pathlib.Path(args.out).write_text(json.dumps(results))
        return 0
    results = _in_workers(args, environ) if args.jobs > 1 and archs else None
    if results is False:
        return 1

    failed = False
    unmatched = {entry.name for entry in known_declines.KNOWN}
    for arch in archs:
        if results is None:
            outcomes, problems, known, intended = compare(
                arch, check_logs=not args.no_logs, live=live, model=model
            )
        else:
            outcomes, problems, known, intended = results[arch]
        unmatched -= set(known)

        def summary(by_label):
            counts = Counter(by_label.values())
            return ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "none"

        counts = ", ".join(
            f"{len(outcomes[name])} {what} ({summary(outcomes[name])})"
            for name, what in OUTCOMES.items()
        )
        where = arch if model is None else f"{arch} with model key {model}"
        print(f"{where}: {counts}, {len(problems)} problems")
        runs = sum(len(outcomes[name]) for name in _LEGACY_RUNS)
        print(
            f"  {runs} declined where legacy runs, {sum(known.values())} of them known:"
        )
        for name, n in sorted(known.items()):
            print(f"    {n:6d} {name}")
        print(f"  {sum(intended.values())} claimed differing from legacy by design:")
        for name, n in sorted(intended.items()):
            print(f"    {n:6d} {name}")
        for line in problems[:40]:
            print("  " + line)
        failed |= bool(problems)
    if model is not None:
        return 1 if failed else 0
    if not args.arch:
        # Not a failure: some entries hold only under an environment (e.g.
        # AITER_BYPASS_TUNE_CONFIG), but a stale entry shows up here.
        for name in sorted(unmatched):
            print(f"known entry matching no decline here: {name}")
    from aiter.moev2.dispatch import tuned_table

    for name in tuned_table.model_keys():
        if overlaid(name):
            failed |= not _check_model(args, environ, name)
    return 1 if failed else 0


def _check_model(args, environ, model):
    """Whether `--model-key model` (with the caller's other options) finds no problem;
    prints its report."""
    command = [sys.executable, __file__, "--check", "--model-key", model]
    for arch in args.arch or ():
        command += ["--arch", arch]
    for item in args.env:
        command += ["--env", item]
    if args.no_logs:
        command.append("--no-logs")
    command += ["--jobs", str(args.jobs)]
    run = subprocess.run(
        command, env=environ, capture_output=True, text=True, check=False
    )
    print(run.stdout, end="")
    if run.returncode:
        print(f"--model-key {model} failed:\n{run.stderr[-6000:]}")
    return run.returncode == 0


def _in_workers(args, environ):
    """`{arch: compare(arch)}` from `args.jobs` processes, each checking one shard of
    every arch with the caller's environment; False, after printing why, if one fails.
    """
    command = [sys.executable, __file__, "--check"]
    for arch in args.arch or ():
        command += ["--arch", arch]
    for item in args.env:
        command += ["--env", item]
    if args.no_logs:
        command.append("--no-logs")
    if args.model_key is not None:
        command += ["--model-key", args.model_key]
    with tempfile.TemporaryDirectory(prefix="moe_differential_") as tmp:
        tmp = pathlib.Path(tmp)
        workers = []
        for index in range(args.jobs):
            out, log = tmp / f"{index}.json", tmp / f"{index}.log"
            with open(log, "w") as stream:
                workers.append(
                    subprocess.Popen(
                        command
                        + ["--shard", f"{index}/{args.jobs}", "--out", str(out)],
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        env=environ,
                    )
                )
        failed = [i for i, worker in enumerate(workers) if worker.wait() != 0]
        if failed:
            log = (tmp / f"{failed[0]}.log").read_text()
            print(f"worker {failed[0]} of {args.jobs} failed:\n{log[-6000:]}")
            return False
        return _merge(
            json.loads((tmp / f"{index}.json").read_text())
            for index in range(args.jobs)
        )


def _merge(parts):
    """`{arch: (outcomes, problems, known, intended)}` of all shards from `parts`, the
    `{arch: [outcomes, problems, known, intended]}` of each shard as its worker writes
    it."""
    results = {}
    for part in parts:
        for arch, (outcomes, problems, known, intended) in part.items():
            merged = results.setdefault(
                arch, ({name: {} for name in OUTCOMES}, [], Counter(), Counter())
            )
            for name in OUTCOMES:
                merged[0][name].update(outcomes[name])
            merged[1].extend(problems)
            merged[2].update(known)
            merged[3].update(intended)
    return results


@contextlib.contextmanager
def moev2_mode(value):
    """Run with AITER_MOEV2=value, restoring the previous setting afterwards."""
    from aiter.moev2 import envs

    old = os.environ.get(envs.AITER_MOEV2)
    os.environ[envs.AITER_MOEV2] = value
    envs.reload()
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(envs.AITER_MOEV2, None)
        else:
            os.environ[envs.AITER_MOEV2] = old
        envs.reload()


def _bits(t):
    """`t` with floating-point values as integers of the same width: equal NaNs compare
    equal, and -0.0 differs from 0.0."""
    import torch

    if t.is_floating_point():
        width = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
        return t.view(width[t.element_size()])
    return t.view(torch.uint8) if t.element_size() == 1 else t


def _expand(launch):
    """`{where: value}` of a recorded launch, dataclass arguments by field."""
    pairs = [(i, x) for i, x in enumerate(launch.args)]
    pairs += list(launch.keywords.items())
    expanded = []
    for where, x in pairs:
        if dataclasses.is_dataclass(x) and not isinstance(x, type):
            expanded.extend(
                (f"{where}.{field.name}", getattr(x, field.name))
                for field in dataclasses.fields(x)
            )
        else:
            expanded.append((where, x))
    return dict(expanded)


def _without_plan_settings(launch, call):
    """A stage 2 `launch` without the stage 2 settings v2 passes it from the plan
    (`mxfp4._flydsl_stage2_args`), which legacy's launch reads itself, and why one
    differs from that reading, or None. Legacy's launch passes none."""
    import functools

    from aiter.moev2.shapes import get_inter_dim

    def out_over_4gib():
        _, model_dim, _ = get_inter_dim(call["w1"].shape, call["w2"].shape)
        return call["topk_ids"].shape[0] * model_dim * 2 > 0xFFFFFFFF

    legacy_reads = {
        "force_reduce": lambda: os.environ.get("AITER_FLYDSL_FORCE_REDUCE") == "1",
        "stage2_fp8": lambda: os.environ.get("AITER_FLYDSL_STAGE2_FP8") == "1",
        "mxfp4_intermediate": lambda: os.environ.get("AITER_MXFP4_INTERMEDIATE") == "1",
        "requires_reduce": out_over_4gib,
    }
    passed = {k: v for k, v in launch.keywords.items() if k in legacy_reads}
    differ = {k: v for k, v in passed.items() if v != legacy_reads[k]()}
    rest = {k: v for k, v in launch.keywords.items() if k not in legacy_reads}
    why = f"plan settings {differ} differ from legacy's reading" if differ else None
    return functools.partial(launch.func, *launch.args, **rest), why


def _float_gap(x, y, noise, z=None):
    """Why floating-point `x` (legacy) and `y` (v2) are not close, or None.

    Close: where either value is non-finite, `y` has the bits of `x` or of `z` (legacy's
    second run, if any); elsewhere within 1 ulp of their own dtype at their magnitude (a
    rounding flip) or within twice `noise` (how far legacy's two runs differ on the same
    argument).
    """
    import torch

    xf, yf = x.float(), y.float()
    finite = xf.isfinite() & yf.isfinite()
    odd = ~finite
    if odd.any():
        match = _bits(x)[odd] == _bits(y)[odd]
        if z is not None:
            match |= _bits(z)[odd] == _bits(y)[odd]
        if not bool(match.all()):
            return "non-finite values differ"
    if not finite.any():
        return None
    gap = (xf - yf).abs()[finite]
    info = torch.finfo(x.dtype)
    peak = torch.maximum(xf.abs(), yf.abs())[finite].clamp_min(info.tiny)
    mantissa = {
        torch.float32: 23,
        torch.float16: 10,
        torch.bfloat16: 7,
        torch.float8_e5m2: 2,
    }.get(x.dtype, 3)
    ulp = torch.exp2(peak.log2().floor() - mantissa)
    allowed = torch.maximum(ulp, torch.full_like(ulp, 2 * noise))
    if bool((gap <= allowed).all()):
        return None
    worst = int((gap - allowed).argmax())
    return (
        f"differ beyond 1 ulp and twice legacy's own spread ({noise:.3g}): "
        f"{int((gap > allowed).sum())} of {gap.numel()} values, worst "
        f"{gap[worst].item():.3g} at magnitude {peak[worst].item():.3g}"
    )


def _sorted_scale_defined(rows, groups, padded_groups, native=False):
    """Flat indices of the bytes the sorted MX quant kernels write in their swizzled
    e8m0 scale (`mx_scale_shuffle_idx` in csrc/include/mx_quant_utils.h): the sorted
    positions `rows` (routed rows, not block padding, in the order given), the `groups`
    columns (not the pad to 8). `native`: the FlyDSL a4w4 stage 1 `native_scale_layout`
    (`store_scales` in aiter/ops/flydsl/kernels/mxfp4_gemm1.py), one chunk per 16 rows
    instead of 32, each scale written to both bytes of its 16-bit half."""
    import torch

    x = rows[:, None]
    y = torch.arange(groups, device=rows.device)[None, :]
    chunk = 16 if native else 32
    idx = (
        (x // chunk * padded_groups) * 32
        + (y // 8) * 256
        + (y % 4) * 64
        + (x % 16) * 4
        + (y % 8) // 4 * 2
    )
    if native:
        return torch.stack([idx, idx + 1], -1).flatten()
    return (idx + (x % 32) // 16).flatten()


def _sorted_token_num(call):
    """The token count of the sort's ids: with `num_local_tokens`, the sort routes only
    the tokens below it and pads with that count as the token (and `topk` as the slot),
    so a padding id names a token of the call."""
    num_local_tokens = call.get("num_local_tokens")
    if num_local_tokens is not None:
        return int(num_local_tokens.reshape(-1)[0])
    return call["topk_ids"].shape[0]


def _sort_view(stage1, at, block_m, token_num):
    """One run's sort, read so that sorted-order buffers compare without depending on
    the order of the rows inside an expert.

    A sort lays out one segment per expert, in expert order, each padded to `block_m`
    rows; the expert's routed rows fill the start of its segment and the rest is
    padding. That layout (`sorted_expert_ids`, `num_valid_ids`, which positions are
    padding, the expert at each position) is fixed by the routing and compared exactly.
    The order of the routed rows inside a segment is not: the adaptive aux sort of
    a4w4 / a8w4 claims positions with atomics, and two legacy runs order them
    differently about half the time. So each run's routed rows are read in `order`, its
    own positions sorted by the row's (token, slot) id (`token | slot << 24`, unique per
    routed row): the same row of each run lines up, whatever position its sort gave it.
    """
    num_valid = int(stage1.args[at["num_valid"]][0])
    ids = stage1.args[at["ids"]][:num_valid]
    blocks = stage1.args[at["blocks"]][: num_valid // block_m]
    routed = (ids & 0xFFFFFF) < token_num
    positions = routed.nonzero().flatten()
    return {
        "num_valid": num_valid,
        "ids": ids,
        "routed": routed,
        "order": positions[ids[positions].argsort()],
        "padding": (~routed).nonzero().flatten(),
        "experts": blocks.repeat_interleave(block_m)[:num_valid],
    }


def _unrepeatable_stage1(launch):
    """Why legacy does not repeat this stage-1 launch on the same inputs, or None.

    The kernels listed here give a different output from run to run (todo 5.128).
    `compare_launches` then compares stage 1's integer output and the integer arguments
    of the launches after it (bitwise otherwise; not the sort buffers or stage 1's
    inputs) like the floating-point ones: within twice what legacy's two runs differ,
    and at least one step. The final output is not relaxed (`_check_output`): a case
    where legacy's output does not repeat still fails. A failure of such a case is
    marked (`may_be_legacy_noise`) so the GPU differential may rerun it."""
    from aiter import QuantType
    from aiter.moev2.segments.asm import asm_stage1
    from aiter.moev2.segments.flydsl import _flydsl_stage1_wrapper

    if (
        launch.func is asm_stage1
        and launch.keywords.get("quant_type") != QuantType.per_1x128
    ):
        # gfx950, int8 per-tensor Gelu (32, 4096, 384, E128 top8), legacy alone: stage 1
        # differs by up to 2.1 between clean runs (the int8 GEMM2 input by up to 29
        # steps), and some runs write garbage (1e32..2e38) into a few values.
        return "ASM stage 1 fmoe_stage1_bf16_pertoken{Int8,Fp8}_g1u1_*"
    if launch.func is _flydsl_stage1_wrapper and str(
        launch.keywords.get("kernelName", "")
    ).startswith("flydsl_moe1_abf16_wint4"):
        # gfx950, fp16 (40, 2048, 768, E128 top8), legacy alone: the output differs by
        # up to 1.6 at a peak of 1.9 on every run; that case fails on the output.
        return "FlyDSL stage 1 flydsl_moe1_abf16_wint4_*"
    return None


def _same_flydsl_limit(launch, where, x, y, call):
    """Whether `x` and `y`, the `swiglu_limit` of FlyDSL or MXMOE stage-1 `launch`, are
    one bound to its kernels (`runtime_swiglu_limit`: Swiglu's None is 7.0; None, 0 and
    inf are no SiLU clamp), or of a whole-graph `launch`'s request, one clamp
    (`moe_limits.activation_clamp`)."""
    from aiter import ActivationType
    from aiter.fused_moe_registry import FusedMoeRequest
    from aiter.moev2.segments.flydsl import _flydsl_stage1_wrapper
    from aiter.moev2.segments.mxmoe import _mxfp4_a4w4_stage1_fw
    from aiter.ops.flydsl.moe_kernels import runtime_swiglu_limit
    from aiter.ops.moe_limits import activation_clamp

    if where == "0.swiglu_limit" and isinstance(launch.args[0], FusedMoeRequest):
        activation = launch.args[0].activation
        return activation_clamp(activation, x) == activation_clamp(activation, y)
    if where != "swiglu_limit" or launch.func not in (
        _flydsl_stage1_wrapper,
        _mxfp4_a4w4_stage1_fw,
    ):
        return False
    swiglu = call.get("activation") == ActivationType.Swiglu
    act = "swiglu" if swiglu else "silu"
    return runtime_swiglu_limit(x, act) == runtime_swiglu_limit(y, act)


def grouped_entry_kwargs(kwargs):
    """`kwargs` of a `grouped_moe_gfx1250._grouped_a8w4_tdm_moe` call with its
    `swiglu_limit` as the bound it clamps at (None and 0: Swiglu's 7.0, else none)."""
    import math

    from aiter import ActivationType

    if "swiglu_limit" not in kwargs:
        return kwargs
    limit = kwargs["swiglu_limit"]
    if not limit:
        swiglu = kwargs.get("activation") == ActivationType.Swiglu
        limit = 7.0 if swiglu else math.inf
    return {**kwargs, "swiglu_limit": float(limit)}


def _int_gap(x, y, noise):
    """Why integer `x` (legacy) and `y` (v2) are not close, or None: within twice
    `noise` (how far legacy's two runs differ on the same argument), at least 1."""
    gap = (x.int() - y.int()).abs()
    allowed = max(1, 2 * noise)
    if bool((gap <= allowed).all()):
        return None
    return (
        f"differ beyond twice legacy's own spread ({noise}, at least 1): "
        f"{int((gap > allowed).sum())} of {gap.numel()} values, worst {gap.max().item()}"
    )


def _without_v2_marker(launches):
    """`launches` with `hooks.run_on_v2(fn, *args)` recorded as `fn(*args)`, as legacy
    records it: v2 runs its whole-graph implementations under that marker."""
    from aiter.moev2 import hooks

    return [
        (
            (
                name,
                functools.partial(launch.args[0], *launch.args[1:], **launch.keywords),
            )
            if isinstance(launch, functools.partial) and launch.func is hooks.run_on_v2
            else (name, launch)
        )
        for name, launch in launches
    ]


def _gfx942_whole_graph(launches) -> bool:
    """`launches` are legacy's one launch of a gfx942 FlyDSL whole graph."""
    if len(launches) != 1 or launches[0][0] != "whole_graph":
        return False
    impl = getattr(launches[0][1], "func", None)
    implementation = getattr(impl, "implementation", None)
    return getattr(implementation, "__name__", "") in (
        "run_flydsl_moe_gfx942_impl",
        "run_flydsl_moe_fp8_blockscale_gfx942_impl",
    )


def _gfx942_stage(launch) -> bool:
    """`launch` (stage name, callable) runs a stage of a gfx942 FlyDSL pipeline."""
    fn = getattr(launch[1], "func", None)
    return getattr(fn, "__module__", "") in (
        "aiter.ops.flydsl.fused_moe_gfx942",
        "aiter.moev2.segments.flydsl_gfx942",
        "aiter.ops.flydsl.fused_moe_fp8_blockscale_gfx942",
        "aiter.moev2.segments.flydsl_gfx942_blockscale",
    )


def compare_launches(legacy, v2, call, out_legacy, out_v2, legacy2=None):
    """`{(stage, argument): problem}` between two `kernel_bench_callable` recordings.

    Same stages, same functions, the same keywords (in any order), equal non-tensor
    arguments (a FlyDSL or MXMOE stage 1's `swiglu_limit` as the bound it reads,
    `_same_flydsl_limit`), and tensors over what the kernels define. Sorted order is compared independently of the order of the rows
    inside an expert (`_sort_view`): the sort layout exactly (`sorted_expert_ids`,
    `num_valid_ids`, the padding positions, the expert of each row), and every buffer in
    sorted order row by row, each run's rows taken in (token, slot) order: the sort
    buffers (`sorted_ids`, `sorted_weights`, `m_indices`: routed rows, then padding;
    the rest past `num_valid_ids` is `torch.empty`), `reverse_sorted` as the id at each
    position it gives, MX scales at the routed rows and the `K / 32` groups
    (`_sorted_scale_defined`), and other sorted buffers at the routed rows (stage 1
    skips block padding). `[token, topk, inter]` buffers are compared at the slots in
    the sorted ids (stage 1 writes no others: not the slots of experts that are not
    local, nor the repeats of an expert in one token's top-k), and under expert
    parallelism `[token, ...]` buffers at the tokens with such a slot (stage 1 reads no
    others, and the activation quant may leave them unwritten), the fp8 rows and fp32
    scales of the ASM 1x128 stage 1 buffer each in its own dtype (`_split_1x128_out`),
    and nothing for the output buffer, for the `out` argument of a stage 1 that writes a buffer of
    its own (`_own_stage1_buffer`), nor for the output of a split-K stage 1 (accumulated
    with atomics). The sort buffers, MX scales, fp4 values and every integer tensor must
    be bitwise equal, but for the integer tensors after a stage 1 legacy does not repeat
    (`_unrepeatable_stage1`), compared like floating-point ones. Floating-point tensors
    (activations, intermediates and their scales) may differ by 1 ulp of their dtype,
    or by twice what the same argument differs between `legacy` and `legacy2`, a second
    legacy run: some stage-1 kernels are not repeatable. `legacy2` counts only where its
    sort layout equals `legacy`'s. A non-finite value must equal one of legacy's runs.
    The caller's own tensors (weights and their scales) compare whole. A 1-stage ASM
    launch writes the output to its `moe_buf`, and the FLAT one takes the topk ids and
    weights unsorted, which are compared as inputs.
    """
    import torch

    from aiter import dtypes
    from aiter.moev2.execute.metadata import AsmMoeMode
    from aiter.moev2.segments.asm import fused_moe_1stage
    from aiter.moev2.shapes import get_inter_dim

    legacy, v2 = _without_v2_marker(legacy), _without_v2_marker(v2)
    if legacy2 is not None:
        legacy2 = _without_v2_marker(legacy2)
    if _gfx942_whole_graph(legacy) and v2 and all(map(_gfx942_stage, v2)):
        # Legacy launches the gfx942 FlyDSL pipeline as one whole graph, v2 as its
        # stages: their kernel calls are compared with the kernels mocked
        # (test_moev2_dispatch.py::test_a_gfx942_flydsl_plan_launches_legacys_kernels,
        # ::test_a_gfx942_fp8_blockscale_plan_launches_legacys_kernels), the outputs
        # here.
        return {}
    if [n for n, _ in legacy] != [n for n, _ in v2]:
        return {
            ("", ""): f"stages differ: {[n for n, _ in legacy]} vs {[n for n, _ in v2]}"
        }
    if legacy2 is not None and [n for n, _ in legacy2] != [n for n, _ in legacy]:
        legacy2 = None
    roles = {}
    block_m = num_valid = sorted_len = model_dim = inter_dim = relaxed = None
    native = False
    views = {}  # "legacy" / "v2" / "legacy2": `_sort_view` of that run
    # The caller's tensors (weights and their scales, ...) compare whole, whatever
    # their shape.
    inputs = {
        v.untyped_storage().data_ptr()
        for v in call.values()
        if isinstance(v, torch.Tensor) and v.numel()
    }
    topk_ids, expert_mask = call["topk_ids"], call.get("expert_mask")
    skip = {out_legacy.data_ptr(), out_v2.data_ptr()}
    problems = {}
    if "stage1" in dict(legacy):
        stage1 = dict(legacy)["stage1"]
        v2_stage1 = dict(v2)["stage1"]
        if stage1.func is fused_moe_1stage:
            # (hidden_states, w1, w2, topk, sorted_ids, sorted_weights,
            # sorted_expert_ids, num_valid_ids, moe_buf, isG1U1, block_size_M, ...);
            # moe_buf is the output.
            skip |= {stage1.args[8].data_ptr(), v2_stage1.args[8].data_ptr()}
            block_m = int(stage1.args[10])
            at = {"ids": 4, "weights": 5, "blocks": 6, "num_valid": 7}
            if not AsmMoeMode(stage1.keywords.get("flat", 0)).requires_host_sort:
                # The FLAT pass-through: the topk ids and weights, so every tensor whole.
                at = {}
        elif "block_m" in stage1.keywords:
            # Executor and legacy both call stage 1 as (a1, w1, w2, sorted_ids,
            # sorted_expert_ids, num_valid_ids, out, topk, block_m=..., ...).
            block_m = int(stage1.keywords["block_m"])
            at = {"ids": 3, "blocks": 4, "num_valid": 5}
        else:
            return {("stage1", ""): f"stage1: {stage1.func} is not a known launch"}
        relaxed = _unrepeatable_stage1(stage1)
        native = bool(stage1.keywords.get("native_scale_layout"))
        if at:
            for role, i in at.items():
                role = "ids" if role == "weights" else role
                roles[stage1.args[i].data_ptr()] = role
                roles[v2_stage1.args[i].data_ptr()] = role
            sorted_len = len(stage1.args[at["ids"]])
            token_num = _sorted_token_num(call)
            views["legacy"] = _sort_view(stage1, at, block_m, token_num)
            views["v2"] = _sort_view(v2_stage1, at, block_m, token_num)
            num_valid = views["legacy"]["num_valid"]
            if legacy2 is not None:
                views["legacy2"] = _sort_view(
                    dict(legacy2)["stage1"], at, block_m, token_num
                )
            # The layout must match exactly; only the order inside a segment may not.
            for run in [r for r in ("v2", "legacy2") if r in views]:
                mine, ref = views[run], views["legacy"]
                same = (
                    mine["num_valid"] == num_valid
                    and torch.equal(mine["routed"], ref["routed"])
                    and torch.equal(
                        mine["experts"][mine["order"]], ref["experts"][ref["order"]]
                    )
                )
                if same:
                    continue
                if run == "legacy2":
                    legacy2 = None
                    del views["legacy2"]
                else:
                    return {
                        ("stage1", "sort"): (
                            "stage1: sort layouts differ (num_valid_ids, padding "
                            "positions or the expert of a (token, slot))"
                        )
                    }
            for _, launch in legacy + v2 + (legacy2 or []):
                for name in ("sorted_weights", "m_indices"):
                    if launch.keywords.get(name) is not None:
                        roles[launch.keywords[name].data_ptr()] = "ids"
                if launch.keywords.get("reverse_sorted") is not None:
                    roles[launch.keywords["reverse_sorted"].data_ptr()] = "reverse"
        model_dim = call["hidden_states"].shape[-1]
        _, _, inter_dim = get_inter_dim(call["w1"].shape, call["w2"].shape)
    slots = None if expert_mask is None else expert_mask[topk_ids.long()].bool()
    if "legacy" in views:
        view = views["legacy"]
        ids = view["ids"][view["routed"]].long()
        slots = torch.zeros(topk_ids.shape, dtype=torch.bool, device=topk_ids.device)
        slots[ids & 0xFFFFFF, ids >> 24] = True

    local_rows = _sorted_token_num(call)

    def routed(t):
        """`t` at the slots stage 1 writes if it is a `[token, topk, ...]` buffer, and
        under expert parallelism at the tokens with such a slot if it is a
        `[token, ...]` one; with `num_local_tokens`, a `[token, ...]` one at the tokens
        below it (the activation quant writes no others)."""
        if t.dim() == 3 and t.shape[:2] == topk_ids.shape and slots is not None:
            return _bits(t)[slots].view(t.dtype)
        if (
            expert_mask is not None
            and slots is not None
            and t.dim() == 2
            and t.shape[0] == topk_ids.shape[0]
        ):
            return _bits(t)[slots.any(dim=1)].view(t.dtype)
        if t.dim() == 2 and t.shape[0] == topk_ids.shape[0]:
            return t[:local_rows]
        return t

    def spread(x, z):
        """How much legacy's two runs differ in one floating-point argument, over the
        values finite in both (`_float_gap` checks the others)."""
        xf, zf = x.float(), z.float()
        finite = xf.isfinite() & zf.isfinite()
        return (xf - zf).abs()[finite].max().item() if finite.any() else 0.0

    def defined(name, where, role, t, run):
        """The part of argument `t` of `run` ("legacy", "v2" or "legacy2") the kernels
        define, rows in sorted order taken in that run's `_sort_view` order, and whether
        it must be bitwise equal."""
        view = views.get(run)
        rows = t.shape[0] if t.dim() == 2 else 0
        sorted_rows = view is not None and rows >= sorted_len
        scale = t.element_size() == 1 and (
            t.dtype == dtypes.fp8_e8m0 or where in ("a1_scale", "a2_scale")
        )
        if role == "ids":
            # Routed rows by (token, slot), then the padding (same positions each run).
            t = _bits(t[:num_valid])
            return torch.cat([t[view["order"]], t[view["padding"]]]), True
        if role == "blocks":
            return t[: num_valid // block_m], True
        if role == "num_valid":
            return t, True
        if role == "input":
            return t, not t.is_floating_point() or t.dtype == dtypes.fp4x2
        if role == "reverse":
            # The sorted position of each (token, slot): compared as the id the run's
            # own sort holds there, which does not depend on the order.
            outside = torch.full_like(t, -1)
            if not num_valid:
                return outside, True
            inside = (t >= 0) & (t < num_valid)
            at_id = view["ids"][t.clamp(0, num_valid - 1).long()]
            return torch.where(inside, at_id, outside), True
        if scale and sorted_rows and rows % 32 == 0:
            groups = (model_dim if name == "stage1" else inter_dim) // 32
            index = _sorted_scale_defined(
                view["order"], groups, -groups // 8 * -8, native and name != "stage1"
            )
            return _bits(t).reshape(-1)[index], True
        if sorted_rows and rows == sorted_len:
            t = _bits(t)[:num_valid][view["order"]].view(t.dtype)
        else:
            t = routed(t)
        return t, not t.is_floating_point() or t.dtype == dtypes.fp4x2

    seconds = [None] * len(legacy) if legacy2 is None else [l for _, l in legacy2]
    for (name, a), (_, b), second_launch in zip(legacy, v2, seconds):
        second = {} if second_launch is None else _expand(second_launch)
        if name == "stage2":
            # Stage 2 of either run, which can be v2's (the engine tests compare two).
            (a, why_a), (b, why_b) = (_without_plan_settings(x, call) for x in (a, b))
            if why_a or why_b:
                problems[name, "settings"] = why_a or why_b
        if a.func != b.func:
            problems[name, ""] = f"{name}: {a.func} vs {b.func}"
            continue
        if len(a.args) != len(b.args) or set(a.keywords) != set(b.keywords):
            problems[name, ""] = f"{name}: arguments differ: {a} vs {b}"
            continue
        pairs = [(i, x, y) for i, (x, y) in enumerate(zip(a.args, b.args))]
        pairs += [(k, a.keywords[k], b.keywords[k]) for k in a.keywords]
        if name == "stage1" and isinstance(a.keywords.get("kernelName"), str):
            kernel2 = dict(legacy).get("stage2")
            kernel2 = getattr(kernel2, "keywords", {}).get("kernelName")
            if isinstance(kernel2, str):
                pairs = [
                    (
                        (k, legacy_stage1_as_v2(x, kernel2), y)
                        if k == "kernelName"
                        else (k, x, y)
                    )
                    for k, x, y in pairs
                ]
        if name == "stage1" and _own_stage1_buffer(a):
            pairs = [pair for pair in pairs if pair[0] != 6]
        split = name == "stage1" and _split_1x128_out(a, topk_ids.shape[0])
        if split:
            other = dict(_split_1x128_out(b, topk_ids.shape[0]))
            pairs = [pair for pair in pairs if pair[0] != 6]
            pairs += [(where, x, other[where]) for where, x in split]
            if second_launch is not None:
                second.update(_split_1x128_out(second_launch, topk_ids.shape[0]))
        if name == "stage1" and (a.keywords.get("split_k") or 1) > 1:
            skip |= {a.args[6].data_ptr(), b.args[6].data_ptr()}
        expanded = []
        for where, x, y in pairs:
            if dataclasses.is_dataclass(x) and dataclasses.is_dataclass(y):
                if type(x) is not type(y):
                    problems[name, where] = (
                        f"{name}[{where}]: {type(x).__name__} vs {type(y).__name__}"
                    )
                    continue
                expanded.extend(
                    (
                        f"{where}.{field.name}",
                        getattr(x, field.name),
                        getattr(y, field.name),
                    )
                    for field in dataclasses.fields(x)
                )
            else:
                expanded.append((where, x, y))
        pairs = expanded
        for where, x, y in pairs:
            if not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor):
                if x != y and not _same_flydsl_limit(a, where, x, y, call):
                    problems[name, where] = f"{name}[{where}]: {x!r} vs {y!r}"
                continue
            if x.data_ptr() in skip:
                continue
            if x.dtype != y.dtype or x.shape != y.shape:
                problems[name, where] = (
                    f"{name}[{where}]: {x.dtype}{tuple(x.shape)} vs {y.dtype}{tuple(y.shape)}"
                )
                continue
            role = roles.get(x.data_ptr())
            if role is None and x.numel() and x.untyped_storage().data_ptr() in inputs:
                role = "input"
            dx, exact = defined(name, where, role, x, "legacy")
            dy, _ = defined(name, where, role, y, "v2")
            if torch.equal(_bits(dx), _bits(dy)):
                continue
            reason = "values differ"
            # After a stage 1 legacy does not repeat, the integer tensors quantized
            # from its output get the floating-point rule (`_unrepeatable_stage1`);
            # stage 1's inputs are not its output.
            loose_int = (
                exact
                and relaxed
                and role is None
                and (name != "stage1" or where == 6)
                and dx.dtype == x.dtype
                and not dx.is_floating_point()
                and dx.dtype != dtypes.fp4x2
            )
            if not exact or loose_int:
                z = second.get(where)
                like_x = isinstance(z, torch.Tensor) and z.dtype == x.dtype
                z = (
                    defined(name, where, role, z, "legacy2")[0]
                    if like_x and z.shape == x.shape
                    else None
                )
                if loose_int:
                    noise = 0 if z is None else (dx.int() - z.int()).abs().max().item()
                    reason = _int_gap(dx, dy, noise)
                    if reason is not None:
                        reason += f" (after {relaxed}, which legacy does not repeat)"
                else:
                    noise = 0.0 if z is None else spread(dx, z)
                    reason = _float_gap(dx, dy, noise, z)
                if reason is None:
                    continue
            problems[name, where] = (
                f"{name}[{where}]: {x.dtype}{tuple(x.shape)} {reason}"
            )
    return problems


def _split_1x128_out(launch, token_num):
    """`[("6.rows", fp8 rows), ("6.scales", fp32 scales)]` of the `out` buffer of an ASM
    1x128 stage 1, or None for another launch. That kernel writes its fp8 rows, then
    their fp32 scales as raw bytes, into one buffer (`AsmStage1Blockscale.out_buffer`),
    and the bytes after the scales are never written: each part is compared in its own
    dtype, the way `split_out` hands them to stage 2."""
    from aiter import QuantType
    from aiter.moev2.segments.asm import AsmStage1Blockscale, asm_stage1

    out = launch.args[6] if len(launch.args) > 6 else None
    if (
        launch.func is not asm_stage1
        or launch.keywords.get("quant_type") != QuantType.per_1x128
        or out is None
    ):
        return None
    _, topk, inter_dim = out.shape
    rows, scales = AsmStage1Blockscale.split_out(
        out, launch.args[0], launch.keywords["a1_scale"], token_num, topk, inter_dim
    )
    return [("6.rows", rows), ("6.scales", scales)]


def _own_stage1_buffer(launch) -> bool:
    """The FlyDSL a16w-mix stage 1 (bf16 into fp4, int4 or bf16 weights) writes a
    sorted intermediate it allocates and returns, and leaves its `out` argument
    unwritten."""
    from aiter.moev2.segments.flydsl import _flydsl_stage1_wrapper
    from aiter.ops.flydsl.moe_kernels import get_flydsl_kernel_params

    if launch.func is not _flydsl_stage1_wrapper:
        return False
    parsed = get_flydsl_kernel_params(launch.keywords.get("kernelName", ""))
    return (
        parsed is not None
        and parsed.get("a_dtype") == "bf16"
        and parsed.get("b_dtype") in ("fp4", "int4", "bf16")
    )


_NOISE_ULPS = 16


def _ulp(t):
    import torch

    finite = t.float()[t.isfinite()]
    peak = finite.abs().max().item() if finite.numel() else 0.0
    if peak == 0:
        return 0.0
    mantissa = {torch.bfloat16: 7, torch.float16: 10}.get(t.dtype, 23)
    return 2.0 ** (int(torch.tensor(peak).log2().floor()) - mantissa)


def entry_call(path, call):
    """`call` (legacy fused_moe arguments by name) as the mapping `path.claims` reads.
    The legacy hooks pass every parameter, defaults included."""
    import inspect

    import aiter.fused_moe as fm
    from aiter.moev2 import api

    bound = inspect.signature(fm.fused_moe).bind(**call)
    bound.apply_defaults()
    return {"api": dict, "op": api.op_call, "fhmoe": api.fhmoe_call}[path.entry](
        bound.arguments
    )


def run_differential(path_name, call, *, bitwise=False):
    """Run `call` (legacy fused_moe arguments by name) on legacy and on `path_name`.

    The path must claim and run the call (not decline it), launch the same kernels with
    the same arguments (`compare_launches`, against both legacy runs: exact but for
    floating-point tensors), and produce the same output: bitwise with
    `bitwise=True`, else within the larger of 4 ulps of the output's peak and twice the
    difference between two legacy runs (atomic accumulation in GEMM2 and in a split-K
    stage 1 is not deterministic), which fails above `_NOISE_ULPS` ulps of the peak.
    The path runs the call twice, the second time from the call cache, and both runs
    must pass.
    """
    import dataclasses

    import torch

    import aiter.fused_moe as fm
    from aiter.moev2 import paths

    path = paths.registered()[path_name]
    entry = entry_call(path, call)

    def launch(mode, runs=1):
        """`(raw output, its copy, launches)` per run."""
        done = []
        with moev2_mode(mode):
            for _ in range(runs):
                bench, previous = [], fm.kernel_bench_callable
                fm.kernel_bench_callable = bench
                if call.get("output") is not None:
                    # Legacy and v2 share the caller's buffer: what one leaves unwritten
                    # must not pass as the other's result.
                    call["output"].fill_(float("nan"))
                try:
                    out = fm.fused_moe(**call)
                finally:
                    fm.kernel_bench_callable = previous
                torch.cuda.synchronize()
                if call.get("output") is not None and out is not call["output"]:
                    raise AssertionError(
                        f"{mode}: the result is not the caller's output="
                    )
                done.append((out, out.clone(), bench))
        return done

    [(ref_raw, ref, legacy_launches)] = launch("off")
    [(_, ref2, legacy2_launches)] = launch("off")
    results = []

    def run(c):
        out = path.run(c)
        results.append(out)
        return out

    paths._REGISTRY[path_name] = dataclasses.replace(path, run=run)
    try:
        with moev2_mode(path_name):
            routed = paths.route_to_v2(entry, path.entry)
            if routed is None or routed.name != path_name:
                raise AssertionError(f"path {path_name} does not claim this call")
        v2_runs = launch(path_name, runs=2)
    finally:
        paths._REGISTRY[path_name] = path
        paths.reload()
    if len(results) != 2 or any(r is paths.DECLINED for r in results):
        raise AssertionError(f"path {path_name} did not run this call: {results}")
    stage1 = dict(legacy_launches).get("stage1")
    unrepeatable = stage1 is not None and _unrepeatable_stage1(stage1)
    # The rows past `num_local_tokens` are no token of the call: no kernel writes them.
    rows = _sorted_token_num(call)
    try:
        for run_name, (out_raw, out, v2_launches) in zip(("", "cached: "), v2_runs):
            problems = compare_launches(
                legacy_launches, v2_launches, call, ref_raw, out_raw, legacy2_launches
            )
            if problems:
                raise AssertionError(
                    f"{run_name}{path_name}: launches differ: "
                    + "; ".join(list(problems.values())[:6])
                )
            if bitwise:
                assert ref.dtype == out.dtype and torch.equal(
                    _bits(ref[:rows]), _bits(out[:rows])
                ), f"{run_name}{path_name}: output differs from legacy"
            else:
                _check_output(
                    f"{run_name}{path_name}", ref[:rows], ref2[:rows], out[:rows]
                )
    except Exception as exc:
        if not unrepeatable or isinstance(exc, torch.OutOfMemoryError):
            raise
        raise AssertionError(
            f"{type(exc).__name__}: {exc} {_LEGACY_NOISE}{unrepeatable}]"
        ) from exc
    return ref, out


def staged_args(call, config_shape=None):
    """The `fused_moe_prepare_stage2` arguments of `call` (legacy fused_moe arguments by
    name) with `config_shape`, or None where `call` sets an argument that function does
    not take."""
    import inspect

    import aiter.fused_moe as fm

    taken = inspect.signature(fm.fused_moe_prepare_stage2).parameters
    bound = inspect.signature(fm.fused_moe).bind(**call)
    bound.apply_defaults()
    defaults = inspect.signature(fm.fused_moe).parameters
    scalars = (bool, int, float, str)
    args = {}
    for name, value in bound.arguments.items():
        default = defaults[name].default
        if name in taken:
            args[name] = value
        elif value is default:
            continue
        elif not (
            isinstance(default, scalars)
            and isinstance(value, scalars)
            and value == default
        ):
            return None
    return {**args, "config_shape": config_shape}


def ordinary_stage2_launches(bench):
    """A `kernel_bench_callable` recording of a staged call with its stage 2, a
    `_stage2_override` that launches nothing (legacy's capture, `staged.capture`),
    as the launch it hands back."""
    launches = []
    for name, launch in bench:
        kw = getattr(launch, "keywords", {})
        if name == "stage2" and "ordinary_stage2" in kw:
            launch = functools.partial(
                kw["ordinary_stage2"], *kw["stage2_args"], **kw["stage2_kwargs"]
            )
        launches.append((name, launch))
    return launches


def run_staged_differential(path_name, call, config_shape=None, per_slot=False):
    """`run_differential` for the public two-stage API: `fused_moe_prepare_stage2` of
    `call` (`staged_args`) with `config_shape`, then `fused_moe_run_stage2` of its
    inputs, on legacy and on `path_name`, which must run the call
    (`paths.Path.staged`, twice: the second from the call cache) with the same
    launches, the stage 2 the inputs hold as the launch it hands back
    (`ordinary_stage2_launches`), and the same output; with `per_slot`, also the same
    rows of `fused_moe_run_stage2(inputs, per_slot=True)`. Returns legacy's outputs and
    v2's (the summed one, then the rows per slot, if asked)."""
    import dataclasses

    import torch

    import aiter.fused_moe as fm
    from aiter.moev2 import paths

    path = paths.registered()[path_name]
    prepare = staged_args(call, config_shape)
    if prepare is None:
        raise AssertionError("fused_moe_prepare_stage2 does not take this call")

    def launch(mode, runs=1):
        done = []
        with moev2_mode(mode):
            for _ in range(runs):
                bench, previous = [], fm.kernel_bench_callable
                fm.kernel_bench_callable = bench
                try:
                    inputs = fm.fused_moe_prepare_stage2(**prepare)
                finally:
                    fm.kernel_bench_callable = previous
                out = fm.fused_moe_run_stage2(inputs)
                slots = (
                    fm.fused_moe_run_stage2(inputs, per_slot=True) if per_slot else None
                )
                torch.cuda.synchronize()
                done.append((out, out.clone(), ordinary_stage2_launches(bench), slots))
        return done

    [(ref_raw, ref, legacy_launches, ref_slots)] = launch("off")
    [(_, ref2, legacy2_launches, ref2_slots)] = launch("off")
    results = []

    def staged(c, capture):
        out = path.staged(c, capture)
        results.append(out)
        return out

    paths._REGISTRY[path_name] = dataclasses.replace(path, staged=staged)
    try:
        v2_runs = launch(path_name, runs=2)
    finally:
        paths._REGISTRY[path_name] = path
        paths.reload()
    if len(results) != 2 or any(r is paths.DECLINED for r in results):
        raise AssertionError(f"path {path_name} did not run this call: {results}")
    rows = _sorted_token_num(call)
    for run_name, (out_raw, out, v2_launches, slots) in zip(("", "cached: "), v2_runs):
        problems = compare_launches(
            legacy_launches, v2_launches, call, ref_raw, out_raw, legacy2_launches
        )
        if problems:
            raise AssertionError(
                f"{run_name}{path_name}: launches differ: "
                + "; ".join(list(problems.values())[:6])
            )
        _check_output(f"{run_name}{path_name}", ref[:rows], ref2[:rows], out[:rows])
        if per_slot:
            _check_output(
                f"{run_name}{path_name} per slot",
                ref_slots[:rows],
                ref2_slots[:rows],
                slots[:rows],
            )
    return ref, out, ref_slots, slots


_LEGACY_NOISE = "[legacy does not repeat "


def may_be_legacy_noise(problem):
    """Whether a failure may come from legacy not repeating itself: its stage 1 is in
    `_unrepeatable_stage1`, or its two runs already differ too much."""
    return _LEGACY_NOISE in problem or "legacy output not repeatable" in problem


def _same_non_finite(a, b):
    """The values of `a` and `b` agree where `a` is not finite: NaN for NaN (any
    payload), the same infinity."""
    import torch

    where = ~a.isfinite()
    if not torch.equal(where, ~b.isfinite()):
        return False
    x, y = a[where].float(), b[where].float()
    return bool(((x.isnan() & y.isnan()) | (x == y)).all())


def _check_output(path_name, ref, ref2, out):
    """`out` matches legacy `ref` within the noise between two legacy runs, which may
    not exceed `_NOISE_ULPS` ulps of the output's peak."""
    finite = ref.isfinite()

    def gap(x):
        diff = (x.float()[finite] - ref.float()[finite]).abs()
        return diff.max().item() if diff.numel() else 0.0

    noise = gap(ref2) if _same_non_finite(ref, ref2) else float("inf")
    ulp = _ulp(ref)
    assert noise <= _NOISE_ULPS * ulp, (
        f"{path_name}: legacy output not repeatable: two legacy runs differ by {noise}, "
        f"above {_NOISE_ULPS} ulps of the peak ({_NOISE_ULPS * ulp}); a legacy problem, "
        "v2 cannot be validated on this case"
    )
    assert _same_non_finite(
        ref, out
    ), f"{path_name}: non-finite outputs differ from legacy"
    err = gap(out)
    tol = max(4 * ulp, 2 * noise)
    assert (
        err <= tol
    ), f"{path_name}: max |v2 - legacy| {err} > {tol} (legacy noise {noise})"


if __name__ == "__main__":
    sys.exit(main())
