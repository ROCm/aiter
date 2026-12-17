# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Second timing pass of the fused MoE tuner on more random routings.

The first pass times every candidate on routing 0. The candidates close to the
best are timed again on routings 1 to ``routings - 1``, and their time becomes
the mean over all the routings. The others keep their first-pass time, but in a
shape with a second pass they cannot win: a time on routing 0 alone is not
comparable to a mean, since some routings are slower for every kernel.

A config is a 1-stage kernel, or the best stage1 plus the best stage2 of one
pairing group (``block_m``, nt, v2, a16w16), as ``FmoeTuner.post_process``
pairs them, on raw kernel times. A config is kept if it is within ``margin``
of the best config of its class; inside a kept pairing group a stage kernel is
kept if it is within ``margin`` of that stage's best; at most ``cap`` per group.
Where post_process adds a step whose time depends on ``block_m`` (the host sort
when the shape has a FLAT candidate, the activation quant of a4w4 and gfx942
a8w4), raw times cannot rank ``block_m``: each ``block_m`` of the classes that
pay it is a class of its own.
With one config left, only its stages with two or more kernels are retimed;
with more, every kept kernel is, so they are all compared on the same routings.
"""

import functools
import math
from collections import defaultdict

from aiter.fused_moe import AsmMoeMode
from aiter.utility.tune_result import TuneResult

RETIME_ROUTINGS = 3
RETIME_MARGIN = 0.08
RETIME_CAP = 5

ONE_STAGE = ("asm_1stage", "asm_1stage_xbf16")
_A16W16 = ("flydsl_moe1_abf16_wbf16_", "flydsl_moe2_abf16_wbf16_")
_FUSED_QUANT = ("_fp4", "_fp8", "_qi")
_RAW_ROUTE = {mode.value for mode in AsmMoeMode if not mode.requires_host_sort}


def _timed(us):
    return math.isfinite(us) and us > 0


def _close(cands, ref, margin, cap):
    """Indices of the ``cap`` fastest (index, us) ``cands`` within ``margin`` of ``ref``."""
    ranked = sorted(cands, key=lambda c: c[1])[:cap]
    return [i for i, us in ranked if us <= ref * (1 + margin)]


def _best(cands):
    return min(cands, key=lambda c: c[1])


def fuses_quant(name):
    """True for a kernel that quantizes the activation itself, so
    post_process adds no quant launch to it."""
    return str(name).endswith(_FUSED_QUANT)


def _config_class(stage, name, flat, v2):
    """The steps around the kernels a config does inside.

    post_process adds the activation quant (before or between the stages) to
    the configs that do not fuse it, and the host sort to the ones that need
    it, after this pass. Configs of different classes are only comparable
    after that, so each class is shortlisted against its own best.
    """
    fused = bool(v2) or fuses_quant(name)
    fused |= flat == AsmMoeMode.POST_REDUCE.value
    return fused, stage == "asm_1stage_xbf16", flat in _RAW_ROUTE


def config_class(tag, has_flat=False, quant_by_block_m=False):
    """The class of the config whose 1-stage or stage1 kernel has ``tag``.

    ``tag``: (shape key, stage, kernel name, block_m, flat, v2, ...).
    ``has_flat``: the shape has a FLAT candidate, so post_process adds the
    host sort, timed per ``block_m``, to the configs that need it.
    ``quant_by_block_m``: post_process adds an activation quant timed per
    ``block_m`` to the unfused configs. The configs of one class get the same
    steps from post_process, so their raw kernel times rank them.
    """
    stage, name, block_m = tag[1], str(tag[2]), tag[3]
    if stage in ONE_STAGE:
        flat = int(tag[4]) if len(tag) > 4 else AsmMoeMode.SORTED.value
        v2 = 0
    else:
        flat = AsmMoeMode.SORTED.value
        v2 = int(tag[5]) if len(tag) > 5 else 0
    cls = _config_class(stage, name, flat, v2)
    fused, _, raw_route = cls
    if (has_flat and not raw_route) or (quant_by_block_m and not fused):
        return cls + (block_m,)
    return cls


def _shape_shortlist(rows, margin, cap, quant_by_block_m=False):
    """(contenders, retimed) indices of one shape.

    ``rows``: (index, tag, us) of the shape's valid candidates. The contenders
    are the kernels of the kept configs; the retimed ones are the contenders
    that compete with another kernel. ``quant_by_block_m``: post_process adds
    an activation quant that depends on ``block_m`` to the unfused configs.
    """
    has_flat = any(len(tag) > 4 and int(tag[4]) in _RAW_ROUTE for _, tag, _ in rows)

    classes = defaultdict(lambda: ([], []))
    stage_rows = defaultdict(list)
    for i, tag, us in rows:
        stage, name, block_m = tag[1], str(tag[2]), tag[3]
        cls = config_class(tag, has_flat, quant_by_block_m)
        if stage in ONE_STAGE:
            classes[cls][0].append((i, us))
            continue
        v2 = int(tag[5]) if len(tag) > 5 else 0
        nt = int(tag[6]) if len(tag) > 6 else 0
        a16w16 = int(name.startswith(_A16W16))
        stage_rows[stage].append((block_m, nt, v2, a16w16, name, cls, i, us))

    stage1, stage2 = defaultdict(list), defaultdict(list)
    for stage, groups in (("stage1", stage1), ("stage2", stage2)):
        cands = stage_rows[stage]
        # Same nt copies as FmoeTuner._pair_nt_agnostic: only CK reads the hint.
        if any(nt == 1 for _, nt, *_ in cands):
            cands = cands + [
                (bm, 1, v2, a16, name, cls, i, us)
                for bm, nt, v2, a16, name, cls, i, us in cands
                if nt == 0 and not name.startswith("moe_ck2stages")
            ]
        for bm, nt, v2, a16, name, cls, i, us in cands:
            key = (bm, nt, v2, a16) + ((cls,) if stage == "stage1" else ())
            groups[key].append((i, us))
    for key, s1 in stage1.items():
        s2 = stage2.get(key[:4])
        if s2:
            classes[key[4]][1].append((s1, s2))

    kept, configs = [], set()
    for single, pairs in classes.values():
        totals = [us for _, us in single]
        totals += [_best(s1)[1] + _best(s2)[1] for s1, s2 in pairs]
        best = min(totals)
        for i in _close(single, best, margin, cap):
            kept.append([i])
            configs.add((i,))
        for s1, s2 in pairs:
            b1, b2 = _best(s1), _best(s2)
            if b1[1] + b2[1] > best * (1 + margin):
                continue
            kept += [_close(s1, b1[1], margin, cap), _close(s2, b2[1], margin, cap)]
            configs.add((b1[0], b2[0]))
    contenders = {i for g in kept for i in g}
    if len(configs) == 1:
        kept = [g for g in kept if len(g) > 1]
    return contenders, {i for g in kept for i in g}


def plan(
    results,
    err_ratio,
    margin=RETIME_MARGIN,
    cap=RETIME_CAP,
    quant_by_block_m=lambda shape: False,
):
    """(retimed, outside) for the first-pass ``results``.

    ``retimed``: sorted indices to time on more routings. ``outside``: indices
    of the valid candidates that cannot win, the ones outside the kept configs
    of each shape that has a second pass. A shape with nothing to retime has
    no outside.

    ``results`` holds (tag, us, err) per candidate, the tag being
    (shape key, stage, kernel name, block_m, ...), as the fmoe tasks build it.
    A candidate that failed or exceeds ``err_ratio`` is never kept.
    ``quant_by_block_m(shape key)``: post_process adds an activation quant
    that depends on ``block_m`` to the shape's unfused configs.
    """
    shapes = defaultdict(list)
    for i, (tag, us, err) in enumerate(results):
        shapes[tuple(tag[0])].append((i, tag, us, err))
    retimed, outside = set(), set()
    for shape, rows in shapes.items():
        valid = [
            (i, tag, us) for i, tag, us, err in rows if _timed(us) and err <= err_ratio
        ]
        contenders, picked = _shape_shortlist(
            valid, margin, cap, quant_by_block_m(shape)
        )
        if picked:
            retimed |= picked
            outside |= {i for i, *_ in valid} - contenders
    return sorted(retimed), outside


def with_routing(task, routing_seed):
    """``task`` with its inputs generated on routing ``routing_seed``."""
    return (task[0], functools.partial(task[1], routing_seed=routing_seed), *task[2:])


def merge(results, picked, extra):
    """``results`` with each ``picked`` candidate's time replaced by its mean.

    ``extra`` holds the retimes routing by routing: ``len(picked)`` results for
    routing 1, then as many for routing 2, and so on. A candidate that fails or
    exceeds the error on any routing takes that failure; its error is the
    largest over the routings.
    """
    if len(extra) % len(picked):
        raise ValueError(f"{len(extra)} retimes for {len(picked)} candidates")
    merged = list(results)
    for j, i in enumerate(picked):
        runs = [results[i], *extra[j :: len(picked)]]
        err = max(r[2] for r in runs)
        failed = [r[1] for r in runs if not _timed(r[1])]
        us = failed[0] if failed else round(sum(r[1] for r in runs) / len(runs), 4)
        merged[i] = TuneResult(
            results[i][0],
            us,
            err,
            getattr(results[i], "watts", float("nan")),
            getattr(results[i], "power_sample", None),
        )
    return merged
