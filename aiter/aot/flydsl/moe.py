#!/usr/bin/env python3

# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""AOT pre-compilation for the FlyDSL kernels of tuned fused-MoE configs.

Each tuned row is replayed through the runtime's own implementation --
``_fused_moe_impl``, or ``_fhmoe_impl`` for heterogeneous shared-expert rows --
on FakeTensors inside :func:`aiter.aot.flydsl.dry_run.dry_run`. On gfx1250,
``_fused_moe_impl`` serves the grouped table's rows through FlyDSL's grouped
GEMM. The runtime
looks the row up, selects and parameterizes its kernels, sizes intermediate
buffers and runs its auxiliary kernels exactly as it does at inference, and
every FlyDSL launch on that path is compiled into the cache instead. This
module only builds what a caller passes in: activations, routing, and weights
quantized and preshuffled the way ``op_tests/test_moe_2stage.py`` prepares
them, plus the caller-side choices a row does not pin down (bias, gate/up
layout, SiTUv2 betas, ``num_local_tokens``, FHMoE's ``clamp_shared``).

A row tuned at token count T also serves smaller M that ``get_padded_M`` maps
to T, and some compile-time parameters follow the actual M, so each row is
replayed at the smallest such M as well as at T. Where those two request
different kernels, the M between them are bisected down to every M at which
the runtime switches kernels: a row can switch more than once in its bucket
(the gfx1250 stage-1 quant's K split steps through several values).

A row is compiled for the arch its ``gfx`` column names. With ``GPU_ARCHS``
naming targets, as the wheel build sets it, only rows of those archs are
replayed; unset or ``native``, every arch the tables have. aiter fixes some
arch-dependent values at import (e.g. ``dtypes.fp8``), so the replay runs in
one process per arch, started with ``GPU_ARCHS`` naming that arch and
``AITER_AOT_REPLAY=1``, under which aiter's runtime arch queries answer it
without probing a device. Those processes need no GPU; they run side by side
and split the worker budget by job count. Within one, a worker replays several
jobs of one row in turn, so the kernels they share compile once.

Usage:
    # Compile every FlyDSL kernel the default tuned CSVs reach
    python -m aiter.aot.flydsl.moe

    # Only the gfx1250 rows, which a gfx942;gfx950 wheel build leaves out
    GPU_ARCHS=gfx1250 python -m aiter.aot.flydsl.moe

    # Custom CSV file(s)
    python -m aiter.aot.flydsl.moe --csv /path/to/config1.csv /path/to/config2.csv

    # Verify a cache instead: fail on any kernel the replay would compile
    python -m aiter.aot.flydsl.moe --check

    # Only the rows of one shape, for a device of that arch and CU count (the
    # runtime's warm-up of the shape a lookup asks for, aot_warm_up.py)
    GPU_ARCHS=gfx950 python -m aiter.aot.flydsl.moe --csv /path/to/config.csv \
        --cu-num 256 --only model_dim=7168 inter_dim=512 expert=384 topk=6

Environment variables:
    FLYDSL_RUNTIME_CACHE_DIR  Cache directory (default: ~/.flydsl/cache)
    GPU_ARCHS                 Archs to replay (default: every arch the tables have)
"""

import argparse
import csv
import functools
import itertools
import os
import subprocess
import sys
import time
import zlib
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
from unittest import mock

from aiter.aot.flydsl.common import (
    aot_target_archs,
    assert_targets_covered,
    check_replay_process,
    collect_aot_jobs,
    cu_num_to_arch,
    dedupe_jobs,
    fail_build_on_missing_target_feature,
    get_max_workers,
    is_strict_identity,
    replay_env,
    resolve_target_arch,
    run_jobs_parallel,
    shared_worker_slots,
    worker_waves,
)
from aiter.aot.flydsl.replay import requested_kernels
from aiter.jit.core import AITER_CONFIGS
from aiter.jit.utils.build_targets import is_gfx1250_family
from aiter_worker_limits import adopt_legacy_max_jobs


def default_csvs() -> list[str]:
    """The tables a replay without ``--csv`` reads (``DEFAULT_CSVS``). Keep
    the default AOT coverage aligned with runtime config resolution."""
    csvs = [
        AITER_CONFIGS.AITER_CONFIG_FMOE_FILE,
        # Rows tuned with a swiglu_limit (_tag swiglu_limit=N), looked up when
        # a caller clamps a SiLU; their FlyDSL kernels take the limit at
        # compile time.
        AITER_CONFIGS.AITER_CONFIG_FMOE_SWIGLU_LIMIT_FILE,
        AITER_CONFIGS.AITER_CONFIG_FHMOE_FILE,
        AITER_CONFIGS.AITER_CONFIG_GROUPED_FMOE_FILE,
    ]
    # The runtime serves the shapes of this table with its rows only under the
    # switch (get_2stage_cfgs). The test of _flydsl_stage2_fp8_enabled, without
    # importing aiter.ops.flydsl in this process.
    if os.environ.get("AITER_FLYDSL_STAGE2_FP8", "0") == "1":
        csvs.append(AITER_CONFIGS.AITER_CONFIG_FMOE_STAGE2_FP8_FILE)
    return csvs


def __getattr__(name: str):
    # Naming a table's runtime file merges its per-model files, so the
    # defaults are named when a replay without ``--csv`` asks for them, not
    # at import: the runtime imports this module to warm one shape up.
    if name == "DEFAULT_CSVS":
        return default_csvs()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


MOE_AOT_ARCH_DEFAULT = "gfx950"

_ROW_FIELDS = (
    "gfx",
    "cu_num",
    "token",
    "model_dim",
    "inter_dim",
    "expert",
    "topk",
    "act_type",
    "dtype",
    "q_dtype_a",
    "q_dtype_w",
    "q_type",
    "use_g1u1",
    "doweight_stage1",
    "shared_expert_id",
    "ep_fused",
    "hidden_pad",
    "intermediate_pad",
    "gate_mode",
    "kernelName1",
    "kernelName2",
)
# gate_mode is overwritten by each job's variant.
_ROW_KEY = (
    "csv_path",
    *(f for f in _ROW_FIELDS if f != "gate_mode"),
    "swiglu_limit",
)
_SWIGLU_LIMIT_TAG = "swiglu_limit="
# Jobs of one row share most of their kernels, so one worker replays them in
# turn; capped so no single worker trails the rest of the build.
_JOBS_PER_WORKER = 12
_FP8 = ("float8_e4m3fn", "float8_e4m3fnuz")
_FP4 = "float4_e2m1fn_x2"


def _int(value, default=0) -> int:
    value = str(value or "").strip()
    return int(float(value)) if value else default


def _flag(value) -> bool:
    # ``1.0``: the cell of a frame written back with pandas.
    return str(value or "").strip().lower() in ("1", "1.0", "true", "yes")


def _name(value) -> str:
    """``QuantType.per_1x32`` -> ``per_1x32``, ``torch.bfloat16`` -> ``bfloat16``."""
    return str(value or "").strip().split(".")[-1]


def job_arch(job: dict) -> str:
    return job["gfx"] or cu_num_to_arch(_int(job["cu_num"]), MOE_AOT_ARCH_DEFAULT)


def _is_grouped(row: dict) -> bool:
    """A row of the gfx1250 grouped table, served by FlyDSL's grouped GEMM."""
    return (row.get("kernelName1") or "").strip().startswith("grouped_gemm")


def _reaches_flydsl(row: dict) -> bool:
    kernel1 = (row.get("kernelName1") or "").strip()
    kernel2 = (row.get("kernelName2") or "").strip()
    # A cktile stage1 finishes with a FlyDSL activation epilogue. An impl__
    # row is a whole-graph backend (fused_moe_gfx942) that launches FlyDSL
    # kernels itself, so its name does not start with flydsl_.
    return (
        kernel1.startswith(("flydsl_", "cktile_", "impl__flydsl_"))
        or kernel2.startswith("flydsl_")
        or _is_grouped(row)
    )


def _token_points(token: int, edges: bool) -> list[int]:
    if not edges or token < 2 or token & (token - 1) or token > 32768:
        return [token]
    return [token // 2 + 1, token]


def _is_a8w4_gfx942(row: dict) -> bool:
    """A gfx942 a8w4 row: its `_g942` stage 1 reads separated gate/up W1 and W1
    scale relaid by shuffle_{weight,scale}_a8w4_gfx942 on top of the a16w4
    preshuffle."""
    from aiter.ops.flydsl.moe_kernels import is_a8w4_gfx942_kernel

    return is_a8w4_gfx942_kernel(_name(row.get("kernelName1")))


def _caller_gate_mode(row: dict):
    """Gate/up weight layout serving uses for a quant family (gu-interleaved
    for fp8 activations, as with ATOM_MOE_GU_ITLV=1). gfx1250 takes only the
    gu-interleaved layout."""
    from aiter.ops.flydsl.moe_common import GateMode

    if is_gfx1250_family(job_arch(row)):
        return GateMode.INTERLEAVE
    if _is_a8w4_gfx942(row):
        return GateMode.SEPARATED
    q_dtype_a, q_dtype_w = _name(row["q_dtype_a"]), _name(row["q_dtype_w"])
    mxfp8 = q_dtype_w in _FP8 and _name(row["q_type"]) == "per_1x32"
    if q_dtype_a in _FP8 and (q_dtype_w == _FP4 or mxfp8):
        return GateMode.INTERLEAVE
    return GateMode.SEPARATED


def _variants(row: dict) -> list[dict]:
    """Caller-side choices a tuned row leaves open; the first is the one
    serving uses by default, which the runtime must serve (see
    ``_judge_default_caller``)."""
    from aiter.ops.flydsl.moe_common import (
        DEFAULT_SITUV2_BETA,
        DEFAULT_SITUV2_LINEAR_BETA,
        GateMode,
    )
    from aiter.ops.flydsl.mxfp4_kname import _is_mxfp4_kname

    clamps = [True]
    if _int(row["shared_expert_id"], -1) >= 0:
        gate_modes = [GateMode[_name(row["gate_mode"]) or "SEPARATED"]]
        biases = ["none"]
        # Only MXFP8 routed weights let a caller leave the shared expert unclamped.
        if _name(row["q_dtype_w"]) in _FP8:
            clamps.append(False)
    else:
        gate_modes = [_caller_gate_mode(row)]
        if _is_mxfp4_kname(row["kernelName1"]):
            layouts = (GateMode.SEPARATED, GateMode.INTERLEAVE)
            gate_modes += [mode for mode in layouts if mode not in gate_modes]
        biases = ["none"]
        # Mirror fused_moe.enable_bias: only Swiglu (GPT-OSS) takes expert
        # bias; Silu / SiTUv2 callers never pass one, so do not AOT those.
        if (
            _name(row["act_type"]) == "Swiglu"
            and _name(row["q_type"]) == "per_1x32"
            and _name(row["dtype"]) in ("bfloat16", "float16")
            and _name(row["q_dtype_w"]) == _FP4
        ):
            # A stage-2 bias rules out some stage-2 backends (Opus), and the
            # runtime then re-selects the whole config.
            biases += ["both", "stage1"]
    betas = [(None, None)]
    if _name(row["act_type"]) == "Situv2":
        # Unset betas launch with the model defaults; plain SiTU (1.0) must be
        # passed explicitly.
        betas += [(1.0, 1.0), (DEFAULT_SITUV2_BETA, DEFAULT_SITUV2_LINEAR_BETA)]
    # Callers behind an EP dispatch pass the received token count.
    return [
        {
            "gate_mode": gate_mode.value,
            "bias": bias,
            "beta": beta,
            "linear_beta": linear_beta,
            "local_tokens": local_tokens,
            "clamp_shared": clamp_shared,
        }
        for local_tokens in (False, True)
        for gate_mode in gate_modes
        for bias in biases
        for beta, linear_beta in betas
        for clamp_shared in clamps
    ]


def parse_csv(csv_path: str, edges: bool = True) -> list[dict]:
    """One job per (row, replayed token count, caller-side variant)."""
    csv_path = os.path.abspath(csv_path)
    jobs = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            tag = (row.get("_tag") or "").strip()
            # The runtime drops these rows when it loads the table (a replaced
            # row of the swiglu_limit table is `swiglu_limit=N;flydsl_fallback`).
            if tag == "flydsl_fallback" or tag.endswith(";flydsl_fallback"):
                continue
            if _no_cell(row.get("cu_num")):
                # As the grouped lookup reads the ``nan`` of a rewritten frame.
                row["cu_num"] = ""
            try:
                for field in ("cu_num", "token", "topk"):
                    _int(row.get(field))
            except (ValueError, OverflowError):
                # No lookup finds the row.
                print(
                    f"[aiter] FlyDSL MoE replay: {csv_path}: skipping a row "
                    f"whose {field} is {row.get(field)!r}, no number",
                    flush=True,
                )
                continue
            if not _reaches_flydsl(row):
                continue
            # A row tuned with a swiglu_limit serves only callers that pass it.
            swiglu_limit = None
            if tag.startswith(_SWIGLU_LIMIT_TAG):
                try:
                    swiglu_limit = float(tag[len(_SWIGLU_LIMIT_TAG) :])
                except ValueError:
                    raise ValueError(
                        f"{csv_path}: _tag {tag!r} of a FlyDSL row is not "
                        f"{_SWIGLU_LIMIT_TAG}<limit>"
                    ) from None
            # The runtime picks these grouped rows only under a caller's expert
            # mask (topk -1) or MegaMoE's stage-2 scatter (ep_fused); the table
            # records neither the global expert count nor the real topk.
            if _int(row.get("topk")) < 0 or _flag(row.get("ep_fused")):
                continue
            shape = {field: (row.get(field) or "").strip() for field in _ROW_FIELDS}
            label = f"{shape['kernelName1'] or '-'} | {shape['kernelName2'] or '-'}"
            for index, variant in enumerate(_variants(shape)):
                for m in _token_points(_int(shape["token"]), edges):
                    jobs.append(
                        {
                            **shape,
                            **variant,
                            "csv_path": csv_path,
                            "swiglu_limit": swiglu_limit,
                            "m": m,
                            "primary": index == 0,
                            "kernel_name": label,
                        }
                    )
    return dedupe_jobs(jobs)


# The cells of a tuned row that name the shape a runtime lookup asks for
# (``--only``), and how each compares: as the lookups do, which key on the
# number, on the name a table writes (``torch.bfloat16``) or on the flag.
# ``act_type`` and ``q_dtype_a`` are no part of it: the runtime also serves a
# shape with rows of any activation (get_2stage_cfgs' fallback table), and it
# derives the activation dtype from M, so the rows of one shape differ in both.
_SHAPE_CELLS = {
    "model_dim": _int,
    "inter_dim": _int,
    "expert": _int,
    "topk": _int,
    "dtype": _name,
    "q_dtype_w": _name,
    "q_type": _name,
    "use_g1u1": _flag,
    "doweight_stage1": _flag,
}


def _no_cell(value) -> bool:
    """A cell a table leaves unset; a frame written back writes it ``nan``."""
    return str(value or "").strip().lower() in ("", "nan", "none")


# Cells ``--only`` also takes, which select no row: they name the lookup's
# caller, whose calls a shape's replay makes where no tuned row serves them
# (``default_caller_jobs``). Its activation; its gate mode, where no row of
# the shape is tuned for that weight layout (``replay_cells``); and the pads
# it passes, which the kernels are specialized on.
_CALLER_CELLS = ("act_type", "gate_mode", "hidden_pad", "intermediate_pad")
_PAD_CELLS = _CALLER_CELLS[2:]


def shape_cells(only: list[str]) -> dict[str, str]:
    """``--only``'s ``KEY=VALUE`` items by key."""
    cells = dict(item.split("=", 1) if "=" in item else (item, None) for item in only)
    known = (*_SHAPE_CELLS, *_CALLER_CELLS)
    unknown = sorted(
        key for key, value in cells.items() if key not in known or value is None
    )
    if unknown:
        raise ValueError(
            f"--only takes KEY=VALUE with KEY one of {', '.join(known)}; "
            f"got {', '.join(unknown)}"
        )
    return cells


# What a grouped lookup finds its rows by, besides the device: a device
# borrows a row of another CU count where it has none of these itself.
_GROUPED_LOOKUP = (
    "token",
    "model_dim",
    "inter_dim",
    "expert",
    "topk",
    "act_type",
    "dtype",
    "q_dtype_a",
    "q_dtype_w",
    "q_type",
)


def arch_jobs(
    jobs, arch: str, cu_num: int | None = None, cells: dict | None = None
) -> list[dict]:
    """The jobs a replay for ``arch`` runs: those of rows of its kernel
    family, retargeted to it so that they compile for that arch (strict ->
    0xeb); with ``cells``, of rows of that shape (``_SHAPE_CELLS``; a grouped
    row with a blank shape cell serves every value of it, as its lookup does,
    while a two-stage lookup keys on the cells exactly; the caller's own,
    ``_CALLER_CELLS``, select none); with ``cu_num``, those of a device of
    that CU count.

    A two-stage lookup keys its rows on the CU count. The grouped lookup
    (``_find_grouped_config``) also takes a row without one, and, where the
    device has no row for a token count, a row tuned for another CU count:
    those rows are replayed as that device, under whose CU count its entries
    are filed, and the replay's own lookup picks among them as the runtime
    does."""
    cells = {k: v for k, v in (cells or {}).items() if k not in _CALLER_CELLS}
    unknown = sorted(set(cells) - set(_SHAPE_CELLS))
    if unknown:
        raise ValueError(f"no shape cell of a MoE row: {', '.join(unknown)}")
    kept, borrowed = [], []
    for job in jobs:
        if resolve_target_arch(job_arch(job), {arch}) != arch:
            continue
        # gfx1250-strict disables F4 WMMA (A0 errata): mxfp4 rows hollow.
        if is_strict_identity(arch) and _FP4 in str(job.get("q_dtype_a") or ""):
            continue
        wildcard = _is_grouped(job)
        if any(
            not (wildcard and _no_cell(job.get(key)))
            and _SHAPE_CELLS[key](job.get(key)) != _SHAPE_CELLS[key](value)
            for key, value in cells.items()
        ):
            continue
        if job_arch(job) != arch:
            job = {**job, "gfx": arch}
        unset = _no_cell(job["cu_num"])
        if cu_num is None or (not unset and _int(job["cu_num"]) == cu_num):
            kept.append(job)
        elif _is_grouped(job):
            # A row without a CU count is the device's own.
            (kept if unset else borrowed).append({**job, "cu_num": str(cu_num)})
    own = {tuple(job[key] for key in _GROUPED_LOOKUP) for job in kept}
    kept += [
        job for job in borrowed if tuple(job[key] for key in _GROUPED_LOOKUP) not in own
    ]
    return dedupe_jobs(kept)


def _dtype(name: str):
    import torch

    return getattr(torch, _name(name))


def _caller_inputs(job: dict) -> dict:
    """What a caller hands fused_moe for this row: bf16 activations, routing,
    and weights/scales quantized and preshuffled per quant family."""
    import torch

    from aiter import QuantType, dtypes
    from aiter.ops.shuffle import (
        moe_shuffle_scale,
        moe_shuffle_weight,
        pack_int8_to_packed_int4,
        shuffle_scale_a16w4,
        shuffle_scale_for_int4,
        shuffle_weight,
        shuffle_weight_a16w4,
    )
    from aiter.utility.fp4_utils import e8m0_shuffle

    def empty(*shape, dtype):
        return torch.empty(shape, dtype=dtype, device="cuda")

    m, experts, topk = job["m"], _int(job["expert"]), _int(job["topk"])
    model_dim, inter_dim = _int(job["model_dim"]), _int(job["inter_dim"])
    w1_rows = 2 * inter_dim if _flag(job["use_g1u1"]) else inter_dim
    q_type = getattr(QuantType, _name(job["q_type"]))
    q_dtype_a = _dtype(job["q_dtype_a"])
    q_dtype_w = _dtype(job["q_dtype_w"])

    if (
        is_gfx1250_family(job_arch(job))
        and q_type == QuantType.per_1x32
        and q_dtype_w == dtypes.fp4x2
    ):
        # gu-interleaved (GUGU) weights with n32k4 scales, from raw GGUU rows.
        w1 = moe_shuffle_weight(
            empty(experts, w1_rows, model_dim // 2, dtype=dtypes.u8),
            experts,
            is_guinterleave=True,
            gate_up=True,
        ).view(q_dtype_w)
        w2 = moe_shuffle_weight(
            empty(experts, model_dim, inter_dim // 2, dtype=dtypes.u8), experts
        ).view(q_dtype_w)
        w1_scale = moe_shuffle_scale(
            empty(experts, w1_rows, model_dim // 32, dtype=dtypes.u8),
            experts,
            is_guinterleave=True,
            gate_up=True,
        )
        w2_scale = moe_shuffle_scale(
            empty(experts, model_dim, inter_dim // 32, dtype=dtypes.u8), experts
        )
    elif q_type == QuantType.per_1x32 and q_dtype_w == dtypes.fp4x2:
        w1 = empty(experts, w1_rows, model_dim // 2, dtype=q_dtype_w)
        w2 = empty(experts, model_dim, inter_dim // 2, dtype=q_dtype_w)
        w1_scale = empty(experts * w1_rows, model_dim // 32, dtype=dtypes.fp8_e8m0)
        w2_scale = empty(experts * model_dim, inter_dim // 32, dtype=dtypes.fp8_e8m0)
        if q_dtype_a in (dtypes.bf16, dtypes.fp16, dtypes.fp8):
            a8w4_gfx942 = _is_a8w4_gfx942(job)
            gate_up = q_dtype_a == dtypes.fp8 and not a8w4_gfx942
            w1 = shuffle_weight_a16w4(w1, 16, gate_up)
            w1_scale = shuffle_scale_a16w4(w1_scale, experts, gate_up)
            w2 = shuffle_weight_a16w4(w2, 16, False)
            w2_scale = shuffle_scale_a16w4(w2_scale, experts, False)
            if a8w4_gfx942:
                from aiter.ops.shuffle import (
                    shuffle_scale_a8w4_gfx942,
                    shuffle_weight_a8w4_gfx942,
                )

                w1 = shuffle_weight_a8w4_gfx942(w1)
                w1_scale = shuffle_scale_a8w4_gfx942(w1_scale)
        else:
            w1 = shuffle_weight(w1, layout=(16, 16))
            w2 = shuffle_weight(w2, layout=(16, 16))
            w1_scale = e8m0_shuffle(w1_scale)
            w2_scale = e8m0_shuffle(w2_scale)
    elif q_type == QuantType.per_1x32 and q_dtype_w == dtypes.fp8:
        w1 = empty(experts, w1_rows, model_dim, dtype=q_dtype_w)
        w2 = empty(experts, model_dim, inter_dim, dtype=q_dtype_w)
        w1_scale = empty(experts * w1_rows, model_dim // 32, dtype=dtypes.fp8_e8m0)
        w2_scale = empty(experts * model_dim, inter_dim // 32, dtype=dtypes.fp8_e8m0)
        w1 = shuffle_weight_a16w4(w1, 16, True)
        w1_scale = shuffle_scale_a16w4(w1_scale, experts, True)
        w2 = shuffle_weight_a16w4(w2, 16, False)
        w2_scale = e8m0_shuffle(w2_scale)
    elif q_type == QuantType.per_1x32 and q_dtype_w == dtypes.i4x2:

        def packed_int4(rows, cols):
            shuffled = shuffle_weight(empty(experts, rows, cols, dtype=dtypes.i8))
            packed = pack_int8_to_packed_int4(shuffled)
            return packed.view(experts, rows, cols // 2).view(dtypes.i4x2)

        def group_scale(cols, rows):
            scale = empty(experts, cols // 32, rows, dtype=dtypes.bf16)
            return shuffle_scale_for_int4(scale, group_size=32).view(-1).contiguous()

        w1 = packed_int4(w1_rows, model_dim)
        w1_scale = group_scale(model_dim, w1_rows)
        w2 = packed_int4(model_dim, inter_dim)
        w2_scale = group_scale(inter_dim, model_dim)
    elif q_type == QuantType.per_1x128 and q_dtype_w == dtypes.fp8:
        # One scale per 128x128 weight block (the gfx942 whole-graph rows).
        w1 = shuffle_weight(empty(experts, w1_rows, model_dim, dtype=q_dtype_w))
        w2 = shuffle_weight(empty(experts, model_dim, inter_dim, dtype=q_dtype_w))
        w1_scale = empty(experts, w1_rows // 128, model_dim // 128, dtype=dtypes.fp32)
        w2_scale = empty(experts, model_dim // 128, inter_dim // 128, dtype=dtypes.fp32)
    elif q_type in (QuantType.per_Token, QuantType.per_Tensor):
        w1 = shuffle_weight(empty(experts, w1_rows, model_dim, dtype=q_dtype_w))
        w2 = shuffle_weight(empty(experts, model_dim, inter_dim, dtype=q_dtype_w))
        if q_type == QuantType.per_Token:
            w1_scale = empty(experts, w1_rows, 1, dtype=dtypes.fp32)
            w2_scale = empty(experts, model_dim, 1, dtype=dtypes.fp32)
        else:
            w1_scale = empty(experts, 1, dtype=dtypes.fp32)
            w2_scale = empty(experts, 1, dtype=dtypes.fp32)
    elif (
        q_type == QuantType.No and q_dtype_a == dtypes.bf16 and q_dtype_w == dtypes.bf16
    ):
        # a16w16: bf16 activations and shuffle_weight (16,16) weights, no scale.
        # get_flydsl_stage1_kernels_a16w16 / get_flydsl_stage2_kernels_a16w16
        # register the names; _can_reroute_bf16_to_a16wmix (gated by
        # _A16WMIX_BF16_ARCHS) / get_2stage_cfgs pick them at runtime
        # (including _swiglu_limit_is_active). AOT only supplies the caller
        # tensors; a flydsl_ CSV row is looked up by name even without a
        # limit. PREBUILD_KERNELS=1 replays every flydsl_ row.
        w1 = shuffle_weight(empty(experts, w1_rows, model_dim, dtype=q_dtype_w))
        w2 = shuffle_weight(empty(experts, model_dim, inter_dim, dtype=q_dtype_w))
        w1_scale = None
        w2_scale = None
    else:
        raise NotImplementedError(
            f"no AOT input recipe for {q_type!s} with {q_dtype_a} x {q_dtype_w}"
        )

    inputs = {
        "hidden_states": empty(m, model_dim, dtype=_dtype(job["dtype"])),
        "w1": w1,
        "w2": w2,
        "topk_weight": empty(m, topk, dtype=dtypes.fp32),
        "topk_ids": empty(m, topk, dtype=dtypes.i32),
        "w1_scale": w1_scale,
        "w2_scale": w2_scale,
    }
    if job["local_tokens"]:
        inputs["num_local_tokens"] = empty(1, dtype=dtypes.i32)
    if job["bias"] in ("both", "stage1"):
        inputs["bias1"] = empty(experts, w1_rows, dtype=dtypes.fp32)
    if job["bias"] == "both":
        inputs["bias2"] = empty(experts, model_dim, dtype=dtypes.fp32)
    if _int(job["shared_expert_id"], -1) >= 0:
        inputs["shared_w1"] = empty(1, w1_rows, model_dim, dtype=dtypes.fp8)
        inputs["shared_w2"] = empty(1, model_dim, inter_dim, dtype=dtypes.fp8)
        inputs["shared_w1_scale"] = e8m0_shuffle(
            empty(w1_rows, model_dim // 32, dtype=dtypes.fp8_e8m0)
        )
        inputs["shared_w2_scale"] = e8m0_shuffle(
            empty(model_dim, inter_dim // 32, dtype=dtypes.fp8_e8m0)
        )
    return inputs


def _replay(job: dict) -> None:
    from aiter import ActivationType, QuantType

    common = {
        **_caller_inputs(job),
        "activation": getattr(ActivationType, _name(job["act_type"])).value,
        "quant_type": getattr(QuantType, _name(job["q_type"])).value,
        "doweight_stage1": _flag(job["doweight_stage1"]),
        "hidden_pad": _int(job["hidden_pad"]),
        "intermediate_pad": _int(job["intermediate_pad"]),
        "gate_mode": job["gate_mode"],
    }
    shared_expert_id = _int(job["shared_expert_id"], -1)
    if shared_expert_id >= 0:
        from aiter.fhmoe import _fhmoe_impl

        _fhmoe_impl(
            **common,
            shared_expert_id=shared_expert_id,
            clamp_shared=job["clamp_shared"],
        )
        return

    from aiter.fused_moe import _fused_moe_impl

    # Pin the row's activation dtype: the runtime derives it from M and from
    # opt-in env modes, and every tuned row must stay reachable. A default
    # caller's job (``default_caller_jobs``) leaves it to the runtime.
    pinned = None if job.get("default_caller") else _dtype(job["q_dtype_a"])
    _fused_moe_impl(
        **common,
        beta=job["beta"],
        linear_beta=job["linear_beta"],
        swiglu_limit=job.get("swiglu_limit"),
        quant_dtype_a=pinned,
    )
    if _is_grouped(job):
        # Replay above skips the post-GEMM2 RMSNorm
        from aiter.ops.flydsl.kernels.rmsnorm_gfx1250 import (
            preload_rmsnorm_gfx1250,
        )

        preload_rmsnorm_gfx1250(_int(job["model_dim"]), row_map=True)


@contextmanager
def _without_device_queries():
    """Host queries whose C++ side reads the live device; their answers only
    size buffers of HIP kernels the replay never launches. The stage2 scratch
    cache queries the stream, and would keep FakeTensors across replays."""
    import torch

    import aiter
    from aiter.moev2.segments import flydsl

    def stage2_scratch(_slot, shape, dtype, device):
        return torch.empty(shape, dtype=dtype, device=device)

    with (
        mock.patch.object(
            aiter, "moe_sorting_opus_get_workspace_size", lambda *_a, **_k: 0
        ),
        mock.patch.object(flydsl, "_stage2_scratch", stage2_scratch),
    ):
        yield


@contextmanager
def _runtime_reads(job: dict):
    """Point the runtime's tuned-config lookup at the row's own table."""
    if _is_grouped(job):
        env_name = "AITER_CONFIG_GROUPED_FMOE"
    elif _int(job["shared_expert_id"], -1) >= 0:
        env_name = "AITER_CONFIG_FHMOE"
    elif job.get("swiglu_limit") is not None:
        env_name = "AITER_CONFIG_FMOE_SWIGLU_LIMIT"
    else:
        env_name = "AITER_CONFIG_FMOE"
    get_config_file = type(AITER_CONFIGS).get_config_file
    with mock.patch.dict(os.environ, {env_name: job["csv_path"]}):
        get_config_file.cache_clear()
        try:
            yield
        finally:
            get_config_file.cache_clear()


def _describe(job: dict) -> str:
    variant = [f"gate={job['gate_mode']}"]
    if job["bias"] != "none":
        variant.append(f"bias={job['bias']}")
    if job["beta"] is not None:
        variant.append(f"beta={job['beta']:g}/{job['linear_beta']:g}")
    if job["local_tokens"]:
        variant.append("num_local_tokens")
    if _int(job["hidden_pad"]) or _int(job["intermediate_pad"]):
        variant.append(f"pads={job['hidden_pad']}/{job['intermediate_pad']}")
    if not job["clamp_shared"]:
        variant.append("clamp_shared=False")
    if job.get("swiglu_limit") is not None:
        variant.append(f"swiglu_limit={job['swiglu_limit']:g}")
    return (
        f"{job['kernel_name']}  token={job['token']} m={job['m']} "
        f"dims=({job['model_dim']},{job['inter_dim']}) E={job['expert']} "
        f"topk={job['topk']} {' '.join(variant)}"
    )


def compile_one_config(**job) -> dict:
    """Replay one job and leave its kernels in the cache."""
    from aiter.aot.flydsl.dry_run import dry_run

    arch = job_arch(job)
    description = _describe(job)
    result = {
        "kernel_name": job["kernel_name"],
        "shape": description,
        "compile_time": None,
        "compile_arch": arch,
    }
    started = time.time()
    try:
        with (
            _runtime_reads(job),
            dry_run(arch, _int(job["cu_num"])),
            _without_device_queries(),
        ):
            _replay(job)
        result["compile_time"] = time.time() - started
    except NotImplementedError as error:
        # The runtime refuses the call; _replay_batch judges the refusal.
        result["compile_time"] = 0.0
        result["unsupported"] = str(error)
    except Exception as error:  # noqa: BLE001
        result["error"] = f"{type(error).__name__}: {error}"
        tag = "[NOT SERVED]" if _unpromised(job) else "[FAIL]"
        print(f"  {tag} {description}  arch={arch}: {result['error']}", flush=True)
    return result


def _load_host_helpers(arch: str, cu_num: int) -> None:
    """Load (building if needed) the C++ module of the host-side query the
    replay calls for real, once here instead of in every worker."""
    from aiter.aot.flydsl.dry_run import dry_run
    from aiter.ops.moe_mxfp4_aux import _mxfp4_moe_sort_internal_is_supported

    with dry_run(arch, cu_num):
        _mxfp4_moe_sort_internal_is_supported(256, 8, 7168, 32, True)


# The AOT entries the jobs of this worker have replayed for (``--entries-only``).
_REPLAYED_ENTRIES: set = set()


def _replay_recorded(job: dict) -> tuple[dict, frozenset | None]:
    """Replay ``job``; returns its outcome and what tells its kernels from
    those of another M (None for a job that failed).

    A replay that only fills the AOT cache (``--entries-only``) first names
    the entries the job requests (``aot_cache.requested_entries``: no trace,
    nothing built), and replays it only if an earlier job of this worker did
    not request them all: that replay builds the entries missing on disk and
    loads the others untraced. A FlyDSL launch that goes through no AOT cache
    is traced and compiled by the naming pass itself, and its kernel is told
    apart as in a build."""
    from aiter.ops.flydsl.aot_cache import ENTRIES_ONLY_ENV, requested_entries

    if os.environ.get(ENTRIES_ONLY_ENV) != "1":
        with requested_kernels() as kernels:
            result = compile_one_config(**job)
        if result["compile_time"] is None:
            return result, None
        return result, frozenset(kernels)
    with requested_kernels() as kernels, requested_entries() as entries:
        result = compile_one_config(**job)
    if result["compile_time"] is None:
        return result, None
    if "unsupported" not in result and not entries <= _REPLAYED_ENTRIES:
        result = compile_one_config(**job)
        if result["compile_time"] is None:
            # The runtime took the call when its entries were named: what
            # failed is their build.
            return {**result, "build_failed": True}, None
        if "unsupported" not in result:
            _REPLAYED_ENTRIES.update(entries)
    return result, frozenset(kernels) | frozenset(entries)


def _lookup_tokens() -> list[int]:
    """The token counts a two-stage lookup keys a row on (``get_padded_M``)."""
    from aiter.moev2.shapes import _PADDED_M_TIERS, get_padded_M

    bits = _PADDED_M_TIERS[-1].bit_length()
    return sorted({get_padded_M(1 << bit) for bit in range(bits)})


# What names a caller of a shape, whatever the token count: a row's cells
# other than the token count and the kernels tuned for it. The activation
# dtype is one of them: the rows of two activation dtypes are tuned for
# callers of two weight layouts (separated a4w4, gate/up-interleaved a8w4).
_CALLER_KEY = tuple(
    field for field in _ROW_KEY if field not in ("token", "kernelName1", "kernelName2")
)
# The caller-side choices of a job (``_variants``).
_VARIANT_KEY = (
    "gate_mode",
    "bias",
    "beta",
    "linear_beta",
    "local_tokens",
    "clamp_shared",
)


def _default_points(token: int, edges: bool) -> list[int]:
    """``_token_points`` for a default caller, whose calls no row bounds: a
    tier (``_PADDED_M_TIERS``) also serves the M above it, up to the next
    tier, or, for the last one, up to eight times it here. ``_replay_batch``
    finds the M between at which the runtime switches kernels."""
    from aiter.moev2.shapes import _PADDED_M_TIERS

    if not edges or token not in _PADDED_M_TIERS:
        return _token_points(token, edges)
    if token == _PADDED_M_TIERS[-1]:
        return [token, 2 * token, 4 * token, 8 * token]
    above = _PADDED_M_TIERS[_PADDED_M_TIERS.index(token) + 1] - 1
    return [*_token_points(token, edges), above]


def _two_stage(jobs: list[dict]) -> list[dict]:
    """The jobs of the rows a default caller is made of
    (:func:`default_caller_jobs`): not the grouped rows, the shared-expert
    ones or the stage-2 FP8 table's, whose lookups key on other cells or read
    the main table beside their own."""
    aside = _stage2_fp8_table()
    return [
        job
        for job in jobs
        if not _is_grouped(job)
        and _int(job["shared_expert_id"], -1) < 0
        and job["csv_path"] != aside
    ]


def _as_caller(jobs: list[dict], gate_mode: str | None = None, **cells) -> list[dict]:
    """The rows of ``jobs`` as those of another caller: with its ``cells``
    and the caller-side variants a row of them has (``_variants``: the bias
    of a Swiglu caller, the betas of a SiTUv2 one), each with ``gate_mode``
    if it names the caller's own."""
    relabelled = []
    for job in jobs:
        if not job["primary"]:
            continue
        row, variants = {**job, **cells}, {}
        for index, variant in enumerate(_variants(row)):
            if gate_mode is not None:
                variant["gate_mode"] = gate_mode
            variants.setdefault(
                tuple(variant.values()), {**row, **variant, "primary": index == 0}
            )
        relabelled += variants.values()
    return dedupe_jobs(relabelled)


def _activation_callers(jobs: list[dict], activation: str | None) -> list[dict]:
    """The two-stage jobs of ``jobs`` of the lookup's ``activation``; if the
    shape has no row of it, the runtime serves it with the rows of another
    (get_2stage_cfgs' fallback table), so all of them as that activation's."""
    jobs = _two_stage(jobs)
    if activation is None:
        return jobs
    own = [job for job in jobs if _name(job["act_type"]) == _name(activation)]
    return own or _as_caller(jobs, act_type=_name(activation))


def _layout_callers(jobs: list[dict], gate_mode: str | None) -> list[dict]:
    """``jobs`` as those of a caller of ``gate_mode`` (the lookup's,
    ``--only gate_mode=``), where none of them is tuned for its weight
    layout; else none.

    The layout is that of the rows of the quantized activation dtype the
    runtime resolves for such a caller (FP8 for gate/up-interleaved weights
    on gfx950, FP4 for separated ones): a shape with FP4-activation rows
    only has no row of an interleaved caller. Where it resolves none (BF16
    at every M), the rows of any dtype have the layout, but for the gate
    mode, which the kernels are specialized on."""
    if not jobs or not gate_mode:
        return []
    from aiter import ActivationType, QuantType
    from aiter.moev2.policy import resolve_activation_dtype

    job = jobs[0]
    dtype = _name(
        resolve_activation_dtype(
            getattr(QuantType, _name(job["q_type"])),
            _dtype(job["q_dtype_w"]),
            activation=getattr(ActivationType, _name(job["act_type"])),
            gate_mode=gate_mode,
            M=_lookup_tokens()[-1],
            gfx=job_arch(job),
        )
    )
    layout = {"q_dtype_a": dtype} if dtype in (*_FP8, _FP4) else {}
    if any(
        variant["gate_mode"] == gate_mode
        for row in jobs
        if not layout or _name(row["q_dtype_a"]) == dtype
        for variant in _variants(row)
    ):
        return []
    return _as_caller(jobs, gate_mode, **layout)


def replay_cells(jobs: list[dict], cells: dict) -> dict:
    """The cells a lookup's warm-up replays the shape by (``--only``), whose
    ``jobs`` these are: ``cells`` with the caller's gate mode only where no
    row is tuned for its weight layout (``_layout_callers``) and its pads
    only where it has any, so that the callers the rows serve share one
    replay. No pad either for a shape with no default caller to pass it."""
    callers = _activation_callers(jobs, cells.get("act_type"))
    return {
        name: value
        for name, value in cells.items()
        if (name != "gate_mode" or _layout_callers(callers, value))
        and (name not in _PAD_CELLS or (callers and _int(value)))
    }


def default_caller_jobs(
    jobs: list[dict], edges: bool = True, cells: dict | None = None
) -> list[dict]:
    """For the replay of one shape (``--only``), whose ``jobs`` these are: each
    of its callers at every token count a lookup keys on
    (``_lookup_tokens``) and above the last (``_default_points``), with the
    activation dtype left to the runtime.

    A tuned row's job pins the row's activation dtype, so that every row is
    reached; a caller seldom does, and the runtime then derives it from M,
    the weights' layout and the activation. Where that is not the dtype of a
    row of the token count (a shape tuned up to 16384 tokens and served
    20000; a row tuned for a dtype the runtime does not pick at its own
    token count; a layout the runtime serves with no tuned row at all), or
    the row is of another backend that still launches FlyDSL kernels, the
    runtime's defaults pick kernels no tuned job names, which the first such
    call would build at its launch. Where it is, the job requests the
    entries a tuned job built, and is only named.

    A caller is a row's cells but the token count and kernels
    (``_CALLER_KEY``), with every caller-side variant of its rows, replayed
    as at its row of the largest token count. ``cells`` are the lookup's,
    whose caller's (``_CALLER_CELLS``) name the callers to replay:

    - ``act_type``: only the callers of that activation, or every caller as
      that activation's if the shape has no row of it
      (``_activation_callers``);
    - ``gate_mode``, which a lookup names where no row is tuned for its
      caller's weight layout (``replay_cells``): those callers with that
      layout too, which the runtime serves by its defaults
      (``_layout_callers``);
    - ``hidden_pad`` and ``intermediate_pad``: every caller with those pads,
      which the tuned rows' jobs, the rows' own calls, have none of.

    A call the runtime does not serve fails nothing (``_replayed``): no row
    says that it is served. Not for the rows ``_two_stage`` leaves out; and
    not in a build's replay: the tables hold the shapes of every model, and
    a build ships the kernels of their rows."""
    cells = cells or {}
    of_callers = _activation_callers(jobs, cells.get("act_type"))
    of_callers = of_callers + _layout_callers(of_callers, cells.get("gate_mode"))
    pads = {name: cells[name] for name in _PAD_CELLS if name in cells}
    callers: dict[tuple, list[dict]] = {}
    for job in of_callers:
        callers.setdefault(tuple(job[f] for f in _CALLER_KEY), []).append(job)
    added = []
    for of_caller in callers.values():
        last = max(of_caller, key=lambda job: _int(job["token"]))
        variants = dedupe_jobs(
            [
                {**last, **{f: job[f] for f in _VARIANT_KEY}, "primary": job["primary"]}
                for job in of_caller
            ]
        )
        added += [
            {
                **variant,
                **pads,
                "token": str(token),
                "m": m,
                "default_caller": True,
                "kernel_name": f"default caller at {token} | {last['kernel_name']}",
            }
            for token in _lookup_tokens()
            for variant in variants
            for m in _default_points(token, edges)
        ]
    return dedupe_jobs(added)


def _stage2_fp8_table() -> str | None:
    """The stage-2 FP8 table the runtime reads beside the main one under its
    switch (``default_csvs``), if it can be named: naming it merges its
    per-model files, which a lookup without the switch must not."""
    if os.environ.get("AITER_FLYDSL_STAGE2_FP8", "0") != "1":
        return None
    try:
        return os.path.abspath(AITER_CONFIGS.AITER_CONFIG_FMOE_STAGE2_FP8_FILE)
    except Exception:  # noqa: BLE001  no such table: no row is of it
        return None


def _unpromised(job: dict) -> bool:
    """Whether ``job`` is a default caller's (:func:`default_caller_jobs`),
    which no row says the runtime serves, and the replay builds what its
    calls launch rather than checks a cache (``--check``, where a call that
    raises may be one whose entry is missing)."""
    return bool(job.get("default_caller")) and (
        os.environ.get("FLYDSL_RUNTIME_RUN_ONLY") != "1"
    )


def _replayed(job: dict) -> tuple[dict, frozenset | None]:
    """:func:`_replay_recorded`, where a default caller's job that the
    runtime does not serve is no outcome to judge. Its refusal
    (``NotImplementedError``), and, unless the replay checks a cache, any
    other error of the call (the runtime raises ``ValueError`` for a caller's
    choices it does not take together), is listed; its kernels are None, as
    those of a job that failed are. Not an entry that fails to build once the
    runtime took the call: that fails the replay, which is then run again
    rather than stamped. A replay that fails for another reason fails the
    tuned rows' jobs too, which do fail it."""
    result, kernels = _replay_recorded(job)
    if job.get("default_caller"):
        reason = result.pop("unsupported", None)
        if (
            reason is None
            and kernels is None
            and _unpromised(job)
            and not result.get("build_failed")
        ):
            reason = result.get("error", "failed")
        if reason is not None:
            result.update(compile_time=0.0, not_served=reason)
            kernels = None
    return result, kernels


def _bisect(job: dict, kernels: dict, low: int, high: int) -> list[dict]:
    """Replay the M between ``low`` and ``high`` at which the requested kernels
    change. Each choice the runtime makes from M is monotonic, so two M that
    request the same kernels bound a run that requests nothing else."""
    if high - low < 2 or kernels[low] == kernels[high]:
        return []
    middle = (low + high) // 2
    result, kernels[middle] = _replayed({**job, "m": middle})
    if kernels[middle] is None:
        return [result]
    return [
        result,
        *_bisect(job, kernels, low, middle),
        *_bisect(job, kernels, middle, high),
    ]


def _judge_default_caller(outcomes: list[dict]) -> bool:
    """Classify the runtime's refusals of a row's default caller. Refused at
    only some of the row's token counts, the row meets an M-dependent runtime
    limit (e.g. the 32-bit route-reduce workspace) and those token counts are
    reported; refused at every one, the row is never served, which fails.
    Returns whether the default caller replayed at any token count."""
    served = any(
        r["compile_time"] is not None and "unsupported" not in r for r in outcomes
    )
    for result in outcomes:
        if "unsupported" not in result:
            continue
        reason = result.pop("unsupported")
        if served:
            result["refused"] = reason
        else:
            result["compile_time"] = None
            print(
                f"  [FAIL] {result['shape']}  arch={result['compile_arch']}: {reason}",
                flush=True,
            )
    return served


def _variant(job: dict) -> tuple:
    """What a job is but its M: the jobs of a variant are bisected together."""
    return tuple(sorted((k, v) for k, v in job.items() if k != "m"))


def _replay_batch(jobs: list[dict], kernel_name: str) -> dict:
    """Replay the jobs, then bisect each variant's bucket where two of its
    token counts request different kernels: a row can switch kernels more
    than once inside its bucket."""
    results, probes, variants = [], [], {}
    for job in jobs:
        result, kernels = _replayed(job)
        results.append(result)
        _, by_m, outcomes = variants.setdefault(_variant(job), (job, {}, []))
        by_m[job["m"]] = kernels
        outcomes.append(result)
    for job, kernels, outcomes in variants.values():
        if job["primary"] and not _judge_default_caller(outcomes):
            continue
        # Between each two served neighbours: a default caller's largest M
        # may be one the runtime refuses.
        served = sorted(m for m, requested in kernels.items() if requested is not None)
        for low, high in itertools.pairwise(served):
            probes += _bisect(job, kernels, low, high)
    return {
        "kernel_name": kernel_name,
        "compile_time": 0.0,
        "results": results,
        "probes": probes,
    }


def _batches(jobs: list[dict], spread: bool = False) -> list[list[dict]]:
    """Each row's jobs in runs of at most ``_JOBS_PER_WORKER``, largest first.
    A run keeps the token counts of a variant together. Equal-sized runs are
    shuffled (stably) so that neighbouring rows of one model, which share
    kernels and would wait on each other's compiles, do not start together.

    With ``spread`` (the replay of one shape, which a lookup waits for), the
    runs are as short as the worker budget has workers for, down to one
    variant each: a worker traces its jobs in turn, and the rows of one shape
    are too few to give each of a build's workers a run of that length."""
    per_worker = _JOBS_PER_WORKER
    if spread:
        variants = -(-len(jobs) // 2)
        per_worker = min(per_worker, 2 * -(-variants // get_max_workers(variants)))
    rows: dict[tuple, list[dict]] = {}
    for job in jobs:
        rows.setdefault(tuple(job[f] for f in _ROW_KEY), []).append(job)
    batches = []
    for row, row_jobs in rows.items():
        points: dict[tuple, list[dict]] = {}
        for job in row_jobs:
            points.setdefault(_variant(job), []).append(job)
        run: list[dict] = []
        for of_variant in points.values():
            if run and len(run) + len(of_variant) > per_worker:
                batches.append((row, run))
                run = []
            run += of_variant
        batches.append((row, run))
    batches.sort(key=lambda b: (-len(b[1]), zlib.crc32(repr(b[0]).encode())))
    return [batch for _, batch in batches]


def _replay_arch(jobs: list[dict], arch: str, spread: bool = False) -> int:
    """Replay ``jobs`` in this process, which ``run`` started for ``arch``.
    ``spread`` is :func:`_batches`'s."""
    check_replay_process(arch)
    # Only the two-stage path queries it; the gfx1250 grouped path never does.
    if not all(_is_grouped(job) for job in jobs):
        _load_host_helpers(arch, _int(jobs[0]["cu_num"]))
    batches = _batches(jobs, spread)
    outcomes = run_jobs_parallel(
        _replay_batch,
        [{"jobs": batch, "kernel_name": batch[0]["kernel_name"]} for batch in batches],
    )
    results, probes = [], []
    for batch, outcome in zip(batches, outcomes):
        # A worker that died takes its whole batch with it.
        results += outcome.get("results") or [{"compile_time": None}] * len(batch)
        probes += outcome.get("probes") or []
    failed = sum(1 for r in results if r["compile_time"] is None)
    rejected = Counter(r["unsupported"] for r in results if r.get("unsupported"))
    unsupported = sum(rejected.values())
    refused = [r for r in results if r.get("refused")]
    not_served = Counter(r["not_served"] for r in results if r.get("not_served"))
    served = len(results) - failed - unsupported - len(refused)
    served -= sum(not_served.values())
    summary = (
        f"[aiter] FlyDSL MoE replay {arch}: "
        f"{served} ok, {failed} failed, "
        f"{unsupported} unsupported caller-side variants"
    )
    if refused:
        summary += f", {len(refused)} token counts the runtime refuses"
    print(summary, flush=True)
    for reason, count in not_served.most_common():
        print(f"  [NOT SERVED] {count} x a default caller: {reason}", flush=True)
    for reason, count in rejected.most_common():
        print(f"  [SKIP] {count} x {reason}", flush=True)
    for result in refused:
        print(f"  [REFUSED] {result['shape']}: {result['refused']}", flush=True)
    probes_failed = sum(1 for r in probes if r["compile_time"] is None)
    if probes:
        print(
            f"  [BISECT] {len(probes)} token counts inside buckets, "
            f"{probes_failed} failed",
            flush=True,
        )
    return failed + probes_failed


def run(
    csv_paths: list[str],
    *,
    edges: bool = True,
    check: bool = False,
    prepared: Callable[[], None] | None = None,
    cu_num: int | None = None,
    only: tuple = (),
) -> int:
    """Replay every FlyDSL row of ``csv_paths`` whose arch ``GPU_ARCHS`` names
    (every row when it names none), one process per arch. Returns the number of
    archs whose replay failed. ``prepared`` is called once the C++ modules the
    replays import are built, before the first replay starts. ``cu_num`` and
    ``only`` keep the rows of a device and of a shape (:func:`arch_jobs`)."""
    jobs = collect_aot_jobs(csv_paths, functools.partial(parse_csv, edges=edges))
    cells = shape_cells(list(only))
    if cu_num is not None or cells:
        by_arch: dict[str, list[dict]] = {}
        for job in jobs:
            by_arch.setdefault(job_arch(job), []).append(job)
        jobs = [
            job
            for arch, of_arch in by_arch.items()
            for job in arch_jobs(of_arch, arch, cu_num, cells)
        ]
    targets = aot_target_archs()
    available = [job_arch(job) for job in jobs]
    # Keep rows whose tuned arch shares a requested target's kernel family,
    # retargeting each to the exact requested arch so it replays and compiles
    # for that identity (a gfx1250 row serves a gfx1250-strict build -> 0xeb).
    retargeted = []
    skipped = Counter()
    for job in jobs:
        target = resolve_target_arch(job_arch(job), targets)
        if target is None:
            skipped[job_arch(job)] += 1
            continue
        # gfx1250-strict disables F4 WMMA (A0 errata); the fp4 mxfp4 rows are
        # hollow on strict (fp8-activation a8w4 rows share the kernel name but
        # are fine), so key on q_dtype_a. A0 falls back to runtime JIT.
        if is_strict_identity(target) and _FP4 in str(job.get("q_dtype_a") or ""):
            skipped[job_arch(job)] += 1
            continue
        if targets and target != job_arch(job):
            job = {**job, "gfx": target}
        retargeted.append(job)
    jobs = retargeted
    assert_targets_covered(
        targets, available, [job_arch(job) for job in jobs], "FlyDSL MoE AOT"
    )
    archs = sorted({job_arch(job) for job in jobs})
    rows = {tuple(job[f] for f in _ROW_KEY) for job in jobs}
    print(
        f"[aiter] FlyDSL MoE replay: {len(rows)} rows, {len(jobs)} jobs, "
        f"archs {', '.join(archs) or '-'}",
        flush=True,
    )
    for arch, count in sorted(skipped.items()):
        print(f"  [SKIP] {count} jobs for {arch}, which GPU_ARCHS omits", flush=True)
    # The archs replay side by side as far as one worker budget gives each a
    # worker, and split it by job count (worker_waves).
    workers = get_max_workers(len(jobs))
    jobs_per_arch = Counter(job_arch(job) for job in jobs)
    if jobs_per_arch:
        # Importing aiter builds its C++ core module, and the two-stage replays
        # load another for a host-side query. Built by a replay, each would take
        # that replay's arch flags, which not every toolchain builds (ROCm 7.2's
        # HIP lacks the cluster launch gfx1250 builds turn on), and its share of
        # the workers. The replays run only their host code, so build both once,
        # first, with the whole budget.
        two_stage = Counter(job_arch(job) for job in jobs if not _is_grouped(job))
        arch = (two_stage or jobs_per_arch).most_common(1)[0][0]
        prepare = "import aiter"
        if two_stage:
            helper_cu = next(
                _int(job["cu_num"]) for job in jobs if job_arch(job) == arch
            )
            prepare = (
                "from aiter.aot.flydsl.moe import _load_host_helpers; "
                f"_load_host_helpers({arch!r}, {helper_cu})"
            )
        command = [sys.executable, "-c", prepare]
        subprocess.run(command, env=replay_env(arch), check=True)
    if prepared is not None:
        prepared()
    failed = 0
    # The archs' pools share the budget worker by worker, so that an arch that
    # finishes leaves its workers to the others.
    with shared_worker_slots(workers):
        for wave in worker_waves(workers, jobs_per_arch):
            replays = []
            for arch, share in wave.items():
                command = [sys.executable, "-m", "aiter.aot.flydsl.moe"]
                command += ["--arch", arch, "--csv"]
                command += csv_paths
                if not edges:
                    command.append("--row-tokens-only")
                if check:
                    command.append("--check")
                if cu_num is not None:
                    command += ["--cu-num", str(cu_num)]
                if only:
                    command += ["--only", *only]
                replays.append(subprocess.Popen(command, env=replay_env(arch, share)))
            failed += sum(replay.wait() != 0 for replay in replays)
    return failed


def main():
    parser = argparse.ArgumentParser(
        description="AOT pre-compile the FlyDSL kernels of tuned fused-MoE configs",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--csv",
        type=str,
        nargs="+",
        help="Path(s) to tuned CSV config file(s); defaults come from AITER_CONFIGS",
    )
    parser.add_argument(
        "--row-tokens-only",
        action="store_true",
        help="replay each row only at its tuned token count",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="compile nothing; fail on any kernel missing from the cache",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=[],
        metavar="KEY=VALUE",
        help="replay only the rows of this shape: "
        + ", ".join(_SHAPE_CELLS)
        + "; and the calls of its caller: "
        + ", ".join(_CALLER_CELLS),
    )
    parser.add_argument(
        "--cu-num",
        type=int,
        help="replay only the rows tuned for a device of this CU count",
    )
    parser.add_argument(
        "--entries-only",
        action="store_true",
        help="only fill the AOT cache (the runtime's warm-up): a job whose "
        "entries are there is not traced, and FlyDSL's own cache is not filled "
        "for them",
    )
    parser.add_argument("--arch", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        cells = shape_cells(args.only)
    except ValueError as error:
        parser.error(str(error))

    tables = default_csvs() if args.csv is None else args.csv
    csv_paths = [os.path.abspath(p) for p in tables]
    for csv_path in csv_paths:
        if not os.path.isfile(csv_path):
            print(f"Error: CSV file not found: {csv_path}")
            sys.exit(1)
    if args.check:
        os.environ["FLYDSL_RUNTIME_RUN_ONLY"] = "1"
    if args.entries_only:
        from aiter.ops.flydsl.aot_cache import ENTRIES_ONLY_ENV

        # Read by the replays' launches; the arch's process inherits it.
        os.environ[ENTRIES_ONLY_ENV] = "1"
    edges = not args.row_tokens_only

    if args.arch:
        jobs = collect_aot_jobs(csv_paths, functools.partial(parse_csv, edges=edges))
        # args.arch is the exact requested target.
        jobs = arch_jobs(jobs, args.arch, args.cu_num, cells)
        if cells:
            # A shape's replay is the runtime's warm-up of it: also of the
            # calls no tuned row serves, which a build leaves to a launch.
            jobs += default_caller_jobs(jobs, edges, cells)
        if not jobs and (args.only or args.cu_num is not None):
            print(
                f"[aiter] FlyDSL MoE replay {args.arch}: no job has "
                f"{' '.join(args.only)} cu_num={args.cu_num}",
                flush=True,
            )
        spread = bool(args.only)
        sys.exit(1 if jobs and _replay_arch(jobs, args.arch, spread) else 0)

    cache_dir = os.path.expanduser(
        os.environ.get("FLYDSL_RUNTIME_CACHE_DIR", "~/.flydsl/cache")
    )
    print("=" * 72)
    print(f"FlyDSL MoE AOT {'cache check' if args.check else 'pre-compilation'}")
    print("=" * 72)
    for csv_path in csv_paths:
        print(f"  CSV:          {csv_path}")
    from aiter.ops.flydsl.aot_cache import cache_root

    print(f"  Cache dir:    {cache_dir}  (FlyDSL JIT: <kernel>/*.pkl)")
    print(f"  AOT entries:  {cache_root()}  (export_to_c: <fingerprint>/<cache>/*.o)")
    print("=" * 72, flush=True)

    total_t0 = time.time()
    with fail_build_on_missing_target_feature():
        failed_archs = run(
            csv_paths,
            edges=edges,
            check=args.check,
            cu_num=args.cu_num,
            only=tuple(args.only),
        )
    print(f"\n  Total time:   {time.time() - total_t0:.1f}s")
    if failed_archs:
        print("Some replays failed. Check output above for details.")
        sys.exit(1)
    print("All replays succeeded. Cache is ready.")
    sys.exit(0)


if __name__ == "__main__":
    adopt_legacy_max_jobs()
    main()
