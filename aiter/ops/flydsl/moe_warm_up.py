# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The warm-up of the shape a tuned fused-MoE lookup asks for."""

import functools
import os

from . import aot_warm_up


def warm_up_tuned_shape(
    tuned_file,
    gfx=None,
    cu_num=None,
    *,
    model_dim,
    inter_dim,
    expert,
    topk,
    dtype,
    q_dtype_w,
    q_type,
    use_g1u1=None,
    doweight_stage1=None,
    act_type=None,
) -> None:
    """With ``AITER_FLYDSL_AOT_WARM_UP=1`` (and not
    ``AITER_FLYDSL_AOT_WARM_UP_SHAPES=0``), build the FlyDSL AOT entries of
    the shape a tuned fused-MoE lookup asks for, the first time this process
    looks it up (``aot_warm_up.warm_up_lookup``, which says what
    ``tuned_file``, ``gfx`` and ``cu_num`` are), for the current GPU:

    - the rows of the table with these cells
      (``aiter.aot.flydsl.moe._SHAPE_CELLS``; a flag the lookup does not key
      on is left out), at every tuned token count and with every caller-side
      choice the build's replay makes for them (bias, gate/up layout,
      ``num_local_tokens``);
    - the calls of the lookup's caller (``act_type``, its
      ``ActivationType``) that no tuned row serves, at every token count a
      lookup keys on (``moe.default_caller_jobs``).

    Not the table's other shapes: by default the runtime reads the merged
    table of every model. A shape with no FlyDSL row for the device has no
    replay: its launches build what they miss, as do those of a caller the
    replay does not make (one that passes an expert mask)."""
    cells = {
        "model_dim": model_dim,
        "inter_dim": inter_dim,
        "expert": expert,
        "topk": topk,
        "dtype": dtype,
        "q_dtype_w": q_dtype_w,
        "q_type": q_type,
    }
    for name, flag in (("use_g1u1", use_g1u1), ("doweight_stage1", doweight_stage1)):
        if flag is not None:
            # As the replay compares them: a lookup that passes 1 for True
            # asks for the same shape.
            cells[name] = bool(flag) if isinstance(flag, int) else flag
    if getattr(act_type, "name", None):
        # Names the caller, and selects no row (``moe._CALLER_CELL``).
        cells["act_type"] = act_type.name
    # Opt-in, unlike the GEMM lookups: a build prebuilds the MoE tables.
    aot_warm_up.warm_up_lookup(
        "aiter.aot.flydsl.moe", tuned_file, gfx, cu_num, cells, _has_jobs, opt_in=True
    )


@functools.lru_cache(maxsize=8)
def _table_rows(tuned_file: str) -> tuple:
    """A job of each row of the table a replay has jobs for; read once, as
    the lookups read their tables."""
    from aiter.aot.flydsl import moe

    jobs = moe.parse_csv(tuned_file, edges=False)
    return tuple(job for job in jobs if job["primary"])


def _has_jobs(tuned_file: str, arch: str, cu_num: int, cells: dict) -> bool:
    """Whether a replay of the shape has a job for the device, as the
    replay's ``--arch``, ``--cu-num`` and ``--only`` select them. A shape
    tuned for another device, or one whose rows are all of other backends,
    would only make the lookup wait for a replay that builds nothing."""
    from aiter.aot.flydsl import moe

    if not os.path.isfile(tuned_file):
        return False
    return bool(moe.arch_jobs(_table_rows(tuned_file), arch, cu_num, cells))
