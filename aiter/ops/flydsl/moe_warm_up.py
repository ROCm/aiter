# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The warm-up of the shape a tuned fused-MoE lookup asks for."""

import functools
import logging
import os

logger = logging.getLogger("aiter")

# Read before anything is imported, as the GEMM lookups read them.
_SWITCHES = ("AITER_FLYDSL_AOT_WARM_UP", "AITER_FLYDSL_AOT_WARM_UP_SHAPES")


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
    gate_mode=None,
    hidden_pad=0,
    intermediate_pad=0,
) -> None:
    """Unless ``AITER_FLYDSL_AOT_WARM_UP=0`` (or
    ``AITER_FLYDSL_AOT_WARM_UP_SHAPES=0``), build the FlyDSL AOT entries of
    the shape a tuned fused-MoE lookup asks for, the first time this process
    looks it up (``aot_warm_up.settle_lookup``, which says what
    ``tuned_file``, ``gfx`` and ``cu_num`` are), for the current GPU:

    - the rows of the table with these cells
      (``aiter.aot.flydsl.moe._SHAPE_CELLS``; a flag the lookup does not key
      on is left out), at every tuned token count and with every caller-side
      choice the build's replay makes for them (bias, gate/up layout,
      ``num_local_tokens``);
    - the calls of the lookup's caller that no tuned row serves, at every
      token count a lookup keys on (``moe.default_caller_jobs``). ``act_type``
      (its ``ActivationType``) names the caller, and so do its ``GateMode``,
      where no row of the shape is tuned for that weight layout, and the
      pads it passes (``moe.replay_cells``).

    Not the table's other shapes: by default the runtime reads the merged
    table of every model. A shape with no FlyDSL row for the device has no
    replay: its launches build what they miss, as do those of a caller the
    replay does not make (one that passes an expert mask). Nothing here
    raises into the lookup."""
    if any(os.environ.get(name, "").strip() == "0" for name in _SWITCHES):
        return
    cells = {
        "model_dim": model_dim,
        "inter_dim": inter_dim,
        "expert": expert,
        "topk": topk,
        "dtype": dtype,
        "q_dtype_w": q_dtype_w,
        "q_type": q_type,
        "use_g1u1": use_g1u1,
        "doweight_stage1": doweight_stage1,
    }
    try:
        from aiter.aot.flydsl import moe

        from . import aot_warm_up

        # As the replay compares them, so that one shape has one key however
        # a lookup spells it (1 or True, torch.bfloat16 or "bfloat16").
        cells = {
            name: moe._SHAPE_CELLS[name](value)
            for name, value in cells.items()
            if value is not None
        }
        # These name the caller, and select no row (``moe._CALLER_CELLS``).
        if getattr(act_type, "name", None):
            cells["act_type"] = act_type.name
        if gate_mode is not None:
            cells["gate_mode"] = getattr(gate_mode, "value", gate_mode)
        cells.update(hidden_pad=hidden_pad, intermediate_pad=intermediate_pad)
    except Exception as error:  # noqa: BLE001  no FlyDSL here (Windows, ...)
        logger.debug(f"FlyDSL AOT warm-up of tuned MoE shapes is off: {error}")
        return
    aot_warm_up.settle_lookup(
        "aiter.aot.flydsl.moe", tuned_file, gfx, cu_num, cells, _has_jobs
    )


@functools.lru_cache(maxsize=8)
def _table_rows(tuned_file: str) -> tuple:
    """A job of each row of the table a replay has jobs for; read once, as
    the lookups read their tables."""
    from aiter.aot.flydsl import moe

    jobs = moe.parse_csv(tuned_file, edges=False)
    return tuple(job for job in jobs if job["primary"])


def _has_jobs(tuned_file: str, arch: str, cu_num: int, cells: dict) -> dict:
    """The cells to replay the shape by (``--arch``, ``--cu-num``, ``--only``;
    ``moe.replay_cells``) if its replay has a job, else none: no process is
    started to build nothing."""
    from aiter.aot.flydsl import moe

    if not os.path.isfile(tuned_file):
        return {}
    jobs = moe.arch_jobs(_table_rows(tuned_file), arch, cu_num, cells)
    return moe.replay_cells(jobs, cells) if jobs else {}
