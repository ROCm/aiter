# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The warm-up of the shape a tuned fused-MoE lookup asks for."""

import os

from aiter import logger

# (tuned_file, gfx, cu_num, cells) whose warm-up is settled for this process.
_SETTLED: set = set()
# Tuned files whose warm-up raised: each is reported once.
_ERRORS: set = set()
_FLAGS = ("use_g1u1", "doweight_stage1")


def warm_up_tuned_shape(tuned_file, gfx=None, cu_num=None, **cells) -> None:
    """With ``AITER_FLYDSL_AOT_WARM_UP=1``, build the FlyDSL AOT entries of
    the shape a tuned fused-MoE lookup asks for, the first time this process
    looks it up (``aiter.ops.flydsl.aot_warm_up``): the rows of ``tuned_file``
    with ``cells`` (``aiter.aot.flydsl.moe._SHAPE_CELLS``: ``model_dim``,
    ``inter_dim``, ``expert``, ``topk``, ...), at every tuned token count and
    with every caller-side choice the build's replay makes for them (bias,
    gate/up layout, ``num_local_tokens``), for the current GPU. Not the
    table's other shapes: by default the runtime reads the merged table of
    every model. ``gfx`` and ``cu_num`` are what the lookup reads rows for: a
    lookup for another device than the current GPU warms nothing up, as the
    entries of a device are filed under its own arch and CU count.
    ``tuned_file`` is the table's path, or a function that names it: naming
    a table of the runtime merges its per-model files, which a lookup that
    warms nothing up must not do on that account.

    A shape with no FlyDSL row for the device has no replay: its launches
    build what they miss. The lookups call this at every token count, so a
    settled shape returns at once, and a thread that meets a shape being
    warmed up waits for it; nothing here raises into a lookup."""
    if os.environ.get("AITER_FLYDSL_AOT_WARM_UP", "").strip() != "1":
        return
    if callable(tuned_file):
        try:
            tuned_file = tuned_file()
        except Exception:  # noqa: BLE001  the lookup reports its own table
            return
    # Flags as the replay compares them: a lookup that passes 1 for True asks
    # for the same shape.
    cells = {
        name: str(
            bool(value) if isinstance(value, (bool, int)) and name in _FLAGS else value
        )
        for name, value in cells.items()
    }
    shape = (tuned_file, gfx, cu_num, tuple(sorted(cells.items())))
    if shape in _SETTLED:
        return
    try:
        from flydsl.utils import env as fly_env

        from aiter.jit.utils.build_targets import base_gfx_arch

        from . import aot_warm_up
        from .aot_cache import _cu_num, _target_arch

        # Off for now (a prebuild, a tuner): nothing to read the table for.
        if not aot_warm_up.enabled() or fly_env.compile.compile_only:
            return
        arch, cu = _target_arch(), _cu_num()
        if (
            (gfx is not None and base_gfx_arch(gfx) != base_gfx_arch(arch))
            or (cu_num is not None and int(cu_num) != cu)
            or not os.path.isfile(tuned_file)
            or not _has_jobs(tuned_file, arch, cu, cells)
        ):
            settled = True
        else:
            outcome = aot_warm_up.warm_up_shape(
                "aiter.aot.flydsl.moe", tuned_file, **cells
            )
            # None under COMPILE_ONLY, and off for now (a tuner turns the
            # builds off after aiter is imported): a later lookup asks again.
            settled = outcome is not None and outcome != aot_warm_up.OFF
    except Exception as error:  # noqa: BLE001  a lookup goes on without it
        if tuned_file not in _ERRORS:
            _ERRORS.add(tuned_file)
            logger.warning(
                f"FlyDSL AOT warm-up of the shapes of {tuned_file} skipped: "
                f"{type(error).__name__}: {error}"
            )
        settled = True
    if settled:
        _SETTLED.add(shape)


def _has_jobs(tuned_file: str, arch: str, cu_num: int, cells: dict) -> bool:
    """Whether a replay of the shape has a job for the device, as the
    replay's ``--arch``, ``--cu-num`` and ``--only`` select them. A shape
    tuned for another device, or one whose rows are all of other backends,
    would only make the lookup wait for a replay that builds nothing."""
    from aiter.aot.flydsl import moe

    only = tuple(f"{name}={value}" for name, value in cells.items())
    jobs = moe.parse_csv(tuned_file, edges=False)
    return bool(moe.arch_jobs(jobs, arch, cu_num, only))


def warm_up_lookup_keys(tuned_file, keys: tuple) -> None:
    """:func:`warm_up_tuned_shape` for a lookup with the key
    ``get_2stage_cfgs`` looks a two-stage table up by: ``(gfx, cu_num, token,
    model_dim, inter_dim, expert, topk, activation, dtype, q_dtype_a,
    q_dtype_w, q_type, use_g1u1, doweight_stage1, ...)``."""
    warm_up_tuned_shape(
        tuned_file,
        keys[0],
        keys[1],
        model_dim=keys[3],
        inter_dim=keys[4],
        expert=keys[5],
        topk=keys[6],
        dtype=keys[8],
        q_dtype_w=keys[10],
        q_type=keys[11],
        use_g1u1=keys[12],
        doweight_stage1=keys[13],
    )
