# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Run MoE dispatch as if on a given GPU arch, in a process that has no GPU.

`prepare_process()` must run before torch or aiter is imported: it hides the GPUs and
removes environment variables that change dispatch, so results depend only on the code
and the tuned tables (the shipped ones, or those it is given).

`simulated_arch(name)` then patches, for the duration of the block:
- the chip-info functions (`get_gfx`, `get_gfx_runtime`, `get_cu_num`) in every loaded
  module that bound them by name;
- `aiter.dtypes.fp8` and the import-time copies of it in `fused_moe_1stage_dict` and
  the mega_moe recipe's `_DISPATCH_WIRE_SPECS`;
- hardware probes that ask the compiled kernels about the real GPU (`PROBE_STUBS`);
- `FLYDSL_GPU_ARCH`, the arch FlyDSL reads itself (with the GPUs hidden, it may raise
  without it).

Probe stubs are a documented approximation: they answer from the shape alone, so a
snapshot records dispatch logic, not the contents of each arch's kernel tables.

NOTE: part of the aiter.moev2 migration (under active development, not graduated).
Please coordinate changes with the moev2 owners (@qli88). See aiter/moev2/README.md.

Golden snapshots: after an intended change to legacy MoE dispatch, run
`python tests/moe_dispatch/snapshot.py --update` and paste the changes it prints into
the PR.
"""

import contextlib
import dataclasses
import os
import sys

ARCHS = {
    # name: (gfx, cu_num)
    "gfx942": ("gfx942", 304),
    "gfx942_cu80": ("gfx942", 80),
    "gfx950": ("gfx950", 256),
    "gfx1201": ("gfx1201", 32),
}
# Archs `simulated_arch` takes that the dispatch snapshot does not cover: their MoE
# branches run before `get_2stage_cfgs` (the grouped gfx1250 kernel), so the tests
# compare whole calls instead (tests/test_moev2_grouped_gfx1250.py), and the
# differential checks, against live legacy records, only the keys their calls reach
# past those branches (`keys.call_only_keys`).
CALL_ONLY_ARCHS = {
    "gfx1250": ("gfx1250", 256),
}
# Archs only shipped tuned rows name (MI300A, gfx950 with 128 CUs): `convert_tables.py`
# converts their rows, and the dispatch snapshot does not cover them.
TABLE_ONLY_ARCHS = {
    "gfx942_cu228": ("gfx942", 228),
    "gfx950_cu128": ("gfx950", 128),
}

_KEEP_ENV = {
    "AITER_ROOT_DIR",
    "AITER_JIT_DIR",
    "AITER_ROCM_ARCH",
    "AITER_REBUILD",
}
_EXTRA_SCRUB_ENV = {"GPU_ARCHS", "GPTOSS_SWIGLU_MXFP4_BF16_BOUND"}

_CHIP_FUNCS = ("get_gfx", "get_gfx_runtime", "get_cu_num")


def prepare_process(legacy_tables=None, v2_tables=None, env=(), v2_limit_table=None):
    """Hide GPUs and drop dispatch-affecting env vars. Call before importing torch.

    `legacy_tables` (`{"fmoe": path, "fhmoe": path, "swiglu_limit": path}`, each
    optional) gives legacy dispatch these CSVs instead of the shipped tables
    (`use_legacy_tables`, which imports aiter), `v2_tables` (paths) v2 dispatch these
    instead of its shipped tables (`AITER_MOEV2_TUNED_TABLE`, mode replace), and
    `v2_limit_table` (a path) v2 dispatch this converted swiglu_limit table instead of
    its shipped ones (`use_v2_limit_table`): the snapshot freezes its inputs this way.
    `env` (`NAME=VALUE` items) is set after the variables are dropped and before aiter
    is imported.
    """
    if "torch" in sys.modules:
        raise RuntimeError("prepare_process() must run before torch is imported")
    for name in list(os.environ):
        if (name.startswith("AITER_") and name not in _KEEP_ENV) or (
            name in _EXTRA_SCRUB_ENV
        ):
            del os.environ[name]
    os.environ["HIP_VISIBLE_DEVICES"] = ""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["ROCR_VISIBLE_DEVICES"] = "-1"
    os.environ["AITER_LOG_LEVEL"] = "ERROR"
    for item in env:
        name, _, value = item.partition("=")
        os.environ[name] = value
    if v2_tables is not None:
        os.environ["AITER_MOEV2_TUNED_TABLE"] = os.pathsep.join(map(str, v2_tables))
        os.environ["AITER_MOEV2_TUNED_TABLE_MODE"] = "replace"
    if legacy_tables:
        use_legacy_tables(legacy_tables)
    if v2_limit_table is not None:
        use_v2_limit_table(v2_limit_table)


_LEGACY_TABLE_FILES = {
    "fmoe": "AITER_CONFIG_FMOE_FILE",
    "fhmoe": "AITER_CONFIG_FHMOE_FILE",
    "swiglu_limit": "AITER_CONFIG_FMOE_SWIGLU_LIMIT_FILE",
}


def use_legacy_tables(tables):
    """Make legacy dispatch in this process read `tables` (`{"fmoe": path, "fhmoe":
    path, "swiglu_limit": path}`), as with AITER_CONFIG_FMOE, AITER_CONFIG_FHMOE and
    AITER_CONFIG_FMOE_SWIGLU_LIMIT naming them, without setting those (while they are
    set, v2 refuses the calls that read them)."""
    from aiter.jit import core

    for name, path in tables.items():
        setattr(
            core.AITER_CONFIG,
            _LEGACY_TABLE_FILES[name],
            property(lambda self, path=str(path): path),
        )


def use_v2_limit_table(path):
    """Make v2 dispatch in this process read the swiglu_limit rows of the plan file
    `path` (a conversion of a legacy swiglu_limit table) instead of its shipped
    converted copies. v2 reads that table whatever AITER_MOEV2_TUNED_TABLE names, so
    the snapshot gives it its frozen copy this way."""
    import functools
    import hashlib
    import pathlib

    from aiter.moev2.dispatch import tuned_table

    @functools.cache
    def frozen():
        data = pathlib.Path(path).read_bytes()
        tables = tuned_table._tagged_tables(data.decode(), str(path))
        return tables, hashlib.sha256(data).hexdigest()

    tuned_table._shipped_limit = frozen


def _probe_fmoe_fp8_blockscale_g1u1_has_kernel(
    activation, xquant, block_size_M, inter_dim, model_dim, *args, **kwargs
):
    # The real probe also needs an ASM kernel for the running arch that fits the tile.
    return int(inter_dim % 128 == 0)


PROBE_STUBS = {
    "fmoe_fp8_blockscale_g1u1_has_kernel": _probe_fmoe_fp8_blockscale_g1u1_has_kernel,
}


def _fp8_for(gfx):
    from aiter.utility import dtypes

    return dtypes.defaultDtypes[gfx]["fp8"]


def clear_dispatch_caches():
    """Clear every dispatch cache, legacy and v2 (their keys do not include the arch)."""
    import aiter.fhmoe
    import aiter.fused_moe
    from aiter.moev2.dispatch import tuned

    for module in (aiter.fused_moe, aiter.fhmoe):
        for value in vars(module).values():
            clear = getattr(value, "cache_clear", None)
            if callable(clear):
                clear()
    tuned.clear_cache()


def _bound(module, func):
    # Lazy modules may raise anything from __getattr__; they are not ours.
    try:
        return getattr(module, func, None)
    except Exception:  # noqa: BLE001
        return None


def _chip_bindings(module, funcs):
    """(bound_as, key) of each `_CHIP_FUNCS` name `module` binds to `funcs[key]`: a
    module may import one under another's name (`get_gfx_runtime as get_gfx`)."""
    for name in _CHIP_FUNCS:
        bound = _bound(module, name)
        for key, func in funcs.items():
            if bound is func:
                yield name, key


def _unbind_fakes(fakes, originals):
    """Point modules still bound to `fakes` back at `originals`."""
    for module in list(sys.modules.values()):
        for bound_as, key in list(_chip_bindings(module, fakes)):
            setattr(module, bound_as, originals[key])


@contextlib.contextmanager
def _patched(obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


@contextlib.contextmanager
def _env(name, value):
    old = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if old is None:
            del os.environ[name]
        else:
            os.environ[name] = old


@contextlib.contextmanager
def simulated_arch(name):
    import torch

    import aiter
    import aiter.fhmoe as _fhmoe  # noqa: F401 - preload before scanning bindings
    import aiter.fused_moe as fm
    from aiter.jit.utils import chip_info
    from aiter.moev2 import paths
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import recipe as _mega_recipe
    from aiter.utility import dtypes

    # Built-in paths bind chip-info helpers at import time. Load them before the module
    # scan so every alias is patched for this context and restored when it exits.
    paths.registered()
    gfx, cu_num = {**ARCHS, **CALL_ONLY_ARCHS, **TABLE_ONLY_ARCHS}[name]
    fakes = {
        "get_gfx": lambda: gfx,
        "get_gfx_runtime": lambda: gfx,
        "get_cu_num": lambda: cu_num,
    }
    originals = {f: getattr(chip_info, f) for f in _CHIP_FUNCS}
    arch_fp8 = _fp8_for(gfx)
    import_fp8 = dtypes.fp8
    one_stage = {
        arch: {
            tuple(arch_fp8 if el is import_fp8 else el for el in key): api
            for key, api in table.items()
        }
        for arch, table in fm.fused_moe_1stage_dict.items()
    }
    # The mega_moe recipe freezes the host's fp8 flavor into its dispatch-wire specs
    # at import, one more import-time copy of `dtypes.fp8` to re-point at the
    # simulated arch's flavor (a gfx942 host would otherwise dispatch e4m3fnuz
    # over a wire gfx1250 does not have). Only a real e4m3 encoding is re-pointed:
    # with no GPU the import-time flavor is the uint8 fallback, which the fp4 wire's
    # recv_dtype also uses, and the no-GPU snapshot has always frozen it that way.
    e4m3 = (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
    mega_wires = {
        wire: dataclasses.replace(
            spec,
            **{
                field: arch_fp8
                for field in ("mori_dtype", "quant_dtype", "recv_dtype")
                if import_fp8 in e4m3 and getattr(spec, field) is import_fp8
            },
        )
        for wire, spec in _mega_recipe._DISPATCH_WIRE_SPECS.items()
    }

    with contextlib.ExitStack() as stack:
        for module in list(sys.modules.values()):
            for bound_as, key in list(_chip_bindings(module, originals)):
                stack.enter_context(_patched(module, bound_as, fakes[key]))
        stack.enter_context(_patched(dtypes, "fp8", arch_fp8))
        stack.enter_context(_patched(fm, "fused_moe_1stage_dict", one_stage))
        stack.enter_context(_patched(_mega_recipe, "_DISPATCH_WIRE_SPECS", mega_wires))
        for probe, stub in PROBE_STUBS.items():
            stack.enter_context(_patched(aiter, probe, stub))
        stack.enter_context(_env("FLYDSL_GPU_ARCH", gfx))
        # The simulated arch is not the device the call is on: keep the FlyDSL
        # warm-ups (a call replay, or gfx1250 MegaMoE's compile at construction)
        # out of simulated dispatch, whose kernels are never launched for it.
        stack.enter_context(_env("AITER_FLYDSL_AOT_WARM_UP_SHAPES", "0"))
        clear_dispatch_caches()
        try:
            yield gfx, cu_num
        finally:
            clear_dispatch_caches()
            # Modules first imported inside the block (kernel modules load at launch) bound
            # these fakes; the scan above never saw them, and later contexts would skip them.
            _unbind_fakes(fakes, originals)
