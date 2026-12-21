# SPDX-License-Identifier: MIT

r"""Sweep RDNA FlyDSL MXFP4 W4A16 configs for a list of M values at fixed N and K.

    python -m op_tests.tuners.tune_mxfp4_w4a16 --m 1-5 --n 34816 --k 5120 \
        --csv quark-gate-up-trials.csv

The default exhaustive search crosses the launch knobs with one M wave
group. Tile M/N and stage K use 16, 32, 64, and 128. Traversal covers widths
up to eight M block rows. Use --space to replace any axis (for
example, --space stage_k=16-256:16). CPU workers build a batch of configs
before one GPU worker benchmarks them in search order. Use --max-trials
to limit an invocation and reuse --csv to resume. Use --slow-cutoff to screen
slow configs after the first timing batch and --trial-timeout to bound builds
and benchmarks. Use --search pruned to measure shipped and nearby schedules, then probe
K staging, split-K and A placement one axis at a time. Refine LDS layout,
cache modifiers and traversal on the fastest verified candidates.
Use --space to probe other layouts and schedules. --continue-from imports
a CSV from the same kernel revision into a different output file. Start a
fresh CSV and selector JSON for the word-major kernel. Progress
requires tqdm in the tuning environment. --output accepts a selector JSON
path named GEMM-MXFP4-W4A16-N=<N>-K=<K>.json.
"""

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import signal
import statistics
from contextlib import closing, nullcontext
from dataclasses import asdict, fields, replace
from itertools import islice, product
from multiprocessing import get_context
from multiprocessing.connection import wait
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic

import flydsl
import torch
from flydsl import expr as fx
from flydsl.compiler.diagnostics import DSLCompileError
from flydsl.compiler.external_llvm import ExternalLLVMError
from tqdm import tqdm

from aiter.jit.utils.chip_info import get_cu_num_device, get_gfx_runtime_for_device
from aiter.ops.flydsl import gemm_mxfp4_w4a16 as gemm
from aiter.ops.flydsl import gemm_mxfp4_w4a16_config as config_module
from aiter.ops.flydsl.gemm_mxfp4_w4a16_config import (
    B_LDS_MODES,
    MAX_LDS_BYTES,
    SUPPORTED_ARCHS,
    MXFP4W4A16Config,
    validate_config,
)
from aiter.ops.flydsl.kernels.gemm.mxfp4_w4a16.rdna3 import mxfp4_w4a16 as kernel
from aiter.ops.flydsl import gemm_mxfp4_w4a16_search as search
from aiter.ops.flydsl.kernels.gemm.mxfp4_w4a16.rdna3 import (
    common, compact_partials, pipeline, repacked, scale_reuse4_repacked,
)
from aiter.ops.flydsl.kernels.tensor_shim import _compile_and_run

_GEOMETRY = {
    "group_tile_m": (16, 32, 64, 128),
    "group_tile_n": (16, 32, 64, 128),
    "stage_k": (16, 32, 64, 128),
    "waves_per_group_m": (1, 2, 4, 8),
    "waves_per_group_n": (1, 2, 4, 8),
    "wave_groups_m": (1, 2, 4),
    "wave_groups_n": (1, 2, 4),
    "left_in_registers": (True, False),
    "right_in_registers": (False, True),
    "b_lds_mode": B_LDS_MODES,
    "lds_buffers": (1,),
}
_EXHAUSTIVE_GEOMETRY = _GEOMETRY | {"wave_groups_m": (1,)}
_SCHEDULE = {
    "split_k": (1, 2, 4),
    "k_unroll": (1, 2, 4, 8, 16),
    # RDNA3.5 ISA §4.1.1. Use SLC for GL2 streaming and test DLC's MALL
    # no-allocate hint on the larger B stream. Inputs are read-only, so the
    # default sweep leaves GLC clear to permit first-level cache hits.
    "left_cache_modifier": (0, 2),
    "right_cache_modifier": (0, 2, 4, 6),
}
_TRAVERSAL = "traversal_group_m"
_MAX_TRAVERSAL = 8
_WAVE_PAIRS = {(1, 1), (1, 2), (1, 4), (2, 1), (2, 2), (4, 1)}
_LEFT_CACHE = "left_cache_modifier"
_RIGHT_CACHE = "right_cache_modifier"
_GATE_UP_NK = (34816, 5120)
_GATE_UP_PROFILES = {
    16: {
        "group_tile_n": (64, 128, 256),
        "stage_k": (16, 32),
        "split_k": (1, 2),
    },
    32: {
        "group_tile_n": (64, 128, 256),
        "stage_k": (16, 32),
        "split_k": (1,),
        "left_in_registers": (True,),
        "waves_per_group_m": (1,),
    },
    64: {
        "group_tile_n": (64, 128, 256),
        "split_k": (1, 2),
        "waves_per_group_m": (1, 2),
        "k_unroll": (1, 2, 4),
    },
    128: {
        "group_tile_n": (64, 128),
        "split_k": (1,),
        "waves_per_group_m": (1, 2),
        "wave_groups_n": (1,),
    },
    256: {
        "group_tile_n": (64, 128, 256),
        "split_k": (1, 2),
        "k_unroll": (1, 2, 4),
        "left_in_registers": (False,),
        "wave_groups_m": (1,),
        "wave_groups_n": (1,),
    },
}
_MLP_DOWN_NK = (5120, 17408)
_MLP_DOWN_SMALL_M = (1, 2, 4, 8, 16)
_MLP_DOWN_COMMON = {
    "group_tile_n": (32, 64, 128),
    "waves_per_group_m": (1,),
    "k_unroll": (1, 2, 4),
}
_MLP_DOWN_PROFILES = {
    16: _MLP_DOWN_COMMON | {"stage_k": (32, 64), "split_k": (2, 4)},
    32: _MLP_DOWN_COMMON | {"split_k": (2, 4)},
    64: _MLP_DOWN_COMMON,
    # Focus N widths and schedules for the default MLP-down pass.
    128: {
        "group_tile_n": (32, 64, 128),
        "k_unroll": (1, 2, 4),
    },
}
_CONFIG_TYPES = {f.name: f.type for f in fields(MXFP4W4A16Config)}
_CONFIG_FIELDS = list(_CONFIG_TYPES)
_RESULT_FIELDS = ["status", "median_us", "detail"]
_TRIAL_STATUSES = (
    "ok",
    "compile_error",
    "invalid",
    "incorrect",
    "out_of_memory",
    "screened_slow",
    "timed_out",
)


def _integers(text):
    """Parse comma-separated integers and inclusive ranges with optional steps."""
    values = []
    for item in text.split(","):
        first, dash, last = item.strip().partition("-")
        bound, colon, step_text = last.partition(":")
        start = int(first)
        stop = int(bound) if dash else start
        step = int(step_text) if colon else 1
        if start < 0 or stop < start or step <= 0:
            raise ValueError(f"Invalid integer range {item!r}")
        values.extend(range(start, stop + 1, step))
    return tuple(dict.fromkeys(values))


def _parse_space(overrides):
    axes = {}
    for override in overrides:
        name, sep, text = override.partition("=")
        if not sep or name not in _CONFIG_FIELDS or name in axes:
            raise ValueError(f"Expected a unique CONFIG_FIELD=VALUES, got {override!r}")
        kind = _CONFIG_TYPES[name]
        if kind is str:
            values = tuple(dict.fromkeys(value.strip() for value in text.split(",")))
        else:
            values = _integers(text)
        if kind is bool:
            if any(value not in (0, 1) for value in values):
                raise ValueError(f"{name} takes 0 or 1")
            values = tuple(bool(value) for value in values)
        elif name in ("group_tile_m", "group_tile_n", "stage_k"):
            if any(value < 16 or value % 16 for value in values):
                raise ValueError(f"{name} requires positive multiples of 16")
        elif name == _TRAVERSAL:
            if 0 in values:
                raise ValueError(f"{name} must be positive")
        elif name in ("left_cache_modifier", "right_cache_modifier"):
            if any(value not in range(8) for value in values):
                raise ValueError(f"{name} requires a three-bit gfx11 modifier")
        elif name == "lds_buffers":
            if any(value not in (1, 2) for value in values):
                raise ValueError("lds_buffers takes 1 or 2")
        elif any(value not in (_GEOMETRY | _SCHEDULE)[name] for value in values):
            raise ValueError(f"Unsupported values for {name}: {values}")
        axes[name] = values
    return axes


def _traversal_widths(shape, config, override=None):
    if override is not None:
        return override
    m, n, _ = shape
    if n <= config.group_tile_n * config.wave_groups_n:
        return range(1, 2)
    blocks_m = _ceildiv(m, config.group_tile_m * config.wave_groups_m)
    return range(1, min(_MAX_TRAVERSAL, blocks_m) + 1)


def _legal_geometries(shape, geometry, traversal):
    for values in product(*geometry.values()):
        config = MXFP4W4A16Config(**dict(zip(geometry, values)))
        try:
            validate_config(config, shape)
        except ValueError:
            continue
        yield config, _traversal_widths(shape, config, traversal)


def _configs(geometries, schedule):
    for config, widths in geometries:
        for width, *knobs in product(widths, *schedule.values()):
            yield replace(config, traversal_group_m=width, **dict(zip(schedule, knobs)))


def _ceildiv(value, divisor):
    return (value + divisor - 1) // divisor


def _pruned_strategies(shape, axes):
    m, n, k = shape
    gate_up = (n, k) == _GATE_UP_NK
    small_gate_up = gate_up and m <= 8
    mlp_down = (n, k) == _MLP_DOWN_NK
    small_mlp_down = mlp_down and m in _MLP_DOWN_SMALL_M
    profile = _GATE_UP_PROFILES.get(min(m, 256), {}) if gate_up else {}
    if mlp_down and (m != 128 or not axes):
        profile = _MLP_DOWN_PROFILES.get(16 if small_mlp_down else m, {})
        if m == 8:
            profile = profile | {"group_tile_n": (32, 64, 128, 256)}
    waves = {(1, 4), (2, 2)} if gate_up and m >= 256 else _WAVE_PAIRS
    geometry = _GEOMETRY | {
        "group_tile_n": (32, 64, 128, 256) if small_gate_up else (16, 32, 64, 128, 256),
        "stage_k": (16, 32, 64),
        "waves_per_group_m": (1, 2, 4),
        "waves_per_group_n": (1, 2, 4),
        "wave_groups_m": axes.get("wave_groups_m", (1,)),
        "right_in_registers": axes.get("right_in_registers", (False,)),
        "b_lds_mode": axes.get("b_lds_mode", ("padding",))[:1],
    }
    geometry.update(
        {name: values for name, values in profile.items() if name in geometry}
    )
    if "waves_per_group_m" not in axes:
        geometry["waves_per_group_m"] = (1,)
    for field, extent in zip(("group_tile_m", "group_tile_n", "stage_k"), shape):
        cap = max(16, 1 << (extent - 1).bit_length())
        geometry[field] = tuple(tile for tile in geometry[field] if tile <= cap)
    if "group_tile_m" not in axes:
        tile_m = geometry["group_tile_m"][-1]
        geometry["group_tile_m"] = (
            (tile_m, tile_m // 2) if m == 128 and not gate_up else (tile_m,)
        )
    for field, values in geometry.items():
        if field in axes:
            geometry[field] = tuple(value for value in values if value in axes[field])

    left = axes.get(_LEFT_CACHE, (0, 2))
    right = axes.get(_RIGHT_CACHE, (0, 2, 4))
    baseline_a = 0 if 0 in left else left[0]
    baseline_b = tuple(
        v for v in ((0,) if small_gate_up or small_mlp_down else (0, 2)) if v in right
    )
    default_unroll = profile.get("k_unroll", (1, 2, 4, 8))
    unroll = [v for v in default_unroll if v in axes.get("k_unroll", default_unroll)]
    deep_stage_unroll = unroll if "k_unroll" in axes else [v for v in unroll if v <= 2]
    default_splits = profile.get("split_k", _SCHEDULE["split_k"])
    splits = [v for v in axes.get("split_k", default_splits) if v in default_splits]
    widths = axes.get(_TRAVERSAL, (1,))
    for config, _ in _legal_geometries(shape, geometry, None):
        # Keep probes at alternate widths to catch ranking changes as M grows.
        width_probe = gate_up and m >= 1024 and config.group_tile_n != 128
        large_core = gate_up and m >= 2048 and config.group_tile_n == 128
        # Only this width-256 layout came within 5% of a completed MLP-down winner.
        wide_mlp_probe = small_mlp_down and config.group_tile_n == 256
        if wide_mlp_probe and (
            config.waves_per_group_n != 4
            or config.wave_groups_n != 1
            or config.stage_k != 32
            or not config.left_in_registers
        ):
            continue
        if width_probe and config.stage_k == 16:
            continue
        if (
            (config.waves_per_group_m, config.waves_per_group_n) not in waves
            or (config.wave_groups_m, config.wave_groups_n) not in _WAVE_PAIRS
            or config.wave_groups_m > _ceildiv(m, config.group_tile_m)
            or config.wave_groups_n > _ceildiv(n, config.group_tile_n)
        ):
            continue
        stages = _ceildiv(k, config.stage_k)
        stage_unroll = deep_stage_unroll if config.stage_k == 64 else unroll
        for split in splits:
            if (width_probe and split != 1) or (wide_mlp_probe and split != 4):
                continue
            if large_core and split != 1 and config.stage_k != 64:
                continue
            slots = _ceildiv(stages, split)
            if (split - 1) * slots >= stages or (
                small_gate_up and config.group_tile_n == 32 and split == 4
            ):
                continue
            # Any unroll beyond these steps leaves only the unrolled tail.
            unrolls = [value for value in stage_unroll if value < slots]
            unrolls.extend([value for value in stage_unroll if value >= slots][:1])
            for width, unroll_k, cache_b in product(
                widths, unrolls, baseline_b or right[:1]
            ):
                schedule_probe = large_core and (split != 1 or config.stage_k == 16)
                if (width_probe or schedule_probe) and unroll_k != 1:
                    continue
                if wide_mlp_probe and unroll_k != 2:
                    continue
                yield replace(
                    config,
                    traversal_group_m=width,
                    split_k=split,
                    k_unroll=unroll_k,
                    left_cache_modifier=baseline_a,
                    right_cache_modifier=cache_b,
                )


def _cache_candidates(strategies, history, args):
    ranked = sorted(
        (config for config in strategies if history.get(config) is not None),
        key=history.__getitem__,
    )
    ranked = list(
        dict.fromkeys(replace(config, right_cache_modifier=0) for config in ranked)
    )
    leaders = {}
    for config in ranked:
        layouts = (
            ("tile_n", config.group_tile_n),
            ("tile_m", config.group_tile_m),
            ("waves", config.waves_per_group_m, config.waves_per_group_n),
            ("groups", config.wave_groups_m, config.wave_groups_n),
            ("split", config.split_k),
            ("traversal", config.traversal_group_m),
            ("lds", config.b_lds_mode),
        )
        for layout in layouts:
            leaders.setdefault(layout, config)
    finalists = list(
        islice(dict.fromkeys((*leaders.values(), *ranked)), args.cache_finalists)
    )
    left = args.axes.get(_LEFT_CACHE, (0, 2))
    right = args.axes.get(_RIGHT_CACHE, (0, 2, 4))
    modes = args.axes.get("b_lds_mode", B_LDS_MODES)
    cache = []
    for config, mode in product(finalists, modes):
        layout = replace(config, b_lds_mode=mode)
        if layout.lds_bytes <= MAX_LDS_BYTES:
            cache.extend(
                replace(layout, left_cache_modifier=a, right_cache_modifier=b)
                for a, b in product(left, right)
                if not layout.right_cache_hot_stages or b == 4
            )
    return list(dict.fromkeys(cache))


def _pruned_phases(shape, history, args, identity):
    # Previous broad pruned grid, retained for comparison.
    # strategies = list(_pruned_strategies(shape, args.axes))
    # if not {"group_tile_n", "wave_groups_n"} & args.axes.keys():
    #     # Preserve the base grid if the shape admits no layout in the N band.
    #     strategies = [
    #         config
    #         for config in strategies
    #         if config.group_tile_n >= 32
    #         and 64 <= config.group_tile_n * config.wave_groups_n <= 256
    #     ] or strategies
    # if "left_in_registers" not in args.axes:
    #     strategies = [
    #         config
    #         for config in strategies
    #         if not (
    #             (config.left_in_registers and config.group_tile_m >= 128)
    #             or (
    #                 not config.left_in_registers
    #                 and config.group_tile_m <= 32
    #                 and config.stage_k > 32
    #             )
    #         )
    #     ] or strategies
    # incumbent = gemm.select_mxfp4_w4a16_config(
    #     identity["gfx"], *shape, int(identity["cu_count"])
    # )
    # if not args.axes and incumbent not in strategies:
    #     strategies.insert(0, incumbent)
    # if shape[0] >= 256 and shape[1:] == _GATE_UP_NK:
    #     # Get a measured baseline and try the wider layouts early at larger M.
    #     strategies.sort(
    #         key=lambda config: (
    #             config != incumbent,
    #             -config.group_tile_m,
    #             abs(config.group_tile_n - incumbent.group_tile_n),
    #         )
    #     )
    # elif shape == (128, *_MLP_DOWN_NK) and not args.axes:
    #     measured = (
    #         config for config, latency in history.items() if latency is not None
    #     )
    #     leader = min(measured, key=history.__getitem__, default=incumbent)
    #     strategies = list(dict.fromkeys((incumbent, leader, *strategies)))
    # deferred = []
    # if not args.axes:
    #     # Preserve incumbents outside the default M wave and traversal grid.
    #     deferred = [
    #         config
    #         for config in strategies
    #         if (
    #             config.traversal_group_m != 1
    #             or config.waves_per_group_m != 1
    #             or config.wave_groups_m != 1
    #         )
    #     ]
    # if deferred:
    #     strategies = [config for config in strategies if config not in deferred]

    m, n, k = shape
    arch = identity["gfx"]
    incumbent = gemm.select_mxfp4_w4a16_config(arch, *shape, int(identity["cu_count"]))
    shipped = config_module._read_tuned_configs(arch, n, k)
    nearby = sorted(shipped, key=lambda row: (abs(math.log2(row / m)), row))[:3]
    seeds = list(dict.fromkeys([incumbent, *(shipped[row] for row in nearby)]))
    proposed = list(seeds)
    for seed in seeds:
        if not args.axes:
            proposed.extend(search.traversal_candidates(shape, seed, int(identity["cu_count"])))
            shared = replace(seed, shared_b_scale_table=True)
            proposed.extend(search.cache_phase_candidates(shape, shared, exhaustive=True))
        proposed.extend(replace(seed, split_k=split) for split in (1, 2, 4))
        proposed.extend(replace(seed, stage_k=stage) for stage in (16, 32, 64))
        proposed.extend(replace(seed, left_in_registers=mode) for mode in (False, True))
    if args.axes:
        proposed = (
            replace(config, **dict(zip(args.axes, values)))
            for config, values in product(proposed, product(*args.axes.values()))
        )
    strategies = []
    for config in dict.fromkeys(proposed):
        if (config.split_k - 1) * _ceildiv(
            k, config.stage_k * config.split_k
        ) >= _ceildiv(k, config.stage_k):
            continue
        try:
            validate_config(config, shape)
        except ValueError:
            continue
        strategies.append(config)
    yield "strategy", len(strategies), strategies, _phase_summary(strategies, history)
    cache = _cache_candidates(strategies, history, args)
    if cache:
        yield "cache", len(cache), cache, _phase_summary(cache, history)

    if _TRAVERSAL not in args.axes:
        # Measure traversal on the winning LDS/cache schedules instead of
        # crossing every width with every cache modifier.
        measured = sorted(
            (
                cfg
                for cfg in dict.fromkeys((*strategies, *cache))
                if history.get(cfg) is not None
            ),
            key=history.__getitem__,
        )
        finalists = dict.fromkeys(replace(cfg, traversal_group_m=1) for cfg in measured)
        traversal = list(
            dict.fromkeys(
                replace(cfg, traversal_group_m=width)
                for cfg in islice(finalists, args.cache_finalists)
                for width in _traversal_widths(shape, cfg)
            )
        )
        if traversal:
            yield "traversal", len(traversal), traversal, _phase_summary(
                traversal, history
            )


def _phase_summary(configs, history):
    restored = [config for config in configs if config in history]
    measured = [
        (history[config], config) for config in restored if history[config] is not None
    ]
    return (
        len(restored),
        len(restored) - len(measured),
        min(measured, key=lambda item: item[0], default=None),
    )


def _identity(device, n, k, args):
    source = hashlib.sha256()
    for module in (gemm, kernel, repacked, common, compact_partials, pipeline, scale_reuse4_repacked, config_module, search):
        source.update(Path(module.__file__).read_bytes())
    return {
        "schema": "2",
        "gfx": get_gfx_runtime_for_device(device),
        "cu_count": str(get_cu_num_device(device.index)),
        "device": torch.cuda.get_device_name(device),
        "wgp_mode": os.getenv("GPU_ENABLE_WGP_MODE", "1"),
        "torch_version": str(torch.__version__),
        "hip_version": torch.version.hip,
        "flydsl_version": flydsl.__version__,
        "kernel_sha256": source.hexdigest(),
        "batches": str(args.batches),
        "replays": str(args.replays),
        "graph_gemms": str(args.graph_gemms),
        **(
            {"target_batch_ms": str(args.target_batch_ms)}
            if args.target_batch_ms
            else {}
        ),
        "n": str(n),
        "k": str(k),
    }


def _read_csv(
    handle, columns, identity, history, args, *, repair_tail=False, copy_to=None
):
    """Restore matching trials and optionally copy new rows into a checkpoint."""
    handle.seek(0)
    offset = 0
    line_number = 0
    loaded = 0
    while line := handle.readline():
        if not line.endswith("\n"):
            if repair_tail:
                handle.seek(offset)
                handle.truncate()
            break
        offset = handle.tell()
        line_number += 1
        try:
            values = next(csv.reader([line], strict=True))
            if line_number == 1:
                if values != columns:
                    raise ValueError(
                        "Incompatible MXFP4 tuning CSV. Use a fresh CSV for this kernel"
                    )
                continue
            if len(values) != len(columns):
                raise ValueError("Incorrect CSV column count")
            row = dict(zip(columns, values))
            if any(row[key] != value for key, value in identity.items()):
                continue
            m = int(row["m"])
            if m not in history:
                continue
            config = MXFP4W4A16Config(
                **{
                    name: (
                        {"True": True, "False": False}[row[name]]
                        if kind is bool
                        else kind(row[name])
                    )
                    for name, kind in _CONFIG_TYPES.items()
                }
            )
            status = row["status"]
            latency = float(row["median_us"]) if status == "ok" else None
            if status not in _TRIAL_STATUSES or (
                latency is not None and (not math.isfinite(latency) or latency <= 0)
            ):
                raise ValueError("Invalid trial result")
            if status == "screened_slow":
                screen = json.loads(row["detail"])
                if not (
                    args.slow_cutoff
                    and screen["space"] == args.screen_space
                    and screen["batch_us"] > args.slow_cutoff * screen["best_us"]
                ):
                    continue
            if status == "timed_out" and not (
                0 < args.trial_timeout <= json.loads(row["detail"])["timeout_seconds"]
            ):
                continue
            if config in history[m] and (
                copy_to is not None
                or (latency is None and history[m][config] is not None)
            ):
                continue
            if copy_to is not None:
                copy_to.writerow(row)
            history[m][config] = latency
            loaded += 1
        except (ValueError, TypeError, KeyError, csv.Error) as error:
            raise ValueError(
                f"Invalid tuning CSV {handle.name} line {line_number}: {error}"
            ) from error
    return line_number > 0, loaded


def _make_weights(n, k, device):
    rng = torch.Generator(device=device).manual_seed(2026)
    packed = torch.randint(
        256, (n, k // 2), device=device, dtype=torch.uint8, generator=rng
    )
    scales = torch.randint(
        121, 128, (n, (k + 31) // 32), device=device, dtype=torch.uint8, generator=rng
    )
    return packed, scales, gemm.prepare_gemm_mxfp4_w4a16_weight(packed, scales)


def _make_problem(shape, device, packed, scales):
    m, n, k = shape
    rng = torch.Generator(device=device).manual_seed(289)
    a = (torch.randn((m, k), device=device, generator=rng) * k**-0.5).bfloat16()
    expected = torch.empty((m, n), device=device, dtype=torch.bfloat16)
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=device)
    a_fp32 = a.float()
    # Decode a chunk at a time to bound the FP32 reference's memory use.
    for start in range(0, n, 256):
        words = packed[start : start + 256]
        codes = torch.stack((words & 15, words >> 4), dim=-1).reshape(-1, k)
        weights = levels[(codes & 7).long()]
        weights = torch.where(codes & 8 != 0, -weights, weights)
        scale = (scales[start : start + 256].float() - 127).exp2()
        weights *= scale.repeat_interleave(32, dim=1)[:, :k]
        expected[:, start : start + 256] = a_fp32 @ weights.T
    return a, torch.empty_like(expected), expected


def _measure(a, prepared, out, expected, config, args, best_us):
    def run():
        gemm.flydsl_gemm_mxfp4_w4a16(a, prepared, out=out, config=config)

    out.fill_(float("nan"))
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    if args.target_batch_ms:
        # Warm up and compile before estimating a repeat count. Keep the
        # same number of timing batches and both correctness checks.
        run()
        start.record()
        run()
        end.record()
        end.synchronize()
        call_ms = max(start.elapsed_time(end), 1e-6)
        call_budget = max(1, int(args.target_batch_ms / call_ms))
        graph_gemms = min(args.graph_gemms, call_budget)
        replays = min(args.replays, max(1, call_budget // graph_gemms))
        out.fill_(float("nan"))
    else:
        graph_gemms, replays = args.graph_gemms, args.replays
    run()
    torch.testing.assert_close(out, expected, rtol=0.016, atol=0.03125)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(graph_gemms):
            run()
    out.fill_(float("nan"))
    graph.replay()
    torch.testing.assert_close(out, expected, rtol=0.016, atol=0.03125)

    samples = []
    for batch in range(args.batches):
        start.record()
        for _ in range(replays):
            graph.replay()
        end.record()
        end.synchronize()
        latency = start.elapsed_time(end) * 1000 / (replays * graph_gemms)
        if not math.isfinite(latency) or latency <= 0:
            raise RuntimeError(f"Invalid measured latency: {latency}")
        if (
            batch == 0
            and args.batches > 1
            and args.slow_cutoff
            and best_us is not None
            and latency > args.slow_cutoff * best_us
        ):
            detail = json.dumps(
                {"batch_us": latency, "best_us": best_us, "space": args.screen_space}
            )
            return "screened_slow", None, detail
        samples.append(latency)
    return "ok", statistics.median(samples), ""


def _trial(shape, problem, prepared, config, args, best_us):
    a, out, expected = problem
    try:
        return _measure(a, prepared, out, expected, config, args, best_us)
    except (DSLCompileError, ExternalLLVMError) as error:
        return _failure("compile_error", error)
    except ValueError as error:
        return _failure("invalid", error)
    except AssertionError as error:
        return _failure("incorrect", error)
    except torch.OutOfMemoryError as error:
        return _failure("out_of_memory", error)
    finally:
        # Each config is used once per shape. Release its loaded code and IR
        # after the graph is done to bound memory during long sweeps.
        launch, _ = gemm._select_launch(
            shape, config, False, prepared.split_nibbles, False, fx.Stream(0), prepared.split_nibbles
        )
        getattr(launch, "_cf_by_specialization", {}).clear()
        _release_artifacts(launch)
        gemm._eager_workspace.cache_clear()


def _failure(status, error):
    return status, None, " ".join(str(error).split())[:500]


def _timeout(seconds, phase):
    return "timed_out", None, json.dumps({"timeout_seconds": seconds, "phase": phase})


def _release_artifacts(launch):
    launch._mem_cache.clear()
    launch._last_compiled = None
    launch.cache_manager = None


def _prebuild(shape, config):
    m, n, k = shape
    device = torch.device("meta")
    split_nibbles = k % kernel.MX_BLOCK_K == 0
    launch, launch_tail = gemm._select_launch(
        shape, config, False, split_nibbles, False, fx.Stream(0), split_nibbles
    )
    try:
        validate_config(config, shape)
        # Match the launch ABI of flydsl_gemm_mxfp4_w4a16 with metadata only.
        a = torch.empty((m, k), dtype=torch.bfloat16, device=device)
        packed = torch.empty(((k + 7) // 8, n, 4), dtype=torch.uint8, device=device)
        scales = torch.empty(((k + 31) // 32, n), dtype=torch.uint8, device=device)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        partials, counters = fx.Empty(), fx.Empty()
        if config.split_k > 1 and not config.split_k_in_workgroup:
            partials, counters = gemm._allocate_workspace(device, shape, config)
        _compile_and_run(
            launch,
            a,
            packed,
            scales,
            out,
            partials,
            counters,
            *shape,
            *config.kernel_args(),
            *launch_tail,
        )
    except (DSLCompileError, ExternalLLVMError) as error:
        return _failure("compile_error", error)
    except ValueError as error:
        return _failure("invalid", error)
    finally:
        _release_artifacts(launch)
    return None


def _build_worker(connection, arch):
    # Keep external compiler children in the watchdog's process group.
    os.setsid()
    os.environ.update(
        FLYDSL_GPU_ARCH=arch,
        FLYDSL_RUNTIME_ENABLE_CACHE="1",
        FLYDSL_RUNTIME_RUN_ONLY="0",
        COMPILE_ONLY="1",
    )
    with connection, torch.inference_mode():
        connection.send(None)
        while True:
            try:
                shape, config, cache_dir = connection.recv()
            except EOFError:
                return
            os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = cache_dir
            connection.send(_prebuild(shape, config))


def _trial_worker(connection, device, args, arch=None):
    os.setsid()
    if arch is not None:
        os.environ.update(FLYDSL_GPU_ARCH=arch, FLYDSL_RUNTIME_RUN_ONLY="1")
    with connection, torch.cuda.device(device), torch.inference_mode():
        weights = _make_weights(args.n, args.k, device)
        problem = None
        while True:
            try:
                # A running tuner can respawn a worker after this file changes.
                shape, config, best_us, *staged_cache = connection.recv()
            except EOFError:
                return
            if config is None:
                problem = _make_problem(shape, device, *weights[:2])
                torch.cuda.synchronize(device)
                connection.send(None)
            else:
                if staged_cache and staged_cache[0] is not None:
                    os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = staged_cache[0]
                connection.send(
                    _trial(shape, problem, weights[2], config, args, best_us)
                )


class _Worker:
    def __init__(self, target, *args):
        self.target = target
        self.args = args
        self.context = get_context("spawn")
        self.process = None
        self.connection = None

    def start(self):
        parent, child = self.context.Pipe()
        process = self.context.Process(target=self.target, args=(child, *self.args))
        try:
            process.start()
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        self.process, self.connection = process, parent

    def close(self, *, force=False):
        if self.process is None:
            return
        self.connection.close()
        if not force:
            self.process.join(timeout=2)
        if self.process.is_alive():
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                self.process.kill()
        self.process.join()
        self.process.close()
        self.process = self.connection = None

    def receive(self):
        try:
            return self.connection.recv()
        except EOFError as error:
            raise RuntimeError(
                f"{self.target.__name__} exited without a result"
            ) from error


class _BuildPool:
    """Build one bounded batch, replacing only a worker that times out."""

    def __init__(self, arch, args):
        self.workers = [
            _Worker(_build_worker, arch)
            for _ in range(min(args.build_workers, args.build_batch_size))
        ]
        self.timeout = args.trial_timeout

    def __enter__(self):
        self.staging = TemporaryDirectory(prefix="aiter-mxfp4-build-")
        return self

    def __exit__(self, exc_type, _exc, _traceback):
        try:
            for worker in self.workers:
                worker.close(force=exc_type is not None)
        finally:
            self.staging.cleanup()

    def build(self, shape, configs, cache_dir):
        results = [None] * len(configs)
        pending = iter(range(len(configs)))
        active = {}

        def submit(worker, index):
            starting = worker.process is None
            if starting:
                worker.start()
                deadline = monotonic() + 120
            else:
                worker.connection.send((shape, configs[index], cache_dir))
                deadline = monotonic() + (self.timeout or math.inf)
            active[worker.connection] = (worker, index, starting, deadline)

        for worker, index in zip(self.workers, pending):
            submit(worker, index)
        while active:
            deadline = min(job[3] for job in active.values())
            delay = max(0, deadline - monotonic()) if math.isfinite(deadline) else None
            ready = set(wait(active, timeout=delay))
            now = monotonic()
            for connection, (worker, index, starting, deadline) in list(active.items()):
                if connection in ready:
                    result = worker.receive()
                    if starting:
                        submit(worker, index)
                        continue
                elif now >= deadline:
                    if starting:
                        raise RuntimeError("A build worker timed out starting")
                    worker.close(force=True)
                    result = _timeout(self.timeout, "build")
                else:
                    continue
                del active[connection]
                results[index] = result
                next_index = next(pending, None)
                if next_index is not None:
                    submit(worker, next_index)
        return results


class _TimedTrials:
    """Keep GPU inputs in a worker that can be replaced after a trial timeout."""

    def __init__(self, device, args, arch=None):
        self.worker = _Worker(_trial_worker, device, args, arch)
        self.timeout = args.trial_timeout
        self.shape = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, _exc, _traceback):
        self.worker.close(force=exc_type is not None)

    def run(self, shape, config, best_us, cache_dir):
        if self.worker.process is None:
            self.worker.start()
        connection = self.worker.connection
        if self.shape != shape:
            connection.send((shape, None, None, None))
            if not connection.poll(max(120, self.timeout) if self.timeout else None):
                raise RuntimeError(
                    f"The tuning worker timed out preparing inputs for {shape}"
                )
            self.worker.receive()
            self.shape = shape

        connection.send((shape, config, best_us, cache_dir))
        if connection.poll(self.timeout or None):
            return self.worker.receive()
        self.worker.close(force=True)
        self.shape = None
        return _timeout(self.timeout, "benchmark" if cache_dir else "trial")


def _staged_configs(shape, configs, args, builders, progress):
    if builders is None:
        for config in configs:
            yield config, None, None
        return
    while batch := tuple(islice(configs, args.build_batch_size)):
        progress.set_postfix_str(f"building {len(batch):,} configs")
        with TemporaryDirectory(dir=builders.staging.name) as cache_dir:
            results = builders.build(shape, batch, cache_dir)
            for config, result in zip(batch, results):
                yield config, result, cache_dir


def _restore_summary(history, geometries, schedule):
    if not history:
        return 0, 0, None
    widths_by_geometry = {
        tuple(getattr(config, name) for name in _GEOMETRY): widths
        for config, widths in geometries
    }
    count = 0
    rejected = 0
    best = None
    for config, latency in history.items():
        widths = widths_by_geometry.get(
            tuple(getattr(config, name) for name in _GEOMETRY), ()
        )
        if config.traversal_group_m not in widths or any(
            getattr(config, name) not in values for name, values in schedule.items()
        ):
            continue
        count += 1
        rejected += latency is None
        if latency is not None and (best is None or latency < best[0]):
            best = (latency, config)
    return count, rejected, best


def _sweep(args, device, identity, writer, handle, history, worker, builders):
    winners = {}
    weights = None
    new_trials = 0
    failed = False
    pruned = args.search == "pruned"
    geometry = _EXHAUSTIVE_GEOMETRY | {
        key: args.axes[key] for key in _GEOMETRY.keys() & args.axes
    }
    schedule = _SCHEDULE | {key: args.axes[key] for key in _SCHEDULE.keys() & args.axes}
    schedules_per_width = math.prod(map(len, schedule.values()))

    def run_phase(label, total, candidates, summary, best):
        nonlocal weights, problem, new_trials
        restored, rejected, restored_best = summary
        if restored_best is not None and (best is None or restored_best[0] < best[0]):
            best = restored_best
        tested = 0
        screened = timed_out = 0
        last_error = ""
        remaining = None if args.max_trials is None else args.max_trials - new_trials
        configs = islice(
            (config for config in candidates if config not in history[m]),
            remaining,
        )
        with (
            tqdm(
                total=total,
                initial=restored,
                desc=f"M={m} N={args.n} K={args.k}{label}",
                unit="cfg",
                dynamic_ncols=True,
                postfix=f"resumed={restored:,}, slow=0, timeout=0",
            ) as progress,
            closing(
                _staged_configs(shape, configs, args, builders, progress)
            ) as trials,
        ):
            for config, build_failure, cache_dir in trials:
                best_us = best[0] if best is not None else None
                if build_failure is not None:
                    status, latency, detail = build_failure
                elif worker is not None:
                    status, latency, detail = worker.run(
                        shape, config, best_us, cache_dir
                    )
                else:
                    if weights is None:
                        weights = _make_weights(args.n, args.k, device)
                    if problem is None:
                        problem = _make_problem(shape, device, *weights[:2])
                    status, latency, detail = _trial(
                        shape, problem, weights[2], config, args, best_us
                    )
                if detail:
                    last_error = detail
                if writer is not None:
                    writer.writerow(
                        {
                            **identity,
                            "m": m,
                            **asdict(config),
                            "status": status,
                            "median_us": latency,
                            "detail": detail,
                        }
                    )
                    handle.flush()
                if pruned:
                    history[m][config] = latency
                tested += 1
                new_trials += 1
                screened += status == "screened_slow"
                timed_out += status == "timed_out"
                progress.set_postfix_str(
                    f"resumed={restored:,}, slow={screened:,}, timeout={timed_out:,}",
                    refresh=False,
                )
                progress.update()
                if latency is None:
                    rejected += 1
                elif best is None or latency < best[0]:
                    best = (latency, config)

        print(
            f"{shape}{label} tested {tested}, skipped {restored}, rejected {rejected}",
            flush=True,
        )
        return restored + tested == total, best, last_error

    for m in args.m:
        shape = (m, args.n, args.k)
        problem = None
        best = None
        last_error = ""
        complete = True
        if pruned:
            phases = _pruned_phases(shape, history[m], args, identity)
        else:
            geometries = list(
                _legal_geometries(shape, geometry, args.axes.get(_TRAVERSAL))
            )
            total = schedules_per_width * sum(len(widths) for _, widths in geometries)
            summary = _restore_summary(history[m], geometries, schedule)
            phases = (("", total, _configs(geometries, schedule), summary),)
        for label, total, candidates, summary in phases:
            complete, best, error = run_phase(
                f" [{label}]" if label else "", total, candidates, summary, best
            )
            last_error = error or last_error
            if not complete:
                break
        if not complete:
            if best is not None:
                latency, config = best
                print(
                    f"{shape} best so far {latency:.3f} us {json.dumps(asdict(config))}"
                )
            print(f"Stopped at {args.max_trials} new trials while tuning {shape}.")
            break
        if best is None:
            print(f"{shape} has no verified config. {last_error}", flush=True)
            failed = True
            continue
        latency, config = best
        winners[f"M_EQ_{m}"] = asdict(config)
        if args.output is not None:
            _write_winners(args.output, {f"M_EQ_{m}": winners[f"M_EQ_{m}"]})
        print(f"{shape} best {latency:.3f} us {json.dumps(asdict(config))}", flush=True)
    return winners, failed


def _write_winners(path, winners):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if any(not config_module._valid_tuned_fields(values) for values in rows.values()):
        raise ValueError(f"{path}: use a fresh selector JSON for the word-major kernel")
    rows.update(winners)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as tmp:
        json.dump(rows, tmp, indent=2)
        tmp.write("\n")
    Path(tmp.name).replace(path)


def _parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Search axes match the config fields\n  " + "\n  ".join(_CONFIG_FIELDS),
    )
    parser.add_argument(
        "--m", nargs="+", required=True, help="M values, e.g. 1,2,3,4,5 or 1-5"
    )
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument(
        "--device", type=int, default=0, help="Visible ROCm device index"
    )
    parser.add_argument(
        "--csv", type=Path, help="Append trials and resume from this CSV"
    )
    parser.add_argument(
        "--continue-from",
        type=Path,
        metavar="PREVIOUS_CSV",
        help="Resume this CSV in place or import matching rows into --csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Merge completed M winners into a selector JSON file",
    )
    parser.add_argument(
        "--space",
        action="append",
        default=[],
        metavar="FIELD=VALUES",
        help="Override an exhaustive axis or constrain a pruned axis (repeatable, booleans use 0/1)",
    )
    parser.add_argument(
        "--search",
        choices=("exhaustive", "pruned"),
        default="exhaustive",
        help="Shape-aware strategy and cache passes, or the exhaustive grid (default)",
    )
    parser.add_argument(
        "--cache-finalists",
        type=int,
        default=32,
        help="Maximum strategies to refine in a pruned search (default: 32)",
    )
    parser.add_argument(
        "--max-trials", type=int, help="Limit new trials per invocation"
    )
    parser.add_argument(
        "--build-workers",
        type=int,
        default=8,
        help="Number of CPU build workers (default: 8, 0 builds inline)",
    )
    parser.add_argument(
        "--build-batch-size",
        type=int,
        default=32,
        help="Maximum configurations built before benchmarking (default: 32)",
    )
    parser.add_argument(
        "--slow-cutoff",
        type=float,
        default=0,
        metavar="RATIO",
        help="Skip remaining batches if the first exceeds RATIO times the best verified config (0 disables)",
    )
    parser.add_argument(
        "--trial-timeout",
        type=float,
        default=0,
        metavar="SECONDS",
        help="Wall-time limit for each build and benchmark, or each inline trial (0 disables)",
    )
    parser.add_argument("--batches", type=int, default=5)
    parser.add_argument("--replays", type=int, default=20)
    parser.add_argument("--graph-gemms", type=int, default=4)
    parser.add_argument(
        "--target-batch-ms",
        type=float,
        help="Reduce repeats for long GEMMs (default: 30 for pruned, 0 disables)",
    )
    args = parser.parse_args()
    try:
        args.m = _integers(",".join(args.m))
        args.axes = _parse_space(args.space)
    except ValueError as error:
        parser.error(str(error))
    if min(*args.m, args.n, args.k) <= 0 or args.k % 2:
        parser.error("M, N, K must be positive and K must be even")
    if (
        max(
            2 * max(args.m) * args.k,
            2 * max(args.m) * args.n,
            args.n * args.k,
            ((args.k + 7) // 8) * args.n * 4,
        )
        >= 1 << 31
    ):
        parser.error("GEMM buffer offsets must fit in signed 32 bits")
    if args.target_batch_ms is None:
        args.target_batch_ms = 30.0 if args.search == "pruned" else 0.0
    if not math.isfinite(args.target_batch_ms) or args.target_batch_ms < 0:
        parser.error("--target-batch-ms must be finite and non-negative")
    if min(args.batches, args.replays, args.graph_gemms, args.cache_finalists) <= 0 or (
        args.max_trials is not None and args.max_trials <= 0
    ):
        parser.error("Timing and trial counts must be positive")
    if args.build_workers < 0 or args.build_batch_size < 1:
        parser.error(
            "--build-workers must be non-negative and --build-batch-size must be positive"
        )
    if not math.isfinite(args.slow_cutoff) or (
        args.slow_cutoff != 0 and args.slow_cutoff <= 1
    ):
        parser.error("--slow-cutoff must be 0 or a finite ratio greater than 1")
    if not math.isfinite(args.trial_timeout) or args.trial_timeout < 0:
        parser.error("--trial-timeout must be finite and non-negative")
    if args.slow_cutoff:
        search_space = (
            _EXHAUSTIVE_GEOMETRY | _SCHEDULE | {_TRAVERSAL: _MAX_TRAVERSAL} | args.axes
        )
        if args.search == "pruned":
            search_space = {
                "policy": "pruned-seeded-v2",
                "axes": args.axes,
                "cache_finalists": args.cache_finalists,
            }
        args.screen_space = hashlib.sha256(
            json.dumps(search_space, sort_keys=True).encode()
        ).hexdigest()
    else:
        args.screen_space = None
    if args.continue_from is not None:
        if not args.continue_from.is_file():
            parser.error(f"Previous tuning CSV does not exist: {args.continue_from}")
        if args.csv is None:
            args.csv = args.continue_from
        if (
            args.output
            and args.output.exists()
            and args.output.samefile(args.continue_from)
        ):
            parser.error("Previous CSV and JSON output paths must differ")
    if args.csv and args.output and args.csv.resolve() == args.output.resolve():
        parser.error("CSV and JSON output paths must differ")
    if torch.version.hip is None or not 0 <= args.device < torch.cuda.device_count():
        parser.error("Select a visible ROCm GPU with --device")
    return args


@torch.inference_mode()
def main():
    args = _parse_args()
    # Exhaustive sweeps can compile millions of one-use artifacts.
    os.environ.setdefault("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    device = torch.device("cuda", args.device)
    identity = _identity(device, args.n, args.k, args)
    if identity["gfx"] not in SUPPORTED_ARCHS:
        raise SystemExit(f"MXFP4 W4A16 is unsupported on {identity['gfx']}")

    history = {m: {} for m in args.m}
    columns = [*identity, "m", *_CONFIG_FIELDS, *_RESULT_FIELDS]
    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
    csv_file = (
        args.csv.open("a+", encoding="utf-8", newline="", errors="surrogateescape")
        if args.csv
        else nullcontext(None)
    )
    timed_trials = (
        _TimedTrials(device, args, identity["gfx"] if args.build_workers else None)
        if args.trial_timeout or args.build_workers
        else nullcontext(None)
    )
    build_pool = (
        _BuildPool(identity["gfx"], args) if args.build_workers else nullcontext(None)
    )
    with (
        torch.cuda.device(device),
        csv_file as handle,
        build_pool as builders,
        timed_trials as worker,
    ):
        writer = None
        if handle is not None:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise SystemExit(f"Another tuner is using {args.csv}") from error
            has_header, loaded = _read_csv(
                handle, columns, identity, history, args, repair_tail=True
            )
            writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
            if not has_header:
                writer.writeheader()
                handle.flush()
            if loaded:
                print(f"Restored {loaded:,} trials from {args.csv}", flush=True)
            if args.continue_from and not args.csv.samefile(args.continue_from):
                with args.continue_from.open(
                    encoding="utf-8", newline="", errors="surrogateescape"
                ) as source:
                    try:
                        fcntl.flock(source, fcntl.LOCK_SH | fcntl.LOCK_NB)
                    except BlockingIOError as error:
                        raise SystemExit(
                            f"Another tuner is writing {args.continue_from}"
                        ) from error
                    _, copied = _read_csv(
                        source, columns, identity, history, args, copy_to=writer
                    )
                handle.flush()
                print(
                    f"Imported {copied:,} trials from {args.continue_from}", flush=True
                )
        winners, failed = _sweep(
            args, device, identity, writer, handle, history, worker, builders
        )
        if args.output is not None and winners:
            _write_winners(args.output, winners)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
