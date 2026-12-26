# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tuned kernel entries: ``get_tuned_kernel_config()`` for kernels whose
autotune search space lives in Python and only need one pinned tile per
device, on top of the shared core in ``config_utils``.
"""

import functools
import os

import triton

from aiter.ops.triton.utils.logger import AiterTritonLogger

logger = AiterTritonLogger()

from aiter.ops.triton.utils.config_utils import (
    USE_LRU_CACHE,
    load_config_json,
    resolve_config_dir,
    select_leq_config,
)


def autotune_enabled(family: str, env: str | None = None, default: str = "0") -> bool:
    """``<FAMILY>_TRITON_AUTOTUNE=1`` opts a kernel family into runtime tuning; off by default.

    ``env`` names the variable instead, for a family that already had one before
    this convention existed and whose name is published elsewhere. ``default``
    is what an unset variable means, so such a family keeps whatever it did
    before rather than changing behaviour by being routed through here.
    """
    return os.getenv(env or f"{family}_TRITON_AUTOTUNE", default).strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def autotune_configs(
    family: str,
    configs: list[triton.Config],
    default_config: triton.Config | None = None,
    env: str | None = None,
    default: str = "0",
) -> list[triton.Config]:
    """Config list for ``@triton.autotune``: every candidate while the family tunes, else
    only ``default_config`` (or ``configs[0]``) so nothing is benchmarked at launch."""
    # An empty list would hand Triton nothing to tune and make the configs[0] fallback raise.
    assert configs, f"{family}: autotune_configs called with an empty config list"
    if autotune_enabled(family, env, default):
        return configs
    return [default_config if default_config is not None else configs[0]]


def config_from_entry(
    entry: dict, fallback: triton.Config | None = None
) -> triton.Config:
    """``triton.Config`` of a published entry: its ``num_warps`` / ``num_stages``
    (from ``fallback`` when absent, else required) and its other keys as kwargs."""
    entry = dict(entry)
    if fallback is None:
        num_warps, num_stages = entry.pop("num_warps"), entry.pop("num_stages")
    else:
        num_warps = entry.pop("num_warps", fallback.num_warps)
        num_stages = entry.pop("num_stages", fallback.num_stages)
    return triton.Config(entry, num_warps=num_warps, num_stages=num_stages)


@functools.lru_cache(maxsize=1024 if USE_LRU_CACHE else 0)
def _get_tuned_kernel_entry(
    op: str, config_name: str, kernel_name: str, backend: str
) -> tuple[str, dict | None]:
    """Internal cached lookup returning ``(config path, entry or None)``.

    Do NOT use this directly — the entry is the shared cached object, so
    ``get_tuned_kernel_config()`` copies it before handing it out.
    """
    # Nested layout of configs/AGENTS.md: <arch>/<backend>/<op>/<d_type>/DEFAULT.json, or
    # the <arch>/<cu_num>cu/ tree of this device's CU count (resolve_config_dir()).
    config_path = f"{resolve_config_dir(op, config_name, backend=backend)}/DEFAULT.json"
    published = load_config_json(config_path, required=False) or {}
    return config_path, published.get(kernel_name)


def get_tuned_kernel_config(
    op: str,
    config_name: str,
    kernel_name: str,
    fallback: triton.Config,
    backend: str = "triton",
    warn_on_miss: bool = True,
) -> triton.Config:
    """The tile pinned for this device, or ``fallback`` where none is published.

    What fits is not portable: the same tile can compile to 16KB of LDS on one
    arch and to more than the 64KB another one has. A device nobody has measured
    therefore gets the fallback, which has to be launchable anywhere rather than
    fastest somewhere, and stays on it until a measured entry is published.

    Args:
        op: Op family directory, e.g. ``"attention"``.
        config_name: Config family, e.g. ``"CHUNK_DELTA_ATTN"``.
        kernel_name: Key of the kernel's entry within the config file.
        fallback: Config to register when this device has no published entry.
        backend: ``"triton"`` or ``"gluon"``.
        warn_on_miss: Log a warning when no entry is published. Pass ``False``
            where a miss is expected, e.g. a lookup keyed by shape.
    """
    try:
        config_path, entry = _get_tuned_kernel_entry(
            op, config_name, kernel_name, backend
        )
    except BaseException:  # noqa: BLE001 -- no accelerator/unreadable file
        # AiterTritonLogger forwards only *args, so exc_info goes to the
        # underlying stdlib logger; it renders the traceback for us.
        logger.get_logger().warning(
            "Unable to load tuned Triton config '%s' for kernel '%s'; using fallback %s",
            config_name,
            kernel_name,
            fallback,
            exc_info=True,
        )
        return fallback
    if not entry:
        if not warn_on_miss:
            return fallback
        logger.warning(
            "No tuned Triton config for kernel '%s' in '%s'; using fallback %s",
            kernel_name,
            config_path,
            fallback,
        )
        return fallback
    return config_from_entry(entry, fallback)


def get_tuned_kernel_config_by_leq(
    op: str,
    config_name: str,
    kernel_name: str,
    value: int,
    *,
    prefix: str = "N_LEQ_",
    fallback_key: str = "any",
    backend: str = "triton",
) -> tuple[str, triton.Config, list[triton.Config]] | None:
    """Select a bucketed ``triton.Config`` from ``DEFAULT.json`` by an upper-bound key.

    Returns ``(bucket_key, selected_config, all_bucket_configs)`` when this device
    publishes a bucket table for ``kernel_name``, or ``None`` otherwise.
    """
    try:
        _, table = _get_tuned_kernel_entry(op, config_name, kernel_name, backend)
    except BaseException:  # noqa: BLE001 -- no accelerator/unreadable file
        return None
    if not isinstance(table, dict) or not table:
        return None
    selected_dict = select_leq_config(
        table, value, prefix=prefix, fallback_key=fallback_key
    )
    threshold_keys = sorted(
        (k for k in table if k.startswith(prefix)),
        key=lambda k: int(k[len(prefix) :]),
    )
    bucket_key = fallback_key
    for k in threshold_keys:
        if value <= int(k[len(prefix) :]):
            bucket_key = k
            break
    selected_cfg = config_from_entry(selected_dict)
    all_cfgs = [config_from_entry(v) for v in table.values()]
    return bucket_key, selected_cfg, all_cfgs
