# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""MegaMoEV2 fused MoE operator with lazy public imports."""

import importlib

_LAZY = {
    "MegaMoEBundlePlan": "mega_moe_config",
    "MegaMoEConfig": "mega_moe_config",
    "MegaMoEV2": "mega_moe_v2",
    "Stage1Config": "mega_moe_config",
    "Stage2Config": "mega_moe_config",
}

__all__ = list(_LAZY)


def __getattr__(name):
    sub = _LAZY.get(name)
    if sub is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(f"{__name__}.{sub}"), name)


def __dir__():
    return sorted(list(globals()) + __all__)
