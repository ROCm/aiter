# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""A stand-in for mori where it is not installed (the Standard Tests lane).

The MegaMoE modules import ``mori.shmem`` and ``mori.cco.device.flydsl`` at
module level but use them only when they allocate or launch, which the CPU
tests never do. Each ``tests/`` file runs in its own pytest process there, so
the stand-in lives for one file. With mori installed it does nothing.
"""

import importlib.machinery
import importlib.util
import sys
import types

_MODULES = (
    "mori",
    "mori.shmem",
    "mori.cco",
    "mori.cco.device",
    "mori.cco.device.flydsl",
)


class _Unused:
    """Any attribute of the stand-in: callable and chainable, and it never runs."""

    def __getattr__(self, name):
        return _Unused()

    def __call__(self, *args, **kwargs):
        return _Unused()


class _Module(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Unused()


def install_mori_stand_in() -> None:
    if importlib.util.find_spec("mori") is not None:
        return
    for name in _MODULES:
        module = _Module(name)
        module.__path__ = []
        module.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=True)
        sys.modules[name] = module
    for name in _MODULES[1:]:
        parent, _, child = name.rpartition(".")
        setattr(sys.modules[parent], child, sys.modules[name])
