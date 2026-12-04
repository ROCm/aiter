# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The compile-or-dispatch call of this package's hosts.

Ported from amd-kernels' ``moe/mxfp4_h6144_i768_e128_top4/common/launch.py`` (Apache-2.0, "Copyright contributors
to the amd-kernels project"); the compiled handle is kept per device here, since a handle built on one GPU does not
launch on another (aiter/ops/flydsl/AGENTS.md, compiled-handle caches).
"""

import flydsl.compiler as flyc
import torch


def launcher(factory):
    """amd-kernels registers its kernel factories for a parallel warm-up; here the kernels compile on their first
    eager call (``_run_compiled``), so this is the identity."""
    return factory


def _run_compiled(exe, *args):
    """The first call on a device compiles and runs (``flyc.compile``); later calls there dispatch the cached
    CompiledFunction."""
    cache = exe.__dict__.setdefault("_cf_by_device", {})
    dev = torch.cuda.current_device()
    cf = cache.get(dev)
    if cf is None:
        cache[dev] = flyc.compile(exe, *args)
    else:
        cf(*args)
