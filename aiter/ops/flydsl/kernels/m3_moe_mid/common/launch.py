# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The compile-or-dispatch call of this package's hosts: ``tensor_shim._run_compiled`` (COMPILE_ONLY and AOT aware),
one compiled handle per device, since a handle built on one GPU does not launch on another
(aiter/ops/flydsl/AGENTS.md, compiled-handle caches). Every host passes each launcher the same argument kinds: device
addresses, scalars, the stream, and contiguous flat (1-D) tensor views of one fixed dtype per argument, so the device
is the whole specialization.
"""

import torch

from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled as _shim_run_compiled


def launcher(factory):
    """amd-kernels registers its kernel factories for a parallel warm-up; here the kernels compile on their first
    eager call (``_run_compiled``), so this is the identity."""
    return factory


def _run_compiled(exe, *args):
    _shim_run_compiled(exe, *args, specialization_key=torch.cuda.current_device())
