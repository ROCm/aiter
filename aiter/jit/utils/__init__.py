# SPDX-License-Identifier: MIT
# Copyright (c) 2024, Advanced Micro Devices, Inc. All rights reserved.
import os as _os
import sys as _sys

# chip_info, cpp_extension and the other helpers here import each other as
# top-level modules (`from build_targets import ...`), the way aiter.jit.core
# loads them after putting this directory on sys.path. Do the same here, so
# `aiter.jit.utils.chip_info` also imports when aiter.jit.core was not
# imported: AITER_TRITON_ONLY=1, or a consumer that imports only the Triton ops.
_here = _os.path.dirname(_os.path.abspath(__file__))
if _here not in _sys.path:
    _sys.path.insert(0, _here)
