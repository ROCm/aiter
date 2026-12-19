# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

# aiter/fused_moe.py runs this file by path for the online tune, not with
# python -m aiter.tuning.moe: -m puts the caller's cwd first on sys.path.
from aiter.tuning.moe.fused_moe import FmoeTuner, main
from aiter.tuning.moe.grouped import GroupedFmoeTuner
from aiter.tuning.moe.mxfp4 import Mxfp4FlydslTuner

__all__ = ["FmoeTuner", "GroupedFmoeTuner", "Mxfp4FlydslTuner", "main"]


if __name__ == "__main__":
    main()
