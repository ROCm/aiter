# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Run both MiniMax M3 index-score suites through one operator CI entry."""

import sys
from pathlib import Path


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from op_tests.flydsl_tests.test_flydsl_minimax_m3_index_score import (
        main as run_decode,
    )

    args = sys.argv[1:]
    decode_status = run_decode(args)
    if args:
        sys.exit(decode_status)

    from op_tests.flydsl_tests.test_flydsl_minimax_m3_index_score_prefill_fp4 import (
        main as run_prefill_fp4,
    )

    prefill_status = run_prefill_fp4([])
    sys.exit(decode_status or prefill_status)
