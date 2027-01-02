# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MI400-only: H16 A8W4 at the C16 (TP4) decode row counts.

Six rows per request, with a 512-row NVFP4 CSA prefix and 128-row MXFP8
SWA window. Test uniform and ragged CSR against the decoded FP32 reference.
"""

import sys
from pathlib import Path

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from op_tests import test_mla_sparse_prefill_v41_h16 as h16
from op_tests.test_mla_sparse_prefill_v41_h16 import (
    _case,
    _invoke_and_check,
    get_mla_sparse_prefill_v41_backend,
    torch,
)

pytestmark = h16.pytestmark
_tp4_profile = h16._tp4_profile

C16_ROWS = [6 * b for b in (1, 2, 3, 4, 5, 6, 7, 8, 12, 16)]


@pytest.mark.parametrize("n", C16_ROWS)
@pytest.mark.parametrize("ragged", [False, True])
def test_c16_rows(n, ragged):
    assert (
        get_mla_sparse_prefill_v41_backend(
            "cuda", (n, 16, 512), unified_kv_dtype=torch.uint8
        )
        == "asm"
    )
    _invoke_and_check(_case(n, 512, 128, ragged=ragged))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
