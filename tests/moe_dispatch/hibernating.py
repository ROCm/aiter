# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The GPU test of each hibernating segment (`reach = "hibernating"`).

No ranking entry and no shipped tuned row runs a hibernating segment, so only its test
keeps it from breaking unnoticed. `coverage_checks.py --check` fails a hibernating
segment missing here, and an entry whose test is not found.

    TESTS = {"<segment name>": "<file from the repo root>::<test function>"}

NOTE: part of the aiter.moev2 migration (under active development, not graduated).
Please coordinate changes with the moev2 owners (@qli88). See aiter/moev2/README.md.

Golden snapshots: after an intended change to legacy MoE dispatch, run
`python tests/moe_dispatch/snapshot.py --update` and paste the changes it prints into
the PR.
"""

TESTS: dict = {
    # The frozen tuned tables (golden/inputs) predate the `_unsorted` rows.
    "mxmoe.gemm1_unsorted": (
        "tests/test_moev2_differential.py::test_an_unsorted_mxmoe_row_runs_as_legacy_does"
    ),
}
