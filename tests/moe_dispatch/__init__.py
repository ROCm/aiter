# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU harness for MoE dispatch: simulated archs, dispatch keys, dispatch records.

Shared by the legacy-vs-moev2 differential test (tests/test_moev2_differential.py) and
the other moev2 CPU checks. Nothing here compares with committed results: legacy
dispatch is the reference, and the checks run it live (snapshot.py), as the op tests
compute their torch reference.

NOTE: tests/moe_dispatch belongs to the aiter.moev2 migration (under active development,
not graduated). Please coordinate changes with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""
