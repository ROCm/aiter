# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from aiter.catalog.ops.gemm_a16w16.tests import gemm_a16w16_tests
from aiter.catalog.registry import DeviceInfo

TestGemmA16W16 = gemm_a16w16_tests.to_pytest_class(DeviceInfo.current())
