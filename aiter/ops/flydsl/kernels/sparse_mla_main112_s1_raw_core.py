# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""R11 lineage: use the complete API primary shared with R10.

Both old entry points implemented the same native primary contract. The API
template reads both CSR bounds and all query fragments before output stores;
it does not carry the old raw cluster-id instruction replacement mechanism.
"""

from .sparse_mla_main112_s1_core import (
    build_sparse_mla_main112_s1 as build_sparse_mla_main112_s1_raw,
)

__all__ = ["build_sparse_mla_main112_s1_raw"]
