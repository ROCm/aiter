# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""GEMM2's column chunks and grid of the BM128 expert host (H 6144, I 768 per rank).

Ported from amd-kernels' ``moe/mxfp4_h6144_i768_e128_top4/prefill_h6144_i768.py`` (Apache-2.0, "Copyright contributors
to the amd-kernels project").
"""

from .common.epilogue import _NUM_XCDS

H, I = 6144, 768

# GEMM2's column chunks per m-tile at every row count: 4 n-tiles of 256 columns each
GEMM2_N_SPLIT = 6


def gemm2_grid(num_m_blocks: int, n_split: int) -> int:
    """Workgroups to launch: every (m-tile, chunk) of the allocation rounded up to the 8 XCDs (the kernel drops the
    fully padded tail tiles at run time)."""
    return (num_m_blocks * n_split + _NUM_XCDS - 1) // _NUM_XCDS * _NUM_XCDS
