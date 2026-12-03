# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host-only configuration for cluster-owned MoE work.

This module deliberately has no torch/FlyDSL imports so scheduling constraints
can be checked on a CPU host before compiling or launching a GPU kernel.
"""

import dataclasses


@dataclasses.dataclass(frozen=True)
class GemmTile:
    """Geometry of one TG's GEMM tile, shared by host and kernel builders."""

    tile_m: int = 64
    tile_n: int = 256
    tile_k: int = 128
    m_warp: int = 1
    n_warp: int = 4
    num_buffers: int = 3
    waves_per_tensor: int = 2

    def __post_init__(self):
        if min(dataclasses.astuple(self)) <= 0:
            raise ValueError("GEMM tile parameters must be positive")
        if self.tile_n % 256 or self.tile_k % 128:
            raise ValueError("tile_n must be 256-aligned and tile_k 128-aligned")
        if self.tile_m % (16 * self.m_warp):
            raise ValueError("tile_m must contain whole M16 wave tiles")
        if self.tile_n % (64 * self.n_warp):
            raise ValueError("each wave must own whole gate/up MX scale groups")
        if self.m_warp * self.n_warp != 4:
            raise ValueError("one-stage MoE currently requires four-wave TGs")
        if self.waves_per_tensor not in (1, 2, 4):
            raise ValueError("waves_per_tensor must be 1, 2, or 4")

    @property
    def wmma_rep(self) -> int:
        """Return the M-repeat defining this tile's activation-scale layout."""
        return self.tile_m // (16 * self.m_warp)


@dataclasses.dataclass(frozen=True)
class OneStageMoeConfig:
    """One cluster owns all N tiles of both GEMMs for one M tile.

    persistent_clusters=0 launches one cluster per allocated M tile. A positive
    value launches a bounded pool that strides over the live device-side rows.
    The tile bodies use logical 1x1 clusters: only the outer kernel declares
    the physical cluster, so no multicast or equal-iteration constraint exists.
    """

    hidden: int
    intermediate: int
    experts: int
    stage1: GemmTile = GemmTile()
    stage2: GemmTile = GemmTile()
    cluster_size: int = 4
    persistent_clusters: int = 0
    activation: int = 1
    a_is_fp4: bool = True
    a_preshuffled: bool = False
    out_is_f16: bool = False
    bias1_mode: int = 0
    bias2_mode: int = 0
    next_stage_prefetch: bool = False
    tdm_b_th: int = 0
    lds_soa_load_interleave: bool = False
    rolled_drain: bool = False

    def __post_init__(self):
        if min(self.hidden, self.intermediate, self.experts) <= 0:
            raise ValueError("hidden, intermediate, and experts must be positive")
        if self.hidden % 1024 or (2 * self.intermediate) % 1024:
            raise ValueError("GEMM1 N=2I and GEMM2 N=H must be multiples of 1024")
        if self.stage1.tile_m != self.stage2.tile_m:
            raise ValueError("both stages must use the same M tile")
        if (2 * self.intermediate) % self.stage1.tile_n:
            raise ValueError("stage1 N must contain whole N tiles")
        if self.hidden % self.stage2.tile_n:
            raise ValueError("stage2 N must contain whole N tiles")
        if self.cluster_size not in (4, 8):
            raise ValueError("cluster_size must be 4 or 8")
        if self.persistent_clusters < 0:
            raise ValueError("persistent_clusters must be nonnegative")
        if self.activation not in (1, 2, 3):
            raise ValueError("activation must be SiLU, SwiGLU, or SiTUv2 (1..3)")
        if self.a_preshuffled and not self.a_is_fp4:
            raise ValueError("preshuffled activations require MXFP4")
        if self.bias1_mode not in (0, 1, 2, 3) or self.bias2_mode not in (0, 1, 2, 3):
            raise ValueError("bias mode must be absent, bf16, fp32, or fp16")
        if not 0 <= self.tdm_b_th <= 6:
            raise ValueError("tdm_b_th must be in 0..6")

    @property
    def n_tiles(self) -> tuple[int, int]:
        """Return the two stages' logical tile counts, independent of TG count."""
        return (
            2 * self.intermediate // self.stage1.tile_n,
            self.hidden // self.stage2.tile_n,
        )
