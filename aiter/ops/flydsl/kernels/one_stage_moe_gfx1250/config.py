# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host-only configuration for completion-bytemap MoE work.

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
    """Independent workers exchange whole M tiles through completion bytes.

    workers=0 selects the device's multiprocessor count on the host. A positive
    value sets the TG pool size. Each worker visits statically assigned tasks
    in producer-before-consumer order. The host rejects pools exceeding the
    compiled residency bound, since consumers wait for other workers.
    """

    hidden: int
    intermediate: int
    experts: int
    stage1: GemmTile = GemmTile()
    stage2: GemmTile = GemmTile()
    workers: int = 0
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
    tdm_as_in_prologue: bool = False
    overlap_output_store: bool = False
    row_major_ascale: bool = False
    a_row_stride_bytes: int = 0
    a_scale_row_stride_bytes: int = 0

    def __post_init__(self):
        if min(self.hidden, self.intermediate, self.experts) <= 0:
            raise ValueError("hidden, intermediate, and experts must be positive")
        if self.hidden % 256 or (2 * self.intermediate) % 256:
            raise ValueError("GEMM1 N=2I and GEMM2 N=H must be multiples of 256")
        if self.stage1.tile_m != self.stage2.tile_m:
            raise ValueError("both stages must use the same M tile")
        if (2 * self.intermediate) % self.stage1.tile_n:
            raise ValueError("stage1 N must contain whole N tiles")
        if self.hidden % self.stage2.tile_n:
            raise ValueError("stage2 N must contain whole N tiles")
        if min(self.a_row_stride_bytes, self.a_scale_row_stride_bytes) < 0:
            raise ValueError("activation wire strides must be nonnegative")
        if bool(self.a_row_stride_bytes) != bool(self.a_scale_row_stride_bytes):
            raise ValueError("wire payload and scale strides must be supplied together")
        if self.a_row_stride_bytes and not self.row_major_ascale:
            raise ValueError("wire strides require row-major activation scales")
        if self.workers < 0:
            raise ValueError("workers must be nonnegative")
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

    def workspace_words(self, capacity: int, workers: int) -> int:
        """Validate static task arithmetic and return reset bytemap size."""
        if capacity <= 0 or capacity % self.stage1.tile_m:
            raise ValueError("output capacity must contain complete M tiles")
        if workers <= 0:
            raise ValueError("resolved workers must be positive")
        m_tiles = capacity // self.stage1.tile_m
        # Include the final loop increment in the int32 bound.
        if capacity > 2**31 - self.stage1.tile_m or (
            m_tiles * sum(self.n_tiles) + workers > 2**31 - 1
        ):
            raise ValueError("capacity and workers exceed int32 scheduler limits")
        return m_tiles * self.completion_stride_bytes // 4

    @property
    def completion_stride_bytes(self) -> int:
        """Return the 128-byte-aligned size of one row's producer flags."""
        return ((self.n_tiles[0] + 127) // 128) * 128


@dataclasses.dataclass(frozen=True)
class OneStageEpConfig:
    """Static EP transport and local shared-FFN geometry for the fused tail.

    Only local tile counts depend on token_count. Every rank enters the same
    rendezvous, including ranks with no local tokens or routed tasks.
    """

    arena_handle: int
    combine_input_offset: int
    barrier_offset: int
    slot_stride_bytes: int
    destination_stride: int
    rank: int
    world_size: int
    topk: int
    token_count: int
    shared_up: tuple = ()
    shared_down: tuple = ()

    def __post_init__(self):
        if self.world_size < 2 or not 0 <= self.rank < self.world_size:
            raise ValueError("EP requires at least two ranks and a valid rank")
        if self.topk <= 0 or self.token_count < 0:
            raise ValueError("invalid local token count or topk")
        if min(self.slot_stride_bytes, self.destination_stride) <= 0:
            raise ValueError("EP strides must be positive")
        if bool(self.shared_up) != bool(self.shared_down):
            raise ValueError("both shared stages must be supplied together")
        if self.shared_up:
            up, down = self.shared_up, self.shared_down
            if len(up) != 8 or len(down) != 8:
                raise ValueError("shared specs require eight fields")
            if (up[0], down[0]) != (self.token_count, self.token_count):
                raise ValueError("shared inputs must follow local token order")
            if up[3] != down[3] or up[7] != down[7]:
                raise ValueError("shared stages need the same M tile and experts")
            if up[1] != 2 * down[2] or up[2] != down[1]:
                raise ValueError("shared gate/up and down dimensions disagree")

    @property
    def shared_task_counts(self):
        """Return gate/up and down tile counts, zero without shared experts."""
        return tuple(
            ((s[0] + s[3] - 1) // s[3]) * (s[1] // s[4]) * s[7] if s else 0
            for s in (self.shared_up, self.shared_down)
        )

    def workspace_words(self, workers):
        """One done slot per worker, sync readiness and shared tile flags."""
        if workers < 2:
            raise ValueError("EP needs a coordinator and at least one compute worker")
        return workers + 1 + sum(self.shared_task_counts)
