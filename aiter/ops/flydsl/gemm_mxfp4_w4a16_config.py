# SPDX-License-Identifier: MIT

"""MXFP4 W4A16 schedule validation and architecture dispatch."""

from dataclasses import dataclass, replace
from functools import lru_cache
from math import lcm
from typing import Literal, get_args

TARGET_ARCH = "gfx1151"
LDSMode = Literal["padding", "swizzle", "xor_a", "xor_b"]
MAX_LDS_BYTES = 64 * 1024


@dataclass(frozen=True)
class MXFP4W4A16Config:
    group_tile_m: int = 16
    group_tile_n: int = 64
    stage_k: int = 64
    waves_per_group_m: int = 1
    waves_per_group_n: int = 2
    traversal_group_m: int = 1
    split_k: int = 4
    wave_groups_n: int = 1
    k_unroll: int = 8
    right_cache_modifier: int = 2
    left_cache_modifier: int = 0
    left_in_registers: bool = True
    right_in_registers: bool = False
    lds_mode: LDSMode = "padding"
    lds_buffers: int = 1
    b_decode_mode: Literal["standard", "shared", "prefetch2", "prefetch4"] = "standard"
    split_k_mode: Literal["global", "workgroup", "compact", "bypass"] = "global"
    wmma_a_pipeline: bool = False
    hoist_b_scale_guard: bool = False
    split_m_tail: bool = False
    column_shift_per_row: int = 0
    fence_stage_loads: bool = False
    right_cache_hot_stages: int = 0

    @property
    def family(self):
        """Derive the kernel from the schedule."""
        if self.group_tile_m < 16:
            return "dot2"
        if self.b_decode_mode in ("prefetch2", "prefetch4"):
            return "pipeline"
        return "general"

    @property
    def uses_xor(self):
        return self.lds_mode in ("xor_a", "xor_b")

    def _operand_stride(self, operand):
        # XOR permutes vectors within a row and needs no padding.
        return self.stage_k if self.lds_mode == f"xor_{operand}" else self.stage_k + 8

    def lds_rows(self, rows, operand):
        stride = self._operand_stride(operand)
        if self.lds_mode != "padding" and stride != self.stage_k:
            # Exchange logical row bits 0 and 2 in physical LDS.
            return (
                (2, 2, 2, rows // 8),
                (4 * stride, 2 * stride, stride, 8 * stride),
                stride,
            )
        return rows, stride, stride

    @property
    def compute_threads(self):
        return 32 * self.waves_per_group_m * self.waves_per_group_n

    @property
    def threads(self):
        return self.compute_threads * self.wave_groups_n

    @property
    def lds_bytes(self):
        a_words = 0 if self.left_in_registers else self.group_tile_m * self._operand_stride("a")
        b_words = 0 if self.right_in_registers else self.group_tile_n * self._operand_stride("b")
        staging = 2 * self.lds_buffers * self.wave_groups_n * (a_words + b_words)
        if self.split_k_mode == "workgroup":
            partials = 4 * (self.split_k - 1) * self.group_tile_m * self.group_tile_n * self.wave_groups_n
            return staging * self.split_k + partials
        return staging


def _can_share_b_scale_table(config):
    threads = config.compute_threads
    return (
        (config.stage_k, config.group_tile_n) in ((16, threads), (16, 2 * threads), (32, threads))
        # On gfx1151 with FlyDSL 0.5.5, the shared-table loop stalls at
        # unroll 1 in both single-split and grouped split-K schedules.
        and config.k_unroll > 1
        and not config.right_in_registers
    )


def _m_tile_quantum(config):
    quantum = 16 * config.waves_per_group_m
    if not config.left_in_registers:
        quantum = lcm(quantum, config.compute_threads // (config.stage_k // 8))
    return quantum


def _smaller_m_tail(config, m):
    block_m = config.group_tile_m
    remainder = m % block_m
    if config.split_k != 1 or m <= block_m or remainder == 0:
        return None
    quantum = _m_tile_quantum(config)
    smaller_tile = _ceildiv(remainder, quantum) * quantum
    if smaller_tile >= config.group_tile_m:
        return None
    return m - remainder, replace(config, group_tile_m=smaller_tile, split_m_tail=False)


def _dot2_config(m, columns, waves, unroll=1, cache=0):
    return MXFP4W4A16Config(
        group_tile_m=m, group_tile_n=columns, stage_k=32, waves_per_group_n=1,
        split_k=waves, split_k_mode="workgroup", k_unroll=unroll,
        right_cache_modifier=cache, right_in_registers=True,
    )


def validate_config(
    config: MXFP4W4A16Config, shape: tuple[int, int, int]
):
    decode = config.b_decode_mode
    reduction = config.split_k_mode
    if decode not in ("standard", "shared", "prefetch2", "prefetch4"):
        raise ValueError("Unknown B decode mode")
    if reduction not in ("global", "workgroup", "compact", "bypass"):
        raise ValueError("Unknown split-K mode")
    shift = config.column_shift_per_row
    if type(shift) is not int or shift < 0:
        raise ValueError("column_shift_per_row must be a nonnegative integer")
    if shift and config.family != "general":
        raise ValueError("Column rotation requires the general kernel")
    bm, bn, bk = config.group_tile_m, config.group_tile_n, config.stage_k
    if any(value <= 0 for value in (bm, bn, bk)):
        raise ValueError("Group tile dimensions and stage_k must be positive")
    if len(shape) != 3 or any(value <= 0 for value in shape):
        raise ValueError("Shape must contain positive M,N,K")
    m, n, k = shape
    assert k % 32 == 0, "MXFP4 requires K divisible by 32"
    if config.family == "dot2":
        # Each lane consumes a complete 32-element block. The only LDS
        # storage is (waves - 1) FP32 tiles, at most 15 * 8 * 32 * 4 bytes.
        waves, unroll, cache = config.split_k, config.k_unroll, config.right_cache_modifier
        if (
            any(type(x) is not int for x in (bm, bn, waves, unroll, cache))
            or bm != m
            or m > 8
            or bn not in (4, 8, 32)
            or n % bn
            or (bn < 32 and m * bn > 32)
            or not 2 <= waves <= 16
            or k % (32 * waves * (32 // bn))
            or unroll not in (1, 2, 4)
            or cache not in (0, 2, 6)
            or (cache == 6 and (bn != 32 or unroll != 1))
            or config != _dot2_config(m, bn, waves, unroll, cache)
        ):
            raise ValueError("dot2 needs exact small M, whole column tiles and equal K partitions")
        return config
    if reduction == "bypass" and (config.split_k != 4 or decode != "standard" or shift):
        raise ValueError("Last-split bypass requires ordinary split-K4 on complete K groups")
    # The basic two- and four-way reductions also handle empty K tails.
    allowed_splits = range(1, min(32, (k + bk - 1) // bk) + 1)
    if config.split_k not in (2, 4) and config.split_k not in allowed_splits:
        raise ValueError(f"split_k for {shape} exceeds the supported reduction range")
    allowed_threads = range(32, 257, 32)
    if (
        config.waves_per_group_m < 1
        or config.waves_per_group_n < 1
        or config.threads not in allowed_threads
    ):
        raise ValueError("Unsupported wave32 workgroup size")
    if (
        bm % (16 * config.waves_per_group_m)
        or bn % (16 * config.waves_per_group_n)
        or bk % 16
    ):
        raise ValueError(
            "Group tile and stage_k must contain whole WMMA tiles and K fragments"
        )
    if config.wave_groups_n not in (1, 2, 4):
        raise ValueError("wave_groups_n must be 1, 2, or 4")
    if config.wave_groups_n > 1 and config.compute_threads != 32:
        raise ValueError("Independent groups each contain exactly one wave32")
    if shift >= _ceildiv(n, bn * config.wave_groups_n):
        raise ValueError("Column rotation must be smaller than the output tile grid width")
    if config.k_unroll not in (1, 2, 4, 8, 16):
        raise ValueError("k_unroll must be 1, 2, 4, 8, or 16")
    if config.lds_mode not in get_args(LDSMode):
        raise ValueError(f"lds_mode must be one of {get_args(LDSMode)}")
    if type(config.lds_buffers) is not int or config.lds_buffers not in (1, 2):
        raise ValueError("lds_buffers must be 1 or 2")
    # A one-wave 16x16 register tile needs only 1 KiB per extra
    # partition, so the K32 decoder can run 16 waves in one workgroup.
    small_register_tile = (
        bm == bn == 16 and bk == 32 and config.threads == 32
        and config.left_in_registers and config.right_in_registers
    )
    if reduction == "workgroup" and (
        config.split_k < 2
        or config.threads * config.split_k > (512 if small_register_tile else 256)
        or decode != "standard"
    ):
        raise ValueError("Workgroup split-K requires a supported thread count and the standard decoder")
    if config.family == "pipeline":
        if config.wave_groups_n != 1 or config.right_in_registers or config.left_cache_modifier:
            raise ValueError("Pipeline requires one wave group, staged B and default A caching")
        # Register slots advance by compute_threads K8 words. Each pair or
        # quartet must stay within one channel and its 32-weight scale block.
        if decode == "prefetch2" and (bk % 32 or config.compute_threads not in (bn, 2 * bn)):
            raise ValueError("Two-word prefetch requires one or two lanes per B channel and whole K32 stages")
        if decode == "prefetch4" and (bk != 32 or bn != config.compute_threads):
            raise ValueError("Four-word prefetch requires one lane per B channel and a K32 stage")
    if config.uses_xor and (
        bk != 64 or decode != "prefetch2" or config.left_in_registers
        or config.lds_buffers != 1 or config.wmma_a_pipeline
    ):
        raise ValueError("XOR layout requires a single K64 stage with both operands in LDS")
    if type(config.wmma_a_pipeline) is not bool or (
        config.wmma_a_pipeline and (
            decode != "prefetch2" or config.left_in_registers
            or bm <= 16 * config.waves_per_group_m
        )
    ):
        raise ValueError("Pipelined WMMA A requires staged A and at least two row fragments per wave")
    if decode == "shared" and not _can_share_b_scale_table(config):
        raise ValueError("A shared B scale table requires the channel-to-lane layout")
    hot_stages = config.right_cache_hot_stages
    if type(hot_stages) is not int or not 0 <= hot_stages < config.k_unroll:
        raise ValueError("The number of hot B stages must be smaller than k_unroll")
    if hot_stages and (
        decode != "shared" or config.right_cache_modifier != 4
        or bk != 32 or config.k_unroll not in (4, 8)
    ):
        raise ValueError("Cache phases require shared B scales and a four- or eight-stage unroll")
    if config.hoist_b_scale_guard and (
        config.right_in_registers or config.family != "general"
        or reduction == "bypass" or config.column_shift_per_row
    ):
        raise ValueError("The standard scale lookup requires complete K groups and ordinary staged B")
    if config.right_cache_modifier not in range(
        8
    ) or config.left_cache_modifier not in range(8):
        raise ValueError("gfx11 cache modifiers must fit three bits")
    if not config.left_in_registers:
        chunks = bk // 8
        if config.compute_threads % chunks or bm % (config.compute_threads // chunks):
            raise ValueError(
                "A staging threads must cover whole rows of eight-BF16 chunks"
            )
    if not config.right_in_registers and (bn * bk // 8) % config.compute_threads:
        raise ValueError("B staging threads must own complete eight-weight words")
    if config.traversal_group_m < 1:
        raise ValueError("traversal_group_m must be positive")
    if config.lds_bytes > MAX_LDS_BYTES:
        raise ValueError("LDS allocation exceeds the 64 KiB limit")
    if type(config.split_m_tail) is not bool:
        raise ValueError("split_m_tail must be a boolean")
    if config.split_m_tail and _smaller_m_tail(config, m) is None:
        raise ValueError("The schedule has no smaller aligned M tail")
    if reduction == "compact" and (
        not 1 <= m <= 8
        or bm != 16
        or config.compute_threads != 32
        or config.split_k == 1
        or config.family != "general"
    ):
        raise ValueError("Compact partials need a single-wave M16 split-K tile and tiny M")
    if type(config.fence_stage_loads) is not bool:
        raise ValueError("fence_stage_loads must be a boolean")
    if config.fence_stage_loads and (
        config.family != "general"
        or reduction == "bypass"
    ):
        raise ValueError("The stage load fence requires the standard general decoder")
    return config


def _ceildiv(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


@lru_cache(maxsize=256)
def select_mxfp4_w4a16_config(
    arch: str, m: int, n: int, k: int, cu_count: int
) -> MXFP4W4A16Config:
    """Dispatch only to a selector tuned for the requested GPU."""
    if arch != TARGET_ARCH:
        raise ValueError(f"MXFP4 W4A16 requires {TARGET_ARCH}, got {arch}")
    if min(m, n, k, cu_count) < 1:
        raise ValueError("M, N, K and the compute-unit count must be positive")
    assert k % 32 == 0, "MXFP4 requires K divisible by 32"

    from .kernels.gemm.mxfp4_w4a16.gfx1151.selector import select_config

    return select_config(m, n, k, cu_count)
