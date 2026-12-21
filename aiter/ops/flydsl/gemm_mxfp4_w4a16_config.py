# SPDX-License-Identifier: MIT

"""Measured shape configs and a validated fallback for RDNA MXFP4 GEMM."""

import json
from bisect import bisect_left
from dataclasses import dataclass, fields, replace
from functools import lru_cache
from math import lcm
from pathlib import Path

SUPPORTED_ARCHS = ("gfx1151",)
_CONFIG_DIR = Path(__file__).with_name("configs")
_CONFIG_NAME = "GEMM-MXFP4-W4A16"
_TUNED_CU_COUNTS = {"gfx1151": 40}
B_LDS_MODES = ("baseline", "padding", "padding_swizzle")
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
    wave_groups_m: int = 1
    wave_groups_n: int = 1
    k_unroll: int = 8
    right_cache_modifier: int = 2
    left_cache_modifier: int = 0
    left_in_registers: bool = True
    right_in_registers: bool = False
    b_lds_mode: str = "padding"
    lds_buffers: int = 1
    serpentine_traversal: bool = False
    two_accumulator_reduction: bool = False
    b_decode_prefetch: bool = False
    b_scale_reuse4: bool = False
    shared_b_scale_table: bool = False
    b_decode_scale_reuse: bool = False
    fragment_major_lds: str = ""
    wmma_a_chunk: int = 0
    wmma_a_pipeline: bool = False
    b_decode_interleave: bool = False
    cooperative_direct_b: bool = False
    b_channel_owner: str = ""
    hoist_b_scale_guard: bool = False
    split_m_tail: bool = False
    compact_m_partials: bool = False
    vector_m_partials: bool = False
    column_shift_per_row: int = 0
    last_split_partial_bypass: bool = False
    fence_stage_loads: bool = False
    split_k_in_workgroup: bool = False
    right_cache_hot_stages: int = 0
    right_cache_phase_length: int = 4

    @property
    def family(self):
        """Derive the kernel from the schedule so existing tuning rows stay valid."""
        if self.b_decode_interleave or self.last_split_partial_bypass:
            return "general"
        if self.b_scale_reuse4:
            return "compact"
        if self.b_decode_prefetch or self.b_decode_scale_reuse or self.b_channel_owner:
            return "pipeline"
        return "general"

    @property
    def lds_row_stride(self):
        return self.stage_k + (0 if self.b_lds_mode == "baseline" else 8)

    def lds_rows(self, rows):
        stride = self.lds_row_stride
        if self.b_lds_mode == "padding_swizzle":
            # Exchange logical row bits 0 and 2 in physical LDS.
            return (
                (2, 2, 2, rows // 8),
                (4 * stride, 2 * stride, stride, 8 * stride),
                stride,
            )
        return rows, stride, stride

    @property
    def wave_groups(self):
        return self.wave_groups_m * self.wave_groups_n

    @property
    def compute_threads(self):
        return 32 * self.waves_per_group_m * self.waves_per_group_n

    @property
    def threads(self):
        return self.compute_threads * self.wave_groups

    @property
    def lds_bytes(self):
        rows = (0 if self.left_in_registers else self.group_tile_m) + (
            0 if self.right_in_registers else self.group_tile_n
        )
        staging = 2 * self.lds_buffers * self.wave_groups * rows * self.lds_row_stride
        if self.split_k_in_workgroup:
            partials = 4 * (self.split_k - 1) * self.group_tile_m * self.group_tile_n * self.wave_groups
            return staging * self.split_k + partials
        return staging

    def kernel_args(self):
        """Positional launch arguments shared by runtime dispatch and prebuild."""
        return (
            self.group_tile_m,
            self.group_tile_n,
            self.stage_k,
            self.waves_per_group_m,
            self.waves_per_group_n,
            self.wave_groups_m,
            self.wave_groups_n,
            self.k_unroll,
            self.right_cache_modifier,
            self.left_cache_modifier,
            self.left_in_registers,
            self.right_in_registers,
            self.traversal_group_m,
            self.split_k,
            self.lds_rows(self.group_tile_m),
            self.lds_rows(self.group_tile_n),
            self.lds_buffers,
        )


def _can_reuse_two_scale_words(config, k):
    # Consecutive register slots must belong to one channel and one scale.
    # Lanes iterate linear words (K word major, N channel minor).
    return (
        k % 32 == 0
        and config.stage_k % 32 == 0
        and config.compute_threads in (config.group_tile_n, 2 * config.group_tile_n)
        and config.b_decode_prefetch
        and not config.right_in_registers
        and not config.b_scale_reuse4
    )


def _can_share_b_scale_table(config, k):
    threads = config.compute_threads
    return (
        k % 32 == 0
        and (config.stage_k, config.group_tile_n) in ((16, 2 * threads), (32, threads))
        # On gfx1151 with FlyDSL 0.5.5, the shared-table loop stalls at
        # unroll 1 in both single-split and grouped split-K schedules.
        and config.k_unroll > 1
        and not config.right_in_registers
        and not config.b_decode_prefetch
        and not config.b_decode_scale_reuse
        and not config.b_scale_reuse4
        and not config.b_decode_interleave
        and not config.b_channel_owner
    )


def _m_tile_quantum(config):
    quantum = 16 * config.waves_per_group_m
    if not config.left_in_registers:
        quantum = lcm(quantum, config.compute_threads // (config.stage_k // 8))
    return quantum


def _smaller_m_tail(config, m):
    block_m = config.group_tile_m * config.wave_groups_m
    remainder = m % block_m
    if config.split_k != 1 or m <= block_m or remainder == 0:
        return None
    quantum = _m_tile_quantum(config)
    smaller_tile = _ceildiv(remainder, quantum * config.wave_groups_m) * quantum
    if smaller_tile >= config.group_tile_m:
        return None
    return m - remainder, replace(config, group_tile_m=smaller_tile, split_m_tail=False)


def validate_config(
    config: MXFP4W4A16Config, shape: tuple[int, int, int], *, general_schedules=False
):
    if type(config.last_split_partial_bypass) is not bool:
        raise ValueError("last_split_partial_bypass must be a boolean")
    shift = config.column_shift_per_row
    if type(shift) is not int or shift < 0:
        raise ValueError("column_shift_per_row must be a nonnegative integer")
    if shift and (config.b_decode_prefetch or config.b_scale_reuse4 or config.b_decode_scale_reuse
                  or config.b_decode_interleave or config.b_channel_owner):
        raise ValueError("Column rotation requires the standard decoder")
    if shift and not general_schedules and (shape, shift) not in (
        ((4096, 5120, 6144), 20), ((2048, 5120, 6144), 20), ((512, 5120, 6144), 1),
    ):
        raise ValueError("Column shift requires a validated attention-output shape")
    bm, bn, bk = config.group_tile_m, config.group_tile_n, config.stage_k
    if any(value <= 0 for value in (bm, bn, bk)):
        raise ValueError("Group tile dimensions and stage_k must be positive")
    if len(shape) != 3 or any(value <= 0 for value in shape):
        raise ValueError("Shape must contain positive M,N,K")
    m, n, k = shape
    if config.last_split_partial_bypass and (
        (not general_schedules and shape != (4096, 96, 5120))
        or k % 32
        or config.split_k != 4
        or config.b_decode_prefetch
        or config.b_decode_scale_reuse
        or config.b_scale_reuse4
        or config.b_decode_interleave
        or config.b_channel_owner
        or config.shared_b_scale_table
        or config.compact_m_partials
        or config.column_shift_per_row
    ):
        raise ValueError("Last-split bypass requires ordinary split-K4 on complete K groups")
    allowed_splits = (1, 2, 4)
    if (n, k) == (96, 5120):
        # At small M the skinny GDN projection needs extra K parallelism.
        # Off-grid launches use the generic partial reduction for M tails.
        if m <= 32:
            allowed_splits += (20,)
        elif m <= 64:
            allowed_splits += (8,)
        elif m <= 128:
            allowed_splits += (8, 10)
    if general_schedules:
        # The fused reduction is generated for a constexpr split count.
        # Limit its unrolled epilogue and exclude counts exceeding the K stages.
        allowed_splits = range(1, min(32, (k + bk - 1) // bk) + 1)
    if config.split_k not in allowed_splits:
        raise ValueError(f"split_k for {shape} must be one of {allowed_splits}")
    allowed_threads = range(32, 257, 32) if general_schedules else (32, 64, 128, 256)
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
    if any(
        value not in (1, 2, 4) for value in (config.wave_groups_m, config.wave_groups_n)
    ):
        raise ValueError("Each wave-group dimension must be 1, 2, or 4")
    if config.wave_groups > 1 and config.compute_threads != 32:
        raise ValueError("Independent groups each contain exactly one wave32")
    if general_schedules and shift >= _ceildiv(n, bn * config.wave_groups_n):
        raise ValueError("Column rotation must be smaller than the output tile grid width")
    if config.k_unroll not in (1, 2, 4, 8, 16):
        raise ValueError("k_unroll must be 1, 2, 4, 8, or 16")
    if config.b_lds_mode not in B_LDS_MODES:
        raise ValueError(f"b_lds_mode must be one of {B_LDS_MODES}")
    if type(config.lds_buffers) is not int or config.lds_buffers not in (1, 2):
        raise ValueError("lds_buffers must be 1 or 2")
    if type(config.serpentine_traversal) is not bool:
        raise ValueError("serpentine_traversal must be a boolean")
    if type(config.two_accumulator_reduction) is not bool:
        raise ValueError("two_accumulator_reduction must be a boolean")
    if type(config.b_decode_prefetch) is not bool:
        raise ValueError("b_decode_prefetch must be a boolean")
    if type(config.split_k_in_workgroup) is not bool:
        raise ValueError("split_k_in_workgroup must be a boolean")
    if config.split_k_in_workgroup and (
        not general_schedules or k % 32
        or config.split_k < 2 or config.threads * config.split_k > 256
        or config.b_decode_prefetch or config.b_scale_reuse4 or config.b_decode_scale_reuse
        or config.b_decode_interleave or config.b_channel_owner or config.shared_b_scale_table
        or config.compact_m_partials or config.vector_m_partials or config.last_split_partial_bypass
        or config.two_accumulator_reduction
    ):
        raise ValueError("Workgroup split-K needs the standard decoder and at most 256 total threads")
    if type(config.b_scale_reuse4) is not bool:
        raise ValueError("b_scale_reuse4 must be a boolean")
    if type(config.b_decode_scale_reuse) is not bool:
        raise ValueError("b_decode_scale_reuse must be a boolean")
    if config.fragment_major_lds not in ("", "a", "b", "both"):
        raise ValueError("Select A, B, or both operands for fragment-major LDS")
    if config.fragment_major_lds and (
        not general_schedules or not config.b_decode_scale_reuse
        or (config.fragment_major_lds in ("a", "both") and config.left_in_registers)
    ):
        raise ValueError("Fragment-major LDS needs staged operands in the general two-word B decoder")
    if type(config.wmma_a_chunk) is not int or config.wmma_a_chunk not in (0, 1, 2, 4):
        raise ValueError("WMMA A chunks contain 1, 2, or 4 row fragments per wave")
    rows_per_wave = bm // (16 * config.waves_per_group_m)
    if config.wmma_a_chunk and (
        not general_schedules or not config.b_decode_scale_reuse or config.left_in_registers
        or rows_per_wave % config.wmma_a_chunk
    ):
        raise ValueError("WMMA A chunks require staged A and whole row groups")
    if type(config.wmma_a_pipeline) is not bool or (
        config.wmma_a_pipeline and not 0 < config.wmma_a_chunk < rows_per_wave
    ):
        raise ValueError("Pipelined WMMA A needs at least two row chunks")
    if type(config.b_decode_interleave) is not bool:
        raise ValueError("b_decode_interleave must be a boolean")
    if type(config.cooperative_direct_b) is not bool:
        raise ValueError("cooperative_direct_b must be a boolean")
    if config.cooperative_direct_b and (
        not config.b_decode_interleave
        or not config.right_in_registers
        or bk != 32
        or config.waves_per_group_m != 1
        or config.waves_per_group_n not in (1, 2)
        or bn != 32 * config.waves_per_group_n
    ):
        raise ValueError("Cooperative direct B needs two columns per lane and a K32 stage")
    if config.shared_b_scale_table and not _can_share_b_scale_table(config, k):
        raise ValueError("A shared B scale table requires the channel-to-lane layout")
    hot_stages = config.right_cache_hot_stages
    phase_length = config.right_cache_phase_length
    if type(phase_length) is not int or phase_length not in (4, 8):
        raise ValueError("A B cache phase must contain four or eight stages")
    if type(hot_stages) is not int or not 0 <= hot_stages < phase_length:
        raise ValueError("The number of hot B stages must be smaller than the phase length")
    if hot_stages and (
        not config.shared_b_scale_table or config.right_cache_modifier != 4
        or bk != 32 or config.k_unroll % phase_length or config.last_split_partial_bypass
    ):
        raise ValueError("Cache phase selection requires shared B scales and a complete phase per unroll")
    if config.b_decode_interleave and general_schedules:
        if (
            k % 32
            or not config.right_in_registers
            or config.b_decode_prefetch
            or config.b_decode_scale_reuse
            or config.b_scale_reuse4
            or config.column_shift_per_row
            or config.last_split_partial_bypass
        ):
            raise ValueError("Interleaved decode needs word-major, register-resident B")
    if config.b_decode_interleave and not general_schedules:
        selected_m64 = MXFP4W4A16Config(
            group_tile_m=64, group_tile_n=32, stage_k=32,
            waves_per_group_m=1, waves_per_group_n=1, traversal_group_m=1,
            split_k=2, wave_groups_m=1, wave_groups_n=4, k_unroll=4,
            right_cache_modifier=4, left_cache_modifier=0,
            left_in_registers=False, right_in_registers=True,
            b_lds_mode="padding_swizzle", lds_buffers=1,
            b_decode_interleave=True,
        )
        allowed = {(64, 5120, 17408): selected_m64, (64, 5120, 6144): replace(selected_m64, wave_groups_n=2, right_cache_modifier=0)}
        allowed[(1024, 96, 5120)] = replace(selected_m64, stage_k=64, waves_per_group_n=2, wave_groups_n=1, split_k=4, k_unroll=2, right_cache_modifier=0)
        if shape == (64, 5120, 6144) and config.right_cache_modifier == 6:
            allowed[shape] = replace(allowed[shape], right_cache_modifier=6)
        allowed[(32, 5120, 6144)] = replace(selected_m64, group_tile_m=32, wave_groups_n=2, right_cache_modifier=4)
        allowed[(32, 16384, 5120)] = replace(selected_m64, group_tile_m=32, group_tile_n=64, waves_per_group_n=2, wave_groups_n=1, split_k=1, k_unroll=8, b_lds_mode="padding")
        allowed[(32, 96, 5120)] = MXFP4W4A16Config(
            group_tile_m=16, group_tile_n=16, stage_k=128,
            waves_per_group_m=1, waves_per_group_n=1, traversal_group_m=1,
            split_k=20, wave_groups_m=1, wave_groups_n=1, k_unroll=2,
            right_cache_modifier=0, left_cache_modifier=0,
            left_in_registers=True, right_in_registers=True,
            b_lds_mode="padding_swizzle", lds_buffers=1, b_decode_interleave=True,
        )
        allowed[(64, 96, 5120)] = replace(allowed[(32, 96, 5120)], split_k=8, traversal_group_m=2)
        if config != allowed.get(shape):
            raise ValueError("B decode interleave is restricted to exact validated configurations")
    if config.b_decode_scale_reuse and general_schedules:
        if not _can_reuse_two_scale_words(config, k):
            raise ValueError("B scale reuse requires two words from the same channel and scale")
    if config.b_decode_scale_reuse and not general_schedules:
        common_scale_reuse = (
            config.group_tile_n == 128 and config.stage_k == 32
            and config.waves_per_group_m == 2 and config.waves_per_group_n == 4
            and config.wave_groups_m == 1 and config.wave_groups_n == 1
            and config.split_k == 1
            and (config.k_unroll == 1 or (shape in ((4096, 5120, 17408), (2048, 34816, 5120), (1024, 34816, 5120), (4096, 34816, 5120)) and config.k_unroll == 2))
            and config.right_cache_modifier == 2 and config.left_cache_modifier == 0
            and not config.left_in_registers and not config.right_in_registers
            and config.b_lds_mode == "padding_swizzle" and config.lds_buffers == 1
            and config.b_decode_prefetch and not config.b_scale_reuse4
        )
        gate_scale_reuse = (
            shape in ((512, 34816, 5120), (1024, 34816, 5120), (2048, 34816, 5120), (4096, 34816, 5120))
            and config.group_tile_m == 256
        )
        down_scale_reuse = (shape == (4096, 5120, 17408) and config.group_tile_m == 320)
        qkvz_reuse = shape in ((512, 16384, 5120), (1024, 16384, 5120), (2048, 16384, 5120), (4096, 16384, 5120)) and config == MXFP4W4A16Config(
            serpentine_traversal=(shape == (4096, 16384, 5120) and config.k_unroll == 8 and config.serpentine_traversal),
            two_accumulator_reduction=False,
            b_decode_prefetch=True,
            group_tile_m=256,
            group_tile_n=128,
            stage_k=32,
            waves_per_group_m=4,
            waves_per_group_n=2,
            traversal_group_m=2 if shape == (512, 16384, 5120) and config.k_unroll == 8 and config.traversal_group_m == 2 else 1,
            split_k=1,
            wave_groups_m=1,
            wave_groups_n=1,
            k_unroll=8 if shape in ((512, 16384, 5120), (4096, 16384, 5120)) and config.k_unroll == 8 else 1,
            right_cache_modifier=2,
            left_cache_modifier=0,
            left_in_registers=False,
            right_in_registers=False,
            b_lds_mode='padding_swizzle',
            lds_buffers=1,
            b_decode_scale_reuse=True
        )
        attqkv_reuse = (
            shape in ((512, 14336, 5120), (1024, 14336, 5120), (2048, 14336, 5120), (4096, 14336, 5120))
            and config.group_tile_m == 256 and config.group_tile_n == 128
            and config.stage_k == 32 and config.waves_per_group_m == 2
            and config.waves_per_group_n == 4 and config.wave_groups_m == 1
            and config.wave_groups_n == 1 and config.split_k == 1
            and (config.k_unroll == 1 or (shape in ((512, 14336, 5120), (1024, 14336, 5120), (2048, 14336, 5120), (4096, 14336, 5120)) and config.k_unroll == 2)) and config.right_cache_modifier == 0
            and config.left_cache_modifier == 0 and not config.left_in_registers
            and not config.right_in_registers and config.b_lds_mode == "padding_swizzle"
            and config.lds_buffers == 1 and config.b_decode_prefetch
            and not config.b_scale_reuse4
        )
        down_small_reuse = False
        if shape in ((256, 5120, 17408), (512, 5120, 17408), (1024, 5120, 17408)):
            expected_down = {
                (256, 5120, 17408): MXFP4W4A16Config(b_decode_prefetch=True, b_decode_scale_reuse=True, b_lds_mode="padding", group_tile_m=256, group_tile_n=128, stage_k=64, waves_per_group_m=2, waves_per_group_n=4, k_unroll=2, right_cache_modifier=4),
                (512, 5120, 17408): MXFP4W4A16Config(b_decode_prefetch=True, b_decode_scale_reuse=True, b_lds_mode="padding", group_tile_m=256, group_tile_n=128, stage_k=64, waves_per_group_m=2, waves_per_group_n=4, k_unroll=2, right_cache_modifier=2),
                (1024, 5120, 17408): MXFP4W4A16Config(b_decode_prefetch=True, b_decode_scale_reuse=True, b_lds_mode="padding_swizzle", group_tile_m=256, group_tile_n=128, stage_k=64, waves_per_group_m=2, waves_per_group_n=4, k_unroll=2, right_cache_modifier=2),
            }
            down_config = expected_down[shape]
            down_config = replace(down_config, left_cache_modifier=0, left_in_registers=False, right_in_registers=False, traversal_group_m=1, split_k=1, wave_groups_m=1, wave_groups_n=1, lds_buffers=1, serpentine_traversal=False, two_accumulator_reduction=False, b_scale_reuse4=False)
            down_small_reuse = config == down_config
        down_2048_reuse = shape == (2048, 5120, 17408) and config == MXFP4W4A16Config(
            b_decode_prefetch=True,
            b_decode_scale_reuse=True,
            b_lds_mode='padding_swizzle',
            b_scale_reuse4=False,
            group_tile_m=256,
            group_tile_n=128,
            k_unroll=2,
            lds_buffers=1,
            left_cache_modifier=0,
            left_in_registers=False,
            right_cache_modifier=2,
            right_in_registers=False,
            serpentine_traversal=False,
            split_k=1,
            stage_k=64,
            traversal_group_m=1,
            two_accumulator_reduction=False,
            wave_groups_m=1,
            wave_groups_n=1,
            waves_per_group_m=2,
            waves_per_group_n=4,
        )
        reuse_m128 = (
            (shape == (128, 5120, 17408)
             and (config.waves_per_group_m, config.waves_per_group_n) in ((4, 1), (2, 2))
             and replace(config, waves_per_group_m=4, waves_per_group_n=1) == MXFP4W4A16Config(
                group_tile_m=128,
                group_tile_n=128,
                stage_k=32,
                waves_per_group_m=4,
                waves_per_group_n=1,
                k_unroll=1,
                split_k=2,
                right_cache_modifier=4,
                left_cache_modifier=0,
                left_in_registers=False,
                b_decode_prefetch=True,
                b_decode_scale_reuse=True,
                b_lds_mode='padding_swizzle',
            ))
            or (shape == (128, 34816, 5120) and config.right_cache_modifier in (2, 6)
             and replace(config, right_cache_modifier=2) == MXFP4W4A16Config(
                group_tile_m=128,
                group_tile_n=128,
                stage_k=32,
                waves_per_group_m=1,
                waves_per_group_n=4,
                k_unroll=1,
                split_k=1,
                right_cache_modifier=2,
                left_cache_modifier=0,
                left_in_registers=False,
                b_decode_prefetch=True,
                b_decode_scale_reuse=True,
                b_lds_mode='padding_swizzle',
            ))
        )
        attention_qkv_m128_reuse = shape == (128, 14336, 5120) and config in (
            MXFP4W4A16Config(
                group_tile_m=128, group_tile_n=128, stage_k=32,
                waves_per_group_m=1, waves_per_group_n=4, split_k=1, k_unroll=1,
                right_cache_modifier=0, left_cache_modifier=0, left_in_registers=False,
                b_lds_mode="padding_swizzle", b_decode_prefetch=True, b_decode_scale_reuse=True,
            ),
            MXFP4W4A16Config(
                group_tile_m=128, group_tile_n=256, stage_k=32,
                waves_per_group_m=2, waves_per_group_n=4, split_k=1, k_unroll=2,
                right_cache_modifier=0, left_cache_modifier=0, left_in_registers=False,
                b_lds_mode="padding_swizzle", b_decode_prefetch=True, b_decode_scale_reuse=True,
            ),
        )
        if not (attention_qkv_m128_reuse or reuse_m128 or down_small_reuse or down_2048_reuse or qkvz_reuse or attqkv_reuse or (common_scale_reuse and (gate_scale_reuse or down_scale_reuse))):
            raise ValueError("b_decode_scale_reuse is restricted to individually validated selections")
    if config.b_scale_reuse4 and (
        bk != 32
        or bn != config.compute_threads
        or k % 32
        or config.right_in_registers
        or (
            not general_schedules and (
                shape != (1, 5120, 6144)
                or bm != 16
                or bn != 32
                or (config.wave_groups_m, config.wave_groups_n) != (1, 4)
                or config.split_k != 4
                or config.b_decode_prefetch
            )
        )
    ):
        raise ValueError("Four-word B scale reuse requires one channel per lane and a K32 stage")
    if config.b_channel_owner not in ("", "lower", "upper"):
        raise ValueError("Unknown B channel ownership layout")
    if config.b_channel_owner and (
        not general_schedules
        or bk != 32
        or k % 32
        or config.compute_threads != 2 * bn
        or config.right_in_registers
        or config.b_decode_scale_reuse
        or config.b_scale_reuse4
        or config.b_decode_interleave
    ):
        raise ValueError("Channel ownership requires a K32 stage and two lanes per B channel")
    if config.hoist_b_scale_guard and not (config.b_channel_owner or config.b_scale_reuse4) and (
        not general_schedules or k % 32 or config.right_in_registers or config.b_decode_prefetch
        or config.b_decode_scale_reuse or config.b_decode_interleave or config.shared_b_scale_table
        or config.last_split_partial_bypass or config.column_shift_per_row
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
    if config.split_m_tail and (not general_schedules or _smaller_m_tail(config, m) is None):
        raise ValueError("The schedule has no smaller aligned M tail")
    if config.compact_m_partials and (
        not general_schedules
        or not 1 <= m <= 8
        or k % 32
        or bm != 16
        or config.compute_threads != 32
        or config.wave_groups_m != 1
        or config.split_k == 1
        or config.two_accumulator_reduction
        or config.b_decode_prefetch
        or config.b_decode_interleave
        or config.b_channel_owner
    ):
        raise ValueError("Compact partials need a single-wave M16 split-K tile and tiny M")
    if type(config.vector_m_partials) is not bool:
        raise ValueError("vector_m_partials must be a boolean")
    if config.vector_m_partials and (
        not config.compact_m_partials or m not in (4, 8) or bn != 16 or config.b_scale_reuse4
    ):
        raise ValueError("Vector compact partials require four or eight rows, an N16 tile and the standard decoder")
    if type(config.fence_stage_loads) is not bool:
        raise ValueError("fence_stage_loads must be a boolean")
    if config.fence_stage_loads and (
        not general_schedules
        or (config.b_decode_prefetch and not config.b_scale_reuse4)
        or config.b_decode_scale_reuse
        or config.b_decode_interleave
        or config.b_channel_owner
        or config.last_split_partial_bypass
    ):
        raise ValueError("The stage load fence requires the standard general decoder")
    return config


_FIELD_TYPES = {field.name: field.type for field in fields(MXFP4W4A16Config)}
_REQUIRED_FIELDS = _FIELD_TYPES.keys() - {
    "lds_buffers", "serpentine_traversal", "two_accumulator_reduction",
    "b_decode_prefetch", "b_scale_reuse4", "shared_b_scale_table", "b_decode_scale_reuse",
    "fragment_major_lds", "wmma_a_chunk", "wmma_a_pipeline",
    "b_decode_interleave", "cooperative_direct_b", "b_channel_owner", "hoist_b_scale_guard",
    "split_m_tail", "compact_m_partials", "vector_m_partials", "column_shift_per_row",
    "last_split_partial_bypass", "fence_stage_loads", "split_k_in_workgroup",
    "right_cache_hot_stages", "right_cache_phase_length",
}


def _valid_tuned_fields(values):
    return (
        isinstance(values, dict)
        and _REQUIRED_FIELDS <= values.keys() <= _FIELD_TYPES.keys()
        and all(type(value) is _FIELD_TYPES[name] for name, value in values.items())
    )


@lru_cache(maxsize=128)
def _read_tuned_configs(arch: str, n: int, k: int):
    path = (
        _CONFIG_DIR
        / arch
        / "gemm"
        / "gemm_mxfp4_w4a16"
        / f"{_CONFIG_NAME}-N={n}-K={k}.json"
    )
    try:
        with path.open(encoding="utf-8") as handle:
            rows = json.load(handle)
    except FileNotFoundError:
        return {}

    configs = {}
    for key, values in rows.items():
        prefix, sep, value = key.rpartition("_")
        if prefix != "M_EQ" or not sep or not value.isdecimal() or int(value) < 1:
            raise ValueError(f"{path}: invalid row key {key!r}")
        if not _valid_tuned_fields(values):
            raise ValueError(f"{path}: invalid config fields for {key}")
        m = int(value)
        configs[m] = validate_config(MXFP4W4A16Config(**values), (m, n, k))
    return configs


def _ceildiv(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _heuristic_config(m: int, n: int, k: int, cu_count: int) -> MXFP4W4A16Config:
    if m <= 16:
        tiles = (
            (16, 256, 1, 4),
            (16, 128, 1, 2),
            (16, 64, 1, 1),
            (16, 32, 1, 1),
            (16, 16, 1, 1),
        )
    elif m < 128 or n < 128:
        tiles = ((32, 128, 1, 4), (32, 64, 1, 2), (16, 32, 1, 1), (16, 16, 1, 1))
    else:
        tiles = (
            (128, 128, 2, 2),
            (64, 128, 2, 2),
            (32, 64, 1, 2),
            (16, 32, 1, 1),
            (16, 16, 1, 1),
        )

    for bm, bn, wm, wn in tiles:
        workgroups = _ceildiv(m, bm) * _ceildiv(n, bn)
        if bn <= n and workgroups >= cu_count:
            break

    stage_k = 16 if k <= 16 else 32
    k_stages = _ceildiv(k, stage_k)
    a_staging_rows = 32 * wm * wn // (stage_k // 8)
    split_k = 1
    for splits in (2, 4):
        if workgroups * split_k >= cu_count or splits > k_stages:
            break
        split_k = splits
    return validate_config(
        replace(
            MXFP4W4A16Config(),
            group_tile_m=bm,
            group_tile_n=bn,
            stage_k=stage_k,
            waves_per_group_m=wm,
            waves_per_group_n=wn,
            split_k=split_k,
            k_unroll=2 if m < 128 else 4,
            left_in_registers=bm == 16 or bm % a_staging_rows != 0,
        ),
        (m, n, k),
    )


def _transfer_config(config, shape):
    """Use the measured schedule or its legal generic reduction and decoder."""
    try:
        return validate_config(config, shape)
    except ValueError:
        portable = replace(
            config,
            split_k=min(config.split_k, 4),
            b_decode_interleave=False,
            b_decode_scale_reuse=False,
            b_scale_reuse4=False,
            last_split_partial_bypass=False,
            column_shift_per_row=0,
        )
        try:
            return validate_config(portable, shape)
        except ValueError:
            return None


@lru_cache(maxsize=None)
def _read_transfer_ranges(arch):
    path = _CONFIG_DIR / arch / "gemm" / "gemm_mxfp4_w4a16" / "transfer_ranges.json"
    try:
        with path.open(encoding="utf-8") as handle:
            records = json.load(handle)
    except FileNotFoundError:
        return {}
    return {
        tuple(map(int, key.split("x"))): tuple(zip(*intervals))
        for key, intervals in records.items()
    }


@lru_cache(maxsize=256)
def select_mxfp4_w4a16_config(
    arch: str, m: int, n: int, k: int, cu_count: int
) -> MXFP4W4A16Config:
    """Prefer exact rows, then legal same-projection transfers, then the device heuristic."""
    if arch not in SUPPORTED_ARCHS:
        raise ValueError(f"Unsupported MXFP4 W4A16 target {arch!r}")
    if min(m, n, k, cu_count) < 1:
        raise ValueError("M, N, K and the compute-unit count must be positive")
    if cu_count == _TUNED_CU_COUNTS.get(arch):
        rows = _read_tuned_configs(arch, n, k)
        measured = rows.get(m)
        if measured is not None:
            return measured
        if rows and m <= 8191:
            ranges = _read_transfer_ranges(arch).get((n, k))
            if ranges:
                ends, anchors = ranges
                anchor = anchors[bisect_left(ends, m)]
                # Zero selects the device heuristic. Every other entry is
                # the M of a measured config for this projection.
                if anchor in rows:
                    candidate = _transfer_config(rows[anchor], (m, n, k))
                    if candidate is not None:
                        return candidate
    return _heuristic_config(m, n, k, cu_count)
