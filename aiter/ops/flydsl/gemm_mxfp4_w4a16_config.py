# SPDX-License-Identifier: MIT

"""Shape-based scheduling and validation for RDNA MXFP4 GEMM."""

from dataclasses import dataclass, replace
from functools import lru_cache
from math import lcm

SUPPORTED_ARCHS = ("gfx1151",)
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
        """Derive the kernel from the schedule."""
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
    config: MXFP4W4A16Config, shape: tuple[int, int, int]
):
    if type(config.last_split_partial_bypass) is not bool:
        raise ValueError("last_split_partial_bypass must be a boolean")
    shift = config.column_shift_per_row
    if type(shift) is not int or shift < 0:
        raise ValueError("column_shift_per_row must be a nonnegative integer")
    if shift and (config.b_decode_prefetch or config.b_scale_reuse4 or config.b_decode_scale_reuse
                  or config.b_decode_interleave or config.b_channel_owner):
        raise ValueError("Column rotation requires the standard decoder")
    bm, bn, bk = config.group_tile_m, config.group_tile_n, config.stage_k
    if any(value <= 0 for value in (bm, bn, bk)):
        raise ValueError("Group tile dimensions and stage_k must be positive")
    if len(shape) != 3 or any(value <= 0 for value in shape):
        raise ValueError("Shape must contain positive M,N,K")
    m, n, k = shape
    if config.last_split_partial_bypass and (
        k % 32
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
    if any(
        value not in (1, 2, 4) for value in (config.wave_groups_m, config.wave_groups_n)
    ):
        raise ValueError("Each wave-group dimension must be 1, 2, or 4")
    if config.wave_groups > 1 and config.compute_threads != 32:
        raise ValueError("Independent groups each contain exactly one wave32")
    if shift >= _ceildiv(n, bn * config.wave_groups_n):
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
        k % 32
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
        not config.b_decode_scale_reuse
        or (config.fragment_major_lds in ("a", "both") and config.left_in_registers)
    ):
        raise ValueError("Fragment-major LDS needs staged operands in the general two-word B decoder")
    if type(config.wmma_a_chunk) is not int or config.wmma_a_chunk not in (0, 1, 2, 4):
        raise ValueError("WMMA A chunks contain 1, 2, or 4 row fragments per wave")
    rows_per_wave = bm // (16 * config.waves_per_group_m)
    if config.wmma_a_chunk and (
        not config.b_decode_scale_reuse or config.left_in_registers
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
    if config.b_decode_interleave and (
        k % 32 or not config.right_in_registers or config.b_decode_prefetch
        or config.b_decode_scale_reuse or config.b_scale_reuse4
        or config.column_shift_per_row or config.last_split_partial_bypass
    ):
        raise ValueError("Interleaved decode needs word-major, register-resident B")
    if config.b_decode_scale_reuse and not _can_reuse_two_scale_words(config, k):
        raise ValueError("B scale reuse requires two words from the same channel and scale")
    if config.b_scale_reuse4 and (
        bk != 32
        or bn != config.compute_threads
        or k % 32
        or config.right_in_registers
    ):
        raise ValueError("Four-word B scale reuse requires one channel per lane and a K32 stage")
    if config.b_channel_owner not in ("", "lower", "upper"):
        raise ValueError("Unknown B channel ownership layout")
    if config.b_channel_owner and (
        bk != 32
        or k % 32
        or config.compute_threads != 2 * bn
        or config.right_in_registers
        or config.b_decode_scale_reuse
        or config.b_scale_reuse4
        or config.b_decode_interleave
    ):
        raise ValueError("Channel ownership requires a K32 stage and two lanes per B channel")
    if config.hoist_b_scale_guard and not (config.b_channel_owner or config.b_scale_reuse4) and (
        k % 32 or config.right_in_registers or config.b_decode_prefetch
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
    if config.split_m_tail and _smaller_m_tail(config, m) is None:
        raise ValueError("The schedule has no smaller aligned M tail")
    if config.compact_m_partials and (
        not 1 <= m <= 8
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
        (config.b_decode_prefetch and not config.b_scale_reuse4)
        or config.b_decode_scale_reuse
        or config.b_decode_interleave
        or config.b_channel_owner
        or config.last_split_partial_bypass
    ):
        raise ValueError("The stage load fence requires the standard general decoder")
    return config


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


def _narrow_config(m):
    # Few output columns leave too little grid parallelism. Reduce K within
    # the workgroup until there are enough rows for independent split tiles.
    if m <= 512:
        small = m <= 128
        return MXFP4W4A16Config(
            group_tile_m=16 if small else 32, group_tile_n=16,
            waves_per_group_n=1, split_k=8 if small else 4, k_unroll=2,
            right_cache_modifier=0, right_in_registers=m <= 256,
            split_k_in_workgroup=True,
        )
    if m <= 1024:
        return MXFP4W4A16Config(
            group_tile_m=48, group_tile_n=32, stage_k=32, traversal_group_m=10,
            k_unroll=2, left_cache_modifier=2, b_lds_mode="padding_swizzle",
            last_split_partial_bypass=True,
        )
    if m <= 2048:
        return MXFP4W4A16Config(
            group_tile_m=48, group_tile_n=96, k_unroll=1, left_cache_modifier=2,
            left_in_registers=False, right_in_registers=True,
        )
    return MXFP4W4A16Config(
        group_tile_m=32, group_tile_n=32, k_unroll=4, left_in_registers=False,
        right_in_registers=True, split_k_in_workgroup=True,
    )


def _decode_config(m, n, k, cu_count):
    bm = 16 if m <= 16 else 32 if m <= 32 else 64
    # With many independent output tiles, stream B in half-scale stages.
    if n >= 512 * cu_count:
        return MXFP4W4A16Config(
            group_tile_m=bm, group_tile_n=128 if bm == 16 else 64, stage_k=16,
            waves_per_group_n=4 if bm == 16 else 1, split_k=1,
            wave_groups_n=4 if bm == 32 else 1, k_unroll=1 if bm == 32 else 2,
            right_cache_modifier=4, shared_b_scale_table=bm == 64,
            b_lds_mode="padding_swizzle" if bm == 16 else "padding",
        )
    if bm == 64 and n >= 256 * cu_count:
        return MXFP4W4A16Config(
            group_tile_m=bm, group_tile_n=128, stage_k=32, waves_per_group_m=2,
            traversal_group_m=2, split_k=1, k_unroll=4, right_cache_modifier=4,
            shared_b_scale_table=True,
        )
    # Four waves cover a 128-column stripe. Split long reductions when
    # the number of stripes alone cannot fill multiple waves per CU.
    few_stripes = n < 256 * cu_count
    long_k = k >= 2 * n
    splits = 1
    if few_stripes:
        splits = 4 if bm == 16 else 2 if long_k or bm == 32 else 1
    if m <= 8 and splits > 1 and not long_k:
        return MXFP4W4A16Config(
            group_tile_n=32, stage_k=32, waves_per_group_n=1, wave_groups_n=4,
            k_unroll=2, b_scale_reuse4=True, compact_m_partials=True,
        )
    short_phase = bm == 64 or (bm == 32 and few_stripes and not long_k)
    return MXFP4W4A16Config(
        group_tile_m=bm, group_tile_n=32, stage_k=32, waves_per_group_n=1,
        wave_groups_n=2 if short_phase else 4, split_k=splits,
        k_unroll=4 if short_phase else 8, right_cache_modifier=4,
        shared_b_scale_table=True, compact_m_partials=m <= 2 and splits > 1,
        right_cache_hot_stages=3 if few_stripes and not long_k and bm == 16 else 1,
        right_cache_phase_length=4 if short_phase else 8,
    )


def _prefill_config(m, n, k, cu_count):
    wide = n >= 256 * cu_count
    long_k = k >= 2 * n
    swizzle = "padding_swizzle"
    if m <= 128:
        if n >= 512 * cu_count:
            return MXFP4W4A16Config(
                group_tile_m=128, stage_k=16, waves_per_group_m=2,
                waves_per_group_n=1, split_k=1, k_unroll=2,
                right_cache_modifier=0, b_lds_mode=swizzle,
            )
        # Up to three 128-column tiles per CU, let each lane decode
        # four words with one scale and double the workgroup width.
        if wide and n < 3 * 128 * cu_count:
            return MXFP4W4A16Config(
                group_tile_m=128, group_tile_n=256, stage_k=32,
                waves_per_group_m=2, waves_per_group_n=4, split_k=1,
                k_unroll=2, right_cache_modifier=4, left_in_registers=False,
                b_lds_mode=swizzle, b_decode_prefetch=True, b_scale_reuse4=True,
            )
        if wide:
            return MXFP4W4A16Config(
                group_tile_m=64, group_tile_n=128, stage_k=32, waves_per_group_m=2,
                split_k=1, k_unroll=2, right_cache_modifier=4,
                b_decode_prefetch=True, b_decode_scale_reuse=True,
            )
        return MXFP4W4A16Config(
            group_tile_m=128, group_tile_n=128, stage_k=32, waves_per_group_m=2,
            waves_per_group_n=2 if long_k else 4, split_k=2 if long_k else 1,
            k_unroll=1, right_cache_modifier=6, left_in_registers=False,
            b_lds_mode=swizzle, b_decode_prefetch=long_k, b_decode_scale_reuse=long_k,
        )

    # Rotate columns when the packed weight fits in the 32 MiB cache.
    tile = MXFP4W4A16Config(
        group_tile_m=256, group_tile_n=128, stage_k=32, waves_per_group_m=2,
        waves_per_group_n=4, split_k=1, left_in_registers=False, b_lds_mode=swizzle,
    )
    if m > 256 and n * k // 2 <= 32 * 1024**2 and not wide and not long_k:
        return replace(
            tile, k_unroll=1, column_shift_per_row=min(cu_count // 2, n // 256),
            right_cache_modifier=2 if 2048 <= m <= 4096 else 0,
            left_cache_modifier=4 if m < 4096 else 0,
        )
    tile = replace(tile, b_decode_prefetch=True, b_decode_scale_reuse=True)
    if m <= 256:
        if 3 * 128 * cu_count <= n < 4 * 128 * cu_count:
            return replace(
                tile, group_tile_m=128, group_tile_n=64, waves_per_group_m=4,
                waves_per_group_n=1, left_in_registers=True, k_unroll=2,
                right_cache_modifier=0,
            )
        return replace(
            tile, stage_k=32 if wide and n < 512 * cu_count else 64,
            k_unroll=2, right_cache_modifier=0 if wide else 4 if long_k else 6,
        )
    # Avoid a nearly empty final tile by sharing its rows across the grid.
    if m % 256 and m % 256 <= 32 and m <= 1024:
        return replace(
            tile, group_tile_m=288, group_tile_n=64, waves_per_group_n=2,
            k_unroll=1, right_cache_modifier=0 if long_k else 4,
            split_m_tail=0 < m % 288 <= 256,
            fragment_major_lds="b" if long_k else "",
            wmma_a_chunk=1 if long_k else 0, wmma_a_pipeline=long_k,
        )
    if long_k:
        if m > 2048:
            return replace(
                tile, group_tile_m=320, k_unroll=1, right_cache_modifier=6,
                split_m_tail=0 < m % 320 <= 256,
            )
        if m <= 512:
            return replace(tile, k_unroll=1, right_cache_modifier=0)
        if m <= 768:
            return replace(tile, k_unroll=2, traversal_group_m=2, right_cache_modifier=4)
        return replace(tile, stage_k=64, k_unroll=2, right_cache_modifier=6 if m > 1024 else 2)
    if m <= 512 and n >= 512 * cu_count:
        return replace(tile, k_unroll=1)
    return replace(
        tile, waves_per_group_m=4, waves_per_group_n=2,
        serpentine_traversal=True, right_cache_modifier=0 if m < 1024 else 2,
    )


@lru_cache(maxsize=256)
def select_mxfp4_w4a16_config(
    arch: str, m: int, n: int, k: int, cu_count: int
) -> MXFP4W4A16Config:
    """Choose a legal WMMA schedule using only problem and device geometry."""
    if arch not in SUPPORTED_ARCHS:
        raise ValueError(f"Unsupported MXFP4 W4A16 target {arch!r}")
    if min(m, n, k, cu_count) < 1:
        raise ValueError("M, N, K and the compute-unit count must be positive")
    if k % 32 or k < 1024 or n % 32 or (128 < n < 128 * cu_count):
        return _heuristic_config(m, n, k, cu_count)
    if n <= 128:
        config = _narrow_config(m)
    elif m <= 64:
        config = _decode_config(m, n, k, cu_count)
    else:
        config = _prefill_config(m, n, k, cu_count)
    return validate_config(config, (m, n, k))
