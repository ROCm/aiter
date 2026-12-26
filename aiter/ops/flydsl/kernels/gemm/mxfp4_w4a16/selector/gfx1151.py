# SPDX-License-Identifier: MIT

"""Dot2 and WMMA schedule selection tuned on gfx1151 (Radeon 8060S)."""

from dataclasses import replace

from ..kernel.common import _ceildiv
from ..kernel.dot2 import Rdna3Mxfp4W4a16Dot2Config
from ..kernel.general import Rdna3Mxfp4W4a16GeneralConfig
from ..kernel.pipeline import Rdna3Mxfp4W4a16PipelineConfig

Rdna3Mxfp4W4a16Config = (
    Rdna3Mxfp4W4a16Dot2Config | Rdna3Mxfp4W4a16GeneralConfig | Rdna3Mxfp4W4a16PipelineConfig
)


def _heuristic_config(m: int, n: int, k: int, cu_count: int) -> Rdna3Mxfp4W4a16Config:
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

    stage_k = 32
    k_stages = _ceildiv(k, stage_k)
    a_staging_rows = 32 * wm * wn // (stage_k // 8)
    split_k = 1
    for splits in (2, 4):
        if workgroups * split_k >= cu_count or splits > k_stages:
            break
        split_k = splits
    return Rdna3Mxfp4W4a16GeneralConfig(
        group_tile_m=bm,
        group_tile_n=bn,
        stage_k=stage_k,
        waves_per_group_m=wm,
        waves_per_group_n=wn,
        split_k=split_k,
        k_unroll=2 if m < 128 else 4,
        left_in_registers=bm == 16 or bm % a_staging_rows != 0,
    ).validate((m, n, k))


def _small_m_dot2(m, n, k, cu_count):
    if n <= 128:
        # Split K between lanes as well as waves. Use eight columns with
        # four unrolled scale blocks, then two blocks per lane as M grows.
        if 3072 <= k <= 8192 and k % 512 == 0:
            if m <= 2:
                waves = 8 if m == 1 and k >= 4096 and k % 1024 == 0 else k // 512
                return Rdna3Mxfp4W4a16Dot2Config(m, 8, waves, k_unroll=4)
            if n <= 96 or m <= 4:
                return Rdna3Mxfp4W4a16Dot2Config(m, 4, k // 512)
        return None

    # One column per lane. Leave long reductions and wide grids on WMMA.
    if n >= 256 * cu_count or k >= 2 * n or k > 8192 or k % 128:
        return None
    # For weights between a quarter and half of the 32 MiB cache, streaming
    # part of B balances a single hot layer with rotating layers. With fewer
    # than five tiles per CU, larger M needs six waves to hide those loads.
    weight_bytes = n * k * 17 // 32
    if 8 * 1024**2 < weight_bytes <= 16 * 1024**2:
        if m <= 4 or n >= 5 * 32 * cu_count:
            return Rdna3Mxfp4W4a16Dot2Config(m, 32, 4, right_cache_modifier=6)
        if k % (6 * 32) == 0:
            return Rdna3Mxfp4W4a16Dot2Config(m, 32, 6, right_cache_modifier=6)
    return Rdna3Mxfp4W4a16Dot2Config(m, 32, 4, right_cache_modifier=2)


def _narrow_config(m, n, k, cu_count):
    # Few output columns leave too little grid parallelism. Reduce K within
    # the workgroup until there are enough rows for independent split tiles.
    # Up to three row tiles leave most CUs idle. Split long, aligned
    # reductions into sixteen equal ranges while keeping both inputs in registers.
    if m <= 48 and n >= 96 and k >= 3072 and k % 512 == 0:
        return Rdna3Mxfp4W4a16GeneralConfig(
            group_tile_m=16, group_tile_n=16, stage_k=32,
            waves_per_group_n=1, split_k=16, k_unroll=1,
            right_cache_modifier=0, right_in_registers=True, split_k_mode="workgroup",
        )
    if m <= 512:
        small = m <= 128
        rows = 16 if small else 32
        # For a narrow grid, larger register tiles amortize the LDS reduction.
        # Avoid changing a grid that already fills one batch of CUs.
        columns = _ceildiv(n, 16)
        if 6 * columns <= cu_count < 8 * columns:
            larger = rows + 16
            tiles = _ceildiv(m, larger)
            blocks = _ceildiv(m, rows) * columns
            if (small and m > 48) or (
                not small and tiles <= 6 and (tiles <= 3 or blocks > cu_count)
            ):
                rows = larger
            # Replace four 32-row tiles with three 48-row tiles when K
            # partitions evenly. The smaller tile wins at 4K strides.
            if 96 < m <= 128 and k % 256 == 0 and k % 4096:
                rows = 48
        short_stage = small and rows == 48
        return Rdna3Mxfp4W4a16GeneralConfig(
            group_tile_m=rows, group_tile_n=16, stage_k=32 if short_stage else 64,
            waves_per_group_n=1, split_k=8 if small else 4, k_unroll=1 if short_stage else 2,
            right_cache_modifier=0, right_in_registers=m <= 256 or rows == 48,
            split_k_mode="workgroup",
        )
    if m <= 1024:
        return Rdna3Mxfp4W4a16GeneralConfig(
            group_tile_m=48, group_tile_n=32, stage_k=32, traversal_group_m=10,
            k_unroll=2, left_cache_modifier=2, lds_mode="swizzle",
            split_k_mode="bypass",
        )
    if m <= 2048:
        return Rdna3Mxfp4W4a16GeneralConfig(
            group_tile_m=48, group_tile_n=96, k_unroll=1, left_cache_modifier=2,
            left_in_registers=False, right_in_registers=True,
        )
    return Rdna3Mxfp4W4a16GeneralConfig(
        group_tile_m=32, group_tile_n=32, k_unroll=4, left_in_registers=False,
        right_in_registers=True, split_k_mode="workgroup",
    )


def _decode_config(m, n, k, cu_count):
    if m > 32 and n >= 256 * cu_count and (m <= 48 or n < 512 * cu_count):
        return _short_row_config(m, n, k, cu_count)
    bm = 16 if m <= 16 else 32 if m <= 32 else 64
    # At seven full 64-column tiles per SIMD, two waves per tile fill
    # two batches and each lane decodes all four words of its scale.
    if m == 64 and n % 64 == 0 and _ceildiv(n, 128 * cu_count) == 7:
        return Rdna3Mxfp4W4a16PipelineConfig(
            group_tile_m=64, group_tile_n=64, stage_k=32, waves_per_group_m=2,
            waves_per_group_n=1, split_k=1, k_unroll=2, right_cache_modifier=4,
            lds_mode="swizzle", b_decode_mode="prefetch4",
        )
    # With many independent output tiles, stream B in half-scale stages.
    if n >= 512 * cu_count:
        return Rdna3Mxfp4W4a16GeneralConfig(
            group_tile_m=bm, group_tile_n=128 if bm == 16 else 64, stage_k=16,
            waves_per_group_n=4 if bm == 16 else 1, split_k=1,
            wave_groups_n=4 if bm == 32 else 1, k_unroll=1 if bm == 32 else 2,
            right_cache_modifier=4, b_decode_mode="shared" if bm == 64 else "standard",
            hoist_b_scale_guard=m == 64,
            lds_mode="swizzle" if bm == 16 else "padding",
        )
    # Four waves cover a 128-column stripe. Split long reductions when
    # the number of stripes alone cannot fill multiple waves per CU.
    few_stripes = n < 256 * cu_count
    long_k = k >= 2 * n
    splits = 1
    if few_stripes:
        splits = 4 if bm == 16 else 2 if long_k or bm == 32 else 1
    if m <= 8 and splits > 1 and not long_k:
        return Rdna3Mxfp4W4a16GeneralConfig(
            group_tile_n=32, stage_k=32, waves_per_group_n=1, wave_groups_n=4,
            k_unroll=2, b_decode_mode="shared", split_k_mode="compact",
        )
    if m == 64 and few_stripes and long_k and k % 64 == 0:
        # Stream both partitions with two independent waves per block.
        # Retain the phased cache hints when a final K32 stage is empty.
        return Rdna3Mxfp4W4a16GeneralConfig(
            group_tile_m=64, group_tile_n=32, stage_k=32, waves_per_group_n=1,
            wave_groups_n=2, split_k=splits, k_unroll=2, right_cache_modifier=4,
            b_decode_mode="shared", hoist_b_scale_guard=True,
        )
    short_phase = bm == 64 or (bm == 32 and few_stripes and not long_k)
    return Rdna3Mxfp4W4a16GeneralConfig(
        group_tile_m=bm, group_tile_n=32, stage_k=32, waves_per_group_n=1,
        wave_groups_n=2 if short_phase else 4, split_k=splits,
        k_unroll=4 if short_phase else 8, right_cache_modifier=4,
        b_decode_mode="shared", split_k_mode="compact" if m <= 2 and splits > 1 else "global",
        right_cache_hot_stages=3 if few_stripes and not long_k and bm == 16 else 1,
    )


def _short_row_config(m, n, k, cu_count):
    # One B channel per lane and two SIMD32s per CU. Keeping seven waves
    # resident avoids a second batch on grids just over six waves per SIMD.
    rows = _ceildiv(m, 16) * 16
    waves = _ceildiv(n, 64 * cu_count)
    half_stage = rows == 112 or (rows == 80 and waves == 7)
    columns = 32 if rows == 80 and not half_stage else 64
    waves_m = 2 if rows in (64, 96) else 1
    hoist = m == 64 or half_stage or (
        rows == 96 and n >= 256 * cu_count
        and (waves <= 7 or _ceildiv(waves, 7) < _ceildiv(waves, 6))
    )
    # Two equal K partitions bring short grids up to five waves per SIMD.
    # The single-wave 80-row tile loses this benefit at 16K strides.
    split = (
        rows in (80, 96) and n <= 160 * cu_count and k >= 2 * n and k % 64 == 0
        and (rows != 80 or k % 16384 != 0)
    )
    return Rdna3Mxfp4W4a16GeneralConfig(
        group_tile_m=rows, group_tile_n=columns, stage_k=16 if half_stage else 32,
        waves_per_group_m=waves_m, waves_per_group_n=columns // (32 * waves_m),
        split_k=2 if split else 1, k_unroll=4 if rows == 64 and m < 64 else 2,
        right_cache_modifier=4, lds_mode="swizzle", b_decode_mode="shared",
        hoist_b_scale_guard=hoist,
    )


def _partial_grid_config(m, n, k, cu_count):
    # Share the rows across one or two workgroups instead of padding
    # each to 256. A 160-row tile needs four waves for aligned A staging.
    tiles_m = _ceildiv(m, 256)
    rows = _ceildiv(m, 32 * tiles_m) * 32
    columns = 64 if rows == 160 and tiles_m == 1 else 128
    blocks = tiles_m * _ceildiv(n, columns)
    # With 192 rows, A XOR reduces VGPR pressure on wide grids. On
    # narrower grids both padded layouts win with rotating weights.
    lds_mode = "swizzle"
    if rows == 192 and n >= 256 * cu_count:
        lds_mode = "xor_a" if n < 512 * cu_count else "xor_b"
    return Rdna3Mxfp4W4a16PipelineConfig(
        group_tile_m=rows, group_tile_n=columns,
        stage_k=32 if rows == 160 and tiles_m == 2 else 64,
        waves_per_group_m=4 if rows == 192 else 2, waves_per_group_n=2,
        traversal_group_m=4 if rows == 192 else 1,
        split_k=2 if blocks < 2 * cu_count and k >= 2 * n else 1,
        k_unroll=1 if rows == 192 else 2, left_in_registers=False,
        lds_mode=lds_mode, b_decode_mode="prefetch2",
    )


def _prefill_config(m, n, k, cu_count):
    wide = n >= 256 * cu_count
    long_k = k >= 2 * n
    if m <= 96:
        return _short_row_config(m, n, k, cu_count)
    if m <= 112:
        # A 112x64 tile stages 14,080 bytes. Each pair of CUs fits nine
        # such blocks, or twelve when loading A directly into registers.
        blocks = _ceildiv(n, 64)
        staged_capacity = 9 * cu_count // 2
        fewer_batches = _ceildiv(blocks, 6 * cu_count) < _ceildiv(blocks, staged_capacity)
        if wide and (
            n <= 384 * cu_count or (blocks > 5 * cu_count and fewer_batches)
        ):
            return _short_row_config(m, n, k, cu_count)
        # Each of seven waves handles one WMMA row fragment. Up to two
        # groups per CU fit with masked N loads. The full-width load path
        # uses more VGPRs and loses that occupancy advantage.
        if 384 * cu_count < n <= 448 * cu_count and n % 224:
            return Rdna3Mxfp4W4a16GeneralConfig(
                group_tile_m=112, group_tile_n=224, stage_k=32,
                waves_per_group_m=7, waves_per_group_n=1, split_k=1,
                k_unroll=2, right_cache_modifier=4, lds_mode="swizzle",
                b_decode_mode="shared", hoist_b_scale_guard=True,
            )
        # Split only when both K partitions fit in the same batch.
        split = k >= n and 2 * blocks <= staged_capacity
        if split or n >= 512 * cu_count or (not wide and not long_k):
            return Rdna3Mxfp4W4a16PipelineConfig(
                group_tile_m=112, group_tile_n=64, stage_k=32, waves_per_group_n=2,
                split_k=2 if split else 1, k_unroll=2 if split else 1,
                right_cache_modifier=4, left_in_registers=False, lds_mode="swizzle",
                b_decode_mode="prefetch4" if split else "prefetch2",
            )
    if m <= 128:
        if n >= 512 * cu_count:
            return Rdna3Mxfp4W4a16GeneralConfig(
                group_tile_m=128, stage_k=16, waves_per_group_m=2,
                waves_per_group_n=1, split_k=1, k_unroll=2,
                right_cache_modifier=0, lds_mode="swizzle", b_decode_mode="shared",
            )
        # Up to three 128-column tiles per CU, let each lane decode
        # four words with one scale and double the workgroup width.
        if wide and n < 3 * 128 * cu_count:
            return Rdna3Mxfp4W4a16PipelineConfig(
                group_tile_m=128, group_tile_n=256, stage_k=32,
                waves_per_group_m=2, waves_per_group_n=4, split_k=1,
                k_unroll=2, right_cache_modifier=4, left_in_registers=False,
                lds_mode="swizzle", b_decode_mode="prefetch4",
            )
        if wide:
            return Rdna3Mxfp4W4a16PipelineConfig(
                group_tile_m=128, group_tile_n=64, stage_k=32,
                waves_per_group_m=4, waves_per_group_n=1,
                split_k=1, k_unroll=2, right_cache_modifier=4, lds_mode="swizzle",
                b_decode_mode="prefetch2",
            )
        if not long_k or k % 64 == 0:
            # Load A in K16 fragments while both waves share one K32 B
            # stage. Keep the padded pipeline for unequal K partitions.
            return Rdna3Mxfp4W4a16GeneralConfig(
                group_tile_m=128, group_tile_n=64, stage_k=32,
                waves_per_group_m=2, waves_per_group_n=1, split_k=2 if long_k else 1,
                k_unroll=2, right_cache_modifier=4, lds_mode="swizzle",
                b_decode_mode="shared", hoist_b_scale_guard=True, fence_stage_loads=True,
            )
        return Rdna3Mxfp4W4a16PipelineConfig(
            group_tile_m=128, group_tile_n=128, stage_k=32, waves_per_group_m=2,
            waves_per_group_n=2, split_k=2, k_unroll=1, right_cache_modifier=6,
            left_in_registers=False, lds_mode="swizzle", b_decode_mode="prefetch2",
        )

    # With fewer than two workgroups per CU, the 192-row tile needs
    # a deep enough reduction to amortize a second K split.
    first_tile = 192 if wide or long_k else 160
    if k % 64 == 0 and n % 128 == 0 and (m <= first_tile or 288 < m <= 384):
        return _partial_grid_config(m, n, k, cu_count)

    # A 128-row pipeline can shrink its final tile in 32-row increments.
    # This avoids padding out a 256-row tile for short or uneven grids.
    tail = m % 256
    short = 192 < m <= 224 and wide
    tiny_tail = 0 < tail <= 32 and (m > 1024 or (m > 512 and not wide and not long_k))
    trim = short or 384 < m <= 448 or tiny_tail
    if trim or (512 < m < 2048 and 32 < tail <= 128):
        # At three to four column tiles per CU, halving the column
        # width gives enough workgroups to cover all 224 rows at once.
        single_tile = short and 3 * 128 * cu_count <= n < 4 * 128 * cu_count
        return Rdna3Mxfp4W4a16PipelineConfig(
            group_tile_m=224 if single_tile else 128, group_tile_n=64 if single_tile else 128,
            stage_k=32, waves_per_group_m=2, waves_per_group_n=2,
            traversal_group_m=1 if trim else 4,
            split_k=1, k_unroll=2, left_in_registers=False, lds_mode="swizzle",
            b_decode_mode="prefetch2",
            split_m_tail=trim and not single_tile,
        )

    # Rotate columns when the packed weight fits in the 32 MiB cache.
    if m > 256 and n * k // 2 <= 32 * 1024**2 and not wide and not long_k:
        return Rdna3Mxfp4W4a16GeneralConfig(
            group_tile_m=256, group_tile_n=128, stage_k=32, waves_per_group_m=2,
            waves_per_group_n=4, split_k=1, left_in_registers=False, lds_mode="swizzle",
            k_unroll=1, column_shift_per_row=min(cu_count // 2, n // 256),
            right_cache_modifier=2 if 2048 <= m <= 4096 else 0,
            left_cache_modifier=4 if m < 4096 else 0,
        )
    tile = Rdna3Mxfp4W4a16PipelineConfig(
        group_tile_m=256, group_tile_n=128, stage_k=32, waves_per_group_m=2,
        waves_per_group_n=4, split_k=1, left_in_registers=False, lds_mode="swizzle",
    )
    if m <= 256:
        if 3 * 128 * cu_count <= n < 4 * 128 * cu_count:
            return replace(
                tile, group_tile_m=128, group_tile_n=64, waves_per_group_m=4,
                waves_per_group_n=1, left_in_registers=True, k_unroll=2,
                right_cache_modifier=0,
            )
        stage_k = 32 if wide and n < 512 * cu_count else 64
        return replace(
            tile, stage_k=stage_k, lds_mode="xor_b" if stage_k == 64 else "swizzle",
            k_unroll=2, right_cache_modifier=0 if wide else 4 if long_k else 6,
        )
    # Avoid a nearly empty final tile by sharing its rows across the grid.
    if m % 256 and m % 256 <= 32 and m <= 1024:
        return replace(
            tile, group_tile_m=288, group_tile_n=64, waves_per_group_n=2,
            k_unroll=1, right_cache_modifier=0 if long_k else 4,
            split_m_tail=0 < m % 288 <= 256,
            wmma_a_pipeline=long_k,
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
        return replace(
            tile, stage_k=64, k_unroll=2, lds_mode="xor_b",
            right_cache_modifier=6 if m > 1024 else 2,
        )
    if m <= 512 and n >= 512 * cu_count:
        return replace(tile, k_unroll=1)
    return replace(
        tile, waves_per_group_m=4, waves_per_group_n=2,
        right_cache_modifier=0 if m < 1024 else 2,
    )


def select_config(m: int, n: int, k: int, cu_count: int) -> Rdna3Mxfp4W4a16Config:
    if k < 1024 or n % 32 or (128 < n < 128 * cu_count):
        return _heuristic_config(m, n, k, cu_count)
    if m <= 8:
        dot2 = _small_m_dot2(m, n, k, cu_count)
        if dot2 is not None:
            return dot2.validate((m, n, k))
    if n <= 128:
        config = _narrow_config(m, n, k, cu_count)
    elif m <= 64:
        config = _decode_config(m, n, k, cu_count)
    else:
        config = _prefill_config(m, n, k, cu_count)
    return config.validate((m, n, k))
