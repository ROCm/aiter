# SPDX-License-Identifier: MIT

"""Bounded geometry and schedule proposals for gfx1151 MXFP4 GEMM."""

from dataclasses import replace
from itertools import zip_longest

from . import gemm_mxfp4_w4a16_policy as policy
from .gemm_mxfp4_w4a16_config import MXFP4W4A16Config as Config
from .gemm_mxfp4_w4a16_config import _ceildiv, _heuristic_config, _m_tile_quantum, _smaller_m_tail


def _split_for_coverage(shape, config, cu_count, waves_per_cu, allowed):
    m, n, k = shape
    grid = _ceildiv(m, config.group_tile_m * config.wave_groups_m) * _ceildiv(n, config.group_tile_n * config.wave_groups_n)
    waves = grid * (config.threads // 32)
    stages = _ceildiv(k, config.stage_k)
    return min((split for split in allowed if split <= stages), key=lambda split: (
        abs(waves * split - waves_per_cu * cu_count)
        + cu_count * (_ceildiv(stages, split) * split - stages) / stages
    ))


def _narrow_tiles(shape, cu_count):
    m, n, k = shape
    if m <= 96:
        direct = Config(group_tile_n=16, stage_k=128, waves_per_group_n=1,
                        left_in_registers=True, right_in_registers=True, b_lds_mode="padding_swizzle")
        for groups in (1, 2):
            tile = replace(direct, wave_groups_n=groups, traversal_group_m=groups, left_cache_modifier=2)
            for coverage in (3, 5):
                split = _split_for_coverage(shape, tile, cu_count, coverage, range(1, 33))
                yield replace(tile, split_k=split, k_unroll=1)
            split = _split_for_coverage(shape, tile, cu_count, 4, range(1, 33))
            yield replace(tile, split_k=split, k_unroll=2, b_decode_interleave=k % 32 == 0)
        if m <= 32:
            # Sample one candidate per reduction and K stage before admitting
            # additional split counts and independent N groups.
            choices = dict(policy.narrow_split_k_candidates(shape, cu_count))
            first = {}
            for name, cfg in choices.items():
                if cfg.wave_groups_n == 1:
                    first.setdefault((cfg.stage_k, name.rsplit("-", 1)[1]), cfg)
            for bk in (128, 64):
                for reduction in ("vector", "ordinary", "scalar"):
                    cfg = first.get((bk, reduction))
                    if cfg is not None:
                        yield cfg
            yield from choices.values()
    if m > 32:
        bm = 48 if m >= 48 else 32
        cols = _ceildiv(n, 32)
        row_group = min(_ceildiv(m, bm), max(1, (3 * cu_count) // (4 * cols)))
        base = Config(group_tile_m=bm, group_tile_n=32, stage_k=64, waves_per_group_n=2,
                      left_in_registers=True, right_in_registers=True, k_unroll=2,
                      b_lds_mode="padding_swizzle")
        split = _split_for_coverage(shape, base, cu_count, 5, (1, 2, 4, 8, 16))
        for count in dict.fromkeys((split, 4, 8)):
            yield replace(base, split_k=count)
            yield replace(base, split_k=count, traversal_group_m=row_group, left_cache_modifier=2)
        staged = replace(base, split_k=4, right_in_registers=False, traversal_group_m=row_group,
                         left_cache_modifier=2)
        yield staged
        if m >= 256:
            yield replace(staged, last_split_partial_bypass=True)
            yield replace(base, group_tile_m=64, split_k=4, left_in_registers=False)
            full_n = 32 * _ceildiv(n, 32)
            if full_n <= 192:
                waves_n = 2 if full_n <= 96 else 4
                yield replace(base, group_tile_n=full_n, waves_per_group_n=waves_n, split_k=4,
                              b_lds_mode="padding", traversal_group_m=row_group * cols,
                              left_in_registers=False, right_cache_modifier=2, left_cache_modifier=2)
            compact = replace(base, group_tile_m=16, waves_per_group_n=1, split_k=4,
                              left_in_registers=False, lds_buffers=2, traversal_group_m=max(1, row_group // 2))
            yield replace(compact, last_split_partial_bypass=True, serpentine_traversal=True)
            yield replace(compact, split_k=1, lds_buffers=1, left_in_registers=True, right_in_registers=False,
                          b_decode_prefetch=True, b_decode_scale_reuse=True)


def _wide_short_rows(shape, cu_count):
    m, n, k = shape
    bm = 16 * _ceildiv(m, 16)
    packed_bytes = n * (4 * _ceildiv(k, 8) + _ceildiv(k, 32))
    cache = 4 if packed_bytes >= 24 * 2**20 else 2
    groups = 4 if m <= 32 else 2
    small = Config(group_tile_m=bm, group_tile_n=32, stage_k=32, waves_per_group_n=1,
                   wave_groups_n=groups, split_k=1, k_unroll=2, right_cache_modifier=cache)
    split = _split_for_coverage(shape, small, cu_count, 12, (1, 2, 4))
    for count in dict.fromkeys((split, 4 if split == 2 else 2)):
        tile = replace(small, split_k=count)
        yield replace(tile, shared_b_scale_table=True)
        yield replace(tile, b_scale_reuse4=True)
        if count == split:
            yield replace(tile, right_cache_modifier=2, shared_b_scale_table=True)
    short_k = replace(small, stage_k=16, group_tile_n=64, k_unroll=2)
    short_split = _split_for_coverage(shape, short_k, cu_count, 10, (1, 2, 4))
    yield replace(short_k, split_k=short_split, shared_b_scale_table=True)
    yield replace(short_k, split_k=short_split, k_unroll=4)
    for width in (128, 256):
        yield replace(short_k, group_tile_n=width, wave_groups_n=1, waves_per_group_n=4,
                      k_unroll=2 if width == 256 else 4, b_lds_mode="padding_swizzle")
    if m >= 17:
        direct = replace(small, group_tile_n=64, wave_groups_n=1, waves_per_group_n=2,
                         left_in_registers=False, right_in_registers=True, b_decode_interleave=k % 32 == 0,
                         k_unroll=4, right_cache_modifier=4)
        yield direct
        if n >= 64 * cu_count and k % 32 == 0:
            yield replace(direct, k_unroll=8, cooperative_direct_b=True)
        yield replace(small, wave_groups_n=2, split_k=2, shared_b_scale_table=True, b_lds_mode="padding_swizzle")
        balanced = replace(small, group_tile_m=64, group_tile_n=128, waves_per_group_m=2,
                           waves_per_group_n=2, wave_groups_n=1, k_unroll=4, traversal_group_m=2)
        yield replace(balanced, shared_b_scale_table=True)
        yield replace(balanced, right_cache_modifier=0)
        yield replace(small, wave_groups_n=1, stage_k=16, group_tile_n=64)
        wide = replace(small, wave_groups_n=1, group_tile_n=128, waves_per_group_n=4,
                       shared_b_scale_table=True, b_lds_mode="padding_swizzle")
        yield wide


def _wide_long_rows(shape, cu_count):
    m, n, k = shape
    # Align to the larger of a WMMA row fragment and the A producer quantum.
    bm = min(256, 64 * _ceildiv(m, 64))
    base = Config(group_tile_m=bm, group_tile_n=128, stage_k=32,
                  waves_per_group_m=2, waves_per_group_n=4, split_k=1, k_unroll=1, left_in_registers=False,
                  b_lds_mode="padding_swizzle")
    reuse = replace(base, b_decode_prefetch=True, b_decode_scale_reuse=True)
    yield reuse
    yield base
    yield replace(reuse, waves_per_group_m=4, waves_per_group_n=2)
    yield replace(reuse, right_cache_modifier=2)
    yield replace(reuse, right_cache_modifier=4, b_lds_mode="padding")
    yield replace(reuse, stage_k=64, k_unroll=2, right_cache_modifier=2 if m >= 1024 else 4)
    yield replace(reuse, group_tile_m=min(320, 64 * _ceildiv(m, 64)), right_cache_modifier=4)
    if k % 64 == 0:
        yield replace(base, group_tile_n=192, stage_k=64, b_lds_mode="padding")
    if m < 1024:
        short = replace(reuse, group_tile_m=min(224, 32 * _ceildiv(m, 32)), group_tile_n=64,
                        waves_per_group_n=2, right_cache_modifier=4)
        yield short
        yield replace(short, group_tile_m=32 * _ceildiv(m, 64))
        fit = replace(base, group_tile_m=min(256, 32 * _ceildiv(m, 32)), stage_k=64,
                      right_in_registers=True, b_lds_mode="padding", k_unroll=2, right_cache_modifier=2)
        yield fit
        activation = replace(base, group_tile_m=96, waves_per_group_n=2, left_in_registers=True)
        yield replace(activation, b_scale_reuse4=True)
        yield replace(reuse, group_tile_m=128, k_unroll=2, b_lds_mode="padding", right_cache_modifier=2)
    else:
        cols = _ceildiv(n, base.group_tile_n)
        if cols >= 4:
            yield replace(base, column_shift_per_row=cols // 2)
        yield replace(reuse, right_cache_modifier=2, k_unroll=8, serpentine_traversal=True)
        yield replace(base, right_cache_modifier=2, traversal_group_m=2)
    if _ceildiv(m, bm) * _ceildiv(n, base.group_tile_n) < cu_count:
        yield replace(reuse, split_k=2, k_unroll=2, right_cache_modifier=4)


def _full_width_narrow_tile(shape, config):
    m, n, _ = shape
    return (
        m >= 256 and 32 < n <= 192 and config.group_tile_m == 48
        and config.group_tile_n >= n and config.stage_k == 64
        and not config.left_in_registers and config.right_in_registers
    )


def _extra_narrow_tiles(shape, cu_count):
    m, n, k = shape
    if 16 < m <= 96:
        for groups in (1, 2):
            tile = Config(group_tile_n=16, stage_k=128, waves_per_group_n=1, wave_groups_n=groups,
                          traversal_group_m=groups, k_unroll=1, left_cache_modifier=2,
                          right_cache_modifier=0, right_in_registers=True, b_lds_mode="padding_swizzle")
            for coverage in (6, 5):
                split = _split_for_coverage(shape, tile, cu_count, coverage, range(1, 33))
                yield replace(tile, split_k=split)
                if coverage == 6 and k % (tile.stage_k * split) == 0:
                    yield replace(tile, split_k=split, k_unroll=2, left_cache_modifier=0,
                                  b_decode_interleave=True)
    if 32 < m <= 256:
        bm = 48 if m >= 48 else 32
        if _ceildiv(m, bm) * _ceildiv(n, 32) < cu_count:
            short = Config(group_tile_m=bm, group_tile_n=32, stage_k=32, waves_per_group_n=2,
                           right_in_registers=True, k_unroll=2, b_lds_mode="padding_swizzle")
            split = _split_for_coverage(shape, short, cu_count, 5, (1, 2, 4, 8, 16, 32))
            yield replace(short, split_k=split)
            yield replace(short, split_k=split, right_cache_modifier=0)
    if m >= 256 and 32 < n <= 192:
        for tile in _narrow_tiles(shape, cu_count):
            if _full_width_narrow_tile(shape, tile):
                # One column tile already covers N. A row group adds index work here.
                yield replace(tile, traversal_group_m=1, k_unroll=1)


def _extra_wide_tiles(shape, cu_count):
    m, n, k = shape
    if m <= 96 and _ceildiv(n, 64) >= 4 * cu_count:
        packed = n * (4 * _ceildiv(k, 8) + _ceildiv(k, 32))
        yield Config(group_tile_m=16 * _ceildiv(m, 16), group_tile_n=64, stage_k=16,
                     waves_per_group_n=1, split_k=1, k_unroll=2, shared_b_scale_table=True,
                     right_cache_modifier=4 if packed >= 24 * 2**20 else 2)
    if m <= 96:
        return
    bm = min(256, 64 * _ceildiv(m, 64))
    base = Config(group_tile_m=bm, group_tile_n=128, stage_k=32, waves_per_group_m=2,
                  waves_per_group_n=4, k_unroll=1, split_k=1, left_in_registers=False,
                  right_cache_modifier=0, b_lds_mode="padding_swizzle")
    reuse = replace(base, b_decode_prefetch=True, b_decode_scale_reuse=True)
    rows, cols = _ceildiv(m, bm), _ceildiv(n, base.group_tile_n)
    if rows * cols <= 2 * cu_count:
        yield replace(reuse, waves_per_group_n=2, split_k=2, right_cache_modifier=4)
    if m <= 192:
        activation_registers = replace(reuse, group_tile_m=64, waves_per_group_n=2, k_unroll=2,
                                       left_in_registers=True, b_lds_mode="padding", right_cache_modifier=2)
        yield activation_registers
        yield replace(activation_registers, split_k=2)
        if n >= 256 * cu_count:
            wide = replace(reuse, group_tile_n=256, k_unroll=2)
            yield replace(wide, b_decode_scale_reuse=False, b_scale_reuse4=True)
            yield wide
            stream = replace(base, group_tile_m=32 * _ceildiv(m, 32), group_tile_n=64,
                             stage_k=16, waves_per_group_n=1, k_unroll=2,
                             left_in_registers=True, b_lds_mode="padding", right_cache_modifier=4)
            yield stream
            yield replace(stream, right_cache_modifier=0)
    if m >= 2 * bm and cols >= 4:
        rotation = replace(base, column_shift_per_row=cols // 2, k_unroll=2)
        if _smaller_m_tail(rotation, m):
            yield replace(rotation, split_m_tail=True)
        yield rotation
        if (rows * bm - _ceildiv(m, 192) * 192) >= 0.04 * m:
            yield replace(reuse, group_tile_m=192, waves_per_group_m=4, waves_per_group_n=2,
                          right_cache_modifier=4)


def _can_prefetch_wmma_rows(config):
    return (
        config.b_decode_scale_reuse and not config.left_in_registers
        and config.group_tile_n == 64 and config.stage_k == 32 and config.k_unroll == 1
        and config.waves_per_group_m == config.waves_per_group_n == 2
        and config.group_tile_m >= 64 and config.wave_groups == config.split_k == 1
    )


def _operand_layout_candidates(shape, cu_count, initial):
    m, n, k = shape
    if n <= 256 or k % 32:
        return
    packed_bytes = n * (4 * _ceildiv(k, 8) + _ceildiv(k, 32))
    if 16 < m <= 96 and packed_bytes >= 24 * 2**20 and _ceildiv(n, 64) >= 10 * cu_count:
        short = Config(
            group_tile_m=16 * _ceildiv(m, 16), group_tile_n=64, stage_k=16,
            waves_per_group_n=1, wave_groups_n=4 if m <= 32 else 2,
            k_unroll=1, split_k=1, right_cache_modifier=4,
        )
        yield short
        yield replace(short, left_cache_modifier=2)
    if k >= 8192:
        for config in initial:
            if (
                config.b_decode_scale_reuse and not config.left_in_registers
                and config.group_tile_n <= 64 and config.stage_k == 32
                and config.group_tile_m * config.wave_groups_m < m <= 2 * config.group_tile_m * config.wave_groups_m
            ):
                yield replace(config, fragment_major_lds="b", right_cache_modifier=2)
                break
        if n <= 2 * k:
            for config in initial:
                if config.b_decode_scale_reuse and not config.left_in_registers and config.stage_k == 64:
                    yield replace(config, fragment_major_lds="b")
                    break
    for config in initial:
        rows = _ceildiv(m, config.group_tile_m * config.wave_groups_m)
        columns = _ceildiv(n, config.group_tile_n * config.wave_groups_n)
        if (
            rows >= 2 and columns >= 4 and config.split_k == 1 and config.stage_k == 32
            and not config.left_in_registers and not config.right_in_registers
            and not config.b_decode_prefetch
        ):
            yield replace(config, column_shift_per_row=columns // 2, left_cache_modifier=4, right_cache_modifier=0)
            break


def _row_reuse_candidates(shape, cu_count, initial, operand_layouts):
    m, n, k = shape
    if n <= 256 or k % 32:
        return
    for config in operand_layouts:
        if config.fragment_major_lds == "b" and _can_prefetch_wmma_rows(config):
            yield replace(config, wmma_a_chunk=1, wmma_a_pipeline=True)
            break
    wave_shapes = set()
    for config in initial:
        rows = _ceildiv(m, config.group_tile_m * config.wave_groups_m)
        columns = _ceildiv(n, config.group_tile_n * config.wave_groups_n)
        waves = config.waves_per_group_m, config.waves_per_group_n
        if (
            config.b_decode_scale_reuse and config.stage_k == 32 and config.split_k == 1
            and not config.left_in_registers and config.wave_groups == 1
            and 2 <= rows <= 4 and columns >= cu_count
            and waves not in wave_shapes
        ):
            wave_shapes.add(waves)
            yield replace(config, k_unroll=8, traversal_group_m=2)
            if len(wave_shapes) == 2:
                break
    for config in initial:
        if _can_prefetch_wmma_rows(config):
            yield replace(config, wmma_a_chunk=1, wmma_a_pipeline=True)
            break


def _legal_candidates(shape, candidates, limit, excluded=()):
    seen = set(excluded)
    kept = []
    for config in candidates:
        if config in seen or not policy._valid(config, shape):
            continue
        seen.add(config)
        kept.append(config)
        if len(kept) == limit:
            break
    return tuple(kept)


def initial_candidates(shape, cu_count, limit):
    """Return a diverse first pass requiring only shape and CU count."""
    m, n, _ = shape
    generic = policy.general_mxfp4_w4a16_candidates(shape, cu_count, limit=8)
    fallback = _heuristic_config(*shape, cu_count)
    if n <= 256:
        recipes = _narrow_tiles(shape, cu_count)
    elif m <= 96:
        recipes = _wide_short_rows(shape, cu_count)
    elif m <= 160:
        recipes = (c for pair in zip_longest(_wide_short_rows(shape, cu_count), _wide_long_rows(shape, cu_count))
                   for c in pair if c is not None)
    else:
        recipes = _wide_long_rows(shape, cu_count)
    # The inexpensive selector and a few analytically ranked options provide
    # coverage for shapes outside the measured recipe regimes.
    recipes = _legal_candidates(shape, recipes, max(1, limit - 4), (fallback,))
    return _legal_candidates(shape, (*recipes, fallback, *generic), limit)


def _additional_layouts(shape, cu_count, initial, limit):
    recipes = _extra_narrow_tiles if shape[1] <= 256 else _extra_wide_tiles
    previous = _legal_candidates(shape, recipes(shape, cu_count), limit, initial)
    remaining = limit - len(previous)
    if not remaining:
        return previous
    layouts = _legal_candidates(shape, _operand_layout_candidates(shape, cu_count, initial), remaining,
                                (*initial, *previous))
    baseline = (*previous, *layouts)
    remaining = limit - len(baseline)
    if not remaining:
        return baseline
    added = _legal_candidates(
        shape, _row_reuse_candidates(shape, cu_count, initial, layouts), remaining, (*initial, *baseline)
    )
    return (*baseline, *added)


def _workgroup_split_tiles(shape, cu_count):
    m, n, k = shape
    if n > 256 or k < 512 or k % 32:
        return
    if _ceildiv(m, 32) * _ceildiv(n, 16) > 3 * cu_count:
        return
    # A small output grid can assign the K partitions to waves in the same
    # workgroup and reduce in LDS without a global workspace or a second launch.
    direct = Config(group_tile_m=16, group_tile_n=16, stage_k=64, waves_per_group_n=1,
                    left_in_registers=True, right_in_registers=True, k_unroll=2,
                    split_k=4, split_k_in_workgroup=True)
    yield replace(direct, split_k=8)
    yield replace(direct, group_tile_m=32, stage_k=32, k_unroll=4)
    yield direct
    yield replace(direct, group_tile_n=32)


def additional_candidates(shape, cu_count, initial, limit=7):
    """Append bounded layout and workgroup split-K alternatives to the initial pool."""
    if limit < 1:
        return ()
    layouts = _additional_layouts(shape, cu_count, initial, limit)
    local = _legal_candidates(shape, _workgroup_split_tiles(shape, cu_count), 4, (*initial, *layouts))
    return (*layouts, *local)


def screening_row_mode(shape, config):
    if config.split_k_in_workgroup:
        return "tiles"
    if shape[0] <= 32 and shape[1] <= 256:
        return False
    if config.k_unroll == 1 and _full_width_narrow_tile(shape, config):
        return False
    if config.wmma_a_pipeline or (
        config.b_decode_scale_reuse and config.k_unroll == 8 and config.traversal_group_m == 2
        and shape[0] % (config.group_tile_m * config.wave_groups_m) == 0
    ):
        return "tiles"
    if (
        shape[0] == config.group_tile_m and config.wave_groups == config.split_k == 1
        and config.stage_k == 32 and not config.left_in_registers and not config.right_in_registers
        and not config.b_decode_prefetch
    ):
        # A full M tile can use the static staged loop from the first timing round.
        return "tiles"
    if config.stage_k == 16 and config.left_in_registers:
        # Static tile counts keep the short register-resident loop compact.
        return "tiles"
    return True


def _neighbors(shape, config):
    m, n, _ = shape
    if config.b_decode_scale_reuse:
        swizzled = replace(config, b_lds_mode="padding_swizzle")
        yield replace(swizzled, k_unroll=1, right_cache_modifier=0)
        yield replace(swizzled, k_unroll=2, right_cache_modifier=2)
        if m >= 2 * config.group_tile_m * config.wave_groups_m:
            yield replace(swizzled, k_unroll=8, serpentine_traversal=True, traversal_group_m=1)
            yield replace(swizzled, k_unroll=8)
    tail = _smaller_m_tail(config, m)
    if tail and config.group_tile_m - tail[1].group_tile_m >= 0.01 * _ceildiv(m, config.wave_groups_m):
        yield replace(config, split_m_tail=True)
        yield replace(config, split_m_tail=True, b_lds_mode="padding_swizzle")
    for modifier in (0, 2, 4):
        yield replace(config, right_cache_modifier=modifier)
    if n <= 256 and m >= 128:
        yield replace(config, traversal_group_m=1, left_cache_modifier=0, right_cache_modifier=0,
                      serpentine_traversal=False)
        if config.split_k == 4:
            yield replace(config, last_split_partial_bypass=True)
    elif m >= 256 and not config.b_decode_prefetch:
        cols = _ceildiv(n, config.group_tile_n * config.wave_groups_n)
        if cols >= 4:
            yield replace(config, column_shift_per_row=cols // 2, right_cache_modifier=0)
    yield replace(config, k_unroll=2)


def refinement_candidates(shape, cu_count, leaders, tried, limit):
    """Interleave neighbors of measured leaders to preserve alternate tiles."""
    neighbors = (c for group in zip_longest(*(_neighbors(shape, cfg) for cfg in leaders))
                 for c in group if c is not None)
    close = _legal_candidates(shape, neighbors, limit, tried)
    if len(close) >= limit:
        return close
    generic = policy.refine_general_mxfp4_w4a16_candidates(shape, cu_count, leaders, limit + len(leaders))
    return _legal_candidates(shape, (*close, *generic), limit, tried)


def _staged_workgroup_finalists(shape, cu_count):
    m, n, k = shape
    if n > 256 or k < 512 or k % 32 or _ceildiv(m, 32) * _ceildiv(n, 32) < cu_count:
        return
    staged_b = Config(group_tile_m=32, group_tile_n=16, stage_k=64, waves_per_group_n=1,
                      split_k=4, k_unroll=2, left_in_registers=True, split_k_in_workgroup=True)
    yield replace(staged_b, right_cache_modifier=0)
    yield replace(staged_b, lds_buffers=2)
    staged_a = replace(staged_b, group_tile_n=32, waves_per_group_n=2, left_in_registers=False,
                       right_in_registers=True, k_unroll=4)
    yield staged_a
    if _ceildiv(n, staged_a.group_tile_n) > 3:
        # Reuse each staged A tile across more output channels when the grid is large enough.
        for width, waves in ((48, 3), (64, 2)):
            wider = replace(staged_a, group_tile_n=width, waves_per_group_n=waves, stage_k=32, split_k=2)
            rows = _m_tile_quantum(wider)
            wider = replace(wider, group_tile_m=_ceildiv(staged_a.group_tile_m, rows) * rows)
            if _ceildiv(m, wider.group_tile_m) * _ceildiv(n, width) >= cu_count:
                yield wider


def geometry_finalists(shape, cu_count, ranked, incumbent):
    """Extend the measured shortlist along legal row, wave, and staging dimensions."""
    m, _, k = shape
    aligned, layouts = set(), set()
    kept_scale_reuse_tail = False
    kept_double_buffer = False
    for config in ranked:
        if not kept_scale_reuse_tail and config.b_scale_reuse4 and config.left_in_registers:
            tail = replace(config, split_m_tail=True)
            if policy._valid(tail, shape):
                yield tail
                kept_scale_reuse_tail = True
        if config.wave_groups != 1 or config.split_k != 1 or config.b_channel_owner:
            continue
        if m < config.group_tile_m and len(aligned) < 2:
            quantum = _m_tile_quantum(config)
            rows = _ceildiv(m, quantum) * quantum
            smaller = replace(config, group_tile_m=rows, split_m_tail=False)
            if rows < config.group_tile_m and smaller not in aligned and policy._valid(smaller, shape):
                aligned.add(smaller)
                yield smaller
        if (config.stage_k != 32 or not config.b_decode_scale_reuse or not config.b_decode_prefetch
                or config.left_in_registers or config.right_in_registers):
            continue
        if not kept_double_buffer:
            double = replace(config, lds_buffers=2)
            if policy._valid(double, shape):
                yield double
                kept_double_buffer = True
        layout = config.waves_per_group_m, config.waves_per_group_n
        if layout in layouts or len(layouts) == 2:
            continue
        layouts.add(layout)
        yield replace(config, k_unroll=2, right_cache_modifier=4)
        if m >= 4 * config.group_tile_m and k >= 32 * config.stage_k:
            base = replace(config, k_unroll=8, traversal_group_m=1, right_cache_modifier=2,
                           b_lds_mode="padding_swizzle")
            yield replace(base, serpentine_traversal=False)
            yield replace(base, serpentine_traversal=True)
    if incumbent.b_lds_mode == "padding":
        yield replace(incumbent, b_lds_mode="padding_swizzle")
    yield from _staged_workgroup_finalists(shape, cu_count)


def traversal_candidates(shape, config, cu_count):
    """Explore reuse along M when the weight footprint fits in the gfx1151 LLC.

    Launching neighboring M tiles on the same N columns trades activation
    locality for weight reuse. Pair each traversal with its cache policy.
    """
    m, n, k = shape
    if (config.split_k != 1 or config.wave_groups != 1 or config.split_m_tail
            or config.b_channel_owner or config.right_in_registers or config.left_in_registers
            or config.group_tile_m < 128 or config.stage_k != 32 or k % 32):
        return
    rows = _ceildiv(m, config.group_tile_m)
    columns = _ceildiv(n, config.group_tile_n)
    if rows < 2 or rows * columns < cu_count or n * (k // 32) * 17 > 32 * 1024**2:
        return
    for group in (2, 4, 1):
        if group > rows:
            continue
        for left, right in ((0, 4), (0, 2), (4, 0), (0, 0)):
            candidate = replace(
                config, column_shift_per_row=0, traversal_group_m=group,
                serpentine_traversal=False, left_cache_modifier=left, right_cache_modifier=right,
            )
            if candidate != config and policy._valid(candidate, shape):
                yield candidate


def cache_phase_candidates(shape, config, *, exhaustive=False):
    """Mix cached and streaming K stages for small shared-table tiles."""
    m, n, k = shape
    if m > 96 or n <= 256 or config.stage_k != 32 or not config.shared_b_scale_table:
        return
    for period in (4, 8):
        if k < period * config.stage_k:
            continue
        # Keep the eager shortlist bounded. The offline sweep tries every fraction.
        hot_counts = range(1, period) if exhaustive else ((1, 2) if period == 4 else (1, 3))
        for hot in hot_counts:
            candidate = replace(
                config, k_unroll=max(period, config.k_unroll), right_cache_modifier=4,
                right_cache_hot_stages=hot, right_cache_phase_length=period,
            )
            if candidate != config and policy._valid(candidate, shape):
                yield candidate
