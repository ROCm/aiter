# SPDX-License-Identifier: MIT

"""Shape-based search space and cost features for the gfx1151 MXFP4 selector."""

from collections import Counter
from dataclasses import replace
from functools import lru_cache
from heapq import heapify, heappop, heappush
from math import ceil, log2

from .gemm_mxfp4_w4a16_config import (
    MXFP4W4A16Config,
    _can_reuse_two_scale_words,
    _can_share_b_scale_table,
    _ceildiv,
    _smaller_m_tail,
    validate_config,
)


RANKER_SCHEMA = 6
SCHEDULE_RANKER_SCHEMA = 7


def schedule_features(shape, config, cu_count):
    m, n, k = shape
    bm, bn, bk = config.group_tile_m, config.group_tile_n, config.stage_k
    block_m = bm * config.wave_groups_m
    block_n = bn * config.wave_groups_n
    grid_m, grid_n = _ceildiv(m, block_m), _ceildiv(n, block_n)
    split = config.split_k
    grid = grid_m * grid_n * split
    padded_m, padded_n = grid_m * block_m, grid_n * block_n
    if config.split_m_tail:
        main_rows, tail = _smaller_m_tail(config, m)
        padded_m = main_rows + tail.group_tile_m * config.wave_groups_m
    stages_per_split = _ceildiv(k, bk * split)
    padded_k = stages_per_split * split * bk
    waves = config.threads // 32
    row_fragments = bm // (16 * config.waves_per_group_m)
    column_fragments = bn // (16 * config.waves_per_group_n)
    accumulators = row_fragments * column_fragments
    packed = n * (4 * _ceildiv(k, 8) + _ceildiv(k, 32))
    activation = 2 * m * k
    output = 2 * m * n
    a_reads = activation * grid_n * config.wave_groups_n
    b_reads = packed * grid_m * config.wave_groups_m
    words_per_lane = (
        column_fragments * (bk // 8) if config.right_in_registers
        else bn * (bk // 8) // config.compute_threads
    )
    if config.b_channel_owner:
        words_per_lane *= 2
    # Each lane holds eight FP32 values per WMMA accumulator. Direct
    # operands remain live in both the current and the incoming K stages.
    register_estimate = 32 + 8 * accumulators
    register_estimate += (
        row_fragments * bk if config.left_in_registers
        else bm * bk // (2 * config.compute_threads)
    )
    register_estimate += words_per_lane * (
        6 if config.right_in_registers or config.b_decode_prefetch else 3
    )
    partial_rows = padded_m
    if config.compact_m_partials:
        partial_rows = m if m == 1 else _ceildiv(m, 2) * 2
    return {
        "grid": grid,
        "waves": waves,
        "accumulators": accumulators,
        "stages_per_split": stages_per_split,
        "issued_flops": 2 * padded_m * padded_n * padded_k,
        "compulsory_bytes": packed + activation + output,
        "packed_bytes": packed,
        "a_read_bytes": a_reads,
        "b_read_bytes": b_reads,
        "b_words_per_lane": words_per_lane,
        "register_estimate": register_estimate,
        "partial_bytes": 8 * partial_rows * padded_n * split if split > 1 else 0,
        "lds_bytes": config.lds_bytes,
    }


def _estimated_time(shape, config, cu_count):
    features = schedule_features(shape, config, cu_count)
    waves = features["waves"]
    grid = features["grid"]
    occupancy = max(0.10, min(1.0, grid / cu_count, grid * waves / (4 * cu_count)))
    wave_imbalance = ceil(grid / cu_count) * cu_count / grid if grid >= cu_count else 1.0
    accumulator_reuse = min(1.0, (features["accumulators"] + 3) / 7)
    compute = features["issued_flops"] / (52e6 * occupancy * accumulator_reuse)
    compute *= 1 + 0.30 * (wave_imbalance - 1)
    # Cache-resident decode needs several independent waves to overlap the
    # short loads with scale decode. Latency dominates when the grid is sparse.
    memory_wave_target = 10 if shape[0] <= 16 and features["packed_bytes"] <= 24 * 2**20 else 4
    memory_occupancy = max(0.10, min(1, grid * waves / (memory_wave_target * cu_count)))
    memory = features["compulsory_bytes"] / (
        (880e3 if features["compulsory_bytes"] <= 24 * 2**20 else 228e3)
        * min(1, memory_occupancy * 1.5)
    )
    on_chip = (features["a_read_bytes"] + features["b_read_bytes"]) / 1.7e6
    stage_overhead = (
        0.008 * features["stages_per_split"] * max(1, grid * waves / (4 * cu_count))
    )
    decoder_overhead = (
        features["b_read_bytes"] / (2.5e6 if config.b_decode_scale_reuse else 1.7e6)
        * (1 + 0.20 * max(0, features["b_words_per_lane"] - 2))
    )
    if config.b_scale_reuse4:
        decoder_overhead *= 0.65
    if config.shared_b_scale_table:
        decoder_overhead *= 0.68
    if config.b_channel_owner:
        decoder_overhead *= 0.75
    if config.b_decode_prefetch:
        decoder_overhead *= 0.9
    if config.b_decode_interleave:
        decoder_overhead *= 0.9
    if config.cooperative_direct_b:
        decoder_overhead *= 0.8
    if shape[0] <= 16 and not config.left_in_registers:
        decoder_overhead += 0.10 * memory
    if config.stage_k == 32 and not config.right_in_registers:
        # K32 lets the staged WMMA operands use vector LDS reads.
        compute *= 0.96
    lds_pressure = max(0, (features["lds_bytes"] - 32768) / 32768)
    register_pressure = max(0, (features["register_estimate"] - 160) / 96)
    return (
        2.4 + max(compute, memory, on_chip)
        + stage_overhead + decoder_overhead
        + max(compute, memory) * (0.1 * lds_pressure + 0.65 * register_pressure**2)
        + features["partial_bytes"] / 390e3 + 0.09 * (config.split_k - 1)
        + (2.4 if config.split_m_tail else 0.0)
    )


def _splits(shape, config, cu_count):
    m, n, k = shape
    grid = (
        _ceildiv(m, config.group_tile_m * config.wave_groups_m)
        * _ceildiv(n, config.group_tile_n * config.wave_groups_n)
    )
    stages = _ceildiv(k, config.stage_k)
    counts = [1, 2, 4]
    if grid < 2 * cu_count:
        balanced = [
            split for split in range(1, min(stages, 32) + 1) if stages % split == 0
        ]
        counts.extend(
            min(balanced, key=lambda split: abs(split * grid - target * cu_count))
            for target in (1, 2, 3, 5)
        )
        counts.extend((3, 6, 8, 12, 16, 20))
    return tuple(
        split for split in dict.fromkeys(counts)
        if (split - 1) * _ceildiv(stages, split) < stages
    )


def _geometries(shape, candidate_tiles=None):
    m, n, k = shape
    k_sizes = (16, 32, 64, 128)
    by_output_tile = {}
    if candidate_tiles is not None:
        for bm, bn, bk in candidate_tiles:
            by_output_tile.setdefault((bm, bn), set()).add(bk)
    # Start with all WMMA multiples at small tiles. Use 32-row/column
    # increments for the large LDS-backed tiles.
    for bm in (*range(16, 129, 16), *range(160, 385, 32)):
        if bm > max(16, _ceildiv(m, 16) * 16):
            continue
        for bn in (*range(16, 129, 16), *range(160, 257, 32)):
            if bn > max(16, _ceildiv(n, 32) * 32):
                continue
            stages = k_sizes
            if candidate_tiles is not None:
                stages = tuple(bk for bk in k_sizes if bk in by_output_tile.get((bm, bn), ()))
                if not stages:
                    continue
            for wm, wn, gm, gn in (
                (1, 1, 1, 1), (1, 1, 1, 2), (1, 1, 1, 4), (1, 1, 2, 1),
                (1, 1, 4, 1), (1, 1, 2, 2), (1, 1, 4, 2), (1, 1, 2, 4),
                (1, 2, 1, 1), (2, 1, 1, 1), (1, 4, 1, 1), (2, 2, 1, 1),
                (4, 1, 1, 1), (2, 4, 1, 1), (4, 2, 1, 1), (1, 8, 1, 1), (8, 1, 1, 1),
            ):
                if bm % (16 * wm) or bn % (16 * wn):
                    continue
                if gm > _ceildiv(m, bm) or gn > _ceildiv(n, bn):
                    continue
                for bk in stages:
                    if bk > max(16, _ceildiv(k, 16) * 16):
                        continue
                    for a_reg, b_reg in ((False, False), (True, False), (False, True), (True, True)):
                        if a_reg and bm // wm * bk > 16 * 128:
                            continue
                        if b_reg and bn // wn * bk > 32 * 64:
                            continue
                        yield MXFP4W4A16Config(
                            group_tile_m=bm, group_tile_n=bn, stage_k=bk,
                            waves_per_group_m=wm, waves_per_group_n=wn,
                            wave_groups_m=gm, wave_groups_n=gn,
                            split_k=1, k_unroll=4 if m <= 32 and bk <= 32 else 2,
                            right_cache_modifier=2 if n * k >= 2**25 else 0,
                            left_in_registers=a_reg, right_in_registers=b_reg,
                            b_lds_mode="padding_swizzle",
                        )


def _valid(config, shape):
    try:
        validate_config(config, shape, general_schedules=True)
    except ValueError:
        return False
    return True


def narrow_split_k_candidates(shape, cu_count):
    """Offer independent N waves when the tiny output needs K parallelism."""
    m, n, k = shape
    if m > 32 or n > 256:
        return
    n_tiles = _ceildiv(n, 16)
    index = 0
    for bk in (64, 128):
        if k < bk:
            continue
        stages = _ceildiv(k, bk)
        for groups_n in (1, 2):
            waves_per_split = _ceildiv(m, 16) * _ceildiv(n_tiles, groups_n) * groups_n
            splits = sorted(range(2, min(32, stages) + 1), key=lambda split: (
                abs(waves_per_split * split - 3 * cu_count)
                + cu_count * (_ceildiv(stages, split) * split - stages) / stages
            ))
            count = 2 if m <= 8 and groups_n == 1 else 1
            for split in splits[:count]:
                config = MXFP4W4A16Config(
                    group_tile_m=16, group_tile_n=16, stage_k=bk,
                    waves_per_group_n=1, wave_groups_n=groups_n,
                    split_k=split, k_unroll=2, left_in_registers=False,
                    right_in_registers=True, b_lds_mode="padding",
                )
                variants = (
                    ("ordinary", replace(config, two_accumulator_reduction=True)),
                    ("scalar", replace(config, compact_m_partials=True)),
                    ("vector", replace(config, compact_m_partials=True, vector_m_partials=True)),
                )
                for label, trial in variants:
                    if _valid(trial, shape):
                        yield f"{index}-{label}", trial
                index += 1


def _representative_schedules(shape, cu_count):
    """Seed both narrow and wide tiles before ranking the rest of the search."""
    m, n, k = shape
    if n <= 256:
        bm = min(48, _ceildiv(m, 16) * 16)
        for bn in (16, 32):
            for bk in (32, 64, 128):
                for direct_b in (False, True):
                    config = MXFP4W4A16Config(
                        group_tile_m=bm, group_tile_n=bn, stage_k=bk,
                        waves_per_group_n=bn // 16, k_unroll=2,
                        right_cache_modifier=0, left_in_registers=not direct_b or bm == 16,
                        right_in_registers=direct_b, b_lds_mode="padding_swizzle",
                    )
                    for split in _splits(shape, config, cu_count):
                        yield replace(
                            config, split_k=split,
                            b_decode_interleave=direct_b and k % 32 == 0,
                        )
                        if m <= 8 and split > 1:
                            yield replace(config, split_k=split, compact_m_partials=True)
        if m >= 128:
            # Fewer N tiles reuse the activation for all of a narrow output.
            # Keep alternatives so N padding and register pressure can trade off.
            for bm in (32, 48, 64):
                for bn in (48, 64, 96, 128, 192, 256):
                    if bn > _ceildiv(n, 32) * 32:
                        continue
                    for wn in (1, 2, 4):
                        if bn % (16 * wn) or bn // wn > 48:
                            continue
                        for right_direct, unroll in ((True, 1), (False, 2)):
                            config = MXFP4W4A16Config(
                                group_tile_m=bm, group_tile_n=bn, stage_k=64,
                                waves_per_group_n=wn, k_unroll=unroll,
                                left_in_registers=not right_direct,
                                right_in_registers=right_direct,
                                traversal_group_m=4,
                            )
                            for split in _splits(shape, config, cu_count):
                                if split <= 8:
                                    yield replace(config, split_k=split)
            for bn in (16, 32):
                for groups_m in (1, 2, 4):
                    for direct_a, direct_b in ((True, False), (False, True)):
                        config = MXFP4W4A16Config(
                            group_tile_m=16, group_tile_n=bn, stage_k=64,
                            waves_per_group_n=1, k_unroll=2, wave_groups_m=groups_m,
                            left_in_registers=direct_a, right_in_registers=direct_b,
                        )
                        for split in _splits(shape, config, cu_count)[:4]:
                            yield replace(config, split_k=split)
                            yield replace(config, split_k=split, lds_buffers=2)
    elif m <= 32:
        if k % 32 == 0 and n * k < 2**25:
            for groups_n in (1, 2, 4):
                config = MXFP4W4A16Config(
                    group_tile_m=_ceildiv(m, 16) * 16,
                    group_tile_n=32, stage_k=32, waves_per_group_n=1,
                    wave_groups_n=groups_n, k_unroll=2, left_in_registers=True,
                    right_cache_modifier=2, b_scale_reuse4=True,
                )
                for split in _splits(shape, config, cu_count)[:3]:
                    yield replace(config, split_k=split)
                    if m <= 8 and split > 1:
                        yield replace(config, split_k=split, compact_m_partials=True)
        for bm in (16, 32):
            if bm > _ceildiv(m, 16) * 16:
                continue
            for bn in (32, 64, 128):
                for bk in (16, 32):
                    for modifier in (0, 2, 4):
                        config = MXFP4W4A16Config(
                            group_tile_m=bm, group_tile_n=bn, stage_k=bk,
                            waves_per_group_n=max(1, bn // 32), k_unroll=4,
                            left_in_registers=True, right_cache_modifier=modifier,
                        )
                        for split in _splits(shape, config, cu_count)[:3]:
                            yield replace(config, split_k=split)
                            if bk == 16 and n * k >= 2**25:
                                yield replace(
                                    config, split_k=split, k_unroll=2,
                                    left_cache_modifier=2, b_lds_mode="padding_swizzle",
                                )
    elif m <= 128:
        bm = _ceildiv(m, 16) * 16
        for bn in (32, 64):
            for groups_n in (1, 2, 4):
                config = MXFP4W4A16Config(
                    group_tile_m=bm, group_tile_n=bn, stage_k=32,
                    waves_per_group_n=1, wave_groups_n=groups_n,
                    k_unroll=4, left_in_registers=False, right_in_registers=True,
                    b_lds_mode="padding_swizzle", right_cache_modifier=4,
                    b_decode_interleave=k % 32 == 0,
                )
                for split in _splits(shape, config, cu_count)[:3]:
                    yield replace(config, split_k=split)
    else:
        for bm in (128, 192, 256, 320):
            if bm > _ceildiv(m, 32) * 32:
                continue
            for wn in (2, 4):
                for bk in (32, 64):
                    for unroll in (1, 2, 4):
                        config = MXFP4W4A16Config(
                            group_tile_m=bm, group_tile_n=128, stage_k=bk,
                            waves_per_group_m=8 // wn, waves_per_group_n=wn,
                            split_k=1, k_unroll=unroll, left_in_registers=False,
                            right_cache_modifier=2, b_lds_mode="padding_swizzle",
                            b_decode_prefetch=True,
                        )
                        yield replace(config, b_decode_scale_reuse=k % 32 == 0)


def _variants(shape, config, cu_count):
    yield config
    if _smaller_m_tail(config, shape[0]) is not None:
        yield replace(config, split_m_tail=True)
    for modifier in (0, 2, 4, 6):
        yield replace(config, right_cache_modifier=modifier)
    stages = _ceildiv(shape[2], config.stage_k * config.split_k)
    for unroll in (1, 2, 4, 8):
        if unroll < stages:
            yield replace(config, k_unroll=unroll)
    if not config.left_in_registers or not config.right_in_registers:
        yield replace(config, b_lds_mode="padding")
        yield replace(config, lds_buffers=2)
    if shape[0] >= config.group_tile_m * config.wave_groups_m * 2:
        yield replace(config, traversal_group_m=2)
        if shape[1] <= 256:
            tile_rows = _ceildiv(shape[0], config.group_tile_m * config.wave_groups_m)
            tile_columns = _ceildiv(shape[1], config.group_tile_n * config.wave_groups_n)
            traversal = min(tile_rows, max(1, (3 * cu_count) // (4 * tile_columns)))
            yield replace(config, traversal_group_m=traversal, left_cache_modifier=2)
    if not config.right_in_registers:
        prefetch = replace(config, b_decode_prefetch=True)
        yield prefetch
        if _can_reuse_two_scale_words(prefetch, shape[2]):
            reuse = replace(prefetch, b_decode_scale_reuse=True)
            yield reuse
            yield replace(reuse, right_cache_modifier=2)
            yield replace(reuse, k_unroll=1)
        if (
            shape[0] >= 128 and shape[2] % 32 == 0 and config.stage_k == 32
            and config.compute_threads == 2 * config.group_tile_n
        ):
            yield replace(
                config, b_channel_owner="lower", b_decode_scale_reuse=False,
                b_decode_prefetch=False,
            )
            yield replace(
                config, b_channel_owner="upper", b_decode_scale_reuse=False,
                b_decode_prefetch=True, hoist_b_scale_guard=False,
            )
        if (
            shape[2] % 32 == 0 and config.stage_k == 32
            and config.group_tile_n == config.compute_threads
        ):
            four_words = replace(
                config, b_decode_scale_reuse=False, b_scale_reuse4=True
            )
            yield four_words
            yield replace(four_words, b_decode_prefetch=True)
        if _can_share_b_scale_table(config, shape[2]):
            shared = replace(config, shared_b_scale_table=True)
            yield shared
            if shape[0] <= 8 and config.split_k > 1:
                yield replace(shared, compact_m_partials=True)
    elif shape[2] % 32 == 0:
        interleave = replace(config, b_decode_interleave=True)
        yield interleave
        yield replace(interleave, right_cache_modifier=4)
        yield replace(interleave, cooperative_direct_b=True)
    if config.split_k >= 8:
        yield replace(config, two_accumulator_reduction=True)
    if shape[0] <= 8 and config.split_k > 1:
        yield replace(config, compact_m_partials=True)
    if shape[0] >= 512 and shape[1] <= 256 and config.split_k == 4:
        yield replace(config, last_split_partial_bypass=True)


def _geometry_key(config):
    return (
        config.group_tile_m, config.group_tile_n, config.stage_k,
        config.waves_per_group_m, config.waves_per_group_n,
        config.wave_groups_m, config.wave_groups_n,
        config.left_in_registers, config.right_in_registers,
    )


def _family_key(config):
    return (
        config.stage_k, config.split_k > 4, config.wave_groups > 1,
        config.left_in_registers, config.right_in_registers,
        config.b_decode_prefetch, config.b_decode_scale_reuse,
        config.b_decode_interleave, config.b_scale_reuse4, config.cooperative_direct_b,
        config.split_m_tail, config.b_channel_owner,
        config.compact_m_partials, config.shared_b_scale_table, config.last_split_partial_bypass,
    )


def _diverse_shortlist(scored, limit, alternates):
    per_family = Counter()
    per_geometry = Counter()
    per_tiles = Counter()
    per_split = Counter()
    candidates = []
    pool = [
        (
            cost, index, cost, config, _family_key(config), _geometry_key(config),
            (config.group_tile_m, config.group_tile_n),
        )
        for index, (config, cost) in enumerate(scored)
    ]
    heapify(pool)
    while pool and len(candidates) < limit:
        old_cost, index, base, config, family, geometry, tiles = heappop(pool)
        cost = base * (
            1.0 + 0.15 * per_family[family]
            + alternates * per_geometry[geometry]
            + 0.12 * per_tiles[tiles]
            + 0.05 * per_split[config.split_k]
        )
        # Diversity penalties only increase. A stale score is therefore a
        # lower bound and need only be refreshed when it reaches the top.
        if cost > old_cost:
            heappush(pool, (cost, index, base, config, family, geometry, tiles))
            continue
        per_family[family] += 1
        per_geometry[geometry] += 1
        per_tiles[tiles] += 1
        per_split[config.split_k] += 1
        candidates.append(config)
    return candidates


@lru_cache(maxsize=256)
def general_mxfp4_w4a16_candidates(shape, cu_count, limit=24, candidate_tiles=None):
    """Return a ranked, diverse set of legal schedules without a shape table."""
    if min(*shape, cu_count, limit) < 1:
        raise ValueError("Shape, CU count and candidate limit must be positive")
    scored = {}
    for config in _geometries(shape, candidate_tiles):
        if not _valid(config, shape):
            continue
        for split in _splits(shape, config, cu_count):
            trial = replace(config, split_k=split)
            scored[trial] = _estimated_time(shape, trial, cu_count)
    # Preserve several split counts, wave layouts and operand placements for
    # the measured pass, even when the first cost estimate favors one family.
    base = _diverse_shortlist(scored.items(), min(96, limit * 2), 0.12)
    variants = dict.fromkeys(
        variant for config in base for variant in _variants(shape, config, cu_count)
    )
    ranked = {}
    for config in variants:
        if _valid(config, shape) and schedule_features(shape, config, cu_count)["register_estimate"] <= 272:
            ranked[config] = _estimated_time(shape, config, cu_count)
    seeds = {
        config: _estimated_time(shape, config, cu_count)
        for config in _representative_schedules(shape, cu_count) if _valid(config, shape)
    }
    if shape[1] <= 256 and shape[0] >= 128:
        initial = []
        for layouts in (
            ((c, t) for c, t in seeds.items() if c.group_tile_n > 32),
            ((c, t) for c, t in seeds.items() if c.group_tile_m == 16 and c.split_k > 1),
        ):
            initial.extend(_diverse_shortlist(layouts, max(1, limit // 6), 0.12))
    else:
        initial = []
    initial.extend(_diverse_shortlist(seeds.items(), max(1, limit // 3), 0.12))
    if shape[0] in (4, 8) and shape[1] <= 256 and shape[2] % 32 == 0:
        # Preserve one ungrouped vector tile for each K stage before the cost
        # model's split-K penalty can prune the whole family.
        by_stage = {}
        for _, config in narrow_split_k_candidates(shape, cu_count):
            if config.vector_m_partials:
                by_stage.setdefault(config.stage_k, config)
        initial[:0] = list(reversed(by_stage.values()))
    alternative = _diverse_shortlist(ranked.items(), limit, 0.10)
    # Sample the direct or staged recipes alongside the cost-model winner.
    return tuple(dict.fromkeys(alternative[:1] + initial + alternative[1:]))[:limit]


def refine_general_mxfp4_w4a16_candidates(shape, cu_count, centers, limit):
    """Explore the cache, tile, staging and split choices around measured leaders."""
    per_center = []
    for config in centers:
        geometries = [config, replace(config, left_in_registers=not config.left_in_registers)]
        geometries.extend(
            replace(config, stage_k=stage_k) for stage_k in (16, 32, 64, 128)
            if stage_k != config.stage_k and stage_k <= shape[2]
        )
        if shape[0] > 128:
            step_m = 16 * config.waves_per_group_m
            for bm in (config.group_tile_m - step_m, config.group_tile_m + step_m):
                geometries.append(replace(config, group_tile_m=bm))
        geometries.extend(
            replace(config, split_k=split) for split in _splits(shape, config, cu_count)
        )
        geometries.extend(
            replace(config, traversal_group_m=group_m, serpentine_traversal=serpentine)
            for group_m, serpentine in ((1, True), (2, False), (4, False))
            if shape[0] > config.group_tile_m * config.wave_groups_m
        )
        geometries.extend(
            replace(config, b_lds_mode=mode) for mode in ("baseline", "padding", "padding_swizzle")
        )
        proposals = dict.fromkeys([*geometries, *_variants(shape, config, cu_count)])
        scored = {
            candidate: _estimated_time(shape, candidate, cu_count)
            for candidate in proposals if candidate != config and _valid(candidate, shape)
        }
        per_center.append(_diverse_shortlist(scored.items(), limit, 0.10))
    # Rotate between independent leaders so a single kernel family cannot
    # consume the entire local search budget.
    neighbors = (
        row[index] for index in range(limit) for row in per_center if index < len(row)
    )
    return tuple(dict.fromkeys([*centers, *neighbors]))[:limit]


def rank_features(shape, config, cu_count):
    """Features shared by offline fitting and the dependency-free ranker."""
    m, n, k = shape
    f = schedule_features(shape, config, cu_count)
    useful_work = 2 * m * n * k
    return (
        log2(m), log2(n), log2(k), log2(cu_count),
        log2(useful_work / f["compulsory_bytes"]),
        log2(f["packed_bytes"]), log2(f["grid"] / cu_count), log2(f["waves"]),
        log2(f["accumulators"]), log2(f["stages_per_split"]),
        log2(f["issued_flops"] / useful_work),
        log2(f["a_read_bytes"] / f["compulsory_bytes"]),
        log2(f["b_read_bytes"] / f["compulsory_bytes"]),
        log2(1 + f["partial_bytes"] / f["compulsory_bytes"]),
        f["b_words_per_lane"], f["register_estimate"], f["lds_bytes"] / 1024,
        config.group_tile_m, config.group_tile_n, config.stage_k,
        config.waves_per_group_m, config.waves_per_group_n,
        config.wave_groups_m, config.wave_groups_n, config.split_k,
        config.k_unroll, config.traversal_group_m, config.right_cache_modifier,
        config.left_cache_modifier, config.lds_buffers,
        config.b_lds_mode == "padding_swizzle",
        config.left_in_registers, config.right_in_registers, config.b_decode_prefetch,
        config.b_decode_scale_reuse, config.b_scale_reuse4, config.b_decode_interleave,
        config.cooperative_direct_b, config.two_accumulator_reduction,
        config.serpentine_traversal, k % 32 == 0, n % 16 == 0,
        config.split_m_tail, bool(config.b_channel_owner),
        config.b_channel_owner == "upper", config.hoist_b_scale_guard,
        config.compact_m_partials, config.shared_b_scale_table,
        config.last_split_partial_bypass,
        log2(_estimated_time(shape, config, cu_count)),
    )


def schedule_rank_features(shape, config, cu_count):
    """Describe staging pressure and traversal at a fixed hardware size."""
    m, n, k = shape
    bm, bn, bk = config.group_tile_m, config.group_tile_n, config.stage_k
    rows = _ceildiv(m, bm * config.wave_groups_m)
    columns = _ceildiv(n, bn * config.wave_groups_n)
    grid = rows * columns * config.split_k
    row_fragments = bm // (16 * config.waves_per_group_m)
    column_fragments = bn // (16 * config.waves_per_group_n)
    stages = _ceildiv(k, bk * config.split_k)
    wave_tiles = config.threads // 32
    group_rows = min(rows, config.traversal_group_m)
    b_group_bytes = bn * (4 * _ceildiv(k, 8) + _ceildiv(k, 32))
    a_group_bytes = 2 * bm * k
    return (
        *rank_features(shape, config, cu_count),
        log2(row_fragments), log2(column_fragments),
        log2(rows), log2(columns), log2(group_rows),
        grid / (_ceildiv(grid, cu_count) * cu_count),
        log2(1 + grid * wave_tiles / cu_count),
        log2(1 + _ceildiv(stages, config.k_unroll)),
        m / (rows * bm * config.wave_groups_m),
        n / (columns * bn * config.wave_groups_n),
        k / (stages * bk * config.split_k),
        log2(b_group_bytes * min(columns, max(1, cu_count // group_rows))),
        log2(a_group_bytes * group_rows),
        config.fence_stage_loads, config.b_lds_mode == "baseline",
        bool(config.right_cache_modifier & 2), bool(config.right_cache_modifier & 4),
        bool(config.left_cache_modifier & 2), bool(config.left_cache_modifier & 4),
        (k % bk) / bk,
    )


def relative_schedule_features(reference, candidate, same_layout):
    """Compare two schedules for a common shape in the measured cost model."""
    # The first six features describe the common problem and device.
    return (*candidate, *reference[6:], *(b - a for a, b in zip(reference[6:], candidate[6:])), same_layout)


def refine_ranked_schedule(shape, cu_count, reference, candidates, model):
    """Apply a fitted timing margin when changing an existing schedule."""
    baseline = schedule_rank_features(shape, reference, cu_count)
    geometry = _geometry_key(reference)
    selected = reference
    score = 0
    for candidate in candidates:
        if candidate == reference:
            continue
        same_layout = _geometry_key(candidate) == geometry and candidate.split_k == reference.split_k
        features = relative_schedule_features(
            baseline, schedule_rank_features(shape, candidate, cu_count), same_layout,
        )
        delta = sum(_tree_prediction(tree, features) for tree in model["trees"])
        delta += model["same_layout_margin"] if same_layout else model["changed_layout_margin"]
        if delta < score:
            selected, score = candidate, delta
    return selected


def _tree_prediction(tree, features):
    while isinstance(tree, list):
        index, threshold, left, right = tree
        tree = left if features[index] <= threshold else right
    return tree


def rank_general_mxfp4_w4a16_candidates(shape, cu_count, candidates, model):
    """Rank generated schedules with an offline-fitted residual cost model."""
    schema = model["schema"]
    if schema not in (RANKER_SCHEMA, SCHEDULE_RANKER_SCHEMA):
        raise ValueError("Unsupported MXFP4 schedule ranker schema")

    def predict(config):
        if schema == RANKER_SCHEMA:
            features = rank_features(shape, config, cu_count)
            base = features[-1]
            direction = 1
        else:
            features = schedule_rank_features(shape, config, cu_count)
            base = features[model["base_feature"]] if "base_feature" in model else 0
            direction = model.get("direction", 1)
        return base + direction * sum(_tree_prediction(tree, features) for tree in model["trees"])

    return tuple(sorted(candidates, key=predict))
