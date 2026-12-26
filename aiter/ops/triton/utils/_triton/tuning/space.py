# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The brute-force search space and the pruning rules.

SEARCH_SPACE lists the candidate values per config key. The sweep always runs the full
product of these lists for the keys found in the kernel family's DEFAULT.json; there are no
command-line overrides. Edit this table to change what is swept. A single-value list pins
that key. A DEFAULT.json key that is missing here stops the program: add it here first.

build_space() is the planning flow: load the defaults -> pick candidate values per key
-> generate the combinations -> drop the ones a rule rejects. Every should_skip_* / exceeds_*
function returns True to reject a config.
"""

import itertools
import math

from _utils import cdiv, next_pow2

SEARCH_SPACE = {
    "BLOCK_SIZE_M": [1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096],
    "BLOCK_SIZE_N": [1, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096],
    "BLOCK_SIZE_K": [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096],
    "GROUP_SIZE_M": [1, 4, 8, 16],
    "num_warps": [1, 2, 4, 8],
    "num_stages": [1, 2],
    "waves_per_eu": [1, 2, 4, 6, 8],
    "matrix_instr_nonkdim": [16],
    "cache_modifier": [".cg", None],
    "NUM_KSPLIT": [1, 3, 4, 7, 8, 14, 16, 28],
    "NUM_BUFFERS": [2, 3, 4, 5, 6, 7, 8],
    "kernel_type": ["bandwidth_bound", "compute_bound"],
    # gfx1250 gluon gemm_a16w16 compute_bound epilogue: 0 LDS + TDM store, 1 register store, 2 coalesced register store
    "REGISTER_STORE": [0, 1, 2],
    "num_ctas": [1, 2, 4, 8, 16],
    "CTAS_M": [1, 2, 4],
    "CTAS_N": [1, 2, 4],
    # gfx1250 gluon batched_gemm_a16w16 compute_bound: one TDM store per CTA tile, batch on grid axis 0
    "FUSED_STORE": [False, True],
    "BATCH_FIRST": [True, False],
    "LOOP_UNROLL_FACTOR": [1, 2],
    "B_SCALE_TDM": [True, False],
    "kpack": [1, 2],
    "persistent": [True, False],
    "N_FIRST": [False, True],
    # triton gemm_a16w16: load the tile of B as [N, K] and transpose it in registers
    "LOAD_B_NK": [False, True],
    "FUSED_SPLITK": [False, True],
    "REDUCE_BLOCK_SIZE_M": [32],
    "REDUCE_BLOCK_SIZE_N": [32],
}

# Families that spell a key differently share its table row and shape rules;
# the configs keep the family's own spelling.
ALIASES = {
    "BLOCK_M": "BLOCK_SIZE_M",
    "BLOCK_N": "BLOCK_SIZE_N",
    "BLOCK_K": "BLOCK_SIZE_K",
}

# The gluon compiler ignores these launch options, so under gluon they stay at the default.
TRITON_ONLY_KEYS = {"matrix_instr_nonkdim", "kpack"}

# BLOCK_SIZE_M/N values below this are vector tiles (no tl.dot): only a kernel with
# spec.vector_tiles sweeps them.
MIN_DOT_TILE = 8

# Dense peaks per arch: HBM TB/s, and TFLOPS per operand width in bits. They give the ridge point
# (FLOPs per byte) that bound_class compares a shape's arithmetic intensity with.
PEAKS = {
    "gfx1250": {"hbm_tbps": 17.0, "tflops": {16: 2000.0, 8: 6000.0, 4: 12000.0}},
    "gfx950": {"hbm_tbps": 8.0, "tflops": {16: 2500.0, 8: 5000.0, 4: 10000.0}},
    "gfx942": {"hbm_tbps": 5.3, "tflops": {16: 1307.0, 8: 2615.0}},
}
# CUs of a full device, when the planner cannot read them from the device
DEFAULT_CU_NUM = {"gfx1250": 256, "gfx950": 256, "gfx942": 304}
# A compute-bound shape sweeps large tiles, 2, 4 or 8 warps, low waves_per_eu, and split-K only
# when the unsplit configs leave CUs idle. The M/N tile floor is halved while it leaves fewer
# tiles than the device has CUs. A shape below RIDGE_MARGIN x the ridge is near compute bound:
# it keeps every BLOCK_SIZE_M and waves_per_eu.
RIDGE_MARGIN = 1.5
COMPUTE_BOUND_MIN_BLOCK_MN = 128
COMPUTE_BOUND_MIN_BLOCK_K = 32
COMPUTE_BOUND_NUM_WARPS = (2, 4, 8)
COMPUTE_BOUND_MAX_WAVES_PER_EU = 2
# A memory-bound shape sweeps at most 4 warps, NUM_BUFFERS 2 only for a short K loop of one
# split (or when no deeper pipeline of the same config is swept), and only configs with enough
# workgroups (num_tiles) to spread the reads over the GPU.
MEMORY_BOUND_MAX_NUM_WARPS = 4
MEMORY_BOUND_MAX_K_TILES_2_BUFFERS = 3
MEMORY_BOUND_MIN_TILES = 64


class UnknownConfigKey(Exception):
    pass


def config_tree(spec, backend, cu_num=None):
    """The config directory a sweep plans from and installs into.

    cu_num is the --cu-dir scope: None is the default tree, a CU count is its <cu_num>cu/ tree,
    which must already have its own DEFAULT.json (the tuner never writes one).
    """
    from aiter.ops.triton.utils.config_utils import resolve_config_dir

    plain = resolve_config_dir("gemm", spec.config_name, backend=backend, cu_num=None)
    if cu_num is None:
        return plain
    config_dir = resolve_config_dir(
        "gemm", spec.config_name, backend=backend, cu_num=cu_num
    )
    # the same folder: the loader found no <cu_num>cu/ DEFAULT.json for the family
    if config_dir == plain:
        raise SystemExit(
            f"{spec.config_name} ({backend}) has no <arch>/{cu_num}cu/ tree: a <cu_num>cu/ "
            "tree needs its own DEFAULT.json before it is tuned (copy the family's and say "
            "so in the commit)"
        )
    return config_dir


def load_defaults(spec, backend, cu_num=None):
    """Keys and buckets of the family's DEFAULT.json -> (keys, buckets, default_path).

    The keys are the union over all buckets, in file order. M_BOUNDS, _note and friends are
    not buckets. cu_num picks the tree, as in config_tree.
    """
    from aiter.ops.triton.utils.config_utils import load_config_json

    config_dir = config_tree(spec, backend, cu_num)
    default_path = f"{config_dir}/DEFAULT.json"
    table = load_config_json(default_path, required=False)
    if table is None:
        raise FileNotFoundError(f"Required config file doesn't exist: {default_path}")
    buckets = {name: entry for name, entry in table.items() if isinstance(entry, dict)}
    keys = list(dict.fromkeys(key for entry in buckets.values() for key in entry))
    return keys, buckets, default_path


def default_values(spec, backend, M, keys, buckets, cu_num=None):
    """The DEFAULT.json bucket the loader picks for M, filled up with keys only other buckets have."""
    from aiter.ops.triton.utils.gemm_config_utils import get_gemm_config

    values, _ = get_gemm_config(
        spec.config_name, M, bounds=spec.bounds, backend=backend, cu_num=cu_num
    )
    for key in keys:
        if key not in values:
            values[key] = next(entry[key] for entry in buckets.values() if key in entry)
    return values


def bound_class(spec, shape, arch):
    """'memory' below the ridge point, 'near compute' up to RIDGE_MARGIN x the ridge, 'compute'
    above that, None without a peak or bytes.

    Intensity = GEMM FLOPs / HBM bytes of A, B and C. The peak is the one of the wider operand of
    the dot, which can be narrower than in LDS or HBM (spec.dot_bits).
    """
    peaks = PEAKS.get(arch.removesuffix("-strict"))  # gfx1250-strict is the same chip
    width = spec.dot_bits or max(spec.bits)
    if peaks is None or width not in peaks["tflops"]:
        return None
    a_bits, b_bits, c_bits = spec.hbm_bits or (*spec.bits, 16)
    B, M, N, K = shape.get("B", 1), shape["M"], shape["N"], shape["K"]
    flops = 2 * B * M * N * K
    nbytes = B * (M * K * a_bits + N * K * b_bits + M * N * c_bits) / 8
    if nbytes == 0:
        return None  # an empty batch
    intensity = flops / nbytes
    ridge = peaks["tflops"][width] / peaks["hbm_tbps"]
    if intensity < ridge:
        return "memory"
    if intensity < RIDGE_MARGIN * ridge:
        return "near compute"
    return "compute"


def candidate_values(spec, backend, arch, keys, defaults, default_path):
    """Candidate list per key. A one-element list means the key is pinned (not swept)."""
    values, pinned = {}, []
    for key in keys:
        name = ALIASES.get(key, key)
        if name not in SEARCH_SPACE:
            raise UnknownConfigKey(
                f"Unknown config key '{key}' in {default_path}: "
                "add it to SEARCH_SPACE in space.py first"
            )
        candidates = SEARCH_SPACE[name]
        if name in ("BLOCK_SIZE_M", "BLOCK_SIZE_N") and not spec.vector_tiles:
            candidates = [v for v in candidates if v >= MIN_DOT_TILE]
        if backend == "gluon" and key in spec.gluon_candidates:
            candidates = spec.gluon_candidates[key]
        gluon_never_reads = backend == "gluon" and (
            key in spec.gluon_ignored_keys or name in TRITON_ONLY_KEYS
        )
        # kpack changes the kernel on gfx942 only: Triton ignores it on gfx950 and gfx1250
        kpack_no_effect = name == "kpack" and arch != "gfx942"
        if gluon_never_reads or kpack_no_effect:
            # sweeping it would only repeat the same kernel
            candidates = [defaults[key]]
        values[key] = list(candidates)
        if len(values[key]) == 1:
            pinned.append(key)
    return values, pinned


def filter_by_shape(
    key, values, shape, backend, allow_oversized_tiles, bound, min_block_mn
):
    """Drop values the shape makes pointless; always keep at least one.

    Block sizes above the next power of two of their dimension are dropped unless
    allow_oversized_tiles. K is the logical K: the fp4 kernels also count BLOCK_SIZE_K in
    elements. NUM_KSPLIT values that do not divide K are always dropped. bound is bound_class:
    a compute-bound shape keeps only large tiles, 2, 4 or 8 warps and low waves_per_eu
    (min_block_mn is its M/N tile floor; drop_split_k decides split-K later); a near
    compute-bound shape keeps every BLOCK_SIZE_M and waves_per_eu; a memory-bound shape keeps
    at most MEMORY_BOUND_MAX_NUM_WARPS warps.
    """
    name = ALIASES.get(key, key)
    compute_rules = bound in ("compute", "near compute")
    kept = values
    if name == "NUM_KSPLIT":
        kept = [v for v in values if shape["K"] % v == 0]
    elif name in ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K"):
        if name == "BLOCK_SIZE_M" and backend == "gluon":
            # gluon tiles start at 16 rows
            values = [v for v in values if v >= 16] or values
        dim = shape[name[-1]]  # BLOCK_SIZE_M -> M
        kept = values
        if not allow_oversized_tiles:
            kept = [v for v in values if v <= next_pow2(dim)]
        near_m = name == "BLOCK_SIZE_M" and bound == "near compute"
        if compute_rules and not near_m:
            floor = (
                COMPUTE_BOUND_MIN_BLOCK_K if name == "BLOCK_SIZE_K" else min_block_mn
            )
            # a dimension below the floor keeps its largest tile
            floor = min(floor, max(kept or values))
            kept = [v for v in kept if v >= floor]
    elif name == "num_warps" and compute_rules:
        kept = [v for v in values if v in COMPUTE_BOUND_NUM_WARPS]
    elif name == "num_warps" and bound == "memory":
        kept = [v for v in values if v <= MEMORY_BOUND_MAX_NUM_WARPS]
    elif name == "waves_per_eu" and bound == "compute":
        kept = [v for v in values if v <= COMPUTE_BOUND_MAX_WAVES_PER_EU]
    return kept or [min(values)]


def should_skip_generic(shape, config, backend):
    """Pruning rules shared by all GEMM kernels (the old pre-pruning rules). True = reject."""
    M, K = shape["M"], shape["K"]
    block_m = config.get("BLOCK_SIZE_M", config.get("BLOCK_M"))
    block_k = config.get("BLOCK_SIZE_K", config.get("BLOCK_K"))
    split_k = config.get("NUM_KSPLIT", 1)
    group_size_m = config.get("GROUP_SIZE_M", 1)
    num_stages = config.get("num_stages")
    k_per_split = K // split_k
    if split_k > 1 and group_size_m > 1:
        return True  # tile-order swizzling is not combined with split-K
    if group_size_m > 1 and block_m is not None and cdiv(M, block_m) == 1:
        return True  # a single M tile: swizzling is the identity, same kernel as GROUP_SIZE_M=1
    if block_k is None:
        return False
    if block_k >= 2 * k_per_split:
        return True  # the K tile is more than double the K each split works on
    if backend == "triton" and num_stages is not None:
        several_k_steps = block_k < k_per_split
        if not several_k_steps:
            return num_stages > 1  # one K step: num_stages makes no other kernel
        # triton pipelines (num_stages > 1) a dot kernel when there are several K steps;
        # a vector tile (no tl.dot, BLOCK_SIZE_N below MIN_DOT_TILE) is swept both ways,
        # and so is LOAD_B_NK, whose best tiles are not pipelined
        block_n = config.get("BLOCK_SIZE_N", config.get("BLOCK_N"))
        vector_tile = block_n is not None and block_n < MIN_DOT_TILE
        return num_stages == 1 and not (vector_tile or config.get("LOAD_B_NK"))
    return False


# fp32 accumulator values one thread may hold: above this the accumulator alone fills the egister file and the kernel spills. gfx1250 (wave32) measured: 1024 per thread runs 16-19x lane's 512 VGPR+AGPR, and the largest any shipped config uses.
MAX_ACC_PER_THREAD = {"gfx1250": 512}


def cta_tile(config, spec):
    """(block_m, block_n, block_k) one CTA works on, or None when the config has no tile keys."""
    block_m = config.get("BLOCK_SIZE_M", config.get("BLOCK_M"))
    block_n = config.get("BLOCK_SIZE_N", config.get("BLOCK_N"))
    block_k = config.get("BLOCK_SIZE_K", config.get("BLOCK_K"))
    if None in (block_m, block_n, block_k):
        return None
    if (
        spec.cta_split is not None
    ):  # each CTA of a cluster keeps only its share of the tile
        ctas_m, ctas_n = spec.cta_split(config)
        block_m, block_n = block_m // ctas_m, block_n // ctas_n
    return block_m, block_n, block_k


def exceeds_registers(config, spec, arch):
    """True when one thread's share of the fp32 accumulator alone fills its registers."""
    tile = cta_tile(config, spec)
    if tile is None or "num_warps" not in config:
        return False
    wave_size = (
        32 if arch.startswith("gfx1250") else 64
    )  # gfx1250 run wave32, gfx9xx wave64
    acc_per_thread = tile[0] * tile[1] / (config["num_warps"] * wave_size)
    return acc_per_thread > MAX_ACC_PER_THREAD.get(arch, 256)


def exceeds_lds(config, spec, arch, backend):
    """True when buffers x (A tile + B tile) cannot fit the LDS; such a config never compiles."""
    from aiter.ops.triton.utils._triton.arch_info import _LDS_CAP_BYTES

    tile = cta_tile(config, spec)
    if tile is None:
        return False
    block_m, block_n, block_k = tile
    # gluon keeps NUM_BUFFERS (or num_stages, where that is what the key means) tile pairs
    # resident; the triton pipeliner keeps num_stages - 1 (lenient bound)
    num_stages = config.get("num_stages", 1)
    buffers = config.get(
        "NUM_BUFFERS", num_stages if backend == "gluon" else max(num_stages - 1, 1)
    )
    tile_bytes = (
        block_m * block_k * spec.bits[0] + block_n * block_k * spec.bits[1]
    ) / 8
    return buffers * tile_bytes > _LDS_CAP_BYTES.get(arch, 64 * 1024)


def split_count(shape, config, spec, backend):
    """The K splits that do work in the wrapper (spec.split_count), else NUM_KSPLIT."""
    if spec.split_count is not None:
        return spec.split_count(config, shape, backend)
    return config.get("NUM_KSPLIT", 1)


def drop_shallow_buffers(shape, configs, spec, backend):
    """Memory-bound rule: drop a NUM_BUFFERS 2 config when its K loop is long and the same config
    with more buffers is also in the space. A kernel that allows only 2 buffers keeps them.
    """
    # the configs that have a deeper pipeline, without their NUM_BUFFERS
    deeper = set()
    for config in configs:
        if config.get("NUM_BUFFERS", 2) > 2:
            deeper.add(str({k: v for k, v in config.items() if k != "NUM_BUFFERS"}))

    kept = []
    for config in configs:
        block_k = config.get("BLOCK_SIZE_K", config.get("BLOCK_K"))
        if config.get("NUM_BUFFERS") == 2 and block_k is not None:
            k_per_split = cdiv(shape["K"], split_count(shape, config, spec, backend))
            long_loop = cdiv(k_per_split, block_k) > MEMORY_BOUND_MAX_K_TILES_2_BUFFERS
            others = str({k: v for k, v in config.items() if k != "NUM_BUFFERS"})
            if long_loop and others in deeper:
                continue
        kept.append(config)
    return kept


def num_tiles(shape, config, spec, backend):
    """Workgroups that do work: batch x M tiles x N tiles x CTAs per tile x K splits."""
    block_m = config.get("BLOCK_SIZE_M", config.get("BLOCK_M", 1))
    block_n = config.get("BLOCK_SIZE_N", config.get("BLOCK_N", 1))
    ctas_m, ctas_n = 1, 1
    if spec.cta_split is not None:
        # BLOCK_SIZE_M/N is the tile of a cluster of CTAs
        ctas_m, ctas_n = spec.cta_split(config)
    elif backend == "gluon" and "CTAS_M" in config:
        # BLOCK_SIZE_M/N is the tile of one CTA: the wrapper multiplies it by CTAS_M/N
        ctas_m, ctas_n = config["CTAS_M"], config.get("CTAS_N", 1)
        block_m, block_n = block_m * ctas_m, block_n * ctas_n
    tiles = cdiv(shape["M"], block_m) * cdiv(shape["N"], block_n) * ctas_m * ctas_n
    return shape.get("B", 1) * tiles * split_count(shape, config, spec, backend)


def drop_few_tiles(shape, configs, spec, backend):
    """Memory-bound rule: drop the configs with fewer than MEMORY_BOUND_MIN_TILES workgroups.
    A shape that cannot reach that many keeps the configs with the most workgroups."""
    if not configs:
        return configs
    tiles = [num_tiles(shape, config, spec, backend) for config in configs]
    need = min(MEMORY_BOUND_MIN_TILES, max(tiles))
    return [config for config, n in zip(configs, tiles) if n >= need]


def drop_split_k(shape, configs, spec, backend, device_cu_num):
    """Compute-bound rule: drop the split-K configs when an unsplit config has a workgroup for
    every CU. A shape whose legal unsplit tiles cannot fill the device keeps its split-K configs.
    """
    unsplit = [config for config in configs if config.get("NUM_KSPLIT", 1) == 1]
    if not unsplit:
        return configs
    most_tiles = max(num_tiles(shape, config, spec, backend) for config in unsplit)
    return unsplit if most_tiles >= device_cu_num else configs


def compute_bound_min_block_mn(shape, device_cu_num):
    """COMPUTE_BOUND_MIN_BLOCK_MN, halved while the tiles at that size cannot fill the CUs."""
    floor = COMPUTE_BOUND_MIN_BLOCK_MN
    while floor > MIN_DOT_TILE:
        tiles = shape.get("B", 1) * cdiv(shape["M"], floor) * cdiv(shape["N"], floor)
        if tiles >= device_cu_num:
            break
        floor //= 2
    return floor


def prune(
    shape,
    candidate_lists,
    spec,
    arch,
    backend,
    kernel_should_skip,
    bound,
    device_cu_num,
):
    """The configs of all candidate combinations that no rule rejects, and the count per rule."""
    keys = list(candidate_lists)
    configs = []
    skipped = {
        "generic rules": 0,
        "LDS": 0,
        "registers": 0,
        "kernel rules": 0,
        "split-K": 0,
        "shallow NUM_BUFFERS": 0,
        "too few tiles": 0,
    }
    for combination in itertools.product(*candidate_lists.values()):
        config = dict(zip(keys, combination))
        if should_skip_generic(shape, config, backend):
            skipped["generic rules"] += 1
            continue
        if exceeds_lds(config, spec, arch, backend):
            skipped["LDS"] += 1
            continue
        if exceeds_registers(config, spec, arch):
            skipped["registers"] += 1
            continue
        if kernel_should_skip is not None and kernel_should_skip(config):
            skipped["kernel rules"] += 1
            continue
        configs.append(config)

    # the bound rules below compare configs with each other, so they run last
    if bound in ("compute", "near compute"):
        kept = drop_split_k(shape, configs, spec, backend, device_cu_num)
        skipped["split-K"] = len(configs) - len(kept)
        configs = kept
    if bound == "memory":
        kept = drop_shallow_buffers(shape, configs, spec, backend)
        skipped["shallow NUM_BUFFERS"] = len(configs) - len(kept)
        configs = kept
        kept = drop_few_tiles(shape, configs, spec, backend)
        skipped["too few tiles"] = len(configs) - len(kept)
        configs = kept
    return configs, skipped


def build_space(
    spec, shape, backend, arch, kernel_should_skip, cu_num=None, device_cu_num=None
):
    """All configs to benchmark for one shape, plus a report of how the space was built.
    cu_num picks the tree whose DEFAULT.json gives the keys (config_tree); device_cu_num is the
    CU count of the device (DEFAULT_CU_NUM of the arch when it cannot be read)."""
    keys, buckets, default_path = load_defaults(spec, backend, cu_num)
    defaults = default_values(spec, backend, shape["M"], keys, buckets, cu_num)
    values, pinned = candidate_values(spec, backend, arch, keys, defaults, default_path)
    bound = bound_class(spec, shape, arch)
    cus = device_cu_num or DEFAULT_CU_NUM.get(arch.removesuffix("-strict"), 256)
    min_block_mn = compute_bound_min_block_mn(shape, cus)

    # when the kernel rejects every tile that fits the shape (it needs 64-row tiles at M=16,
    # say), try again with block sizes above the shape; NUM_KSPLIT must still divide K
    for allow_oversized_tiles in (False, True):
        candidate_lists = {}
        for key, key_values in values.items():
            if key not in pinned:
                key_values = filter_by_shape(
                    key,
                    key_values,
                    shape,
                    backend,
                    allow_oversized_tiles,
                    bound,
                    min_block_mn,
                )
            candidate_lists[key] = key_values
        configs, skipped = prune(
            shape, candidate_lists, spec, arch, backend, kernel_should_skip, bound, cus
        )
        if configs or not skipped["kernel rules"]:
            break

    report = {
        "default_path": default_path,
        "keys": keys,
        "pinned": pinned,
        "candidate_values": candidate_lists,
        "oversized_tiles_allowed": allow_oversized_tiles,
        "bound": bound,
        "compute_bound_min_block_mn": (
            min_block_mn if bound in ("compute", "near compute") else None
        ),
        "raw": math.prod(len(v) for v in candidate_lists.values()),
        "skipped": skipped,
        "final": len(configs),
    }
    return configs, report
