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
    "LOOP_UNROLL_FACTOR": [1, 2],
    "B_SCALE_TDM": [True, False],
    "kpack": [1, 2],
    "persistent": [True, False],
    "N_FIRST": [False, True],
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

# Dense peaks per arch: HBM TB/s and TFLOPS by operand width in bits. They set the ridge point
# (FLOPs per byte) that classifies a shape as compute bound or memory bound.
PEAKS = {
    "gfx1250": {"hbm_tbps": 17.0, "tflops": {16: 2000.0, 8: 6000.0, 4: 12000.0}},
    "gfx950": {"hbm_tbps": 8.0, "tflops": {16: 2500.0, 8: 5000.0, 4: 10000.0}},
    "gfx942": {"hbm_tbps": 5.3, "tflops": {16: 1307.0, 8: 2615.0}},
}
# Only the clear cases are classified: compute bound at RIDGE_MARGIN x the ridge or more,
# memory bound at 1 / RIDGE_MARGIN of it or less. A shape near the ridge keeps the full space.
RIDGE_MARGIN = 2.0
# What a compute-bound shape sweeps: large tiles, 4 or 8 warps, low waves_per_eu, no split-K.
COMPUTE_BOUND_MIN_BLOCK_MN = 128
COMPUTE_BOUND_MIN_BLOCK_K = 32
COMPUTE_BOUND_NUM_WARPS = (4, 8)
COMPUTE_BOUND_MAX_WAVES_PER_EU = 2
# A memory-bound shape keeps only configs with at least this many output tiles (num_tiles), or
# with the most tiles any of its configs has when the shape cannot reach this many.
MIN_TILES = 64
# The largest num_warps a memory-bound shape sweeps.
MEMORY_BOUND_MAX_NUM_WARPS = 4
# (K tiles of one split at least, NUM_BUFFERS dropped): with enough K steps a memory-bound shape
# does not sweep the shallow pipelines.
MEMORY_BOUND_DROP_BUFFERS = ((4, 2),)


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
    """'compute' or 'memory' for a shape far from the ridge point, else None.

    Arithmetic intensity is the GEMM FLOPs over the bytes of A, B (at the kernel's element
    widths, spec.bits) and a 16-bit C. The peak TFLOPS is the one of the wider operand; for an
    unknown arch or width the shape is not classified.
    """
    peaks = PEAKS.get(arch.removesuffix("-strict"))
    width = max(spec.bits)
    if peaks is None or width not in peaks["tflops"]:
        return None
    B, M, N, K = shape.get("B", 1), shape["M"], shape["N"], shape["K"]
    flops = 2.0 * B * M * N * K
    nbytes = B * (M * K * spec.bits[0] + N * K * spec.bits[1] + M * N * 16) / 8
    ridge = peaks["tflops"][width] / peaks["hbm_tbps"]  # FLOPs per byte
    intensity = flops / nbytes
    if intensity >= RIDGE_MARGIN * ridge:
        return "compute"
    if intensity <= ridge / RIDGE_MARGIN:
        return "memory"
    return None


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
        # kpack has an effect on gfx942 only: Triton ignores it on gfx950, gfx1250 has none
        kpack_no_effect = name == "kpack" and arch != "gfx942"
        if gluon_never_reads or kpack_no_effect:
            candidates = [
                defaults[key]
            ]  # sweeping it would only repeat the same kernel
        values[key] = list(candidates)
        if len(values[key]) == 1:
            pinned.append(key)
    return values, pinned


def filter_by_shape(key, values, shape, backend, allow_oversized_tiles, bound):
    """Drop values the shape makes pointless; always keep at least one.

    Block sizes above the next power of two of their dimension are dropped unless
    allow_oversized_tiles (K is the logical K: the fp4 kernels also count BLOCK_SIZE_K in
    elements). NUM_KSPLIT values that do not divide K are always dropped. A compute-bound shape
    (bound_class) keeps only large tiles, 4 or 8 warps, low waves_per_eu and no split-K; a
    memory-bound shape keeps at most MEMORY_BOUND_MAX_NUM_WARPS warps.
    """
    name = ALIASES.get(key, key)
    M, N, K = shape["M"], shape["N"], shape["K"]
    compute_bound = bound == "compute"
    if name == "NUM_KSPLIT":
        kept = [v for v in values if K % v == 0]
        if compute_bound:
            kept = [v for v in kept if v == 1]  # no split-K for a compute-bound shape
    elif name in ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K"):
        if name == "BLOCK_SIZE_M" and backend == "gluon":
            values = [
                v for v in values if v >= 16
            ] or values  # gluon tiles start at 16 rows
        dim = {"BLOCK_SIZE_M": M, "BLOCK_SIZE_N": N, "BLOCK_SIZE_K": K}[name]
        kept = (
            values
            if allow_oversized_tiles
            else [v for v in values if v <= next_pow2(dim)]
        )
        if compute_bound:
            smallest = (
                COMPUTE_BOUND_MIN_BLOCK_K
                if name == "BLOCK_SIZE_K"
                else COMPUTE_BOUND_MIN_BLOCK_MN
            )
            # never above the largest tile the dimension allows
            smallest = min(smallest, max(kept or values))
            kept = [v for v in kept if v >= smallest]
    elif name == "num_warps" and compute_bound:
        kept = [v for v in values if v in COMPUTE_BOUND_NUM_WARPS]
    elif name == "num_warps" and bound == "memory":
        kept = [v for v in values if v <= MEMORY_BOUND_MAX_NUM_WARPS]
    elif name == "waves_per_eu" and compute_bound:
        kept = [v for v in values if v <= COMPUTE_BOUND_MAX_WAVES_PER_EU]
    else:
        return values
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
        # a vector tile (no tl.dot, BLOCK_SIZE_N below MIN_DOT_TILE) is swept both ways
        block_n = config.get("BLOCK_SIZE_N", config.get("BLOCK_N"))
        vector_tile = block_n is not None and block_n < MIN_DOT_TILE
        return num_stages == 1 and not vector_tile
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


def shallow_buffers(shape, config):
    """True when a memory-bound config pipelines too few buffers for its K steps
    (MEMORY_BOUND_DROP_BUFFERS)."""
    num_buffers = config.get("NUM_BUFFERS")
    block_k = config.get("BLOCK_SIZE_K", config.get("BLOCK_K"))
    if num_buffers is None or block_k is None:
        return False
    k_tiles = cdiv(cdiv(shape["K"], config.get("NUM_KSPLIT", 1)), block_k)
    return any(
        k_tiles >= min_k_tiles and num_buffers == dropped
        for min_k_tiles, dropped in MEMORY_BOUND_DROP_BUFFERS
    )


def num_tiles(shape, config):
    """Output tiles the launch works on: M tiles x N tiles x K splits (one per CTA without
    persistence)."""
    block_m = config.get("BLOCK_SIZE_M", config.get("BLOCK_M", 1))
    block_n = config.get("BLOCK_SIZE_N", config.get("BLOCK_N", 1))
    tiles = cdiv(shape["M"], block_m) * cdiv(shape["N"], block_n)
    return shape.get("B", 1) * tiles * config.get("NUM_KSPLIT", 1)


def build_space(spec, shape, backend, arch, kernel_should_skip, cu_num=None):
    """All configs to benchmark for one shape, plus a report of how the space was built.
    cu_num picks the tree whose DEFAULT.json gives the keys (config_tree)."""
    keys, buckets, default_path = load_defaults(spec, backend, cu_num)
    defaults = default_values(spec, backend, shape["M"], keys, buckets, cu_num)
    values, pinned = candidate_values(spec, backend, arch, keys, defaults, default_path)
    bound = bound_class(spec, shape, arch)

    def shape_filtered(allow_oversized_tiles):
        return {
            k: (
                v
                if k in pinned
                else filter_by_shape(k, v, shape, backend, allow_oversized_tiles, bound)
            )
            for k, v in values.items()
        }

    def prune(candidate_lists):
        configs = []
        skipped = {"generic rules": 0, "LDS": 0, "registers": 0, "kernel rules": 0}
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
            if bound == "memory" and shallow_buffers(shape, config):
                skipped["shallow NUM_BUFFERS"] = (
                    skipped.get("shallow NUM_BUFFERS", 0) + 1
                )
                continue
            configs.append(config)
        if bound == "memory" and configs:
            # enough tiles to spread the reads over the GPU: MIN_TILES, or as many as any
            # config that passed the rules above has when the shape cannot reach that
            need = min(MIN_TILES, max(num_tiles(shape, c) for c in configs))
            kept = [c for c in configs if num_tiles(shape, c) >= need]
            skipped["too few tiles"] = len(configs) - len(kept)
            configs = kept
        return configs, skipped

    allow_oversized_tiles = False
    shape_filtered_values = shape_filtered(allow_oversized_tiles)
    configs, skipped = prune(shape_filtered_values)
    if not configs and skipped["kernel rules"]:
        # the kernel rejects every tile that fits the shape (it needs 64-row tiles at M=16, say):
        # allow block sizes above the shape; NUM_KSPLIT must still divide K
        allow_oversized_tiles = True
        shape_filtered_values = shape_filtered(allow_oversized_tiles)
        configs, skipped = prune(shape_filtered_values)

    report = {
        "default_path": default_path,
        "keys": keys,
        "pinned": pinned,
        "candidate_values": shape_filtered_values,
        "oversized_tiles_allowed": allow_oversized_tiles,
        "bound": bound,
        "raw": math.prod(len(v) for v in shape_filtered_values.values()),
        "skipped": skipped,
        "final": len(configs),
    }
    return configs, report
