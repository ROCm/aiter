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
    "NUM_BUFFERS": [2, 3, 4, 5, 6, 7, 8, 9],
    "kernel_type": ["bandwidth_bound", "compute_bound"],
    # gfx1250 gluon gemm_a16w16 compute_bound epilogue: 0 LDS + TDM store, 1 register store, 2 coalesced register store
    "REGISTER_STORE": [0, 1, 2],
    # gfx1250 gluon TDM: 1 fuses the copies of a K tile into one TDM op, 0 issues one op per copy
    "TDM_FUSION": [1, 0],
    # gfx1250 gluon scale layouts: preshuffled (n8k0: shuffle_scale, n32k4, 128row),
    # MXFP8 also "block" (compact 128x128 weight scales)
    "SCALE_MODE": ["n8k0", "n32k4", "128row", "block"],
    # gfx1250 back-to-back WMMA issue (HW_REG_WAVE_SCHED_MODE)
    "B2B_WMMA": [0, 1],
    # gfx1250 gluon a16w16: 1 reads the next tile from LDS during the WMMA, 0 reads each
    # tile just before its WMMA
    "READ_AHEAD": [1, 0],
    "num_ctas": [1, 2, 4, 8, 16],
    "CTAS_M": [1, 2, 4],
    "CTAS_N": [1, 2, 4],
    # gfx1250 gluon batched_gemm_a16w16 compute_bound: one TDM store per CTA tile, batch on grid axis 0
    "FUSED_STORE": [False, True],
    "BATCH_FIRST": [True, False],
    "LOOP_UNROLL_FACTOR": [1, 2],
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


def candidate_values(spec, backend, keys, defaults, default_path):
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
        if gluon_never_reads:
            candidates = [
                defaults[key]
            ]  # sweeping it would only repeat the same kernel
        values[key] = list(candidates)
        if len(values[key]) == 1:
            pinned.append(key)
    return values, pinned


def filter_by_shape(key, values, shape, backend, allow_oversized_tiles):
    """Drop values the shape makes pointless; always keep at least one.

    Block sizes above the next power of two of their dimension are dropped unless
    allow_oversized_tiles; NUM_KSPLIT values that do not divide K are always dropped.
    """
    name = ALIASES.get(key, key)
    M, N, K = shape["M"], shape["N"], shape["K"]
    if name == "NUM_KSPLIT":
        kept = [v for v in values if K % v == 0]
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


def exceeds_lds(config, spec, shape, arch, backend):
    """True when buffers x (A tile + B tile) cannot fit the LDS; such a config never compiles."""
    from aiter.ops.triton.utils._triton.arch_info import _LDS_CAP_BYTES
    from aiter.ops.triton.utils.gemm_config_utils import clamp_num_buffers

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
    if backend == "gluon" and spec.clamps_num_buffers:
        split_k = cdiv(shape["K"], config.get("NUM_KSPLIT", 1))
        buffers = clamp_num_buffers(buffers, cdiv(split_k, block_k), prefetch_all=True)
    tile_bytes = (
        block_m * block_k * spec.bits[0] + block_n * block_k * spec.bits[1]
    ) / 8
    return buffers * tile_bytes > _LDS_CAP_BYTES.get(arch, 64 * 1024)


def build_space(spec, shape, backend, arch, kernel_should_skip, cu_num=None):
    """All configs to benchmark for one shape, plus a report of how the space was built.
    cu_num picks the tree whose DEFAULT.json gives the keys (config_tree)."""
    keys, buckets, default_path = load_defaults(spec, backend, cu_num)
    defaults = default_values(spec, backend, shape["M"], keys, buckets, cu_num)
    values, pinned = candidate_values(spec, backend, keys, defaults, default_path)

    def shape_filtered(allow_oversized_tiles):
        return {
            k: (
                v
                if k in pinned
                else filter_by_shape(k, v, shape, backend, allow_oversized_tiles)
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
            if exceeds_lds(config, spec, shape, arch, backend):
                skipped["LDS"] += 1
                continue
            if exceeds_registers(config, spec, arch):
                skipped["registers"] += 1
                continue
            if kernel_should_skip is not None and kernel_should_skip(config):
                skipped["kernel rules"] += 1
                continue
            configs.append(config)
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
        "raw": math.prod(len(v) for v in shape_filtered_values.values()),
        "skipped": skipped,
        "final": len(configs),
    }
    return configs, report
