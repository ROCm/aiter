# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Shape-aware policy selection for the FlyDSL A16W16 GEMM."""

import itertools
from dataclasses import dataclass

import torch

from aiter.jit.utils.chip_info import (
    get_cu_num,
    get_gfx_runtime,
    get_lds_capacity_bytes,
)

from .gemm_a16w16_band import band_stream_config
from .gemm_a16w16_cat_x_ring import ring_splitk_config, ring_splitk_tilings
from .gemm_a16w16_ring import ring_config, ring_supported, ring_tilings
from .kernels.gemm_a16w16_gfx950 import (
    GEMM_A16W16_DTYPE_BF16,
    GEMM_A16W16_DTYPE_FP16,
    GEMM_A16W16_DTYPE_FP32,
    SPLIT_K_WORKSPACE_MAX_ELEMS,
    split_k_workspace_supported,
    validate_gemm_a16w16_candidate,
)
from .kernels.gemm_a16w16_kernel_gfx1250 import LDS_PAD_A, LDS_PAD_B
from .kernels.gemm_a16w16_skinny_gfx950 import skinny_config_error
from .kernels.gemm_a16w16_small_m import (
    SMALL_M_ARCHS,
    SMALL_M_BLOCK_MFMA_POLICY,
    SMALL_M_FIELDS,
    SMALL_M_MAX_M,
    SMALL_M_STAGES,
    SMALL_M_WAVE_POLICY,
    small_m_config_error,
    small_m_shape_error,
)

__all__ = ["GemmConfigPruner", "get_flydsl_a16w16_configs"]

_WIDE_GRID_BLOCK_M = (192, 224)


def _config_key(config):
    return tuple(sorted(config.items()))


def _whole_load_rounds(param):
    """Whether the A and B tiles have no partial last load round."""
    per_iter = param.block_threads * param.async_load_bytes // param.in_data_bytes
    return all(
        rows * param.block_k % per_iter == 0 for rows in (param.block_m, param.block_n)
    )


@dataclass(frozen=True)
class GemmConfigPruner:
    """Prune A16W16 policies using tile efficiency and estimated occupancy."""

    m: int
    n: int
    k: int
    device_props: object
    element_bytes: int
    target_waves_per_cu: int = 8
    max_split_grid_rounds: int = 2
    max_tile_grid_ratio: int = 4
    # The kernel gives each split whole K tiles (the last split the remainder),
    # so split_k adds no K padding.
    whole_tile_splits: bool = False
    tdm: bool = False
    b_k_contiguous: bool = True

    @staticmethod
    def _ceil_div(value, divisor):
        return (value + divisor - 1) // divisor

    def _tiles(self, config):
        return self._ceil_div(self.m, config["block_m"]) * self._ceil_div(
            self.n, config["block_n"]
        )

    def _iou(self, config):
        split_k = config["split_k"]
        padded_m = self._ceil_div(self.m, config["block_m"]) * config["block_m"]
        padded_n = self._ceil_div(self.n, config["block_n"]) * config["block_n"]
        if self.whole_tile_splits:
            split_k = 1
        part_k = self.k // split_k
        padded_k = (
            self._ceil_div(part_k, config["block_k"]) * config["block_k"] * split_k
        )
        return self.m * self.n * self.k / (padded_m * padded_n * padded_k)

    def _occupancy(self, config):
        props = self.device_props
        waves = config["m_waves"] * config["n_waves"] * config["k_waves"]
        lds = max(
            config["stages"]
            * (config["block_m"] + config["block_n"])
            * config["block_k"]
            * self.element_bytes,
            # slice-K exchanges fp32 tiles
            (
                config["k_waves"] * config["block_m"] * config["block_n"] * 4
                if config["k_waves"] > 1
                else 0
            ),
        )
        if self.tdm:
            pad = 8
            a_stage = config["block_m"] * (config["block_k"] + pad)
            b_stage = (
                config["block_n"] * (config["block_k"] + pad)
                if self.b_k_contiguous
                else config["block_k"] * (config["block_n"] + pad)
            )
            c_pad = 8 if config.get("interleave", False) else 0
            lds = (
                max(
                    config["stages"] * (a_stage + b_stage),
                    config["block_m"] * (config["block_n"] + c_pad),
                )
                * self.element_bytes
            )
        # A workgroup may occupy the whole per-CU LDS here, so the capacity the
        # chip table reports per workgroup is also the per-CU figure.
        lds_per_cu = (
            get_lds_capacity_bytes("gfx1250") if self.tdm else get_lds_capacity_bytes()
        )
        resident = (
            min(
                props.max_threads_per_multi_processor // props.warp_size // waves,
                lds_per_cu // lds,
            )
            * waves
        )
        grid = (
            self._tiles(config)
            * config["split_k"]
            * waves
            / props.multi_processor_count
        )
        return min(self.target_waves_per_cu, resident, grid)

    def prune(self, configs):
        if not configs:
            return configs
        ious = [self._iou(config) for config in configs]
        keep_ratio = max(0.625, 1 - self.m / 160, 1 - 120 / self.m)
        # Large-M tuning must retain wider N tiles for ragged model dimensions
        # such as 2112 and 2880. Their 6-9% N padding can be cheaper than the
        # poor MFMA efficiency of an exactly-dividing BN64 tile.
        if self.m >= 4096:
            keep_ratio = min(keep_ratio, 0.90)
        min_iou = max(ious) * keep_ratio
        num_cus = self.device_props.multi_processor_count
        # Hand-added tiles wider than the 256x256 grid must not tighten the limit.
        grid_tiles = [
            self._tiles(config)
            for config in configs
            if config["block_m"] <= 256 and config["block_n"] <= 256
        ] or [self._tiles(config) for config in configs]
        max_tiles = max(num_cus, min(grid_tiles)) * self.max_tile_grid_ratio
        kept = []
        for config, iou in zip(configs, ious):
            tiles = self._tiles(config)
            hti = config.get("use_half_tile_interleaved", False)
            hti_256 = hti and (
                config["block_m"],
                config["block_n"],
                config["block_k"],
                config["stages"],
                config["m_waves"],
                config["n_waves"],
                config["k_waves"],
            ) == (256, 256, 64, 2, 2, 4, 1)
            # HTI tiles validated on Kimi-K3 shapes: 256x256 with no split-K,
            # 256x256 with a workspace split-K, and 192x128x128 with Group-M 4.
            validated_half_tile = (
                (
                    hti_256
                    and config["split_k"] == 1
                    and config["group_m"] in (0, 1, 2, 4, 8, 16)
                )
                or (
                    hti_256
                    and config["split_k"] > 1
                    and config["group_m"] in (0, 4, 8, 16)
                    and config["split_k"] * self.m * self.n
                    <= SPLIT_K_WORKSPACE_MAX_ELEMS
                )
                or (
                    hti
                    and config["group_m"] == 4
                    and (
                        config["block_m"],
                        config["block_n"],
                        config["block_k"],
                        config["m_waves"],
                        config["n_waves"],
                    )
                    == (192, 128, 128, 2, 4)
                )
            )
            near_cu_count = (
                iou >= 0.90 and tiles * 4 >= num_cus * 3 and tiles * 4 <= num_cus * 5
            )
            max_split_k = (
                1
                if tiles >= num_cus
                else self._ceil_div(self.max_split_grid_rounds * num_cus, tiles)
            )
            if (
                (iou >= min_iou or near_cu_count or validated_half_tile)
                and tiles <= max_tiles
                and config["split_k"] <= max_split_k
                and (
                    config["group_m"] == 0
                    or validated_half_tile
                    or (
                        config["block_m"],
                        config["block_n"],
                        config["group_m"],
                    )
                    in (
                        (320, 224, 2),
                        (320, 224, 4),
                        (320, 224, 16),
                        (224, 320, 8),
                        (160, 192, 16),
                        (128, 128, 1),
                    )
                    or (tiles >= num_cus and tiles % 8 == 0)
                )
            ):
                kept.append(config)

        best = {}
        keep = set()
        for index, config in sorted(
            enumerate(kept), key=lambda item: (item[1]["k_waves"], item[0])
        ):
            key = tuple(
                (name, value) for name, value in config.items() if name != "k_waves"
            )
            occupancy = self._occupancy(config)
            if occupancy > best.get(key, -1.0) + 1e-9:
                best[key] = occupancy
                keep.add(index)
        return [config for index, config in enumerate(kept) if index in keep]


# Tiles of the gfx1250 kernel (gemm_a16w16_gfx1250) as (block_m, block_n, block_k,
# m_waves, n_waves). They hold the config of every gfx1250 FlyDSL row in the BF16
# tuned CSVs, which come from sweeps over BF16 shapes from M = 1 to 16384.
_GFX1250_TILES = (
    (16, 16, 256, 1, 1),
    (16, 64, 256, 1, 2),
    (16, 128, 256, 1, 2),
    (64, 64, 128, 4, 2),
    (64, 64, 256, 4, 2),
    (64, 128, 128, 2, 2),
    (128, 128, 32, 2, 4),
    (128, 128, 64, 2, 2),
    (128, 256, 64, 2, 4),
    (256, 128, 64, 4, 2),
    (256, 256, 64, 2, 4),
    (256, 256, 128, 2, 2),
    (256, 256, 128, 2, 4),
)


def gfx1250_lds_bytes(block_m, block_n, block_k, stages, split_k):
    """LDS of gemm_a16w16_gfx1250: every stage holds a padded A and B tile."""
    a_elems = block_m * (block_k + LDS_PAD_A) + LDS_PAD_A
    b_elems = block_n * (block_k + LDS_PAD_B) + LDS_PAD_B
    # Split-K adds a 16-byte-aligned flag.
    return stages * (a_elems + b_elems) * 2 + (16 if split_k > 1 else 0)


def _gfx1250_configs(m: int, n: int, k: int):
    lds_bytes = get_lds_capacity_bytes("gfx1250")
    split_k_candidates = [1]
    split_k_candidates.extend(split_k for split_k in range(2, 9) if k % split_k == 0)
    configs = []
    for (
        (block_m, block_n, block_k, m_waves, n_waves),
        stages,
        split_k,
        half,
    ) in itertools.product(
        _GFX1250_TILES, range(2, 7), split_k_candidates, (False, True)
    ):
        if gfx1250_lds_bytes(block_m, block_n, block_k, stages, split_k) > lds_bytes:
            continue
        # The split-K reduction code grows with the accumulators per wave: with 64 of
        # them (256x256 on 2x2 waves) one candidate compiled for minutes, and no gfx1250
        # row uses split-K with more than 2.
        if split_k > 1 and (block_m // m_waves // 16) * (block_n // n_waves // 16) > 4:
            continue
        # The prologue fills stages - 1 buffers from each split's K range.
        if -(-(k // split_k) // block_k) < stages - 1:
            continue
        configs.append(
            {
                "block_m": block_m,
                "block_n": block_n,
                "block_k": block_k,
                "stages": stages,
                "split_k": split_k,
                "m_waves": m_waves,
                "n_waves": n_waves,
                # The gfx1250 kernel has no slice-K and ignores group_m.
                "k_waves": 1,
                "group_m": 0,
                "use_half_tile_interleaved": half,
            }
        )
    device_props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return GemmConfigPruner(m, n, k, device_props, 2).prune(configs)


def _gfx1250_tdm_configs(m, n, k, dtype, layout="nt"):
    from .kernels.gemm_a16w16_tdm_gfx1250 import (
        GEMM_DTYPE_BF16,
        GEMM_DTYPE_FP16,
        validate_gemm_gfx1250_config,
    )

    split_k_candidates = [1]
    split_k_candidates.extend(split_k for split_k in range(2, 10) if k % split_k == 0)
    selections = {
        "block_m": [16, 32, 48, 64, 80, 96, 128, 256],
        "block_n": [16, 32, 64, 80, 96, 128, 160, 256],
        "block_k": [64, 128, 256, 512],
        "stages": [i for i in range(2, 10)],
        "split_k": split_k_candidates,
        "m_waves": [1, 2, 4],
        "n_waves": [1, 2, 4],
        "group_m": [0, 4],
        "mma_m": [16],
        "mma_n": [16],
        "mma_k": [32],
        # NN keeps the original schedule; the validator checks NT quadrant fit.
        "interleave": [False, True] if layout == "nt" else [False],
    }
    if layout == "nt" and min(m, n, k) >= 4096:
        # Pin large NT GEMMs while retaining the group_m search.
        selections.update(
            {
                "block_m": [256],
                "block_n": [256],
                "block_k": [128],
                "stages": [2],
                "m_waves": [2],
                "n_waves": [2],
                "interleave": [True],
                "split_k": [1],
            }
        )
    keys = selections.keys()
    values = selections.values()
    configs = [dict(zip(keys, combo)) for combo in itertools.product(*values)]
    configs = [
        config
        for config in configs
        if (
            not config["interleave"]
            or (config["m_waves"], config["n_waves"]) not in ((2, 4), (4, 2), (4, 4))
        )
    ]
    for config in configs:
        config["k_waves"] = 1
    device_props = torch.cuda.get_device_properties(torch.cuda.current_device())
    b_k_contiguous = layout == "nt"
    pruner = GemmConfigPruner(
        m,
        n,
        k,
        device_props,
        2,
        tdm=True,
        b_k_contiguous=b_k_contiguous,
    )
    configs = pruner.prune(configs)
    dtype_id = GEMM_DTYPE_FP16 if dtype is torch.float16 else GEMM_DTYPE_BF16
    valid_configs = []
    for config in configs:
        try:
            validate_gemm_gfx1250_config(
                m,
                n,
                k,
                config["block_m"],
                config["block_n"],
                config["block_k"],
                config["stages"],
                config["m_waves"],
                config["n_waves"],
                config["group_m"],
                dtype_id,
                config["mma_m"],
                config["mma_n"],
                config["mma_k"],
                b_k_contiguous,
                config["split_k"],
                interleave=config["interleave"],
            )
            valid_configs.append(config)
        except ValueError:
            # Invalid tile/partition combinations are expected during enumeration.
            continue
    for config in valid_configs:
        config.pop("mma_m")
        config.pop("mma_n")
        config.pop("mma_k")
        config["policy"] = "tdmi" if config["interleave"] else "tdm"
        config["use_half_tile_interleaved"] = False
    return valid_configs


def get_flydsl_ring_configs(m, n, k, dtype, out_dtype, has_bias):
    """Ring-GEMM candidates (policy ``rg``): every legal (M tile, M halves, ring depth) that runs ``m`` rows in one
    tile. Layout-agnostic: the tuned row's bpreshuffle flag picks the row-major or AITER-preshuffled weight.
    """
    if dtype != torch.bfloat16 or out_dtype != dtype or has_bias or not 0 < m <= 128:
        return []
    return [
        ring_config(*tiling)
        for tiling in ring_tilings(m)
        if ring_supported(m, n, k, tiling=tiling)
    ]


def get_flydsl_ring_splitk_configs(m, n, k, dtype, out_dtype, has_bias):
    """Split-K ring candidates (policy ``rk``): every supported (M tile, K splits, ring depth). K is read as five
    chunks (K % 320 == 0), N % 64 == 0. Layout-agnostic: the tuned row's bpreshuffle flag picks the row-major or
    AITER-preshuffled weight."""
    if dtype != torch.bfloat16 or out_dtype != dtype or has_bias or not 0 < m <= 128:
        return []
    return [ring_splitk_config(*t) for t in ring_splitk_tilings(m, k, n)]


# Fragment split-K reductions above this split_k^2 * MMA tiles per wave compile > 5 min.
GFX950_MAX_FRAGMENT_SPLIT_K_UNROLL = 4096


def get_flydsl_a16w16_configs(
    m: int,
    n: int,
    k: int,
    dtype: torch.dtype,
    out_dtype: torch.dtype,
    has_bias: bool,
):
    """Generate and validate the shape-aware policy catalog used by tuning: the
    hgemm policies of this arch, and the small-M policies (gfx942, gfx950) after
    them, whatever else the arch has."""

    if dtype not in (torch.float16, torch.bfloat16):
        return []
    if out_dtype not in (dtype, torch.float32):
        return []
    small_m_configs = (
        get_flydsl_small_m_configs(m, n, k)
        if dtype == out_dtype == torch.bfloat16
        else []
    )
    return _hgemm_policy_configs(m, n, k, dtype, out_dtype, has_bias) + small_m_configs


# B of at least this size is also tried with non-temporal loads (_bnt).
_SMALL_M_NON_TEMPORAL_BYTES = 8 * 1024 * 1024
# smbm (n_waves, block_n) tiles, from the measured 4/8/12/16-wave families.
# The default sweep leaves out smw block_k 4 and the smbm (16 waves, block_n 4) tile: neither won a shipped row
# (0 of 26 smw and 0 of 71 smbm rows), and (16, 4) spills. Both stay valid names for an explicit config.
_SMW_SWEEP_BLOCK_K = (2, 8)
_SMBM_TILES = ((4, 1), (8, 1), (8, 2), (12, 1), (16, 1), (16, 2))


def get_flydsl_small_m_configs(m: int, n: int, k: int) -> list[dict]:
    """The small-M (smw, smbm) catalog of an exact M of 1 to 5, bf16 in and out.

    Every exact-M smw tile; smbm tiles with A read directly or staged in LDS,
    and persistent over N where N needs more workgroups than there are CUs
    (with fewer, _pn is the same kernel) and the last turn idles at most a
    quarter of the CUs. smw stages 2 only on gfx950 at K >= 512; non-temporal
    B only for a weight of at least 8 MiB.
    """
    arch = get_gfx_runtime()
    if (
        not 1 <= m <= SMALL_M_MAX_M
        or arch not in SMALL_M_ARCHS
        or small_m_shape_error(m, n, k) is not None
    ):
        return []
    configs = []

    def add(**fields):
        config = {
            "split_k": 1,
            "m_waves": 1,
            "k_stagger": 0,
            "use_half_tile_interleaved": False,
            "a_lds": False,
            "persistent_n": False,
            **fields,
        }
        if small_m_config_error(m, n, k, arch, config) is None:
            configs.append(config)

    non_temporal = (
        (False, True) if n * k * 2 >= _SMALL_M_NON_TEMPORAL_BYTES else (False,)
    )
    smw = SMALL_M_FIELDS[SMALL_M_WAVE_POLICY]
    # two K tiles in flight only where K has at least two of the widest
    wave_stages = [
        s for s in SMALL_M_STAGES[SMALL_M_WAVE_POLICY, arch] if s < 2 or k >= 512
    ]
    for block_m, block_k, block_n, stages, eu, bnt in itertools.product(
        [d for d in range(1, m + 1) if m % d == 0],
        _SMW_SWEEP_BLOCK_K,
        [d for d in smw["block_n"] if n % d == 0],
        wave_stages,
        smw["waves_per_eu"],
        non_temporal,
    ):
        add(
            policy=SMALL_M_WAVE_POLICY,
            block_m=block_m,
            block_n=block_n,
            block_k=block_k,
            stages=stages,
            n_waves=1,
            k_waves=1,
            group_m=0,
            waves_per_eu=eu,
            b_non_temporal=bnt,
        )

    # (block_k, k_waves): B load width, K unroll; stages is fixed by the arch
    pipelines = ((4, 1), (8, 1), (8, 2))
    (stages,) = SMALL_M_STAGES[SMALL_M_BLOCK_MFMA_POLICY, arch]
    smbm_eu = SMALL_M_FIELDS[SMALL_M_BLOCK_MFMA_POLICY]["waves_per_eu"]

    def smbm(waves, block_n, pipeline, eu, **fields):
        add(
            policy=SMALL_M_BLOCK_MFMA_POLICY,
            block_m=4,
            block_n=block_n,
            block_k=pipeline[0],
            stages=stages,
            n_waves=waves,
            k_waves=pipeline[1],
            group_m=1,
            waves_per_eu=eu,
            **fields,
        )

    for (waves, block_n), a_lds, pipeline, eu, bnt in itertools.product(
        _SMBM_TILES, (False, True), pipelines, smbm_eu, non_temporal
    ):
        smbm(waves, block_n, pipeline, eu, b_non_temporal=bnt, a_lds=a_lds)
    num_cus = get_cu_num()
    for (waves, block_n), pipeline, eu in itertools.product(
        _SMBM_TILES, (pipelines[0], pipelines[-1]), smbm_eu
    ):
        workgroups = -(-n // (waves * block_n))
        turns = -(-workgroups // num_cus)
        if turns > 1 and num_cus * turns - workgroups <= num_cus // 4:
            smbm(
                waves,
                block_n,
                pipeline,
                eu,
                b_non_temporal=False,
                a_lds=True,
                persistent_n=True,
            )
    return configs


def _hgemm_policy_configs(
    m: int,
    n: int,
    k: int,
    dtype: torch.dtype,
    out_dtype: torch.dtype,
    has_bias: bool,
):
    """The catalog of the hgemm policies of this arch, the small-M ones aside."""
    if get_gfx_runtime() == "gfx1250" and out_dtype == dtype:
        # Re-add the original gfx1250 FT/HT backend to the tuner race next to
        # TDM. Their split-K partials and K-tail handling differ, so each
        # backend is validated by its own catalog.
        return _gfx1250_tdm_configs(m, n, k, dtype) + _gfx1250_configs(m, n, k)
    if get_gfx_runtime() in ("gfx1250", "gfx1250-strict"):
        return _gfx1250_configs(m, n, k)
    if validate_gemm_a16w16_candidate is None:
        return []
    if get_gfx_runtime() != "gfx950":
        return []

    split_k_candidates = list(range(1, 17))
    selections = {
        "block_m": [16, 32, 48, 64, 80, 96, 128, *_WIDE_GRID_BLOCK_M, 256],
        "block_n": [16, 32, 64, 80, 96, 128, 160, 256],
        "block_k": [64, 128, 256],
        "stages": list(range(2, 10)),
        "split_k": split_k_candidates,
        "m_waves": [1, 2, 4],
        "n_waves": [1, 2, 4],
        "k_waves": [1, 2, 4, 8],
        "group_m": [0, 4],
        "use_half_tile_interleaved": [False, True],
    }
    configs = [
        dict(zip(selections, combo))
        for combo in itertools.product(*selections.values())
    ]
    # Stagger and B cache-policy copies cover only the original grid with
    # whole load rounds. Copying the added tiles too overflows the tuning budget.
    memory_bases = {
        _config_key(config)
        for config in configs
        if config["block_m"] not in _WIDE_GRID_BLOCK_M
    }

    def fits_workspace(split_k):
        return split_k * m * n <= SPLIT_K_WORKSPACE_MAX_ELEMS

    # Tiles outside the grid: (block_m, block_n, stages, split_k, m_waves,
    # n_waves, k_waves, group_m, use_half_tile_interleaved), block_k 64.
    added = [(256, 256, 2, 1, 2, 4, 1, group_m, True) for group_m in (1, 2, 8, 16)]
    added += [
        (256, 256, 2, split_k, 2, 4, 1, group_m, True)
        for split_k in split_k_candidates[1:]
        if fits_workspace(split_k)
        for group_m in (8, 16)
    ]
    if m <= 320 and k % 5 == 0:
        added.append((320, 192, 2, 5, 4, 2, 1, 0, False))
    added += [
        (320, 192, 2, split_k, 4, 4, 1, 0, False)
        for split_k in (2, 4)
        if k % split_k == 0 and fits_workspace(split_k)
    ]
    if 384 < m <= 400 and k % 4 == 0:
        added.append((400, 128, 2, 4, 5, 2, 1, 0, False))
    if m <= 320 and k % 7 == 0:
        added.append((320, 192, 2, 7, 4, 4, 1, 0, False))
    if k % 7 == 0 and fits_workspace(7):
        added += [
            (256, 256, 2, 7, 4, 2, 1, 0, False),
            (256, 256, 2, 7, 2, 4, 1, 0, False),
        ]
    if 320 < m <= 384 and k % 7 == 0:
        added.append((384, 192, 2, 7, 8, 1, 1, 0, False))
    added += [
        (256, 192, 2, 1, 4, 4, 1, 0, False),
        (288, 192, 2, 1, 2, 4, 1, 0, False),
        (320, 224, 2, 1, 4, 2, 1, 0, False),
        (320, 224, 2, 1, 4, 2, 1, 2, False),
        (320, 224, 2, 1, 4, 2, 1, 4, False),
        (320, 224, 2, 1, 4, 2, 1, 16, False),
        (224, 320, 2, 1, 2, 4, 1, 8, False),
        (224, 192, 3, 1, 2, 6, 1, 0, False),
        (160, 192, 3, 1, 2, 4, 1, 16, False),
        (192, 192, 3, 1, 3, 4, 1, 0, False),
        (128, 128, 3, 1, 2, 2, 2, 1, False),
        (128, 128, 3, 1, 4, 4, 1, 1, False),
    ]
    configs += [
        dict(zip(selections, (block_m, block_n, 64, *fields)))
        for block_m, block_n, *fields in added
    ]
    is_large_gemm = m >= 4096 and n >= 4096 and k >= 4096
    if is_large_gemm:
        configs = [
            config
            for config in configs
            if (
                config["use_half_tile_interleaved"]
                and config["block_m"] == 256
                and config["block_n"] == 256
                and config["block_k"] == 64
                and config["stages"] == 2
                and config["split_k"] == 1
                and config["m_waves"] == 2
                and config["n_waves"] == 4
                and config["k_waves"] == 1
            )
        ]
    device_props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if not is_large_gemm:
        configs = GemmConfigPruner(
            m,
            n,
            k,
            device_props,
            2,
            max_split_grid_rounds=3,
            whole_tile_splits=True,
        ).prune(configs)

    in_dtype_id = (
        GEMM_A16W16_DTYPE_FP16 if dtype == torch.float16 else GEMM_A16W16_DTYPE_BF16
    )
    out_dtype_id = GEMM_A16W16_DTYPE_FP32 if out_dtype == torch.float32 else in_dtype_id
    valid_configs = []
    memory_configs = []
    for config in configs:
        if not is_large_gemm and not config["use_half_tile_interleaved"]:
            mma_m_iters = config["block_m"] // config["m_waves"] // 16
            mma_n_iters = config["block_n"] // config["n_waves"] // 16
            # Decode tiles can stream a wider N panel per wave. The old
            # four-repeat cutoff excluded 128x96 / 4x1-wave candidates.
            max_n_iters = 8 if m <= 128 and m <= config["block_m"] else 4
            if (mma_m_iters > 4 or mma_n_iters > max_n_iters) and (
                (config["block_m"], config["block_n"])
                not in (
                    (224, 256),
                    (320, 192),
                    (256, 192),
                    (288, 192),
                    (320, 224),
                    (224, 320),
                    (224, 192),
                    (160, 192),
                    (192, 192),
                    (384, 192),
                    (256, 256),
                    (400, 128),
                )
            ):
                continue

        validation_config = {
            **config,
            "in_dtype_id": in_dtype_id,
            "out_dtype_id": out_dtype_id,
            "a_is_transposed": False,
            "b_is_transposed": True,
            "has_bias": has_bias,
        }
        param = validate_gemm_a16w16_candidate(m, n, k, validation_config)
        if param is not None and (
            config["use_half_tile_interleaved"]
            or config["split_k"] ** 2 * mma_m_iters * mma_n_iters
            <= GFX950_MAX_FRAGMENT_SPLIT_K_UNROLL
            or param.lds_combine
        ):
            valid_configs.append(config)
            # Stagger is a measured option, never a global default. At small
            # M, a single row tile streams B; preserve the original catalog
            # and let tuning race stagger and B cache policy against the original.
            if (
                m <= 128
                and m <= config["block_m"]
                and _config_key(config) in memory_bases
                and _whole_load_rounds(param)
            ):
                memory_configs.extend(
                    {**config, "k_stagger": stride, "b_non_temporal": nt}
                    for stride in (0, 1, 3)
                    for nt in (False, True)
                    if stride or nt
                )

        # Atomic and workspace reductions trade launch count for traffic.
        # Validate workspace independently because an unsafe HTI atomic base
        # can still have a safe workspace reduction.
        workspace_config = {**validation_config, "use_split_k_workspace": True}
        if split_k_workspace_supported(
            m, n, config["split_k"], out_dtype_id, has_bias
        ) and validate_gemm_a16w16_candidate(m, n, k, workspace_config):
            valid_configs.append({**config, "use_split_k_workspace": True})
    skinny_configs = []
    if dtype == out_dtype == torch.bfloat16 and not has_bias and 0 < m <= 128:
        # The public wrapper and tuned-name parser already support skinny,
        # but the tuner previously generated only FT/HTI candidates.
        block_m = -(-m // 8) * 8
        for block_n, block_k, stages, k_waves in itertools.product(
            (16, 24, 32, 48, 64, 72, 80, 96), (32, 64, 128), (2, 3, 4, 6), (2, 4, 8)
        ):
            if skinny_config_error(n, k, block_m, block_n, block_k, stages, k_waves):
                continue
            skinny_configs.append(
                {
                    "block_m": block_m,
                    "block_n": block_n,
                    "block_k": block_k,
                    "stages": stages,
                    "split_k": 1,
                    "m_waves": 1,
                    "n_waves": 1,
                    "k_waves": k_waves,
                    "group_m": 0,
                    "use_half_tile_interleaved": False,
                    "policy": "sk",
                }
            )
    band_configs = []
    if dtype == out_dtype == torch.bfloat16 and not has_bias:
        config = band_stream_config(m, n, k)
        if config is not None and device_props.multi_processor_count == 256:
            band_configs.append(config)
    ring_configs = get_flydsl_ring_configs(m, n, k, dtype, out_dtype, has_bias)
    ring_splitk_configs = get_flydsl_ring_splitk_configs(
        m, n, k, dtype, out_dtype, has_bias
    )
    return (
        valid_configs
        + memory_configs
        + skinny_configs
        + band_configs
        + ring_configs
        + ring_splitk_configs
    )
