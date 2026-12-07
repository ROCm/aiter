# SPDX-License-Identifier: MIT

"""Shared configuration, layouts, and numeric primitives for BF16 decode GEMM."""

from __future__ import annotations

import functools
import re
from collections.abc import Iterator
from dataclasses import dataclass, replace
from enum import Enum
from itertools import product
from typing import TypeAlias

import flydsl.expr as fx
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T

from aiter.jit.utils.chip_info import get_cu_num, get_lds_capacity_bytes

# Host configuration, validation, naming, and enumeration.
WAVE_SIZE = 64
MFMA_K = 4
BF16_BYTES = 2
CACHE_POLICY_DEFAULT = 0
CACHE_POLICY_NON_TEMPORAL = 0x2
_CACHE_POLICY_MASK = 0x13


def validate_cache_policy(cache_policy: int) -> None:
    """Reject cache-policy bits that gfx942 lowering would silently discard."""
    if cache_policy < 0 or cache_policy & ~_CACHE_POLICY_MASK:
        raise ValueError(f"unsupported cache policy: {cache_policy:#x}")


class OutputRounding(str, Enum):
    RNE = "rne"


class ReductionMode(str, Enum):
    DPP = "dpp"
    BPERMUTE = "bpermute"


class ContractionMode(str, Enum):
    SCALAR_F32 = "scalar"
    PACKED_F32 = "packed"
    DOT2_BF16 = "dot2"


class ActivationSource(str, Enum):
    GLOBAL = "global"
    FULL_LDS = "lds"


@dataclass(frozen=True)
class DecodeArchTraits:
    arch: str
    supports_dot2: bool
    supports_two_stage: bool


ARCH_TRAITS = {
    "gfx942": DecodeArchTraits(
        arch="gfx942",
        supports_dot2=False,
        supports_two_stage=False,
    ),
    "gfx950": DecodeArchTraits(
        arch="gfx950",
        supports_dot2=True,
        supports_two_stage=True,
    ),
}


def get_decode_arch_traits(arch: str) -> DecodeArchTraits:
    try:
        return ARCH_TRAITS[arch]
    except KeyError as error:
        raise ValueError(
            f"BF16 decode GEMM requires gfx942 or gfx950, got {arch}"
        ) from error


@dataclass(frozen=True)
class WaveDecodeConfig:
    """One-wave/no-LDS policy axes."""

    m_per_wave: int
    n_per_wave: int = 1
    kvec: int = 8
    prefetch_depth: int = 0
    waves_per_eu: int = 4
    b_cache_modifier: int = CACHE_POLICY_DEFAULT
    reduction: ReductionMode = ReductionMode.DPP
    contraction: ContractionMode = ContractionMode.SCALAR_F32
    output_rounding: OutputRounding = OutputRounding.RNE

    def validate(self, *, m: int, n: int, k: int, arch: str) -> None:
        traits = get_decode_arch_traits(arch)
        _validate_problem(m, n, k)
        if not self.m_per_wave or m % self.m_per_wave:
            raise ValueError(
                "wave policy requires m_per_wave to exactly divide M without "
                f"padding or a masked M tail, got M={m}, m_per_wave={self.m_per_wave}"
            )
        if self.n_per_wave not in (1, 2, 4):
            raise ValueError("n_per_wave must be 1, 2, or 4")
        if n % self.n_per_wave:
            raise ValueError("N must be divisible by n_per_wave")
        if self.kvec not in (2, 4, 8):
            raise ValueError("kvec must be 2, 4, or 8")
        if self.prefetch_depth not in (0, 1, 2):
            raise ValueError("prefetch_depth must be 0, 1, or 2")
        if arch == "gfx942" and self.prefetch_depth == 2:
            raise ValueError("two-stage wave prefetch is gfx950-only")
        if self.waves_per_eu not in (1, 2, 4):
            raise ValueError("waves_per_eu must be 1, 2, or 4")
        validate_cache_policy(self.b_cache_modifier)
        if self.contraction == ContractionMode.DOT2_BF16 and not traits.supports_dot2:
            raise ValueError("dot2 BF16 contraction requires gfx950")
        if arch == "gfx950" and self.contraction != ContractionMode.DOT2_BF16:
            raise ValueError("gfx950 wave policy uses native dot2 BF16 contraction")
        if self.reduction == ReductionMode.DPP and k % self.kvec:
            raise ValueError("DPP reduction requires K divisible by kvec")


@dataclass(frozen=True)
class BlockMfmaDecodeConfig:
    """Multi-wave 4x4x4 BF16 MFMA policy axes.

    ``workgroups_per_cu`` is a grid-cap multiplier, not a promise that this
    many workgroups can reside simultaneously on each CU. Actual residency
    also depends on compiler-assigned registers and device scheduling.
    """

    waves_per_workgroup: int = 8
    columns_per_wave: int = 1
    activation_source: ActivationSource = ActivationSource.GLOBAL
    b_load_width: int = MFMA_K
    k_unroll: int = 1
    prefetch_stages: int = 1
    persistent_n: bool = False
    workgroups_per_cu: int = 1
    waves_per_eu: int = 0
    b_cache_modifier: int = CACHE_POLICY_DEFAULT
    output_rounding: OutputRounding = OutputRounding.RNE

    def validate(self, *, m: int, n: int, k: int, arch: str) -> None:
        traits = get_decode_arch_traits(arch)
        _validate_problem(m, n, k)
        if self.waves_per_workgroup not in (4, 8, 12, 16):
            raise ValueError("waves_per_workgroup must be 4, 8, 12, or 16")
        if self.columns_per_wave not in (1, 2, 4):
            raise ValueError("columns_per_wave must be 1, 2, or 4")
        if self.b_load_width not in (4, 8):
            raise ValueError("b_load_width must be 4 or 8")
        if self.k_unroll not in (1, 2):
            raise ValueError("k_unroll must be 1 or 2")
        if self.prefetch_stages not in (1, 2):
            raise ValueError("prefetch_stages must be 1 or 2")
        if self.prefetch_stages == 2 and not traits.supports_two_stage:
            raise ValueError("two-stage BlockMFMA prefetch requires gfx950")
        if self.workgroups_per_cu not in (1, 2, 4):
            raise ValueError("workgroups_per_cu must be 1, 2, or 4")
        if self.persistent_n:
            if self.activation_source != ActivationSource.FULL_LDS:
                raise ValueError(
                    "N persistence requires full-A LDS staging so A is loaded "
                    "once and safely reused across N turns"
                )
        elif self.workgroups_per_cu != 1:
            raise ValueError("workgroups_per_cu only applies to N-persistent BlockMFMA")
        if self.waves_per_eu not in (0, 1, 2, 4):
            raise ValueError("waves_per_eu must be 0, 1, 2, or 4")
        validate_cache_policy(self.b_cache_modifier)
        if self.activation_source == ActivationSource.FULL_LDS:
            required = block_mfma_lds_bytes(m, k)
            lds_limit = get_lds_capacity_bytes(arch)
            if required > lds_limit:
                raise ValueError(
                    f"full A LDS requires {required} bytes, exceeding the "
                    f"{lds_limit}-byte {arch} limit"
                )


DecodeConfig: TypeAlias = WaveDecodeConfig | BlockMfmaDecodeConfig


# The decode kernels are exact-M specializations for M = 1..DECODE_MAX_M.
DECODE_MAX_M = 5


def _validate_problem(m: int, n: int, k: int) -> None:
    if not 1 <= m <= DECODE_MAX_M:
        raise ValueError("BF16 decode GEMM supports exact M in [1, 5]")
    if n <= 0 or k <= 0:
        raise ValueError("BF16 decode GEMM requires positive N and K")


def block_mfma_persistent_grid(
    n: int,
    config: BlockMfmaDecodeConfig,
    *,
    num_cus: int,
) -> tuple[int, int]:
    """Return persistent grid workgroups and N-turn count."""
    if not isinstance(num_cus, int) or num_cus <= 0:
        raise ValueError(f"num_cus must be a positive integer, got {num_cus!r}")
    tile_columns = config.waves_per_workgroup * config.columns_per_wave
    logical_workgroups = (n + tile_columns - 1) // tile_columns
    grid_cap = num_cus * config.workgroups_per_cu
    grid_workgroups = min(logical_workgroups, grid_cap)
    persistent_turns = (logical_workgroups + grid_workgroups - 1) // grid_workgroups
    return grid_workgroups, persistent_turns


def block_mfma_staged_k(k: int) -> int:
    padded = k + (MFMA_K if k % (WAVE_SIZE * MFMA_K) else 0)
    return (padded + 7) // 8 * 8


def block_mfma_lds_bytes(m: int, k: int) -> int:
    return m * block_mfma_staged_k(k) * BF16_BYTES


_NON_TEMPORAL_WEIGHT_BYTES = 8 * 1024 * 1024
_BLOCK_TILE_PRESETS = (
    (4, 1),
    (8, 1),
    (8, 2),
    (12, 1),
    (16, 1),
    (16, 2),
    (16, 4),
)


def _decode_cache_options(n: int, k: int) -> tuple[int, ...]:
    if n * k * BF16_BYTES >= _NON_TEMPORAL_WEIGHT_BYTES:
        return CACHE_POLICY_DEFAULT, CACHE_POLICY_NON_TEMPORAL
    return (CACHE_POLICY_DEFAULT,)


def _wave_prefetch_options(k: int, arch: str) -> tuple[int, ...]:
    # Depth 1 builds the same kernel as depth 0 (one tile loaded, then
    # accumulated), so the tuner times it once, as 0.
    options = [0]
    if arch == "gfx950" and k >= WAVE_SIZE * 8:
        options.append(2)
    return tuple(options)


def _block_pipeline_presets(arch: str) -> tuple[tuple[int, int, int], ...]:
    presets = [(4, 1, 1), (8, 1, 1), (8, 2, 1)]
    if arch == "gfx950":
        presets.append((8, 2, 2))
    return tuple(presets)


def _persistent_grid_options(
    n: int,
    config: BlockMfmaDecodeConfig,
    *,
    num_cus: int,
) -> tuple[int, ...]:
    """Keep grid caps whose final turn wastes at most one quarter of the grid."""
    tile_columns = config.waves_per_workgroup * config.columns_per_wave
    logical_workgroups = (n + tile_columns - 1) // tile_columns
    if logical_workgroups < 2:
        return ()
    options = []
    seen_grids = set()
    for workgroups_per_cu in (1, 2, 4):
        grid = min(logical_workgroups, num_cus * workgroups_per_cu)
        if grid in seen_grids:
            continue
        turns = (logical_workgroups + grid - 1) // grid
        scheduled = grid * turns
        if scheduled - logical_workgroups <= max(1, grid // 4):
            options.append(workgroups_per_cu)
            seen_grids.add(grid)
    return tuple(options)


def iter_gemm_decode_configs(
    m: int,
    n: int,
    k: int,
    arch: str,
    *,
    num_cus: int | None = None,
) -> Iterator[DecodeConfig]:
    """Enumerate the bounded production tuning catalog.

    The supported catalog includes every exact-M Wave tile, direct BlockMFMA
    tiles from the measured 4/8/12/16-wave families, and N-persistent
    BlockMFMA whenever full-A LDS is legal. It intentionally does not form the
    raw Cartesian product of every axis: prefetch depth is K-aware, the
    non-temporal cache variant is reserved for weights of at least 8 MiB, and
    persistent grid caps with more than 25% final-turn waste are omitted.
    Stable names remain capable of representing any individually legal config.
    """
    _validate_problem(m, n, k)
    get_decode_arch_traits(arch)
    if num_cus is None:
        num_cus = get_cu_num()
    if not isinstance(num_cus, int) or num_cus <= 0:
        raise ValueError(f"num_cus must be a positive integer, got {num_cus!r}")

    seen: set[DecodeConfig] = set()

    def emit(config: DecodeConfig) -> Iterator[DecodeConfig]:
        try:
            config.validate(m=m, n=n, k=k, arch=arch)
        except ValueError:
            return
        if config not in seen:
            seen.add(config)
            yield config

    contractions = (
        (ContractionMode.SCALAR_F32, ContractionMode.PACKED_F32)
        if arch == "gfx942"
        else (ContractionMode.DOT2_BF16,)
    )
    exact_m_divisors = tuple(mp for mp in range(1, m + 1) if m % mp == 0)
    n_tiles = tuple(np for np in (1, 2, 4) if n % np == 0)
    for values in product(
        exact_m_divisors,
        (2, 4, 8),
        n_tiles,
        _wave_prefetch_options(k, arch),
        (2, 4),
        _decode_cache_options(n, k),
        tuple(ReductionMode),
        contractions,
    ):
        mp, kvec, np, prefetch, wpe, cache, reduction, contraction = values
        if reduction == ReductionMode.DPP and k % kvec:
            continue
        yield from emit(
            WaveDecodeConfig(
                m_per_wave=mp,
                n_per_wave=np,
                kvec=kvec,
                prefetch_depth=prefetch,
                waves_per_eu=wpe,
                b_cache_modifier=cache,
                reduction=reduction,
                contraction=contraction,
            )
        )

    pipelines = _block_pipeline_presets(arch)
    for values in product(
        _BLOCK_TILE_PRESETS,
        tuple(ActivationSource),
        pipelines,
        (0, 2),
        _decode_cache_options(n, k),
    ):
        (waves, columns), a_source, (b_width, unroll, prefetch), wpe, cache = values
        yield from emit(
            BlockMfmaDecodeConfig(
                waves_per_workgroup=waves,
                columns_per_wave=columns,
                activation_source=a_source,
                b_load_width=b_width,
                k_unroll=unroll,
                prefetch_stages=prefetch,
                waves_per_eu=wpe,
                b_cache_modifier=cache,
            )
        )

    # Persistence is useful beyond one historical cell, but only when full-A
    # staging fits. Keep two representative load pipelines and N-aware grid
    # caps; direct variants above remain available for every legal shape.
    persistent_pipelines = (pipelines[0], pipelines[-1])
    for (waves, columns), (b_width, unroll, prefetch), wpe in product(
        _BLOCK_TILE_PRESETS,
        persistent_pipelines,
        (0, 2),
    ):
        base = BlockMfmaDecodeConfig(
            waves_per_workgroup=waves,
            columns_per_wave=columns,
            activation_source=ActivationSource.FULL_LDS,
            b_load_width=b_width,
            k_unroll=unroll,
            prefetch_stages=prefetch,
            persistent_n=True,
            waves_per_eu=wpe,
        )
        try:
            base.validate(m=m, n=n, k=k, arch=arch)
        except ValueError:
            continue
        for grid in _persistent_grid_options(n, base, num_cus=num_cus):
            yield from emit(replace(base, workgroups_per_cu=grid))


_NAME_RE = re.compile(
    r"^flydsl_decode_a(?P<arch>gfx\d+)_m(?P<m>\d+)_n(?P<n>\d+)_k(?P<k>\d+)_"
    r"(?P<body>.+)$"
)


def gemm_decode_kernel_name(
    arch: str,
    m: int,
    n: int,
    k: int,
    config: DecodeConfig,
    *,
    has_bias: bool = False,
) -> str:
    prefix = f"flydsl_decode_a{arch}_m{m}_n{n}_k{k}_"
    if isinstance(config, WaveDecodeConfig):
        name = prefix + (
            f"pwave_mp{config.m_per_wave}_np{config.n_per_wave}_kv{config.kvec}_"
            f"pf{config.prefetch_depth}_we{config.waves_per_eu}_"
            f"cp{config.b_cache_modifier}_rd{config.reduction.value}_"
            f"ct{config.contraction.value}_or{config.output_rounding.value}"
        )
    else:
        name = prefix + (
            f"pblock_ww{config.waves_per_workgroup}_cw{config.columns_per_wave}_"
            f"as{config.activation_source.value}_bl{config.b_load_width}_"
            f"ku{config.k_unroll}_pf{config.prefetch_stages}_"
            f"pn{int(config.persistent_n)}_g{config.workgroups_per_cu}_"
            f"we{config.waves_per_eu}_cp{config.b_cache_modifier}_"
            f"or{config.output_rounding.value}"
        )
    return name + ("_BIAS" if has_bias else "")


# Cached: the dispatcher re-parses the same tuned kernel name on every launch,
# and rebuilding the config from the string costs about 4.4 us of host time -
# comparable to the kernels themselves at M=1.
@functools.lru_cache(maxsize=1024)
def parse_gemm_decode_kernel_name(
    name: str,
) -> tuple[str, int, int, int, DecodeConfig, bool]:
    match = _NAME_RE.fullmatch(name)
    if match is None:
        raise ValueError(f"invalid FlyDSL decode kernel name: {name!r}")
    arch = match.group("arch")
    m, n, k = (int(match.group(field)) for field in ("m", "n", "k"))
    body = match.group("body")
    has_bias = body.endswith("_BIAS")
    if has_bias:
        body = body.removesuffix("_BIAS")
    if body.startswith("pwave_"):
        wave = re.fullmatch(
            r"pwave_mp(\d+)_np(\d+)_kv(\d+)_pf(\d+)_we(\d+)_cp(\d+)_"
            r"rd([a-z]+)_ct([a-z0-9]+)_or([a-z]+)",
            body,
        )
        if wave is None:
            raise ValueError(f"invalid wave decode kernel name: {name!r}")
        config: DecodeConfig = WaveDecodeConfig(
            m_per_wave=int(wave.group(1)),
            n_per_wave=int(wave.group(2)),
            kvec=int(wave.group(3)),
            prefetch_depth=int(wave.group(4)),
            waves_per_eu=int(wave.group(5)),
            b_cache_modifier=int(wave.group(6)),
            reduction=ReductionMode(wave.group(7)),
            contraction=ContractionMode(wave.group(8)),
            output_rounding=OutputRounding(wave.group(9)),
        )
    else:
        block = re.fullmatch(
            r"pblock_ww(\d+)_cw(\d+)_as([a-z]+)_bl(\d+)_ku(\d+)_"
            r"pf(\d+)_pn([01])_g(\d+)_we(\d+)_cp(\d+)_or([a-z]+)",
            body,
        )
        if block is None:
            raise ValueError(f"invalid BlockMFMA decode kernel name: {name!r}")
        config = BlockMfmaDecodeConfig(
            waves_per_workgroup=int(block.group(1)),
            columns_per_wave=int(block.group(2)),
            activation_source=ActivationSource(block.group(3)),
            b_load_width=int(block.group(4)),
            k_unroll=int(block.group(5)),
            prefetch_stages=int(block.group(6)),
            persistent_n=bool(int(block.group(7))),
            workgroups_per_cu=int(block.group(8)),
            waves_per_eu=int(block.group(9)),
            b_cache_modifier=int(block.group(10)),
            output_rounding=OutputRounding(block.group(11)),
        )
    config.validate(m=m, n=n, k=k, arch=arch)
    canonical = gemm_decode_kernel_name(
        arch,
        m,
        n,
        k,
        config,
        has_bias=has_bias,
    )
    if canonical != name:
        raise ValueError(
            f"non-canonical FlyDSL decode kernel name: {name!r}; "
            f"expected {canonical!r}"
        )
    return arch, m, n, k, config, has_bias


# The small-M policies of the FlyDSL hgemm dispatch. Their configurations are
# carried in the hgemm config dict and kernel name: the common fields keep
# their meaning where it matches, the rest go to the optional small-M fields of
# the hgemm name (see gemm_kernels.py).
SMALL_M_WAVE_POLICY = "smw"
SMALL_M_BLOCK_MFMA_POLICY = "smbm"
SMALL_M_POLICIES = (SMALL_M_WAVE_POLICY, SMALL_M_BLOCK_MFMA_POLICY)
_CONTRACTION_CODES = {
    ContractionMode.DOT2_BF16: "",
    ContractionMode.SCALAR_F32: "s",
    ContractionMode.PACKED_F32: "p",
}


def small_m_config_to_hgemm(config: DecodeConfig) -> dict:
    """The hgemm config dict of one small-M configuration.

    Wave: t<m_per_wave>x<n_per_wave>x<kvec>x<prefetch_depth>, one wave (w1x1x1).
    BlockMFMA: t4x<columns_per_wave>x<b_load_width>x<prefetch_stages> (4 = the
    M of the 4x4x4 MFMA), w1x<waves_per_workgroup>x<k_unroll>,
    gm<workgroups_per_cu>.
    """
    if config.b_cache_modifier not in (
        CACHE_POLICY_DEFAULT,
        CACHE_POLICY_NON_TEMPORAL,
    ):
        raise ValueError(
            "small-M hgemm names carry only the default or non-temporal B policy"
        )
    common = {
        "split_k": 1,
        "k_stagger": 0,
        "use_half_tile_interleaved": False,
        "b_non_temporal": config.b_cache_modifier == CACHE_POLICY_NON_TEMPORAL,
        "waves_per_eu": config.waves_per_eu,
    }
    if isinstance(config, WaveDecodeConfig):
        return {
            **common,
            "policy": SMALL_M_WAVE_POLICY,
            "block_m": config.m_per_wave,
            "block_n": config.n_per_wave,
            "block_k": config.kvec,
            "stages": config.prefetch_depth,
            "m_waves": 1,
            "n_waves": 1,
            "k_waves": 1,
            "group_m": 0,
            "reduction_bpermute": config.reduction == ReductionMode.BPERMUTE,
            "contraction": _CONTRACTION_CODES[config.contraction],
            "a_lds": False,
            "persistent_n": False,
        }
    return {
        **common,
        "policy": SMALL_M_BLOCK_MFMA_POLICY,
        "block_m": MFMA_K,
        "block_n": config.columns_per_wave,
        "block_k": config.b_load_width,
        "stages": config.prefetch_stages,
        "m_waves": 1,
        "n_waves": config.waves_per_workgroup,
        "k_waves": config.k_unroll,
        "group_m": config.workgroups_per_cu,
        "reduction_bpermute": False,
        "contraction": "",
        "a_lds": config.activation_source == ActivationSource.FULL_LDS,
        "persistent_n": config.persistent_n,
    }


def small_m_config_from_hgemm(config: dict) -> DecodeConfig:
    """The small-M configuration of an hgemm config dict; ValueError if none."""
    policy = config.get("policy")
    cache = (
        CACHE_POLICY_NON_TEMPORAL
        if config.get("b_non_temporal")
        else CACHE_POLICY_DEFAULT
    )
    if config.get("split_k", 1) != 1 or config.get("k_stagger", 0):
        raise ValueError("small-M policies take neither split-K nor K-stagger")
    if config.get("use_half_tile_interleaved"):
        raise ValueError("small-M policies have no half-tile mode")
    if policy == SMALL_M_WAVE_POLICY:
        waves = (
            config["m_waves"],
            config["n_waves"],
            config["k_waves"],
            config["group_m"],
        )
        if waves != (1, 1, 1, 0):
            raise ValueError("the small-M wave policy is one wave: w1x1x1, gm0")
        if config.get("a_lds") or config.get("persistent_n"):
            raise ValueError(
                "the small-M wave policy reads A directly and is not persistent"
            )
        codes = {code: mode for mode, code in _CONTRACTION_CODES.items()}
        contraction = codes.get(config.get("contraction", ""))
        if contraction is None:
            raise ValueError(
                f"unknown small-M contraction {config.get('contraction')!r}"
            )
        return WaveDecodeConfig(
            m_per_wave=config["block_m"],
            n_per_wave=config["block_n"],
            kvec=config["block_k"],
            prefetch_depth=config["stages"],
            waves_per_eu=config.get("waves_per_eu", 4),
            b_cache_modifier=cache,
            reduction=(
                ReductionMode.BPERMUTE
                if config.get("reduction_bpermute")
                else ReductionMode.DPP
            ),
            contraction=contraction,
        )
    if policy == SMALL_M_BLOCK_MFMA_POLICY:
        if config["block_m"] != MFMA_K or config["m_waves"] != 1:
            raise ValueError("the small-M BlockMFMA policy is t4x..., w1x...")
        if config.get("reduction_bpermute") or config.get("contraction", ""):
            raise ValueError(
                "the small-M BlockMFMA policy has no reduction or contraction mode"
            )
        return BlockMfmaDecodeConfig(
            waves_per_workgroup=config["n_waves"],
            columns_per_wave=config["block_n"],
            activation_source=(
                ActivationSource.FULL_LDS
                if config.get("a_lds")
                else ActivationSource.GLOBAL
            ),
            b_load_width=config["block_k"],
            k_unroll=config["k_waves"],
            prefetch_stages=config["stages"],
            persistent_n=bool(config.get("persistent_n")),
            workgroups_per_cu=config["group_m"],
            waves_per_eu=config.get("waves_per_eu", 0),
            b_cache_modifier=cache,
        )
    raise ValueError(f"not a small-M policy: {policy!r}")


def unused_tensor_arg(value, placeholder):
    """FlyDSL kernel tensor slots cannot be None; use ``placeholder`` when unused."""
    return placeholder if value is None else value


# Layout, address, and data-movement helpers.
def make_buffer_matrix(
    tensor,
    rows: int,
    columns: int,
    row_stride=None,
):
    """Buffer-backed ``rows x columns`` view of a row-major tensor.

    ``row_stride`` is the distance between rows in elements, a runtime value for
    an activation that is a slice of a wider tensor. Callers that pass it address
    the view with an explicit row stride; the layout below only fixes the shape.
    """
    if row_stride is None:
        num_records_bytes = rows * columns * BF16_BYTES
    else:
        # Bytes from the first to the last element of the strided matrix.
        num_records_bytes = (
            fx.Int64(fx.Int32(row_stride)) * fx.Int64(rows - 1) + fx.Int64(columns)
        ) * fx.Int64(BF16_BYTES)
    buffer = fx.rocdl.make_buffer_tensor(
        tensor,
        max_size=False,
        num_records_bytes=num_records_bytes,
    )
    return fx.make_view(
        fx.get_iter(buffer),
        fx.make_layout((rows, columns), (columns, 1)),
    )


def make_buffer_vector(tensor, length: int):
    buffer = fx.rocdl.make_buffer_tensor(
        tensor,
        max_size=False,
        num_records_bytes=length * BF16_BYTES,
    )
    return fx.make_view(
        fx.get_iter(buffer),
        fx.make_layout(length, 1),
    )


def make_vector_view(
    tensor,
    row,
    column,
    row_stride: int,
    width: int,
):
    # FlyDSL 0.3.0 crd2idx normalizes dynamic coordinates. These coordinates
    # are already proven in bounds, so keep the physical offset explicit at
    # this address-generation boundary.
    element = fx.Int32(row) * fx.Int32(row_stride) + fx.Int32(column)
    pointer = fx.add_offset(fx.get_iter(tensor), fx.make_int_tuple(element))
    return fx.make_view(pointer, fx.make_layout(width, 1))


def buffer_load_cached(
    tensor, row, column, row_stride: int, width: int, cache_modifier
):
    # A plain view load cannot carry a cache policy; the buffer copy atom can.
    # The kernels build their tensors with make_buffer_matrix, so the view is
    # already buffer-backed.
    atom = fx.make_copy_atom(
        fx.rocdl.BufferCopy(width * tensor.dtype.width, cache_modifier), tensor.dtype
    )
    registers = fx.make_rmem_tensor(fx.make_layout(width, 1), tensor.dtype)
    fx.copy(atom, make_vector_view(tensor, row, column, row_stride, width), registers)
    return registers.load()


def load_vector(
    tensor,
    row,
    column,
    row_stride: int,
    width: int,
    cache_modifier: int = 0,
):
    if cache_modifier:
        return buffer_load_cached(
            tensor, row, column, row_stride, width, cache_modifier
        )
    return make_vector_view(tensor, row, column, row_stride, width).load()


def load_scalar(
    tensor,
    row,
    column,
    row_stride: int,
    cache_modifier: int = 0,
):
    if cache_modifier:
        return buffer_load_cached(tensor, row, column, row_stride, 1, cache_modifier)[0]
    element = fx.Int32(row) * fx.Int32(row_stride) + fx.Int32(column)
    pointer = fx.add_offset(fx.get_iter(tensor), fx.make_int_tuple(element))
    return fx.make_view(pointer, fx.make_layout(1, 1))[0]


def wave_lane_coordinates(thread_id, waves: int):
    return fx.idx2crd(
        thread_id,
        fx.make_layout((waves, WAVE_SIZE), (WAVE_SIZE, 1)),
    ).unpack()


def padded_row_coordinates(
    slot,
    rows: int,
    values_per_row: int,
):
    """Map a cooperative slot to a padded physical row and row-local value.

    The physical row mode is power-of-two padded so FlyDSL's coordinate
    normalization lowers to a mask instead of integer remainder. The staging
    predicate limits slots to the logical ``rows`` and leaves padded rows
    unreachable.
    """
    return fx.idx2crd(
        slot,
        fx.make_layout(
            (1 << (rows - 1).bit_length(), values_per_row),
            (values_per_row, 1),
        ),
    ).unpack()


def k_element(
    chunk,
    lane,
    value,
    chunks: int,
    width: int,
):
    return fx.Int32(
        fx.get_scalar(
            fx.crd2idx(
                (chunk, lane, value),
                fx.make_layout(
                    (chunks, WAVE_SIZE, width),
                    (WAVE_SIZE * width, width, 1),
                ),
            )
        )
    )


# Compiler-sensitive numeric, MFMA, DPP, and tail helpers.
def pack_bf16x2(lo, hi):
    # Element 0 lands in the low half of the i32, matching lo | hi << 16.
    return fx.Vector.from_elements([lo, hi], fx.BFloat16).bitcast(fx.Int32)[0]


def _bf16x2(packed):
    return fx.Vector.from_elements([packed], fx.Int32).bitcast(fx.BFloat16)


def unpack_bf16x2_f32(packed):
    # bf16 -> f32 is exact: the bf16 bits become the high half of the f32.
    pair = _bf16x2(packed)
    return pair[0].to(fx.Float32), pair[1].to(fx.Float32)


def prepare_pair(packed, contraction: ContractionMode):
    if contraction == ContractionMode.DOT2_BF16:
        return packed
    expanded = unpack_bf16x2_f32(packed)
    if contraction == ContractionMode.PACKED_F32:
        return fx.Vector.from_elements(list(expanded), fx.Float32)
    return expanded


def zero_wave_accumulator(contraction: ContractionMode):
    if contraction == ContractionMode.PACKED_F32:
        return fx.Vector.filled(2, 0.0, fx.Float32)
    return fx.Float32(0.0)


def contract_pair(accumulator, a_pair, b_pair, contraction: ContractionMode):
    if contraction == ContractionMode.DOT2_BF16:
        return fx.Float32(
            fx.rocdl.fdot2_f32_bf16_(
                T.f32,
                _bf16x2(a_pair).ir_value(),
                _bf16x2(b_pair).ir_value(),
                fx.Float32(accumulator).ir_value(),
            )
        )
    if contraction == ContractionMode.PACKED_F32:
        return fx.fma(fx.Vector(a_pair), fx.Vector(b_pair), fx.Vector(accumulator))
    accumulator = fx.fma(a_pair[0], b_pair[0], fx.Float32(accumulator))
    return fx.fma(a_pair[1], b_pair[1], accumulator)


def dpp_move_f32(value, control: int):
    value = fx.Float32(value).ir_value()
    return fx.rocdl.update_dpp(
        T.f32,
        value,
        value,
        control,
        0xF,
        0xF,
        True,
    )


# DPP controls: row_shr:n is 0x110 + n, row_bcast:15 is 0x142, row_bcast:31 is 0x143.
DPP_ROW_SHR = 0x110
DPP_ROW_BCAST15 = 0x142
DPP_ROW_BCAST31 = 0x143


def dpp_add_f32(value, control: int):
    # bound_ctrl makes lanes without a source read zero, so they keep their value.
    # A zero old value (rather than the value itself) measured faster on small
    # K=128 rows; the result is bitwise the same.
    value = fx.Float32(value)
    moved = fx.rocdl.update_dpp(
        T.f32,
        fx.Float32(0.0).ir_value(),
        value.ir_value(),
        control,
        0xF,
        0xF,
        True,
    )
    return value + fx.Float32(moved)


def wavefront_reduce_sum_f32(value):
    for shift in (8, 4, 2, 1):
        value = dpp_add_f32(value, DPP_ROW_SHR + shift)
    value = dpp_add_f32(value, DPP_ROW_BCAST15)
    return dpp_add_f32(value, DPP_ROW_BCAST31)


def bpermute_reduce_sum_f32(value, lane):
    value = fx.Float32(value)
    for stage in range_constexpr(6):
        partner = lane ^ fx.Int32(1 << stage)
        peer_i32 = fx.rocdl.ds_bpermute(
            T.i32,
            partner * fx.Int32(4),
            value.bitcast(fx.Int32).ir_value(),
        )
        value = value + fx.Int32(peer_i32).bitcast(fx.Float32)
    return value


def reduce_wave_accumulator(accumulator, lane, contraction, reduction):
    use_dpp = reduction == ReductionMode.DPP
    if contraction != ContractionMode.PACKED_F32:
        return (
            wavefront_reduce_sum_f32(accumulator)
            if use_dpp
            else bpermute_reduce_sum_f32(accumulator, lane)
        )
    lo = fx.Vector(accumulator)[0]
    hi = fx.Vector(accumulator)[1]
    if use_dpp:
        lo = wavefront_reduce_sum_f32(lo)
        hi = wavefront_reduce_sum_f32(hi)
    else:
        lo = bpermute_reduce_sum_f32(lo, lane)
        hi = bpermute_reduce_sum_f32(hi, lane)
    return fx.Float32(lo) + fx.Float32(hi)


def convert_bf16(value):
    # Round to nearest even. An explicit rounding_mode lowers to
    # constrained.fptrunc, which aborts AMDGPU ISA translation; .to() is RNE.
    return fx.Float32(value).to(fx.BFloat16)


def store_bf16(value, tensor, row, column) -> None:
    tensor[row, column] = convert_bf16(value)


def mfma_4x4x4_bf16(a_fragment, b_fragment, accumulator):
    # Kept as the rocdl call: FlyDSL's CDNA3 MMA atom has no 4x4 bf16 entry. It
    # sizes operands as M * K / 64, which is zero for 4x4x4, and aborts in MLIR.
    a_i16 = fx.Vector(a_fragment).bitcast(fx.Int16)
    b_i16 = fx.Vector(b_fragment).bitcast(fx.Int16)
    return fx.rocdl.mfma_f32_4x4x4bf16_1k_(
        T.vec(4, T.f32),
        a_i16.ir_value(),
        b_i16.ir_value(),
        fx.Vector(accumulator).ir_value(),
        0,
        0,
        fx.rocdl._blgp_attr(0),
    )


def bf16x4_slice(fragment, fragment_index: int):
    # fx has no extract_strided_slice; a shuffle with a contiguous mask is the
    # same lane selection and is what main's migrated kernels use.
    vec = fx.Vector(fragment)
    base = fragment_index * MFMA_K
    return vec.shuffle(vec, list(range(base, base + MFMA_K)))


def reduce_mfma_scalar(accumulator):
    components = [fx.Vector(accumulator)[i] for i in range_constexpr(4)]
    result = fx.Float32(components[0])
    result = result + fx.Float32(dpp_move_f32(components[1], 0x101))
    result = result + fx.Float32(dpp_move_f32(components[2], 0x102))
    result = result + fx.Float32(dpp_move_f32(components[3], 0x103))
    result = result + fx.Float32(dpp_move_f32(result, 0x104))
    result = result + fx.Float32(dpp_move_f32(result, 0x108))
    result = dpp_move_f32(result, 0x11F)
    result = fx.Float32(result) + fx.Float32(dpp_move_f32(result, 0x142))
    return result + fx.Float32(dpp_move_f32(result, 0x143))


def masked_bf16_vector(
    tensor,
    row,
    column_base,
    width: int,
    row_size: int,
    cache_modifier: int = 0,
    row_stride=None,
):
    """Load a compile-time BF16 vector with safe N/K tail masking.

    ``row_size`` bounds the columns; ``row_stride`` (default ``row_size``) is the
    distance between rows in elements.
    """
    row_stride = row_size if row_stride is None else row_stride
    zero = fx.BFloat16(0.0)
    values = []
    for offset in range_constexpr(width):
        column = column_base + fx.Int32(offset)
        valid = column < fx.Int32(row_size)
        safe_column = valid.select(column, fx.Int32(0))
        loaded = load_scalar(
            tensor,
            row,
            safe_column,
            row_stride,
            cache_modifier,
        )
        values.append(valid.select(loaded, zero))
    return fx.Vector.from_elements(values, fx.BFloat16)
