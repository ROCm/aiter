# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
"""Static MegaMoEV2 configuration rules for MI355X."""

import os
from bisect import bisect_left
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cache

TOKEN_BUCKETS = (
    1,
    2,
    4,
    8,
    16,
    32,
    64,
    128,
    256,
    512,
    1024,
    2048,
    4096,
    8192,
    16384,
    32768,
)
FIXED_GRID_MULT_VALUES = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
P2P_FP8_MIN_MTPR = 1024
# Largest MTPR dispatched fixed-slot (direct expert slots, no count exchange):
# the MTPR classes up to 128 by default; larger ones take the compact dispatch.
# AITER_MEGA_FIXED_SLOT_MAX_MTPR raises it: 511 / 1023 / 2047 admit the 256 /
# 512 / 1024-token capacities, validated on the EP8 V4-Pro layout. Serving
# recipes set it (the SGLang and ATOM DeepSeek-V4 recipes) and vLLM's
# DeepSeek-V4 MegaMoE reads FIXED_SLOT_MAX_MTPR, so it stays a public knob.
# Read once, at import.
FIXED_SLOT_MAX_MTPR = int(os.environ.get("AITER_MEGA_FIXED_SLOT_MAX_MTPR", "255"))
MAX_MTPR_CLASS = 32768
# Source-indexed payload storage cuts the maximum-capacity activation buffer by
# roughly ``topk``, so every rank at the max-capacity MTPR class uses it
# regardless of sort_block_m; smaller MTPR classes keep the route-major layout.
INDEXED_PAYLOAD_MIN_MTPR = MAX_MTPR_CLASS
REFERENCE_EXPERTS_PER_RANK = 48
R1_EXPERTS_PER_RANK = 32
KIMI_K3_EXPERTS_PER_RANK = 112
# Per-network tuning is keyed by the full (experts_per_rank, model_dim,
# inter_dim) identity, not by experts-per-rank alone: other networks can share
# an experts-per-rank (e.g. GLM-5.2 also has 32) yet have a different model
# shape, and must not inherit another network's validated table.  Networks that
# do not match any registered identity fall back to the base config until they
# are tuned in their own right.
R1_MODEL_DIM, R1_INTER_DIM = 7168, 2048
V4_MODEL_DIM, V4_INTER_DIM = 7168, 3072
# EP4 / EP2 DeepSeek-V4.1-Flash: (world_size, experts_per_rank, model_dim, inter_dim).
V41_FLASH_EP4_LAYOUT = (4, 96, 5120, 2304)
V41_FLASH_EP2_LAYOUT = (2, 192, 5120, 2304)
# EP8 DeepSeek-V4.1-Flash: V4-Pro's rank / expert geometry with V4.1-Flash's dims.
V41_FLASH_EP8_LAYOUT = (8, 48, 5120, 2304)
# Kimi-K2.6: 384 experts (48 per rank at EP8), top-8, R1's 7168x2048 shape, SiLU without a SwiGLU clamp.
KIMI_K26_EXPERTS_PER_RANK = 48
K26_MODEL_DIM, K26_INTER_DIM = 7168, 2048
K26_FUSED_LAYOUT = (8, K26_MODEL_DIM, K26_INTER_DIM, 8 * KIMI_K26_EXPERTS_PER_RANK, 8)
K26_EP8_LAYOUT = (8, KIMI_K26_EXPERTS_PER_RANK, K26_MODEL_DIM, K26_INTER_DIM)
# DeepSeek-R1 (A4W4) / DeepSeek-V3 (A8W4): 256 experts (32 per rank at EP8), top-8, 7168x2048, SiLU without a SwiGLU
# clamp.
R1_FUSED_LAYOUT = (8, R1_MODEL_DIM, R1_INTER_DIM, 8 * R1_EXPERTS_PER_RANK, 8)
R1_EP8_LAYOUT = (8, R1_EXPERTS_PER_RANK, R1_MODEL_DIM, R1_INTER_DIM)
# Kimi-K3: 896 experts (112 per rank at EP8), top-16, 3584x3072, SiTUv2 without a SwiGLU clamp.
K3_MODEL_DIM, K3_INTER_DIM = 3584, 3072
K3_FUSED_LAYOUT = (8, K3_MODEL_DIM, K3_INTER_DIM, 8 * KIMI_K3_EXPERTS_PER_RANK, 16)
K3_EP8_LAYOUT = (8, KIMI_K3_EXPERTS_PER_RANK, K3_MODEL_DIM, K3_INTER_DIM)
# Generic D=4608, I=2304, E=384, top-8, SiTUv2 without a SwiGLU clamp (EP8 and EP4).
H4608_MODEL_DIM, H4608_INTER_DIM = 4608, 2304
H4608_EXPERTS = 384
H4608_TOPK = 8
H4608_EP8_LAYOUT = (8, H4608_EXPERTS // 8, H4608_MODEL_DIM, H4608_INTER_DIM)
H4608_EP4_LAYOUT = (4, H4608_EXPERTS // 4, H4608_MODEL_DIM, H4608_INTER_DIM)
H4608_EP8_FUSED_LAYOUT = (
    8,
    H4608_MODEL_DIM,
    H4608_INTER_DIM,
    H4608_EXPERTS,
    H4608_TOPK,
)
H4608_EP4_FUSED_LAYOUT = (
    4,
    H4608_MODEL_DIM,
    H4608_INTER_DIM,
    H4608_EXPERTS,
    H4608_TOPK,
)
# EP8 DeepSeek-V4-Pro, the default fused layout.
V4_PRO_EP8_LAYOUT = (8, REFERENCE_EXPERTS_PER_RANK, V4_MODEL_DIM, V4_INTER_DIM)
# EP8 / EP4 Muse Spark: 256 experts, top-8, 4096x4096, unclamped SiLU (large-input kernel only).
MUSE_SPARK_EXPERTS = 256
MUSE_SPARK_MODEL_DIM, MUSE_SPARK_INTER_DIM = 4096, 4096
MUSE_SPARK_FUSED_LAYOUT = (
    8,
    MUSE_SPARK_MODEL_DIM,
    MUSE_SPARK_INTER_DIM,
    MUSE_SPARK_EXPERTS,
    8,
)
MUSE_SPARK_EP8_LAYOUT = (
    8,
    MUSE_SPARK_EXPERTS // 8,
    MUSE_SPARK_MODEL_DIM,
    MUSE_SPARK_INTER_DIM,
)
MUSE_SPARK_EP4_FUSED_LAYOUT = (
    4,
    MUSE_SPARK_MODEL_DIM,
    MUSE_SPARK_INTER_DIM,
    MUSE_SPARK_EXPERTS,
    8,
)
MUSE_SPARK_EP4_LAYOUT = (
    4,
    MUSE_SPARK_EXPERTS // 4,
    MUSE_SPARK_MODEL_DIM,
    MUSE_SPARK_INTER_DIM,
)
# DeepSeek-V4.1-Flash DSpark draft MoE (the shared expert computed apart): 128 routed experts, topk 3, the target
# model's dims.
V41_FLASH_DRAFT_EXPERTS = 128
V41_FLASH_DRAFT_TOPK = 3
# Its EP8 layout, 16 experts a rank: the small-input kernel takes every call up to 1024 rows a rank
# (SMALL_M_LAYOUT_MAX_MTPR), larger calls the staged route. Only an instance that asks for FP8 combine rows,
# combine_wire="fp8", with A4W4 at a capacity from 2048 (LARGE_M_FP8_OPT_IN_LAYOUTS, LARGE_M_LAYOUT_QUANTS) also
# builds the large-input kernel, with the EP8 V4.1-Flash tune (_DRAFT_LARGE_TUNE_LAYOUTS), for the calls above 1024.
V41_FLASH_EP8_DRAFT_LAYOUT = (8, V41_FLASH_DRAFT_EXPERTS // 8, 5120, 2304)
# The draft MoE on every expert-parallel width (1, 2, 4 or 8 ranks); the EP1 / EP2 / EP4 ones take the staged
# route only. Every route of each returns BF16 rows by default (BF16_RETURN_LAYOUTS).
V41_FLASH_DRAFT_LAYOUTS = frozenset(
    (world, V41_FLASH_DRAFT_EXPERTS // world, 5120, 2304) for world in (1, 2, 4, 8)
)
# EPLB redundant experts R the fused routes serve per V4.1-Flash layout: 384 + R experts, replicas taken as more
# local experts with the R=0 tune (v41_flash_base_layout). The other R take the staged route.
V41_FLASH_FUSED_REDUNDANT = {
    V41_FLASH_EP8_LAYOUT: (0, 8, 16, 32),
    V41_FLASH_EP4_LAYOUT: (0, 8, 16, 32, 64),
    V41_FLASH_EP2_LAYOUT: (0, 8, 16, 32),
}
# EP4 MiniMax-M3.1: (world_size, experts_per_rank, model_dim, inter_dim), top-4, SwiGLU-OAI clamped at 7.
M31_EP4_LAYOUT = (4, 32, 6144, 3072)
M31_FUSED_LAYOUT = (4, 6144, 3072, 4 * 32, 4)
# EP8 MiniMax-M3.1: 16 experts a rank, the small-input route only.
M31_EP8_LAYOUT = (8, 16, 6144, 3072)
M31_EP8_FUSED_LAYOUT = (8, 6144, 3072, 8 * 16, 4)
# (world_size, model_dim, inter_dim, experts, topk) of the layouts the fused kernels serve.
FUSED_LAYOUTS = frozenset(
    {
        (8, V4_MODEL_DIM, V4_INTER_DIM, 8 * REFERENCE_EXPERTS_PER_RANK, 6),
        K26_FUSED_LAYOUT,
        R1_FUSED_LAYOUT,
        MUSE_SPARK_FUSED_LAYOUT,
        MUSE_SPARK_EP4_FUSED_LAYOUT,
        *(
            (layout[0], *layout[2:], 384 + redundant, 6)
            for layout, redundants in V41_FLASH_FUSED_REDUNDANT.items()
            for redundant in redundants
        ),
        (
            V41_FLASH_EP8_DRAFT_LAYOUT[0],
            *V41_FLASH_EP8_DRAFT_LAYOUT[2:],
            V41_FLASH_DRAFT_EXPERTS,
            V41_FLASH_DRAFT_TOPK,
        ),
        M31_FUSED_LAYOUT,
        M31_EP8_FUSED_LAYOUT,
        K3_FUSED_LAYOUT,
        H4608_EP8_FUSED_LAYOUT,
        H4608_EP4_FUSED_LAYOUT,
    }
)
# Quant modes of the fused routes (small- and large-input kernels alike). A4W4 starts from a layout's A8W4 tune and
# takes its own changes on top (_tune_a4w4_small / _tune_a4w4_large).
FUSED_QUANTS = ("a8w4", "a4w4")
# M3.1 has no large-input kernel: a call it cannot take goes staged.
SMALL_M_ONLY_LAYOUTS = frozenset({M31_EP4_LAYOUT, M31_EP8_LAYOUT})
# Muse Spark has no small-input kernel.
LARGE_M_ONLY_LAYOUTS = frozenset({MUSE_SPARK_EP8_LAYOUT, MUSE_SPARK_EP4_LAYOUT})
# (world_size, experts_per_rank, model_dim, inter_dim) -> the FUSED_QUANTS whose large-input kernel is built (every
# FUSED_QUANTS quant elsewhere). The EP8 DSpark draft MoE's large-input route was measured with A4W4, its deployed
# quant; A8W4 keeps the small-input route up to 1024 rows a rank and the staged route above, under every wire.
LARGE_M_LAYOUT_QUANTS = {V41_FLASH_EP8_DRAFT_LAYOUT: ("a4w4",)}
# (world_size, experts_per_rank, model_dim, inter_dim) of the layouts whose large-input kernel is opt-in: their
# routes return BF16 rows by default (BF16_RETURN_LAYOUTS) and the large-input kernel sends FP8 combine rows only,
# so it is built only for an instance that asks for FP8 combine rows (combine_wire="fp8", large_m_layout_mtpr). By
# default ("auto", or "bf16") the calls it would take go staged, as before.
LARGE_M_FP8_OPT_IN_LAYOUTS = frozenset({V41_FLASH_EP8_DRAFT_LAYOUT})
# (world_size, experts_per_rank, model_dim, inter_dim) of the layouts whose expert outputs go back to their source
# rank as BF16 rows on every route by default: the staged route's p2p_quant "auto" resolves to "none" at every MTPR,
# and the small-input kernel sends BF16 rows on every rank (bf16_rows_always). The DSpark draft MoE's precision is
# that of the default (non-mega) MoE backend, whose MoRI combine returns BF16: every V4.1-Flash draft layout,
# whatever its expert-parallel width. The large-input kernel sends FP8 combine rows only (its output is BF16 all the
# same), so it is opt-in there (LARGE_M_FP8_OPT_IN_LAYOUTS): only under combine_wire="fp8" do the EP8 draft's A4W4
# calls above 1024 rows a rank (capacities from 2048) take it, with FP8 rows.
BF16_RETURN_LAYOUTS = V41_FLASH_DRAFT_LAYOUTS
# EPLB redundant-expert profiles (r32 / r64) share V4-Pro's shape and FP4
# prelude but have no per-bucket tuner of their own.
V4_EPLB_EXPERTS_PER_RANKS = (52, 56)
# Compact route metadata dedicates ten bits to the global expert/group segment.
# Under the EP8 protocol this admits 8 * 127 expert segments plus 8 group
# segments.  The next expert would require segment 1024 and cannot be encoded.
MAX_FANOUT_SEGMENTS = 1024
MAX_FANOUT_EXPERTS_PER_RANK = 256
P2P_QUANT_AUTO = "auto"
# Execution routes of one MegaMoEV2 instance. Every EP rank must take the same
# route for a call, so a route is chosen from EP-wide inputs only (the plan and
# the call's max_tokens), never from a rank's own row count.
ROUTE_STAGED = "staged"
ROUTE_SMALL_M = "small_m"
ROUTE_LARGE_M = "large_m"
# Single-kernel small-input runtimes: power-of-two capacities up to this bound.
SMALL_M_MAX_MTPR = 512
DEFAULT_SMALL_M_MTPRS = (256, 512)
# (layout, instance capacity) whose large-input kernel is faster than the small-input one from fewer rows a rank
# than the layout's small_m_max_mtpr: the small-input route's last max_tokens there (measured on gfx950). Elsewhere
# the small-input route takes every call its runtimes can.
SMALL_M_ROUTE_MAX_TOKENS: dict = {(V41_FLASH_EP8_LAYOUT, 1024): 408}
# High-rows-per-expert MXFP4 crossover above which large_m (128-row GEMM1, dedup_rows, skip_pad) beats
# small_m (64-row GEMM1) once return-wire cost is offset by int4 compression or topk / world > 1: keeps 448-row
# calls on small_m and sends 465..512-row calls to large_m.
SMALL_M_HIGH_TILE_CROSSOVER_TOKENS = 464
_FUSED_LAYOUT_TOPK = {
    (world, experts // world, model_dim, inter_dim): topk
    for world, model_dim, inter_dim, experts, topk in FUSED_LAYOUTS
}


def _layout_topk(
    world_size: int, experts_per_rank: int, model_dim: int, inter_dim: int
) -> int:
    """Routed top-k of a FUSED_LAYOUTS layout (0 if unknown)."""
    return _FUSED_LAYOUT_TOPK.get(
        (world_size, experts_per_rank, model_dim, inter_dim), 0
    )


# Small-input capacities past SMALL_M_MAX_MTPR, per (world_size, experts_per_rank, model_dim, inter_dim). The EP8
# DSpark draft MoE (16 experts a rank, topk 3): its 1024-token small-input runtime keeps the 513..1024-row calls (a
# DEP8 decode step of ~86..170 rows x 6 MTP tokens) off the staged route, and a capacity it reaches builds no
# large-input kernel (large_m_layout_mtpr). The DEP8 decode instance (MTPR 1024) therefore keeps BF16 rows on every
# call: with A4W4 the large-input kernel was faster from ~640 rows in the microbenchmark (uniform routing, 1008 rows
# 237 vs 211 us a layer) and cut a long-context (47K / 189K) pure-decode D step by 1.1% / 0.9%, but on a short-context
# closed-loop decode (GSM8K, ~166 requests a rank) the D step was 0.7% slower with it, acceptance unchanged. At the
# larger capacities its small-input runtime keeps every call up to 1024 rows (MTPR 16384: 768 rows 211 vs 219, 896
# 212 vs 248); the larger ones go staged, or, under combine_wire="fp8", to the large-input kernel (2048 rows 327 us,
# staged 525; 4096 480, staged 924).
# The SH_SYNC area of the shared_in kernels is sized for SMALL_M_MAX_MTPR; the draft layout has no shared_in.
SMALL_M_LAYOUT_MAX_MTPR = {V41_FLASH_EP8_DRAFT_LAYOUT: 1024}


def small_m_max_mtpr(
    world_size: int, experts_per_rank: int, model_dim: int, inter_dim: int
) -> int:
    """Largest small-input capacity of a layout (SMALL_M_MAX_MTPR unless SMALL_M_LAYOUT_MAX_MTPR lists it)."""
    return SMALL_M_LAYOUT_MAX_MTPR.get(
        (world_size, experts_per_rank, model_dim, inter_dim), SMALL_M_MAX_MTPR
    )


def default_small_m_mtprs(
    world_size: int, experts_per_rank: int, model_dim: int, inter_dim: int
) -> tuple[int, ...]:
    """The small-input capacities a routed MegaMoEV2 builds by default: DEFAULT_SMALL_M_MTPRS, and the powers of two
    past them up to the layout's small_m_max_mtpr."""
    top = small_m_max_mtpr(world_size, experts_per_rank, model_dim, inter_dim)
    extra = tuple(
        1 << b for b in range(SMALL_M_MAX_MTPR.bit_length(), top.bit_length())
    )
    return DEFAULT_SMALL_M_MTPRS + extra


def instance_small_m_mtprs(
    small_m_mtprs: tuple[int, ...] | None,
    routed: bool,
    world_size: int,
    experts_per_rank: int,
    model_dim: int,
    inter_dim: int,
) -> tuple[int, ...]:
    """The small-input capacities a MegaMoEV2 instance (and MegaV2Spec) builds: the pinned
    small_m_mtprs, else default_small_m_mtprs of the layout when routed, else none."""
    if small_m_mtprs is not None:
        return tuple(small_m_mtprs)
    if not routed:
        return ()
    return default_small_m_mtprs(world_size, experts_per_rank, model_dim, inter_dim)


# Instance capacities the large-input persistent kernel is built for, on every fused layout. At 32768 every layout
# sends each token row to a destination once (dedup_rows, an indexed payload): a route-major payload would not fit
# the symmetric heap. 65536 is out of reach: the tagged count words hold 16-bit counts.
LARGE_M_MTPRS = (1024, 2048, 4096, 8192, 16384, 32768)
# (world_size, experts_per_rank, model_dim, inter_dim) of the FUSED_LAYOUTS layouts whose instance with fused routes
# takes no staged route (MegaMoEBundlePlan.fused_only): EP8 Kimi-K3. The large-input route, at the instance capacity,
# takes every call above the small-input route; a call without max_tokens is a call of the instance capacity
# (route_for_call). The staged route is not built (a pinned staged call, tests only, builds it: MegaMoEV2._staged_route).
FUSED_ONLY_LAYOUTS = frozenset({K3_EP8_LAYOUT})
# SwiGLU clamp, quants and act each FUSED_LAYOUTS layout is served with (10.0, FUSED_QUANTS and SiLU unless
# listed): EP8 Kimi-K2.6 runs SiLU without a clamp, A8W4 only; MiniMax-M3.1 runs SwiGLU-OAI clamped at 7;
# EP8 DeepSeek-R1 / V3 SiLU without a clamp, A4W4 (R1) and A8W4 (V3); EP8 / EP4 Muse Spark SiLU without a
# clamp, A4W4 only; EP8 Kimi-K3 SiTUv2 without a clamp.
_FUSED_SWIGLU_LIMITS = {
    K26_FUSED_LAYOUT: 0.0,
    M31_FUSED_LAYOUT: 7.0,
    M31_EP8_FUSED_LAYOUT: 7.0,
    R1_FUSED_LAYOUT: 0.0,
    MUSE_SPARK_FUSED_LAYOUT: 0.0,
    MUSE_SPARK_EP4_FUSED_LAYOUT: 0.0,
    K3_FUSED_LAYOUT: 0.0,
    H4608_EP8_FUSED_LAYOUT: 0.0,
    H4608_EP4_FUSED_LAYOUT: 0.0,
}
_FUSED_LAYOUT_QUANTS = {
    K26_FUSED_LAYOUT: ("a8w4",),
    MUSE_SPARK_FUSED_LAYOUT: ("a4w4",),
    MUSE_SPARK_EP4_FUSED_LAYOUT: ("a4w4",),
}
_FUSED_ACTS = {
    M31_FUSED_LAYOUT: "swigluoai",
    M31_EP8_FUSED_LAYOUT: "swigluoai",
    K3_FUSED_LAYOUT: "situv2",
    H4608_EP8_FUSED_LAYOUT: "situv2",
    H4608_EP4_FUSED_LAYOUT: "situv2",
}
# The fused kernels have no 2-token variant: 2 tokens take the 1-token config.
FUSED_TOKEN_BUCKETS = tuple(b for b in TOKEN_BUCKETS if b != 2)
# Smallest max_tokens that launches the large-input config of its own token bucket: a call of fewer rows (one the
# small-input route does not take) launches this one's.
LARGE_M_MIN_TOKENS = SMALL_M_MAX_MTPR + 1
P2P_QUANT_NONE = "none"
P2P_QUANT_FP8_BLOCKWISE = "fp8_blockwise_1x32"
SUPPORTED_P2P_QUANT_MODES = (P2P_QUANT_NONE, P2P_QUANT_FP8_BLOCKWISE)

ACTIVATION_FP4 = "fp4"
ACTIVATION_FP8 = "fp8"
SUPPORTED_ACTIVATION_DTYPES = (ACTIVATION_FP4, ACTIVATION_FP8)


def fused_quant(a_dtype: str) -> str:
    """The FUSED_QUANTS quant of a fused route's activation dtype (packed FP4 rows: A4W4, FP8 rows: A8W4)."""
    if a_dtype not in SUPPORTED_ACTIVATION_DTYPES:
        raise ValueError(
            f"a_dtype={a_dtype!r} must be one of {SUPPORTED_ACTIVATION_DTYPES}"
        )
    return "a4w4" if a_dtype == ACTIVATION_FP4 else "a8w4"


def fixed_stage1_epoch_slot(grid_mult: int, num_dispatch_cu: int, num_cu: int) -> int:
    """Return a collision-free fixed-slot epoch counter for one launch geometry."""
    if grid_mult not in FIXED_GRID_MULT_VALUES:
        raise ValueError(f"unsupported fixed-slot grid multiplier {grid_mult}")
    if not 0 < num_dispatch_cu < num_cu:
        raise ValueError(f"num_dispatch_cu={num_dispatch_cu} must be in [1, {num_cu})")
    return FIXED_GRID_MULT_VALUES.index(grid_mult) * (num_cu + 1) + num_dispatch_cu


def fixed_stage1_epoch_slot_count(num_cu: int) -> int:
    if num_cu <= 0:
        raise ValueError(f"num_cu must be positive, got {num_cu}")
    return len(FIXED_GRID_MULT_VALUES) * (num_cu + 1)


@dataclass(frozen=True, slots=True)
class Stage1Config:
    sort_block_m: int
    tile_n: int
    num_waves: int
    grid_mult: int
    num_dispatch_cu: int
    mfma_amajor: bool
    async_a_copy: bool
    use_tile_resource: bool
    b_nt: int
    waves_per_eu_hint: int = 2
    tile_k: int = 256
    pipe_weights: bool = True
    swizzle_a: bool = True
    work_shards: int = 8
    payload_chunk_rows: int = 0
    prepare_quant_cu: int = 64


def stage1_bundle_identity(config: Stage1Config) -> Stage1Config:
    """Return the Stage1 kernel identity without prepare-only launch knobs."""
    return replace(config, prepare_quant_cu=0)


@dataclass(frozen=True, slots=True)
class Stage2Config:
    block_m: int
    block_n: int
    persist: bool
    persist_cu: int
    use_nt: bool
    persist_strided: bool = False
    skew_cu: int = 0
    block_k: int = 256
    b_hoist: bool = True
    b2stage: bool = False
    ascale_prefetch: bool = True
    spatial_partition: int = 402
    bf16_lds: bool = False
    aligned_pair: bool = False
    pair_cu: int = 0
    pair_block_m: int = 32
    pair_block_n: int = 256
    deep_a_pipeline: bool = False


@dataclass(frozen=True, slots=True)
class FusedStage1Knobs:
    """Dispatch / plan / GEMM1 knobs only the fused (small- and large-input) kernels read.

    All off is the default fused kernel; the V4.1-Flash tunes
    (_tune_v41_flash_ep4_small / _tune_v41_flash_ep4_large and the EP2 / EP8
    tunes built on them) and the EP8 Kimi-K2.6 / DeepSeek-V4-Pro tunes turn them on. The protocol knobs (dedup_rows,
    direct_done, tok_done) change what the ranks of a launch exchange, so every
    rank of a launch must agree on them; tok_counters and bf16_head_tokens are
    set per layout, never per token bucket.
    """

    # Large-input dispatch: at least this many payload producers per destination (0: one per row chunk).
    payload_min_blocks: int = 0
    payload_max_blocks: int = 0
    # With payload_min_blocks: a rank with at most payload_small_tokens tokens gives each destination at least
    # payload_small_blocks producers instead (0: off).
    payload_small_blocks: int = 0
    payload_small_tokens: int = 0
    # Large-input dispatch: one row per (token, destination rank) instead of per route; GEMM1 reads A through the
    # srcmap (the small-input kernel always does). Every rank of a launch must agree.
    dedup_rows: bool = False
    # Small-input fused kernel: the dispatch-table and remote pointers of the head (producers, plan finalize,
    # kernel entry) in SGPRs, so their buffer accesses need no readfirstlane waterfall loop.
    head_uniform: bool = False
    # Small-input fused kernel: the GEMM2 scatter epilogue reads its rows' ids / weights from LDS once into lanes and
    # picks them with readlane, instead of an LDS round trip and readfirstlane per row (2: the peer bases too).
    g2_epi_lean: int = 0
    # Small-input fused kernel: when a rank's routes need at most this many producers, each of them adds its share of
    # the source flag to every destination itself after its own drain, instead of the last of all producers storing
    # it behind a rank-local done counter (0: off; at most mega_moe_small_m._DIRECT_DONE_INC).
    direct_done: int = 0
    # Small-input fused kernel: each GEMM2 scatter wave drains its rows and adds one to their tokens' counters on
    # the destination, whose combine reduces a token once its counter reaches valid routes x GEMM2 n-blocks instead
    # of after every rank's grid ticket and flag (BF16 rows; the flags stay as the fallback).
    tok_done: bool = False
    # Small-input fused kernel: the runtime keeps per-token GEMM2 completion counters (two parity halves): the
    # tok_done buckets add to them and every launch clears the previous launch's half. Every bucket of a layout
    # must agree, since a tok_done launch may follow any other.
    tok_counters: bool = False
    # Small-input fused kernel: the GEMM2 rows of the first this-many tokens of a destination are BF16 even when
    # the rank sends FP8 rows, and the combine reduces them as BF16 and leaves them poisoned. Sender and combine
    # must agree, so every bucket of a layout sets the same value.
    bf16_head_tokens: int = 0
    # Small-input fused kernel: a rank that takes the cached-weight bodies claims the whole m-tiles of each XCD
    # slice column by column (1: GEMM1 units; 2: GEMM2 units too), so the tiles of an expert read each weight
    # stripe from the XCD's L2 (0: m-tile by m-tile).
    n_major: int = 0
    # With n_major: the columns run over two halves of a slice's m-tiles in turn, so GEMM2 finds the first half
    # complete while GEMM1 still runs the second.
    n_major_halves: bool = False
    # Small-input fused kernel computing the V4.1-Flash shared expert (shared_in): its producer CTAs (0: stage1's
    # num_dispatch_cu). Fewer producers leave more CUs without one, where the shared GEMM1 units run during the
    # dispatch wait. Rank-local, as num_dispatch_cu.
    shared_dispatch_cu: int = 0
    # With shared_dispatch_cu: those producers fill the CUs of whole XCDs (workgroup b runs on XCD b % 8), so the
    # XCDs whose CUs run the shared GEMM1 units hold no producer: the units' weight stream otherwise shares an
    # XCD's memory path with the producers' sends and slows the dispatch. Rank-local.
    shared_dispatch_xcd: bool = False
    # Small-input fused kernel computing the V4.1-Flash shared expert: its (m-tile rows, activation columns of a
    # GEMM1 unit, hidden columns of a GEMM2 unit) for calls of at least a tile's rows (() or fewer rows:
    # v41_shared_expert.v41_shared_tile). 128-row m-tiles read the shared weights half as often. The SwiGLU-OAI
    # shared expert takes it at any rows.
    shared_tile: tuple = ()
    # Small-input fused kernel: a route takes its place among its own rank's routes to its expert from a rank-local
    # counter (no remote fetch-add per route), an expert's slots are grouped by source rank, and each source adds
    # its count of every expert to the destination once. Changes what the ranks exchange: every bucket of a
    # layout sets the same value; needs tok_counters.
    local_counts: bool = False
    # Small-input fused kernel (local_counts): a producer's routes take their places and publish before the token's
    # rows are sent, so the rank-local counter's result does not wait behind the remote row stores.
    prod_cnt_first: bool = False
    # Small-input fused kernel, leaner epilogue sequences with the same output bits. Bit 0: the GEMM1 SiLU's exp2
    # without its denormal-result path (the gate is clamped). Bit 1: the 1x32 |max| with permlane-swap pair maxima.
    # Bit 3: the FP8 row scatter derives each lane's scale in the lane. Bit 4: bits 0-1 in the kernels with the
    # in-kernel shared expert only.
    epi_tight: int = 0
    # Small-input fused kernel (with n_major and early_k): a rank that takes the cached-weight bodies claims two
    # GEMM1 units at a time; the same column of two consecutive m-tiles of one expert runs as one 2 x 64-row unit.
    g1_pair: bool = False
    # Small-input fused kernel: a CTA whose XCD has no GEMM2 unit left takes the next unclaimed unit of another
    # XCD's slice instead of leaving for the combine. It waits on the unit's m-tile ready epoch as the owner's CTAs
    # do and reads the GEMM1 output past its own XCD's L2 (an agent-scope acquire). Only the unit order changes.
    g2_steal: bool = False
    # With g1_pair, in the kernel with the shared expert: such a rank's CTAs claim their first units in pairs too.
    g1_pair_first: bool = False
    # Small-input fused kernel (shared_dispatch_xcd): on a rank without a hot expert an XCD that runs the shared
    # GEMM1 units takes this many 64ths of a producer XCD's slice of the routed units (0: equal slices).
    sh_slice_w: int = 0
    # Small-input fused kernel: GEMM1 stores its output through the cache (the m-tile's ready release writes it back
    # before GEMM2 reads it), and its cached-weight bodies read the weight scales through the cache too.
    g1_cache_follow: bool = False
    # Large-input GEMM1: m-tiles with at most this many real rows (an expert's padded tail) run a
    # short_tail_rows-row tile (0: every m-tile runs sort_block_m rows).
    short_tail_rows: int = 0
    # With short_tail_rows: a tail tile with at most fold_tail real rows folds into its expert's preceding
    # m-tile, which then runs sort_block_m + fold_tail rows and reads the W1 slab once for both (0: off).
    fold_tail: int = 0
    # With fold_tail: an expert's last m-tile with more than short_tail_rows real rows and at most mid_tail_rows
    # runs a mid_tail_rows-row tile (0: off).
    mid_tail_rows: int = 0
    # Large-input plan: every wave of the plan CTA plans a slice of the local experts (False: one wave plans all).
    parallel_plan: bool = False
    # Large-input GEMM1 epilogue: output columns per lane in the quantize/store pass (2 or 8).
    epi_evec: int = 2
    # Large-input dispatch: a payload chunk issues one system release before its tile-ready and chunk_done RMWs
    # (False: a second one before chunk_done).
    merge_release: bool = False
    # Large-input dispatch: an expert's last payload chunk does not publish payload_ready (no reader).
    skip_payload_ready: bool = False
    # Large-input GEMM1 with dedup_rows: one wave issues the acquire once the tile's row stamps landed, then
    # a barrier (False: every wave acquires).
    one_row_acquire: bool = False
    # Large-input dispatch with merge_release: a payload chunk publishes its tiles without a system release; its
    # peer stores go to the uncached symmetric heap and are drained first (False: one L2 writeback per chunk).
    no_chunk_release: bool = False
    # Large-input GEMM1 copies A to LDS with async LDS DMA, so a K-step's first A read does not wait for the next
    # step's A copy (False: the compiler makes it wait, as it cannot tell the two LDS buffers apart).
    a_async_lds: bool = False
    # Large-input dispatch with dedup_rows: a payload chunk resolves its routes one per thread, then its waves copy
    # the sent token rows with all loads ahead of the stores (False: one route per wave in turn).
    batch_rows: bool = False
    # Large-input parallel plan: the plan CTA's warp 1 sizes the payload geometry (read by the producers only, after
    # pair_ready) next to the count exchange instead of before it, only warp 0 fences around the barriers every wave
    # passes, and each wave loads its slice's counts and the peers' row-base pointers with the prefix counts.
    lean_plan: bool = False
    # Large-input lean parallel plan: a source writes each count word to its destination with this launch's tag in
    # the high half, and every plan wave spins on the words it reads (False: count_done flags + a barrier).
    tag_counts: bool = False
    # Large-input dispatch with batch_rows: a route's histogram RMW result is its slot in a fixed-size per-expert
    # bucket of the pair order, so the order is complete with the histogram (False: prefix + a cursor RMW pass).
    bucket_pairs: bool = False
    # Large-input dispatch with bucket_pairs: the payload producers count their routes before the launch gate, next to
    # the owner's launch handshake (only the group_done RMW stays after it).
    early_hist: bool = False
    # Large-input dispatch with early_hist: the lanes of a producer wave that hold routes of one expert take their
    # bucket slots with one RMW of that expert's counter, not one a route (a hot expert's counter word otherwise
    # takes thousands of RMWs and holds the launch gate).
    hist_wave_groups: bool = False
    # Large-input launch gate (early_counts): the last producer slot counts the routes in LDS and publishes the gate
    # (its word carries the choice) without waiting for the histogram's RMWs; the owner's epoch gate words go past
    # L2; the pair order is published separately.
    fast_gate: bool = False
    # Large-input dispatch: a payload producer reads the destination's rows per tile before the plan wait and its
    # ready-order flag once after it (not in every chunk publish).
    peer_hoist: bool = False
    # Large-input launch: the owner clears its rank-local counters between sending and awaiting the launch handshake.
    early_clear: bool = False
    # Large-input dispatch with batch_rows: a payload producer first runs its single-chunk tasks of at most 64 routes
    # one expert a wave (8 experts a round share the row list, one drain and one publish barrier, and publish their
    # tiles in parallel) instead of one expert a round; the other tasks keep the task loop. Rank-local.
    wave_tasks: bool = False
    # Large-input dispatch (more than 32 producers): a destination's payload task rounds are the row chunks its
    # largest (source, expert) count needs, instead of at least 4 (the least producers a destination gets): its
    # producers no longer walk the empty rounds of every expert. Rank-local (the tiles' expected chunks come from
    # the counts).
    exact_chunks: bool = False
    # Large-input launch on a comb_tok_wait runtime (dedup_rows, tag_counts): no launch handshake. The owner neither
    # sends nor awaits launch-ready words: a rank may run ahead of its peers. Every cross-rank word a launch waits on
    # carries the launch epoch (row stamps, tagged counts, plan-ready), a rank leaves a launch only after every row it
    # sent was consumed (its tokens' GEMM2 rows are back), and the producers take the rows per tile from their own
    # config instead of the destination's launch word. Every rank of a launch must agree.
    free_launch: bool = False
    # Large-input tagged counts with the early histogram (free_launch): the owner publishes the launch's parity and
    # expected words at once (an epoch gate ahead of the launch gate), and the last producer to count sends the
    # rank's counts, sizes the payload geometry, makes the skew gate's ordered-rows choice (one destination a wave)
    # and publishes the pair order and the launch gate; the owner goes from its rank-local clears, which every CTA
    # reads only after the plan, to the plan, which opens without fences (it reads no rank-local histogram state).
    early_counts: bool = False
    # With early_counts, skew_gate and presend_all_tokens: the consumers presend from the epoch gate the rows every
    # choice sends by the presend (a rank of at most presend_all_tokens tokens never takes the ordered senders),
    # and the rest after the launch gate when the choice is to presend every row.
    early_presend: bool = False
    # Large-input dispatch with early_counts: every rank broadcasts its whole tagged histogram, and a payload producer
    # derives its destination's row bases (and ready-order flag) from the eight sources' counts itself, so its route
    # headers and tile publications no longer wait for the destination's plan (only a skewed destination, whose tiles
    # are queued in completion order, is still awaited). The destination clears its tile counters and the GEMM2 block
    # marks of its srcmap before it sends its counts instead of inside the plan. Every rank of a launch must agree.
    source_plan: bool = False
    # Large-input dispatch with batch_rows: before the plan, the consumer CTAs send the token rows whose lowest expert
    # at a destination is one of its first presend_experts local experts (the first payload round), so that round's
    # tasks only send route headers (0: off).
    presend_experts: int = 0
    # With presend_experts: the presend covers presend_rows // tokens-on-this-rank experts instead (at least
    # presend_experts, at most 64), so the first round's rows stay about constant as the rows per expert grow (0: off).
    presend_rows: int = 0
    ordered_rows: bool = False
    ordered_senders: int = 63
    ordered_claim: bool = True
    # With ordered_rows: a sender CTA claims for its destinations on one thread each (False: all on thread 0 in turn).
    ordered_par_claim: bool = False
    # With skew_gate and presend_rows: a rank holding at most this many tokens whose rows the gate would give to the
    # ordered senders sends all its dedup rows by the presend instead (every consumer CTA, before the plan); its
    # payload tasks send route headers only (0: off).
    presend_all_tokens: int = 0
    # With presend_experts: (sender workgroups, rows at a time, expert classes): the last consumer CTAs send the
    # presend's rows ordered by the class of their lowest expert at the destination, so GEMM1's first tiles are
    # complete while the later rows are in flight; the other consumers go to the plan wait. (): every consumer
    # sends its rows in token order. Rank-local.
    presend_order: tuple = ()
    skew_gate: bool = False
    # With skew_gate: a rank one of whose sources sent ordered rows also claims GEMM1 by XCD and n-tile.
    gate_ordered: bool = False
    skew_min_tiles: int = 4
    big_tokens: int = 12288
    # With skew_gate, in the kernels that compute the shared expert: a launch of order_tokens_sh to order_tokens_max
    # tokens also takes the ordered senders (and what follows their choice: shared_fused_skew); the plan's schedule
    # keeps big_tokens alone (0: off).
    order_tokens_sh: int = 0
    order_tokens_max: int = 0
    # With skew_gate: a launch counts as skewed when its largest expert holds at least 1/skew_den of the m-tiles
    # (0: 1/7 at the sources, 1/8 at the destination's plan).
    skew_den: int = 0
    # Large-input GEMM1 A scales staged to LDS in K-loop order: lane l's packed scale word of row group g at K-step s is one
    # dword, so a K-step reads one ds_read_b32 per group (False: four ds_read_u8 per group, packed in VALU).
    ascale_packed: bool = False
    # Large-input GEMM1 epilogue (epi_evec 8): the quantize/store pass without serial waits. Its lane offsets come from
    # the tile, so they are not hoisted out of the persistent loop and reloaded from scratch between the output stores
    # (each reload's vmcnt(0) waits for the stores before it); all rows' LDS reads go first; the 4-lane max uses DPP.
    # Bit 1: SiLU as v_exp_f32 + v_rcp_f32 (no IEEE divide, no exp2 range fix).
    # Bit 2: the accumulator staging pass ahead of it takes its lane offsets from the tile as well (64 LDS address
    # vectors otherwise live across the persistent loop; spilled, each is reloaded with its own wait per tile).
    # Bit 3: bit 2 in the kernels without the in-kernel shared expert only.
    # Bit 4: the quantize pass with |x| operands, a folded quad max and no zero seed for the FP8 pack.
    epi_lean: int = 0
    xcd_n: bool = False
    # With xcd_n (12 GEMM1 n-tiles): each XCD claims its n-tile for 16-m-tile groups and one of n-tiles 8..11 for
    # half of each group, so every W1 tile an XCD streams serves 8 or 16 of its m-tiles. Only the order changes.
    xcd_n2: bool = False
    pair_k: bool = False
    # Large-input GEMM1: the full tile's K-steps read each A operand from LDS one MFMA group ahead of its use.
    a_look: bool = False
    # Large-input GEMM1: the final K-step's opaque per-tile A offset is a multiple of 16 bytes, so its A operands
    # stay 128-bit LDS reads.
    final_a_align: bool = False
    # Large-input GEMM1 with dedup_rows: 2 issues a tile's first row-stamp reads back to back and branch-free (a
    # padding row reads stamp 0 and ignores it); 1 keeps each read under its row's branch.
    rows_batch: int = 0
    # Large-input GEMM1 with dedup_rows: the srcmap base is wave-uniform (SGPRs), so a tile's srcmap reads are plain
    # buffer loads issued together instead of one waterfall loop each.
    srcmap_uniform: bool = False
    # Large-input GEMM1 claim with fold_tail and dedup_rows: thread 0 keeps its dispatch pointers in private LDS
    # words, reads the tile's counters, row base and experts in one batch and the srcmap words that pick the tile
    # kind in a second, and the waves read the unit and its kind after one barrier instead of two.
    claim_batch: bool = False
    # Large-input GEMM1 with claim_batch and xcd_n: thread 0 takes a tile's next claim (and its tile-order lookup)
    # at the tile's end, before the loop head's drain of the tile's stores, so the claim's round trips overlap the
    # drain; the stripe's publication still follows the drain. Same claims, same tiles: outputs unchanged bit for bit.
    claim_pre: bool = False
    # Large-input GEMM1 with dedup_rows and a_async_lds: a tile's first K-step W1 / W1-scale loads go out ahead of
    # the prologue's last barrier. 1: before its row wait (the srcmap and row-stamp reads then return behind them);
    # 2 (with ascale_wide): after the A-scale loads are issued, under their wait, the LDS writes and the barrier.
    w_early: int = 0
    # Large-input GEMM1: a tile's A and A-scale loaders take the thread id per tile, so the address vectors they
    # derive from it are computed in the tile, not held (spilled) across the K loops.
    unit_fresh: bool = False
    # Large-input GEMM1 with claim_batch: thread 0 claims the next unit before the tile's last K-step barrier (1) and
    # reads that tile's kind ahead of the epilogue's LDS barrier when its rows are there (2).
    claim_under: int = 0
    # Large-input GEMM1 with dedup_rows and ascale_packed: a thread stages the A scales of the two rows of a packed
    # LDS word, with dword writes, every load issued before the first write.
    ascale_wide: bool = False
    # Large-input GEMM1 with claim_batch, mid_tail_rows 64 and 128-row tiles: a full tile whose rows end in its
    # 5th, 6th or 7th 16-row group runs a body whose K-steps skip the A reads and MFMAs of the groups that hold
    # only padding (three more tile bodies; the claim reads three more srcmap words).
    trim_groups: bool = False
    # Large-input GEMM1 (pipe_weights): each K-step runs every row group of its first K-half, then of its second
    # (MfmaScaleGU.call_pipe_km), so it needs no second B buffer. Outputs unchanged bit for bit.
    khalf_pipe: bool = False
    team: bool = False
    # Large-input parallel plan: an expert's per-tile entries are written by all lanes of its wave, several tiles of
    # each expert per step, instead of one tile per step on the expert's lane (the slowest rank's plan gates every
    # rank's GEMM1).
    plan_spread: bool = False
    # Large-input GEMM1 with streamed W1 (stage1.b_nt), xcd_n and fold_tail: on the launches claimed by XCD and
    # n-tile, a full tile of an expert with more than one m-tile loads W1 cached, so the XCD's other tiles of that
    # expert reread the stripe from L2 (a hot expert's W1 otherwise comes from DRAM once per m-tile).
    multi_tile_cached_w: bool = False
    # Small-input fused kernel: the GEMM bodies stream their weights at any routed-row count; only a hot expert
    # (skewed routing) picks the cached-weight bodies (False: also from mega_moe_small_m._CACHED_W_MIN_ROWS routed
    # rows, where the experts span enough m-tiles to reuse their weights).
    stream_w: bool = False
    # Large-input kernel, shared_in (V4.1-Flash layouts, 8 waves): the kernel computes the shared expert itself, in
    # workgroup-sized v41_shared_expert tiles, instead of the dense launches ahead of it. () keeps the dense launches;
    # else (m-tile rows, GEMM1 unit activation columns, GEMM2 unit hidden columns, front consumers, units each
    # claims, front_gate, front producers, units each claims, plan consumers, units each claims, mid, units each
    # claims, loop): the first consumers claim GEMM1 units before the launch gate (0 units: all that are left;
    # front_gate: none once the gate is open), the first producers claim units (GEMM1, then GEMM2) after their
    # histogram, the first consumers claim units before the plan wait, the workgroups claim units between their
    # routed GEMM1 and GEMM2 (mid 1: all of them, 2: not the ones that leave GEMM1 early, 3: as 2 on a rank
    # whose plan kept the base schedule, 4: as 2, GEMM2 units only, on a launch of at most order_tokens_max
    # tokens), and every workgroup
    # claims what is left after its routed GEMM2. loop: a workgroup also takes one GEMM2 unit before each of its
    # routed GEMM2 units once every GEMM1 unit is done, and the mid claims take GEMM2 units only then (no workgroup
    # waits for a GEMM1 unit there). Rank-local.
    shared_fused: tuple = ()
    # With shared_fused and fast_gate: (front producers, plan consumers) of a launch whose gate carries the ordered
    # sends; the producers then read the gate before they claim. () keeps shared_fused's counts on every launch.
    shared_fused_skew: tuple = ()
    # With shared_fused and a comb_tok_wait runtime: on such a launch a token's combine waits for its own shared
    # m-tile, not for the rank's last shared unit.
    shared_comb_tile: bool = False
    # With shared_fused: sixteenths of a shared_in call's rows whose shared expert the kernel computes (the first
    # ones, whole m-tiles); the dense launches ahead of the kernel compute the rest. The kernel's share costs its
    # workgroups' time, free only while they would wait for rows; the dense launches' cost a row is lower.
    shared_kernel_16ths: int = 16
    # Small-input fused kernel: every rank sends its GEMM2 rows as BF16, instead of FP8 rows on a rank that receives
    # many rows (BF16_RETURN_LAYOUTS).
    bf16_rows_always: bool = False
    # Small-input fused kernel: every rank sends its GEMM2 rows as FP8 (1x32 E8M0) for tokens >= bf16_head_tokens,
    # allowing Combine's all-FP8 single-format path without mixed BF16+FP8 double-loads.
    fp8_combine_always: bool = False
    # Small-input fused kernel unit order: bit 1 the GEMM1 units, bit 2 the GEMM2 units of the run of one expert's
    # m-tiles that lies wholly in an XCD's slice go in (expert, n)-major order, so the run's m-tiles read each weight
    # tile at about the same time; bit 4: such grouped units read their weights through the cache. Only the order
    # and the weights' cache policy change, not what a tile computes (0: m-major).
    en_order: int = 0
    # Small-input fused kernel, the arrive dispatch: every rank's owner CTA sends its per-expert route counts ahead
    # of the rows, the plan comes from those count headers, and a GEMM1 unit issues its first weight loads, then
    # waits for the arrival words of its own rows and reads their srcmap words past the caches; no producer
    # publishes a source flag. Changes what the ranks exchange: every bucket of a layout sets the same value; needs
    # tok_counters.
    arrive: bool = False
    # Small-input fused kernel with two CTAs a CU (grid_mult 2): a CU's second CTA takes units only when its XCD's
    # GEMM1 slice has more than pair_gate units, so a launch of few units runs them one a CU (0: always).
    pair_gate: int = 0
    # Small-input shared_in kernel: a CTA runs the shared GEMM2 units between its routed GEMM1 and GEMM2 units
    # instead of after them. Rank-local.
    sh_g2_pre: bool = False
    # The fields below: the small-input arrive kernel with BF16 rows and no tok_done (compile_mega_moe_stage1
    # checks). Rank-local; none changes an address, a product or a row's K order.
    # routed_ring: (pf1, nb1, pf2, nb2), the weight lead and ring stages of the routed GEMM1 / GEMM2 bodies of
    # 32 / 64-row m-tiles (full and half height), instead of the kernel's; () keeps them.
    routed_ring: tuple = ()
    # w_reuse: the weight cache policy of the full-height GEMM1 / GEMM2 bodies by reuse instead of by the plan's
    # cached_w: through the cache iff the m-tile's expert has more than one m-tile (its weight tile is read
    # again), streamed otherwise. Needs a streaming b_nt (stage1.b_nt != 0).
    w_reuse: bool = False
    # half_trim: 64-row m-tiles; the half-height GEMM2 body (at most 32 rows) stages and scatters a 32-row tile
    # instead of 64 rows with zero accumulators for rows 32..63.
    half_trim: bool = False
    # tile16: 32-row m-tiles; an m-tile of at most 16 rows runs 16-row GEMM1 / GEMM2 bodies: the 32-row body's
    # ring, DMA, weight loads (same policy) and K order with the first row tile's MFMAs only, no activation /
    # quantization / store of rows 16..31 and a 16-row (wide BF16) GEMM2 epilogue.
    tile16: bool = False
    # xcd_seam: an XCD's slice of the GEMM1 unit space ends 8 units earlier when it is more than 64 units and ends
    # exactly at the end of the first m-tile of an expert with two more m-tiles on the next XCD; those 8 units run
    # there, next to the expert's other m-tiles (the same weight columns). Both XCDs derive the end from the equal
    # cut and the plan; the units, rows, counts and ready epochs are the same.
    xcd_seam: bool = False
    # sh_shard (shared_in launch of 32-row shared m-tiles, 256 CUs): the shared expert's GEMM1 unit claims go
    # through 8 claim heads instead of the rank's one: a CTA of shard s = block id & 7 takes the units s, s + 8,
    # s + 16 .. The units, their order of waits and results are the same; the shared GEMM2 claims are as they were.
    sh_shard: bool = False
    # sh_g1_map (shared_in launch with shared_dispatch_xcd on 5 XCDs, 128-row shared m-tiles, the 256-token
    # capacity): only the CTAs of the CUs without a producer run the shared expert's GEMM1 units; 1: by group
    # tickets (3 claim heads); 2: one unit a CTA by its block id, no claim. The units and results are the same.
    sh_g1_map: int = 0
    # head_uniform and tile16 hold on this config's shared_in launches only (the kernel that computes the shared
    # expert too); its launches without shared_in run without them.
    shared_in_only: bool = False
    # Nonzero only for the balanced M3.1 EP8 MXFP4 protocol. All ranks
    # agree on the row count and whether dispatch reads packed FP4 rows.
    m31_rows: int = 0
    m31_prepacked: bool = False


@dataclass(frozen=True, slots=True)
class FusedStage2Knobs:
    """GEMM2 / combine knobs only the fused kernels read (all off: the default fused kernels)."""

    # Large-input fused kernel: the GEMM2 units are dealt to the 8 XCDs in chunks of this many; a CTA claims from
    # its own XCD's counter, then from the next XCDs' once that one is spent (0: one claim counter per work shard).
    xcd_chunk: int = 0
    # Large-input fused kernel: P2P row stride rounded up to this many bytes (0: unrounded).
    row_align: int = 0
    # Large-input fused kernel: stage the FP8 row scales rank-locally; the m-block's closing unit sends
    # each row's scales as whole lines (needs row_align to leave the scale lines to the row).
    scale_stage: bool = False
    # Large-input fused kernel: every GEMM2 K-step issues its A copy, so its MFMAs no longer wait for it.
    a_dma_uniform: bool = False
    # Large-input fused kernel: drop a GEMM2 unit whose m-block is all padding at its claim (needs parallel_plan).
    skip_pad: bool = False
    # Large-input fused kernel: the GEMM2 epilogue's per-row chain skips most LDS round trips (readlane row ids and
    # weights, DPP scale max, branch-free staged scale store).
    epi_lean: bool = False
    # Large-input fused kernel: each Combine wave starts its token once that token's rows arrived (per-token
    # counts, cleared at launch) instead of after a generation barrier over every rank's GEMM2.
    comb_tok_wait: bool = False
    # Small-input fused kernel: the combine of a token with FP8 rows loads each route's row in both formats at
    # once and selects by the sender's format (False: one branch and load a route).
    comb_fp8_flat: bool = False
    # Small-input fused combine: reducer CTAs of a rank that sends FP8 rows (it has a hot expert and ends the
    # launch; 0: the runtime's reducer count, as on every other rank).
    comb_hot_reducers: int = 0
    # Small-input fused combine: reducer CTAs of every rank (0: the runtime's count).
    comb_reducers: int = 0
    # Small-input fused combine (tok_counters): the last workgroup publishes the rank's flag before it zeroes this
    # launch's half of the expert counters.
    comb_flag_first: bool = False
    # Small-input fused kernel: each pass of a GEMM2 unit's row stores takes rows a stride apart, so it reaches
    # several peers when adjacent tile rows share one (local_counts groups the slots by source).
    g2_spread: bool = False
    # Small-input fused kernel: a rank that sends FP8 rows stores them with every lane, two rows a store, as it
    # does BF16 rows (False: one row a wave and store).
    wide_fp8: bool = False
    # Large-input fused kernel (with xcd_chunk): GEMM2 claims walk groups of this many m-blocks, all n-blocks of a
    # group before the next, instead of one n-block over every m-block.
    m_group: int = 0
    # Large-input fused kernel (with m_group): one CTA in early_k leaves GEMM1 for GEMM2 once its claims pass
    # early_p/16 of the GEMM1 work. Small-input kernel: the same, per XCD slice of the GEMM1 work.
    early_k: int = 0
    early_p: int = 8
    early_p_base: int = 0
    # Large-input fused kernel (with early_k and a Stage1 mid_tail_rows): when the rank's tokens give its experts at
    # most mid_tail_rows rows on average, the early CTAs leave after early_p_mid/16 instead (0: off).
    early_p_mid: int = 0
    # With early_k: pick the early CTAs (and every CTA's GEMM1 claim shard) by workgroup id, so each XCD has the same
    # number of early CTAs and both sets cover every shard (False: by arrival ticket).
    early_xcd: bool = False
    # Large-input fused kernel (BM64 1-stage, with a_dma_uniform): a GEMM2 unit copies its m-block's A scales for
    # every K-step into LDS once (LDS DMA past the A slots); the K-steps read them from LDS, not 2 loads per wave.
    ascale_lds: bool = False
    # Large-input fused kernel (BM64, with skip_pad, ascale_lds, scale_stage and an equal Stage1 fold_tail): a GEMM2
    # unit whose next m-block is its expert's tail of at most fold_tail rows also runs those rows (80-row unit, one
    # more MFMA row group and a 16-row epilogue pass); the tail's own units are dropped at their claim (0: off).
    fold_tail: int = 0
    # Large-input fused kernel (with fold_tail, cached W2): a GEMM2 unit whose m-block (with its folded tail) is its
    # expert's only one streams its W2 slab (nt), as no other m-block rereads it from L2.
    nt_single: bool = False
    a_ahead: bool = False
    xcd_n: bool = False
    a_ahead_claim_only: bool = False
    # Large-input fused kernel (with epi_lean): the P2P rows carry offset int8 (u8 = q + 128) with the same E8M0
    # scale per 32 values instead of E4M3: same bytes, about half the transport rounding error.
    route_i8: bool = False
    # Large-input fused kernel (with epi_lean, scale_stage): the GEMM2 epilogue decodes its rows' peer base and row
    # offset once per unit in the lanes (the staged-scale sender too), with a folded quad max and a shorter scale.
    epi_vec: bool = False
    # Large-input fused kernel (with ascale_lds, scale_stage, skip_pad, m_group): the GEMM2 claims walk m-tiles, and
    # an m-tile whose second 64-row m-block holds more than fold_tail rows runs as one 128-row unit x one n-block
    # with a GEMM1-style K-loop (A-major, weights loaded a K-step ahead, two A buffers) and a two-pass epilogue.
    # 2: the other m-tiles run their first m-block as before (fold_tail / nt_single apply); 1 (measurement): every
    # m-tile runs 128 rows and fold_tail / nt_single do not apply. 0: off.
    unit128: int = 0
    # Large-input fused kernel: a GEMM2 unit's row lanes read their rows' token ids and weights back to back and
    # then stage both, at LDS addresses recomputed per unit.
    meta_batch: bool = False
    # Large-input fused kernel (skip_pad, m_group): thread 0 resolves the next GEMM2 unit (its claim word, when
    # the unit's m-tile is complete) right after the current unit's close RMW, so the waves go from the close
    # barrier into the next unit without the claim loop's two head barriers.
    fast_next: bool = False
    # Large-input fused kernel: a GEMM2 unit takes its thread and lane ids per unit, so the address vectors it
    # derives from them are computed in the unit, not held (spilled) across the units' code.
    unit_fresh: bool = False
    # With unit128: 1 reads each A operand one MFMA group ahead of its use.
    unit128_a_look: int = 0
    # With unit128: the K-step's MFMA groups by which the next step's W2 loads are all issued (0: spread over all).
    unit128_w_groups: int = 0
    # With unit128 2 and the Stage1 skew_gate: only a rank whose plan takes the skewed schedule (an expert of at
    # least skew_min_tiles m-tiles) walks m-tiles with 128-row units; every other rank's GEMM2 claims walk m-blocks
    # as with unit128 0 (uniform routing: the 128-row unit of a partly filled m-tile ends the launch later).
    unit128_gate: bool = False
    # With unit128 1: a unit's close takes the next claim ahead and, when that m-tile's GEMM1 is complete, issues
    # the next unit's prologue loads (A scales and first A step into LDS; first W2 / W2-scale step, route rows and
    # peer bases into registers carried to the next unit), which then skips its GEMM1 wait. Outputs unchanged bit
    # for bit.
    unit128_pre: bool = False
    # Large-input fused kernel (scale_stage, epi_lean, route_i8, comb_tok_wait; top-k <= 6): the first ret_merge
    # routes (in slot order) of a token to one remote rank return as one row (0: off). Each such route's GEMM2 rows
    # are staged rank-locally as BF16; per n-block, the route whose unit lands last sums the staged rows, quantizes
    # the sum and stores it to the lowest of the routes' slots, and the last of their m-blocks to close sends the
    # row's scales and the routes' arrival. The sources mark such routes in the route ids and the combine reads one
    # row for them. The rank-local arena holds ret_merge BF16 rows a (remote rank, token). Changes what the ranks
    # exchange: every rank of a launch must agree. Outputs differ from the per-route return in rounding only.
    ret_merge: int = 0
    # Large-input fused kernel: this many waves (1, 2 or 4) share a Combine token, each reducing its own part of the
    # row, and a Combine block is 8 / comb_split tokens: the tokens whose rows arrive last are reduced that much
    # sooner (their reduce is one wave's serial load chain). With 8-wave workgroups keep tokens * comb_split / 8 at
    # or below the workgroup count, so every block is claimed by a workgroup that left GEMM2.
    comb_split: int = 1
    # Large-input fused kernel (with xcd_chunk): ready-first peek across the 8 XCD G2 queues before committing an
    # atomic_add claim so early GEMM2 CTAs prioritize already-ready tiles instead of spin-blocking on unready hot
    # tiles. 1: peek ready first, fallback to smallest-unit unexhausted shard (nonblocking claim-ahead defers);
    # 2: spin-poll the 8 shard heads until any shard has a ready unit (never commits an unready tile). 0: off.
    g2_ready_first: int = 0
    # Large-input fused kernel (opt-in, quant="a4w4" only): quantize GEMM1 intermediate activations to 1x32 MXFP4
    # (instead of MXFP8) and run GEMM2 with 16-cycle FP4xFP4 scaled MFMAs.
    g2_a4: bool = False


@dataclass(frozen=True, slots=True)
class MegaMoEConfig:
    stage1: Stage1Config
    stage2: Stage2Config
    p2p_quant: str
    # Fused-kernel knobs (small- and large-input routes only; the staged kernels never read them).
    fused_stage1: FusedStage1Knobs = FusedStage1Knobs()
    fused_stage2: FusedStage2Knobs = FusedStage2Knobs()

    def __post_init__(self):
        sbm = self.stage1.sort_block_m
        bm = self.stage2.block_m
        if bm > sbm or sbm % bm:
            raise ValueError(
                f"Stage2 block_m={bm} must divide Stage1 sort_block_m={sbm}"
            )
        if self.p2p_quant not in ("none", "fp8_blockwise_1x32"):
            raise ValueError(f"unsupported p2p_quant={self.p2p_quant!r}")
        if self.p2p_quant != "none" and self.stage2.bf16_lds:
            raise ValueError("FP8 P2P requires Stage2 bf16_lds=False")
        if self.stage2.deep_a_pipeline and not self.stage2.b2stage:
            raise ValueError("Stage2 deep_a_pipeline requires b2stage=True")


@dataclass(frozen=True, slots=True)
class Stage2BundleKey:
    """Stage2 compile identity, including the Stage1 wire-layout contract."""

    config: Stage2Config
    sbm: int
    p2p_quant: str

    def __post_init__(self):
        if self.config.block_m > self.sbm or self.sbm % self.config.block_m:
            raise ValueError(
                f"Stage2 block_m={self.config.block_m} must divide bundle SBM={self.sbm}"
            )
        if self.p2p_quant not in ("none", "fp8_blockwise_1x32"):
            raise ValueError(f"unsupported p2p_quant={self.p2p_quant!r}")


@dataclass(frozen=True, slots=True)
class MegaMoEBundleEntry:
    token_bucket: int
    config: MegaMoEConfig
    stage1_variant_id: int
    stage2_variant_id: int


@dataclass(frozen=True, slots=True)
class MegaMoEBundlePlan:
    mtpr: int
    fixed_slot_dispatch: bool
    entries: tuple[MegaMoEBundleEntry, ...]
    stage1_variants: tuple[Stage1Config, ...]
    stage2_variants: tuple[Stage2BundleKey, ...]
    # Fused routes this instance builds: small-input capacities and the large-input kernel.
    small_m_mtprs: tuple[int, ...] = ()
    large_m: bool = False
    # Largest max_tokens the small-input route takes when the instance also has the large-input kernel.
    small_m_max_tokens: int = SMALL_M_MAX_MTPR
    # A FUSED_ONLY_LAYOUTS plan with fused routes: route_for never returns the staged route.
    fused_only: bool = False

    def route_for(self, max_tokens: int, *, small_m: bool = True) -> tuple[str, int]:
        """(route, capacity) of a call whose largest EP rank has ``max_tokens`` rows.

        Every rank passes the same ``max_tokens``, so every rank takes the same
        route. ``small_m=False`` excludes the small-input route. A fused_only plan
        raises where no fused route takes the call (``small_m=False`` without the
        large-input route).
        """
        if not 0 <= max_tokens <= self.mtpr:
            raise ValueError(f"max_tokens={max_tokens} must be in [0, {self.mtpr}]")
        if small_m and (max_tokens <= self.small_m_max_tokens or not self.large_m):
            for capacity in self.small_m_mtprs:
                if max_tokens <= capacity:
                    return ROUTE_SMALL_M, capacity
        if self.large_m:
            return ROUTE_LARGE_M, self.mtpr
        if self.fused_only:
            raise ValueError(
                f"max_tokens={max_tokens}: no fused route of this plan takes the call (small-input "
                f"{'route excluded' if not small_m else f'capacities {self.small_m_mtprs}'}, no large-input route), "
                "and this layout takes no staged route (FUSED_ONLY_LAYOUTS)"
            )
        return ROUTE_STAGED, self.mtpr

    def route_for_call(
        self, max_tokens: int | None, *, small_m: bool = True
    ) -> tuple[str, int]:
        """route_for of a call's ``max_tokens``. Without it (None) a call takes the staged route, except on a
        fused_only plan, which has none: there it is a call of the instance capacity, the bound every rank
        shares. MegaMoEV2._route and the moev2 template both route through this."""
        if max_tokens is None:
            if not self.fused_only:
                return ROUTE_STAGED, self.mtpr
            max_tokens = self.mtpr
        return self.route_for(max_tokens, small_m=small_m)

    def entry_for_tokens(self, tokens: int) -> MegaMoEBundleEntry:
        if tokens < 0 or tokens > self.mtpr:
            raise ValueError(f"tokens={tokens} must be in [0, {self.mtpr}]")
        # Empty DP ranks must still launch the same collective MegaMoE protocol
        # as non-empty ranks.  Use the smallest bundle geometry for that rank;
        # returning early would strand peers that have already entered dispatch.
        bucket = TOKEN_BUCKETS[0] if tokens == 0 else nearest_token_bucket(tokens)
        for entry in self.entries:
            if entry.token_bucket == bucket:
                return entry
        raise ValueError(
            f"token bucket {bucket} is not present in the mtpr={self.mtpr} bundle"
        )


def v41_flash_base_layout(
    world_size: int, experts_per_rank: int, model_dim: int, inter_dim: int
) -> tuple[int, int, int, int] | None:
    """The R=0 V4.1-Flash layout of a layout with 384 + R experts (0 <= R <= 64), else None."""
    for base in V41_FLASH_FUSED_REDUNDANT:
        if (world_size, model_dim, inter_dim) == (base[0], *base[2:]):
            return base if 0 <= world_size * experts_per_rank - 384 <= 64 else None
    return None


def fused_layout_supported(
    *,
    arch: str,
    world_size: int,
    model_dim: int,
    inter_dim: int,
    experts: int,
    topk: int,
    quant: str,
    swiglu_limit: float,
    act: str = "silu",
    fanout_masks: tuple[int, ...] = (),
) -> bool:
    """Whether the fused kernels support this layout: one of FUSED_LAYOUTS with a quant, SwiGLU clamp and act it is
    served with (FUSED_QUANTS, 10.0 and SiLU unless _FUSED_LAYOUT_QUANTS / _FUSED_SWIGLU_LIMITS / _FUSED_ACTS list
    it), on gfx950.

    The small-input kernel serves every such layout but the LARGE_M_ONLY_LAYOUTS ones up to
    small_m_max_mtpr(layout) rows a rank on 256-CU parts, the large-input kernel the capacities and quants
    large_m_layout_mtpr() admits.
    """
    layout = (world_size, model_dim, inter_dim, experts, topk)
    return (
        arch.split(":", 1)[0] == "gfx950"
        and layout in FUSED_LAYOUTS
        and quant in _FUSED_LAYOUT_QUANTS.get(layout, FUSED_QUANTS)
        and swiglu_limit == _FUSED_SWIGLU_LIMITS.get(layout, 10.0)
        and act == _FUSED_ACTS.get(layout, "silu")
        and not fanout_masks
    )


def large_m_layout_mtpr(
    mtpr: int,
    *,
    world_size: int,
    experts_per_rank: int,
    model_dim: int,
    inter_dim: int,
    quant: str,
    combine_wire: str = "auto",
) -> bool:
    """Whether the large-input kernel is built at capacity ``mtpr`` for a FUSED_LAYOUTS layout, FUSED_QUANTS
    ``quant`` and an instance's ``combine_wire`` (MegaMoEV2's): every LARGE_M_MTPRS capacity above the layout's
    small_m_max_mtpr (a capacity its small-input runtimes reach keeps them for every call), except on a
    SMALL_M_ONLY_LAYOUTS layout (none), for a quant LARGE_M_LAYOUT_QUANTS leaves out, and on a
    LARGE_M_FP8_OPT_IN_LAYOUTS layout unless combine_wire="fp8": by default the EP8 draft builds none (small-input
    route up to its runtimes, staged above, BF16 rows). The other layouts' "bf16" drop is MegaMoEV2's
    (large_m_dropped). The one decision site: MegaMoEV2, MegaV2Spec, LargeMRuntime (the FP8 wire) and
    select_fused_config all ask it.
    """
    layout = (world_size, experts_per_rank, model_dim, inter_dim)
    if layout in SMALL_M_ONLY_LAYOUTS:
        return False
    if layout in LARGE_M_FP8_OPT_IN_LAYOUTS and combine_wire != "fp8":
        return False
    if quant not in LARGE_M_LAYOUT_QUANTS.get(layout, FUSED_QUANTS):
        return False
    return mtpr in LARGE_M_MTPRS and mtpr > small_m_max_mtpr(*layout)


def large_m_buckets(mtpr: int) -> tuple[int, ...]:
    """Token buckets whose configs a large-input runtime of capacity ``mtpr`` launches: those of the EP-wide
    max_tokens it serves (LARGE_M_MIN_TOKENS up to mtpr, fewer rows taking LARGE_M_MIN_TOKENS'; the capacity's own
    for a call without max_tokens).
    """
    first = nearest_token_bucket(LARGE_M_MIN_TOKENS, FUSED_TOKEN_BUCKETS)
    return tuple(b for b in FUSED_TOKEN_BUCKETS if first <= b <= mtpr)


def post_norm_supported(config: "MegaMoEConfig") -> bool:
    """Whether a large-input config takes the post-GEMM2 RMSNorm. The norm takes each route's RMS over its whole
    unweighted row: a column-split Combine (comb_split > 1) sees part of the row, and ret_merge returns several
    routes already weighted and summed into one."""
    k2 = config.fused_stage2
    return k2.comb_split <= 1 and not k2.ret_merge


def large_m_runtime_knobs(config: "MegaMoEConfig") -> tuple:
    """The knobs of a large-input config that size its runtime's buffers or set what the routes of an instance
    share (payload rows, pair order, scale staging, combine rows and end-of-launch barrier): every bucket of a
    layout's large-input tune keeps them."""
    k1, k2 = config.fused_stage1, config.fused_stage2
    return (
        config.p2p_quant,
        k1.dedup_rows,
        k1.bucket_pairs,
        k2.comb_tok_wait,
        k2.row_align,
        k2.scale_stage,
        k2.g2_a4,
    )


def small_m_cu_supported(num_cu: int) -> bool:
    """The small-input kernel splits its work over 8 XCDs by XCC id (256-CU parts)."""
    return num_cu == 256


def small_m_route_max_tokens(
    mtpr: int,
    layout: tuple,
    a_dtype: str,
    *,
    w_dtype: str = "fp4",
    combine_wire: str = "auto",
    topk: int | None = None,
) -> int:
    """Largest max_tokens a routed instance gives the small-input route; more rows launch the large-input kernel."""
    base_layout = v41_flash_base_layout(*layout) or tuple(layout)
    if (base_layout, mtpr) in SMALL_M_ROUTE_MAX_TOKENS:
        return SMALL_M_ROUTE_MAX_TOKENS[(base_layout, mtpr)]
    world_size, experts_per_rank, model_dim, inter_dim = base_layout
    if topk is None:
        topk = _layout_topk(world_size, experts_per_rank, model_dim, inter_dim)
    small_top = small_m_max_mtpr(*layout)
    if (
        mtpr in LARGE_M_MTPRS
        and mtpr > small_top
        and w_dtype == "fp4"
        and small_top == SMALL_M_MAX_MTPR
        and SMALL_M_MAX_MTPR * topk > 64 * experts_per_rank
        and topk >= world_size
        and (combine_wire == "int4" or topk > world_size)
        and large_m_layout_mtpr(
            mtpr,
            world_size=world_size,
            experts_per_rank=experts_per_rank,
            model_dim=model_dim,
            inter_dim=inter_dim,
            quant=fused_quant(a_dtype),
            combine_wire=combine_wire,
        )
    ):
        cfg = select_fused_config(
            LARGE_M_MIN_TOKENS,
            mtpr,
            world_size=world_size,
            experts_per_rank=experts_per_rank,
            model_dim=model_dim,
            inter_dim=inter_dim,
            quant=fused_quant(a_dtype),
            combine_wire=combine_wire,
        )
        if cfg.fused_stage2.skip_pad:
            return SMALL_M_HIGH_TILE_CROSSOVER_TOKENS
    return small_top


def small_m_mtprs_for(
    mtpr: int, mtprs=DEFAULT_SMALL_M_MTPRS, *, max_mtpr: int = SMALL_M_MAX_MTPR
) -> tuple[int, ...]:
    """Small-input capacities an instance of capacity ``mtpr`` can reach.

    A call picks the smallest capacity >= its max_tokens, so capacities above
    the first one that covers ``mtpr`` are never used. ``max_mtpr``: the
    layout's largest small-input capacity (small_m_max_mtpr).
    """
    mtprs = sorted({int(m) for m in mtprs})
    for m in mtprs:
        if m <= 0 or m & (m - 1) or m > max_mtpr:
            raise ValueError(f"small_m_mtprs: {m} must be a power of two <= {max_mtpr}")
    reachable = [m for m in mtprs if m < mtpr]
    reachable += [m for m in mtprs if m >= mtpr][:1]
    return tuple(reachable)


def nearest_token_bucket(tokens: int, buckets=TOKEN_BUCKETS) -> int:
    if tokens <= 0:
        raise ValueError(f"tokens must be positive, got {tokens}")
    index = bisect_left(buckets, tokens)
    if index == 0:
        return buckets[0]
    if index == len(buckets):
        return buckets[-1]
    lower, upper = buckets[index - 1], buckets[index]
    return upper if upper - tokens <= tokens - lower else lower


def mtpr_config_class(mtpr: int) -> int:
    return mtpr if mtpr <= P2P_FP8_MIN_MTPR else MAX_MTPR_CLASS


def _fixed_dispatch_cu(bucket: int) -> int:
    if bucket <= 1:
        return 64
    if bucket <= 8:
        return 128
    if bucket <= 16:
        return 96
    if bucket <= 32:
        return 128
    return min(224, 16 * (bucket.bit_length() + 7))


def _select_fixed_stage1(bucket: int) -> Stage1Config:
    grid_mult = max(1, bucket // 4) if bucket <= 16 else 3
    return Stage1Config(
        sort_block_m=32,
        tile_n=256 if bucket <= 8 else 128,
        num_waves=4,
        grid_mult=grid_mult,
        num_dispatch_cu=_fixed_dispatch_cu(bucket),
        mfma_amajor=False,
        # LDS-DMA A copies + the paired K loop keep the B prefetch in flight,
        # which matters when few tiles are resident.
        async_a_copy=bucket <= 8,
        use_tile_resource=bucket <= 16,
        b_nt=0 if bucket == 1 else 3,
        waves_per_eu_hint=1 if bucket == 16 else 2,
    )


def _select_bounded_stage1(bucket: int, inter_dim: int) -> Stage1Config:
    if bucket <= 4:
        sort_block_m, tile_n, num_waves = 32, 256, 4
        grid_mult, mfma_amajor, async_a_copy = 1, False, False
    elif bucket <= 128:
        sort_block_m = 32
        tile_n, num_waves = (512 if inter_dim >= 2048 else 256), 8
        grid_mult, mfma_amajor, async_a_copy = 1, True, True
    elif bucket <= 1024:
        sort_block_m = 64
        tile_n, num_waves = (512 if inter_dim >= 2048 else 256), 8
        grid_mult, mfma_amajor, async_a_copy = (1 if bucket == 256 else 2), True, True
    else:
        raise ValueError(f"bounded MTPR does not support token bucket {bucket}")

    # Compact dispatch uses one preplanned protocol at every bounded size.
    # A 256-row payload chunk needs at most four producer CTAs per peer, so
    # 32 producer CTAs cover all eight peers without an idle prefix ahead of
    # the queued GEMM consumers.
    dispatch_cu = 32
    grid_mult = 1
    tile_resource = True
    b_nt = 0
    return Stage1Config(
        sort_block_m=sort_block_m,
        tile_n=tile_n,
        num_waves=num_waves,
        grid_mult=grid_mult,
        num_dispatch_cu=dispatch_cu,
        mfma_amajor=mfma_amajor,
        async_a_copy=async_a_copy,
        use_tile_resource=tile_resource,
        b_nt=b_nt,
        work_shards=4,
        payload_chunk_rows=256,
    )


def _select_large_stage1(bucket: int, inter_dim: int) -> Stage1Config:
    if bucket <= 4:
        sort_block_m, tile_n, num_waves = 32, 256, 4
        mfma_amajor, async_a_copy = False, False
    elif bucket <= 128:
        sort_block_m = 32
        tile_n, num_waves = (512 if inter_dim >= 2048 else 256), 8
        mfma_amajor, async_a_copy = True, True
    elif bucket <= 2048:
        sort_block_m = 64
        tile_n, num_waves = (512 if inter_dim >= 2048 else 256), 8
        mfma_amajor, async_a_copy = True, True
    else:
        sort_block_m = 128
        tile_n, num_waves = (512 if inter_dim >= 2048 else 256), 8
        mfma_amajor, async_a_copy = True, True

    work_shards = 1 if bucket <= 32 else 4
    if bucket == 2048:
        work_shards = 8
    # Quant work grows linearly with tokens.  Keep it below prepare's critical
    # path without occupying every CU: 64 through 8K, 96 at 16K, 192 at 32K.
    prepare_quant_cu = max(64, min(192, (3 * bucket) // 512))
    return Stage1Config(
        sort_block_m=sort_block_m,
        tile_n=tile_n,
        num_waves=num_waves,
        grid_mult=1,
        num_dispatch_cu=32,
        mfma_amajor=mfma_amajor,
        async_a_copy=async_a_copy,
        use_tile_resource=True,
        b_nt=3 if 1 < bucket <= 256 else 0,
        work_shards=work_shards,
        # payload_chunk_rows is part of the dispatch wire protocol: senders
        # chunk payload by it (emit_dispatch_payload) and receivers predict
        # publisher counts by it (_initialize_section_ready).  Under uneven-rank
        # dynamic prefill each rank picks its own token bucket within this
        # MAX-MTPR (32768) class, so the value MUST be identical for every
        # bucket or Stage1's equality wait deadlocks.  1536 is the rank-invariant
        # choice for the class (tuned on the largest bucket).
        payload_chunk_rows=1536,
        prepare_quant_cu=prepare_quant_cu,
    )


def _select_bounded_stage2(
    bucket: int, fixed_slot: bool, mtpr: int, sort_block_m: int, model_dim: int
) -> Stage2Config:
    if not fixed_slot and mtpr > bucket:
        return Stage2Config(
            block_m=64 if sort_block_m == 128 else 32,
            block_n=128 if bucket == 256 and sort_block_m == 64 else 256,
            persist=True,
            persist_cu=240,
            use_nt=bucket <= 128,
            persist_strided=512 <= bucket <= 2048,
        )
    block_n = (
        256
        if bucket in (1, 4, 64) or bucket >= 1024 or not fixed_slot and bucket < 128
        else 128
    )
    if model_dim < 4096:
        block_n = 128
    # Fixed-slot buckets below 128 also run persistent: the non-persistent grid
    # is sized for the MTPR capacity, and its idle CTAs delay the real tiles.
    persist = bucket >= 128 or fixed_slot
    if not persist:
        persist_cu = 0
    elif bucket < 128 or bucket == 256:
        persist_cu = 128
    elif bucket == 1024:
        persist_cu = 256
    else:
        persist_cu = 240
    return Stage2Config(
        block_m=64 if bucket >= 4096 else 32,
        block_n=block_n,
        persist=persist,
        persist_cu=persist_cu,
        # Non-temporal W2 loads also for fixed-slot 256 (DP-padded decode graphs).
        use_nt=bucket <= 128 or (fixed_slot and bucket <= 256),
        persist_strided=512 <= bucket <= 2048,
    )


def _select_large_stage2(
    bucket: int, sort_block_m: int, model_dim: int
) -> Stage2Config:
    if bucket in (1024, 2048):
        persist_cu = 256
    elif bucket == 16384:
        persist_cu = 192
    else:
        persist_cu = 240
    block_n = 128 if bucket == 256 or model_dim < 4096 else 256
    aligned_pair = bucket == 8192
    return Stage2Config(
        block_m=64 if sort_block_m == 128 else 32,
        block_n=block_n,
        persist=True,
        persist_cu=persist_cu,
        use_nt=bucket <= 128,
        persist_strided=512 <= bucket <= 2048,
        skew_cu=112 if aligned_pair else 96 if bucket >= 512 else 0,
        aligned_pair=aligned_pair,
        pair_cu=722 if aligned_pair else 0,
    )


@cache
def _select_bucket_config(
    bucket: int,
    mtpr_class: int,
    model_dim: int,
    inter_dim: int,
    fixed_slot_dispatch: bool,
) -> MegaMoEConfig:
    if mtpr_class == MAX_MTPR_CLASS:
        stage1 = _select_large_stage1(bucket, inter_dim)
        stage2 = _select_large_stage2(bucket, stage1.sort_block_m, model_dim)
        return MegaMoEConfig(
            stage1=stage1, stage2=stage2, p2p_quant="fp8_blockwise_1x32"
        )

    if fixed_slot_dispatch:
        stage1 = _select_fixed_stage1(bucket)
    else:
        stage1 = _select_bounded_stage1(bucket, inter_dim)
    stage2 = _select_bounded_stage2(
        bucket, fixed_slot_dispatch, mtpr_class, stage1.sort_block_m, model_dim
    )
    return MegaMoEConfig(stage1=stage1, stage2=stage2, p2p_quant="none")


def _replace_config(
    config: MegaMoEConfig,
    *,
    stage1: dict[str, object] | None = None,
    stage2: dict[str, object] | None = None,
) -> MegaMoEConfig:
    return replace(
        config,
        stage1=replace(config.stage1, **stage1) if stage1 else config.stage1,
        stage2=replace(config.stage2, **stage2) if stage2 else config.stage2,
    )


@dataclass(frozen=True, slots=True)
class _TuningContext:
    """Inputs shared by every per-network tuner."""

    tokens: int
    bucket: int
    mtpr: int
    mtpr_class: int
    a_dtype: str
    apply_fp4: bool
    fixed_slot: bool = False
    world_size: int = 8


def _fp4_common_prelude(config: MegaMoEConfig, ctx: _TuningContext) -> MegaMoEConfig:
    """FP4 adjustments shared by every non-K3 network, applied before per-network
    knobs.  Dispatched as a global pre-rule (so the V4-Pro EPLB redundant-expert
    profiles epr 52/56, which have no per-network tuner, still receive it)."""
    bucket, tokens, mtpr = ctx.bucket, ctx.tokens, ctx.mtpr
    if mtpr <= FIXED_SLOT_MAX_MTPR:
        if bucket == 4:
            config = _replace_config(config, stage1={"grid_mult": 4})
        elif bucket == 16:
            config = _replace_config(config, stage1={"grid_mult": 3})

    if bucket <= 128 and config.stage1.async_a_copy and not ctx.fixed_slot:
        # FP4 halves the A K-step bytes. SBM64 gives every thread at least one
        # 16-byte async copy unless a validated synchronous patch below applies.
        # Skipped for fixed-slot (ll_cap=32 at mtpr 1/2/4 is not divisible by
        # SBM64); those tiny profiles keep the legal SBM32 FP4 geometry.
        config = _replace_config(config, stage1={"sort_block_m": 64})

    if 256 <= tokens < 32768:
        config = _replace_config(config, stage1={"waves_per_eu_hint": 1})
    return config


def _tune_r1(config: MegaMoEConfig, ctx: _TuningContext) -> MegaMoEConfig:
    """R1 (32 experts per rank, 7168x2048) A4W4 per-bucket tuning (FP4 only).

    The FP4 common prelude is applied by the orchestrator before dispatch.
    """
    if not ctx.apply_fp4:
        return config
    bucket, mtpr = ctx.bucket, ctx.mtpr
    if bucket <= 128:
        if bucket in (8, 16, 32):
            # SBM32 + num_waves=8 needs the async A-copy DMA path: the
            # synchronous reg->LDS copy races under 8 waves (CUDA-graph
            # replay nondeterminism).  async_a_copy=True makes the w8 + mfma
            # geometry deterministic.
            stage1_patch: dict[str, object] = {
                "sort_block_m": 32,
                "num_waves": 8,
                "async_a_copy": True,
                "mfma_amajor": True,
            }
        elif bucket == 128:
            # SBM64 + w8 on the async DMA path (crash-free).
            stage1_patch = {
                "sort_block_m": 64,
                "num_waves": 8,
                "async_a_copy": True,
                "mfma_amajor": True,
            }
        elif bucket == 64:
            # SBM64 keeps the reg->LDS copy race-free without async (the race
            # only bites SBM32+nw8).  work_shards=2 reduces dispatch scheduling
            # overhead; pairs with the Stage2 deep_a path below.
            stage1_patch = {
                "sort_block_m": 64,
                "num_waves": 8,
                "async_a_copy": False,
                "mfma_amajor": True,
                "work_shards": 2,
            }
        else:
            stage1_patch = {
                "sort_block_m": 32,
                "num_waves": 4,
                "async_a_copy": False,
            }
        config = _replace_config(config, stage1=stage1_patch)
    if mtpr == 8192:
        # Per-bucket dispatch CU; small buckets also raise grid_mult.
        r1_dispatch_cu = {
            1: 192,
            2: 224,
            4: 224,
            8: 224,
            16: 160,
            32: 128,
            64: 160,
            128: 160,
            256: 96,
            512: 160,
            1024: 32,
            2048: 64,
            4096: 72,
            8192: 96,
        }[bucket]
        stage1_patch = {"num_dispatch_cu": r1_dispatch_cu}
        if bucket in (2, 4, 8, 16, 32):
            stage1_patch["grid_mult"] = 2
        config = _replace_config(config, stage1=stage1_patch)
        if bucket == 2048:
            # Match the larger-bucket Stage1 geometry (SBM128 + mfma_amajor).
            config = _replace_config(
                config,
                stage1={
                    "sort_block_m": 128,
                    "num_waves": 8,
                    "tile_n": 512,
                    "mfma_amajor": True,
                },
            )
        if bucket == 64:
            # deep_a on the SBM64+w8 base with bm64.
            config = _replace_config(
                config,
                stage2={
                    "block_m": 64,
                    "b2stage": True,
                    "deep_a_pipeline": True,
                },
            )
        if bucket == 128:
            # deep_a + bm64 to fill the SBM64 sort block.
            config = _replace_config(
                config,
                stage2={
                    "block_m": 64,
                    "b2stage": True,
                    "deep_a_pipeline": True,
                },
            )
        if bucket == 256:
            # Widen Stage2 and enable CU skew; b_nt=0 keeps weights in L2.
            config = _replace_config(
                config,
                stage1={"mfma_amajor": True, "b_nt": 0},
                stage2={"block_n": 256, "block_m": 64, "skew_cu": 96},
            )
    elif bucket == 32768:
        # num_dispatch_cu is a rank-local launch knob (main already tunes it
        # per bucket, e.g. the mtpr==8192 table above), so varying it per rank
        # is safe.  payload_chunk_rows is NOT: it is part of the dispatch wire
        # protocol -- senders chunk payload by it (emit_dispatch_payload) and
        # receivers predict publisher counts by it
        # (_initialize_section_ready).  Each rank selects its own token bucket,
        # so a per-bucket payload_chunk_rows makes a TPR16384 sender emit
        # chunks a TPR128 receiver does not expect, deadlocking Stage1's
        # equality wait.  It is kept at the rank-invariant class base (1536,
        # set in _select_large_stage1) for every bucket; only tune the
        # rank-local dispatch CU count here.
        config = _replace_config(config, stage1={"num_dispatch_cu": 64})
    return config


def _tune_v4_pro(config: MegaMoEConfig, ctx: _TuningContext) -> MegaMoEConfig:
    """V4-Pro (48 experts per rank) A4W4 per-bucket tuning (FP4 only).

    The FP4 common prelude is applied by the orchestrator before dispatch.
    """
    if not ctx.apply_fp4:
        return config
    bucket, mtpr = ctx.bucket, ctx.mtpr
    bucket_stage1: dict[str, object] = {}
    bucket_stage2: dict[str, object] = {}
    if bucket == 512:
        bucket_stage1 = {
            "b_nt": 0,
            "num_dispatch_cu": 160,
        }
    elif bucket == 1024:
        bucket_stage1 = {"sort_block_m": 128, "num_dispatch_cu": 88}
        bucket_stage2 = {"block_m": 64}
    elif bucket == 4096:
        bucket_stage1 = {"num_dispatch_cu": 72}
    if bucket_stage1 or bucket_stage2:
        config = _replace_config(
            config,
            stage1=bucket_stage1,
            stage2=bucket_stage2,
        )

    if config.p2p_quant == P2P_QUANT_FP8_BLOCKWISE and bucket == 1024:
        config = _replace_config(
            config,
            stage1={"grid_mult": 1},
            stage2={"persist_cu": 224},
        )

    if mtpr == 8192:
        if bucket <= 1024:
            config = _replace_config(config, stage1={"num_dispatch_cu": 32})

        if bucket == 8:
            # FP4 SBM32 contains exactly 256 16-byte A chunks. The 8-wave GEMM
            # keeps its compute geometry while waves 0-3 perform async copies.
            config = _replace_config(
                config,
                stage1={
                    "sort_block_m": 32,
                    "num_waves": 8,
                    "async_a_copy": True,
                },
            )

        if bucket in (16, 32, 64, 128):
            config = _replace_config(
                config,
                stage1={
                    "sort_block_m": 32,
                    "tile_n": 256,
                    "num_waves": 4,
                    # Extra grid epoch on bs16/32/64; dispatch has enough work.
                    "grid_mult": 2 if bucket in (16, 32, 64) else 1,
                    "mfma_amajor": False,
                    "async_a_copy": False,
                },
                stage2={"block_m": 32},
            )

        # Per-bucket dispatch CU. Larger compute-bound buckets are left alone.
        dispatch_cu = {
            2: 128,
            4: 128,
            8: 32,
            16: 128,
            32: 224,
            64: 224,
            128: 128,
            256: 224,
            512: 160,
            1024: 96,
            4096: 72,
        }.get(bucket)
        if dispatch_cu is not None:
            stage1_patch: dict[str, object] = {"num_dispatch_cu": dispatch_cu}
            if bucket == 256:
                stage1_patch["tile_n"] = 256
            config = _replace_config(config, stage1=stage1_patch)

    # Restore Stage2 fields that drifted from the pre-rebase tuning, and unblock
    # the deep Stage2 path below.  Scoped to the large-MTPR class.
    if ctx.mtpr_class == MAX_MTPR_CLASS:
        restore_stage2: dict[str, object] = {}
        if bucket == 256:
            # use_nt streams GEMM2 weights past L2; lower persist_cu frees CUs
            # for dispatch. Improves this bucket.
            restore_stage2 = {
                "block_m": 64,
                "block_n": 256,
                "persist_cu": 96,
                "b2stage": True,
                "deep_a_pipeline": True,
                "use_nt": True,
            }
        elif bucket == 512:
            restore_stage2 = {
                "block_m": 64,
                "b2stage": True,
                "deep_a_pipeline": True,
            }
        elif bucket == 2048:
            restore_stage2 = {"block_m": 64}
        elif bucket == 8192 and config.stage2.aligned_pair:
            # Aligned-pair and the deep path are mutually exclusive; prefer the
            # deep path here and give aligned-pair up.
            restore_stage2 = {"aligned_pair": False, "pair_cu": 0, "skew_cu": 96}
        block_m = restore_stage2.get("block_m")
        if block_m is not None:
            sbm = config.stage1.sort_block_m
            if block_m > sbm or sbm % block_m:
                # block_m has to tile the Stage1 sort block.  Skip the field
                # rather than raise if a later Stage1 change breaks that.
                restore_stage2.pop("block_m")
        if restore_stage2:
            config = _replace_config(config, stage2=restore_stage2)
    elif bucket == 256:
        # Bounded MTPR keeps BN128 with the deep pipeline off, so the table
        # above does not carry over.  b2stage is applied at bucket 256 only, not
        # 512.
        config = _replace_config(config, stage2={"b2stage": True})

    # The deep Stage2 path is enabled only for A4 and only where the base
    # geometry uses BN256, so A8 remains byte-for-byte mainline.
    if (
        bucket >= 1024
        and config.stage2.block_n == 256
        and not config.stage2.aligned_pair
    ):
        config = _replace_config(
            config,
            stage2={"b2stage": True, "deep_a_pipeline": True},
        )
    return config


def _tune_kimi_k3(config: MegaMoEConfig, ctx: _TuningContext) -> MegaMoEConfig:
    """Kimi-K3 (112 experts per rank) per-bucket tuning (both activation dtypes)."""
    bucket = ctx.bucket
    # Generic num_dispatch_cu=32 is sized for 32-expert ranks and starves K3
    # dispatch (112 experts/rank). Raise it; keep the ends lower.
    config = _replace_config(
        config,
        stage1={"num_dispatch_cu": 96 if bucket == 1 or bucket >= 2048 else 160},
    )
    # Raise Stage2 persist_cu on large buckets (separate phase from dispatch).
    if bucket >= 2048:
        config = _replace_config(
            config,
            stage2={"persist_cu": 192 if bucket <= 4096 else 256},
        )
    # Widen Stage2 off the generic BN128. Not the earlier deep-A BN256 rule:
    # deep_a fails to build at 8192, and that rule runs before this branch.
    if bucket >= 4096:
        config = _replace_config(
            config,
            stage2={"block_n": 256, "b2stage": True},
        )
    elif 256 <= bucket <= 2048:
        # Stage1 uses SBM64 with a generic M tile of 32; widen block_m to 64
        # so each Stage2 tile fills the sort block.
        config = _replace_config(
            config,
            stage2={"block_m": 64, "block_n": 256, "b2stage": True},
        )
    elif 8 <= bucket <= 128:
        # Wider Stage2 N-tile only; SBM32 keeps block_m=32. Tiny buckets stay
        # on BN128.
        config = _replace_config(
            config,
            stage2={"block_n": 256},
        )
    return config


def _tune_kimi_k26(config: MegaMoEConfig, ctx: _TuningContext) -> MegaMoEConfig:
    """Kimi-K2.6 (48 experts per rank, 7168x2048, top-8): the base config, except FP8 Stage2 at the 16K / 32K
    buckets of the large-MTPR class."""
    if (
        ctx.a_dtype == ACTIVATION_FP8
        and ctx.mtpr_class == MAX_MTPR_CLASS
        and ctx.bucket in (16384, 32768)
    ):
        config = _replace_config(
            config,
            stage2={
                "persist_cu": 224,
                "skew_cu": 224,
                "b2stage": True,
                "deep_a_pipeline": True,
            },
        )
    return config


def _tune_v41_flash_ep2(config: MegaMoEConfig, ctx: _TuningContext) -> MegaMoEConfig:
    """DeepSeek-V4.1-Flash at EP2 (192 experts per rank), the two buckets swept
    on gfx950 (bench_mega_moe_v2, 384 and 16384 source tokens a rank): SBM32
    halves the decode padding and Stage2's tile with it."""
    if ctx.bucket == 512:
        config = _replace_config(
            config, stage1={"sort_block_m": 32, "tile_n": 512, "num_waves": 8}
        )
    elif ctx.bucket == 16384:
        config = _replace_config(
            config,
            stage1={"sort_block_m": 128, "tile_n": 512, "num_waves": 4},
            stage2={"persist_cu": 256},
        )
    return config


def _tune_v41_flash_ep8(config: MegaMoEConfig, ctx: _TuningContext) -> MegaMoEConfig:
    if ctx.apply_fp4 or ctx.world_size != 8:
        return config
    if ctx.fixed_slot:
        if ctx.bucket in (16, 32):
            return _replace_config(config, stage1={"tile_n": 256, "grid_mult": 2})
        if ctx.bucket == 128:
            return _replace_config(config, stage1={"tile_n": 256})
        return config
    # Finite producers retire into consumers; the wider copy cohort reduces
    # compact decode's payload-readiness tail without changing its wire layout.
    if (ctx.mtpr == 32768 and ctx.bucket <= 512) or (
        ctx.mtpr in (256, 512) and ctx.bucket == ctx.mtpr
    ):
        config = _replace_config(config, stage1={"num_dispatch_cu": 224})
    if ctx.mtpr == 8192 and ctx.bucket == 128:
        return _replace_config(config, stage1={"num_dispatch_cu": 160})
    if ctx.mtpr not in (4096, 8192, 16384, 32768) or ctx.bucket < 4096:
        return config
    # The plain deep pipeline outperforms the default aligned-pair schedule.
    # The existing 32K skew path benefits from the full persistent M cohort.
    return _replace_config(
        config,
        stage2={
            "b2stage": True,
            "deep_a_pipeline": True,
            "aligned_pair": False,
            "pair_cu": 0,
            "skew_cu": 240 if ctx.bucket == 32768 else config.stage2.skew_cu,
        },
    )


@dataclass(frozen=True, slots=True)
class NetworkProfile:
    """One tunable network, identified by (experts_per_rank, model_dim, inter_dim).

    To add a network: implement a ``_tune_<name>(config, ctx)`` function and add
    a ``NetworkProfile`` row to ``_NETWORKS``; nothing else in selection changes.
    The tuner decides per-dtype behavior from ``ctx.a_dtype`` / ``ctx.apply_fp4``
    (R1 and V4-Pro only tune FP4; Kimi-K3 tunes both FP4 and FP8).

    ``family_experts_per_rank`` lists extra experts-per-rank values (EPLB
    redundant-expert profiles) that share this network's shape and FP4 prelude
    but have no per-bucket tuner of their own.
    """

    name: str
    experts_per_rank: int
    model_dim: int
    inter_dim: int
    tuner: Callable[[MegaMoEConfig, _TuningContext], MegaMoEConfig]
    family_experts_per_rank: tuple[int, ...] = ()
    fp4_prelude: bool = False


_NETWORKS = (
    NetworkProfile(
        "r1",
        R1_EXPERTS_PER_RANK,
        R1_MODEL_DIM,
        R1_INTER_DIM,
        _tune_r1,
        fp4_prelude=True,
    ),
    NetworkProfile(
        "v4_pro",
        REFERENCE_EXPERTS_PER_RANK,
        V4_MODEL_DIM,
        V4_INTER_DIM,
        _tune_v4_pro,
        V4_EPLB_EXPERTS_PER_RANKS,
        fp4_prelude=True,
    ),
    NetworkProfile(
        "kimi_k3", KIMI_K3_EXPERTS_PER_RANK, K3_MODEL_DIM, K3_INTER_DIM, _tune_kimi_k3
    ),
    NetworkProfile(
        "kimi_k26",
        KIMI_K26_EXPERTS_PER_RANK,
        K26_MODEL_DIM,
        K26_INTER_DIM,
        _tune_kimi_k26,
    ),
    NetworkProfile(
        "v41_flash_ep2",
        192,
        5120,
        2304,
        _tune_v41_flash_ep2,
        fp4_prelude=True,
    ),
    NetworkProfile("v41_flash_ep8", 48, 5120, 2304, _tune_v41_flash_ep8),
)


def _match_network(
    experts_per_rank: int, model_dim: int, inter_dim: int
) -> NetworkProfile | None:
    """Return the registered network matching the full (epr, shape) identity.

    A profile matches when the shape is exact and the experts-per-rank is either
    the network's canonical value or one of its EPLB family profiles.  Networks
    that merely share an experts-per-rank (e.g. GLM-5.2 with 32) do not match and
    stay on the base config.
    """
    for profile in _NETWORKS:
        if profile.model_dim != model_dim or profile.inter_dim != inter_dim:
            continue
        if (
            experts_per_rank == profile.experts_per_rank
            or experts_per_rank in profile.family_experts_per_rank
        ):
            return profile
    return None


def select_mega_moe_config(
    tokens: int,
    mtpr: int,
    *,
    a_dtype: str = ACTIVATION_FP8,
    p2p_quant: str = P2P_QUANT_AUTO,
    experts_per_rank: int = REFERENCE_EXPERTS_PER_RANK,
    model_dim: int = 7168,
    inter_dim: int = 3072,
    world_size: int = 8,
) -> MegaMoEConfig:
    if a_dtype not in SUPPORTED_ACTIVATION_DTYPES:
        raise ValueError(f"unsupported activation dtype={a_dtype!r}")
    if p2p_quant not in (P2P_QUANT_AUTO, *SUPPORTED_P2P_QUANT_MODES):
        raise ValueError(f"unsupported p2p_quant={p2p_quant!r}")
    if mtpr <= 0 or mtpr & (mtpr - 1):
        raise ValueError(f"mtpr={mtpr} must be a positive power of two")
    if tokens > mtpr:
        raise ValueError(f"tokens={tokens} exceeds mtpr={mtpr}")
    if experts_per_rank <= 0:
        raise ValueError(f"experts_per_rank must be positive, got {experts_per_rank}")
    if not 0 < world_size <= 8:
        raise ValueError(f"world_size must be in [1, 8], got {world_size}")
    if model_dim <= 0 or inter_dim <= 0:
        raise ValueError(f"invalid model shape {model_dim}x{inter_dim}")
    if experts_per_rank > MAX_FANOUT_EXPERTS_PER_RANK:
        raise ValueError(
            "MegaMoE v2 fanout pair ids support at most "
            f"{MAX_FANOUT_EXPERTS_PER_RANK} experts per rank"
        )
    bucket = nearest_token_bucket(tokens)
    mtpr_class = mtpr_config_class(mtpr)
    fixed_slot_dispatch = (
        mtpr_class <= FIXED_SLOT_MAX_MTPR
        and world_size == 8
        and experts_per_rank == REFERENCE_EXPERTS_PER_RANK
    )
    if fixed_slot_dispatch and bucket > FIXED_SLOT_MAX_MTPR:
        raise ValueError(f"fixed-slot does not support token bucket {bucket}")
    total_segments = world_size * experts_per_rank + world_size
    if total_segments > MAX_FANOUT_SEGMENTS:
        raise ValueError(
            f"MegaMoE v2 fanout needs {total_segments} segments, exceeding "
            f"the {MAX_FANOUT_SEGMENTS}-segment route metadata limit"
        )
    # Bucket 2 is an exact tuning identity, while its untuned A8 base remains
    # bucket 1 so adding it does not change existing A8 geometry.
    base_bucket = 1 if bucket == 2 else bucket
    config = _select_bucket_config(
        base_bucket,
        mtpr_class,
        model_dim,
        inter_dim,
        fixed_slot_dispatch,
    )
    # Resolve the network by its full (epr, shape) identity.  Networks that only
    # share an experts-per-rank (e.g. GLM-5.2 with 32) do not match and keep the
    # base config, so they never inherit another network's tuning or base rules.
    profile = _match_network(experts_per_rank, model_dim, inter_dim)
    if profile is not None and profile.name == "r1" and bucket == 8192:
        # Disable the aligned-pair Stage2 for R1 bucket 8192 on BOTH dtypes.
        # Although a8w4's mtpr>=1024 p2p is fp8_blockwise (which aligned-pair
        # nominally requires), the aligned-pair path is non-deterministic for
        # a8w4 here: test_mega_moe_v2's slice_output consistency check
        # (two forwards must return identical valid rows) fails intermittently
        # at bs8192.  Keep the plain Stage2, which is deterministic for both
        # dtypes.  (Do NOT FP4-gate this: that re-enables the flaky a8w4 path.)
        config = _replace_config(
            config,
            stage2={"aligned_pair": False, "pair_cu": 0},
        )
    if (
        a_dtype == ACTIVATION_FP4
        and bucket <= 128
        and config.stage1.async_a_copy
        and not fixed_slot_dispatch
    ):
        # FP4 halves each A K-step. SBM64 keeps at least one 16-byte async
        # copy per thread in the eight-wave Stage1 configuration.
        # Excluded for fixed-slot: its EP8 receive capacity is
        # ll_cap=ceil(8*mtpr/32)*32, which is 32 at mtpr 1/2/4, so promoting
        # sort_block_m to 64 breaks the Stage1 `fuse_cap % tile_m == 0` compile
        # assert (and the fixed-slot required-cap check).  Those tiny profiles
        # keep the legal SBM32 FP4 geometry.
        config = replace(
            config,
            stage1=replace(config.stage1, sort_block_m=64),
        )
    if p2p_quant == P2P_QUANT_AUTO:
        desired_p2p = (
            P2P_QUANT_FP8_BLOCKWISE if mtpr >= P2P_FP8_MIN_MTPR else config.p2p_quant
        )
    else:
        desired_p2p = p2p_quant
    bf16_return = (
        world_size,
        experts_per_rank,
        model_dim,
        inter_dim,
    ) in BF16_RETURN_LAYOUTS
    if bf16_return and p2p_quant == P2P_QUANT_AUTO:
        # BF16 rows back at every MTPR (BF16_RETURN_LAYOUTS).
        desired_p2p = P2P_QUANT_NONE
    if desired_p2p != config.p2p_quant:
        config = replace(config, p2p_quant=desired_p2p)
    # Per-network tuning is dispatched by the matched profile above.  R1/V4-Pro
    # only tune FP4 (apply_fp4); Kimi-K3 tunes both activation dtypes.  The
    # FP4-only INDEXED_PAYLOAD async-revert below stays gated on FP4 as well (it
    # is specific to FP4's 8x16B K-step packing).
    apply_fp4 = a_dtype == ACTIVATION_FP4
    ctx = _TuningContext(
        tokens=tokens,
        bucket=bucket,
        mtpr=mtpr,
        mtpr_class=mtpr_class,
        a_dtype=a_dtype,
        apply_fp4=apply_fp4,
        fixed_slot=fixed_slot_dispatch,
        world_size=world_size,
    )
    # Keep FP4 base adjustments opt-in: adding an A8-only profile must not
    # silently retune its FP4 path. EPLB families inherit their profile's prelude.
    if apply_fp4 and profile is not None and profile.fp4_prelude:
        config = _fp4_common_prelude(config, ctx)
    if profile is not None and experts_per_rank == profile.experts_per_rank:
        config = profile.tuner(config, ctx)
    if (
        a_dtype == ACTIVATION_FP4
        and not fixed_slot_dispatch
        and mtpr >= INDEXED_PAYLOAD_MIN_MTPR
    ):
        # Every rank here uses the source-indexed payload. The async A-copy
        # (ATileLoader.prefetch_to_lds) resolves each row's source key per thread,
        # so it serves indexed FP4 too -- the old "indexed FP4 must be sync" rule
        # was conservative (validated: relL2 unchanged, no OOB). Keep async on: it
        # is the race-safe path (only the SYNC reg->LDS copy races at SBM32+nw8)
        # and it reclaims the small-bucket cost that forcing sync would add.
        config = _replace_config(config, stage1={"async_a_copy": True})
    if (
        bf16_return
        and config.stage2.aligned_pair
        and config.p2p_quant == P2P_QUANT_NONE
    ):
        # The aligned-pair Stage2 only emits FP8 rows: the plain Stage2 of the same bucket instead.
        config = _replace_config(
            config, stage2={"aligned_pair": False, "pair_cu": 0, "skew_cu": 96}
        )
    if config.stage2.aligned_pair and config.p2p_quant != P2P_QUANT_FP8_BLOCKWISE:
        # The aligned-pair Stage2 kernel only emits the FP8 P2P row layout: a
        # BF16 wire takes the plain Stage2.
        config = _replace_config(
            config,
            stage2={"aligned_pair": False, "pair_cu": 0},
        )
    return config


@cache
def build_mega_moe_bundle_plan(
    mtpr: int,
    *,
    a_dtype: str = ACTIVATION_FP8,
    p2p_quant: str = P2P_QUANT_AUTO,
    experts_per_rank: int = REFERENCE_EXPERTS_PER_RANK,
    model_dim: int = 7168,
    inter_dim: int = 3072,
    world_size: int = 8,
    small_m_mtprs: tuple[int, ...] = (),
    large_m: bool = False,
    combine_wire: str = "auto",
    topk: int | None = None,
) -> MegaMoEBundlePlan:
    """Deduplicate variants while keeping Stage1/Stage2 selection atomic.

    ``small_m_mtprs`` / ``large_m`` add the fused routes; the caller has checked
    the layout supports them (:func:`fused_layout_supported`).
    """
    if mtpr <= 0 or mtpr & (mtpr - 1):
        raise ValueError(f"mtpr={mtpr} must be a positive power of two")
    if large_m and mtpr not in LARGE_M_MTPRS:
        raise ValueError(
            f"the large-input kernel supports mtpr in {LARGE_M_MTPRS}, got {mtpr}"
        )
    buckets = tuple(bucket for bucket in TOKEN_BUCKETS if bucket <= mtpr)
    if not buckets or buckets[-1] != mtpr:
        raise ValueError(f"mtpr={mtpr} has no exact token bucket")

    fixed_slot_dispatch = (
        mtpr <= FIXED_SLOT_MAX_MTPR
        and world_size == 8
        and experts_per_rank == REFERENCE_EXPERTS_PER_RANK
    )
    stage1_variants: list[Stage1Config] = []
    stage2_variants: list[Stage2BundleKey] = []
    stage1_ids: dict[Stage1Config, int] = {}
    stage2_ids: dict[Stage2BundleKey, int] = {}
    entries: list[MegaMoEBundleEntry] = []
    for bucket in buckets:
        config = select_mega_moe_config(
            bucket,
            mtpr,
            a_dtype=a_dtype,
            p2p_quant=p2p_quant,
            experts_per_rank=experts_per_rank,
            model_dim=model_dim,
            inter_dim=inter_dim,
            world_size=world_size,
        )
        stage1_key = stage1_bundle_identity(config.stage1)
        stage1_id = stage1_ids.setdefault(stage1_key, len(stage1_variants))
        if stage1_id == len(stage1_variants):
            stage1_variants.append(config.stage1)
        stage2_key = Stage2BundleKey(
            config.stage2,
            config.stage1.sort_block_m,
            config.p2p_quant,
        )
        stage2_id = stage2_ids.setdefault(stage2_key, len(stage2_variants))
        if stage2_id == len(stage2_variants):
            stage2_variants.append(stage2_key)
        entries.append(
            MegaMoEBundleEntry(
                token_bucket=bucket,
                config=config,
                stage1_variant_id=stage1_id,
                stage2_variant_id=stage2_id,
            )
        )
    layout = (world_size, experts_per_rank, model_dim, inter_dim)
    small = (
        small_m_mtprs_for(mtpr, small_m_mtprs, max_mtpr=small_m_max_mtpr(*layout))
        if small_m_mtprs
        else ()
    )
    fused_only = layout in FUSED_ONLY_LAYOUTS and bool(large_m or small)
    if fused_only and not large_m and small[-1] < mtpr:
        # Calls above the small-input capacities would have no route.
        raise ValueError(
            f"an instance of capacity {mtpr} of this layout takes no staged route (FUSED_ONLY_LAYOUTS): it needs "
            f"the large-input route (a capacity of {LARGE_M_MTPRS} above {small_m_max_mtpr(*layout)}, an FP8 "
            f"combine wire) or a small-input capacity of at least {mtpr}, not {small}"
        )
    return MegaMoEBundlePlan(
        mtpr=mtpr,
        fixed_slot_dispatch=fixed_slot_dispatch,
        entries=tuple(entries),
        stage1_variants=tuple(stage1_variants),
        stage2_variants=tuple(stage2_variants),
        small_m_mtprs=small,
        large_m=large_m,
        small_m_max_tokens=small_m_route_max_tokens(
            mtpr,
            layout,
            a_dtype,
            combine_wire=combine_wire,
            topk=topk,
        ),
        fused_only=fused_only,
    )


# Small- and large-input (fused) routes. Their kernels take the same config
# types as the staged path, tuned on their own for the one layout they support
# (fused_layout_supported): the small-input kernel per token bucket, the
# large-input kernel one config per capacity.


def _small_m_block_m(bucket: int, world_size: int) -> int:
    # Up to 128 tokens an EP group, 32-row m-tiles: a kernel of the 32-row ring bodies alone, and twice the GEMM
    # units of the experts that hold every token of a skewed launch, still one round of the grid.
    return 32 if bucket * world_size <= 128 else 64


def _small_m_stage1(bucket: int, block_m: int, expert_waves: int) -> Stage1Config:
    # The ring GEMM cores: 256-wide GEMM1 units on 4 waves.
    grid_mult = max(1, bucket // 4) if bucket <= 16 else 3
    return Stage1Config(
        sort_block_m=block_m,
        tile_n=256,
        num_waves=4,
        grid_mult=grid_mult,
        # A layout with more than 64 experts a rank gives every 64-expert wave its own producers.
        num_dispatch_cu=min(224, _fixed_dispatch_cu(bucket) * expert_waves),
        mfma_amajor=False,
        async_a_copy=False,
        use_tile_resource=False,
        b_nt=0 if bucket == 1 else 3,
        # One CTA a CU (grid_mult 1): one wave a SIMD.
        waves_per_eu_hint=1 if grid_mult == 1 else 2,
    )


def _small_m_stage2(block_m: int) -> Stage2Config:
    # GEMM2 runs in the kernel's own grid on the ring GEMM cores' 256-wide tiles of the GEMM1 m-tiles.
    return Stage2Config(
        block_m=block_m,
        block_n=256,
        persist=False,
        persist_cu=0,
        use_nt=True,
    )


def _large_m_config(expert_waves: int = 1) -> MegaMoEConfig:
    stage1 = Stage1Config(
        sort_block_m=128,
        tile_n=512,
        num_waves=8,
        grid_mult=1,
        # 3+ expert waves (EP2 with redundant experts) must leave consumers on a 256-CU grid.
        num_dispatch_cu=min(96 * expert_waves, 192),
        mfma_amajor=True,
        async_a_copy=True,
        use_tile_resource=True,
        b_nt=0,
        work_shards=4,
        payload_chunk_rows=384,
    )
    stage2 = Stage2Config(
        block_m=64,
        block_n=256,
        persist=True,
        persist_cu=240,
        use_nt=False,
        skew_cu=96,
    )
    return MegaMoEConfig(stage1=stage1, stage2=stage2, p2p_quant="fp8_blockwise_1x32")


def _tune_v41_flash_ep4_small(config: MegaMoEConfig, bucket: int) -> MegaMoEConfig:
    """EP4 DeepSeek-V4.1-Flash small-input kernel (96 experts per rank), measured on gfx950.

    Knob meanings: FusedStage1Knobs / FusedStage2Knobs; the measurements behind each choice are in the PR.
    """
    # Protocol knobs (direct done, the tok_done counters, BF16 head rows): the ranks of a launch may pick different
    # buckets, so every bucket sets the same values.
    stage1 = replace(
        config.fused_stage1,
        direct_done=8,
        tok_counters=True,
        bf16_head_tokens=4,
    )
    if bucket <= 4:
        # GEMM1 runs one round of tiles, so the GEMM2 epilogue and the combine's wait are the critical path.
        stage1 = replace(stage1, g2_epi_lean=2, tok_done=True)
    if bucket == 1:
        # Streamed W1 and head pointers in SGPRs: latency-bound K-loop.
        return replace(
            config,
            stage1=replace(config.stage1, b_nt=3),
            fused_stage1=replace(stage1, head_uniform=True),
        )
    config = replace(config, fused_stage1=stage1)
    if bucket == 512:
        # Early GEMM2 CTAs: the XGMI-bound GEMM2 scatter starts while GEMM1 still runs.
        return replace(
            config, fused_stage2=replace(config.fused_stage2, early_k=2, early_p=8)
        )
    return config


def _unit_fresh(config: MegaMoEConfig, on: bool) -> MegaMoEConfig:
    """The GEMM1 tiles and the GEMM2 units compute their lane address vectors per unit (unit_fresh)."""
    if not on:
        return config
    return replace(
        config,
        fused_stage1=replace(config.fused_stage1, unit_fresh=True),
        fused_stage2=replace(config.fused_stage2, unit_fresh=True),
    )


def _epi_tight(config: MegaMoEConfig, on: bool) -> MegaMoEConfig:
    """The leaner GEMM1 quantize pass (epi_lean bit 4) and the GEMM2 epilogue's per-unit row decode (epi_vec)."""
    if not on:
        return config
    return replace(
        config,
        fused_stage1=replace(
            config.fused_stage1, epi_lean=config.fused_stage1.epi_lean | 16
        ),
        fused_stage2=replace(config.fused_stage2, epi_vec=True),
    )


def _tune_v41_flash_ep4_large_base(config: MegaMoEConfig) -> MegaMoEConfig:
    """EP4 DeepSeek-V4.1-Flash large-input kernel (96 experts per rank), measured on gfx950 at MTPR 8192.

    It serves every large-input capacity (LARGE_M_MTPRS) unchanged: the thresholds below are rows a rank of the
    launch (payload_small_tokens, presend_rows, the early_p_mid bound) and the payload geometry is sized by the plan,
    so a launch of N rows runs the same schedule at any capacity >= N. The capacity only sizes buffers (pair-order
    buckets, row stamps, P2P rows), all inside the 32-bit buffer offsets up to 32768 (LargeMRuntime checks them).

    Knob meanings: FusedStage1Knobs / FusedStage2Knobs; the measurements behind each choice are in the PR.
    """
    # The dispatch is XGMI-bound: more producers, one row per destination, a presend while the plan runs, and early
    # GEMM2 CTAs keep the links busy; the tail-tile knobs cut padded GEMM rows; the lean / async knobs shorten the
    # serial chains. fold_tail stays at 16 rows (32 spills the GEMM1 K-loop); the batched dispatch's scale reads are
    # bounded by the scale buffer (an unbounded masked read faults, e.g. EP2).
    return replace(
        config,
        stage1=replace(config.stage1, b_nt=3),
        fused_stage1=replace(
            config.fused_stage1,
            payload_min_blocks=8,
            batch_rows=True,
            short_tail_rows=32,
            fold_tail=16,
            mid_tail_rows=64,
            parallel_plan=True,
            epi_evec=8,
            dedup_rows=True,
            merge_release=True,
            skip_payload_ready=True,
            one_row_acquire=True,
            no_chunk_release=True,
            a_async_lds=True,
            payload_small_blocks=12,
            payload_small_tokens=640,
            lean_plan=True,
            presend_experts=8,
            presend_rows=16384,
            tag_counts=True,
            bucket_pairs=True,
            ascale_packed=True,
            epi_lean=3,
            early_hist=True,
            early_clear=True,
            peer_hoist=True,
        ),
        fused_stage2=replace(
            config.fused_stage2,
            xcd_chunk=32,
            row_align=128,
            scale_stage=True,
            a_dma_uniform=True,
            skip_pad=True,
            comb_tok_wait=True,
            m_group=8,
            early_k=2,
            early_p=4,
            early_p_mid=6,
            early_xcd=True,
            epi_lean=True,
            ascale_lds=True,
            fold_tail=16,
            nt_single=True,
            route_i8=True,
        ),
    )


# Token bucket from which the V4.1-Flash EP4 / EP2 large-input tunes take their prefill knobs.
PREFILL_MIN_BUCKET = 8192
# The same for the EP4 layout itself.
EP4_PREFILL_MIN_BUCKET = 4096
# FusedStage1Knobs.shared_fused per bucket (A8W4: 96 producers, 40 ordered senders; A4W4: 64 producers).
EP4_SHARED_PLANS = {
    4096: (64, 256, 512, 119, 1, 0, 95, 3, 119, 4, 0, 0, 0),
    8192: (64, 256, 512, 119, 2, 0, 95, 4, 119, 5, 0, 0, 0),
    16384: (64, 256, 512, 119, 2, 0, 95, 0, 119, 0, 0, 0, 0),
    32768: (64, 256, 512, 119, 2, 0, 95, 0, 119, 0, 0, 0, 0),
}
EP4_A4W4_SHARED_PLANS = {4096: (64, 256, 512, 151, 1, 0, 63, 2, 151, 2, 0, 0, 0)}
# FusedStage1Knobs.shared_kernel_16ths per bucket (16: the kernel computes every row's shared expert).
EP4_SHARED_KERNEL_16THS = {16384: 6, 32768: 6}


def _tune_v41_flash_ep4_large(
    config: MegaMoEConfig, bucket: int, ep4: bool = True
) -> MegaMoEConfig:
    """EP4 DeepSeek-V4.1-Flash large-input kernel: the base tune (_tune_v41_flash_ep4_large_base) with the schedule
    measured at 16384 rows a rank on gfx950 (4 ranks; uniform, hot-expert and zipf routing).

    GEMM1 claims by XCD and n-tile (xcd_n) and the dedup rows leave in the destinations' consumption order
    (ordered_rows): with a hot expert per rank 8.34 -> 5.05 ms, zipf 1.0 10.68 -> 6.69 ms, uniform 4.96 -> 4.72 ms.
    A later GEMM1 -> GEMM2 hand-over (early_p 7) belongs to that schedule. Each rank takes it per launch only where
    it gains (skew_gate): under skewed routing, or from big_tokens tokens a rank; other launches run the base
    tune's schedule (uniform routing below 16384 rows a rank paid 2-9% for the ordered rows).
    Cached W1 (b_nt 0) and GEMM2 claim groups of 16 m-blocks come with the buckets from 4096 tokens; the smaller
    ones keep the base tune's streamed W1 and groups of 8 (b_nt 0 and groups of 16 cost uniform routing 5% at 512
    and 1024 tokens).
    a_ahead stays off: with skewed routing (GEMM2 following GEMM1 closely) about one launch in five returned a few
    wrong rows (a preloaded A read stale).
    From PREFILL_MIN_BUCKET tokens the launch is bound by the bytes it writes to its peers: merged return rows
    (ret_merge), 128-row GEMM2 units and the knobs below, measured on recorded prefill routing at 16384 rows a rank:
    5.10 -> 4.26 ms a layer (uniform 4.71 -> 4.06 ms; EP2, which takes this tune, 6.98 -> 4.96 ms).
    EP4 (ep4; EP2 passes False) takes them from EP4_PREFILL_MIN_BUCKET, with 96 producer CTAs and the skewed schedule
    from a largest expert of 1/32 of the m-tiles (skew_den): recorded prefill routing cut to 4096 / 8192 rows a rank
    has layers whose largest expert holds 1/15 .. 1/8 of them, which the 1/7 gate left on the uniform schedule
    (their first GEMM1 unit at 800 us of a 2600 us launch at 8192 rows). The buckets of EP4_SHARED_PLANS also
    compute the shared expert of a shared_in call in the kernel.
    """
    config = _tune_v41_flash_ep4_large_base(config)
    config = replace(
        config,
        fused_stage1=replace(
            config.fused_stage1, xcd_n=True, ordered_rows=True, skew_gate=True
        ),
        fused_stage2=replace(
            config.fused_stage2, early_p=7, early_p_base=config.fused_stage2.early_p
        ),
    )
    if bucket >= 4096:
        config = replace(
            config,
            stage1=replace(config.stage1, b_nt=0),
            fused_stage2=replace(config.fused_stage2, m_group=16),
        )
    if bucket >= (EP4_PREFILL_MIN_BUCKET if ep4 else PREFILL_MIN_BUCKET):
        # Link-bound launches (the return rows are 60% of the bytes a rank writes to its peers): a token's first
        # three routes to a remote rank return as one row, so 40 ordered senders keep the links busy; the m-tiles
        # run 128-row GEMM2 units; the histogram takes one RMW a wave and expert and the plan's tile loop is spread
        # over the wave (a hot expert held the launch gate and the plan); GEMM1 claims and prologues without serial
        # load round trips.
        config = replace(
            config,
            fused_stage1=replace(
                config.fused_stage1,
                hist_wave_groups=True,
                plan_spread=True,
                ordered_senders=40,
                a_look=True,
                final_a_align=True,
                srcmap_uniform=True,
                rows_batch=2,
                ascale_wide=True,
                claim_batch=True,
                w_early=2,
                trim_groups=True,
            ),
            fused_stage2=replace(
                config.fused_stage2, unit128=2, unit128_a_look=1, ret_merge=3
            ),
        )
    if ep4 and bucket >= EP4_PREFILL_MIN_BUCKET:
        # 96 producers and the skew threshold at every bucket (from 16384 a rank of the bucket holds more than
        # big_tokens rows, so the threshold changes nothing there). shared_in: the kernel computes the shared expert
        # itself in 64-row units of 256 activation / 512 hidden columns, ahead of the first routed GEMM1 tile: the
        # consumers that are not ordered senders take units before the launch gate and before the plan wait, the
        # producers after their histogram (0: all that are left), while the senders' rows cross the links. From 16384
        # the kernel takes 6/16 of the rows and the dense launches ahead of it the rest (EP4_SHARED_KERNEL_16THS): its
        # units are free only while the workgroups would wait for rows, the dense launches cost less a row beyond that.
        config = replace(
            config,
            stage1=replace(config.stage1, num_dispatch_cu=96),
            fused_stage1=replace(
                config.fused_stage1,
                skew_den=32,
                shared_fused=EP4_SHARED_PLANS.get(bucket, ()),
                shared_kernel_16ths=EP4_SHARED_KERNEL_16THS.get(bucket, 16),
            ),
        )
    # The 16384 bucket (link-bound) does not gain.
    return _unit_fresh(config, ep4 and bucket == 4096)


def _tune_v41_flash_ep2_small(config: MegaMoEConfig, bucket: int) -> MegaMoEConfig:
    """EP2 DeepSeek-V4.1-Flash small-input kernel (192 experts per rank), measured on gfx950 (MTPR 512; uniform, Zipf
    and hot-expert routing)."""
    # The EP4 tune and its launch protocol with 96 producer CTAs (the EP4 rule's 3 64-expert waves leave no
    # consumers).
    config = _tune_v41_flash_ep4_small(config, bucket)
    config = replace(config, stage1=replace(config.stage1, num_dispatch_cu=96))
    if bucket == 512:
        # Each of the 192 experts has about one m-tile, so no other tile rereads its weights: stream them.
        config = replace(
            config, fused_stage1=replace(config.fused_stage1, stream_w=True)
        )
    return config


# The EP2 large-input tune's first prefill bucket and merged return rows a (token, remote rank).
EP2_PREFILL_MIN_BUCKET = 4096
EP2_RET_MERGE_ROWS = 5
# In-kernel shared expert of the EP2 prefill buckets: units the front consumers, the producers and the plan-wait
# consumers each claim ahead of the first routed tile, then the mid mode and its units.
EP2_SHARED_PLANS = {
    4096: (1, 3, 4, 0, 0),
    8192: (2, 4, 5, 0, 0),
    16384: (4, 8, 10, 2, 4),
    32768: (8, 16, 20, 0, 0),
}


def _tune_v41_flash_ep2_large(config: MegaMoEConfig, bucket: int) -> MegaMoEConfig:
    """EP2 DeepSeek-V4.1-Flash large-input kernel (192 experts per rank), measured on gfx950 at 4096 .. 32768 rows a
    rank (uniform, hot-expert and zipf routing); it serves every large-input capacity (LARGE_M_MTPRS) unchanged, as
    the EP4 tune does.

    The EP4 tune with 96 producer CTAs (the EP4 rule's 3 64-expert waves are more than the CUs); its schedule knobs
    stay, as the uniform-routing alternatives lose under skewed routing.
    One link carries everything a rank exchanges, so the launch is link-bound from 4096 rows a rank: the prefill
    set starts at EP2_PREFILL_MIN_BUCKET (1.95 -> 1.38 ms at 4096 rows, uniform routing), and all of a token's
    remote routes go to the one peer, so EP2_RET_MERGE_ROWS of them return as one row (3 rows remove 52% of the
    return rows, 5 remove 67%: 5% at 8192 and 16384 rows; 6 measure as 5).
    The EP4 tune's two changes for 4096 / 8192 rows carry over to every prefill bucket: the skewed schedule from a
    largest expert of 1/32 of the m-tiles (recorded prefill routing cut to 4096 / 8192 rows: 5-8% for A8W4, 2-6% for
    A4W4, uniform routing unchanged; from 12288 rows a rank every launch is skewed by big_tokens already) and the
    shared expert of a shared_in call computed in the kernel (EP2_SHARED_PLANS: 4-6% of such a call at 4096 / 8192
    rows, 3-4% at 16384, 1-4% at 32768 for A8W4). From 8192 rows the GEMM2 CTAs leave GEMM1 earlier (early_p 5:
    2-4% for A8W4; the A4W4 tune keeps 7).
    """
    prefill = bucket >= EP2_PREFILL_MIN_BUCKET
    config = _tune_v41_flash_ep4_large(
        config, max(bucket, PREFILL_MIN_BUCKET) if prefill else bucket, ep4=False
    )
    config = replace(config, stage1=replace(config.stage1, num_dispatch_cu=96))
    if prefill:
        config = replace(
            config,
            fused_stage2=replace(
                config.fused_stage2,
                ret_merge=EP2_RET_MERGE_ROWS,
                early_p=(
                    5 if bucket >= PREFILL_MIN_BUCKET else config.fused_stage2.early_p
                ),
            ),
        )
        front, prod, plan, mid, mid_units = EP2_SHARED_PLANS[bucket]
        shared = (64, 256, 512, 119, front, 0, 95, prod, 119, plan, mid, mid_units, 0)
        config = replace(
            config,
            fused_stage1=replace(
                config.fused_stage1,
                skew_den=32,
                shared_fused=shared,
                shared_kernel_16ths=16,
            ),
        )
    return _unit_fresh(config, bucket in (4096, 16384))


def _tune_v41_flash_ep8_small(config: MegaMoEConfig, bucket: int) -> MegaMoEConfig:
    """EP8 DeepSeek-V4.1-Flash small-input kernel (48 experts per rank), measured on gfx950 (8 ranks; uniform,
    zipf and all-to-rank-0 routes).

    The EP4 tune (_tune_v41_flash_ep4_small) carries over, each of its parts included (with tok_done the
    small-input runtime keeps its own payload and combine buffers, as at EP4); the measurements are in the PR.
    """
    config = _tune_v41_flash_ep4_small(config, bucket)
    if bucket == 4:
        # The 1-token head schedule at 4 tokens too, whose grid is one CTA a CU as well.
        return replace(
            config,
            fused_stage1=replace(config.fused_stage1, head_uniform=True),
        )
    if bucket == 512:
        # Later early-GEMM2 exit than EP4: twice the rows an expert keep GEMM1 longer on the critical path.
        return replace(config, fused_stage2=replace(config.fused_stage2, early_p=12))
    return config


def _tune_ep8_h7168_large(config: MegaMoEConfig, expert_waves: int) -> MegaMoEConfig:
    """EP8 hidden-7168 large-input kernel: Kimi-K2.6 (top-8) and DeepSeek-V4-Pro (top-6) with 48 experts per rank,
    DeepSeek-R1 / V3 (top-8) with 32; EP8 Kimi-K3 (112 experts per rank, hidden 3584, top-16) builds on it too
    (_tune_kimi_k3_ep8_large).

    K2.6, R1 / V3 and V4-Pro A8W4 run it at every LARGE_M_MTPRS capacity. The knobs are the EP8 V4.1-Flash tune's
    plus 32-row GEMM1 short tails, the EP4 V4.1-Flash large-input xcd_n schedule (16-row GEMM1 tail folds; xcd_n with
    ordered_rows, which only gain together; early GEMM2 CTAs by XCD), the EP8 V4.1-Flash prefill set but its mixed
    GEMM2 units, and 128-row GEMM2 units only (unit128 1). Their claims walk m-tiles, so skip_pad's class bytes fit
    the top-8 routes (K2.6, R1 / V3) at MTPR 32768 too (not K3's top-16 ones: _tune_kimi_k3_ep8_large drops
    skip_pad there).
    """
    # comb_tok_wait lets a rank finish before its peers, so the runtime keeps its own payload arena.
    return replace(
        config,
        stage1=replace(config.stage1, num_dispatch_cu=48 * expert_waves),
        fused_stage1=replace(
            config.fused_stage1,
            merge_release=True,
            skip_payload_ready=True,
            dedup_rows=True,
            batch_rows=True,
            presend_experts=8,
            presend_rows=16384,
            parallel_plan=True,
            lean_plan=True,
            tag_counts=True,
            bucket_pairs=True,
            early_hist=True,
            payload_min_blocks=8,
            payload_small_blocks=12,
            payload_small_tokens=640,
            one_row_acquire=True,
            no_chunk_release=True,
            a_async_lds=True,
            ascale_packed=True,
            epi_evec=8,
            epi_lean=3,
            early_clear=True,
            peer_hoist=True,
            short_tail_rows=32,
            fold_tail=16,
            xcd_n=True,
            ordered_rows=True,
            skew_gate=True,
            big_tokens=3072,
            plan_spread=True,
            hist_wave_groups=True,
            a_look=True,
            final_a_align=True,
            srcmap_uniform=True,
            rows_batch=2,
            ascale_wide=True,
            claim_batch=True,
            w_early=2,
        ),
        fused_stage2=replace(
            config.fused_stage2,
            row_align=128,
            scale_stage=True,
            a_dma_uniform=True,
            skip_pad=True,
            epi_lean=True,
            ascale_lds=True,
            route_i8=True,
            comb_tok_wait=True,
            xcd_chunk=32,
            m_group=16,
            early_k=2,
            early_p=7,
            early_p_base=16,
            early_xcd=True,
            unit128=1,
            unit128_a_look=1,
        ),
    )


# Per-bucket small-input knobs of EP8 DeepSeek-V4.1-Flash (48 experts a rank) on top of _tune_v41_flash_ep8_small
# (A8W4): bucket -> group -> field -> value; the buckets not listed keep that tune. None of them changes what the
# ranks and launches exchange or what a tile computes (grid, producer CTAs, unit order), so the outputs are those of
# the tune without them, bit for bit (tests/test_mega_moe_v41_small_knobs.py keeps them to such knobs). Measured on
# gfx950, 8 ranks, with decode routes of a DeepSeek-V4.1-Flash DEP8 service and uniform / Zipf / hot-expert routes
# (CUDA-graph replays against the tune without the table in the same process): one CTA a CU at 8 and 16 tokens,
# where a launch has few m-tiles; en_order 7 from 16 tokens (an expert's m-tiles read each weight tile together);
# 32 producer CTAs at 32 tokens.
_V41_FLASH_EP8_SMALL_KNOBS = {
    8: {"stage1": {"grid_mult": 1}},
    16: {"stage1": {"grid_mult": 1}, "fused_stage1": {"en_order": 7}},
    32: {"stage1": {"num_dispatch_cu": 32}, "fused_stage1": {"en_order": 7}},
    64: {"fused_stage1": {"en_order": 7}},
    128: {"fused_stage1": {"en_order": 7}},
    256: {"fused_stage1": {"en_order": 7}},
}


# Per-bucket small-input knobs of EP4 DeepSeek-V4.1-Flash (96 experts a rank) on top of _tune_v41_flash_ep4_small
# (A8W4), in _fused_config's EP4 branch only: the EP8 and EP2 tunes start from _tune_v41_flash_ep4_small and keep
# their configs. At 24..191 rows a rank (DeepSeek-V4.1-Flash DEP4 decode) the tune's 224 producer CTAs hold the
# plan back: fewer producers, the head pointers in SGPRs and en_order 7. Bit for bit the outputs of the tune
# without them, as the EP8 table; measured on gfx950, 4 ranks, the same kinds of routes.
_V41_FLASH_EP4_SMALL_KNOBS = {
    32: {
        "stage1": {"num_dispatch_cu": 32},
        "fused_stage1": {"head_uniform": True, "en_order": 7},
    },
    64: {
        "stage1": {"num_dispatch_cu": 32},
        "fused_stage1": {"head_uniform": True, "en_order": 7},
    },
    128: {
        "stage1": {"num_dispatch_cu": 96},
        "fused_stage1": {"head_uniform": True, "en_order": 7},
    },
}


# The V4.1-Flash hot-expert knobs (with en_order 7) EP8 V4-Pro, Kimi-K2.6 A8W4 and R1 / V3 take at 256 and 512
# tokens.
_EP8_SMALL_HOT = {
    "fused_stage1": {"en_order": 7, "n_major": 2},
    "fused_stage2": {"comb_fp8_flat": True, "wide_fp8": True},
}
# Per-bucket small-input knobs of EP8 DeepSeek-V4-Pro A8W4 (48 experts a rank, top-6) on top of the EP8 V4.1-Flash
# tune (whose BF16 head rows change the outputs of zipf and hot-expert routes from 64 tokens: fewer FP8 rounding
# steps): bucket -> group -> field -> value. en_order 7 from 16 tokens (an expert's m-tiles read
# each weight tile together); GEMM2 work stealing (g2_steal) at 1, 4, 32 and 512 tokens, so an XCD with more GEMM2
# units than CTAs does not run them in a second round; at 512 tokens also g1_pair over n_major halves, which needs
# early GEMM2 CTAs (early_k 2 / early_p 12).
_V4_PRO_EP8_SMALL_KNOBS = {
    1: {"fused_stage1": {"g2_steal": True}},
    4: {"stage1": {"num_dispatch_cu": 96}, "fused_stage1": {"g2_steal": True}},
    **{bucket: {"fused_stage1": {"en_order": 7}} for bucket in (16, 64, 128)},
    32: {"fused_stage1": {"en_order": 7, "g2_steal": True}},
    256: _EP8_SMALL_HOT,
    512: {
        "fused_stage1": {
            **_EP8_SMALL_HOT["fused_stage1"],
            "g1_pair": True,
            "n_major_halves": True,
            "g2_steal": True,
        },
        "fused_stage2": {
            **_EP8_SMALL_HOT["fused_stage2"],
            "comb_hot_reducers": 512,
            "early_k": 2,
            "early_p": 12,
        },
    },
}


# Per-bucket small-input knobs of EP8 Kimi-K2.6 A8W4 (48 experts a rank, top-8) on top of the EP8 V4.1-Flash tune it
# takes (_tune_v41_flash_ep8_small, without that layout's table): bucket -> group -> field -> value. Every knob is
# rank-local (unit order, store and reducer schedule, early GEMM2 exit), so the outputs are those of the tune without
# the table, bit for bit, and ranks of a launch may pick different buckets. 512 tokens run no early GEMM2 CTAs
# (V4-Pro's 512 bucket keeps them for g1_pair).
_K26_EP8_SMALL_KNOBS = {
    **{bucket: {"fused_stage1": {"en_order": 7}} for bucket in (16, 32, 64, 128)},
    256: _EP8_SMALL_HOT,
    512: {
        "fused_stage1": _EP8_SMALL_HOT["fused_stage1"],
        "fused_stage2": {
            **_EP8_SMALL_HOT["fused_stage2"],
            "comb_hot_reducers": 512,
            "early_k": 0,
            "early_p": 8,
        },
    },
}


def _with_bucket_knobs(config: MegaMoEConfig, knobs: dict | None) -> MegaMoEConfig:
    """``config`` with one bucket's entry of a per-bucket knob table (group -> field -> value)."""
    if not knobs:
        return config
    stage1 = replace(config.stage1, **knobs.get("stage1", {}))
    return replace(
        config,
        stage1=stage1,
        stage2=replace(
            config.stage2, block_m=stage1.sort_block_m, **knobs.get("stage2", {})
        ),
        fused_stage1=replace(config.fused_stage1, **knobs.get("fused_stage1", {})),
        fused_stage2=replace(config.fused_stage2, **knobs.get("fused_stage2", {})),
    )


def _tune_v41_flash_ep8_draft_small(
    config: MegaMoEConfig, bucket: int
) -> MegaMoEConfig:
    """EP8 DeepSeek-V4.1-Flash DSpark draft MoE (16 experts a rank, topk 3), small-input kernel.

    The 48-expert EP8 tune (_tune_v41_flash_ep8_small, without its per-bucket table) with a BF16 GEMM2 return on
    every rank (bf16_rows_always, BF16_RETURN_LAYOUTS), as the layout's staged route. The activations (MXFP8),
    weights (FP4) and BF16 return are the staged route's; only the route and its schedule change.

    The 1024 bucket (the 1024-token runtime, SMALL_M_LAYOUT_MAX_MTPR) takes the 512 bucket's knobs (its early GEMM2
    claim); its stage geometry (_small_m_stage1 / _small_m_stage2) is the 512 bucket's already.
    """
    config = _tune_v41_flash_ep8_small(config, min(bucket, SMALL_M_MAX_MTPR))
    return replace(
        config, fused_stage1=replace(config.fused_stage1, bf16_rows_always=True)
    )


# Token bucket from which the V4.1-Flash EP8 large-input tunes take their prefill knobs.
EP8_PREFILL_MIN_BUCKET = 2048
# shared_in at EP8: units a front consumer / producer / plan-wait consumer claims of the wide in-kernel shared expert.
_EP8_SHARED_UNITS = {2048: (1, 1, 2), 4096: (1, 2, 3), 8192: (2, 3, 4)}


def _ep8_shared_fused(bucket: int, buckets: tuple) -> tuple:
    """The EP8 prefill shared_fused plan of a token bucket in ``buckets`` (() elsewhere: the dense launches): 64-row
    m-tiles in units of 256 activation / 512 hidden columns, claimed ahead of the first routed GEMM1 tile by the 96
    consumers that are not ordered senders and the 95 producers. From 16384 tokens, and for A4W4 outside 4096, the
    dense launches ahead of the kernel are faster (measured)."""
    if bucket not in buckets:
        return ()
    front, prod, plan = _EP8_SHARED_UNITS[bucket]
    return (64, 256, 512, 96, front, 0, 95, prod, 96, plan, 0, 0, 0)


def _tune_v41_flash_ep8_large(config: MegaMoEConfig, bucket: int) -> MegaMoEConfig:
    """EP8 DeepSeek-V4.1-Flash large-input kernel (48 experts per rank), measured on gfx950 at MTPR 16384 (8 ranks;
    uniform, hot-expert and zipf routes). It serves every large-input capacity (LARGE_M_MTPRS) unchanged.

    The EP4 schedule (_tune_v41_flash_ep4_large: xcd_n, ordered_rows, skew_gate, early_p 7) with cached W1 and GEMM2
    claim groups of 16 at every bucket, and without the per-token combine wait; the measurements are in the PR.
    From EP8_PREFILL_MIN_BUCKET tokens the EP4 prefill knobs that are not about link bytes: 128-row GEMM2 units, the
    plan's tile loop spread over the wave and the GEMM1 claim / prologue set. Seven links a rank leave the launch
    GEMM-bound, so merged return rows (ret_merge) and fewer ordered senders lose here.
    """
    config = _tune_v41_flash_ep4_large_base(config)
    # big_tokens 3072: twice EP4's rows an expert, so uniform routing gains from 4096 tokens a rank (it loses below).
    # early_p_base 16: a launch the gate leaves on the base schedule keeps every CTA in GEMM1 to its end.
    # comb_tok_wait off: a runtime whose ranks can end apart keeps its own route-major payload (GiBs per GPU).
    config = replace(
        config,
        stage1=replace(config.stage1, b_nt=0),
        fused_stage1=replace(
            config.fused_stage1,
            xcd_n=True,
            ordered_rows=True,
            skew_gate=True,
            big_tokens=3072,
        ),
        fused_stage2=replace(
            config.fused_stage2,
            m_group=16,
            early_p=7,
            early_p_base=16,
            early_p_mid=0,
            comb_tok_wait=False,
        ),
    )
    if bucket >= EP8_PREFILL_MIN_BUCKET:
        config = replace(
            config,
            fused_stage1=replace(
                config.fused_stage1,
                plan_spread=True,
                a_look=True,
                final_a_align=True,
                srcmap_uniform=True,
                rows_batch=2,
                ascale_wide=True,
                claim_batch=True,
                w_early=2,
                trim_groups=True,
            ),
            fused_stage2=replace(config.fused_stage2, unit128=2, unit128_a_look=1),
        )
    config = replace(
        config,
        fused_stage1=replace(
            config.fused_stage1,
            shared_fused=_ep8_shared_fused(bucket, (2048, 4096, 8192)),
            # At 8192 the kernel computes 4/16 of the rows' shared expert, the dense launches the rest (1%).
            shared_kernel_16ths=4 if bucket == 8192 else 16,
        ),
    )
    config = _unit_fresh(config, bucket <= 1024 or bucket in (4096, 16384))
    # Decode rows only.
    return _epi_tight(config, bucket <= 1024)


def _tune_v41_flash_ep8_a4w4_small(config: MegaMoEConfig, bucket: int) -> MegaMoEConfig:
    """A4W4 EP8 DeepSeek-V4.1-Flash small-input kernel: the A8W4 tune (_tune_v41_flash_ep8_small), measured on gfx950
    (8 ranks, MTPR 16384 routes suite, uniform, zipf 1.0 and all-to-rank-0 routing; the 512 bucket also on recorded
    decode routing at 384 rows a rank, the 256 bucket on hot-expert routing at 256..376 rows).
    """
    if bucket == 1:
        # Cached W1 (b_nt 0) instead of the EP4 1-token tune's streamed W1.
        return replace(config, stage1=replace(config.stage1, b_nt=0))
    if bucket in (256, 512):
        # Run-time per rank, so a launch without a hot expert keeps the m-tile schedule.
        # A rank with a hot expert (dozens of m-tiles) runs its units column by column, so the expert's tiles read
        # each weight stripe from L2; the FP8 rows such ranks send leave two a store and their combine loads every
        # route at once. The 512 bucket (it has the early GEMM2 claim word) also runs two tiles of a GEMM1 column
        # as one unit and the columns over two halves of a slice, so GEMM2 does not wait for the last column.
        pair = bucket == 512
        # shared_in at the 512 bucket: 128 producers (one round still sends 512 tokens) instead of 224, on the CUs
        # of four XCDs, leave 127 CUs of the other XCDs for the shared GEMM1 units, whose 128-row m-tiles pass the
        # shared weights 3 times at 384 rows, not 6.
        # A rank with a hot expert reduces on its whole grid: it ends the launch, and its FP8 combine is the longest.
        # At the 512 bucket every rank does, and the last workgroup publishes its flag before it zeroes the counters.
        return replace(
            config,
            fused_stage1=replace(
                config.fused_stage1,
                n_major=2,
                g1_pair=pair,
                g1_pair_first=pair,
                n_major_halves=pair,
                sh_slice_w=60 if pair else 0,
                shared_dispatch_cu=128 if pair else 0,
                shared_dispatch_xcd=pair,
                shared_tile=(128, 64, 128) if pair else (),
            ),
            fused_stage2=replace(
                config.fused_stage2,
                comb_fp8_flat=True,
                wide_fp8=True,
                comb_hot_reducers=512 if pair else 0,
                comb_reducers=512 if pair else 0,
                comb_flag_first=pair,
            ),
        )
    return config


def _tune_v41_flash_ep8_small_512(
    config: MegaMoEConfig, bucket: int, quant: str
) -> MegaMoEConfig:
    """512-token small-input runtime (A8W4 and A4W4) shared by EP8 V4.1-Flash, EP8 Kimi-K3, and D=4608 EP8 /
    EP4. Every bucket (one launch protocol): a route takes its slot from its own rank's counter (with a hot expert
    every rank's routes otherwise queue on that expert's one counter), before the token's rows are sent; the slots
    are then grouped by source rank, so each pass of the GEMM2 row stores takes rows a stride apart. The 256 / 512
    buckets: the leaner GEMM1 epilogue and FP8 row scatter (same output bits; the A4W4 256 bucket sets bit 4 of
    epi_tight, which clears G1_TIGHT outside v41_shared kernels while keeping wide_tight), GEMM1 output through the
    cache, and for A8W4 the 512-reducer combine knobs.
    """
    config = replace(
        config,
        fused_stage1=replace(
            config.fused_stage1, local_counts=True, prod_cnt_first=True
        ),
        fused_stage2=replace(config.fused_stage2, g2_spread=True),
    )
    if bucket not in (256, 512):
        return config
    if quant == "a8w4":
        config = replace(
            config,
            fused_stage2=replace(
                config.fused_stage2, comb_reducers=512, comb_flag_first=True
            ),
        )
    return replace(
        config,
        fused_stage1=replace(
            config.fused_stage1,
            epi_tight=27 if (bucket, quant) == (256, "a4w4") else 11,
            g1_cache_follow=True,
        ),
    )


def _tune_v41_flash_ep8_a8w4_small(config: MegaMoEConfig, bucket: int) -> MegaMoEConfig:
    """A8W4 EP8 DeepSeek-V4.1-Flash small-input kernel on top of _tune_v41_flash_ep8_small: the 512 bucket takes the
    A4W4 512 bucket's decode knobs (_tune_v41_flash_ep8_a4w4_small) except the pair unit, measured on gfx950 on
    recorded decode routing and uniform routing at 384 rows a rank."""
    if bucket != 512:
        return config
    return replace(
        config,
        fused_stage1=replace(
            config.fused_stage1,
            n_major=2,
            n_major_halves=True,
            # The FP8 pair unit, in the kernel with the shared expert only.
            g1_pair=2,
            g1_pair_first=True,
            sh_slice_w=60,
            # An FP8 row is twice the bytes: 5 XCDs of producers (the shared GEMM1 units keep 3).
            shared_dispatch_cu=160,
            shared_dispatch_xcd=True,
            shared_tile=(128, 64, 128),
        ),
        fused_stage2=replace(
            config.fused_stage2,
            comb_fp8_flat=True,
            wide_fp8=True,
            comb_hot_reducers=512,
        ),
    )


def _tune_v41_flash_ep8_small_256_of_512(
    config: MegaMoEConfig, config_512: MegaMoEConfig, quant: str
) -> MegaMoEConfig:
    """EP8 DeepSeek-V4.1-Flash, the 256 token bucket of the 512-token runtime: 257..383 rows a rank pick it (the
    nearest bucket) and run the 512-token kernel geometry. Measured on gfx950 at 320 and 376 rows a rank (uniform
    routing, three hot experts on three ranks and on one rank).

    A8W4: the 512 bucket's config with the 256 bucket's own unit order (en_order, _V41_FLASH_EP8_SMALL_KNOBS), which
    the ranks without a hot expert run; the others run n_major. A4W4: the 512 bucket's shared_in knobs (its
    producers on four XCDs and the 128-row shared tile) and combine knobs (every rank reduces on its whole grid,
    the flag before the counter reset) only; its pair unit, column halves and early GEMM2 lose without shared_in on
    uniform routing and on hot experts spread over the ranks.
    """
    if quant != "a4w4":
        return replace(
            config_512,
            fused_stage1=replace(
                config_512.fused_stage1,
                en_order=config.fused_stage1.en_order,
                # The pair unit loses at 320 / 376 rows when every rank has a hot expert.
                g1_pair=False,
                g1_pair_first=False,
                sh_slice_w=0,
            ),
        )
    shared = config_512.fused_stage1
    return replace(
        config,
        fused_stage1=replace(
            config.fused_stage1,
            shared_dispatch_cu=shared.shared_dispatch_cu,
            shared_dispatch_xcd=shared.shared_dispatch_xcd,
            shared_tile=shared.shared_tile,
        ),
        fused_stage2=replace(
            config.fused_stage2,
            comb_reducers=config_512.fused_stage2.comb_reducers,
            comb_flag_first=config_512.fused_stage2.comb_flag_first,
        ),
    )


def _ep8_decode_senders(mtpr: int, senders: int) -> int:
    """Ordered senders of a decode capacity: a sender resolves 512 of its 8 * mtpr (token, destination) items; from
    8192 tokens it would take every consumer, so the rows go by the plain presend (0).
    """
    need = mtpr // 64
    return max(senders, need) if need <= 64 else 0


def _tune_v41_flash_ep8_a4w4_large(
    config: MegaMoEConfig, bucket: int, mtpr: int
) -> MegaMoEConfig:
    """A4W4 EP8 DeepSeek-V4.1-Flash large-input kernel: the A8W4 tune (_tune_v41_flash_ep8_large) per EP-wide
    max_tokens bucket, measured on gfx950 (8 ranks, MTPR 16384 routes suite, uniform, zipf 1.0 and all-to-rank-0
    routing; the 512 and 1024 buckets at MTPR 1024, 512..1024 rows a rank, uniform, hot-expert and zipf routing).
    """
    if bucket >= EP8_PREFILL_MIN_BUCKET:
        # Fewer payload producers per destination (4, not 8) from 2048 rows; the histogram takes one RMW a wave and
        # expert (a hot expert's counter held the launch gate) and the early workgroups leave GEMM1 after 5/16 of it.
        return replace(
            config,
            fused_stage1=replace(
                config.fused_stage1,
                payload_min_blocks=4,
                hist_wave_groups=True,
                shared_fused=_ep8_shared_fused(bucket, (4096,)),
                shared_kernel_16ths=16,
            ),
            fused_stage2=replace(config.fused_stage2, early_p=5),
        )
    # Up to 1024 rows an expert has about one m-tile, so every W1 stripe is read from DRAM once: streamed W1
    # (b_nt 3), and the plan's tile loop spread over the wave (a hot expert's tiles no longer hold every rank's GEMM1).
    # A hot expert's full tiles keep cached W1 (multi_tile_cached_w), and a rank's few thousand dedup rows all go by
    # the presend before the plan (presend_all_tokens): the 63 ordered senders needed until 100 us of a 350 us launch.
    config = replace(
        config,
        stage1=replace(config.stage1, b_nt=3),
        fused_stage1=replace(
            config.fused_stage1,
            plan_spread=True,
            multi_tile_cached_w=True,
            presend_all_tokens=1024,
            # A GEMM1 unit's claim and prologue without serial load round trips (15.5 us outside its K-loop, from
            # 19.1), and a tile whose rows end in its 5th..7th row group skips the padding groups' MFMAs.
            a_look=True,
            final_a_align=True,
            srcmap_uniform=True,
            rows_batch=2,
            ascale_wide=True,
            claim_batch=True,
            w_early=2,
            trim_groups=True,
        ),
        fused_stage2=replace(config.fused_stage2, meta_batch=True),
    )
    # The smallest capacity alone starts the combine per token (a knob of the runtime) and launches without the
    # handshake and the count round, which the count-in-LDS launch gate needs. Every capacity: two waves share a
    # token's reduce and the payload task rounds follow the largest count.
    free = mtpr <= 1024
    senders = _ep8_decode_senders(mtpr, 40)
    config = replace(
        config,
        fused_stage1=replace(
            config.fused_stage1,
            free_launch=free,
            early_counts=free,
            exact_chunks=True,
            # A skewed rank's rows are sent ahead of the plan by the last 40 consumers in the destinations' expert order (8
            # classes, two rows at a time); the other consumers reach GEMM1 with the plan.
            presend_order=(senders, 2, 8) if senders else (),
            # shared_in: 128-row m-tiles, a workgroup a unit of 128 activation / 256 hidden columns. The consumers
            # that are not ordered senders take a GEMM1 unit each before the launch gate and one more before the
            # plan wait; on a launch with ordered sends they skip the second and the units left run after the
            # routed GEMM2, and each token combines once its own shared m-tile is done.
            shared_fused=(
                128,
                128,
                256,
                159 - senders if free else 159,
                1,
                0,
                0,
                0,
                159,
                1,
                4 if free else 0,
                1 if free else 0,
                0,
            ),
            shared_fused_skew=(0, 0) if free else (),
            shared_comb_tile=free,
            # shared_in: a launch of up to 768 rows (six shared m-tiles, which the consumers ahead of the gate
            # cover) takes the ordered senders whatever its routing; the plan's schedule keeps its own threshold.
            order_tokens_sh=1 if free else 0,
            order_tokens_max=768 if free else 0,
            unit_fresh=True,
            claim_under=1,
            fast_gate=free,
        ),
        # Recorded decode routing (a few experts with dozens of full m-tiles on one rank): a rank whose plan takes
        # the skewed schedule runs those m-tiles as 128-row GEMM2 units (half the claims, closes and store drains
        # per row), and its early workgroups leave GEMM1 for GEMM2 after 5/16 of it. Other ranks keep the 64-row
        # walk.
        fused_stage2=replace(
            config.fused_stage2,
            comb_tok_wait=free,
            # Four waves a token on the per-token combine: a token's reduce is one load round.
            comb_split=4 if free else 2,
            unit128=2,
            unit128_a_look=1,
            unit128_gate=True,
            # FP4 GEMM1 units are short: at the decode capacity the early workgroups leave GEMM1 after 4/16 of it,
            # also on a launch the gate leaves on the base schedule (measured on recorded DEP8 decode routing, R=8,
            # shared_in: 372.4 -> 365.8 us a layer at 1008 rows a rank, -1.8%; -1.9% at 720, -0.9% at 780 uniform).
            early_p=4 if free else 5,
            early_p_base=4 if free else config.fused_stage2.early_p_base,
            unit_fresh=True,
        ),
    )
    return config


def _tune_v41_flash_ep8_a8w4_large(
    config: MegaMoEConfig, bucket: int, mtpr: int
) -> MegaMoEConfig:
    """A8W4 EP8 DeepSeek-V4.1-Flash large-input kernel on top of _tune_v41_flash_ep8_large: the smallest capacity
    takes the A4W4 decode tune of its buckets (_tune_v41_flash_ep8_a4w4_large, its in-kernel shared expert
    included), measured on gfx950 on recorded decode routing and uniform routing at 630 and 720 rows a rank.
    """
    if bucket >= EP8_PREFILL_MIN_BUCKET:
        return config
    # The A4W4 decode capacity's early_p_base is not measured with A8W4: keep the A8W4 base schedule's.
    early_p_base = config.fused_stage2.early_p_base
    config = _tune_v41_flash_ep8_a4w4_large(config, bucket, mtpr)
    senders = _ep8_decode_senders(mtpr, 48)
    # FP8 A operands take twice the registers: the GEMM1 epilogue's staging addresses stay out of the spill slots
    # (epi_lean), and thread 0 also reads the next tile's kind ahead of the epilogue's barrier. An FP8 row is twice
    # the bytes: 48 ordered senders, one row at a time.
    return replace(
        config,
        fused_stage1=replace(
            config.fused_stage1,
            epi_lean=27,
            claim_under=2,
            presend_order=(senders, 1, 8) if senders else (),
            # The workgroups that stay in GEMM1 take a unit between their routed GEMM1 and GEMM2 only on a rank
            # whose plan kept the base schedule.
            shared_fused=(
                128,
                128,
                256,
                159 - senders if mtpr <= 1024 else 159,
                1,
                0,
                20,
                1,
                159,
                1,
                3 if mtpr <= 1024 else 0,
                1 if mtpr <= 1024 else 0,
                0,
            ),
            shared_fused_skew=(0, 0) if mtpr <= 1024 else (),
        ),
        fused_stage2=replace(config.fused_stage2, early_p=5, early_p_base=early_p_base),
    )


def _tune_v41_flash_ep4_a4w4_small(config: MegaMoEConfig, bucket: int) -> MegaMoEConfig:
    """A4W4 EP4 DeepSeek-V4.1-Flash small-input kernel: the A8W4 tune (_tune_v41_flash_ep4_small) with a change at
    512 tokens, measured on gfx950 (4 ranks, routes suite, MTPR 16384)."""
    if bucket == 512:
        # Streamed weights (an expert has about one m-tile) and later early-GEMM2 exit: 436 -> 412 us.
        return replace(
            config,
            fused_stage1=replace(config.fused_stage1, stream_w=True),
            fused_stage2=replace(config.fused_stage2, early_p=6),
        )
    return config


def _tune_v41_flash_ep4_a4w4_large(config: MegaMoEConfig, bucket: int) -> MegaMoEConfig:
    """A4W4 EP4 DeepSeek-V4.1-Flash large-input kernel: the A8W4 tune (_tune_v41_flash_ep4_large) with changes from
    4096 tokens, measured on gfx950 (4 ranks, routes suite, MTPR 16384)."""
    if bucket >= 4096:
        # GEMM-bound launches: cached W1 (the m-tiles of an expert reread its slab from L2), fewer producer CTAs
        # and an earlier GEMM2 start: 4-5% at 4096..16384. The in-kernel shared expert with this tune's plan (from
        # 8192 rows the dense launches are as fast or faster).
        return replace(
            config,
            stage1=replace(config.stage1, b_nt=0, num_dispatch_cu=64),
            fused_stage1=replace(
                config.fused_stage1,
                shared_fused=EP4_A4W4_SHARED_PLANS.get(bucket, ()),
                shared_kernel_16ths=16,
            ),
            fused_stage2=replace(
                config.fused_stage2,
                early_p=5 if config.fused_stage1.ordered_rows else 2,
                early_p_base=2,
            ),
        )
    return config


def _tune_v41_flash_ep2_a4w4_small(config: MegaMoEConfig, bucket: int) -> MegaMoEConfig:
    """A4W4 EP2 DeepSeek-V4.1-Flash small-input kernel: the A8W4 tune (_tune_v41_flash_ep2_small) with the changes
    measured for A4W4 on gfx950 (routes suite, MTPR 512). Launch protocol knobs unchanged.
    """
    if bucket == 1:
        # Cached W1 (b_nt 0): 41.4 -> 39.6 us.
        return replace(config, stage1=replace(config.stage1, b_nt=0))
    return config


def _tune_v41_flash_ep2_a4w4_large(config: MegaMoEConfig, bucket: int) -> MegaMoEConfig:
    """A4W4 EP2 DeepSeek-V4.1-Flash large-input kernel: the A8W4 tune (_tune_v41_flash_ep2_large) with the changes
    measured for A4W4 on gfx950 (routes suite, MTPR 16384, max_tokens 513..16384; e2e at 32768).
    """
    # The presend covers twice the local experts (16): 6.45 -> 6.19 ms at 16384 tokens, neutral below. The A8W4
    # tune's earlier GEMM2 start (early_p 5) measured within noise for A4W4, and at 32768 rows its in-kernel shared
    # expert cost a shared_in call 0.3-2.4% with every plan tried: the dense launches stay there.
    config = replace(
        config,
        fused_stage1=replace(config.fused_stage1, presend_experts=16),
        fused_stage2=replace(config.fused_stage2, early_p=7),
    )
    if bucket == 32768:
        config = replace(
            config, fused_stage1=replace(config.fused_stage1, shared_fused=())
        )
    if bucket == 16384:
        # The kernel computes 6/16 of a shared_in call's rows, the dense launches the rest: 0-2% of such a call
        # (uniform routing lost 1-2% to the dense launches with every row in the kernel).
        config = replace(
            config, fused_stage1=replace(config.fused_stage1, shared_kernel_16ths=6)
        )
    return config


def _tune_a4w4_small(
    config: MegaMoEConfig, layout: tuple[int, int, int, int], bucket: int
) -> MegaMoEConfig:
    """A4W4 small-input kernel of a fused layout (world_size, experts_per_rank, model_dim, inter_dim): the layout's
    A8W4 tune unless measured otherwise.

    The ranks of a launch may pick different buckets, so a change here keeps the launch protocol knobs (direct_done,
    tok_counters, bf16_head_tokens) the same for every bucket of a layout.
    """
    if layout == V41_FLASH_EP4_LAYOUT:
        return _tune_v41_flash_ep4_a4w4_small(config, bucket)
    if layout == V41_FLASH_EP2_LAYOUT:
        return _tune_v41_flash_ep2_a4w4_small(config, bucket)
    if layout == V4_PRO_EP8_LAYOUT:
        return _tune_a4w4_v4_pro_small(config, bucket)
    if layout == V41_FLASH_EP8_LAYOUT:
        return _tune_v41_flash_ep8_a4w4_small(config, bucket)
    if layout == M31_EP8_LAYOUT:
        return _with_bucket_knobs(config, _M31_EP8_A4W4_SMALL_KNOBS.get(bucket))
    return config


def _tune_a4w4_v4_pro_small(config: MegaMoEConfig, bucket: int) -> MegaMoEConfig:
    """A4W4 small-input kernel of EP8 DeepSeek-V4-Pro, measured on gfx950 (8 ranks, MTPR 512, routes suite)."""
    # The EP8 V4.1-Flash tune (same rank / expert geometry) with its launch protocol.
    config = _tune_v41_flash_ep8_small(config, bucket)
    if bucket == 1:
        # Cached W1 (measured +2-3%).
        config = replace(config, stage1=replace(config.stage1, b_nt=0))
    return config


def _tune_a4w4_large(
    config: MegaMoEConfig, layout: tuple[int, int, int, int], bucket: int, mtpr: int
) -> MegaMoEConfig:
    """A4W4 large-input kernel of a fused layout: the layout's A8W4 tune unless measured otherwise.

    ``bucket`` is the token bucket of the call's EP-wide max_tokens (the same on every rank; the instance
    capacity for a call without it), so a tune may change the launch geometry per bucket. The knobs that size
    the runtime's buffers or set what its routes share (large_m_runtime_knobs) stay the same for every bucket
    of a layout.
    """
    if layout == V41_FLASH_EP4_LAYOUT:
        return _tune_v41_flash_ep4_a4w4_large(config, bucket)
    if layout == V41_FLASH_EP2_LAYOUT:
        return _tune_v41_flash_ep2_a4w4_large(config, bucket)
    if layout == V4_PRO_EP8_LAYOUT:
        return _tune_v4_pro_large(config, bucket)
    if layout == K3_EP8_LAYOUT:
        # The K-half-major GEMM1 pipe (outputs unchanged bit for bit).
        return replace(
            config, fused_stage1=replace(config.fused_stage1, khalf_pipe=True)
        )
    if layout == V41_FLASH_EP8_LAYOUT:
        return _tune_v41_flash_ep8_a4w4_large(config, bucket, mtpr)
    if layout in (MUSE_SPARK_EP8_LAYOUT, MUSE_SPARK_EP4_LAYOUT):
        return _tune_muse_spark_large(config, bucket)
    return config


def _with_v4_pro_a8w4_gemm_pipe(config: MegaMoEConfig) -> MegaMoEConfig:
    """EP8 DeepSeek-V4-Pro A8W4 large-input knobs on top of _tune_ep8_h7168_large (outputs unchanged bit for bit)."""
    return replace(
        config,
        fused_stage1=replace(
            config.fused_stage1, khalf_pipe=True, xcd_n2=True, claim_pre=True
        ),
        fused_stage2=replace(config.fused_stage2, unit128_pre=True),
    )


def _tune_muse_spark_large(config: MegaMoEConfig, bucket: int) -> MegaMoEConfig:
    """A4W4 EP8 / EP4 Muse Spark: V4-Pro's large-input knobs without the per-token combine wait, plus the
    GEMM1 fold_tail V4-Pro's hidden 7168 cannot fit in LDS.
    xcd_n stays off: it needs 8..15 GEMM1 n-tiles and GEMM2 n-blocks, and Muse has 16 of each.
    EP4 takes the EP8 knobs; of them, only the GEMM1 fold_tail was measured at EP4.
    """
    # Measured (norm instance): GEMM1 fold_tail gains 2-9% (8 and 4 ranks); GEMM2 fold_tail does not fit the LDS.
    config = _tune_v4_pro_large(config, bucket)
    return replace(
        config,
        fused_stage1=replace(config.fused_stage1, fold_tail=16, mid_tail_rows=64),
        fused_stage2=replace(config.fused_stage2, comb_tok_wait=False),
    )


def _tune_v4_pro_large(config: MegaMoEConfig, bucket: int) -> MegaMoEConfig:
    """EP8 DeepSeek-V4-Pro large-input kernel, measured for A4W4 on gfx950 (8 ranks, MTPR 16384, routes suite). A8W4
    takes _tune_ep8_h7168_large."""
    # The EP4 V4.1-Flash knob set without GEMM1 fold_tail (with mid_tail_rows; A8W4 takes it with the xcd_n schedule)
    # and what V4-Pro's dims cannot take: GEMM2 fold_tail (with nt_single, early_p_mid) and ascale_lds need
    # A-scale LDS rounds a 3072 inter dim does not give. Cached W1 (b_nt 0): each expert's m-tiles reread its slab.
    config = _tune_v41_flash_ep4_large_base(config)
    config = replace(
        config,
        stage1=replace(config.stage1, b_nt=0),
        fused_stage1=replace(config.fused_stage1, fold_tail=0, mid_tail_rows=0),
        fused_stage2=replace(
            config.fused_stage2,
            fold_tail=0,
            nt_single=False,
            ascale_lds=False,
            early_p_mid=0,
        ),
    )
    # Measured (A4W4, routes suite): 4 payload producers a destination at least, and GEMM2 CTAs leaving GEMM1
    # after 2/16 of its work from 8192 rows, gain 1-3% at 8192 / 16384 rows and match 8 / 4 elsewhere.
    config = replace(
        config, fused_stage1=replace(config.fused_stage1, payload_min_blocks=4)
    )
    if bucket >= 8192:
        config = replace(config, fused_stage2=replace(config.fused_stage2, early_p=2))
    return config


# skip_pad's claim bytes must fit the A-scale LDS; top-8 layouts overflow it above these MTPRs.
_SKIP_PAD_MAX_MTPR = {MUSE_SPARK_EP8_LAYOUT: 16384}


def _fit_skip_pad(config: MegaMoEConfig, layout, mtpr: int) -> MegaMoEConfig:
    """``config`` without skip_pad above its layout's _SKIP_PAD_MAX_MTPR."""
    if mtpr <= _SKIP_PAD_MAX_MTPR.get(layout, mtpr):
        return config
    return replace(config, fused_stage2=replace(config.fused_stage2, skip_pad=False))


def _tune_m31_ep4_small(config: MegaMoEConfig, bucket: int) -> MegaMoEConfig:
    """EP4 MiniMax-M3.1 small-input kernel (32 experts per rank, top-4), measured on gfx950 with captured routing:
    the EP4 DeepSeek-V4.1-Flash tune (_tune_v41_flash_ep4_small), both quants, with a BF16 combine wire at any
    row count (the M3.1 numerics). Other buckets than 128 keep that tune unmeasured on M3.1.
    """
    config = _tune_v41_flash_ep4_small(config, bucket)
    config = replace(
        config, fused_stage1=replace(config.fused_stage1, bf16_rows_always=True)
    )
    if bucket == 128:
        # The decode points (96-152 rows a rank): cached W1, and GEMM2 CTAs leaving GEMM1 after 2/16 of its work
        # so the GEMM2 scatter overlaps it: 1-8% at the c140 / c150 points.
        config = replace(
            config,
            stage1=replace(config.stage1, b_nt=0),
            fused_stage2=replace(config.fused_stage2, early_k=2, early_p=2),
        )
    return config


def _tune_m31_ep8_small(config: MegaMoEConfig, bucket: int) -> MegaMoEConfig:
    """EP8 MiniMax-M3.1 small-input kernel (16 experts per rank, top-4): the EP8 DeepSeek-V4.1-Flash tune
    (_tune_v41_flash_ep8_small) with a BF16 combine wire at any row count, as the EP4 layout takes the EP4 one.
    """
    config = _tune_v41_flash_ep8_small(config, bucket)
    return replace(
        config, fused_stage1=replace(config.fused_stage1, bf16_rows_always=True)
    )


# The shared expert's producers on whole XCDs (the shared GEMM1 units run on the other XCDs' CUs from the kernel's
# entry) and its 128-row m-tiles.
_M31_SH_XCD = {
    "shared_dispatch_cu": 160,
    "shared_dispatch_xcd": True,
    "shared_tile": (128, 64, 128),
}
_M31_RING = (2, 4, 2, 4)
_M31_SH_FIRST = {"head_uniform": True, "sh_g2_pre": True}
# Per-bucket small-input knobs of MiniMax-M3.1 A8W4 on top of _tune_m31_ep4_small / _tune_m31_ep8_small, with the
# arrive dispatch on every bucket (_tune_m31_a8w4_small). Rank-local knobs only (who runs a unit and in which order,
# the bodies' heights, rings and weight cache policy, the combine's flag order, a 1-token rank's combine wait): none
# changes a product or a row's K order.
# The 1-token bucket is also that of a rank without rows (fewer requests than ranks): its combine waits for the
# flags, not the per-token counters, and its GEMM2 epilogue keeps the LDS round trip. EP8 runs it two CTAs a CU too,
# the second taking units only past 32 of its XCD (pair_gate). Measured on gfx950 on top of the tables without
# them (in-kernel SwiGLU-OAI shared expert, 8 rows a request, 1 .. 256 requests): EP8 1.03-1.05x at 1 request and
# 1.13x at 4 uniform requests, the other points of both layouts within 2%. The 8-row bucket (1 .. 4 requests at EP4,
# 1 .. 8 at EP8) dispatches from 192 CUs at EP4 and shards the shared expert there, lets GEMM1 follow the cached
# weights at both, and runs EP8's routed units on the ring without the shared-first head: 1.0-1.15x at EP4 and
# 1.0-1.09x at EP8 over the entries before, each point at most 0.2% slower.
_M31_A8W4_SMALL_KNOBS = {
    M31_EP4_LAYOUT: {
        # 1 token and idle ranks: two CTAs a CU, the second one idle on a launch of few units.
        1: {
            "stage1": {"grid_mult": 2, "waves_per_eu_hint": 2, "num_dispatch_cu": 32},
            "fused_stage1": {"pair_gate": 28, "tok_done": False, "g2_epi_lean": 0},
            "fused_stage2": {"comb_flag_first": True},
        },
        8: {
            "stage1": {"b_nt": 2, "num_dispatch_cu": 192},
            "fused_stage1": {
                **_M31_SH_FIRST,
                "routed_ring": _M31_RING,
                "tile16": True,
                "sh_shard": True,
                "g1_cache_follow": True,
            },
            "fused_stage2": {"comb_flag_first": True},
        },
        16: {
            "stage1": {"b_nt": 2},
            "fused_stage1": {**_M31_SH_FIRST, "sh_shard": True},
            "fused_stage2": {"comb_flag_first": True},
        },
        32: {
            "fused_stage1": {**_M31_SH_FIRST, "sh_shard": True, "epi_tight": 19},
            "fused_stage2": {"early_k": 2, "early_p": 8, "comb_flag_first": True},
        },
        64: {
            "fused_stage1": {**_M31_SH_FIRST, "shared_tile": (64, 64, 128)},
            "fused_stage2": {"early_k": 2, "early_p": 8, "comb_flag_first": True},
        },
        128: {
            "stage1": {"b_nt": 3},
            "fused_stage1": {
                **_M31_SH_XCD,
                "shared_dispatch_cu": 96,
                "en_order": 7,
                "w_reuse": True,
            },
            "fused_stage2": {"early_k": 0},
        },
        256: {
            "fused_stage1": {
                **_M31_SH_XCD,
                "head_uniform": True,
                "en_order": 7,
                "routed_ring": _M31_RING,
            },
        },
        # 128-row routed m-tiles with two CTAs a CU and 128-column GEMM2 units: an expert of 65..128 rows is one
        # m-tile, whose units read their weight tile once.
        512: {
            "stage1": {"sort_block_m": 128},
            "stage2": {"block_n": 128},
            "fused_stage1": {
                **_M31_SH_XCD,
                "shared_dispatch_cu": 128,
                "head_uniform": True,
                "g1_cache_follow": True,
            },
            "fused_stage2": {"early_k": 0, "early_p": 0},
        },
    },
    M31_EP8_LAYOUT: {
        1: {
            "stage1": {"grid_mult": 2, "waves_per_eu_hint": 2},
            "fused_stage1": {"pair_gate": 32, "tok_done": False, "g2_epi_lean": 0},
            "fused_stage2": {"comb_flag_first": True},
        },
        8: {
            "fused_stage1": {
                "routed_ring": _M31_RING,
                "tile16": True,
                "sh_shard": True,
                "shared_in_only": True,
                "g1_cache_follow": True,
            }
        },
        16: {
            "fused_stage1": {**_M31_SH_FIRST, "sh_shard": True},
            "fused_stage2": {"comb_flag_first": True},
        },
        32: {
            "stage1": {"sort_block_m": 32},
            "fused_stage1": {
                "en_order": 7,
                "sh_g2_pre": True,
                "tile16": True,
                "sh_shard": True,
            },
            "fused_stage2": {"comb_flag_first": True},
        },
        64: {
            "stage1": {"num_dispatch_cu": 96},
            "fused_stage1": {
                "en_order": 7,
                "w_reuse": True,
                "routed_ring": _M31_RING,
                "half_trim": True,
                "sh_shard": True,
            },
        },
        128: {
            "fused_stage1": {
                "head_uniform": True,
                "en_order": 7,
                "shared_tile": (128, 64, 128),
                "g1_cache_follow": True,
                "w_reuse": True,
                "routed_ring": _M31_RING,
                "half_trim": True,
                "xcd_seam": True,
            },
        },
        256: {
            "fused_stage1": {
                **_M31_SH_XCD,
                "en_order": 7,
                "w_reuse": True,
                "routed_ring": _M31_RING,
                "half_trim": True,
            },
        },
        # 64-row shared m-tiles: the 128-row tile's kernel spills registers here.
        512: {"fused_stage1": {"shared_tile": (64, 64, 128)}},
    },
}
# Per-bucket small-input knobs of EP8 MiniMax-M3.1 A4W4 on top of _tune_m31_ep8_small, rank-local as
# _M31_A8W4_SMALL_KNOBS: the combine's flag order, GEMM1 following the cached weights and, from 64 rows a rank, the
# expert order 7. Measured on gfx950 (8 rows a request, uniform and hot-expert routes): 1.01x at 8 .. 32 rows a
# rank, 1.02-1.09x at 64 .. 256.
_M31_EP8_A4W4_SMALL_KNOBS = {
    bucket: {
        "fused_stage1": {
            "g1_cache_follow": True,
            **({"en_order": 7} if bucket >= 64 else {}),
        },
        "fused_stage2": {"comb_flag_first": True},
    }
    for bucket in (8, 16, 32, 64, 128, 256)
}
# The shared GEMM1 unit map (FusedStage1Knobs.sh_g1_map) of the 256-token bucket at the 256-token capacity.
_M31_SH_G1_MAP = {M31_EP4_LAYOUT: 2, M31_EP8_LAYOUT: 1}


def _tune_m31_a8w4_small(
    config: MegaMoEConfig, layout: tuple, bucket: int, mtpr: int
) -> MegaMoEConfig:
    """MiniMax-M3.1 A8W4 small-input kernel (EP4 / EP8): the layout's tune with the arrive dispatch (every bucket:
    a launch protocol) and the bucket's _M31_A8W4_SMALL_KNOBS entry."""
    assert config.fused_stage1.tok_counters, "arrive needs the tok_counters protocol"
    config = _with_bucket_knobs(config, _M31_A8W4_SMALL_KNOBS[layout].get(bucket))
    fused_stage1 = replace(config.fused_stage1, arrive=True)
    if (bucket, mtpr) == (256, 256):
        fused_stage1 = replace(fused_stage1, sh_g1_map=_M31_SH_G1_MAP[layout])
    return replace(config, fused_stage1=fused_stage1)


# Actual input rows per rank -> required small-input capacity.
M31_A4_CAPACITY = {64: 256, 128: 256, 192: 256, 256: 256, 320: 512, 384: 512, 512: 512}


def m31_a4_config(base: MegaMoEConfig, rows: int, *, prepacked=False) -> MegaMoEConfig:
    """Full MXFP4 routed GEMMs on the M3.1 EP8 arrival schedule, with MXFP8 shared."""
    if rows not in M31_A4_CAPACITY:
        raise ValueError(f"unsupported M3.1 EP8 A4W4 rows per rank: {rows}")
    k = base.fused_stage1
    if not (k.arrive and k.bf16_rows_always and k.tok_counters and not k.tok_done):
        raise ValueError("M3.1 EP8 A4W4 requires the BF16-return arrival protocol")
    # Every return is BF16 and there is no early consumer of the head rows.
    k = replace(k, m31_rows=rows, m31_prepacked=prepacked, bf16_head_tokens=0)
    if rows < 192:
        return replace(base, fused_stage1=k)

    # Wider M tiles reuse the same expert's weight stripe across more rows.
    # Halve GEMM2 N to keep two workgroups resident per CU.
    return replace(
        base,
        stage1=replace(base.stage1, sort_block_m=128),
        stage2=replace(base.stage2, block_m=128, block_n=128),
        fused_stage1=replace(
            k,
            shared_dispatch_cu=96 if rows == 512 else 128,
            shared_dispatch_xcd=True,
            shared_tile=(128, 64, 128),
            g1_cache_follow=True,
            w_reuse=True,
            routed_ring=(),
            half_trim=False,
            en_order=0,
            sh_g2_pre=True,
            sh_g1_map=2,
        ),
        fused_stage2=replace(base.fused_stage2, early_k=0, early_p=0),
    )


# Per-bucket small-input knobs shared by EP8 DeepSeek-R1 / V3, EP8 Kimi-K3, and D=4608 EP8 / EP4 (A8W4 and
# A4W4) on top of the EP8 / EP4 V4.1-Flash tune (_tune_hot_small): bucket -> group -> field -> value. Every knob is
# rank-local (unit order, store and reducer schedule, GEMM1 pair units, GEMM2 stealing), so the outputs are those
# of the tune without the table, bit for bit, and ranks of a launch may pick different buckets.
#   - en_order 7 from 16 tokens: an expert's m-tiles read each weight tile together.
#   - 256 / 512 tokens: the hot-expert knobs (_EP8_SMALL_HOT).
#   - 512 tokens: GEMM1 pair units with column halves (on the tune's early GEMM2 CTAs), GEMM2 stealing across XCDs
#     and 512 hot-combine reducers (plus _tune_v41_flash_ep8_small_512 at MTPR 512 for K3 and D=4608).
_R1_EP8_SMALL_KNOBS = {
    **{bucket: {"fused_stage1": {"en_order": 7}} for bucket in (16, 32, 64, 128)},
    256: _EP8_SMALL_HOT,
    512: {
        "fused_stage1": {
            **_EP8_SMALL_HOT["fused_stage1"],
            "g1_pair": True,
            "n_major_halves": True,
            "g2_steal": True,
        },
        "fused_stage2": {**_EP8_SMALL_HOT["fused_stage2"], "comb_hot_reducers": 512},
    },
}


def _tune_hot_small(
    config: MegaMoEConfig, world_size: int, bucket: int
) -> MegaMoEConfig:
    """Small-input tune for hot-expert layouts on top of the EP8 / EP4 V4.1-Flash tune with _R1_EP8_SMALL_KNOBS
    (EP8 DeepSeek-R1 / V3, EP8 Kimi-K3, and D=4608 EP8 / EP4)."""
    tune = _tune_v41_flash_ep8_small if world_size == 8 else _tune_v41_flash_ep4_small
    return _with_bucket_knobs(tune(config, bucket), _R1_EP8_SMALL_KNOBS.get(bucket))


def _tune_r1_ep8_large(config: MegaMoEConfig, expert_waves: int) -> MegaMoEConfig:
    """EP8 DeepSeek-R1 / V3 large-input kernel (32 experts a rank, top-8, 7168x2048), A8W4 and A4W4, every
    capacity: the EP8 hidden-7168 tune with K-half-major GEMM1 K-steps (khalf_pipe), the leaner GEMM1 quantize pass
    and the GEMM2 epilogue's per-unit row decode (_epi_tight); the outputs are those of the tune without them, bit
    for bit.
    """
    config = _tune_ep8_h7168_large(config, expert_waves)
    config = replace(config, fused_stage1=replace(config.fused_stage1, khalf_pipe=True))
    return _epi_tight(config, True)


# Large-input kernel of a V4.1-Flash DSpark draft layout: the tune of the V4.1-Flash layout of the same width and
# dims, at every capacity it is built for (A4W4 from 2048 under combine_wire="fp8", large_m_layout_mtpr; the call
# has no shared expert, so the tune's in-kernel shared expert plan stays off). Measured on gfx950 for the EP8 draft
# (A4W4, 8 ranks, uniform routing, a layer alone, 1008 rows a rank at a 1024 capacity): 190 us with this tune, 307
# us with the untuned _large_m_config.
_DRAFT_LARGE_TUNE_LAYOUTS = {V41_FLASH_EP8_DRAFT_LAYOUT: V41_FLASH_EP8_LAYOUT}


def _tune_kimi_k3_ep8_large(
    config: MegaMoEConfig, expert_waves: int, mtpr: int
) -> MegaMoEConfig:
    """EP8 Kimi-K3 large-input kernel (112 experts a rank, top-16, 3584x3072, SiTUv2), A8W4 and A4W4, every
    capacity: _tune_ep8_h7168_large with xcd_n2 (12 GEMM1 n-tiles), gate_ordered (destination plans follow
    sources' ordered-rows choice), skew_den 16 (matched to topk=16 where a skewed destination's hot expert can
    sit near 1/16 of tiles), and parallel ordered claims (ordered_par_claim). At MAX_MTPR_CLASS the GEMM2
    skip_pad class bytes of the top-16 m-tiles do not fit the LDS next to the 3584-wide A scales: that capacity
    runs without skip_pad and the 128-row GEMM2 units that need it.
    """
    config = _tune_ep8_h7168_large(config, expert_waves)
    config = replace(
        config,
        fused_stage1=replace(
            config.fused_stage1,
            xcd_n2=True,
            gate_ordered=True,
            skew_den=16,
            ordered_par_claim=True,
        ),
    )
    if mtpr < MAX_MTPR_CLASS:
        return config
    return replace(
        config,
        fused_stage2=replace(
            config.fused_stage2, skip_pad=False, unit128=0, unit128_a_look=0
        ),
    )


def _tune_h4608_large(
    config: MegaMoEConfig, world_size: int, bucket: int
) -> MegaMoEConfig:
    """EP8 / EP4 D=4608, I=2304, E=384, top-8, SiTUv2 large-input kernel (9 GEMM1 n-tiles, 9 GEMM2 n-blocks)."""
    config = _tune_v41_flash_ep4_large_base(config)
    experts_per_rank = H4608_EXPERTS // world_size
    # Cache W1 in L2 whenever average rows per expert exceeds one sort_block_m (>1 m-tile/expert);
    # otherwise stream single-tile cold experts while keeping multi-tile hot experts cached under skew.
    multi_tile_avg = bucket * H4608_TOPK > experts_per_rank * config.stage1.sort_block_m
    config = replace(
        config,
        stage1=replace(
            config.stage1,
            b_nt=0 if multi_tile_avg else 3,
            num_dispatch_cu=48 if world_size == 8 else (64 if bucket >= 4096 else 96),
        ),
        fused_stage1=replace(
            config.fused_stage1,
            xcd_n=True,
            ordered_rows=True,
            skew_gate=True,
            gate_ordered=True,
            big_tokens=3072 if world_size == 8 else 12288,
            skew_den=32,
            hist_wave_groups=True,
            plan_spread=True,
            ordered_senders=48 if world_size == 8 else 40,
            ordered_par_claim=(world_size == 8),
            a_look=True,
            final_a_align=True,
            srcmap_uniform=True,
            rows_batch=2,
            ascale_wide=True,
            claim_batch=True,
            claim_pre=True,
            khalf_pipe=True,
            w_early=2,
            trim_groups=True,
            multi_tile_cached_w=not multi_tile_avg,
            payload_min_blocks=4,
        ),
        fused_stage2=replace(
            config.fused_stage2,
            m_group=16 if (world_size == 8 or bucket >= 4096) else 8,
            early_p=5,
            early_p_base=2,
            early_p_mid=0,
            unit128=1,
            unit128_a_look=1,
            unit128_gate=False,
            unit128_pre=True,
            fold_tail=0,
            nt_single=False,
        ),
    )
    return _epi_tight(config, True)


@cache
def _fused_config(
    bucket: int,
    mtpr: int,
    world_size: int,
    experts_per_rank: int,
    model_dim: int,
    inter_dim: int,
    quant: str,
) -> MegaMoEConfig:
    layout = v41_flash_base_layout(
        world_size, experts_per_rank, model_dim, inter_dim
    ) or (world_size, experts_per_rank, model_dim, inter_dim)
    expert_waves = (experts_per_rank + 63) // 64
    if mtpr in LARGE_M_MTPRS and mtpr > small_m_max_mtpr(
        world_size, experts_per_rank, model_dim, inter_dim
    ):
        config = _large_m_config(expert_waves)
        layout = _DRAFT_LARGE_TUNE_LAYOUTS.get(layout, layout)
        if layout == V41_FLASH_EP4_LAYOUT:
            config = _tune_v41_flash_ep4_large(config, bucket)
        elif layout == V41_FLASH_EP2_LAYOUT:
            config = _tune_v41_flash_ep2_large(config, bucket)
        elif layout == V41_FLASH_EP8_LAYOUT:
            config = _tune_v41_flash_ep8_large(config, bucket)
        elif layout == R1_EP8_LAYOUT:
            config = _tune_r1_ep8_large(config, expert_waves)
        elif layout == K3_EP8_LAYOUT:
            config = _tune_kimi_k3_ep8_large(config, expert_waves, mtpr)
        elif layout in (H4608_EP8_LAYOUT, H4608_EP4_LAYOUT):
            config = _tune_h4608_large(config, world_size, bucket)
        if quant == "a4w4":
            return _fit_skip_pad(
                _tune_a4w4_large(config, layout, bucket, mtpr), layout, mtpr
            )
        if layout in (K26_EP8_LAYOUT, V4_PRO_EP8_LAYOUT):
            config = _tune_ep8_h7168_large(config, expert_waves)
            if layout == V4_PRO_EP8_LAYOUT:
                config = _with_v4_pro_a8w4_gemm_pipe(config)
            return config
        if layout == V41_FLASH_EP8_LAYOUT:
            return _tune_v41_flash_ep8_a8w4_large(config, bucket, mtpr)
        return config
    block_m = _small_m_block_m(bucket, world_size)
    config = MegaMoEConfig(
        stage1=_small_m_stage1(bucket, block_m, expert_waves),
        stage2=_small_m_stage2(block_m),
        p2p_quant="none",
    )
    if layout == V41_FLASH_EP4_LAYOUT:
        config = _tune_v41_flash_ep4_small(config, bucket)
        if quant == "a8w4":
            config = _with_bucket_knobs(config, _V41_FLASH_EP4_SMALL_KNOBS.get(bucket))
    elif layout == V41_FLASH_EP2_LAYOUT:
        config = _tune_v41_flash_ep2_small(config, bucket)
    elif layout == V41_FLASH_EP8_LAYOUT or (
        quant == "a8w4" and layout == K26_EP8_LAYOUT
    ):
        # EP8 Kimi-K2.6 A8W4 takes the EP8 V4.1-Flash tune: the same 8 x 48-expert layout and launch protocol.
        config = _tune_v41_flash_ep8_small(config, bucket)
        if quant == "a8w4" and layout == V41_FLASH_EP8_LAYOUT:
            config = _with_bucket_knobs(config, _V41_FLASH_EP8_SMALL_KNOBS.get(bucket))
        elif layout == K26_EP8_LAYOUT:
            config = _with_bucket_knobs(config, _K26_EP8_SMALL_KNOBS.get(bucket))
    elif layout == V4_PRO_EP8_LAYOUT and quant == "a8w4":
        config = _with_bucket_knobs(
            _tune_v41_flash_ep8_small(config, bucket),
            _V4_PRO_EP8_SMALL_KNOBS.get(bucket),
        )
    elif layout in (
        R1_EP8_LAYOUT,
        K3_EP8_LAYOUT,
        H4608_EP8_LAYOUT,
        H4608_EP4_LAYOUT,
    ):
        config = _tune_hot_small(config, world_size, bucket)
    elif layout == V41_FLASH_EP8_DRAFT_LAYOUT:
        config = _tune_v41_flash_ep8_draft_small(config, bucket)
    elif layout in BF16_RETURN_LAYOUTS:
        config = replace(
            config, fused_stage1=replace(config.fused_stage1, bf16_rows_always=True)
        )
    elif layout == M31_EP4_LAYOUT:
        config = _tune_m31_ep4_small(config, bucket)
    elif layout == M31_EP8_LAYOUT:
        config = _tune_m31_ep8_small(config, bucket)
    if quant == "a4w4":
        config = _tune_a4w4_small(config, layout, bucket)
    elif layout == V41_FLASH_EP8_LAYOUT:
        config = _tune_v41_flash_ep8_a8w4_small(config, bucket)
    elif quant == "a8w4" and layout in _M31_A8W4_SMALL_KNOBS:
        config = _tune_m31_a8w4_small(config, layout, bucket, mtpr)
    if layout == V41_FLASH_EP8_LAYOUT and (bucket, mtpr) == (256, 512):
        config = _tune_v41_flash_ep8_small_256_of_512(
            config,
            _fused_config(
                512, mtpr, world_size, experts_per_rank, model_dim, inter_dim, quant
            ),
            quant,
        )
    if (
        layout
        in (
            V41_FLASH_EP8_LAYOUT,
            K3_EP8_LAYOUT,
            H4608_EP8_LAYOUT,
            H4608_EP4_LAYOUT,
        )
        and mtpr == 512
    ):
        config = _tune_v41_flash_ep8_small_512(config, bucket, quant)
        if layout != V41_FLASH_EP8_LAYOUT and quant == "a4w4" and bucket in (256, 512):
            config = replace(
                config,
                fused_stage2=replace(
                    config.fused_stage2, comb_reducers=512, comb_flag_first=True
                ),
            )
    topk = _layout_topk(world_size, experts_per_rank, model_dim, inter_dim)
    if (
        mtpr == SMALL_M_MAX_MTPR
        and config.fused_stage1.local_counts
        and not config.fused_stage1.bf16_rows_always
        and not config.fused_stage1.tok_done
        and SMALL_M_MAX_MTPR * topk > 64 * experts_per_rank
        and topk >= world_size
    ):
        # High-rows-per-expert 512-capacity small_m launches group slots by source (local_counts);
        # sending FP8 rows on every non-tok_done bucket avoids mixed BF16+FP8 double-loads and
        # activates Combine's single-format all-FP8 path.
        config = replace(
            config,
            fused_stage1=replace(config.fused_stage1, fp8_combine_always=True),
            fused_stage2=(
                replace(config.fused_stage2, comb_fp8_flat=False)
                if config.fused_stage2.comb_fp8_flat
                else config.fused_stage2
            ),
        )
    return config


def apply_g2_a4(config: MegaMoEConfig) -> MegaMoEConfig:
    """Apply opt-in MXFP4 intermediate H (16-cycle FP4xFP4 GEMM2) to a large-input A4W4 config.

    Halving GEMM2 MFMA cycles shifts the GEMM1:GEMM2 compute balance from 1:1 to 2:1 (0.75x total
    MFMA cycles), so early-GEMM2 handoff thresholds in (0, 16) shift upward by ``(3 * p + 18) // 4``
    to avoid starving GEMM1 while keeping tail overlap across all layouts.
    """
    k2 = config.fused_stage2

    def _shift_handoff(p: int) -> int:
        if 0 < p < 16:
            return min(16, (3 * p + 18) // 4)
        return p

    patch: dict[str, object] = {"g2_a4": True}
    if k2.early_k > 0:
        patch["early_p"] = _shift_handoff(k2.early_p)
        if k2.early_p_base > 0:
            patch["early_p_base"] = _shift_handoff(k2.early_p_base)
    return replace(config, fused_stage2=replace(k2, **patch))


def select_fused_config(
    tokens: int,
    mtpr: int,
    *,
    world_size: int = 8,
    experts_per_rank: int = REFERENCE_EXPERTS_PER_RANK,
    model_dim: int = V4_MODEL_DIM,
    inter_dim: int = V4_INTER_DIM,
    quant: str = "a8w4",
    combine_wire: str = "auto",
) -> MegaMoEConfig:
    """Small-input (MTPR <= small_m_max_mtpr(layout)) or large-input (MTPR in LARGE_M_MTPRS)
    config of a fused_layout_supported() layout (default: EP8 DeepSeek-V4-Pro) and
    FUSED_QUANTS quant for ``tokens`` rows on a rank; an idle rank takes the 1-token
    config. The large-input route passes the call's EP-wide max_tokens, at least
    LARGE_M_MIN_TOKENS (or the capacity), so every rank of a launch selects the
    same config. ``combine_wire`` is the instance's: a LARGE_M_FP8_OPT_IN_LAYOUTS
    layout has large-input configs only under "fp8" (LargeMRuntime, which sends FP8
    combine rows, asks with it); see large_m_layout_mtpr."""
    if quant not in FUSED_QUANTS:
        raise ValueError(f"quant={quant!r} must be one of {FUSED_QUANTS}")
    if mtpr <= 0 or mtpr & (mtpr - 1):
        raise ValueError(f"mtpr={mtpr} must be a positive power of two")
    if mtpr > small_m_max_mtpr(
        world_size, experts_per_rank, model_dim, inter_dim
    ) and not large_m_layout_mtpr(
        mtpr,
        world_size=world_size,
        experts_per_rank=experts_per_rank,
        model_dim=model_dim,
        inter_dim=inter_dim,
        quant=quant,
        combine_wire=combine_wire,
    ):
        raise ValueError(f"no small- or large-input config for mtpr={mtpr}")
    if (
        mtpr <= SMALL_M_MAX_MTPR
        and (world_size, experts_per_rank, model_dim, inter_dim) in LARGE_M_ONLY_LAYOUTS
    ):
        raise ValueError(
            f"no small-input config for mtpr={mtpr}: a large-input-only layout"
        )
    if not 0 <= tokens <= mtpr:
        raise ValueError(f"tokens={tokens} must be in [0, {mtpr}]")
    if not 0 < experts_per_rank <= 256:
        raise ValueError(
            f"experts_per_rank must be in [1, 256], got {experts_per_rank}"
        )
    return _fused_config(
        nearest_token_bucket(max(tokens, 1), FUSED_TOKEN_BUCKETS),
        mtpr,
        world_size,
        experts_per_rank,
        model_dim,
        inter_dim,
        quant,
    )
