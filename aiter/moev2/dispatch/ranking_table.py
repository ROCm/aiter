# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The default ranking table: what runs when no tuned row applies (§3.6 of the plan).

The resolver consults it when the tuned table has no row for the problem, or when
AITER_BYPASS_TUNE_CONFIG ignores the row; a tuned row's kernel names otherwise pick the
plan. The vocabulary (`Entry`, `Region`, `match`, `when`, the predicates) and the checks
are in `ranking.py`.

How a problem is ranked:
1. The one `Entry` whose `match(...)` holds is its class. No entry: the local paths do
   not rank the problem.
2. The one `Region` of that entry whose `when(...)` holds; none: `otherwise`.
3. A region with `prefer=[...]` runs the first structure in the list that is feasible
   for the problem; a region with `legacy="..."` declines the problem back to the
   legacy code, which runs the branch named there, as an entry's `legacy="..."` does
   for the problems no region of it holds.

Rules. Every one is enforced: "static" by `ranking.check_table` (in
tests/test_moev2_ranking.py), "grid" by `ranking.check_problems` and `dead_lists` over
the dispatch key grid (tests/moe_dispatch/ranking_checks.py --check, in CI), "runtime"
by an error in `entry_for` / `region_for`.

R1. No overlapping entries. No problem matches two entries: some `match` field must
    separate any two of them (static; runtime).
R2. No overlapping regions. Within one entry, no problem satisfies two `when`s: some
    condition must separate any two regions (static; runtime). Write out the negated
    conditions of the earlier legacy branches, e.g. `when(flydsl_mxfp4=False,
    cktile_split_k=True)` after `when(flydsl_mxfp4=True)`.
R3. Order does not matter. Because of R1 and R2, reordering entries or regions never
    changes a result; do not rely on order to express precedence (follows from R1, R2).
R4. Every problem has a default. Every supported problem of an entry's class lands in a
    region or in `otherwise`. Give `otherwise` (or the entry's `legacy`) unless the
    regions cover the whole class (e.g. a predicate and its negation); an entry needs
    at least one of them (static; grid).
R5. Each region says exactly one thing: `prefer` (structures, best first) or `legacy`
    (the legacy branch not ported yet), never both or neither; an entry gives
    `otherwise` or `legacy`, not both (when the table loads).
R6. Every list ends in a structure that is always feasible. The last structure of each
    `prefer` and `otherwise` list may only use segments whose feasibility comes from
    their capabilities alone (no shape-dependent `reject_reason` / `accepts`), so the
    list cannot run out (static); on the grid, the last structure is feasible for every
    problem that lands there (grid).
R7. Structures are well-formed. Each is a chain of known segment names, `|`-separated,
    covering SORT..REDUCE with adjacent ops, listed at most once per list (static).
R8. No dead regions. A region's conditions must not contradict each other (static), and
    every region and non-empty `otherwise` must be reached by at least one supported key
    of the grid (grid). Add the key to the grid rather than keep an unreachable region.
R9. Unique entry names; labels in logs and `explain` are `<entry>[<region>]` (static).
R10. Keep legacy behaviour. Each entry translates one branch of the legacy
    `get_2stage_cfgs` default path 1:1, with its full condition; the comment above the
    entry names that branch. A branch that is not ported is a `legacy=` region, not a
    guess at a structure. `untuned_only=True` marks a legacy branch that also needs
    `cfg is None`: under AITER_BYPASS_TUNE_CONFIG the kept row skips it, and the
    problem lands in the region that holds with its one predicate false.

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

import torch

from aiter import QuantType, dtypes
from aiter.ops.flydsl.moe_common import GateMode

from ..archs import GFX942, GFX950, GFX1201, GFX1250_FAMILY
from .ranking import Entry, Region, match, when

FP8 = frozenset({torch.float8_e4m3fn, torch.float8_e4m3fnuz})
B16 = frozenset({torch.bfloat16, torch.float16})
CK_2STAGE = "sort | quant.a1 | ck.gemm1 | quant.inter | ck.gemm2"
ASM_2STAGE = "sort | quant.a1 | asm.stage1 | quant.inter | ck.gemm2"
FLYDSL_2STAGE = "sort | quant.a1 | flydsl.gemm1 | quant.inter | flydsl.gemm2"
FHMOE_2STAGE = "sort | quant.a1 | flydsl_fhmoe.gemm1 | quant.inter | flydsl_fhmoe.gemm2"
MXMOE_2STAGE = "sort.aux | quant.a1 | mxmoe.gemm1 | mxmoe.gemm2"
CKTILE_2STAGE = "sort | quant.a1 | cktile.gemm1 | quant.inter | cktile.gemm2"
ASM_1STAGE = "sort | asm.fmoe_1stage"
# The gfx942 FlyDSL pipelines' default configs (`fused_moe_gfx942.default_config`):
# prefill past 256 tokens, decode (split-K, or batch-1 at one or two tokens) up to it.
GFX942_PREFILL = "flydsl942.sort | flydsl942.gemm1 | flydsl942.gemm2 | flydsl942.reduce"
GFX942_DECODE = (
    "flydsl942.sort_decode | flydsl942.gemm1_decode | flydsl942.gemm2_decode"
)
# The legacy 2-stage branches of g1u0 weights: their stage 1 kernels read `w1` as gate
# and up (todo 5.3).
CK_G1U0 = "CK 2-stage g1u0"
ASM_G1U0 = "ASM stage 1 + CK stage 2 g1u0"
# The legacy default branches of fp8 activations into MXFP4 weights on gfx942: CK
# (fp4 instances compiled out of the gfx942 code, no fp8 x fp4 one) and CK-Tile (no fp8
# x fp4 instance off gfx950).
A8W4_GFX942 = "CK or CK-Tile a8w4 on gfx942"
# The legacy 2-stage branches of interleaved MXFP4 gate/up without a tuned MXMOE row:
# the FlyDSL and CK kernels read `w1` as separated, CK-Tile raises (todo 5.8).
FLYDSL_INTERLEAVED = "FlyDSL 2-stage, interleaved gate/up"
CK_INTERLEAVED = "CK-Tile or CK 2-stage, interleaved gate/up"

RANKING = (
    # get_2stage_cfgs without a tuned row: fused_moe_1stage_dict has no per-tensor
    # entry (run_1stage stays False), and fp8 weights with an empty kernelName1 take
    # the CK branch (`not kernelName1 and q_dtype_w in [..., fp8]`). A Swiglu clamp
    # other than 7.0, which CK and ASM do not apply (legacy runs them at 7.0), goes to
    # the gfx942 FlyDSL pipelines, which apply it on gfx942 (`flydsl_applies_swiglu`):
    # legacy's one default config branch, split by the pipeline its config runs.
    Entry(
        "fp8_per_tensor",
        match(quant_type=QuantType.per_Tensor, w1_dtype=FP8),
        regions=[
            Region(when(swiglu_other_clamp=True, m__gt=256), prefer=[GFX942_PREFILL]),
            Region(when(swiglu_other_clamp=True, m__le=256), prefer=[GFX942_DECODE]),
        ],
        otherwise=[CK_2STAGE],
    ),
    # get_2stage_cfgs without a tuned row: bf16/fp16 weights with an empty kernelName1
    # take the CK branch; the untuned FlyDSL kernels run the clamps CK does not apply
    # (a SiLU clamp, a Swiglu one other than 7.0). The QuantType.No keys of
    # fused_moe_1stage_dict are all g1u0.
    Entry(
        "a16w16",
        match(
            arch={GFX942, GFX950},
            quant_type=QuantType.No,
            w1_dtype=B16,
            g1u1=True,
        ),
        otherwise=[CK_2STAGE, FLYDSL_2STAGE],
    ),
    # get_2stage_cfgs without a tuned row on gfx1201, bf16/fp16 and 1x128 fp8 weights:
    # the CK branch (fused_moe_1stage_dict has no gfx1201 key) with its defaults, for
    # any clamp (no FlyDSL or ASM kernel runs there). aiter tests no CK MoE there:
    # only the rows tuned on gfx1201 (#4815's) were measured working (todo 1b.2).
    Entry(
        "ck_gfx1201",
        match(
            arch=GFX1201,
            quant_type={QuantType.No, QuantType.per_1x128},
            g1u1=True,
        ),
        otherwise=[CK_2STAGE],
    ),
    # g1u0: keys in fused_moe_1stage_dict (gfx942, Silu) run 1-stage ASM `fmoe` when
    # `token < 256`; everything else takes the CK branch (no segment runs g1u0 there).
    Entry(
        "a16w16_g1u0",
        match(
            arch={GFX942, GFX950, GFX1201},
            quant_type=QuantType.No,
            w1_dtype=B16,
            g1u1=False,
        ),
        regions=[
            Region(when(fmoe_1stage=True, m__lt=256), prefer=[ASM_1STAGE]),
            Region(when(fmoe_1stage=True, m__ge=256), legacy=CK_G1U0),
            Region(when(fmoe_1stage=False), legacy=CK_G1U0),
        ],
    ),
    # The same on gfx1250 (no fused_moe_1stage_dict key), for the calls its grouped
    # branch does not serve, g1u1 or g1u0: the CK branch, keyed with the MXFP4 (fp8)
    # activations of the gfx1250 policy, which leave the untuned FlyDSL kernels out;
    # it reads a g1u0 w1 as gate and up halves (todo 5.3), as legacy runs it there
    # (todo 5.164).
    Entry(
        "a16w16_gfx1250",
        match(arch=GFX1250_FAMILY, quant_type=QuantType.No, w1_dtype=B16),
        otherwise=[CK_2STAGE],
    ),
    # get_2stage_cfgs without a tuned row, per-token fp8 weights: a gfx942 SiLU it
    # clamps where CK's clamping stage 1 cannot runs the default config of the gfx942
    # FlyDSL pipelines (`clamped_silu and not ck_can_clamp_silu`, with that branch's
    # conditions), split by its pipeline as in fp8_per_tensor; keys in
    # fused_moe_1stage_dict run 1-stage ASM `fmoe` when `token > 16 or inter_dim % 128`;
    # everything else takes the CK branch (fp8 weights, empty kernelName1), as does a
    # clamped SiLU, which the 1-stage kernels do not apply. A Swiglu clamp other than
    # 7.0 goes to the gfx942 FlyDSL pipelines, as in fp8_per_tensor.
    Entry(
        "fp8_per_token",
        match(quant_type=QuantType.per_Token, w1_dtype=FP8),
        regions=[
            Region(
                when(flydsl_clamps_by_default=True, m__gt=256), prefer=[GFX942_PREFILL]
            ),
            Region(
                when(flydsl_clamps_by_default=True, m__le=256), prefer=[GFX942_DECODE]
            ),
            Region(
                when(
                    flydsl_clamps_by_default=False, swiglu_other_clamp=True, m__gt=256
                ),
                prefer=[GFX942_PREFILL],
            ),
            Region(
                when(
                    flydsl_clamps_by_default=False, swiglu_other_clamp=True, m__le=256
                ),
                prefer=[GFX942_DECODE],
            ),
            Region(
                when(
                    flydsl_clamps_by_default=False,
                    fmoe_1stage=True,
                    m__gt=16,
                    swiglu_other_clamp=False,
                ),
                prefer=[ASM_1STAGE, CK_2STAGE],
            ),
            Region(
                when(
                    flydsl_clamps_by_default=False,
                    fmoe_1stage=True,
                    m__le=16,
                    inter_dim_128=False,
                    swiglu_other_clamp=False,
                ),
                prefer=[ASM_1STAGE, CK_2STAGE],
            ),
        ],
        otherwise=[CK_2STAGE],
    ),
    # get_2stage_cfgs without a tuned row, 1x128 fp8: keys in fused_moe_1stage_dict run
    # 1-stage ASM `fmoe_fp8_blockscale_g1u1` when `token > 32`, `inter_dim % 128 == 0`
    # and the kernel library has a kernel for the shape; everything else takes the CK
    # branch, with the 1x128 block_m and split-K defaults, as does a clamped SiLU
    # (without split-K, which has no clamped SiLU instance). A Swiglu clamp other than
    # 7.0 goes to the gfx942 FlyDSL prefill pipeline, whose default config legacy runs
    # for it at any token count (the decode and batch-1 kernels have no block-scaled
    # Swiglu).
    Entry(
        "fp8_blockscale",
        match(
            arch={GFX942, GFX950, *GFX1250_FAMILY},
            quant_type=QuantType.per_1x128,
            w1_dtype=FP8,
        ),
        regions=[
            Region(when(swiglu_other_clamp=True), prefer=[GFX942_PREFILL]),
            Region(
                when(
                    swiglu_other_clamp=False,
                    fmoe_1stage=True,
                    m__gt=32,
                    inter_dim_128=True,
                    blockscale_1stage_kernel=True,
                ),
                prefer=[ASM_1STAGE, CK_2STAGE],
            ),
        ],
        otherwise=[CK_2STAGE],
    ),
    # get_2stage_cfgs without a tuned row, int8 weights: per-token keys in
    # fused_moe_1stage_dict run 1-stage ASM `fmoe` when `token > 32`; everything else
    # takes the ASM branch (int8 is not in the CK branch's weight list), with block_m
    # rounded up to a CK stage 2 size.
    Entry(
        "int8_per_token",
        match(quant_type=QuantType.per_Token, w1_dtype=dtypes.i8, g1u1=True),
        regions=[Region(when(fmoe_1stage=True, m__gt=32), prefer=[ASM_1STAGE])],
        otherwise=[ASM_2STAGE],
    ),
    # g1u0: keys in fused_moe_1stage_dict (gfx942, Silu and Gelu) run 1-stage ASM
    # `fmoe_int8_g1u0` when `token > 32`; everything else takes the ASM branch (no
    # segment runs it for g1u0).
    Entry(
        "int8_per_token_g1u0",
        match(
            arch={GFX942, GFX950},
            quant_type=QuantType.per_Token,
            w1_dtype=dtypes.i8,
            g1u1=False,
        ),
        regions=[
            Region(when(fmoe_1stage=True, m__gt=32), prefer=[ASM_1STAGE]),
            Region(when(fmoe_1stage=True, m__le=32), legacy=ASM_G1U0),
            Region(when(fmoe_1stage=False), legacy=ASM_G1U0),
        ],
    ),
    # The same on gfx1250 (no fused_moe_1stage_dict key): the ASM branch, whose stage 1
    # tables hold g1u1 kernels only (todo 5.3), as legacy runs it there (todo 5.164).
    Entry(
        "int8_per_token_g1u0_gfx1250",
        match(
            arch=GFX1250_FAMILY,
            quant_type=QuantType.per_Token,
            w1_dtype=dtypes.i8,
            g1u1=False,
        ),
        otherwise=[ASM_2STAGE],
    ),
    Entry(
        "int8_per_tensor",
        match(quant_type=QuantType.per_Tensor, w1_dtype=dtypes.i8),
        otherwise=[ASM_2STAGE],
    ),
    # get_2stage_cfgs without a tuned row, int4 weights packed in uint32: no key of
    # fused_moe_1stage_dict (its int4 key has the `torch.int4` dtype), and uint32
    # weights with an empty kernelName1 take the CK branch.
    Entry(
        "int4_per_token",
        match(quant_type=QuantType.per_Token, w1_dtype=torch.uint32),
        otherwise=[CK_2STAGE],
    ),
    # The same with per-tensor scales (fused_moe_1stage_dict has no per-tensor key).
    Entry(
        "int4_per_tensor",
        match(quant_type=QuantType.per_Tensor, w1_dtype=torch.uint32),
        otherwise=[CK_2STAGE],
    ),
    # get_2stage_cfgs without a tuned row, MXFP4 activations and weights, Silu or Gelu
    # (no per_1x32 key runs 1-stage by default): the heuristic FlyDSL fallback when
    # `use_mxfp4_flydsl` holds; else CK-Tile split-K for shuffled weights with a split-K
    # above 1; else the CK branch (fp4 weights, empty kernelName1), which ignores the
    # padding (the CK segments take none). Neither CK nor CK-Tile applies a SiLU clamp
    # on MXFP4; FlyDSL does.
    Entry(
        "a4w4",
        match(
            arch={GFX950},
            quant_type=QuantType.per_1x32,
            act_dtype=dtypes.fp4x2,
            w1_dtype=dtypes.fp4x2,
            activation={"silu", "gelu"},
            gate_mode=GateMode.SEPARATED,
        ),
        regions=[
            Region(when(flydsl_mxfp4=True), prefer=[FLYDSL_2STAGE]),
            Region(
                when(flydsl_mxfp4=False, cktile_split_k=True),
                prefer=[CKTILE_2STAGE, FLYDSL_2STAGE],
            ),
            Region(
                when(flydsl_mxfp4=False, cktile_split_k=False, padded=True),
                legacy="CK 2-stage, padding ignored",
            ),
        ],
        otherwise=[CK_2STAGE, FLYDSL_2STAGE],
    ),
    # The same with Swiglu (the segments here run separated gate/up only, so the CK-Tile
    # branch for interleaved gate/up is never reached): the heuristic FlyDSL fallback;
    # else CK-Tile with a split-K of 2 or more (the CK-Tile split-K branch excludes fp4
    # Swiglu, the next one takes every Swiglu key without a kernelName1). With
    # doweight_stage1 that CK-Tile call faults (todo 5.162), and no segment takes it.
    Entry(
        "a4w4_swiglu",
        match(
            arch={GFX950},
            quant_type=QuantType.per_1x32,
            act_dtype=dtypes.fp4x2,
            w1_dtype=dtypes.fp4x2,
            activation="swiglu",
            gate_mode=GateMode.SEPARATED,
        ),
        regions=[
            Region(when(flydsl_mxfp4=True), prefer=[FLYDSL_2STAGE]),
            Region(
                when(flydsl_mxfp4=False, doweight_stage1=False), prefer=[CKTILE_2STAGE]
            ),
            Region(
                when(flydsl_mxfp4=False, doweight_stage1=True),
                legacy="CK-Tile with doweight_stage1",
            ),
        ],
    ),
    # The same with SiTUv2: the heuristic MXMOE fallback when `_mxmoe_fallback_ok`
    # holds and no tuned row is kept (AITER_BYPASS_TUNE_CONFIG); else the heuristic
    # FlyDSL fallback; else CK-Tile split-K, or the CK branch (which has no SiTUv2
    # instance).
    Entry(
        "a4w4_situv2",
        match(
            arch={GFX950},
            quant_type=QuantType.per_1x32,
            act_dtype=dtypes.fp4x2,
            w1_dtype=dtypes.fp4x2,
            activation="situv2",
            gate_mode=GateMode.SEPARATED,
        ),
        regions=[
            Region(when(mxmoe_fallback=True), prefer=[MXMOE_2STAGE], untuned_only=True),
            Region(
                when(mxmoe_fallback=False, flydsl_mxfp4=True), prefer=[FLYDSL_2STAGE]
            ),
            Region(
                when(mxmoe_fallback=False, flydsl_mxfp4=False),
                legacy="CK-Tile split-K MXFP4 or CK 2-stage SiTUv2",
            ),
        ],
    ),
    # The same with interleaved gate/up, which only the MXMOE segments take, from a
    # tuned row (the MXMOE fallback excludes it); Swiglu tries CK-Tile first.
    Entry(
        "a4w4_interleave",
        match(
            arch={GFX950},
            quant_type=QuantType.per_1x32,
            act_dtype=dtypes.fp4x2,
            w1_dtype=dtypes.fp4x2,
            gate_mode=GateMode.INTERLEAVE,
        ),
        regions=[
            Region(when(cktile_interleaved_swiglu=True), legacy=CK_INTERLEAVED),
            Region(
                when(cktile_interleaved_swiglu=False, flydsl_mxfp4=True),
                legacy=FLYDSL_INTERLEAVED,
            ),
            Region(
                when(cktile_interleaved_swiglu=False, flydsl_mxfp4=False),
                legacy=CK_INTERLEAVED,
            ),
        ],
    ),
    # get_2stage_cfgs without a tuned row, bf16 activations into MXFP4 weights (a16w4),
    # Swiglu: CK-Tile for gate/up interleaved; the FlyDSL a16w4 heuristic where CK-Tile
    # is unsafe (`_is_a16w4`); else CK-Tile split-K, or CK-Tile with a split-K of 2 or
    # more (`cktile_default_kernels` tells them apart), then FlyDSL for the clamp
    # CK-Tile does not apply (none: a Swiglu limit of inf).
    Entry(
        "a16w4_swiglu",
        match(
            quant_type=QuantType.per_1x32,
            act_dtype=dtypes.bf16,
            w1_dtype=dtypes.fp4x2,
            activation="swiglu",
        ),
        regions=[
            Region(when(cktile_interleaved_swiglu=True), prefer=[CKTILE_2STAGE]),
            Region(
                when(cktile_interleaved_swiglu=False, flydsl_mxfp4=True),
                prefer=[FLYDSL_2STAGE],
            ),
        ],
        otherwise=[CKTILE_2STAGE, FLYDSL_2STAGE],
    ),
    # The same with SiTUv2: the FlyDSL a16w4 heuristic; else the CK branch (fp4
    # weights, empty kernelName1), which has no bf16 x fp4 instance (legacy raises in
    # its a16w4 SiTUv2 guard first). Legacy's CK-Tile split-K in between is only for
    # doweight_stage1, which its a16w4 guard rejects at the call and no segment takes.
    Entry(
        "a16w4_situv2",
        match(
            quant_type=QuantType.per_1x32,
            act_dtype=dtypes.bf16,
            w1_dtype=dtypes.fp4x2,
            activation="situv2",
        ),
        regions=[
            Region(when(flydsl_mxfp4=True), prefer=[FLYDSL_2STAGE]),
            Region(
                when(flydsl_mxfp4=False, cktile_split_k=False),
                legacy="CK 2-stage a16w4",
            ),
        ],
    ),
    # Gate-only Relu2: the CK-Tile Relu2 branch (gfx950, preshuffled); else CK-Tile
    # split-K; else the CK branch, which has no bf16 x fp4 instance (it raises at
    # launch), nor fp4-weight code on gfx942.
    Entry(
        "a16w4_relu2",
        match(
            quant_type=QuantType.per_1x32,
            act_dtype=dtypes.bf16,
            w1_dtype=dtypes.fp4x2,
            activation="relu2",
        ),
        regions=[
            Region(when(cktile_relu2=True), prefer=[CKTILE_2STAGE]),
            Region(
                when(cktile_relu2=False, cktile_split_k=True), prefer=[CKTILE_2STAGE]
            ),
            Region(
                when(cktile_relu2=False, cktile_split_k=False),
                legacy="CK 2-stage a16w4",
            ),
        ],
    ),
    # The same with GELU: CK-Tile split-K, which raises (fused_moe_2stages quantizes
    # GELU's activations to MXFP4, which CK-Tile has no instance for); else the CK
    # branch, which runs its fp4 x fp4 GELU instances on them. gfx950 only: those
    # instances have no gfx942 code, and the a16w4 path leaves gfx942 GELU to legacy.
    Entry(
        "a16w4_gelu",
        match(
            quant_type=QuantType.per_1x32,
            act_dtype=dtypes.bf16,
            w1_dtype=dtypes.fp4x2,
            activation="gelu",
        ),
        regions=[Region(when(cktile_split_k=True), legacy="CK-Tile split-K GELU")],
        otherwise=[CK_2STAGE],
    ),
    # The same with SiLU on gfx950, gate and up separated: the FlyDSL a16w4 heuristic
    # (`_is_a16w4_silu`, #9336); else CK-Tile split-K, which legacy hands the
    # activations it quantizes to MXFP4, for which it has no instance (it raises at
    # launch); else the CK branch on those MXFP4 activations, as for GELU, which takes
    # no padding, then FlyDSL for the clamp CK does not apply (the a16w4 kernels have no
    # default off the route: declined); with doweight_stage1 CK alone, as the a16w4
    # FlyDSL stages never apply the routing weights (todo 5.70).
    Entry(
        "a16w4_silu",
        match(
            arch=GFX950,
            quant_type=QuantType.per_1x32,
            act_dtype=dtypes.bf16,
            w1_dtype=dtypes.fp4x2,
            activation="silu",
            gate_mode=GateMode.SEPARATED,
        ),
        regions=[
            Region(when(flydsl_mxfp4=True), prefer=[FLYDSL_2STAGE]),
            Region(
                when(flydsl_mxfp4=False, cktile_split_k=True),
                legacy="CK-Tile split-K SiLU on MXFP4 activations",
            ),
            Region(
                when(flydsl_mxfp4=False, cktile_split_k=False, padded=True),
                legacy="CK 2-stage, padding ignored",
            ),
            Region(
                when(
                    flydsl_mxfp4=False,
                    cktile_split_k=False,
                    padded=False,
                    doweight_stage1=True,
                ),
                prefer=[CK_2STAGE],
            ),
        ],
        otherwise=[CK_2STAGE, FLYDSL_2STAGE],
    ),
    # The same with gate and up interleaved: the FlyDSL a16w4 heuristic, which reads
    # them; else CK-Tile split-K, on the bf16 activations legacy keeps for interleaved
    # gate/up (the smallest batches). The a16w4 path takes no other interleaved SiLU
    # key (`a16w4.takes`): legacy's CK branch has no bf16 x fp4 instance.
    Entry(
        "a16w4_silu_interleave",
        match(
            arch=GFX950,
            quant_type=QuantType.per_1x32,
            act_dtype=dtypes.bf16,
            w1_dtype=dtypes.fp4x2,
            activation="silu",
            gate_mode=GateMode.INTERLEAVE,
        ),
        regions=[
            Region(when(flydsl_mxfp4=True), prefer=[FLYDSL_2STAGE]),
            Region(
                when(flydsl_mxfp4=False, cktile_split_k=True), prefer=[CKTILE_2STAGE]
            ),
        ],
    ),
    # get_2stage_cfgs without a tuned row, mxfp8 activations into MXFP4 weights (a8w4),
    # Silu or SiTUv2: the heuristic FlyDSL fallback (gate/up interleaved). The a8w4 path
    # takes no other interleaved problem, and legacy raises for gate/up that FlyDSL's
    # fp8 stage 1 does not read (CK has no kernel for it on gfx950). On gfx942 (gate/up
    # separated: the path takes no other) legacy runs CK or CK-Tile split-K instead.
    Entry(
        "a8w4",
        match(
            arch={GFX942, GFX950},
            quant_type=QuantType.per_1x32,
            act_dtype=FP8,
            w1_dtype=dtypes.fp4x2,
            activation={"silu", "situv2"},
        ),
        regions=[
            Region(when(flydsl_mxfp4=True), prefer=[FLYDSL_2STAGE]),
            Region(
                when(flydsl_mxfp4=False, fp8_gate_up_unsupported=True),
                legacy="fp8 activations with separated gate/up (legacy raises)",
            ),
            Region(
                when(flydsl_mxfp4=False, fp8_gate_up_unsupported=False),
                legacy=A8W4_GFX942,
            ),
        ],
    ),
    # The same with Swiglu: CK-Tile for gate/up interleaved, which it takes ahead of the
    # FlyDSL fallback; legacy raises for gate/up FlyDSL's fp8 stage 1 does not read, but
    # on gfx942, where it runs CK-Tile or CK.
    Entry(
        "a8w4_swiglu",
        match(
            arch={GFX942, GFX950},
            quant_type=QuantType.per_1x32,
            act_dtype=FP8,
            w1_dtype=dtypes.fp4x2,
            activation="swiglu",
        ),
        regions=[
            Region(when(cktile_interleaved_swiglu=True), prefer=[CKTILE_2STAGE]),
            Region(
                when(cktile_interleaved_swiglu=False, fp8_gate_up_unsupported=True),
                legacy="fp8 activations with separated gate/up (legacy raises)",
            ),
            Region(
                when(cktile_interleaved_swiglu=False, fp8_gate_up_unsupported=False),
                legacy=A8W4_GFX942,
            ),
        ],
    ),
    # get_2stage_cfgs without a tuned row, mxfp8 activations and weights: the heuristic
    # FlyDSL fallback (gate/up interleaved); legacy raises for gate/up that FlyDSL's fp8
    # stage 1 does not read (CK's MXFP8 module does not build), and runs the CK branch
    # for the rest. On gfx1250 MXFP4 activations into MXFP8 weights take the same
    # fallback (`afp4_wfp8`), and the CK branch the rest, g1u0 included (todo 5.164).
    Entry(
        "mxfp8",
        match(
            quant_type=QuantType.per_1x32,
            act_dtype=FP8 | {dtypes.fp4x2},
            w1_dtype=FP8,
        ),
        regions=[
            Region(when(flydsl_mxfp4=True), prefer=[FLYDSL_2STAGE]),
            Region(
                when(flydsl_mxfp4=False, fp8_gate_up_unsupported=True),
                legacy="fp8 activations with separated gate/up (legacy raises)",
            ),
        ],
        otherwise=[CK_2STAGE],
    ),
    # get_2stage_cfgs without a tuned row on gfx1250, for the calls its grouped branch
    # does not serve (todo 5.164), MXFP4 or mxfp8 activations into MXFP4 weights, gate
    # and up interleaved or g1u0, Silu, Gelu or SiTUv2: the heuristic FlyDSL fallback
    # (interleaved gate/up, read as separated by the MXFP4-activation kernels); else
    # CK-Tile split-K; else the CK branch, g1u0 and doweight_stage1 included (read as
    # gate and up, interleaved w1 as separated: todo 5.3, 5.8). No MXMOE fallback:
    # it needs gate and up separated, for which legacy raises there.
    Entry(
        "mxfp4_gfx1250",
        match(
            arch=GFX1250_FAMILY,
            quant_type=QuantType.per_1x32,
            act_dtype=FP8 | {dtypes.fp4x2},
            w1_dtype=dtypes.fp4x2,
            activation={"silu", "gelu", "situv2"},
        ),
        regions=[
            Region(when(flydsl_mxfp4=True), prefer=[FLYDSL_2STAGE]),
            Region(
                when(flydsl_mxfp4=False, cktile_split_k=True), prefer=[CKTILE_2STAGE]
            ),
        ],
        otherwise=[CK_2STAGE],
    ),
    # The same with Swiglu: CK-Tile's interleaved Swiglu branch, ahead of the FlyDSL
    # fallback, which it leaves no call there (it hands over only gate and up
    # separated); else CK-Tile (split-K, or the branch every Swiglu key without a
    # kernelName1 takes), doweight_stage1 included (it faults on gfx950, todo 5.162).
    Entry(
        "mxfp4_swiglu_gfx1250",
        match(
            arch=GFX1250_FAMILY,
            quant_type=QuantType.per_1x32,
            act_dtype=FP8 | {dtypes.fp4x2},
            w1_dtype=dtypes.fp4x2,
            activation="swiglu",
        ),
        regions=[
            Region(when(cktile_interleaved_swiglu=True), prefer=[CKTILE_2STAGE]),
        ],
        otherwise=[CKTILE_2STAGE],
    ),
    # get_2stage_cfgs without a tuned row, bf16 activations into int4 weights (a16wi4):
    # the untuned a16wi4 FlyDSL fallback, ahead of every other heuristic.
    Entry(
        "a16wi4",
        match(quant_type=QuantType.per_1x32, w1_dtype=dtypes.i4x2),
        otherwise=[FLYDSL_2STAGE],
    ),
    # FHMoE (`fhmoe_`): get_2stage_cfgs without a tuned row resolves the key as without
    # the shared expert, then `_use_fhmoe_wrappers` raises unless the plan is FlyDSL
    # 2-stage: the heuristic FlyDSL fallback where `use_mxfp4_flydsl` holds, run with
    # the FHMoE stages; legacy raises for every other default branch.
    Entry(
        "fhmoe",
        match(shared="fused_row"),
        regions=[
            Region(when(flydsl_mxfp4=True), prefer=[FHMOE_2STAGE]),
            Region(
                when(flydsl_mxfp4=False),
                legacy="not FlyDSL 2-stage (FHMoE raises)",
            ),
        ],
    ),
)
