# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Calls legacy runs that no v2 path takes for a reason outside the dispatch key grid.

`known_unclaimed.py` and `known_declines.py` list keys of the snapshot grid: the
`get_2stage_cfgs` arguments on the simulated archs. A path also refuses calls for what
the grid does not hold: a call argument (`deterministic`), state besides the arguments
(a registered presort), an arch the grid does not simulate (gfx1250), or an entry other
than the `fused_moe` ops (`CommFusedMoeRuntime.run`). Those are listed here, so that
deleting legacy cannot drop them unnoticed (todo 5.165).

Every input of a path's decision is classified: each parameter of the entry functions
(`PARAMS`, the names of `call_cache.PARAMS`), each field of `call_cache.STATE` (`STATE`)
and each entry of `paths.ENTRIES` (`ENTRIES`), as
- `KEY`: the grid holds it; the coverage report judges the values it lists, and a new
  value enters the grid as a key combination;
- `TAKEN`: a path takes every value legacy runs, and legacy raises for the rest;
- the names of the `GAPS` entries for the values no path takes (any other value is
  `KEY` or `TAKEN`).
`tests/test_moev2_coverage.py` fails on an unclassified input (a new legacy argument
included) and on a gap whose probe a path now takes (it is ported: the entry goes); the
coverage report prints the entries with their triage. As for the other two lists,
legacy is deleted only once every entry left is a legacy bug, for which v2 raises from
step 6.2.

NOTE: part of the aiter.moev2 migration (under active development, not graduated).
Please coordinate changes with the moev2 owners (@qli88). See aiter/moev2/README.md.
"""

from dataclasses import dataclass

KEY = "key"
TAKEN = "taken"


@dataclass(frozen=True)
class CallGap:
    name: str
    why: str
    triage: str  # "pending", "port" or "legacy bug"
    todo: str


DETERMINISTIC = "deterministic mode"
PRESORT = "a registered presort"
NVFP4 = "NVFP4 global scales"
ACT_DTYPE = "quant_dtype_a on the 8-bit paths"
SITU_PARAMS = "SiTUv2 parameters on the 8-bit paths"
GFX1250 = "gfx1250 outside the grouped branch"
SCATTER_GFX1250 = "stage-2 scatter in a gfx1250 fused_moe call"
COMM_FUSED = "CommFusedMoeRuntime calls without a v2 comm_fused plan"
MEGA_GFX1250 = "MegaMoEGfx1250 calls its grouped branch does not serve"

GAPS = (
    CallGap(
        DETERMINISTIC,
        "legacy runs a fixed batch-invariant pipeline before its tuned dispatch: "
        "FlyDSL MXFP4 on gfx950, FlyDSL FP8 block-scale or per-channel and BF16 "
        "(#10041) on gfx942; no path has them (`local.why_not`: deterministic=True)",
        "port",
        "5.165",
    ),
    CallGap(
        PRESORT,
        "legacy uses the routing sort a caller registers (`register_presorted_moe`) "
        "in place of its own; every path refuses the call while one is registered",
        "port",
        "5.165",
    ),
    CallGap(
        NVFP4,
        "with fp4x2 weights `get_2stage_cfgs` picks the gfx950 NVFP4 MoE "
        "(`aiter.ops.moe_nvfp4`); the per_1x32 paths and grouped_gfx1250 refuse the "
        "scales, and the grid has no global-scale variant",
        "port",
        "5.165",
    ),
    CallGap(
        ACT_DTYPE,
        "a16w16 and the a8w8 paths refuse any `quant_dtype_a` (`act_dtype_arg`), even "
        "the activation dtype legacy would pick itself; legacy dispatches with it. "
        "Per value: port where a path takes that combination, else legacy bug",
        "pending",
        "5.165",
    ),
    CallGap(
        SITU_PARAMS,
        "a16w16 and the a8w8 paths refuse `beta` and `linear_beta` (`act_params`); "
        "legacy reads them for SiTUv2 alone (`_normalize_mxfp4_activation_params`), "
        "which those paths do not take, so it ignores them, as it does a limit an "
        "activation does not read, which v2 takes since PR 6",
        "port",
        "5.165",
    ),
    CallGap(
        GFX1250,
        "the grid does not simulate gfx1250 (`arch_sim.CALL_ONLY_ARCHS`): for a call "
        "its grouped branch does not serve (g1u0, formats the grouped kernel "
        "declines) legacy runs its 2-stage dispatch, and no local path lists gfx1250. "
        "Not triaged: which of those kernels run on gfx1250",
        "pending",
        "5.165",
    ),
    CallGap(
        SCATTER_GFX1250,
        "grouped_gfx1250 refuses `ep_source_token_map`, so a `fused_moe` call with "
        "`stage2_scatter` on gfx1250 runs legacy's grouped branch; MegaMoEGfx1250's "
        "own nested call goes with path mega_moe_gfx1250, which replaces it",
        "pending",
        "5.165",
    ),
    CallGap(
        COMM_FUSED,
        "path comm_fused claims only a8w4 calls whose token bucket has a comm_fused "
        "row in v2's tuned table; the legacy runtime runs the others",
        "pending",
        "5.165",
    ),
    CallGap(
        MEGA_GFX1250,
        "when `grouped_gemm_gfx1250_a8w4` does not serve the nested call, legacy "
        "falls through to its 2-stage dispatch, which ignores the scatter: the "
        "peers' combine buffers are never written (5.40, 5.145)",
        "legacy bug",
        "5.40",
    ),
)

PARAMS = {
    "hidden_states": KEY,
    "topk_ids": KEY,
    "w1": KEY,
    "w2": KEY,
    "activation": KEY,
    "quant_type": KEY,
    # Legacy raises unless it equals `quant_type`, which the paths take.
    "quant_type_a": TAKEN,
    "quant_dtype_a": (ACT_DTYPE,),
    "quant_dtype_a2": KEY,
    "doweight_stage1": KEY,
    "block_size_M": KEY,
    "dtype": KEY,
    "hidden_pad": KEY,
    "intermediate_pad": KEY,
    "swiglu_limit": KEY,
    "beta": (SITU_PARAMS,),
    "linear_beta": (SITU_PARAMS,),
    "gate_mode": KEY,
    # grouped_gfx1250 takes HERD where legacy runs it; legacy raises elsewhere.
    "herd_topk": TAKEN,
    "deterministic": (DETERMINISTIC,),
    "expert_mask": KEY,
    "w1_scale": KEY,
    "w2_scale": KEY,
    "a1_scale": KEY,
    "a2_scale": KEY,
    "num_local_tokens": KEY,
    "bias1": KEY,
    "bias2": KEY,
    "w1_global_scale": (NVFP4,),
    "w2_global_scale": (NVFP4,),
    # grouped_gfx1250 and mega_moe_gfx1250 take it; legacy raises elsewhere.
    "post_gemm2_rms_weight": TAKEN,
    "ep_source_token_map": (SCATTER_GFX1250,),
    "stage2_scatter": (SCATTER_GFX1250,),
    "shared_w1": KEY,
    "shared_w2": KEY,
    "shared_w1_scale": KEY,
    "shared_w2_scale": KEY,
    "shared_expert_id": TAKEN,
    "topk_weight": TAKEN,
    "output": TAKEN,
    "moe_sorting_dispatch_policy": TAKEN,
    "splitk": TAKEN,
    "herd_routed_scaling_factor": TAKEN,
    "post_gemm2_rms_eps": TAKEN,
    "post_gemm2_rms_zero_centered": TAKEN,
    "clamp_shared": TAKEN,
    "ep_arena_handle": TAKEN,
    "ep_combine_input_offset": TAKEN,
    "ep_slot_stride_bytes": TAKEN,
    "ep_max_tokens_per_rank": TAKEN,
    "ep_world_size": TAKEN,
    "ep_combine_quant": TAKEN,
}

STATE = {
    "arch": (GFX1250,),
    "cu_num": KEY,
    # Since PR 8 (todo 1.3) the paths run legacy's online tuning.
    "online_tune": TAKEN,
    "explain": TAKEN,
    "presort_registered": (PRESORT,),
    "legacy_grouped_gfx1250": TAKEN,
    "gfx942_a8w4_layout": TAKEN,
    # The a16w4 SiTUv2 guard of the executor raises on it as legacy does.
    "w1_scale_gate_up_interleave": TAKEN,
}

ENTRIES = {
    "api": KEY,
    "op": KEY,
    "fhmoe": KEY,
    "comm_fused": (COMM_FUSED,),
    "mega_gfx1250": (MEGA_GFX1250,),
    # Their paths claim every call on gfx950, the only arch legacy's kernels run on.
    "mega_v2": TAKEN,
    "mega_tp": TAKEN,
}


def find(name):
    """The `GAPS` entry named `name`, or None."""
    return next((g for g in GAPS if g.name == name), None)
