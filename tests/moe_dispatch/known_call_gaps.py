# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Calls legacy runs that no v2 path takes for a reason outside the dispatch key grid.

`known_unclaimed.py` and `known_declines.py` list keys of the snapshot grid: the
`get_2stage_cfgs` arguments on the simulated archs. A path also refuses calls for what
the grid does not hold: a call argument (`quant_dtype_a`), an arch the grid does not
simulate (gfx1250, whose calls' own keys the differential checks), or an entry other
than the `fused_moe` ops (`MegaMoEGfx1250`). Those are listed here, so that deleting
legacy cannot drop them unnoticed (todo 5.165).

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


ACT_DTYPE = "quant_dtype_a on the 8-bit paths"
MEGA_GFX1250 = "MegaMoEGfx1250 calls its grouped branch does not serve"

GAPS = (
    CallGap(
        ACT_DTYPE,
        "a16w16 and the a8w8 paths take a `quant_dtype_a` naming the activation dtype "
        "legacy picks itself (the weights', fp8 for int4); legacy runs no other one "
        "right (gfx950 probes): for 8-bit weights bf16 raises (`a1_scale must be "
        "provided`; with one, no kernel), fp16 raises (per-tensor) or aborts the "
        "process (per-token, 1x128: the quant kernels have no fp16 output), another "
        "8-bit or fp4 dtype finds no kernel; unquantized weights never quantize, so "
        "legacy ignores it but keys its tuned lookup on it and drops the tuned rows",
        "legacy bug",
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
    # Legacy reads them for SiTUv2 alone, which the paths that take it apply; the
    # others ignore them, as legacy does.
    "beta": TAKEN,
    "linear_beta": TAKEN,
    "gate_mode": KEY,
    # grouped_gfx1250 takes HERD where legacy runs it; legacy raises elsewhere.
    "herd_topk": TAKEN,
    # The paths take the calls legacy runs on a deterministic pipeline (`segments.
    # deterministic`); legacy raises for the rest.
    "deterministic": TAKEN,
    # `fused_moe_prepare_stage2`'s: the token count and topk of its key.
    "config_shape": KEY,
    "expert_mask": KEY,
    "w1_scale": KEY,
    "w2_scale": KEY,
    "a1_scale": KEY,
    "a2_scale": KEY,
    "num_local_tokens": KEY,
    "bias1": KEY,
    "bias2": KEY,
    # Path nvfp4 takes the calls legacy runs on its NVFP4 MoE (gfx950); legacy raises
    # for the rest.
    "w1_global_scale": TAKEN,
    "w2_global_scale": TAKEN,
    # grouped_gfx1250 and mega_moe_gfx1250 take it; legacy raises elsewhere.
    "post_gemm2_rms_weight": TAKEN,
    # The grid holds it (`has_stage2_scatter`); on gfx1250 grouped_gfx1250 takes it
    # where legacy's grouped branch does.
    "ep_source_token_map": KEY,
    "stage2_scatter": KEY,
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
    # The simulated archs are keys; on gfx1250 the paths take the calls its grouped
    # branch leaves to the 2-stage dispatch as legacy runs them (the differential checks
    # `keys.call_only_keys`), and legacy raises for the rest.
    "arch": TAKEN,
    "cu_num": KEY,
    # Since PR 8 (todo 1.3) the paths run legacy's online tuning.
    "online_tune": TAKEN,
    "explain": TAKEN,
    "legacy_grouped_gfx1250": TAKEN,
    "gfx942_a8w4_layout": TAKEN,
    # The a16w4 SiTUv2 guard of the executor raises on it as legacy does.
    "w1_scale_gate_up_interleave": TAKEN,
    # The paths read the model's overlay of the tuned tables as legacy does
    # (`tuned_table.model_key`).
    "model_key": TAKEN,
    # Legacy raises for weights placed for the gfx1250 grouped kernels past its grouped
    # branch; the paths decline them (`local.iod_placed`).
    "iod_placed": TAKEN,
}

ENTRIES = {
    "api": KEY,
    "op": KEY,
    "fhmoe": KEY,
    # `fused_moe_prepare_stage2`'s calls, the "op" calls it makes; a whole-graph plan
    # of their key is resolved again as legacy does for them (`_staged_2stage_cfgs`).
    "stage2": KEY,
    # `CommFusedMoeRuntime.run`'s calls: the "op" call padded to the runner's bucket,
    # which its local path runs with the runner as its stage 2, on every runner.
    "comm_fused": KEY,
    "mega_gfx1250": (MEGA_GFX1250,),
    # Their paths claim every call on gfx950, the only arch legacy's kernels run on.
    "mega_v2": TAKEN,
    "mega_tp": TAKEN,
}


def find(name):
    """The `GAPS` entry named `name`, or None."""
    return next((g for g in GAPS if g.name == name), None)
