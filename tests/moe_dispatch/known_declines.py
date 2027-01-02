# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Keys a v2 path takes and declines although the legacy code runs them, with reasons.

The coverage report (gaps) and the differential (every decline) fail on any other such
key. An entry names the paths, a regular expression searched in the resolver's decline
reason, the problems it covers and why (with the todo it is tracked under); the reports
print the count per entry. Declined keys keep running on the legacy code, so a path that
graduates with them still runs them there. As in `known_unclaimed.py`, an entry is
ported (the path runs its keys, and the entry goes) or kept as a legacy bug; `triage`:
"pending" until that is decided, then "port" or "legacy bug".

NOTE: part of the aiter.moev2 migration (under active development, not graduated).
Please coordinate changes with the moev2 owners (@qli88). See aiter/moev2/README.md.

Golden snapshots: after an intended change to legacy MoE dispatch, run
`python tests/moe_dispatch/snapshot.py --update` and paste the changes it prints into
the PR.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Known:
    name: str
    paths: frozenset
    reason: str  # searched (`re.search`) in the resolver's decline reason
    holds: Callable  # (problem) -> bool
    why: str
    triage: str = "pending"
    # Holds only where the path has a plan for the problem at Swiglu's built-in 7.0: its
    # clamp alone leaves none (`_feasible_at_7`).
    clamp_only: bool = False


def _padded(problem):
    return bool(problem.layout.hidden_pad or problem.layout.intermediate_pad)


def _g1u0_outside_fmoe_1stage(problem):
    from aiter.moev2.dispatch.ranking import _fmoe_1stage

    return not problem.layout.g1u1 and not _fmoe_1stage(problem)


def _no_1stage_kernel_for(problem):
    from aiter.moev2.segments.asm import AsmFmoe1Stage

    return bool(
        problem.features & {"bias1", "bias2"}
        or _padded(problem)
        or problem.extras.get("exclude_mxmoe")
        or (problem.activation.kind == "gelu" and not AsmFmoe1Stage().accepts(problem))
    )


def _silu_clamp(problem):
    return (
        problem.activation.kind == "silu"
        and problem.activation.swiglu_limit is not None
    )


def _swiglu_clamp_not_7(problem):
    from aiter.ops.moe_limits import SWIGLU_DEFAULT_LIMIT

    return (
        problem.activation.kind == "swiglu"
        and problem.activation.swiglu_limit != SWIGLU_DEFAULT_LIMIT
    )


def _clamp_ck_skips(problem):
    """A clamp CK stage 1 does not apply to bf16: SiLU, or Swiglu other than 7.0."""
    return _silu_clamp(problem) or _swiglu_clamp_not_7(problem)


def _unshuffled(problem):
    return not problem.any_shuffled


def _interleaved(problem):
    from aiter.ops.flydsl.moe_common import GateMode

    return problem.gate_mode == GateMode.INTERLEAVE


_NO_PLAN = r"(^no feasible plan|: no listed structure is feasible)$"
_NO_PLAN_OR_ROW = (
    r"(^no feasible plan$|: no listed structure is feasible$|^no segments run )"
)
# The rows whose kernels take no padding: MXMOE stage 1, layout-v2 FlyDSL or CK stage 2.
_UNPADDED_ROW = (
    r"^no segments run kernelName1=(flydsl_mxmoe_|\S+, "
    r"kernelName2=(flydsl_moe2_layout_|moe_ck2stages_))"
)
_MXFP4_PATHS = frozenset({"a16w4", "a16wi4", "a4w4", "a8w4", "mxfp8"})

KNOWN = (
    Known(
        "g1u0 on the CK or ASM 2-stage branch (5.3)",
        frozenset({"a16w16", "a8w8_ptok"}),
        r"g1u0 is not ported$",
        lambda p: not p.layout.g1u1,
        "legacy runs CK 2-stage (bf16) or ASM stage 1 + CK stage 2 (int8), which read a "
        "g1u0 w1 as half-size gate/up: wrong output, a legacy bug no segment reproduces",
        triage="legacy bug",
    ),
    Known(
        "g1u0 keys no segment runs, outside the 1-stage fmoe keys (5.3)",
        frozenset({"a16w16", "a8w8_ptok"}),
        r"^no feasible plan$",
        _g1u0_outside_fmoe_1stage,
        "as above, on an arch without a g1u0 segment (int8 on gfx950): the resolver "
        "stops before the ranking region that names the legacy branch",
        triage="legacy bug",
    ),
    Known(
        "CK 2-stage a16w4 (1f.2)",
        frozenset({"a16w4"}),
        r"CK 2-stage a16w4 is not ported$",
        lambda p: True,
        "legacy runs CK on bf16 activations for SiTUv2 (routed weights in stage 1 or "
        "weights not preshuffled) and gate-only Relu2 (gfx942); CK has no bf16 x fp4 "
        "instance, so its dispatch raises at launch (a GPU probe), on gfx942 its "
        "fp4-weight instances have no code at all (#ifndef __gfx942__ in "
        "gen_instances.py), and SiTUv2 raises earlier in legacy's a16w4 guard: a "
        "legacy bug",
        triage="legacy bug",
    ),
    Known(
        "a16w4 GELU on CK-Tile split-K (5.151)",
        frozenset({"a16w4"}),
        r"CK-Tile split-K GELU is not ported$",
        lambda p: True,
        "legacy hands CK-Tile split-K the MXFP4 activations it quantizes for GELU; "
        "CK-Tile has no instance for them and raises at launch (a GPU probe): a "
        "legacy bug",
        triage="legacy bug",
    ),
    Known(
        "a16w4 SiLU on CK-Tile split-K (#9336)",
        frozenset({"a16w4"}),
        r"CK-Tile split-K SiLU on MXFP4 activations is not ported$",
        lambda p: True,
        "off the FlyDSL a16w4 route (an expert mask, doweight_stage1, a shape those "
        "kernels do not take), legacy quantizes SiLU's bf16 activations to MXFP4 for "
        "separated gate/up and hands them to CK-Tile split-K, which has no instance "
        "for them and raises at launch (gfx950 GPU probe: 'Unsupported scales/output "
        "dtype!', one token with an expert mask): a legacy bug",
        triage="legacy bug",
    ),
    Known(
        "CK 2-stage, padding ignored (1e.2, 5.10)",
        frozenset({"a4w4", "a8w4", "mxfp8", "a16w4"}),
        r"CK 2-stage, padding ignored is not ported$",
        _padded,
        "legacy runs CK, which takes no padding, on padded weights (a legacy bug)",
        triage="legacy bug",
    ),
    Known(
        "SiTUv2 on CK-Tile split-K or CK (1e.2)",
        frozenset({"a4w4"}),
        r"CK-Tile split-K MXFP4 or CK 2-stage SiTUv2 is not ported$",
        lambda p: True,
        "SiTUv2 past the MXMOE and FlyDSL fallbacks (doweight_stage1, weights not "
        "preshuffled, gate/up interleaved on separated weights, a shape MXMOE rejects): "
        "legacy plans CK-Tile split-K or CK 2-stage, which have no SiTUv2 kernel, and "
        "raises when it runs the plan (CK-Tile: no split-K instance for the "
        "activation; CK: its module does not build for SiTUv2)",
        triage="legacy bug",
    ),
    Known(
        "padded keys on rows of kernels without padding (5.10)",
        frozenset({"a4w4", "a8w4", "mxfp8"}),
        _UNPADDED_ROW,
        _padded,
        "the row's MXMOE, CK or layout-v2 GEMM2 kernels take no padding; legacy runs "
        "them ignoring it (a legacy bug), the segments decline padding",
        triage="legacy bug",
    ),
    Known(
        "CK-Tile alias rows outside the CK-Tile branches (5.12)",
        frozenset({"a16w4", "a4w4"}),
        r"^alias tuned row outside the CK-Tile branches$",
        lambda p: True,
        "legacy runs ASM stage 1 under the swiglu_mxfp4_bf16_cktile alias name on "
        "weights not preshuffled (it reads the alias by position)",
        triage="legacy bug",
    ),
    Known(
        "CK-Tile alias rows for a16w4 GELU (5.12, 5.151)",
        frozenset({"a16w4"}),
        r"^no segments run kernelName1=swiglu_mxfp4_bf16_cktile, ",
        lambda p: p.activation.kind == "gelu",
        "a GELU call reaches the Swiglu alias row through the activation-agnostic "
        "lookup, and legacy runs ASM stage 1 under its name, which names no GELU "
        "kernel: the wrong activation (a legacy bug); the CK-Tile segments take no "
        "GELU",
        triage="legacy bug",
    ),
    Known(
        "1-stage rows for calls the 1-stage kernels cannot serve (5.101)",
        frozenset({"a4w4", "a16w4", "a8w4", "a8w8_ptok", "a8w8_blockscale"}),
        r"^no segment runs 1-stage ",
        _no_1stage_kernel_for,
        "legacy runs the row without the call's bias or padding, or, for a Gelu call "
        "in a format `asm.fmoe_1stage` does not take (a16w4: bf16 activations into "
        "MXFP4), a SiTUv2 row whose name the tag swap drops or a SwiGLU OAI row it "
        "leaves as is, and `fmoe_g1u1` raises at launch ('No suitable kernel found', "
        "'not find kernel'; gfx950 GPU probe): a legacy bug; under "
        "AITER_BYPASS_TUNE_CONFIG legacy runs 2-stage, and v2 still declines the row "
        "first",
        triage="legacy bug",
    ),
    Known(
        "1-stage rows retargeted to a kernel the arch does not ship (5.101)",
        frozenset({"a4w4", "a16w4", "a8w4", "a8w8_ptok", "a8w8_blockscale", "a16w16"}),
        r"^no segment runs 1-stage \S+ for \w+: \w+ ships no \w+ (kernel|twin) ",
        lambda p: True,
        "legacy retargets a tuned 1-stage row of another activation by swapping the "
        "activation tag of its kernel name; where the arch ships no kernel of the "
        "swapped name, `fmoe_g1u1` raises at launch, after the dispatch the snapshot "
        "records ('not find kernel', or 'No suitable kernel found' where the swap "
        "names none and its heuristic finds none; gfx950 GPU probes): a legacy bug",
        triage="legacy bug",
    ),
    Known(
        "a bf16 clamp off CK and the untuned FlyDSL kernels (5.157)",
        frozenset({"a16w16"}),
        r"^ranking a16w16\[otherwise\]: flydsl\.gemm1, flydsl\.gemm2: no default params",
        _clamp_ck_skips,
        "CK stage 1 applies no bf16 SiLU clamp and Swiglu at 7.0 only; the untuned "
        "FlyDSL kernels that apply the others need bf16 in and out, model_dim and "
        "inter_dim multiples of 128, no bias, padding or doweight_stage1; legacy runs "
        "CK there, which raises for a SiLU clamp and runs a Swiglu one at 7.0 (a "
        "legacy bug)",
        triage="legacy bug",
    ),
    Known(
        "a SiLU clamp CK stage 1 cannot apply (5.157)",
        frozenset({"a8w8_blockscale"}),
        r": ck\.gemm1: no default params",
        _silu_clamp,
        "the clamped CK SiLU instances need inter_dim % 128 == 0; legacy skips its "
        "raise for per_1x128 and runs CK block-scale stage 1 without the clamp (it "
        "ignores the limit). The gfx942 per-token FlyDSL pipelines legacy runs by "
        "default are ranked (`flydsl_gfx942.flydsl_clamps_by_default`)",
        triage="legacy bug",
    ),
    Known(
        "a per-token SiLU clamp the default whole graph cannot run (5.161)",
        frozenset({"a8w8_ptok"}),
        r"^ranking fp8_per_token\[flydsl_clamps_by_default, m(<=|>)256\]: "
        r"flydsl942\.gemm1(_decode)?, flydsl942\.gemm2(_decode)?: no default params",
        _silu_clamp,
        "the gfx942 FlyDSL whole graph legacy runs for a per-token SiLU clamp CK stage "
        "1 cannot apply (the pipelines of `flydsl_gfx942`) takes the token count's "
        "default config, unchecked: its kernels "
        "tile model_dim by 256 (and the decode ones inter_dim by 64), and the backend "
        "runs only the config's block size and a bf16 output; elsewhere it raises at "
        "launch (a legacy bug)",
        triage="legacy bug",
    ),
    Known(
        "an MXFP4/MXFP8 clamp off the FlyDSL layouts (5.157)",
        frozenset({"a4w4", "a16w4", "a8w4", "mxfp8"}),
        r"^ranking (a4w4|a8w4|mxfp8|a16w4_swiglu|a16w4_silu|a8w4_swiglu)\[[^]]*\]: "
        r"(flydsl\.gemm1, flydsl\.gemm2: no default params|no listed structure is "
        r"feasible)",
        _clamp_ck_skips,
        "CK and CK-Tile apply no per_1x32 SiLU clamp and Swiglu at 7.0 only; the FlyDSL "
        "kernels that apply the others need preshuffled weights, no doweight_stage1, "
        "for fp8 activations gate/up interleaved or w1 tagged separated "
        "(`mxfp4.flydsl_mxfp4_runs`), for bf16 ones the a16w4 tiles "
        "(`mxfp4.flydsl_a16w4_runs`), and Opus runs tuned rows only; legacy runs CK or "
        "CK-Tile there, which raise for a SiLU clamp and run a Swiglu one at 7.0 (a "
        "legacy bug)",
        triage="legacy bug",
    ),
    Known(
        "an 8-bit Swiglu clamp other than 7.0 (5.157)",
        frozenset({"a8w8_pt", "a8w8_ptok", "a8w8_blockscale"}),
        r"(^no feasible plan$|: flydsl942\.gemm1(_decode)?, flydsl942\.gemm2(_decode)?: "
        r"no default params)",
        _swiglu_clamp_not_7,
        "CK and ASM apply Swiglu at 7.0 only, and legacy runs them for any limit (a "
        "legacy bug). The gfx942 FlyDSL pipelines the ranking lists for it apply "
        "another clamp on gfx942 only, for fnuz weights and activations in their "
        "layouts and the shapes their default config runs "
        "(`flydsl_gfx942.flydsl_applies_swiglu`); no untuned kernel does elsewhere",
        triage="legacy bug",
        clamp_only=True,
    ),
    Known(
        "MXFP4 weights not preshuffled off the CK shapes (5.158)",
        frozenset({"a4w4"}),
        r"^ranking a4w4\[[^]]*\]: ck\.gemm1, ck\.gemm2: no default params",
        _unshuffled,
        "the CK fp4 instances on weights not preshuffled launch only for model_dim and "
        "inter_dim multiples of 256 (`ck._fp4_shape_unsupported`); legacy runs CK "
        "there, which raises, or a tuned FlyDSL row, whose output is wrong (v2 "
        "discards it): a legacy bug",
        triage="legacy bug",
    ),
    Known(
        "FHMoE on weights not preshuffled (5.158)",
        frozenset({"fhmoe"}),
        r"^ranking fhmoe\[not flydsl_mxfp4\]",
        _unshuffled,
        "the FlyDSL kernels read preshuffled weights; legacy runs the tuned FlyDSL row, "
        "whose output is wrong (v2 discards it), and raises without one: a legacy bug",
        triage="legacy bug",
    ),
    Known(
        "a16w4 interleaved gate/up on FlyDSL rows (5.8)",
        frozenset({"a16w4"}),
        r"^no segments run kernelName1=flydsl_",
        _interleaved,
        "legacy runs separated-layout fp4 FlyDSL kernels on interleaved weights (a "
        "legacy bug; for SiTUv2 legacy raises first); the FlyDSL segments "
        "decline the interleaved gate mode",
        triage="legacy bug",
    ),
    Known(
        "a4w4 interleaved gate/up off MXMOE (5.8)",
        frozenset({"a4w4"}),
        rf"({_NO_PLAN_OR_ROW}|^no segment runs 1-stage |^ranking a4w4_interleave\[)",
        _interleaved,
        "legacy runs kernels without a gate mode (separated FlyDSL, CK, 1-stage ASM) "
        "on interleaved weights, or CK-Tile, which raises (a legacy bug); only the "
        "MXMOE segments take the interleaved gate mode",
        triage="legacy bug",
    ),
    Known(
        "a16w4 SiTUv2 with doweight_stage1",
        frozenset({"a16w4"}),
        _NO_PLAN_OR_ROW,
        lambda p: "doweight_stage1" in p.features and p.activation.kind == "situv2",
        "legacy's a16w4 SiTUv2 guard (`_fused_moe_impl`) raises for every such call "
        "before the dispatch the snapshot records (CK 2-stage or CK-Tile); no a16w4 "
        "segment takes doweight_stage1 (the entry below)",
        triage="legacy bug",
    ),
    Known(
        "a16w4 with doweight_stage1 (5.5, 5.70)",
        frozenset({"a16w4"}),
        _NO_PLAN_OR_ROW,
        lambda p: "doweight_stage1" in p.features,
        "legacy runs CK-Tile, whose stage 2 multiplies by the routing weights legacy "
        "leaves to stage 1 and passes as a null pointer (GPU probe: a memory fault on "
        "split-K, unshuffled and interleaved gate/up, 5.5), or tuned a16w-mix FlyDSL "
        "rows, which never apply them (GPU probe: all zeros, or 1.06 to 1.25 off the "
        "call without doweight_stage1, 5.70)",
        triage="legacy bug",
    ),
    Known(
        "a4w4 and a8w4 on CK-Tile with doweight_stage1 (5.5, 5.162)",
        frozenset({"a4w4", "a8w4"}),
        rf"({_NO_PLAN_OR_ROW}|^ranking a4w4(\[[^]]*cktile_split_k"
        r"|_swiglu\[[^]]*, doweight_stage1)\]: )",
        lambda p: "doweight_stage1" in p.features and p.arch == "gfx950",
        "legacy runs CK-Tile (its split-K default for MXFP4 activations, or a tuned "
        "`cktile_a8w4_*` stage), whose stage 2 multiplies by the routing weights legacy "
        "leaves to stage 1 and passes as a null pointer (gfx950 GPU probe: a memory "
        "fault for a4w4 Silu and Swiglu on the default, and for a8w4 Swiglu on the "
        "gptoss rows with a FlyDSL or CK-Tile stage 1; each runs without "
        "doweight_stage1)",
        triage="legacy bug",
    ),
    Known(
        "a16wi4 with doweight_stage1 (5.70, 5.103)",
        frozenset({"a16wi4"}),
        _NO_PLAN_OR_ROW,
        lambda p: "doweight_stage1" in p.features,
        "legacy runs the a16w-mix FlyDSL stages, which never apply the routing "
        "weights (stage 1 takes none, stage 2 gets none with doweight_stage1); GPU "
        "probe: all zeros, or 2 to 7 times off the call without doweight_stage1",
        triage="legacy bug",
    ),
    Known(
        "gfx942 a8w4 with a stage-1 bias",
        frozenset({"a8w4"}),
        _NO_PLAN_OR_ROW,
        lambda p: p.arch == "gfx942" and "bias1" in p.features,
        "legacy's `_g942` FlyDSL stage 1 raises NotImplementedError for any bias "
        '("gfx942 a8w4 stage1: ... no bias only"); its a16w4 stage 2 takes bias2, '
        "as v2 does (a legacy bug)",
        triage="legacy bug",
    ),
    Known(
        "fp8 activations into MXFP4 weights on gfx942 off the gfx942 kernels",
        frozenset({"a8w4"}),
        r"(: CK or CK-Tile a8w4 on gfx942 is not ported|^no feasible plan)$",
        lambda p: p.arch == "gfx942",
        "only tuned rows of the gfx942 kernels run them there (the `_g942` FlyDSL "
        "stage 1, MI325X only, the SiTUv2 1-stage ASM), which apply no stage-1 "
        "routing weights; elsewhere legacy runs CK, whose fp4 instances are compiled "
        "out of the gfx942 code (`#ifndef __gfx942__`), or CK-Tile split-K, which "
        "builds no fp8 x fp4 instance off gfx950 (a legacy bug)",
        triage="legacy bug",
    ),
)


# `LocalDispatch.relookup_decline`'s wording for a decline of the lookup after the sort.
_AFTER_SORT = re.compile(r"^the lookup after the sort declines \((.*)\)$")


def find(path_name, problem, reason):
    """The entry covering a decline of `problem` by path `path_name`, or None. A decline
    of the lookup after the sort is matched by that lookup's reason."""
    after_sort = _AFTER_SORT.match(reason)
    if after_sort is not None:
        reason = after_sort.group(1)
    for known in KNOWN:
        if (
            path_name in known.paths
            and re.search(known.reason, reason)
            and known.holds(problem)
            and (not known.clamp_only or _feasible_at_7(path_name, problem))
        ):
            return known
    return None


def _feasible_at_7(path_name, problem):
    import dataclasses

    from aiter.moev2 import paths
    from aiter.moev2.dispatch.resolver import feasible_plans
    from aiter.ops.moe_limits import SWIGLU_DEFAULT_LIMIT

    activation = dataclasses.replace(
        problem.activation, swiglu_limit=SWIGLU_DEFAULT_LIMIT
    )
    at_7 = dataclasses.replace(problem, activation=activation)
    plans, _ = feasible_plans(at_7, paths.registered()[path_name].segments)
    return bool(plans)
