# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Keys the legacy code runs that no v2 path takes, with reasons.

The coverage report (`coverage_checks.py`) fails on any other such key and prints the
count per entry. Each entry is either ported (a path takes its keys, and the entry
goes) or, where legacy is wrong, kept as a legacy bug: from step 6.2 v2 raises
`NoImplementation` for its keys with the reason (todos 5.140, 5.141). Legacy is deleted
only once every entry left is a legacy bug. `triage`: "pending" until that is decided,
then "port" or "legacy bug".

"Legacy runs" is the snapshot's: `get_2stage_cfgs` (or `aiter.fhmoe`) picks kernels
without raising. A kernel may still refuse the call when it is launched, or ignore one
of its arguments; the snapshot does not tell.

An entry names one structural reason (an arch, a shared expert, a call no path's
formats cover), or one feature and the quant families no path takes it for. A family
is the path whose weight and activation formats the key has (`family`); a feature
variant of a key comes from its `base` key, so a new quant combination shows up there
as an unlisted key.

NOTE: part of the aiter.moev2 migration (under active development, not graduated).
Please coordinate changes with the moev2 owners (@qli88). See aiter/moev2/README.md.

Golden snapshots: after an intended change to legacy MoE dispatch, run
`python tests/moe_dispatch/snapshot.py --update` and paste the changes it prints into
the PR.
"""

from collections.abc import Callable
from dataclasses import dataclass

_EIGHT_BIT = frozenset({"a16w16", "a8w8_pt", "a8w8_ptok", "a8w8_blockscale"})
_PER_1X32 = frozenset({"a4w4", "a16w4", "a16wi4", "a8w4", "mxfp8"})
_ALL = _EIGHT_BIT | _PER_1X32
# The families whose gfx1201 keys a path takes: CK runs them there, as in legacy.
_GFX1201_CK = frozenset({"a16w16", "a8w8_blockscale"})


@dataclass(frozen=True)
class Unclaimed:
    name: str
    holds: Callable  # (problem) -> bool
    why: str
    triage: str = "pending"


def family(problem) -> str:
    """The path whose weight and activation formats `problem` has."""
    from aiter import QuantType, dtypes

    q, act, w = problem.quant_type, problem.act_in.dtype, problem.w1.dtype
    named = {
        QuantType.No: "a16w16",
        QuantType.per_Tensor: "a8w8_pt",
        QuantType.per_Token: "a8w8_ptok",
        QuantType.per_1x128: "a8w8_blockscale",
    }
    if q in named:
        return named[q]
    if q != QuantType.per_1x32:
        return str(q)
    if w == dtypes.fp8:
        return "mxfp8"
    if w != dtypes.fp4x2:
        return "a16wi4"
    return {dtypes.fp4x2: "a4w4", dtypes.fp8: "a8w4"}.get(act, "a16w4")


def _fp8():
    from aiter import dtypes

    return dtypes.fp8


def _int8_doweight(problem):
    from aiter import dtypes

    return problem.w1.dtype == dtypes.i8 and "doweight_stage1" in problem.features


def _a1_scale_dropped(problem):
    """An ignored `a1_scale` of activations already low precision (fp8), which legacy
    casts to bf16 or MX-quantizes without it."""
    from aiter.moev2.migration.local import per_1x32_scales_dropped

    return per_1x32_scales_dropped(problem)


# (feature, predicate, the families no path takes it for, why, triage); first match
# wins.
FEATURES = (
    (
        "stage-2 scatter",
        lambda p: "scatter" in p.features,
        _ALL - {"mxfp8"},
        (
            "legacy ignores stage2_scatter outside gfx1250 and deterministic=True: "
            "stage 2 writes the local output, not the peers' combine buffers"
        ),
        "legacy bug",
    ),
    (
        "bias",
        lambda p: bool(p.features & {"bias1", "bias2"}),
        _EIGHT_BIT,
        (
            "legacy drops the bias: fused_moe_2stages passes it to the kernels only "
            "for per_1x32 (_needs_swiglu_bias_support), the 1-stage launch never"
        ),
        "legacy bug",
    ),
    (
        "interleaved gate/up",
        lambda p: p.gate_mode.value == "interleave",
        _EIGHT_BIT | {"a16wi4", "a16w4"},
        (
            "legacy reads interleaved w1 as separated: CK, ASM and the separated "
            "FlyDSL kernels take no gate mode, CK-Tile faults off its interleaved "
            "Swiglu branch (a GPU probe; 5.8); a16w4 SiLU is taken where legacy runs "
            "the FlyDSL a16w4 kernels or CK-Tile split-K, which read it, and CK has no "
            "bf16 x fp4 instance for the rest (gfx950 GPU probe: 'Unsupported kernel "
            "config for moe heuristic dispatch')"
        ),
        "legacy bug",
    ),
    (
        "bias with SiLU",
        lambda p: bool(p.features & {"bias1", "bias2"}) and p.activation.kind == "silu",
        {"a16w4"},
        (
            "legacy's a16w4 guard raises for it where the FlyDSL a16w4 SiLU route "
            "takes the shape (`executor.a16w4_unsupported`, #9336); elsewhere its CK "
            "branch drops the bias (no has_bias in its metadata) and its CK-Tile "
            "split-K builds bias instances for Swiglu only"
        ),
        "legacy bug",
    ),
    (
        "g1u0 with a gated activation",
        lambda p: not p.layout.g1u1 and p.activation.kind != "relu2",
        _ALL - {"a16w16", "a8w4", "mxfp8"},
        (
            "legacy reads a gate-only w1 as gate and up halves: CK and FlyDSL take "
            "N = w1.size(1) / 2, the ASM stage 1 is g1u1 only, CK-Tile is gate-only "
            "for Relu2 alone (5.3)"
        ),
        "legacy bug",
    ),
    (
        "GELU",
        lambda p: p.activation.kind == "gelu",
        {"a16wi4"},
        "legacy's FlyDSL stage 1 raises for it at launch (Silu, Swiglu, SiTUv2 only)",
        "legacy bug",
    ),
    (
        "GELU (gfx942)",
        lambda p: p.activation.kind == "gelu" and p.arch == "gfx942",
        {"a16w4"},
        (
            "legacy quantizes the activations to MXFP4 and runs CK's fp4 x fp4 "
            "instances, which have no gfx942 code (gen_instances.py wraps every "
            "fp4-weight instance in #ifndef __gfx942__), or CK-Tile split-K, which "
            "raises for MXFP4 activations: no kernel runs it there"
        ),
        "legacy bug",
    ),
    (
        "SiLU (gfx942)",
        lambda p: p.activation.kind == "silu" and p.arch == "gfx942",
        {"a16w4"},
        (
            "the FlyDSL a16w4 SiLU route is gfx950's (#9336); legacy quantizes the "
            "activations to MXFP4 and runs CK's fp4 x fp4 instances, or CK-Tile "
            "split-K, whose fp4-weight instances are all compiled out of the gfx942 "
            "code (#ifndef __gfx942__ in both gen_instances.py): no kernel runs it "
            "there"
        ),
        "legacy bug",
    ),
    (
        "int8 with doweight_stage1",
        _int8_doweight,
        {"a8w8_pt", "a8w8_ptok"},
        (
            "legacy's ASM stage 1 has no int8 kernel that applies the routing "
            "weights: get_cfg raises at launch"
        ),
        "legacy bug",
    ),
    (
        "fp8 activations whose a1_scale no kernel reads",
        _a1_scale_dropped,
        {"a16w4", "a16wi4", "a4w4"},
        (
            "legacy drops the a1_scale of fp8 activations not in the GEMM1 format: "
            "a16w4 and a16wi4 cast them to bf16 without it (GPU probe: 36.6 to 21,933 "
            "relative error from the bf16 call, 5.103), a4w4 quantizes them with the "
            "MX quant kernels that take no fp8 input (which abort the process in the "
            "FHMoE probe, 5.28)"
        ),
        "legacy bug",
    ),
)


def _gfx1201_int8(problem):
    from aiter import dtypes

    return problem.arch == "gfx1201" and problem.w1.dtype == dtypes.i8


KNOWN = (
    Unclaimed(
        "per_1x32 on gfx1201 (1b.2)",
        lambda p: p.arch == "gfx1201" and family(p) in _PER_1X32,
        (
            "legacy picks CK, CK-Tile, FlyDSL or MXMOE kernels none of which runs on "
            "gfx1201: CK's MX MoE kernels build empty off gfx9 and gfx125, CK-Tile's "
            "bf16 16x16x32 MFMA off gfx950 (no output written), the FlyDSL and MXMOE "
            "kernels need MFMA (gfx1201 has WMMA only)"
        ),
        "legacy bug",
    ),
    Unclaimed(
        "int8 on gfx1201 (1b.2)",
        _gfx1201_int8,
        "legacy runs ASM stage 1, which has no gfx1201 kernels (hsa/ has none)",
        "legacy bug",
    ),
    Unclaimed(
        "CK MoE on gfx1201 (1b.2)",
        lambda p: p.arch == "gfx1201" and family(p) not in _GFX1201_CK,
        "CK MoE is not supported on gfx1201: legacy runs CK 2-stage there for fp8 "
        "per-tensor, per-token and fp8 x int4, which aiter does not support on gfx1201 "
        "and no row tuned there runs (v2 runs CK there for bf16/fp16 and 1x128 fp8 "
        "alone, as legacy does, from a tuned row or with its defaults; only #4815's "
        "rows tuned on gfx1201 were measured working)",
        "legacy bug",
    ),
    Unclaimed(
        "MXFP4 activations on gfx942",
        lambda p: p.arch == "gfx942" and family(p) == "a4w4",
        "legacy picks gfx950-only kernels: FlyDSL and MXMOE issue the scaled MFMA "
        "(`mfma_scale_f32_16x16x128_f8f6f4`), and the CK and CK-Tile fp4 instances "
        "are compiled out of the gfx942 code (`#ifndef __gfx942__`)",
        "legacy bug",
    ),
    Unclaimed(
        "MXFP8 weights on gfx942",
        lambda p: p.arch == "gfx942" and family(p) == "mxfp8",
        "legacy picks gfx950-only kernels: FlyDSL issues the scaled MFMA, and CK's "
        "MXFP8 module does not build (5.78)",
        "legacy bug",
    ),
    Unclaimed(
        "fp8 activations into MXFP4 weights on gfx942 off the gfx942 kernels",
        lambda p: p.arch == "gfx942" and family(p) == "a8w4",
        "the gfx942 kernels (the `_g942` FlyDSL stage 1, the SiTUv2 1-stage ASM) read "
        "g1u1 gate/up separated; for interleaved, g1u0 or GELU legacy runs FlyDSL's "
        "gfx950 fp8 stage 1, which raises on gfx942, or CK or CK-Tile, which build no "
        "fp4 instance for gfx942, and it ignores stage-2 scatter",
        "legacy bug",
    ),
    Unclaimed(
        "the shared expert with fp8 hidden states and no a1_scale (5.28)",
        lambda p: p.shared is not None
        and p.in_dtype == _fp8()
        and "a1_scale" not in p.features,
        "legacy aborts the process: the FlyDSL FHMoE plan quantizes the activations "
        "with MX quant kernels that take no fp8 input (a GPU probe: SIGABRT, "
        "fused_mx_quant_moe_sort_kernel or dynamic_per_group_scaled_quant_kernel not "
        "implemented for dtype fp8, both gate layouts, M 1 to 2048; with an a2_scale, "
        "which no kernel reads, too: M 64, both gate layouts)",
        "legacy bug",
    ),
    Unclaimed(
        "the shared expert with fp8 activations whose a1_scale no kernel reads (5.28)",
        lambda p: p.shared is not None and _a1_scale_dropped(p),
        "fhmoe_ quantizes fp8 activations to MXFP4 (gate and up separated) with MX "
        "quant kernels that take no fp8 input: the process aborts, as without the "
        "scale (the entry above)",
        "legacy bug",
    ),
    *(
        Unclaimed(
            f"{feature} on {name}",
            lambda p, holds=holds, name=name: family(p) == name and holds(p),
            why,
            triage,
        )
        for feature, holds, names, why, triage in FEATURES
        for name in sorted(names)
    ),
)


def find(problem):
    """The entry covering `problem`, a key no path takes, or None."""
    return next((u for u in KNOWN if u.holds(problem)), None)
