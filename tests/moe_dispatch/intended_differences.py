# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Keys whose v2 dispatch differs from the legacy one, by design or because legacy's rule
is not ported yet, with reasons.

The CPU differential (`differential.compare`) compares every claimed key's plan and log
lines with legacy's, and `key_checks` the legacy dispatch of a key with that
of its problem's `legacy_key()`; a key that differs passes only where an entry here
holds, and the reports print the count per entry. Legacy is not the oracle for these
keys: the GPU differential checks them against the torch reference instead (its cases
with "reference", `tests/moe_dispatch/gpu_differential.py`).

NOTE: part of the aiter.moev2 migration (under active development, not graduated).
Please coordinate changes with the moev2 owners (@qli88). See aiter/moev2/README.md.
"""

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Intended:
    name: str
    holds: Callable  # (problem, the caller's swiglu_limit) -> bool
    why: str


def _silu_clamp(problem, limit):
    return (
        problem.activation.kind == "silu"
        and problem.activation.swiglu_limit is not None
    )


def _swiglu_limit_rerouted(problem, limit):
    from aiter.fused_moe import _can_reroute_bf16_to_a16wmix

    if problem.activation.kind != "swiglu":
        return False
    features, layout = problem.features, problem.layout
    return _can_reroute_bf16_to_a16wmix(
        gfx=problem.arch,
        model_dim=problem.shape.model_dim,
        inter_dim=problem.shape.inter_dim,
        dtype=problem.out_dtype,
        q_dtype_a=problem.act_in.dtype,
        q_dtype_w=problem.w1.dtype,
        q_type=problem.quant_type,
        activation=problem.activation.activation,
        is_shuffled=problem.fully_shuffled,
        use_g1u1=layout.g1u1,
        doweight_stage1="doweight_stage1" in features,
        swiglu_limit=limit,
        has_stage1_bias="bias1" in features,
        hidden_pad=layout.hidden_pad,
        intermediate_pad=layout.intermediate_pad,
    )


def _swiglu_clamp_not_7(problem, limit):
    from aiter.ops.moe_limits import SWIGLU_DEFAULT_LIMIT

    return (
        problem.activation.kind == "swiglu"
        and problem.activation.swiglu_limit != SWIGLU_DEFAULT_LIMIT
    )


def _flydsl_row_unshuffled(problem, limit):
    from aiter import QuantType, dtypes

    return (
        problem.quant_type == QuantType.per_1x32
        and problem.act_in.dtype == problem.w1.dtype == dtypes.fp4x2
        and not problem.any_shuffled
    )


def _gfx942_blockscale_row(problem, limit):
    """A call the gfx942 FP8 block-scale FlyDSL whole graph is tuned for, with an input
    or a mode besides the row's own (a plain call must dispatch as legacy does)."""
    from aiter import ActivationType, QuantType, dtypes
    from aiter.moev2.dispatch import tuned_table
    from aiter.ops.flydsl.moe_common import GateMode

    if problem.arch != "gfx942" or problem.quant_type != QuantType.per_1x128:
        return False
    layout = problem.layout
    plain = (
        not problem.features - {"doweight_stage1"}
        and problem.fully_shuffled
        and problem.gate_mode is GateMode.SEPARATED
        and layout.gate_up_interleave is not True
        and problem.in_dtype in (None, dtypes.bf16)
        and problem.activation.activation == ActivationType.Silu
        and not (layout.hidden_pad or layout.intermediate_pad)
    )
    cells = None if plain else tuned_table.lookup(problem).cells
    name = "" if cells is None else str(cells.get("kernelName1", ""))
    return name.startswith("impl__flydsl_gfx942_fp8_blockscale__")


def _swiglu_limit_zero(problem, limit):
    return problem.activation.kind == "swiglu" and limit == 0


def _ignored_limit(problem, limit):
    gated = problem.activation.kind in ("silu", "swiglu") and problem.layout.g1u1
    return bool(limit) and not gated


KNOWN = (
    Intended(
        "a SiLU clamp (5.157)",
        _silu_clamp,
        "the segments' caps decide which kernels clamp it (`Cap.clamps`: CK stage 1 "
        "without split-K, FlyDSL, MXMOE, Opus, the per-token and 1x128 gfx942 whole "
        "graphs), and a tuned row whose kernels cannot is discarded; legacy's own steps "
        "(the 1-stage block_m on CK, its row discard and raise wording, the a16wmix "
        "reroute's log lines) are not ported",
    ),
    Intended(
        "a Swiglu limit legacy reroutes bf16 for (5.157)",
        _swiglu_limit_rerouted,
        "None and 0 are its 7.0 (`moe_limits.activation_clamp`), so 7.0 runs as None "
        "does, on CK, which applies it; legacy reads the value: a finite one reroutes "
        "bf16 to the a16wmix FlyDSL kernels (`_can_reroute_bf16_to_a16wmix`, 7.0 too). "
        "Any other Swiglu limit but 0 and inf dispatches as legacy does",
    ),
    Intended(
        "a Swiglu clamp other than 7.0 (5.157)",
        _swiglu_clamp_not_7,
        "CK, CK-Tile and ASM build in Swiglu's 7.0; where legacy runs them for another "
        "limit (a finite one, or inf: no clamp), so at 7.0 (a legacy bug), v2 runs the "
        "kernels that apply the call's clamp (FlyDSL), or declines (known_declines.py)",
    ),
    Intended(
        "a Swiglu limit of 0 (5.157)",
        _swiglu_limit_zero,
        "it is the 7.0 (`moe_limits.activation_clamp`) the SwiGLU OAI FLAT ASM kernel "
        "clamps at; legacy discards that tuned 1-stage row as an unsupported limit",
    ),
    Intended(
        "a limit on another activation or a g1u0 call (5.157)",
        _ignored_limit,
        "the problem has no clamp there (`moe_limits.activation_clamp`), so it runs as "
        "without the limit; legacy reads the value (it declines MXMOE for a SiTUv2 "
        "limit, and passes a g1u0 SiLU one to its kernels)",
    ),
    Intended(
        "a tuned FlyDSL row for MXFP4 on weights not preshuffled (5.158)",
        _flydsl_row_unshuffled,
        "the per_1x32 FlyDSL kernels read preshuffled weights (their untuned "
        "heuristics run only on them); legacy runs the row, warning that its output may "
        "be wrong, which it is (checked against the torch reference); v2 discards it "
        "and runs the default heuristics (CK, right on such weights for fp4 "
        "activations), as legacy does an inline-sort row",
    ),
    Intended(
        "a gfx942 FP8 block-scale FlyDSL row and more than its plain call (not ported)",
        _gfx942_blockscale_row,
        "legacy asks the backend which calls it runs (`dispatch_unsupported_reason`, "
        "#9366); v2 still applies the rules of the other gfx942 whole graphs "
        "(`segments/whole_graph.py`), so it discards the row for Gelu, EP, "
        "num_local_tokens and fp8 inputs without scales, which legacy runs on it, runs "
        "it for interleaved gate/up weights, which legacy does not, and words the "
        "warnings differently. A gap of v2, to close before the path graduates",
    ),
)


def find(problem, limit):
    """The entry covering a difference on `problem`, whose caller set `limit` (the
    key's swiglu_limit), or None."""
    return next((entry for entry in KNOWN if entry.holds(problem, limit)), None)
