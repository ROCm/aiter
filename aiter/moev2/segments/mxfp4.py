# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Segments of the MXFP4 (`per_1x32` fp4) FlyDSL kernels: FlyDSL 2-stage and MXMOE.

Which buffers a stage writes depends on its kernel name (a fused fp4 output, the v2
scales of a layout GEMM2, the MXMOE scales), so each kind is its own segment and
the boundary check keeps the legacy pairings: a FlyDSL stage 1 is followed by
`quant.inter` (`flydsl.gemm1`) or writes the fp4 intermediate itself
(`flydsl.gemm1_q`, `flydsl.gemm1_layout`); a layout GEMM2 with the scatter epilog and
MXMOE read the auxiliary sort (`sort.aux`); MXMOE stage 1 reads the activations
`quant.a1` quantized (`mxmoe.gemm1`) or quantizes them itself (`mxmoe.gemm1_raw`,
`mxmoe.gemm1_unsorted`).

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

import dataclasses
import functools
import itertools
from dataclasses import replace

import aiter
from aiter import ActivationType, QuantType, dtypes
from aiter.ops.flydsl.moe_common import (
    DEFAULT_SITUV2_BETA,
    DEFAULT_SITUV2_LINEAR_BETA,
    GateMode,
    get_flydsl_activation_name,
)
from aiter.ops.flydsl.mxfp4_kname import (
    MXFP4_G1_VARIANTS,
    _is_mxfp4_kname,
    _parse_mxfp4_g1_kname,
    native_scale_layout_for,
    parse_flydsl_v2_gemm2_kernel,
    parse_g2_kname_any,
)
from aiter.ops.opus import moe_stage2_a8w4 as _opus_a8w4

from ..archs import GFX942, GFX950, GFX1250_FAMILY
from ..dispatch import kernel_names, overrides
from ..dispatch.buf import CALL_INPUT, Buf
from ..dispatch.ops import Op
from ..problem import FrozenMap, ScaleSpec, scale_spec
from .base import (
    RUNTIME_CLAMPS,
    Cap,
    DefaultKernels,
    Params,
    RowRejection,
    UntunedFallback,
    with_clamps,
)
from .ck import a16w16_caps, with_gfx1250
from .defaults import BLOCK_SIZE_M, TUNE_BLOCK_MS, default_nt, tunable
from .flydsl import (
    _a16w4_flydsl_row_takes_bias,
    _can_reroute_mxfp4_to_flydsl,
    _check_reduction_routes,
    _flydsl_mxfp4_layout_is_compatible,
    _flydsl_stage1_layout_mismatch,
    _flydsl_stage1_wrapper,
    _flydsl_stage2_wrapper,
    _flydsl_v2_stage2_fp8_route_out,
    _flydsl_v2_stage2_wrapper,
    _get_flydsl_moe_kernels,
    _needs_swiglu_bias_support,
    _opus_a8w4_stage1_layout_mismatch,
    _stage1_inter_dim_pad,
)
from .mxmoe import (
    _is_inline_sort_cfg,
    _is_mxfp4_inline_sort,
    _make_mxfp4_metadata,
    _mxfp4_a4w4_stage1_fw,
    _mxfp4_a4w4_stage2_fw,
    _mxmoe_gemm2_sort_block_m,
    _mxmoe_opus_cfg_unsupported,
)
from .sort import Sorted, _sorted, call_params, presorted_routing, unsorted_routes
from .stage import Stage1, Stage2


def mxfp4():
    """fp4 values with one E8M0 scale per 32 (`QuantType.per_1x32`)."""
    return scale_spec(QuantType.per_1x32, dtypes.fp4x2)


def a16w4():
    """bf16 activations into MXFP4 weights: not quantized, `bf16/1x32` as `scale_spec`
    gives it."""
    return scale_spec(QuantType.per_1x32, dtypes.bf16)


def mxfp8():
    """fp8 values with one E8M0 scale per 32 (`QuantType.per_1x32`)."""
    return scale_spec(QuantType.per_1x32, dtypes.fp8)


A16W4_ARCHS = frozenset({GFX942, GFX950})
# gfx1250 runs legacy's 2-stage dispatch for the fp8-activation calls its grouped branch
# does not serve (AITER_FORCE_A8W4); those kernels are not verified there (todo 5.164).
MXFP8_ACT_ARCHS = frozenset({GFX950, *GFX1250_FAMILY})


def wi4():
    """int4 weights with one bf16 scale per 32 (`QuantType.per_1x32`, a16wi4)."""
    return scale_spec(QuantType.per_1x32, dtypes.i4x2)


# The stages read `num_local_tokens` through the sort's valid rows (the FlyDSL and
# MXMOE stage 2s also get `use_valid_token_count`). The caller's activation scales:
# `quant.a1` passes fp4 or fp8 activations and their a1_scale on; an a2_scale, and the
# a1_scale of bf16/fp16 activations (quantized dynamically or kept bf16), no kernel
# reads, as in legacy (the a1_scale legacy drops is not taken:
# `local.per_1x32_scale_dropped`).
_FEATURES = frozenset(
    {"ep_mask", "bias1", "bias2", "num_local_tokens", "act_scales", "a1_scale"}
)


def a4w4_caps(pads=False, interleave=False):
    """`pads`: the kernels take the hidden/intermediate padding (FlyDSL does, MXMOE
    does not); `interleave`: interleaved gate/up too (MXMOE's stage 1 reads the gate
    mode, its stage 2 and the layout-v2 GEMM2 do not care)."""
    return (
        Cap(
            arch=frozenset({GFX950}),
            act_in=frozenset({mxfp4()}),
            w1=frozenset({mxfp4()}),
            w2=frozenset({mxfp4()}),
            out_dtype=frozenset({dtypes.bf16, dtypes.fp16}),
            activation=frozenset({"silu", "gelu", "swiglu", "situv2"}),
            gate_mode=frozenset(
                {"separated", "interleave"} if interleave else {"separated"}
            ),
            g1u1=frozenset({True}),
            features=_FEATURES,
            pads=pads,
            extras=frozenset({"disable_inline_sort", "exclude_mxmoe"}),
        ),
    )


def a8w4_caps(pads=False):
    """mxfp8 activations into MXFP4 weights. The FlyDSL heuristic runs them with gate
    and up interleaved; tuned rows run on either layout, from the dedicated FHMoE table
    too. `pads`: as `a4w4_caps`."""
    return (
        Cap(
            arch=MXFP8_ACT_ARCHS,
            act_in=frozenset({mxfp8()}),
            w1=frozenset({mxfp4()}),
            w2=frozenset({mxfp4()}),
            out_dtype=frozenset({dtypes.bf16, dtypes.fp16}),
            activation=frozenset({"silu", "swiglu", "situv2"}),
            gate_mode=frozenset({"separated", "interleave"}),
            g1u1=frozenset({True}),
            features=_FEATURES,
            pads=pads,
            extras=frozenset({"disable_inline_sort", "exclude_mxmoe", "tuned_table"}),
        ),
    )


def a8w4_gfx942_caps():
    """mxfp8 activations into MXFP4 weights on gfx942, which has no scaled MFMA: the
    `_g942` FlyDSL stage 1 (MI325X only), gate and up separated, and the a16w4 stage 2
    it hands a bf16 intermediate to. No stage-1 bias: the `_g942` stage 1 raises for
    one. fp8 activations the caller quantized come with their a1_scale, which
    `quant.a1` sorts into the layout the stage 1 reads (`x_layout` "moe_sort", the
    layout `fused_dynamic_mxfp8_quant_moe_sort` writes); the `_qi` names raise for
    them, as in legacy."""
    return (
        Cap(
            arch=frozenset({GFX942}),
            act_in=frozenset({mxfp8()}),
            w1=frozenset({mxfp4()}),
            w2=frozenset({mxfp4()}),
            out_dtype=frozenset({dtypes.bf16, dtypes.fp16}),
            activation=frozenset({"silu", "swiglu", "situv2"}),
            gate_mode=frozenset({"separated"}),
            g1u1=frozenset({True}),
            features=_FEATURES - {"bias1"},
            pads=True,
            extras=frozenset({"disable_inline_sort", "exclude_mxmoe"}),
        ),
    )


def a16w4_caps():
    """The FlyDSL a16w4 (`abf16_wfp4`) kernels: SiTUv2, Swiglu off CK-Tile, and SiLU on
    gfx950, whose stage 1 also reads gate and up interleaved (`w_layout`
    "guinterleave") and which runs without bias (#9336). GELU reaches them only as a
    tuned row dispatch discards (`mxfp4_row_rejection`): they have no default for it.
    No doweight_stage1: these a16w-mix stages never apply the routing weights (todo
    5.70)."""
    common = {
        "act_in": frozenset({a16w4()}),
        "w1": frozenset({mxfp4()}),
        "w2": frozenset({mxfp4()}),
        "out_dtype": frozenset({dtypes.bf16, dtypes.fp16}),
        "g1u1": frozenset({True}),
        "pads": True,
        "extras": frozenset({"disable_inline_sort", "exclude_mxmoe"}),
    }
    return (
        Cap(
            arch=A16W4_ARCHS,
            activation=frozenset({"swiglu", "situv2", "gelu"}),
            gate_mode=frozenset({"separated"}),
            features=_FEATURES,
            **common,
        ),
        Cap(
            arch=frozenset({GFX950}),
            activation=frozenset({"silu"}),
            gate_mode=frozenset({"separated", "interleave"}),
            features=_FEATURES - {"bias1", "bias2"},
            **common,
        ),
    )


def a16wi4_caps():
    """The FlyDSL a16wi4 (`abf16_wint4`) kernels: Silu and SiTUv2; no doweight_stage1,
    as `a16w4_caps`. On gfx1250 legacy keys them with MXFP4 or mxfp8 activations and
    runs the same kernels (`with_gfx1250`)."""
    return with_gfx1250(
        (
            Cap(
                arch=A16W4_ARCHS,
                act_in=frozenset({a16w4()}),
                w1=frozenset({wi4()}),
                w2=frozenset({wi4()}),
                out_dtype=frozenset({dtypes.bf16, dtypes.fp16}),
                activation=frozenset({"silu", "situv2"}),
                gate_mode=frozenset({"separated"}),
                g1u1=frozenset({True}),
                features=_FEATURES,
                pads=True,
                extras=frozenset({"disable_inline_sort", "exclude_mxmoe"}),
            ),
        )
    )


def with_doweight(caps) -> tuple:
    """`caps` with `doweight_stage1` (stage 1 applies the routed weights)."""
    return tuple(
        dataclasses.replace(cap, features=cap.features | {"doweight_stage1"})
        for cap in caps
    )


def swiglu_bias(p, tuned=True) -> bool:
    """The legacy `enable_bias`: FlyDSL stages add the bias for Swiglu with a 16-bit
    output only, and ignore it otherwise. For a tuned row legacy also requires fp4
    weights; its heuristic does not."""
    return (
        p.activation.activation == ActivationType.Swiglu
        and p.out_dtype in (dtypes.bf16, dtypes.fp16)
        and p.quant_type == QuantType.per_1x32
        and (not tuned or p.w1.dtype == dtypes.fp4x2)
    )


def mxfp8_caps(pads=False):
    """mxfp8 activations and weights: the FlyDSL kernels on gfx950, Silu and Swiglu,
    their tuned rows from the dedicated FHMoE table too. `pads`: as `a4w4_caps`."""
    return (
        Cap(
            arch=MXFP8_ACT_ARCHS,
            act_in=frozenset({mxfp8()}),
            w1=frozenset({mxfp8()}),
            w2=frozenset({mxfp8()}),
            out_dtype=frozenset({dtypes.bf16, dtypes.fp16}),
            activation=frozenset({"silu", "swiglu"}),
            gate_mode=frozenset({"separated", "interleave"}),
            g1u1=frozenset({True}),
            features=_FEATURES,
            pads=pads,
            extras=frozenset({"disable_inline_sort", "exclude_mxmoe", "tuned_table"}),
        ),
    )


def gfx1250_caps(caps) -> tuple:
    """`caps` on gfx1250 (and gfx1250-strict) as legacy's 2-stage dispatch runs them
    there for the calls its grouped branch does not serve: whatever the gate/up layout
    (the kernels without a gate mode read interleaved w1 as separated), g1u0 too (read
    as gate and up halves) and with the routing weights in stage 1, as on gfx950 these
    kernels misread or fault (todo 5.3, 5.8, 5.162); not run on gfx1250 hardware
    (todo 5.164)."""
    return tuple(
        replace(
            cap,
            arch=frozenset(GFX1250_FAMILY),
            gate_mode=frozenset({"separated", "interleave"}),
            g1u1=frozenset({True, False}),
            features=cap.features | {"doweight_stage1"},
        )
        for cap in caps
    )


def gfx1250_unclamped_swiglu(caps) -> tuple:
    """`caps` whose gfx1250 copies (`gfx1250_caps`) also take Swiglu unclamped: the g1u0
    Swiglu keys, which carry no clamp, legacy runs on the same kernels there."""
    family = frozenset(GFX1250_FAMILY)
    return tuple(
        (
            replace(
                cap,
                clamps=FrozenMap(
                    {
                        **cap.clamps,
                        "swiglu": cap.clamps.get("swiglu", frozenset()) | {None},
                    }
                ),
            )
            if cap.arch == family
            else cap
        )
        for cap in caps
    )


def afp4_wfp8_caps(pads=False):
    """MXFP4 activations into mxfp8 weights: on gfx1250, where legacy keys MXFP8 weights
    with them, the FlyDSL heuristic's `afp4_wfp8` kernels (no `_gui` name: they take
    the gate/up layout as separated). `pads`: as `a4w4_caps`."""
    return tuple(
        replace(cap, arch=frozenset(GFX1250_FAMILY), act_in=frozenset({mxfp4()}))
        for cap in mxfp8_caps(pads)
    )


def _row_names(row):
    return (
        str(row.get("kernelName1", "") or "").strip(),
        str(row.get("kernelName2", "") or "").strip(),
    )


def unquantized_layout_input(row) -> str | None:
    """Why a stage 1 writing a layout GEMM2's input declines `row` (the GEMM2 reads
    unquantized activations, which such a stage 1 leaves to another launch), or None."""
    try:
        parsed = parse_flydsl_v2_gemm2_kernel(_row_names(row)[1])
    except ValueError:  # the stage 2 checks report it
        return None
    a_dtype = None if parsed is None else parsed["a_dtype"]
    if a_dtype in (None, "fp4", "fp8"):
        return None
    return (
        f"layout GEMM2 reads {a_dtype} activations, which this stage 1 does not write"
    )


TUNED_ROW_ACTIVATIONS = (
    ActivationType.Silu,
    ActivationType.Swiglu,
    ActivationType.Situv2,
)


def mxfp4_row_rejection(p, row) -> RowRejection | None:
    """The legacy `get_2stage_cfgs` checks, in its order, that discard a tuned row with
    an Opus, FlyDSL or MXMOE kernel (`_legacy_row_rejection`), then one it lacks: a
    FlyDSL row for fp4 activations on weights not preshuffled (5.158), but for an
    inline-sort one, which legacy discards when it runs the call. (With other
    activations the default heuristics are no better on such weights: 5.160.)"""
    rejection = _legacy_row_rejection(p, row)
    if rejection is not None:
        return rejection
    kn1, kn2 = _row_names(row)
    if (
        p.quant_type == QuantType.per_1x32
        and p.act_in.dtype == p.w1.dtype == dtypes.fp4x2
        and not p.any_shuffled
        and (kn1.startswith("flydsl_") or kn2.startswith("flydsl_"))
        and not _is_inline_sort_cfg(kn1, kn2)
    ):
        return RowRejection(
            f"[fused_moe] discarding FlyDSL tuned config for {p.log_keys()}: its "
            "kernels read preshuffled weights, and w1/w2 are not tagged "
            "is_shuffled=True (weights preshuffled but untagged, e.g. after a tensor "
            "copy, are read as row-major: re-tag them); using default heuristics"
        )
    return None


def _legacy_row_rejection(p, row) -> RowRejection | None:
    """The legacy checks of `mxfp4_row_rejection`. (Its stage 2 checks are with
    `cktile.gemm2` and `opus.gemm2`, its post-reduction check with the resolver.)"""
    from .ck_tile import flydsl_a16w4_silu

    kn1, kn2 = _row_names(row)
    activation = p.activation.activation
    inline = _is_inline_sort_cfg(kn1, kn2)
    if (kn1.startswith("opus_") or kn2.startswith("opus_")) and not p.fully_shuffled:
        return RowRejection(
            f"[fused_moe] discarding Opus tuned config for {p.log_keys()}: "
            "both w1 and w2 must be marked is_shuffled=True; using default "
            "heuristics"
        )
    if kn1.startswith("opus_") and activation not in TUNED_ROW_ACTIVATIONS:
        return RowRejection(
            f"[fused_moe] discarding Opus tuned config for unsupported "
            f"activation {activation}; using default heuristics"
        )
    if (
        kn1.startswith("flydsl_") or kn2.startswith("flydsl_")
    ) and activation not in TUNED_ROW_ACTIVATIONS:
        return RowRejection(
            f"[fused_moe] discarding FlyDSL tuned config for unsupported "
            f"activation {activation}; using default heuristics"
        )
    # Bias and gate/up layout are absent from the row key. A16W4 stage 1
    # reads separated weights, and only SwiGLU forwards the bias. gfx950 SiLU has a
    # kernel for interleaved weights, but no row names a gate/up layout, so those calls
    # use the heuristic, which passes the gate mode.
    if kn1.startswith("flydsl_moe1_abf16_") and (
        p.gate_mode == GateMode.INTERLEAVE
        or p.layout.gate_up_interleave is True
        or (
            ("bias1" in p.features or "bias2" in p.features)
            and not _a16w4_flydsl_row_takes_bias(
                p.arch,
                kn1,
                kn2,
                activation,
                "bias2" in p.features,
                p.fully_shuffled,
                p.out_dtype,
                "doweight_stage1" in p.features,
            )
        )
    ):
        return RowRejection(
            "[fused_moe] discarding a16w4 FlyDSL tuned config for a call with "
            "per-expert bias or interleaved gate/up weights; using default "
            "heuristics"
        )
    # The bf16 operand preparation serves only Swiglu, SiTUv2 and the gfx950 SiLU
    # route; another activation matching the row through the activation-disabled
    # fallback gets fp4 A.
    if (
        kn1.startswith("flydsl_moe1_abf16_wfp4_")
        and activation not in (ActivationType.Swiglu, ActivationType.Situv2)
        and not flydsl_a16w4_silu(p)
    ):
        return RowRejection(
            f"[fused_moe] discarding a16w4 FlyDSL tuned config for "
            f"activation {activation}: the bf16 operand preparation "
            "supports only Swiglu, SiTUv2 and SiLU on gfx950; using default "
            "heuristics"
        )
    # The sort runs with the caller's block size, which is not in the row key; stage 2
    # rejects a sorting layout other than the row's.
    block_size_M = p.extras.get("block_size_M")
    row_block_m = row.get("block_m", BLOCK_SIZE_M)
    if (
        kn1.startswith("flydsl_moe1_abf16_wfp4_")
        and block_size_M is not None
        and int(block_size_M) != int(row_block_m)
    ):
        return RowRejection(
            f"[fused_moe] discarding a16w4 FlyDSL tuned config: block_size_M="
            f"{block_size_M} differs from the row's block_m={row_block_m}; "
            "using default heuristics"
        )
    # The row key has no gate_mode: a row tuned for one gate/up layout would read the
    # other's w1 rows. fp8 activations only, as in legacy.
    layout_family, layout_mismatch = None, None
    if p.quant_type == QuantType.per_1x32 and p.act_in.dtype == dtypes.fp8:
        layout = (p.gate_mode, p.layout.gate_up_interleave)
        if kn1.startswith("flydsl_moe1_"):
            layout_family = "FlyDSL"
            layout_mismatch = _flydsl_stage1_layout_mismatch(kn1, *layout)
        elif kn1.startswith("opus_moe1_"):
            layout_family = "Opus"
            layout_mismatch = _opus_a8w4_stage1_layout_mismatch(*layout)
    # No kernel name: this table spells fused-quant rows with an "_fp8" suffix the
    # legacy table lacks, and both paths log alike.
    if layout_mismatch:
        return RowRejection(
            f"[fused_moe] discarding {layout_family} tuned config for "
            f"{p.log_keys()}: {layout_mismatch}; using default heuristics"
        )
    if p.extras.get("disable_inline_sort") and inline:
        return RowRejection("[fused_moe] discarding tuned inline-sort config")
    if inline:
        inline_metadata = _make_mxfp4_metadata(
            kn1,
            kn2,
            p.gate_mode,
            row.get("ksplit", 0),
            block_m=row.get("block_m", BLOCK_SIZE_M),
            run_1stage=row.get("run_1stage", False),
            has_stage1_bias="bias1" in p.features,
            has_stage2_bias="bias2" in p.features,
        )
        if not _is_mxfp4_inline_sort(inline_metadata):
            return RowRejection(
                "[fused_moe] discarding tuned inline-sort config with "
                "incomplete metadata"
            )
    if not _is_mxfp4_kname(kn1):
        return None
    s = p.shape
    parsed_g1 = _parse_mxfp4_g1_kname(kn1)
    configured_act = parsed_g1["act"]
    try:
        expected_act = get_flydsl_activation_name(activation)
    except ValueError:
        expected_act = None
    swiglu_limit = p.activation.swiglu_limit
    reason = None
    if expected_act is None:
        reason = f"no MXMOE kernel for activation {activation!r}"
    elif configured_act != expected_act:
        reason = (
            f"activation {configured_act!r} does not match runtime {expected_act!r}"
        )
    elif swiglu_limit and expected_act not in ("silu", "swiglu"):
        reason = (
            f"MXMOE cannot apply swiglu_limit={swiglu_limit!r} to "
            f"activation {expected_act!r}"
        )
    elif p.extras.get("exclude_mxmoe"):
        reason = "excluded for this invocation"
    elif _opus_a8w4.is_opus_a8w4_stage2_kernel(kn2):
        reason = (
            _mxmoe_opus_cfg_unsupported(
                parsed_g1,
                kn2,
                row,
                gfx=p.arch,
                model_dim=s.model_dim,
                inter_dim=s.inter_dim,
                expert=s.experts,
                topk=s.topk,
                dtype=p.out_dtype,
                q_dtype_a=p.act_in.dtype,
                q_dtype_w=p.w1.dtype,
                q_type=p.quant_type,
                use_g1u1=p.layout.g1u1,
                doweight_stage1="doweight_stage1" in p.features,
                gate_mode=GateMode(p.gate_mode),
                hidden_pad=p.layout.hidden_pad,
                intermediate_pad=p.layout.intermediate_pad,
                is_ep=p.is_ep,
                has_stage2_bias="bias2" in p.features,
                q_dtype_a2=None if p.inter is None else p.inter.dtype,
                input_dtype=p.in_dtype,
                has_stage2_scatter="scatter" in p.features,
                has_num_local_tokens="num_local_tokens" in p.features,
            )
            or None
        )
    elif parsed_g1["inline_quant"] and p.in_dtype not in (None, dtypes.bf16):
        reason = f"inline GEMM1 reads BF16 and cannot accept {p.in_dtype} input"
    elif not (
        int(row.get("block_m", BLOCK_SIZE_M))
        == parsed_g1["BM"]
        == _mxmoe_gemm2_sort_block_m(kn2, parsed_g1["BM"])
    ):
        reason = (
            f"sort block_m={row.get('block_m', BLOCK_SIZE_M)} and GEMM2 {kn2!r} "
            f"must both match GEMM1 BM={parsed_g1['BM']}"
        )
    # BM16 makes the masked Opus aux sort use dispatch_policy=1, which hangs at >= 819
    # experts (#8014).
    elif p.is_ep and parsed_g1["BM"] == 16:
        reason = "BM16 MXMOE is not supported under EP yet"
    # MXMOE under EP: a4w4 rows are validated only for SiTUv2; a8w4 rows also run
    # Silu and Swiglu (op_tests/test_moe_ep.py), with an atomic or reduce layout GEMM2.
    elif (
        p.is_ep
        and parsed_g1["a_dtype"] != "fp8"
        and activation != ActivationType.Situv2
    ):
        reason = f"MXMOE under EP is only validated for SiTUv2, got {activation}"
    elif p.is_ep and parse_flydsl_v2_gemm2_kernel(kn2) is None:
        reason = f"EP requires a flydsl_moe2_layout_ GEMM2, got {kn2!r}"
    elif p.is_ep and parse_flydsl_v2_gemm2_kernel(kn2)["epilog"] == "scatter":
        reason = "the scatter GEMM2 epilog is not validated under EP"
    elif not p.is_ep and not aiter.is_mxfp4_moe_shape_supported(
        s.experts, s.model_dim, s.inter_dim, s.topk
    ):
        reason = (
            "generated MXFP4 auxiliary kernels do not cover "
            f"(expert={s.experts}, model_dim={s.model_dim}, "
            f"inter_dim={s.inter_dim}, topk={s.topk})"
        )
    elif "bias2" in p.features and parse_flydsl_v2_gemm2_kernel(kn2) is None:
        reason = f"stage2 bias requires a flydsl_moe2_layout_ kernel, got {kn2!r}"
    if reason is None:
        return None
    return RowRejection(
        f"[fused_moe] discarding MXMOE config ({kn1!r}, {kn2!r}): {reason}; "
        f"using default heuristics"
    )


def _splitk_activation_clamps(p, kernel_name, out_dtype=None) -> bool:
    """Whether FlyDSL stage-1 `kernel_name`, launched with `out_dtype` (None: its
    name's), applies `p`'s clamp. A split-K kernel with gate/up not interleaved and no
    fp4 output activates after the reduction with `silu_and_mul` (no clamp) or
    `swiglu_and_mul` (7.0); the others clamp at run time.
    """
    from aiter.ops.flydsl.moe_kernels import get_flydsl_kernel_params
    from aiter.ops.moe_limits import SWIGLU_DEFAULT_LIMIT

    k = get_flydsl_kernel_params(kernel_name) or {}
    if out_dtype is not None:
        k = {**k, "out_dtype": out_dtype}
    if (
        k.get("k_batch", 1) <= 1
        or k.get("gate_mode") == "interleave"
        or k.get("out_dtype") == "fp4"
    ):
        return True
    act = p.activation
    if act.kind == "silu":
        return act.swiglu_limit is None
    if act.kind == "swiglu":
        return act.swiglu_limit == SWIGLU_DEFAULT_LIMIT
    return True


def flydsl_mxfp4_runs(p) -> bool:
    """Whether the heuristic FlyDSL fallback's MXFP4/mxfp8 kernels run the problem: the
    layout half of the legacy `use_mxfp4_flydsl` (`ck_tile.flydsl_mxfp4`)."""
    return (
        p.out_dtype in (dtypes.bf16, dtypes.fp16)
        and p.quant_type == QuantType.per_1x32
        and p.act_in.dtype in (dtypes.fp4x2, dtypes.fp8)
        and p.w1.dtype in (dtypes.fp4x2, dtypes.fp8)
        and _flydsl_mxfp4_layout_is_compatible(
            p.act_in.dtype, p.gate_mode, p.layout.gate_up_interleave
        )
        and p.any_shuffled
        and p.layout.g1u1
        and "doweight_stage1" not in p.features
    )


def flydsl_a16w4_runs(p) -> bool:
    """Whether the heuristic FlyDSL fallback's a16w4 kernels take the problem: where
    legacy's heuristic sends it to them (`ck_tile.flydsl_a16w4`; legacy raises for what
    they cannot run there, `executor.a16w4_unsupported`), else -- for a clamp CK-Tile
    cannot apply -- where their default names run it: legacy's Swiglu reroute
    (`_can_reroute_mxfp4_to_flydsl`: bf16 output, which stage 2 writes as bf16;
    model_dim % 256 and inter_dim % 128 for their tiles; preshuffled g1u1 weights, gate
    and up separated; no stage-1 routing weights), without bias or padding."""
    from .ck_tile import flydsl_a16w4

    s = p.shape
    return flydsl_a16w4(p) or (
        p.activation.activation == ActivationType.Swiglu
        and _can_reroute_mxfp4_to_flydsl(
            model_dim=s.model_dim,
            inter_dim=s.inter_dim,
            dtype=p.out_dtype,
            q_dtype_a=p.act_in.dtype,
            q_dtype_w=p.w1.dtype,
            q_type=p.quant_type,
            activation=p.activation.activation,
            is_shuffled=p.fully_shuffled,
            use_g1u1=p.layout.g1u1,
            doweight_stage1="doweight_stage1" in p.features,
            gate_mode=p.gate_mode,
            gate_up_interleave=p.layout.gate_up_interleave,
        )
        and not p.features & {"bias1", "bias2"}
        and not (p.layout.hidden_pad or p.layout.intermediate_pad)
    )


def flydsl_default_kernels(p) -> DefaultKernels | None:
    """The legacy heuristic FlyDSL fallback (`use_mxfp4_flydsl` without a tuned row);
    None where no untuned kernel runs the problem."""
    from aiter.ops.flydsl.moe_kernels import (
        flydsl_kernel_name,
        get_flydsl_kernel_params,
        pick_flydsl_stage2_tile_k,
    )

    token = p.shape.m
    if p.w1.dtype == dtypes.i4x2:
        return _a16wi4_default_kernels(p)
    if p.quant_type == QuantType.No:
        return _a16w16_default_kernels(p)
    act = p.act_in.dtype
    if not (flydsl_a16w4_runs(p) if act == dtypes.bf16 else flydsl_mxfp4_runs(p)):
        return None
    out_type = "bf16" if p.out_dtype == dtypes.bf16 else "f16"
    a_type = "bf16" if act == dtypes.bf16 else "fp4" if act == dtypes.fp4x2 else "fp8"
    w_type = "fp8" if p.w1.dtype == dtypes.fp8 else "fp4"
    s2_tk = pick_flydsl_stage2_tile_k(p.shape.inter_dim)
    # Per token tier: (tile_m, stage1 suffix, stage2 suffix).
    if token < 2048:
        tile_m, s1_sfx, s2_sfx = 32, "_w2", "_bnt2"
    elif token < 4096:
        tile_m, s1_sfx, s2_sfx = 64, "_w3_bnt0", ""
    elif token < 16384:
        tile_m, s1_sfx, s2_sfx = 128, "_w2_bnt0", ""
    else:
        tile_m, s1_sfx, s2_sfx = 64, "_w4_bnt0", ""
    base_kn1 = flydsl_kernel_name(1, a_type, w_type, out_type, tile_m, 128, 256)
    base_kn2 = flydsl_kernel_name(
        2, a_type, w_type, out_type, tile_m, 128, s2_tk, "atomic"
    )
    kn1 = f"{base_kn1}{s1_sfx}"
    kn2 = f"{base_kn2}{s2_sfx}"
    # fp8 stage1 kernel names always carry a "_gui" suffix.
    if a_type == "fp8":
        kn1 = f"{kn1}_gui"
        base_kn1 = f"{base_kn1}_gui"
    if get_flydsl_kernel_params(kn1) is None:
        kn1 = base_kn1
    if get_flydsl_kernel_params(kn2) is None:
        kn2 = base_kn2
    warning = UntunedFallback(
        p.log_keys(), f"heuristic FlyDSL fallback ({kn1=}, {kn2=})"
    )
    return DefaultKernels(kn1, kn2, tile_m, -1, warning)


def _a16wi4_default_kernels(p) -> DefaultKernels:
    """The legacy untuned a16wi4 fallback: one tile per token tier, bf16 output names
    whatever the output dtype, no split-K (the kernels split K inside a block)."""
    from aiter.ops.flydsl.moe_kernels import flydsl_kernel_name

    token = p.shape.m
    tile_m = 16 if token < 2048 else 32 if token < 16384 else 64
    kn1 = flydsl_kernel_name(1, "bf16", "int4", "bf16", tile_m, 128, 128)
    kn2 = flydsl_kernel_name(2, "bf16", "int4", "bf16", tile_m, 128, 128, "atomic")
    warning = UntunedFallback(p.log_keys(), f"untuned a16wi4 fallback ({kn1=}, {kn2=})")
    return DefaultKernels(kn1, kn2, tile_m, 0, warning)


def _a16w16_default_kernels(p) -> DefaultKernels | None:
    """The untuned a16w16 FlyDSL kernels (legacy's a16wmix fallback): one tile per token
    tier, no split-K, warned on every lookup. Only for bf16 SiLU or Swiglu on w1 and
    w2 both preshuffled, of 128-multiple dimensions, without padding, doweight_stage1
    or bias; None elsewhere."""
    from aiter.ops.flydsl.moe_kernels import flydsl_kernel_name

    s = p.shape
    if not (
        p.out_dtype == p.act_in.dtype == p.w1.dtype == dtypes.bf16
        and p.activation.activation in (ActivationType.Silu, ActivationType.Swiglu)
        and p.layout.g1u1
        and p.fully_shuffled
        and not p.features & {"doweight_stage1", "bias1", "bias2"}
        and not (p.layout.hidden_pad or p.layout.intermediate_pad)
        and s.model_dim % 128 == 0
        and s.inter_dim % 128 == 0
    ):
        return None
    token = s.m
    tile_m = 16 if token < 2048 else 32 if token < 16384 else 64
    kn1 = flydsl_kernel_name(1, "bf16", "bf16", "bf16", tile_m, 128, 128)
    kn2 = flydsl_kernel_name(2, "bf16", "bf16", "bf16", tile_m, 128, 128, "atomic")
    warning = (
        f"[fused_moe] no FlyDSL a16w16 config for {p.log_keys()}, "
        f"using untuned fallback (kn1={kn1}, kn2={kn2})"
    )
    return DefaultKernels(kn1, kn2, tile_m, 0, warning)


def mxmoe_default_kernels(p) -> DefaultKernels:
    """The legacy heuristic MXMOE fallback (SiTUv2 without a tuned row)."""
    s = p.shape
    token, topk, expert = s.m, s.topk, s.experts
    bm = 64 if token < 512 else 128
    rows_per_expert = -(-token * topk // expert)
    g1_swz = min(6, max(1, -(-rows_per_expert // bm)))
    g1_sfx = f"_xcd{g1_swz}" if g1_swz > 1 else ""
    kn1 = f"flydsl_mxmoe_g1_a4w4_{bm}x256x256_situv2{g1_sfx}"
    kn2 = f"flydsl_moe2_layout_afp4_wfp4_bf16_t{bm}x256x128_reduce_sbm{bm}"
    warning = UntunedFallback(
        p.log_keys(), f"heuristic MXMOE fallback (kn1={kn1!r}, kn2={kn2!r})"
    )
    return DefaultKernels(kn1, kn2, bm, 0, warning)


def _stage1_default_params(p, branch: DefaultKernels):
    return Params(
        kernel=branch.kernel1,
        block_m=branch.block_m,
        ksplit=branch.ksplit,
        nt=default_nt(p),
    )


def _stage1_fused_quant(kernel_name) -> str:
    """What a FlyDSL stage 1 quantizes its output to, from its name ("" for none)."""
    options = kernel_name.split("_t")[-1]
    return "fp8" if "_fp8" in options else ("fp4" if "_fp4" in options else "")


def _flydsl_stage2_settings(facts):
    """The classic FlyDSL stage 2's variables as the plan read them: they decided whether
    the sort zeroed the output (`route_reduce`)."""
    return {
        "force_reduce": facts.force_reduce,
        "stage2_fp8": facts.stage2_fp8,
        "requires_reduce": facts.out_over_4gib,
    }


def _flydsl_stage2_args(run):
    """`Stage2.stage2_args` of the FlyDSL and MXMOE stage 2 kernels."""
    stage2_func = run.stage2_func
    if stage2_func not in (
        _flydsl_stage2_wrapper,
        _flydsl_v2_stage2_wrapper,
        _mxfp4_a4w4_stage2_fw,
    ):
        return {}
    c, facts = run.c, run.facts
    # The stage 2 variables as the plan read them: they decided whether the sort
    # zeroed the output (`route_reduce`).
    if stage2_func is _flydsl_stage2_wrapper:
        args = _flydsl_stage2_settings(facts)
    else:
        args = {
            "stage2_fp8": facts.stage2_fp8,
            "mxfp4_intermediate": facts.mxfp4_intermediate,
        }
    stage2_keywords = getattr(run.metadata.stage2, "keywords", None) or {}
    if c["expert_mask"] is not None:
        args["expert_mask"] = c["expert_mask"]
    if (
        c["expert_mask"] is not None
        or stage2_keywords.get("skip_dropped_routes")
        or _check_reduction_routes(run.q_dtype_a, c["w1"].dtype)
    ):
        args["topk_ids"] = run.values["sorted"].topk_ids
    args["use_valid_token_count"] = c["num_local_tokens"] is not None
    uses_flydsl_v2_stage2 = stage2_func is _flydsl_v2_stage2_wrapper or (
        stage2_func is _mxfp4_a4w4_stage2_fw
        and str(stage2_keywords.get("kernelName2", "")).startswith(
            "flydsl_moe2_layout_"
        )
    )
    if uses_flydsl_v2_stage2 and _check_reduction_routes(run.q_dtype_a, c["w1"].dtype):
        args["clear_unwritten_routes"] = True
    if (
        uses_flydsl_v2_stage2
        and not c["doweight_stage1"]
        and (
            _flydsl_v2_stage2_fp8_route_out(
                parse_flydsl_v2_gemm2_kernel(
                    stage2_keywords.get("kernelName")
                    or stage2_keywords.get("kernelName2", "")
                ),
                facts.stage2_fp8,
            )
            or facts.mxfp4_intermediate
        )
    ):
        # FP8/FP4 route-output reduction applies the route weights after GEMM2.
        args["topk_weights"] = c["topk_weight"]
    return args


@functools.cache
def _flydsl_kernels(lister, *args) -> dict:
    """A FlyDSL kernel registry (`aiter.ops.flydsl.moe_kernels.<lister>`); read only."""
    from aiter.ops.flydsl import moe_kernels

    return getattr(moe_kernels, lister)(*args)


def _split_k_fits(k, model_dim) -> bool:
    kb, kw, tk = k.get("k_batch", 1), k.get("k_wave", 1), k["tile_k"]
    if model_dim % kb or (model_dim // kb) % tk:
        return False
    k_per_batch = model_dim // kb
    return kw <= 1 or not (k_per_batch % kw or (k_per_batch // kw) % tk)


def _out_token(p) -> str:
    return "bf16" if p.out_dtype == dtypes.bf16 else "f16"


@functools.cache
def _flydsl_candidates(a, b, out, model_dim, inter_dim) -> tuple:
    """`(stage, kernel, block_m)` of the legacy tuner's `gen_flydsl_2stages_task`;
    `b` "bf16" is its a16w16 list."""
    if b == "bf16":
        s1 = _flydsl_kernels("get_flydsl_stage1_kernels_a16w16", out)
        s2 = _flydsl_kernels("get_flydsl_stage2_kernels_a16w16", out)
    else:
        s1 = _flydsl_kernels("get_flydsl_stage1_kernels", a, b, out)
        s2 = _flydsl_kernels("get_flydsl_stage2_kernels", a, b, out)
    fused = {"fp8": "_fp8", "fp4": "_fp4"}.get(a)
    out_list = []
    for block_m in TUNE_BLOCK_MS:
        for name, k in s1.items():
            if k["tile_m"] != block_m or not _split_k_fits(k, model_dim):
                continue
            # a16w4: each of the 4 // k_wave N-waves needs whole 16-wide MFMA tiles.
            if a == "bf16" and k["tile_n"] % (16 * max(1, 4 // k.get("k_wave", 1))):
                continue
            if fused is None:
                names = (name,)
            elif k.get("k_batch", 1) > 1:
                names = (name + fused,)
            else:
                names = (name, name + fused)
            out_list += [(1, n, block_m) for n in names]
        for name, k in s2.items():
            tile_m = k["tile_m"]
            if block_m % tile_m or tile_m not in (block_m, block_m // 2):
                continue
            lds = tile_m * (k["tile_k"] * 2 + k["tile_n"] * 4)
            if a == "bf16" and (
                tile_m != block_m or lds > 160 * 1024 or inter_dim % k["tile_k"]
            ):
                continue
            # a16w4: the reduce and persist names launch the plain atomic kernel.
            if (a, b) == ("bf16", "fp4") and (
                k["mode"] == "reduce" or k.get("persist")
            ):
                continue
            sbm = "" if tile_m == block_m else f"_sbm{block_m}"
            out_list.append((2, name + sbm, block_m))
    return tuple(out_list)


@functools.cache
def _flydsl_int4_candidates(out, model_dim) -> tuple:
    """`(stage, kernel, block_m)` of the legacy tuner's `gen_flydsl_i4_2stages_task`."""
    s1 = _flydsl_kernels("get_flydsl_stage1_kernels_int4_bf16", out)
    s2 = _flydsl_kernels("get_flydsl_stage2_kernels_int4_bf16", out)
    out_list = []
    for block_m in TUNE_BLOCK_MS:
        for name, k in s1.items():
            kb, tk = k.get("k_batch", 1), k["tile_k"]
            k_tiles = (model_dim // kb) // tk
            if k["tile_m"] != block_m or (
                kb > 1
                and (
                    model_dim % kb
                    or (model_dim // kb) % tk
                    or k_tiles < 4
                    or k_tiles % 2
                )
            ):
                continue
            out_list.append((1, name, block_m))
        out_list += [
            (2, name, block_m)
            for name, k in s2.items()
            if k["tile_m"] == block_m and k.get("persist") is None
        ]
    return tuple(out_list)


@functools.cache
def _flydsl_layout_candidates(a, b, model_dim, inter_dim) -> tuple:
    """`(stage, kernel, block_m)` of the legacy tuner's `gen_flydsl_v2_2stages_task`:
    the fused stage 1 without split-K, and the layout GEMM2s."""
    s1 = _flydsl_kernels("get_flydsl_stage1_kernels", a, b, "bf16")
    out_list = []
    for block_m in (32, 64, 128):
        out_list += [
            (1, f"{name}_{a}", block_m)
            for name, k in s1.items()
            if k.get("tile_m") == block_m and k.get("k_batch", 1) == 1
        ]
        s2 = _flydsl_kernels(
            "get_flydsl_stage2_v2_kernels", a, b, "bf16", block_m, model_dim, inter_dim
        )
        out_list += [(2, name, block_m) for name in s2]
    return tuple(out_list)


def _a16w16_tuned(p) -> bool:
    """bf16 x bf16 into bf16, as the legacy tuner lists FlyDSL a16w16 candidates."""
    return (
        p.quant_type == QuantType.No
        and p.act_in.dtype == p.w1.dtype == p.out_dtype == dtypes.bf16
        and p.activation.activation in (ActivationType.Silu, ActivationType.Swiglu)
        and "doweight_stage1" not in p.features
        and p.arch in (GFX942, GFX950)
    )


def flydsl_candidates(p, layout) -> tuple:
    """The legacy tuner's FlyDSL candidates for `p`: the layout ones (`layout`), else
    the token-major, a16w16 and int4 ones."""
    s = p.shape
    if not layout and _a16w16_tuned(p):
        return _flydsl_candidates("bf16", "bf16", "bf16", s.model_dim, s.inter_dim)
    if p.quant_type != QuantType.per_1x32:
        return ()
    a, b = mx_token(p.act_in.dtype), mx_token(p.w1.dtype)
    if layout:
        if p.out_dtype != dtypes.bf16 or "doweight_stage1" in p.features:
            return ()
        if (a, b) not in (("fp4", "fp4"), ("fp8", "fp4"), ("fp8", "fp8")):
            return ()
        return _flydsl_layout_candidates(a, b, s.model_dim, s.inter_dim)
    if p.w1.dtype == dtypes.i4x2:
        return _flydsl_int4_candidates(_out_token(p), s.model_dim)
    if gfx942_a8w4(p):
        return _flydsl_gfx942_a8w4_candidates(
            _out_token(p), s.model_dim, s.inter_dim, _qi_tokens(s.m)
        )
    if not b:
        return ()
    a = {dtypes.bf16: "bf16", dtypes.fp16: "fp16"}.get(p.act_in.dtype, a or "fp8")
    return _flydsl_candidates(a, b, _out_token(p), s.model_dim, s.inter_dim)


def gfx942_a8w4(p) -> bool:
    """mxfp8 activations into MXFP4 weights on gfx942, which only the `_g942` FlyDSL
    stage 1 and the 1-stage SiTUv2 ASM kernel run."""
    return p.arch == GFX942 and p.act_in == mxfp8() and p.w1 == mxfp4()


def _qi_tokens(token) -> bool:
    """Whether the legacy tuner times the `_qi` `_g942` names at `token` tokens."""
    from aiter.ops.flydsl.moe_kernels import A8W4_GFX942_QI_MAX_TOKEN

    return token <= A8W4_GFX942_QI_MAX_TOKEN


@functools.cache
def _flydsl_gfx942_a8w4_candidates(out, model_dim, inter_dim, qi) -> tuple:
    """`(stage, kernel, block_m)` of the legacy tuner's `gen_flydsl_2stages_task` for
    gfx942 a8w4: the `_g942` stage 1 (`qi`: the `_qi` names too) whose tile fits
    gfx942's LDS at `model_dim`, and the a16w4 stage 2 at its own `block_m`, within
    160 KiB of LDS and with `tile_k` dividing `inter_dim` (its reduce and persist
    names too: the tuner leaves them out for bf16 activations only)."""
    from aiter.ops.flydsl.kernels.moe_2stage_a16wmix.gemm1_a8w4_gfx942 import (
        GFX942_LDS_BYTES,
        a8w4_gfx942_stage1_lds_bytes,
    )

    s1 = _flydsl_kernels("get_flydsl_stage1_kernels_a8w4_gfx942")
    s2 = _flydsl_kernels("get_flydsl_stage2_kernels", "bf16", "fp4", out)
    out_list = []
    for block_m in TUNE_BLOCK_MS:
        for name, k in s1.items():
            if (
                k["tile_m"] != block_m
                or (k["x_layout"] == "bf16" and not qi)
                or not _split_k_fits(k, model_dim)
            ):
                continue
            lds = a8w4_gfx942_stage1_lds_bytes(
                k["tile_m"],
                k["tile_n"],
                k["tile_k"],
                k.get("k_wave", 1),
                model_dim,
                k["x_layout"],
            )
            if lds <= GFX942_LDS_BYTES:
                out_list.append((1, name, block_m))
        for name, k in s2.items():
            lds = k["tile_m"] * (k["tile_k"] * 2 + k["tile_n"] * 4)
            if (
                k["tile_m"] == block_m
                and lds <= 160 * 1024
                and not inter_dim % k["tile_k"]
            ):
                out_list.append((2, name, block_m))
    return tuple(out_list)


def _gfx942_a16w(p) -> bool:
    """A g1u1 per-1x32 problem with bf16 X and MXFP4 or int4 weights on gfx942."""
    return (
        p.arch == GFX942
        and p.is_g1u1
        and p.quant_type == QuantType.per_1x32
        and p.act_in.dtype == dtypes.bf16
        and p.w1.dtype in (dtypes.fp4x2, dtypes.i4x2)
    )


def flydsl_param_space(segment, p, layout) -> tuple:
    """The FlyDSL candidates `segment` runs: its stage, and the kernels it owns. None
    for an activation whose FlyDSL tuned rows dispatch discards. Also on gfx942 for bf16
    X with MXFP4 or int4 weights (todo 5.49)."""
    if not (segment.accepts(p) and (tunable(p) or _gfx942_a16w(p))):
        return ()
    if p.activation.activation not in TUNED_ROW_ACTIVATIONS:
        return ()
    stage = 1 if segment.covers[0] <= Op.GEMM1 else 2
    return tuple(
        Params(kernel=name, block_m=block_m)
        for st, name, block_m in flydsl_candidates(p, layout)
        if st == stage and segment.owns(kernel_names.parse(name))
    )


def _mxmoe_g1_name(
    a_dtype, bm, bn, use_nt, inline_quant, hpf, act, k_wave, xcd, num_waves
):
    """Legacy `Mxfp4FlydslTuner._g1_kname`, in `_parse_mxfp4_g1_kname`'s token order;
    the output dtype is the activations'."""
    name = f"flydsl_mxmoe_g1_a{8 if a_dtype == 'fp8' else 4}w4_{bm}x{bn}x256"
    name += "_f16in" if inline_quant else ""
    name += "_hpf" if hpf else ""
    name += "_nt" if use_nt else ""
    name += "_fp8out" if a_dtype == "fp8" else ""
    name += {"situv2": "_situv2", "swiglu": "_swiglu"}.get(act, "")
    name += f"_kw{k_wave}" if k_wave > 1 else ""
    name += f"_xcd{xcd}" if xcd else ""
    return name + ("_w2" if num_waves == 2 else "")


@functools.cache
def _mxmoe_candidates(act, a_dtype, model_dim, inter_dim) -> tuple:
    """`(block_m, stage 1 names, stage 2 names)` of the legacy
    `Mxfp4FlydslTuner._candidate_rows` at its full search (`--mxfp4-search-mode full`;
    the default prune by tokens per expert is a tuner filter), without expert
    parallelism, which pairs every name of a `block_m`'s stage 1 with every one of its
    stage 2: the stage 1 variants for `a_dtype` ("fp4" or "fp8"; no block_m 16 for
    fp8) the kernel's `_assert_supported` accepts, and the layout GEMM2s with that
    `tile_m`; a `block_m` without both is left out."""
    from aiter.ops.flydsl.mxfp4_gemm1_kernels import _assert_supported

    stage1 = {}
    for bm, use_nt, inline_quant in sorted(MXFP4_G1_VARIANTS[a_dtype]):
        if a_dtype == "fp8" and bm == 16:
            continue
        for bn, num_waves, k_wave in itertools.product(
            (64, 128, 256), (4, 2), (1, 2, 4)
        ):
            for hpf in (False, True) if inline_quant else (False,):
                try:
                    _assert_supported(
                        D_HIDDEN=model_dim,
                        D_INTER=inter_dim,
                        BM=bm,
                        BN=bn,
                        BK=256,
                        use_nt=use_nt,
                        inline_quant=inline_quant,
                        prefetch_hidden=hpf,
                        a_dtype=a_dtype,
                        out_dtype=a_dtype,
                        act=act,
                        situ_beta=DEFAULT_SITUV2_BETA,
                        situ_linear_beta=DEFAULT_SITUV2_LINEAR_BETA,
                        num_waves=num_waves,
                        k_wave=k_wave,
                        native_scale_layout=bm == 16,
                    )
                except NotImplementedError:
                    continue
                for xcd in (0, 2, 4):
                    name = _mxmoe_g1_name(
                        a_dtype,
                        bm,
                        bn,
                        use_nt,
                        inline_quant,
                        hpf,
                        act,
                        k_wave,
                        xcd,
                        num_waves,
                    )
                    stage1.setdefault(bm, []).append(name)
    out = []
    for bm, names in sorted(stage1.items()):
        s2 = _flydsl_kernels(
            "get_flydsl_stage2_v2_kernels",
            a_dtype,
            "fp4",
            "bf16",
            bm,
            model_dim,
            inter_dim,
        )
        s2 = tuple(name for name, k in s2.items() if k["tile_m"] == bm)
        if s2:
            out.append((bm, tuple(names), s2))
    return tuple(out)


# fmt: off
# Hand-picked MXMOE pairs outside `_mxmoe_candidates` (stage 1 `_xcd1`/`_xcd5`/`_xcd6`,
# stage 2 `_sp<N>`, a stage 2 `tile_m` below its `block_m`), each a candidate for one
# tuned key only: `(arch, cu_num, tokens, model_dim, inter_dim, experts, topk,
# activation)` -> `(block_m, stage 1, stage 2)`, a4w4 with bf16 output.
_G1, _G2 = "flydsl_mxmoe_g1_a4w4_", "flydsl_moe2_layout_afp4_wfp4_bf16_"
_SILU, _SITUV2 = ActivationType.Silu, ActivationType.Situv2
MXMOE_LISTED = {
    (GFX950, 256, 4096, 3584, 384, 896, 16, _SITUV2):
        (128, _G1 + "128x256x256_situv2_xcd1", _G2 + "t64x256x128_reduce_sbm128_sp1601"),
    (GFX950, 256, 8192, 3584, 384, 896, 16, _SITUV2):
        (64, _G1 + "64x256x256_situv2_xcd2", _G2 + "t64x256x128_reduce_sbm64_sp1601"),
    (GFX950, 256, 4096, 7168, 256, 257, 9, _SILU):
        (128, _G1 + "128x256x256_xcd5", _G2 + "t128x256x128_reduce_sbm128_sp801"),
    (GFX950, 256, 8192, 7168, 256, 257, 9, _SILU):
        (128, _G1 + "128x256x256_xcd2", _G2 + "t128x256x128_reduce_sbm128_sp6404"),
    (GFX950, 256, 32768, 7168, 2048, 64, 8, _SILU):
        (128, _G1 + "128x256x256", _G2 + "t128x128x128_atomic_sbm128_sp102"),
    (GFX950, 256, 16384, 7168, 2048, 32, 8, _SILU):
        (128, _G1 + "128x256x256", _G2 + "t128x128x128_atomic_sbm128_sp102"),
    (GFX950, 256, 32768, 7168, 2048, 32, 8, _SILU):
        (128, _G1 + "128x256x256", _G2 + "t128x128x128_atomic_sbm128_sp102"),
    (GFX950, 256, 16384, 7168, 2048, 33, 8, _SILU):
        (128, _G1 + "128x256x256_xcd6", _G2 + "t128x128x128_atomic_sbm128_sp102"),
}
# fmt: on


def _mxmoe_listed(p) -> tuple:
    """`MXMOE_LISTED`'s pair for `p` as `(block_m, stage 1 names, stage 2 names)`."""
    if p.act_in.dtype != dtypes.fp4x2:
        return ()
    s = p.shape
    key = (p.arch, p.cu_num, s.m, s.model_dim, s.inter_dim, s.experts, s.topk)
    listed = MXMOE_LISTED.get((*key, p.activation.activation))
    return () if listed is None else ((listed[0], (listed[1],), (listed[2],)),)


def mxmoe_param_space(segment, p) -> tuple:
    """The MXMOE candidates `segment` owns, of its stage, each in a pair dispatch does
    not discard (`mxfp4_row_rejection`: e.g. a shape the generated auxiliary kernels do
    not cover); with `MXMOE_LISTED`'s pair for the key. None where the legacy tuner
    rejects the key: an output other than bf16, an activation MXMOE has no kernel for,
    doweight, or topk above the expert count. Either gate layout: the key has none, and
    dispatch runs the row on both (the legacy tuner times a4w4 separated, a8w4
    interleaved)."""
    if not (segment.accepts(p) and tunable(p)) or p.out_dtype != dtypes.bf16:
        return ()
    if p.activation.activation not in TUNED_ROW_ACTIVATIONS:
        return ()
    if "doweight_stage1" in p.features or p.shape.topk > p.shape.experts:
        return ()
    a_dtype = "fp8" if p.act_in.dtype == dtypes.fp8 else "fp4"
    act = get_flydsl_activation_name(p.activation.activation)
    gemm2 = Op.GEMM2 in segment.covers
    out, seen = [], set()
    for block_m, names1, names2 in _mxmoe_candidates(
        act, a_dtype, p.shape.model_dim, p.shape.inter_dim
    ) + _mxmoe_listed(p):
        names, partners = (names2, names1) if gemm2 else (names1, names2)
        for name in names:
            if (name, block_m) in seen or not segment.owns(kernel_names.parse(name)):
                continue
            pairs = (
                (partner, name) if gemm2 else (name, partner) for partner in partners
            )
            row = {"block_m": block_m, "ksplit": 0}
            if any(
                mxfp4_row_rejection(p, {**row, "kernelName1": kn1, "kernelName2": kn2})
                is None
                for kn1, kn2 in pairs
            ):
                seen.add((name, block_m))
                out.append(Params(kernel=name, block_m=block_m))
    return tuple(out)


class _FlydslStage1(Stage1):
    prefixes = (kernel_names.FLYDSL,)

    @property
    def capabilities(self):
        return with_clamps(
            a4w4_caps(pads=True)
            + a8w4_caps(pads=True)
            + mxfp8_caps(pads=True)
            + afp4_wfp8_caps(pads=True)
            + gfx1250_caps(a4w4_caps(pads=True)),
            RUNTIME_CLAMPS,
        )

    def reads(self, p):
        return (Buf("sorted", None), Buf("tokens", p.act_in))

    def check_row(self, p, row, kernel_name1=""):
        rejection = mxfp4_row_rejection(p, row)
        if rejection is not None:
            return rejection
        name = str(row.get("kernelName1", "") or "")
        if _splitk_activation_clamps(p, name, self.launched_out_dtype(p, row)):
            return None
        clamp = p.activation.swiglu_limit
        runs = "unclamped" if clamp is None else f"clamped at {clamp:g}"
        return RowRejection(
            f"[fused_moe] discarding tuned config {name!r} for {p.log_keys()}: it "
            f"cannot run {p.activation.kind} {runs} (split-K); using default heuristics"
        )

    def launched_out_dtype(self, p, row) -> str | None:
        """The output dtype tuned `row`'s stage 1 is launched with; None: its name's."""
        return None

    def row_params(self, p, row):
        return {"tuned": True}

    def build(self, p, params):
        from .ck_tile import flydsl_a16w4_silu

        # As in legacy: a tuned row gets the pad its stage 2 skips, the untuned
        # fallbacks the full pad.
        tuned = params.get("tuned", False)
        if tuned:
            inter_dim_pad = _stage1_inter_dim_pad(
                params.kernel2,
                p.shape.inter_dim,
                p.layout.intermediate_pad,
                "bias2" in p.features,
            )
        else:
            inter_dim_pad = p.layout.intermediate_pad
        # The SiLU heuristic's w1 may be gate/up-interleaved; its name says separated.
        gate_mode = {}
        if not tuned and flydsl_a16w4_silu(p):
            gate_mode = {"gate_mode": p.gate_mode.value}
        return functools.partial(
            _flydsl_stage1_wrapper,
            kernelName=params.kernel,
            activation=p.activation.activation,
            inter_dim_pad=inter_dim_pad,
            model_dim_pad=p.layout.hidden_pad,
            **gate_mode,
        )

    def metadata_fields(self, p, params):
        return {"has_bias": swiglu_bias(p, tuned=params.get("tuned", False))}

    def stage1_args(self, run, activation):
        if run.stage1_func is not _flydsl_stage1_wrapper:
            return {}
        c, metadata = run.c, run.metadata
        args = {}
        if _needs_swiglu_bias_support(run.dtype, c.quant_type) and metadata.has_bias:
            args["topk_ids"] = run.values["sorted"].topk_ids
        # It clamps silu whenever a finite limit is configured: the caller's limit.
        args["swiglu_limit"] = c["swiglu_limit"]
        if metadata.skip_inter_quant:
            args["v2_output_layout"] = True
        args["situ_beta"] = activation.situ_beta
        args["situ_linear_beta"] = activation.situ_linear_beta
        return args

    def param_space(self, p):
        return flydsl_param_space(self, p, layout=False)


class FlydslGemm1(_FlydslStage1):
    """A FlyDSL stage 1 writing the unquantized intermediate (for bf16 weights, in
    stage 2's layout)."""

    name = "flydsl.gemm1"
    covers = (Op.GEMM1, Op.ACT)

    @property
    def capabilities(self):
        return with_clamps(
            with_doweight(super().capabilities)
            + a16w4_caps()
            + a16wi4_caps()
            + a16w16_caps(),
            RUNTIME_CLAMPS,
        )

    def owns(self, kernel) -> bool:
        return (
            kernel is not None
            and kernel.family == kernel_names.FLYDSL
            and kernel.stage == 1
            and _stage1_fused_quant(kernel.format()) == ""
        )

    def produces(self, p, params):
        return Buf("inter", ScaleSpec(p.out_dtype))

    def default_params(self, p):
        kernels = flydsl_default_kernels(p)
        return None if kernels is None else _stage1_default_params(p, kernels)

    def default_warning(self, p):
        return flydsl_default_kernels(p).warning


class FlydslGemm1Quant(_FlydslStage1):
    """A FlyDSL stage 1 that quantizes its output to MXFP4 or mxfp8 (`_fp4` or `_fp8`
    in its options), in the v2 layout for an Opus layout GEMM2."""

    name = "flydsl.gemm1_q"
    reach = "tuned"
    covers = (Op.GEMM1, Op.QUANT_INTER)

    @property
    def capabilities(self):
        return with_doweight(super().capabilities)

    def owns(self, kernel) -> bool:
        return (
            kernel is not None
            and kernel.family == kernel_names.FLYDSL
            and kernel.stage == 1
            and _stage1_fused_quant(kernel.format()) != ""
        )

    def declines_row(self, p, row):
        kn1, _ = _row_names(row)
        fused = dtypes.fp8 if _stage1_fused_quant(kn1) == "fp8" else dtypes.fp4x2
        if kn1.startswith("flydsl_moe1_") and fused != p.act_in.dtype:
            return "FlyDSL stage 1 quantizes to another dtype than the activations"
        return None

    def produces(self, p, params):
        kernel = params.get("kernel")
        fmt = p.act_in if kernel is None else mx_inter(_stage1_fused_quant(kernel))
        return fused_inter(fmt, params.get("kernel2"))


class FlydslGemm1Gfx942(_FlydslStage1):
    """The gfx942 a8w4 FlyDSL stage 1 (`_g942` names, MI325X only): it decodes the
    MXFP4 weights to fp8 for gfx942's fp8 MFMA, reads w1 relaid for it
    (`shuffle_weight_a8w4_gfx942`) and the activations `quant.a1` quantized, or the
    caller's fp8 ones with the scales `quant.a1` sorted (their scales in the sorted
    layout), and writes its own sorted bf16 intermediate, which the a16w4 stage 2
    reads as it is."""

    name = "flydsl.gemm1_g942"
    reach = "tuned"
    covers = (Op.GEMM1, Op.QUANT_INTER)
    # The `_qi` names quantize the bf16 activations themselves (x_layout "bf16").
    quantizes_input = False

    @property
    def capabilities(self):
        return with_clamps(a8w4_gfx942_caps(), RUNTIME_CLAMPS)

    def owns(self, kernel) -> bool:
        if kernel is None or kernel.family != kernel_names.FLYDSL or kernel.stage != 1:
            return False
        moe_kernels = _get_flydsl_moe_kernels()
        params = moe_kernels.get_flydsl_kernel_params(kernel.format())
        return (
            moe_kernels.is_a8w4_gfx942_kernel(params)
            and (params.get("x_layout") == "bf16") == self.quantizes_input
        )

    def reads(self, p):
        return (Buf("sorted", None), Buf("tokens", p.act_in))

    def produces(self, p, params):
        return Buf("inter", a16w4())

    def check_call(self, run):
        """Legacy's check that w1, its scale and the activations fit the kernel."""
        c = run.c
        kernel_name = run.metadata.stage1.keywords["kernelName"]
        moe_kernels = _get_flydsl_moe_kernels()
        moe_kernels.check_a8w4_gfx942_inputs(
            c["w1"],
            c["w1_scale"],
            c["hidden_states"],
            None,
            moe_kernels.get_flydsl_kernel_params(kernel_name),
            kernel_name,
        )


class FlydslGemm1Gfx942Raw(FlydslGemm1Gfx942):
    """`flydsl.gemm1_g942` on the caller's bf16 activations, which it quantizes
    itself (the `_qi` names)."""

    name = "flydsl.gemm1_g942_qi"
    covers = (Op.QUANT_A1, Op.QUANT_INTER)
    quantizes_input = True

    def reads(self, p):
        return (Buf("sorted", None), CALL_INPUT)

    def raw_input(self, c):
        return c["hidden_states"].to(dtypes.bf16)


def fused_inter(fmt, kernel2) -> Buf:
    """The intermediate a FlyDSL or Opus stage 1 quantizing it to `fmt` writes for
    GEMM2 `kernel2` (None before it is chosen): for a layout name (`_moe2_layout_`,
    legacy `skip_inter_quant`) it writes the v2 layout, else token-major."""
    if kernel2 and "_moe2_layout_" in kernel2:
        return Buf("inter", fmt, rows="expert_sorted", scales="v2")
    return Buf("inter", fmt)


def _mx_dtypes() -> dict:
    # dtypes.fp8 depends on the arch, so it is read per call.
    return {"fp4": dtypes.fp4x2, "fp8": dtypes.fp8}


def mx_inter(a_dtype) -> ScaleSpec | None:
    """The per-1x32 intermediate a FlyDSL name's dtype token ("fp4", "fp8") stands
    for; None (any) for no token or another one."""
    dtype = _mx_dtypes().get(a_dtype)
    return None if dtype is None else scale_spec(QuantType.per_1x32, dtype)


def mx_token(dtype) -> str:
    """The FlyDSL name token ("fp4", "fp8") of a per-1x32 dtype; "" for another."""
    return next((t for t, d in _mx_dtypes().items() if d == dtype), "")


def layout_gemm2_inter(kernel2) -> ScaleSpec | None:
    """The intermediate a layout GEMM2 name reads; None before it is chosen."""
    cfg = parse_flydsl_v2_gemm2_kernel(kernel2) if kernel2 else None
    return None if cfg is None else mx_inter(cfg["a_dtype"])


def layout_gemm2_reads(reads, kernel) -> tuple:
    """`reads` (sort, intermediate) of a segment running layout GEMM2 `kernel`,
    narrowed to the sort block its name fixes (`sbm`; without it the kernel takes the
    sort's) and the intermediate format it reads."""
    cfg = parse_flydsl_v2_gemm2_kernel(kernel) if kernel else None
    if cfg is None:
        return reads
    sort, inter = reads
    fmt = mx_inter(cfg["a_dtype"])
    return (
        dataclasses.replace(sort, block_m=cfg["sort_block_m"] or None),
        inter if fmt is None else dataclasses.replace(inter, fmt=fmt),
    )


class FlydslGemm1Layout(_FlydslStage1):
    """A FlyDSL stage 1 writing the sorted, quantized input of a layout GEMM2."""

    name = "flydsl.gemm1_layout"
    reach = "tuned"
    covers = (Op.GEMM1, Op.QUANT_INTER)

    def owns(self, kernel) -> bool:
        return (
            kernel is not None
            and kernel.family == kernel_names.FLYDSL
            and kernel.stage == 1
        )

    def reads(self, p):
        return (
            Buf("sorted", None, rows=frozenset({"expert_sorted", "aux_sorted"})),
            Buf("tokens", p.act_in),
        )

    def declines_row(self, p, row):
        return unquantized_layout_input(row)

    def launched_out_dtype(self, p, row):
        kn1, kn2 = _row_names(row)
        cfg = parse_flydsl_v2_gemm2_kernel(layout_gemm2_kernel(p, kn1, kn2))
        return None if cfg is None else cfg["a_dtype"]

    def produces(self, p, params):
        return Buf(
            "inter",
            layout_gemm2_inter(params.get("kernel2")),
            rows="expert_sorted",
            scales="v2",
        )

    def build(self, p, params):
        stage1 = super().build(p, params)
        stage1.keywords["out_dtype"] = self._a_dtype(params)
        return stage1

    @staticmethod
    def _a_dtype(params):
        return parse_flydsl_v2_gemm2_kernel(params.kernel2)["a_dtype"]

    def effective_kernel(self, p, params):
        """The kernel's registry params with the `out_dtype` `build` gives it: a plain
        stage 1 name under a layout GEMM2 runs as its `_fp4` / `_fp8` candidate. The
        name itself if the registry does not parse it."""
        from .flydsl import _get_flydsl_moe_kernels

        kernel = params.get("kernel", "")
        parsed = _get_flydsl_moe_kernels().get_flydsl_kernel_params(kernel)
        if parsed is None:
            return kernel
        kernel2 = parse_flydsl_v2_gemm2_kernel(params.get("kernel2") or "")
        if kernel2 is not None:
            parsed = {**parsed, "out_dtype": kernel2["a_dtype"]}
        return Params(parsed)

    def param_space(self, p):
        return flydsl_param_space(self, p, layout=True)


class FlydslGemm2(Stage2):
    name = "flydsl.gemm2"
    prefixes = (kernel_names.FLYDSL,)
    covers = (Op.GEMM2, Op.REDUCE)

    @property
    def capabilities(self):
        return (
            with_doweight(
                a4w4_caps(pads=True)
                + a8w4_caps(pads=True)
                + mxfp8_caps(pads=True)
                + afp4_wfp8_caps(pads=True)
                + gfx1250_caps(a4w4_caps(pads=True))
            )
            + a16w4_caps()
            + a16wi4_caps()
            + a8w4_gfx942_caps()
            + a16w16_caps()
        )

    def owns(self, kernel) -> bool:
        return (
            kernel is not None
            and kernel.family == kernel_names.FLYDSL
            and kernel.stage == 2
        )

    def reads(self, p):
        # On gfx942, fp8 activations into MXFP4 weights reach stage 2 as the bf16
        # intermediate of `flydsl.gemm1_g942`, which only the a16w4 kernels read.
        inter = a16w4() if gfx942_a8w4(p) else p.act_in
        return (Buf("sorted", None), Buf("inter", inter))

    def produces(self, p, params):
        return Buf("out", ScaleSpec(p.out_dtype))

    def check_row(self, p, row, kernel_name1=""):
        return mxfp4_row_rejection(p, row)

    def default_params(self, p):
        kernels = flydsl_default_kernels(p)
        return None if kernels is None else Params(kernel=kernels.kernel2)

    def build(self, p, params):
        return functools.partial(
            _flydsl_stage2_wrapper,
            kernelName=params.kernel,
            inter_dim_pad=p.layout.intermediate_pad,
            model_dim_pad=p.layout.hidden_pad,
        )

    def row_params(self, p, row):
        return {"tuned": True}

    def metadata_fields(self, p, params):
        return {"stage2_has_bias": swiglu_bias(p, tuned=params.get("tuned", False))}

    def stage2_args(self, run, params):
        return _flydsl_stage2_args(run)

    def param_space(self, p):
        return flydsl_param_space(self, p, layout=False)


def layout_gemm2_kernel(p, kernel_name1, kernel_name2) -> str:
    """The layout GEMM2 `kernel_name2` runs as: an fp8 GEMM2 input (`q_dtype_a2`, else
    AITER_SITUV2_A4W4_FP8_INTER) renames an fp4 layout GEMM2 to its fp8 twin."""
    fp8_inter = (
        p.inter.dtype == dtypes.fp8
        if p.inter is not None
        else overrides.a4w4_fp8_inter()
    )
    if (
        fp8_inter
        and p.act_in.dtype == dtypes.fp4x2
        and kernel_name2.startswith("flydsl_moe2_layout_afp4_")
        and kernel_name1.startswith("flydsl_moe1_")
    ):
        return kernel_name2.replace("_afp4_", "_afp8_", 1)
    return kernel_name2


class FlydslLayoutGemm2(Stage2):
    """A FlyDSL v2 GEMM2 (`flydsl_moe2_layout_*`) with the atomic or reduce epilog."""

    name = "flydsl_layout.gemm2"
    reach = "tuned"
    prefixes = (kernel_names.FLYDSL_LAYOUT,)
    covers = (Op.GEMM2, Op.REDUCE)
    scatter = False

    @property
    def capabilities(self):
        return a4w4_caps(interleave=True) + a8w4_caps() + mxfp8_caps()

    def owns(self, kernel) -> bool:
        if kernel is None or kernel.family != kernel_names.FLYDSL_LAYOUT:
            return False
        cfg = parse_flydsl_v2_gemm2_kernel(kernel.format())
        return cfg is not None and (cfg["epilog"] == "scatter") == self.scatter

    def reads(self, p):
        return (
            Buf("sorted", None),
            Buf("inter", None, rows="expert_sorted", scales="v2"),
        )

    def reads_with(self, p, params):
        return layout_gemm2_reads(self.reads(p), params.get("kernel"))

    def produces(self, p, params):
        return Buf("out", ScaleSpec(p.out_dtype))

    def check_row(self, p, row, kernel_name1=""):
        return mxfp4_row_rejection(p, row)

    def stage2_kernel(self, p, kernel_name1, kernel_name2):
        return layout_gemm2_kernel(p, kernel_name1, kernel_name2)

    def build(self, p, params):
        s = p.shape
        return functools.partial(
            _flydsl_v2_stage2_wrapper,
            kernelName=params.kernel,
            model_dim=s.model_dim,
            inter_dim=s.inter_dim,
            num_experts=s.experts,
        )

    def metadata_fields(self, p, params):
        return {"stage2_has_bias": swiglu_bias(p)}

    def stage2_args(self, run, params):
        return _flydsl_stage2_args(run)

    def param_space(self, p):
        return flydsl_param_space(self, p, layout=True)


class FlydslLayoutGemm2Scatter(FlydslLayoutGemm2):
    """A FlyDSL v2 GEMM2 with the scatter epilog: it reads the auxiliary sort."""

    name = "flydsl_layout.gemm2_scatter"
    scatter = True

    def reads(self, p):
        return (
            Buf("sorted", None, rows="aux_sorted"),
            Buf("inter", None, rows="expert_sorted", scales="v2"),
        )


def _mxmoe_input_quantized(kernel_name1) -> bool:
    """Whether MXMOE stage 1 `kernel_name1` reads activations `quant.a1` quantized: fp8
    ones unless it quantizes inline, fp4 ones unless block_m is 16. A name the MXMOE
    parser rejects counts as quantized, so `mxmoe.gemm1`'s `check_row` discards or
    raises on it as legacy does."""
    try:
        p1 = _parse_mxfp4_g1_kname(kernel_name1)
    except (KeyError, ValueError):
        return True
    if p1["a_dtype"] == "fp8":
        return not p1["inline_quant"]
    return p1["BM"] != 16


class MxmoeGemm1(Stage1):
    """MXMOE stage 1 (`flydsl_mxmoe_g1_*`) on activations `quant.a1` quantized; writes
    its own sorted, quantized intermediate."""

    name = "mxmoe.gemm1"
    prefixes = (kernel_names.MXMOE,)
    covers = (Op.GEMM1, Op.QUANT_INTER)

    @property
    def capabilities(self):
        return with_clamps(a4w4_caps(interleave=True) + a8w4_caps(), RUNTIME_CLAMPS)

    def owns(self, kernel) -> bool:
        return (
            kernel is not None
            and kernel.family == kernel_names.MXMOE
            and kernel.stage == 1
            and _mxmoe_input_quantized(kernel.format())
        )

    def reads(self, p):
        return (Buf("sorted", None, rows="aux_sorted"), Buf("tokens", p.act_in))

    def produces(self, p, params):
        kernel = params.get("kernel")
        fmt = mx_inter(_parse_mxfp4_g1_kname(kernel)["out_dtype"]) if kernel else None
        return Buf("inter", fmt, rows="expert_sorted", scales="mxmoe")

    def check_row(self, p, row, kernel_name1=""):
        return mxfp4_row_rejection(p, row)

    def build(self, p, params):
        p1 = _parse_mxfp4_g1_kname(params.kernel)
        return functools.partial(
            _mxfp4_a4w4_stage1_fw,
            kernelName1=params.kernel,
            interleave=(p.gate_mode == GateMode.INTERLEAVE),
            native_scale_layout=native_scale_layout_for(
                p1["BM"], p1["out_dtype"], params.kernel2
            ),
        )

    def default_params(self, p):
        if self.reach != "ranked":
            return None
        return _stage1_default_params(p, mxmoe_default_kernels(p))

    def default_warning(self, p):
        return mxmoe_default_kernels(p).warning

    def metadata_fields(self, p, params):
        p1 = _parse_mxfp4_g1_kname(params.kernel)
        return {
            "block_m": p1["BM"],
            # Legacy's value before its run-time override; the run follows the plan.
            "prequant": p1["a_dtype"] == "fp8" and not p1["inline_quant"],
            "has_bias": "bias1" in p.features,
        }

    def stage1_args(self, run, activation):
        if run.stage1_func is not _mxfp4_a4w4_stage1_fw:
            return {}
        # Its activation comes from its name and the betas enter its compile key.
        return {
            "swiglu_limit": activation.swiglu_limit,
            "situ_beta": activation.situ_beta,
            "situ_linear_beta": activation.situ_linear_beta,
        }

    def param_space(self, p):
        return mxmoe_param_space(self, p)


class MxmoeGemm1Raw(MxmoeGemm1):
    """MXMOE stage 1 on the caller's activations, which it quantizes inline."""

    name = "mxmoe.gemm1_raw"
    reach = "tuned"
    covers = (Op.QUANT_A1, Op.QUANT_INTER)

    def owns(self, kernel) -> bool:
        return (
            kernel is not None
            and kernel.family == kernel_names.MXMOE
            and kernel.stage == 1
            and not _mxmoe_input_quantized(kernel.format())
        )

    def reads(self, p):
        return (Buf("sorted", None, rows="aux_sorted"), CALL_INPUT)


MXMOE_GEMM1_RAW = MxmoeGemm1Raw()


class MxmoeGemm1Unsorted(MxmoeGemm1Raw):
    """MXMOE stage 1 that also routes the call: a `_unsorted` kernel takes the topk ids
    and weights unsorted, a sorting block per route, and writes the sort's outputs
    with its intermediate, so no sort launches. It hands on that routing
    ("route_blocks") as a side output for GEMM2.

    The call's routing tensors must allow it (`CallFacts.unsorted_routes`), and the
    row's GEMM2 must accumulate atomically into the zeroed output (`fits_row`); where
    either fails, `mxmoe.gemm1_raw` runs the row after `sort.aux`. No expert
    parallelism: both GEMM grids are sized for the routes of all experts; no
    `num_local_tokens`, which only a sort reads. Why the
    routing condition is a call fact: `problem.MoeProblem`, whose example this is.
    Where the presort the call consumed matches (`presorted_routing`), the kernel reads
    it as `mxmoe.gemm1_raw` reads a sort, as legacy's does."""

    name = "mxmoe.gemm1_unsorted"
    reach = "tuned"
    covers = (Op.SORT, Op.QUANT_INTER)
    structure_params = frozenset({"block_m"})

    @property
    def capabilities(self):
        return tuple(
            replace(
                cap,
                features=cap.features - {"ep_mask", "num_local_tokens"},
                facts=FrozenMap({"unsorted_routes": True}),
            )
            for cap in super().capabilities
        )

    def owns(self, kernel) -> bool:
        if not super().owns(kernel):
            return False
        try:
            return _parse_mxfp4_g1_kname(kernel.format())["unsorted"]
        except (KeyError, ValueError):
            return False

    def fits_row(self, p, row) -> bool:
        try:
            return parse_g2_kname_any(row.get("kernelName2", ""))["atomic"]
        except (KeyError, ValueError):
            return False

    def reads(self, p):
        return (CALL_INPUT,)

    def side_outputs(self, p, params):
        return (
            Buf("sorted", None, rows="route_blocks", block_m=params.get("block_m")),
        )

    def routing_args(self, run):
        return {
            "topk_weights": run.c["topk_weight"],
            "sorted_weights_out": run.values["sorted"].weights,
        }

    def execute(self, run, params):
        c = run.c
        presorted = presorted_routing(run, not call_params(run)[0])
        if presorted is not None:
            _sorted(run, presorted)
            if not run.done:
                MXMOE_GEMM1_RAW.execute(run, params)
            return
        ids, weights, expert_ids, num_valid, moe_buf = unsorted_routes(
            c["topk_ids"], c.model_dim, c.dtype, c["output"]
        )
        # `m_indices` is not read; set, it hands GEMM1 `moe_buf` to zero.
        _sorted(
            run,
            Sorted(
                ids,
                weights,
                expert_ids,
                num_valid,
                c["topk_ids"],
                moe_buf,
                m_indices=ids,
            ),
        )
        if not run.done:
            super().execute(run, params)


class MxmoeGemm2(Stage2):
    """MXMOE stage 2: a native `flydsl_mxmoe_g2_*` kernel or a layout GEMM2."""

    name = "mxmoe.gemm2"
    prefixes = (kernel_names.MXMOE, kernel_names.FLYDSL_LAYOUT)
    covers = (Op.GEMM2, Op.REDUCE)

    @property
    def capabilities(self):
        return a4w4_caps(interleave=True) + a8w4_caps()

    def owns(self, kernel) -> bool:
        if kernel is None or kernel.stage != 2:
            return False
        if kernel.family == kernel_names.MXMOE:
            return True
        return (
            kernel.family == kernel_names.FLYDSL_LAYOUT
            and parse_flydsl_v2_gemm2_kernel(kernel.format()) is not None
        )

    def reads(self, p):
        return (
            Buf("sorted", None, rows=frozenset({"aux_sorted", "route_blocks"})),
            Buf("inter", None, rows="expert_sorted", scales="mxmoe"),
        )

    def reads_with(self, p, params):
        return layout_gemm2_reads(self.reads(p), params.get("kernel"))

    def produces(self, p, params):
        return Buf("out", ScaleSpec(p.out_dtype))

    def check_row(self, p, row, kernel_name1=""):
        return mxfp4_row_rejection(p, row)

    def default_params(self, p):
        return Params(kernel=mxmoe_default_kernels(p).kernel2)

    def build(self, p, params):
        return functools.partial(_mxfp4_a4w4_stage2_fw, kernelName2=params.kernel)

    def metadata_fields(self, p, params):
        is_layout_gemm2 = parse_flydsl_v2_gemm2_kernel(params.kernel) is not None
        return {"stage2_has_bias": "bias2" in p.features and is_layout_gemm2}

    def stage2_args(self, run, params):
        return _flydsl_stage2_args(run)

    def param_space(self, p):
        return mxmoe_param_space(self, p)
