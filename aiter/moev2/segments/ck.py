# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""CK 2-stage kernels (`moe_ck2stages_gemm1_*` / `moe_ck2stages_gemm2_*`).

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
`ck_moe_stage1` and `_require_shuffled_gfx950_fp8` moved here from aiter/fused_moe.py
and are shared with the legacy MoE path (re-exported from aiter.fused_moe, run by legacy
MoE calls): changes to them must keep legacy behavior
(`python tests/moe_dispatch/snapshot.py --check`). Please coordinate any change in this
module with the moev2 owners (@qli88). See aiter/moev2/README.md.
"""

import functools
from dataclasses import replace

import torch

import aiter
from aiter import ActivationType, QuantType, dtypes
from aiter.ops.moe_limits import RUNTIME_SILU_LIMIT_QUANT_TYPES, normalize_swiglu_limit

from ..archs import GFX942, GFX950, GFX1201, GFX1250_FAMILY
from ..dispatch import kernel_names, overrides
from ..dispatch.buf import Buf
from ..dispatch.ops import Op
from ..policy import quant_remap
from ..problem import ScaleSpec, scale_spec
from .base import (
    FIXED_SWIGLU,
    RUNTIME_CLAMPS,
    RUNTIME_SILU,
    Cap,
    Params,
    RowRejection,
)
from .defaults import TUNE_BLOCK_MS, default_stage1_params, tunable
from .stage import Stage1, Stage2


def ck_moe_stage1(
    hidden_states,
    w1,  # [E, inter_dim*2, model_dim]
    w2,  # [E, model_dim, inter_dim]
    sorted_token_ids,  # [max_num_tokens_padded]
    sorted_expert_ids,  # [max_num_m_blocks]
    num_valid_ids,  # [1]
    out,
    topk,
    block_m,
    a1_scale,
    w1_scale,
    kernelName="",
    sorted_weights=None,
    quant_type=aiter.QuantType.No,
    activation=ActivationType.Gelu,
    splitk=1,
    use_non_temporal_load=False,
    dtype=None,
    swiglu_limit=None,
):
    limit = None
    if swiglu_limit and activation == ActivationType.Silu:
        limit = normalize_swiglu_limit(swiglu_limit)
        if limit is not None:
            quant_type = quant_remap.get(quant_type, quant_type)
            w1_dtype = getattr(w1, "dtype", None)
            if quant_type not in RUNTIME_SILU_LIMIT_QUANT_TYPES or (
                w1_dtype != dtypes.fp8
            ):
                raise NotImplementedError(
                    f"CK MoE stage1 cannot apply swiglu_limit={swiglu_limit!r} for "
                    f"{quant_type} with weight dtype {w1_dtype}; only FP8 "
                    "per_1x128 / per_Token / per_Tensor have a clamped CK SiLU "
                    "epilogue (clamp before SiLU)."
                )
            if kernelName and ("Splitk" in kernelName or "_silu_" not in kernelName):
                raise ValueError(
                    "Runtime SiLU clamp requires a non-split CK SiLU kernel"
                )
            splitk = 0
    token_num = hidden_states.shape[0]
    is_splitk = quant_type == QuantType.per_1x128 and splitk > 1
    if is_splitk:
        # CK kernel zeros this buffer via hipMemsetAsync when KBatch > 1
        sorted_size = min(token_num * topk * block_m, sorted_token_ids.shape[0])
        tmp_out = torch.empty(
            (sorted_size, w1.shape[1]), dtype=dtypes.fp32, device=out.device
        )
    else:
        tmp_out = out
    aiter.ck_moe_stage1_fwd(
        hidden_states,
        w1,
        w2,
        sorted_token_ids,
        sorted_expert_ids,
        num_valid_ids,
        tmp_out,
        topk,
        kernelName,
        w1_scale,
        a1_scale,
        block_m,
        sorted_weights,
        quant_type,
        activation,
        splitk if is_splitk else 0,
        use_non_temporal_load,
        out.dtype,
        limit,
    )
    if is_splitk:
        valid_out = tmp_out[: token_num * topk, :]
        if activation == ActivationType.Silu:
            aiter.silu_and_mul(out, valid_out.view(dtypes.fp32))
        elif activation == ActivationType.Gelu:
            aiter.gelu_and_mul(out, valid_out.view(dtypes.fp32))
        else:
            raise ValueError(
                f"Unsupported activation for split-k post-activation: {activation}"
            )
    return out


def _require_shuffled_gfx950_fp8(gfx, q_dtype_w, q_type, weights_shuffled):
    # is_shuffled is true when either weight is tagged. weights_shuffled is
    # the both-weights flag when the caller passed opus_weights_shuffled,
    # which fused_moe and fused_moe_2stages do. gfx is the live device;
    # get_gfx() follows GPU_ARCHS and can hide an actual gfx950 process.
    if (
        gfx == GFX950
        and q_dtype_w == dtypes.fp8
        and q_type in (QuantType.per_Tensor, QuantType.per_Token)
        and not weights_shuffled
    ):
        raise RuntimeError(
            "gfx950 fp8 CK MoE reads the shuffle_weight() layout on "
            "both w1 and w2; unshuffled per_Tensor and per_Token "
            "weights are unsupported"
        )


def per_tensor_fp8():
    """fp8 per-tensor `ScaleSpec` of the running arch (e4m3fnuz on gfx942)."""
    return scale_spec(QuantType.per_Tensor, dtypes.fp8)


def _cap(specs, weights=None):
    """Padding is taken and ignored: the kernels size from the weights, whose padded
    rows and columns are zero."""
    weights = specs if weights is None else weights
    return Cap(
        arch=frozenset({GFX942, GFX950}),
        act_in=specs,
        w1=weights,
        w2=weights,
        out_dtype=frozenset({dtypes.bf16, dtypes.fp16}),
        activation=frozenset({"silu", "gelu", "swiglu", "gelutanh"}),
        gate_mode=frozenset({"separated"}),
        features=frozenset(
            {"ep_mask", "num_local_tokens", "doweight_stage1", "act_scales", "a1_scale"}
        ),
        pads=True,
    )


def per_token_fp8():
    """fp8 per-token `ScaleSpec` of the running arch."""
    return scale_spec(QuantType.per_Token, dtypes.fp8)


def blockscale_fp8():
    """fp8 `ScaleSpec` with 1x128 activation groups (128x128 weight blocks)."""
    return scale_spec(QuantType.per_1x128, dtypes.fp8)


def a8w8_per_tensor_caps():
    return (_cap(frozenset({per_tensor_fp8()})),)


def relu2_per_tensor_caps():
    """Gate-only Relu2, per-tensor fp8, as legacy runs it since #9185: gfx950, CK's
    non-gated stage 1 (`N = w1.size(1)`), without doweight_stage1."""
    cap = _cap(frozenset({per_tensor_fp8()}))
    return (
        replace(
            cap,
            arch=frozenset({GFX950}),
            activation=frozenset({"relu2"}),
            g1u1=frozenset({False}),
            features=cap.features - {"doweight_stage1"},
        ),
    )


def a8w8_per_token_caps():
    return (_cap(frozenset({per_token_fp8()})),)


def a8w8_blockscale_caps():
    return (_cap(frozenset({blockscale_fp8()})),)


def per_tensor_int8():
    return scale_spec(QuantType.per_Tensor, dtypes.i8)


def per_token_int8():
    return scale_spec(QuantType.per_Token, dtypes.i8)


def per_tensor_int4():
    """int4 weights packed eight to a `uint32`, one scale per expert (fp8
    activations)."""
    return scale_spec(QuantType.per_Tensor, torch.uint32)


def per_token_int4():
    """int4 weights packed eight to a `uint32`, per-token scales (fp8 activations)."""
    return scale_spec(QuantType.per_Token, torch.uint32)


def int8_per_tensor_caps():
    return (_cap(frozenset({per_tensor_int8()})),)


def int8_per_token_caps():
    return (_cap(frozenset({per_token_int8()})),)


def int4_per_tensor_caps():
    return (_cap(frozenset({per_tensor_fp8()}), frozenset({per_tensor_int4()})),)


def int4_per_token_caps():
    return (_cap(frozenset({per_token_fp8()}), frozenset({per_token_int4()})),)


def a16w16_caps():
    """bf16/fp16 activations and weights, unquantized (`QuantType.No`)."""
    return tuple(
        _cap(frozenset({scale_spec(QuantType.No, d)}))
        for d in (dtypes.bf16, dtypes.fp16)
    )


def a4w4_caps():
    """MXFP4 activations and weights, as the a4w4 path runs them: gfx950."""
    from .mxfp4 import a4w4_caps

    return tuple(
        replace(cap, features=cap.features | {"doweight_stage1"}) for cap in a4w4_caps()
    )


def a8w4_caps():
    """mxfp8 activations into MXFP4 weights, as the a8w4 path runs them: gfx950, gate
    and up separated."""
    from .mxfp4 import a8w4_caps

    return tuple(
        replace(
            cap,
            gate_mode=frozenset({"separated"}),
            features=cap.features | {"doweight_stage1"},
        )
        for cap in a8w4_caps()
    )


def a16w4_caps():
    """bf16 activations into MXFP4 weights, GELU and SiLU with gate and up separated:
    `quant.a1` quantizes them to MXFP4 for them, as legacy does for any activation but
    Swiglu, SiTUv2 and Relu2 off the FlyDSL a16w4 port, so the fp4 x fp4 instances run
    (no kernel reads the caller's activation scales, as in legacy). CK has no bf16 x
    fp4 instance, and its fp4-weight instances have no gfx942 code
    (`gen_instances.py`: `#ifndef __gfx942__`)."""
    from .mxfp4 import a16w4_caps

    # The formats of the FlyDSL a16w4 caps, which differ only in arch, activation,
    # gate mode and features.
    return (
        replace(
            a16w4_caps()[0],
            arch=frozenset({GFX950}),
            activation=frozenset({"gelu", "silu"}),
            gate_mode=frozenset({"separated"}),
            features=frozenset(
                {
                    "ep_mask",
                    "num_local_tokens",
                    "doweight_stage1",
                    "act_scales",
                    "a1_scale",
                }
            ),
            pads=False,
        ),
    )


def mxfp8_caps():
    """mxfp8 activations and weights, gate and up separated: legacy's CK branch takes
    them, though `gen_instances.py` builds no f8 1x32 instance ahead of time."""
    from .mxfp4 import mxfp8_caps

    return tuple(
        replace(
            cap,
            gate_mode=frozenset({"separated"}),
            features=cap.features | {"doweight_stage1"},
        )
        for cap in mxfp8_caps()
    )


def mx_gfx1250_caps():
    """MXFP4 or mxfp8 activations into MXFP4 or mxfp8 weights on gfx1250, where legacy
    runs CK for those its other branches leave, g1u0 and any gate/up layout included
    (`mxfp4.gfx1250_caps`)."""
    from .mxfp4 import a4w4_caps, a8w4_caps, afp4_wfp8_caps, gfx1250_caps, mxfp8_caps

    return gfx1250_caps(a4w4_caps() + a8w4_caps() + mxfp8_caps() + afp4_wfp8_caps())


def _with_gfx1201(caps):
    """`caps` on gfx1201 too, where legacy runs CK for every key, from a tuned row or
    with its defaults (entry `ck_gfx1201`), though aiter tests no CK MoE there: only
    the rows tuned on gfx1201 (#4815's) were measured working (todo 1b.2)."""
    return tuple(replace(cap, arch=cap.arch | {GFX1201}) for cap in caps)


def gfx1250_act_specs(spec):
    """The activation specs legacy keys gfx1250 calls with in place of `spec`: the
    policy gives every format MXFP4 activations there, fp8 under AITER_FORCE_A8W4
    (`resolve_activation_dtype`), with the quant type's grouping."""
    return tuple(replace(spec, dtype=d) for d in (dtypes.fp4x2, dtypes.fp8))


def with_gfx1250(caps):
    """`caps` and their copies on gfx1250 for g1u1 weights with gate and up interleaved
    (legacy raises for any other g1u1 layout there, which the paths refuse) and g1u0
    ones, one per activation format it keys there (`gfx1250_act_specs`): its 2-stage
    branch picks the kernels it picks on gfx950 for the weights, whatever the
    activations and the gate mode, which these kernels do not read, and reads a g1u0
    w1 as gate and up halves (todo 5.3, 5.164: not run on gfx1250)."""
    return caps + tuple(
        replace(
            cap,
            arch=frozenset(GFX1250_FAMILY),
            act_in=frozenset({spec}),
            gate_mode=frozenset({"separated", "interleave"}),
            g1u1=frozenset({True, False}),
        )
        for cap in caps
        for act_in in cap.act_in
        for spec in gfx1250_act_specs(act_in)
    )


def _clamps_silu(cap) -> bool:
    """CK stage 1 clamps a SiLU at the call's value (`ck_moe_stage1`): fp8 weights of
    `RUNTIME_SILU_LIMIT_QUANT_TYPES`, per-tensor and per-token ones only with fp8
    activations (legacy raises for the gfx1250 MXFP4 ones; it hands a 1x128 clamp to
    the kernel whatever the activations)."""
    if not cap.w1 <= {per_tensor_fp8(), per_token_fp8(), blockscale_fp8()}:
        return False
    return cap.w1 == {blockscale_fp8()} or all(
        spec.dtype == dtypes.fp8 for spec in cap.act_in
    )


def ck_2stage_caps():
    """The `gen_instances.py` build list: f8 and i8 (and f8 x i4) per-tensor/per-token,
    f8 1x128, fp4 1x32 (fp4 or fp8 activations, and bf16 ones quantized to fp4 for
    GELU), and unquantized f16/b16; the f8 1x32 calls legacy hands the CK branch, and
    gate-only Relu2 per-tensor fp8. On gfx1201 only f16/b16 and f8 1x128
    (`_with_gfx1201`); on gfx1250 the formats but MXFP4 and mxfp8 weights, at the
    activations legacy keys there (`with_gfx1250`)."""
    return (
        with_gfx1250(a8w8_per_tensor_caps())
        + relu2_per_tensor_caps()
        + with_gfx1250(a8w8_per_token_caps())
        + with_gfx1250(_with_gfx1201(a8w8_blockscale_caps()))
        + with_gfx1250(int8_per_tensor_caps())
        + with_gfx1250(int8_per_token_caps())
        + with_gfx1250(int4_per_tensor_caps())
        + with_gfx1250(int4_per_token_caps())
        + a4w4_caps()
        + a16w4_caps()
        + a8w4_caps()
        + mxfp8_caps()
        + mx_gfx1250_caps()
        + with_gfx1250(_with_gfx1201(a16w16_caps()))
    )


def ck_stage1_caps():
    """Stage 1 splits w1 into gate and up (`N = w1.size(1) / 2`) for every activation
    but Relu2: g1u1 only, unless the cap is gate-only Relu2."""
    return tuple(
        cap if cap.g1u1 is not None else replace(cap, g1u1=frozenset({True}))
        for cap in ck_2stage_caps()
    )


def _ck_dtype(dtype):
    """The codegen name of a dtype (legacy `dtype2str_dict`), for either fp8; None for
    a dtype the codegen has no name for."""
    if dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
        return "f8"
    return {
        dtypes.fp16: "f16",
        dtypes.bf16: "b16",
        dtypes.i8: "i8",
        dtypes.fp4x2: "fp4x2",
        torch.uint32: "i4",
        torch.int4: "i4",
    }.get(dtype)


def ck_module_builds(p) -> bool:
    """False where the CK module of the problem fails to build, so every plan with a
    CK GEMM raises: 1x128 Swiglu (`gridwise_moe_gemm_blockscale` static-asserts on its
    activation)."""
    return not (p.quant_type == QuantType.per_1x128 and p.activation.kind == "swiglu")


def _ck_tunable(p) -> bool:
    """The problems the legacy CK generator lists instances for without raising:
    per-1x32 only as fp4 x fp4 without Swiglu (fp8 x fp4 goes to CK-Tile), and the
    activations the codegen maps (`ACT_OP_MAP`) where the module builds."""
    from csrc.ck_gemm_moe_2stages_codegen.gemm_moe_ck2stages_common import (
        ACT_OP_MAP,
    )

    if p.quant_type == QuantType.per_1x32 and not (
        p.act_in.dtype == p.w1.dtype == dtypes.fp4x2 and p.activation.kind != "swiglu"
    ):
        return False
    return p.activation.kind in ACT_OP_MAP and ck_module_builds(p)


@functools.cache
def _ck_instances(stage, arch, a, b, c, quant, act, doweight, splitk=False):
    """`(name, MPerBlock)` of the CK instances the codegen builds for one call;
    `splitk`: the 1x128 split-K stage 1 ones."""
    from csrc.ck_gemm_moe_2stages_codegen.gemm_moe_ck2stages_common import (
        get_gemm1_kernels_list,
        get_gemm2_kernels_list,
    )

    if stage == 1:
        _, kernels = get_gemm1_kernels_list(
            a, b, c, False, quant, act, doweight, True, splitk=splitk, arch=arch
        )
    else:
        _, kernels = get_gemm2_kernels_list(
            a, b, c, False, quant, not doweight, True, arch=arch
        )
    return tuple((k.name, k.MPerBlock) for k in kernels.values())


def ck_param_space(segment, p, stage):
    names = tuple(_ck_dtype(d) for d in (p.act_in.dtype, p.w1.dtype, p.out_dtype))
    if not (segment.accepts(p) and tunable(p) and _ck_tunable(p)) or None in names:
        return ()
    key = (
        p.arch,
        *names,
        int(p.quant_type),
        p.activation.kind,
        "doweight_stage1" in p.features,
    )
    blockscale = p.quant_type == QuantType.per_1x128
    nts = (False, True) if blockscale else (False,)
    fields = {"ksplit": 0} if blockscale and stage == 1 else {}
    plain = tuple(
        Params(kernel=name, block_m=block_m, nt=nt, **fields)
        for block_m in TUNE_BLOCK_MS
        for name, m_per_block in _ck_instances(stage, *key)
        if m_per_block == block_m
        for nt in nts
    )
    # Split-K stage 1 applies the activation after the reduction, which
    # `ck_moe_stage1` does for Silu and Gelu only, without the SiLU clamp.
    if not (
        blockscale
        and stage == 1
        and names[:2] == ("f8", "f8")
        and p.activation.kind in ("silu", "gelu")
        and p.activation.swiglu_limit is None
    ):
        return plain
    # Some candidates fail and the tuner drops them: the launcher rejects some
    # splits for KPerBlock 256 (7168 / 8), pipeline v3 writes zeros (todo 5.67).
    model_dim = p.shape.model_dim
    ksplits = [k for k in range(2, 9) if model_dim % (128 * k) == 0]
    return plain + tuple(
        Params(kernel=name, block_m=block_m, nt=nt, ksplit=ksplit)
        for block_m in TUNE_BLOCK_MS
        for name, m_per_block in _ck_instances(1, *key, splitk=True)
        if m_per_block == block_m
        for ksplit in ksplits
        for nt in nts
    )


def _silu_clamp(p) -> float | None:
    """The value stage 1 clamps `p`'s SiLU at, or None (Swiglu's clamp is built in)."""
    if p.activation.activation != ActivationType.Silu:
        return None
    return p.activation.swiglu_limit


def _gfx1201_b16(p) -> bool:
    """gfx1201 bf16/fp16 weights, which legacy runs on CK stage 1 for any clamp (no
    other kernel runs there): `ck_moe_stage1` raises at launch for a SiLU one (its
    clamping instances are fp8 only), and the kernels apply a Swiglu one at their
    built-in 7.0 whatever the limit."""
    return p.arch == GFX1201 and p.w1.dtype in (dtypes.bf16, dtypes.fp16)


def _silu_clamp_unsupported(p, kernel_name="", ksplit=0) -> str | None:
    """Why CK stage 1 cannot clamp `p`'s SiLU with this kernel (the launcher's
    heuristic for an empty name) and split, or None: the clamping instances are the
    non-split `_silu_` ones, for `inter_dim % 128 == 0`. None on `_gfx1201_b16`,
    where `ck_moe_stage1` raises for any of them."""
    if _silu_clamp(p) is None or _gfx1201_b16(p):
        return None
    if p.shape.inter_dim % 128:
        return f"inter_dim={p.shape.inter_dim} is not a multiple of 128"
    if ksplit > 1 or "Splitk" in kernel_name:
        return "split-K"
    if kernel_name and "_silu_" not in kernel_name:
        return "not a SiLU instance"
    return None


def _fp4_shape_unsupported(p) -> bool:
    """The CK fp4 x fp4 instances on weights not preshuffled launch only for
    `model_dim` and `inter_dim` multiples of 256 (elsewhere they raise)."""
    return (
        p.quant_type == QuantType.per_1x32
        and p.act_in.dtype == p.w1.dtype == dtypes.fp4x2
        and not p.any_shuffled
        and bool(p.shape.model_dim % 256 or p.shape.inter_dim % 256)
    )


def _fp4_shape_rejection(p, name) -> RowRejection | None:
    """A tuned CK row at a shape `_fp4_shape_unsupported` (its default params decline
    it too)."""
    if not _fp4_shape_unsupported(p):
        return None
    return RowRejection(
        f"[fused_moe] discarding tuned config {name!r} for {p.log_keys()}: the CK "
        "fp4 x fp4 instances on weights not preshuffled need model_dim and inter_dim "
        "multiples of 256; using default heuristics"
    )


class CkGemm1(Stage1):
    name = "ck.gemm1"
    prefixes = (kernel_names.CK2STAGES,)
    covers = (Op.GEMM1, Op.ACT)

    @property
    def capabilities(self):
        """Swiglu at the 7.0 the kernels build in (on gfx1250 also unclamped, for g1u0:
        `mxfp4.gfx1250_unclamped_swiglu`); SiLU at the call's value where
        `_clamps_silu`. Any clamp on `_gfx1201_b16`, as legacy runs it there."""
        from .mxfp4 import gfx1250_unclamped_swiglu

        caps = []
        for cap in ck_stage1_caps():
            if _clamps_silu(cap):
                caps.append(replace(cap, clamps=RUNTIME_SILU))
                continue
            caps.append(replace(cap, arch=cap.arch - {GFX1201}, clamps=FIXED_SWIGLU))
            if GFX1201 in cap.arch:
                gfx1201 = frozenset({GFX1201})
                caps.append(replace(cap, arch=gfx1201, clamps=RUNTIME_CLAMPS))
        return gfx1250_unclamped_swiglu(caps)

    def owns(self, kernel) -> bool:
        """An empty kernelName1 runs the CK heuristic kernel."""
        return kernel is None or (
            kernel.family == kernel_names.CK2STAGES and kernel.stage == 1
        )

    def declines_row(self, p, row):
        kernel_name2 = str(row.get("kernelName2", "") or "")
        if (
            not row.get("kernelName1")
            and not overrides.bypass_tuned()
            and p.w1.dtype
            not in (dtypes.bf16, dtypes.fp16, torch.uint32, dtypes.fp4x2, dtypes.fp8)
            and not (
                p.quant_type == QuantType.per_1x128 and "doweight_stage1" in p.features
            )
        ):
            # get_2stage_cfgs runs ASM stage 1 under the empty name for these weights.
            return f"tuned row with an empty kernelName1 for {p.w1.dtype} weights"
        if (
            p.quant_type == QuantType.per_1x32
            and p.any_shuffled
            and not kernel_name2.startswith("flydsl_")
        ):
            # get_2stage_cfgs keeps such a row only after its default MXFP4 choices
            # (FlyDSL, CK-Tile split-K) pass on it.
            return "tuned CK row for shuffled MXFP4 weights"
        return None

    def check_row(self, p, row, kernel_name1=""):
        name = str(row.get("kernelName1", "") or "")
        rejection = _fp4_shape_rejection(p, name)
        if rejection is not None:
            return rejection
        reason = _silu_clamp_unsupported(p, name, int(row.get("ksplit", 0) or 0))
        if reason is None:
            return None
        return RowRejection(
            f"[fused_moe] discarding tuned config {name!r} for {p.log_keys()}: it "
            f"cannot clamp SiLU at {p.activation.swiglu_limit:g} ({reason}); using "
            "default heuristics"
        )

    def reads(self, p):
        return (Buf("sorted", None), Buf("tokens", p.act_in))

    def produces(self, p, params):
        return Buf("inter", ScaleSpec(p.out_dtype))

    def default_params(self, p):
        if _silu_clamp_unsupported(p) is not None or _fp4_shape_unsupported(p):
            return None
        params = default_stage1_params(p)
        if _silu_clamp(p) is None:
            return params
        return params.replace(ksplit=0)

    def build(self, p, params):
        clamp = _silu_clamp(p)
        return functools.partial(
            ck_moe_stage1,
            kernelName=params.kernel,
            activation=p.activation.activation,
            quant_type=p.quant_type,
            dtype=p.out_dtype,
            splitk=int(params.ksplit),
            use_non_temporal_load=params.nt,
            **({} if clamp is None else {"swiglu_limit": clamp}),
        )

    def param_space(self, p):
        return ck_param_space(self, p, 1)


class CkGemm2(Stage2):
    name = "ck.gemm2"
    prefixes = (kernel_names.CK2STAGES,)
    covers = (Op.GEMM2, Op.REDUCE)

    @property
    def capabilities(self):
        return ck_2stage_caps()

    def owns(self, kernel) -> bool:
        return kernel is None or (
            kernel.family == kernel_names.CK2STAGES and kernel.stage == 2
        )

    def reads(self, p):
        return (Buf("sorted", None), Buf("inter", p.act_in))

    def produces(self, p, params):
        return Buf("out", ScaleSpec(p.out_dtype))

    def default_params(self, p):
        return None if _fp4_shape_unsupported(p) else Params(kernel="")

    def check_row(self, p, row, kernel_name1=""):
        return _fp4_shape_rejection(p, str(row.get("kernelName2", "") or ""))

    def build(self, p, params):
        return functools.partial(
            aiter.ck_moe_stage2_fwd,
            kernelName=params.kernel,
            activation=p.activation.activation,
            quant_type=p.quant_type,
            use_non_temporal_load=params.nt,
        )

    def param_space(self, p):
        return ck_param_space(self, p, 2)
