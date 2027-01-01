# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""CK-Tile 2-stage MoE (`moe_cktile2stages_gemm1/2`) on MXFP4 weights.

`cktile_moe_stage1`, `cktile_moe_stage2`, `_is_cktile_mxfp4_stage2_name` and
`_cktile_gemm1_k_batch` moved here verbatim from aiter/fused_moe.py, which imports them
back.

Segments: `cktile.gemm1` runs legacy's four CK-Tile branches (gate/up interleaved,
Relu2, split-K, Swiglu without a kernelName1), which differ in the stage 1 split-K, the
activation layout and the `block_m`/`ksplit` of the metadata (`cktile_branch`): as a
default, or for a tuned row named `swiglu_mxfp4_bf16_cktile`, which legacy treats as a
tuned row without kernels (the branches with its split-K). A tuned `cktile_*`
kernelName1 that neither those branches nor FlyDSL's default take goes to legacy's ASM
stage 1 and stays unowned (todo 5.17). `cktile.gemm2` also runs the `cktile_*` stage 2
of tuned rows.

Tuner candidates: for a8w4, for the legacy tuner's `cktile_a8w4_bm*` stage 1 names,
`cktile.gemm1` lists what the CK-Tile branch that takes them runs (the interleaved Swiglu
branch, `CKTILE_A8W4_STAGE1`; the split-K branch, `cktile_a8w4_split_k_stage1`), and
`cktile.gemm2` lists the legacy tuner's stage 2 names; `aiter/moev2/kernel_name_map.csv`
shows the mapping. For a16w4 Swiglu, which no legacy tuner times on CK-Tile, both list
the alias row (`cktile_a16w4_stage1`).

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
This module is shared with the legacy MoE path (re-exported from aiter.fused_moe, run
by legacy MoE calls): changes must keep legacy behavior
(`python tests/moe_dispatch/snapshot.py --check`). Please coordinate any change in this
module with the moev2 owners (@qli88). See aiter/moev2/README.md.
"""

import functools

import torch

import aiter
from aiter import ActivationType, QuantType, dtypes, logger
from aiter.ops.flydsl.moe_common import GateMode

from ..archs import GFX950
from ..dispatch import kernel_names, overrides
from ..dispatch.buf import Buf
from ..dispatch.ops import Op
from ..problem import FrozenMap, ScaleSpec
from ..shapes import get_inter_dim
from .base import FIXED_SWIGLU, Cap, DefaultKernels, Params, RowRejection, with_clamps
from .defaults import default_ksplit, default_nt, tunable
from .flydsl import (
    _can_reroute_mxfp4_to_flydsl,
    _fp8_gate_up_unsupported,
    _needs_swiglu_bias_support,
    _normalize_bias_for_kernel,
)
from .mxfp4 import (
    A16W4_ARCHS,
    MXFP8_ACT_ARCHS,
    a16w4,
    flydsl_mxfp4_runs,
    gfx1250_caps,
    gfx1250_unclamped_swiglu,
    mxfp4,
    mxfp8,
    swiglu_bias,
)
from .stage import Stage1, Stage2


@functools.lru_cache(maxsize=256)
def _cktile_gemm1_k_batch(K, split_k, k_pad_zeros=0):
    """Largest k_batch <= split_k that cuts K into whole K tiles, at least 1."""
    # KPerBlock of every CK-Tile MXFP4 gemm1 instance (gen_instances.py)
    k_tile = 256
    if K % k_tile != 0:
        # No split fits; cktile_moe_stage1 rejects this K before the launch.
        return 1
    if k_pad_zeros > 0:
        # The kernel skips the k_pad_zeros tail in every split, not only the last.
        if split_k > 1:
            logger.info(
                f"[fused_moe] CK-Tile stage1: k_pad_zeros={k_pad_zeros} would drop "
                f"K data in every split, using k_batch=1 instead of {split_k}"
            )
        return 1
    k_batch = max(int(split_k), 1)
    while k_batch > 1 and K % (k_batch * k_tile) != 0:
        k_batch -= 1
    if k_batch != split_k:
        logger.info(
            f"[fused_moe] CK-Tile stage1: K={K} cannot be split {split_k} ways "
            f"into whole {k_tile}-wide K tiles, using k_batch={k_batch}"
        )
    return k_batch


def cktile_moe_stage1(
    hidden_states,
    w1,
    w2,
    sorted_token_ids,
    sorted_expert_ids,
    num_valid_ids,
    out,
    topk,
    block_m,
    a1_scale,
    w1_scale,
    sorted_weights=None,
    n_pad_zeros=0,
    k_pad_zeros=0,
    bias1=None,
    topk_ids=None,
    activation=ActivationType.Silu,
    split_k=1,
    dtype=torch.bfloat16,
    kernel_name="",
    post_activation_layout="auto",
):
    model_dim = hidden_states.shape[-1]
    # Defense in depth for direct callers and tuned metadata.
    if w1.dtype == dtypes.fp4x2 and model_dim % 256 != 0:
        raise NotImplementedError(
            "CK-Tile MXFP4 stage1 requires model_dim to be a multiple of 256; "
            f"got {model_dim}"
        )
    token_num = hidden_states.shape[0]
    _, _n1, k1 = w1.shape
    _, k2, n2 = w2.shape
    D = n2 if k2 == k1 else n2 * 2  # bit4 format
    # max_num_tokens_padded = sorted_expert_ids.shape[0]*block_size

    if w1.dtype is torch.uint32:
        D = D * 8

    expected_out_shape = (token_num, topk, D)
    if (
        out is None
        or tuple(out.shape) != expected_out_shape
        or out.dtype != dtype
        or out.device != hidden_states.device
    ):
        out = torch.empty(expected_out_shape, dtype=dtype, device=hidden_states.device)
    needs_post_activation = split_k > 1
    k_batch = split_k
    # Split-k reduces into a token-topk workspace and applies activation after
    # reduction. Non-split legacy A16W4 keeps CK-Tile's fused gate/up epilogue.
    workspace_rows = token_num * topk
    if needs_post_activation:
        # C++ picks the split-k kernel from this N-wide workspace, also when K
        # only allows k_batch == 1.
        k_batch = _cktile_gemm1_k_batch(model_dim, split_k, k_pad_zeros)
        tmp_out = torch.zeros(
            (workspace_rows, w1.shape[1]), dtype=dtype, device=out.device
        )
    else:
        tmp_out = out
    bias1 = _normalize_bias_for_kernel(bias1)
    # print("Run cktile_moe_stage1: M=%d, N(N*2)=%d, K=%d, topk=%d, expert=%d"%(token_num, w1.shape[1], hidden_states.shape[1], topk, w1.shape[0]))
    aiter.moe_cktile2stages_gemm1(
        hidden_states,
        w1,
        tmp_out,
        sorted_token_ids,
        sorted_expert_ids,
        num_valid_ids,
        topk,
        n_pad_zeros,
        k_pad_zeros,
        sorted_weights,
        a1_scale,
        w1_scale,
        None if needs_post_activation else bias1,
        activation,
        block_m,
        k_batch,
        kernel_name,
    )

    if needs_post_activation:
        valid_out = tmp_out[: token_num * topk, :]
        if post_activation_layout == "auto":
            is_interleaved = (
                hasattr(torch, "float4_e2m1fn_x2")
                and w1.dtype == torch.float4_e2m1fn_x2
            )
        elif post_activation_layout == "interleaved":
            is_interleaved = True
        elif post_activation_layout == "standard":
            is_interleaved = False
        else:
            raise ValueError(
                f"Unsupported CK-Tile post activation layout: {post_activation_layout}"
            )

        if is_interleaved:
            if bias1 is not None:
                raise ValueError("CK-Tile interleaved split-k bias is not supported")
            inter_dim = out.shape[-1]
            if activation == ActivationType.Swiglu:
                from aiter.ops.flydsl.moe_kernels import (
                    flydsl_swiglu_and_mul_interleaved,
                )

                flydsl_swiglu_and_mul_interleaved(
                    valid_out.view(-1, inter_dim * 2),
                    out.view(-1, inter_dim),
                )
            elif activation == ActivationType.Silu:
                from aiter.ops.flydsl.moe_kernels import (
                    flydsl_silu_and_mul_interleaved,
                )

                flydsl_silu_and_mul_interleaved(
                    valid_out.view(-1, inter_dim * 2),
                    out.view(-1, inter_dim),
                    sorted_token_ids,
                    num_valid_ids,
                    token_num,
                    topk,
                )
            elif activation == ActivationType.Gelu:
                NLane = 16
                N0 = inter_dim // NLane
                flat = valid_out.view(-1, N0, 2, NLane)
                gate = flat[:, :, 0, :].reshape(-1, inter_dim)
                up = flat[:, :, 1, :].reshape(-1, inter_dim)
                out.view(-1, inter_dim).copy_(torch.nn.functional.gelu(gate) * up)
            else:
                raise ValueError(
                    f"Unsupported activation for interleaved split-k "
                    f"post-activation: {activation}"
                )
        else:
            if bias1 is not None and topk_ids is None:
                raise ValueError(
                    "topk_ids are required for CK-Tile split-k bias handling"
                )
            # A column step flattens to a strided view, and the kernels read packed ids.
            expert_ids = (
                topk_ids.contiguous().view(-1) if topk_ids is not None else None
            )
            if bias1 is not None and activation == ActivationType.Silu:
                aiter.silu_and_mul_bias(out, valid_out, expert_ids, bias1)
            elif bias1 is not None and activation == ActivationType.Swiglu:
                aiter.swiglu_and_mul_bias(out, valid_out, expert_ids, bias1)
            elif bias1 is not None and activation == ActivationType.Gelu:
                aiter.gelu_and_mul_bias(out, valid_out, expert_ids, bias1)
            elif bias1 is not None:
                raise ValueError(
                    f"Unsupported activation for split-k post-activation "
                    f"with bias: {activation}"
                )
            elif activation == ActivationType.Silu:
                aiter.silu_and_mul(out, valid_out)
            elif activation == ActivationType.Swiglu:
                aiter.swiglu_and_mul(out, valid_out)
            elif activation == ActivationType.Gelu:
                aiter.gelu_and_mul(out, valid_out)
            else:
                raise ValueError(
                    f"Unsupported activation for split-k post-activation: {activation}"
                )
    return out


def cktile_moe_stage2(
    a2,
    w1,
    w2,
    sorted_token_ids,
    sorted_expert_ids,
    num_valid_ids,
    out,
    topk,
    w2_scale,
    a2_scale,
    block_m,
    activation=ActivationType.Swiglu,
    sorted_weights=None,
    zeros_out=False,
    n_pad_zeros=0,
    k_pad_zeros=0,
    bias2=None,
    kernel_name="",
):
    _, _, inter_dim = get_inter_dim(w1.shape, w2.shape)
    # Defense in depth for direct callers and tuned metadata.
    if w2.dtype == dtypes.fp4x2 and inter_dim % 256 != 0:
        raise NotImplementedError(
            "CK-Tile MXFP4 stage2 requires inter_dim to be a multiple of 256; "
            f"got {inter_dim}"
        )
    bias2 = _normalize_bias_for_kernel(bias2)
    # print("Run cktile_moe_stage2: M=%d, N=%d, K=%d, topk=%d, expert=%d"%(a2.shape[0]*a2.shape[1], w2.shape[1], a2.shape[2], topk, w2.shape[0]))
    aiter.moe_cktile2stages_gemm2(
        a2,
        w2,
        out,
        sorted_token_ids,
        sorted_expert_ids,
        num_valid_ids,
        topk,
        n_pad_zeros,
        k_pad_zeros,
        sorted_weights,
        a2_scale,
        w2_scale,
        bias2,
        activation,
        block_m,
        kernel_name=kernel_name,
    )
    return out


def _is_cktile_mxfp4_stage2_name(kernel_name):
    return kernel_name.startswith("cktile_") or (
        kernel_name == "swiglu_mxfp4_bf16_cktile"
    )


def cktile_mxfp4_ok(p) -> bool:
    """The legacy `cktile_mxfp4_ok`: CK-Tile keeps an MXFP4 shape unless its stage 2 is
    unsafe (`inter_dim % 256`, `cktile_mxfp4_unsafe`) and the heuristic FlyDSL path can
    take it over."""
    s = p.shape
    return not (
        cktile_mxfp4_unsafe(p)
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
    )


def cktile_mxfp4_unsafe(p) -> bool:
    """CK-Tile's MXFP4 stage 2 reads the wrong scale groups when `inter_dim % 256`."""
    return p.w1.dtype == dtypes.fp4x2 and p.shape.inter_dim % 256 != 0


def cktile_interleaved_swiglu(p) -> bool:
    """The legacy CK-Tile branch for MXFP4 Swiglu with gate and up not separated."""
    return (
        p.gate_mode != GateMode.SEPARATED
        and p.out_dtype in (dtypes.bf16, dtypes.fp16)
        and p.quant_type == QuantType.per_1x32
        and p.activation.activation == ActivationType.Swiglu
        and p.w1.dtype == dtypes.fp4x2
        and p.layout.gate_up_interleave in (None, True)
        and cktile_mxfp4_ok(p)
    )


def swiglu_mxfp4_bf16_cktile(p) -> bool:
    """The legacy `swiglu_mxfp4_bf16_cktile`: MXFP4 Swiglu on the standard layout."""
    gate_up_interleave = p.layout.gate_up_interleave
    return (
        p.quant_type == QuantType.per_1x32
        and p.activation.activation == ActivationType.Swiglu
        and p.w1.dtype == dtypes.fp4x2
        and p.any_shuffled
        and cktile_mxfp4_ok(p)
        and (
            gate_up_interleave is False
            # Callers that never tag w1.gate_up_interleave (None) keep the rule
            # from before #6478: bf16/fp16 activations on the standard layout.
            or (
                gate_up_interleave is None
                and p.act_in.dtype in (dtypes.bf16, dtypes.fp16)
            )
        )
    )


def cktile_relu2_instance_exists(p) -> bool:
    """Whether a CK-Tile gate-only Relu2 kernel instance covers `p`, regardless of
    arch: the condition legacy's per_1x32 Relu2 branch checks
    (`aiter/fused_moe.py`'s `_unsupported_reasons` list) before it ever reaches this
    module. There is no split-K instance for gate-only Relu2, so a caller whose
    weights are not both preshuffled, or whose activation/output dtype is not bf16,
    must decline here rather than fall through to `cktile_split_k` (which does not
    exclude Relu2) and be handed a plan that does not exist. The a16w4 migration
    path's `why_not`/`takes` reuse this so the two checks cannot drift (#9129)."""
    return (
        not p.layout.g1u1
        and p.quant_type == QuantType.per_1x32
        and p.w1.dtype == dtypes.fp4x2
        and p.act_in.dtype == dtypes.bf16
        and p.out_dtype == dtypes.bf16
        and not {"scatter", "act_scales"} & p.features
        and p.fully_shuffled
    )


def cktile_relu2(p) -> bool:
    """The legacy CK-Tile branch for gate-only Relu2 (bf16 activations, MXFP4 weights)."""
    return (
        p.activation.activation == ActivationType.Relu2
        and cktile_relu2_instance_exists(p)
        and p.arch == GFX950
    )


def flydsl_a16w4(p) -> bool:
    """The legacy `_is_a16w4`: bf16 activations into MXFP4 weights on the FlyDSL a16w4
    kernels, for SiTUv2, for Swiglu where CK-Tile is unsafe (`cktile_mxfp4_ok`), and
    for SiLU on gfx950 (`flydsl_a16w4_silu`)."""
    activation = p.activation.activation
    return (
        p.out_dtype in (dtypes.bf16, dtypes.fp16)
        and p.quant_type == QuantType.per_1x32
        and p.act_in.dtype == dtypes.bf16
        and p.w1.dtype == dtypes.fp4x2
        and p.any_shuffled
        and p.layout.g1u1
        and "doweight_stage1" not in p.features
        and (
            activation == ActivationType.Situv2
            or (activation == ActivationType.Swiglu and not cktile_mxfp4_ok(p))
            or flydsl_a16w4_silu(p)
        )
    )


def flydsl_a16w4_silu(p) -> bool:
    """The legacy `_is_a16w4_silu`: SiLU with bf16 activations into MXFP4 weights on the
    FlyDSL a16w4 kernels on gfx950, in either gate/up layout, where the reroute takes
    the shape (`_can_reroute_mxfp4_to_flydsl`: no expert mask), without bias; not the
    smallest batches CK-Tile's split-K runs (gate and up interleaved, inter_dim % 256
    == 0, no clamp)."""
    s = p.shape
    return (
        p.arch == GFX950
        and p.activation.activation == ActivationType.Silu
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
            is_ep=p.is_ep,
        )
        and not p.features & {"bias1", "bias2"}
        and not (
            p.gate_mode == GateMode.INTERLEAVE
            and not cktile_mxfp4_unsafe(p)
            and p.activation.swiglu_limit is None
            and default_ksplit(
                p.quant_type, s.m, s.topk, s.experts, s.inter_dim, s.model_dim
            )
            > 1
        )
    )


def flydsl_mxfp4(p) -> bool:
    """The legacy `use_mxfp4_flydsl`: the heuristic FlyDSL fallback takes the problem
    (bf16 activations: `_is_a16w4`). Legacy also tests it with a tuned row whose kernels
    are neither FlyDSL nor Opus."""
    return flydsl_a16w4(p) or (
        flydsl_mxfp4_runs(p)
        and (
            p.activation.activation in (ActivationType.Swiglu, ActivationType.Situv2)
            or overrides.flydsl_force()
        )
    )


def fp8_gate_up_unsupported(p) -> bool:
    """fp8 activations on gfx950 with a gate/up layout FlyDSL's fp8 stage 1 does not
    read (`_fp8_gate_up_unsupported`): legacy raises for them where its heuristic
    would reach CK, so CK-Tile lists and runs nothing for them."""
    return _fp8_gate_up_unsupported(
        p.arch,
        p.quant_type,
        p.act_in.dtype,
        p.w1.dtype,
        p.gate_mode,
        p.layout.gate_up_interleave,
    )


def cktile_split_k(p, ksplit=None) -> bool:
    """The legacy CK-Tile split-K branch: preshuffled MXFP4 weights, not fp4 Swiglu, with
    a split-K (`ksplit`, else the default) above 1 or `swiglu_mxfp4_bf16_cktile`.

    No gate-only Relu2 split-K instance exists for a configuration
    `cktile_relu2_instance_exists` does not cover (wrong output dtype, wrong
    activation/weight dtype, not fully preshuffled, or scatter/activation-scales):
    legacy raises for exactly those. This excludes Relu2 from this function only in
    that case -- not whenever `cktile_relu2` itself says no, since `cktile_relu2`
    also requires `arch == "gfx950"` and legacy's own per_1x32 Relu2 guard does not
    gate on arch at all; a fully-supported Relu2 call on another arch still reaches
    legacy's real split-K path and must still get one here (#9129)."""
    s = p.shape
    if ksplit is None:
        ksplit = default_ksplit(
            p.quant_type, s.m, s.topk, s.experts, s.inter_dim, s.model_dim
        )
    return (
        p.out_dtype in (dtypes.bf16, dtypes.fp16)
        and p.quant_type == QuantType.per_1x32
        and p.w1.dtype == dtypes.fp4x2
        and p.any_shuffled
        and not (
            p.activation.activation == ActivationType.Relu2
            and not cktile_relu2_instance_exists(p)
        )
        and not (
            p.activation.activation == ActivationType.Swiglu
            and p.act_in.dtype == dtypes.fp4x2
        )
        and (ksplit > 1 or swiglu_mxfp4_bf16_cktile(p))
    )


def tuned_ksplit(row) -> int:
    """The split-K legacy's branches see for a tuned row (`AITER_KSPLIT=-1`: 0)."""
    return 0 if overrides.ksplit_disabled() else int(row.get("ksplit", 0))


def cktile_default_kernels(p) -> DefaultKernels:
    """The legacy CK-Tile branches of `get_2stage_cfgs` without a tuned row, in its
    order. The ranking reaches CK-Tile only where one of them is legacy's choice."""
    s = p.shape
    ksplit = default_ksplit(
        p.quant_type, s.m, s.topk, s.experts, s.inter_dim, s.model_dim
    )
    return cktile_branch(p, ksplit, tuned_row=False)


# Legacy `get_block_m()` by token count: `block_m` below each bound, else the last.
CKTILE_TIER_BLOCK_MS = ((2048, 16), (16384, 32), (None, 64))


def cktile_tier_block_m(token) -> int:
    return next(
        b for bound, b in CKTILE_TIER_BLOCK_MS if bound is None or token < bound
    )


def cktile_branch(p, ksplit, tuned_row) -> DefaultKernels | None:
    """The CK-Tile branch legacy takes for `p` with the split-K `ksplit` (the default,
    or a tuned row's), in its order: `block_m`, the metadata split-K, the stage 1
    options and the warning; None when legacy takes none of them. `tuned_row`: a
    non-empty kernelName1 rules out the last branch (Swiglu without one)."""
    tier_block_m = cktile_tier_block_m(p.shape.m)
    if cktile_interleaved_swiglu(p):
        # `get_block_m()`; the metadata keeps the default split-K, stage 1 does not split.
        block_m = 32 if p.act_in.dtype == dtypes.fp8 else tier_block_m
        return DefaultKernels("", "", block_m, ksplit, None, FrozenMap({"split_k": 1}))
    if cktile_relu2(p):
        return DefaultKernels("", "", tier_block_m, 1, None, FrozenMap({"split_k": 1}))
    if cktile_split_k(p, ksplit):
        standard = swiglu_mxfp4_bf16_cktile(p)
        split_k = max(int(ksplit), 2 if standard else 1)
        options = FrozenMap(
            {
                "split_k": split_k,
                "post_activation_layout": "standard" if standard else "auto",
            }
        )
        return DefaultKernels("", "", tier_block_m, split_k, None, options)
    if tuned_row or p.activation.activation != ActivationType.Swiglu:
        return None
    # Swiglu MXFP4 without a kernelName1.
    split_k = max(int(ksplit), 2)
    warning = (
        "[fused_moe] SwiGLU MXFP4 with unshuffled weights not supported "
        "by CK2stages codegen; routing to CK-Tile (ROCM-25478)"
    )
    return DefaultKernels(
        "", "", tier_block_m, split_k, warning, FrozenMap({"split_k": split_k})
    )


_FEATURES = frozenset(
    {
        "ep_mask",
        "bias1",
        "bias2",
        "num_local_tokens",
        "act_scales",
        "a1_scale",
    }
)


def cktile_caps():
    """bf16, MXFP4 or mxfp8 activations, with the caller's activation scales: fp8
    activations passed with their a1_scale, which `quant.a1` sorts; an a2_scale and
    the a1_scale of bf16/fp16 activations no kernel reads, as in legacy. fp4 ones
    passed with their a1_scale raise on a split-K stage 1, as in legacy, which casts
    them to bf16 for it. No doweight_stage1: the stage 2 instances multiply by the
    routing weights, which legacy leaves to stage 1 and passes as a null pointer, and
    the call faults (todo 5.5, 5.162: legacy on gfx950 with bf16, MXFP4 and fp8
    activations). SiLU on bf16 activations only with gate and up interleaved (gfx950),
    which legacy keeps in bf16 for its split-K; separated, it quantizes them to MXFP4,
    which no instance takes, and there is no SiLU bias instance. On gfx1250 the MXFP4
    and mxfp8 ones also with doweight_stage1, g1u0 and either gate/up layout, as legacy
    runs them there (`mxfp4.gfx1250_caps`)."""
    caps = (
        Cap(
            arch=A16W4_ARCHS,
            act_in=frozenset({a16w4()}),
            w1=frozenset({mxfp4()}),
            w2=frozenset({mxfp4()}),
            out_dtype=frozenset({dtypes.bf16, dtypes.fp16}),
            activation=frozenset({"swiglu", "situv2", "relu2"}),
            gate_mode=frozenset({"separated", "interleave"}),
            g1u1=frozenset({True, False}),
            features=_FEATURES,
            pads=True,
            extras=frozenset({"disable_inline_sort", "exclude_mxmoe"}),
        ),
        Cap(
            arch=frozenset({GFX950}),
            act_in=frozenset({a16w4()}),
            w1=frozenset({mxfp4()}),
            w2=frozenset({mxfp4()}),
            out_dtype=frozenset({dtypes.bf16, dtypes.fp16}),
            activation=frozenset({"silu"}),
            gate_mode=frozenset({"interleave"}),
            g1u1=frozenset({True}),
            features=_FEATURES - {"bias1", "bias2"},
            pads=True,
            extras=frozenset({"disable_inline_sort", "exclude_mxmoe"}),
        ),
        Cap(
            arch=frozenset({GFX950}),
            act_in=frozenset({mxfp4()}),
            w1=frozenset({mxfp4()}),
            w2=frozenset({mxfp4()}),
            out_dtype=frozenset({dtypes.bf16, dtypes.fp16}),
            activation=frozenset({"silu", "gelu", "swiglu", "situv2"}),
            gate_mode=frozenset({"separated"}),
            g1u1=frozenset({True}),
            features=_FEATURES,
            pads=True,
            extras=frozenset({"disable_inline_sort", "exclude_mxmoe"}),
        ),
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
            pads=True,
            extras=frozenset({"disable_inline_sort", "exclude_mxmoe"}),
        ),
    )
    return caps + gfx1250_caps(cap for cap in caps if a16w4() not in cap.act_in)


# The block_m values the legacy tuner tries for CK-Tile (`cktile_a8w4_bm<block_m>`).
CKTILE_A8W4_BLOCK_MS = (32, 64)

# What legacy's interleaved Swiglu branch runs for those stage 1 names: `get_block_m()`
# (32 for fp8 activations), the row's split-K (the tuner writes 0), stage 1 unsplit.
CKTILE_A8W4_STAGE1 = Params(kernel=kernel_names.CKTILE_ALIAS, block_m=32, ksplit=0)


def cktile_a8w4_split_k_stage1(token) -> Params:
    """What legacy's split-K branch runs for those stage 1 names (gate and up not
    interleaved in the weights): the token tier's `block_m`, the row's split-K 0
    (stage 1 splits in 2)."""
    return Params(
        kernel=kernel_names.CKTILE_ALIAS, block_m=cktile_tier_block_m(token), ksplit=0
    )


def _tuned_a8w4(p) -> bool:
    """The keys the legacy tuner lists CK-Tile candidates for: fp8 x MXFP4, per-1x32."""
    return (
        p.quant_type == QuantType.per_1x32
        and p.act_in.dtype == dtypes.fp8
        and p.w1.dtype == dtypes.fp4x2
    )


def _a16w4_swiglu(p) -> bool:
    """bf16 activations into MXFP4 weights with Swiglu, where the alias row is a
    candidate (`cktile_a16w4_stage1`)."""
    return (
        p.quant_type == QuantType.per_1x32
        and p.act_in.dtype == dtypes.bf16
        and p.w1.dtype == dtypes.fp4x2
        and p.activation.activation == ActivationType.Swiglu
    )


def cktile_a16w4_stage1(p) -> Params | None:
    """The alias row for an a16w4 Swiglu problem as legacy's CK-Tile branch runs it:
    the branch's `block_m`, the row's split-K 0; None where no CK-Tile branch takes
    the row, or dispatch declines or discards it."""
    branch = cktile_branch(p, 0, tuned_row=True)
    if branch is None:
        return None
    params = Params(kernel=kernel_names.CKTILE_ALIAS, block_m=branch.block_m, ksplit=0)
    return params if _alias_row_runs(p, params) else None


def _alias_row_runs(p, params) -> bool:
    """Whether a tuned row naming `params`' kernel in both stages runs as CK-Tile."""
    row = {
        "kernelName1": params.kernel,
        "kernelName2": params.kernel,
        "ksplit": params.ksplit,
    }
    return (
        CktileGemm1().declines_row(p, row) is None
        and CktileGemm2().check_row(p, row) is None
    )


class CktileGemm1(Stage1):
    """CK-Tile stage 1: a legacy default branch, also for an alias tuned row."""

    name = "cktile.gemm1"
    prefixes = (kernel_names.CKTILE,)
    covers = (Op.GEMM1, Op.ACT)

    @property
    def capabilities(self):
        return gfx1250_unclamped_swiglu(with_clamps(cktile_caps(), FIXED_SWIGLU))

    def stage1_args(self, run, activation):
        if run.stage1_func is not cktile_moe_stage1:
            return {}
        args = {}
        if (
            _needs_swiglu_bias_support(run.dtype, run.c.quant_type)
            and run.metadata.has_bias
        ):
            args["topk_ids"] = run.values["sorted"].topk_ids
        return args

    def owns(self, kernel) -> bool:
        return (
            kernel is not None
            and kernel.family == kernel_names.CKTILE
            and kernel["alias"]
        )

    def declines_row(self, p, row):
        if fp8_gate_up_unsupported(p):
            return "fp8 activations with separated gate/up (legacy raises)"
        kn2 = str(row.get("kernelName2", "") or "").strip()
        if kn2.startswith("flydsl_"):
            # The tuned FlyDSL branch runs CK stage 1 under the alias name.
            return "alias kernelName1 with a FlyDSL stage 2"
        if kn2 != kernel_names.CKTILE_ALIAS and not kn2.startswith("cktile_"):
            # Legacy's CK-Tile branches run CK-Tile stage 2 whatever the row names.
            return "alias kernelName1 with a stage 2 that is not CK-Tile"
        if cktile_mxfp4_unsafe(p):
            return None  # `cktile.gemm2` discards it
        if not (cktile_interleaved_swiglu(p) or cktile_relu2(p)) and flydsl_mxfp4(p):
            return "the heuristic FlyDSL branch takes the alias tuned row"
        if cktile_branch(p, tuned_ksplit(row), tuned_row=True) is None:
            # Past the CK-Tile branches legacy runs ASM stage 1 under the alias name.
            return "alias tuned row outside the CK-Tile branches"
        return None

    @staticmethod
    def _options(p, params):
        """The stage 1 options: in `params` at `default_params`, else the CK-Tile branch
        legacy takes for the tuned row."""
        if not params.kernel:
            return params
        return cktile_branch(p, int(params.ksplit), tuned_row=True).options

    def reads(self, p):
        return (Buf("sorted", None), Buf("tokens", p.act_in))

    def produces(self, p, params):
        return Buf("inter", ScaleSpec(p.out_dtype))

    def default_params(self, p):
        """Legacy's CK-Tile default branch for `p` (None outside them): `block_m`, the
        metadata split-K and the stage 1 options, by the branch."""
        branch = cktile_default_kernels(p)
        if branch is None:
            return None
        return Params(
            branch.options,
            kernel=branch.kernel1,
            block_m=branch.block_m,
            ksplit=branch.ksplit,
            nt=default_nt(p),
        )

    def default_warning(self, p):
        branch = cktile_default_kernels(p)
        return None if branch is None else branch.warning

    def build(self, p, params):
        layout = p.layout
        options = self._options(p, params)
        kwargs = {}
        if "post_activation_layout" in options:
            kwargs["post_activation_layout"] = options["post_activation_layout"]
        # CK-Tile skips the last n_pad_zeros rows of w1: only up's pad on "standard"
        _n_pad_halves = (
            2
            if layout.g1u1 and options.get("post_activation_layout") != "standard"
            else 1
        )
        return functools.partial(
            cktile_moe_stage1,
            n_pad_zeros=layout.intermediate_pad // 64 * 64 * _n_pad_halves,
            k_pad_zeros=layout.hidden_pad // 128 * 128,
            activation=p.activation.activation,
            split_k=options["split_k"],
            dtype=p.out_dtype,
            **kwargs,
        )

    def metadata_fields(self, p, params):
        fields = {"has_bias": "bias1" in p.features}
        if params.kernel:
            branch = cktile_branch(p, int(params.ksplit), tuned_row=True)
            fields.update(block_m=branch.block_m, ksplit=branch.ksplit)
        return fields

    def param_space(self, p):
        """The CK-Tile stage 1 legacy runs for the legacy tuner's `cktile_a8w4_bm*`
        candidates (no branch reads them by name): `CKTILE_A8W4_STAGE1` where the
        interleaved Swiglu branch takes that row, `cktile_a8w4_split_k_stage1` where
        the split-K branch does (`gate_up_interleave` False, where FlyDSL's default
        does not take it); none where FlyDSL's default or ASM stage 1 (todo 5.17)
        runs it, or dispatch discards the row. For a16w4 Swiglu, which no legacy tuner
        times here, the alias row (`cktile_a16w4_stage1`)."""
        if not (self.accepts(p) and tunable(p)):
            return ()
        if _a16w4_swiglu(p):
            params = cktile_a16w4_stage1(p)
            return () if params is None else (params,)
        if not _tuned_a8w4(p):
            return ()
        if cktile_interleaved_swiglu(p):
            params = CKTILE_A8W4_STAGE1
        elif cktile_split_k(p, 0):
            params = cktile_a8w4_split_k_stage1(p.shape.m)
        else:
            return ()
        return (params,) if _alias_row_runs(p, params) else ()


class CktileGemm2(Stage2):
    """CK-Tile stage 2, after a CK-Tile stage 1 or as a tuned row's `cktile_*` stage 2."""

    name = "cktile.gemm2"
    prefixes = (kernel_names.CKTILE,)
    covers = (Op.GEMM2, Op.REDUCE)

    @property
    def capabilities(self):
        return cktile_caps()

    def check_call(self, run):
        c = run.c
        if (
            c.quant_type == QuantType.per_1x32
            and c["w1"].dtype == dtypes.fp4x2
            and c.inter_dim % 256 != 0
            and run.stage2_func is cktile_moe_stage2
        ):
            raise NotImplementedError(
                "No safe MXFP4 MoE backend for this shape and layout: CK-Tile "
                f"stage2 mis-indexes scales at inter_dim={c.inter_dim}, and the "
                "FlyDSL fallback cannot accept this invocation."
            )
        super().check_call(run)

    def owns(self, kernel) -> bool:
        return kernel is not None and kernel.family == kernel_names.CKTILE

    def declines_row(self, p, row):
        kn1 = str(row.get("kernelName1", "") or "").strip()
        kn2 = str(row.get("kernelName2", "") or "").strip()
        if kn2 == kernel_names.CKTILE_ALIAS and kn1 != kn2:
            # Legacy's tuned branches build the alias as a CK stage 2 name.
            return "CK-Tile alias stage 2 after another stage 1"
        return None

    def reads(self, p):
        # bf16 when legacy keeps the intermediate unquantized (split-K on preshuffled
        # weights), else what `quant.inter` writes.
        return (Buf("sorted", None), Buf("inter", None))

    def produces(self, p, params):
        return Buf("out", ScaleSpec(p.out_dtype))

    def default_params(self, p):
        return Params(kernel="")

    def check_row(self, p, row, kernel_name1=""):
        kn2 = str(row.get("kernelName2", "") or "").strip()
        if cktile_mxfp4_unsafe(p) and _is_cktile_mxfp4_stage2_name(kn2):
            return RowRejection(
                "[fused_moe] discarding unsafe CK-Tile MXFP4 stage2 config "
                f"for inter_dim={p.shape.inter_dim}; using default heuristics"
            )
        return None

    def param_space(self, p):
        """The legacy tuner's `cktile_a8w4_bm<block_m>` stage 2, except where dispatch
        discards it. Legacy runs it at the row's `block_m` after a FlyDSL, Opus or ASM
        stage 1, and at its CK-Tile branch's `block_m` after that branch's stage 1;
        which stage 1 it follows is the structure's (5.2). For a16w4 Swiglu, the alias
        at its stage 1's `block_m` (`cktile_a16w4_stage1`): dispatch declines it after
        another stage 1."""
        if not (self.accepts(p) and tunable(p)):
            return ()
        if _a16w4_swiglu(p):
            stage1 = cktile_a16w4_stage1(p)
            if stage1 is None:
                return ()
            return (Params(kernel=kernel_names.CKTILE_ALIAS, block_m=stage1.block_m),)
        if not _tuned_a8w4(p) or fp8_gate_up_unsupported(p):
            return ()
        names = (
            (f"cktile_a8w4_bm{block_m}", block_m) for block_m in CKTILE_A8W4_BLOCK_MS
        )
        return tuple(
            Params(kernel=name, block_m=block_m)
            for name, block_m in names
            if self.check_row(p, {"kernelName2": name}) is None
        )

    def build(self, p, params):
        layout = p.layout
        return functools.partial(
            cktile_moe_stage2,
            n_pad_zeros=layout.hidden_pad // 64 * 64,
            k_pad_zeros=layout.intermediate_pad // 128 * 128,
            activation=p.activation.activation,
        )

    def metadata_fields(self, p, params):
        if not params.kernel or params.kernel1 in (
            params.kernel,
            kernel_names.CKTILE_ALIAS,
        ):
            # A legacy CK-Tile branch (a default, or an alias kernelName1, whatever
            # the row's stage 2): the key's bias.
            return {"stage2_has_bias": "bias2" in p.features}
        if params.kernel1.startswith(("flydsl_", "opus_moe1_")):
            # The tuned FlyDSL/Opus branch: `enable_bias`.
            return {"stage2_has_bias": swiglu_bias(p)}
        return {}
