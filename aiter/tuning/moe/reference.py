# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Torch references used by the fused MoE tuner."""

import torch
import torch.nn.functional as F

import aiter
from aiter import ActivationType, QuantType, dtypes
from aiter.fused_moe import torch_moe, torch_moe_stage1, torch_moe_stage2
from aiter.fused_moe_bf16_asm import torch_moe_tkw1
from aiter.ops.flydsl.moe_common import DEFAULT_SITUV2_BETA, DEFAULT_SITUV2_LINEAR_BETA


def torch_dynamic_mxfp8_quant(x: torch.Tensor):
    """MXFP8 quantization (e4m3fn + e8m0 block scale, block=32).

    Same numerics as ``aiter/bench_stage2_a8w4.py`` for a8w4 activations.
    """
    BLOCK = 32
    orig_shape = x.shape
    x_f32 = x.reshape(-1, x.shape[-1] // BLOCK, BLOCK).float()

    amax, _ = torch.max(torch.abs(x_f32), dim=-1)
    amax_i32 = amax.view(torch.int32)
    amax_rounded = (amax_i32 + 0x200000) & 0xFF800000
    exp_field = (amax_rounded >> 23) & 0xFF

    e8m0_biased = torch.clamp(exp_field - 8, min=0)
    quant_exp = 254 - e8m0_biased
    quant_scale = (quant_exp << 23).view(torch.float32)

    scaled = x_f32 * quant_scale.unsqueeze(-1)
    fp8_vals = scaled.to(torch.float8_e4m3fn)
    fp8_bytes = fp8_vals.view(torch.uint8)

    e8m0_bytes = e8m0_biased.to(torch.uint8).view(dtypes.fp8_e8m0)
    return fp8_bytes.view(*orig_shape), e8m0_bytes.view(
        *orig_shape[:-1], orig_shape[-1] // BLOCK
    )


def _token_major_to_sorted_routes(
    values, sorted_ids, num_valid_ids, token_num, *, mark_padding=False
):
    """Gather [token, topk, K] values into the padded sorted-route row ABI."""
    packed = sorted_ids.to(torch.int64)
    token = packed & 0x00FFFFFF
    slot = (packed >> 24) & 0xFF
    valid = (
        (torch.arange(sorted_ids.numel(), device=sorted_ids.device) < num_valid_ids[0])
        & (token < int(token_num))
        & (slot < int(values.shape[1]))
    )
    out = torch.empty(
        (sorted_ids.numel(), values.shape[-1]), dtype=values.dtype, device=values.device
    )
    if mark_padding:
        out.fill_(float("nan"))
    else:
        out.zero_()
    out[valid] = values[token[valid], slot[valid]]
    return out


def run_torch_moe_stage1(
    a1_qt,
    w1_qt,
    w2_qt,
    topk_weights,
    topk_ids,
    a1_scale,
    w1_scale,
    sorted_ids=None,
    num_valid_ids=None,
    w1_bias=None,
    dtype=dtypes.bf16,
    activation=ActivationType.Silu,
    quant_type=QuantType.No,
    doweight_stage1=False,
    topk=1,
    blockM=32,
    fuse_fp4=False,
    fuse_fp8=False,
    situ_beta=DEFAULT_SITUV2_BETA,
    situ_linear_beta=DEFAULT_SITUV2_LINEAR_BETA,
    swiglu_limit=None,
    output_sorted=False,
):
    # a16wi4: convert int8 weights to i4x2 so reference function detects the right path
    if (
        quant_type == QuantType.per_1x32
        and w1_qt.dtype == dtypes.i8
        and w1_scale is not None
        and w1_scale.dtype == dtypes.bf16
    ):
        w1_qt = w1_qt.view(dtypes.i4x2)
        w2_qt = w2_qt.view(dtypes.i4x2)
    ref1 = torch_moe_stage1(
        a1_qt,
        w1_qt,
        w2_qt,
        topk_weights,
        topk_ids,
        activation=activation,
        quant_type=quant_type,
        dtype=dtype,
        a1_scale=a1_scale,
        w1_scale=w1_scale,
        w1_bias=w1_bias,
        doweight=doweight_stage1,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
        swiglu_limit=swiglu_limit,
    )
    token_num = a1_qt.shape[0]
    if fuse_fp4:
        from aiter.ops.quant import per_1x32_f4_quant

        a2, _a2_scale = per_1x32_f4_quant(ref1, quant_dtype=dtypes.fp4x2)
        return a2.view(token_num, topk, -1)
    elif fuse_fp8:
        inter_dim = ref1.shape[-1]
        a2_fp8_bytes, _a2_scale_e8m0 = torch_dynamic_mxfp8_quant(
            ref1.reshape(-1, inter_dim)
        )
        a2 = a2_fp8_bytes.view(dtypes.fp8).view(token_num, topk, inter_dim)
        if output_sorted:
            a2 = _token_major_to_sorted_routes(
                a2, sorted_ids, num_valid_ids, token_num, mark_padding=True
            )
        return a2
    if quant_type == QuantType.per_1x128:
        ref1, _ref_scale = aiter.pertoken_quant(
            ref1.view(ref1.shape[0], -1, 128), quant_dtype=a1_qt.dtype
        )
        ref1 = ref1.view(ref1.shape[0], topk, -1)
    return ref1


def run_torch_moe_stage2(
    a2_qt,
    w1_qt,
    w2_qt,
    topk_weights,
    topk_ids,
    a2_scale,
    w2_scale,
    w2_bias=None,
    dtype=dtypes.bf16,
    quant_type=QuantType.No,
    doweight_stage1=False,
):
    # a16wi4: convert int8 weights to i4x2 so reference function detects the right path
    if (
        quant_type == QuantType.per_1x32
        and w2_qt.dtype == dtypes.i8
        and w2_scale is not None
        and w2_scale.dtype == dtypes.bf16
    ):
        w1_qt = w1_qt.view(dtypes.i4x2)
        w2_qt = w2_qt.view(dtypes.i4x2)
    return torch_moe_stage2(
        a2_qt,
        w1_qt,
        w2_qt,
        topk_weights,
        topk_ids,
        dtype,
        quant_type,
        a2_scale=a2_scale,
        w2_scale=w2_scale,
        w2_bias=w2_bias,
        doweight=not doweight_stage1,
    )


def run_torch_moe_stage1_ref(
    a1_qt,
    w1_qt,
    w2_qt,
    topk_weights,
    topk_ids,
    a1_scale,
    w1_scale,
    dtype,
    activation,
    quant_type,
    doweight_stage1,
    topk,
):
    ref1 = run_torch_moe_stage1(
        a1_qt,
        w1_qt,
        w2_qt,
        topk_weights,
        topk_ids,
        activation=activation,
        quant_type=quant_type,
        dtype=dtype,
        a1_scale=a1_scale,
        w1_scale=w1_scale,
        doweight_stage1=doweight_stage1,
        topk=topk,
    )
    token = a1_qt.shape[0]
    inter_dim = w2_qt.shape[-1]
    if quant_type == QuantType.per_1x128:
        ref1, ref_scale = aiter.pertoken_quant(
            ref1.view(ref1.shape[0], -1, 128), quant_dtype=a1_qt.dtype
        )
        ref1 = ref1.view(ref1.shape[0], topk, -1)
        ref_scale = ref_scale.view(token, -1)
        a2_qt = ref1
        a2_qt = a2_qt.view(token, topk, -1)
        a2_scale = ref_scale
        ratio = a1_scale.element_size() // a1_qt.element_size()
        out1 = torch.zeros(
            (token + (token * ratio + 127) // 128, topk, inter_dim),
            dtype=a1_qt.dtype,
            device=a1_qt.device,
        )
        ref1_asm = torch.zeros_like(out1)
        ref1_asm[:token] = a2_qt
        ref1_asm[token:, ...].view(-1)[: token * topk * inter_dim * ratio // 128] = (
            a2_scale.view(a1_qt.dtype).view(-1)
        )
        return ref1_asm

    else:
        out1 = torch.empty(
            (token, topk, inter_dim),
            dtype=dtype,
            device=a1_qt.device,
        )
        return ref1


## 1 stage ref
def torch_moe_test(
    hidden_states,
    w1,
    w2,
    topk_weight,
    topk_ids,
    # following for int8 quant
    fc1_scale=None,  # [expert, inter_dim, 1]
    fc2_scale=None,  # [expert, model_dim, 1]
    fc1_smooth_scale=None,  # [expert, 1, model_dim]
    fc2_smooth_scale=None,  # [expert, 1, inter_dim]
    activation=ActivationType.Silu,
    doweight_stage1=False,
    q_type_a=dtypes.fp8,
):
    if doweight_stage1 & (q_type_a == dtypes.fp8):
        return torch_moe_tkw1(
            hidden_states,
            w1,
            w2,
            topk_weight,
            topk_ids,
            fc1_scale,
            fc2_scale,
            fc1_smooth_scale,
            fc2_smooth_scale,
            None,
            activation,
        )
    return torch_moe(
        hidden_states,
        w1,
        w2,
        topk_weight,
        topk_ids,
        fc1_scale,
        fc2_scale,
        fc1_smooth_scale,
        fc2_smooth_scale,
        None,
        activation,
    )


def torch_moe_2stages(
    hidden_states,
    w1,  # E, inter_dim*2, model_dim
    w2,  # E, model_dim, inter_dim
    topk_weight,
    topk_ids,
    a1_scale=None,
    w1_scale=None,
    w2_scale=None,
    dtype=dtypes.fp16,
    activation=ActivationType.Silu,
    quant_type=QuantType.No,
    doweight_stage1=False,
    swiglu_limit=None,
):
    ref1 = torch_moe_stage1(
        hidden_states,
        w1,  # E, inter_dim*2, model_dim
        w2,  # E, model_dim, inter_dim
        topk_weight,
        topk_ids,
        dtype=dtype,
        activation=activation,
        quant_type=quant_type,
        a1_scale=a1_scale,
        w1_scale=w1_scale,
        doweight=doweight_stage1,
        situ_beta=DEFAULT_SITUV2_BETA,
        situ_linear_beta=DEFAULT_SITUV2_LINEAR_BETA,
        swiglu_limit=swiglu_limit,
    )
    AQDType = hidden_states.dtype

    if quant_type == aiter.QuantType.per_1x128:
        a2_qt, a2_scale = aiter.pertoken_quant(
            ref1.view(hidden_states.shape[0], -1, 128), quant_dtype=AQDType
        )
    elif quant_type == QuantType.per_1x32:
        # per_1x32 stage-2 activation quant depends on the activation scheme,
        # which is encoded by the (already-quantized) stage-1 input dtype:
        #   bf16/fp16 -> a16w4 (activations not quantized)
        #   fp8       -> a8w4  (MX-FP8 block quant)
        #   fp4x2     -> a4w4  (MX-FP4 block quant)
        # get_torch_quant(per_1x32) is fp4-only, so dispatch explicitly.
        if AQDType in (dtypes.bf16, dtypes.fp16):
            a2_qt, a2_scale = ref1.to(AQDType), None
        elif AQDType == dtypes.fp8:
            a2_qt, a2_scale = torch_dynamic_mxfp8_quant(ref1)
        else:
            a2_qt, a2_scale = aiter.get_torch_quant(quant_type)(
                ref1, quant_dtype=AQDType
            )
    else:
        torch_quant = aiter.get_torch_quant(quant_type)
        a2_qt, a2_scale = torch_quant(ref1, quant_dtype=AQDType)
    a2_qt = a2_qt.view(ref1.shape[0], ref1.shape[1], -1)

    ref2 = torch_moe_stage2(
        a2_qt,
        w1,  # E, inter_dim*2, model_dim
        w2,  # E, model_dim, inter_dim
        topk_weight,
        topk_ids,
        dtype=dtype,
        quant_type=quant_type,
        a2_scale=a2_scale,
        w2_scale=w2_scale,
        doweight=not doweight_stage1,
    )
    return ref2


def torch_moe_blockscale(
    hidden_states,
    w1,  # [expert, inter_dim*2, model_dim]
    w2,  # [expert, model_dim, inter_dim]
    topk_weight,
    topk_ids,
    # following for quant
    a_scale=None,
    # [expert, inter_dim/blk_m, model_dim/blk_k]
    fc1_scale=None,
    # [expert, model_dim/blk_m, inter_dim/blk_k]
    fc2_scale=None,
    expert_mask=None,
    scale_blks=(128, 128),
    dtype=dtypes.bf16,
):
    computeType = dtypes.fp32
    hidden_states = hidden_states.to(computeType)
    w1 = w1.to(computeType)
    w2 = w2.to(computeType)
    token_num, topk = topk_ids.shape
    expert, model_dim, inter_dim = w2.shape
    B, D = hidden_states.shape
    topk = topk_weight.shape[1]
    if expert_mask is not None:
        local_expert_hash = expert_mask.cumsum(0, dtype=dtypes.i32) - 1
        local_expert_hash[expert_mask == 0] = -1
        topk_ids = local_expert_hash[topk_ids]

    blk_n, blk_k = scale_blks
    if a_scale is not None:
        hidden_states = hidden_states.view(token_num, -1, blk_k) * a_scale.unsqueeze(-1)
        hidden_states = hidden_states.view(token_num, -1)

    hidden_states = hidden_states.view(token_num, 1, model_dim).repeat(1, topk, 1)
    out = torch.zeros(
        (B, topk, D),
        dtype=computeType,
        device=hidden_states.device,
    )
    if w2.shape[2] * 2 == w1.shape[1]:
        moeType = "g1u1"
    else:
        moeType = "g1u0"

    nblk_n = inter_dim // blk_n
    nblk_k = model_dim // blk_k
    if fc1_scale is not None:
        from einops import rearrange

        fc1_scale = rearrange(
            fc1_scale.view(-1, 1)
            .repeat(1, blk_n * blk_k)
            .view(expert, -1, nblk_k, blk_n, blk_k),
            "e num_blk_n num_blk_k blk_n blk_k -> e (num_blk_n blk_n) (num_blk_k blk_k)",
        )
        fc2_scale = rearrange(
            fc2_scale.view(-1, 1)
            .repeat(1, blk_n * blk_k)
            .view(expert, nblk_k, nblk_n, blk_k, blk_n),
            "e num_blk_n num_blk_k blk_n blk_k -> e (num_blk_n blk_n) (num_blk_k blk_k)",
        )
        w1 = w1 * fc1_scale
        w2 = w2 * fc2_scale

    for E_id in range(w1.shape[0]):
        mask = topk_ids == E_id
        if mask.sum():
            sub_tokens = hidden_states[mask]
            act_input = sub_tokens @ (w1[E_id].transpose(0, 1))
            if moeType == "g1u1":
                gate, up = act_input.split([inter_dim, inter_dim], dim=-1)
                act_out = F.silu(gate) * up
            else:
                act_out = F.gelu(act_input)
            out[mask] = act_out @ (w2[E_id].transpose(0, 1))

    return (out * topk_weight.view(B, -1, 1)).sum(dim=1).to(dtype)
