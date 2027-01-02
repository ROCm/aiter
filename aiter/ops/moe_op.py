# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
import re

import torch
from torch import Tensor

from .. import logger
from ..jit.core import AITER_CSRC_DIR, compile_ops
from ..jit.utils.moe_recipes import MOE_MODULE_ABI_TAG
from ..utility import dtypes
from .enum import ActivationType, QuantType
from .moe_limits import RUNTIME_SILU_LIMIT_QUANT_TYPES, normalize_swiglu_limit

torch.int4 = getattr(torch, "int4", torch.uint32)


@compile_ops("module_moe_asm", fc_name="topk_softmax", develop=True)
def _topk_softmax(
    topk_weights: Tensor,
    topk_indices: Tensor,
    token_expert_indices: Tensor,
    gating_output: Tensor,
    softmax_workspace: Tensor,
    need_renorm: bool,
    num_shared_experts: int = 0,
    shared_expert_scoring_func: str = "",
    num_valid_rows: Tensor | None = None,
) -> None: ...


def topk_softmax(
    topk_weights: Tensor,
    topk_indices: Tensor,
    token_expert_indices: Tensor,
    gating_output: Tensor,
    need_renorm: bool,
    num_shared_experts: int = 0,
    shared_expert_scoring_func: str = "",
    num_valid_rows: Tensor | None = None,
) -> None:
    """`num_valid_rows`: optional int32 device tensor whose first element is
    the count of real rows. Rows at or past it are padding: their routed ids
    are written -1 and their weights 0; shared columns are written as for any
    row. Read on device, so a replayed CUDA graph follows each step's count."""
    # The softmax workspace is only touched on the non-power-of-2 / >256-expert
    # path, but is always allocated here (torch caching allocator) and passed in so
    # the C side stays torch-free. Size logic mirrors the original C implementation.
    num_experts_total = gating_output.shape[-1]
    num_tokens = gating_output.numel() // num_experts_total
    num_routing_experts = (
        num_experts_total - num_shared_experts
        if num_shared_experts > 0
        else num_experts_total
    )
    is_pow_2 = (
        num_routing_experts != 0
        and (num_routing_experts & (num_routing_experts - 1)) == 0
    )
    needs_workspace = (not is_pow_2) or num_routing_experts > 256
    workspace_size = num_tokens * num_routing_experts if needs_workspace else 0
    softmax_workspace = torch.empty(
        workspace_size, dtype=dtypes.fp32, device=gating_output.device
    )
    _topk_softmax(
        topk_weights,
        topk_indices,
        token_expert_indices,
        gating_output,
        softmax_workspace,
        need_renorm,
        num_shared_experts,
        shared_expert_scoring_func,
        num_valid_rows,
    )


@compile_ops("module_moe_asm", fc_name="topk_softmax_fused_shared_gate", develop=True)
def _topk_softmax_fused_shared_gate(
    topk_weights: Tensor,
    topk_indices: Tensor,
    token_expert_indices: Tensor,
    gating_output: Tensor,
    need_renorm: bool,
    num_shared_experts: int,
    shared_expert_scoring_func: str,
    hidden_states: Tensor,
    gate_weight: Tensor,
    shared_expert_scale: float,
    shared_expert_base: int,
    num_valid_rows: Tensor | None = None,
) -> None: ...


def topk_softmax_fused_shared_gate(
    topk_weights: Tensor,
    topk_indices: Tensor,
    token_expert_indices: Tensor,
    gating_output: Tensor,
    need_renorm: bool,
    num_shared_experts: int,
    shared_expert_scoring_func: str,
    hidden_states: Tensor,
    gate_weight: Tensor,
    shared_expert_scale: float = 1.0,
    shared_expert_base: int = -1,
    num_valid_rows: Tensor | None = None,
) -> None:
    # `num_valid_rows`: as for `topk_softmax`.
    # Option A ("fuse-gate"): gating_output holds ONLY routed experts; the shared
    # logit is computed in-kernel as
    #   sigmoid(hidden_states @ gate_weight.T) * shared_expert_scale
    # (scale applied AFTER sigmoid) and the shared id (shared_expert_base + s) is
    # written by the kernel. Output buffers are width topk + num_shared_experts.
    # No softmax_workspace: the fused op supports only power-of-2 num_experts <= 512
    # (non-power-of-2 is rejected), so the two-pass path that needed it never runs.
    _topk_softmax_fused_shared_gate(
        topk_weights,
        topk_indices,
        token_expert_indices,
        gating_output,
        need_renorm,
        num_shared_experts,
        shared_expert_scoring_func,
        hidden_states,
        gate_weight,
        shared_expert_scale,
        shared_expert_base,
        num_valid_rows,
    )


@compile_ops(
    "module_moe_topksoftmax_asm", fc_name="topk_softmax_asm", ffi_type="ctypes"
)
def topk_softmax_asm(
    topk_weights: Tensor,
    topk_indices: Tensor,
    token_expert_indices: Tensor,
    gating_output: Tensor,
    need_renorm: bool,
) -> None: ...


@compile_ops(
    "module_router_gemm_topk_softmax_asm",
    fc_name="router_gemm_topk_softmax_asm",
    ffi_type="ctypes",
)
def _router_gemm_topk_softmax_asm(
    hidden_states: Tensor,
    gate_weight: Tensor,
    topk_weights: Tensor,
    topk_ids: Tensor,
    token_expert_indices: Tensor,
    workspace: Tensor,
) -> None: ...


# The kernel keeps the BF16 logits of up to 8 tokens in the workspace, 520
# floats per token, and a 32-bit workgroup counter right after them. The
# counter starts at zero and the last workgroup of every launch sets it back to
# zero. 128 bytes are reserved for the counter.
_ROUTER_TOPK_WORKSPACE_BYTES = 8 * 520 * 4 + 128


def get_router_topk_workspace(device="cuda") -> Tensor:
    """Allocate a zero-initialized workspace for router_gemm_topk_softmax_asm.

    The kernel finds its last workgroup with an atomic counter in the
    workspace, and that workgroup sets the counter back to zero. So one
    workspace can serve any number of launches that run one after the other:
    launches on one stream, or launches in CUDA graphs that never replay at the
    same time. Launches that can run at the same time need one workspace each.
    Otherwise they count into the same counter and get wrong results.
    Allocate the workspace outside CUDA graph capture. A CUDA graph does not
    keep the workspace alive, so keep a reference to it for as long as the
    graphs that use it replay.
    """
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "get_router_topk_workspace: allocate the workspace before CUDA graph "
            "capture"
        )
    return torch.zeros(
        _ROUTER_TOPK_WORKSPACE_BYTES // 4, dtype=dtypes.i32, device=device
    )


@functools.lru_cache(maxsize=64)
def _get_stream_workspace(device: torch.device, stream_id: int) -> Tensor:
    # Eager launches on one stream run one after the other, so they can share
    # the workspace of their stream. Launches on two streams get two
    # workspaces, because they can run at the same time.
    return get_router_topk_workspace(device)


def router_gemm_topk_softmax_asm(
    hidden_states: Tensor,
    gate_weight: Tensor,
    topk_weights: Tensor,
    topk_ids: Tensor,
    token_expert_indices: Tensor,
    workspace: Tensor | None = None,
) -> None:
    """Router GEMM, softmax top-k and the shared expert gate in one gfx950 kernel.

    The logits are summed in fp32 and rounded to BF16, as F.linear(hidden_states,
    gate_weight) does in BF16, but they stay inside the kernel. From those BF16
    logits the kernel writes the same outputs as topk_softmax(topk_weights,
    topk_ids, token_expert_indices, logits, need_renorm=True,
    num_shared_experts=1, shared_expert_scoring_func="sigmoid").

    hidden_states: [M, 8192] bf16, contiguous, with M from 1 to 8.
    gate_weight: [513, 8192] bf16, contiguous. Rows 0 to 511 are the routed
        experts and row 512 is the shared expert gate.
    topk_weights: [M, 11] fp32, contiguous. Columns 0 to 9 get the softmax
        weights of the top 10 routed experts, renormalized over those 10.
        Column 10 gets sigmoid(shared expert logit).
    topk_ids: int32 with row stride 11, either [M, 11] or a [M, 10] view of
        it. Columns 0 to 9 get the expert ids in descending logit order, and a
        tie goes to the lower id. Column 10 is not written, so the caller can
        fill it with the shared expert id once.
    token_expert_indices: [M, 10] int32, contiguous. Entry [i, k] gets k * M + i.
    workspace: a workspace from get_router_topk_workspace(). A call that is
        captured in a CUDA graph needs one. A graph replays on the stream that
        is current at replay time, not on the stream it was captured on, so
        this function cannot know which captured launches may run at the same
        time. The caller gives every graph that can replay at the same time as
        another one its own workspace. A call outside a capture can leave it
        out and then uses a workspace that is cached for the current stream.
        A workspace that is not a contiguous int32 tensor on the same GPU, or
        that is too small, raises before the launch.

    Other shapes, other GPUs and M above 8 raise a RuntimeError.
    """
    if workspace is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "router_gemm_topk_softmax_asm: pass a workspace from "
                "get_router_topk_workspace() when capturing a CUDA graph. A graph "
                "replays on the stream that is current at replay time, so a "
                "workspace cached for the capture stream could be shared by two "
                "graphs that replay at the same time."
            )
        stream = torch.cuda.current_stream(hidden_states.device)
        workspace = _get_stream_workspace(hidden_states.device, stream.cuda_stream)
    _router_gemm_topk_softmax_asm(
        hidden_states,
        gate_weight,
        topk_weights,
        topk_ids,
        token_expert_indices,
        workspace,
    )


@compile_ops("module_moe_topk_ck")
def topk_sigmoid(
    topk_weights: Tensor, topk_indices: Tensor, gating_output: Tensor
) -> None: ...


@compile_ops("module_moe_asm", fc_name="moe_sum", develop=True)
def _moe_sum(input: Tensor, output: Tensor) -> None: ...


def moe_sum(input: Tensor, output: Tensor) -> None:
    # C side only implements topk in {2, 4, 5}; other topk values fall back to
    # torch.sum on the Python side so the C side stays torch-free.
    topk = input.shape[1]
    if topk in (2, 4, 5):
        _moe_sum(input, output)
    else:
        torch.sum(input, dim=1, out=output)


@compile_ops("module_moe_asm", develop=True)
def moe_align_block_size(
    topk_ids: Tensor,
    num_experts: int,
    block_size: int,
    sorted_token_ids: Tensor,
    experts_ids: Tensor,
    token_nums: Tensor,
    num_tokens_post_pad: Tensor,
) -> None: ...


@compile_ops("module_moe_fmoe_asm", ffi_type="ctypes")
def fmoe(
    out: Tensor,
    input: Tensor,
    gate: Tensor,
    down: Tensor,
    sorted_token_ids: Tensor,
    sorted_weights: Tensor,
    sorted_expert_ids: Tensor,
    num_valid_ids: Tensor,
    topk: int,
) -> None: ...


@compile_ops("module_moe_g1u1_bf16_small_m", ffi_type="ctypes")
def fmoe_g1u1_bf16_small_m(
    out: Tensor,
    input: Tensor,
    gate: Tensor,
    down: Tensor,
    topk_ids: Tensor,
    topk_weights: Tensor,
    act_workspace: Tensor,
    topk: int,
    gate_is_shuffled: bool,
    down_is_shuffled: bool,
) -> None: ...


@compile_ops("module_moe_fmoe_asm", ffi_type="ctypes")
def fmoe_int8_g1u0(
    out: Tensor,
    input: Tensor,
    gate: Tensor,
    down: Tensor,
    sorted_token_ids: Tensor,
    sorted_weights: Tensor,
    sorted_expert_ids: Tensor,
    num_valid_ids: Tensor,
    topk: int,
    input_scale: Tensor,
    fc1_scale: Tensor,
    fc2_scale: Tensor,
    fc2_smooth_scale: Tensor,
    activation: int | None = ActivationType.Silu.value,
) -> None: ...


@compile_ops("module_moe_fmoe_asm", ffi_type="ctypes")
def fmoe_g1u1(
    out: Tensor,
    input: Tensor,
    gate: Tensor,
    down: Tensor,
    sorted_token_ids: Tensor,
    sorted_weights: Tensor,
    sorted_expert_ids: Tensor,
    num_valid_ids: Tensor,
    topk: int,
    input_scale: Tensor,
    fc1_scale: Tensor,
    fc2_scale: Tensor,
    kernelName: str | None = "",
    fc2_smooth_scale: Tensor | None = None,
    activation: int | None = ActivationType.Silu.value,
    intermediate_pad: int = 0,
) -> None: ...


@compile_ops("module_moe_fmoe_asm", ffi_type="ctypes")
def fmoe_g1u1_tkw1(
    out: Tensor,
    input: Tensor,
    gate: Tensor,
    down: Tensor,
    sorted_token_ids: Tensor,
    sorted_weights: Tensor,
    sorted_expert_ids: Tensor,
    num_valid_ids: Tensor,
    topk: int,
    input_scale: Tensor,
    fc1_scale: Tensor,
    fc2_scale: Tensor,
    kernelName: str | None = "",
    fc2_smooth_scale: Tensor | None = None,
    activation: int | None = ActivationType.Silu.value,
) -> None: ...


@compile_ops("module_moe_fmoe_asm", ffi_type="ctypes")
def fmoe_int8_g1u0_a16(
    out: Tensor,
    input: Tensor,  # bf16
    gate: Tensor,
    down: Tensor,
    sorted_token_ids: Tensor,
    sorted_weights: Tensor,
    sorted_expert_ids: Tensor,
    num_valid_ids: Tensor,
    topk: int,
    fc1_scale: Tensor,
    fc2_scale: Tensor,
    fc1_smooth_scale: Tensor,
    fc2_smooth_scale: Tensor,
    activation: int | None = ActivationType.Silu.value,
) -> None: ...


@compile_ops("module_moe_fmoe_asm", ffi_type="ctypes")
def fmoe_g1u1_a16(
    out: Tensor,
    input: Tensor,  # bf16
    gate: Tensor,
    down: Tensor,
    sorted_token_ids: Tensor,
    sorted_weights: Tensor,
    sorted_expert_ids: Tensor,
    num_valid_ids: Tensor,
    topk: int,
    fc1_scale: Tensor,
    fc2_scale: Tensor,
    fc1_smooth_scale: Tensor,
    fc2_smooth_scale: Tensor,
    activation: int | None = ActivationType.Silu.value,
) -> None: ...


@compile_ops("module_moe_fmoe_asm", ffi_type="ctypes")
def fmoe_fp8_blockscale_g1u1(
    out: Tensor,
    input: Tensor,
    gate: Tensor,
    down: Tensor,
    sorted_token_ids: Tensor,
    sorted_weights: Tensor,
    sorted_expert_ids: Tensor,
    num_valid_ids: Tensor,
    topk: int,
    input_scale: Tensor,
    fc1_scale: Tensor,
    fc2_scale: Tensor,
    kernelName: str | None = "",
    fc_scale_blkn: int = 128,
    fc_scale_blkk: int = 128,
    fc2_smooth_scale: Tensor | None = None,
    activation: int | None = ActivationType.Silu.value,
    block_size_M: int = 32,
) -> None: ...


@compile_ops("module_moe_fmoe_asm", ffi_type="ctypes")
def fmoe_fp8_blockscale_g1u1_has_kernel(
    activation: int, xquant: bool, block_size_M: int, inter_dim: int, model_dim: int
) -> int: ...


@compile_ops("module_moe_fmoe_asm", ffi_type="ctypes")
def moe_stage1_g1u1(
    input: Tensor,
    w1: Tensor,
    w2: Tensor,
    sorted_token_ids: Tensor,
    sorted_expert_ids: Tensor,
    num_valid_ids: Tensor,
    out: Tensor,
    inter_dim: int,
    kernelName: str | None,
    block_m: int,
    ksplit: int = 0,
    activation: int | None = ActivationType.Silu.value,
    quant_type: int | None = QuantType.No.value,
    a1_scale: Tensor | None = None,
    w1_scale: Tensor | None = None,
    sorted_weights: Tensor | None = None,
) -> None: ...


def cmdGenFunc_ck_moe_stage(
    hidden_states: Tensor,
    w1: Tensor,
    w2: Tensor,
    sorted_token_ids: Tensor,
    sorted_expert_ids: Tensor,
    num_valid_ids: Tensor,
    out: Tensor,
    topk: int,
    kernelName: str | None = None,
    w1_scale: Tensor | None = None,
    a1_scale: Tensor | None = None,
    block_m: int | None = 32,
    sorted_weights: Tensor | None = None,
    quant_type: int = 0,
    activation: int = 0,
    splitk: int = 1,
    use_non_temporal_load: bool = False,
    dst_type: str | None = None,
    is_shuffled: bool = True,
    swiglu_limit: float | None = None,
):

    mul_routed_weight_stage = 2 if sorted_weights is None else 1
    is_splitk = splitk > 1 and not kernelName
    is_splitk = is_splitk or (bool(kernelName) and "Splitk" in kernelName)
    outtype = str2dtype_dict[dst_type] if is_splitk else out.dtype
    runtime_swiglu_limit = (
        normalize_swiglu_limit(swiglu_limit) is not None if swiglu_limit else False
    )
    md_name, blob_gen_cmd = get_moe_stage_module(
        hidden_states.dtype,
        w1.dtype,
        outtype,
        activation,
        quant_type,
        mul_routed_weight_stage,
        is_shuffled,
        is_splitk,
        runtime_swiglu_limit,
    )
    return {
        "md_name": md_name,
        "blob_gen_cmd": blob_gen_cmd,
    }


def cmdGenFunc_ck_moe_stage2(
    hidden_states: Tensor,
    w1: Tensor,
    w2: Tensor,
    sorted_token_ids: Tensor,
    sorted_expert_ids: Tensor,
    num_valid_ids: Tensor,
    out: Tensor,
    topk: int,
    kernelName: str | None = None,
    w1_scale: Tensor | None = None,
    a1_scale: Tensor | None = None,
    block_m: int | None = 32,
    sorted_weights: Tensor | None = None,
    quant_type: int = 0,
    activation: int = 0,
    splitk: int = 1,
    use_non_temporal_load: bool = False,
    dst_type: str | None = None,
    is_shuffled: bool = True,
):

    mul_routed_weight_stage = 1 if sorted_weights is None else 2
    md_name, blob_gen_cmd = get_moe_stage_module(
        hidden_states.dtype,
        w1.dtype,
        out.dtype,
        activation,
        quant_type,
        mul_routed_weight_stage,
        is_shuffled,
    )
    return {
        "md_name": md_name,
        "blob_gen_cmd": blob_gen_cmd,
    }


@compile_ops("module_moe_ck2stages", gen_func=cmdGenFunc_ck_moe_stage)
def ck_moe_stage1(
    hidden_states: Tensor,
    w1: Tensor,
    w2: Tensor,
    sorted_token_ids: Tensor,
    sorted_expert_ids: Tensor,
    num_valid_ids: Tensor,
    out: Tensor,
    topk: int,
    kernelName: str | None = None,
    w1_scale: Tensor | None = None,
    a1_scale: Tensor | None = None,
    block_m: int | None = 32,
    sorted_weights: Tensor | None = None,
    quant_type: int = 0,
    activation: int = 0,
    splitk: int | None = 1,
    use_non_temporal_load: bool = False,
    dst_type: str | None = None,
    is_shuffled: bool = True,
    swiglu_limit: float = 0.0,
) -> None: ...


@compile_ops("module_moe_ck2stages", gen_func=cmdGenFunc_ck_moe_stage2)
def ck_moe_stage2(
    inter_states: Tensor,
    w1: Tensor,
    w2: Tensor,
    sorted_token_ids: Tensor,
    sorted_expert_ids: Tensor,
    num_valid_ids: Tensor,
    out: Tensor,
    topk: int,
    kernelName: str | None = None,
    w2_scale: Tensor | None = None,
    a2_scale: Tensor | None = None,
    block_m: int | None = 32,
    sorted_weights: Tensor | None = None,
    quant_type: int = 0,
    activation: int = 0,
    splitk: int = 1,
    use_non_temporal_load: bool = False,
    dst_type: str | None = None,
    is_shuffled: bool = True,
) -> None: ...


@compile_ops("module_moe_cktile2stages", fc_name="cktile_moe_gemm1")
def moe_cktile2stages_gemm1_ck(
    XQ: Tensor,
    WQ: Tensor,
    Y: Tensor,
    sorted_ids: Tensor,
    sorted_expert_ids: Tensor,
    max_token_ids: Tensor,
    topk: int,
    n_padded_zeros: int | None = 0,
    k_padded_zeros: int | None = 0,
    topk_weight: Tensor | None = None,
    x_scale: Tensor | None = None,
    w_scale: Tensor | None = None,
    exp_bias: Tensor | None = None,
    activation: int | None = 0,
    block_m: int | None = 32,
    split_k: int | None = 1,
    kernel_name: str = "",
) -> Tensor: ...


def moe_cktile2stages_gemm1(
    XQ: Tensor,
    WQ: Tensor,
    Y: Tensor,
    sorted_ids: Tensor,
    sorted_expert_ids: Tensor,
    max_token_ids: Tensor,
    topk: int,
    n_padded_zeros: int | None = 0,
    k_padded_zeros: int | None = 0,
    topk_weight: Tensor | None = None,
    x_scale: Tensor | None = None,
    w_scale: Tensor | None = None,
    exp_bias: Tensor | None = None,
    activation: int | None = 0,
    block_m: int | None = 32,
    split_k: int | None = 1,
    kernel_name: str = "",
):
    """Y's width selects the kernel: N = WQ.size(1) writes raw gate|up (split-k
    kernel, any split_k), N/2 applies the gated activation (split_k must be 1).
    Relu2 is gate-only: Y is N wide and split_k must be 1."""
    return moe_cktile2stages_gemm1_ck(
        XQ,
        WQ,
        Y,
        sorted_ids,
        sorted_expert_ids,
        max_token_ids,
        topk,
        n_padded_zeros,
        k_padded_zeros,
        topk_weight,
        x_scale,
        w_scale,
        exp_bias,
        activation,
        block_m,
        split_k,
        kernel_name,
    )


@compile_ops("module_moe_cktile2stages", fc_name="cktile_moe_gemm2")
def moe_cktile2stages_gemm2_ck(
    XQ: Tensor,
    WQ: Tensor,
    Y: Tensor,
    sorted_ids: Tensor,
    sorted_expert_ids: Tensor,
    max_token_ids: Tensor,
    topk: int,
    n_padded_zeros: int | None = 0,
    k_padded_zeros: int | None = 0,
    topk_weight: Tensor | None = None,
    x_scale: Tensor | None = None,
    w_scale: Tensor | None = None,
    exp_bias: Tensor | None = None,
    activation: int | None = 0,
    block_m: int | None = 32,
    split_k: int | None = 1,
    kernel_name: str = "",
) -> Tensor: ...


def moe_cktile2stages_gemm2(
    XQ: Tensor,
    WQ: Tensor,
    Y: Tensor,
    sorted_ids: Tensor,
    sorted_expert_ids: Tensor,
    max_token_ids: Tensor,
    topk: int,
    n_padded_zeros: int | None = 0,
    k_padded_zeros: int | None = 0,
    topk_weight: Tensor | None = None,
    x_scale: Tensor | None = None,
    w_scale: Tensor | None = None,
    exp_bias: Tensor | None = None,
    activation: int | None = 0,
    block_m: int | None = 32,
    split_k: int | None = 1,
    kernel_name: str = "",
):
    return moe_cktile2stages_gemm2_ck(
        XQ,
        WQ,
        Y,
        sorted_ids,
        sorted_expert_ids,
        max_token_ids,
        topk,
        n_padded_zeros,
        k_padded_zeros,
        topk_weight,
        x_scale,
        w_scale,
        exp_bias,
        activation,
        block_m,
        split_k,
        kernel_name,
    )


dtype2str_dict = {
    dtypes.fp16: "f16",
    dtypes.bf16: "b16",
    dtypes.fp8: "f8",
    dtypes.i8: "i8",
    dtypes.fp4x2: "fp4x2",
    torch.uint32: "i4",
    torch.int4: "i4",
}

str2dtype_dict = {
    "f16": dtypes.fp16,
    "b16": dtypes.bf16,
}


@functools.lru_cache(maxsize=1024)
def get_moe_stage_module(
    input_dtype,
    weight_dtype,
    output_dtype,
    activation,
    quant_type,
    mul_routed_weight_stage,
    preshuffle_mode=False,
    is_splitk=False,
    runtime_swiglu_limit=False,
):
    if isinstance(activation, int):
        activation = ActivationType(activation)
    if isinstance(quant_type, int):
        quant_type = QuantType(quant_type)

    Adtype = dtype2str_dict[input_dtype]
    Bdtype = dtype2str_dict[weight_dtype]
    Cdtype = dtype2str_dict[output_dtype]

    preshuffle_str = ""
    if preshuffle_mode and weight_dtype == dtypes.fp4x2:
        preshuffle_str = "--preshuffle"

    splitk_str = "--issplitk" if is_splitk else ""
    quant_type = (
        QuantType.per_1x128 if quant_type == QuantType.per_128x128 else quant_type
    )
    act = str(activation).split(".")[-1].lower()
    if runtime_swiglu_limit and (
        Adtype != "f8"
        or Bdtype != "f8"
        or act != "silu"
        or quant_type not in RUNTIME_SILU_LIMIT_QUANT_TYPES
        or is_splitk
    ):
        raise ValueError(
            "Runtime SwiGLU limit requires non-split FP8 per_1x128 / per_Token / "
            "per_Tensor CK SiLU"
        )
    quant_type = str(quant_type).split(".")[-1].lower()

    parts = [
        "module_moe_ck2stages",
        MOE_MODULE_ABI_TAG,
        Adtype,
        Bdtype,
        "preshuffle_on" if preshuffle_mode else "preshuffle_off",
        Cdtype,
        act,
        quant_type,
        f"mulWeightStage{mul_routed_weight_stage}",
    ]
    if is_splitk:
        parts.append("splitk")
    if runtime_swiglu_limit:
        parts.append("runtime_swiglu_limit")
    md_name = "_".join(parts)
    runtime_limit_arg = " --runtime-swiglu-limit" if runtime_swiglu_limit else ""
    blob_gen_cmd = [
        f"{AITER_CSRC_DIR}/ck_gemm_moe_2stages_codegen/gen_instances.py -a {Adtype} -b {Bdtype} -c {Cdtype} -q {quant_type} -act {act} -m {mul_routed_weight_stage} {preshuffle_str} {splitk_str}{runtime_limit_arg} -w {{}}"
    ]

    return md_name, blob_gen_cmd


_CK_NAME_BLOCK = re.compile(r"moe_ck2stages_gemm[12]_\d+x(\d+)x")


@functools.lru_cache(maxsize=1024)
def _ck_name_for_block(kernel_name, block_m, quant_type):
    """The CK 2-stage kernel name to launch on tokens sorted in blocks of `block_m`.

    A named kernel ignores `block_m`. If its own block is another one, launch FP8
    per_1x128 calls without a name, so that CK picks its kernel for `block_m`.
    """
    if quant_type not in (QuantType.per_1x128, QuantType.per_128x128):
        return kernel_name
    named = _CK_NAME_BLOCK.match(kernel_name or "")
    if named is None or block_m is None or int(named[1]) == block_m:
        return kernel_name
    logger.warning(
        f"[fused_moe] {kernel_name} runs blocks of {named[1]}, but the tokens are "
        f"sorted in blocks of {block_m}; using CK's default kernel for {block_m}"
    )
    return ""


def ck_moe_stage1_fwd(
    hidden_states: Tensor,
    w1: Tensor,
    w2: Tensor,
    sorted_token_ids: Tensor,
    sorted_expert_ids: Tensor,
    num_valid_ids: Tensor,
    out: Tensor,
    topk: int,
    kernelName: str = "",
    w1_scale: Tensor | None = None,
    a1_scale: Tensor | None = None,
    block_m: int | None = 32,
    sorted_weights: Tensor | None = None,
    quant_type: QuantType = QuantType.No,
    activation: ActivationType = ActivationType.Silu,
    splitk: int | None = 1,
    use_non_temporal_load: bool | None = False,
    dst_type: torch.dtype | None = None,
    swiglu_limit: float | None = None,
):
    kernelName = _ck_name_for_block(kernelName, block_m, quant_type)
    if activation == ActivationType.Relu2:
        if sorted_weights is not None:
            raise ValueError(
                "ck_moe_stage1_fwd: ActivationType.Relu2 does not support "
                "sorted_weights at this entry point; CK applies the routed "
                "weight before squaring (relu(r*x)**2 instead of "
                "r*relu(x)**2). Apply routed weights in stage 2 instead."
            )
        expected_n = w1.shape[1]
        if out.shape[-1] != expected_n:
            raise ValueError(
                "ck_moe_stage1_fwd: ActivationType.Relu2 is gate-only, so "
                f"out must be w1.shape[1]={expected_n} wide; got "
                f"out.shape[-1]={out.shape[-1]}. A narrower (gated-style "
                "half-width) output buffer would let CK write beyond the "
                "allocation."
            )
    limit = normalize_swiglu_limit(swiglu_limit) if swiglu_limit else None
    if limit is not None:
        if quant_type == QuantType.per_128x128:
            quant_type = QuantType.per_1x128
        if (
            activation != ActivationType.Silu
            or quant_type not in RUNTIME_SILU_LIMIT_QUANT_TYPES
        ):
            raise ValueError(
                "Runtime clamp requires per_1x128 / per_Token / per_Tensor CK SiLU"
            )
        if kernelName and ("Splitk" in kernelName or "_silu_" not in kernelName):
            raise ValueError("Runtime clamp requires a non-split CK SiLU kernel")
        splitk = 0
    ck_moe_stage1(
        hidden_states,
        w1,
        w2,
        sorted_token_ids,
        sorted_expert_ids,
        num_valid_ids,
        out,
        topk,
        kernelName,
        w1_scale,
        a1_scale,
        block_m,
        sorted_weights,
        quant_type.value,
        activation.value,
        int(splitk) if splitk is not None else splitk,
        use_non_temporal_load,
        None if dst_type is None else dtype2str_dict[dst_type],
        getattr(w1, "is_shuffled", False),
        limit or 0.0,
    )
    return out


def ck_moe_stage2_fwd(
    inter_states: Tensor,
    w1: Tensor,
    w2: Tensor,
    sorted_token_ids: Tensor,
    sorted_expert_ids: Tensor,
    num_valid_ids: Tensor,
    out: Tensor,
    topk: int,
    kernelName: str = "",
    w2_scale: Tensor | None = None,
    a2_scale: Tensor | None = None,
    block_m: int | None = 32,
    sorted_weights: Tensor | None = None,
    quant_type: QuantType = QuantType.No,
    activation: ActivationType = ActivationType.Silu,
    use_non_temporal_load: bool | None = False,
):
    kernelName = _ck_name_for_block(kernelName, block_m, quant_type)
    ck_moe_stage2(
        inter_states,
        w1,
        w2,
        sorted_token_ids,
        sorted_expert_ids,
        num_valid_ids,
        out,
        topk,
        kernelName,
        w2_scale,
        a2_scale,
        block_m,
        sorted_weights,
        quant_type.value,
        activation.value,
        use_non_temporal_load=use_non_temporal_load,
        is_shuffled=getattr(w2, "is_shuffled", False),
    )
    return out
