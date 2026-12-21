# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx942 FP8 block-scale whole-MoE backend: FlyDSL GateUp + Down.

Registered in aiter.fused_moe_registry as ``flydsl_gfx942_fp8_blockscale``; a
tuned fused_moe row selects it with ``kernelName1 =
impl__flydsl_gfx942_fp8_blockscale__<config>`` (gemm_moe_tune.py --e2e_tune
writes such rows). It replaces the 1-stage asm fmoe_fp8_blockscale_g1u1 for
QuantType.per_1x128 (per_128x128) MoE on gfx942:

- w1 [E, 2I, H] / w2 [E, H, I] FP8 E4M3FNUZ in the shuffle_weight(16, 16)
  layout (gate rows, then up rows), FP32 128x128 block scales
  [E, 2I/128, H/128] / [E, H/128, I/128];
- activations: BF16 (quantized here per (token, 128 columns)), or FP8 with an
  FP32 a1_scale [tokens, H/128] (an all-to-all FP8 dispatch);
- g1u1 SiLU or GELU (the erf form, not tanh), routing weights applied in Down,
  BF16 output; H a multiple of 256, I a multiple of 128 up to 8192;
- expert parallelism (expert_mask) and num_local_tokens.

The sort and both kernel grids are in 256-row blocks. GateUp writes act(gate) * up
per sorted row as FP8 with one FP32 scale per (row, 128 columns); Down reads
those rows, accumulates the whole K in FP32 and adds routing weight * row to the
token's output row in BF16. Each workgroup picks a 256-row LDS pipeline or, for
a block of at most 128 routes, a 128-row pipeline that streams the weights once
(see kernels/moe/fused_moe/moe_a8w8_blockscale_gfx942).

The config string chooses how the output is cleared and written:

- ``atomic``: moe_sorting clears out within its launch, then every route is
  added with BF16 atomics;
- ``single_store``: count each token's local routes, clear only the rows of
  tokens without exactly one (below num_local_tokens) and store the rows of
  single-route tokens instead of adding them.

Rows of out at and past num_local_tokens are left unspecified, as in fused_moe.
Tokens with several local routes are summed with BF16 atomics in no fixed
order, so their rows are not bitwise reproducible from run to run.
"""

from dataclasses import dataclass

import torch

from aiter import ActivationType, QuantType, dtypes, get_hip_quant
from aiter.fused_moe_registry import FusedMoeRequest

from .kernels.kernels_common import ceildiv
from .kernels.moe.fused_moe.moe_a8w8_blockscale_gfx942.moe_down_a8w8_blockscale_gfx942_lds import (
    moe_down_a8w8_blockscale_gfx942_lds,
    moe_route_counts,
    moe_zero_rows,
)
from .kernels.moe.fused_moe.moe_a8w8_blockscale_gfx942.moe_down_a8w8_blockscale_gfx942_lds import (
    validate_parameters as validate_down,
)
from .kernels.moe.fused_moe.moe_a8w8_blockscale_gfx942.moe_gateup_a8w8_blockscale_gfx942_lds import (
    SORT_BLOCK_M,
    moe_gateup_a8w8_blockscale_gfx942_lds,
)
from .kernels.moe.fused_moe.moe_a8w8_blockscale_gfx942.moe_gateup_a8w8_blockscale_gfx942_lds import (
    validate_parameters as validate_gateup,
)

IMPL_NAME = "flydsl_gfx942_fp8_blockscale"
OUT_MODES = ("atomic", "single_store")
# The activations of act(gate) * up GateUp computes, as the kernels name them.
ACTIVATIONS = {ActivationType.Silu: "silu", ActivationType.Gelu: "gelu"}
# Up to this many tokens the default clears out in the sort and adds every
# route with atomics: the launches that count the routes and clear the other
# rows cost more than storing the single-route rows saves.
ATOMIC_TOKENS = 2048


@dataclass(frozen=True)
class Config:
    out_mode: str

    def __post_init__(self):
        if self.out_mode not in OUT_MODES:
            raise ValueError(
                f"Unsupported output mode {self.out_mode!r}; expected one of {OUT_MODES}"
            )

    def to_string(self):
        return self.out_mode

    @classmethod
    def from_string(cls, data: str):
        return cls(data)


def default_config(token: int) -> str:
    """Config for a call without a tuned row."""
    if token > ATOMIC_TOKENS:
        return Config("single_store").to_string()
    return Config("atomic").to_string()


def get_tune_space():
    return [Config(mode).to_string() for mode in OUT_MODES]


def max_sorted_blocks(tokens, topk, local_experts):
    """Upper bound on the 256-row blocks the sort emits: at most one partial block per local expert."""
    return ceildiv(tokens * min(topk, local_experts), SORT_BLOCK_M) + local_experts


def shape_unsupported_reason(tokens, hidden_dim, inter_dim, topk, local_experts):
    """None when the kernels handle this shape, else the reason they do not."""
    capacity = max_sorted_blocks(tokens, topk, local_experts) * SORT_BLOCK_M
    try:
        validate_gateup(tokens, inter_dim, hidden_dim, topk, local_experts)
        # Also bounds the sorted FP8 intermediate [capacity, I] by one buffer descriptor.
        validate_down(tokens, hidden_dim, inter_dim, topk, local_experts, capacity)
    except ValueError as error:
        return str(error)
    return None


def dispatch_unsupported_reason(
    *,
    gfx,
    model_dim,
    inter_dim,
    expert,
    topk,
    dtype,
    q_dtype_a,
    q_dtype_w,
    q_type,
    use_g1u1,
    activation,
    doweight_stage1,
    weights_shuffled,
    has_bias,
    input_dtype,
    has_stage2_scatter,
    has_a1_scale,
    has_a2_scale,
    hidden_pad,
    intermediate_pad,
    gate_mode_is_separated,
    swiglu_limit_active,
):
    """None when a tuned row of this backend may serve calls of this
    fused_moe key, else why not. The token count is checked per call
    (call_unsupported_reason): the key holds its bucket only."""
    if gfx != "gfx942":
        return f"{gfx} is not gfx942"
    if q_type != QuantType.per_1x128 or q_dtype_w != dtypes.fp8:
        return f"{q_type} with {q_dtype_w} weights is not FP8 128x128 block scale"
    if q_dtype_a != dtypes.fp8:
        return f"activation dtype {q_dtype_a}"
    if not use_g1u1 or activation not in ACTIVATIONS:
        return f"activation {activation} (g1u1={use_g1u1})"
    if dtype != dtypes.bf16:
        return f"output dtype {dtype}"
    if not weights_shuffled:
        return "both w1 and w2 must be marked is_shuffled=True"
    if doweight_stage1:
        return "doweight_stage1=True"
    if has_bias:
        return "per-expert bias"
    if has_stage2_scatter:
        return "stage2_scatter"
    if has_a2_scale:
        return "a2_scale"
    if input_dtype not in (None, dtypes.bf16, dtypes.fp8):
        return f"activation input dtype {input_dtype}"
    if has_a1_scale and input_dtype != dtypes.fp8:
        return "a1_scale with a non-FP8 input"
    if hidden_pad or intermediate_pad:
        return "hidden/intermediate padding"
    if not gate_mode_is_separated:
        return "gate/up interleaved weights"
    if swiglu_limit_active:
        return "swiglu_limit"
    return shape_unsupported_reason(1, model_dim, inter_dim, topk, expert)


def call_unsupported_reason(
    hidden_states,
    w1,
    w2,
    w1_scale,
    w2_scale,
    a1_scale,
    topk_ids,
    num_local_tokens=None,
    block_size_m=None,
    activation=ActivationType.Silu,
):
    """None when this call can run on the backend, else why not."""
    tokens, topk = topk_ids.shape
    experts, gateup_dim, hidden_dim = w1.shape
    inter_dim = w2.shape[2]
    if gateup_dim != 2 * inter_dim or tuple(w2.shape) != (
        experts,
        hidden_dim,
        inter_dim,
    ):
        return f"weight shapes {tuple(w1.shape)} / {tuple(w2.shape)}"
    if w1.dtype != dtypes.fp8 or w2.dtype != dtypes.fp8:
        return f"weight dtypes {w1.dtype} / {w2.dtype}"
    if block_size_m not in (None, SORT_BLOCK_M):
        return f"block_size_M={block_size_m} (the sort block is {SORT_BLOCK_M})"
    if activation not in ACTIVATIONS:
        return f"activation {activation}"
    if hidden_states.shape != (tokens, hidden_dim):
        return f"hidden_states shape {tuple(hidden_states.shape)}"
    if hidden_states.dtype == dtypes.fp8:
        if (
            a1_scale is None
            or a1_scale.dtype != dtypes.fp32
            or tuple(a1_scale.shape) != (tokens, hidden_dim // 128)
        ):
            return "FP8 input needs an FP32 a1_scale [tokens, hidden_dim / 128]"
    elif hidden_states.dtype != dtypes.bf16 or a1_scale is not None:
        return f"{hidden_states.dtype} input with a1_scale={a1_scale is not None}"
    for name, scale, shape in (
        ("w1_scale", w1_scale, (experts, gateup_dim // 128, hidden_dim // 128)),
        ("w2_scale", w2_scale, (experts, hidden_dim // 128, inter_dim // 128)),
    ):
        if (
            scale is None
            or scale.dtype != dtypes.fp32
            or scale.numel() != shape[0] * shape[1] * shape[2]
            or not scale.is_contiguous()
        ):
            return f"{name} must be a contiguous FP32 {list(shape)}"
    if not (w1.is_contiguous() and w2.is_contiguous()):
        return "weights must be contiguous"
    if not hidden_states.is_contiguous():
        return "hidden_states must be contiguous"
    device = hidden_states.device
    if device.type != "cuda":
        return f"hidden_states on {device}"
    # GateUp and Down take raw pointers and run on the hidden_states device.
    buffers = {
        "hidden_states": hidden_states,
        "w1": w1,
        "w2": w2,
        "w1_scale": w1_scale,
        "w2_scale": w2_scale,
        "a1_scale": a1_scale,
        "topk_ids": topk_ids,
    }
    for name, tensor in buffers.items():
        if tensor is not None and tensor.device != device:
            return f"{name} on {tensor.device}, hidden_states on {device}"
    if num_local_tokens is not None and not (
        isinstance(num_local_tokens, torch.Tensor)
        and num_local_tokens.device == device
        and num_local_tokens.dtype == dtypes.i32
    ):
        return "num_local_tokens must be an int32 tensor on the hidden_states device"
    return shape_unsupported_reason(tokens, hidden_dim, inter_dim, topk, experts)


def fused_moe_a8w8_blockscale_gfx942(
    a1,
    a1_scale_t,
    w1,
    w1_scale,
    w2,
    w2_scale,
    sorted_ids,
    sorted_weights,
    sorted_expert_ids,
    num_valid_ids,
    out,
    topk,
    num_rows=None,
    single_store=False,
    activation=ActivationType.Silu,
):
    """out [tokens, H] BF16 = sum over each token's local routes of routing weight * Down(act(gate) * up).

    a1 [tokens, H] FP8 with a1_scale_t [H/128, tokens] FP32; the routes as from
    aiter moe_sorting(block_size=256). single_store=False (atomic): out must
    be zero on entry (moe_sorting clears the output it is handed) and every
    route is added with BF16 atomics. single_store=True counts each token's
    local routes, clears the rows of the tokens without exactly one and has
    the Down store the single-route rows. num_rows: optional device int32
    tensor with the valid token count; with single_store, rows of out at or
    past it are left untouched. activation: a key of ACTIVATIONS.
    """
    tokens = a1.shape[0]
    inter_dim = w2.shape[2]
    blocks = min(
        sorted_expert_ids.numel(), max_sorted_blocks(tokens, topk, w1.shape[0])
    )
    expert_ids = sorted_expert_ids[:blocks]
    capacity = blocks * SORT_BLOCK_M
    a2 = torch.empty((capacity, inter_dim), device=a1.device, dtype=a1.dtype)
    a2_scale_t = torch.empty(
        (inter_dim // 128, capacity), device=a1.device, dtype=torch.float32
    )
    route_counts = None
    if single_store:
        route_counts = torch.empty(tokens, device=a1.device, dtype=torch.int32)
        moe_route_counts(sorted_ids, num_valid_ids, expert_ids, route_counts, topk)
        moe_zero_rows(out, route_counts, num_rows)
    moe_gateup_a8w8_blockscale_gfx942_lds(
        a1,
        w1,
        a1_scale_t,
        w1_scale,
        sorted_ids,
        expert_ids,
        num_valid_ids,
        a2,
        a2_scale_t,
        topk,
        activation=ACTIVATIONS[activation],
    )
    moe_down_a8w8_blockscale_gfx942_lds(
        a2,
        w2,
        a2_scale_t,
        w2_scale,
        sorted_ids,
        sorted_weights,
        expert_ids,
        num_valid_ids,
        out,
        topk,
        zero_out=False,
        single_store=single_store,
        route_counts=route_counts,
    )
    return out


def run_flydsl_moe_fp8_blockscale_gfx942(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weight: torch.Tensor,
    topk_ids: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    a1_scale: torch.Tensor | None = None,
    expert_mask: torch.Tensor | None = None,
    num_local_tokens: torch.Tensor | None = None,
    moe_sorting_dispatch_policy: int = 0,
    config_string: str = "",
    output: torch.Tensor | None = None,
    block_size_m: int | None = None,
    activation: ActivationType = ActivationType.Silu,
) -> torch.Tensor:
    """The whole MoE of one fused_moe call; ``config_string`` "" takes default_config."""
    from aiter.fused_moe import moe_sorting

    reason = call_unsupported_reason(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        a1_scale,
        topk_ids,
        num_local_tokens,
        block_size_m,
        activation,
    )
    if reason is not None:
        raise NotImplementedError(f"gfx942 FlyDSL FP8 block-scale MoE: {reason}")
    tokens, topk = topk_ids.shape
    model_dim = w2.shape[1]
    device = hidden_states.device
    config = Config.from_string(config_string or default_config(tokens))
    if hidden_states.dtype == dtypes.fp8:
        a1 = hidden_states
        # [tokens, H/128] -> [H/128, tokens] with the buffer row count as the stride.
        a1_scale_t = a1_scale.t().contiguous()
    elif num_local_tokens is None:
        # transpose_scale writes the scales as [H/128, tokens].
        a1, a1_scale = get_hip_quant(QuantType.per_1x128)(
            hidden_states, quant_dtype=dtypes.fp8, transpose_scale=True
        )
        a1_scale_t = a1_scale.view(model_dim // 128, tokens)
    else:
        # With num_rows the transposed scales would take the valid row count as
        # their stride; GateUp strides them by the buffer row count.
        a1, a1_scale = get_hip_quant(QuantType.per_1x128)(
            hidden_states, quant_dtype=dtypes.fp8, num_rows=num_local_tokens
        )
        a1_scale_t = a1_scale.t().contiguous()
    # A misaligned output is computed in an aligned buffer and copied back.
    out = (
        output
        # at least 4-Byte alignment for global_atomic_pk_add_bf16
        if output is not None and output.data_ptr() % 4 == 0
        else torch.empty((tokens, model_dim), dtype=dtypes.bf16, device=device)
    )
    single_store = config.out_mode == "single_store"
    num_experts = expert_mask.numel() if expert_mask is not None else w1.shape[0]
    # The sort clears the buffer it is handed: out for atomic, else nothing.
    sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, _ = moe_sorting(
        topk_ids,
        topk_weight,
        num_experts,
        model_dim,
        dtypes.bf16,
        SORT_BLOCK_M,
        expert_mask,
        num_local_tokens,
        moe_sorting_dispatch_policy,
        output=(
            torch.empty((0, 0), dtype=out.dtype, device=device) if single_store else out
        ),
    )
    fused_moe_a8w8_blockscale_gfx942(
        a1,
        a1_scale_t,
        w1,
        w1_scale,
        w2,
        w2_scale,
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        out,
        topk,
        num_rows=num_local_tokens,
        single_store=single_store,
        activation=activation,
    )
    return out if output is None or out is output else output.copy_(out)


def run_flydsl_moe_fp8_blockscale_gfx942_impl(
    request: FusedMoeRequest,
    config_string: str,
) -> torch.Tensor:
    config = Config.from_string(config_string)
    unsupported = None
    if not (
        getattr(request.w1, "is_shuffled", False)
        and getattr(request.w2, "is_shuffled", False)
    ):
        unsupported = "requires preshuffled weights"
    elif request.bias1 is not None or request.bias2 is not None:
        unsupported = "does not support per-expert bias"
    elif request.doweight_stage1:
        unsupported = "does not support doweight_stage1=True"
    elif request.a2_scale is not None:
        unsupported = "does not support a2_scale"
    elif request.hidden_pad or request.intermediate_pad:
        unsupported = "does not support hidden/intermediate padding"
    elif request.gate_mode not in (None, "separated"):
        unsupported = "only supports separated gate weights"
    elif request.activation not in ACTIVATIONS:
        unsupported = f"does not support activation {request.activation}"
    elif request.quant_type != QuantType.per_1x128:
        unsupported = f"does not support {request.quant_type}"
    elif request.dtype not in (None, dtypes.bf16):
        unsupported = f"does not support output dtype {request.dtype}"
    elif request.ksplit not in (0, 1):
        unsupported = "does not support split-K"
    elif request.swiglu_limit not in (None, 0, float("inf")):
        unsupported = "does not support swiglu_limit"
    elif request.q_dtype_a not in (None, dtypes.fp8):
        unsupported = f"does not support activation dtype {request.q_dtype_a}"
    elif request.w1_global_scale is not None or request.w2_global_scale is not None:
        unsupported = "does not support global weight scales"
    if unsupported is not None:
        raise NotImplementedError(f"gfx942 FlyDSL FP8 block-scale MoE {unsupported}")
    return run_flydsl_moe_fp8_blockscale_gfx942(
        request.hidden_states,
        request.w1,
        request.w2,
        request.topk_weight,
        request.topk_ids,
        request.w1_scale,
        request.w2_scale,
        a1_scale=request.a1_scale,
        expert_mask=request.expert_mask,
        num_local_tokens=request.num_local_tokens,
        moe_sorting_dispatch_policy=request.moe_sorting_dispatch_policy,
        config_string=config.to_string(),
        output=request.output,
        block_size_m=request.block_size_m,
        activation=request.activation,
    )
