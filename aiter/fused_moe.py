# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import contextvars
import functools
import math
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, replace

import torch

import aiter

# from aiter import get_torch_quant as get_quant
from aiter import (
    ActivationType,
    QuantType,
    dtypes,
    fused_dynamic_mxfp4_quant_moe_sort,
    fused_dynamic_mxfp8_quant_moe_sort,
    logger,
    mxfp4_moe_sort_fwd,
)
from aiter import get_hip_quant as get_quant
from aiter.aot.flydsl.call_warm_up import (
    MOE_REPLAY,
    ORDINARY_STAGE2,
    nested_frame_needed,
    replayed_entry,
)
from aiter.fhmoe_contract import (  # noqa: F401
    FHMOE_BUFFER_MAX_BYTES,
    fhmoe_reduce_output_nbytes,
)
from aiter.fused_moe_registry import (  # noqa: F401
    BoundFusedMoeImpl,
    FusedMoeImplResolutionError,
    FusedMoeRequest,
    make_fused_moe_impl_kernel_name,
    resolve_fused_moe_impl,
)
from aiter.jit.core import AITER_CONFIGS, AITER_CSRC_DIR, PY, bd_dir, mp_lock
from aiter.jit.utils.chip_info import (  # noqa: F401
    get_cu_num,
    get_gfx,
    get_gfx_runtime,
    gfx_from_cu_num,
)
from aiter.jit.utils.torch_guard import torch_compile_guard

# NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
# Please do not modify this code without coordinating with the moev2 owners
# (@qli88). See aiter/moev2/README.md.
# Besides the moev2 hooks, paths and tuned-table modules, the names below moved from
# here to aiter.moev2 and are re-exported under their old names; the legacy code below
# runs most of them. Changes must keep legacy behavior
# (python tests/moe_dispatch/snapshot.py --check).
from aiter.moev2 import hooks as moev2_hooks
from aiter.moev2 import paths as moev2_paths
from aiter.moev2.dispatch import tuned as moev2_tuned
from aiter.moev2.dispatch.tuned import _ACT_TYPE_DISABLED_KEY
from aiter.moev2.execute.metadata import AsmMoeMode, MOEMetadata
from aiter.moev2.execute.output import (
    _return_output,
    _validate_output_buffer_metadata,
    _validate_output_buffer_no_overlap,
)
from aiter.moev2.policy import (  # noqa: F401
    _SWIGLU_MXFP4_BF16_BOUND,
    _bound_split,
    _normalize_mxfp4_activation_params,
    quant_remap,
    resolve_activation_dtype,
)
from aiter.moev2.reference.torch_moe import (  # noqa: F401
    _clamp_swiglu_gate_up,
    _int4_per_1x32_weight_expert_to_f32,
    _mxfp4_per_1x32_weight_expert_to_f32,
    situv2,
    swiglu,
    torch_moe,
    torch_moe_act,
    torch_moe_stage1,
    torch_moe_stage2,
)
from aiter.moev2.routing.topk import fused_topk  # noqa: F401
from aiter.moev2.segments import sort as moev2_sort
from aiter.moev2.segments.asm import (  # noqa: F401
    _ASM_ACT_TAG,
    _retarget_asm_activation,
    asm_stage1,
    fused_moe_1stage,
)
from aiter.moev2.segments.ck import _require_shuffled_gfx950_fp8, ck_moe_stage1
from aiter.moev2.segments.ck_tile import (  # noqa: F401
    _cktile_gemm1_k_batch,
    _is_cktile_mxfp4_stage2_name,
    cktile_moe_stage1,
    cktile_moe_stage2,
)
from aiter.moev2.segments.defaults import (  # noqa: F401
    BLOCK_SIZE_M,
    default_block_m,
    get_block_size_M,
    get_ksplit,
    use_nt,
)
from aiter.moev2.segments.flydsl import (  # noqa: F401
    _STAGE2_SCRATCH,
    _a16w4_flydsl_row_takes_bias,
    _a16w4_w1_layout_unsupported,
    _can_reroute_mxfp4_to_flydsl,
    _check_reduction_routes,
    _empty_u8,
    _flydsl_mxfp4_layout_is_compatible,
    _flydsl_route_output_nbytes,
    _flydsl_stage1_layout_mismatch,
    _flydsl_stage1_wrapper,
    _flydsl_stage2_wrapper,
    _flydsl_v2_stage2_fp8_route_out,
    _flydsl_v2_stage2_per_slot,
    _flydsl_v2_stage2_wrapper,
    _fp8_gate_up_unsupported,
    _get_flydsl_moe_kernels,
    _get_padding_for_flydsl,
    _is_flydsl_stage2,
    _mxfp4_scale_u8,
    _needs_swiglu_bias_support,
    _normalize_bias_for_kernel,
    _opus_a8w4_stage1_layout_mismatch,
    _opus_stage1_inter_dim_pad,
    _pt_fp8_flydsl_is_default,
    _stage1_inter_dim_pad,
    _stage2_honors_runtime_reduce_override,
    _stage2_runtime_uses_route_reduce,
    _stage2_scratch,
    _stage2_uses_fp8_route_output,
    _validate_flydsl_route_output_nbytes,
    stage2_uses_route_reduce,
)
from aiter.moev2.segments.mxmoe import (  # noqa: F401
    _is_inline_sort_cfg,
    _is_inline_sort_kname,
    _is_mxfp4_inline_sort,
    _make_mxfp4_metadata,
    _mxfp4_a4w4_stage1,
    _mxfp4_a4w4_stage1_fw,
    _mxfp4_a4w4_stage2,
    _mxfp4_a4w4_stage2_fw,
    _mxfp4_inline_sort_unsupported,
    _mxmoe_gemm2_sort_block_m,
    _padded_scale_cols,
    mxmoe_inter_scale_shape,
)
from aiter.moev2.segments.opus import _opus_stage2_fp8_enabled

# Re-exported for existing imports. Tests and benchmarks that override the sort flags or
# helpers must patch aiter.moev2.segments.sort, which every caller below reads (except a
# rebinding of `_moe_sorting_impl` here, see `moe_sorting`).
from aiter.moev2.segments.sort import (  # noqa: F401
    _FUSED_DECODE_SORT_QUANT_MAX_M,
    _FUSED_DECODE_SORT_QUANT_ROUTES,
    _MOE_SORT_BACKEND,
    _USE_CK_MOE_SORTING,
    _USE_FLYDSL_MOE_SORTING,
    AUX_SORT_OPUS,
    _adaptive_moe_sort,
    _adaptive_output_usable,
    _aux_uses_opus,
    _empty_bf16,
    _flydsl_moe_sorting,
    _flydsl_moe_sorting_onewg,
    _fused_decode_sort_quant,
    _fused_decode_sort_quant_fp8,
    _moe_prepare_unsorted_input,
    _moe_sorting_impl,
    _mxfp4_aux_instance_supported,
    fused_decode_fp8_config,
    fused_decode_fp8_inputs,
    fused_decode_fp8_route,
)
from aiter.moev2.shapes import (  # noqa: F401
    _PADDED_M_TIERS,
    _is_row_major_2d,
    get_inter_dim,
    get_padded_M,
    nextPow2,
)
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.types import Stage2ScatterContext
from aiter.ops.flydsl.moe_common import (
    DEFAULT_SITUV2_BETA,
    DEFAULT_SITUV2_LINEAR_BETA,
    GateMode,
    _flydsl_stage2_fp8_enabled,
    _mxfp4_intermediate_enabled,
    get_flydsl_activation_name,
)
from aiter.ops.flydsl.mxfp4_kname import (  # noqa: F401
    _is_mxfp4_kname,
    _parse_mxfp4_g1_kname,
    _parse_mxfp4_g2_kname,
    native_scale_layout_for,
    parse_flydsl_v2_gemm2_kernel,
    parse_g2_kname_any,
)
from aiter.ops.moe_limits import (
    RUNTIME_SILU_LIMIT_QUANT_TYPES,
    activation_clamp,
    normalize_swiglu_limit,
)
from aiter.ops.moe_mxfp4_aux import (  # noqa: F401
    _MissingMxfp4MoeAuxInstances,
    is_mxfp4_moe_scatter_supported,
)
from aiter.ops.opus import moe_stage2_a8w4 as _opus_a8w4
from aiter.ops.opus.moe_stage1_a8w4 import (
    opus_a8w4_stage1_wrapper as _opus_a8w4_stage1_wrapper,
)
from aiter.plugin import route as _route
from aiter.presorted_moe import (  # noqa: F401  register_presorted_moe is public
    aux_sort_capacity,
    bytes_overlap,
    drop_presort_after,
    drop_presort_on_error,
    match_presorted_moe,
    pop_presorted_moe,
    presorted_moe_ignored,
    register_presorted_moe,
)

_SILU_VALUE = int(ActivationType.Silu)

_SORT_IMPL = _moe_sorting_impl


def moe_sorting(*args, **kwargs):
    """`aiter.moev2.segments.sort.moe_sorting`. Code written before the sort moved there
    rebinds `aiter.fused_moe._moe_sorting_impl`; that still takes effect, with a warning,
    for the legacy callers of this function where the sort runs on the host with the Opus
    or CK sort: not inside a v2 call, with AITER_USE_FLYDSL_MOE_SORTING=1, the
    one-workgroup sort or the FLAT ASM layouts (#9070). It is not a supported API."""
    if _moe_sorting_impl is not _SORT_IMPL and not moev2_hooks.on_v2():
        _warn_sort_impl_rebound()
        kwargs["impl"] = _moe_sorting_impl
    return moev2_sort.moe_sorting(*args, **kwargs)


@functools.cache
def _warn_sort_impl_rebound():
    logger.warning(
        "aiter.fused_moe._moe_sorting_impl is rebound. This is not a supported API: it "
        "takes effect only where the legacy MoE path sorts on the host with the Opus or "
        "CK sort (not with AITER_MOEV2, AITER_USE_FLYDSL_MOE_SORTING=1, the one-workgroup "
        "sort or the FLAT ASM layouts) and will be removed when aiter.moev2 replaces "
        "that path. See "
        "https://github.com/ROCm/aiter/issues/9070 for the supported alternative."
    )


def swiglu_limit_tag(swiglu_limit):
    """`_tag` value of tuned fmoe rows that were tuned with this swiglu_limit."""
    swiglu_limit = normalize_swiglu_limit(swiglu_limit)
    return f"swiglu_limit={float(swiglu_limit):g}" if swiglu_limit else ""


FLYDSL_FALLBACK_TAG = "flydsl_fallback"


def flydsl_fallback_tag(tag=""):
    """`_tag` of a tuned row that a FlyDSL row replaced and keeps next to it in
    its table: `flydsl_fallback`, which the runtime's table reads, the AOT
    prebuild and the tuner skip; in a table whose rows carry a tag of their own
    (the swiglu_limit table) that tag and `;flydsl_fallback`, so the replaced
    rows of one limit stay apart from another's."""
    return f"{tag};{FLYDSL_FALLBACK_TAG}" if tag else FLYDSL_FALLBACK_TAG


_MOE_A8W4_BYPASS_QUANT = os.environ.get("AITER_MOE_A8W4_BYPASS_QUANT", "0") == "1"
# Internal benchmark/test hook (not a public switch): set True to force the
# generic sort+quant path so base-vs-head latency can be measured from one
# build. Production leaves this False and selects the fused kernel purely from
# the hardware/shape/dtype/route gate below.
_fused_decode_sort_quant_disabled = False


def _is_fused_decode_sort_quant_enabled(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    global_experts: int,
    block_m: int,
    quant_type: QuantType,
    q_dtype_a: torch.dtype,
    q_dtype_w: torch.dtype,
    activation: ActivationType,
    is_g1u1: bool,
    expert_mask: torch.Tensor | None,
    need_local_topk_ids: bool,
    run_1stage: bool,
    stage1_is_flydsl: bool,
    hidden_pad: int,
    ksplit: int,
) -> bool:
    """Gate the direct-scale HIP route-sort/quant kernel to supported decode.

    The shape bounds mirror the kernel's own contract (``model_dim=4096``,
    ``block_m=32``, ``M`` in ``[1, 128]``, an instantiated ``(E, topk)``
    route). The remaining conditions are integration requirements: they
    describe the stage-1 path whose activation quantization this kernel
    replaces. The fused path is selected automatically whenever every
    condition matches; it falls back to the generic sort + quant otherwise.
    """
    if _fused_decode_sort_quant_disabled:
        return False
    try:
        runtime_is_gfx950 = get_gfx_runtime() == "gfx950"
    except (KeyError, OSError, RuntimeError):
        return False
    tokens = hidden_states.shape[0] if hidden_states.ndim == 2 else 0
    topk = topk_ids.shape[1] if topk_ids.ndim == 2 else 0
    return (
        runtime_is_gfx950
        and hidden_states.dtype == dtypes.bf16
        and 1 <= tokens <= _FUSED_DECODE_SORT_QUANT_MAX_M
        and hidden_states.shape[1] == 4096
        and hidden_states.is_contiguous()
        and topk_ids.dtype == dtypes.i32
        and (global_experts, topk) in _FUSED_DECODE_SORT_QUANT_ROUTES
        and topk_ids.shape[0] == tokens
        and topk_ids.is_contiguous()
        and topk_weights.dtype == dtypes.fp32
        and topk_weights.is_contiguous()
        and block_m == 32
        and quant_type == QuantType.per_1x32
        and q_dtype_a == dtypes.fp4x2
        and q_dtype_w == dtypes.fp4x2
        and activation == ActivationType.Silu
        and is_g1u1
        and expert_mask is None
        and not need_local_topk_ids
        and not run_1stage
        and stage1_is_flydsl
        and hidden_pad == 0
        # ksplit > 1 makes fused_moe_2stages hand stage 1 unquantized BF16
        # activations (the kernel quantizes inline), so prequantizing here
        # would feed the wrong dtype.
        and ksplit <= 1
    )


def _is_fused_decode_sort_quant_fp8_enabled(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    q_dtype_a: torch.dtype,
    q_dtype_w: torch.dtype,
    a1_scale: torch.Tensor | None,
    expert_mask: torch.Tensor | None,
    run_1stage: bool,
    stage1_is_ck: bool,
    hidden_pad: int,
    ksplit: int,
    num_local_tokens: torch.Tensor | None = None,
    dispatch_policy: int = 0,
) -> bool:
    """Gate the fp8 per-1x128 decode sort+quant kernel (one launch for the route
    sort, the moe_buf zeroing and the stage-1 activation quantization of a CK 2-stage
    call) once the call is `per_1x128` and `fused_decode_fp8_route` (route, arch:
    scalars only) holds for it. Selected automatically where every condition matches;
    the call falls back to the generic sort + quant otherwise. The plan part is checked
    before the call's tensors are read."""
    if _fused_decode_sort_quant_disabled:
        return False
    return fused_decode_fp8_config(
        q_dtype_a=q_dtype_a,
        q_dtype_w=q_dtype_w,
        has_a1_scale=a1_scale is not None,
        is_ep=expert_mask is not None,
        run_1stage=run_1stage,
        stage1_is_ck=stage1_is_ck,
        hidden_pad=hidden_pad,
        ksplit=ksplit,
    ) and fused_decode_fp8_inputs(
        hidden_states,
        topk_ids,
        topk_weights,
        num_local_tokens,
        dispatch_policy,
        expert_mask,
    )


# Optional hook for collecting per-stage benchmark callables.
kernel_bench_callable = None


# FLAT 1stage asm kernels ingest raw topk_ids / topk_weights through the
# sorted_* kernarg slots and accumulate via global_atomic_pk_add_bf16, so
# moe_sorting is a pass-through for them. The manifest value is flat=1
# (one token per TG) or flat=2 (EMSORT); either nonzero value takes this path.


def get_topk_valid_mask(
    topk_ids: torch.Tensor,
    expert_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build valid_mask [token_num, topk] for EP mode.

    valid_mask[t, k] = 1 if topk_ids[t, k] points to a local (non-fake) expert,
    else 0. When expert_mask is None (non-EP), returns all-ones.
    """
    if expert_mask is None:
        return torch.ones(topk_ids.shape, dtype=dtypes.i32, device=topk_ids.device)
    return expert_mask[topk_ids]


@replayed_entry(
    "fused_moe",
    tokens=("hidden_states", "topk_weight", "topk_ids"),
    maybe_tokens=("output", "a1_scale", "a2_scale"),
    opaque_when_set=("stage2_scatter",),
    **MOE_REPLAY,
)
@drop_presort_after
def fused_moe(
    hidden_states,
    w1,  # [expert(local_expert:EP), inter_dim*2, dim] N,K
    w2,  # [expert(local_expert:EP), dim, inter_dim]
    topk_weight,
    topk_ids,
    expert_mask: torch.Tensor | None = None,  # EP
    activation=ActivationType.Silu,
    quant_type=QuantType.No,
    doweight_stage1=False,
    # following for quant
    w1_scale: torch.Tensor | None = None,  # [expert(local_expert:EP), inter_dim, 1]
    w2_scale: torch.Tensor | None = None,  # [expert(local_expert:EP), model_dim, 1]
    a1_scale: torch.Tensor | None = None,  # [expert(local_expert:EP), 1, model_dim]
    a2_scale: torch.Tensor | None = None,  # [expert(local_expert:EP), 1, inter_dim]
    # following for tuning
    block_size_M=None,
    num_local_tokens: torch.Tensor | None = None,
    moe_sorting_dispatch_policy=0,
    dtype=None,
    # following for cktile support
    hidden_pad=0,
    intermediate_pad=0,
    bias1=None,
    bias2=None,
    splitk=0,
    swiglu_limit=None,
    beta=None,
    linear_beta=None,
    gate_mode: str | None = GateMode.SEPARATED.value,
    shared_w1: torch.Tensor | None = None,
    shared_w2: torch.Tensor | None = None,
    shared_w1_scale: torch.Tensor | None = None,
    shared_w2_scale: torch.Tensor | None = None,
    shared_expert_id: int = -1,
    stage2_scatter: Stage2ScatterContext | None = None,
    # Optional [M, model_dim] destination for the result, to save the caller a
    # copy. Must be contiguous, match shape/dtype/device and not overlap
    # hidden_states, or the call raises; when given it is what gets returned.
    output: torch.Tensor | None = None,
    quant_type_a: QuantType | None = None,
    quant_dtype_a: torch.dtype | None = None,
    quant_dtype_a2: torch.dtype | None = None,
    # False explicitly selects unclamped shared-expert SiLU semantics.
    clamp_shared: bool = True,
    herd_topk: int = 0,
    herd_routed_scaling_factor: float = 1.0,
    deterministic: bool = False,
    # NVFP4 weights: fp32 1 / weight_global_scale, [E, 2] (gate, up) and [E]
    w1_global_scale: torch.Tensor | None = None,
    w2_global_scale: torch.Tensor | None = None,
    post_gemm2_rms_weight: torch.Tensor | None = None,
    post_gemm2_rms_eps: float = 1e-6,
    post_gemm2_rms_zero_centered: bool = False,
):
    """Run fused MoE, dispatching to FHMoE when shared-expert tensors are present.

    ``deterministic=True`` gives bitwise the same output for a token whatever the
    batch it is in, and from run to run. It has kernels for three weight schemes,
    each on one architecture, and a call it cannot run raises
    ``NotImplementedError`` naming what it does not support. What the caller
    passes differs between the schemes:

    =================  ==========================  ==============================  ==============================
    Caller passes      MXFP4 weights, gfx950       FP8 weights, gfx942             bf16 weights, gfx942
    =================  ==========================  ==============================  ==============================
    ``quant_dtype_a``  required: ``dtypes.fp8``    optional: unset or              unset or ``dtypes.bf16``
                       (MXFP8)                     ``dtypes.fp8``
    ``block_size_M``   unset, or the tile the      unset (any value is refused)    unset (any value is refused)
                       mode runs: 64 up to 2,048
                       tokens, then 128
    Token count        no cap enforced             capped by the shape, see below  capped by buffers, see below
    =================  ==========================  ==============================  ==============================

    MXFP4 weights (``QuantType.per_1x32``, preshuffled gate/up-interleaved) with
    SwiGLU or SiLU, bf16 output, without expert parallelism: the FlyDSL kernels
    with one K structure for every token count, no split-K, and the non-atomic
    reduce epilogue in stage 2 (the top-k partials are summed in a fixed order).
    It changes only the order of the sums. Because the default picks the
    activation dtype by token count, which would make a token's result depend on
    its batch, the caller chooses one activation dtype with ``quant_dtype_a``:
    today ``dtypes.fp8`` (MXFP8, the precision the default uses from 256
    tokens).

    FP8 weights with one scale per 128x128 block (``QuantType.per_128x128`` /
    ``per_1x128``) or per output channel (``QuantType.per_Token``, PTPC),
    preshuffled in ``shuffle_weight``'s 16-row blocks and separated, with SiLU
    or SwiGLU and any ``swiglu_limit``, bf16 input and output, without expert
    parallelism: every token count runs the gfx942 FlyDSL prefill pipeline. Each
    route's result is rounded to bf16 into a row of its own, and a token's top-k
    rows are added in slot order in fp32 and rounded to bf16 once, in place of
    the BF16 atomic adds of the default pipelines. Only the height of the
    pipeline's row blocks (16, 32 or 64 rows) follows the token count; it
    changes how many rows a workgroup computes, not a row's result. The
    activations are FP8 at every token count, so the caller has no activation
    dtype to choose. The PTPC scales are fp32, one per output channel of an
    expert, read by position whatever the shape (``E * 2 * intermediate`` for
    ``w1_scale``, ``E * hidden`` for ``w2_scale``); a buffer of another dtype or
    too short for those reads is refused. A batch the pipeline cannot address is
    refused: the Gate/Up kernel reads its FP8 input (``tokens * hidden`` bytes)
    and writes its output with 32-bit byte offsets, and a launch takes 65536 row
    blocks. At hidden 2048, intermediate 768 and top-k 8 that is 349,524 tokens
    at most (the output); the input is the limit for a hidden size that is large
    against top-k times the intermediate size, e.g. 1,048,575 tokens at hidden
    4096, intermediate 256 and top-k 2.

    bf16 weights (``QuantType.No``) on gfx942, with SwiGLU or SiLU, bf16 output
    and no expert parallelism: the weights are preshuffled with
    ``shuffle_weight``'s default ``(16, 16)`` layout, K not padded, gate/up
    separated, without bias or padding. Hidden and intermediate sizes are
    multiples of 128 and top-k is at most 255. The input is under 2 GiB; the
    per-route output and each expert's ``w1`` are under 4 GiB. The input is on
    the current GPU, with the weights, the routes and ``num_local_tokens``.
    The activations stay bf16 at every token count, so ``quant_dtype_a`` is
    None or ``dtypes.bf16``. With ``num_local_tokens``, one int32 element, the
    rows past the local count are zero. The tile height is chosen per call, so
    ``block_size_M`` must be left unset. ``topk_ids`` and ``topk_weight`` must
    be contiguous. Routes with an expert id outside ``[0, experts)`` are
    dropped. A token's other expert ids must be distinct: a repeated one gives
    that token an undefined result.

    Supplying any shared tensor (or ``shared_expert_id``) requires all four
    shared weight/scale tensors and dispatches through the gfx950 FHMoE path.
    Inputs must satisfy the contracts documented in :mod:`aiter.fhmoe`.

    ``swiglu_limit`` clamps the activation's inputs (the gate from above, the up
    projection on both sides). How it reads depends on the activation:

    * SiLU: a positive finite value clamps at that value; None, 0 and inf do not
      clamp.
    * Swiglu: None and 0 clamp at its default, 7.0 (the GPT-OSS clamp); inf does not
      clamp; any other positive value clamps at that value.
    * Any other activation, and a g1u0 (ungated) call, has no clamp and ignores it.

    A negative or NaN value raises for SiLU and Swiglu.
    ``aiter.ops.moe_limits.activation_clamp`` gives the clamp a call asks for. Until
    aiter.moev2 serves every call, the legacy code does not follow this everywhere:
    its CK and ASM kernels clamp a Swiglu at 7.0 whatever the limit, and it accepts a
    negative Swiglu limit.

    ``clamp_shared`` is an FHMoE model-semantic input. The default ``True``
    applies the configured SiLU clamp to routed and shared experts. ``False``
    changes only the shared expert to unclamped SiLU; routed experts still use
    ``swiglu_limit``. Clamped and unclamped stage-1 kernels have distinct AOT
    cache identities, so deployments changing this setting must rebuild their
    FlyDSL AOT cache.

    ``w1_global_scale`` / ``w2_global_scale`` with fp4x2 weights select the
    gfx950 NVFP4 MoE (:mod:`aiter.ops.moe_nvfp4`): w1 / w2 in the
    ``shuffle_weight(w, (16, 32))`` layout, E4M3 ``w1_scale`` / ``w2_scale`` in
    the ``shuffle_scale_nvfp4_moe`` layout.
    ``post_gemm2_rms_weight`` enables GEMM2 -> per-route RMSNorm ->
    route-weighted reduction on the gfx1250 grouped and MegaMoE paths (bf16
    output only). The norm is input-scaled, ``rms(bf16(x * w))`` with no gain
    after, and only routed rows are normalized.
    ``post_gemm2_rms_zero_centered`` treats the weight as zero-centred, so
    ``w + 1`` is applied.

    """
    if herd_topk and (w1_global_scale is not None or w2_global_scale is not None):
        raise ValueError("herd_topk does not support NVFP4 global scales")
    # NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
    # Please do not modify this code without coordinating with the moev2 owners
    # (@qli88). See aiter/moev2/README.md.
    # Entry "api": an enabled path may run this call on aiter.moev2.
    # aiter.moev2.api.op_call copies how this function calls fused_moe_; mirror
    # changes to those arguments there.
    if not torch.compiler.is_compiling() and moev2_paths.any_active("api"):
        call = dict(locals())
        v2_path = moev2_paths.route_to_v2(call, "api")
        if v2_path is not None:
            out = v2_path.run(call)
            if out is not moev2_paths.DECLINED:
                return out
    has_shared_expert = (
        any(
            tensor is not None
            for tensor in (shared_w1, shared_w2, shared_w1_scale, shared_w2_scale)
        )
        or shared_expert_id != -1
    )
    if not clamp_shared and not has_shared_expert:
        raise ValueError("clamp_shared=False requires FHMoE shared-expert dispatch")
    if has_shared_expert:
        if herd_topk:
            raise ValueError("herd_topk does not support fused shared experts")
        if deterministic:
            raise NotImplementedError(
                "fused_moe(deterministic=True) does not support shared experts"
            )
        routed_mxfp8 = w1 is not None and w1.dtype == dtypes.fp8
        unsupported = []
        if post_gemm2_rms_weight is not None:
            unsupported.append("post_gemm2_rms_weight")
        if stage2_scatter is not None:
            unsupported.append("stage2_scatter")
        if quant_type_a is not None:
            unsupported.append("quant_type_a")
        fhmoe_quant_dtype_a = (
            dtypes.fp8 if GateMode(gate_mode) == GateMode.INTERLEAVE else dtypes.fp4x2
        )
        if quant_dtype_a is not None and quant_dtype_a != fhmoe_quant_dtype_a:
            unsupported.append("quant_dtype_a")
        if quant_dtype_a2 is not None:
            unsupported.append("quant_dtype_a2")
        if w1_global_scale is not None or w2_global_scale is not None:
            unsupported.append("w1_global_scale / w2_global_scale")
        # The MXFP8 path does not consume caller-prequantized activations and
        # requires an explicit preshuffle marker. Preserve the existing DSV4
        # MXFP4 path, which accepts activation scales and trusts its layout.
        if routed_mxfp8 and a1_scale is not None:
            unsupported.append("a1_scale")
        if routed_mxfp8 and a2_scale is not None:
            unsupported.append("a2_scale")
        if unsupported:
            raise NotImplementedError(
                "FHMoE shared-expert dispatch does not support "
                + ", ".join(unsupported)
            )
        weights = (w1, w2, shared_w1, shared_w2)
        if routed_mxfp8 and any(
            weight is not None and not getattr(weight, "is_shuffled", False)
            for weight in weights
        ):
            raise ValueError(
                "FHMoE weights must be AITER-preshuffled and marked "
                "is_shuffled=True; re-run the shuffle after tensor copies"
            )
        from aiter.fhmoe import _fhmoe

        return _fhmoe(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            topk_weight=topk_weight,
            topk_ids=topk_ids,
            expert_mask=expert_mask,
            activation=activation,
            quant_type=quant_type,
            doweight_stage1=doweight_stage1,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            a1_scale=a1_scale,
            a2_scale=a2_scale,
            block_size_M=block_size_M,
            num_local_tokens=num_local_tokens,
            moe_sorting_dispatch_policy=moe_sorting_dispatch_policy,
            dtype=dtype,
            hidden_pad=hidden_pad,
            intermediate_pad=intermediate_pad,
            bias1=bias1,
            bias2=bias2,
            swiglu_limit=swiglu_limit,
            gate_mode=gate_mode,
            shared_w1=shared_w1,
            shared_w2=shared_w2,
            shared_w1_scale=shared_w1_scale,
            shared_w2_scale=shared_w2_scale,
            shared_expert_id=shared_expert_id,
            clamp_shared=clamp_shared,
            output=output,
        )
    if not block_size_M:
        block_size_M = -1
    enable_ep_scatter = stage2_scatter is not None
    scatter_source_map = stage2_scatter.source_token_map if enable_ep_scatter else None
    # GEMM2 and the combine must agree on who applies the route weights.
    if enable_ep_scatter and (post_gemm2_rms_weight is not None) != bool(
        stage2_scatter.post_norm_combine
    ):
        raise ValueError(
            "pass post_gemm2_rms_weight only when the stage2_scatter combine "
            "applies the post-GEMM2 RMSNorm"
        )
    return fused_moe_(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        topk_weight=topk_weight,
        topk_ids=topk_ids,
        expert_mask=expert_mask,
        activation=activation.value,
        quant_type=quant_type.value,
        doweight_stage1=doweight_stage1,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        a1_scale=a1_scale,
        a2_scale=a2_scale,
        block_size_M=block_size_M,
        num_local_tokens=num_local_tokens,
        moe_sorting_dispatch_policy=moe_sorting_dispatch_policy,
        dtype=dtype,
        hidden_pad=hidden_pad,
        intermediate_pad=intermediate_pad,
        bias1=bias1,
        bias2=bias2,
        splitk=splitk,
        swiglu_limit=swiglu_limit,
        beta=beta,
        linear_beta=linear_beta,
        gate_mode=gate_mode,
        ep_arena_handle=stage2_scatter.arena_handle if enable_ep_scatter else 0,
        ep_combine_input_offset=(
            stage2_scatter.combine_input_offset if enable_ep_scatter else 0
        ),
        ep_slot_stride_bytes=(
            stage2_scatter.slot_stride_bytes if enable_ep_scatter else 0
        ),
        ep_max_tokens_per_rank=(
            stage2_scatter.max_tokens_per_rank if enable_ep_scatter else 0
        ),
        ep_world_size=stage2_scatter.world_size if enable_ep_scatter else 0,
        ep_combine_quant=(
            int(stage2_scatter.combine_quant_bits) if enable_ep_scatter else 0
        ),
        ep_source_token_map=scatter_source_map,
        output=output,
        quant_type_a=None if quant_type_a is None else quant_type_a.value,
        quant_dtype_a=quant_dtype_a,
        quant_dtype_a2=quant_dtype_a2,
        post_gemm2_rms_weight=post_gemm2_rms_weight,
        post_gemm2_rms_eps=post_gemm2_rms_eps,
        post_gemm2_rms_zero_centered=post_gemm2_rms_zero_centered,
        herd_topk=herd_topk,
        herd_routed_scaling_factor=herd_routed_scaling_factor,
        deterministic=deterministic,
        w1_global_scale=w1_global_scale,
        w2_global_scale=w2_global_scale,
    )


def _resolve_quant_dtypes(
    M,
    hidden_states,
    w1,
    quant_type,
    activation,
    gate_mode,
    a1_scale,
    dtype,
):
    """Pick the activation/weight quant dtypes for a 2-stage MoE launch.

    Thin wrapper over :func:`resolve_activation_dtype` that also settles the
    output dtype and the remapped quant type. Shared by ``fused_moe_`` and
    ``fused_moe_router`` so both agree on the dtype that sizes the sorted
    buffers and keys the tuned config lookup.

    Returns:
        ``(dtype, quant_type, q_dtype_a, q_dtype_w)`` -- the resolved output
        dtype, the remapped quant type, and the activation/weight quant
        dtypes.
    """
    dtype = hidden_states.dtype if dtype is None else dtype
    assert dtype in [
        dtypes.fp16,
        dtypes.bf16,
    ], f"Fused_moe unsupported out dtype: {dtype}"
    quant_type = quant_remap.get(quant_type, quant_type)
    q_dtype_w = w1.dtype
    q_dtype_a = resolve_activation_dtype(
        quant_type,
        q_dtype_w,
        activation=activation,
        gate_mode=gate_mode,
        M=M,
        hidden_dtype=hidden_states.dtype,
        has_a1_scale=a1_scale is not None,
        gfx=get_gfx_runtime(),
        gate_up_interleave=getattr(w1, "gate_up_interleave", None),
    )
    return dtype, quant_type, q_dtype_a, q_dtype_w


def fused_moe_fake(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,  # [expert(local_expert:EP), inter_dim*2, dim] N,K
    w2: torch.Tensor,  # [expert(local_expert:EP), dim, inter_dim]
    topk_weight: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_mask: torch.Tensor | None = None,  # EP
    activation: int = ActivationType.Silu.value,
    quant_type: int = QuantType.No.value,
    doweight_stage1: bool = False,
    # following for quant
    w1_scale: torch.Tensor | None = None,  # [expert(local_expert:EP), inter_dim, 1]
    w2_scale: torch.Tensor | None = None,  # [expert(local_expert:EP), model_dim, 1]
    a1_scale: torch.Tensor | None = None,  # [expert(local_expert:EP), 1, model_dim]
    a2_scale: torch.Tensor | None = None,  # [expert(local_expert:EP), 1, inter_dim]
    # following for tuning
    block_size_M: int = -1,
    num_local_tokens: torch.Tensor | None = None,
    moe_sorting_dispatch_policy: int = 0,
    dtype: torch.dtype | None = None,
    hidden_pad: int = 0,
    intermediate_pad: int = 0,
    bias1: torch.Tensor | None = None,
    bias2: torch.Tensor | None = None,
    splitk: int = 0,
    swiglu_limit: float | None = None,
    beta: float | None = None,
    linear_beta: float | None = None,
    gate_mode: str = GateMode.SEPARATED.value,
    ep_arena_handle: int = 0,
    ep_combine_input_offset: int = 0,
    ep_slot_stride_bytes: int = 0,
    ep_max_tokens_per_rank: int = 0,
    ep_world_size: int = 0,
    ep_combine_quant: int = 0,
    ep_source_token_map: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    quant_type_a: int | None = None,
    quant_dtype_a: torch.dtype | None = None,
    quant_dtype_a2: torch.dtype | None = None,
    herd_topk: int = 0,
    herd_routed_scaling_factor: float = 1.0,
    deterministic: bool = False,
    w1_global_scale: torch.Tensor | None = None,
    w2_global_scale: torch.Tensor | None = None,
    post_gemm2_rms_weight: torch.Tensor | None = None,
    post_gemm2_rms_eps: float = 1e-6,
    post_gemm2_rms_zero_centered: bool = False,
) -> torch.Tensor:
    device = topk_ids.device
    M, _topk = topk_ids.shape
    dtype = hidden_states.dtype if dtype is None else dtype
    model_dim = w2.shape[1]
    if ep_source_token_map is not None and output is not None:
        raise RuntimeError(
            "output= is incompatible with stage2_scatter: GEMM2 P2P-writes the "
            "route results into the peers' combine buffers and returns an "
            "uninitialized placeholder"
        )
    # Unconditional: the runtime returns `output` on every path, and which kernel
    # writes it depends on env vars and tuned metadata the fake cannot see.
    if output is not None:
        _validate_output_buffer_metadata(
            output, (M, model_dim), dtype, hidden_states.device
        )
        return output
    return torch.empty((M, model_dim), dtype=dtype, device=device)


def fused_moe_g1u1_bf16_small_m_direct(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weight: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    dtype: torch.dtype,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    M = hidden_states.shape[0]
    topk = topk_ids.shape[1]
    model_dim = w2.shape[1]
    inter_dim = w2.shape[2]
    if output is None:
        output = torch.empty((M, model_dim), dtype=dtype, device=hidden_states.device)
    act_workspace = torch.empty(
        (M * topk, inter_dim), dtype=dtype, device=hidden_states.device
    )
    aiter.fmoe_g1u1_bf16_small_m(
        output,
        hidden_states.contiguous(),
        w1.contiguous(),
        w2.contiguous(),
        topk_ids.contiguous(),
        topk_weight.contiguous(),
        act_workspace,
        topk,
        bool(getattr(w1, "is_shuffled", False)),
        bool(getattr(w2, "is_shuffled", False)),
    )
    return output


_BF16_G1U1_SMALL_M_DIRECT_SHUFFLE_LAYOUT = (16, 16)
_BF16_G1U1_SMALL_M_DIRECT_ALLOWED_M = (1, 2, 3, 4, 8, 16)
_BF16_G1U1_SMALL_M_DIRECT_MODEL_DIM = 2048
_BF16_G1U1_SMALL_M_DIRECT_INTER_DIMS = (128, 256)
_BF16_G1U1_SMALL_M_DIRECT_EXPERTS = 256
_BF16_G1U1_SMALL_M_DIRECT_TOPK = 8


def _supports_bf16_g1u1_small_m_direct_shuffle(weight: torch.Tensor) -> bool:
    if not getattr(weight, "is_shuffled", False):
        return True
    return (
        getattr(weight, "aiter_shuffle_layout", None)
        == _BF16_G1U1_SMALL_M_DIRECT_SHUFFLE_LAYOUT
        and not getattr(weight, "gate_up_interleave", False)
        and not getattr(weight, "aiter_shuffle_is_guinterleave", False)
    )


def _can_use_bf16_g1u1_small_m_direct(
    *,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weight: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: ActivationType,
    quant_type: QuantType,
    dtype: torch.dtype,
    doweight_stage1: bool,
    w1_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
    a1_scale: torch.Tensor | None,
    a2_scale: torch.Tensor | None,
    num_local_tokens: torch.Tensor | None,
    moe_sorting_dispatch_policy: int,
    expert_mask: torch.Tensor | None,
    hidden_pad: int,
    intermediate_pad: int,
    bias1: torch.Tensor | None,
    bias2: torch.Tensor | None,
    splitk: int = 0,
    swiglu_limit: float | None = None,
    beta: float | None = None,
    linear_beta: float | None = None,
    gate_mode: str | GateMode | None = GateMode.SEPARATED.value,
    stage2_scatter: Stage2ScatterContext | None = None,
) -> bool:
    M = topk_ids.shape[0]
    topk = topk_ids.shape[1]
    inter_dim = w2.shape[2]
    return (
        get_gfx_runtime() == "gfx1201"
        and quant_type == QuantType.No
        and activation == ActivationType.Silu
        and dtype == dtypes.bf16
        and M in _BF16_G1U1_SMALL_M_DIRECT_ALLOWED_M
        and topk == _BF16_G1U1_SMALL_M_DIRECT_TOPK
        and inter_dim in _BF16_G1U1_SMALL_M_DIRECT_INTER_DIMS
        and hidden_states.shape == (M, _BF16_G1U1_SMALL_M_DIRECT_MODEL_DIM)
        and w1.shape
        == (
            _BF16_G1U1_SMALL_M_DIRECT_EXPERTS,
            2 * inter_dim,
            _BF16_G1U1_SMALL_M_DIRECT_MODEL_DIM,
        )
        and w2.shape
        == (
            _BF16_G1U1_SMALL_M_DIRECT_EXPERTS,
            _BF16_G1U1_SMALL_M_DIRECT_MODEL_DIM,
            inter_dim,
        )
        and topk_weight.shape == topk_ids.shape
        and hidden_states.is_cuda
        and w1.is_cuda
        and w2.is_cuda
        and topk_ids.is_cuda
        and topk_weight.is_cuda
        and w1.device == hidden_states.device
        and w2.device == hidden_states.device
        and topk_ids.device == hidden_states.device
        and topk_weight.device == hidden_states.device
        and hidden_states.dtype == dtypes.bf16
        and w1.dtype == dtypes.bf16
        and w2.dtype == dtypes.bf16
        and topk_ids.dtype == dtypes.i32
        and topk_weight.dtype == dtypes.fp32
        and expert_mask is None
        and stage2_scatter is None
        and not doweight_stage1
        and w1_scale is None
        and w2_scale is None
        and a1_scale is None
        and a2_scale is None
        and num_local_tokens is None
        and moe_sorting_dispatch_policy == 0
        and hidden_pad == 0
        and intermediate_pad == 0
        and bias1 is None
        and bias2 is None
        and splitk in (0, 1)
        and swiglu_limit is None
        and beta is None
        and linear_beta is None
        and gate_mode in (None, GateMode.SEPARATED, GateMode.SEPARATED.value)
        and _supports_bf16_g1u1_small_m_direct_shuffle(w1)
        and _supports_bf16_g1u1_small_m_direct_shuffle(w2)
    )


# Version 2: v1 ended at `deterministic`; v2 adds `w1_global_scale` and
# `w2_global_scale`, which turn fp4x2 weights from MXFP4 into NVFP4. A v1
# provider built for 40 arguments cannot bind 42, and a forwarder that binds
# them would serve an NVFP4 call as MXFP4, so v1 is not superseded.
# Version 3: adds the post_gemm2_rms_* arguments; a v2 provider would skip
# the post-GEMM2 RMSNorm, so v2 is not superseded either.
@torch_compile_guard(gen_fake=fused_moe_fake, direct_eager=True)
# The entry of this op's real execution: under torch.compile it is all of a
# fused_moe call that runs (the public wrapper is traced away), and a caller
# of the op itself has no other. Inside the fused_moe entry it notes nothing.
@replayed_entry(
    "fused_moe_op",
    tokens=("hidden_states", "topk_weight", "topk_ids"),
    maybe_tokens=("output", "a1_scale", "a2_scale"),
    opaque_when_set=("ep_source_token_map",),
    outermost=True,
    **MOE_REPLAY,
)
@_route(op="fused_moe", version=3)
def fused_moe_(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,  # [expert(local_expert:EP), inter_dim*2, dim] N,K
    w2: torch.Tensor,  # [expert(local_expert:EP), dim, inter_dim]
    topk_weight: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_mask: torch.Tensor | None = None,  # EP
    activation: int = ActivationType.Silu.value,
    quant_type: int = QuantType.No.value,
    doweight_stage1: bool = False,
    # following for quant
    w1_scale: torch.Tensor | None = None,  # [expert(local_expert:EP), inter_dim, 1]
    w2_scale: torch.Tensor | None = None,  # [expert(local_expert:EP), model_dim, 1]
    a1_scale: torch.Tensor | None = None,  # [expert(local_expert:EP), 1, model_dim]
    a2_scale: torch.Tensor | None = None,  # [expert(local_expert:EP), 1, inter_dim]
    # following for tuning
    block_size_M: int = -1,
    num_local_tokens: torch.Tensor | None = None,
    moe_sorting_dispatch_policy: int = 0,
    dtype: torch.dtype | None = None,
    hidden_pad: int = 0,
    intermediate_pad: int = 0,
    bias1: torch.Tensor | None = None,
    bias2: torch.Tensor | None = None,
    splitk: int = 0,
    swiglu_limit: float | None = None,
    beta: float | None = None,
    linear_beta: float | None = None,
    gate_mode: str = GateMode.SEPARATED.value,
    ep_arena_handle: int = 0,
    ep_combine_input_offset: int = 0,
    ep_slot_stride_bytes: int = 0,
    ep_max_tokens_per_rank: int = 0,
    ep_world_size: int = 0,
    ep_combine_quant: int = 0,
    ep_source_token_map: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    quant_type_a: int | None = None,
    quant_dtype_a: torch.dtype | None = None,
    quant_dtype_a2: torch.dtype | None = None,
    herd_topk: int = 0,
    herd_routed_scaling_factor: float = 1.0,
    deterministic: bool = False,
    w1_global_scale: torch.Tensor | None = None,
    w2_global_scale: torch.Tensor | None = None,
    post_gemm2_rms_weight: torch.Tensor | None = None,
    post_gemm2_rms_eps: float = 1e-6,
    post_gemm2_rms_zero_centered: bool = False,
) -> torch.Tensor:
    """Route each token to its top-k experts, run both expert projections and
    combine them, weighted by ``topk_weight``.

    Returns a new ``[M, model_dim]`` tensor of ``dtype`` (``hidden_states``'
    dtype when None), ``M = topk_ids.shape[0]``, ``model_dim = w2.shape[1]``.
    Given ``output`` -- contiguous, of exactly that shape, dtype and device, not
    overlapping ``hidden_states`` -- the result is written into it and
    ``output`` itself is returned. Nothing else is written through the
    arguments, except under the stage-2 scatter below.

    This is the layer beneath the public ``fused_moe``, whose signature stays
    as callers know it. That function sends a call with shared experts (any
    ``shared_*``) to FHMoE without coming here, turns ``block_size_M=None``
    into -1 and unpacks ``stage2_scatter`` into the ``ep_*`` fields. What
    arrives here, for a provider:

    * ``activation`` and ``quant_type`` are ints, the ``.value`` of
      ``ActivationType`` and ``QuantType``; so is ``quant_type_a`` when given.
    * ``block_size_M=-1`` leaves the tile to AITER; any other value pins it.
      ``moe_sorting_dispatch_policy`` only schedules AITER's own sort.
    * ``ep_source_token_map`` set is expert parallelism's stage-2 scatter,
      described by the other ``ep_*`` fields (all 0 without it): GEMM2
      P2P-writes the route-weighted rows into the peers' combine buffers, and
      the returned tensor is an uninitialised placeholder that does not hold
      the result. ``output`` is refused with it. A provider that does not do
      that write must decline these calls.
    * The activation dtype is not in the signature. AITER chooses it from the
      weights, ``activation``, ``gate_mode`` and the token count M, and the
      environment moves it: ``AITER_SITUV2_A8W4`` / ``AITER_SITUV2_A4W4``
      (fp8 / fp4 SiTUv2 activations, bf16 otherwise),
      ``AITER_BF16_FP8_MOE_BOUND`` (bf16 below that many tokens, fp8 from it)
      and ``GPTOSS_SWIGLU_MXFP4_BF16_BOUND`` (bf16 below, fp4 from it).
      ``resolve_activation_dtype`` answers it as this op does, and
      ``quant_dtype_a`` overrides it.
    * ``splitk`` is the caller's split-K request; 0 and 1 are no split. AITER
      reads it here only to keep its gfx1201 small-M kernel off split calls,
      and it moves no more than the order of the K sums, so a provider may
      ignore it.
    * ``swiglu_limit`` reads as the public ``fused_moe`` says
      (``aiter.ops.moe_limits.activation_clamp``): for SiLU, None, 0 (vLLM's
      spelling) and inf are no clamp; for Swiglu, None and 0 are the default clamp
      7.0 and inf is no clamp; other activations and g1u0 calls ignore it. A
      provider must apply exactly that clamp or decline the call.
    * ``deterministic=True`` asks for a result bitwise independent of the
      batch and of the run (see the public ``fused_moe``). A provider whose
      reduction order is not fixed must decline it.
    * ``herd_topk`` (gfx1250) says ``topk_ids`` and ``topk_weight`` hold K+1
      HERD candidates per token, scaled by ``herd_routed_scaling_factor``;
      with ``herd_topk=0`` that factor is unused.
    * ``w1_global_scale`` / ``w2_global_scale`` set (fp32 ``[E, 2]`` gate/up
      and ``[E]``, each ``1 / weight_global_scale``) make fp4x2 weights NVFP4:
      E4M3 per-16 block scales in ``w1_scale`` / ``w2_scale``, multiplied by
      the per-expert global scale. Both None is MXFP4 as before. A provider
      without NVFP4 must decline calls that set them.

    A caller may hand the next call on its thread a precomputed sort with
    ``register_presorted_moe``. The registration is consumed below this route,
    on every native call, and the public ``fused_moe`` clears it when the call
    ends, so a call that a provider serves leaves none behind. A provider may
    ignore it. A caller of this layer directly gets no such clean-up.
    """
    # NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
    # Please do not modify this code without coordinating with the moev2 owners
    # (@qli88). See aiter/moev2/README.md.
    # Entry "op": an enabled path may run this call on aiter.moev2 instead of
    # _fused_moe_impl; DECLINED hands it back.
    if moev2_paths.any_active("op"):
        call = dict(locals())
        # The call-cache key reads the legacy globals too.
        with moev2_hooks.legacy_globals(
            kernel_bench_callable, _fused_decode_sort_quant_disabled
        ):
            v2_path = moev2_paths.route_to_v2(call, "op")
            out = moev2_paths.DECLINED if v2_path is None else v2_path.run(call)
        if out is not moev2_paths.DECLINED:
            return out
    stage2_scatter = None
    if ep_source_token_map is not None:
        stage2_scatter = Stage2ScatterContext(
            arena_handle=ep_arena_handle,
            combine_input_offset=ep_combine_input_offset,
            slot_stride_bytes=ep_slot_stride_bytes,
            max_tokens_per_rank=ep_max_tokens_per_rank,
            world_size=ep_world_size,
            source_token_map=ep_source_token_map,
            combine_quant_bits=int(ep_combine_quant),
        )
    # Inside fused_moe or fused_moe_op (or with the warm-up off) the entry
    # wrapper is skipped.
    # getattr: a test may monkeypatch _fused_moe_impl with a plain function.
    impl = (
        _fused_moe_impl
        if nested_frame_needed()
        else getattr(_fused_moe_impl, "__wrapped__", _fused_moe_impl)
    )
    return impl(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        topk_weight=topk_weight,
        topk_ids=topk_ids,
        expert_mask=expert_mask,
        activation=activation,
        quant_type=quant_type,
        doweight_stage1=doweight_stage1,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        a1_scale=a1_scale,
        a2_scale=a2_scale,
        block_size_M=block_size_M,
        num_local_tokens=num_local_tokens,
        moe_sorting_dispatch_policy=moe_sorting_dispatch_policy,
        dtype=dtype,
        hidden_pad=hidden_pad,
        intermediate_pad=intermediate_pad,
        bias1=bias1,
        bias2=bias2,
        splitk=splitk,
        swiglu_limit=swiglu_limit,
        beta=beta,
        linear_beta=linear_beta,
        gate_mode=gate_mode,
        stage2_scatter=stage2_scatter,
        output=output,
        quant_type_a=quant_type_a,
        quant_dtype_a=quant_dtype_a,
        quant_dtype_a2=quant_dtype_a2,
        post_gemm2_rms_weight=post_gemm2_rms_weight,
        post_gemm2_rms_eps=post_gemm2_rms_eps,
        post_gemm2_rms_zero_centered=post_gemm2_rms_zero_centered,
        herd_topk=herd_topk,
        herd_routed_scaling_factor=herd_routed_scaling_factor,
        deterministic=deterministic,
        w1_global_scale=w1_global_scale,
        w2_global_scale=w2_global_scale,
    )


# Tuned rows of the gfx942 FP8 block-scale FlyDSL whole-MoE backend
# (aiter.ops.flydsl.fused_moe_fp8_blockscale_gfx942).
_FLYDSL_BLOCKSCALE_KERNEL_PREFIX = "impl__flydsl_gfx942_fp8_blockscale__"
_FLYDSL_BLOCKSCALE_MODULE = "aiter.ops.flydsl.fused_moe_fp8_blockscale_gfx942"


def _is_flydsl_blockscale_metadata(metadata) -> bool:
    implementation = getattr(metadata.full_impl, "implementation", None)
    return getattr(implementation, "__module__", None) == _FLYDSL_BLOCKSCALE_MODULE


@functools.cache
def _warn_flydsl_blockscale_fallback(reason: str) -> None:
    logger.warning(
        "[fused_moe] the tuned gfx942 FlyDSL FP8 block-scale MoE cannot run this "
        f"call ({reason}); using default heuristics"
    )


# NOTE: aiter.moev2 (under development, not graduated) keeps a copy of this logic: the
# validation and derived values and the get_2stage_cfgs key in
# aiter/moev2/execute/executor.py (prologue) and aiter/moev2/api.py (dispatch_key), the
# rest in its segments (`execute`, `check_call`). Mirror changes there or coordinate
# with the moev2 owners (@qli88), then run the tests/moe_dispatch checks in
# aiter/moev2/README.md.
@replayed_entry(
    "fused_moe_impl",
    tokens=("hidden_states", "topk_weight", "topk_ids"),
    maybe_tokens=("output", "a1_scale", "a2_scale"),
    opaque_when_set=("stage2_scatter",),
    # Its one caller, fused_moe_prepare_stage2, captures stage 2 instead of
    # running it, and the caller runs it later through fused_moe_run_stage2,
    # outside this entry: the replay runs the ordinary stage 2 in its place,
    # which builds the sorting, stage 1 and the default stage 2. The per-slot
    # and replaced-operand stage 2 variants are not warmed up.
    stand_ins=(("_stage2_override", ORDINARY_STAGE2),),
    scaled=(("_config_shape", 0),),  # (topk * M, 1)
    **MOE_REPLAY,
)
def _fused_moe_impl(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weight: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_mask: torch.Tensor | None = None,
    activation: int = ActivationType.Silu.value,
    quant_type: int = QuantType.No.value,
    doweight_stage1: bool = False,
    w1_scale: torch.Tensor | None = None,
    w2_scale: torch.Tensor | None = None,
    a1_scale: torch.Tensor | None = None,
    a2_scale: torch.Tensor | None = None,
    block_size_M: int = -1,
    num_local_tokens: torch.Tensor | None = None,
    moe_sorting_dispatch_policy: int = 0,
    dtype: torch.dtype | None = None,
    hidden_pad: int = 0,
    intermediate_pad: int = 0,
    bias1: torch.Tensor | None = None,
    bias2: torch.Tensor | None = None,
    splitk: int = 0,
    swiglu_limit: float | None = None,
    beta: float | None = None,
    linear_beta: float | None = None,
    gate_mode: str = GateMode.SEPARATED.value,
    stage2_scatter: Stage2ScatterContext | None = None,
    output: torch.Tensor | None = None,
    quant_type_a: int | None = None,
    quant_dtype_a: torch.dtype | None = None,
    quant_dtype_a2: torch.dtype | None = None,
    post_gemm2_rms_weight: torch.Tensor | None = None,
    post_gemm2_rms_eps: float = 1e-6,
    post_gemm2_rms_zero_centered: bool = False,
    herd_topk: int = 0,
    herd_routed_scaling_factor: float = 1.0,
    deterministic: bool = False,
    w1_global_scale: torch.Tensor | None = None,
    w2_global_scale: torch.Tensor | None = None,
    *,
    _q_dtype_a: torch.dtype | None = None,
    _metadata_transform: Callable | None = None,
    _metadata_config_file: str | None = None,
    _stage1_extra_args: dict | None = None,
    _stage2_extra_args: dict | None = None,
    _stage2_override: Callable | None = None,
    _enforce_metadata_block_size: bool = False,
    _config_shape: tuple[int, int] | None = None,
) -> torch.Tensor:
    # Consume a caller's presort first, so every path (including early returns
    # and errors) clears it.
    presorted_aux = pop_presorted_moe()
    # vLLM sends 0.0 for "no limit". Check floats and the raw int first:
    # pybind enum comparisons are much slower than int compares.
    silu_limit = (
        swiglu_limit is not None
        and swiglu_limit != 0
        and swiglu_limit != math.inf
        and (
            activation == _SILU_VALUE
            if type(activation) is int
            else ActivationType(activation) == ActivationType.Silu
        )
    )
    # We do such convert since custom_op schema restriction on block_size_M, and Enum type
    activation = ActivationType(activation)
    quant_type = QuantType(quant_type)
    if silu_limit:
        quant_type, quant_type_a, swiglu_limit = _normalize_moe_dispatch_contract(
            quant_type, activation, swiglu_limit, quant_type_a
        )
    gate_mode = GateMode(gate_mode)
    if quant_type_a is not None and QuantType(quant_type_a) != quant_type:
        raise NotImplementedError(
            f"quant_type_a={QuantType(quant_type_a)!s} != quant_type={quant_type!s}: "
            "mixed activation/weight quant granularity is not supported"
        )
    # 0 means unset too, as in `fused_moe`: some callers (`CommFusedMoeRuntime.run`)
    # come here directly.
    if not block_size_M or block_size_M == -1:
        block_size_M = None
    """user API"""
    M, topk = topk_ids.shape
    herd_candidate_ids, herd_candidate_weights = topk_ids, topk_weight
    if herd_topk:
        # Only the gfx1250 integration passes K+1 candidates to MoE.
        # Other architectures finish HERD in the router and pass K routes.
        if get_gfx() != "gfx1250":
            raise ValueError("herd_topk is supported only on gfx1250")
        if topk != herd_topk + 1 or topk_weight.shape != topk_ids.shape:
            raise ValueError(
                "herd_topk requires K+1 candidate IDs and weights per token"
            )
        if expert_mask is not None or stage2_scatter is not None or doweight_stage1:
            raise ValueError(
                "HERD routing requires unmasked routes and doweight_stage1=False"
            )
        from aiter.ops.flydsl.kernels.moe_herd_route_psum import HERD_ROUTE_BLOCK

        if M > HERD_ROUTE_BLOCK:
            raise ValueError(
                f"herd_topk takes at most {HERD_ROUTE_BLOCK} tokens, got {M}; "
                "AITER_FLYDSL_HERD_MAX_M must not exceed it"
            )
        topk = herd_topk
    config_M, config_topk = (M, topk) if _config_shape is None else _config_shape
    E, model_dim, inter_dim = get_inter_dim(w1.shape, w2.shape)
    if not hidden_states.is_contiguous() and not _is_row_major_2d(hidden_states):
        hidden_states = hidden_states.contiguous()

    assert w1.shape[1] in [
        inter_dim,
        inter_dim * 2,
    ], f"Invalid MoE weight: {w1.shape=} {w2.shape=}"
    isG1U1 = inter_dim != w1.shape[1]
    isShuffled = getattr(w1, "is_shuffled", False) or getattr(w2, "is_shuffled", False)
    # gfx1250: GUGU row-interleave, not 16-row block shuffle.
    if (
        get_gfx() in ("gfx1250", "gfx1250-strict")
        and isG1U1
        and gate_mode != GateMode.INTERLEAVE
    ):
        raise ValueError(
            "gfx1250 fused_moe requires gu_interleave weight layout "
            f"(gate_mode={GateMode.INTERLEAVE.value!r}), got {gate_mode.value!r}"
        )

    global_E = E
    if expert_mask is not None:
        global_E = expert_mask.numel()
    if (w1_global_scale is not None or w2_global_scale is not None) and (
        w1.dtype != dtypes.fp4x2 or gate_mode != GateMode.SEPARATED
    ):
        raise ValueError(
            "w1_global_scale / w2_global_scale (NVFP4 MoE) need fp4x2 weights and"
            f" gate_mode={GateMode.SEPARATED.value!r}, got {w1.dtype} and"
            f" {gate_mode.value!r}"
        )
    dtype, quant_type, q_dtype_a, q_dtype_w = _resolve_quant_dtypes(
        config_M, hidden_states, w1, quant_type, activation, gate_mode, a1_scale, dtype
    )
    if post_gemm2_rms_weight is not None:
        # route weights cannot be applied in stage1 or during scatter before normalization
        # if enabled
        if doweight_stage1:
            raise ValueError(
                "post-GEMM2 RMSNorm requires doweight_stage1=False so route "
                "weights remain after the normalization"
            )
        if post_gemm2_rms_eps <= 0:
            raise ValueError("post_gemm2_rms_eps must be positive")
        if (
            post_gemm2_rms_weight.ndim != 1
            or post_gemm2_rms_weight.numel() != model_dim
        ):
            raise ValueError(
                "post_gemm2_rms_weight must have shape "
                f"({model_dim},), got {tuple(post_gemm2_rms_weight.shape)}"
            )
        if dtype != dtypes.bf16:
            raise TypeError(
                f"post-GEMM2 RMSNorm supports only bfloat16 output, got {dtype}"
            )
        if post_gemm2_rms_weight.dtype != dtype:
            raise TypeError(
                "post_gemm2_rms_weight must match the MoE output dtype "
                f"{dtype}, got {post_gemm2_rms_weight.dtype}"
            )
        if post_gemm2_rms_weight.device != hidden_states.device:
            raise ValueError("post_gemm2_rms_weight must be on the input device")
        if not post_gemm2_rms_weight.is_contiguous():
            raise ValueError("post_gemm2_rms_weight must be contiguous")
    if stage2_scatter is not None and output is not None:
        raise RuntimeError(
            "output= is incompatible with stage2_scatter: GEMM2 P2P-writes the "
            "route results into the peers' combine buffers and returns an "
            "uninitialized placeholder"
        )
    _validate_output_buffer_metadata(
        output, (M, model_dim), dtype, hidden_states.device
    )
    _validate_output_buffer_no_overlap(output, hidden_states)
    if quant_dtype_a is not None:
        q_dtype_a = quant_dtype_a
    elif _q_dtype_a is not None:
        q_dtype_a = _q_dtype_a

    deterministic_bf16 = deterministic and quant_type == QuantType.No
    deterministic_fp8 = (
        deterministic
        and q_dtype_w == dtypes.fp8
        and quant_type in (QuantType.per_1x128, QuantType.per_Token)
    )
    if deterministic_bf16:
        # Unquantized weights keep bf16 activations at every token count.
        _check_deterministic_bf16_supported(
            dtype=dtype,
            input_dtype=hidden_states.dtype,
            input_device=hidden_states.device,
            q_dtype_w=q_dtype_w,
            q_dtype_a=quant_dtype_a,
            q_dtype_a2=quant_dtype_a2,
            activation=activation,
            swiglu_limit=swiglu_limit,
            gate_mode=gate_mode,
            w1=w1,
            w2=w2,
            is_g1u1=isG1U1,
            doweight_stage1=doweight_stage1,
            expert_mask=expert_mask,
            stage2_scatter=stage2_scatter,
            a1_scale=a1_scale,
            a2_scale=a2_scale,
            block_size_M=block_size_M,
            topk_ids=topk_ids,
            topk_weight=topk_weight,
            num_local_tokens=num_local_tokens,
            tokens=M,
            topk=topk,
            model_dim=model_dim,
            inter_dim=inter_dim,
            hidden_pad=hidden_pad,
            intermediate_pad=intermediate_pad,
            has_bias=bias1 is not None or bias2 is not None,
        )
        _check_deterministic_bf16_shapes(
            hidden_states, w1, w2, topk_ids, topk_weight, model_dim, inter_dim
        )
        q_dtype_a = dtypes.bf16
    elif deterministic_fp8:
        # FP8 weights with one scale per 128x128 block or per output channel:
        # the activations are FP8 at every token count, so the caller has no
        # activation dtype to choose (quant_dtype_a may be left unset).
        _check_deterministic_fp8_supported(
            dtype=dtype,
            input_dtype=hidden_states.dtype,
            quant_type=quant_type,
            q_dtype_a=quant_dtype_a,
            q_dtype_a2=quant_dtype_a2,
            activation=activation,
            gate_mode=gate_mode,
            is_shuffled=getattr(w1, "is_shuffled", False)
            and getattr(w2, "is_shuffled", False),
            unreadable_shuffle=_deterministic_fp8_unreadable_shuffle(w1)
            or _deterministic_fp8_unreadable_shuffle(w2),
            is_g1u1=isG1U1,
            doweight_stage1=doweight_stage1,
            expert_mask=expert_mask,
            stage2_scatter=stage2_scatter,
            a1_scale=a1_scale,
            a2_scale=a2_scale,
            block_size_M=block_size_M,
            tokens=M,
            topk=topk,
            experts=E,
            model_dim=model_dim,
            inter_dim=inter_dim,
            hidden_pad=hidden_pad,
            intermediate_pad=intermediate_pad,
            has_bias=bias1 is not None or bias2 is not None,
            staged=_stage2_override is not None,
        )
        if quant_type == QuantType.per_Token:
            _check_deterministic_fp8_channel_scales(
                w1_scale, w2_scale, E, model_dim, inter_dim
            )
        q_dtype_a = dtypes.fp8
    elif deterministic:
        if not (quant_type == QuantType.per_1x32 and q_dtype_w == dtypes.fp4x2):
            # Neither of the weight schemes the mode has kernels for. Raised
            # before the MXFP4 requirements below, which do not apply to it.
            raise NotImplementedError(
                "fused_moe(deterministic=True) does not support: weights "
                f"{quant_type!s} / {q_dtype_w} (supported: FP8 weights with "
                "QuantType.per_1x128 (per_128x128) or QuantType.per_Token on "
                "gfx942; MXFP4 weights, QuantType.per_1x32 with dtypes.fp4x2, "
                "on gfx950)"
            )
        # The default picks the activation dtype by token count (bf16, then fp4
        # or fp8 above a bound), which would make results depend on the batch.
        # The caller fixes one dtype for every token count; it is quantized per
        # 1x32 block within a token's row, so a row's result does not depend on
        # the other rows.
        if quant_dtype_a is None:
            raise ValueError(
                "fused_moe(deterministic=True) needs quant_dtype_a: the activation "
                "dtype for every token count (dtypes.fp8, MXFP8, is supported)"
            )
        q_dtype_a = quant_dtype_a
        _check_deterministic_supported(
            dtype=dtype,
            q_dtype_a=q_dtype_a,
            q_dtype_a2=quant_dtype_a2,
            activation=activation,
            gate_mode=gate_mode,
            gate_up_interleave=getattr(w1, "gate_up_interleave", None),
            # isShuffled is true when either weight is preshuffled; the
            # deterministic kernels need both.
            is_shuffled=getattr(w1, "is_shuffled", False)
            and getattr(w2, "is_shuffled", False),
            is_g1u1=isG1U1,
            doweight_stage1=doweight_stage1,
            expert_mask=expert_mask,
            stage2_scatter=stage2_scatter,
            a1_scale=a1_scale,
            a2_scale=a2_scale,
            block_size_M=block_size_M,
            tokens=M,
            model_dim=model_dim,
            inter_dim=inter_dim,
            hidden_pad=hidden_pad,
            intermediate_pad=intermediate_pad,
            has_bias1=bias1 is not None,
            has_bias2=bias2 is not None,
            weight_bytes=max(
                w1.numel() * w1.element_size(), w2.numel() * w2.element_size()
            ),
        )

    grouped_a8w4_out = None
    from aiter.ops.flydsl.grouped_moe_gfx1250 import grouped_gemm_gfx1250_a8w4

    default_situ_beta, default_situ_linear_beta = (
        (DEFAULT_SITUV2_BETA, DEFAULT_SITUV2_LINEAR_BETA)
        if activation == ActivationType.Situv2
        else (1.0, 1.0)
    )

    # grouped_gemm_gfx1250_a8w4 reads GUGU (gate/up row-interleaved) w1 only,
    # so it is reachable exclusively from GateMode.INTERLEAVE. SEPARATED
    # weights fall through to the generic MoE below.
    if gate_mode == GateMode.INTERLEAVE:
        grouped_a8w4_out = grouped_gemm_gfx1250_a8w4(
            hidden_states,
            w1,
            w2,
            topk_weight,
            topk_ids,
            E=E,
            model_dim=model_dim,
            inter_dim=inter_dim,
            dtype=dtype,
            activation=activation,
            quant_type=quant_type,
            q_dtype_a=q_dtype_a,
            q_dtype_w=q_dtype_w,
            isG1U1=isG1U1,
            doweight_stage1=doweight_stage1,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            # A quantizing EP dispatch puts the caller's e8m0 row here;
            # the gfx1250 path uses it to skip a quant it would redo.
            a1_scale=a1_scale,
            expert_mask=expert_mask,
            hidden_pad=hidden_pad,
            intermediate_pad=intermediate_pad,
            bias1=bias1,
            bias2=bias2,
            swiglu_limit=swiglu_limit,
            num_local_tokens=num_local_tokens,
            situ_beta=default_situ_beta if beta is None else float(beta),
            situ_linear_beta=(
                default_situ_linear_beta if linear_beta is None else float(linear_beta)
            ),
            stage2_scatter=stage2_scatter,
            post_gemm2_rms_weight=post_gemm2_rms_weight,
            post_gemm2_rms_eps=post_gemm2_rms_eps,
            post_gemm2_rms_zero_centered=post_gemm2_rms_zero_centered,
            herd_topk=herd_topk,
            herd_routed_scaling_factor=herd_routed_scaling_factor,
            output=output,
        )

    if grouped_a8w4_out is not None:
        return _return_output(grouped_a8w4_out, output)
    if post_gemm2_rms_weight is not None:
        raise NotImplementedError(
            "post-GEMM2 RMSNorm is currently drafted only for the gfx1250 "
            "grouped FlyDSL MoE path"
        )
    from aiter.ops.flydsl.iod_locality import is_placed

    if is_placed(w1) or is_placed(w2):
        raise ValueError(
            "MoE weights placed by moe_shuffle_weight_scale are readable only by "
            "the gfx1250 grouped MoE path, which this call does not take; load "
            "them with AITER_IOD_PLACE=0 to keep the shuffled layout"
        )
    if herd_topk and get_gfx() == "gfx1250":
        raise ValueError(
            "gfx1250 HERD needs the grouped MoE path (per_1x32 MXFP4 weights, "
            "gate_mode=INTERLEAVE)"
        )

    if _can_use_bf16_g1u1_small_m_direct(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        topk_weight=topk_weight,
        topk_ids=topk_ids,
        activation=activation,
        quant_type=quant_type,
        dtype=dtype,
        doweight_stage1=doweight_stage1,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        a1_scale=a1_scale,
        a2_scale=a2_scale,
        num_local_tokens=num_local_tokens,
        moe_sorting_dispatch_policy=moe_sorting_dispatch_policy,
        expert_mask=expert_mask,
        hidden_pad=hidden_pad,
        intermediate_pad=intermediate_pad,
        bias1=bias1,
        bias2=bias2,
        swiglu_limit=swiglu_limit,
        beta=beta,
        linear_beta=linear_beta,
        gate_mode=gate_mode,
        stage2_scatter=stage2_scatter,
        splitk=splitk,
    ):
        return fused_moe_g1u1_bf16_small_m_direct(
            hidden_states,
            w1,
            w2,
            topk_weight,
            topk_ids,
            dtype=dtype,
            output=output,
        )

    # a16w4-SiTUv2 (bf16 A x MXFP4 W); SiTUv2 gate distinguishes gpt-oss (Swiglu -> cktile).
    _is_a16w4_situv2 = (
        quant_type == QuantType.per_1x32
        and q_dtype_w == dtypes.fp4x2
        and q_dtype_a == dtypes.bf16
        and activation == ActivationType.Situv2
    )
    # Validate the Swiglu shapes that get re-routed onto the a16w4 FlyDSL port
    # against the runtime-only constraints that get_2stage_cfgs cannot see.
    _is_a16w4_swiglu_rerouted = (
        inter_dim % 256 != 0
        and q_dtype_a == dtypes.bf16
        and _can_reroute_mxfp4_to_flydsl(
            model_dim=model_dim,
            inter_dim=inter_dim,
            dtype=dtype,
            q_dtype_a=q_dtype_a,
            q_dtype_w=q_dtype_w,
            q_type=quant_type,
            activation=activation,
            is_shuffled=getattr(w1, "is_shuffled", False)
            and getattr(w2, "is_shuffled", False),
            use_g1u1=isG1U1,
            doweight_stage1=doweight_stage1,
            gate_mode=gate_mode,
            gate_up_interleave=getattr(w1, "gate_up_interleave", None),
        )
    )
    if _is_a16w4_situv2 or _is_a16w4_swiglu_rerouted:
        arch = get_gfx_runtime()
        _a16w4_why = (
            "SiTUv2" if _is_a16w4_situv2 else f"Swiglu with inter_dim={inter_dim}"
        )
        # Swiglu re-route has its own layout check (_flydsl_mxfp4_layout_is_compatible).
        # This one is the SiTUv2 port only: that kernel reads GGUU and ignores gate_mode.
        _layout_why = (
            _a16w4_w1_layout_unsupported(
                activation,
                gate_mode,
                getattr(w1, "gate_up_interleave", None),
                getattr(w1_scale, "gate_up_interleave", None),
            )
            if _is_a16w4_situv2
            else None
        )
        for _bad, _why in (
            (
                arch not in ("gfx942", "gfx950"),
                f"requires the FlyDSL kernel on CDNA gfx942/gfx950 (gfx={arch!r})",
            ),
            # Biased SwiGLU needs separated weights. The largest default
            # tile needs 128 KiB of LDS, more than gfx942 provides.
            (
                (
                    arch != "gfx950"
                    or _is_a16w4_situv2
                    or gate_mode != GateMode.SEPARATED
                )
                and (bias1 is not None or bias2 is not None),
                "per-expert bias",
            ),
            (expert_mask is not None, "expert-parallel masking"),
            (
                not (isShuffled and isG1U1 and not doweight_stage1),
                "non-preshuffled / non-g1u1 weights or doweight_stage1=True",
            ),
            (_layout_why is not None, _layout_why),
        ):
            if _bad:
                raise NotImplementedError(
                    f"a16w4 (bf16 A x MXFP4 W) {_a16w4_why} is not supported: {_why}."
                )

    config_situ_beta, config_situ_linear_beta, _ = _normalize_mxfp4_activation_params(
        activation, beta, linear_beta, swiglu_limit
    )

    def _lookup_metadata(
        disable_inline_sort=False,
        exclude_mxmoe=False,
        resolve=None,
        exclude_flydsl_blockscale=False,
    ):
        return (resolve or get_2stage_cfgs)(
            get_padded_M(config_M),
            model_dim,
            inter_dim,
            E,
            config_topk,
            dtype,
            q_dtype_a,
            q_dtype_w,
            quant_type,
            isG1U1,
            activation,
            doweight_stage1,
            hidden_pad,
            intermediate_pad,
            isShuffled,
            gate_mode,
            is_ep=expert_mask is not None,
            has_stage1_bias=bias1 is not None,
            has_stage2_bias=bias2 is not None,
            situ_beta=config_situ_beta,
            situ_linear_beta=config_situ_linear_beta,
            swiglu_limit=swiglu_limit,
            opus_weights_shuffled=getattr(w1, "is_shuffled", False)
            and getattr(w2, "is_shuffled", False),
            gate_up_interleave=getattr(w1, "gate_up_interleave", None),
            config_file=_metadata_config_file,
            _disable_inline_sort=disable_inline_sort,
            _exclude_mxmoe=exclude_mxmoe,
            _exclude_flydsl_blockscale=exclude_flydsl_blockscale,
            q_dtype_a2=quant_dtype_a2,
            input_dtype=hidden_states.dtype,
            has_stage2_scatter=stage2_scatter is not None,
            has_activation_scales=a1_scale is not None or a2_scale is not None,
            _has_input_activation_scales=a1_scale is not None,
            has_num_local_tokens=num_local_tokens is not None,
            has_global_scale=w1_global_scale is not None or w2_global_scale is not None,
            block_size_M=block_size_M,
        )

    def _resolve_metadata(
        disable_inline_sort=False,
        exclude_mxmoe=False,
        resolve=None,
        exclude_flydsl_blockscale=False,
    ):
        metadata = _lookup_metadata(
            disable_inline_sort, exclude_mxmoe, resolve, exclude_flydsl_blockscale
        )
        if (
            _stage2_override is not None
            and metadata.full_impl is not None
            and resolve is None
        ):
            # A staged call cannot run a whole-MoE row: ask for the two-stage
            # config such a row gives it, if it has one.
            metadata = _lookup_metadata(
                disable_inline_sort,
                exclude_mxmoe,
                _staged_2stage_cfgs,
                exclude_flydsl_blockscale,
            )
        return (
            metadata if _metadata_transform is None else _metadata_transform(metadata)
        )

    if deterministic_bf16:
        metadata = _deterministic_bf16_metadata(
            _deterministic_bf16_block_m(M, topk, E), activation
        )
        if _stage1_extra_args or _stage2_extra_args or _stage2_override is not None:
            # A staged call replaces or extends a stage, which the whole-MoE
            # launch has no place for.
            metadata = replace(metadata, full_impl=None)
    elif deterministic_fp8:
        metadata = _deterministic_fp8_metadata(
            M, model_dim, inter_dim, E, topk, quant_type
        )
    elif deterministic:
        metadata = _deterministic_metadata(
            M, activation, dtype, quant_type, hidden_pad, intermediate_pad
        )
    else:
        metadata = _resolve_metadata(disable_inline_sort=bool(herd_topk))
        reason = ""
        if _is_mxmoe_opus_metadata(metadata):
            reason = _mxmoe_opus_call_unsupported(
                metadata,
                hidden_states,
                w1,
                w2,
                w1_scale,
                w2_scale,
                a1_scale,
                topk_ids,
                block_size_M=block_size_M,
            )
        elif (
            getattr(metadata.stage1, "func", metadata.stage1) is _mxfp4_a4w4_stage1_fw
            and not _is_mxfp4_inline_sort(metadata)
            and block_size_M is not None
            and int(block_size_M) != int(metadata.block_m)
        ):
            reason = f"block_size_M={block_size_M} differs from configured BM={metadata.block_m}"
        if reason:
            logger.warning(
                f"[fused_moe] MXMOE pair is unsupported ({reason}); "
                "using default heuristics"
            )
            metadata = _resolve_metadata(
                disable_inline_sort=bool(herd_topk), exclude_mxmoe=True
            )
            if block_size_M is not None and int(block_size_M) != int(metadata.block_m):
                raise NotImplementedError(
                    f"No fallback backend supports block_size_M={block_size_M}; "
                    f"resolved backend requires block_m={metadata.block_m}"
                )
        if _is_flydsl_blockscale_metadata(metadata):
            # The tuned row covers a token bucket; this call's own sizes and
            # layouts may still be out of the backend's reach.
            from aiter.ops.flydsl.fused_moe_fp8_blockscale_gfx942 import (
                call_unsupported_reason,
            )

            # The copy the launch takes below anyway, so a strided input keeps the row.
            hidden_states = hidden_states.contiguous()
            reason = call_unsupported_reason(
                hidden_states,
                w1,
                w2,
                w1_scale,
                w2_scale,
                a1_scale,
                topk_ids,
                num_local_tokens,
                block_size_M,
                activation,
            )
            if reason is not None:
                _warn_flydsl_blockscale_fallback(reason)
                metadata = _resolve_metadata(
                    disable_inline_sort=bool(herd_topk),
                    exclude_flydsl_blockscale=True,
                )
        if herd_topk and (
            metadata.flat or metadata.output_aux or metadata.full_impl is not None
        ):
            raise ValueError(
                "gfx950 HERD needs a MoE backend using the standard sorted-token layout"
            )

    # A tuned fast row that this invocation cannot run is discarded, not raised
    # on: re-resolve with that family disabled and fall back to legacy.
    use_inline_sort = _is_mxfp4_inline_sort(metadata)
    if use_inline_sort:
        reason = _mxfp4_inline_sort_unsupported(
            metadata,
            hidden_states,
            w1,
            w2,
            w1_scale,
            w2_scale,
            topk_ids,
            gate_mode=gate_mode,
            expert_mask=expert_mask,
            bias1=bias1,
            bias2=bias2,
            a1_scale=a1_scale,
            a2_scale=a2_scale,
            stage2_scatter=stage2_scatter,
            block_size_M=block_size_M,
            hidden_pad=hidden_pad,
            intermediate_pad=intermediate_pad,
        )
        if reason:
            logger.warning(
                f"[fused_moe] inline-sort config is unsupported ({reason}); "
                "using default heuristics"
            )
            metadata = _resolve_metadata(disable_inline_sort=True)
            use_inline_sort = False
    if not use_inline_sort and not hidden_states.is_contiguous():
        hidden_states = hidden_states.contiguous()

    stage2_func = getattr(metadata.stage2, "func", metadata.stage2)
    if (
        q_dtype_w == dtypes.fp4x2
        and inter_dim % 256 != 0
        and stage2_func is cktile_moe_stage2
    ):
        raise NotImplementedError(
            "No safe MXFP4 MoE backend for this shape and layout: CK-Tile "
            f"stage2 mis-indexes scales at inter_dim={inter_dim}, and the "
            "FlyDSL fallback cannot accept this invocation."
        )

    if (
        _enforce_metadata_block_size
        and block_size_M is not None
        and int(block_size_M) != int(metadata.block_m)
    ):
        raise ValueError(
            f"FHMoE block_size_M={block_size_M} does not match the selected "
            f"kernel block size {metadata.block_m}"
        )
    # a16w16 tiles size moe_sorting and both gemms. A caller block_size_M that
    # disagrees used to let stage1 run on the wrong layout; stage2 then raised
    # FlyDSL stage2 sorting layout mismatch. Reject here, same as FHMoE.
    # Not a general FlyDSL rule: some a16w4 names advertise sort_block_m !=
    # tile_m via _sbm. a16w16 has no such suffix, so tile_m is the sort size.
    _a16w16_kn1 = str(
        getattr(metadata.stage1, "keywords", {}).get("kernelName", "") or ""
    )
    if (
        _a16w16_kn1.startswith("flydsl_moe1_abf16_wbf16_")
        and block_size_M is not None
        and int(block_size_M) != int(metadata.block_m)
    ):
        raise ValueError(
            f"a16w16 block_size_M={block_size_M} does not match kernel tile "
            f"{metadata.block_m}; moe_sorting and both gemm tiles share this size"
        )
    if any(getattr(t, "a8w4_gfx942_layout", False) for t in (w1, w1_scale)) and not any(
        k in _a16w16_kn1 for k in ("pertokenMXfp4Fp8_g1u1_novs_situv2", "_g942")
    ):
        raise ValueError(
            "W1 / W1 scale are relaid for the gfx942 a8w4 stage 1 "
            "(a8w4_gfx942_layout), which only the gfx942 1-stage asm kernel reads, "
            f"but stage 1 is {_a16w16_kn1 or metadata.stage1}; "
            "is AITER_SITUV2_A8W4=1 set?"
        )
    block_size_M = metadata.block_m if block_size_M is None else block_size_M
    if _stage2_override is not None and (
        metadata.run_1stage or metadata.full_impl is not None
    ):
        raise RuntimeError("_stage2_override requires a two-stage MoE config")
    if presorted_aux and not metadata.output_aux:
        presorted_moe_ignored("the selected MoE pipeline takes no BM=16 aux sort")
    asm_mode = AsmMoeMode(metadata.flat)
    if metadata.full_impl is not None:
        if M == 0:
            # No tokens (an idle data-parallel rank's dummy step): the lookup
            # rounds 0 up to the 1-token row, whose whole-graph kernels plan
            # for at least one token, so answer here as fused_moe_2stages does.
            return _return_output(
                torch.empty((0, model_dim), dtype=dtype, device=hidden_states.device),
                output,
            )
        request = FusedMoeRequest(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            topk_weight=topk_weight,
            topk_ids=topk_ids,
            expert_mask=expert_mask,
            activation=activation,
            quant_type=quant_type,
            doweight_stage1=doweight_stage1,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            a1_scale=a1_scale,
            a2_scale=a2_scale,
            block_size_m=(int(block_size_M) if block_size_M is not None else None),
            ksplit=metadata.ksplit,
            num_local_tokens=num_local_tokens,
            moe_sorting_dispatch_policy=moe_sorting_dispatch_policy,
            dtype=dtype,
            hidden_pad=hidden_pad,
            intermediate_pad=intermediate_pad,
            bias1=bias1,
            bias2=bias2,
            swiglu_limit=swiglu_limit,
            beta=beta,
            linear_beta=linear_beta,
            gate_mode=gate_mode,
            q_dtype_a=q_dtype_a,
            q_dtype_w=q_dtype_w,
            w1_global_scale=w1_global_scale,
            w2_global_scale=w2_global_scale,
            output=output,
        )
        full_call = functools.partial(metadata.full_impl, request)
        # NOTE: aiter.moev2 is under active development (MoE v2 migration, not
        # graduated). Please do not modify this code without coordinating with the moev2
        # owners (@qli88). See aiter/moev2/README.md.
        # The parity harness (tests/moe_dispatch) compares this launch with v2's.
        if kernel_bench_callable is not None:
            kernel_bench_callable.append(("whole_graph", full_call))
        full_output = full_call()
        return _return_output(full_output, output)

    # Ensure block_size_M is int (metadata.block_m from CSV may be float)
    if block_size_M is not None:
        block_size_M = int(block_size_M)
    stage1_func = getattr(metadata.stage1, "func", metadata.stage1)
    need_bias_support = _needs_swiglu_bias_support(dtype, quant_type)
    need_local_topk_ids = (
        not metadata.run_1stage
        and need_bias_support
        and metadata.has_bias
        and metadata.ksplit > 1
        and stage1_func in (_flydsl_stage1_wrapper, cktile_moe_stage1)
        and expert_mask is not None
    )
    assert asm_mode.requires_host_sort or get_gfx() in (
        "gfx942",
        "gfx950",
    ), f"FLAT fmoe asm kernels are gfx942/gfx950-only; refusing to launch on {get_gfx()}. "

    sort_m_indices = None
    sort_reverse_sorted = None
    runtime_stage2_reduce = _stage2_runtime_uses_route_reduce(
        metadata.stage2,
        M,
        model_dim,
    )
    uses_common_route_reduce = (
        _is_flydsl_stage2(metadata.stage2) and runtime_stage2_reduce
    )
    if uses_common_route_reduce:
        output_element_size = torch.empty((), dtype=dtype).element_size()
        _validate_flydsl_route_output_nbytes(
            _flydsl_route_output_nbytes(
                metadata.stage2,
                M,
                topk,
                model_dim,
                output_element_size,
            )
        )
    prequantized_a1 = None
    prequantized_a1_scale = None
    # The a4w4 aux-sort families already fuse activation quantization into GEMM1,
    # so the fused sort+quant kernel has nothing left to save there.
    fused_sort_quant = not metadata.output_aux and _is_fused_decode_sort_quant_enabled(
        hidden_states,
        topk_ids,
        topk_weight,
        global_experts=global_E,
        block_m=block_size_M,
        quant_type=quant_type,
        q_dtype_a=q_dtype_a,
        q_dtype_w=q_dtype_w,
        activation=activation,
        is_g1u1=isG1U1,
        expert_mask=expert_mask,
        need_local_topk_ids=need_local_topk_ids,
        run_1stage=metadata.run_1stage,
        stage1_is_flydsl=stage1_func is _flydsl_stage1_wrapper,
        hidden_pad=hidden_pad,
        ksplit=metadata.ksplit,
    )
    fused_sort_quant = fused_sort_quant and not herd_topk
    # Quant type inline, then route and arch, positionally: a call of another format
    # pays one comparison; one of another shape or arch builds no kwargs and reads no
    # tensor for this gate.
    fused_sort_quant_fp8 = (
        quant_type == QuantType.per_1x128
        and fused_decode_fp8_route(global_E, topk, model_dim, block_size_M, None, M)
        and not fused_sort_quant
        and not herd_topk
        and not metadata.output_aux
        and _is_fused_decode_sort_quant_fp8_enabled(
            hidden_states,
            topk_ids,
            topk_weight,
            q_dtype_a=q_dtype_a,
            q_dtype_w=q_dtype_w,
            a1_scale=a1_scale,
            expert_mask=expert_mask,
            run_1stage=metadata.run_1stage,
            stage1_is_ck=stage1_func is ck_moe_stage1,
            hidden_pad=hidden_pad,
            ksplit=metadata.ksplit,
            num_local_tokens=num_local_tokens,
            dispatch_policy=moe_sorting_dispatch_policy,
        )
    )
    # compact-scale variant not ported (its stage-1 change targets the
    # refactored mixed_moe_gemm_2stage_common); keep the fused sort+quant on
    # the expanded-scale path only.
    fused_compact_scale = False
    if herd_topk:
        (
            sorted_ids,
            sorted_weights,
            sorted_expert_ids,
            num_valid_ids,
            moe_buf,
            topk_ids,
            topk_weight,
        ) = moev2_sort._flydsl_moe_sorting(
            herd_candidate_ids,
            herd_candidate_weights,
            global_E,
            model_dim,
            dtype,
            block_size_M,
            None,
            None,
            accumulate=not runtime_stage2_reduce,
            output=output,
            herd_topk=herd_topk,
            herd_routed_scaling_factor=herd_routed_scaling_factor,
        )
        local_topk_ids = None
    elif metadata.output_aux:
        _stage2_kwargs = metadata.stage2.keywords
        _kn2 = _stage2_kwargs.get("kernelName2") or _stage2_kwargs.get("kernelName", "")
        _is_opus = _is_mxmoe_opus_metadata(metadata)
        _g2 = None if _is_opus else parse_g2_kname_any(_kn2)
        if expert_mask is not None and (_is_opus or not _g2["v2"]):
            raise NotImplementedError(
                f"MXMOE GEMM2 {_kn2!r} does not support expert-parallel; "
                "use a flydsl_moe2_layout_ GEMM2."
            )
        _atomic = (
            not stage2_uses_route_reduce(metadata.stage2) if _is_opus else _g2["atomic"]
        )
        # The presort layout has to match both the selected kernels' tile size
        # and the block size the stages are given, which a caller's
        # block_size_M can override.
        presorted = match_presorted_moe(
            presorted_aux,
            topk_ids,
            topk_weight,
            block_m=metadata.block_m,
            num_experts=global_E,
            topk=topk,
            stage_block_m=block_size_M,
            expert_mask=expert_mask,
            num_local_tokens=num_local_tokens,
            output=output,
        )
        if presorted is not None:
            sorted_ids = presorted["sorted_token_ids"]
            sorted_weights = presorted["sorted_weights"]
            sorted_expert_ids = presorted["sorted_expert_ids"]
            num_valid_ids = presorted["num_valid_ids"]
            sort_m_indices = presorted["m_indices"]
            sort_reverse_sorted = presorted["reverse_sorted"]
            if _atomic and not runtime_stage2_reduce:
                # Atomic GEMM2 accumulates with 4-byte atomics and faults on an
                # output at an odd bf16 element, so such an output gets a fresh
                # moe_buf and _return_output copies back.
                in_place = output is not None and output.data_ptr() % 4 == 0
                moe_buf = (
                    output
                    if in_place
                    else torch.empty(
                        (M, model_dim), dtype=dtype, device=topk_ids.device
                    )
                )
                # Atomic GEMM2 needs a zeroed destination; skip the zeroing only
                # if the caller zeroed this exact output. A buffer allocated here
                # can reuse a freed block at the same address, so always zero it.
                if not (
                    in_place
                    and presorted.get("moe_buf_zeroed")
                    and int(presorted.get("moe_buf_ptr", 0)) == output.data_ptr()
                ):
                    moe_buf.zero_()
            else:
                moe_buf = torch.empty((0, 0), dtype=dtype, device=topk_ids.device)
            local_topk_ids = None
        elif (
            stage1_func is _mxfp4_a4w4_stage1_fw
            and _parse_mxfp4_g1_kname(metadata.stage1.keywords["kernelName1"])[
                "unsorted"
            ]
            # Both GEMM grids are sized for at most one block per expert.
            and M * topk <= global_E
            and _atomic
            and not _is_opus
            and not runtime_stage2_reduce
            and expert_mask is None
            and num_local_tokens is None
            and topk_ids.dtype == dtypes.i32
            and topk_weight.dtype == dtypes.fp32
            and topk_ids.is_contiguous()
            and topk_weight.is_contiguous()
        ):
            # No sort launch: GEMM1 takes the routes unsorted, one block per
            # route, and writes the sort outputs and the zeroed moe_buf.
            sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, moe_buf = (
                moev2_sort.unsorted_routes(topk_ids, model_dim, dtype, output)
            )
            sort_m_indices = sorted_ids  # not read; non-None hands GEMM1 moe_buf
            _stage1_extra_args = {
                **(_stage1_extra_args or {}),
                "topk_weights": topk_weight,
                "sorted_weights_out": sorted_weights,
            }
            local_topk_ids = None
        else:
            # BM16's adaptive sort already emits routes and zeroes the output
            # without quantizing. Keep the Opus crossover for the configured aux
            # pipeline.
            sorting_ret = moe_sorting(
                topk_ids,
                topk_weight,
                global_E,
                model_dim,
                dtype,
                block_size_M,
                expert_mask,
                num_local_tokens,
                return_local_topk_ids=need_local_topk_ids,
                accumulate=_atomic and not runtime_stage2_reduce,
                output_aux=metadata.output_aux,
                output=output,
            )
            (
                sorted_ids,
                sorted_weights,
                sorted_expert_ids,
                num_valid_ids,
                moe_buf,
                sort_m_indices,
                sort_reverse_sorted,
            ) = sorting_ret[:7]
            local_topk_ids = sorting_ret[7] if need_local_topk_ids else None
    elif fused_sort_quant:
        (
            sorted_ids,
            sorted_weights,
            sorted_expert_ids,
            num_valid_ids,
            moe_buf,
            prequantized_a1,
            prequantized_a1_scale,
        ) = _fused_decode_sort_quant(
            hidden_states,
            topk_ids,
            topk_weight,
            model_dim=model_dim,
            global_experts=global_E,
            block_m=block_size_M,
            moebuf_dtype=dtype,
            accumulate=not runtime_stage2_reduce,
            compact_scale=fused_compact_scale,
            num_local_tokens=num_local_tokens,
        )
        local_topk_ids = None
    elif fused_sort_quant_fp8:
        (
            sorted_ids,
            sorted_weights,
            sorted_expert_ids,
            num_valid_ids,
            moe_buf,
            prequantized_a1,
            prequantized_a1_scale,
        ) = _fused_decode_sort_quant_fp8(
            hidden_states,
            topk_ids,
            topk_weight,
            model_dim=model_dim,
            global_experts=global_E,
            block_m=block_size_M,
            moebuf_dtype=dtype,
            accumulate=not runtime_stage2_reduce,
            num_local_tokens=num_local_tokens,
            output=output,
            expert_mask=expert_mask,
        )
        local_topk_ids = None
    else:
        sort_output = output if asm_mode.requires_host_sort else None
        scratch = None
        if (
            runtime_stage2_reduce
            and _stage2_override is None
            and (
                (q_dtype_a in (dtypes.fp4x2, dtypes.fp8) and w1.dtype == dtypes.fp4x2)
                or (
                    quant_type == QuantType.per_Token
                    and q_dtype_a == w1.dtype == dtypes.fp8
                    # Avoid allocating scratch for potential fused reductions.
                    # If fusion declines, the launcher checks the route IDs.
                    and (M > 2 or inter_dim > 512)
                )
            )
        ):
            scratch = moev2_sort.fp4_sort_scratch(
                metadata.stage2, topk_ids, model_dim, dtype, num_local_tokens
            )
        if asm_mode is AsmMoeMode.POST_REDUCE:
            # The reducer overwrites the final output, including masked rows.
            # An empty buffer also suppresses the sort's EP zero-fill.
            sort_output = torch.empty((0, 0), dtype=dtype, device=topk_ids.device)
        sorting_ret = moe_sorting(
            topk_ids,
            topk_weight,
            global_E,
            model_dim,
            dtype,
            block_size_M,
            expert_mask,
            num_local_tokens,
            moe_sorting_dispatch_policy,
            return_local_topk_ids=need_local_topk_ids,
            accumulate=(not runtime_stage2_reduce or scratch is not None)
            and asm_mode is not AsmMoeMode.POST_REDUCE,
            flat=asm_mode,
            output=scratch if scratch is not None else sort_output,
        )
        if need_local_topk_ids:
            (
                sorted_ids,
                sorted_weights,
                sorted_expert_ids,
                num_valid_ids,
                moe_buf,
                local_topk_ids,
            ) = sorting_ret
        else:
            sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, moe_buf = (
                sorting_ret
            )
            local_topk_ids = None
        if scratch is not None:
            _stage2_extra_args = {
                **(_stage2_extra_args or {}),
                "zeroed_routes": scratch,
            }
        if asm_mode is AsmMoeMode.POST_REDUCE or scratch is not None:
            moe_buf = (
                output
                if output is not None
                else torch.empty((M, model_dim), dtype=dtype, device=topk_ids.device)
            )
    _opus_a8w4.check_route_bucket_metadata(metadata, sorted_expert_ids, logger)

    if metadata.run_1stage:
        if silu_limit and normalize_swiglu_limit(swiglu_limit) is not None:
            raise NotImplementedError(
                f"1-stage MoE cannot apply swiglu_limit={swiglu_limit!r}; "
                "the selected kernel has no clamp."
            )
        _stage1_call = functools.partial(
            metadata.stage1,
            hidden_states,
            w1,
            w2,
            topk,
            sorted_ids,
            sorted_weights,
            sorted_expert_ids,
            num_valid_ids,
            moe_buf,
            isG1U1,
            block_size_M,
            q_dtype_a=q_dtype_a,
            q_dtype_w=q_dtype_w,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            a1_scale=a1_scale,
            a2_scale=a2_scale,
            num_local_tokens=num_local_tokens,
            M=M,
            device=topk_ids.device,
            doweight_stage1=doweight_stage1,
            expert_mask=expert_mask,
        )
        if kernel_bench_callable is not None:
            kernel_bench_callable.append(("stage1", _stage1_call))
        return _return_output(_stage1_call(), output)
    else:
        ret = fused_moe_2stages(
            hidden_states,
            w1,
            w2,
            topk,
            sorted_ids,
            sorted_weights,
            sorted_expert_ids,
            num_valid_ids,
            moe_buf,
            isG1U1,
            block_size_M,
            activation=activation,
            quant_type=quant_type,
            doweight_stage1=doweight_stage1,
            q_dtype_a=q_dtype_a,
            q_dtype_w=q_dtype_w,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            a1_scale=a1_scale,
            a2_scale=a2_scale,
            num_local_tokens=num_local_tokens,
            # following for cktile support
            hidden_pad=hidden_pad,
            intermediate_pad=intermediate_pad,
            bias1=bias1,
            bias2=bias2,
            topk_ids=local_topk_ids if local_topk_ids is not None else topk_ids,
            topk_weights=topk_weight,
            # only for flydsl dsv4
            swiglu_limit=swiglu_limit,
            beta=beta,
            linear_beta=linear_beta,
            gate_mode=gate_mode,
            expert_mask=expert_mask,
            m_indices=sort_m_indices,
            reverse_sorted=sort_reverse_sorted,
            # Reuse the capability-validated row selected above. Re-looking it
            # up inside fused_moe_2stages could resurrect a tuned row that was
            # deliberately discarded before sorting.
            _metadata_transform=lambda _: metadata,
            _metadata_config_file=_metadata_config_file,
            _stage1_extra_args=_stage1_extra_args,
            _stage2_extra_args=_stage2_extra_args,
            deterministic=deterministic,
            output=output,
            _stage2_override=_stage2_override,
            routing_num_experts=global_E,
            prequantized_a1=prequantized_a1,
            prequantized_a1_scale=prequantized_a1_scale,
        )
        return _return_output(ret, output)


# Token count above which routing is not fused. Fusing wins at decode shapes,
# where the four-kernel preamble is a large part of MoE latency; above that the
# GEMMs dominate. Also bounds LDS: the entry TORCH_CHECKs a layout growing as
# ~16 * M * (topk + n_shared); the worst supported corner breaches gfx950's
# 160 KB at M=154, so raising this past ~153 needs that check mirrored here.
FUSED_MOE_ROUTER_MAX_TOKENS = 128

# Mirror csrc/kernels/fused_moe_router.cu. Phase 1 selects within one wave and the
# shared rows take the lanes just past topk, so both must fit kWaveSize. The
# pair scan gives each of BlockSize threads two expert slots.
FUSED_MOE_ROUTER_MAX_TOPK = 64  # kWaveSize
FUSED_MOE_ROUTER_MAX_EXPERTS = 512  # 2 * BlockSize


def _cfg_topk(topk: int, n_shared: int, expert_mask: torch.Tensor | None) -> int:
    """Tuned-config topk key: the width the unfused path would look up.

    The unfused path keys the lookup on the `topk_ids` width the caller
    allocates: routed plus shared slots, plus one sentinel slot under EP with
    shared fusion.
    """
    return topk + n_shared + int(expert_mask is not None and n_shared > 0)


def _fused_moe_router_buffers(
    M: int,
    topk_total: int,
    E_tot: int,
    block_size_M: int,
    model_dim: int,
    group_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    """Output buffers of ``fused_moe_router_impl``, in its argument order.

    The sorted map is sized as _moe_sorting_impl does, but over the full slot
    count: every emitted id (shared and sentinel included) gets its own padded
    block. The row count is whole blocks because stage1 walks block_size_M rows
    per sorted_expert_ids entry, while the kernel's tail fill stops at
    sorted_ids.numel().
    """
    max_num_tokens_padded = M * topk_total + E_tot * block_size_M - topk_total
    max_num_m_blocks = (max_num_tokens_padded + block_size_M - 1) // block_size_M
    max_num_tokens_padded = max_num_m_blocks * block_size_M
    topk_ids = torch.empty((M, topk_total), dtype=dtypes.i32, device=device)
    topk_weights = torch.empty((M, topk_total), dtype=dtypes.fp32, device=device)
    sorted_ids = torch.empty(max_num_tokens_padded, dtype=dtypes.i32, device=device)
    sorted_weights = torch.empty(
        max_num_tokens_padded, dtype=dtypes.fp32, device=device
    )
    sorted_expert_ids = torch.empty(max_num_m_blocks, dtype=dtypes.i32, device=device)
    num_valid_ids = torch.empty(2, dtype=dtypes.i32, device=device)
    # Quantized stage1 input, sized as fused_dynamic_mx_quant_moe_sort does.
    scaleN_pad = ((model_dim // group_size) + 7) // 8 * 8
    a1 = torch.empty(M, model_dim // 2, dtype=dtypes.fp4x2, device=device)
    a1_scale_sorted = torch.empty(
        (max_num_tokens_padded + 31) // 32 * 32,
        scaleN_pad,
        dtype=dtypes.fp8_e8m0,
        device=device,
    )
    return (
        topk_ids,
        topk_weights,
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        a1,
        a1_scale_sorted,
    )


def fused_moe_router_arch_supported() -> bool:
    """Whether this GPU can run :func:`fused_moe_router` at all.

    Split out of :func:`fused_moe_router_supported` so callers can check it
    before any tensor exists, e.g. when choosing a backend at startup.

    Widening this list needs the LDS note on FUSED_MOE_ROUTER_MAX_TOKENS
    re-checked: it assumes gfx950's 160 KB.
    """
    return get_gfx_runtime() == "gfx950"


def _fused_moe_router_tuned_cfg_supported(
    metadata: "MOEMetadata", is_shuffled: bool
) -> bool:
    """Whether the tuned stage1/stage2 can take the router's prequantized A.

    ``fused_moe_router`` passes ``_metadata`` and ``prequantized_a1``, which bypasses
    ``fused_moe_2stages``' own A-preparation, so admit only stage1 kernels that
    consume sorted MXFP4 A with the swizzled e8m0 scale layout: no 1-stage or
    FLAT path, no output_aux sort (needs m_indices / reverse_sorted), no
    inline-quant a4w4 GEMM1 (block_m 16 reads bf16 A), and no shuffled ksplit
    path (stock feeds it bf16 A).
    """
    stage1 = getattr(metadata.stage1, "func", metadata.stage1)
    return (
        not metadata.run_1stage
        and not metadata.flat
        and not metadata.output_aux
        and metadata.prequant
        and not (metadata.ksplit > 1 and is_shuffled)
        and not (stage1 is _mxfp4_a4w4_stage1_fw and int(metadata.block_m) == 16)
    )


def fused_moe_router_config_supported(
    hidden_dim: int,
    hidden_dtype: torch.dtype,
    w1_dtype: torch.dtype,
    quant_type: int = QuantType.No.value,
    activation: int = ActivationType.Silu.value,
    gate_mode: str = GateMode.SEPARATED.value,
    num_fused_shared_experts: int = 0,
) -> bool:
    """Whether the shapes and dtypes of a config are fusable.

    Takes scalars, not tensors, so it can be answered before the first
    forward. Leaves out the per-call limits (token count, expert grouping),
    which only :func:`fused_moe_router_supported` can check.
    """
    return (
        fused_moe_router_arch_supported()
        and QuantType(quant_type) == QuantType.per_1x32
        and ActivationType(activation) == ActivationType.Silu
        and GateMode(gate_mode) == GateMode.SEPARATED
        and w1_dtype == dtypes.fp4x2
        and hidden_dtype == dtypes.bf16
        and hidden_dim == 4096
        # Phase 1 parks the shared rows on the lanes just past topk, within
        # the one wave top-k selects in.
        and 0 <= num_fused_shared_experts <= 1
    )


def fused_moe_router_supported(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk: int,
    quant_type: int = QuantType.No.value,
    activation: int = ActivationType.Silu.value,
    num_expert_group: int = 1,
    topk_group: int = 1,
    gate_mode: str = GateMode.SEPARATED.value,
    doweight_stage1: bool = False,
    hidden_pad: int = 0,
    intermediate_pad: int = 0,
    a1_scale: torch.Tensor | None = None,
    dtype: torch.dtype | None = None,
    expert_mask: torch.Tensor | None = None,
    num_fused_shared_experts: int = 0,
    global_num_experts: int | None = None,
    swiglu_limit: float | None = None,
) -> bool:
    """Whether :func:`fused_moe_router` can serve this call.

    Callers should check this and fall back to ``fused_moe_`` otherwise;
    ``fused_moe_router`` asserts rather than silently mis-routing. It adds the
    token cap, the expert-group limit and the tuned-config check on top of
    :func:`fused_moe_router_config_supported`, so it depends on the actual
    call and has to be re-checked on every forward.

    Args:
        global_num_experts: the gating width. Pass it with `expert_mask`; if
            omitted, it is derived assuming the mask holds
            global_expert + num_fused_shared_experts + 1 entries.
        swiglu_limit: the caller's SiLU clamp; any clamp declines.
    """
    # global_E is the gating row stride. The shape fallbacks below are exact
    # only while num_redundant_experts == 0. The mask spans every emitted id --
    # routed, then shared, then the sentinel, which callers allocate whether or
    # not shared fusion is on -- so drop those. No mask means no EP, and w1
    # holds routed plus shared.
    n_shared = num_fused_shared_experts
    local_E = w1.shape[0]
    if global_num_experts is not None:
        global_E = global_num_experts
    elif expert_mask is not None:
        global_E = expert_mask.numel() - n_shared - 1
    else:
        global_E = local_E - n_shared
    if not (
        fused_moe_router_config_supported(
            hidden_states.shape[-1],
            hidden_states.dtype,
            w1.dtype,
            quant_type=quant_type,
            activation=activation,
            gate_mode=gate_mode,
            num_fused_shared_experts=n_shared,
        )
        and hidden_states.shape[0] <= FUSED_MOE_ROUTER_MAX_TOKENS
        # The kernel has no expert-group stage. 1/1 means "one group holding
        # every expert", which is the same as no grouping at all.
        and num_expert_group == 1
        and topk_group == 1
        and not doweight_stage1
        # GEMM1 here is picked and launched without the SiLU clamp.
        and normalize_swiglu_limit(swiglu_limit) is None
        and 1 <= topk
        and topk + n_shared <= FUSED_MOE_ROUTER_MAX_TOPK
        # Mirror the entry's expert-count checks. topk is global, so it goes
        # against global_E; only the shared rows live in this rank's w1.
        and global_E <= FUSED_MOE_ROUTER_MAX_EXPERTS
        and topk <= global_E
        and local_E >= n_shared
    ):
        return False

    # The tuned config picks 1-stage or FLAT for some shapes, and the fused
    # router only implements the 2-stage non-FLAT path. Derived exactly as
    # `fused_moe_router` does, so `get_2stage_cfgs` is an lru_cache hit there.
    activation = ActivationType(activation)
    quant_type = QuantType(quant_type)
    gate_mode = GateMode(gate_mode)
    M = hidden_states.shape[0]
    E, model_dim, inter_dim = get_inter_dim(w1.shape, w2.shape)
    dtype, quant_type, q_dtype_a, q_dtype_w = _resolve_quant_dtypes(
        M, hidden_states, w1, quant_type, activation, gate_mode, a1_scale, dtype
    )
    # dtype overrides hidden_states.dtype and sizes moe_buf, which the kernel
    # zero-fills as bf16.
    if dtype != dtypes.bf16:
        return False
    metadata = get_2stage_cfgs(
        get_padded_M(M),
        model_dim,
        inter_dim,
        E,
        _cfg_topk(topk, n_shared, expert_mask),
        dtype,
        q_dtype_a,
        q_dtype_w,
        quant_type,
        inter_dim != w1.shape[1],
        activation,
        doweight_stage1,
        hidden_pad,
        intermediate_pad,
        getattr(w1, "is_shuffled", False) or getattr(w2, "is_shuffled", False),
        gate_mode,
        is_ep=expert_mask is not None,
        opus_weights_shuffled=getattr(w1, "is_shuffled", False)
        and getattr(w2, "is_shuffled", False),
        gate_up_interleave=getattr(w1, "gate_up_interleave", None),
    )
    return _fused_moe_router_tuned_cfg_supported(
        metadata, getattr(w1, "is_shuffled", False) or getattr(w2, "is_shuffled", False)
    )


@replayed_entry(
    "fused_moe_router",
    tokens=("hidden_states", "gating_output"),
    maybe_tokens=("a1_scale", "a2_scale"),
    **MOE_REPLAY,
)
def fused_moe_router(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,  # [M, global_expert] router logits
    correction_bias: torch.Tensor,  # [global_expert] e_score_correction_bias
    w1: torch.Tensor,  # [expert(local_expert:EP), inter_dim*2, dim] N,K
    w2: torch.Tensor,  # [expert(local_expert:EP), dim, inter_dim]
    topk: int,
    num_expert_group: int = 1,
    topk_group: int = 1,
    need_renorm: bool = True,
    routed_scaling_factor: float = 1.0,
    expert_mask: torch.Tensor | None = None,  # EP
    activation: int = ActivationType.Silu.value,
    quant_type: int = QuantType.No.value,
    doweight_stage1: bool = False,
    w1_scale: torch.Tensor | None = None,
    w2_scale: torch.Tensor | None = None,
    a1_scale: torch.Tensor | None = None,
    a2_scale: torch.Tensor | None = None,
    num_local_tokens: torch.Tensor | None = None,
    dtype: torch.dtype | None = None,
    hidden_pad: int = 0,
    intermediate_pad: int = 0,
    bias1: torch.Tensor | None = None,
    bias2: torch.Tensor | None = None,
    gate_mode: str = GateMode.SEPARATED.value,
    num_fused_shared_experts: int = 0,
    shared_expert_weight: float = 1.0,
    ep_rank: int = 0,
    ep_size: int = 1,
    swiglu_limit: float | None = None,
) -> torch.Tensor:
    """MoE forward that routes internally, replacing the 4-kernel preamble.

    Same result as ``biased_grouped_topk`` -> ``fused_moe_``, but topk, the
    sort and the MXFP4 activation quant run in one kernel
    (``fused_moe_router_impl``). It takes ``gating_output`` instead of
    ``topk_ids`` because the sorted buffers are sized from ``block_size_M``,
    which comes from the tuned-config lookup here and is not known to callers.

    Only the MXFP4 2-stage decode path is supported -- check
    :func:`fused_moe_router_supported` first; anything else asserts.

    Args:
        hidden_states: ``[M, model_dim]`` bf16 activations.
        gating_output: ``[M, global_expert]`` bf16 router logits.
        correction_bias: ``[global_expert]`` bf16 sigmoid score correction.
        w1: stage1 weights, ``[local_expert, inter_dim*2, model_dim]``.
        w2: stage2 weights, ``[local_expert, model_dim, inter_dim]``.
        topk: experts per token.
        num_expert_group: expert-group count; only 1 is supported.
        topk_group: groups kept per token; only 1 is supported.
        need_renorm: renormalize the topk weights.
        routed_scaling_factor: post-renorm weight scale.
        expert_mask: ``[>= global_expert]`` int32, nonzero iff this rank owns
            the expert. ``None`` for the non-EP config. Under shared fusion it
            must also cover the shared slots and the trailing sentinel, i.e.
            vLLM's ``global_expert + num_fused_shared_experts + 1`` layout.
        num_fused_shared_experts: shared experts to append to each token's
            picks, taking weight rows ``global_expert ..``. 0 disables.
        shared_expert_weight: weight every token gives each shared expert.
        ep_rank: this rank's index; only read under shared fusion.
        ep_size: EP world size. Shared weights are replicated per rank, so
            token ownership round-robins over it to keep the post-MoE
            all-reduce from summing ``ep_size`` copies of the shared output.
        swiglu_limit: SiLU clamp; only None, 0 or inf (no clamp) is supported.

    Returns:
        ``[M, model_dim]`` output in ``dtype`` (default ``hidden_states``').
    """
    from aiter.ops.fused_moe_router import (
        fused_moe_router_impl,
        get_fused_moe_router_workspace,
    )

    activation = ActivationType(activation)
    quant_type = QuantType(quant_type)
    gate_mode = GateMode(gate_mode)

    device = hidden_states.device
    M = hidden_states.shape[0]
    E, model_dim, inter_dim = get_inter_dim(w1.shape, w2.shape)
    isG1U1 = inter_dim != w1.shape[1]
    isShuffled = getattr(w1, "is_shuffled", False) or getattr(w2, "is_shuffled", False)
    # The routed-expert count is the gating width, NOT expert_mask.numel(). vLLM
    # sizes the mask as global_num_experts + num_fused_shared_experts + 1
    # (expert_map_manager.py:98) -- the trailing entries are the always-masked
    # sentinel and any fused shared expert, neither of which is routed. E from
    # get_inter_dim is the *local* count under EP, so it cannot be used either.
    # global_E is the gating row stride in the kernel (gating + token * E), so
    # taking it from the mask would read past the end of every row.
    global_E = gating_output.shape[1]
    # Stage 2 writes hidden_states.shape[0] rows; any it has no routing for
    # would silently get no MoE contribution.
    assert gating_output.shape[0] == M, (
        f"fused_moe_router: gating_output has {gating_output.shape[0]} tokens, "
        f"hidden_states has {M}"
    )
    assert correction_bias is not None, "fused_moe_router: correction_bias is required"
    # Every expert id the router can emit: routed, then the fused shared slots,
    # then -- under EP -- the always-masked sentinel non-owner ranks park their
    # shared row on. This is what sizes the sorted buffers and the histogram.
    n_shared = num_fused_shared_experts
    E_tot = global_E + n_shared + (1 if (expert_mask is not None and n_shared) else 0)
    topk_total = topk + n_shared

    dtype, quant_type, q_dtype_a, q_dtype_w = _resolve_quant_dtypes(
        M, hidden_states, w1, quant_type, activation, gate_mode, a1_scale, dtype
    )

    metadata = get_2stage_cfgs(
        get_padded_M(M),
        model_dim,
        inter_dim,
        E,
        _cfg_topk(topk, n_shared, expert_mask),
        dtype,
        q_dtype_a,
        q_dtype_w,
        quant_type,
        isG1U1,
        activation,
        doweight_stage1,
        hidden_pad,
        intermediate_pad,
        isShuffled,
        gate_mode,
        is_ep=expert_mask is not None,
        opus_weights_shuffled=getattr(w1, "is_shuffled", False)
        and getattr(w2, "is_shuffled", False),
        gate_up_interleave=getattr(w1, "gate_up_interleave", None),
    )
    block_size_M = int(metadata.block_m)

    # The fused kernel hardcodes what it fuses: biased sigmoid topk over a
    # single expert group, and an MXFP4 stage1 quant. Every other path needs
    # the unfused preamble, so refuse instead of producing wrong numbers.
    assert _fused_moe_router_tuned_cfg_supported(metadata, isShuffled), (
        "fused_moe_router: the tuned config cannot take prequantized MXFP4 A "
        f"(run_1stage={metadata.run_1stage}, flat={metadata.flat}, "
        f"output_aux={metadata.output_aux}, prequant={metadata.prequant}, "
        f"ksplit={metadata.ksplit}, block_m={metadata.block_m}); "
        "gate on fused_moe_router_supported and call fused_moe_ otherwise"
    )
    assert q_dtype_a == dtypes.fp4x2 and quant_type == QuantType.per_1x32, (
        f"fused_moe_router: fused quant is MXFP4 only, got {q_dtype_a=} "
        f"{quant_type=}"
    )
    assert (
        num_expert_group == 1 and topk_group == 1
    ), f"fused_moe_router: {num_expert_group=} {topk_group=}, only 1/1 is fused"
    assert not doweight_stage1, "fused_moe_router: doweight_stage1 is not fused"
    # The kernel routes all M rows and reports num_valid_ids[1] = M, so a
    # device-side valid-row count would leave the padding rows routed.
    assert num_local_tokens is None, "fused_moe_router: num_local_tokens is not honored"
    # Mirrors the entry's routed-expert check; assert here so the failure names
    # the gating width rather than surfacing from C++.
    assert global_E <= FUSED_MOE_ROUTER_MAX_EXPERTS, (
        f"fused_moe_router: num_experts must be <= "
        f"{FUSED_MOE_ROUTER_MAX_EXPERTS}, got {global_E}"
    )
    assert (
        0 <= n_shared <= 1
    ), f"fused_moe_router: num_fused_shared_experts must be 0 or 1, got {n_shared}"
    # The shared experts get their own weight rows, appended after the local
    # routed ones (matching vLLM's expert_map). Without them stage1 would index
    # past the last expert for every shared row.
    assert n_shared == 0 or E >= n_shared, (
        f"fused_moe_router: {n_shared} fused shared experts need weight rows, "
        f"but w1 has only {E}"
    )
    assert n_shared == 0 or expert_mask is not None or E == global_E + n_shared, (
        f"fused_moe_router: non-EP shared fusion needs w1 to hold "
        f"{global_E + n_shared} experts, got {E}"
    )
    assert (
        dtype == dtypes.bf16
    ), f"fused_moe_router: moe_buf is zero-filled as bf16, got out {dtype=}"
    assert bias1 is None and bias2 is None, "fused_moe_router: swiglu bias is not fused"
    assert (
        normalize_swiglu_limit(swiglu_limit) is None
    ), f"fused_moe_router: {swiglu_limit=} is not applied"
    # The mask spans every id the router can emit; shorter is a real bug.
    assert expert_mask is None or expert_mask.numel() >= E_tot, (
        f"fused_moe_router: expert_mask has {expert_mask.numel()} entries, "
        f"need at least {E_tot}"
    )
    assert correction_bias.numel() >= global_E, (
        f"fused_moe_router: correction_bias has {correction_bias.numel()} "
        f"entries, need at least {global_E}"
    )

    group_size = 32
    (
        topk_ids,
        topk_weights,
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        a1,
        a1_scale_sorted,
    ) = _fused_moe_router_buffers(
        M, topk_total, E_tot, block_size_M, model_dim, group_size, device
    )
    # stage2 atomically accumulates into moe_buf, so it must start zeroed.
    # The fused routing kernel now does that clear itself (passed as moe_buf
    # below), which removes a separate ~4.6us torch FillFunctor launch per MoE
    # block -- the launch the fusion exists to avoid. empty() is therefore
    # correct here: the kernel writes every element before stage2 runs, which
    # test_moe_buf_zero_fill pins with a poisoned buffer.
    moe_buf = torch.empty((M, model_dim), dtype=dtype, device=device)

    fused_moe_router_impl(
        gating_output,
        correction_bias,
        hidden_states,
        topk_ids,
        topk_weights,
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        a1,
        a1_scale_sorted,
        global_E,
        topk,
        block_size_M,
        group_size,
        need_renorm,
        routed_scaling_factor,
        get_fused_moe_router_workspace(device, FUSED_MOE_ROUTER_MAX_TOKENS),
        expert_mask=expert_mask,
        moe_buf=moe_buf,
        num_fused_shared_experts=n_shared,
        shared_expert_weight=shared_expert_weight,
        ep_rank=ep_rank,
        ep_size=ep_size,
    )

    return fused_moe_2stages(
        hidden_states,
        w1,
        w2,
        topk_total,
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        moe_buf,
        isG1U1,
        block_size_M,
        activation=activation,
        quant_type=quant_type,
        doweight_stage1=doweight_stage1,
        q_dtype_a=q_dtype_a,
        q_dtype_w=q_dtype_w,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        a1_scale=a1_scale,
        a2_scale=a2_scale,
        num_local_tokens=num_local_tokens,
        hidden_pad=hidden_pad,
        intermediate_pad=intermediate_pad,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        gate_mode=gate_mode,
        expert_mask=expert_mask,
        prequantized_a1=a1,
        prequantized_a1_scale=a1_scale_sorted,
        _metadata=metadata,
    )


@dataclass
class MoeStage2Inputs:
    """Returned by ``fused_moe_prepare_stage2`` for ``fused_moe_run_stage2``.
    Only the stage1 output ``a2`` / ``a2_scale`` is public."""

    # One row per route or per sorted slot; the last dim is the intermediate.
    a2: torch.Tensor
    a2_scale: torch.Tensor | None
    _stage2: Callable
    # (w1, w2, sorted_ids, sorted_expert_ids, num_valid_ids, moe_out, topk);
    # moe_out is the [token_num, model_dim] output prepared by the sorting.
    _args: tuple
    _kwargs: dict
    # Set once stage2 has written moe_out.
    _moe_out_written: bool = False


def _stage2_override_kind(stage2: Callable) -> str | None:
    """Return "v1", "v2" or "mxmoe_v2" if ``stage2`` is a FlyDSL MXFP4 kernel
    that supports per-slot output and replaced operands, else None.
    "mxmoe_v2" is the MXMOE front-end with a FlyDSL v2 GEMM2 behind it."""
    func = getattr(stage2, "func", stage2)
    keywords = getattr(stage2, "keywords", {})
    if func is _flydsl_stage2_wrapper:
        params = _get_flydsl_moe_kernels().get_flydsl_kernel_params(
            keywords.get("kernelName", "")
        )
        fp4 = params is not None and params["a_dtype"] == params["b_dtype"] == "fp4"
        return "v1" if fp4 else None
    if func is _flydsl_v2_stage2_wrapper or func is _mxfp4_a4w4_stage2_fw:
        mxmoe = func is _mxfp4_a4w4_stage2_fw
        cfg = parse_flydsl_v2_gemm2_kernel(
            keywords.get("kernelName2" if mxmoe else "kernelName", "")
        )
        fp4 = cfg is not None and cfg["a_dtype"] == cfg["b_dtype"] == "fp4"
        if not fp4 or cfg["epilog"] == "scatter":
            return None
        return "mxmoe_v2" if mxmoe else "v2"
    return None


def supports_stage2_overrides(
    metadata: "MOEMetadata | MoeStage2Inputs",
) -> bool:
    """Whether ``fused_moe_run_stage2`` supports ``per_slot`` and replaced
    operands for ``metadata`` (from ``get_2stage_cfgs``) or for the inputs
    from ``fused_moe_prepare_stage2``. Nothing is run.

    False for an MXMOE row sorted in blocks of 16: ``moe_sorting`` can sort
    its routes with the fused aux sort, in no fixed order from one prepare to
    the next (``_mxmoe_sort_order_varies``), so an ``a2`` from another prepare
    (e.g. gathered across ranks) would not match its rows."""
    if isinstance(metadata, MoeStage2Inputs):
        return _captured_stage2_supports_overrides(metadata)
    if (
        metadata.run_1stage
        or metadata.full_impl is not None
        or metadata.stage2 is None
        or metadata.stage2_has_bias
        # Split-K stage1 leaves the intermediate unquantized.
        or metadata.ksplit > 1
    ):
        return False
    kind = _stage2_override_kind(metadata.stage2)
    # The MXMOE front-end always sorts with the aux outputs; only the scatter
    # epilogue, which no kind takes, reads them.
    if metadata.output_aux and kind != "mxmoe_v2":
        return False
    if kind == "mxmoe_v2" and _mxmoe_sort_order_varies(
        metadata.stage2, metadata.block_m
    ):
        return False
    return kind is not None


def _captured_stage2_supports_overrides(inputs: "MoeStage2Inputs") -> bool:
    """``supports_stage2_overrides`` for a captured stage2: split-K leaves
    ``a2_scale`` None, and a stage2 bias or the aux sort is in the kwargs."""
    kwargs = inputs._kwargs
    kind = _stage2_override_kind(inputs._stage2)
    return (
        kind is not None
        and inputs.a2_scale is not None
        and kwargs.get("bias2") is None
        and (kwargs.get("reverse_sorted") is None or kind == "mxmoe_v2")
        and not (
            kind == "mxmoe_v2"
            and _mxmoe_sort_order_varies(inputs._stage2, kwargs.get("block_m"))
        )
    )


def _scaled_dim(dim: int, cols: int, ref_cols: int) -> int:
    """Logical width of ``cols`` stored columns, if ``ref_cols`` stored
    columns hold ``dim`` elements."""
    if (dim * cols) % ref_cols:
        raise ValueError(
            f"{cols} stored columns do not hold whole elements "
            f"({ref_cols} hold {dim})"
        )
    return dim * cols // ref_cols


def _mxmoe_sort_order_varies(stage2: Callable, block_m: int | None) -> bool:
    """Whether an MXMOE stage2's routes can come sorted in another order from
    one prepare to the next. Its rows are sorted by ``moe_sorting`` before
    GEMM1, with the Opus aux sort, whose order is fixed, or the fused one
    (``_adaptive_moe_sort``), whose order is not: whatever ``_aux_uses_opus``
    does not send to Opus for the sort block (the GEMM2's ``_sbm``, else the
    call's ``block_m``). Without a token count that is a block of 16. (Every
    "mxmoe_v2" stage2 has an FP4 intermediate.)"""
    sort_block_m = _mxmoe_gemm2_sort_block_m(stage2.keywords["kernelName2"], block_m)
    return not _aux_uses_opus(AUX_SORT_OPUS, sort_block_m)


def _mxmoe_a2_scale_shape(
    inputs: "MoeStage2Inputs", a2: torch.Tensor
) -> tuple[int, int] | None:
    """The a2_scale shape the MXMOE GEMM1 writes for an ``a2`` of this width
    (its rows follow the width, not only a2's rows), or None off the MXMOE
    front-end or where the captured a2_scale is not that layout."""
    stage2 = inputs._stage2
    if _stage2_override_kind(stage2) != "mxmoe_v2" or inputs.a2_scale is None:
        return None
    kernel_name2 = stage2.keywords["kernelName2"]
    block_m = _mxmoe_gemm2_sort_block_m(kernel_name2, inputs._kwargs.get("block_m"))
    if not block_m:
        return None
    out_dtype = "fp8" if inputs.a2.dtype == dtypes.fp8 else "fp4"
    native = native_scale_layout_for(block_m, out_dtype, kernel_name2)
    max_sorted, inter = inputs.a2.shape[0], inputs._args[0].shape[1] // 2
    shape = mxmoe_inter_scale_shape(max_sorted, inter, block_m, native)
    if shape != tuple(inputs.a2_scale.shape):
        return None
    inter = _scaled_dim(inter, a2.shape[-1], inputs.a2.shape[-1])
    return mxmoe_inter_scale_shape(max_sorted, inter, block_m, native)


def _check_stage2_operands(
    inputs: "MoeStage2Inputs",
    w2: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
    a2: torch.Tensor | None,
    a2_scale: torch.Tensor | None,
) -> None:
    """Raise ``ValueError`` if a replacing stage2 operand does not fit the
    one it replaces (see ``fused_moe_run_stage2``). Shuffled E8M0 scales pad
    rows and groups, so only their minimum size is checked."""
    old_a2, old_a2_scale = inputs.a2, inputs.a2_scale
    old_w2 = inputs._args[1]
    old_w2_scale = inputs._kwargs.get("w2_scale")
    new_a2 = old_a2 if a2 is None else a2
    new_w2 = old_w2 if w2 is None else w2

    def fail(msg: str) -> None:
        raise ValueError(f"fused_moe_run_stage2: {msg}")

    for name, new in (
        ("w2", w2),
        ("w2_scale", w2_scale),
        ("a2", a2),
        ("a2_scale", a2_scale),
    ):
        if new is None:
            continue
        if new.device != old_a2.device:
            fail(f"{name} is on {new.device}, stage1 ran on {old_a2.device}")
        if not new.is_contiguous():
            fail(f"{name} is not contiguous")
    for name, new in (("w2_scale", w2_scale), ("a2_scale", a2_scale)):
        if new is not None and new.element_size() != 1:
            fail(f"{name} is a {new.dtype} tensor, not E8M0")
    for name, new, old in (("a2", a2, old_a2), ("w2", w2, old_w2)):
        if new is not None and (new.dtype != old.dtype or new.dim() != old.dim()):
            fail(
                f"{name} is a {new.dim()}-d {new.dtype} tensor; the one it "
                f"replaces is a {old.dim()}-d {old.dtype} tensor"
            )
    if a2 is not None and a2.shape[:-1] != old_a2.shape[:-1]:
        fail(
            f"a2 has rows {tuple(a2.shape[:-1])}, stage1 produced "
            f"{tuple(old_a2.shape[:-1])}"
        )
    if w2 is not None and w2.shape[0] != old_w2.shape[0]:
        fail(f"w2 has {w2.shape[0]} experts, stage1 ran {old_w2.shape[0]}")
    # The last dims of w2 and a2 are both the reduction dim (K).
    if new_w2.shape[-1] * old_a2.shape[-1] != new_a2.shape[-1] * old_w2.shape[-1]:
        fail(
            f"w2 last dim {new_w2.shape[-1]} does not match a2 last dim "
            f"{new_a2.shape[-1]} (stage1: {old_w2.shape[-1]} and "
            f"{old_a2.shape[-1]})"
        )
    if a2 is not None and a2.shape[-1] != old_a2.shape[-1] and a2_scale is None:
        fail("an a2 of another width needs its a2_scale")
    if w2 is not None and w2.shape != old_w2.shape and w2_scale is None:
        fail("a w2 of another shape needs its w2_scale")
    if w2_scale is not None:
        if w2 is None and (
            old_w2_scale is None or w2_scale.shape != old_w2_scale.shape
        ):
            fail(
                f"w2_scale has shape {tuple(w2_scale.shape)}, the one it "
                f"replaces {None if old_w2_scale is None else tuple(old_w2_scale.shape)}"
            )
        # [E * model_dim, groups] or [E, model_dim, groups], rows padded.
        scale_rows = math.prod(w2_scale.shape[:-1])
        if scale_rows < new_w2.shape[0] * new_w2.shape[1]:
            fail(
                f"w2_scale has {scale_rows} rows, w2 needs at least "
                f"{new_w2.shape[0] * new_w2.shape[1]}"
            )
    if a2_scale is not None:
        rows = None if old_a2_scale is None else old_a2_scale.shape[0]
        mxmoe = _mxmoe_a2_scale_shape(inputs, new_a2)
        if mxmoe is not None:
            rows, cols = mxmoe
            if a2_scale.shape[-1] != cols:
                fail(
                    f"a2_scale has {a2_scale.shape[-1]} columns, the MXMOE "
                    f"GEMM1 writes {cols} for this a2"
                )
            # A scale gathered band by band from narrower shards keeps their
            # row count, which is at least the wider stage 1's.
            if a2_scale.shape[0] < rows:
                fail(
                    f"a2_scale has {a2_scale.shape[0]} rows, the MXMOE GEMM1 "
                    f"writes {rows} for this a2"
                )
        elif a2_scale.shape[0] != rows:
            fail(f"a2_scale has {a2_scale.shape[0]} rows, stage1 produces {rows}")
    # One E8M0 scale per 32 FP4 values (2 per byte) of K.
    groups = -(-new_a2.shape[-1] * 2 // 32)
    for name, new in (("w2_scale", w2_scale), ("a2_scale", a2_scale)):
        if new is not None and new.shape[-1] < groups:
            fail(
                f"{name} has {new.shape[-1]} groups, the reduction dim needs "
                f"{groups}"
            )


@drop_presort_on_error
def fused_moe_prepare_stage2(
    hidden_states,
    w1,
    w2,
    topk_weight,
    topk_ids,
    expert_mask: torch.Tensor | None = None,
    activation=ActivationType.Silu,
    quant_type=QuantType.No,
    doweight_stage1=False,
    w1_scale: torch.Tensor | None = None,
    w2_scale: torch.Tensor | None = None,
    a1_scale: torch.Tensor | None = None,
    a2_scale: torch.Tensor | None = None,
    block_size_M=None,
    num_local_tokens: torch.Tensor | None = None,
    moe_sorting_dispatch_policy=0,
    dtype=None,
    hidden_pad=0,
    intermediate_pad=0,
    bias1=None,
    bias2=None,
    splitk=0,
    swiglu_limit=None,
    beta=None,
    linear_beta=None,
    gate_mode: str | None = GateMode.SEPARATED.value,
    *,
    quant_type_a: QuantType | None = None,
    quant_dtype_a: torch.dtype | None = None,
    quant_dtype_a2: torch.dtype | None = None,
    deterministic: bool = False,
    config_shape: tuple[int, int] | None = None,
) -> MoeStage2Inputs:
    """Run the sorting and stage1 of ``fused_moe`` and return the stage2
    inputs, so the caller can work on them (e.g. gather ``a2`` across ranks)
    before ``fused_moe_run_stage2``. Not related to ``fused_moe_1stage``.

    Takes the arguments of ``fused_moe`` up to ``gate_mode`` (same order and
    defaults), plus keyword-only ``quant_type_a``, ``quant_dtype_a``,
    ``quant_dtype_a2`` and ``deterministic``. Shared experts (FHMoE),
    ``stage2_scatter``, ``herd_topk`` and ``output`` are not supported; pass
    ``out`` to ``fused_moe_run_stage2`` instead of ``output``.

    ``config_shape=(token_num, topk)`` selects kernels and tuned config as if
    ``topk_ids`` had that shape, e.g. the config of the same routes as a
    repeated input with top-1.

    Raises ``RuntimeError`` if the selected pipeline has no separate stage2
    (1-stage, full or direct implementations); for some of them the MoE has
    already run by then. ``deterministic=True`` with FP8 weights (gfx942) is
    such a pipeline at every token count and is refused before anything runs,
    with ``NotImplementedError``.
    """
    captured = []

    def capture_stage2(*, ordinary_stage2, stage2_args, stage2_kwargs):
        captured.append((ordinary_stage2, stage2_args, stage2_kwargs))

    _fused_moe_impl(
        hidden_states,
        w1,
        w2,
        topk_weight,
        topk_ids,
        expert_mask=expert_mask,
        activation=ActivationType(activation).value,
        quant_type=QuantType(quant_type).value,
        doweight_stage1=doweight_stage1,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        a1_scale=a1_scale,
        a2_scale=a2_scale,
        block_size_M=block_size_M or -1,
        num_local_tokens=num_local_tokens,
        moe_sorting_dispatch_policy=moe_sorting_dispatch_policy,
        dtype=dtype,
        hidden_pad=hidden_pad,
        intermediate_pad=intermediate_pad,
        bias1=bias1,
        bias2=bias2,
        splitk=splitk,
        swiglu_limit=swiglu_limit,
        beta=beta,
        linear_beta=linear_beta,
        gate_mode=gate_mode,
        quant_type_a=None if quant_type_a is None else QuantType(quant_type_a).value,
        quant_dtype_a=quant_dtype_a,
        quant_dtype_a2=quant_dtype_a2,
        deterministic=deterministic,
        _stage2_override=capture_stage2,
        _config_shape=config_shape,
    )
    if not captured:
        raise RuntimeError(
            "fused_moe_prepare_stage2: the selected MoE pipeline has no "
            "separate stage2"
        )
    ((stage2, args, kwargs),) = captured
    kwargs = dict(kwargs)
    return MoeStage2Inputs(
        a2=args[0],
        a2_scale=kwargs.pop("a2_scale"),
        _stage2=stage2,
        _args=tuple(args[1:]),
        _kwargs=kwargs,
    )


def fused_moe_run_stage2(
    inputs: MoeStage2Inputs,
    *,
    out: torch.Tensor | None = None,
    per_slot: bool = False,
    w2: torch.Tensor | None = None,
    w2_scale: torch.Tensor | None = None,
    a2: torch.Tensor | None = None,
    a2_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run the stage2 of ``fused_moe`` on ``inputs`` from
    ``fused_moe_prepare_stage2``. Returns the ``[token_num, model_dim]``
    output (``out`` if given).

    Options, if ``supports_stage2_overrides`` is true for the config (else
    ``NotImplementedError``):

    * ``per_slot``: write each route's weighted output to its own row of
      ``out[token_num, topk, model_dim]`` instead of summing. Under EP the
      rows of masked experts, and with ``num_local_tokens`` the rows of the
      tokens past it, are zero if ``out`` is allocated here, and untouched in
      a caller's ``out``.
    * ``w2`` / ``w2_scale``: use these down weights (same layout and experts,
      any ``model_dim``).
    * ``a2`` / ``a2_scale``: use this intermediate (same layout and rows, any
      width), e.g. ``inputs.a2`` gathered across ranks. A gathered ``a2_scale``
      is the one stage 1 writes for the gathered width: the ranks' shuffled
      scales join band by band only where each rank's scale groups are a
      multiple of 8 (256 intermediate columns); else drop each rank's pad
      groups first (unshuffle, join, ``aiter.ops.shuffle.shuffle_scale``).
      Its check is of the shape only: a band-by-band join that happens to have
      the gathered width's columns (5 to 7 scale groups a rank at TP2) passes
      with its pad groups misplaced.

    Replacing operands must be contiguous, on the same device, of the same
    dtype, with matching K for ``w2`` and ``a2``, E8M0 scales with enough
    rows and groups, and a new scale if the shape changes; else
    ``ValueError``.

    ``inputs`` can be run several times (e.g. with different ``w2`` rows).
    Without ``out``, the summed output is the sorting's buffer, so it can
    only be returned once per ``inputs``. ``out`` must be contiguous and must
    not overlap ``a2``.
    """
    stage2 = inputs._stage2
    w1, w2_, sorted_ids, sorted_expert_ids, num_valid_ids, moe_buf, topk = inputs._args
    w2_ = w2_ if w2 is None else w2
    a2_ = inputs.a2 if a2 is None else a2
    kwargs = dict(inputs._kwargs)
    kwargs["a2_scale"] = inputs.a2_scale if a2_scale is None else a2_scale
    if per_slot or any(t is not None for t in (w2, w2_scale, a2, a2_scale)):
        if not _captured_stage2_supports_overrides(inputs):
            raise NotImplementedError(
                f"stage2 {stage2} does not support per_slot or replaced "
                "operands; see supports_stage2_overrides"
            )
        _check_stage2_operands(inputs, w2, w2_scale, a2, a2_scale)
        if w2_scale is not None:
            kwargs["w2_scale"] = w2_scale.view(dtypes.fp8_e8m0)
        # v2 takes the GEMM shape from its config, v1 from the operands, the
        # MXMOE front-end from w2 and (the intermediate width) w1.
        config = getattr(stage2, "keywords", {})
        if w2 is not None and "model_dim" in config:
            kwargs["model_dim"] = w2.shape[1]
        if a2 is not None and "inter_dim" in config:
            kwargs["inter_dim"] = _scaled_dim(
                config["inter_dim"], a2.shape[-1], inputs.a2.shape[-1]
            )
        elif a2 is not None and _stage2_override_kind(stage2) == "mxmoe_v2":
            kwargs["inter_dim"] = _scaled_dim(
                w1.shape[1] // 2, a2.shape[-1], inputs.a2.shape[-1]
            )
    token_num, dtype, device = moe_buf.shape[0], moe_buf.dtype, moe_buf.device
    model_dim = w2_.shape[1]
    if out is not None and bytes_overlap(out, a2_):
        raise ValueError("fused_moe_run_stage2: out overlaps a2")
    if per_slot:
        shape = (token_num, topk, model_dim)
        if out is None:
            out = torch.zeros(shape, dtype=dtype, device=device)
        _validate_output_buffer_metadata(out, shape, dtype, device)
        moe_out = moe_buf
        kwargs["per_slot_out"] = out
    elif out is None and w2 is None:
        if inputs._moe_out_written:
            raise RuntimeError(
                "fused_moe_run_stage2: the summed output of these inputs was "
                "already returned; pass out= to run stage2 again"
            )
        moe_out = out = moe_buf
    else:
        if out is None:
            out = torch.empty((token_num, model_dim), dtype=dtype, device=device)
        _validate_output_buffer_metadata(out, (token_num, model_dim), dtype, device)
        if not _stage2_runtime_uses_route_reduce(stage2, token_num, model_dim):
            # Accumulating stage2 kernels add into their output.
            out.zero_()
        moe_out = out
    stage2(
        a2_,
        w1,
        w2_,
        sorted_ids,
        sorted_expert_ids,
        num_valid_ids,
        moe_out,
        topk,
        **kwargs,
    )
    if moe_out is moe_buf and not per_slot:
        inputs._moe_out_written = True
    return out


cfg_2stages = None
cfg_2stages_by_file = {}
cfg_2stages_by_limit_tag = {}
cfg_2stages_stage2_fp8 = None

# fmt: off
fused_moe_1stage_dict = {
    "gfx942":
    {
        # activation,                    quant_type,        dtype,    q_dtype_a,    q_dtype_w,   isG1U1,    doweight_stage1,      API
        (ActivationType.Silu,          QuantType.No,  dtypes.bf16,   dtypes.bf16,   dtypes.bf16,   False,   False) : aiter.fmoe,
        (ActivationType.Silu,          QuantType.No,  dtypes.fp16,   dtypes.fp16,   dtypes.fp16,   False,   False) : aiter.fmoe,
        (ActivationType.Gelu,   QuantType.per_Token,  dtypes.bf16,    dtypes.fp8,   dtypes.i4x2,    True,   False) : aiter.fmoe_g1u1,
        (ActivationType.Silu,    QuantType.per_1x32,  dtypes.bf16,  dtypes.fp4x2,  dtypes.fp4x2,    True,   False) : aiter.fmoe_g1u1,
        (ActivationType.Silu,   QuantType.per_Token,  dtypes.bf16,     dtypes.i8,     dtypes.i8,    True,   False) : aiter.fmoe_g1u1,
        (ActivationType.Gelu,   QuantType.per_Token,  dtypes.bf16,     dtypes.i8,     dtypes.i8,    True,   False) : aiter.fmoe_g1u1,
        (ActivationType.Silu,   QuantType.per_Token,  dtypes.bf16,    dtypes.fp8,    dtypes.fp8,    True,   False) : aiter.fmoe_g1u1,
        (ActivationType.Gelu,   QuantType.per_Token,  dtypes.bf16,    dtypes.fp8,    dtypes.fp8,    True,   False) : aiter.fmoe_g1u1,
        (ActivationType.Silu,   QuantType.per_1x128,  dtypes.bf16,    dtypes.fp8,    dtypes.fp8,    True,   False) : aiter.fmoe_g1u1,
        (ActivationType.Silu,   QuantType.per_Token,  dtypes.bf16,     dtypes.i8,     dtypes.i8,   False,   False) : aiter.fmoe_int8_g1u0,
        (ActivationType.Gelu,   QuantType.per_Token,  dtypes.bf16,     dtypes.i8,     dtypes.i8,   False,   False) : aiter.fmoe_int8_g1u0,
    },
    "gfx950":
    {
        (ActivationType.Silu,    QuantType.per_1x32,   dtypes.bf16,   dtypes.fp4x2,  dtypes.fp4x2,    True,   False) : aiter.fmoe_g1u1,
        (ActivationType.Situv2,  QuantType.per_1x32,   dtypes.bf16,   dtypes.bf16,   dtypes.fp4x2,    True,   False) : aiter.fmoe_g1u1,
        (ActivationType.Swiglu,  QuantType.per_1x32,   dtypes.bf16,   dtypes.fp4x2,  dtypes.fp4x2,    True,   False) : aiter.fmoe_g1u1,
        (ActivationType.Swiglu,  QuantType.per_1x32,   dtypes.bf16,    dtypes.bf16,  dtypes.fp4x2,    True,   False) : aiter.fmoe_g1u1,
        (ActivationType.Silu,   QuantType.per_1x128,   dtypes.bf16,     dtypes.fp8,    dtypes.fp8,    True,   False) : aiter.fmoe_fp8_blockscale_g1u1,
        (ActivationType.Gelu,   QuantType.per_1x128,   dtypes.bf16,     dtypes.fp8,    dtypes.fp8,    True,   False) : aiter.fmoe_fp8_blockscale_g1u1,
        (ActivationType.Silu,   QuantType.per_Token,   dtypes.bf16,    dtypes.bf16,   dtypes.bf16,   False,   False) : aiter.fmoe,
        (ActivationType.Silu,   QuantType.per_Token,   dtypes.bf16,     dtypes.fp8,    dtypes.fp8,    True,   True)  : aiter.fmoe_g1u1_tkw1,
        (ActivationType.Silu,   QuantType.per_Token,   dtypes.bf16,     dtypes.fp8,    dtypes.fp8,    True,   False) : aiter.fmoe_g1u1,
        (ActivationType.Gelu,   QuantType.per_Token,   dtypes.bf16,     dtypes.fp8,    dtypes.fp8,    True,   False) : aiter.fmoe_g1u1,
    }
}
# fmt: on


def _normalize_moe_dispatch_contract(
    quant_type, activation, swiglu_limit, quant_type_a=None
):
    quant_type = quant_remap.get(quant_type, quant_type)
    if quant_type_a is not None:
        quant_type_a = quant_remap.get(QuantType(quant_type_a), QuantType(quant_type_a))
    if activation == ActivationType.Silu:
        swiglu_limit = normalize_swiglu_limit(swiglu_limit)
    return quant_type, quant_type_a, swiglu_limit


def _mxmoe_opus_cfg_unsupported(
    p1: dict,
    kernel_name2: str,
    cfg: dict,
    *,
    gfx: str,
    model_dim: int,
    inter_dim: int,
    expert: int,
    topk: int,
    dtype: torch.dtype,
    q_dtype_a: torch.dtype,
    q_dtype_w: torch.dtype,
    q_type: QuantType,
    use_g1u1: bool,
    doweight_stage1: bool,
    gate_mode: GateMode,
    hidden_pad: int,
    intermediate_pad: int,
    is_ep: bool,
    has_stage2_bias: bool,
    q_dtype_a2: torch.dtype | None,
    input_dtype: torch.dtype | None,
    has_stage2_scatter: bool,
    has_num_local_tokens: bool,
) -> str:
    """Static common contract for the explicit MXMOE -> OPUS selection."""
    if (p1["a_dtype"], p1["out_dtype"]) != ("fp8", "fp8"):
        return "GEMM1 requires A8W4 and FP8out"
    if dtype != dtypes.bf16 or q_dtype_a != dtypes.fp8:
        return "requires BF16 final output and explicit FP8 activation precision"
    if q_dtype_w != dtypes.fp4x2 or q_type != QuantType.per_1x32:
        return "requires per-1x32 MXFP4 weights"
    if not use_g1u1 or gate_mode != GateMode.INTERLEAVE or doweight_stage1:
        return "requires G1U1, INTERLEAVE W1 and doweight_stage1=False"
    if hidden_pad or intermediate_pad:
        return "hidden/intermediate padding is not supported"
    if has_stage2_scatter or has_num_local_tokens:
        return "stage2_scatter/num_local_tokens is not supported"
    if not aiter.is_mxfp4_moe_shape_supported(expert, model_dim, inter_dim, topk):
        return "generated MXFP4 auxiliary shape is not registered"
    if q_dtype_a2 not in (None, dtypes.fp8):
        return "requires FP8 intermediate precision"
    if input_dtype not in (None, dtypes.bf16, dtypes.fp8):
        return "requires raw BF16 or prequantized FP8 input"
    if p1["inline_quant"] and input_dtype == dtypes.fp8:
        return "inline GEMM1 reads BF16 and cannot accept FP8 input"
    supported, reason = _opus_a8w4.cfg_is_supported(
        kernel_name2,
        cfg=cfg,
        gfx=gfx,
        block_m=cfg.get("block_m", BLOCK_SIZE_M),
        is_ep=is_ep,
        has_stage2_bias=has_stage2_bias,
    )
    if not supported:
        return reason
    launch = _opus_a8w4.parse_stage2_config(cfg, cfg.get("block_m", BLOCK_SIZE_M))
    if p1["BM"] != launch.sort_block_m:
        return f"GEMM1 BM={p1['BM']} requires OPUS SBM={p1['BM']}"
    if inter_dim < 256 or inter_dim % 128:
        return "OPUS requires inter_dim >= 256 and divisible by 128"
    if model_dim % launch.instance.block_n:
        return f"model_dim must be divisible by OPUS block_n={launch.instance.block_n}"
    from aiter.ops.flydsl.mxfp4_gemm1_kernels import _assert_supported

    try:
        _assert_supported(
            D_HIDDEN=model_dim,
            D_INTER=inter_dim,
            BM=p1["BM"],
            BN=p1["BN"],
            BK=p1["BK"],
            use_nt=p1["use_nt"],
            inline_quant=p1["inline_quant"],
            prefetch_hidden=p1["prefetch_hidden"],
            a_dtype=p1["a_dtype"],
            out_dtype=p1["out_dtype"],
            act=p1["act"],
            num_waves=p1["num_waves"],
            k_wave=p1["k_wave"],
            native_scale_layout=False,
        )
    except NotImplementedError as exc:
        return str(exc)
    if p1["splitk"]:
        return "split-K GEMM1 is not supported"
    return ""


def _is_mxmoe_opus_metadata(metadata: MOEMetadata) -> bool:
    return (
        getattr(metadata.stage1, "func", metadata.stage1) is _mxfp4_a4w4_stage1_fw
        and getattr(metadata.stage2, "func", metadata.stage2)
        is _opus_a8w4.opus_a8w4_stage2_wrapper
    )


def _mxmoe_opus_call_unsupported(
    metadata: MOEMetadata,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
    a1_scale: torch.Tensor | None,
    topk_ids: torch.Tensor,
    *,
    block_size_M: int | None,
) -> str:
    """Check tensor preparation and the actual sort before each public call."""
    if block_size_M is not None and int(block_size_M) != int(metadata.block_m):
        return f"block_size_M={block_size_M} differs from configured BM/SBM={metadata.block_m}"
    if not (getattr(w1, "is_shuffled", False) and getattr(w2, "is_shuffled", False)):
        return "both weights must be marked is_shuffled=True"
    if w1.dtype != dtypes.fp4x2 or w2.dtype != dtypes.fp4x2:
        return "both weights must retain packed MXFP4 dtype"
    tensors = [hidden_states, w1, w2, w1_scale, w2_scale, topk_ids]
    if w1_scale is None or w2_scale is None:
        return "both weights require E8M0 scales"
    if any(
        scale.dtype not in (torch.uint8, dtypes.fp8_e8m0)
        for scale in (w1_scale, w2_scale)
    ):
        return "weight scales require one-byte E8M0 storage"
    experts, hidden, inter = w1.shape[0], w2.shape[1], w2.shape[-1] * 2
    if hidden_states.shape[1] != hidden or w1.shape[-1] * 2 != hidden:
        return "activation and packed W1 dimensions do not match model_dim"
    if w1_scale.numel() < experts * 2 * inter * _padded_scale_cols(hidden):
        return "W1 scales are smaller than the padded preshuffle stride"
    if (
        w2_scale.dim() != 2
        or w2_scale.shape[0] != experts * hidden
        or w2_scale.shape[1] != _padded_scale_cols(inter)
    ):
        return (
            "W2 scales require contiguous [expert * model_dim, padded group32] storage"
        )
    if any(not tensor.is_contiguous() for tensor in tensors):
        return "weights, scales, activation and routing must be contiguous"
    if len({tensor.device for tensor in tensors}) != 1:
        return "cross-device tensors"
    if hidden_states.dtype == dtypes.fp8:
        if a1_scale is None:
            raise ValueError(
                "MXFP8 input requires original per-token E8M0 activation scales"
            )
        expected = (hidden_states.shape[0], hidden_states.shape[1] // 32)
        if tuple(a1_scale.shape) != expected or a1_scale.dtype not in (
            torch.uint8,
            dtypes.fp8_e8m0,
        ):
            raise ValueError(
                f"MXFP8 input requires per-token group32 E8M0 scales of shape {expected}"
            )
        if not a1_scale.is_contiguous() or a1_scale.device != hidden_states.device:
            raise ValueError(
                "MXFP8 activation scales must be contiguous and on the input device"
            )
    M, topk = topk_ids.shape
    generated_sort = not moev2_sort._aux_uses_opus(
        metadata.output_aux, metadata.block_m, M * topk, w1.shape[0]
    ) and moev2_sort._MOE_SORT_BACKEND not in ("opus", "ck")
    if generated_sort and not moev2_sort._mxfp4_aux_instance_supported(
        w1.shape[0],
        topk,
        w2.shape[1],
        int(metadata.block_m),
        not stage2_uses_route_reduce(metadata.stage2),
    ):
        raise _MissingMxfp4MoeAuxInstances(
            [
                (
                    w1.shape[0],
                    topk,
                    w2.shape[1],
                    not stage2_uses_route_reduce(metadata.stage2),
                )
            ]
        )
    return ""


# Widest row fused_dynamic_mx_quant_moe_sort quantizes (32 elements per thread,
# 256 threads; csrc/kernels/quant_kernels.cu).
_MX_QUANT_SORT_MAX_COLS = 8192


def _check_deterministic_supported(
    *,
    dtype,
    q_dtype_a,
    q_dtype_a2,
    activation,
    gate_mode,
    gate_up_interleave,
    is_shuffled,
    is_g1u1,
    doweight_stage1,
    expert_mask,
    stage2_scatter,
    a1_scale,
    a2_scale,
    block_size_M,
    tokens,
    model_dim,
    inter_dim,
    hidden_pad,
    intermediate_pad,
    has_bias1,
    has_bias2,
    weight_bytes,
):
    """Raise NotImplementedError naming what fused_moe(deterministic=True) cannot
    run with MXFP4 weights (QuantType.per_1x32, dtypes.fp4x2)."""
    layout = {True: "gate/up-interleaved", False: "separated"}.get(
        gate_up_interleave, "untagged"
    )
    unsupported = [
        why
        for bad, why in (
            (
                # MXFP4 activations lose accuracy against the default.
                q_dtype_a != dtypes.fp8,
                f"activation dtype {q_dtype_a} (MXFP8 only)",
            ),
            (
                q_dtype_a2 is not None and q_dtype_a2 != q_dtype_a,
                (
                    f"stage-2 activation dtype {q_dtype_a2} (must match the stage-1 "
                    f"activation dtype {q_dtype_a})"
                ),
            ),
            (dtype != dtypes.bf16, f"output dtype {dtype} (bf16 only)"),
            (
                # SwiGLU and SiLU are where the default also quantizes the
                # activations (from 256 tokens); SiTUv2's default keeps bf16.
                activation not in (ActivationType.Swiglu, ActivationType.Silu),
                f"activation {activation!s} (SwiGLU or SiLU only)",
            ),
            (
                # The MXFP8-activation (a8w4) kernels take the gate/up-interleaved
                # preshuffle only.
                gate_mode != GateMode.INTERLEAVE
                or not _flydsl_mxfp4_layout_is_compatible(
                    dtypes.fp8, gate_mode, gate_up_interleave
                ),
                (
                    f"{layout} weights with gate_mode={gate_mode.value!r} "
                    "(gate/up-interleaved only)"
                ),
            ),
            (not is_shuffled, "w1 and w2 not both preshuffled"),
            (
                not (is_g1u1 and not doweight_stage1),
                "non-g1u1 weights or doweight_stage1=True",
            ),
            (expert_mask is not None, "expert-parallel masking"),
            (stage2_scatter is not None, "stage2_scatter"),
            (
                a1_scale is not None or a2_scale is not None,
                "prequantized activations",
            ),
            (
                block_size_M is not None
                and int(block_size_M) != _deterministic_block_m(tokens),
                (
                    f"block_size_M={block_size_M} "
                    f"(uses {_deterministic_block_m(tokens)})"
                ),
            ),
            (
                # Only multiples of 512 have been validated with the deterministic
                # kernels.
                model_dim % 512 != 0,
                f"hidden size {model_dim} (a multiple of 512 only)",
            ),
            (
                # Both stages quantize their activations to MXFP8 at every token
                # count; at small batches that is the fused quantize-and-sort
                # kernel, which takes at most 8,192 columns.
                max(model_dim, inter_dim) > _MX_QUANT_SORT_MAX_COLS,
                (
                    f"hidden size {model_dim} / intermediate size {inter_dim} "
                    f"(at most {_MX_QUANT_SORT_MAX_COLS})"
                ),
            ),
            (
                # Without a stage-2 bias the padded output columns are not stored
                # before the top-k reduction reads them.
                hidden_pad > 0 and not has_bias2,
                "hidden padding without a stage-2 bias",
            ),
            (
                # Without a stage-1 bias stage 1 skips the padded intermediate
                # columns, while stage 2 with a bias reads them.
                intermediate_pad > 0 and has_bias2 and not has_bias1,
                "intermediate padding with a stage-2 bias but no stage-1 bias",
            ),
            (
                # The kernels address each weight with one 32-bit buffer
                # descriptor, so experts past 4 GiB would read other experts.
                weight_bytes > FHMOE_BUFFER_MAX_BYTES,
                f"weights of {weight_bytes} bytes (at most 4 GiB per projection)",
            ),
            (
                get_gfx_runtime() != "gfx950",
                f"MXFP4 weights on gfx={get_gfx_runtime()!r} (gfx950 only)",
            ),
        )
        if bad
    ]
    if unsupported:
        raise NotImplementedError(
            "fused_moe(deterministic=True) does not support: " + "; ".join(unsupported)
        )


def _deterministic_block_m(tokens: int) -> int:
    # At tile_m 32 the a8w4 (MXFP8-activation) stage 1 with tile_n 128 gives a
    # different result from run to run on gfx950, so the tile height starts at 64.
    return 64 if tokens <= 2048 else 128


def _deterministic_metadata(
    tokens, activation, dtype, quant_type, hidden_pad, intermediate_pad
):
    """FlyDSL a8w4 (MXFP8 x MXFP4) kernels with one K structure for every token count.

    The tuned MXFP4 configurations change the stage-1 K waves, the fused fp4
    output and the stage-2 kernel family (v1 / v2 layout, tile_k 128 / 256) with
    the token count, and each changes how a row's sums are split. Deterministic
    mode always runs stage 1 with a single K wave (k_wave 1; the _w2 in the
    kernel name is waves_per_eu 2) and tile_k 256, and stage 2 with the
    non-atomic reduce epilogue instead of atomic adds of the top-k partials,
    without split-K, skipping dropped routes in the reduction. Only the tile
    height grows with the token count, which does not change a row's reduction.
    """
    from aiter.ops.flydsl.moe_kernels import get_flydsl_kernel_params

    block_m = _deterministic_block_m(tokens)
    # The a8w4 stage-1 kernels read gate/up-interleaved weights (_gui). The tile
    # width only splits the output columns, so a row's K reduction is the same at
    # both widths; the wider tile is faster from tile_m 128.
    tile_n = 128 if block_m <= 64 else 256
    kn1 = f"flydsl_moe1_afp8_wfp4_bf16_t{block_m}x{tile_n}x256_w2_gui"
    kn2 = f"flydsl_moe2_afp8_wfp4_bf16_t{block_m}x128x256_reduce"
    for kn in (kn1, kn2):
        params = get_flydsl_kernel_params(kn)
        if params is None or params.get("k_batch", 1) != 1:
            raise NotImplementedError(f"{kn} is not registered without split-K")
    enable_bias = _needs_swiglu_bias_support(dtype, quant_type)
    return MOEMetadata(
        functools.partial(
            _flydsl_stage1_wrapper,
            kernelName=kn1,
            activation=activation,
            inter_dim_pad=intermediate_pad,
            model_dim_pad=hidden_pad,
        ),
        functools.partial(
            _flydsl_stage2_wrapper,
            kernelName=kn2,
            inter_dim_pad=intermediate_pad,
            model_dim_pad=hidden_pad,
            # The sort leaves out dropped routes (topk_ids -1), so their rows of
            # the per-slot output are never written; the reduction skips them.
            skip_dropped_routes=True,
        ),
        block_m,
        -1,  # no split-K
        False,
        has_bias=enable_bias,
        stage2_has_bias=enable_bias,
    )


def _check_deterministic_bf16_supported(
    *,
    dtype,
    input_dtype,
    input_device,
    q_dtype_w,
    q_dtype_a,
    q_dtype_a2,
    activation,
    swiglu_limit,
    gate_mode,
    w1,
    w2,
    is_g1u1,
    doweight_stage1,
    expert_mask,
    stage2_scatter,
    a1_scale,
    a2_scale,
    block_size_M,
    topk_ids,
    topk_weight,
    num_local_tokens,
    tokens,
    topk,
    model_dim,
    inter_dim,
    hidden_pad,
    intermediate_pad,
    has_bias,
):
    """Raise NotImplementedError naming what fused_moe(deterministic=True) cannot
    run with unquantized (QuantType.No) weights, or ValueError for a negative or
    NaN swiglu_limit."""
    # Byte limits of the buffers the kernels address with 32-bit offsets.
    # Stage 1 offsets input rows in Int32 bytes (see moe_2stage_a16wmix/gemm1.py);
    # the per-route output is indexed in Int32 bf16 elements through a 4 GiB buffer.
    # Each expert's weights have their own 4 GiB buffer; w2 is half of w1.
    buffer_limits = (
        ("input", tokens * model_dim * 2, (1 << 31) - 1),
        ("per-route output", tokens * topk * model_dim * 2, (1 << 32) - 1),
        ("w1 per expert", 2 * inter_dim * model_dim * 2, (1 << 32) - 1),
    )
    over = [
        f"{name} {nbytes} bytes (at most {limit})"
        for name, nbytes, limit in buffer_limits
        if nbytes > limit
    ]
    # ``bad and why`` formats a reason only when it applies: every call runs this.
    reasons = (
        q_dtype_w != dtypes.bf16 and f"weights {q_dtype_w} (bf16 only)",
        input_dtype != dtypes.bf16 and f"input dtype {input_dtype} (bf16 only)",
        dtype != dtypes.bf16 and f"output dtype {dtype} (bf16 only)",
        q_dtype_a not in (None, dtypes.bf16)
        and f"activation dtype {q_dtype_a} (bf16 only)",
        q_dtype_a2 not in (None, dtypes.bf16)
        and f"stage-2 activation dtype {q_dtype_a2} (bf16 only)",
        activation not in (ActivationType.Swiglu, ActivationType.Silu)
        and f"activation {activation!s} (SwiGLU or SiLU only)",
        gate_mode != GateMode.SEPARATED
        and f"gate_mode={gate_mode.value!r} (separated only)",
        not (getattr(w1, "is_shuffled", False) and getattr(w2, "is_shuffled", False))
        and "w1 and w2 not both preshuffled",
        # The a16w16 kernels read shuffle_weight's default (16, 16) layout; an
        # untagged shuffled tensor is taken to have it.
        not all(
            getattr(w, "aiter_shuffle_layout", (16, 16)) == (16, 16)
            and not getattr(w, "gate_up_interleave", False)
            and not getattr(w, "aiter_shuffle_is_guinterleave", False)
            and getattr(w, "aiter_original_k", None)
            == getattr(w, "aiter_padded_k", None)
            for w in (w1, w2)
        )
        and "w1 or w2 not shuffled with shuffle_weight(w, layout=(16, 16)) unpadded",
        not (is_g1u1 and not doweight_stage1)
        and "non-g1u1 weights or doweight_stage1=True",
        expert_mask is not None and "expert-parallel masking",
        stage2_scatter is not None and "stage2_scatter",
        (a1_scale is not None or a2_scale is not None) and "prequantized activations",
        # The tile grows with the token count, so a value that matches it for one
        # batch would not for another.
        block_size_M is not None
        and f"block_size_M={block_size_M} (leave it unset: the tile is chosen "
        "per call)",
        # The kernels take raw addresses and are loaded on the current GPU, so
        # nothing later would catch these.
        input_device.type != "cuda" and f"input on {input_device} (GPU only)",
        input_device.type == "cuda"
        and input_device.index is not None
        and input_device.index != torch.cuda.current_device()
        and f"input on {input_device}, which is not the current GPU",
        any(t.device != input_device for t in (w1, w2, topk_ids, topk_weight))
        and f"w1, w2, topk_ids or topk_weight not on the input's {input_device}",
        num_local_tokens is not None
        and num_local_tokens.device != input_device
        and f"num_local_tokens not on the input's {input_device}",
        # The sort reads the first 4 bytes of it as the token count.
        num_local_tokens is not None
        and (num_local_tokens.dtype != dtypes.i32 or num_local_tokens.numel() != 1)
        and f"num_local_tokens with {num_local_tokens.numel()} "
        f"{num_local_tokens.dtype} elements (one int32 only)",
        # The sort reads both as dense [tokens, topk] rows.
        not topk_ids.is_contiguous() and "non-contiguous topk_ids",
        not topk_weight.is_contiguous() and "non-contiguous topk_weight",
        # The a16w16 tiles are 128 wide in both stages.
        (model_dim % 128 != 0 or inter_dim % 128 != 0)
        and f"hidden size {model_dim} / intermediate size {inter_dim} "
        "(multiples of 128 only)",
        (hidden_pad > 0 or intermediate_pad > 0) and "hidden or intermediate padding",
        has_bias and "per-expert bias",
        # The sorted ids keep the slot in 8 bits, and the sort's padding entries
        # carry slot topk, which aliases slot 0 at 256.
        topk > 255 and f"top-k {topk} (at most 255)",
        over and f"{tokens} tokens: {', '.join(over)} (32-bit addressing)",
        get_gfx_runtime() != "gfx942"
        and f"gfx={get_gfx_runtime()!r} (gfx942 only for bf16 weights)",
    )
    unsupported = [why for why in reasons if why]
    if unsupported:
        raise NotImplementedError(
            "fused_moe(deterministic=True) does not support: " + "; ".join(unsupported)
        )
    activation_clamp(activation, swiglu_limit)


def _check_deterministic_bf16_shapes(
    hidden_states, w1, w2, topk_ids, topk_weight, model_dim, inter_dim
):
    """Raise ValueError for tensors whose shapes disagree: the kernels take raw
    addresses and would read past the smaller one."""
    experts = w1.shape[0]
    wrong = [
        f"{name} {tuple(t.shape)} (expected {want})"
        for name, t, want in (
            ("hidden_states", hidden_states, (topk_ids.shape[0], model_dim)),
            ("w1", w1, (experts, 2 * inter_dim, model_dim)),
            ("w2", w2, (experts, model_dim, inter_dim)),
            ("topk_weight", topk_weight, tuple(topk_ids.shape)),
        )
        if t.shape != want
    ]
    if wrong:
        raise ValueError("fused_moe(deterministic=True) shapes: " + "; ".join(wrong))


def _deterministic_bf16_block_m(tokens: int, topk: int, experts: int) -> int:
    # A taller tile reads each expert's weights fewer times. Measured on MI300X, it
    # pays before the experts' average rows fill the shorter one.
    rows_per_expert = tokens * topk / experts
    return 16 if rows_per_expert < 12 else 32 if rows_per_expert < 30 else 64


@functools.cache
def _deterministic_bf16_metadata(block_m, activation):
    """FlyDSL a16w16 (bf16 x bf16) kernels with one K structure for every token count.

    The default runs CK or, with a finite positive ``swiglu_limit``, the a16w16
    kernels; both add the top-k partials with atomics, and a tuned row can split
    stage 1's K over waves. Deterministic mode runs stage 1 with a single K wave
    and tile_k 128, and stage 2 without split-K and with the non-atomic reduce
    epilogue, whose reduction skips dropped routes. Only the tile height and, at
    64 rows, the weight-load cache policy (``_bnt0``) change with the token count.
    Neither changes how a row's K sum is split.
    """
    from aiter.ops.flydsl.moe_bf16_deterministic import deterministic_bf16_moe
    from aiter.ops.flydsl.moe_kernels import (
        flydsl_kernel_name,
        get_flydsl_kernel_params,
    )

    kn1 = flydsl_kernel_name(1, "bf16", "bf16", "bf16", block_m, 128, 128)
    if block_m == 64:
        kn1 += "_bnt0"
    kn1 += "_xcd1"
    kn2 = flydsl_kernel_name(2, "bf16", "bf16", "bf16", block_m, 128, 128, "reduce")
    for kn in (kn1, kn2):
        params = get_flydsl_kernel_params(kn)
        if params is None or params.get("k_wave", 1) != 1:
            raise NotImplementedError(f"{kn} is not registered with one K wave")
    return MOEMetadata(
        functools.partial(
            _flydsl_stage1_wrapper,
            kernelName=kn1,
            activation=activation,
        ),
        functools.partial(
            _flydsl_stage2_wrapper,
            kernelName=kn2,
            # The sort leaves out dropped routes (topk_ids -1), so their rows of
            # the per-slot output are never written; the reduction skips them.
            skip_dropped_routes=True,
        ),
        block_m,
        -1,  # no split-K
        False,
        full_impl=functools.partial(
            deterministic_bf16_moe,
            kernel1=kn1,
            kernel2=kn2,
            act="silu" if activation == ActivationType.Silu else "swiglu",
        ),
    )


# Heights of the row blocks (tiles) of the gfx942 FlyDSL prefill pipeline that
# the deterministic FP8 mode runs. A workgroup computes one tile of an expert's
# routes; each row's K order, rounding and quantization are the same on every
# tile, so a token has the same bits whichever tile computes it
# (op_tests/test_moe_mxfp4_deterministic.py asserts it), and the tile is free
# to follow the token count.
#
# The quantization is the same because two pairs of quantizers give the same
# bytes, and the token count chooses within each pair:
# - Block scales (per_1x128), the Gate/Up output: the 16-row tile's Gate/Up
#   quantizes it for the Down inside the kernel, while the 32- and 64-row
#   tiles store bf16 and launch the HIP quant kernel on it
#   (dynamic_per_token_scaled_quant over the 128-wide groups of a row).
#   test_fp8_deterministic_tiles_same_bits compares the tiles.
# - PTPC (per_Token), the hidden states and the Gate/Up output:
#   dynamic_per_token_scaled_quant launches its multi-row kernel or its
#   one-row-per-block kernel by the rows and columns of the tensor (the
#   multi-row one for rows of at most 2048 elements, from 256 rows where a
#   row has more than 512) and by AITER_PER_TOKEN_QUANT_DISABLE_MULTIROW.
#   op_tests/test_quant.py compares the two byte for byte, and the prefixes
#   of the batch-invariance checks are on both sides of the row counts where
#   the kernel changes at the shape they run.
_DETERMINISTIC_FP8_BLOCK_M = (16, 32, 64)
# The shortest tile is the fastest while the experts' routes fill few of its
# rows. Measured on MI300X as GPU time of a CUDA-graph replay, at hidden 2048 x
# intermediate 768 with 32 to 256 experts and top-k 4 and 8: the 16-row tile
# wins while an expert has at most 10 routes on average (160 tokens at 128
# experts and top-k 8; with the routing of a real checkpoint it loses from 12),
# then the 32-row tile up to about 4096 routes in the batch (512 tokens at
# top-k 8), then the 64-row tile.
_DETERMINISTIC_FP8_M16_MAX_ROUTES_PER_EXPERT = 10
_DETERMINISTIC_FP8_M32_MAX_ROUTES = 4096


@functools.lru_cache(maxsize=64)
def _deterministic_fp8_tiles(model_dim, inter_dim, experts, topk, quant_type):
    """Tile height -> config of the gfx942 FlyDSL whole-graph family (the
    prefill pipeline with the default Down), for the tiles that run FP8 weights
    of this shape."""
    from aiter.ops.flydsl.fused_moe_gfx942 import Config, config_runs

    tiles = {}
    for block_m in _DETERMINISTIC_FP8_BLOCK_M:
        # The 16-row tile's Gate/Up and Down take 256 of K per stage.
        block_nk = 256 if block_m == 16 else 128
        config = Config(block_m, block_nk, block_nk, True).to_string()
        # Whether a prefill config runs a shape does not depend on the batch.
        if config_runs(config, 1, model_dim, inter_dim, experts, topk, quant_type):
            tiles[block_m] = config
    return tiles


def _deterministic_fp8_tile_order(tokens, experts, topk):
    """Tile heights in the order fused_moe(deterministic=True) tries them for a
    batch of ``tokens``; the first that runs the shape is used."""
    routes = tokens * topk
    if routes <= _DETERMINISTIC_FP8_M16_MAX_ROUTES_PER_EXPERT * experts:
        return (16, 32, 64)
    if routes <= _DETERMINISTIC_FP8_M32_MAX_ROUTES:
        return (32, 64, 16)
    return (64, 32, 16)


def _deterministic_fp8_config(tokens, model_dim, inter_dim, experts, topk, quant_type):
    """The gfx942 FlyDSL whole-graph config fused_moe(deterministic=True) runs
    for ``tokens`` tokens and FP8 weights of this shape, or None when no tile
    runs the shape.

    The token count chooses among tiles that give a token the same bits, so
    the result does not depend on it.
    """
    tiles = _deterministic_fp8_tiles(model_dim, inter_dim, experts, topk, quant_type)
    for block_m in _deterministic_fp8_tile_order(tokens, experts, topk):
        if block_m in tiles:
            return tiles[block_m]
    return None


# The prefill Gate/Up kernels address their input and their output with 32-bit
# byte offsets, and a launch takes at most this many tile blocks.
_DETERMINISTIC_FP8_GATEUP_BYTES = 1 << 32
_DETERMINISTIC_FP8_MAX_BLOCKS = 65536


def _deterministic_fp8_max_tokens(
    block_m, model_dim, inter_dim, experts, topk, quant_type
):
    """Largest token count fused_moe(deterministic=True) runs on a tile of
    ``block_m`` rows with FP8 weights. Measured on MI300X on both sides of
    each limit, with both scale schemes.

    Gate/Up reads the hidden states in FP8, [tokens, model_dim] with one byte
    an element, through one buffer. It must be smaller than 2^32 bytes: from
    2^32 bytes on, every row of the batch is wrong.

    Gate/Up writes [tokens, topk, inter_dim] in bf16, or in FP8 where it
    quantizes its own output for the Down (block scales on the 16-row tile),
    and the sort's padding routes address one row past it (token ``tokens``,
    slot ``topk``). That row must end within 2^32 bytes: past them the stores
    wrap into the first tokens' rows instead of being dropped.

    The launch grid is the sort's block capacity, and the launch fails above
    65536 blocks.
    """
    by_input = (_DETERMINISTIC_FP8_GATEUP_BYTES - 1) // model_dim
    fused = quant_type == QuantType.per_1x128 and block_m == 16
    rows = _DETERMINISTIC_FP8_GATEUP_BYTES // (inter_dim * (1 if fused else 2))
    by_output = (rows - 1) // topk - 1
    by_blocks = ((_DETERMINISTIC_FP8_MAX_BLOCKS - experts) * block_m + topk) // topk
    return min(by_input, by_output, by_blocks)


def _deterministic_fp8_unreadable_shuffle(weight):
    """How a preshuffled weight was shuffled when the gfx942 FlyDSL prefill
    kernels cannot read it, else None. They read shuffle_weight's blocks of 16
    rows, as in its (16, 16) layout, with the gate rows before the up rows.
    The layout's second number does not change the bytes of an FP8 weight,
    except in shuffle_weight's is_guinterleave packing, where only (16, 16)
    gives those bytes. A weight marked is_shuffled that carries no layout tag
    is taken to be laid out so."""
    if getattr(weight, "gate_up_interleave", False):
        return "gate and up rows interleaved"
    layout = getattr(weight, "aiter_shuffle_layout", None)
    if layout is None:
        return None
    packed = getattr(weight, "aiter_shuffle_is_guinterleave", False)
    if layout[0] != 16 or (packed and layout[1] != 16):
        return f"layout {tuple(layout)}" + (", is_guinterleave" if packed else "")
    return None


def _check_deterministic_fp8_supported(
    *,
    dtype,
    input_dtype,
    quant_type,
    q_dtype_a,
    q_dtype_a2,
    activation,
    gate_mode,
    is_shuffled,
    unreadable_shuffle,
    is_g1u1,
    doweight_stage1,
    expert_mask,
    stage2_scatter,
    a1_scale,
    a2_scale,
    block_size_M,
    tokens,
    topk,
    experts,
    model_dim,
    inter_dim,
    hidden_pad,
    intermediate_pad,
    has_bias,
    staged,
):
    """Raise NotImplementedError naming what fused_moe(deterministic=True) cannot
    run with FP8 weights (QuantType.per_1x128 or per_Token)."""
    gfx = get_gfx_runtime()
    # Asked only on gfx942, where the backend that answers it runs.
    config = (
        _deterministic_fp8_config(
            tokens, model_dim, inter_dim, experts, topk, quant_type
        )
        if gfx == "gfx942"
        else None
    )
    block_m = None if config is None else int(config.split("_", 1)[0])
    max_tokens = (
        None
        if block_m is None
        else _deterministic_fp8_max_tokens(
            block_m, model_dim, inter_dim, experts, topk, quant_type
        )
    )
    unsupported = [
        why
        for bad, why in (
            (
                input_dtype != dtypes.bf16 or dtype != dtypes.bf16,
                f"input dtype {input_dtype} / output dtype {dtype} (bf16 only)",
            ),
            (
                # Both stages quantize their activations to FP8, with the scale
                # granularity of the weights, at every token count.
                q_dtype_a not in (None, dtypes.fp8),
                f"activation dtype {q_dtype_a} (FP8 only)",
            ),
            (
                q_dtype_a2 not in (None, dtypes.fp8),
                f"stage-2 activation dtype {q_dtype_a2} (FP8 only)",
            ),
            (
                activation not in (ActivationType.Silu, ActivationType.Swiglu),
                f"activation {activation!s} (SiLU or SwiGLU only)",
            ),
            (
                gate_mode != GateMode.SEPARATED,
                f"gate_mode={gate_mode.value!r} (separated only)",
            ),
            (not is_shuffled, "w1 and w2 not both preshuffled"),
            (
                unreadable_shuffle is not None,
                (
                    f"weights preshuffled with {unreadable_shuffle} (only "
                    "shuffle_weight's 16-row blocks with the gate rows before "
                    "the up rows, as in layout (16, 16))"
                ),
            ),
            (
                # The pipeline runs the routing weight in stage 1, but that
                # has not been validated in this mode.
                not (is_g1u1 and not doweight_stage1),
                "non-g1u1 weights or doweight_stage1=True",
            ),
            (expert_mask is not None, "expert-parallel masking"),
            (stage2_scatter is not None, "stage2_scatter"),
            # The pipeline is one implementation of the whole MoE: a call of
            # fused_moe_prepare_stage2 has no stage 2 of it to take over.
            (staged, "a staged call (separate stage 2)"),
            (
                a1_scale is not None or a2_scale is not None,
                "prequantized activations",
            ),
            (has_bias, "per-expert bias"),
            (
                hidden_pad > 0 or intermediate_pad > 0,
                "hidden / intermediate padding",
            ),
            (
                # The token count picks the tile. A value that names a tile
                # would be accepted at the token counts that run it and
                # refused at the others.
                block_size_M is not None,
                (
                    f"block_size_M={block_size_M} (the token count picks the "
                    "tile; leave it unset)"
                ),
            ),
            (
                max_tokens is not None and tokens > max_tokens,
                (
                    f"{tokens} tokens (at most {max_tokens} at hidden size "
                    f"{model_dim} and intermediate size {inter_dim} with {experts} "
                    f"experts and top-k {topk}: the 32-bit offsets of the Gate/Up "
                    "input and output reach 2^32 bytes and a launch takes "
                    f"{_DETERMINISTIC_FP8_MAX_BLOCKS} tile blocks; split the batch)"
                ),
            ),
            (
                gfx == "gfx942" and config is None,
                (
                    f"hidden size {model_dim} / intermediate size {inter_dim} with "
                    f"{experts} experts and top-k {topk} (no tile of the gfx942 "
                    f"FlyDSL prefill pipeline runs this shape with {quant_type!s})"
                ),
            ),
            (gfx != "gfx942", f"FP8 weights on gfx={gfx!r} (gfx942 only)"),
        )
        if bad
    ]
    if unsupported:
        raise NotImplementedError(
            "fused_moe(deterministic=True) does not support: " + "; ".join(unsupported)
        )


def _check_deterministic_fp8_channel_scales(
    w1_scale, w2_scale, experts, model_dim, inter_dim
):
    """Raise unless the PTPC (QuantType.per_Token) weight scales can serve the
    reads of the prefill kernels: one fp32 scale per output channel of an
    expert, read by position whatever the buffer's shape, Gate/Up at
    ``expert * (2 * inter_dim) + channel`` and Down at
    ``expert * model_dim + channel``. A shorter buffer, or one of another
    dtype, would be read past its end. The backend checks the block scales of
    per_1x128 itself."""
    for name, scale, channels in (
        ("w1_scale", w1_scale, 2 * inter_dim),
        ("w2_scale", w2_scale, model_dim),
    ):
        need = experts * channels
        reads = (
            f"fused_moe(deterministic=True) with QuantType.per_Token reads {name} "
            f"as {need} float32 scales ({experts} experts x {channels} output "
            "channels, by position)"
        )
        if scale is None:
            raise ValueError(f"{reads}, got None")
        if scale.dtype != dtypes.fp32:
            raise TypeError(f"{reads}, got dtype {scale.dtype}")
        if scale.numel() < need:
            raise ValueError(
                f"{reads}, got {scale.numel()} elements in shape {tuple(scale.shape)}"
            )


def _deterministic_fp8_metadata(
    tokens, model_dim, inter_dim, experts, topk, quant_type
):
    """The gfx942 FlyDSL prefill pipeline with the default Down, at every token count.

    The default changes the pipeline with the token count and the swiglu_limit
    (CK two-stage with or without split-K, the one-stage asm kernels, FlyDSL
    whole-graph rows with an atomic Down), and the ones it selects add a
    token's top-k routes into the output with BF16 atomics, in the order the
    workgroups happen to finish; CK split-K also adds its K parts in stage 1
    with fp32 atomics. This pipeline sorts the routes by expert,
    quantizes each activation row on its own, runs both GEMMs per route row
    with one K order, rounds each route's result to bf16 into a row of its own,
    and adds a token's rows in slot order in fp32 with one more rounding to
    bf16. A token's result is then a function of its own row, its routing and
    the weights only, whatever the batch.

    No tuned row and no CK or asm kernel is consulted, so the default's tile
    choices do not apply. The token count chooses only the height of the row
    blocks (_deterministic_fp8_config), which does not change a row's result.
    """
    config = _deterministic_fp8_config(
        tokens, model_dim, inter_dim, experts, topk, quant_type
    )
    full_impl = resolve_fused_moe_impl(
        make_fused_moe_impl_kernel_name("flydsl_gfx942", config)
    )
    return MOEMetadata(
        None,
        None,
        int(config.split("_", 1)[0]),
        0,  # no split-K
        full_impl=full_impl,
    )


def _limit_row_clamps_silu(cfg, gfx, q_type, q_dtype_w) -> bool:
    """Whether the kernels a swiglu_limit table row names apply the runtime SiLU
    clamp: CK's non-split 2-stage SiLU stage 1, or a gfx942 FlyDSL whole-graph
    row whose pipeline clamps (``runs_clamped_silu``). Any other kernel would
    run the call unclamped, so such a row is rejected rather than used."""
    name1 = str(cfg.get("kernelName1", ""))
    if name1.startswith("impl__flydsl_gfx942__"):
        if gfx != "gfx942" or q_dtype_w != dtypes.fp8:
            return False
        from aiter.ops.flydsl.fused_moe_gfx942 import runs_clamped_silu

        return runs_clamped_silu(name1, q_type)
    return not (
        cfg.get("run_1stage", False)
        or int(cfg.get("ksplit", 0) or 0) > 1
        or "_silu_" not in name1
        or "Splitk" in name1
    )


def _swiglu_limit_is_active(swiglu_limit) -> bool:
    """True only when the caller asked for a finite positive clamp bound.

    ``None``, ``0.0``, and ``+inf`` are dispatch sentinels: vLLM's ROCm adapter
    sends ``0.0`` when the config limit is unset, and those calls must stay on
    CK. This is not kernel clamp encoding. Once a call is on a16wmix,
    ``runtime_swiglu_limit`` maps a SwiGLU ``None``/``0.0`` to 7.0 (only ``+inf``
    turns that clamp off). Rerouting those sentinels would start clamping
    existing SwiGLU callers at 7, so they must not count as active here.
    """
    if swiglu_limit is None:
        return False
    try:
        value = float(swiglu_limit)
    except (TypeError, ValueError):
        return False
    return math.isfinite(value) and value > 0.0


# a16wmix gemm1 clamps SwiGLU natively and SiLU via clamp_gate_up then
# silu_mul_batch (the shared helper stays unclamped for mixed_moe).
_A16WMIX_BF16_ACTIVATIONS = (ActivationType.Silu, ActivationType.Swiglu)
# The port's only arch split is gfx942 vs everything else (gfx950 16x16x32
# MFMA, buffer_atomic_pk_add_bf16). gfx90a compiles with
# "s_waitcnt is not supported on target arch 'gfx90a'". Same CDNA pair as the
# a16w4 FlyDSL guard below.
_A16WMIX_BF16_ARCHS = ("gfx942", "gfx950")


def _can_reroute_bf16_to_a16wmix(
    *,
    gfx,
    model_dim,
    inter_dim,
    dtype,
    q_dtype_a,
    q_dtype_w,
    q_type,
    activation,
    is_shuffled,
    use_g1u1,
    doweight_stage1,
    swiglu_limit,
    has_stage1_bias,
    hidden_pad,
    intermediate_pad,
):
    """Whether untuned/CK BF16 QuantType.No can take the a16wmix a16w16 port.

    Not a default-path swap: ``None`` / ``0.0`` / ``+inf`` stay on CK, so
    existing callers stay bit-identical. The finite limit is the gate; there is
    no ``AITER_*`` override. Weights must be preshuffled; a16wmix consumes
    shuffle_weight (16,16). ``gfx`` is the live device from
    ``get_gfx_runtime()``.
    """
    # gfx90a and RDNA must not fall through to the gfx950 compile path.
    if gfx not in _A16WMIX_BF16_ARCHS:
        return False
    if not (
        dtype == dtypes.bf16
        and q_type == QuantType.No
        and q_dtype_a == dtypes.bf16
        and q_dtype_w == dtypes.bf16
        and activation in _A16WMIX_BF16_ACTIVATIONS
        and use_g1u1
        and is_shuffled
        and not doweight_stage1
        and not has_stage1_bias
        and not hidden_pad
        and not intermediate_pad
        and model_dim % 128 == 0
        and inter_dim % 128 == 0
    ):
        return False
    return _swiglu_limit_is_active(swiglu_limit)


# Larger batches reach the pair when no single-stage kernel applies or a
# SiLU clamp is requested. Size M tiles by the mean routes per expert.
_PT_FP8_FEW_TOKENS = 16


# M tiles the per_Token fp8 `_pt` kernels are registered with; a caller
# ``block_size_M`` has to be one of them.
_PT_FP8_TILE_M = (32, 64, 128)


def _pt_fp8_untuned_kernels(
    token, topk, expert, inter_dim, block_size_M=None, dtype=dtypes.bf16
):
    """FlyDSL per_Token fp8 (`_pt`) pair for an untuned call.

    Returns ``(kernelName1, kernelName2, tile_m)``. Stage 2 defaults to atomic
    scatter with the widest K tile dividing ``inter_dim``. For small batches
    stage 1 widens its N tile with ``inter_dim``. Larger batches size the M
    tile by the mean number of routes per expert. An explicit ``block_size_M``
    pins that tile and the sort block. Both stages write the call's ``dtype``.
    """
    tile_k = 256 if inter_dim % 256 == 0 else 128
    out = "f16" if dtype == dtypes.fp16 else "bf16"
    name1 = f"flydsl_moe1_afp8_wfp8_{out}_t{{}}_pt".format
    name2 = f"flydsl_moe2_afp8_wfp8_{out}_t{{}}_pt".format
    few = token <= _PT_FP8_FEW_TOKENS
    rows = token * topk / expert
    if block_size_M is not None:
        tile_m = int(block_size_M)
    elif few or rows <= 32:
        tile_m = 32
    elif rows <= 64:
        tile_m = 64
    else:
        tile_m = 128
    if tile_m == 32:
        if few:
            tile_n = 128 if inter_dim >= 2048 else 64
            stage1 = f"32x{tile_n}x256_w3"
        else:
            stage1 = "32x64x256_w4"
        return name1(stage1), name2(f"32x128x{tile_k}_atomic"), 32
    if tile_m == 64:
        return name1("64x128x256_w3"), name2(f"64x128x{tile_k}_atomic"), 64
    nt = "_bnt0" if rows >= 256 else ""
    return (
        name1(f"128x128x256_w3{nt}"),
        name2(f"128x128x{tile_k}_atomic_bnt2"),
        128,
    )


def _pt_fp8_require_tiles(model_dim, inter_dim, block_size_M):
    """Raise for a call the per_Token fp8 `_pt` pair has no tiles for.

    Stage 1 can read a K128 tail directly or zero-pad it to K256. Stage 2
    needs whole 128-wide K tiles and whole 128-column output tiles. A
    caller ``block_size_M`` sizes the sort, so it has to be an M tile.
    """
    if model_dim % 128 or inter_dim % 128:
        raise ValueError(
            "fused_moe: per_Token fp8 2-stage on gfx950 needs model_dim and "
            f"inter_dim multiples of 128, got model_dim={model_dim}, "
            f"inter_dim={inter_dim}"
        )
    if block_size_M is not None and int(block_size_M) not in _PT_FP8_TILE_M:
        raise ValueError(
            "fused_moe: per_Token fp8 2-stage on gfx950 supports block_size_M "
            f"{_PT_FP8_TILE_M}, got {block_size_M}"
        )


# Shapes (the tuned-row keys without the token count) whose untuned FlyDSL
# fallback this process reported.
_untuned_flydsl_reported = set()


def _warn_untuned_flydsl(keys, fallback: str) -> None:
    """Report an untuned FlyDSL fallback once per shape and process:
    get_2stage_cfgs runs once per padded token count."""
    shape = keys[:2] + keys[3:]  # keys[2] is the token count
    if shape in _untuned_flydsl_reported:
        logger.debug(f"[fused_moe] no tuned FlyDSL config for {keys}, using {fallback}")
        return
    _untuned_flydsl_reported.add(shape)
    logger.warning(
        f"[fused_moe] no tuned FlyDSL config for {keys}, using {fallback}. "
        f"(Reported once per shape; other untuned token counts are not logged.)"
    )


# Set while a staged call (fused_moe_prepare_stage2, i.e. a stage-2 override)
# resolves its config on a row that names a whole-MoE implementation. It is
# not an argument of get_2stage_cfgs: aiter.moev2 mirrors that argument list
# and never sees a staged call. _staged_2stage_cfgs is its only writer and has
# its own cache, so the cache of get_2stage_cfgs never holds a staged result.
_staged_lookup = contextvars.ContextVar("aiter_moe_staged_lookup", default=False)


@functools.lru_cache(maxsize=256)
def _staged_2stage_cfgs(*args, **kwargs):
    """get_2stage_cfgs for a staged call. A whole-MoE implementation has no
    separate stage 2: a gfx942 per_1x128 row gives the call its CK block-scale
    pair, and every other such row resolves as in get_2stage_cfgs."""
    token = _staged_lookup.set(True)
    try:
        return _get_2stage_cfgs_uncached(*args, **kwargs)
    finally:
        _staged_lookup.reset(token)


def _gfx942_blockscale_ck_cfg(cfg, model_dim, inter_dim, activation, doweight_stage1):
    """The CK block-scale 2-stage pair for a gfx942 per_1x128 call that its tuned
    FlyDSL row cannot run, as a tuned config: the CK kernels of these shapes'
    tuned rows before they named FlyDSL (16-row blocks where the K-256 tile
    divides model_dim and inter_dim, else 64-row blocks), not the untuned
    default (64-row blocks from 33 tokens up). None when CK has no instance for
    the call."""
    act = {ActivationType.Silu: "silu", ActivationType.Gelu: "gelu"}.get(activation)
    if act is None or model_dim % 128 != 0 or inter_dim % 128 != 0:
        return None
    if model_dim % 256 == 0 and inter_dim % 256 == 0:
        tile, block_m = "256x16x128x256_1x4_MulABScaleExpertWeightA8W8blkscale_v1", 16
    else:
        tile, block_m = "256x64x128x128_1x4_MulABScaleExpertWeightA8W8blkscale_v3", 64
    weight1 = int(bool(doweight_stage1))
    stem = f"{tile}_Nswizzle0_Quant4_MulRoutedWeight"
    return dict(
        cfg,
        kernelName1=f"moe_ck2stages_gemm1_{stem}{weight1}_{act}_F8_F8_B16",
        kernelName2=f"moe_ck2stages_gemm2_{stem}{1 - weight1}_F8_F8_B16",
        block_m=block_m,
        ksplit=0,
        run_1stage=False,
    )


def _blockscale_fallback_name(ck_cfg):
    """What a log line says a call gets in place of its FlyDSL block-scale row."""
    if ck_cfg is None:
        return "default heuristics"
    return f"the CK block-scale pair (block_m={ck_cfg['block_m']})"


def _mxfp8_unsupported(
    gate_mode, gate_up_interleave, is_shuffled, use_g1u1, doweight_stage1, dtype
):
    return ValueError(
        "MXFP8 MoE (per_1x32, fp8 weights) runs only on FlyDSL, which needs "
        f"gate_mode={GateMode.INTERLEAVE.value!r} with a gate/up-interleaved "
        "preshuffled w1, gated (g1u1) weights, doweight_stage1=False and a "
        f"bf16 or fp16 output; got gate_mode={gate_mode.value!r}, "
        f"w1 gate_up_interleave={gate_up_interleave}, is_shuffled={is_shuffled}, "
        f"use_g1u1={use_g1u1}, doweight_stage1={doweight_stage1}, dtype={dtype}"
    )


def _fp8_gate_up_error(
    q_dtype_w,
    gate_mode,
    gate_up_interleave,
    is_shuffled,
    use_g1u1,
    doweight_stage1,
    dtype,
):
    if q_dtype_w == dtypes.fp8:
        return _mxfp8_unsupported(
            gate_mode, gate_up_interleave, is_shuffled, use_g1u1, doweight_stage1, dtype
        )
    return ValueError(
        "MXFP4 MoE with fp8 activations (per_1x32) on gfx950 has no kernel for "
        "separated gate/up here; it needs "
        f"gate_mode={GateMode.INTERLEAVE.value!r} with a gate/up-interleaved "
        "preshuffled w1. Interleave gate/up, or use bf16 activations "
        f"(quant_dtype_a=dtypes.bf16); got gate_mode={gate_mode.value!r}, "
        f"w1 gate_up_interleave={gate_up_interleave}, is_shuffled={is_shuffled}, "
        f"use_g1u1={use_g1u1}, doweight_stage1={doweight_stage1}, dtype={dtype}"
    )


# NOTE: aiter.moev2 (under development, not graduated) keeps a copy of this logic for
# the kernel families its paths cover (listed in aiter/moev2/README.md): the tuned
# lookup, row checks and log lines in aiter/moev2/dispatch/resolver.py, each default
# branch in aiter/moev2/dispatch/ranking.py. Mirror changes there or coordinate with the
# moev2 owners (@qli88), then run the tests/moe_dispatch checks in aiter/moev2/README.md.
@functools.lru_cache(maxsize=2048)
def get_2stage_cfgs(
    token,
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
    hidden_pad,
    intermediate_pad,
    is_shuffled=True,
    gate_mode=GateMode.SEPARATED.value,
    is_ep=False,
    has_stage1_bias=False,
    has_stage2_bias=False,
    situ_beta=1.0,
    situ_linear_beta=1.0,
    swiglu_limit=None,
    opus_weights_shuffled=None,
    gate_up_interleave=None,
    config_file=None,
    _disable_inline_sort=False,
    q_dtype_a2=None,
    input_dtype=None,
    has_stage2_scatter=False,
    has_activation_scales=False,
    has_num_local_tokens=False,
    _exclude_mxmoe=False,
    _has_input_activation_scales=False,
    has_global_scale=False,
    _exclude_flydsl_blockscale=False,
    block_size_M=None,
):
    gate_mode = GateMode(gate_mode)
    if q_dtype_w == dtypes.fp4x2 and has_global_scale:
        from aiter.ops.moe_nvfp4 import _fused_moe_nvfp4

        if has_stage2_scatter:
            raise ValueError("NVFP4 fused_moe: stage2_scatter is not supported")
        return MOEMetadata(None, None, 32, 0, full_impl=_fused_moe_nvfp4)
    cktile_mxfp4_unsafe = q_dtype_w == dtypes.fp4x2 and inter_dim % 256 != 0
    if q_type in RUNTIME_SILU_LIMIT_QUANT_TYPES and activation == ActivationType.Silu:
        swiglu_limit = normalize_swiglu_limit(swiglu_limit)
    flydsl_can_take_over = _can_reroute_mxfp4_to_flydsl(
        model_dim=model_dim,
        inter_dim=inter_dim,
        dtype=dtype,
        q_dtype_a=q_dtype_a,
        q_dtype_w=q_dtype_w,
        q_type=q_type,
        activation=activation,
        is_shuffled=bool(opus_weights_shuffled),
        use_g1u1=use_g1u1,
        doweight_stage1=doweight_stage1,
        gate_mode=gate_mode,
        gate_up_interleave=gate_up_interleave,
    )
    if activation == ActivationType.Relu2:
        if use_g1u1:
            raise NotImplementedError(
                "ActivationType.Relu2 is gate-only (non-gated) and does not "
                "support use_g1u1=True; pass use_g1u1=False."
            )
        if doweight_stage1:
            raise NotImplementedError(
                "ActivationType.Relu2 CK-Tile stage1 instances are generated "
                "with MulRoutedWeight=False; doweight_stage1=True is not "
                "supported and would silently drop routed weights."
            )
        if has_stage1_bias or has_stage2_bias:
            raise NotImplementedError(
                "ActivationType.Relu2 CK-Tile path does not support "
                "per-expert bias (has_stage1_bias/has_stage2_bias); the "
                "returned metadata hardcodes has_bias=False."
            )
        if gate_mode != GateMode.SEPARATED:
            raise NotImplementedError(
                "ActivationType.Relu2 CK-Tile stage1 instance "
                "(kFFN_gemm1_gate_only) only supports the gate-only/"
                f"separated weight layout; gate_mode={gate_mode.value!r} "
                "is not supported."
            )
        _RELU2_SUPPORTED_QUANT_TYPES = (
            QuantType.No,
            QuantType.per_1x32,
            QuantType.per_Tensor,
        )
        if q_type not in _RELU2_SUPPORTED_QUANT_TYPES:
            raise NotImplementedError(
                "ActivationType.Relu2 only supports q_type in "
                f"{[t.name for t in _RELU2_SUPPORTED_QUANT_TYPES]!r}; "
                f"q_type={q_type!r} (e.g. per_1x128 FP8 blockscale) has no "
                "validated ReLU2 kernel instance."
            )
        if q_type == QuantType.per_1x32:
            if q_dtype_w != dtypes.fp4x2:
                raise NotImplementedError(
                    "ActivationType.Relu2 CK-Tile path (q_type=per_1x32) only "
                    f"supports q_dtype_w=fp4x2; q_dtype_w={q_dtype_w!r} is not "
                    "a validated ReLU2 weight dtype."
                )
            _unsupported_reasons = []
            if use_g1u1:
                _unsupported_reasons.append("use_g1u1=True (expected False)")
            if q_dtype_a != dtypes.bf16:
                _unsupported_reasons.append(f"q_dtype_a={q_dtype_a!r} (expected bf16)")
            if dtype != dtypes.bf16:
                _unsupported_reasons.append(f"dtype={dtype!r} (expected bf16)")
            if has_stage2_scatter:
                _unsupported_reasons.append("has_stage2_scatter=True (expected False)")
            if has_activation_scales:
                _unsupported_reasons.append(
                    "has_activation_scales=True (expected False)"
                )
            if not bool(opus_weights_shuffled):
                _unsupported_reasons.append(
                    "opus_weights_shuffled=False (expected True)"
                )
            if _unsupported_reasons:
                raise NotImplementedError(
                    "ActivationType.Relu2 CK-Tile path (q_type=per_1x32, "
                    "q_dtype_w=fp4x2) has no validated kernel instance for this "
                    f"configuration: {', '.join(_unsupported_reasons)}."
                )
        elif q_type == QuantType.per_Tensor:
            _gfx = get_gfx_runtime()
            if _gfx != "gfx950":
                raise NotImplementedError(
                    "ActivationType.Relu2 CK-Tile path (q_type=per_Tensor) is "
                    f"only validated on gfx950; current arch={_gfx!r} has no "
                    "validated ReLU2 per-tensor FP8 kernel instance."
                )
            if q_dtype_a != dtypes.fp8 or q_dtype_w != dtypes.fp8:
                raise NotImplementedError(
                    "ActivationType.Relu2 CK-Tile path (q_type=per_Tensor) only "
                    f"supports FP8 activations and weights; q_dtype_a={q_dtype_a!r}, "
                    f"q_dtype_w={q_dtype_w!r} has no validated ReLU2 per-tensor "
                    "kernel instance (e.g. INT8 is not covered)."
                )
    # Configs are keyed on (gfx, cu_num, ...) so archs that share a cu_num
    # (e.g. gfx950 vs gfx1250, both report 256 CU) don't collide. Legacy CSVs
    # without a `gfx` column are backfilled from cu_num at load time via
    # ``_ensure_gfx_column`` (see gfx_from_cu_num).
    _INDEX_COLS = [
        "gfx",
        "cu_num",
        "token",
        "model_dim",
        "inter_dim",
        "expert",
        "topk",
        "act_type",
        "dtype",
        "q_dtype_a",
        "q_dtype_w",
        "q_type",
        "use_g1u1",
        "doweight_stage1",
    ]
    if config_file is not None:
        _INDEX_COLS.extend(
            ["shared_expert_id", "hidden_pad", "intermediate_pad", "gate_mode"]
        )

    # NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
    # Please do not modify this code without coordinating with the moev2 owners
    # (@qli88). See aiter/moev2/README.md.
    # Tuned tables are read with aiter.moev2.dispatch.tuned's reader.
    def get_cfg_2stages(tune_file, tag=None):
        return moev2_tuned.read_table(
            tune_file, _INDEX_COLS, config_file is not None, tag
        )

    global cfg_2stages, cfg_2stages_stage2_fp8
    tune_file = config_file or AITER_CONFIGS.AITER_CONFIG_FMOE_FILE
    config_path = os.path.dirname(tune_file)
    untune_file = os.path.join(config_path, "untuned_fmoe.csv")
    profile_file = os.path.join(config_path, "profile_fmoe.csv")
    if config_file is None:
        if cfg_2stages is None:
            cfg_2stages = get_cfg_2stages(tune_file)
        active_cfg_2stages = cfg_2stages
    else:
        active_cfg_2stages = cfg_2stages_by_file.get(tune_file)
        if active_cfg_2stages is None:
            active_cfg_2stages = get_cfg_2stages(tune_file)
            cfg_2stages_by_file[tune_file] = active_cfg_2stages
    cu_num = get_cu_num()
    gfx = get_gfx_runtime()
    keys = (
        gfx,
        cu_num,
        token,
        model_dim,
        inter_dim,
        expert,
        topk,
        activation,
        str(dtype),
        str(q_dtype_a),
        str(q_dtype_w),
        str(q_type),
        use_g1u1,
        doweight_stage1,
    )
    keys_disabled = (
        gfx,
        cu_num,
        token,
        model_dim,
        inter_dim,
        expert,
        topk,
        _ACT_TYPE_DISABLED_KEY,
        str(dtype),
        str(q_dtype_a),
        str(q_dtype_w),
        str(q_type),
        use_g1u1,
        doweight_stage1,
    )
    if config_file is not None:
        fhmoe_keys = (expert - 1, hidden_pad, intermediate_pad, str(gate_mode))
        keys += fhmoe_keys
        keys_disabled += fhmoe_keys
    row_keys = keys

    def MainFunc():
        with open(untune_file, "a") as f:
            if os.path.getsize(untune_file) == 0:
                f.write(
                    "token,model_dim,inter_dim,expert,topk,act_type,dtype,q_dtype_a,q_dtype_w,q_type,use_g1u1,doweight_stage1"
                )
            q_dtype_ws = q_dtype_w if q_dtype_w != torch.uint32 else "torch.int4"
            f.write(
                f"\n{token},{model_dim},{inter_dim},{expert},{topk},{activation},{dtype},{q_dtype_a},{q_dtype_ws},{q_type},{int(use_g1u1)},{int(doweight_stage1)}"
            )
        logger.info("\033[34m Start tuning fmoe")
        os.system(  # nosec B605
            f"{PY} {AITER_CSRC_DIR}/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py -i {untune_file} -o {tune_file} -o2 {profile_file} --last"
        )

    def FinalFunc():
        logger.info(
            f"[Hint] tuned configs are saved in {tune_file}, you can set AITER_CONFIG_FMOE to this file to use tuned configs"
        )
        logger.info("\033[0m")

    def _lookup_padded_cfg(c2s):
        if not c2s or not intermediate_pad or config_file is not None:
            return None
        primary, fallback = c2s
        padded = keys[:7] + (str(activation),) + keys[8:] + (intermediate_pad,)
        result = primary.get(padded, None)
        if result is None:
            result = fallback.get(keys_disabled + (intermediate_pad,), None)
        return result

    def _lookup_cfg(c2s):
        """Return the row for `keys` and the token tier of that row."""
        if not c2s:
            return None, None
        primary, fallback = c2s
        lookup_keys = keys[:7] + (str(activation),) + keys[8:]
        tier = token
        result = primary.get(lookup_keys, None)
        if result is None and config_file is None:
            result = fallback.get(keys_disabled, None)
        # Tier fallback: if current tier not found, try smaller tiers in descending order
        if result is None and config_file is None and token > _PADDED_M_TIERS[0]:
            tier_idx = _PADDED_M_TIERS.index(token) if token in _PADDED_M_TIERS else -1
            for fallback_tier in reversed(_PADDED_M_TIERS[:tier_idx]):
                tier = fallback_tier
                # keys layout: (gfx, cu_num, token, ...); replace token (idx 2).
                keys_fb = lookup_keys[:2] + (fallback_tier,) + lookup_keys[3:]
                keys_fb_disabled = (
                    keys_disabled[:2] + (fallback_tier,) + keys_disabled[3:]
                )
                result = primary.get(keys_fb, None)
                if result is None:
                    result = fallback.get(keys_fb_disabled, None)
                if result is not None:
                    break
        return result, tier

    padded_cfg = _lookup_padded_cfg(active_cfg_2stages)
    if padded_cfg is not None:
        cfg, cfg_tier = padded_cfg, token
    else:
        cfg, cfg_tier = _lookup_cfg(active_cfg_2stages)
    # The table the row comes from: the swiglu_limit table when it has one.
    cfg_tables = active_cfg_2stages
    limit_tag = (
        swiglu_limit_tag(swiglu_limit)
        if config_file is None
        and q_type in RUNTIME_SILU_LIMIT_QUANT_TYPES
        and activation == ActivationType.Silu
        else ""
    )
    if limit_tag:
        limit_tune_file = AITER_CONFIGS.AITER_CONFIG_FMOE_SWIGLU_LIMIT_FILE
        # Rows tuned by gemm_moe_tune.py --swiglu_limit, tagged with the limit.
        limit_cfgs = cfg_2stages_by_limit_tag.get((limit_tune_file, limit_tag))
        if limit_cfgs is None:
            limit_cfgs = get_cfg_2stages(limit_tune_file, tag=limit_tag)
            cfg_2stages_by_limit_tag[(limit_tune_file, limit_tag)] = limit_cfgs
        limit_cfg, limit_tier = _lookup_cfg(limit_cfgs)
        if limit_cfg is not None:
            if not _limit_row_clamps_silu(limit_cfg, gfx, q_type, q_dtype_w):
                raise ValueError(
                    "Incompatible runtime SiLU limit tuning row "
                    f"{limit_cfg.get('kernelName1')!r}: its kernels do not apply "
                    "swiglu_limit; retune with non-split CK SiLU instances or a "
                    "gfx942 FlyDSL config whose pipeline clamps"
                )
            cfg, cfg_tier, cfg_tables = limit_cfg, limit_tier, limit_cfgs
        else:
            logger.info(
                f"[fused_moe] no row for {keys} with {limit_tag}; using default config"
            )

    def _replaced_ck_row():
        """The tuned CK two-stage row that the row of this call replaced, kept
        in the row's table under flydsl_fallback_tag (at the row's tier), or
        None when the table keeps none."""
        from_limit_table = cfg_tables is not active_cfg_2stages
        table_file = limit_tune_file if from_limit_table else tune_file
        tag = flydsl_fallback_tag(limit_tag if from_limit_table else "")
        replaced_tables = cfg_2stages_by_limit_tag.get((table_file, tag))
        if replaced_tables is None:
            replaced_tables = get_cfg_2stages(table_file, tag=tag)
            cfg_2stages_by_limit_tag[(table_file, tag)] = replaced_tables
        row, tier = _lookup_cfg(replaced_tables)
        if (
            row is None
            or tier != cfg_tier
            or not str(row.get("kernelName1", "")).startswith("moe_ck2stages")
        ):
            return None
        return dict(row)

    def tuned_for_activation(tables):
        """Whether ``tables`` hold the row under the call's own activation:
        a row found only through the act_type-agnostic table is not. Only the
        kind of key that gave the row counts: with the call's intermediate_pad
        for a row keyed on it, without it for any other."""
        if not tables:
            return False
        exact = row_keys[:2] + (cfg_tier,) + row_keys[3:7] + (str(activation),)
        exact += row_keys[8:]
        if pad_keyed_row:
            exact += (intermediate_pad,)
        return exact in tables[0]

    # FP8 wins when both are set, as in _flydsl_v2_stage2_wrapper.
    route_rows_switch = None
    if _flydsl_stage2_fp8_enabled():
        route_rows_switch = "AITER_FLYDSL_STAGE2_FP8=1"
    elif _mxfp4_intermediate_enabled():
        route_rows_switch = "AITER_MXFP4_INTERMEDIATE=1"
    if config_file is None and not limit_tag and route_rows_switch:
        # Rows that are fastest when stage 2 writes FP8 or MXFP4 route rows, e.g.
        # a FlyDSL `reduce` row for a shape whose main row is a one-stage kernel.
        if cfg_2stages_stage2_fp8 is None:
            # Exact act_type only: through the act_type-agnostic dict, a Silu row
            # would replace the main row of another activation.
            cfg_2stages_stage2_fp8 = (
                get_cfg_2stages(AITER_CONFIGS.AITER_CONFIG_FMOE_STAGE2_FP8_FILE)[0],
                {},
            )
        fp8_cfg, fp8_tier = _lookup_cfg(cfg_2stages_stage2_fp8)
        # A row of a smaller token tier does not replace a row of this tier.
        if fp8_cfg is not None and (cfg is None or fp8_tier >= cfg_tier):
            logger.info(
                f"[fused_moe] {route_rows_switch}: using the stage2 FP8 row for {keys}"
            )
            cfg = fp8_cfg
    if (
        cfg is None
        and config_file is None
        and os.environ.get("AITER_ONLINE_TUNE", "0") == "1"
    ):
        lock_name = re.sub(r"[^\w.\-]", "_", str(keys))
        lock_path = os.path.join(bd_dir, f"lock_fmoe_tune_{lock_name}")
        mp_lock(lock_path, MainFunc=MainFunc, FinalFunc=FinalFunc)
        cfg_2stages = get_cfg_2stages(tune_file)
        cfg, _ = _lookup_cfg(cfg_2stages)
        if cfg is None:
            logger.warning(f"Fmoe tuning not support for {keys}")
    pad_keyed_row = cfg is not None and cfg is padded_cfg
    if pad_keyed_row:
        keys += (intermediate_pad,)

    # A padded call (stored inter_dim, zero-filled intermediate_pad) can reuse a
    # row tuned at the logical width, but only a FLAT or EMSORT MXFP4 SiLU/GELU
    # 1-stage row: fmoe_g1u1 launches those over the logical columns and strides
    # over the stored ones. Every other kernel, including POST_REDUCE and the
    # Situv2/SwiGLU tiles, computes over the full stored width it was tuned for.
    if (
        cfg is None
        and config_file is None
        and intermediate_pad
        and active_cfg_2stages
        and q_type == QuantType.per_1x32
        and q_dtype_w == dtypes.fp4x2
        and activation in (ActivationType.Silu, ActivationType.Gelu)
    ):
        logical_keys = (
            keys[:4]
            + (inter_dim - intermediate_pad,)
            + keys[5:7]
            + (str(activation),)
            + keys[8:]
        )
        logical_cfg = active_cfg_2stages[0].get(logical_keys)
        if (
            logical_cfg is not None
            and logical_cfg.get("run_1stage") == 1
            and AsmMoeMode(int(logical_cfg.get("flat", 0)))
            in (AsmMoeMode.NO_SORT, AsmMoeMode.EMSORT)
        ):
            cfg = logical_cfg
            logger.info(
                f"[fused_moe] using the FLAT/EMSORT row tuned at inter_dim="
                f"{inter_dim - intermediate_pad} for {keys} with "
                f"intermediate_pad={intermediate_pad}"
            )

    if cfg is not None:
        kn1 = str(cfg.get("kernelName1", "") or "").strip()
        kn2 = str(cfg.get("kernelName2", "") or "").strip()
        # Invalid MXMOE names must fail before a backend/layout check can
        # silently discard the row and substitute a heuristic kernel.
        parsed_g1 = _parse_mxfp4_g1_kname(kn1) if _is_mxfp4_kname(kn1) else None
        if (
            parsed_g1 is not None
            and _opus_a8w4.is_opus_a8w4_stage2_kernel(kn2)
            and q_dtype_a2 not in (None, dtypes.fp8)
        ):
            # The existing A8W4 heuristic fallback consumes FP8 intermediate.
            # Discarding this row cannot satisfy a different explicit request.
            raise NotImplementedError(
                f"No fallback backend for MXMOE -> OPUS supports requested intermediate precision {q_dtype_a2}; requires FP8"
            )
        if (
            parsed_g1 is not None
            and _opus_a8w4.is_opus_a8w4_stage2_kernel(kn2)
            and input_dtype == dtypes.fp8
            and not _has_input_activation_scales
        ):
            raise ValueError(
                "MXFP8 input requires original per-token E8M0 activation scales"
            )
        has_opus = kn1.startswith("opus_") or kn2.startswith("opus_")
        # fp8 activations only: no kernel reads interleaved a4w4 weights (CK reads
        # them wrong too), and the a16w4 rows have their own layout check below.
        layout_family, layout_mismatch = None, None
        if q_type == QuantType.per_1x32 and q_dtype_a == dtypes.fp8:
            if kn1.startswith("flydsl_moe1_"):
                layout_family = "FlyDSL"
                layout_mismatch = _flydsl_stage1_layout_mismatch(
                    kn1, gate_mode, gate_up_interleave
                )
            elif kn1.startswith("opus_moe1_"):
                layout_family = "Opus"
                layout_mismatch = _opus_a8w4_stage1_layout_mismatch(
                    gate_mode, gate_up_interleave
                )
        if opus_weights_shuffled is None:
            opus_weights_shuffled = is_shuffled
        if has_opus and not opus_weights_shuffled:
            cfg = None
            logger.warning(
                f"[fused_moe] discarding Opus tuned config for {keys}: "
                "both w1 and w2 must be marked is_shuffled=True; using default "
                "heuristics"
            )
        elif kn1.startswith("opus_") and activation not in (
            ActivationType.Silu,
            ActivationType.Swiglu,
            ActivationType.Situv2,
        ):
            cfg = None
            logger.warning(
                f"[fused_moe] discarding Opus tuned config for unsupported "
                f"activation {activation}; using default heuristics"
            )
        elif (
            kn1.startswith("flydsl_") or kn2.startswith("flydsl_")
        ) and activation not in (
            ActivationType.Silu,
            ActivationType.Swiglu,
            ActivationType.Situv2,
        ):
            cfg = None
            logger.warning(
                f"[fused_moe] discarding FlyDSL tuned config for unsupported "
                f"activation {activation}; using default heuristics"
            )
        elif (
            q_type == QuantType.per_Token
            and q_dtype_a == q_dtype_w == dtypes.fp8
            and (kn1.endswith("_pt") or kn2.endswith("_pt"))
            and (
                activation == ActivationType.Situv2
                or (activation == ActivationType.Swiglu and not kn1.endswith("_pt"))
            )
        ):
            # A SiLU row can match through the activation-agnostic lookup.
            # Only the _pt first stage handles a runtime SwiGLU clamp.
            # SiTUv2 is outside the per-token FlyDSL path.
            logger.warning(
                f"[fused_moe] discarding per-token FP8 config for {activation}; "
                "using default heuristics"
            )
            cfg = None
        elif kn1.startswith("flydsl_moe1_abf16_") and (
            gate_mode == GateMode.INTERLEAVE
            or gate_up_interleave is True
            or (
                (has_stage1_bias or has_stage2_bias)
                and not _a16w4_flydsl_row_takes_bias(
                    gfx,
                    kn1,
                    kn2,
                    activation,
                    has_stage2_bias,
                    opus_weights_shuffled,
                    dtype,
                    doweight_stage1,
                )
            )
        ):
            # The row key omits bias and gate/up layout. Only the A16W4
            # SwiGLU kernels can take a bias, and stage 1 reads separated
            # weights even for a match through the activation-disabled lookup.
            cfg = None
            logger.warning(
                "[fused_moe] discarding a16w4 FlyDSL tuned config for a call with "
                "per-expert bias or interleaved gate/up weights; using default "
                "heuristics"
            )
        elif kn1.startswith("flydsl_moe1_abf16_wfp4_") and activation not in (
            ActivationType.Swiglu,
            ActivationType.Situv2,
        ):
            # The a16w4 operand preparation keeps A in bf16 only for SiTUv2 and
            # the Swiglu shapes re-routed off CK-Tile (_is_a16w4_* above the
            # metadata lookup). Any other activation matching this row through
            # the activation-disabled fallback takes the generic per_1x32 prep,
            # which quantizes A to packed fp4x2 + e8m0 scales and hands them to
            # the bf16 stage-1 wrapper -- a launch-boundary dtype/shape
            # mismatch. Keep the route the call had without a row.
            cfg = None
            logger.warning(
                f"[fused_moe] discarding a16w4 FlyDSL tuned config for "
                f"activation {activation}: the bf16 operand preparation "
                "supports only Swiglu and SiTUv2; using default heuristics"
            )
        elif (
            kn1.startswith("flydsl_moe1_abf16_wfp4_")
            and block_size_M is not None
            and int(block_size_M) != int(cfg["block_m"])
        ):
            # moe_sorting runs with the caller's block_size_M, which is not part of
            # the row key. Stage 1 takes its tile from the kernel name and checks
            # nothing; stage 2 then raises "sorting layout mismatch". CK-Tile gets
            # block_m at call time, so these calls keep the route they had without
            # a row. The a16w4 prefix leaves a16w16 rows to their ValueError guard.
            logger.warning(
                f"[fused_moe] discarding a16w4 FlyDSL tuned config: block_size_M="
                f"{block_size_M} differs from the row's block_m={cfg['block_m']}; "
                "using default heuristics"
            )
            cfg = None
        elif layout_mismatch:
            # The row key has no gate_mode: a row tuned for one gate/up layout
            # would read the other's w1 rows.
            logger.warning(
                f"[fused_moe] discarding {layout_family} tuned config for {keys}: "
                f"{layout_mismatch}; using default heuristics"
            )
            cfg = None
        elif _disable_inline_sort and _is_inline_sort_cfg(kn1, kn2):
            cfg = None
            logger.warning("[fused_moe] discarding tuned inline-sort config")
        elif _is_inline_sort_cfg(kn1, kn2):
            inline_metadata = _make_mxfp4_metadata(
                kn1,
                kn2,
                gate_mode,
                cfg.get("ksplit", 0),
                block_m=cfg.get("block_m", BLOCK_SIZE_M),
                run_1stage=cfg.get("run_1stage", False),
                has_stage1_bias=has_stage1_bias,
                has_stage2_bias=has_stage2_bias,
            )
            if not _is_mxfp4_inline_sort(inline_metadata):
                cfg = None
                _disable_inline_sort = True
                logger.warning(
                    "[fused_moe] discarding tuned inline-sort config with "
                    "incomplete metadata"
                )

    if (
        cfg is not None
        and cfg.get("run_1stage", False)
        and kn1.startswith("_ZN5aiter")
        and activation == ActivationType.Situv2
        and q_type == QuantType.per_1x32
        and q_dtype_w == dtypes.fp4x2
    ):
        if is_shuffled:
            if not opus_weights_shuffled:
                raise ValueError(
                    "SiTUv2 MXFP4 requires both w1 and w2 to use the same "
                    "preshuffled weight layout"
                )
            if gate_mode != GateMode.SEPARATED or gate_up_interleave is True:
                raise ValueError("SiTUv2 MXFP4 requires separated preshuffled weights")
        if is_shuffled and "pertokenMXfp4Fp8_g1u1_novs_situv2" not in kn1:
            cfg = None
            logger.warning(
                "[fused_moe] discarding 1-stage SiTUv2 ASM config for preshuffled "
                "MXFP4 weights; using the two-stage layout-compatible path"
            )
        elif (
            situ_beta != DEFAULT_SITUV2_BETA
            or situ_linear_beta != DEFAULT_SITUV2_LINEAR_BETA
        ):
            raise ValueError(
                "1-stage SiTUv2 ASM has fixed beta=4 and linear_beta=25; "
                "runtime betas need a two-stage config for this shape"
            )

    if (
        cfg is not None
        and cfg.get("flat", AsmMoeMode.SORTED) == AsmMoeMode.POST_REDUCE
        and (
            gate_mode != GateMode.SEPARATED
            or gate_up_interleave is True
            or not opus_weights_shuffled
        )
    ):
        if config_file is not None:
            raise ValueError("Post-reduction requires separated, shuffled weights")
        cfg = None
        logger.warning(
            "[fused_moe] discarding post-reduction config for incompatible weight layout; "
            "using default heuristics"
        )

    if cfg is not None and _is_mxfp4_kname(kn1):
        configured_act = parsed_g1["act"]
        # Gelu/GeluTanh are real ActivationType values that MXMOE has no kernel
        # for. Folding them to "silu" would match a SiLU-tuned row and silently
        # run the wrong activation, so ask for a name that refuses instead.
        try:
            expected_act = get_flydsl_activation_name(activation)
        except ValueError:
            expected_act = None
        reject_reason = None
        if expected_act is None:
            reject_reason = f"no MXMOE kernel for activation {activation!r}"
        elif configured_act != expected_act:
            reject_reason = (
                f"activation {configured_act!r} does not match runtime {expected_act!r}"
            )
        elif swiglu_limit and expected_act not in ("silu", "swiglu"):
            reject_reason = (
                f"MXMOE cannot apply swiglu_limit={swiglu_limit!r} to "
                f"activation {expected_act!r}"
            )
        elif _exclude_mxmoe:
            reject_reason = "excluded for this invocation"
        elif _opus_a8w4.is_opus_a8w4_stage2_kernel(kn2):
            reject_reason = (
                _mxmoe_opus_cfg_unsupported(
                    parsed_g1,
                    kn2,
                    cfg,
                    gfx=gfx,
                    model_dim=model_dim,
                    inter_dim=inter_dim,
                    expert=expert,
                    topk=topk,
                    dtype=dtype,
                    q_dtype_a=q_dtype_a,
                    q_dtype_w=q_dtype_w,
                    q_type=q_type,
                    use_g1u1=use_g1u1,
                    doweight_stage1=doweight_stage1,
                    gate_mode=gate_mode,
                    hidden_pad=hidden_pad,
                    intermediate_pad=intermediate_pad,
                    is_ep=is_ep,
                    has_stage2_bias=has_stage2_bias,
                    q_dtype_a2=q_dtype_a2,
                    input_dtype=input_dtype,
                    has_stage2_scatter=has_stage2_scatter,
                    has_num_local_tokens=has_num_local_tokens,
                )
                or None
            )
        elif parsed_g1["inline_quant"] and input_dtype not in (None, dtypes.bf16):
            reject_reason = (
                f"inline GEMM1 reads BF16 and cannot accept {input_dtype} input"
            )
        elif not (
            int(cfg.get("block_m", BLOCK_SIZE_M))
            == parsed_g1["BM"]
            == _mxmoe_gemm2_sort_block_m(kn2, parsed_g1["BM"])
        ):
            reject_reason = (
                f"sort block_m={cfg.get('block_m', BLOCK_SIZE_M)} and GEMM2 {kn2!r} "
                f"must both match GEMM1 BM={parsed_g1['BM']}"
            )
        # BM16 makes the masked Opus aux sort use dispatch_policy=1, which hangs
        # at >= 819 experts (#8014).
        elif is_ep and parsed_g1["BM"] == 16:
            reject_reason = "BM16 MXMOE is not supported under EP yet"
        # MXMOE under EP: a4w4 rows are validated only for SiTUv2; a8w4 rows also
        # run Silu and Swiglu (op_tests/test_moe_ep.py), with an atomic or reduce
        # layout GEMM2.
        elif (
            is_ep
            and parsed_g1["a_dtype"] != "fp8"
            and activation != ActivationType.Situv2
        ):
            reject_reason = (
                f"MXMOE under EP is only validated for SiTUv2, got {activation}"
            )
        # Under EP `expert` is the local count, and the masked Opus sort plus the
        # prequant GEMM1 replace every NE-keyed aux kernel.
        elif is_ep and parse_flydsl_v2_gemm2_kernel(kn2) is None:
            reject_reason = f"EP requires a flydsl_moe2_layout_ GEMM2, got {kn2!r}"
        elif is_ep and parse_flydsl_v2_gemm2_kernel(kn2)["epilog"] == "scatter":
            reject_reason = "the scatter GEMM2 epilog is not validated under EP"
        elif not is_ep and not aiter.is_mxfp4_moe_shape_supported(
            expert, model_dim, inter_dim, topk
        ):
            reject_reason = (
                "generated MXFP4 auxiliary kernels do not cover "
                f"(expert={expert}, model_dim={model_dim}, "
                f"inter_dim={inter_dim}, topk={topk})"
            )
        elif has_stage2_bias and parse_flydsl_v2_gemm2_kernel(kn2) is None:
            reject_reason = (
                f"stage2 bias requires a flydsl_moe2_layout_ kernel, got {kn2!r}"
            )
        if reject_reason is not None:
            cfg = None
            logger.warning(
                f"[fused_moe] discarding MXMOE config ({kn1!r}, {kn2!r}): {reject_reason}; "
                f"using default heuristics"
            )

    if cfg is not None:
        kn2 = str(cfg.get("kernelName2", "") or "").strip()
        if cktile_mxfp4_unsafe and _is_cktile_mxfp4_stage2_name(kn2):
            cfg = None
            logger.warning(
                "[fused_moe] discarding unsafe CK-Tile MXFP4 stage2 config "
                f"for inter_dim={inter_dim}; using default heuristics"
            )
        elif kn2.startswith("opus_"):
            opus_supported, opus_reason = _opus_a8w4.cfg_is_supported(
                kn2,
                cfg=cfg,
                gfx=gfx,
                block_m=cfg.get("block_m", BLOCK_SIZE_M),
                is_ep=is_ep,
                has_stage2_bias=has_stage2_bias,
            )
            if not opus_supported:
                cfg = None
                logger.warning(
                    f"[fused_moe] Opus stage2 config unsupported ({opus_reason}); "
                    "using default heuristics"
                )

    # Resolve the SiLU clamp before accepting a tuned row. Non-split CK SiLU,
    # FlyDSL _pt stage 1 and the gfx942 FlyDSL FP8 pipelines can apply it.
    clamp_silu_limit = (
        bool(swiglu_limit)
        and q_type in RUNTIME_SILU_LIMIT_QUANT_TYPES
        and activation == ActivationType.Silu
    )
    bypass_tuned_config = int(os.environ.get("AITER_BYPASS_TUNE_CONFIG", "0"))
    cfg_name1 = str(cfg.get("kernelName1", "")) if cfg is not None else ""
    # Every block-scaled FlyDSL pipeline clamps a SiLU (runs_clamped_silu), so
    # swiglu_limit alone never moves such a row to CK; only the prefill ones run
    # SwiGLU.
    blockscale_prefill_row = False
    # The CK block-scale pair a gfx942 per_1x128 FlyDSL row falls back to, as a
    # tuned row, for a call its kernels cannot run.
    blockscale_ck_cfg = None
    blockscale_impl_row = (
        gfx == "gfx942"
        and q_type == QuantType.per_1x128
        and q_dtype_w == dtypes.fp8
        and cfg_name1.startswith("impl__flydsl_gfx942__")
        and not bypass_tuned_config
    )
    if blockscale_impl_row and not tuned_for_activation(cfg_tables):
        # A row of another activation, found through the act_type-agnostic
        # table. The CK rows these rows replace were never in that table (a CK
        # kernel name carries its activation), so such a call had no tuned row:
        # it keeps the default heuristics.
        logger.info(
            f"[fused_moe] FlyDSL block-scale config {cfg_name1!r} is tuned for "
            f"another activation than {keys}; using default heuristics"
        )
        cfg = None
        cfg_name1 = ""
        blockscale_impl_row = False
    if blockscale_impl_row:
        from aiter.ops.flydsl.fused_moe_gfx942 import (
            BLOCK_SCALE_SORTED_CONFIG,
            config_runs,
            row_config,
        )

        blockscale_prefill_row = row_config(cfg_name1).use_prefill
        # The CK row this row replaced when its table keeps it (the cu_num=304
        # rows), else the CK pair these shapes were tuned to (the 80-CU rows).
        blockscale_ck_cfg = _replaced_ck_row() or _gfx942_blockscale_ck_cfg(
            cfg, model_dim, inter_dim, activation, doweight_stage1
        )
        if (
            has_num_local_tokens
            and blockscale_prefill_row
            and blockscale_ck_cfg is not None
            and row_config(cfg_name1).BLOCK_M > blockscale_ck_cfg["block_m"] == 16
            and model_dim % 512 == 0
            # The 16-row pipeline has its own shape limits (e.g. inter_dim
            # divisible by 256): keep the row where it cannot run the call.
            and config_runs(
                BLOCK_SCALE_SORTED_CONFIG,
                token,
                model_dim,
                inter_dim,
                expert,
                topk,
                QuantType.per_1x128,
            )
        ):
            # The row's tile was tuned for its token count, but the count of
            # live rows is a device value the host cannot read: with few of
            # them a 32/64-row block pads every expert more than the CK pair's
            # 16-row block and loses to it. The 16-row pipeline does not, at
            # any count, so a call with a row count runs that one.
            kn1 = make_fused_moe_impl_kernel_name(
                "flydsl_gfx942", BLOCK_SCALE_SORTED_CONFIG
            )
            cfg = dict(cfg, kernelName1=kn1, block_m=16)
            cfg_name1 = kn1
        # What only these rows cannot run; the whole-graph checks below send
        # every other unsupported call to the same pair.
        row_unsupported = None
        if activation == ActivationType.Swiglu and not blockscale_prefill_row:
            row_unsupported = "SwiGLU (the batch-1 kernels have no SwiGLU)"
        elif _staged_lookup.get():
            # fused_moe_prepare_stage2 / fused_moe_run_stage2 need a separate
            # stage 2, which a whole-graph implementation does not have.
            row_unsupported = "a staged call (separate stage 2)"
        if row_unsupported is not None:
            logger.warning(
                f"[fused_moe] FlyDSL block-scale config {cfg_name1!r} for {keys} "
                f"does not run {row_unsupported}; using "
                + _blockscale_fallback_name(blockscale_ck_cfg)
            )
            cfg, blockscale_ck_cfg = blockscale_ck_cfg, None
            cfg_name1 = ""
            if cfg is not None:
                kn1, kn2 = cfg["kernelName1"], cfg["kernelName2"]
                cfg_name1 = kn1
            blockscale_prefill_row = False
    # The gfx942 FlyDSL per-token and block-scale pipelines all clamp a SiLU.
    flydsl_gfx942_row = (
        gfx == "gfx942"
        and q_dtype_w == dtypes.fp8
        and cfg_name1.startswith("impl__flydsl_gfx942__")
        and q_type in (QuantType.per_Token, QuantType.per_1x128)
    )
    # A per_Token `_pt` FlyDSL stage 1 clamps gate and up with the runtime limit
    # like every FlyDSL SiLU stage 1 (clamp_gate_up); its stage 2 has no part in it.
    flydsl_pt_stage1_row = (
        clamp_silu_limit
        and q_type == QuantType.per_Token
        and cfg is not None
        and not cfg.get("run_1stage", False)
        and cfg_name1.startswith("flydsl_moe1_")
        and (_get_flydsl_moe_kernels().get_flydsl_kernel_params(cfg_name1) or {}).get(
            "per_token"
        )
    )
    if (
        clamp_silu_limit
        and cfg is not None
        and not flydsl_gfx942_row
        and not flydsl_pt_stage1_row
    ):
        cfg_ksplit = int(cfg.get("ksplit", 0) or 0)
        if (
            cfg.get("run_1stage", False)
            or "ck2stages" not in str(cfg.get("kernelName1", ""))
            or cfg_ksplit > 1
            or "_silu_" not in str(cfg.get("kernelName1", ""))
        ):
            logger.warning(
                f"[fused_moe] discarding tuned config {cfg.get('kernelName1')!r} "
                f"for {keys}: it cannot apply swiglu_limit={swiglu_limit!r}; "
                "using default heuristics"
            )
            cfg = None

    kernel_name1 = kn1 if cfg is not None else ""
    weights_shuffled = (
        is_shuffled if opus_weights_shuffled is None else opus_weights_shuffled
    )
    try:
        full_impl = (
            None if bypass_tuned_config else resolve_fused_moe_impl(kernel_name1)
        )
    except FusedMoeImplResolutionError as error:
        logger.warning(f"[fused_moe] {error}; using default heuristics.")
        cfg = None
        full_impl = None
    # A SiLU the caller clamps at run time, for the gfx942 FlyDSL default below.
    clamped_silu = (
        gfx == "gfx942"
        and _swiglu_limit_is_active(swiglu_limit)
        and activation == ActivationType.Silu
    )
    # The FP8 block-scale backend also takes EP, and FP8 input with its
    # a1_scale, which the other whole-graph rows decline.
    flydsl_blockscale_row = full_impl is not None and kernel_name1.startswith(
        _FLYDSL_BLOCKSCALE_KERNEL_PREFIX
    )
    if flydsl_blockscale_row:
        from aiter.ops.flydsl.fused_moe_fp8_blockscale_gfx942 import (
            dispatch_unsupported_reason,
        )

        if _exclude_flydsl_blockscale:
            unsupported = "excluded for this invocation"
        else:
            unsupported = dispatch_unsupported_reason(
                gfx=gfx,
                model_dim=model_dim,
                inter_dim=inter_dim,
                expert=expert,
                topk=topk,
                dtype=dtype,
                q_dtype_a=q_dtype_a,
                q_dtype_w=q_dtype_w,
                q_type=q_type,
                use_g1u1=use_g1u1,
                activation=activation,
                doweight_stage1=doweight_stage1,
                weights_shuffled=weights_shuffled,
                has_bias=has_stage1_bias or has_stage2_bias,
                input_dtype=input_dtype,
                has_stage2_scatter=has_stage2_scatter,
                has_a1_scale=_has_input_activation_scales,
                has_a2_scale=has_activation_scales and not _has_input_activation_scales,
                hidden_pad=hidden_pad,
                intermediate_pad=intermediate_pad,
                gate_mode_is_separated=gate_mode is GateMode.SEPARATED
                and gate_up_interleave is not True,
                swiglu_limit_active=_swiglu_limit_is_active(swiglu_limit),
            )
        if unsupported is not None:
            cfg = None
        elif _staged_lookup.get():
            # fused_moe_prepare_stage2 / fused_moe_run_stage2 need a separate
            # stage 2, which this whole-MoE backend does not have: the call
            # takes the CK block-scale pair, as on the gfx942 FlyDSL rows above.
            unsupported = "a staged call (separate stage 2)"
            cfg = _replaced_ck_row() or _gfx942_blockscale_ck_cfg(
                cfg, model_dim, inter_dim, activation, doweight_stage1
            )
        if unsupported is not None:
            full_impl = None
            flydsl_blockscale_row = False
            logger.warning(
                f"[fused_moe] discarding FlyDSL FP8 block-scale config for {keys}: "
                f"unsupported {unsupported}; using " + _blockscale_fallback_name(cfg)
            )
    elif full_impl is not None and kernel_name1.startswith("impl__flydsl_"):
        # The gfx942 backend also runs num_local_tokens and doweight_stage1, and
        # GELU on a row tuned for it: a row of another activation, found through
        # the act_type-agnostic table, keeps the default heuristics.
        gfx942_impl = kernel_name1.startswith("impl__flydsl_gfx942__")
        gfx942_gelu_row = (
            gfx942_impl
            and activation == ActivationType.Gelu
            and tuned_for_activation(active_cfg_2stages)
        )
        unsupported = None
        if not weights_shuffled:
            unsupported = "both w1 and w2 must be marked is_shuffled=True"
        elif has_stage1_bias or has_stage2_bias:
            unsupported = "per-expert bias"
        elif doweight_stage1 and not gfx942_impl:
            unsupported = "doweight_stage1=True"
        elif input_dtype is not None and input_dtype != dtypes.bf16:
            unsupported = f"activation dtype {input_dtype}"
        elif has_stage2_scatter:
            unsupported = "stage2_scatter"
        elif has_activation_scales:
            unsupported = "prequantized activations"
        elif has_num_local_tokens and not gfx942_impl:
            unsupported = "num_local_tokens"
        elif hidden_pad or (
            intermediate_pad and not kernel_name1.startswith("impl__flydsl_gfx942__")
        ):
            unsupported = "hidden/intermediate padding"
        elif gate_mode is not GateMode.SEPARATED:
            unsupported = f"gate mode {gate_mode.value!r}"
        elif (
            activation not in (ActivationType.Silu, ActivationType.Swiglu)
            and not gfx942_gelu_row
        ):
            unsupported = f"activation {activation}"
        if unsupported is None and intermediate_pad:
            from aiter.ops.flydsl.fused_moe_gfx942 import intermediate_pad_reason

            unsupported = intermediate_pad_reason(
                kernel_name1.removeprefix("impl__flydsl_gfx942__"),
                inter_dim,
                intermediate_pad,
                q_type == QuantType.No and q_dtype_w == dtypes.bf16,
            )
        if unsupported is not None:
            cfg = blockscale_ck_cfg
            full_impl = None
            logger.warning(
                f"[fused_moe] discarding FlyDSL whole-graph config for {keys}: "
                f"unsupported {unsupported}; using " + _blockscale_fallback_name(cfg)
            )
    # Calls CK's runtime-limit stage-1 can clamp stay on it: the whole-graph
    # default clamps the BF16 activations it reads and reports stage1=None.
    # Same condition as the NotImplementedError gate below (FP8 is already
    # required here), which defines what that stage-1 accepts.
    ck_can_clamp_silu = inter_dim % 128 == 0 and q_dtype_a == dtypes.fp8
    if (
        full_impl is None
        and (cfg is None or bypass_tuned_config or cfg.get("run_1stage", False))
        and clamped_silu
        and not ck_can_clamp_silu
        and q_type == QuantType.per_Token
        and q_dtype_w == dtypes.fp8
        and use_g1u1
        and weights_shuffled
        and gate_mode is GateMode.SEPARATED
        and input_dtype in (None, dtypes.bf16)
        and not (
            doweight_stage1
            or has_stage1_bias
            or has_stage2_bias
            or has_activation_scales
            or has_stage2_scatter
            or hidden_pad
            or intermediate_pad
        )
    ):
        from aiter.ops.flydsl.fused_moe_gfx942 import default_config

        flydsl_config = default_config(token)
        kernel_name1 = make_fused_moe_impl_kernel_name("flydsl_gfx942", flydsl_config)
        full_impl = resolve_fused_moe_impl(kernel_name1)
        cfg = {"block_m": int(flydsl_config.split("_", 1)[0]), "ksplit": 0}
    if is_ep and full_impl is not None and not flydsl_blockscale_row:
        cfg = blockscale_ck_cfg
        full_impl = None
    if full_impl is not None:
        block_m = int(cfg.get("block_m", BLOCK_SIZE_M))
        ksplit = int(cfg.get("ksplit", 0))
        logger.info(f"[fused_moe] using {kernel_name1!r} for {keys}")
        return MOEMetadata(
            None,
            None,
            block_m,
            ksplit,
            full_impl=full_impl,
        )
    # The remaining two-stage SiLU clamp paths require FP8 and an aligned K
    # dimension in stage 2. This also applies to a tuned _pt pair.
    if clamp_silu_limit and q_type != QuantType.per_1x128:
        if q_dtype_w != dtypes.fp8 or q_dtype_a != dtypes.fp8:
            raise NotImplementedError(
                f"fused_moe cannot apply swiglu_limit={swiglu_limit!r} for {q_type} "
                f"SiLU with weight dtype {q_dtype_w} / activation dtype {q_dtype_a}; "
                "the runtime-limit CK instances are FP8 only."
            )
        if inter_dim % 128 != 0:
            raise NotImplementedError(
                f"fused_moe cannot apply swiglu_limit={swiglu_limit!r} for {q_type} "
                f"SiLU at inter_dim={inter_dim}; the runtime-limit CK stage1 needs a "
                "multiple of 128."
            )
    if config_file is not None and (cfg is None or bypass_tuned_config):
        raise NotImplementedError(
            "The dedicated FHMoE path requires an exact tuned config row for "
            f"{keys} in {tune_file}"
        )

    # Asm 1-stage kernels exist for Silu/Gelu, gfx950 MXFP4 SiTUv2, gfx942
    # MXFP8 x MXFP4 SiTUv2 and SwiGLU OAI FLAT.
    if (
        cfg is not None
        and cfg.get("run_1stage", False)
        and activation
        not in (
            ActivationType.Silu,
            ActivationType.Gelu,
            ActivationType.Situv2,
            ActivationType.Swiglu,
        )
    ):
        cfg = None
        logger.warning(
            f"[fused_moe] discarding 1-stage tuned config for unsupported "
            f"activation {activation}; using default heuristics"
        )

    # The SwiGLU OAI FLAT asm kernels hard-code alpha=1.702 / limit=7.0, take
    # GGUU (separated) gate/up weights and have no per-expert bias input. The
    # 1-stage launch does not forward bias or swiglu_limit, so a row that does
    # not match the call would silently compute a different function.
    # They also read raw top-k routing (flat=1). Only a named flat=1 row makes
    # fused_moe skip the host moe_sorting; an unnamed row would let fmoe_g1u1
    # pick a FLAT kernel heuristically and hand it host-sorted ids.
    if (
        cfg is not None
        and cfg.get("run_1stage", False)
        and activation == ActivationType.Swiglu
    ):
        swiglu_kernel1 = cfg.get("kernelName1", "")
        if not isinstance(swiglu_kernel1, str):  # pandas reads a blank cell as NaN
            swiglu_kernel1 = ""
        try:
            swiglu_flat = int(cfg.get("flat", AsmMoeMode.SORTED))
        except (TypeError, ValueError):  # blank (NaN) flat cell
            swiglu_flat = AsmMoeMode.SORTED
        unsupported = None
        if not swiglu_kernel1.strip():
            unsupported = "empty kernelName1 (FLAT kernels need an explicit name)"
        elif swiglu_flat != AsmMoeMode.NO_SORT:
            unsupported = f"flat={cfg.get('flat')} (FLAT kernels need flat=1)"
        elif has_stage1_bias or has_stage2_bias:
            unsupported = "per-expert bias"
        elif swiglu_limit is not None and float(swiglu_limit) != 7.0:
            unsupported = f"swiglu_limit={swiglu_limit} (kernel uses 7.0)"
        elif gate_mode != GateMode.SEPARATED:
            unsupported = f"gate mode {gate_mode.value!r}"
        elif gate_up_interleave:
            unsupported = "gate/up-interleaved (GUGU) weights"
        if unsupported is not None:
            cfg = None
            logger.warning(
                f"[fused_moe] discarding SwiGLU OAI 1-stage asm config for {keys}: "
                f"unsupported {unsupported}; using default heuristics"
            )

    # The gfx942 MXFP8 x MXFP4 asm kernel is SiTUv2 only and has no bias or
    # stage-2 scatter input.
    if (
        cfg is not None
        and cfg.get("run_1stage", False)
        and "pertokenMXfp4Fp8_g1u1_novs_situv2" in str(cfg.get("kernelName1", ""))
    ):
        unsupported = None
        if activation != ActivationType.Situv2:
            unsupported = f"activation {activation}"
        elif has_stage1_bias or has_stage2_bias:
            unsupported = "per-expert bias"
        elif has_stage2_scatter:
            unsupported = "stage2_scatter"
        if unsupported is not None:
            cfg = None
            logger.warning(
                f"[fused_moe] discarding gfx942 MXFP8 x MXFP4 1-stage asm config "
                f"for {keys}: unsupported {unsupported}; using default heuristics"
            )

    use_non_temporal_load = False
    if cfg is None or bypass_tuned_config:
        ksplit = 0
        kernelName1 = ""
        kernelName2 = ""
        run_1stage = False
        run_1stage_xbf16 = False
        # No tuned config => default host moe_sort (flat=0). A tuned FLAT row
        # sets flat=1 (one token per TG) or flat=2 (EMSORT).
        cfg_flat = AsmMoeMode.SORTED
        if (
            activation,
            q_type,
            dtype,
            q_dtype_a,
            q_dtype_w,
            use_g1u1,
            doweight_stage1,
        ) in fused_moe_1stage_dict.get(get_gfx(), {}):
            if q_type == QuantType.per_1x128:
                xbf16 = (
                    get_gfx() == "gfx950"
                    and int(os.environ.get("AITER_XBFLOAT16", "0")) == 1
                )
                # for fp8 blockscale, ck has better performance so disable assembly kernel
                run_1stage = (
                    not clamp_silu_limit
                    and token > 32
                    and inter_dim % 128 == 0
                    and aiter.fmoe_fp8_blockscale_g1u1_has_kernel(
                        activation.value, xbf16, BLOCK_SIZE_M, inter_dim, model_dim
                    )
                    == 1
                )
                run_1stage_xbf16 = run_1stage and xbf16
            elif q_type == QuantType.per_Token and q_dtype_w == dtypes.i8:
                run_1stage = token > 32
            elif q_type == QuantType.per_Token and q_dtype_w == dtypes.fp8:
                run_1stage = token > 16 or inter_dim % 128 != 0
            elif q_type != QuantType.per_1x32:
                run_1stage = token < 256

        block_m = (
            BLOCK_SIZE_M
            if run_1stage
            else default_block_m(q_type, token, topk, expert, inter_dim, model_dim)
        )
        ksplit = (
            ksplit
            if (run_1stage)
            else (
                get_ksplit(token, topk, expert, inter_dim, model_dim)
                if q_type in [QuantType.per_1x128, QuantType.per_1x32]
                else ksplit
            )
        )
        use_non_temporal_load = use_nt(token, topk, expert)
        aiter.logger.info(
            f"run_1stage = {run_1stage}, xbf16 = {run_1stage_xbf16}, ksplit = {ksplit} q_type = {q_type} block_m = {block_m} use_nt = {use_non_temporal_load}, estimated_m_per_expert = {token * topk // expert}"
        )
    else:
        # A tuned CK row does not use the heuristic above. is_shuffled is the
        # OR, so one tagged weight used to skip the preshuffle warning too.
        tuned_names = (
            str(cfg.get("kernelName1", "") or ""),
            str(cfg.get("kernelName2", "") or ""),
        )
        if not cfg.get("run_1stage", False) and any(
            "moe_ck2stages" in name for name in tuned_names
        ):
            _require_shuffled_gfx950_fp8(gfx, q_dtype_w, q_type, weights_shuffled)
        block_m = cfg["block_m"]
        nt_override = int(os.environ.get("AITER_USE_NT", "-1"))
        if nt_override != -1:
            use_non_temporal_load = bool(nt_override)
        elif "nt" in cfg:
            try:
                use_non_temporal_load = bool(int(float(cfg["nt"])))
            except (TypeError, ValueError):
                # blank or malformed column: keep the pre-column behaviour
                use_non_temporal_load = False
        if int(os.environ.get("AITER_KSPLIT", "0")) != -1:
            ksplit = cfg["ksplit"]
        else:
            ksplit = 0
        kernelName1 = cfg["kernelName1"]
        kernelName2 = cfg["kernelName2"]
        run_1stage = cfg.get("run_1stage", False)
        if run_1stage:
            retargeted = _retarget_asm_activation(kernelName1, activation)
            if retargeted != kernelName1:
                logger.info(
                    f"[fused_moe] 1-stage kernel {kernelName1!r} is for a "
                    f"different activation; using {retargeted!r} for {activation}"
                )
                kernelName1 = retargeted
        if not is_shuffled and not run_1stage:
            logger.warning(
                f"[fused_moe] tuned config found for {keys} but is_shuffled=False. "
                "Tuned kernels are optimized for preshuffled weights (preshuffle_on). "
                "Running with preshuffle_off may produce incorrect results."
            )
        if "xbf16" in cfg:
            run_1stage_xbf16 = run_1stage and bool(int(cfg["xbf16"]))
        else:
            run_1stage_xbf16 = run_1stage and "blockscaleBf16" in str(kernelName1)
        if "flat" in cfg:
            cfg_flat = AsmMoeMode(int(cfg["flat"])) if run_1stage else AsmMoeMode.SORTED
        else:
            cfg_flat = AsmMoeMode.SORTED

    is_opus_cfg = cfg is not None and _opus_a8w4.is_opus_a8w4_stage2_kernel(
        cfg.get("kernelName2", "")
    )
    route_bucket_metadata = _opus_a8w4.route_bucket_metadata(cfg) if is_opus_cfg else {}
    opus_stage2_launch = (
        _opus_a8w4.parse_stage2_config(cfg, block_m) if is_opus_cfg else None
    )

    want_fp8_inter = (
        q_dtype_a2 == dtypes.fp8
        if q_dtype_a2 is not None
        else os.environ.get("AITER_SITUV2_A4W4_FP8_INTER", "0") == "1"
    )
    if (
        want_fp8_inter
        and q_dtype_a == dtypes.fp4x2
        and isinstance(kernelName2, str)
        and kernelName2.startswith("flydsl_moe2_layout_afp4_")
        and isinstance(kernelName1, str)
        and kernelName1.startswith("flydsl_moe1_")
    ):
        kernelName2 = kernelName2.replace("_afp4_", "_afp8_", 1)

    if clamp_silu_limit:
        # Deliberately override tuned, heuristic and AITER_KSPLIT selections.
        ksplit = 0
        run_1stage = False

    if (
        gfx == "gfx950"
        and cu_num == 256
        and q_type == QuantType.per_Token
        and q_dtype_w == dtypes.fp8
        and not run_1stage
    ):
        # No 2-stage kernel of this path adds a bias or scatters stage 2 to the
        # peers; running without them would return a wrong result silently.
        if has_stage1_bias or has_stage2_bias:
            raise ValueError(
                "fused_moe: per_Token fp8 2-stage on gfx950 does not support "
                "per-expert bias (bias1 / bias2)"
            )
        if has_stage2_scatter:
            raise ValueError(
                "fused_moe: per_Token fp8 2-stage on gfx950 does not support "
                "stage2_scatter"
            )

    reroute_a16wmix_bf16 = _can_reroute_bf16_to_a16wmix(
        gfx=gfx,
        model_dim=model_dim,
        inter_dim=inter_dim,
        dtype=dtype,
        q_dtype_a=q_dtype_a,
        q_dtype_w=q_dtype_w,
        q_type=q_type,
        activation=activation,
        is_shuffled=bool(weights_shuffled),
        use_g1u1=use_g1u1,
        doweight_stage1=doweight_stage1,
        swiglu_limit=swiglu_limit,
        has_stage1_bias=has_stage1_bias,
        hidden_pad=hidden_pad,
        intermediate_pad=intermediate_pad,
    ) and not (isinstance(kernelName1, str) and kernelName1.startswith("flydsl_"))

    # The a16wmix reroute below logs its own kernel names; this line would name
    # the CK/1-stage choice it is about to discard.
    if not reroute_a16wmix_bf16:
        tag = f"({kernelName1=}, {kernelName2=})"
        logger.info(
            f"[fused_moe] using {'1stage' if run_1stage else '2stage'}{' xbf16' if run_1stage_xbf16 else ''} {'default' if cfg is None else tag} for {keys} "
        )

    def get_block_m() -> int:
        if q_dtype_a == dtypes.fp8:
            return 32
        else:
            return 16 if token < 2048 else 32 if token < 16384 else 64

    if _is_mxfp4_kname(kernelName1):
        # gate_mode is a runtime weight-layout property, not a tuning key: route
        # any a4w4 kernelName to the port; the bound interleave flag picks the
        # compiled il/sep variant at runtime.
        return _make_mxfp4_metadata(
            kernelName1,
            kernelName2,
            gate_mode,
            ksplit,
            has_stage1_bias=has_stage1_bias,
            has_stage2_bias=has_stage2_bias,
            block_m=block_m,
            opus_launch=opus_stage2_launch,
            route_bucket_metadata=route_bucket_metadata,
        )

    if reroute_a16wmix_bf16:
        # Untuned a16w16 fallback (and override of a CK/asm tuned row) when a
        # finite swiglu_limit is configured. Tiles belong in the CSV; this is
        # the shape-safe default until a tuner row exists. block_m MUST equal
        # tile_m -- it sizes both moe_sorting and the gemm tile. A caller
        # block_size_M that disagrees is rejected in _fused_moe_impl, because
        # the only other check (FHMoE) does not cover this path and stage1
        # would otherwise run on the mismatched layout.
        from aiter.ops.flydsl.moe_kernels import flydsl_kernel_name

        _out_str = "bf16"
        _tile_m = 16 if token < 2048 else 32 if token < 16384 else 64
        _tile_n = _tile_k = 128
        kn1 = flydsl_kernel_name(1, "bf16", "bf16", _out_str, _tile_m, _tile_n, _tile_k)
        kn2 = flydsl_kernel_name(
            2, "bf16", "bf16", _out_str, _tile_m, _tile_n, _tile_k, "atomic"
        )
        logger.warning(
            "[fused_moe] no FlyDSL a16w16 config for %s, "
            "using untuned fallback (kn1=%s, kn2=%s)",
            keys,
            kn1,
            kn2,
        )
        return MOEMetadata(
            functools.partial(
                _flydsl_stage1_wrapper,
                kernelName=kn1,
                activation=activation,
                inter_dim_pad=intermediate_pad,
                model_dim_pad=hidden_pad,
            ),
            functools.partial(
                _flydsl_stage2_wrapper,
                kernelName=kn2,
                inter_dim_pad=intermediate_pad,
                model_dim_pad=hidden_pad,
            ),
            _tile_m,
            0,
            False,
        )

    if not kernelName1 and _pt_fp8_flydsl_is_default(
        gfx=gfx,
        cu_num=cu_num,
        has_tuned_row=cfg is not None and not bypass_tuned_config,
        run_1stage=run_1stage,
        dtype=dtype,
        q_dtype_a=q_dtype_a,
        q_dtype_w=q_dtype_w,
        q_type=q_type,
        activation=activation,
        is_shuffled=bool(weights_shuffled),
        use_g1u1=use_g1u1,
    ):
        # The pair's tile_m sizes moe_sorting and both projections.
        _pt_fp8_require_tiles(model_dim, inter_dim, block_size_M)
        kn1, kn2, _tile_m = _pt_fp8_untuned_kernels(
            token, topk, expert, inter_dim, block_size_M, dtype
        )
        _warn_untuned_flydsl(
            keys, f"the per_Token fp8 untuned default (kn1={kn1}, kn2={kn2})"
        )
        return MOEMetadata(
            # No pads, as CK: the quant between the stages reads every column
            # of the stage-1 output, so stage 1 must write the padded ones too.
            functools.partial(
                _flydsl_stage1_wrapper,
                kernelName=kn1,
                activation=activation,
                inter_dim_pad=0,
                model_dim_pad=0,
            ),
            functools.partial(
                _flydsl_stage2_wrapper,
                kernelName=kn2,
                inter_dim_pad=0,
                model_dim_pad=0,
            ),
            _tile_m,
            0,
            False,
            **route_bucket_metadata,
        )

    if run_1stage:
        # never hard code block_m for 1-stage since it can be tuned by kernel itself, and we have different heuristics for different quant types
        # # TODO: enable this approach for other quant types and archs
        # if q_type == QuantType.per_1x128 and get_gfx() == "gfx950":
        #     tkn_per_epr = token * topk // expert
        #     block_m = 64 if tkn_per_epr > 32 else block_m
        return MOEMetadata(
            functools.partial(
                fused_moe_1stage,
                kernelName=kernelName1,
                activation=activation,
                quant_type=q_type,
                xbf16=run_1stage_xbf16,
                flat=cfg_flat,
                intermediate_pad=intermediate_pad,
            ),
            None,
            block_m,
            ksplit,
            run_1stage,
            flat=cfg_flat,
            **route_bucket_metadata,
        )
    is_flydsl1 = isinstance(kernelName1, str) and kernelName1.startswith("flydsl_")
    is_flydsl2 = isinstance(kernelName2, str) and kernelName2.startswith("flydsl_")
    is_flydsl2_layout = isinstance(kernelName2, str) and kernelName2.startswith(
        "flydsl_moe2_layout_"
    )
    is_opus1 = isinstance(kernelName1, str) and kernelName1.startswith("opus_moe1_")
    is_cktile2 = isinstance(kernelName2, str) and kernelName2.startswith("cktile_")
    is_opus2 = _opus_a8w4.is_opus_a8w4_stage2_kernel(kernelName2)
    # A `_pt` afp8_wfp8 stage 2 applies QuantType.per_Token scales; the same
    # kernel without it reads MX block scales. Neither can run the other's call.
    is_flydsl2_pt = bool(
        is_flydsl2
        and not is_flydsl2_layout
        and (_get_flydsl_moe_kernels().get_flydsl_kernel_params(kernelName2) or {}).get(
            "per_token"
        )
    )
    _is_pt_fp8 = (
        q_type == QuantType.per_Token
        and q_dtype_a == dtypes.fp8
        and q_dtype_w == dtypes.fp8
    )
    is_flydsl1_pt = bool(
        is_flydsl1
        and (_get_flydsl_moe_kernels().get_flydsl_kernel_params(kernelName1) or {}).get(
            "per_token"
        )
    )
    if is_flydsl1 and is_flydsl1_pt != _is_pt_fp8:
        raise ValueError(
            f"[fused_moe] FlyDSL stage 1 {kernelName1!r} does not match the call's "
            f"quantization ({q_type}, {q_dtype_a} x {q_dtype_w}): per_Token fp8 "
            "needs a `_pt` afp8_wfp8 kernel and only that call can use one"
        )
    if is_flydsl2 and is_flydsl2_pt != _is_pt_fp8:
        raise ValueError(
            f"[fused_moe] FlyDSL stage 2 {kernelName2!r} does not match the call's "
            f"quantization ({q_type}, {q_dtype_a} x {q_dtype_w}): per_Token fp8 "
            "needs a `_pt` afp8_wfp8 kernel and only that call can use one"
        )
    if is_flydsl1_pt or is_flydsl2_pt:
        if not weights_shuffled:
            raise RuntimeError(
                "per_Token fp8 FlyDSL MoE requires the shuffle_weight() layout "
                "on both w1 and w2"
            )
        # Check before sorting. The first stage reads one expert per sort block.
        if block_size_M is not None and int(block_size_M) != int(block_m):
            raise ValueError(
                f"fused_moe: per_Token fp8 block_size_M={block_size_M} does not "
                f"match the tuned sort block {block_m}"
            )
        # Inter-stage quantization reads the entire row, including padded
        # columns. Compute the full stored widths just as in the untuned path.
        hidden_pad = intermediate_pad = 0
    if is_opus1 or is_flydsl1 or is_flydsl2:
        enable_bias = (
            activation == ActivationType.Swiglu
            and _needs_swiglu_bias_support(dtype, q_type)
            and q_dtype_w == dtypes.fp4x2
        )
        _s1_fp4q = is_flydsl1 and "_fp4" in kernelName1.split("_t")[-1]
        if is_opus1:
            stage1_func = functools.partial(
                _opus_a8w4_stage1_wrapper,
                kernelName=kernelName1,
                activation=activation,
                block_m=block_m,
                inter_dim_pad=_opus_stage1_inter_dim_pad(
                    kernelName1,
                    kernelName2,
                    inter_dim,
                    intermediate_pad,
                    has_stage2_bias,
                ),
            )
        elif is_flydsl1:
            stage1_func = functools.partial(
                _flydsl_stage1_wrapper,
                kernelName=kernelName1,
                activation=activation,
                inter_dim_pad=_stage1_inter_dim_pad(
                    kernelName2, inter_dim, intermediate_pad, has_stage2_bias
                ),
                model_dim_pad=hidden_pad,
            )
        elif is_flydsl2_pt and kernelName1 and "ck2stages" not in kernelName1:
            # per_Token fp8 rows pair the ASM stage 1 with the FlyDSL stage 2.
            stage1_func = functools.partial(
                asm_stage1,
                kernelName=kernelName1,
                activation=activation,
                quant_type=q_type,
            )
        else:
            stage1_func = functools.partial(
                ck_moe_stage1,
                kernelName=kernelName1,
                activation=activation,
                quant_type=q_type,
                dtype=dtype,
                splitk=ksplit,
                use_non_temporal_load=use_non_temporal_load,
            )

        flydsl_v2_stage2_cfg = None
        if is_flydsl2_layout:
            flydsl_v2_stage2_cfg = parse_flydsl_v2_gemm2_kernel(kernelName2)
            if flydsl_v2_stage2_cfg is None:
                raise ValueError(f"Invalid FlyDSL v2 GEMM2 kernel name: {kernelName2}")
            stage2_func = functools.partial(
                _flydsl_v2_stage2_wrapper,
                kernelName=kernelName2,
                model_dim=model_dim,
                inter_dim=inter_dim,
                num_experts=expert,
            )
        elif is_flydsl2:
            stage2_func = functools.partial(
                _flydsl_stage2_wrapper,
                kernelName=kernelName2,
                inter_dim_pad=intermediate_pad,
                model_dim_pad=hidden_pad,
            )
        elif is_opus2:
            stage2_func = functools.partial(
                _opus_a8w4.opus_a8w4_stage2_wrapper,
                kernelName=kernelName2,
                inter_dim_pad=intermediate_pad,
                model_dim_pad=hidden_pad,
                launch=opus_stage2_launch,
            )
        elif is_cktile2:
            stage2_func = functools.partial(
                cktile_moe_stage2,
                n_pad_zeros=hidden_pad // 64 * 64,
                k_pad_zeros=intermediate_pad // 128 * 128,
                activation=activation,
            )
        else:
            stage2_func = functools.partial(
                aiter.ck_moe_stage2_fwd,
                kernelName=kernelName2,
                activation=activation,
                quant_type=q_type,
                use_non_temporal_load=use_non_temporal_load,
            )
        _s1_fp8q = is_opus1 or (is_flydsl1 and "_fp8" in kernelName1.split("_t")[-1])
        _fuse_quant = "fp8" if _s1_fp8q else ("fp4" if _s1_fp4q else "")
        v2_scatter = False
        if flydsl_v2_stage2_cfg is not None:
            stage1_func.keywords["out_dtype"] = flydsl_v2_stage2_cfg["a_dtype"]
            _fuse_quant = flydsl_v2_stage2_cfg["a_dtype"]
            v2_scatter = flydsl_v2_stage2_cfg["epilog"] == "scatter"
        return MOEMetadata(
            stage1_func,
            stage2_func,
            block_m,
            int(ksplit),
            run_1stage,
            has_bias=enable_bias and (is_opus1 or is_flydsl1),
            fuse_quant=_fuse_quant,
            stage2_has_bias=enable_bias and (is_flydsl2 or is_cktile2),
            skip_inter_quant="_moe2_layout_" in str(kernelName2),
            output_aux=AUX_SORT_OPUS if v2_scatter else False,
            **route_bucket_metadata,
        )
    # CK-Tile's 2-stage MXFP4 stage-2 (moe_cktile2stages_gemm2) reduces over
    # inter_dim and indexes its e8m0 weight scales in groups of 8 blocks
    # (8 * 32 = 256 elements). When inter_dim is not a multiple of 256 the host
    # pads the scale group dimension (shuffle_scale rounds it up to a multiple
    # of 8) and the kernel reads the wrong groups, silently returning a badly
    # wrong result. Stage-1 reduces over model_dim, which must be a multiple
    # of its 256-wide K tile; cktile_moe_stage1 rejects any other model_dim.
    # Correct shapes keep their existing routing. Unsafe shapes leave CK-Tile
    # only when the target FlyDSL kernel accepts the shape and weight layout.
    # Calls with no safe fallback are rejected before the CK-Tile launch.
    cktile_mxfp4_ok = not (cktile_mxfp4_unsafe and flydsl_can_take_over)
    if (
        gate_mode != GateMode.SEPARATED
        and dtype in [dtypes.bf16, dtypes.fp16]
        and q_type == QuantType.per_1x32
        and activation == ActivationType.Swiglu
        and q_dtype_w == dtypes.fp4x2
        and (gate_up_interleave is None or gate_up_interleave is True)
        and cktile_mxfp4_ok
    ):
        return MOEMetadata(
            functools.partial(
                cktile_moe_stage1,
                n_pad_zeros=intermediate_pad // 64 * 64 * (2 if use_g1u1 else 1),
                k_pad_zeros=hidden_pad // 128 * 128,
                activation=activation,
                split_k=1,
                dtype=dtype,
            ),
            functools.partial(
                cktile_moe_stage2,
                n_pad_zeros=hidden_pad // 64 * 64,
                k_pad_zeros=intermediate_pad // 128 * 128,
                activation=activation,
            ),
            get_block_m(),
            ksplit,
            run_1stage=False,
            has_bias=has_stage1_bias,
            stage2_has_bias=has_stage2_bias,
        )
    swiglu_mxfp4_bf16_cktile = (
        q_type == QuantType.per_1x32
        and activation == ActivationType.Swiglu
        and q_dtype_w == dtypes.fp4x2
        and is_shuffled
        and cktile_mxfp4_ok
        and (
            gate_up_interleave is False
            # Callers that never tag w1.gate_up_interleave (None) keep the rule
            # from before #6478: bf16/fp16 activations on the standard layout.
            or (gate_up_interleave is None and q_dtype_a in [dtypes.bf16, dtypes.fp16])
        )
    )
    if (
        activation == ActivationType.Relu2
        and not use_g1u1
        and q_type == QuantType.per_1x32
        and q_dtype_w == dtypes.fp4x2
        and q_dtype_a == dtypes.bf16
        and dtype == dtypes.bf16
        and not has_stage2_scatter
        and not has_activation_scales
        and bool(opus_weights_shuffled)
        and get_gfx_runtime() == "gfx950"
    ):
        _cktile_block_m = 16 if token < 2048 else 32 if token < 16384 else 64
        return MOEMetadata(
            functools.partial(
                cktile_moe_stage1,
                n_pad_zeros=intermediate_pad // 64 * 64,
                k_pad_zeros=hidden_pad // 128 * 128,
                activation=activation,
                split_k=1,
                dtype=dtype,
            ),
            functools.partial(
                cktile_moe_stage2,
                n_pad_zeros=hidden_pad // 64 * 64,
                k_pad_zeros=intermediate_pad // 128 * 128,
                activation=activation,
            ),
            _cktile_block_m,
            1,
            run_1stage,
            has_bias=False,
            stage2_has_bias=False,
        )
    if q_type == QuantType.per_1x32 and q_dtype_w == dtypes.i4x2:
        # Untuned a16wi4 fallback: one shape-safe config on the shared a16w-mix port.
        # Tiles belong in the tuned CSV, not in a heuristic here. ksplit is 0 because
        # the port has no grid split-K (it uses intra-block k_wave); asking for it
        # would set up partials the kernel never writes. block_m MUST equal tile_m --
        # it sizes both moe_sorting and the gemm tile.
        _out_str = "bf16"
        _tile_m = 16 if token < 2048 else 32 if token < 16384 else 64
        _tile_n = _tile_k = 128
        from aiter.ops.flydsl.moe_kernels import flydsl_kernel_name

        kn1 = flydsl_kernel_name(1, "bf16", "int4", _out_str, _tile_m, _tile_n, _tile_k)
        kn2 = flydsl_kernel_name(
            2, "bf16", "int4", _out_str, _tile_m, _tile_n, _tile_k, "atomic"
        )
        _warn_untuned_flydsl(keys, f"untuned a16wi4 fallback ({kn1=}, {kn2=})")
        return MOEMetadata(
            functools.partial(
                _flydsl_stage1_wrapper,
                kernelName=kn1,
                activation=activation,
                inter_dim_pad=intermediate_pad,
                model_dim_pad=hidden_pad,
            ),
            functools.partial(
                _flydsl_stage2_wrapper,
                kernelName=kn2,
                inter_dim_pad=intermediate_pad,
                model_dim_pad=hidden_pad,
            ),
            _tile_m,
            0,
            False,
        )
    # Debug: AITER_FLYDSL_FORCE=1 is for debug use.
    _flydsl_force = os.environ.get("AITER_FLYDSL_FORCE", "1") == "1"
    # a16w4-SiTUv2 (bf16 A x mxfp4 W) -> ported 2-stage path; SiTUv2 gate distinguishes gpt-oss (Swiglu -> cktile).
    _is_a16w4_situv2 = (
        dtype in [dtypes.bf16, dtypes.fp16]
        and q_type == QuantType.per_1x32
        and activation == ActivationType.Situv2
        and q_dtype_a == dtypes.bf16
        and q_dtype_w == dtypes.fp4x2
        and is_shuffled
        and use_g1u1
        and not doweight_stage1
    )
    # bf16 A x mxfp4 W with Swiglu normally takes the CK-Tile branch above. When
    # cktile_mxfp4_ok is False that branch is skipped, and the shape needs the
    # same a16w4 FlyDSL kernels as SiTUv2 -- there is no A quantisation either
    # way, so _a_type below is "bf16" for both. Gated on `not cktile_mxfp4_ok`,
    # so it is False for every shape CK-Tile already handles.
    _is_a16w4_swiglu_rerouted = (
        not cktile_mxfp4_ok
        and dtype in [dtypes.bf16, dtypes.fp16]
        and q_type == QuantType.per_1x32
        and activation == ActivationType.Swiglu
        and q_dtype_a == dtypes.bf16
        and q_dtype_w == dtypes.fp4x2
        and is_shuffled
        and use_g1u1
        and not doweight_stage1
    )
    _is_a16w4 = _is_a16w4_situv2 or _is_a16w4_swiglu_rerouted
    use_mxfp4_flydsl = _is_a16w4 or (
        dtype in [dtypes.bf16, dtypes.fp16]
        and q_type == QuantType.per_1x32
        and (
            activation in (ActivationType.Swiglu, ActivationType.Situv2)
            or _flydsl_force
        )
        and (
            q_dtype_a in (dtypes.fp4x2, dtypes.fp8)
            and q_dtype_w in (dtypes.fp4x2, dtypes.fp8)
        )
        and _flydsl_mxfp4_layout_is_compatible(q_dtype_a, gate_mode, gate_up_interleave)
        and is_shuffled
        and use_g1u1
        and not doweight_stage1
    )
    # The fallback's layout GEMM2 writes bf16 only, and it is not validated under EP.
    _mxmoe_fallback_ok = (
        dtype == dtypes.bf16
        and not is_ep
        and q_type == QuantType.per_1x32
        and activation == ActivationType.Situv2
        and q_dtype_a == dtypes.fp4x2
        and q_dtype_w == dtypes.fp4x2
        and is_shuffled
        and use_g1u1
        and not doweight_stage1
        and gate_mode != GateMode.INTERLEAVE
        and not (has_stage1_bias or has_stage2_bias)
        and hidden_pad == 0
        and intermediate_pad == 0
        and model_dim % 256 == 0
        and inter_dim % 128 == 0
        and aiter.is_mxfp4_moe_shape_supported(expert, model_dim, inter_dim, topk)
        and os.environ.get("AITER_MXMOE_FALLBACK", "1") == "1"
    )
    if _mxmoe_fallback_ok and cfg is None:
        _bm = 64 if token < 512 else 128
        _rows_per_expert = -(-token * topk // expert)
        _g1_swz = min(6, max(1, -(-_rows_per_expert // _bm)))
        _g1_sfx = f"_xcd{_g1_swz}" if _g1_swz > 1 else ""
        _kn1 = f"flydsl_mxmoe_g1_a4w4_{_bm}x256x256_situv2{_g1_sfx}"
        _kn2 = f"flydsl_moe2_layout_afp4_wfp4_bf16_t{_bm}x256x128_reduce_sbm{_bm}"
        _warn_untuned_flydsl(
            keys, f"heuristic MXMOE fallback (kn1={_kn1!r}, kn2={_kn2!r})"
        )
        return _make_mxfp4_metadata(_kn1, _kn2, gate_mode, 0, block_m=_bm)

    if use_mxfp4_flydsl:
        from aiter.ops.flydsl.moe_kernels import (
            flydsl_kernel_name,
            get_flydsl_kernel_params,
            pick_flydsl_stage2_tile_k,
        )

        _out_type = "bf16" if dtype == dtypes.bf16 else "f16"
        # a-dtype routing:
        #   "bf16" => a16w4 bf16/fp4 (no A quant; SiTUv2, or Swiglu re-routed
        #             off CK-Tile because inter_dim is not 256-aligned)
        #   "fp4"  => a4w4 fp4/fp4
        #   "fp8"  => a8w4 fp8/fp4 (or a8w8 with w=fp8)
        if _is_a16w4:
            _a_type = "bf16"
        elif q_dtype_a == dtypes.fp4x2:
            _a_type = "fp4"
        else:
            _a_type = "fp8"
        # w-dtype "fp4" => mxfp4 weight; "fp8" => mxfp8 weight (a8w8).
        _w_type = "fp8" if q_dtype_w == dtypes.fp8 else "fp4"
        _s2_tk = pick_flydsl_stage2_tile_k(inter_dim)
        # Per token tier: (tile_m, stage1 suffix, stage2 suffix).
        if token < 2048:
            _tile_m, _s1_sfx, _s2_sfx = 32, "_w2", "_bnt2"
        elif token < 4096:
            _tile_m, _s1_sfx, _s2_sfx = 64, "_w3_bnt0", ""
        elif token < 16384:
            _tile_m, _s1_sfx, _s2_sfx = 128, "_w2_bnt0", ""
        else:
            _tile_m, _s1_sfx, _s2_sfx = 64, "_w4_bnt0", ""
        _base_kn1 = flydsl_kernel_name(
            1, _a_type, _w_type, _out_type, _tile_m, 128, 256
        )
        _base_kn2 = flydsl_kernel_name(
            2, _a_type, _w_type, _out_type, _tile_m, 128, _s2_tk, "atomic"
        )
        kn1 = f"{_base_kn1}{_s1_sfx}"
        kn2 = f"{_base_kn2}{_s2_sfx}"

        # fp8 stage1 kernel names always carry a "_gui" suffix
        # (moe_kernels.py:114-115). Append it before the lookup so the fp8
        # variants resolve; fp4 names are unchanged.
        if _a_type == "fp8":
            kn1 = f"{kn1}_gui"
            _base_kn1 = f"{_base_kn1}_gui"
        if get_flydsl_kernel_params(kn1) is None:
            kn1 = _base_kn1
        if get_flydsl_kernel_params(kn2) is None:
            kn2 = _base_kn2

        _warn_untuned_flydsl(keys, f"heuristic FlyDSL fallback ({kn1=}, {kn2=})")
        enable_bias = (
            activation == ActivationType.Swiglu
            and _needs_swiglu_bias_support(dtype, q_type)
        )
        return MOEMetadata(
            functools.partial(
                _flydsl_stage1_wrapper,
                kernelName=kn1,
                activation=activation,
                inter_dim_pad=intermediate_pad,
                model_dim_pad=hidden_pad,
            ),
            functools.partial(
                _flydsl_stage2_wrapper,
                kernelName=kn2,
                inter_dim_pad=intermediate_pad,
                model_dim_pad=hidden_pad,
            ),
            _tile_m,
            -1,  # split_k = -1
            False,
            has_bias=enable_bias,
            stage2_has_bias=enable_bias,
        )
    if _fp8_gate_up_unsupported(
        gfx, q_type, q_dtype_a, q_dtype_w, gate_mode, gate_up_interleave
    ):
        raise _fp8_gate_up_error(
            q_dtype_w,
            gate_mode,
            gate_up_interleave,
            is_shuffled,
            use_g1u1,
            doweight_stage1,
            dtype,
        )
    if (
        dtype in [dtypes.bf16, dtypes.fp16]
        and q_type == QuantType.per_1x32
        and q_dtype_w in [dtypes.fp4x2]
        and is_shuffled
        and not (activation == ActivationType.Swiglu and q_dtype_a == dtypes.fp4x2)
        and (ksplit > 1 or swiglu_mxfp4_bf16_cktile)
    ):
        # GPT-OSS Swiglu can use bf16/fp16 activations for small batches while
        # keeping the generic preshuffled fp4 weights. CK2stages has no
        # heuristic kernel for that A16W4 combination, so use CK-Tile.
        # Use CK-Tile's split-k epilogue for the generic preshuffled MXFP4
        # layout. The non-split gate/up epilogue is reserved for legacy A16W4.
        _min_split_k = 2 if swiglu_mxfp4_bf16_cktile else 1
        _split_k = max(int(ksplit), _min_split_k)
        _cktile_block_m = 16 if token < 2048 else 32 if token < 16384 else 64
        # CK-Tile skips the last n_pad_zeros rows of w1: only up's pad on "standard"
        _n_pad_halves = 2 if use_g1u1 and not swiglu_mxfp4_bf16_cktile else 1
        return MOEMetadata(
            functools.partial(
                cktile_moe_stage1,
                n_pad_zeros=intermediate_pad // 64 * 64 * _n_pad_halves,
                k_pad_zeros=hidden_pad // 128 * 128,
                activation=activation,
                split_k=_split_k,
                dtype=dtype,
                post_activation_layout=(
                    "standard" if swiglu_mxfp4_bf16_cktile else "auto"
                ),
            ),
            functools.partial(
                cktile_moe_stage2,
                n_pad_zeros=hidden_pad // 64 * 64,
                k_pad_zeros=intermediate_pad // 128 * 128,
                activation=activation,
            ),
            _cktile_block_m,
            _split_k,
            run_1stage,
            has_bias=has_stage1_bias,
            stage2_has_bias=has_stage2_bias,
        )

    if (
        activation == ActivationType.Swiglu
        and q_dtype_w == dtypes.fp4x2
        and q_type == QuantType.per_1x32
        and dtype in [dtypes.bf16, dtypes.fp16]
        and not kernelName1
    ):
        logger.warning(
            "[fused_moe] SwiGLU MXFP4 with unshuffled weights not supported "
            "by CK2stages codegen; routing to CK-Tile (ROCM-25478)"
        )
        _split_k = max(int(ksplit), 2)
        _cktile_block_m = 16 if token < 2048 else 32 if token < 16384 else 64
        return MOEMetadata(
            functools.partial(
                cktile_moe_stage1,
                n_pad_zeros=intermediate_pad // 64 * 64 * (2 if use_g1u1 else 1),
                k_pad_zeros=hidden_pad // 128 * 128,
                activation=activation,
                split_k=_split_k,
                dtype=dtype,
            ),
            functools.partial(
                cktile_moe_stage2,
                n_pad_zeros=hidden_pad // 64 * 64,
                k_pad_zeros=intermediate_pad // 128 * 128,
                activation=activation,
            ),
            _cktile_block_m,
            _split_k,
            run_1stage,
            has_bias=has_stage1_bias,
            stage2_has_bias=has_stage2_bias,
        )

    if (kernelName1 and "ck2stages" in kernelName1) or (
        not kernelName1
        and (
            (q_type == QuantType.per_1x128 and doweight_stage1)
            or q_dtype_w
            in [
                dtypes.bf16,
                dtypes.fp16,
                torch.uint32,
                dtypes.fp4x2,
                dtypes.fp8,
            ]
        )
    ):
        if kernelName2 and kernelName2.startswith("flydsl_"):
            stage2_func = functools.partial(
                _flydsl_stage2_wrapper,
                kernelName=kernelName2,
                inter_dim_pad=intermediate_pad,
                model_dim_pad=hidden_pad,
            )
        elif _opus_a8w4.is_opus_a8w4_stage2_kernel(kernelName2):
            stage2_func = functools.partial(
                _opus_a8w4.opus_a8w4_stage2_wrapper,
                kernelName=kernelName2,
                inter_dim_pad=intermediate_pad,
                model_dim_pad=hidden_pad,
                launch=opus_stage2_launch,
            )
        elif kernelName2 and kernelName2.startswith("cktile_"):
            stage2_func = functools.partial(
                cktile_moe_stage2,
                n_pad_zeros=hidden_pad // 64 * 64,
                k_pad_zeros=intermediate_pad // 128 * 128,
                activation=activation,
            )
        else:
            # Plain fp8 CK instances read the shuffle_weight() layout.
            _require_shuffled_gfx950_fp8(gfx, q_dtype_w, q_type, weights_shuffled)
            stage2_func = functools.partial(
                aiter.ck_moe_stage2_fwd,
                kernelName=kernelName2,
                activation=activation,
                quant_type=q_type,
                use_non_temporal_load=use_non_temporal_load,
            )
        return MOEMetadata(
            functools.partial(
                ck_moe_stage1,
                kernelName=kernelName1,
                activation=activation,
                quant_type=q_type,
                dtype=dtype,
                splitk=int(ksplit),
                use_non_temporal_load=use_non_temporal_load,
            ),
            stage2_func,
            block_m,
            int(ksplit),
            run_1stage,
            **route_bucket_metadata,
        )

    # TODO: remove when stage2 support more size
    tmpList = [16, 32, 64, 128]
    if block_m not in tmpList:
        tag = ""
        block_m = ([el for el in tmpList if block_m < el] + [128])[0]

    if _opus_a8w4.is_opus_a8w4_stage2_kernel(kernelName2):
        stage2_func = functools.partial(
            _opus_a8w4.opus_a8w4_stage2_wrapper,
            kernelName=kernelName2,
            inter_dim_pad=intermediate_pad,
            model_dim_pad=hidden_pad,
            launch=opus_stage2_launch,
        )
    elif kernelName2 and kernelName2.startswith("cktile_"):
        stage2_func = functools.partial(
            cktile_moe_stage2,
            n_pad_zeros=hidden_pad // 64 * 64,
            k_pad_zeros=intermediate_pad // 128 * 128,
            activation=activation,
        )
    else:
        stage2_func = functools.partial(
            aiter.ck_moe_stage2_fwd,
            kernelName=kernelName2,
            activation=activation,
            quant_type=q_type,
            use_non_temporal_load=use_non_temporal_load,
        )
    return MOEMetadata(
        functools.partial(
            asm_stage1,
            kernelName=kernelName1,
            activation=activation,
            quant_type=q_type,
        ),
        stage2_func,
        block_m,
        ksplit,
        run_1stage,
        **route_bucket_metadata,
    )


_get_2stage_cfgs_cache_clear = get_2stage_cfgs.cache_clear
_get_2stage_cfgs_uncached = get_2stage_cfgs.__wrapped__


def _clear_dispatch_caches():
    # aiter.moev2 caches the same decisions for the calls it runs.
    _get_2stage_cfgs_cache_clear()
    _staged_2stage_cfgs.cache_clear()
    moev2_tuned.clear_cache()


get_2stage_cfgs.cache_clear = _clear_dispatch_caches


def _clear_model_key_caches():
    global cfg_2stages, cfg_2stages_stage2_fp8
    cfg_2stages = None
    cfg_2stages_stage2_fp8 = None
    cfg_2stages_by_file.clear()
    cfg_2stages_by_limit_tag.clear()
    _staged_2stage_cfgs.cache_clear()
    _get_2stage_cfgs_cache_clear()


AITER_CONFIGS.register_cache_clearer("aiter.fused_moe", _clear_model_key_caches)


# NOTE: aiter.moev2 (under development, not graduated) keeps a copy of this logic in
# its segments (`execute`: aiter/moev2/segments/stage.py, sort.py, quant.py and each
# stage family's `stage1_args` / `stage2_args`). Mirror changes there or coordinate
# with the moev2 owners (@qli88), then run the tests/moe_dispatch checks in
# aiter/moev2/README.md.
def fused_moe_2stages(
    hidden_states,
    w1,  # [expert(local_expert:EP), inter_dim*2, dim] N,K
    w2,  # [expert(local_expert:EP), dim, inter_dim]
    topk,
    sorted_ids,
    sorted_weights,
    sorted_expert_ids,
    num_valid_ids,
    moe_out,
    isG1U1,
    block_size_M,
    activation=ActivationType.Silu,
    quant_type=QuantType.No,
    doweight_stage1=False,
    # following for quant
    q_dtype_a=None,
    q_dtype_w=None,
    w1_scale=None,  # [expert(local_expert:EP), inter_dim, 1]
    w2_scale=None,  # [expert(local_expert:EP), model_dim, 1]
    a1_scale=None,  # [expert(local_expert:EP), 1, model_dim]
    a2_scale=None,  # [expert(local_expert:EP), 1, inter_dim]
    num_local_tokens: torch.Tensor | None = None,
    # following for cktile support
    hidden_pad=0,
    intermediate_pad=0,
    bias1=None,
    bias2=None,
    topk_ids=None,
    topk_weights=None,
    swiglu_limit=None,
    beta=None,
    linear_beta=None,
    gate_mode=GateMode.SEPARATED.value,
    expert_mask=None,
    m_indices=None,
    reverse_sorted=None,
    _metadata_transform: Callable | None = None,
    _metadata_config_file: str | None = None,
    _stage1_extra_args: dict | None = None,
    _stage2_extra_args: dict | None = None,
    output=None,
    _stage2_override: Callable | None = None,
    routing_num_experts: int | None = None,
    prequantized_a1: torch.Tensor | None = None,
    prequantized_a1_scale: torch.Tensor | None = None,
    deterministic: bool = False,
    # Final config from a caller that already looked it up.
    _metadata: MOEMetadata | None = None,
):
    quant_func = get_quant(quant_type)
    gate_mode = GateMode(gate_mode)
    token_num, _ = hidden_states.shape
    E, model_dim, inter_dim = get_inter_dim(w1.shape, w2.shape)
    dtype = moe_out.dtype
    device = hidden_states.device
    _sort_moe_buf = moe_out
    if moe_out.numel() == 0:
        # Reduce mode: the real output is born here, so it can be the caller's
        # buffer. Accumulate mode is handled in moe_sorting (zeroed there).
        moe_out = (
            output
            if output is not None
            else torch.empty((token_num, model_dim), dtype=dtype, device=device)
        )
    if token_num == 0:
        # No tokens to route -- e.g. the dummy step an idle data-parallel rank
        # runs to stay in its group's collectives. Answer before the tuned
        # lookup (get_2stage_cfgs) below.
        return moe_out
    is_shuffled = getattr(w1, "is_shuffled", False) or getattr(w2, "is_shuffled", False)
    # Direct callers skip _fused_moe_impl's rejection list. get_2stage_cfgs is
    # cached and used by the tuner, so the layout check stays here, before it,
    # and only when this call would actually launch the a16w4 SiTUv2 port.
    if (
        dtype in (dtypes.bf16, dtypes.fp16)
        and QuantType(quant_type) == QuantType.per_1x32
        and q_dtype_a == dtypes.bf16
        and q_dtype_w == dtypes.fp4x2
        and is_shuffled
        and isG1U1
        and not doweight_stage1
    ):
        _layout_why = _a16w4_w1_layout_unsupported(
            activation,
            gate_mode,
            getattr(w1, "gate_up_interleave", None),
            getattr(w1_scale, "gate_up_interleave", None),
        )
        if _layout_why is not None:
            raise NotImplementedError(
                "a16w4 (bf16 A x MXFP4 W) SiTUv2 is not supported: " f"{_layout_why}."
            )
    config_situ_beta, config_situ_linear_beta, normalized_swiglu_limit = (
        _normalize_mxfp4_activation_params(activation, beta, linear_beta, swiglu_limit)
    )
    # _metadata is already final, so a transform would be silently dropped.
    assert (
        _metadata is None or _metadata_transform is None
    ), "fused_moe_2stages: _metadata and _metadata_transform are exclusive"
    if w2.dtype != w1.dtype:
        # get_2stage_cfgs keys its stage 2 kernel module choice on q_dtype_w
        # (derived from w1.dtype) for every quant type and activation
        # (see #9818). per_1x32 is included too: cktile_moe_gemm2's fp8-XQ
        # branch (moe_cktile2stages.cu:519-531) has no catch-all -- a
        # mismatched WQ.dtype there silently returns Y untouched, no
        # TORCH_CHECK reached (aiter-bot finding on #9818).
        raise NotImplementedError(
            "requires w2.dtype == w1.dtype; got "
            f"w1.dtype={w1.dtype!r}, w2.dtype={w2.dtype!r} (stage 2's "
            "kernel module is chosen from w1.dtype, so w2 would be read "
            "as w1's dtype)."
        )
    if _metadata is not None:
        metadata = _metadata
    else:
        metadata = get_2stage_cfgs(
            get_padded_M(token_num),  # consider token_num > 1024 as prefill
            model_dim,
            inter_dim,
            E,
            topk,
            dtype,
            q_dtype_a,
            q_dtype_w,
            quant_type,
            isG1U1,
            activation,
            doweight_stage1,
            hidden_pad,
            intermediate_pad,
            is_shuffled,
            gate_mode,
            is_ep=expert_mask is not None,
            has_stage1_bias=bias1 is not None,
            has_stage2_bias=bias2 is not None,
            situ_beta=config_situ_beta,
            situ_linear_beta=config_situ_linear_beta,
            swiglu_limit=swiglu_limit,
            opus_weights_shuffled=getattr(w1, "is_shuffled", False)
            and getattr(w2, "is_shuffled", False),
            gate_up_interleave=getattr(w1, "gate_up_interleave", None),
            config_file=_metadata_config_file,
            input_dtype=hidden_states.dtype,
            _has_input_activation_scales=a1_scale is not None,
            block_size_M=block_size_M,
        )
        if _metadata_transform is not None:
            metadata = _metadata_transform(metadata)
        if (
            getattr(metadata.stage1, "func", metadata.stage1) is _mxfp4_a4w4_stage1_fw
            and metadata.output_aux == AUX_SORT_OPUS
            # Prequant is a property of GEMM1, not of the sort: block_m 16 is the
            # only inline-quant ("_f16in") a4w4 variant, and that kernel reads raw
            # bf16 hidden_states and ignores the A buffers entirely. Handing it a
            # prequantized fp4 A plus scales faults with an illegal address. Keep
            # this keyed on block_m rather than on _aux_uses_opus, which now sends
            # block_m 16 to Opus for the sort alone.
            and int(metadata.block_m) != 16
            and _parse_mxfp4_g1_kname(metadata.stage1.keywords["kernelName1"])[
                "a_dtype"
            ]
            == "fp4"
        ):
            # Main's fused prequant already writes the E8M0 scale layout consumed by
            # replacement GEMM1 on the default Opus auxiliary path.
            metadata = replace(metadata, prequant=True)
    if metadata.run_1stage:
        # A run_1stage metadata.stage1 is a complete single-call kernel (e.g.
        # fused_moe_1stage), not stage 1 of a pipeline: it takes different
        # arguments, may need the raw top-k routing instead of host-sorted ids
        # (FLAT asm modes), and returns the final output. Only
        # _fused_moe_impl knows how to sort for and dispatch it, so refuse
        # here rather than crash on an argument mismatch or feed stage2 a
        # finished result. Reachable when a direct caller's shape resolves to
        # a 1-stage config, through _metadata_transform, or through _metadata.
        raise NotImplementedError(
            "fused_moe_2stages cannot run a 1-stage MoE kernel "
            "(metadata.run_1stage=True); call fused_moe / _fused_moe_impl instead."
        )
    # gfx942 a8w4 (fp8 A x mxfp4 W, `_g942` stage-1 names): stage 1 is
    # compile_gemm1_a8w4_gfx942 (moe_2stage_a16wmix), which also returns its own
    # sorted bf16 intermediate, consumed by the a16w4 stage 2 as is -- no out buffer,
    # no inter-stage requant. Its `_qi` names quantise x in-kernel, so they take the
    # bf16 x and skip the separate quant launch.
    _s1_params = None
    if getattr(metadata.stage1, "func", metadata.stage1) is _flydsl_stage1_wrapper:
        _s1_params = _get_flydsl_moe_kernels().get_flydsl_kernel_params(
            metadata.stage1.keywords.get("kernelName", "")
        )
    _is_a8w4_g942 = _get_flydsl_moe_kernels().is_a8w4_gfx942_kernel(_s1_params)
    _get_flydsl_moe_kernels().check_a8w4_gfx942_inputs(
        w1,
        w1_scale,
        hidden_states,
        prequantized_a1,
        _s1_params,
        getattr(metadata.stage1, "keywords", {}).get(
            "kernelName", getattr(metadata.stage1, "func", metadata.stage1)
        ),
    )
    if prequantized_a1 is not None:
        # per_1x128: fp8 with plain row-major scales, which the CK stage 1 reads (the
        # asm one reads transposed scales); the only stage 1 the fused gate admits.
        if quant_type not in (QuantType.per_1x32, QuantType.per_1x128) or (
            quant_type == QuantType.per_1x128
            and getattr(metadata.stage1, "func", metadata.stage1) is not ck_moe_stage1
        ):
            raise ValueError(
                "prequantized_a1 is only supported for QuantType.per_1x32 and for "
                f"QuantType.per_1x128 with the CK stage 1, got {quant_type} with "
                f"{getattr(metadata.stage1, 'func', metadata.stage1)}"
            )
        if prequantized_a1_scale is None:
            raise ValueError(
                "prequantized_a1_scale must be supplied alongside prequantized_a1"
            )
        a1 = prequantized_a1
        a1_scale = prequantized_a1_scale
    elif not metadata.prequant:
        a1 = hidden_states
        a1_scale = None
    elif _is_a8w4_g942 and _s1_params.get("x_layout") == "bf16":
        # `_qi` stage 1: quantises the bf16 x itself (inputs checked above)
        a1 = hidden_states.to(dtypes.bf16)
        a1_scale = None
    elif (
        quant_type == QuantType.per_1x32
        and dtype in [dtypes.bf16, dtypes.fp16]
        and w1.dtype == dtypes.fp4x2
        and (
            q_dtype_a in [dtypes.bf16, dtypes.fp16]
            and (
                activation
                in (ActivationType.Swiglu, ActivationType.Situv2, ActivationType.Relu2)
                or gate_mode == GateMode.INTERLEAVE
            )
            or (q_dtype_a in [dtypes.fp4x2] and metadata.ksplit > 1 and is_shuffled)
        )
    ):
        a1 = hidden_states.to(dtype)
        a1_scale = None
    elif (
        quant_type == QuantType.per_1x32
        and dtype in [dtypes.bf16, dtypes.fp16]
        and q_dtype_a == dtypes.fp8
        and w1.dtype in (dtypes.fp4x2, dtypes.fp8)
    ):
        # mxfp8 activations + mxfp4 weights (a8w4) OR mxfp8 weights (a8w8).
        if _MOE_A8W4_BYPASS_QUANT:
            # Debug bypass: skip real quant, feed unit scales.
            a1 = hidden_states.to(dtypes.fp8)
            M = sorted_ids.shape[0]
            a1_scale = torch.ones(
                [M, a1.shape[-1] // 32], dtype=dtypes.fp8_e8m0, device=a1.device
            )
        elif hidden_states.dtype == dtypes.fp8 and a1_scale is not None:
            # MXFP8 dispatch passthrough: activations already carry group-32 e8m0
            # scales, so skip the quant and only sort the scale, exactly as the
            # fp4x2 pre-quantized branch below does.
            a1 = hidden_states
            a1_scale = mxfp4_moe_sort_fwd(
                a1_scale,
                sorted_ids=sorted_ids,
                num_valid_ids=num_valid_ids,
                token_num=token_num,
                cols=model_dim,
            )
        else:
            # stage1 input is not topk-replicated, so M==token_num and the HIP
            # launcher infers TOPK=1 from input.numel() / (cols * token_num).
            a1, a1_scale = fused_dynamic_mxfp8_quant_moe_sort(
                hidden_states,
                sorted_ids=sorted_ids,
                num_valid_ids=num_valid_ids,
                token_num=token_num,
                topk=topk,
                block_size=block_size_M,
                num_rows=num_local_tokens,
                # As for MXFP4 below: the row is shared by the token's routes.
                sorted_weights=None if deterministic else sorted_weights,
                num_experts_upper_bound=routing_num_experts,
            )

    elif quant_type == QuantType.per_1x32 and w1.dtype == dtypes.i4x2:
        # a16wi4: bf16 activations, int4 weights; no activation quantization needed
        a1 = hidden_states.to(dtype)
        a1_scale = None
    elif quant_type == QuantType.per_1x32:
        if hidden_states.dtype == dtypes.fp4x2 and a1_scale is not None:
            # Input is already quantized to fp4x2 (e.g., from FP4 dispatch),
            # skip re-quantization, only sort the scale
            a1 = hidden_states
            a1_scale = mxfp4_moe_sort_fwd(
                a1_scale,
                sorted_ids=sorted_ids,
                num_valid_ids=num_valid_ids,
                token_num=token_num,
                cols=model_dim,
            )
        else:
            a1, a1_scale = fused_dynamic_mxfp4_quant_moe_sort(
                hidden_states,
                sorted_ids=sorted_ids,
                num_valid_ids=num_valid_ids,
                token_num=token_num,
                topk=topk,
                block_size=block_size_M,
                num_rows=num_local_tokens,
                # A token's activation row is shared by its top-k routes; with
                # routing weights, zero-weight routes write zeros into that shared
                # row, so the result would depend on which route writes last.
                sorted_weights=None if deterministic else sorted_weights,
                num_experts_upper_bound=routing_num_experts,
            )
    elif hidden_states.dtype != q_dtype_a:
        if quant_type == QuantType.per_1x128 and metadata.stage1.func is asm_stage1:
            quant_func = functools.partial(quant_func, transpose_scale=True)
        a1, a1_scale = quant_func(
            hidden_states,
            scale=a1_scale,
            quant_dtype=q_dtype_a,
            num_rows=num_local_tokens,
        )
    else:
        assert (
            a1_scale is not None or quant_type == QuantType.No
        ), "a1_scale must be provided for quantized input for fused_moe"
        a1 = hidden_states
    # a16w4 (bf16 A x mxfp4 W) SiTUv2: stage1 allocates its own sorted
    # [sorted_size, inter_dim] bf16 intermediate and ignores this `out` buffer, so
    # skip the throwaway (token_num, topk, inter_dim) alloc (up to ~tens of MB at
    # prefill). Gate matches the a16w4 branch of _flydsl_moe_stage1_impl.
    _is_a16w4_port = (
        quant_type == QuantType.per_1x32
        and dtype in (dtypes.bf16, dtypes.fp16)
        and getattr(w1, "dtype", None) == dtypes.fp4x2
        and q_dtype_a == dtypes.bf16
        and getattr(metadata.stage1, "func", metadata.stage1) is _flydsl_stage1_wrapper
    )
    # Fused-quant stage1 kernels also allocate their own output.
    if _is_a16w4_port or _is_a8w4_g942 or metadata.fuse_quant:
        a2 = None
    elif quant_type == QuantType.per_1x128 and metadata.stage1.func is asm_stage1:
        ratio = a1_scale.element_size() // a1.element_size()
        a2 = torch.empty(
            (token_num + (token_num * ratio + 127) // 128, topk, inter_dim),
            dtype=q_dtype_a,
            device=device,
        )
    else:
        _a2_dtype = dtype
        # Stage1 does not write slots with topk_ids == -1 or masked out by
        # expert_mask, but dynamic per-tensor a2 quant reads the whole buffer,
        # so stale memory in those slots can set the scale.
        _a2_alloc = (
            torch.zeros
            if quant_type == QuantType.per_Tensor and a2_scale is None
            else torch.empty
        )
        a2 = _a2_alloc(
            (token_num, topk, inter_dim),
            dtype=_a2_dtype,
            device=device,
        )
    extra_stage1_args = dict(_stage1_extra_args or {})
    extra_stage2_args = dict(_stage2_extra_args or {})
    need_bias_support = _needs_swiglu_bias_support(dtype, quant_type)
    stage1_func = getattr(metadata.stage1, "func", metadata.stage1)
    stage2_func = getattr(metadata.stage2, "func", metadata.stage2)
    if need_bias_support:
        if metadata.has_bias:
            extra_stage1_args["bias1"] = _normalize_bias_for_kernel(bias1)
            if stage1_func in (_flydsl_stage1_wrapper, cktile_moe_stage1):
                extra_stage1_args["topk_ids"] = topk_ids
        if metadata.stage2_has_bias:
            extra_stage2_args["bias2"] = _normalize_bias_for_kernel(bias2)
    active_silu_limit = (
        normalize_swiglu_limit(swiglu_limit)
        if swiglu_limit and activation.value == _SILU_VALUE
        else None
    )
    if stage1_func in (_flydsl_stage1_wrapper, _opus_a8w4_stage1_wrapper):
        # Hand these two the caller's limit unchanged. They clamp silu whenever a
        # finite limit is configured (runtime_swiglu_limit in moe_kernels.py), and
        # the torch reference does the same, so normalizing non-Swiglu to None
        # would silently drop the clamp on paths outside this change.
        extra_stage1_args["swiglu_limit"] = swiglu_limit
    elif stage1_func is _mxfp4_a4w4_stage1_fw:
        extra_stage1_args["swiglu_limit"] = normalized_swiglu_limit
    elif active_silu_limit is not None:
        if stage1_func in (ck_moe_stage1, asm_stage1):
            extra_stage1_args["swiglu_limit"] = active_silu_limit
        elif stage1_func is cktile_moe_stage1:
            raise NotImplementedError(
                f"CK-Tile MoE stage1 cannot apply swiglu_limit={swiglu_limit!r}; "
                "the selected kernel has no clamp."
            )
    if stage1_func is _flydsl_stage1_wrapper and metadata.skip_inter_quant:
        extra_stage1_args["v2_output_layout"] = True
    if stage1_func is _flydsl_stage1_wrapper:
        extra_stage1_args["situ_beta"] = config_situ_beta
        extra_stage1_args["situ_linear_beta"] = config_situ_linear_beta
    elif stage1_func is _mxfp4_a4w4_stage1_fw:
        # MXMOE's activation comes from its name and betas enter its compile key.
        extra_stage1_args["situ_beta"] = config_situ_beta
        extra_stage1_args["situ_linear_beta"] = config_situ_linear_beta
    elif stage1_func is _opus_a8w4_stage1_wrapper:
        if metadata.skip_inter_quant:
            extra_stage1_args["output_sorted"] = True
        extra_stage1_args["situ_beta"] = 4.0 if beta is None else float(beta)
        extra_stage1_args["situ_linear_beta"] = (
            25.0 if linear_beta is None else float(linear_beta)
        )
    stage2_keywords = getattr(metadata.stage2, "keywords", None) or {}
    check_routes = _check_reduction_routes(q_dtype_a, w1.dtype)
    if stage2_func in (
        _flydsl_stage2_wrapper,
        _flydsl_v2_stage2_wrapper,
        _mxfp4_a4w4_stage2_fw,
    ):
        # EP can omit remote routes. The reduction scratch also needs a
        # check for dropped and duplicate routes before GEMM2 writes it.
        if expert_mask is not None:
            extra_stage2_args["expert_mask"] = expert_mask
        if (
            expert_mask is not None
            or check_routes
            or (quant_type == QuantType.per_Token and w1.dtype == dtypes.fp8)
            or stage2_keywords.get("skip_dropped_routes")
        ):
            extra_stage2_args["topk_ids"] = topk_ids
        extra_stage2_args["use_valid_token_count"] = num_local_tokens is not None
    uses_flydsl_v2_stage2 = stage2_func is _flydsl_v2_stage2_wrapper or (
        stage2_func is _mxfp4_a4w4_stage2_fw
        and str(stage2_keywords.get("kernelName2", "")).startswith(
            "flydsl_moe2_layout_"
        )
    )
    if uses_flydsl_v2_stage2 and check_routes:
        # A4W4 can use either FP4 or FP8 intermediate rows.
        extra_stage2_args["clear_unwritten_routes"] = True
    if (
        uses_flydsl_v2_stage2
        and not doweight_stage1
        and (
            _flydsl_v2_stage2_fp8_route_out(
                parse_flydsl_v2_gemm2_kernel(
                    stage2_keywords.get("kernelName")
                    or stage2_keywords.get("kernelName2", "")
                )
            )
            or _mxfp4_intermediate_enabled()
        )
    ):
        # FP8/FP4 route-output reduction applies the route weights after GEMM2.
        extra_stage2_args["topk_weights"] = topk_weights
    if stage2_func is _opus_a8w4.opus_a8w4_stage2_wrapper:
        extra_stage2_args["stage2_fp8_enabled"] = _opus_stage2_fp8_enabled()
    if m_indices is not None:
        extra_stage1_args["m_indices"] = m_indices
        extra_stage1_args["moe_buf"] = _sort_moe_buf
        extra_stage2_args["reverse_sorted"] = reverse_sorted
    _stage1_call = functools.partial(
        metadata.stage1,
        a1,
        w1,
        w2,
        sorted_ids,
        sorted_expert_ids,
        num_valid_ids,
        a2,
        topk,
        block_m=block_size_M,
        a1_scale=a1_scale,
        w1_scale=(
            # Only one-byte packed scales may be reinterpreted as E8M0.
            w1_scale.view(dtypes.fp8_e8m0)
            if w1.dtype in (dtypes.fp4x2, dtypes.fp8)
            and w1_scale is not None
            and w1_scale.element_size() == 1
            else w1_scale
        ),
        sorted_weights=sorted_weights if doweight_stage1 else None,
        **extra_stage1_args,
    )
    if kernel_bench_callable is not None:
        kernel_bench_callable.append(("stage1", _stage1_call))
    a2 = _stage1_call()
    if isinstance(a2, tuple) and (
        stage1_func is _mxfp4_a4w4_stage1_fw
        or metadata.skip_inter_quant
        or m_indices is not None
    ):
        a2, a2_scale = a2[0], a2[1]
    elif metadata.fuse_quant == "fp4" and isinstance(a2, tuple):
        a2_raw, a2_scale = a2[0], a2[1]
        _fp4_bytes = token_num * topk * (inter_dim // 2)
        a2 = (
            a2_raw.view(-1)
            .view(torch.uint8)[:_fp4_bytes]
            .view(dtypes.fp4x2)
            .reshape(token_num, topk, -1)
        )
    elif metadata.fuse_quant == "fp8" and isinstance(a2, tuple):
        a2, a2_scale = a2[0], a2[1]
        a2 = a2.view(token_num, topk, -1)
    elif (
        quant_type == QuantType.per_1x32
        and dtype in [dtypes.bf16, dtypes.fp16]
        and w1.dtype == dtypes.fp4x2
        and (
            q_dtype_a in [dtypes.bf16, dtypes.fp16]
            and activation
            in (ActivationType.Swiglu, ActivationType.Situv2, ActivationType.Relu2)
            or (metadata.ksplit > 1 and is_shuffled)
        )
    ):
        a2_scale = None
    elif _is_a8w4_g942:
        # gfx942 a8w4: bf16 sorted intermediate straight into the a16w4 stage 2.
        a2_scale = None
    elif (
        quant_type == aiter.QuantType.per_1x32
        and dtype in [dtypes.bf16, dtypes.fp16]
        and q_dtype_a == dtypes.fp8
        and w1.dtype in (dtypes.fp4x2, dtypes.fp8)
    ):
        # a8w4 / mxfp8: quantize stage1 output to mxfp8 for stage2's fp8 operand.
        if not _MOE_A8W4_BYPASS_QUANT:
            a2 = a2.view(-1, inter_dim)
            a2, a2_scale = fused_dynamic_mxfp8_quant_moe_sort(
                a2,
                sorted_ids=sorted_ids,
                num_valid_ids=num_valid_ids,
                token_num=token_num,
                topk=topk,
                block_size=block_size_M,
                num_rows=num_local_tokens,
                sorted_weights=sorted_weights,
                num_experts_upper_bound=routing_num_experts,
            )
            a2 = a2.view(token_num, topk, -1)
        else:
            a2 = a2.to(dtypes.fp8)
            a2_scale = a1_scale
    elif quant_type == QuantType.per_1x32 and w1.dtype == dtypes.i4x2:
        # a16wi4: stage1 output is bf16, no inter-stage quantization
        a2_scale = None
    elif (
        quant_type == QuantType.No
        and stage1_func is _flydsl_stage1_wrapper
        and w1.dtype == dtypes.bf16
    ):
        # a16w16: stage1 returns bf16 [sorted_size, inter_dim]; no inter-stage quant
        a2_scale = None
    elif quant_type == QuantType.per_1x32:
        a2 = a2.view(-1, inter_dim)
        a2, a2_scale = fused_dynamic_mxfp4_quant_moe_sort(
            a2,
            sorted_ids=sorted_ids,
            num_valid_ids=num_valid_ids,
            token_num=token_num,
            topk=topk,
            block_size=block_size_M,
            num_rows=num_local_tokens,
            sorted_weights=sorted_weights,
            num_experts_upper_bound=routing_num_experts,
        )
        a2 = a2.view(token_num, topk, -1)
    elif quant_type == QuantType.per_1x128 and metadata.stage1.func is asm_stage1:
        a2_v = a2[:token_num, :, :]
        a2_scale = (
            a2[token_num:, ...]
            .view(-1)[: token_num * topk * inter_dim * ratio // 128]
            .view(dtypes.fp32)
            .view(token_num, -1)
        )
        a2 = a2_v
    else:
        a2, a2_scale = quant_func(
            a2,
            scale=a2_scale,
            quant_dtype=q_dtype_a,
            num_rows=num_local_tokens,
            num_rows_factor=topk,
        )
        a2 = a2.view(token_num, topk, inter_dim)

    stage2_sorted_weights = sorted_weights if not doweight_stage1 else None
    stage2_args = (
        a2,
        w1,
        w2,
        sorted_ids,
        sorted_expert_ids,
        num_valid_ids,
        moe_out,
        topk,
    )
    stage2_kwargs = dict(
        w2_scale=(
            # See stage1 w1_scale note: only reinterpret packed (e8m0) scales;
            # per_Token fp8 uses an fp32 scale and must be passed through as-is
            # (PR #3811 regression fix).
            w2_scale.view(dtypes.fp8_e8m0)
            if w2.dtype in (dtypes.fp4x2, dtypes.fp8)
            and w2_scale is not None
            and w2_scale.element_size() == 1
            else w2_scale
        ),
        a2_scale=a2_scale,
        block_m=block_size_M,
        sorted_weights=stage2_sorted_weights,
        **extra_stage2_args,
    )
    if _stage2_override is None:
        _stage2_call = functools.partial(
            metadata.stage2,
            *stage2_args,
            **stage2_kwargs,
        )
    else:
        _stage2_call = functools.partial(
            _stage2_override,
            ordinary_stage2=metadata.stage2,
            stage2_args=stage2_args,
            stage2_kwargs=stage2_kwargs,
        )
    if kernel_bench_callable is not None:
        kernel_bench_callable.append(("stage2", _stage2_call))
    stage2_output = _stage2_call()
    return moe_out if _stage2_override is None else stage2_output
