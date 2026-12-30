# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""FlyDSL 2-stage kernels (`flydsl_moe{1,2}_*`, `flydsl_moe2_layout_*`).

The stage wrappers the legacy code builds its `MOEMetadata` from, and the stage-2
route-reduce queries; aiter/fused_moe.py imports them from here. The segments that run
these kernels are in `mxfp4.py` (`flydsl.*`, `flydsl_layout.*`, and `mxmoe.gemm2` for
`flydsl_moe2_layout_*`) and `flydsl_fhmoe.py`.

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
This module is shared with the legacy MoE path (re-exported from aiter.fused_moe, run
by legacy MoE calls): changes must keep legacy behavior
(`python tests/moe_dispatch/snapshot.py --check`). Please coordinate any change in this
module with the moev2 owners (@qli88). See aiter/moev2/README.md.
"""

import functools
import math
import os
from collections.abc import Callable

import torch

import aiter
from aiter import ActivationType, QuantType, dtypes
from aiter.fhmoe_contract import FHMOE_BUFFER_MAX_BYTES, fhmoe_reduce_output_nbytes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.moe_common import (
    GateMode,
    _flydsl_stage2_fp8_enabled,
    _mxfp4_intermediate_enabled,
    a16wmix_w_layout,
)
from aiter.ops.flydsl.mxfp4_kname import parse_flydsl_v2_gemm2_kernel
from aiter.ops.moe_mxfp4_aux import is_mxfp4_moe_scatter_supported
from aiter.ops.opus import moe_stage2_a8w4 as _opus_a8w4
from csrc.opus_moe.opus_moe_common import (
    OPUS_A8W4_STAGE1_INSTANCES,
    opus_a8w4_stage1_output_cols_per_tile,
)


@functools.lru_cache(maxsize=1)
def _get_flydsl_moe_kernels():
    from aiter.ops.flydsl import moe_kernels

    return moe_kernels


def _stage1_inter_dim_pad(kernelName2, inter_dim, intermediate_pad, has_stage2_bias):
    """The trailing columns of `intermediate_pad` that stage 1 may leave unwritten.

    Stage 1 leaves its uninitialized output unwritten in those columns, so it gets only
    the columns its stage 2 skips: the Opus stage 2 reads the unpadded width, the v1
    FlyDSL one skips whole 128-column blocks of the last K tile it runs with
    (resolve_flydsl_stage2_tile_k), and the v2 layout, CK, bf16-activation v1 FlyDSL
    (a16w-mix) and biased v1 FlyDSL (_get_padding_for_flydsl) ones read every column.
    CK-Tile gets 0 too: its fp8-activation (a8w4) pipeline takes no k_pad_zeros, and its
    bf16-activation one skips them only in the tail of an even number of K loops. Stage
    1 computes the columns it is not given: zero from w1's zero padding, times w2's zero
    padding.
    """
    if not intermediate_pad:
        return 0
    if _opus_a8w4.is_opus_a8w4_stage2_kernel(kernelName2):
        return intermediate_pad
    if not isinstance(kernelName2, str):
        return 0
    if kernelName2.startswith("flydsl_") and not kernelName2.startswith(
        "flydsl_moe2_layout_"
    ):
        flydsl_moe_kernels = _get_flydsl_moe_kernels()
        params2 = flydsl_moe_kernels.get_flydsl_kernel_params(kernelName2)
        if params2 is None:
            raise ValueError(f"Invalid FlyDSL GEMM2 kernel name: {kernelName2}")
        if params2["a_dtype"] == "bf16" or has_stage2_bias:
            return 0
        tile_k2 = flydsl_moe_kernels.resolve_flydsl_stage2_tile_k(
            inter_dim, params2["tile_k"], warn=False
        )
        return min(tile_k2, intermediate_pad // 128 * 128)
    return 0


_OPUS_STAGE1_BY_NAME = {
    name: inst
    for inst in OPUS_A8W4_STAGE1_INSTANCES
    for name in (inst.name, inst.profile_name)
}


def _opus_stage1_inter_dim_pad(
    kernelName1, kernelName2, inter_dim, intermediate_pad, has_stage2_bias
):
    """`_stage1_inter_dim_pad` for the Opus stage 1 `kernelName1`.

    It writes `inter_dim - inter_dim_pad` columns in whole tiles of output columns,
    and its host check rejects a pad that leaves a partial tile. Where
    `_stage1_inter_dim_pad` is below `intermediate_pad`, this is the largest pad up to
    it that leaves whole tiles, so stage 1 still writes every column stage 2 reads. A
    tuned row has one: its tuner ran the kernel at pad 0. Without one, the host check
    rejects the launch.
    """
    pad = _stage1_inter_dim_pad(
        kernelName2, inter_dim, intermediate_pad, has_stage2_bias
    )
    inst = _OPUS_STAGE1_BY_NAME.get(kernelName1)
    if pad == intermediate_pad or inst is None:
        return pad
    fit = pad - (pad - inter_dim) % opus_a8w4_stage1_output_cols_per_tile(inst)
    return fit if fit >= 0 else pad


def _is_flydsl_stage2(stage2: Callable) -> bool:
    func = getattr(stage2, "func", stage2)
    return func is _flydsl_stage2_wrapper or getattr(func, "_is_flydsl_stage2", False)


def _is_a8w4_gfx942_stage1(stage1: Callable) -> bool:
    """Whether `stage1` runs a gfx942 a8w4 FlyDSL kernel (the `_g942` names), which
    allocates and returns its own sorted bf16 intermediate."""
    if getattr(stage1, "func", stage1) is not _flydsl_stage1_wrapper:
        return False
    kernel_name = getattr(stage1, "keywords", {}).get("kernelName", "")
    return _get_flydsl_moe_kernels().is_a8w4_gfx942_kernel(kernel_name)


def _stage2_honors_runtime_reduce_override(stage2: Callable) -> bool:
    """Return whether stage2 reaches common runtime reduce resolution."""
    if not _is_flydsl_stage2(stage2):
        return False
    kernel_name = getattr(stage2, "keywords", {}).get("kernelName", "")
    parsed = _get_flydsl_moe_kernels().get_flydsl_kernel_params(kernel_name)
    if parsed is None:
        raise ValueError(
            "Runtime reduce overrides require a recognized FlyDSL stage2 "
            f"kernel, got {kernel_name!r}"
        )
    # The a16w-mix launcher returns before the environment override.
    # MXFP4, INT4 and BF16 follow only their configured kernel mode, so
    # AITER_FLYDSL_FORCE_REDUCE must not skip the output zero-init of an
    # atomic name (the atomic would add into stale memory).
    return not (
        parsed.get("a_dtype") == "bf16"
        and parsed.get("b_dtype") in ("fp4", "int4", "bf16")
    )


def stage2_uses_route_reduce(stage2: Callable) -> bool:
    """Return True when stage2 writes per-slot route output then reduces it."""
    func = getattr(stage2, "func", stage2)
    kernel_name = getattr(stage2, "keywords", {}).get("kernelName", "")
    if _is_flydsl_stage2(func):
        parsed = _get_flydsl_moe_kernels().get_flydsl_kernel_params(kernel_name)
        if parsed is None:
            return False
        # The a16w-mix launcher honors explicit atomic/reduce table modes for
        # MXFP4, INT4 and BF16; sorting must allocate the matching output layout.
        return parsed.get("mode", "atomic") == "reduce"
    if func is _opus_a8w4.opus_a8w4_stage2_wrapper:
        return _opus_a8w4.stage2_uses_route_reduce(stage2)
    if func is _flydsl_v2_stage2_wrapper:
        cfg = parse_flydsl_v2_gemm2_kernel(kernel_name)
        return cfg is not None and cfg.get("epilog") == "reduce"
    return False


def _stage2_runtime_uses_route_reduce(
    stage2: Callable,
    token_num: int,
    model_dim: int,
    *,
    force_reduce: bool | None = None,
    stage2_fp8: bool | None = None,
    requires_reduce: bool | None = None,
) -> bool:
    """Return the effective route-output mode used by stage2 at runtime
    (`resolve_flydsl_stage2_mode`'s arguments)."""
    if stage2_uses_route_reduce(stage2):
        return True
    if not _stage2_honors_runtime_reduce_override(stage2):
        return False
    kernel_name = getattr(stage2, "keywords", {}).get("kernelName", "")
    parsed = _get_flydsl_moe_kernels().get_flydsl_kernel_params(kernel_name)
    assert parsed is not None
    mode = _get_flydsl_moe_kernels().resolve_flydsl_stage2_mode(
        parsed.get("mode", "atomic"),
        token_num,
        model_dim,
        2,
        parsed.get("b_dtype", ""),
        False,
        force_reduce=force_reduce,
        # The per-token launcher has no packed FP8 route output. Its atomic
        # mode still needs the sort to clear the output when this switch is on.
        stage2_fp8=False if parsed.get("per_token") else stage2_fp8,
        requires_reduce=requires_reduce,
    )
    return mode == "reduce"


def _stage2_uses_fp8_route_output(
    stage2: Callable,
    *,
    stage2_fp8: bool | None = None,
    return_per_slot: bool = False,
) -> bool:
    """Return whether runtime reduce output uses packed FP8 value/scale rows."""
    if stage2_fp8 is None:
        stage2_fp8 = os.environ.get("AITER_FLYDSL_STAGE2_FP8", "0") == "1"
    if return_per_slot or not _stage2_honors_runtime_reduce_override(stage2):
        return False
    kernel_name = getattr(stage2, "keywords", {}).get("kernelName", "")
    parsed = _get_flydsl_moe_kernels().get_flydsl_kernel_params(kernel_name)
    assert parsed is not None
    if not stage2_fp8 and parsed.get("route_out_dtype") != "fp8":
        return False
    return not parsed.get("per_token") and parsed.get("b_dtype") in ("fp4", "fp8")


def _flydsl_v2_stage2_fp8_route_out(
    cfg: dict | None, stage2_fp8: bool | None = None
) -> bool:
    """Return whether a parsed v2 GEMM2 name writes FP8 route rows; `stage2_fp8`
    (None: AITER_FLYDSL_STAGE2_FP8) selects them for every reduce name."""
    if cfg is None or cfg["epilog"] != "reduce":
        return False
    if stage2_fp8 is None:
        stage2_fp8 = _flydsl_stage2_fp8_enabled()
    return cfg["out_dtype"] == "fp8" or stage2_fp8


def _flydsl_route_output_nbytes(
    stage2: Callable,
    token_num: int,
    topk: int,
    model_dim: int,
    output_element_size: int,
    *,
    stage2_fp8: bool | None = None,
    return_per_slot: bool = False,
) -> int:
    """Return bytes allocated by the effective common stage2 reduce output."""
    if _stage2_uses_fp8_route_output(
        stage2,
        stage2_fp8=stage2_fp8,
        return_per_slot=return_per_slot,
    ):
        from aiter.ops.flydsl.kernels.mxfp4_gemm_common import fp8out_row_bytes

        kernels = _get_flydsl_moe_kernels()
        row_bytes = fp8out_row_bytes(
            model_dim,
            scale_blk=kernels._S2_LEGACY_FP8_SCALE_BLK,
            pitch_align=kernels._S2_LEGACY_FP8_PITCH_ALIGN,
        )
        return int(token_num) * int(topk) * int(row_bytes)
    return fhmoe_reduce_output_nbytes(
        token_num,
        topk,
        model_dim,
        output_element_size,
    )


def _validate_flydsl_route_output_nbytes(route_output_nbytes: int) -> None:
    if route_output_nbytes > FHMOE_BUFFER_MAX_BYTES:
        raise NotImplementedError(
            "FlyDSL stage2 reduce output exceeds the current 32-bit "
            f"buffer-addressing limit: {route_output_nbytes} bytes"
        )


def _normalize_bias_for_kernel(
    bias: torch.Tensor | None,
) -> torch.Tensor | None:
    if bias is None:
        return bias
    if bias.dtype != torch.float32:
        raise TypeError(f"MoE bias must be fp32, got {bias.dtype}")
    return bias


# TODO: remove this function once kernel handles padding in the runtime
def _get_padding_for_flydsl(
    inter_dim_pad,
    model_dim_pad,
    bias: torch.Tensor | None = None,
):
    if bias is not None:
        return 0, 0
    return inter_dim_pad, model_dim_pad


def _flydsl_stage1_wrapper(
    hidden_states,
    w1,
    w2,
    sorted_token_ids,
    sorted_expert_ids,
    num_valid_ids,
    out,
    topk,
    kernelName="",
    activation=ActivationType.Silu,
    w1_scale=None,
    a1_scale=None,
    sorted_weights=None,
    out_scale=None,
    out_scale_sorted=None,
    bias1=None,
    topk_ids=None,
    swiglu_limit: float | None = None,
    situ_beta: float = 1.0,
    situ_linear_beta: float = 1.0,
    inter_dim_pad: int = 0,
    model_dim_pad: int = 0,
    out_dtype: str | None = None,
    v2_output_layout: bool = False,
    fused_shared_w1=None,
    fused_shared_w1_scale=None,
    shared_inter_bf16=None,
    block_m: int | None = None,
    gate_mode: str | None = None,
    **_kwargs,
):
    inter_dim_pad, model_dim_pad = _get_padding_for_flydsl(
        inter_dim_pad, model_dim_pad, bias1
    )
    moe_kernels = _get_flydsl_moe_kernels()
    parsed = moe_kernels.get_flydsl_kernel_params(kernelName)
    if parsed is None:
        raise ValueError(f"Invalid FlyDSL kernel name: {kernelName}")
    # A16W4 and per-token FP8 stage 1 read one expert ID per M tile. A different sort
    # block can make it read the wrong expert's weights and bias.
    if (
        (kernelName.startswith("flydsl_moe1_abf16_wfp4_") or parsed.get("per_token"))
        and block_m is not None
        and int(block_m) != parsed["tile_m"]
    ):
        raise ValueError(
            f"FlyDSL stage1 sorting layout mismatch: moe_sorting uses "
            f"block_m={block_m}, but {kernelName} expects {parsed['tile_m']}"
        )
    if out_dtype is not None:
        parsed = {**parsed, "out_dtype": out_dtype}
    if gate_mode is not None:
        parsed = {**parsed, "gate_mode": gate_mode}
    if activation == ActivationType.Swiglu:
        act = "swiglu"
    elif activation == ActivationType.Situv2:
        act = "situv2"
    elif activation == ActivationType.Silu:
        act = "silu"
    elif activation == ActivationType.Gelu and parsed.get("per_token"):
        act = "gelu"
    elif activation == ActivationType.GeluTanh and parsed.get("per_token"):
        act = "gelu_tanh"
    else:
        raise ValueError(f"Unsupported activation for FlyDSL MoE stage1: {activation}")
    _a_scale_one = parsed.get("a_scale_one", False)
    return moe_kernels.flydsl_moe_stage1(
        a=hidden_states,
        w1=w1,
        sorted_token_ids=sorted_token_ids,
        sorted_expert_ids=sorted_expert_ids,
        num_valid_ids=num_valid_ids,
        out=out,
        topk=topk,
        tile_m=parsed["tile_m"],
        tile_n=parsed["tile_n"],
        tile_k=parsed["tile_k"],
        a_dtype=parsed["a_dtype"],
        b_dtype=parsed["b_dtype"],
        out_dtype=parsed["out_dtype"],
        act=act,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
        w1_scale=w1_scale,
        a1_scale=a1_scale,
        sorted_weights=sorted_weights,
        use_async_copy=True,
        k_batch=parsed.get("k_batch", 1),
        # None, matching stage 2: the int4 registry emits no waves_per_eu key.
        waves_per_eu=parsed.get("waves_per_eu", None),
        b_nt=parsed.get("b_nt", 2),
        gate_mode=parsed.get("gate_mode", "separated"),
        inter_dim_pad=inter_dim_pad,
        model_dim_pad=model_dim_pad,
        bias=_normalize_bias_for_kernel(bias1),
        topk_ids=topk_ids,
        a_scale_one=_a_scale_one,
        xcd_swizzle=parsed.get("xcd_swizzle", 0),
        swiglu_limit=swiglu_limit,
        k_wave=parsed.get("k_wave", 1),
        v2_output_layout=v2_output_layout,
        # select the gfx942 a8w4 kernel and its x input by name, not by dtype / arch
        in_dtype=parsed.get("in_dtype"),
        x_layout=parsed.get("x_layout"),
        fused_shared_w1=fused_shared_w1,
        fused_shared_w1_scale=fused_shared_w1_scale,
        shared_inter_bf16=shared_inter_bf16,
        shared_tile=moe_kernels.a16w4_shared_tile_from_params(parsed),
        per_token=parsed.get("per_token", False),
    )


def _check_reduction_routes(a_dtype: torch.dtype, w_dtype: torch.dtype) -> bool:
    # Check the original activations. A4W4 may also use FP8 between stages.
    return w_dtype == dtypes.fp4x2 and a_dtype in (dtypes.fp4x2, dtypes.fp8)


def _flydsl_stage2_wrapper(
    inter_states,
    w1,
    w2,
    sorted_token_ids,
    sorted_expert_ids,
    num_valid_ids,
    out,
    topk,
    kernelName="",
    w2_scale=None,
    a2_scale=None,
    sorted_weights=None,
    bias2=None,
    block_m=None,
    inter_dim_pad: int = 0,
    model_dim_pad: int = 0,
    expert_mask=None,
    topk_ids=None,
    skip_dropped_routes: bool = False,
    use_valid_token_count=False,
    per_slot_out=None,
    fused_shared_w2=None,
    fused_shared_w2_scale=None,
    shared_inter_bf16=None,
    force_reduce=None,
    stage2_fp8=None,
    requires_reduce=None,
    zeroed_routes: torch.Tensor | None = None,
    **_kwargs,
):
    inter_dim_pad, model_dim_pad = _get_padding_for_flydsl(
        inter_dim_pad, model_dim_pad, bias2
    )
    # `parsed` is the static per-kernel params dict registered at
    # import time by `get_flydsl_stage2_kernels` (see
    # aiter/ops/flydsl/moe_kernels.py) and pre-populated into
    # `_KERNEL_PARAMS` by `_register_all_configs()`. Variant-specific
    # knobs that live on the kernel name (e.g. the
    # `..._persist_async_w4_cumul3` production variant adds
    # `use_async_copy=True / waves_per_eu=4 / cu_num_mul=3`) are
    # already baked into this dict, so the `parsed.get(..., default)`
    # calls below pick up the registered values for that kernel name
    # rather than always falling back to defaults.
    moe_kernels = _get_flydsl_moe_kernels()
    parsed = moe_kernels.get_flydsl_kernel_params(kernelName)
    if parsed is None:
        raise ValueError(f"Invalid FlyDSL kernel name: {kernelName}")
    effective_sort_block_m = parsed.get("sort_block_m", 0) or parsed["tile_m"]
    if block_m is not None and int(block_m) != effective_sort_block_m:
        raise ValueError(
            "FlyDSL stage2 sorting layout mismatch: "
            f"moe_sorting uses block_m={int(block_m)}, but {kernelName} expects "
            f"sort_block_m={effective_sort_block_m}. Select a kernel with "
            f"_sbm{int(block_m)}."
        )
    return moe_kernels._flydsl_moe_stage2_impl(
        zeroed_routes=zeroed_routes,
        inter_states=inter_states,
        w2=w2,
        sorted_token_ids=sorted_token_ids,
        sorted_expert_ids=sorted_expert_ids,
        num_valid_ids=num_valid_ids,
        out=out if per_slot_out is None else per_slot_out,
        topk=topk,
        tile_m=parsed["tile_m"],
        tile_n=parsed["tile_n"],
        tile_k=parsed["tile_k"],
        a_dtype=parsed["a_dtype"],
        b_dtype=parsed["b_dtype"],
        out_dtype=parsed["out_dtype"],
        mode=parsed.get("mode", "atomic"),
        w2_scale=w2_scale,
        a2_scale=a2_scale,
        sorted_weights=sorted_weights,
        sort_block_m=parsed.get("sort_block_m", 0),
        waves_per_eu=parsed.get("waves_per_eu", None),
        use_async_copy=parsed.get("use_async_copy", False),
        cu_num_mul=parsed.get("cu_num_mul", 1),
        b_nt=parsed.get("b_nt", 0),
        persist=parsed.get("persist", None),
        inter_dim_pad=inter_dim_pad,
        model_dim_pad=model_dim_pad,
        bias=bias2,
        xcd_swizzle=parsed.get("xcd_swizzle", 0),
        return_per_slot=per_slot_out is not None,
        expert_mask=expert_mask,
        topk_ids=topk_ids,
        skip_dropped_routes=skip_dropped_routes,
        use_valid_token_count=use_valid_token_count,
        fp8_route_out=parsed.get("route_out_dtype") == "fp8",
        fused_shared_w2=fused_shared_w2,
        fused_shared_w2_scale=fused_shared_w2_scale,
        shared_inter_bf16=shared_inter_bf16,
        shared_tile=moe_kernels.a16w4_shared_tile_from_params(parsed),
        force_reduce=force_reduce,
        stage2_fp8=stage2_fp8,
        requires_reduce=requires_reduce,
        per_token=parsed.get("per_token", False),
    )


def _empty_u8(device):
    return torch.empty((0,), dtype=torch.uint8, device=device)


def _mxfp4_scale_u8(scale):
    """FlyDSL can't ingest fp4/e8m0 dtype codes via DLPack, so pass a uint8 view (the
    same reinterpret_cast HIP does). Returns the uint8 view, or the input (already
    uint8, or None) unchanged.

    Not memoized: tensors hash by identity, so per-call intermediates never hit and
    the cache would pin them on the device instead."""
    if scale is not None and scale.element_size() == 1 and scale.dtype != torch.uint8:
        return scale.view(torch.uint8)
    return scale


# Grow-only stage2 scratch, keyed by (device, stream, slot).
_STAGE2_SCRATCH: dict = {}


def _stage2_scratch(slot, shape, dtype, device):
    """Reusable scatter/reduce target: it is consumed before the wrapper returns,
    and allocating it per call (~2 GiB at 16K tokens for DeepSeek-R1) can OOM a
    fragmented, capped caching allocator. Graph capture allocates as before."""
    if torch.cuda.is_current_stream_capturing():
        return torch.empty(shape, dtype=dtype, device=device)
    nbytes = math.prod(shape) * dtype.itemsize
    key = (device, torch.cuda.current_stream(device).cuda_stream, slot)
    buf = _STAGE2_SCRATCH.get(key)
    if buf is None or buf.numel() < nbytes:
        _STAGE2_SCRATCH.pop(key, None)
        del buf  # Drop the local reference before allocating the larger buffer.
        buf = torch.empty(nbytes, dtype=torch.uint8, device=device)
        _STAGE2_SCRATCH[key] = buf
    return buf[:nbytes].view(dtype).view(shape)


def _flydsl_v2_stage2_per_slot(
    per_slot_out,
    cfg,
    inter_states,
    w2,
    sorted_token_ids,
    sorted_expert_ids,
    num_valid_ids,
    topk,
    *,
    model_dim,
    inter_dim,
    num_experts,
    w2_scale,
    a2_scale,
    sorted_weights,
    bias2,
    block_m,
    is_ep,
    use_valid_token_count,
):
    from aiter.ops.flydsl.kernels.mxmoe_dispatcher import mxfp4_moe_gemm2

    sbm = cfg["sort_block_m"] or (int(block_m) if block_m else cfg["tile_m"])
    if cfg["sort_block_m"] and block_m is not None and int(block_m) != sbm:
        raise ValueError(
            "FlyDSL v2 stage2 sorting layout mismatch: moe_sorting uses "
            f"block_m={int(block_m)}, but the kernel expects sort_block_m={sbm}."
        )
    mxfp4_moe_gemm2(
        inter_sorted_quant=_mxfp4_scale_u8(inter_states),
        inter_sorted_shuffled_scale=_mxfp4_scale_u8(a2_scale),
        w2_u8=_mxfp4_scale_u8(w2),
        w2_scale_u8=_mxfp4_scale_u8(w2_scale),
        sorted_expert_ids=sorted_expert_ids,
        cumsum_tensor=num_valid_ids,
        sorted_token_ids=sorted_token_ids,
        sorted_weights=sorted_weights,
        out=per_slot_out,
        M_logical=per_slot_out.shape[0],
        max_sorted=inter_states.shape[0],
        NE=num_experts,
        D_HIDDEN=model_dim,
        D_INTER=inter_dim,
        topk=topk,
        BM=cfg["tile_m"],
        BN=cfg["tile_n"],
        BK=cfg["tile_k"],
        use_nt=cfg["use_nt"],
        a_dtype=cfg["a_dtype"],
        b_dtype=cfg["b_dtype"],
        epilog="reduce",
        SBM=sbm,
        persist=cfg["persist"],
        g2_bf16_lds=cfg["bf16_lds"],
        g2_spart=cfg["spart"],
        out_dtype="bf16",
        bias=bias2,
        is_ep=is_ep,
        use_valid_token_count=use_valid_token_count,
    )
    return per_slot_out


def _flydsl_v2_stage2_wrapper(
    inter_states,
    w1,
    w2,
    sorted_token_ids,
    sorted_expert_ids,
    num_valid_ids,
    out,
    topk,
    kernelName="",
    model_dim=0,
    inter_dim=0,
    num_experts=0,
    w2_scale=None,
    a2_scale=None,
    sorted_weights=None,
    bias2=None,
    block_m=None,
    expert_mask=None,
    topk_ids=None,
    topk_weights=None,
    reverse_sorted=None,
    use_valid_token_count=False,
    per_slot_out=None,
    scatter_intermediate=None,
    stage2_fp8=None,
    mxfp4_intermediate=None,
    clear_unwritten_routes: bool = False,
    zeroed_routes: torch.Tensor | None = None,
    **_kwargs,
):
    """``scatter_intermediate``: None (the default) or a dict. With a dict and the
    bf16 ``scatter`` epilogue, the wrapper does not call
    ``mxfp4_moe_scatter_reduce`` and does not write ``out``. It puts these items
    in the dict, so that the caller can do the top-k combine, for example in
    ``fused_moe_combine_reduce_scatter``:

    - ``inter``: [max_sorted, model_dim] bf16, one unweighted row for each sorted
      position. It is a stage-2 scratch buffer: use it before the next stage-2
      call on this stream.
    - ``reverse_sorted``: [M * topk] int32, the sorted position of each (token, k).
    - ``sorted_weights``: fp32, the weight of each sorted position.
    - ``topk``, ``M``, ``model_dim`` and ``MB``.

    With another epilogue, the dict is empty and ``out`` is complete. The wrapper
    clears the dict first, so a caller can use one dict for all calls.
    ``per_slot_out`` gives weighted per-(token, slot) rows of the ``reduce``
    epilogue instead; do not give both. ``stage2_fp8``, ``mxfp4_intermediate``:
    AITER_FLYDSL_STAGE2_FP8 and AITER_MXFP4_INTERMEDIATE as the caller read them;
    None reads them here."""
    if stage2_fp8 is None:
        stage2_fp8 = _flydsl_stage2_fp8_enabled()
    if mxfp4_intermediate is None:
        mxfp4_intermediate = _mxfp4_intermediate_enabled()
    if scatter_intermediate is not None:
        if per_slot_out is not None:
            raise ValueError("give per_slot_out or scatter_intermediate, not both")
        scatter_intermediate.clear()  # no items of an earlier call
    from aiter.ops.flydsl.kernels.mxmoe_dispatcher import (
        _validate_v2_gemm2_dtypes,
        mxfp4_moe_gemm2,
    )

    cfg = parse_flydsl_v2_gemm2_kernel(kernelName)
    if cfg is None:
        raise ValueError(f"Invalid FlyDSL v2 GEMM2 kernel name: {kernelName}")
    _validate_v2_gemm2_dtypes(cfg["a_dtype"], cfg["b_dtype"])
    if per_slot_out is not None:
        # The "reduce" epilog's per-(token, slot) rows, without the reduction.
        return _flydsl_v2_stage2_per_slot(
            per_slot_out,
            cfg,
            inter_states,
            w2,
            sorted_token_ids,
            sorted_expert_ids,
            num_valid_ids,
            topk,
            model_dim=model_dim,
            inter_dim=inter_dim,
            num_experts=num_experts,
            w2_scale=w2_scale,
            a2_scale=a2_scale,
            sorted_weights=sorted_weights,
            bias2=bias2,
            block_m=block_m,
            is_ep=expert_mask is not None,
            use_valid_token_count=use_valid_token_count,
        )

    bm = cfg["tile_m"]
    bn = cfg["tile_n"]
    bk = cfg["tile_k"]
    sbm = cfg["sort_block_m"] or (int(block_m) if block_m else bm)
    if cfg["sort_block_m"] and block_m is not None and int(block_m) != sbm:
        raise ValueError(
            "FlyDSL v2 stage2 sorting layout mismatch: moe_sorting uses "
            f"block_m={int(block_m)}, but the kernel expects sort_block_m={sbm}."
        )
    epilog = cfg["epilog"]
    max_sorted = inter_states.shape[0]

    token_num = out.shape[0]
    model_dim_runtime = out.shape[1]
    if epilog == "scatter" and not is_mxfp4_moe_scatter_supported(
        model_dim_runtime, topk
    ):
        raise NotImplementedError(
            "Generated MXMOE scatter auxiliary kernels do not cover "
            f"(model_dim={model_dim_runtime}, topk={topk})"
        )
    target = out
    if cfg["out_dtype"] not in ("bf16", "fp8") or (
        cfg["out_dtype"] == "fp8" and epilog != "reduce"
    ):
        raise ValueError(
            f"FlyDSL v2 GEMM2 {kernelName}: out_dtype must be bf16, or fp8 "
            "with epilog='reduce'"
        )
    _s2_fp8_inter = _flydsl_v2_stage2_fp8_route_out(cfg, stage2_fp8)
    if _s2_fp8_inter and (sorted_weights is None or topk_weights is None):
        if cfg["out_dtype"] == "fp8":
            raise ValueError(
                f"FlyDSL v2 GEMM2 {kernelName} applies the route weights in the "
                "reduction and requires sorted_weights and topk_weights "
                "(doweight_stage1=0)"
            )
        _s2_fp8_inter = False
    # AITER_MXFP4_INTERMEDIATE: the same deferred-weight route rows, values in MXFP4.
    _s2_fp4_inter = (
        not _s2_fp8_inter
        and epilog == "reduce"
        and mxfp4_intermediate
        and sorted_weights is not None
        and topk_weights is not None
        and model_dim_runtime % 32 == 0
    )
    _defer_w = _s2_fp8_inter or _s2_fp4_inter
    _fp8_scale_blk = None
    _fp8_pitch_align = None
    _s2_fp4_scatter = (
        epilog == "scatter"
        and bn in (128, 256)
        and bias2 is None
        and mxfp4_intermediate
    )
    target_scale = None
    if epilog == "scatter":
        if reverse_sorted is None or sorted_weights is None:
            raise ValueError(
                "epilog='scatter' FlyDSL GEMM2 requires reverse_sorted and sorted_weights"
            )
        if _s2_fp4_scatter:
            target = _stage2_scratch(
                "target", (max_sorted, model_dim_runtime // 2), torch.uint8, out.device
            )
            target_scale = _stage2_scratch(
                "scale", (max_sorted, model_dim_runtime // 32), torch.uint8, out.device
            )
        else:
            target = _stage2_scratch(
                "target", (max_sorted, model_dim_runtime), out.dtype, out.device
            )
    elif epilog == "reduce":
        if _s2_fp8_inter:
            from aiter.ops.flydsl.kernels.mxfp4_gemm_common import (
                FP8OUT_PITCH_ALIGN,
                FP8OUT_SCALE_BLK_MIN,
                fp8out_row_bytes,
                fp8out_scale_blk,
            )

            if model_dim_runtime % FP8OUT_SCALE_BLK_MIN != 0:
                raise ValueError(
                    "FP8 route output requires model_dim to be divisible "
                    f"by {FP8OUT_SCALE_BLK_MIN}"
                )
            _fp8_scale_blk = fp8out_scale_blk(model_dim_runtime)
            _fp8_pitch_align = FP8OUT_PITCH_ALIGN

            shape = (
                token_num * topk,
                fp8out_row_bytes(
                    model_dim_runtime,
                    scale_blk=_fp8_scale_blk,
                    pitch_align=_fp8_pitch_align,
                ),
            )
        elif _s2_fp4_inter:
            from aiter.ops.flydsl.kernels.mxfp4_gemm_common import fp4out_row_bytes

            shape = (token_num * topk, fp4out_row_bytes(model_dim_runtime))
        else:
            shape = (token_num, topk, model_dim_runtime)
        dtype = torch.uint8 if _defer_w else out.dtype
        if zeroed_routes is not None:
            from aiter.ops.flydsl.moe_kernels import _zeroed_route_view

            target = _zeroed_route_view(zeroed_routes, shape, dtype)
        else:
            target = _stage2_scratch("target", shape, dtype, out.device)
            if expert_mask is not None:
                # EP sorting also omits remote experts.
                target.zero_()
            elif clear_unwritten_routes:
                from aiter.ops.flydsl.moe_kernels import _clear_incomplete_rows

                _clear_incomplete_rows(
                    target,
                    topk_ids,
                    num_valid_ids,
                    token_num,
                    topk,
                    num_experts,
                    use_valid_token_count,
                )
    mxfp4_moe_gemm2(
        inter_sorted_quant=_mxfp4_scale_u8(inter_states),
        inter_sorted_shuffled_scale=_mxfp4_scale_u8(a2_scale),
        w2_u8=_mxfp4_scale_u8(w2),
        w2_scale_u8=_mxfp4_scale_u8(w2_scale),
        sorted_expert_ids=sorted_expert_ids,
        cumsum_tensor=num_valid_ids,
        sorted_token_ids=sorted_token_ids,
        sorted_weights=sorted_weights,
        out=target,
        M_logical=token_num,
        max_sorted=max_sorted,
        NE=num_experts,
        D_HIDDEN=model_dim,
        D_INTER=inter_dim,
        topk=topk,
        BM=bm,
        BN=bn,
        BK=bk,
        use_nt=cfg["use_nt"],
        a_dtype=cfg["a_dtype"],
        b_dtype=cfg["b_dtype"],
        epilog=epilog,
        SBM=sbm,
        persist=cfg["persist"],
        g2_bf16_lds=cfg["bf16_lds"],
        g2_spart=cfg["spart"],
        out_dtype=(
            "fp8"
            if _s2_fp8_inter
            else ("fp4" if (_s2_fp4_scatter or _s2_fp4_inter) else "bf16")
        ),
        bias=bias2,
        is_ep=expert_mask is not None,
        out_scale=target_scale,
        use_valid_token_count=use_valid_token_count,
        g2_scatter_lds_pairs=cfg["scatter_lds_pairs"]
        and not _s2_fp4_scatter
        and bias2 is None,
    )
    if _s2_fp4_scatter:
        aiter.mxfp4_moe_scatter_reduce_q(
            flat_out_q=target,
            flat_out_scale=target_scale,
            reverse_sorted=reverse_sorted,
            sorted_weights=sorted_weights,
            out=out,
            NE=num_experts,
            TOPK=topk,
            D_HIDDEN=model_dim_runtime,
            MB=bm,
        )
        return out
    if epilog == "scatter" and scatter_intermediate is not None:
        scatter_intermediate.update(
            inter=target,
            reverse_sorted=reverse_sorted,
            sorted_weights=sorted_weights,
            topk=topk,
            M=token_num,
            model_dim=model_dim_runtime,
            MB=bm,
        )
        return out
    if epilog == "scatter":
        aiter.mxfp4_moe_scatter_reduce(
            flat_out=target,
            reverse_sorted=reverse_sorted,
            sorted_weights=sorted_weights,
            out=out,
            NE=num_experts,
            TOPK=topk,
            D_HIDDEN=model_dim_runtime,
            MB=bm,
        )
        return out
    if epilog == "reduce":
        from aiter.ops.flydsl.moe_kernels import _run_moe_reduction

        _run_moe_reduction(
            target,
            out,
            token_num,
            topk,
            model_dim_runtime,
            expert_mask=expert_mask,
            topk_ids=topk_ids,
            is_fp8=_s2_fp8_inter,
            topk_weights=topk_weights if _defer_w else None,
            fp8_scale_blk=_fp8_scale_blk,
            fp8_pitch_align=_fp8_pitch_align,
            is_fp4=_s2_fp4_inter,
        )
    return out


def _flydsl_mxfp4_layout_is_compatible(q_dtype_a, gate_mode, gate_up_interleave=None):
    # FlyDSL's fp8-activation stage-1 kernels (MXFP4 and MXFP8 weights) read the
    # gate/up-interleaved preshuffle only: the registry builds each of them with
    # gate_mode "interleave" (the "_gui" names), whatever w1 is tagged with.
    if q_dtype_a == dtypes.fp8 and gate_mode != GateMode.INTERLEAVE:
        return False
    if gate_up_interleave is not None:
        return (gate_up_interleave is False and gate_mode == GateMode.SEPARATED) or (
            gate_up_interleave is True and gate_mode == GateMode.INTERLEAVE
        )
    return (
        q_dtype_a in (dtypes.bf16, dtypes.fp4x2) and gate_mode == GateMode.SEPARATED
    ) or (q_dtype_a == dtypes.fp8 and gate_mode == GateMode.INTERLEAVE)


def _a16w4_port_w_layout(activation):
    """w_layout the a16w-mix port compiles for this activation, or None.

    None means this activation is not the a16w4 SiTUv2 route. The string comes
    from a16wmix_w_layout, which is also what the port is launched with.
    """
    if ActivationType(activation) != ActivationType.Situv2:
        return None
    return a16wmix_w_layout()


def _a16w4_w1_layout_unsupported(
    activation, gate_mode, gate_up_interleave, scale_gate_up_interleave=None
):
    """Why the a16w-mix port cannot read this w1, or None.

    The SiTUv2 port reads separated gate/up (GGUU) w1 and w1_scale, the layout of
    shuffle_weight_a16w4(w1, 16, False) and shuffle_scale_a16w4(w1_scale, E, False).
    It ignores gate_mode, so gate_mode=INTERLEAVE contradicts the layout it reads
    and is rejected too. gate_up_interleave and scale_gate_up_interleave are the
    tags of w1 and w1_scale. An untagged w1 and w1_scale (None) with SEPARATED keep
    running: the bytes of a GUGU shuffle are not detectable.

    caller_gugu below is true if any signal says GUGU. That is right for
    the separated port only. A port that reads GUGU would have to accept a w1
    only when gate_mode is INTERLEAVE and both tags are True, so the
    port_gugu branch is not a ready-made rule for it.
    """
    layout = _a16w4_port_w_layout(activation)
    if layout is None:
        return None
    caller_gugu = (
        GateMode(gate_mode) == GateMode.INTERLEAVE
        or gate_up_interleave is True
        or scale_gate_up_interleave is True
    )
    port_gugu = layout == "guinterleave"
    if caller_gugu == port_gugu:
        return None
    if port_gugu:
        return (
            "separated (GGUU) w1; the a16w4 SiTUv2 kernel reads the "
            "gate/up-interleaved layout"
        )
    if gate_up_interleave is True or scale_gate_up_interleave is True:
        tagged = "w1" if gate_up_interleave is True else "w1_scale"
        return (
            f"{tagged} is tagged gate_up_interleave=True (gate/up-interleaved); "
            "the a16w4 SiTUv2 kernel reads separated gate/up, prepare w1 and "
            "w1_scale with shuffle_weight_a16w4(w1, 16, False) and "
            "shuffle_scale_a16w4(w1_scale, E, False)"
        )
    return (
        "gate_mode=INTERLEAVE asks for gate/up-interleaved w1; the a16w4 SiTUv2 "
        "kernel reads separated gate/up and ignores gate_mode, pass "
        "gate_mode=SEPARATED"
    )


def _fp8_gate_up_unsupported(
    arch, q_type, q_dtype_a, q_dtype_w, gate_mode, gate_up_interleave=None
):
    """fp8 activations into MXFP4 or MXFP8 weights on gfx950 whose gate/up layout
    FlyDSL's fp8 stage 1 does not read. Past that fallback only CK is left, which has
    no kernel for them there: CK2stages builds no fp8-activation MXFP4 instance and its
    MXFP8 module does not compile, and CK-Tile builds no fp8-activation split-K. Tuned
    MXMOE rows, which read either layout, still run them."""
    return (
        arch == "gfx950"
        and q_type == QuantType.per_1x32
        and q_dtype_a == dtypes.fp8
        and q_dtype_w in (dtypes.fp4x2, dtypes.fp8)
        and not _flydsl_mxfp4_layout_is_compatible(
            q_dtype_a, gate_mode, gate_up_interleave
        )
    )


def _opus_a8w4_stage1_layout_mismatch(gate_mode, gate_up_interleave=None):
    """Why an Opus a8w4 stage 1 cannot read this call's w1, or None. It takes no
    gate_mode and reads the gate/up-interleaved preshuffle only, and the tuned tables
    have no gate_mode column, so a tuned row may name it for separated gate/up."""
    if gate_mode == GateMode.INTERLEAVE and gate_up_interleave in (None, True):
        return None
    return (
        f"it reads {GateMode.INTERLEAVE.value} gate/up weights, got "
        f"gate_mode={gate_mode.value!r} and gate_up_interleave={gate_up_interleave}"
    )


def _flydsl_stage1_layout_mismatch(kernel_name, gate_mode, gate_up_interleave=None):
    """Why FlyDSL stage 1 `kernel_name` cannot read this call's w1, or None.

    It reads w1 in the gate/up layout of its registry entry (the fp8-activation "_gui"
    kernels: interleaved) whatever gate_mode the call passes, and the tuned tables
    have no gate_mode column, so a tuned row may name a kernel for the other layout.
    """
    params = _get_flydsl_moe_kernels().get_flydsl_kernel_params(kernel_name) or {}
    # The gfx942 a8w4 ("_g942") kernels read w1 relaid by shuffle_weight_a8w4_gfx942,
    # which refuses interleaved gate/up, and check_a8w4_gfx942_inputs refuses any
    # other w1, so their layout is checked where the weights are relaid.
    if _get_flydsl_moe_kernels().is_a8w4_gfx942_kernel(params):
        return None
    kernel_gate_mode = params.get("gate_mode")
    if kernel_gate_mode not in (GateMode.SEPARATED.value, GateMode.INTERLEAVE.value):
        return None
    kernel_interleave = kernel_gate_mode == GateMode.INTERLEAVE.value
    if kernel_interleave == (gate_mode == GateMode.INTERLEAVE) and (
        gate_up_interleave in (None, kernel_interleave)
    ):
        return None
    return (
        f"it reads {kernel_gate_mode} gate/up weights, got "
        f"gate_mode={gate_mode.value!r} and gate_up_interleave={gate_up_interleave}"
    )


def _a16w4_flydsl_row_takes_bias(
    gfx: str,
    kn1: str,
    kn2: str,
    activation: ActivationType,
    has_stage2_bias: bool,
    fully_shuffled: bool,
    out_dtype: torch.dtype,
    doweight_stage1: bool,
) -> bool:
    """Whether a tuned a16w4 FlyDSL row serves a call with a per-expert bias.

    Both weights must be preshuffled. The a16w4 (`abf16_wfp4`) stage 1 adds
    bias1. Stage 2 adds bias2 before applying the route weight and writing BF16.
    fused_moe hands a bias to the stages only for Swiglu, so any other activation
    would run the row without it.
    """
    return (
        gfx == "gfx950"
        and fully_shuffled
        and out_dtype == dtypes.bf16
        and not doweight_stage1
        and kn1.startswith("flydsl_moe1_abf16_wfp4_")
        and activation == ActivationType.Swiglu
        and (not has_stage2_bias or kn2.startswith("flydsl_moe2_abf16_wfp4_"))
    )


def _needs_swiglu_bias_support(dtype, quant_type):
    return dtype in [dtypes.bf16, dtypes.fp16] and quant_type == QuantType.per_1x32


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


def _flydsl_per_token(stage, name, q_type, q_dtype_a, q_dtype_w):
    """Check the scale layout before using a named FlyDSL stage.

    The same FP8 tile with and without `_pt` reads different scale formats.
    """
    per_token = False
    if not name.startswith("flydsl_moe2_layout_"):
        parsed = _get_flydsl_moe_kernels().get_flydsl_kernel_params(name)
        per_token = bool(parsed and parsed.get("per_token"))
    if per_token != (
        q_type == QuantType.per_Token and q_dtype_a == q_dtype_w == dtypes.fp8
    ):
        raise ValueError(
            f"[fused_moe] FlyDSL stage {stage} {name!r} does not match the call's "
            f"quantization ({q_type}, {q_dtype_a} x {q_dtype_w}): per_Token fp8 "
            "needs a `_pt` afp8_wfp8 kernel and only that call can use one"
        )
    return per_token


def _pt_fp8_require_layout(weights_shuffled, block_size_M, block_m):
    """A tuned per-token stage uses the stored weight layout and sort block."""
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


def _pt_fp8_flydsl_is_default(
    *,
    gfx,
    cu_num,
    has_tuned_row,
    run_1stage,
    dtype,
    q_dtype_a,
    q_dtype_w,
    q_type,
    activation,
    is_shuffled,
    use_g1u1,
):
    """Whether an untuned per_Token fp8 call defaults to the FlyDSL `_pt` pair
    instead of CK 2-stage.

    gfx950 with 256 CUs only, where the pair was measured against CK, and only the
    calls the default sends to the 2-stage path (``run_1stage`` is the default's
    1-stage ASM choice). A tuned row keeps its route; bias and
    stage-2 scatter raise in get_2stage_cfgs before this is asked. The pair applies
    a runtime swiglu_limit itself and, as CK, computes padded columns in full and
    reads w1 as separated gate / up whatever ``gate_mode`` says.
    """
    if gfx != "gfx950" or cu_num != 256 or has_tuned_row or run_1stage:
        return False
    # The caller checks tile support in _pt_fp8_require_tiles.
    return (
        q_type == QuantType.per_Token
        and q_dtype_a == dtypes.fp8
        and q_dtype_w == dtypes.fp8
        and dtype in (dtypes.bf16, dtypes.fp16)
        and activation
        in (
            ActivationType.Silu,
            ActivationType.Swiglu,
            ActivationType.Gelu,
            ActivationType.GeluTanh,
        )
        and use_g1u1
        and bool(is_shuffled)
    )


def _a16w4_reads_interleaved_w1(activation, gate_mode, gate_up_interleave=None):
    """Whether the a16w4 FlyDSL stage 1 reads gate/up-interleaved W1 for this call.

    It reads separated W1 (w_layout="standard"); SiLU calls with interleaved W1
    (shuffle_weight_a16w4(w1, 16, True)) use its w_layout="guinterleave" variant.
    """
    return (
        activation == ActivationType.Silu
        and gate_mode == GateMode.INTERLEAVE
        and gate_up_interleave is not False
    )


def _can_reroute_mxfp4_to_flydsl(
    *,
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
    gate_mode,
    gate_up_interleave=None,
    is_ep=False,
):
    """Whether the heuristic FlyDSL path accepts this MXFP4 shape and layout.

    SiLU calls with an expert mask (`is_ep`) are not taken: the a16w4 kernels do not
    run it, and CK-Tile's split-K does at the smallest token counts."""
    return (
        dtype == dtypes.bf16
        and q_type == QuantType.per_1x32
        and q_dtype_w == dtypes.fp4x2
        and q_dtype_a == dtypes.bf16
        and (
            activation == ActivationType.Swiglu
            or (activation == ActivationType.Silu and not is_ep)
        )
        and inter_dim % 128 == 0
        and model_dim % 256 == 0
        and (
            _flydsl_mxfp4_layout_is_compatible(q_dtype_a, gate_mode, gate_up_interleave)
            or _a16w4_reads_interleaved_w1(activation, gate_mode, gate_up_interleave)
        )
        and is_shuffled
        and use_g1u1
        and not doweight_stage1
    )


def _a16w4_flydsl_route(
    *,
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
    gate_mode,
    gate_up_interleave=None,
    is_ep=False,
):
    """The a16w4 FlyDSL route `fused_moe` takes for a bf16-activation MXFP4 call, or None.

    "SiTUv2", "Swiglu" (re-routed off CK-Tile for inter_dim % 256 != 0) or "SiLU"
    (gfx950, without expert mask: those calls keep the route they had). The legacy
    `_fused_moe_impl` and moev2's `a16w4_unsupported` then reject what the kernels
    cannot run (arch, bias, expert masking, layout).
    """
    if (
        q_dtype_a != dtypes.bf16
        or q_dtype_w != dtypes.fp4x2
        or q_type != QuantType.per_1x32
    ):
        return None
    if activation == ActivationType.Situv2:
        return "SiTUv2"
    if activation == ActivationType.Swiglu and inter_dim % 256 != 0:
        route = "Swiglu"
    elif activation == ActivationType.Silu and get_gfx_runtime() == "gfx950":
        route = "SiLU"
    else:
        return None
    takes = _can_reroute_mxfp4_to_flydsl(
        model_dim=model_dim,
        inter_dim=inter_dim,
        dtype=dtype,
        q_dtype_a=q_dtype_a,
        q_dtype_w=q_dtype_w,
        q_type=q_type,
        activation=activation,
        is_shuffled=is_shuffled,
        use_g1u1=use_g1u1,
        doweight_stage1=doweight_stage1,
        gate_mode=gate_mode,
        gate_up_interleave=gate_up_interleave,
        is_ep=is_ep,
    )
    return route if takes else None


def _a16w4_route_takes_bias(route, arch, gate_mode):
    """Whether the a16w4 FlyDSL `route` runs a per-expert bias: only SwiGLU hands it to
    the stages, with separated weights, and its largest default tile needs 128 KiB of
    LDS, more than gfx942 provides."""
    return route == "Swiglu" and arch == "gfx950" and gate_mode == GateMode.SEPARATED


def supports_a16w4_moe(
    *,
    activation,
    model_dim,
    inter_dim,
    gate_mode=GateMode.SEPARATED,
    dtype=dtypes.bf16,
    has_bias=False,
    has_expert_mask=False,
) -> bool:
    """Whether `fused_moe` runs this MXFP4 MoE with bf16 activations (a16w4) on this GPU.

    The call is `fused_moe(..., activation=activation, quant_type=QuantType.per_1x32,
    quant_dtype_a=dtypes.bf16, gate_mode=gate_mode)` with fp4x2 weights prepared by
    `shuffle_weight_a16w4` / `shuffle_scale_a16w4` (W1 gate/up-interleaved when
    `gate_mode` is INTERLEAVE), g1u1 W1, `doweight_stage1=False` and a `dtype` output,
    `has_bias` for per-expert biases and `has_expert_mask` for an expert mask. True
    when every token count runs with neither operand quantized, on the a16w4 FlyDSL
    kernels: SiTUv2, Swiglu with inter_dim % 256 != 0 and, on gfx950, SiLU, within the
    shapes those kernels take (inter_dim % 128 == 0, model_dim % 256 == 0). SiLU with
    interleaved W1 runs its smallest batches on CK-Tile's split-K, in bf16 too. False
    when `fused_moe` would quantize the activations or raise, and for Swiglu with
    inter_dim % 256 == 0, which runs on CK-Tile. With `has_bias`, True only for Swiglu
    with separated W1 on gfx950. `resolve_activation_dtype` answers which activation
    dtype `fused_moe` picks when `quant_dtype_a` is not given.
    """
    try:
        activation = ActivationType(activation)
        gate_mode = GateMode(gate_mode)
    except (TypeError, ValueError):
        return False  # not an activation or a gate mode
    interleaved = gate_mode == GateMode.INTERLEAVE
    route = _a16w4_flydsl_route(
        model_dim=model_dim,
        inter_dim=inter_dim,
        dtype=dtype,
        q_dtype_a=dtypes.bf16,
        q_dtype_w=dtypes.fp4x2,
        q_type=QuantType.per_1x32,
        activation=activation,
        is_shuffled=True,
        use_g1u1=True,
        doweight_stage1=False,
        gate_mode=gate_mode,
        gate_up_interleave=interleaved,
        is_ep=has_expert_mask,
    )
    arch = get_gfx_runtime()
    if route is None or has_expert_mask or arch not in ("gfx942", "gfx950"):
        return False
    if has_bias and not _a16w4_route_takes_bias(route, arch, gate_mode):
        return False
    if route == "SiTUv2":
        return (
            dtype in (dtypes.bf16, dtypes.fp16)
            and not interleaved
            and inter_dim % 128 == 0
            and model_dim % 256 == 0
        )
    return True
