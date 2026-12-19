# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

# user interface

import functools
import os

import torch

from ..jit.core import compile_ops
from ..jit.utils.chip_info import get_gfx, get_gfx_runtime
from ..plugin import route as _route
from ..utility import dtypes
from ..utility.graph_alloc import capture_scoped_cache, persistent_alloc
from . import topk_decode_gate as _gate

# Re-exported: callers and tests reach the gate through this module.
from .topk_decode_gate import (
    _ADAPTIVE_BANDS,  # noqa: F401
    _ADAPTIVE_BANDS_BY_K_GROUP,  # noqa: F401
    _ADAPTIVE_WIDTHS,  # noqa: F401
    _FLYDSL_TOPK_DECODE_GATES,
    _FLYDSL_TOPK_DECODE_KS,
    BACKEND_ADAPTIVE,
    BACKEND_DEFAULT,
    BACKEND_SINGLE,
    _decode_backend,  # noqa: F401
    _in_bands,  # noqa: F401
    decode_adaptive_gate_width,  # noqa: F401
    decode_adaptive_width,  # noqa: F401
    decode_backend_for_shape,
)


# Raw binding: no argument validation, correction_bias must be a real tensor.
# Callers should use topk_gating() below.
@compile_ops("module_moe_topk", fc_name="topk_gating", develop=True)
def topk_gating_fwd(
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor,
    need_renorm: bool,
    routed_scaling_factor: float = 1.0,
    score_func: str = "sqrtsoftplus",
    num_shared_experts: int = 0,
    num_valid_rows: torch.Tensor | None = None,
) -> None: ...


_VALID_SCORE_FUNCS = {"sqrtsoftplus", "sigmoid", "softmax"}
_GFX1250_SIGMOID_EXPERTS = {512, 768, 896, 900, 1024}
# Top-K and the Top-(K+1) candidates HERD routing hands to fused_moe(herd_topk=K).
_GFX1250_SIGMOID_TOPKS = {4, 5, 8, 9, 16, 17}


def _can_use_gfx1250_exact_sigmoid_topk(
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> bool:
    """Whether biased_grouped_topk sends this call to the gfx1250 Triton
    sigmoid top-k: the tensors satisfy its measured contract and miss the
    multi-wave kernel of biased_grouped_topk_hip.

    The multi-wave test is the HIP entry's: the memoised topk_reg_mw_supports
    for the shape and dtypes, plus a row pitch of whole quads (the validated
    range; test_exact_sigmoid_topk_matches_torch relies on pitch E + 17 taking
    Triton) and equal output row strides (the HIP op writes both outputs with
    the row stride of topk_ids). The kernel's loads take any pointer alignment,
    so the test reads no data_ptr(). biased_grouped_topk is an opaque custom
    op, so torch.compile never traces this: compiled and eager calls run it on
    the same real tensors."""
    if not gating_output.is_cuda or gating_output.ndim != 2:
        return False
    rows, experts = gating_output.shape
    if topk_ids.ndim != 2 or topk_ids.shape[0] != rows:
        return False
    topk = topk_ids.shape[1]
    if (
        rows == 0
        or experts not in _GFX1250_SIGMOID_EXPERTS
        or topk not in _GFX1250_SIGMOID_TOPKS
    ):
        return False
    pitch = gating_output.stride(0)
    w_pitch = topk_weights.stride(0)
    id_pitch = topk_ids.stride(0)
    bias_dtype = correction_bias.dtype
    device = gating_output.device
    input_ok = (
        gating_output.dtype == torch.bfloat16
        and gating_output.stride(1) == 1
        and pitch >= experts
    )
    bias_ok = (
        correction_bias.shape == (experts,)
        and bias_dtype in (torch.bfloat16, torch.float32)
        and correction_bias.stride(0) == 1
    )
    outputs_ok = (
        topk_weights.shape == topk_ids.shape == (rows, topk)
        and (topk_weights.dtype, topk_ids.dtype) == (torch.float32, torch.int32)
        and topk_weights.stride(1) == topk_ids.stride(1) == 1
        and w_pitch >= topk
        and id_pitch >= topk
    )
    same_device = (
        correction_bias.device == topk_weights.device == topk_ids.device == device
    )
    if not input_ok or not bias_ok or not outputs_ok or not same_device:
        return False
    if get_gfx_runtime() not in ("gfx1250", "gfx1250-strict"):
        return False
    return not (
        pitch % 4 == 0
        and w_pitch == id_pitch
        and _reg_mw_supports_cached(
            experts, topk, torch.bfloat16, bias_dtype, device.index
        )
    )


@compile_ops("module_moe_asm")
def topk_reg_mw_supports(
    num_experts: int,
    topk: int,
    gating_dtype: int,
    bias_dtype: int,
    device_id: int = -1,
) -> bool: ...


@functools.lru_cache(maxsize=256)
def _reg_mw_supports_cached(
    num_experts: int,
    topk: int,
    gating_dtype: torch.dtype,
    bias_dtype: torch.dtype,
    device: int,
) -> bool:
    """topk_reg_mw_supports() memoised. Safe to cache: it is a pure function of
    these arguments and of the device's architecture, and the device is in the
    key."""
    return bool(
        topk_reg_mw_supports(
            num_experts,
            topk,
            dtypes._aiter_dtype_id(gating_dtype),
            dtypes._aiter_dtype_id(bias_dtype),
            device,
        )
    )


def _gfx1250_exact_sigmoid_topk(
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    need_renorm: bool,
    routed_scaling_factor: float,
    num_valid_rows: torch.Tensor | None,
) -> None:
    from .triton.moe.moe_routing.topk_gating import exact_sigmoid_biased_topk

    exact_sigmoid_biased_topk(
        gating_output,
        correction_bias,
        topk_weights,
        topk_ids,
        need_renorm,
        routed_scaling_factor,
        num_valid_rows,
    )


_FLYDSL_USE_HERD = os.environ.get("AITER_FLYDSL_USE_HERD", "0") == "1"
_FLYDSL_HERD_MIN_M = int(
    os.environ.get(
        "AITER_FLYDSL_HERD_MIN_M", os.environ.get("AITER_TRITON_HERD_MIN_M", "16")
    )
)
# fused_moe(herd_topk) takes at most HERD_ROUTE_BLOCK (1024) tokens.
_FLYDSL_HERD_MAX_M = int(
    os.environ.get(
        "AITER_FLYDSL_HERD_MAX_M", os.environ.get("AITER_TRITON_HERD_MAX_M", "1024")
    )
)


def _use_flydsl_herd(
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor | None,
    score_func: str,
    need_renorm: bool = True,
) -> bool:
    """Whether this call matches an opt-in HERD model profile."""
    if not _FLYDSL_USE_HERD:
        return False
    if gating_output.dim() != 2:
        return False
    tokens = gating_output.shape[0]
    if get_gfx() != "gfx950" or not (
        _FLYDSL_HERD_MIN_M <= tokens <= _FLYDSL_HERD_MAX_M
    ):
        return False

    from .flydsl.herd_topk import herd_topk_gating_supported

    return herd_topk_gating_supported(
        topk_weights,
        topk_indices,
        gating_output,
        correction_bias,
        score_func,
        need_renorm,
    )


# The FlyDSL sqrtsoftplus router (flydsl/sqrtsoftplus_topk.py) takes the DeepSeek-V4 /
# V4.1 shapes on gfx950: 384 experts top-6 and 128 experts top-3, bit for bit the HIP
# topk_gating_kernel_opt. Verified and faster up to this many rows; larger stay on HIP.
_FLYDSL_SQRTSOFTPLUS_MAX_M = 16384


def _use_flydsl_sqrtsoftplus_topk(
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor,
    need_renorm: bool,
    routed_scaling_factor: float,
    score_func: str,
    num_shared_experts: int,
    num_valid_rows: torch.Tensor | None,
) -> bool:
    if (
        score_func != "sqrtsoftplus"
        or num_shared_experts != 0
        or gating_output.dim() != 2
        or gating_output.shape[1] not in (384, 128)
        or gating_output.shape[0] > _FLYDSL_SQRTSOFTPLUS_MAX_M
    ):
        return False
    try:
        from .flydsl.sqrtsoftplus_topk import sqrtsoftplus_topk_supported
    except ImportError:  # no FlyDSL in this environment
        return False
    return sqrtsoftplus_topk_supported(
        topk_weights,
        topk_indices,
        gating_output,
        correction_bias,
        need_renorm,
        routed_scaling_factor,
        score_func,
        num_shared_experts,
        num_valid_rows,
    )


def _valid_bias_dtypes(gating_dtype: torch.dtype) -> tuple[torch.dtype, ...]:
    """Bias dtypes instantiated for this gating dtype; see _AITER_TOPK_GATING_SLICE.

    Checked in Python because the C++ side aborts rather than raising.
    """
    if gating_dtype is torch.float16:
        return (torch.float32,)
    return (torch.float32, torch.bfloat16)


def _topk_gating_fake(*args, **kwargs) -> None:
    """Every result of this op is one of its in-place writes -- ``topk_weights``
    and ``topk_indices`` -- so a trace of it produces nothing. The fake is what
    lets `route` register the op, which keeps the plugin's dispatch out of a
    caller's compiled graph."""
    return


@_route(op="topk_gating", version=1, fake=_topk_gating_fake)
def topk_gating(
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor | None = None,
    need_renorm: bool = True,
    routed_scaling_factor: float = 1.0,
    score_func: str = "sqrtsoftplus",
    num_shared_experts: int = 0,
    num_valid_rows: torch.Tensor | None = None,
) -> None:
    """Unified fused topk gating for MoE routing.

    Args:
        score_func: one of {"sqrtsoftplus" (DeepSeek V4-Pro default),
                            "sigmoid" (Llama4),
                            "softmax" (DeepSeek V3 / classic MoE)}.
            This scores the routed prefix only.
        correction_bias: optional bias tensor, pass None for no bias. Must be
            float32, or bfloat16 when gating_output is not float16. Sized to
            the routed expert count, not the shared columns.
        num_shared_experts: trailing columns of gating_output scored with
            sigmoid and written after the routed top-k. 0, 1, 2, 4 or 8.
            topk_weights must be wide enough for those columns, and it must
            share its row stride with topk_indices. Shared-expert ids are not
            written; the caller prefills them.
        num_valid_rows: optional int32 device tensor whose first element is
            the count of real rows. Rows at or past it are padding: their
            routed ids are written -1 (which expert-parallel dispatch skips)
            and their weights 0; shared columns are written as for any row.
            Read on device, so a replayed CUDA graph follows each step's count.
    """
    assert (
        score_func in _VALID_SCORE_FUNCS
    ), f"Unknown score_func '{score_func}', expected one of {_VALID_SCORE_FUNCS}"
    if num_shared_experts not in (0, 1, 2, 4, 8):
        raise ValueError(
            f"num_shared_experts must be 0, 1, 2, 4 or 8, got {num_shared_experts}"
        )
    if correction_bias is None:
        correction_bias = torch.empty(
            0, dtype=torch.float32, device=gating_output.device
        )
    else:
        valid = _valid_bias_dtypes(gating_output.dtype)
        assert correction_bias.dtype in valid, (
            f"correction_bias dtype {correction_bias.dtype} is not supported for "
            f"{gating_output.dtype} gating_output, expected one of {valid}"
        )
    if num_shared_experts == 0 and _use_flydsl_herd(
        topk_weights,
        topk_indices,
        gating_output,
        correction_bias,
        score_func,
        need_renorm,
    ):
        from .flydsl.herd_topk import herd_topk_gating

        herd_topk_gating(
            topk_weights,
            topk_indices,
            gating_output,
            correction_bias,
            need_renorm,
            routed_scaling_factor,
            score_func,
            num_valid_rows,
        )
        return
    if _use_flydsl_sqrtsoftplus_topk(
        topk_weights,
        topk_indices,
        gating_output,
        correction_bias,
        need_renorm,
        routed_scaling_factor,
        score_func,
        num_shared_experts,
        num_valid_rows,
    ):
        from .flydsl.sqrtsoftplus_topk import sqrtsoftplus_topk

        sqrtsoftplus_topk(
            topk_weights,
            topk_indices,
            gating_output,
            correction_bias,
            need_renorm,
            routed_scaling_factor,
            num_valid_rows,
        )
        return
    topk_gating_fwd(
        topk_weights,
        topk_indices,
        gating_output,
        correction_bias,
        need_renorm,
        routed_scaling_factor,
        score_func,
        num_shared_experts,
        num_valid_rows,
    )


def topk_gating_placed_supported(
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor | None,
    dispatch: torch.Tensor,
    replica_count: torch.Tensor,
    replicas: torch.Tensor,
    load: torch.Tensor | None = None,
    record_on: torch.Tensor | None = None,
    dp_size: int = 1,
    dp_rank: int = 0,
    need_renorm: bool = True,
    routed_scaling_factor: float = 1.0,
    score_func: str = "sqrtsoftplus",
    num_valid_rows: torch.Tensor | None = None,
) -> bool:
    """Whether ``topk_gating_placed`` takes this call. Metadata only: it never
    reads device memory, so it may be asked once per layout and cached by the
    caller, or asked on every call.

    True exactly when ``topk_gating`` with the same routing arguments (and
    ``num_shared_experts=0``) would run the FlyDSL sqrtsoftplus router -- the
    score function, the (384, 6) / (128, 3) shapes, gfx950, at most
    ``_FLYDSL_SQRTSOFTPLUS_MAX_M`` rows, ``sqrtsoftplus_topk_supported`` -- and
    that router takes the tables (``placement_tables_supported``). Where
    ``topk_gating`` would take the opt-in HERD router instead
    (``AITER_FLYDSL_USE_HERD=1``, checked first, as ``topk_gating`` does), this
    is False: the placed call would not select what ``topk_gating`` selects.
    ``correction_bias`` is required (fp32 [experts]); None gives False. A False
    means: call ``topk_gating`` and map its ids separately."""
    if not isinstance(correction_bias, torch.Tensor) or not isinstance(
        gating_output, torch.Tensor
    ):
        return False
    if _use_flydsl_herd(
        topk_weights,
        topk_indices,
        gating_output,
        correction_bias,
        score_func,
        need_renorm,
    ):
        return False
    if not _use_flydsl_sqrtsoftplus_topk(
        topk_weights,
        topk_indices,
        gating_output,
        correction_bias,
        need_renorm,
        routed_scaling_factor,
        score_func,
        0,
        num_valid_rows,
    ):
        return False
    from .flydsl.sqrtsoftplus_topk import placement_tables_supported

    return placement_tables_supported(
        gating_output,
        dispatch,
        replica_count,
        replicas,
        load,
        record_on,
        dp_size,
        dp_rank,
    )


def _topk_gating_placed_fake(*args, **kwargs) -> None:
    """As ``_topk_gating_fake``: every result of ``topk_gating_placed`` is an
    in-place write (``topk_weights``, ``topk_indices`` and ``load``), so a
    trace of it produces nothing."""
    return


@_route(op="topk_gating_placed", fake=_topk_gating_placed_fake)
def topk_gating_placed(
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor | None,
    dispatch: torch.Tensor,
    replica_count: torch.Tensor,
    replicas: torch.Tensor,
    load: torch.Tensor | None = None,
    record_on: torch.Tensor | None = None,
    dp_size: int = 1,
    dp_rank: int = 0,
    need_renorm: bool = True,
    routed_scaling_factor: float = 1.0,
    score_func: str = "sqrtsoftplus",
    num_valid_rows: torch.Tensor | None = None,
) -> None:
    """``topk_gating`` (``num_shared_experts=0``) with the selected experts
    placed: writes ``topk_weights`` and the PHYSICAL slot ids of an expert
    placement into ``topk_indices`` in place, in one launch, and returns
    nothing. It never writes logical expert ids: a call
    ``topk_gating_placed_supported`` rejects raises ValueError before anything
    is launched or written.

    The selection, its order and the weights are bit for bit those of
    ``topk_gating`` with the same arguments. Row ``r``'s selected logical
    expert ``e`` is written as

    - ``dispatch[e]`` when ``dispatch[e] >= 0`` (this rank holds a replica);
    - else ``replicas[e, h % max(replica_count[e], 1)]``, ``h`` the low 32 bits
      of ``(r * dp_size + dp_rank) * 2654435769`` and the remainder unsigned
      32-bit: a forced-remote row's replica depends only on its index across
      the data-parallel group.

    Tables: ``dispatch`` and ``replica_count`` int32 [experts], ``replicas``
    int32 [experts, num_replicas] (``replicas[e, :replica_count[e]]`` are
    ``e``'s slots), contiguous, on ``gating_output``'s device. Rows at or past
    ``num_valid_rows[0]`` are padding: id -1, weight 0, nothing counted.
    ``load`` (int32 [num_physical], optional, needs ``record_on``): each live
    row adds one to ``load[slot]`` for each written slot in
    ``[0, num_physical)``, while ``record_on[0] != 0``. Every table, ``load``
    and ``record_on`` are read on device at launch, so a replayed CUDA graph
    follows in-place updates of them. ``dp_size`` and ``dp_rank`` are Python
    ints. The other arguments are as in ``topk_gating``; as there, the op is
    registered, so torch's dispatcher handles sparse or lazily negated tensor
    arguments before this body runs -- pass plain strided tensors."""
    if not topk_gating_placed_supported(
        topk_weights,
        topk_indices,
        gating_output,
        correction_bias,
        dispatch,
        replica_count,
        replicas,
        load,
        record_on,
        dp_size,
        dp_rank,
        need_renorm,
        routed_scaling_factor,
        score_func,
        num_valid_rows,
    ):
        raise ValueError(
            "topk_gating_placed: not supported for this call (see "
            "topk_gating_placed_supported); use topk_gating and map its ids"
        )
    from .flydsl.sqrtsoftplus_topk import _launch_placed

    _launch_placed(
        topk_weights,
        topk_indices,
        gating_output,
        correction_bias,
        need_renorm,
        routed_scaling_factor,
        num_valid_rows,
        dispatch,
        replica_count,
        replicas,
        load,
        record_on,
        dp_size,
        dp_rank,
    )


# DEPRECATED: the kernel routes sigmoid and softmax as well, so the name is now
# topk_gating.  Kept until callers migrate.
topk_softplus = topk_gating


@compile_ops("module_moe_asm", fc_name="biased_grouped_topk", develop=True)
def biased_grouped_topk_hip(
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    num_expert_group: int,
    topk_grp: int,
    need_renorm: bool,
    routed_scaling_factor: float = 1.0,
    num_valid_rows: torch.Tensor | None = None,
) -> None: ...


@compile_ops("module_moe_asm", develop=True)
def grouped_topk(
    gating_output: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    num_expert_group: int,
    topk_group: int,
    need_renorm: bool,
    is_softmax: bool = True,
    routed_scaling_factor: float = 1.0,
    num_valid_rows: torch.Tensor | None = None,
) -> None: ...


def gen_moe_fused_gate_fake_tensor(
    input: torch.Tensor,
    bias: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    num_expert_group: int,
    topk_group: int,
    topk: int,
    n_share_experts_fusion: int,
    routed_scaling_factor: float = 1.0,
    num_valid_rows: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    output = torch.empty_like(
        topk_weights, dtype=topk_weights.dtype, device=topk_weights.device
    )

    indices = torch.empty_like(topk_ids, dtype=topk_ids.dtype, device=topk_ids.device)

    return [output, indices]


@compile_ops("module_moe_asm", fc_name="moe_fused_gate", develop=True)
def _moe_fused_gate(
    input: torch.Tensor,
    bias: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    num_expert_group: int,
    topk_group: int,
    topk: int,
    n_share_experts_fusion: int,
    routed_scaling_factor: float = 1.0,
    num_valid_rows: torch.Tensor | None = None,
) -> None: ...


def moe_fused_gate(
    input: torch.Tensor,
    bias: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    num_expert_group: int,
    topk_group: int,
    topk: int,
    n_share_experts_fusion: int,
    routed_scaling_factor: float = 1.0,
    num_valid_rows: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    # C side fills topk_weights / topk_ids in place and returns void; return the
    # (aliased) tensors to preserve the original API.
    _moe_fused_gate(
        input,
        bias,
        topk_weights,
        topk_ids,
        num_expert_group,
        topk_group,
        topk,
        n_share_experts_fusion,
        routed_scaling_factor,
        num_valid_rows,
    )
    return topk_weights, topk_ids


def _biased_grouped_topk_fake(*args, **kwargs) -> None:
    """Every result of this op is one of its in-place writes -- ``topk_weights``
    and ``topk_ids`` -- so a trace of it produces nothing. The fake is what
    lets `route` register the op, which keeps the plugin's dispatch out of a
    caller's compiled graph."""
    return


# Every path below writes topk_weights and topk_ids and nothing else, so the
# list is exact rather than "unknown" (#7926).
@_route(
    op="biased_grouped_topk",
    version=1,
    fake=_biased_grouped_topk_fake,
    mutates_args=["topk_weights", "topk_ids"],
)
def biased_grouped_topk(
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    num_expert_group: int,
    topk_group: int,
    need_renorm: bool,
    routed_scaling_factor: float = 1.0,  # mul to topk_weights
    num_valid_rows: torch.Tensor | None = None,  # see topk_gating
) -> None:
    """Pick each token's top-k experts by sigmoid score plus a bias, in groups.

    Writes ``topk_weights`` and ``topk_ids`` in place and returns None; no
    other argument is written. ``topk`` is ``topk_ids.shape[1]``.

    The score of an expert is ``sigmoid(gating_output)``. Experts are chosen
    by score plus ``correction_bias``, which counts for the choice only, from
    the ``topk_group`` best of ``num_expert_group`` equal groups of experts;
    ``biased_grouped_topk_torch`` is the reference. The weights are the
    unbiased scores of the chosen experts, divided by their sum when
    ``need_renorm``, times ``routed_scaling_factor``.

    ``num_valid_rows``: optional int32 device tensor whose first element is the
    count of real rows. Rows at or past it are padding: their ids are written
    -1 (which expert-parallel dispatch skips) and their weights 0. Read on
    device, so a replayed CUDA graph follows each step's count.

    With ``AITER_FLYDSL_USE_HERD=1``, a call with one group on gfx950 whose
    row count and model profile HERD takes is answered by HERD routing
    instead: top-(k+1) candidates and a drop by batch popularity, whose routes
    are not the exact top-k above. A provider computing the exact top-k must
    decline those calls.
    """
    if (
        num_expert_group == 1
        and topk_group == 1
        and _use_flydsl_herd(
            topk_weights,
            topk_ids,
            gating_output,
            correction_bias,
            "sigmoid",
            need_renorm,
        )
    ):
        from .flydsl.herd_topk import herd_topk_gating

        herd_topk_gating(
            topk_weights,
            topk_ids,
            gating_output,
            correction_bias,
            need_renorm,
            routed_scaling_factor,
            "sigmoid",
            num_valid_rows,
        )
        return
    if (
        num_expert_group == 1
        and topk_group == 1
        and _can_use_gfx1250_exact_sigmoid_topk(
            gating_output,
            correction_bias,
            topk_weights,
            topk_ids,
        )
    ):
        return _gfx1250_exact_sigmoid_topk(
            gating_output,
            correction_bias,
            topk_weights,
            topk_ids,
            need_renorm,
            routed_scaling_factor,
            num_valid_rows,
        )
    # Not moe_fused_gate: it leaves routed_scaling_factor to the caller, as in
    # sglang, and measured slower than this kernel at every row count.
    return biased_grouped_topk_hip(
        gating_output,
        correction_bias,
        topk_weights,
        topk_ids,
        num_expert_group,
        topk_group,
        need_renorm,
        routed_scaling_factor,
        num_valid_rows,
    )


# this one copied from sglang
def biased_grouped_topk_torch(
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor,
    topk: int,
    renormalize: bool,
    num_expert_group: int = 0,
    topk_group: int = 0,
    return_score: bool = False,
):
    scores = gating_output.to(dtypes.fp32).sigmoid()
    num_token = scores.shape[0]

    scores_for_choice = scores.view(num_token, -1) + correction_bias.unsqueeze(0)

    group_scores = (
        scores_for_choice.view(num_token, num_expert_group, -1)
        .topk(2, dim=-1)[0]
        .sum(dim=-1)
    )  # [n, n_group]

    group_idx = torch.topk(group_scores, k=topk_group, dim=-1, sorted=False)[
        1
    ]  # [n, top_k_group]
    group_mask = torch.zeros_like(group_scores)  # [n, n_group]
    group_mask.scatter_(1, group_idx, 1)  # [n, n_group]
    score_mask = (
        group_mask.unsqueeze(-1)
        .expand(num_token, num_expert_group, scores.shape[-1] // num_expert_group)
        .reshape(num_token, -1)
    )  # [n, e]
    tmp_scores = scores_for_choice.masked_fill(~score_mask.bool(), 0.0)  # [n, e]

    _, topk_ids = torch.topk(tmp_scores, k=topk, dim=-1, sorted=False)
    topk_weights = scores.gather(1, topk_ids)

    if renormalize:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

    if return_score:
        return topk_weights.to(dtypes.fp32), topk_ids.to(dtypes.i32), scores
    else:
        return topk_weights.to(dtypes.fp32), topk_ids.to(dtypes.i32)


# this one copied from sglang
def grouped_topk_torch(
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    num_expert_group: int = 0,
    topk_group: int = 0,
    scoring_func: str = "softmax",
):
    gating_output = gating_output.to(dtypes.fp32)
    if scoring_func == "softmax":
        scores = torch.softmax(gating_output, dim=-1)
    elif scoring_func == "sigmoid":
        scores = gating_output.sigmoid()
    else:
        raise ValueError(f"Scoring function '{scoring_func}' is not supported.")

    num_token = scores.shape[0]
    group_scores = (
        scores.view(num_token, num_expert_group, -1).max(dim=-1).values
    )  # [n, n_group]
    group_idx = torch.topk(group_scores, k=topk_group, dim=-1, sorted=False)[
        1
    ]  # [n, top_k_group]
    group_mask = torch.zeros_like(group_scores)  # [n, n_group]
    group_mask.scatter_(1, group_idx, 1)  # [n, n_group]
    score_mask = (
        group_mask.unsqueeze(-1)
        .expand(num_token, num_expert_group, scores.shape[-1] // num_expert_group)
        .reshape(num_token, -1)
    )  # [n, e]
    tmp_scores = scores.masked_fill(~score_mask.bool(), 0.0)  # [n, e]
    topk_weights, topk_ids = torch.topk(tmp_scores, k=topk, dim=-1, sorted=False)

    if renormalize:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

    return topk_weights.to(dtypes.fp32), topk_ids.to(dtypes.i32)


@compile_ops("module_top_k_per_row", fc_name="top_k_per_row_prefill", develop=True)
def _top_k_per_row_prefill(
    logits: torch.Tensor,
    rowStarts: torch.Tensor,
    rowEnds: torch.Tensor,
    indices: torch.Tensor,
    values: torch.Tensor | None,
    numRows: int,
    stride0: int,
    stride1: int,
    k: int = 2048,
    workspace: torch.Tensor | None = None,
    stable: bool = False,
) -> None: ...


@compile_ops("module_top_k_per_row")
def topk_mb_workspace_size(
    numRows: int, stride0: int, k: int, is_decode: bool
) -> int: ...


@compile_ops("module_top_k_per_row")
def topk_ob_workspace_size(
    numRows: int, stride0: int, k: int, is_decode: bool
) -> int: ...


@compile_ops("module_top_k_per_row")
def topk_use_mulblocks(numRows: int, stride0: int) -> bool: ...


@functools.lru_cache(maxsize=1024)
def _mb_workspace_size_cached(
    numRows: int, stride0: int, k: int, is_decode: bool
) -> int:
    """topk_mb_workspace_size() memoised: 5.06 us per call through the binding.

    query_mb_workspace() is a pure function of (numRows, stride0, kTopK)
    (no getenv, no device query), so the size is
    fixed for a shape and the second call onward is a dict hit.
    """
    return topk_mb_workspace_size(numRows, stride0, k, is_decode)


@functools.lru_cache(maxsize=1024)
def _ob_workspace_size_cached(
    numRows: int, stride0: int, k: int, is_decode: bool
) -> int:
    """topk_ob_workspace_size() memoised: 6.74 us per call, pure in
    (numRows, stride0, kTopK), through query_ob_workspace().

    This is the one every small shape pays, because low stride0 stays on the
    one-block path: at numRows=64 stride0=512 the binding query cost 6.74 us to
    size a workspace for a kernel that runs in 2.36 us.
    """
    return topk_ob_workspace_size(numRows, stride0, k, is_decode)


@functools.lru_cache(maxsize=1024)
def _use_mulblocks_cached(
    numRows: int, stride0: int, _force_path: str | None, _dispatch_factor: str | None
) -> bool:
    """topk_use_mulblocks() memoised: 6.34 us per call.

    should_use_mulblocks() in topk_per_row_kernels.cu compares the shape
    against thresholds chosen by CU count, and it already caches that CU count in
    a function-local static -- so the decision is device-pinned in C++ before we
    cache it here. It does re-read TOPK_FORCE_PATH and TOPK_DISPATCH_FACTOR every
    call, so both are in the key rather than assumed constant: two dict lookups
    against a 6.34 us binding call keeps those override knobs live for free.
    """
    return topk_use_mulblocks(numRows, stride0)


def _use_mulblocks(numRows: int, stride0: int) -> bool:
    return _use_mulblocks_cached(
        numRows,
        stride0,
        os.environ.get("TOPK_FORCE_PATH"),
        os.environ.get("TOPK_DISPATCH_FACTOR"),
    )


@capture_scoped_cache
def _get_topk_mb_workspace_keyed(
    device: torch.device, stream_id: int, size: int
) -> torch.Tensor:
    with persistent_alloc(device):
        return torch.zeros(size, dtype=torch.uint8, device=device)


def get_topk_mb_workspace(device: torch.device, size: int) -> torch.Tensor:
    """Return a per-(device, stream, bucketed-size) zero-initialized workspace
    for the multi-block radix top-k path.

    The mb kernel uses cross-block atomic counters / histograms that must start
    at zero; instead of a per-call ``hipMemset`` the kernel resets the scratch
    back to zero after each launch, so a cached zeroed buffer can be reused.
    Concurrent launches on different streams must not share the buffer, or their
    atomic counters get mixed. Do not call from paths that violate the kernel's
    self-reset invariant.

    ``size`` is data-dependent (batch / seq_len / k), so it is rounded up to the
    next power of two before keying/allocating. That bounds the number of
    distinct cached buffers to ~log2(max_size) magnitudes (and the LRU cap of 16
    bounds it further) instead of one buffer per exact shape, trading <=2x size
    per buffer for far fewer retained buffers. The C++ side lays out its scratch
    within the first ``size`` bytes, so a larger (rounded) buffer is fine.
    """
    # Round up to the next power of two (size >= 1) to bucket nearby shapes.
    alloc = 1 if size <= 1 else 1 << (int(size) - 1).bit_length()
    stream = torch.cuda.current_stream(device)
    return _get_topk_mb_workspace_keyed(device, stream.cuda_stream, alloc)


def get_topk_scratch_workspace(device: torch.device, size: int) -> torch.Tensor:
    """Return an exact-size scratch workspace for the one-block (ob) / radix
    top-k paths.

    Unlike the multi-block buffer (get_topk_mb_workspace), these kernels do their
    own internal memset on each launch, so the buffer need not be zero-initialized
    and need not be a persistent, reused buffer. This mirrors how the C++ side
    originally allocated it — a plain, exactly-sized ``torch.empty`` per call —
    only moved to the Python side so the host code never allocates device scratch
    itself. torch's caching allocator reuses freed blocks, so no explicit cache
    (or size bucketing) is needed here."""
    return torch.empty(max(1, int(size)), dtype=torch.uint8, device=device)


_FLYDSL_TOPK_PREFILL_DISABLED = os.environ.get(
    "AITER_DISABLE_FLYDSL_TOPK_PREFILL", "0"
) in ("1", "true", "True", "yes", "YES")

# The pitch from which `sampled` serves at all, per architecture: both
# callers' width door. On gfx950 at k=2048 it overtook the FlyDSL one-block
# prefill path from 131072 on full rows at every row count measured, 1..4096
# (0.99x at 256 rows of 131072, a wash). An architecture without an entry never
# routes here, so a new target needs its own measurement first.
_SAMPLED_MIN_STRIDE0 = {"gfx950": 131072}


@functools.lru_cache(maxsize=64)
def _device_arch(device: int) -> str:
    """The architecture of one GPU, e.g. "gfx950". Per device, not per process:
    a process can drive gfx942 and gfx950 GPUs side by side."""
    return torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]


def _sampled_min_width(device: int) -> int | None:
    """The row width from which `sampled` routes on this GPU, or None where it
    does not route at all. top_k_per_row_prefill and topk_select both open their
    width door here, so the two cannot be retuned apart."""
    return _SAMPLED_MIN_STRIDE0.get(_device_arch(device)) if device >= 0 else None


def _sampled_on_device(device: int) -> bool:
    """Whether `sampled` may route on this GPU at all: its architecture has a
    measured floor above. topk_sampled_supports() stays the capability check."""
    return _sampled_min_width(device) is not None


# The k `sampled` is routed at by either caller. Below 512 the kernels the
# callers fall back to won where rows are short: one row ending in [k, 4k] of a
# 196608 pitch ran 1.41x slower through top_k_per_row_prefill at k=128, and in
# topk_select stream and small_k beat it through both doors on many rows, up to
# 1.49x. Above 2048 a row whose sample undershoots k takes the exact full-row
# select often enough to matter on uniform rows too: 2.11x those kernels at 64
# rows of 1M (k=4096, 1 of 8 seeds) and 1.12x at 1024 rows of 131072 (k=3072).
_SAMPLED_MIN_K = 512
_SAMPLED_MAX_K = 2048

# top_k_per_row_prefill's door, against the per-row kernels it otherwise runs.
# This entry always takes row bounds and cannot tell how far rows reach, and
# the time `sampled` takes follows the pitch, not where rows end. Through 64
# rows it ran 0.24x-1.00x of those kernels whether rows reached the pitch or
# ended far short of it (in [k, 4k], k=512..2048); past them rows ending that
# short ran up to 2.5x slower at 96..128 rows and 3.5x from 256.
_SAMPLED_PREFILL_MAX_ROWS = 64

# topk_select's doors, against the backend its other rules pick there, for
# uniform rows only: rows ending far short of a preallocated pitch ran up to
# 5.3x slower than the kernels that follow the live length (rows ending in
# [k, 4k], k=512..4096). The work door -- `rows * width` from 2**28, where the
# crossover sat at 256..4096 rows -- from k=768.
_SAMPLED_WORK_MIN_K = 768
_SAMPLED_MIN_WORK = 1 << 28


def _should_use_sampled_prefill(
    numRows: int, stride0: int, stride1: int, k: int, stable: bool, device: int
) -> bool:
    """Whether top_k_per_row_prefill hands this call to `sampled`.

    stride1 is tested here because topk_sampled_supports() only takes
    (numRows, stride0, k) and cannot see it. The mb/ob path ignores stride1,
    while the `sampled` entry rejects stride1 != 1; routing such a call there
    would turn a working call into an error purely because `sampled` became
    available.

    topk_select's door (`_sampled_takes`) shares the width door and the k
    range. Its other terms were measured against topk_select's backends, not
    against the per-row kernels this entry falls back to, so it does not take
    them.
    """
    if stable or stride1 != 1 or not _SAMPLED_MIN_K <= k <= _SAMPLED_MAX_K:
        return False
    floor = _sampled_min_width(device)
    if floor is None or stride0 < floor:
        return False
    if numRows > _SAMPLED_PREFILL_MAX_ROWS:
        return False
    # Last: the environment lookup costs more than every test above together.
    if os.environ.get("AITER_DISABLE_TOPK_SAMPLED", "0") == "1":
        return False
    return _sampled_supports_cached(numRows, stride0, k, device)


def _sampled_takes(
    rows: int,
    width: int,
    k: int,
    device: int | None = None,
    stride0: int | None = None,
) -> bool:
    """Whether topk_select hands uniform rows to `sampled`.

    Two doors: total work (`_SAMPLED_MIN_WORK`) and the width door
    (`_sampled_min_width`), which reaches the wide few-row corner the product
    cannot -- 128 rows of 1M is 2**27 -- where `sampled` wins by the most. No
    row floor: the candidate window `topk_shape.hip.hpp` plans leaves headroom
    (`CAP_SAFE_FILL`), so few rows do not overflow into the exact fallback.

    Fitted on `torch.randn`. Top-k time depends on the value distribution as
    well as the shape, so a tie-dense input can move the answer.

    `stride0` is the row pitch `_dispatch` launches `sampled` at, so the
    capability is asked at that pitch. The kernels bound each row by it, so rows
    that overlap -- a pitch below the width, as a broadcast row's 0 is -- stay
    out. gfx950 at k=2048 adds doors of its own in front of these
    (`topk_select._sampled_gfx950_k2048_takes`).
    """
    if not _SAMPLED_MIN_K <= k <= _SAMPLED_MAX_K:
        return False
    pitch = width if stride0 is None else stride0
    if pitch < width:
        return False
    if device is None:
        device = torch.cuda.current_device()
    min_width = _sampled_min_width(device)
    if min_width is None:
        return False
    work_door = _SAMPLED_WORK_MIN_K <= k and rows * width >= _SAMPLED_MIN_WORK
    if not (work_door or width >= min_width):
        return False
    return _sampled_supports_cached(rows, pitch, k, device)


def top_k_per_row_prefill(
    logits: torch.Tensor,
    rowStarts: torch.Tensor,
    rowEnds: torch.Tensor,
    indices: torch.Tensor,
    values: torch.Tensor | None,
    numRows: int,
    stride0: int,
    stride1: int,
    k: int = 2048,
    stable: bool = False,
) -> None:
    """Per-row top-k (prefill). Both the multi-block and one-block paths run on a
    caller-provided workspace allocated (and cached) on the Python side, so the
    C++ kernels never allocate device scratch. The mb path needs a zeroed,
    self-reset buffer (get_topk_mb_workspace); the ob path uses plain scratch
    (get_topk_scratch_workspace).

    When stable=True, the one-block path is forced with deterministic,
    ascending-index ordered, smallest-index tie-breaking emit so every
    tensor-parallel rank selects and orders an identical KV set; the caller sizes
    the workspace for the ob path in that case.

    Shapes _should_use_sampled_prefill accepts go to top_k_per_row_prefill_sampled
    instead. Set AITER_DISABLE_TOPK_SAMPLED=1 to keep every call on the paths
    below."""
    # Ahead of the FlyDSL check: behind it this was unreachable, since FlyDSL
    # served every shape tested, M=4096 N=65536 included.
    # No layout check on this path: the paths below take the same raw data
    # pointers, rows of k and dense int32 bounds, so a malformed tensor reaches
    # the same memory either way. top_k_per_row_prefill_sampled validates.
    if _should_use_sampled_prefill(
        numRows, stride0, stride1, k, stable, logits.get_device()
    ):
        # Reached with the caller's own bounds, so the ragged kernels stay.
        return _sampled_run(
            logits,
            rowStarts,
            rowEnds,
            indices,
            values,
            numRows,
            stride0,
            stride1,
            k,
            None,
            True,
            False,
        )

    use_mulblocks = not stable and _use_mulblocks(numRows, stride0)
    # FlyDSL one-block outperforms HIP one-block on the remaining prefill cases.
    if not use_mulblocks and not _FLYDSL_TOPK_PREFILL_DISABLED:
        from .flydsl.topk.topk_per_row import (
            _is_flydsl_radix_topk_one_block_supported,
        )

        if _is_flydsl_radix_topk_one_block_supported(
            logits,
            rowStarts,
            rowEnds,
            indices,
            values,
            numRows,
            stride0,
            stride1,
            k,
        ):
            return flydsl_radix_topk_one_block_prefill(
                logits,
                rowStarts,
                rowEnds,
                indices,
                values,
                numRows,
                stride0,
                stride1,
                k,
                stable,
            )

    if use_mulblocks:
        size = _mb_workspace_size_cached(numRows, stride0, k, False)
        workspace = get_topk_mb_workspace(logits.device, size)
    else:
        size = _ob_workspace_size_cached(numRows, stride0, k, False)
        workspace = get_topk_scratch_workspace(logits.device, size)
    return _top_k_per_row_prefill(
        logits,
        rowStarts,
        rowEnds,
        indices,
        values,
        numRows,
        stride0,
        stride1,
        k,
        workspace,
        stable,
    )


@compile_ops(
    "module_top_k_per_row_sampled",
    fc_name="top_k_per_row_prefill_sampled",
    develop=True,
)
def _top_k_per_row_prefill_sampled(
    logits: torch.Tensor,
    rowStarts: torch.Tensor,
    rowEnds: torch.Tensor,
    indices: torch.Tensor,
    values: torch.Tensor | None,
    numRows: int,
    stride0: int,
    stride1: int,
    k: int = 2048,
    workspace: torch.Tensor | None = None,
    ragged: bool = True,
    nan_high: bool = False,
    stable: bool = False,
) -> None: ...


@compile_ops("module_top_k_per_row_sampled")
def topk_sampled_workspace_size(numRows: int, stride0: int, k: int) -> int: ...


@compile_ops("module_top_k_per_row_sampled")
def topk_sampled_supports(
    numRows: int, stride0: int, k: int, device_id: int = -1
) -> bool: ...


@functools.lru_cache(maxsize=1024)
def _sampled_supports_cached(numRows: int, stride0: int, k: int, device: int) -> bool:
    """topk_sampled_supports() for one GPU, memoised, because the binding call is
    not cheap.

    Measured: 4.86 us per call, against a kernel that is 43 us at numRows=64
    stride0=65537. Adding one unmemoised call to the validation below cost
    +12.5% there and +7.5% on average across twelve odd-stride0 shapes -- a
    constant ~5 us offset that did not grow with the work, which is what host
    overhead looks like.

    Safe to cache: topk_sampled_supports is a pure function of the shape and of
    the device's architecture, and the device is in the key. The shape half
    computes sampled::params_for -> derive_shape_params, which reads no device
    state (CU_COUNT is a constexpr in topk_shape.hip.hpp); the architecture half
    declines every GPU that is not gfx950.
    """
    return bool(topk_sampled_supports(numRows, stride0, k, device))


@functools.lru_cache(maxsize=1024)
def _sampled_workspace_size_cached(numRows: int, stride0: int, k: int) -> int:
    """topk_sampled_workspace_size() memoised, for the same reason and the same
    measured cost: 4.80 us per call through the binding.

    Together with the supports() lookup above, these two were 9.66 us of every
    call that routes to `sampled`, and at small M that was the whole call. Measured on
    the enqueue side, where a profiler kernel trace cannot see it:
    M=16 N=32768 spent 25.29 us on the host against 25.43 us end to end, so 99.4%
    of the call was the caller's CPU and the GPU work was entirely hidden behind
    it. Optimising the kernel there would have changed nothing.

    Safe to cache for the same reason: it is a pure function of these three ints.
    topk_sampled_workspace_size computes params_for -> derive_shape_params and then
    ws_layout, none of which reads device state (CU_COUNT is a constexpr in
    topk_shape.hip.hpp).
    """
    return int(topk_sampled_workspace_size(numRows, stride0, k))


def _sampled_layout_error(
    logits: torch.Tensor,
    rowStarts: torch.Tensor,
    rowEnds: torch.Tensor,
    indices: torch.Tensor,
    values: torch.Tensor | None,
    numRows: int,
    stride0: int,
    k: int,
) -> str | None:
    """Why the sampled kernels cannot take these tensors as given, or None.

    The kernels read row r of logits at data_ptr + r * stride0, address indices
    and values as dense rows of k from the data pointer, and read both row
    bounds as dense int32 arrays. A tensor laid out otherwise would be read or
    written in the wrong place -- a row-strided [rows, k] slice of a wider
    buffer gets its guard columns overwritten and its last slots left unwritten
    -- or read past its end. Metadata only, so nothing here synchronises.
    """
    dev = logits.get_device()
    if dev < 0:
        return f"logits must be on a GPU, got {logits.device}"
    if logits.dtype is not torch.float32:
        return f"logits must be fp32, got {logits.dtype}"
    if logits.dim() == 2:
        rows, width = logits.shape
        s0, s1 = logits.stride()
        if rows < numRows:
            return f"logits has {rows} rows, numRows is {numRows}"
        if width > 1 and s1 != 1:
            return f"logits inner stride must be 1, got {s1}"
        if rows > 1 and s0 != stride0:
            return f"logits row stride is {s0}, stride0 is {stride0}"
        if width > stride0:
            return f"logits rows are {width} wide, wider than stride0 {stride0}"
    elif not logits.is_contiguous() or logits.numel() < numRows * stride0:
        return (
            f"logits must be [numRows, width] or a contiguous buffer of "
            f"numRows * stride0 = {numRows * stride0} entries"
        )
    for name, t, dtype, need in (
        ("indices", indices, torch.int32, numRows * k),
        ("values", values, torch.float32, numRows * k),
        ("rowStarts", rowStarts, torch.int32, numRows),
        ("rowEnds", rowEnds, torch.int32, numRows),
    ):
        if t is None:
            continue
        if t.dtype is not dtype:
            return f"{name} must be {dtype}, got {t.dtype}"
        if t.get_device() != dev:
            return f"{name} must be on {logits.device} like logits, got {t.device}"
        if not t.is_contiguous():
            return f"{name} must be contiguous, got strides {tuple(t.stride())}"
        if t.numel() < need:
            return f"{name} holds {t.numel()} entries, needs {need}"
        if name in ("indices", "values") and t.dim() >= 2 and t.size(-1) != k:
            return f"{name} rows are {t.size(-1)} wide; the kernels write rows of k={k}"
    return None


def _sampled_run(
    logits: torch.Tensor,
    rowStarts: torch.Tensor,
    rowEnds: torch.Tensor,
    indices: torch.Tensor,
    values: torch.Tensor | None,
    numRows: int,
    stride0: int,
    stride1: int,
    k: int,
    workspace: torch.Tensor | None,
    ragged: bool,
    nan_high: bool,
    stable: bool = False,
) -> None:
    """The sampled launch on arguments already validated."""
    if workspace is None:
        workspace = get_topk_scratch_workspace(
            logits.device, _sampled_workspace_size_cached(numRows, stride0, k)
        )
    # The non-ragged kernels take every row to be stride0 wide. A row-strided
    # view -- a column slice of a wider tensor -- is narrower than its pitch, so
    # they would select from the columns past it; bound the rows instead.
    if not ragged and logits.dim() == 2 and logits.size(1) != stride0:
        ragged = True
    return _top_k_per_row_prefill_sampled(
        logits,
        rowStarts,
        rowEnds,
        indices,
        values,
        numRows,
        stride0,
        stride1,
        k,
        workspace,
        ragged,
        nan_high,
        stable,
    )


def top_k_per_row_prefill_sampled(
    logits: torch.Tensor,
    rowStarts: torch.Tensor,
    rowEnds: torch.Tensor,
    indices: torch.Tensor,
    values: torch.Tensor | None,
    numRows: int,
    stride0: int,
    stride1: int,
    k: int = 2048,
    workspace: torch.Tensor | None = None,
    # Whether the CALLER supplied per-row bounds. topk_select synthesises a
    # [0, width) pair when it did not, and the entry cannot tell that from a
    # genuinely ragged batch, so it has always run the bounds-checking kernels.
    # Passing False picks the plain ones: measured through this entry at k=2048
    # on gaussian rows, m=2048 n=131072, phase_b 202.96 -> 193.14 us, phase_a
    # 38.31 -> 37.44, phase_c 40.80 -> 41.09, the whole call 282.07 -> 271.67.
    ragged: bool = True,
    # NaN order. False ranks a NaN by its sign -- a negative NaN below -inf --
    # as top_k_per_row_prefill's other paths do. True ranks every NaN above
    # +inf, topk_select's contract. Indices only: values must be None.
    nan_high: bool = False,
    # Ascending column order, a tie going to the smaller column: what
    # top_k_per_row_prefill's HIP one-block kernel gives under stable=True,
    # and with nan_high what topk_select gives under tie='low', where every
    # NaN is one value.
    stable: bool = False,
) -> None:
    """Per-row top-k (prefill) via the sampled kernels.

    Same call shape as top_k_per_row_prefill, and the same workspace rule: this
    allocates on the Python side so the C++ never allocates device scratch. The
    buffer is plain scratch rather than the zeroed, self-resetting kind the mb
    path needs -- Phase A clears the counters it shares before anything reads
    them, and the small_n path uses no workspace at all.

    Ragged rows are served: rowEnds[row] is the exclusive end column and a row
    shorter than k emits min(k, row_len) indices followed by -1, the same
    padding top_k_per_row_prefill writes.

    rowStarts and rowEnds bound each row's window [rowStart, rowEnd); emitted
    indices are absolute column numbers, matching top_k_per_row_prefill.

    `values` is optional: pass an fp32 numRows*k tensor to also receive the
    selected scores, or None to skip the stores entirely (it is a template
    parameter on the four output kernels, not a runtime branch). Padded slots
    get -inf rather than 0, matching top_k_per_row_prefill, so a consumer that
    ranks these scores across ranks cannot have padding outrank a real
    negative logit.

    Every argument is validated here and a bad one raises ValueError. That is
    not belt-and-braces over the C++ checks, it is the only place the check can
    be survivable: AITER_CHECK calls std::abort() unless g_aiter_can_throw is
    set (csrc/include/aiter_hip_common.h), and only the aiter_safe_call ctypes
    bridge sets it, which this entry does not go through. Before this, passing
    k above the Phase C cap, or stride1 != 1, or a short workspace killed the
    caller's process with a message instead of raising.

    None of the checks costs a device sync: every term is a scalar argument or
    a tensor attribute. rowStarts/rowEnds CONTENTS are deliberately not checked
    here -- they live in device memory, so validating them host-side would cost
    a D2H sync on every call. The kernel clamps them into [0, stride0] instead
    (RowExtents in csrc/include/topk_sampled/topk_common.hip.hpp).

    `workspace` is optional: pass a buffer of at least
    topk_sampled_workspace_size(numRows, stride0, k) bytes to own it yourself, or
    leave it None to get the shared scratch buffer.

    Call topk_sampled_supports() first if you want to route around the shapes this
    declines (k above the Phase C LDS cap) rather than handle the exception."""
    if numRows <= 0:
        return  # matches the C++ entry, which returns before touching anything
    if stride1 != 1:
        raise ValueError(
            f"top_k_per_row_prefill_sampled: logits inner stride must be 1, got {stride1}"
        )
    err = _sampled_layout_error(
        logits, rowStarts, rowEnds, indices, values, numRows, stride0, k
    )
    if err is not None:
        raise ValueError(f"top_k_per_row_prefill_sampled: {err}")
    if not _sampled_supports_cached(numRows, stride0, k, logits.get_device()):
        raise ValueError(
            f"top_k_per_row_prefill_sampled: unsupported shape (numRows={numRows} "
            f"stride0={stride0} k={k}) on {logits.device}; ask "
            "topk_sampled_supports() first"
        )
    if nan_high and values is not None:
        raise ValueError(
            "top_k_per_row_prefill_sampled: nan_high selects indices only; "
            "pass values=None"
        )
    if workspace is not None:
        size = _sampled_workspace_size_cached(numRows, stride0, k)
        if workspace.device != logits.device or not workspace.is_contiguous():
            raise ValueError(
                "top_k_per_row_prefill_sampled: workspace must be a contiguous "
                f"tensor on {logits.device}"
            )
        # Every region inside is laid out 256-byte aligned from the base, and the
        # candidate records are 8-byte words: a base off that grid misaligns them.
        if workspace.data_ptr() % 256 != 0:
            raise ValueError(
                "top_k_per_row_prefill_sampled: workspace must start 256-byte "
                f"aligned, got data_ptr % 256 = {workspace.data_ptr() % 256}"
            )
        if workspace.numel() * workspace.element_size() < size:
            raise ValueError(
                f"top_k_per_row_prefill_sampled: workspace is "
                f"{workspace.numel() * workspace.element_size()} B, needs {size} B"
            )
    return _sampled_run(
        logits,
        rowStarts,
        rowEnds,
        indices,
        values,
        numRows,
        stride0,
        stride1,
        k,
        workspace,
        ragged,
        nan_high,
        stable,
    )


@compile_ops("module_top_k_per_row", ffi_type="ctypes")
def top_k_per_row_prefill_fast(
    logits: torch.Tensor,
    rowStarts: torch.Tensor,
    rowEnds: torch.Tensor,
    indices: torch.Tensor,
    values: torch.Tensor | None,
    numRows: int,
    stride0: int,
    stride1: int,
) -> None: ...


@compile_ops("module_top_k_per_row", fc_name="top_k_per_row_decode", develop=True)
def _top_k_per_row_decode(
    logits: torch.Tensor,
    next_n: int,
    seqLens: torch.Tensor,
    indices: torch.Tensor,
    numRows: int,
    stride0: int,
    stride1: int,
    k: int = 2048,
    workspace: torch.Tensor | None = None,
    stable: bool = False,
    values: torch.Tensor | None = None,
) -> None: ...


# Packed rows retain the measured multi-CTA gates and never use sampled.
_FLYDSL_TOPK_PACKED_DECODE_GATES = {
    arch: dict(gates) for arch, gates in _FLYDSL_TOPK_DECODE_GATES.items()
}

# Sampled-threshold selector (gfx950, stable=False, k=2048, no values, seq_lens
# given). It is slower than one-block at narrow widths, and at 65536 only wins
# for next_n >= 2. Multi-CTA stays ahead when the shortest full-context row
# can promote to two parts (32768 elements per unstable part).
# (minimum width, minimum next_n), any entry matching selects sampled.
_FLYDSL_SAMPLED_DECODE_GATES = ((98_304, 1), (65_536, 2))
_FLYDSL_SAMPLED_DECODE_K = 2048
_FLYDSL_MULTI_CTA_MIN_ROW_LEN = 2 * 32_768
# Dispatch sees only the max width, not per-row lengths. Multi-CTA's 2-4 us win
# at 48-64 full-length rows becomes a ~22% loss on ragged batches, while sampled
# is robust to raggedness, so multi-CTA outranks sampled only up to this row count.
_FLYDSL_MULTI_CTA_OVER_SAMPLED_MAX_ROWS = 32
_FLYDSL_TOPK_SAMPLED_ENABLED = os.environ.get(
    "AITER_TOPK_SAMPLED", "1"
).strip().lower() not in ("0", "false", "no", "off")


def _select_flydsl_topk_decode_path(
    arch: str,
    stable: bool,
    width: int,
    num_rows: int,
    next_n: int,
    k: int,
    sampled_ok: bool = True,
    packed: bool = False,
) -> str:
    """Pure host-side tier choice: "multi_cta", "sampled" or "one_block".

    Uses the physical width only (seq_lens is device-resident); width - next_n + 1
    is a host-side proxy for the shortest row of a full-context batch, not a
    bound on actual lengths. ``sampled_ok`` is False when the call needs
    something the sampled kernel lacks (values output, absent seq_lens).
    Packed rows use the packed gates and never select sampled."""
    multi_cta = _flydsl_topk_decode_shape_supported(
        arch, stable, width, num_rows, k, packed
    )
    use_sampled = (
        _FLYDSL_TOPK_SAMPLED_ENABLED
        and sampled_ok
        and not packed
        and arch == "gfx950"
        and not stable
        and k == _FLYDSL_SAMPLED_DECODE_K
    )
    # Multi-CTA outranks sampled only at next_n == 1; at next_n=4, width 131072
    # sampled beat multi-CTA at every row count measured (16 to 128).
    if multi_cta and (
        not use_sampled
        or (
            next_n == 1
            and width - next_n + 1 >= _FLYDSL_MULTI_CTA_MIN_ROW_LEN
            and num_rows <= _FLYDSL_MULTI_CTA_OVER_SAMPLED_MAX_ROWS
        )
    ):
        return "multi_cta"
    if use_sampled and any(
        width >= w and next_n >= n for w, n in _FLYDSL_SAMPLED_DECODE_GATES
    ):
        return "sampled"
    return "one_block"


@functools.lru_cache(maxsize=128)
def _flydsl_topk_decode_shape_supported(
    arch: str,
    stable: bool,
    width: int,
    num_rows: int,
    k: int,
    packed: bool = False,
) -> bool:
    if k not in _FLYDSL_TOPK_DECODE_KS:
        return False
    gates = _FLYDSL_TOPK_PACKED_DECODE_GATES if packed else _FLYDSL_TOPK_DECODE_GATES
    arch_gates = gates.get(arch)
    if arch_gates is None:
        return False
    return any(
        min_width <= width
        and (max_width is None or width <= max_width)
        and 0 < num_rows <= max_rows
        for min_width, max_width, max_rows in arch_gates[stable]
    )


def decode_backend_for_call(
    logits: torch.Tensor,
    next_n: int,
    seq_lens: torch.Tensor | None,
    indices: torch.Tensor,
    num_rows: int,
    stride0: int,
    stride1: int,
    k: int,
    stable: bool,
    values: torch.Tensor | None = None,
    max_row_len: int | None = None,
    *,
    width: int | None = None,
) -> str:
    """The backend this call should run, shape rule and tensor contract together.

    `width` is the plane width packed rows stand for, and defaults to the
    logits' own.
    """
    backend = decode_backend_for_shape(
        logits, seq_lens, num_rows, k, stable, values, max_row_len, width=width
    )
    if backend == BACKEND_DEFAULT:
        return BACKEND_DEFAULT

    from .flydsl.topk.topk_per_row import is_flydsl_top_k_per_row_decode_supported

    supported = is_flydsl_top_k_per_row_decode_supported(
        logits,
        next_n,
        seq_lens,
        indices,
        num_rows,
        stride0,
        stride1,
        k,
        values,
    )
    return backend if supported else BACKEND_DEFAULT


def _hip_top_k_per_row_decode(
    logits: torch.Tensor,
    next_n: int,
    seq_lens: torch.Tensor,
    indices: torch.Tensor,
    num_rows: int,
    stride0: int,
    stride1: int,
    k: int,
    stable: bool,
    values: torch.Tensor | None,
) -> None:
    size = _ob_workspace_size_cached(num_rows, stride0, k, True)
    workspace = get_topk_scratch_workspace(logits.device, size)
    return _top_k_per_row_decode(
        logits,
        next_n,
        seq_lens,
        indices,
        num_rows,
        stride0,
        stride1,
        k,
        workspace,
        stable,
        values,
    )


def _top_k_per_row_decode_fake(*args, **kwargs) -> None:
    """Every result of this op is one of its in-place writes -- ``indices``, and
    ``values`` when given -- so a trace of it produces nothing. The fake is what
    lets `route` register the op, which keeps the plugin's dispatch out of a
    caller's compiled graph."""
    return


@_route(op="top_k_per_row_decode", version=2, fake=_top_k_per_row_decode_fake)
def top_k_per_row_decode(
    logits: torch.Tensor,
    next_n: int,
    seqLens: torch.Tensor,
    indices: torch.Tensor,
    numRows: int,
    stride0: int,
    stride1: int,
    k: int = 2048,
    stable: bool = False,
    values: torch.Tensor | None = None,
    max_row_len: int | None = None,
    *,
    row_starts: torch.Tensor | None = None,
    plane_width: int | None = None,
) -> None:
    """Per-row top-k (decode) with adaptive, multi-CTA, sampled and one-block
    tiers. `decode_backend_for_call` picks the adaptive/single-launch backend,
    and `_select_flydsl_topk_decode_path` routes eligible gfx950 calls to the
    sampled selector. Scratch is allocated and cached on the Python side and
    passed in, so the C++ side never allocates device scratch.

    When stable=True, the deterministic ascending-ordered, smallest-index
    tie-break emit is used so every TP rank selects and orders an identical
    KV set.

    When `values` is given (float32, same shape as `indices`), each selected
    index's logit is written alongside it. Rows shorter than k pad the index
    with -1 and the score with -inf, so the padding sorts below every real
    candidate and a consumer that ranks these scores needs no extra mask.

    `max_row_len` is an upper bound on every `seqLens` entry, for a `logits`
    buffer sized to a maximum context that decode only partly fills. Stating it
    opts the call into the adaptive path; `None`, or a bound below 1, declines
    that path only.

    It sizes the kernel, never the read: rows are still read to `seqLens`. A
    bound below a live row stays exact but runs slower; one far above builds a
    larger kernel than needed. Under graph capture pass the model's maximum
    context, since a bound that picks a new config compiles on its first call.

    Packed rows: ``logits`` is a flat buffer, row r's scores at element
    ``row_starts[r]`` [numRows] i32 (``stride0`` / ``stride1`` unused), the
    indices relative to that start. ``plane_width`` is the width of the plane
    the rows stand for: it bounds every row and uses the packed multi-CTA
    gates. Packed calls never use sampled selection.

    This logits API intentionally does not dispatch producer-side fused
    index-score/TopK kernels: those consume queries, paged keys and head weights,
    so routing them here would require already-materialized logits to be ignored
    or materialized again. Integrate that path at the score-producing caller."""
    if row_starts is not None:
        return _top_k_per_row_decode_packed(
            logits, next_n, seqLens, indices, numRows, k, stable, values,
            row_starts, plane_width, max_row_len,
        )  # fmt: skip
    backend = decode_backend_for_call(
        logits,
        next_n,
        seqLens,
        indices,
        numRows,
        stride0,
        stride1,
        k,
        stable,
        values,
        max_row_len=max_row_len,
    )
    if backend == BACKEND_ADAPTIVE:
        from .flydsl.topk.topk_per_row import _decode_with_backend

        return _decode_with_backend(
            logits,
            next_n,
            seqLens,
            indices,
            numRows,
            stride0,
            stride1,
            k,
            stable,
            values,
            backend,
            max_row_len,
            validated=True,
        )
    path = "one_block"
    arch = get_gfx_runtime()
    if (
        not _gate._FLYDSL_TOPK_DECODE_DISABLED
        and isinstance(logits, torch.Tensor)
        and logits.ndim == 2
        and arch in _FLYDSL_TOPK_DECODE_GATES
    ):
        path = _select_flydsl_topk_decode_path(
            arch,
            stable,
            logits.shape[1],
            numRows,
            next_n,
            k,
            values is None and seqLens is not None,
        )
    if path == "sampled":
        from .flydsl.topk.topk_per_row import (
            flydsl_sampled_topk_decode,
            is_flydsl_sampled_topk_supported,
        )

        if is_flydsl_sampled_topk_supported(
            logits, next_n, seqLens, indices, numRows, stride0, stride1, k
        ):
            return flydsl_sampled_topk_decode(logits, next_n, seqLens, indices, k)
        path = "one_block"
    if path == "multi_cta" and backend == BACKEND_SINGLE:
        from .flydsl.topk.topk_per_row import _decode_with_backend

        return _decode_with_backend(
            logits,
            next_n,
            seqLens,
            indices,
            numRows,
            stride0,
            stride1,
            k,
            stable,
            values,
            backend,
            max_row_len,
            validated=True,
        )

    # FlyDSL one-block outperforms HIP one-block on the remaining decode cases.
    if not _gate._FLYDSL_TOPK_DECODE_DISABLED:
        from .flydsl.topk.topk_per_row import (
            _is_flydsl_radix_topk_one_block_supported,
        )

        if _is_flydsl_radix_topk_one_block_supported(
            logits,
            None,
            seqLens,
            indices,
            values,
            numRows,
            stride0,
            stride1,
            k,
            is_decode=True,
            next_n=next_n,
        ):
            return flydsl_radix_topk_one_block_decode(
                logits,
                next_n,
                seqLens,
                indices,
                numRows,
                stride0,
                stride1,
                k,
                stable,
                values,
            )

    if values is not None:
        # The C++ side takes values.data_ptr() as a raw float* and writes k
        # entries per row through it, with no metadata of its own. A wrong
        # dtype or a short buffer is therefore silent memory corruption, not a
        # type error -- check here, where the tensor is still a torch object.
        if values.dtype != torch.float32:
            raise ValueError(f"values must be float32, got {values.dtype}")
        if values.shape != indices.shape:
            raise ValueError(
                f"values must match indices shape {tuple(indices.shape)}, "
                f"got {tuple(values.shape)}"
            )
        if not values.is_contiguous():
            raise ValueError("values must be contiguous")
        if values.device != indices.device:
            raise ValueError(
                f"values on {values.device} but indices on {indices.device}"
            )

    return _hip_top_k_per_row_decode(
        logits,
        next_n,
        seqLens,
        indices,
        numRows,
        stride0,
        stride1,
        k,
        stable,
        values,
    )


def _top_k_per_row_decode_packed(
    flat: torch.Tensor,
    next_n: int,
    seq_lens: torch.Tensor,
    indices: torch.Tensor,
    num_rows: int,
    k: int,
    stable: bool,
    values: torch.Tensor | None,
    row_starts: torch.Tensor,
    plane_width: int | None,
    max_row_len: int | None = None,
) -> None:
    """`top_k_per_row_decode` on packed rows: the FlyDSL kernel a
    ``plane_width`` plane would get, reading each row at its start. The HIP
    kernels address rows by stride, so there is no fallback to them."""
    if plane_width is None:
        raise ValueError("packed rows need the plane width they stand for")
    if flat.dim() != 1 or not flat.is_contiguous():
        raise ValueError("packed logits must be a contiguous flat buffer")
    if row_starts.dtype != torch.int32 or row_starts.shape != (num_rows,):
        raise ValueError("row_starts must be int32 [num_rows]")
    if _gate._FLYDSL_TOPK_DECODE_DISABLED:
        raise ValueError("packed rows need the FlyDSL decode top-k")
    from .flydsl.topk import topk_per_row as flydsl_topk

    # The kernels take their input as [rows, width] and validate it so; every
    # row of this view is the buffer itself, a row's start added in-kernel.
    view = flat.as_strided((num_rows, flat.numel()), (0, 1))
    backend = decode_backend_for_call(
        view, next_n, seq_lens, indices, num_rows, 0, 1, k, stable, values,
        max_row_len=max_row_len, width=plane_width,
    )  # fmt: skip
    if backend != BACKEND_DEFAULT:
        return flydsl_topk._decode_with_backend(
            view, next_n, seq_lens, indices, num_rows, 0, 1, k, stable, values,
            backend, max_row_len, row_starts=row_starts, plane_width=plane_width,
            validated=True,
        )  # fmt: skip
    return flydsl_topk.flydsl_radix_topk_one_block(
        view,
        row_starts,
        seq_lens,
        indices,
        values,
        num_rows,
        0,
        1,
        k,
        stable,
        is_decode=True,
        next_n=next_n,
        plane_width=plane_width,
        packed_rows=True,
    )


def flydsl_dcp_topk_merge(
    gathered_scores: torch.Tensor,
    local_idx: torch.Tensor,
    block_table: torch.Tensor,
    out_kv_indices: torch.Tensor,
    out_kv_indptr: torch.Tensor,
    owned_counts: torch.Tensor,
    staging: torch.Tensor,
    dcp_rank: int,
    world_size: int,
    topk_tokens: int,
    page_size: int,
) -> None:
    """DCP decode top-k merge: emit this rank's owned KV slots, packed.

    Allocates no device scratch, so it is safe inside a captured CUDAGraph;
    the first call for a new shape JIT-compiles, so warm up before capturing.
    """
    from .flydsl.dcp_topk_merge import (
        flydsl_dcp_topk_merge as _impl,
    )

    return _impl(
        gathered_scores,
        local_idx,
        block_table,
        out_kv_indices,
        out_kv_indptr,
        owned_counts,
        staging,
        dcp_rank,
        world_size,
        topk_tokens,
        page_size,
    )


def flydsl_radix_topk_one_block_prefill(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    indices: torch.Tensor,
    values: torch.Tensor | None,
    num_rows: int,
    stride0: int,
    stride1: int,
    k: int = 2048,
    stable: bool = False,
) -> None:
    """Prefill wrapper with the same argument order as HIP top_k_per_row_prefill."""
    from .flydsl.topk.topk_per_row import flydsl_radix_topk_one_block

    return flydsl_radix_topk_one_block(
        logits,
        row_starts,
        row_ends,
        indices,
        values,
        num_rows,
        stride0,
        stride1,
        k,
        stable,
        is_decode=False,
        next_n=1,
    )


def flydsl_radix_topk_one_block_decode(
    logits: torch.Tensor,
    next_n: int,
    seq_lens: torch.Tensor,
    indices: torch.Tensor,
    num_rows: int,
    stride0: int,
    stride1: int,
    k: int = 2048,
    stable: bool = False,
    values: torch.Tensor | None = None,
) -> None:
    """Decode wrapper with the same argument order as HIP top_k_per_row_decode."""
    from .flydsl.topk.topk_per_row import flydsl_radix_topk_one_block

    return flydsl_radix_topk_one_block(
        logits,
        seq_lens,
        seq_lens,
        indices,
        values,
        num_rows,
        stride0,
        stride1,
        k,
        stable,
        is_decode=True,
        next_n=next_n,
    )


def flydsl_top_k_per_row_decode(
    logits: torch.Tensor,
    next_n: int,
    seqLens: torch.Tensor,
    indices: torch.Tensor,
    numRows: int,
    stride0: int,
    stride1: int,
    k: int = 2048,
    stable: bool = False,
    values: torch.Tensor | None = None,
    max_row_len: int | None = None,
) -> None:
    """FlyDSL per-row decode TopK with the same call shape as the HIP interface.

    This path is optimized for long-context decode, where its multi-CTA radix
    selection typically outperforms the HIP one-block implementation.

    `top_k_per_row_decode` holds the `max_row_len` contract.
    """
    from .flydsl.topk.topk_per_row import (
        flydsl_top_k_per_row_decode as _flydsl_top_k_per_row_decode,
    )

    return _flydsl_top_k_per_row_decode(
        logits,
        next_n,
        seqLens,
        indices,
        numRows,
        stride0,
        stride1,
        k,
        stable,
        values,
        max_row_len,
    )


@compile_ops("module_top_k_per_row", ffi_type="ctypes")
def top_k_per_row_decode_fast(
    logits: torch.Tensor,
    next_n: int,
    seqLens: torch.Tensor,
    indices: torch.Tensor,
    numRows: int,
    stride0: int,
    stride1: int,
) -> None: ...
