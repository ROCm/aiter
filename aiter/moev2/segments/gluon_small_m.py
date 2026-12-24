# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The 1- and 2-token a8w4 MXFP4 Gluon kernels (`aiter.ops.triton.moe.moe_mxfp4_a8w4_small_m`):
which calls they can serve, moved from `fused_moe.py` (which imports them back).

Legacy `_fused_moe_impl` runs these calls on the kernels; v2 does not claim them yet
(`migration/local.legacy_mxfp4_a8w4_small_m`).

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

import functools
import math

import torch

from aiter import ActivationType, QuantType, dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.moe_common import GateMode

from .mxmoe import _padded_scale_cols

# (experts, model_dim, inter_dim, topk) of the Gluon kernels in
# aiter.ops.triton.moe.moe_mxfp4_a8w4_small_m, and their largest token count.
_MXFP4_A8W4_SMALL_M_DIRECT_SHAPE = (384, 7168, 384, 6)
_MXFP4_A8W4_SMALL_M_DIRECT_MAX_M = 2

# Tile of shuffle_weight(w, is_guinterleave=True, gate_up=...), the layout the
# kernels read (shuffle_weight_a16w4(w, 16, gate_up)).
_MXFP4_A8W4_SMALL_M_DIRECT_SHUFFLE_LAYOUT = (16, 16)


def _supports_mxfp4_a8w4_small_m_direct_layout(
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
) -> bool:
    """Whether the shuffle tags allow the layout the small-M a8w4 kernels read.

    A caller that assigns a shuffled tensor to ``Parameter.data`` keeps no
    tags, so a missing tag is accepted, as ``_flydsl_mxfp4_layout_is_compatible``
    accepts ``gate_up_interleave=None``. A tag that names another layout is not.
    """
    for tensor, gate_up in (
        (w1, True),
        (w2, False),
        (w1_scale, True),
        (w2_scale, False),
    ):
        tag = getattr(tensor, "gate_up_interleave", None)
        if tag is not None and bool(tag) != gate_up:
            return False
    for weight in (w1, w2):
        layout = getattr(weight, "aiter_shuffle_layout", None)
        if (
            layout is not None
            and tuple(layout) != _MXFP4_A8W4_SMALL_M_DIRECT_SHUFFLE_LAYOUT
        ):
            return False
        if getattr(weight, "aiter_shuffle_is_guinterleave", True) is False:
            return False
    return True


@functools.lru_cache(maxsize=1)
def _get_mxfp4_a8w4_small_m():
    """The Gluon small-M a8w4 MoE, or None when Triton cannot import it."""
    try:
        from aiter.ops.triton.moe.moe_mxfp4_a8w4_small_m import (
            moe_mxfp4_a8w4_small_m,
        )
    except ImportError:
        return None
    return moe_mxfp4_a8w4_small_m


def _mxfp4_a8w4_small_m_direct_supported(
    *,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weight: torch.Tensor,
    topk_ids: torch.Tensor,
    shape: tuple[int, int, int, int],
    use_g1u1: bool,
    activation: ActivationType,
    quant_type: QuantType,
    q_dtype_a: torch.dtype,
    quant_dtype_a2: torch.dtype | None,
    dtype: torch.dtype,
    doweight_stage1: bool,
    w1_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
    swiglu_limit: float | None,
    gate_mode: GateMode,
    block_size_M: int | None,
    moe_sorting_dispatch_policy: int,
    hidden_pad: int,
    intermediate_pad: int,
    splitk: int,
    must_be_unset: tuple,
) -> bool:
    """Whether the 1- and 2-token Gluon kernels can serve this a8w4 MXFP4 call.

    ``must_be_unset`` holds the arguments that must all be None: the kernels
    take no masks, biases, caller scales or sorts, and no dispatch overrides.
    """
    M = topk_ids.shape[0]
    if (
        not 1 <= M <= _MXFP4_A8W4_SMALL_M_DIRECT_MAX_M
        or shape != _MXFP4_A8W4_SMALL_M_DIRECT_SHAPE
        or w1.dtype != dtypes.fp4x2
        or any(value is not None for value in must_be_unset)
    ):
        return False
    experts, model_dim, inter_dim, topk = shape
    device = hidden_states.device
    return (
        get_gfx_runtime() == "gfx950"
        and quant_type == QuantType.per_1x32
        and activation == ActivationType.Silu
        and q_dtype_a == dtypes.fp8
        and quant_dtype_a2 in (None, dtypes.fp8)
        and dtype == dtypes.bf16
        and use_g1u1
        and gate_mode == GateMode.INTERLEAVE
        # The kernels always clamp; an unclamped SiLU keeps the two-stage path.
        and swiglu_limit is not None
        and 0 < swiglu_limit < math.inf
        and not doweight_stage1
        and block_size_M is None
        and moe_sorting_dispatch_policy == 0
        and hidden_pad == 0
        and intermediate_pad == 0
        and splitk in (0, 1)
        and hidden_states.dtype == dtypes.bf16
        and hidden_states.shape == (M, model_dim)
        and hidden_states.is_contiguous()
        and device.type == "cuda"
        and w2.dtype == dtypes.fp4x2
        and bool(getattr(w1, "is_shuffled", False))
        and bool(getattr(w2, "is_shuffled", False))
        and topk_ids.dtype == dtypes.i32
        and topk_weight.dtype == dtypes.fp32
        and topk_weight.shape == (M, topk)
        and w1_scale is not None
        and w2_scale is not None
        and w1_scale.element_size() == 1
        and w2_scale.element_size() == 1
        and w1_scale.numel() == experts * 2 * inter_dim * _padded_scale_cols(model_dim)
        and w2_scale.numel() == experts * model_dim * _padded_scale_cols(inter_dim)
        and all(
            t.device == device and t.is_contiguous()
            for t in (w1, w2, w1_scale, w2_scale, topk_ids, topk_weight)
        )
        and _supports_mxfp4_a8w4_small_m_direct_layout(w1, w2, w1_scale, w2_scale)
        and _get_mxfp4_a8w4_small_m() is not None
    )
