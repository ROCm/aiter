# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Prepared local MXFP8 shared experts for gfx1250 MoE."""

from functools import lru_cache

import torch

from aiter import dtypes
from aiter.moev2.policy import normalize_mxfp4_activation_params
from aiter.ops.enum import ActivationType
from aiter.ops.flydsl.moe_common import (
    DEFAULT_SITUV2_BETA,
    DEFAULT_SITUV2_LINEAR_BETA,
    get_flydsl_activation_name,
)
from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale_bpreshuffle
from aiter.ops.shuffle import (
    interleave_gate_up_rows,
    shuffle_scale_n32k4,
    shuffle_weight,
)

from .kernels.gemm_common_gfx1250 import (
    select_shared_spec,
    shared_buffer_limit,
    shared_spec,
)
from .kernels.tensor_shim import current_stream_arg
from .mxfp8_bpreshuffle_gemm_gfx1250 import prepare_shared_gate_up_gfx1250

# (CTAs per CU, wide) -> (M, N, K, buffers). Small batches need more tiles.
_GATE_UP_TILES = {
    (1, False): (128, 256, 256, 3),
    (2, False): (64, 128, 256, 3),
    (2, True): (128, 256, 128, 3),
}
_COMPACT_UP_TILE = (64, 64, 256, 4)
_STANDALONE_TILE = (64, 128, 128, 3)
# EP4 TPR64 favored a smaller down tile at four CTAs per CU.
_DOWN_TILES = {**_GATE_UP_TILES, (4, False): (32, 32, 256, 3)}


@lru_cache(maxsize=16)
def _gate_up_activation(activation: ActivationType, limit: float):
    if not limit >= 0:
        raise ValueError("swiglu_limit must be nonnegative")
    act = get_flydsl_activation_name(activation)
    # SiTUv2 is bounded by construction and takes no clamp.
    return act, limit or (7.0 if act == "swiglu" else float("inf"))


def shuffle_shared_gate_up(w1: torch.Tensor, scale: torch.Tensor):
    """Pack [E,2I,H] gate-then-up weights and raw E8M0 scales for SharedExperts."""
    # Move each scale row with all the weight rows it covers.
    rows = 1 if scale.shape[1] == w1.shape[1] else 32
    w1 = interleave_gate_up_rows(w1.unflatten(1, (-1, rows))).flatten(1, 2)
    scale = interleave_gate_up_rows(scale.view(torch.uint8))
    if rows == 1:
        scale = shuffle_scale_n32k4(scale).view_as(scale)
    return shuffle_weight(w1, layout=(16, 16)), scale


class SharedExperts:
    """Local shared FFNs with caller-owned MXFP8 inputs.

    ``x`` is [M,H], ``x_scale`` [M,H/32], in original local token order.
    They bypass dispatch entirely; every shared expert reads the same input.
    W1 [E,2I,H] and W2 [E,H,I] use ``shuffle_weight(..., layout=(16,16))``.
    Use ``shuffle_shared_gate_up`` to pack W1 and its scales together.
    For a weight [E,N,K], the E8M0 scale shape determines its layout.

    * [E,N/32,K/32] is row-major 32x32. W1 interleaves 32G/32U blocks
      and the corresponding gate/up scale rows.
    * [E,N,K/32] is n32k4-packed 1x32. W1 interleaves gate/up rows (GUGU)
      before shuffling, with the same row order for its scales.

    Update x/scales in place before each forward. Graph replay reuses the
    output and workspace buffers.
    """

    compact_rows = _COMPACT_UP_TILE[0]

    def __init__(
        self,
        x: torch.Tensor,
        x_scale: torch.Tensor,
        w1: torch.Tensor,
        w1_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
    ):
        """Validate prepared inputs and allocate reusable intermediate/output buffers."""
        fp8 = torch.float8_e4m3fn
        if x.ndim != 2 or w1.ndim != 3 or w2.ndim != 3:
            raise ValueError("shared inputs require x[M,H], w1[E,2I,H], w2[E,H,I]")
        m, hidden = x.shape
        experts, output_hidden, inter = w2.shape
        up_rows = 1 if w1_scale.shape == (experts, 2 * inter, hidden // 32) else 32
        down_rows = 1 if w2_scale.shape == (experts, hidden, inter // 32) else 32
        expected = (
            (x, (m, hidden), fp8),
            (x_scale, (m, hidden // 32), torch.uint8),
            (w1, (experts, 2 * inter, hidden), fp8),
            (w1_scale, (experts, 2 * inter // up_rows, hidden // 32), torch.uint8),
            (w2, (experts, hidden, inter), fp8),
            (w2_scale, (experts, hidden // down_rows, inter // 32), torch.uint8),
        )
        if (
            experts < 1
            or output_hidden != hidden
            or hidden % 256
            or inter % 128
            or hidden <= 0
            or inter < 256
        ):
            raise ValueError(
                "shared experts need E >= 1, positive H divisible by 256, "
                "and I >= 256 divisible by 128"
            )
        for tensor, shape, dtype in expected:
            if (
                tuple(tensor.shape) != shape
                or tensor.dtype != dtype
                or tensor.device != x.device
                or not tensor.is_cuda
                or not tensor.is_contiguous()
            ):
                raise ValueError(
                    f"shared tensor must be contiguous {dtype} {shape} on {x.device}"
                )
        self.scale_rows = (up_rows, down_rows)
        self.x, self.x_scale = x, x_scale
        self.w1, self.w1_scale = w1, w1_scale
        self.w2, self.w2_scale = w2, w2_scale
        self.a2 = torch.empty((experts, m, inter), dtype=fp8, device=x.device)
        scale_cols = inter // 32
        expert_stride = (m * scale_cols + 7) // 8 * 8
        self.a2_scale = torch.empty_strided(
            (experts, m, scale_cols),
            (expert_stride, scale_cols, 1),
            dtype=torch.uint8,
            device=x.device,
        )
        self.output = torch.empty(
            (experts, m, hidden), dtype=torch.bfloat16, device=x.device
        )

        self.down_specs = tuple(
            (key, shared_spec(hidden, inter, experts, tile, down_rows))
            for key, tile in _DOWN_TILES.items()
        )
        self._up_specs = {
            key: shared_spec(2 * inter, hidden, experts, tile, up_rows)
            for key, tile in _GATE_UP_TILES.items()
        }
        self._compact_up_spec = shared_spec(
            2 * inter, hidden, experts, _COMPACT_UP_TILE, up_rows
        )
        self._compact_workers = experts * (2 * inter // _COMPACT_UP_TILE[1])

        tm, tn, tk, nb = _STANDALONE_TILE
        tile = (tm, tn, tk, min(nb, shared_buffer_limit(hidden, tk, inline=False)))
        self._standalone = []
        if not m:
            return
        for i in range(experts):
            a2, scale = self.a2[i], self.a2_scale[i]
            gate_up = prepare_shared_gate_up_gfx1250(
                x,
                w1[i],
                x_scale.view(dtypes.fp8_e8m0),
                w1_scale[i].view(dtypes.fp8_e8m0),
                a2,
                tile,
                y_scale_out=scale,
            )
            self._standalone.append(
                (
                    gate_up,
                    a2,
                    w2[i],
                    scale.view(dtypes.fp8_e8m0),
                    w2_scale[i].view(dtypes.fp8_e8m0),
                    self.output[i],
                )
            )

    def gate_up_spec(
        self, occupancy: int, routed_tile_m: int, workers: int, tokens: int
    ) -> tuple:
        """Warm-up and live launches select the same tile for a given token count."""
        if tokens <= self.compact_rows and workers >= self._compact_workers:
            return self._compact_up_spec
        return select_shared_spec(self._up_specs, occupancy, routed_tile_m)

    def forward(
        self,
        swiglu_limit: float = 0.0,
        *,
        activation: ActivationType = ActivationType.Silu,
        situ_beta: float = DEFAULT_SITUV2_BETA,
        situ_linear_beta: float = DEFAULT_SITUV2_LINEAR_BETA,
    ) -> torch.Tensor:
        """Run the local shared FFN with fused gate/up activation and quantization.

        MoE uses this when S1F is unavailable. Prepared FP8 inputs bypass
        dispatch. GEMM1 writes a2 and its scales directly; a positive
        swiglu_limit upper-clamps gate and symmetrically clamps up for SiLU
        or SwiGLU. SwiGLU defaults to limit 7; SiTUv2 uses runtime betas
        (default 4 and 25) without clamping.
        """
        limit = float(swiglu_limit)
        activation = ActivationType(activation)
        act, clamp = _gate_up_activation(activation, limit)
        beta, linear_beta, _ = normalize_mxfp4_activation_params(
            activation, situ_beta, situ_linear_beta, limit
        )
        if not self._standalone:
            return self.output
        stream = current_stream_arg(self.x.device)
        for gate_up, a2, w2, a_scale, w_scale, out in self._standalone:
            gate_up(stream, act, clamp, beta, linear_beta)
            gemm_a8w8_blockscale_bpreshuffle(a2, w2, a_scale, w_scale, out=out)
        return self.output
