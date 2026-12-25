# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Prepared local MXFP8 shared experts for gfx1250 MoE."""

import torch

from aiter import dtypes
from aiter.ops.enum import ActivationType
from aiter.ops.flydsl.moe_common import DEFAULT_SITUV2_BETA, DEFAULT_SITUV2_LINEAR_BETA
from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale_bpreshuffle

from .kernels.gemm_common_gfx1250 import shared_buffer_limit
from .mxfp8_bpreshuffle_gemm_gfx1250 import run_shared_gate_up_gfx1250

# (tile_m, tile_n, tile_k, buffers), keyed by resident four-wave CTAs/CU.
# Input arenas occupy 300, 150 and 78 KiB; output staging aliases the inputs.
_TILES_BY_OCCUPANCY = {
    1: (128, 256, 256, 3),
    2: (64, 128, 256, 3),
    4: (64, 128, 128, 3),
}


class SharedExperts:
    """Local shared FFNs with caller-owned MXFP8 inputs.

    ``x`` is [M,H], ``x_scale`` [M,H/32], in original local token order.
    They bypass dispatch entirely; every shared expert reads the same input.
    Preshuffled FP8 weights have
    logical shapes [E,2I,H] and [E,H,I]; gate/up rows interleave (gate,up).
    Their raw E8M0 scales are [E,2I/32,H/32] and [E,H/32,I/32]. Weights use
    ``shuffle_weight(..., layout=(16,16))``. Update x/scales in place before
    each forward; outputs and workspaces are allocated once for graph replay.
    """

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
        expected = (
            (x, (m, hidden), fp8),
            (x_scale, (m, hidden // 32), torch.uint8),
            (w1, (experts, 2 * inter, hidden), fp8),
            (w1_scale, (experts, 2 * inter // 32, hidden // 32), torch.uint8),
            (w2, (experts, hidden, inter), fp8),
            (w2_scale, (experts, hidden // 32, inter // 32), torch.uint8),
        )
        if (
            experts < 1
            or m <= 0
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

        # GEMM2 chooses one of these while tracing, once its LDS budget is known.
        self.down_specs = tuple(self._make_spec(2, occ) for occ in (1, 2, 4))
        self._up_specs = {occ: self._make_spec(1, occ) for occ in _TILES_BY_OCCUPANCY}
        self._small_up_workers = experts * (2 * inter // 64) if m <= 64 else None
        if self._small_up_workers is not None:
            self._small_up_specs = {
                occ: self._make_spec(1, occ, small=True) for occ in _TILES_BY_OCCUPANCY
            }

    def gate_up_spec(self, occupancy: int, workers: int) -> tuple:
        """The S1F producer count can change the available worker budget."""
        if self._small_up_workers is not None and workers >= self._small_up_workers:
            return self._small_up_specs[occupancy]
        return self._up_specs[occupancy]

    @staticmethod
    def shared_spec_for_occupancy(shape: tuple, occupancy: int) -> tuple:
        """Expand the shape into a token-independent spec (M=0 means runtime)."""
        _, n, k, experts = shape
        tm, tn, tk, nb = _TILES_BY_OCCUPANCY[occupancy]
        nb = min(nb, shared_buffer_limit(k, tk, inline=True))
        return (0, n, k, tm, tn, tk, nb, experts)

    def _make_spec(self, stage: int, occupancy: int, *, small: bool = False) -> tuple:
        experts, m, hidden = self.output.shape
        inter = self.a2.shape[-1]
        n, k = (2 * inter, hidden) if stage == 1 else (hidden, inter)
        # EP4 TPR64 benchmarks favored 32x32x256 for shared-down. Keep this
        # hard-coded until a general tiling policy replaces it.
        if stage == 2 and occupancy == 4:
            return (
                0,
                n,
                k,
                32,
                32,
                256,
                min(3, shared_buffer_limit(k, 256, inline=True)),
                experts,
            )
        if small:
            tile_k, buffers = (256, 4) if occupancy <= 2 else (128, 3)
            buffers = min(buffers, shared_buffer_limit(k, tile_k, inline=True))
            return (0, n, k, 64, 64, tile_k, buffers, experts)
        return self.shared_spec_for_occupancy((m, n, k, experts), occupancy)

    def buffers(self, stage: int) -> tuple[torch.Tensor, ...]:
        """Output, activation, weight, input/weight scales, output scales."""
        if stage == 1:
            return (
                self.a2,
                self.x,
                self.w1,
                self.x_scale,
                self.w1_scale,
                self.a2_scale,
            )
        return (
            self.output,
            self.a2,
            self.w2,
            self.a2_scale,
            self.w2_scale,
            self.output,
        )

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
        _, _, hidden, tm, tn, tk, buffers, _ = self._up_specs[4]
        buffers = min(buffers, shared_buffer_limit(hidden, tk, inline=False))
        for expert in range(self.output.shape[0]):
            run_shared_gate_up_gfx1250(
                self.x,
                self.w1[expert],
                self.x_scale.view(dtypes.fp8_e8m0),
                self.w1_scale[expert].view(dtypes.fp8_e8m0),
                self.a2[expert],
                (tm, tn, tk, buffers),
                y_scale_out=self.a2_scale[expert],
                swiglu_limit=swiglu_limit,
                activation=activation,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
            )
            gemm_a8w8_blockscale_bpreshuffle(
                self.a2[expert],
                self.w2[expert],
                self.a2_scale[expert].view(dtypes.fp8_e8m0),
                self.w2_scale[expert].view(dtypes.fp8_e8m0),
                out=self.output[expert],
            )
        return self.output
