# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Prepared local MXFP8 shared experts for gfx1250 MoE."""

import torch

# (tile_m, tile_n, tile_k, buffers), keyed by resident four-wave CTAs/CU.
# Input arenas occupy 300, 150 and 78 KiB; output staging aliases the inputs.
_TILES_BY_OCCUPANCY = {
    1: (128, 256, 256, 3),
    2: (128, 256, 128, 3),
    4: (64, 128, 128, 3),
}


class SharedExperts:
    """Local SiLU shared FFNs with caller-owned MXFP8 inputs.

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
        # Weight scales: raw 32x32 block E8M0 ([E,N/32,K/32]) or the 1x32 scale in
        # the n32k4 layout ([E,N,K/32], shuffle_mxfp8_bpreshuffle_scale), both
        # stages alike. Gate/up rows interleave, so a checkpoint with per-row
        # scales has no 32x32 form without a requantization.
        self.w_scale_1x32 = tuple(w1_scale.shape) == (experts, 2 * inter, hidden // 32)
        s1 = 2 * inter if self.w_scale_1x32 else 2 * inter // 32
        s2 = hidden if self.w_scale_1x32 else hidden // 32
        expected = (
            (x, (m, hidden), fp8),
            (x_scale, (m, hidden // 32), torch.uint8),
            (w1, (experts, 2 * inter, hidden), fp8),
            (w1_scale, (experts, s1, hidden // 32), torch.uint8),
            (w2, (experts, hidden, inter), fp8),
            (w2_scale, (experts, s2, inter // 32), torch.uint8),
        )
        if (
            experts < 1
            or m <= 0
            or output_hidden != hidden
            or hidden % 256
            or inter % 128
            or hidden <= 0
            or inter <= 0
        ):
            raise ValueError(
                "shared experts need E >= 1, positive H divisible by 256, "
                "and positive I divisible by 128"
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
        self.a2_scale = torch.empty(
            (experts, m, inter // 32), dtype=torch.uint8, device=x.device
        )
        self.output = torch.empty(
            (experts, m, hidden), dtype=torch.bfloat16, device=x.device
        )

    @staticmethod
    def shared_spec_for_occupancy(shape: tuple, occupancy: int) -> tuple:
        """Expand the shape into a token-independent spec (M=0 means runtime)."""
        _, n, k, experts = shape
        tm, tn, tk, nb = _TILES_BY_OCCUPANCY[occupancy]
        # Shared weights require N divisible by 128, not necessarily by 256.
        tn = min(tn, n & -n)
        nb = min(nb, (k + tk - 1) // tk + 1)
        return (0, n, k, tm, tn, tk, nb, experts)

    def spec(self, stage: int, occupancy: int) -> tuple:
        """Return the final stage spec adjusted to the routed occupancy."""
        if stage not in (1, 2):
            raise ValueError("shared expert stage must be 1 (gate/up) or 2 (down)")
        experts, m, hidden = self.output.shape
        inter = self.a2.shape[-1]
        n, k = (2 * inter, hidden) if stage == 1 else (hidden, inter)
        spec = self.shared_spec_for_occupancy((m, n, k, experts), occupancy)
        # a 9th element marks the 1x32 (n32k4) weight scale for build_shared_task
        return spec + (1,) if self.w_scale_1x32 else spec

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
        self, swiglu_limit: float = 0.0, swiglu_oai: bool = False
    ) -> torch.Tensor:
        """Run the local shared FFN with fused gate/up, SiLU and quantization.

        MoE uses this when S1F is unavailable. Prepared FP8 inputs bypass
        dispatch. GEMM1 writes a2 and its scales directly; a positive
        swiglu_limit upper-clamps gate and symmetrically clamps up before SiLU.
        swiglu_oai (positive limit required) uses SwiGLU-OAI instead of SiLU.
        """
        from aiter import dtypes
        from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale_bpreshuffle

        for expert in range(self.output.shape[0]):
            gemm_a8w8_blockscale_bpreshuffle(
                self.x,
                self.w1[expert],
                self.x_scale.view(dtypes.fp8_e8m0),
                self.w1_scale[expert].view(dtypes.fp8_e8m0),
                dtype=dtypes.fp8,
                out=self.a2[expert],
                y_scale_out=self.a2_scale[expert],
                gate_up=True,
                swiglu_limit=swiglu_limit,
                swiglu_oai=swiglu_oai,
            )
            gemm_a8w8_blockscale_bpreshuffle(
                self.a2[expert],
                self.w2[expert],
                self.a2_scale[expert].view(dtypes.fp8_e8m0),
                self.w2_scale[expert].view(dtypes.fp8_e8m0),
                out=self.output[expert],
            )
        return self.output
