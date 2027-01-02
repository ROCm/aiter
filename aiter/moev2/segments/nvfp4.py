# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Segment `nvfp4.moe`: gfx950's NVFP4 MoE (`aiter.ops.moe_nvfp4`), fp4x2 weights with
E4M3 block scales and per-expert global scales, run as one whole graph from the
routes to the output (its own sort, both GEMMs, SwiGLU-OAI and the top-k sum).

Legacy `get_2stage_cfgs` returns it as its first branch for fp4x2 weights with
`w1_global_scale` / `w2_global_scale` (the key's `has_global_scale`, the feature
`global_scale`), whatever the quant type and activation format, without reading a tuned
row or logging a line: `MOEMetadata(None, None, 32, 0, full_impl=_fused_moe_nvfp4)`,
run as legacy runs a whole graph (`full_impl.run_full_impl`). The segment is
`ahead_of_dispatch`: where it is feasible the resolver reads no tuned row and
`LocalDispatch` logs no lookup; legacy warns about an ignored presort before it runs.
`_fused_moe_nvfp4` raises for what its kernels do not run; the capabilities leave those
calls to legacy, which raises there.

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

from aiter import dtypes

from ..archs import GFX950
from .base import FIXED_SWIGLU, Cap, Params
from .full_impl import FullImpl

KERNEL = "moe_nvfp4"
# `get_2stage_cfgs`'s NVFP4 metadata: its kernels pick their own tiles.
BLOCK_M = 32


class Nvfp4Moe(FullImpl):
    """`_fused_moe_nvfp4`: the whole MoE of NVFP4 weights in its own launches."""

    name = "nvfp4.moe"
    reach = "ahead"
    ahead_of_dispatch = True

    @property
    def capabilities(self):
        """SwiGLU-OAI at its 7.0 clamp, g1u1 with gate and up separated, both weights
        preshuffled, bf16 or fp16 output; no bias, EP, stage-1 routing weights,
        prequantized activations, num_local_tokens or padding."""
        return (
            Cap(
                arch=frozenset({GFX950}),
                out_dtype=frozenset({dtypes.bf16, dtypes.fp16}),
                activation=frozenset({"swiglu"}),
                gate_mode=frozenset({"separated"}),
                shuffle=frozenset({"16x16"}),
                g1u1=frozenset({True}),
                features=frozenset({"global_scale"}),
                clamps=FIXED_SWIGLU,
            ),
        )

    def reject_reason(self, p):
        """Also fp4x2 weights of any quant group, and the output in the activations'
        dtype (the kernels convert none)."""
        reason = super().reject_reason(p)
        if reason is not None:
            return reason
        if not p.w1.dtype == p.w2.dtype == dtypes.fp4x2:
            return f"weights {p.w1.dtype} / {p.w2.dtype}, not fp4x2"
        if p.in_dtype not in (None, p.out_dtype):
            return f"output dtype {p.out_dtype} differs from activations {p.in_dtype}"
        return None

    def default_params(self, p):
        from aiter.ops.moe_nvfp4 import _fused_moe_nvfp4

        return Params(kernel=KERNEL, impl=_fused_moe_nvfp4, block_m=BLOCK_M, ksplit=0)
