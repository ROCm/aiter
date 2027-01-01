# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The three GEMMs in front of the experts of a latent MoE layer, with the activation of the shared experts in the
GEMM (gfx1250, BF16)."""

import functools
import json
import os
from pathlib import Path

import torch

from .aot_launch import aot_factory

CONFIG = Path(__file__).parent / "configs/moe/moe_front_gemm_gfx1250.json"


@aot_factory("moe_front_gemm_gfx1250")
@functools.cache  # an evicted launcher would break the CUDA graphs that captured it
def _launcher(device: torch.device, *config, grouped_lds=False):
    from .kernels.gemm_a16w16_tdm_gfx1250 import build_gemm_tdm_multi_out_gfx1250

    return build_gemm_tdm_multi_out_gfx1250(
        *config, device_id=device.index, grouped_lds=grouped_lds
    )


@functools.cache
def _tiles(d, experts, latent, k):
    """[[largest M, tile_m, tile_n, cluster_m, cluster_n, options...], ...] of a shape."""
    return json.loads(CONFIG.read_text()).get(f"{d},{experts},{latent},{k}", [])


# launch(x, w, shared, router, latent) by the layouts of the tensors and the activation
_plans = {}


def _plan(x, w, *outs, beta, linear_beta, grouped_lds=False):
    """The launch for tensors with these layouts, None if the kernel or the config has none."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    from aiter.jit.utils.chip_info import get_gfx_runtime
    from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16

    from .gemm_a16w16_tdm import gemm_a16w16_tdm_ring
    from .kernels.gemm_a16w16_tdm_gfx1250 import RING_CUS, ring_workgroups
    from .kernels.tensor_shim import _run_compiled, current_stream_arg

    shared, router, latent = outs
    if any(t.ndim != 2 for t in (x, *outs)):
        return None
    m, k = x.shape
    d, experts, size = widths = tuple(y.shape[-1] for y in outs)
    n = 2 * d + experts + size
    row = next((r[1:] for r in _tiles(d, experts, size, k) if m <= r[0]), None)
    device = x.device
    if (
        row is None
        or m == 0
        or w.shape != (n, k)
        or any(y.shape != (m, width) for y, width in zip(outs, widths))
        or any(t.dtype is not torch.bfloat16 for t in (x, w, shared, latent))
        or router.dtype is not torch.float32
        or any(t.device != device for t in (w, *outs))
        or any(not t.is_contiguous() for t in (x, w, *outs))
        or not x.is_cuda
        or get_gfx_runtime() != "gfx1250"
        or torch.cuda.get_device_properties(device).multi_processor_count != RING_CUS
    ):
        return None
    tile, options = row[:4], tuple(row[4:])
    if "gated" in options:
        options = tuple(o for o in options if o != "gated")
        betas = beta, linear_beta

        def launch_three(x, w, shared, router, latent):
            gate_up, to_router, to_latent = w.split((2 * d, experts, size))
            done = gemm_a16w16_tdm_ring(
                x, gate_up, shared, None, *tile, options=options, gated=betas
            )
            if done is None:
                return False
            gemm_a16w16(x, to_router, y=router)
            gemm_a16w16(x, to_latent, y=latent)
            return True

        return launch_three
    kinds = (
        ("gated", 2 * d, (beta, linear_beta)),
        ("f32", experts, ()),
        ("bf16", size, ()),
    )
    tm, tn, cm, cn = tile
    grouped_lds = (
        grouped_lds and 64 <= tm <= 128 and tm % 32 == 0 and tn in (64, 128)
        and m <= tm * cm and -(-n // (tn * cn)) * cm * cn <= RING_CUS
    )
    launcher = _launcher.lazy(device, kinds, k, *tile, grouped_lds=grouped_lds)
    groups = ring_workgroups(m, n, *tile)
    elements = (fx.BFloat16, fx.BFloat16, fx.BFloat16, fx.Float32, fx.BFloat16)

    def launch(*tensors):
        ptrs = [t.data_ptr() for t in tensors]
        if any(p % 16 for p in ptrs):
            return False
        with torch.cuda.device(device):
            _run_compiled(
                launcher,
                *map(flyc.from_c_void_p, elements, ptrs),
                m,
                groups,
                current_stream_arg(device),
            )
        return True

    return launch


def moe_front_gemm(
    x: torch.Tensor,
    w: torch.Tensor,
    shared: torch.Tensor,
    router: torch.Tensor,
    latent: torch.Tensor,
    *,
    beta: float = 4.0,
    linear_beta: float = 25.0,
) -> bool:
    """Activated shared-expert input, router logits and latent expert input of x [M, K], without a launch for the
    activation.

    w [2 d + experts + latent, K] BF16 holds, in this order, d / 16 pairs of 16 gate and 16 up rows of the shared
    experts, the router rows and the rows of the projection to the latent size. The outputs are

        shared [M, d] BF16 = beta tanh(gate / beta) sigmoid(gate) * linear_beta tanh(up / linear_beta)
        router [M, experts] FP32
        latent [M, latent] BF16

    One launch makes all three, or, where the config row says "gated", three launches with tiles of their own.
    Returns False, with nothing launched, if the config has no tile for the shape and M or a tensor does not fit the
    kernel.
    """
    tensors = (x, w, shared, router, latent)
    grouped_lds = os.getenv("AITER_MOE_FRONT_GROUP_LDS") == "1"
    key = (beta, linear_beta, grouped_lds) + tuple(
        [(t.shape, t.stride(), t.dtype, t.device) for t in tensors]
    )
    launch = _plans.get(key)
    if launch is None:
        launch = _plan(
            *tensors, beta=beta, linear_beta=linear_beta, grouped_lds=grouped_lds
        )
        if launch is None:
            return False
        _plans[key] = launch
    return launch(*tensors)
