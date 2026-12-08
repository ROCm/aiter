# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host side of the gfx1250 FlyDSL Mega-mHC seam.

``aiter.ops.mega_mhc.mega_mhc`` routes here on gfx1250 when
``AITER_FLYDSL_MEGA_MHC=1`` and :func:`supported` accepts the call; every
other call keeps the asm / HIP kernels. The kernel reads the same packed
weight as HIP and asm (``mega_mhc_shuffle_fn``) and writes the same outputs.
"""

from __future__ import annotations

import threading

import flydsl  # noqa: F401  (ImportError: mega_mhc keeps asm/HIP)
import torch

HIDDEN = 5120
CLUSTERS = 16  # 16 clusters x 16 workgroups = one workgroup per CU on 256 CUs


def supported(
    tokens, hidden, sinkhorn_repeat, out_dtype, scale_row_major, res_preshuffle
):
    """Whether the kernel covers a mega_mhc call (packed weight assumed).

    H=5120, plain residual layout, BF16 or row-major MXFP8 output, and byte
    offsets of the (T, 4, H) residual within the 32-bit buffer range.
    """
    return (
        hidden == HIDDEN
        and sinkhorn_repeat >= 1
        and not res_preshuffle
        and (out_dtype == "bf16" or scale_row_major)
        and tokens * 4 * hidden * 2 < 2**31
    )


class _Partials:
    """FP32 partial rows per (device, stream), like mega_mhc's _Scratch: grow
    before graph capture; replaced buffers stay alive for captured graphs, and
    calls / graphs sharing a stream's partials must run serially."""

    def __init__(self):
        self.lock = threading.Lock()
        self.buffers = {}
        self.retired = []

    def get(self, device, words):
        key = (device, torch.cuda.current_stream(device).cuda_stream)
        with self.lock:
            buf = self.buffers.get(key)
            if buf is None or buf.numel() < words:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        "Warm up FlyDSL Mega-MHC on the capture stream before capture"
                    )
                if buf is not None:
                    # Keep the old storage alive for graphs captured with it.
                    self.retired.append(buf)
                cap = max(words, 0 if buf is None else 2 * buf.numel())
                buf = torch.empty(cap, device=device, dtype=torch.float32)
                self.buffers[key] = buf
            return buf


_PARTIALS = _Partials()


def _partial_words(tokens):
    from .kernels.mega_mhc_gfx1250 import TM, partial_bytes

    return partial_bytes(-(-tokens // TM)) // 4


def reserve(device, tokens):
    """Size the current stream's partials for T tokens (before graph capture)."""
    if tokens:
        _PARTIALS.get(device, _partial_words(tokens))


def launch(
    residual_out,
    post_out,
    comb_out,
    norm,
    quant_out,
    quant_scale,
    next_pre,
    residual,
    fn_packed,
    hc_scale,
    hc_base,
    pre_mix,
    sublayer_out,
    post_mix,
    comb_mix,
    norm_weight,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult,
    norm_eps,
    sinkhorn_repeat,
):
    """Run the kernel; tensors are validated by mega_mhc. quant_out=None: BF16."""
    from .kernels.mega_mhc_gfx1250 import TM, build_mega_mhc_gfx1250
    from .kernels.tensor_shim import _run_compiled

    t, _, h = residual.shape
    if not t:
        return
    n_tiles = -(-t // TM)
    n_cl = min(n_tiles, CLUSTERS)
    has_post = sublayer_out is not None
    identity_pre = pre_mix is None
    quant = "none" if quant_out is None else "mx"
    exe = build_mega_mhc_gfx1250(
        h, has_post, identity_pre, quant, int(sinkhorn_repeat)
    )
    device = residual.device
    partials = _PARTIALS.get(device, _partial_words(t))
    dummy = hc_base.data_ptr()

    def ptr(x):
        return dummy if x is None else x.data_ptr()

    _run_compiled(
        exe,
        residual.data_ptr(),
        ptr(sublayer_out),
        ptr(post_mix),
        ptr(comb_mix),
        ptr(pre_mix),
        fn_packed.data_ptr(),
        hc_scale.data_ptr(),
        hc_base.data_ptr(),
        norm_weight.data_ptr(),
        residual_out.data_ptr() if has_post else dummy,
        norm.data_ptr(),
        ptr(quant_out),
        ptr(quant_scale),
        post_out.data_ptr(),
        comb_out.data_ptr(),
        next_pre.data_ptr(),
        partials.data_ptr(),
        int(t),
        int(n_tiles),
        int(n_cl),
        float(rms_eps),
        float(hc_pre_eps),
        float(hc_sinkhorn_eps),
        float(hc_post_mult),
        float(norm_eps),
        torch.cuda.current_stream(device).cuda_stream,
    )
