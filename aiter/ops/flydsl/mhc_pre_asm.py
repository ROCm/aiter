# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Complete MXFP8 nopost main ASM29 kernels for the captured model scope.

The public caller owns Tensor validation, output allocation and native scratch.
The lower preserves the main raw29 field order, in-place residual and the five
outputs. Kernel factories are keyed by device and the complete specialization;
the current stream and pointers are obtained for every invocation.
"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

PS_ROWS = frozenset((640, 768, 896, 1024, 1408, 1536, 1792, 1920, 2048,
                     2176, 2304, 2560, 2688, 2816, 2944, 3072))
NS32_ROWS = frozenset((384, 512))
GRAPH_ROWS = frozenset((1024, 2048, 3072))
PS_SLOT_WORDS = 16 * 64 * 33
_graph_preloads = {}


def supports_mhc_pre_asm(*, rows, tile_tokens, partial_words):
    """Check only metadata already validated by the complete public caller."""
    if tile_tokens == 32:
        return rows in NS32_ROWS and partial_words >= 16 * rows * 33
    if tile_tokens == 64 and rows in PS_ROWS:
        clusters = min(16, (rows + 63) // 64, partial_words // PS_SLOT_WORDS)
        return clusters == min(16, (rows + 63) // 64)
    return False


def implementation_for(rows, tile_tokens, clusters, capturing):
    """Select the measured specialization from shape and live capture state."""
    if tile_tokens == 32 and rows in NS32_ROWS and clusters == rows // 32:
        return "ns32"
    if tile_tokens != 64 or rows not in PS_ROWS:
        raise ValueError("Unsupported complete MXFP8 nopost ASM specialization")
    if clusters == 16:
        if rows == 1024 or (rows == 3072 and capturing):
            return "ps_graph"
        if rows == 2048 and capturing:
            return "ps_graph2048"
    return "ps"


@cache
def _kernel_module(tag):
    if tag == "ns32":
        from .kernels import mhc_pre_asm_ns32 as module
    elif tag == "ps_graph":
        from .kernels import mhc_pre_asm_ps_graph as module
    elif tag == "ps_graph2048":
        from .kernels import mhc_pre_asm_ps_graph2048 as module
    elif tag == "ps":
        from .kernels import mhc_pre_asm_ps as module
    else:
        raise ValueError("Unknown complete MXFP8 nopost ASM kernel")
    return module


@cache
def _launcher(device, tag, clusters):
    return _kernel_module(tag).build_main_full_packed192(
        device, 5120, 20, True, False, False, False, clusters)


def main_asm_packed_launch(
    residual_out: Tensor, post_out: Tensor, comb_out: Tensor, layer_input: Tensor,
    quant_out: Tensor | None, quant_scale: Tensor | None, next_pre: Tensor,
    residual: Tensor, fn_packed: Tensor, hc_scale: Tensor, hc_base: Tensor,
    pre_mix: Tensor | None, sublayer_out: Tensor | None, post_mix: Tensor | None,
    comb_mix: Tensor | None, norm_weight: Tensor, partials: Tensor,
    rms_eps: float, hc_pre_eps: float, hc_sinkhorn_eps: float, hc_post_mult: float,
    norm_eps: float, sinkhorn_repeat: int, tile_tokens: int, mxfp8: bool,
    scale_row_major: bool, has_post: bool, identity_pre: bool, cs: int,
) -> None:
    import flydsl.expr as fx
    import torch
    from .kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg

    rows, hc, hidden = residual.shape
    assert hc == 4 and hidden == 5120 and residual.dtype == torch.bfloat16
    assert mxfp8 and scale_row_major and not has_post and not identity_pre
    assert pre_mix is not None and sinkhorn_repeat == 20 and cs == 2
    assert residual_out is residual
    assert partials.dtype == torch.float32 and partials.is_contiguous()
    assert partials.storage_offset() == 0
    assert supports_mhc_pre_asm(
        rows=rows, tile_tokens=tile_tokens, partial_words=partials.numel())

    clusters = (rows // 32 if tile_tokens == 32 else
                min(16, (rows + 63) // 64, partials.numel() // PS_SLOT_WORDS))
    capturing = (bool(torch.cuda.is_current_stream_capturing())
                 if tile_tokens == 64 and rows in GRAPH_ROWS else False)
    tag = implementation_for(rows, tile_tokens, clusters, capturing)
    module = _kernel_module(tag)
    device = residual.device.index
    launcher = _launcher(device, tag, clusters)
    dummy = hc_base
    pointers = dict(
        residual=residual, sublayer=residual, post_mix=dummy, comb_mix=dummy,
        pre_mix=pre_mix, fn_packed=fn_packed, residual_out=residual_out,
        post_out=post_out, comb_out=comb_out, layer_input=layer_input,
        next_pre=next_pre, hc_scale=hc_scale, hc_base=hc_base,
        norm_weight=norm_weight, partials=partials, counters=dummy,
        quant_out=quant_out, quant_scale=quant_scale,
    )
    scalars = dict(
        tokens=rows, split_arg=16, hidden_arg=hidden, rms_eps=float(rms_eps),
        pre_eps=float(hc_pre_eps), sinkhorn_eps=float(hc_sinkhorn_eps),
        post_mult=float(hc_post_mult), norm_eps=float(norm_eps),
        sinkhorn_repeat=sinkhorn_repeat, tail_token0=rows, scale_row_major=1,
    )
    ordered = [ptr_arg(pointers[name], fx.Uint8) if name in pointers else scalars[name]
               for name in module.MAIN_FIELDS]
    stream = current_stream_arg(residual.device)
    assert len(ordered) == len(module.MAIN_FIELDS) == 29 and stream is not None

    if tile_tokens == 64 and rows in GRAPH_ROWS and clusters == 16:
        graph_tag = implementation_for(rows, tile_tokens, clusters, True)
        key = (graph_tag, device, hidden, clusters)
        if capturing:
            if key not in _graph_preloads:
                raise RuntimeError("Run one ordinary Mega-MHC call before capture")
        elif key not in _graph_preloads:
            # The measured eager path prepares the graph specialization once.
            # compile_only does not launch a kernel or replace _run_compiled.
            import flydsl.compiler as flyc
            _graph_preloads[key] = flyc.compile(
                _launcher(device, graph_tag, clusters), *ordered, stream,
                compile_only=True)

    _run_compiled(launcher, *ordered, stream)
