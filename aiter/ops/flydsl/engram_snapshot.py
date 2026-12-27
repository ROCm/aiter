# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Launch the complete main-compatible Engram snapshot GPU kernel."""

from functools import lru_cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from aiter.ops.flydsl.kernels.engram_snapshot import build_engram_snapshot
from aiter.ops.flydsl.kernels.tensor_shim import (
    _run_compiled,
    current_stream_arg,
    ptr_arg,
)


_POINTER_FIELDS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 13, 16, 17, 18, 19, 20)
_ELEM = {torch.int32: fx.Int32, torch.int64: fx.Int64,
         torch.int8: fx.Int8, torch.uint8: fx.Uint8, torch.bool: fx.Int8}


@lru_cache(maxsize=128)
def _launcher(constants, device, element_types):
    # Raw pointers have no hidden tensor dimensions; all addressing strides are
    # explicit runtime fields. The device and pointed-to types remain keyed.
    return build_engram_snapshot(constants)


def engram_snapshot(
    compressed, input_ids, lookup, dead_mask, batch_ids, cu_seqlens,
    history, history_index, out, tokens, padded_tokens, history_stride,
    cursor_positions, cursor_out, cursor_slot_stride, cursor_row_stride,
    live_count, multipliers, head_sizes, head_offsets, row_ids,
    multiplier_stride, head_stride, row_layer_stride, row_token_stride,
    *, NGRAM, BLOCK, STAGE_CURSOR, COUNTED, COMPRESS, HAS_MASK,
    LAYERS, PAD, NHEADS, BLOCK_H,
):
    """Main's 25 runtime parameters, in order, and ten specialization values.

    The owning ATOM entry validates planes and aliasing before this call. Every
    mutable input/output address and stream is read on each invocation; only
    the compiled specialization is cached. Empty padded buffers launch nothing.
    """
    if padded_tokens == 0:
        return out
    fields = [
        compressed, input_ids, lookup, dead_mask, batch_ids, cu_seqlens,
        history, history_index, out, tokens, padded_tokens, history_stride,
        cursor_positions, cursor_out, cursor_slot_stride, cursor_row_stride,
        live_count, multipliers, head_sizes, head_offsets, row_ids,
        multiplier_stride, head_stride, row_layer_stride, row_token_stride,
    ]
    types = tuple(t.dtype if t is not None else None
                  for t in (fields[i] for i in _POINTER_FIELDS))
    constants = (NGRAM, BLOCK, STAGE_CURSOR, COUNTED, COMPRESS, HAS_MASK,
                 LAYERS, PAD, NHEADS, BLOCK_H)
    launcher = _launcher(constants, out.device.index, types)
    for i, dtype in zip(_POINTER_FIELDS, types):
        t = fields[i]
        if t is None:
            fields[i] = flyc.from_c_void_p(fx.Int64, 0)
        else:
            fields[i] = ptr_arg(t, _ELEM[dtype])
    _run_compiled(launcher, *fields, current_stream_arg(out.device))
    return out
