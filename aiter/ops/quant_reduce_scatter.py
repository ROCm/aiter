# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Two-rank first-dim reduce-scatter with an FP6 peer half on the
CustomAllreduce signal protocol. Used by
aiter.dist.device_communicators.quant_reduce_scatter.QuantReduceScatter."""

import torch

from ..jit.core import compile_ops


@compile_ops("module_quant_reduce_scatter", develop=True)
def two_rank_quant_reduce_scatter(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    self_buf: int,
    peer_buf: int,
    scale_off: int,
    slot_bytes: int,
    hw_cvt: bool = True,
) -> None:
    """out[R, H] = inp[rank rows] + fp6(peer's inp[rank rows]) for the 2-rank
    CustomAllreduce ``_fa``; H is 4096, 5120, 7168 or 8192. Only the peer's
    half crosses the link, as FP6 e2m3 with a bf16 scale a 64 values.
    ``self_buf`` / ``peer_buf`` are this rank's and the peer's IPC staging
    buffers, each two slots ``slot_bytes`` apart; a slot holds 768 code bytes
    a 1024 values from offset 0 and 32 scale bytes a 1024 values from
    ``scale_off``. ``hw_cvt``: gfx950's hardware fp6 converts (the software
    codec on other targets); False forces the software codec."""
