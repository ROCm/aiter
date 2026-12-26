# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from torch import Tensor

from ..jit.core import compile_ops

MD_NAME = "module_sliding_window_prefill_gfx942"


@compile_ops("module_sliding_window_prefill_gfx942", develop=True)
def sliding_window_prefill_gfx942(
    out: Tensor,
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    block_table: Tensor,
    seq_lens: Tensor,
    cu_seqlens_q: Tensor,
    softmax_scale: float,
    k_descale: Tensor,
    v_descale: Tensor,
    num_seqs: int,
    window_left: int,
) -> None: ...
