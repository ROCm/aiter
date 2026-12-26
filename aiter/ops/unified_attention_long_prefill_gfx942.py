# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from torch import Tensor

from ..jit.core import compile_ops

MD_NAME = "module_unified_attention_long_prefill_gfx942"


@compile_ops("module_unified_attention_long_prefill_gfx942", develop=True)
def unified_attention_long_prefill_gfx942(
    out: Tensor,
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    block_table: Tensor,
    seqused_k: Tensor,
    cu_seqlens_q: Tensor,
    softmax_scale: float,
    q_descale: Tensor,
    k_descale: Tensor,
    v_descale: Tensor,
    num_seqs: int,
    num_unsplit: int,
    num_segments: int,
    part: Tensor,
    part_rows: Tensor,
) -> None: ...
