# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Complete split primary API launcher; the reduce boundary stays separate."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx

from .sparse_mla_primary_api import build_primary_api
from .sparse_mla_primary_args import pack_primary_split


@cache
def build_sparse_mla_main144(
    device,
    width=512,
    heads=64,
    tokens=1,
    num_splits=2,
    qo_n=32768,
    qo_h=512,
    kv_stride=512,
):
    if (width, heads, kv_stride) != (512, 64, 512):
        raise ValueError("The split primary API supports contiguous H64/D512 KV")
    # N4/S10, N8/S5 and N16/S5 retain H64; other small grids use H32.
    use_h32 = tokens * num_splits < 256 and (tokens, num_splits) not in (
        (4, 10),
        (8, 5),
        (16, 5),
    )
    head_groups = 2 if use_h32 else 1
    primary = build_primary_api(
        device,
        True,
        split_head_groups=head_groups,
        tdm_partial_output=tokens * num_splits < 256,
        split_prefetch_two=(tokens, num_splits) == (16, 5),
        split_uniform_csr=(tokens, num_splits) in ((4, 10), (8, 5)),
        fixed_split_count=5 if (tokens, num_splits) == (8, 5) else 0,
        split_skip_setup_barrier=(tokens, num_splits) == (8, 5),
    )

    @flyc.jit
    def launch(
        query: fx.Pointer,
        prefix: fx.Pointer,
        extend: fx.Pointer,
        sink: fx.Pointer,
        output: fx.Pointer,
        prefix_ptr: fx.Pointer,
        prefix_ids: fx.Pointer,
        extend_ptr: fx.Pointer,
        extend_ids: fx.Pointer,
        prefix_rows: fx.Int32,
        extend_rows: fx.Int32,
        scale: fx.Float32,
        partial_o: fx.Pointer,
        partial_max: fx.Pointer,
        partial_sum: fx.Pointer,
        stream: fx.Stream,
    ):
        arguments = pack_primary_split(
            (
                query,
                prefix,
                extend,
                sink,
                output,
                prefix_ptr,
                prefix_ids,
                extend_ptr,
                extend_ids,
            ),
            (
                fx.Int32(tokens),
                fx.Int32(heads),
                fx.Int32(width),
                prefix_rows,
                extend_rows,
                fx.Int32(qo_n),
                fx.Int32(qo_h),
                fx.Int32(kv_stride),
                scale,
            ),
            (partial_o, partial_max, partial_sum),
            fx.Int32(num_splits),
        )
        primary(arguments).launch(
            # Consecutive workgroups reuse one query across its splits.
            grid=(num_splits, head_groups, tokens),
            block=(128 // head_groups, 1, 1),
            stream=stream,
        )

    return launch
