# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Routing reductions with cached JIT launchers."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from aiter.ops.flydsl.aot_cache import FlyDSLAotCache
from aiter.ops.flydsl.aot_launch import bind_aot
from aiter.ops.flydsl.kernels.tensor_shim import current_stream_arg

from . import common as fxh
from .common import launch_compiled

_SORTED_SUM_AOT_CACHE = FlyDSLAotCache("moe_gfx942_sorted_sum")


@functools.cache
def sorted_sum(TOPK, N, output_padding_bytes=0, parts=1, has_count=False):
    """Sum each token's routed rows of ``A`` into its row of ``B``.

    One workgroup of one wave serves ``N // parts`` columns of one token:
    ``parts`` > 1 spreads a token's columns over the grid's second dimension,
    so its waves wait for their loads side by side instead of in turn. Every
    output element is the same sum in the same order for any ``parts``.

    ``has_count``: the launch takes a device Int32 row count (num_local_tokens)
    after ``B``; tokens at and past it load nothing and get a zero row.
    """
    assert N % 256 == 0
    assert output_padding_bytes in (0, 32, 64, 128)
    assert parts >= 1 and N % parts == 0
    input_row_stride = N + output_padding_bytes // 2
    num_threads = 64 if N % 512 == 0 else 32
    # Columns of one workgroup: whole 128-bit atoms for each of its threads.
    part_cols = N // parts
    assert part_cols % (num_threads * 8) == 0

    def at_first_column(row):
        """``row`` moved to the first column of the workgroup's part."""
        if parts == 1:
            return row
        return row + fx.Int64(fx.block_idx.y * part_cols)

    def sum_token(loc_ids, A, B):
        batch = fx.block_idx.x
        loc_ids += batch * TOPK
        token_locs = [loc_ids[topk] for topk in fx.range_constexpr(TOPK)]
        # Sorting gives -1 to routes merged as repeated expert IDs of a token.
        valid = [loc >= 0 for loc in token_locs]

        copy_bits = 128
        copy_atom = fx.make_copy_atom(fx.UniversalCopy(copy_bits), A.dtype)
        copy_atom_b = fx.make_copy_atom(fx.rocdl.BufferCopy(copy_bits), B.dtype)

        col_tensor = fx.make_view(0, fx.make_layout(part_cols, 1))
        B = fx.make_view(
            at_first_column(B + fx.Int64(batch) * (N)), fx.make_layout(part_cols, 1)
        )
        B = fx.rocdl.make_buffer_tensor(
            B,
            max_size=False,
            num_records_bytes=fx.Int64(part_cols) * (B.dtype.width // 8),
        )

        token_ptrs = [
            at_first_column(
                A + fx.Int64(valid[topk].select(token_locs[topk], 0)) * input_row_stride
            )
            for topk in fx.range_constexpr(TOPK)
        ]

        def load_atom(topk_id, off):
            atom = fxh.atom_tensor(token_ptrs[topk_id], fx.Int32(off), copy_bits)
            frag = fx.make_fragment_like(atom)
            fx.copy(copy_atom, atom, frag)
            return frag

        for dst, col in fxh.all_copy_atoms(
            B, col_tensor, atom_bits=copy_bits, num_threads=num_threads
        ):
            column = col[0].to_py_value()
            frag = [load_atom(topk, column) for topk in fx.range_constexpr(TOPK)]

            vec_sum = valid[0].select(frag[0].load().to(fx.Float32), 0.0)
            for m in fx.range_constexpr(1, TOPK):
                vec_sum += valid[m].select(frag[m].load().to(fx.Float32), 0.0)

            vec_sum = vec_sum.to(dst.dtype)

            frag = fx.make_fragment_like(dst)
            frag.store(vec_sum)
            fx.copy(copy_atom_b, frag, dst)

    def zero_token(B):
        copy_bits = 128
        copy_atom_b = fx.make_copy_atom(fx.rocdl.BufferCopy(copy_bits), B.dtype)
        col_tensor = fx.make_view(0, fx.make_layout(part_cols, 1))
        B = fx.make_view(
            at_first_column(B + fx.Int64(fx.block_idx.x) * (N)),
            fx.make_layout(part_cols, 1),
        )
        B = fx.rocdl.make_buffer_tensor(
            B,
            max_size=False,
            num_records_bytes=fx.Int64(part_cols) * (B.dtype.width // 8),
        )
        for dst, _ in fxh.all_copy_atoms(
            B, col_tensor, atom_bits=copy_bits, num_threads=num_threads
        ):
            frag = fx.make_fragment_like(dst)
            frag.fill(0)
            fx.copy(copy_atom_b, frag, dst)

    if has_count:

        @flyc.kernel(known_block_size=[num_threads, 1, 1])
        def sorted_sum_kernel(
            loc_ids: fx.Pointer, A: fx.Pointer, B: fx.Pointer, count: fx.Pointer
        ):
            num_rows = count[0]
            if fx.Int32(fx.block_idx.x) < num_rows:
                sum_token(loc_ids, A, B)
            if fx.Int32(fx.block_idx.x) >= num_rows:
                zero_token(B)

        @flyc.jit
        def launch(
            loc_ids: fx.Pointer,
            A: fx.Pointer,
            B: fx.Pointer,
            count: fx.Pointer,
            batch_size: fx.Int32,
            stream,
        ):
            assert A.dtype == B.dtype
            sorted_sum_kernel(loc_ids, A, B, count).launch(
                grid=(batch_size, parts, 1), block=(num_threads, 1, 1), stream=stream
            )

    else:

        @flyc.kernel(known_block_size=[num_threads, 1, 1])
        def sorted_sum_kernel(loc_ids: fx.Pointer, A: fx.Pointer, B: fx.Pointer):
            sum_token(loc_ids, A, B)

        @flyc.jit
        def launch(
            loc_ids: fx.Pointer,
            A: fx.Pointer,
            B: fx.Pointer,
            batch_size: fx.Int32,
            stream,
        ):
            assert A.dtype == B.dtype
            sorted_sum_kernel(loc_ids, A, B).launch(
                grid=(batch_size, parts, 1), block=(num_threads, 1, 1), stream=stream
            )

    # The one-part key is the key from before the parts existed, and the key
    # without a count the one from before the count.
    aot_key = (TOPK, N, output_padding_bytes)
    if parts > 1 or has_count:
        aot_key += (parts,)
    if has_count:
        aot_key += ("count",)
    bind_aot(launch, _SORTED_SUM_AOT_CACHE, aot_key)

    def callable(
        loc_ids: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        batch_size: int,
        stream=None,
        launcher=launch_compiled,
        count: torch.Tensor | None = None,
    ):
        if stream is None:
            stream = current_stream_arg()
        if has_count:
            launcher(launch, stream, loc_ids, A, B, count, batch_size)
        else:
            launcher(launch, stream, loc_ids, A, B, batch_size)

    return callable
