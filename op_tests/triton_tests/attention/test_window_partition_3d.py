# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from itertools import product

import pytest
import torch

from aiter.ops.triton.attention.window_partition_3d import (
    window_partition_3d,
    window_restore_3d,
)


def make_inputs(shape, window, heads, dim, slots, dtype, strided):
    def tensors(prefix, count):
        size = (*prefix, heads, dim)
        if strided:
            return torch.randn(
                (*size[:-1], dim * count), device="cuda", dtype=dtype
            ).chunk(count, -1)
        return tuple(
            torch.randn(size, device="cuda", dtype=dtype) for _ in range(count)
        )

    b, t, _, _ = shape
    q, k, v = tensors(shape, 3)
    if not slots:
        return q, k, v, None, None
    blocks = (t + window[0] - 1) // window[0]
    return (q, k, v, *tensors((b, blocks, slots), 2))


def _reference(q, k, v, global_k, global_v, window, shift):
    b, t, h, w = q.shape[:4]
    wt, wh, ww = window
    st, sh, sw = shift
    sequences = [[], [], []]
    cu_q, cu_k = [0], [0]
    for i, a, y, x in product(
        range(b), range(-st, t, wt), range(-sh, h, wh), range(-sw, w, ww)
    ):
        lo, hi = max(0, a), min(t, a + wt)
        for parts, tensor, extra in zip(
            sequences, (q, k, v), (None, global_k, global_v)
        ):
            tile = tensor[i, lo:hi, max(0, y) : y + wh, max(0, x) : x + ww].flatten(
                0, 2
            )
            if extra is not None:
                groups = extra[i, lo // wt : (hi - 1) // wt + 1].flatten(0, 1)
                tile = torch.cat((tile, groups))
            parts.append(tile)
        cu_q.append(cu_q[-1] + len(sequences[0][-1]))
        cu_k.append(cu_k[-1] + len(sequences[1][-1]))
    return (
        *(torch.cat(s) for s in sequences),
        torch.tensor(cu_q, device="cuda", dtype=torch.int32),
        torch.tensor(cu_k, device="cuda", dtype=torch.int32),
        max(map(len, sequences[0])),
        max(map(len, sequences[1])),
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "shape,window,shift,heads,dim,slots,strided",
    [
        ((1, 1, 1, 1), (5, 16, 16), (2, 8, 8), 1, 7, 0, False),
        ((2, 3, 5, 7), (5, 3, 4), (4, 1, 2), 3, 17, 2, True),
        ((1, 5, 8, 8), (5, 4, 4), (2, 2, 2), 2, 64, 5, False),
        ((2, 9, 7, 9), (3, 5, 4), (0, 2, 1), 4, 32, 0, True),
        ((2, 7, 5, 7), (2, 3, 2), (1, 2, 1), 3, 16, 1, False),
        ((1, 8, 9, 17), (5, 16, 16), (2, 8, 8), 32, 64, 5, True),
        ((1, 37, 24, 40), (5, 16, 16), (0, 0, 0), 32, 64, 5, True),
        ((1, 37, 24, 40), (5, 16, 16), (2, 8, 8), 32, 64, 5, True),
        ((1, 6, 7, 8), (2, 3, 4), (0, 0, 0), 9, 64, 3, False),
    ],
)
def test_window_partition_3d(shape, window, shift, heads, dim, slots, strided, dtype):
    q, k, v, gk, gv = make_inputs(shape, window, heads, dim, slots, dtype, strided)
    actual = window_partition_3d(q, k, v, window, shift, gk, gv)
    expected = _reference(q, k, v, gk, gv, window, shift)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    restored = window_restore_3d(expected[0], shape, window, shift)
    torch.testing.assert_close(restored, q, atol=0, rtol=0)


def test_invalid_window_arguments():
    q, k, v, gk, _ = make_inputs((1, 3, 2, 2), (2, 2, 2), 2, 8, 3, torch.float16, False)
    with pytest.raises(ValueError, match="shift"):
        window_partition_3d(q, k, v, (2, 2, 2), (2, 0, 0))
    with pytest.raises(ValueError, match="together"):
        window_partition_3d(q, k, v, (2, 2, 2), global_k=gk)
    with pytest.raises(ValueError, match="packed"):
        window_restore_3d(q.flatten(0, 3), (1, 3, 3, 3), (2, 2, 2))
