# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from functools import cache

import torch


@cache
def _vit_lengths(dim):
    """One length for each tile in the runtime's ViT bands."""
    from .fmha_gfx11 import _VIT_D64, _VIT_D72, _vit_tile

    bands = _VIT_D64 if dim <= 64 else _VIT_D72
    seen = {}
    for batch in (3, 6):
        for n in range(4, bands[-2][0] + 1):
            seen.setdefault(_vit_tile(bands, n, batch), (batch, n))
    return tuple(seen.values())


def _shapes(args):
    # (batch, longest Q, longest K). The ordinary selector picks the tile.
    if "qkv" in args:
        from .fmha_gfx11 import _GFX1151_ROPE_TILES, _ROPE_DTYPES

        for batch, n in ((6, 128), (3, 128), (3, 576), (3, 3073), (64, 512)):
            yield batch, n, n
        rope = _ROPE_DTYPES[args["cos"].dtype]
        if args["num_heads"] == 16 and args["cos"].shape[-1] == 32:
            if rope == "f16":
                for waves in range(8, 17):
                    yield 1, 80 * waves, 80 * waves
            for lo, _, _ in _GFX1151_ROPE_TILES.get(rope, ()):
                yield 1, lo, lo
        return

    _, heads, dim = args["q"].shape
    if args["causal"]:
        yield 3, 128, 128
        if 64 < dim <= 128:
            yield 3, 16, 64
            yield 3, 128, 1024
            yield 3, 512, 4096
            if (heads, args["k"].shape[1], dim) == (8, 2, 128):
                for batch in (1, 4, 8, 24):
                    yield batch, 4, 2048
    elif dim <= 72:
        for batch, n in _vit_lengths(dim):
            yield batch, n, n
        if dim == 64 and heads == 16 and args["arch"] == "gfx1151":
            yield 1, 264, 264
            yield 6, 288, 288
            yield 1, 512, 512
    else:
        yield 3, 128, 128
        if dim == 128:
            yield 3, 4096, 4096
            if args["arch"] == "gfx1100":
                yield 3, 4096, 4097
                yield 64, 4096, 4097


def variants(args):
    """Replay packed lengths together, preserving dtype, row strides and heads.

    Only FakeTensors reach here. Varying total Q alone leaves max_seqlen
    fixed and misses tiles selected by batch, padding or KV length.
    """

    def resize(t, rows):
        return torch.empty_strided(
            (rows, *t.shape[1:]), t.stride(), dtype=t.dtype, device=t.device
        )

    fused = "qkv" in args
    cu = args["cu_seqlens" if fused else "cu_seqlens_q"]
    for batch, nq, nk in _shapes(args):
        table = cu.new_empty(batch + 1)
        # Uniform and heavily padded batches select different idle-block guards.
        for rows in (batch * nq, nq) if batch > 1 else (nq,):
            if fused:
                yield dict(
                    args,
                    **{key: resize(args[key], rows) for key in ("qkv", "cos", "sin")},
                    cu_seqlens=table,
                    max_seqlen=nq,
                    out=None,
                )
            else:
                yield dict(
                    args,
                    q=resize(args["q"], rows),
                    k=resize(args["k"], batch * nk),
                    v=resize(args["v"], batch * nk),
                    cu_seqlens_q=table,
                    cu_seqlens_k=table,
                    max_seqlen_q=nq,
                    max_seqlen_k=nk,
                    out=None,
                    allow_fallback=True,
                )
