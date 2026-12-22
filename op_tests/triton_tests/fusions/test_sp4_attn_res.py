# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""One-device fixtures exercise rank offsets and rounding without a fabric."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from aiter.ops.triton.fusions.sp4_attn_res import sp4_attn_res, sp4_reduce_local
from aiter.ops.triton.utils._triton.arch_info import get_arch

pytestmark = pytest.mark.skipif(get_arch() != "gfx1250", reason="requires gfx1250")
H = 7168


def generate_sp4_inputs(tokens, rank):
    size = ((tokens + 63) // 64) * 16

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device="cuda")

    peers = torch.zeros((4, 7, size, H), dtype=torch.bfloat16, device="cuda")
    valid = min(size, tokens - rank * size)
    peers[rank, 4:, :valid].normal_()
    ex = SimpleNamespace(
        rank=rank,
        handle=SimpleNamespace(barrier=lambda channel: None),
        ptrs=torch.tensor(
            [x.data_ptr() for x in peers], dtype=torch.int64, device="cuda"
        ),
        buf=peers[rank].view(torch.int32).flatten(),
    )
    weights = (rand(H), rand(H) * 0.002, rand(H))
    return rand(size, H), rand(size, 8, H), weights, rand(tokens, H), peers, ex


def _shard(x, size, rank):
    part = x[rank * size : (rank + 1) * size]
    return F.pad(part, (0, 0, 0, size - len(part)))


def _ordered(x, peers, rank):
    size = peers.shape[2]
    a = _shard(x, size, rank)
    b, c, d = peers[rank, 4:]
    cut = (rank + 1) * len(x) * (H // 4) - rank * size * H
    out = ((a + b) + c) + d
    out.flatten()[cut:] = (((b + c) + d) + a).flatten()[cut:]
    return out


def _reference(prefix, bank, weights, depth):
    norm, proj, out_norm = (w.float() for w in weights)
    src = torch.cat((bank[:, :depth], prefix[:, None]), dim=1).float()
    rms = torch.rsqrt(src.square().mean(-1) + 1e-5)
    logits = (src * (norm * proj)).sum(-1) * rms
    mix = (logits.softmax(1).unsqueeze(-1) * src).sum(1)
    out = mix * torch.rsqrt(mix.square().mean(-1, keepdim=True) + 1e-6)
    return (out * out_norm).bfloat16()


@pytest.mark.parametrize(
    "tokens,rank,depth,receive,write",
    [
        (6912, 0, 0, False, 0),
        (6913, 3, 1, False, -1),
        (7809, 2, 3, False, 3),
        (8192, 1, 7, False, 7),
        (8191, 3, 8, False, -1),
        (6912, 0, 2, True, -1),
        (6913, 1, 3, True, -1),
        (6975, 2, 4, True, -1),
        (7169, 3, 5, True, -1),
        (7680, 0, 6, True, -1),
        (8191, 2, 7, True, -1),
        (8192, 3, 8, True, -1),
    ],
)
def test_sp4(tokens, rank, depth, receive, write):
    torch.manual_seed(5321)
    prefix, bank, weights, x, peers, ex = generate_sp4_inputs(tokens, rank)
    size = len(prefix)
    expected_bank = bank.clone()
    if receive:
        update = _ordered(x, peers, rank)
        assert torch.equal(sp4_reduce_local(x, ex), update)
        for step in (1, 2, 3):
            dest = (rank + step) % 4
            assert torch.equal(peers[dest, 7 - step], _shard(x, size, dest))
        peers[:, :4].zero_()
        for step in (1, 2, 3):
            peers[(rank + step) % 4, 7 - step].zero_()
    else:
        update = _shard(x, size, rank) if depth else None
    expected = prefix.clone() if update is None else prefix + update
    ref = _reference(expected, expected_bank, weights, depth)
    if write >= 0:
        expected_bank[:, write] = expected
    out = sp4_attn_res(
        prefix,
        bank,
        *weights,
        depth,
        1e-5,
        1e-6,
        exchange=ex,
        tokens=tokens,
        block_write_idx=write,
        partial=x if receive else None,
        delta=None if receive else update,
    )
    assert out.shape == (tokens, H) and out.data_ptr() == ex.buf.data_ptr()
    assert torch.equal(prefix, expected)
    assert torch.equal(bank, expected_bank)
    if receive:
        for step in (1, 2, 3):
            dest = (rank + step) % 4
            assert torch.equal(peers[dest, 7 - step], _shard(x, size, dest))
    for peer in peers:
        assert torch.equal(peer[rank], peers[rank, rank])
    torch.testing.assert_close(
        peers[rank, rank].float(), ref.float(), rtol=0.02, atol=0.02
    )


def test_invalid_layout_before_exchange():
    prefix, bank, weights, x, _peers, ex = generate_sp4_inputs(6912, 0)
    ex.handle.barrier = lambda channel: pytest.fail("unexpected exchange")
    with pytest.raises(ValueError, match="full partial"):
        sp4_attn_res(
            prefix, bank, *weights, 1, 1e-5, 1e-5, exchange=ex, tokens=len(x), partial=x
        )
    with pytest.raises(ValueError, match="must not alias"):
        sp4_attn_res(
            prefix,
            bank,
            *weights,
            2,
            1e-5,
            1e-5,
            exchange=ex,
            tokens=len(x),
            delta=prefix,
        )
    ex.buf = ex.buf[:-1]
    with pytest.raises(ValueError, match="buffer"):
        sp4_reduce_local(x, ex)
