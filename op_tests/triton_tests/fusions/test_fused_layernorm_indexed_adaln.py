# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aiter.ops.triton.fusions.fused_layernorm_indexed_adaln import (
    fused_layernorm_indexed_adaln,
)


def reference(x, shift, scale, indices, eps, round_intermediate=False):
    """What the fused op replaces, with optional eager-style store rounding."""
    normed = torch.nn.functional.layer_norm(x.float(), (x.shape[-1],), eps=eps)
    if round_intermediate:
        normed = normed.to(x.dtype).float()
    modulated = normed * (1.0 + scale.index_select(0, indices).float())
    if shift is None:
        return modulated.to(x.dtype)
    if round_intermediate:
        modulated = modulated.to(x.dtype).float()
    return (modulated + shift.index_select(0, indices).float()).to(x.dtype)


def make(M, N, G, dtype, device, *, runs=True, seed=0):
    """``runs`` mirrors a packed diffusion sequence: consecutive tokens share a
    modulation index. The scattered case is the adversarial one."""
    gen = torch.Generator(device=device).manual_seed(seed)
    # A mean of the size of the spread: a kernel that skipped the centering
    # would be far off.
    x = torch.randn(M, N, generator=gen, device=device, dtype=dtype) + 1.0
    shift = torch.randn(G, N, generator=gen, device=device, dtype=dtype)
    scale = torch.randn(G, N, generator=gen, device=device, dtype=dtype) * 0.1
    if runs:
        edges = (
            torch.linspace(0, M, G + 1, dtype=torch.float32, device=device)
            .round()
            .long()
        )
        indices = torch.zeros(M, dtype=torch.int64, device=device)
        for g in range(G):
            indices[edges[g] : edges[g + 1]] = g
    else:
        indices = torch.randint(
            0, G, (M,), generator=gen, device=device, dtype=torch.int64
        )
    return x, shift, scale, indices


@pytest.mark.parametrize("round_intermediate", [False, True])
@pytest.mark.parametrize("with_shift", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "M,N,G",
    [
        (1, 4096, 2),  # single token, one tile per row
        (1024, 4096, 2),  # Qwen-Image-2.1: hidden 4096, prefix and target rows
        (64, 8192, 6),  # the other one-tile width
        (3, 5376, 2),  # tiled row, fewer rows than BLOCK_M
        (128, 5376, 9),  # tiled row that ends in a partial tile
        (333, 320, 4),  # N below one tile, M not a multiple of BLOCK_M
    ],
)
@pytest.mark.parametrize("runs", [True, False])
def test_matches_norm_then_gathered_affine(
    dtype, M, N, G, runs, with_shift, round_intermediate
):
    dev = "cuda"
    x, shift, scale, indices = make(M, N, G, dtype, dev, runs=runs)
    if not with_shift:
        shift = None
    got = fused_layernorm_indexed_adaln(
        x, shift, scale, indices, eps=1e-5, round_intermediate=round_intermediate
    )
    want = reference(
        x, shift, scale, indices, 1e-5, round_intermediate=round_intermediate
    )

    assert got.shape == x.shape and got.dtype == x.dtype
    if round_intermediate and dtype != torch.float32:
        full_precision = reference(
            x, shift, scale, indices, 1e-5, round_intermediate=False
        )
        assert not torch.equal(
            want, full_precision
        ), "test input does not expose intermediate rounding"
        unrounded = fused_layernorm_indexed_adaln(
            x, shift, scale, indices, eps=1e-5, round_intermediate=False
        )
        assert not torch.equal(
            got, unrounded
        ), "round_intermediate=True did not change the kernel output"
        # Bit for bit except on a rounding boundary of a store, where the result is
        # within a grid step of the stored value (a cancelling shift shrinks the output).
        matching = (got == want).float().mean().item()
        assert matching > 0.99, f"{matching:.4f} of the elements match the eager path"
        stored = reference(x, None, scale, indices, 1e-5, round_intermediate=True)
        bound = (2 * torch.finfo(dtype).eps) * (
            1 + stored.float().abs() + want.float().abs()
        )
        assert ((got.float() - want.float()).abs() <= bound).all()
    else:
        # Without intermediate rounding the kernel keeps the row in fp32 across
        # the norm and affine, so compare against the fp32-intermediate reference.
        tol = {torch.float32: 1e-5, torch.float16: 4e-3, torch.bfloat16: 3e-2}[dtype]
        torch.testing.assert_close(got.float(), want.float(), atol=tol, rtol=tol)


@pytest.mark.parametrize("N", [4096, 5376])
def test_large_mean_keeps_the_variance(N):
    """A mean a thousand times the spread: E[x^2] - E[x]^2 loses the variance in
    fp32, the merged centered moments do not."""
    dev = "cuda"
    x, shift, scale, indices = make(64, N, 3, torch.float32, dev)
    x += 1000.0
    got = fused_layernorm_indexed_adaln(x, shift, scale, indices, eps=1e-5)
    xd = x.double()
    spread = (xd.var(dim=-1, unbiased=False, keepdim=True) + 1e-5).sqrt()
    want = (xd - xd.mean(dim=-1, keepdim=True)) / spread
    want = want * (1.0 + scale.index_select(0, indices).double())
    want = want + shift.index_select(0, indices).double()
    torch.testing.assert_close(got.double(), want, atol=2e-3, rtol=0)


def test_constant_rows_return_the_shift():
    """A row without spread normalises to zero whatever eps is, so the output is
    the shift row alone, or zero without one."""
    dev = "cuda"
    _, shift, scale, indices = make(64, 4096, 3, torch.float32, dev)
    x = torch.full((64, 4096), 3.0, device=dev)
    got = fused_layernorm_indexed_adaln(x, shift, scale, indices, eps=1e-5)
    torch.testing.assert_close(got, shift.index_select(0, indices), atol=0, rtol=0)
    got = fused_layernorm_indexed_adaln(x, None, scale, indices, eps=1e-5)
    torch.testing.assert_close(got, torch.zeros_like(x), atol=0, rtol=0)


def test_eps_is_added_to_the_variance():
    """Rows with a spread far below sqrt(eps): the output scales with the
    spread instead of being normalised to unit variance."""
    dev = "cuda"
    x, shift, scale, indices = make(64, 4096, 3, torch.float32, dev)
    x = (x - 1.0) * 1e-3
    got = fused_layernorm_indexed_adaln(x, shift, scale, indices, eps=1.0)
    want = reference(x, shift, scale, indices, 1.0)
    torch.testing.assert_close(got, want, atol=1e-6, rtol=1e-5)
    assert (got - shift.index_select(0, indices)).abs().max() < 1e-2


def test_uniform_and_scattered_indices_agree():
    """The uniform-index fast path must not change the result: two identical
    table entries, taken uniformly (broadcast) or alternately (gather), at a
    width that puts several rows in a program."""
    dev = "cuda"
    M, N, G = 256, 5376, 6
    x, shift, scale, _ = make(M, N, G, torch.bfloat16, dev)
    shift[5] = shift[2]
    scale[5] = scale[2]

    same = torch.full((M,), 2, dtype=torch.int64, device=dev)
    fast = fused_layernorm_indexed_adaln(x, shift, scale, same, eps=1e-5)

    alternating = torch.where(
        torch.arange(M, device=dev) % 2 == 0,
        torch.full((M,), 2, dtype=torch.int64, device=dev),
        torch.full((M,), 5, dtype=torch.int64, device=dev),
    )
    slow = fused_layernorm_indexed_adaln(x, shift, scale, alternating, eps=1e-5)
    torch.testing.assert_close(fast, slow, atol=0, rtol=0)


def test_every_index_is_honoured():
    """One row per table entry: a kernel that broadcast row 0 would pass a
    uniform test and fail this one."""
    dev = "cuda"
    N, G = 512, 6
    x, shift, scale, _ = make(G, N, G, torch.float32, dev)
    indices = torch.arange(G, device=dev, dtype=torch.int64)
    got = fused_layernorm_indexed_adaln(x, shift, scale, indices, eps=1e-5)
    want = reference(x, shift, scale, indices, 1e-5)
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


def test_out_parameter_is_written_in_place():
    dev = "cuda"
    x, shift, scale, indices = make(64, 1024, 3, torch.bfloat16, dev)
    dst = torch.empty_like(x)
    got = fused_layernorm_indexed_adaln(x, shift, scale, indices, out=dst, eps=1e-5)
    assert got.data_ptr() == dst.data_ptr()
    torch.testing.assert_close(
        dst.float(),
        reference(x, shift, scale, indices, 1e-5).float(),
        atol=3e-2,
        rtol=3e-2,
    )


def test_int32_indices_are_accepted():
    dev = "cuda"
    x, shift, scale, indices = make(64, 1024, 3, torch.bfloat16, dev)
    got = fused_layernorm_indexed_adaln(
        x, shift, scale, indices.to(torch.int32), eps=1e-5
    )
    want = fused_layernorm_indexed_adaln(x, shift, scale, indices, eps=1e-5)
    torch.testing.assert_close(got, want, atol=0, rtol=0)
