# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aiter.ops.triton.fusions.fused_rmsnorm_indexed_adaln import (
    fused_layernorm_indexed_adaln,
    fused_layernorm_indexed_adaln_backward,
    fused_rmsnorm_indexed_adaln,
    fused_rmsnorm_indexed_adaln_backward,
)


def reference(x, weight, shift, scale, indices, eps, round_intermediate=False):
    """What the fused op replaces, with optional eager-style store rounding."""
    normed = torch.nn.functional.rms_norm(
        x.float(), (x.shape[-1],), weight.float(), eps
    )
    if round_intermediate:
        normed = normed.to(x.dtype).float()
    modulated = normed * (1.0 + scale.index_select(0, indices).float())
    if round_intermediate:
        modulated = modulated.to(x.dtype).float()
    return (modulated + shift.index_select(0, indices).float()).to(x.dtype)


def make(M, N, G, dtype, device, *, runs=True, seed=0):
    """``runs`` mirrors a packed diffusion sequence: consecutive tokens share a
    modulation index. The scattered case is the adversarial one."""
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(M, N, generator=gen, device=device, dtype=dtype)
    weight = torch.randn(N, generator=gen, device=device, dtype=dtype)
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
    return x, weight, shift, scale, indices


@pytest.mark.parametrize("round_intermediate", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "M,N,G",
    [
        (1, 5376, 3),  # single token
        (7, 5376, 3),  # fewer rows than BLOCK_M
        (128, 5376, 9),  # MiniMax-H3: hidden 5376, 3 modalities x 3 timesteps
        (1024, 1536, 2),
        (333, 320, 4),  # N below one tile, M not a multiple of BLOCK_M
        (64, 8192, 6),  # power-of-two row
    ],
)
@pytest.mark.parametrize("runs", [True, False])
def test_matches_norm_then_gathered_affine(dtype, M, N, G, runs, round_intermediate):
    dev = "cuda"
    x, weight, shift, scale, indices = make(M, N, G, dtype, dev, runs=runs)
    got = fused_rmsnorm_indexed_adaln(
        x,
        weight,
        shift,
        scale,
        indices,
        eps=1e-5,
        round_intermediate=round_intermediate,
    )
    want = reference(
        x, weight, shift, scale, indices, 1e-5, round_intermediate=round_intermediate
    )

    assert got.shape == x.shape and got.dtype == x.dtype
    if round_intermediate and dtype != torch.float32:
        full_precision = reference(
            x, weight, shift, scale, indices, 1e-5, round_intermediate=False
        )
        assert not torch.equal(
            want, full_precision
        ), "test input does not expose intermediate rounding"
        unrounded = fused_rmsnorm_indexed_adaln(
            x, weight, shift, scale, indices, eps=1e-5, round_intermediate=False
        )
        assert not torch.equal(
            got, unrounded
        ), "round_intermediate=True did not change the kernel output"
        tol = 2 * torch.finfo(dtype).eps
    else:
        # Without intermediate rounding the kernel keeps the row in fp32 across
        # the norm and affine, so compare against the fp32-intermediate reference.
        tol = {torch.float32: 2e-6, torch.float16: 4e-3, torch.bfloat16: 3e-2}[dtype]
    torch.testing.assert_close(got.float(), want.float(), atol=tol, rtol=tol)


def test_uniform_and_scattered_indices_agree():
    """The uniform-index fast path must not change the result.

    The kernel asks whether every row in a block shares an index
    (``tl.min(idx) == tl.max(idx)``) and, when they do, broadcasts a single
    modulation row instead of gathering [BLOCK_M, BLOCK_N]. To compare the two
    branches the same modulation has to be reachable both ways, so two table
    entries are made identical: indexing them uniformly takes the broadcast, and
    alternating between them takes the gather, for a result that must be equal
    bit for bit.
    """
    dev = "cuda"
    M, N, G = 256, 5376, 6
    x, weight, shift, scale, _ = make(M, N, G, torch.bfloat16, dev)
    # Entries 2 and 5 now modulate identically, so which one a row picks is
    # invisible in the output but decides which branch its block takes.
    shift[5] = shift[2]
    scale[5] = scale[2]

    same = torch.full((M,), 2, dtype=torch.int64, device=dev)
    fast = fused_rmsnorm_indexed_adaln(x, weight, shift, scale, same, eps=1e-5)

    # Same modulation, but no block is uniform.
    alternating = torch.where(
        torch.arange(M, device=dev) % 2 == 0,
        torch.full((M,), 2, dtype=torch.int64, device=dev),
        torch.full((M,), 5, dtype=torch.int64, device=dev),
    )
    slow = fused_rmsnorm_indexed_adaln(x, weight, shift, scale, alternating, eps=1e-5)
    torch.testing.assert_close(fast, slow, atol=0, rtol=0)

    mixed = torch.arange(M, device=dev, dtype=torch.int64) % G
    got = fused_rmsnorm_indexed_adaln(x, weight, shift, scale, mixed, eps=1e-5)
    want = reference(x, weight, shift, scale, mixed, 1e-5)
    torch.testing.assert_close(got.float(), want.float(), atol=3e-2, rtol=3e-2)


def test_every_index_is_honoured():
    """One row per table entry: a kernel that broadcast row 0 would pass a
    uniform test and fail this one."""
    dev = "cuda"
    N, G = 512, 6
    x, weight, shift, scale, _ = make(G, N, G, torch.float32, dev)
    indices = torch.arange(G, device=dev, dtype=torch.int64)
    got = fused_rmsnorm_indexed_adaln(x, weight, shift, scale, indices, eps=1e-5)
    want = reference(x, weight, shift, scale, indices, 1e-5)
    torch.testing.assert_close(got, want, atol=2e-6, rtol=2e-6)


def test_out_parameter_is_written_in_place():
    dev = "cuda"
    x, weight, shift, scale, indices = make(64, 1024, 3, torch.bfloat16, dev)
    dst = torch.empty_like(x)
    got = fused_rmsnorm_indexed_adaln(
        x, weight, shift, scale, indices, out=dst, eps=1e-5
    )
    assert got.data_ptr() == dst.data_ptr()
    torch.testing.assert_close(
        dst.float(),
        reference(x, weight, shift, scale, indices, 1e-5).float(),
        atol=3e-2,
        rtol=3e-2,
    )


def test_int32_indices_are_accepted():
    dev = "cuda"
    x, weight, shift, scale, indices = make(64, 1024, 3, torch.bfloat16, dev)
    got = fused_rmsnorm_indexed_adaln(
        x, weight, shift, scale, indices.to(torch.int32), eps=1e-5
    )
    want = fused_rmsnorm_indexed_adaln(x, weight, shift, scale, indices, eps=1e-5)
    torch.testing.assert_close(got, want, atol=0, rtol=0)


def layernorm_reference(
    x, weight, shift, scale, indices, eps, round_intermediate=False
):
    """LayerNorm then the gathered affine, in fp32 unless rounding is asked."""
    w = None if weight is None else weight.float()
    normed = torch.nn.functional.layer_norm(x.float(), (x.shape[-1],), w, None, eps)
    if round_intermediate:
        normed = normed.to(x.dtype).float()
    modulated = normed * (1.0 + scale.index_select(0, indices).float())
    if round_intermediate:
        modulated = modulated.to(x.dtype).float()
    return (modulated + shift.index_select(0, indices).float()).to(x.dtype)


def make_per_token(B, S, N, dtype, device, seed=0):
    """Wan-style per-token modulation: shift and scale are [B * S, N] views of
    one [B, S, 6, N] tensor, so their rows have a stride of 6 * N."""
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(B * S, N, generator=gen, device=device, dtype=dtype) * 2 + 0.5
    mod = torch.randn(B, S, 6, N, generator=gen, device=device, dtype=dtype) * 0.1
    shift, scale = (c.squeeze(2).reshape(B * S, N) for c in mod.chunk(6, dim=2)[:2])
    indices = torch.arange(B * S, device=device, dtype=torch.int32)
    return x, shift, scale, indices


# Each case flips at least one switch of the LayerNorm forward: weight,
# round_intermediate, one tile (N <= BLOCK_N) or several tiles (N = 5376, the
# last one partial), runs or scattered indices. One case per dtype at least.
@pytest.mark.parametrize(
    "dtype,M,N,G,runs,weighted,round_intermediate",
    [
        (torch.bfloat16, 256, 3072, 9, True, False, False),  # Wan2.2: no weight
        (torch.bfloat16, 7, 5376, 3, False, True, True),
        (torch.float16, 256, 3072, 9, True, True, True),
        (torch.float16, 64, 5376, 6, True, False, False),
        (torch.float32, 333, 320, 4, False, False, False),
        (torch.bfloat16, 1, 3072, 2, False, False, True),
    ],
)
def test_layernorm_matches_norm_then_gathered_affine(
    dtype, M, N, G, runs, weighted, round_intermediate
):
    dev = "cuda"
    x, weight, shift, scale, indices = make(M, N, G, dtype, dev, runs=runs)
    # An offset mean makes a one-pass E[x^2] - E[x]^2 variance visibly wrong.
    x = x * 2 + 3
    weight = weight if weighted else None
    got = fused_layernorm_indexed_adaln(
        x,
        shift,
        scale,
        indices,
        eps=1e-6,
        weight=weight,
        round_intermediate=round_intermediate,
    )
    want = layernorm_reference(
        x, weight, shift, scale, indices, 1e-6, round_intermediate
    )
    assert got.shape == x.shape and got.dtype == x.dtype
    if round_intermediate:
        # The fp32 statistics of kernel and reference differ in the last bits,
        # so each of the three roundings can go to the other neighbour: one ulp
        # of the normalised value (scaled by 1 + scale), of the product and of
        # the output. Large intermediates can cancel to a small output.
        w = None if weight is None else weight.float()
        normed = torch.nn.functional.layer_norm(x.float(), (N,), w, None, 1e-6).abs()
        one_plus = (1.0 + scale.index_select(0, indices).float()).abs()
        bound = torch.finfo(dtype).eps * (2 * normed * one_plus + want.float().abs())
        err = (got.float() - want.float()).abs()
        assert (err <= bound + 1e-6).all(), f"max excess {(err - bound).max()}"
        # The bound also holds for an output that skips a rounding, so most
        # elements must also match the rounded PyTorch result bit for bit.
        # Skipping one rounding leaves about 85% of them equal.
        unrounded = layernorm_reference(x, weight, shift, scale, indices, 1e-6)
        assert not torch.equal(want, unrounded), "input does not expose rounding"
        hits = (got == want).float().mean().item()
        assert hits >= 0.99, f"only {hits:.2%} of elements equal the rounded result"
    else:
        tol = {torch.float32: 1e-5, torch.float16: 4e-3, torch.bfloat16: 3e-2}[dtype]
        torch.testing.assert_close(got.float(), want.float(), atol=tol, rtol=tol)


def test_layernorm_model_layout():
    """The layout of a Wan2.2 block: per-token shift and scale are strided
    [M, N] views of one [M, 6, N] tensor with ``indices = arange(M)``, x is a
    strided row view, and the output goes to a strided buffer. The buffer is
    filled with NaN, so an unwritten element fails the check."""
    dev = "cuda"
    B, S, N = 2, 40, 3072
    x, shift, scale, indices = make_per_token(B, S, N, torch.bfloat16, dev)
    assert shift.stride(0) == 6 * N
    M = B * S
    wide = torch.empty(M, 2 * N, device=dev, dtype=torch.bfloat16)
    wide[:, N:] = x
    dst = torch.full((M, 2 * N), float("nan"), device=dev, dtype=torch.bfloat16)
    fused_layernorm_indexed_adaln(
        wide[:, N:], shift, scale, indices, eps=1e-6, out=dst[:, :N]
    )
    want = layernorm_reference(x, None, shift, scale, indices.long(), 1e-6)
    torch.testing.assert_close(dst[:, :N].float(), want.float(), atol=3e-2, rtol=3e-2)
    assert dst[:, N:].isnan().all(), "the op wrote outside its output view"


def _autograd_grads(norm, x, weight, shift, scale, indices, eps, dy):
    """dx and the per-row scale gradient from torch autograd, in fp32."""
    xr = x.float().requires_grad_()
    scale_rows = scale.index_select(0, indices).float().requires_grad_()
    w = None if weight is None else weight.float()
    if norm == "layernorm":
        normed = torch.nn.functional.layer_norm(xr, (x.shape[-1],), w, None, eps)
    else:
        normed = torch.nn.functional.rms_norm(xr, (x.shape[-1],), w, eps)
    out = normed * (1 + scale_rows) + shift.index_select(0, indices).float()
    out.backward(dy.float())
    return xr.grad, scale_rows.grad


# Each case flips at least one switch of the backward: LayerNorm or RMSNorm,
# weight, scale gradient, one tile or several tiles. RMSNorm always has a weight.
@pytest.mark.parametrize(
    "dtype,M,N,G,norm,weighted,need_scale_grad",
    [
        (torch.bfloat16, 256, 3072, 9, "layernorm", False, False),
        (torch.float16, 7, 5376, 3, "layernorm", True, True),
        (torch.float32, 256, 3072, 9, "layernorm", False, True),
        (torch.float32, 333, 320, 4, "rmsnorm", True, True),
        (torch.bfloat16, 1, 5376, 2, "rmsnorm", True, False),
    ],
)
def test_backward_matches_autograd(dtype, M, N, G, norm, weighted, need_scale_grad):
    dev = "cuda"
    x, weight, shift, scale, indices = make(M, N, G, dtype, dev, runs=False)
    x = x * 2 + 3
    weight = weight if weighted else None
    gen = torch.Generator(device=dev).manual_seed(1)
    dy = torch.randn(M, N, generator=gen, device=dev, dtype=dtype)
    eps = 1e-6
    if norm == "layernorm":
        dx, dscale = fused_layernorm_indexed_adaln_backward(
            dy,
            x,
            scale,
            indices,
            eps=eps,
            weight=weight,
            need_scale_grad=need_scale_grad,
        )
    else:
        dx, dscale = fused_rmsnorm_indexed_adaln_backward(
            dy, x, weight, scale, indices, eps=eps, need_scale_grad=need_scale_grad
        )
    want_dx, want_dscale = _autograd_grads(
        norm, x, weight, shift, scale, indices, eps, dy
    )
    assert dx.shape == x.shape and dx.dtype == x.dtype
    tol = {torch.float32: 1e-5, torch.float16: 4e-3, torch.bfloat16: 3e-2}[dtype]
    torch.testing.assert_close(dx.float(), want_dx, atol=tol, rtol=tol)
    if need_scale_grad:
        assert dscale.dtype == torch.float32
        torch.testing.assert_close(dscale, want_dscale, atol=1e-4, rtol=1e-4)
    else:
        assert dscale is None


def test_backward_table_gradients():
    """The documented reductions give the shift and scale table gradients."""
    dev = "cuda"
    M, N, G = 96, 1024, 4
    x, _, shift, scale, indices = make(M, N, G, torch.float32, dev)
    gen = torch.Generator(device=dev).manual_seed(2)
    dy = torch.randn(M, N, generator=gen, device=dev, dtype=torch.float32)
    shift_t = shift.clone().requires_grad_()
    scale_t = scale.clone().requires_grad_()
    out = (
        torch.nn.functional.layer_norm(x, (N,), eps=1e-6) * (1 + scale_t[indices])
        + shift_t[indices]
    )
    out.backward(dy)

    _, dscale_rows = fused_layernorm_indexed_adaln_backward(
        dy, x, scale, indices, eps=1e-6, need_scale_grad=True
    )
    zeros = torch.zeros(G, N, device=dev, dtype=torch.float32)
    torch.testing.assert_close(
        zeros.clone().index_add_(0, indices, dy), shift_t.grad, atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        zeros.clone().index_add_(0, indices, dscale_rows),
        scale_t.grad,
        atol=1e-4,
        rtol=1e-4,
    )


def test_backward_per_token_strided_table():
    dev = "cuda"
    B, S, N = 2, 40, 3072
    x, shift, scale, indices = make_per_token(B, S, N, torch.bfloat16, dev)
    gen = torch.Generator(device=dev).manual_seed(3)
    dy = torch.randn(B * S, N, generator=gen, device=dev, dtype=torch.bfloat16)
    dx, _ = fused_layernorm_indexed_adaln_backward(dy, x, scale, indices, eps=1e-6)
    want_dx, _ = _autograd_grads(
        "layernorm", x, None, shift, scale, indices.long(), 1e-6, dy
    )
    torch.testing.assert_close(dx.float(), want_dx, atol=3e-2, rtol=3e-2)
