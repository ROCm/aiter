# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aiter.ops.triton.fusions.fused_rmsnorm_indexed_gated_residual import (
    fused_rmsnorm_indexed_gated_residual,
)


def reference(
    residual,
    x,
    weight,
    gate,
    indices,
    eps,
    round_intermediate=False,
):
    normed = torch.nn.functional.rms_norm(
        x.float(), (x.shape[-1],), weight.float(), eps
    )
    if round_intermediate:
        normed = normed.to(x.dtype).float()
    gated = gate.index_select(0, indices).float() * normed
    if round_intermediate:
        gated = gated.to(x.dtype).float()
    return (residual.float() + gated).to(residual.dtype)


def make(M, N, G, dtype, device, *, runs=True, seed=0):
    gen = torch.Generator(device=device).manual_seed(seed)
    residual = torch.randn(M, N, generator=gen, device=device, dtype=dtype) * 4
    x = torch.randn(M, N, generator=gen, device=device, dtype=dtype)
    weight = torch.randn(N, generator=gen, device=device, dtype=dtype)
    gate = torch.randn(G, N, generator=gen, device=device, dtype=dtype)
    if runs:
        edges = (
            torch.linspace(0, M, G + 1, dtype=torch.float32, device=device)
            .round()
            .long()
        )
        indices = torch.zeros(M, dtype=torch.int64, device=device)
        for group in range(G):
            indices[edges[group] : edges[group + 1]] = group
    else:
        indices = torch.randint(
            0, G, (M,), generator=gen, device=device, dtype=torch.int64
        )
    return residual, x, weight, gate, indices


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "M,N,G",
    [
        (1, 3840, 1),
        (7, 5376, 3),
        (128, 5376, 9),
        (1024, 1536, 2),
        (333, 320, 4),
        (64, 8192, 6),
    ],
)
@pytest.mark.parametrize("runs,round_intermediate", [(True, True), (False, False)])
def test_matches_norm_gathered_gate_and_residual(
    dtype, M, N, G, runs, round_intermediate
):
    residual, x, weight, gate, indices = make(M, N, G, dtype, "cuda", runs=runs)
    got = fused_rmsnorm_indexed_gated_residual(
        residual,
        x,
        weight,
        gate,
        indices,
        eps=1e-5,
        round_intermediate=round_intermediate,
    )
    want = reference(
        residual,
        x,
        weight,
        gate,
        indices,
        1e-5,
        round_intermediate,
    )

    assert got.shape == residual.shape and got.dtype == residual.dtype
    tolerance = {
        torch.float32: 3e-6,
        torch.float16: 5e-3,
        torch.bfloat16: 4e-2,
    }[dtype]
    torch.testing.assert_close(
        got.float(), want.float(), atol=tolerance, rtol=tolerance
    )


def test_every_index_is_honoured():
    N, G = 512, 6
    residual, x, weight, gate, _ = make(G, N, G, torch.bfloat16, "cuda")
    indices = torch.arange(G, device="cuda", dtype=torch.int64)
    got = fused_rmsnorm_indexed_gated_residual(
        residual, x, weight, gate, indices, round_intermediate=True
    )
    want = reference(residual, x, weight, gate, indices, 1e-5, True)
    torch.testing.assert_close(got.float(), want.float(), atol=4e-2, rtol=4e-2)


def test_out_parameter_and_in_place_update():
    residual, x, weight, gate, indices = make(64, 1024, 3, torch.bfloat16, "cuda")
    want = reference(residual, x, weight, gate, indices, 1e-5, True)

    destination = torch.empty_like(residual)
    got = fused_rmsnorm_indexed_gated_residual(
        residual,
        x,
        weight,
        gate,
        indices,
        out=destination,
        round_intermediate=True,
    )
    assert got.data_ptr() == destination.data_ptr()
    torch.testing.assert_close(got.float(), want.float(), atol=4e-2, rtol=4e-2)

    got = fused_rmsnorm_indexed_gated_residual(
        residual,
        x,
        weight,
        gate,
        indices,
        out=residual,
        round_intermediate=True,
    )
    assert got.data_ptr() == residual.data_ptr()
    torch.testing.assert_close(got.float(), want.float(), atol=4e-2, rtol=4e-2)


def test_strided_rows():
    M, N, G = 96, 640, 4
    residual, x, weight, gate, indices = make(
        M, N, G, torch.bfloat16, "cuda", runs=False
    )
    wide_x = torch.zeros(M, 3 * N, device="cuda", dtype=torch.bfloat16)
    wide_x[:, N : 2 * N] = x
    wide_gate = torch.zeros(G, 2 * N, device="cuda", dtype=torch.bfloat16)
    wide_gate[:, :N] = gate
    wide_out = torch.zeros(M, 2 * N, device="cuda", dtype=torch.bfloat16)

    got = fused_rmsnorm_indexed_gated_residual(
        residual,
        wide_x[:, N : 2 * N],
        weight,
        wide_gate[:, :N],
        indices,
        out=wide_out[:, N:],
    )
    want = reference(residual, x, weight, gate, indices, 1e-5)
    torch.testing.assert_close(got.float(), want.float(), atol=4e-2, rtol=4e-2)
    assert torch.count_nonzero(wide_out[:, :N]) == 0


def test_int32_indices_are_accepted():
    residual, x, weight, gate, indices = make(
        64, 1024, 3, torch.bfloat16, "cuda", runs=False
    )
    got = fused_rmsnorm_indexed_gated_residual(
        residual, x, weight, gate, indices.to(torch.int32)
    )
    want = reference(residual, x, weight, gate, indices, 1e-5)
    torch.testing.assert_close(got.float(), want.float(), atol=4e-2, rtol=4e-2)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_round_intermediate_matches_eager_storage_points(dtype):
    residual, x, weight, gate, indices = make(
        17, 319, 3, dtype, "cuda", runs=False, seed=11
    )
    rounded = reference(residual, x, weight, gate, indices, 1e-5, True)
    unrounded = reference(residual, x, weight, gate, indices, 1e-5, False)
    assert not torch.equal(rounded, unrounded)

    got = fused_rmsnorm_indexed_gated_residual(
        residual,
        x,
        weight,
        gate,
        indices,
        round_intermediate=True,
    )
    tolerance = torch.finfo(dtype).eps
    torch.testing.assert_close(
        got.float(), rounded.float(), atol=tolerance, rtol=tolerance
    )
