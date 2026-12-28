# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch
import torch.nn.functional as F

from aiter.ops.triton.fusions.fused_indexed_gated_residual_layernorm_adaln import (
    fused_indexed_gated_residual_layernorm_adaln,
)
from aiter.ops.triton.utils.config_utils import load_config_json, resolve_config_dir


def _has_config():
    directory = resolve_config_dir(
        "fusions", "FUSED_INDEXED_GATED_RESIDUAL_LAYERNORM_ADALN"
    )
    return load_config_json(f"{directory}/DEFAULT.json", required=False) is not None


_requires_config = pytest.mark.skipif(
    not _has_config(), reason="Missing gated residual normalization config"
)


def reference(
    residual,
    x,
    gate,
    shift,
    scale,
    indices,
    eps=1e-6,
    weight=None,
    bias=None,
    round_intermediate=False,
    rms_norm=False,
):
    """The unfused expression, with h rounded to the residual dtype as it is when
    stored between the two steps."""
    gated = x.float()
    if gate is not None:
        gated = gate.index_select(0, indices).float() * gated
        if round_intermediate:
            gated = gated.to(residual.dtype).float()
    h = (residual.float() + gated).to(residual.dtype)
    if rms_norm:
        normed = F.rms_norm(
            h.float(), (h.shape[1],), None if weight is None else weight.float(), eps
        )
    else:
        normed = F.layer_norm(
            h.float(),
            (h.shape[1],),
            None if weight is None else weight.float(),
            None if bias is None else bias.float(),
            eps,
        )
    out = (
        normed * (1 + scale.index_select(0, indices).float())
        + shift.index_select(0, indices).float()
    )
    return out.to(residual.dtype), h


def make(M, N, G, dtype, device, *, runs=True, seed=0):
    """``runs`` mirrors a packed diffusion sequence: consecutive tokens share a
    table index. The scattered case is the adversarial one."""
    gen = torch.Generator(device=device).manual_seed(seed)
    # An offset mean checks that the statistics do not lose precision to it.
    residual = torch.randn(M, N, generator=gen, device=device, dtype=dtype) * 4 + 3
    x = torch.randn(M, N, generator=gen, device=device, dtype=dtype)
    gate, shift, scale = (
        torch.randn(G, N, generator=gen, device=device, dtype=dtype) for _ in range(3)
    )
    if runs:
        edges = (
            torch.linspace(0, M, G + 1, device=device, dtype=torch.float32)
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
    return residual, x, gate, shift, scale, indices


def affine(N, dtype, device, seed=1):
    gen = torch.Generator(device=device).manual_seed(seed)
    weight = 1 + 0.1 * torch.randn(N, generator=gen, device=device, dtype=dtype)
    bias = 0.1 * torch.randn(N, generator=gen, device=device, dtype=dtype)
    return weight, bias


def check(got, want):
    out, h = got
    want_out, want_h = want
    # h is rounded once to the residual dtype in both.
    torch.testing.assert_close(h, want_h, atol=0, rtol=0)
    # out differs by the summation order of the statistics and one rounding.
    torch.testing.assert_close(out.float(), want_out.float(), atol=3e-2, rtol=2e-2)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "M,N,G",
    [
        (1, 5120, 3),  # single token
        (7, 3072, 3),  # fewer rows than BLOCK_M
        (256, 5120, 2),  # Wan 14B hidden size
        (256, 1536, 2),  # Wan 1.3B, SD3.5
        (128, 3072, 9),  # Flux, Qwen-Image
        (333, 320, 4),  # N not a multiple of BLOCK_N, M not a multiple of BLOCK_M
        (64, 8192, 6),  # power-of-two row wider than a tile
        (32, 12000, 3),  # several tiles and a partial one
        (5, 3, 2),  # row narrower than one tile
    ],
)
@pytest.mark.parametrize("runs", [True, False])
@_requires_config
def test_matches_unfused(M, N, G, runs, dtype):
    dev = "cuda"
    residual, x, gate, shift, scale, indices = make(M, N, G, dtype, dev, runs=runs)
    # round_intermediate makes h exactly reproducible; without it, h may differ
    # from the eager expression by one rounding of the product.
    got = fused_indexed_gated_residual_layernorm_adaln(
        residual, x, gate, shift, scale, indices, round_intermediate=True
    )
    check(
        got,
        reference(residual, x, gate, shift, scale, indices, round_intermediate=True),
    )


@pytest.mark.parametrize(
    "M,N",
    [
        (252, 1024),  # below the small-M bucket
        (253, 513),  # first width after the narrowest bucket
        (256, 1024),
        (256, 1025),
        (257, 2048),  # width-only fallback
        (256, 3071),
        (256, 3072),
        (256, 3073),
        (256, 4095),
        (256, 4096),
        (4096, 2047),  # narrower row
        (4095, 2048),  # short sequence
        (4096, 2048),  # first row count in the tuned bucket
        (16384, 2048),  # last row count in the tuned bucket
        (16385, 2048),  # width-only fallback
        (4096, 2049),  # next width bucket
    ],
)
@_requires_config
def test_row_count_boundaries(M, N):
    args = make(M, N, 9, torch.bfloat16, "cuda")
    got = fused_indexed_gated_residual_layernorm_adaln(*args, round_intermediate=True)
    check(got, reference(*args, round_intermediate=True))


@pytest.mark.parametrize("has_weight", [False, True])
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("N", [1536, 5120, 12000])
@_requires_config
def test_layernorm_affine(N, has_weight, has_bias):
    dev = "cuda"
    residual, x, gate, shift, scale, indices = make(96, N, 3, torch.bfloat16, dev)
    weight, bias = affine(N, torch.bfloat16, dev)
    weight = weight if has_weight else None
    bias = bias if has_bias else None
    got = fused_indexed_gated_residual_layernorm_adaln(
        residual,
        x,
        gate,
        shift,
        scale,
        indices,
        eps=1e-5,
        weight=weight,
        bias=bias,
        round_intermediate=True,
    )
    check(
        got,
        reference(
            residual,
            x,
            gate,
            shift,
            scale,
            indices,
            1e-5,
            weight,
            bias,
            round_intermediate=True,
        ),
    )


@pytest.mark.parametrize("N", [1536, 12000])
@_requires_config
def test_without_gate(N):
    """gate=None is a plain residual add, as in a block without a gate."""
    dev = "cuda"
    residual, x, _, shift, scale, indices = make(64, N, 3, torch.bfloat16, dev)
    got = fused_indexed_gated_residual_layernorm_adaln(
        residual, x, None, shift, scale, indices
    )
    check(got, reference(residual, x, None, shift, scale, indices))
    torch.testing.assert_close(got[1], residual + x, atol=0, rtol=0)


@_requires_config
@pytest.mark.parametrize("N", [1536, 12000])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fp32_product_by_default(N, dtype):
    """Without round_intermediate the product stays in fp32, so h is within one
    rounding of the eager value."""
    dev = "cuda"
    residual, x, gate, shift, scale, indices = make(32, N, 3, dtype, dev)
    out, h = fused_indexed_gated_residual_layernorm_adaln(
        residual, x, gate, shift, scale, indices
    )
    want_out, want_h = reference(residual, x, gate, shift, scale, indices)
    torch.testing.assert_close(out.float(), want_out.float(), atol=3e-2, rtol=2e-2)
    # The kernel may contract the product and the add into an fma.
    torch.testing.assert_close(h.float(), want_h.float(), atol=1.6e-2, rtol=1.6e-2)


@_requires_config
def test_every_index_is_honoured():
    """One row per table entry: a kernel that broadcast row 0 would pass a
    uniform test and fail this one."""
    dev = "cuda"
    N, G = 1536, 6
    residual, x, gate, shift, scale, _ = make(G, N, G, torch.bfloat16, dev)
    indices = torch.arange(G, device=dev, dtype=torch.int32)
    got = fused_indexed_gated_residual_layernorm_adaln(
        residual, x, gate, shift, scale, indices, round_intermediate=True
    )
    check(
        got,
        reference(residual, x, gate, shift, scale, indices, round_intermediate=True),
    )


@_requires_config
def test_per_frame_table():
    """A per-frame modulation [B, F, 1, N] flattened to [B * F, N], each token
    indexing the row of its frame."""
    dev = "cuda"
    B, F_, T, N = 2, 5, 48, 1536
    M = B * F_ * T
    residual, x, _, _, _, _ = make(M, N, 1, torch.bfloat16, dev)
    gen = torch.Generator(device=dev).manual_seed(3)
    gate, shift, scale = (
        torch.randn(B, F_, 1, N, generator=gen, device=dev, dtype=torch.bfloat16)
        for _ in range(3)
    )
    frame = torch.arange(B * F_, device=dev).repeat_interleave(T)
    got = fused_indexed_gated_residual_layernorm_adaln(
        residual,
        x,
        gate.reshape(B * F_, N),
        shift.reshape(B * F_, N),
        scale.reshape(B * F_, N),
        frame,
        round_intermediate=True,
    )
    # The eager broadcast over [B, F, T, N].
    r4, x4 = residual.view(B, F_, T, N), x.view(B, F_, T, N)
    h = r4 + gate * x4
    out = F.layer_norm(h.float(), (N,), eps=1e-6) * (1 + scale.float()) + shift.float()
    check(got, (out.to(torch.bfloat16).view(M, N), h.view(M, N)))


@_requires_config
def test_out_parameters_and_in_place_update():
    dev = "cuda"
    residual, x, gate, shift, scale, indices = make(64, 3072, 3, torch.bfloat16, dev)
    want = reference(residual, x, gate, shift, scale, indices, round_intermediate=True)
    out, h = torch.empty_like(residual), torch.empty_like(residual)
    fused_indexed_gated_residual_layernorm_adaln(
        residual,
        x,
        gate,
        shift,
        scale,
        indices,
        out=out,
        h_out=h,
        round_intermediate=True,
    )
    check((out, h), want)

    got = fused_indexed_gated_residual_layernorm_adaln(
        residual,
        x,
        gate,
        shift,
        scale,
        indices,
        h_out=residual,
        round_intermediate=True,
    )
    check((got[0], residual), want)


@_requires_config
def test_strided_rows():
    """Rows may be views into wider buffers, e.g. one chunk of a fused projection."""
    dev = "cuda"
    M, N, G = 96, 640, 4
    residual, x, gate, shift, scale, indices = make(
        M, N, G, torch.bfloat16, dev, runs=False
    )
    want = reference(residual, x, gate, shift, scale, indices, round_intermediate=True)
    x_wide = torch.zeros(M, 3 * N, device=dev, dtype=torch.bfloat16)
    x_wide[:, N : 2 * N] = x
    # Modulation tables are often chunks of one [G, 6 * N] projection.
    table = torch.zeros(G, 6 * N, device=dev, dtype=torch.bfloat16)
    table[:, :N], table[:, 2 * N : 3 * N], table[:, 4 * N : 5 * N] = gate, shift, scale
    out_wide = torch.zeros(M, 2 * N, device=dev, dtype=torch.bfloat16)
    h_wide = torch.zeros(M, 2 * N, device=dev, dtype=torch.bfloat16)
    got = fused_indexed_gated_residual_layernorm_adaln(
        residual,
        x_wide[:, N : 2 * N],
        table[:, :N],
        table[:, 2 * N : 3 * N],
        table[:, 4 * N : 5 * N],
        indices,
        out=out_wide[:, N:],
        h_out=h_wide[:, :N],
        round_intermediate=True,
    )
    check(got, want)
    torch.testing.assert_close(out_wide[:, :N], torch.zeros_like(want[0]))
    torch.testing.assert_close(h_wide[:, N:], torch.zeros_like(want[1]))


@pytest.mark.parametrize("round_intermediate", [False, True])
@pytest.mark.parametrize("runs", [False, True])
@pytest.mark.parametrize("N", [5376, 8192, 12000])
@_requires_config
def test_gated_rmsnorm(N, runs, round_intermediate):
    """MiniMax-H3 and a multi-tile row. The six tables share a projection."""
    M, G = 65, 9
    dtype = torch.bfloat16
    residual, x, _, _, _, indices = make(M, N, G, dtype, "cuda", runs=runs)
    table = torch.randn(G, 6 * N, dtype=dtype, device="cuda")
    _, _, gate, shift, scale, _ = table.chunk(6, dim=-1)
    weight, _ = affine(N, dtype, "cuda")
    args = (residual, x, gate, shift, scale, indices)
    kwargs = {
        "rms_norm": True,
        "round_intermediate": round_intermediate,
        "weight": weight,
        "eps": 1e-5,
    }
    want = reference(*args, **kwargs)
    got = fused_indexed_gated_residual_layernorm_adaln(*args, h_out=residual, **kwargs)
    check(got, want)


@_requires_config
def test_rmsnorm_without_gate_or_weight():
    args = make(17, 3073, 3, torch.bfloat16, "cuda")
    residual, x, _, shift, scale, indices = args
    x[0].zero_()
    residual[0].zero_()
    args = (residual, x, None, shift, scale, indices.int())
    got = fused_indexed_gated_residual_layernorm_adaln(*args, rms_norm=True)
    check(got, reference(*args, rms_norm=True))


def make_layer_scale(M, N, dtype, device):
    residual = torch.randn(M, N, dtype=torch.float32, device=device)
    x = torch.randn(M, N, dtype=dtype, device=device)
    gate = torch.randn(N, dtype=torch.float32, device=device)
    weight = torch.randn(N, dtype=torch.float32, device=device)
    return residual, x, gate, weight


def layer_scale_reference(residual, x, gate, weight, *, rms_norm, out_dtype=None):
    h = residual + x * gate
    norm = F.rms_norm if rms_norm else F.layer_norm
    out = norm(h, (h.shape[1],), weight, eps=1e-5)
    return out.to(out_dtype) if out_dtype is not None else out, h


@pytest.mark.parametrize(
    "M,N,dtype,rms_norm",
    [
        (17, 2048, torch.float16, True),
        (4096, 2048, torch.float16, True),
        (4096, 2048, torch.bfloat16, True),
        (4096, 2048, torch.float32, True),
        (4096, 2048, torch.float16, False),
        (8193, 2048, torch.float16, True),  # Odd tail on gfx1151, long rows on gfx1201.
        (17, 383, torch.bfloat16, False),
        (17, 12000, torch.float16, True),
    ],
)
@_requires_config
def test_layer_scale(M, N, dtype, rms_norm):
    """H3 VAE, partial tiles with LayerNorm, and a row that spans several tiles."""
    residual, x, gate, weight = make_layer_scale(M, N, dtype, "cuda")
    want = layer_scale_reference(residual, x, gate, weight, rms_norm=rms_norm)
    got = fused_indexed_gated_residual_layernorm_adaln(
        residual, x, gate, weight=weight, eps=1e-5, rms_norm=rms_norm, h_out=residual
    )
    torch.testing.assert_close(got, want, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize(
    "M,N,out_dtype,rms_norm",
    [(8193, 2048, torch.float16, True), (17, 12000, torch.bfloat16, False)],
)
@_requires_config
def test_layer_scale_narrow_output(M, N, out_dtype, rms_norm):
    residual, x, gate, weight = make_layer_scale(M, N, torch.float16, "cuda")
    want, h = layer_scale_reference(
        residual, x, gate, weight, rms_norm=rms_norm, out_dtype=out_dtype
    )
    out, updated = fused_indexed_gated_residual_layernorm_adaln(
        residual,
        x,
        gate,
        weight=weight,
        eps=1e-5,
        rms_norm=rms_norm,
        out_dtype=out_dtype,
        h_out=residual,
    )
    torch.testing.assert_close(out, want)
    torch.testing.assert_close(updated, h, atol=2e-5, rtol=2e-5)


@_requires_config
def test_indexed_narrow_output_buffers():
    args = make(17, 383, 3, torch.float32, "cuda")
    want, h = reference(*args, round_intermediate=True)
    # Adjacent buffers share storage. Only the second one uses four bytes per element.
    storage = torch.empty(17 * 384 * 3, device="cuda", dtype=torch.float16)
    out = storage[: 17 * 384].view(17, 384)[:, :383]
    h_out = storage[17 * 384 :].view(torch.float32).view(17, 384)[:, :383]
    fused_indexed_gated_residual_layernorm_adaln(
        *args, out=out, h_out=h_out, out_dtype=torch.float16, round_intermediate=True
    )
    torch.testing.assert_close(out, want.half())
    torch.testing.assert_close(h_out, h, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("rms_norm", [False, True])
@_requires_config
def test_indexed_fp32_residual(rms_norm):
    residual, _, gate, shift, scale, indices = make(17, 2048, 3, torch.float32, "cuda")
    x = torch.randn(17, 2048, dtype=torch.bfloat16, device="cuda")
    args = (residual, x, gate, shift, scale, indices)
    got = fused_indexed_gated_residual_layernorm_adaln(
        *args, rms_norm=rms_norm, round_intermediate=True
    )
    want = reference(*args, rms_norm=rms_norm, round_intermediate=True)
    torch.testing.assert_close(got, want, atol=2e-5, rtol=2e-5)
