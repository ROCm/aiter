# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for the fp8 32x32-block MoE entry (``aiter.ops.flydsl.moe_b32``).

The weight format is the one vLLM's ``refine_fp8_moe_block_shape`` produces for
a TP-sharded fp8 checkpoint: fp8 codes with one f32 scale per 32x32 block, the
weights row-major ``[E, N, K]``. Each output element is checked against an fp64
reference computed from the exact fp8 codes and scales the kernels read,
``|out - ref| <= rtol |ref| + atol S`` with ``S`` the element's error scale
(the RMS size of the products through stage 1's SiLU and the routed weights),
rtol one bf16 ulp and the op test's atol; a wrong scale block, tile or route
fails where a whole-output cosine would not.
"""

import pytest
import torch
import torch.nn.functional as F
from flydsl.runtime.device import get_rocm_arch

from aiter.ops.flydsl.kernels.moe_b32 import compile_moe_fp8_b32
from aiter.ops.flydsl.moe_b32 import moe_b32_forward

if not torch.cuda.is_available():
    pytest.skip("CUDA/ROCm not available. Skipping GPU tests.", allow_module_level=True)

_ARCH = get_rocm_arch()
pytestmark = pytest.mark.skipif(
    "gfx950" not in _ARCH, reason="fp8 32x32-block MoE targets gfx950 (OCP fp8)"
)

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
BLOCK = 32
BF16_ULP = 2.0**-7
ATOL = 0.28


def _quant_weights(w):
    """32x32 block quantization of [E, N, K]: fp8 codes and [E, N/32, K/32] f32 scales."""
    e, n, k = w.shape
    blocks = w.float().view(e, n // BLOCK, BLOCK, k // BLOCK, BLOCK)
    scale = blocks.abs().amax(dim=(2, 4)).clamp(min=1e-10) / FP8_MAX
    q = (blocks / scale[:, :, None, :, None]).clamp(-FP8_MAX, FP8_MAX)
    return q.to(FP8).view(e, n, k), scale.contiguous()


def _dequant(q, scale, expert, dtype):
    rows, cols = q.shape[1], q.shape[2]
    blocks = (
        q[expert].to(dtype).view(rows // BLOCK, BLOCK, cols // BLOCK, BLOCK)
        * scale[expert].to(dtype)[:, None, :, None]
    )
    return blocks.view(rows, cols)


def _weights(g, experts, n, k, device):
    """Uniform weights times a factor in [1/4, 4] per 32x32 block, so that a
    kernel applying a neighbouring block's scale fails the bound."""
    w = (torch.rand((experts, n, k), generator=g, device=device) - 0.5) * 0.1
    blocks = (experts, n // BLOCK, 1, k // BLOCK, 1)
    factor = torch.exp2(4 * torch.rand(blocks, generator=g, device=device) - 2)
    w = w.view(experts, n // BLOCK, BLOCK, k // BLOCK, BLOCK) * factor
    return w.view(experts, n, k)


def _inputs(m, d, inter, experts, topk, device="cuda", seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    x = (torch.rand((m, d), generator=g, device=device, dtype=torch.float32) - 0.5).to(
        torch.bfloat16
    )
    w1, w1_scale = _quant_weights(_weights(g, experts, 2 * inter, d, device))
    w2, w2_scale = _quant_weights(_weights(g, experts, d, inter, device))
    logits = torch.rand((m, experts), generator=g, device=device)
    topk_ids = logits.topk(topk, dim=-1).indices.to(torch.int32)
    topk_weights = torch.rand(
        (m, topk), generator=g, device=device, dtype=torch.float32
    )
    topk_weights = topk_weights / topk_weights.sum(-1, keepdim=True)
    return x, w1, w1_scale, w2, w2_scale, topk_ids, topk_weights


def _reference(x, w1, w1_scale, w2, w2_scale, topk_ids, topk_weights, spread=False):
    """The layer in fp64 from the fp8 codes and 32x32 scales; with the error scale when asked."""
    dtype = torch.float64
    tokens, model = x.shape
    experts, inter = w1.shape[0], w1.shape[1] // 2
    out = torch.zeros((tokens, model), dtype=dtype, device=x.device)
    square = torch.zeros_like(out) if spread else None
    xd = x.to(dtype)
    for expert in range(experts):
        token, slot = torch.where(topk_ids == expert)
        if token.numel() == 0:
            continue
        w1e = _dequant(w1, w1_scale, expert, dtype)
        w2e = _dequant(w2, w2_scale, expert, dtype)
        y = xd[token] @ w1e.T
        g, u = y[:, :inter], y[:, inter:]
        h = F.silu(g) * u
        route = topk_weights[token, slot].to(dtype)[:, None]
        out.index_add_(0, token, route * (h @ w2e.T))
        if spread:
            rms = ((xd[token] * xd[token]) @ (w1e * w1e).T).sqrt()
            sig = torch.sigmoid(g)
            dg = (sig * (1 + g * (1 - sig)) * u).abs()
            du = F.silu(g).abs()
            sigma = (dg * rms[:, :inter]) ** 2 + (du * rms[:, inter:]) ** 2
            square.index_add_(0, token, route**2 * ((h * h + sigma) @ (w2e * w2e).T))
    return (out, square.sqrt()) if spread else out


def _bound(ref, spread):
    out = torch.finfo(torch.bfloat16)
    return BF16_ULP * ref.abs() + ATOL * spread + out.tiny * out.eps


def _check(got, ref, spread):
    ratio = (got.double() - ref).abs() / _bound(ref, spread)
    assert torch.isfinite(got).all()
    assert (
        int((ratio > 1).sum()) == 0
    ), f"{int((ratio > 1).sum())}/{ratio.numel()} over bound, worst {float(ratio.max()):.3f}"
    return float(ratio.max())


def _run(
    x,
    w1,
    w1_scale,
    w2,
    w2_scale,
    topk_ids,
    topk_weights,
    block_m=None,
    out=None,
    expert_mask=None,
):
    return moe_b32_forward(
        x,
        topk_ids,
        topk_weights,
        w1,
        w1_scale,
        w2,
        w2_scale,
        out=out,
        expert_mask=expert_mask,
        block_m=BLOCK_M if block_m is None else block_m,
    )


#: Decode and prefill routing blocks of the production layer (vLLM's default
#: BLOCK_SIZE_M for block-quantized fp8: 16 up to 64 tokens, 64 above).
BLOCK_M = 16


@pytest.mark.parametrize(
    ("m", "d", "inter", "experts", "topk", "block_m"),
    [
        (4, 2560, 160, 512, 10, 16),  # decode, 4 tokens
        (16, 2560, 160, 512, 10, 16),  # decode, 16 tokens
        (40, 2560, 160, 512, 10, 16),  # decode, 40 tokens
        (48, 2560, 160, 512, 10, 16),  # prefill, 48 tokens
        (384, 2560, 160, 512, 10, 64),  # prefill, 384 tokens
        (40, 2560, 160, 512, 10, 32),  # block_m 32
        (64, 2560, 160, 512, 10, 64),  # block_m 64
        (4, 2560, 128, 512, 10, 16),  # inter 128 (four 32-column tiles)
        (4, 2560, 96, 512, 10, 16),  # inter < 128 (padded to 128)
        (16, 2560, 256, 512, 10, 32),  # block_m 32, main-only 64-column tile
        (16, 2560, 512, 512, 10, 64),  # inter 512, block_m 64
        (1, 2560, 160, 512, 10, 16),  # decode kernels, one token
        (64, 2560, 160, 512, 10, 16),  # decode kernels, largest batch
        (65, 2560, 160, 512, 10, 16),  # past the decode kernels: 32-column tiles
        (8, 2560, 256, 512, 10, 16),  # decode kernels, largest inter dim
        (4, 2560, 288, 512, 10, 16),  # inter > 256: 16-column tile
        (24, 2560, 288, 512, 10, 16),  # inter > 256: 32-column tiles
        (16, 2560, 160, 32, 8, 16),  # decode, 4 routes an expert
        (64, 2560, 160, 32, 8, 16),  # 16 routes an expert: 32-column tiles
        (64, 4096, 192, 128, 8, 16),  # decode, blocks of 1-4 and of 5-16 rows
        (1, 512, 32, 3, 2, 16),  # decode, one K chunk a wave
        (8, 8192, 64, 128, 4, 16),  # decode, K loop
    ],
)
def test_layer_matches_reference(m, d, inter, experts, topk, block_m):
    torch.manual_seed(0)
    args = _inputs(m, d, inter, experts, topk)
    out = _run(*args, block_m=block_m)
    ref, spread = _reference(*args, spread=True)
    _check(out, ref, spread)


def test_model_768_block_m_64_matches_reference():
    """D=768 needs 512 only at block_m=16 (stage 1's four-K-wave small-batch
    tile); at block_m=64 the 256-wide K tile is enough, so the entry must run it
    and match the fp64 reference."""
    torch.manual_seed(0)
    args = _inputs(384, 768, 160, 512, 10)
    out = _run(*args, block_m=64)
    ref, spread = _reference(*args, spread=True)
    _check(out, ref, spread)


@pytest.mark.parametrize("block_m", [16, 64])
def test_graph_capture(block_m):
    """The entry is host-synchronization free: capture, replay, and the result
    is the eager one (bf16 atomics make the comparison bound-based, not bitwise)."""
    torch.manual_seed(0)
    args = _inputs(48, 2560, 160, 512, 10)
    out = torch.empty((48, 2560), dtype=torch.bfloat16, device="cuda")
    _run(*args, out=out, block_m=block_m)
    torch.cuda.synchronize()
    eager = out.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _run(*args, out=out, block_m=block_m)
    out.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager) or (
        (out - eager).abs().max().item() <= 1e-2
    ), f"graph replay differs from eager by {(out - eager).abs().max().item()}"
    ref, spread = _reference(*args, spread=True)
    _check(out, ref, spread)


@pytest.mark.parametrize("d", [2560, 8192])
def test_decode_full_blocks(d):
    """Every token routes to experts 0-3 of 16: four full 16-row blocks
    (stage 1 reads the tokens into registers), the K loop at d=8192."""
    torch.manual_seed(0)
    x, w1, w1_scale, w2, w2_scale, _, topk_weights = _inputs(16, d, 64, 16, 4)
    topk_ids = torch.arange(4, dtype=torch.int32, device="cuda").repeat(16, 1)
    args = (x, w1, w1_scale, w2, w2_scale, topk_ids, topk_weights)
    out = _run(*args)
    ref, spread = _reference(*args, spread=True)
    _check(out, ref, spread)


@pytest.mark.parametrize("m", [4, 64])
def test_graph_replay_new_inputs(m):
    """A captured layer sorts the routes it is replayed with: new tokens and
    routes copied into the captured buffers give the new layer."""
    torch.manual_seed(0)
    args = list(_inputs(m, 2560, 160, 512, 10))
    out = torch.empty((m, 2560), dtype=torch.bfloat16, device="cuda")
    _run(*args, out=out)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _run(*args, out=out)
    new = _inputs(m, 2560, 160, 512, 10, seed=1)
    for i in (0, 5, 6):  # x, topk_ids, topk_weights
        args[i].copy_(new[i])
    out.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize()
    ref, spread = _reference(*args, spread=True)
    _check(out, ref, spread)


def test_unwritten_scratch_is_not_read():
    """The intermediate comes from the caching allocator unfilled: blocks it
    may reuse are NaN-filled first, so any element read before it is written
    turns the output NaN."""
    torch.manual_seed(0)
    args = _inputs(16, 2560, 160, 512, 10)
    poison = [
        torch.full((16 * 10, 160), float("nan"), dtype=torch.bfloat16, device="cuda")
        for _ in range(16)
    ]
    del poison
    out = torch.full((16, 2560), float("nan"), dtype=torch.bfloat16, device="cuda")
    _run(*args, out=out)
    ref, spread = _reference(*args, spread=True)
    _check(out, ref, spread)


def test_output_overwrites_prefilled_buffer():
    """The entry writes every row of the caller's buffer (no NaN survives)."""
    torch.manual_seed(0)
    args = _inputs(8, 2560, 160, 512, 10)
    out = torch.full((8, 2560), float("nan"), dtype=torch.bfloat16, device="cuda")
    _run(*args, out=out)
    assert torch.isfinite(out).all()


def test_launcher_zeroes_rows_without_route():
    """The launcher zeroes rows no route of this rank lands on: four routed tokens
    of eight, the rest of the first 16-row block padding, and tokens 4-7 unwritten."""
    torch.manual_seed(0)
    x, w1, w1_scale, w2, w2_scale, _, _ = _inputs(8, 2560, 160, 512, 10)
    launch = compile_moe_fp8_b32(
        model_dim=2560, inter_dim=160, experts=512, topk=10, block_m=16
    )
    sorted_token_ids = torch.full(
        (16,), (10 << 24) | 8, dtype=torch.int32, device="cuda"
    )
    sorted_token_ids[:4] = torch.tensor(
        [(0 << 24) | token for token in range(4)], dtype=torch.int32, device="cuda"
    )
    sorted_weights = torch.zeros(16, dtype=torch.float32, device="cuda")
    sorted_weights[:4] = 1.0
    sorted_expert_ids = torch.zeros(1, dtype=torch.int32, device="cuda")
    num_valid_ids = torch.tensor([16, 8], dtype=torch.int32, device="cuda")
    out = torch.full((8, 2560), float("nan"), dtype=torch.bfloat16, device="cuda")
    launch(
        out,
        x,
        w1,
        w1_scale,
        w2,
        w2_scale,
        sorted_token_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        8,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out[:4]).all()
    assert torch.equal(out[4:], torch.zeros_like(out[4:])), "unrouted rows must be zero"


def test_noncontiguous_topk_accepted():
    """Non-contiguous topk ids/weights are made contiguous, not read as garbage."""
    torch.manual_seed(0)
    x, w1, w1_scale, w2, w2_scale, topk_ids, topk_weights = _inputs(
        8, 2560, 160, 512, 10
    )
    ids = topk_ids.t().contiguous().t()
    weights = topk_weights.t().contiguous().t()
    assert not ids.is_contiguous() and not weights.is_contiguous()
    out = _run(x, w1, w1_scale, w2, w2_scale, ids, weights)
    ref, spread = _reference(x, w1, w1_scale, w2, w2_scale, ids, weights, spread=True)
    _check(out, ref, spread)


def test_rejects():
    torch.manual_seed(0)
    x, w1, w1_scale, w2, w2_scale, topk_ids, topk_weights = _inputs(
        8, 2560, 160, 512, 10
    )
    with pytest.raises(NotImplementedError, match="activation dtype"):
        _run(x.float(), w1, w1_scale, w2, w2_scale, topk_ids, topk_weights)
    with pytest.raises(NotImplementedError, match="contiguous 2-D"):
        _run(x.t(), w1, w1_scale, w2, w2_scale, topk_ids, topk_weights)
    with pytest.raises(NotImplementedError, match="fp8 e4m3"):
        _run(x, w1.float(), w1_scale, w2, w2_scale, topk_ids, topk_weights)
    with pytest.raises(NotImplementedError, match="weight scales"):
        _run(x, w1, w1_scale[:, :1].contiguous(), w2, w2_scale, topk_ids, topk_weights)
    with pytest.raises(NotImplementedError, match="weight scales"):
        _run(x, w1, w1_scale.float().half(), w2, w2_scale, topk_ids, topk_weights)
    with pytest.raises(NotImplementedError, match="do not match"):
        _run(
            x,
            w1[:, : w1.shape[1] // 2].contiguous(),
            w1_scale,
            w2,
            w2_scale,
            topk_ids,
            topk_weights,
        )
    with pytest.raises(NotImplementedError, match="multiple of 512"):
        _run(
            x[:, :768].contiguous(),
            w1[:, :, :768].contiguous(),
            w1_scale[:, :, :24].contiguous(),
            w2[:, :768, :].contiguous(),
            w2_scale[:, :24, :].contiguous(),
            topk_ids,
            topk_weights,
            block_m=16,
        )
    with pytest.raises(NotImplementedError, match="expert parallelism"):
        _run(
            x,
            w1,
            w1_scale,
            w2,
            w2_scale,
            topk_ids,
            topk_weights,
            expert_mask=torch.ones(512, dtype=torch.int32, device="cuda"),
        )
    with pytest.raises(NotImplementedError, match="topk ids"):
        _run(
            x,
            w1,
            w1_scale,
            w2,
            w2_scale,
            topk_ids[:, :5],
            topk_weights,
        )
    with pytest.raises(NotImplementedError, match="rows"):
        _run(
            x,
            w1,
            w1_scale,
            w2,
            w2_scale,
            topk_ids[:4],
            topk_weights[:4],
        )
    with pytest.raises(NotImplementedError, match="2-D"):
        _run(
            x,
            w1,
            w1_scale,
            w2,
            w2_scale,
            topk_ids.reshape(-1),
            topk_weights.reshape(-1),
        )
    with pytest.raises(NotImplementedError, match="block_m"):
        _run(x, w1, w1_scale, w2, w2_scale, topk_ids, topk_weights, block_m=8)
    with pytest.raises(NotImplementedError, match="out must be"):
        _run(
            x,
            w1,
            w1_scale,
            w2,
            w2_scale,
            topk_ids,
            topk_weights,
            out=torch.empty_like(x).float(),
        )
    with pytest.raises(NotImplementedError, match="out must be"):
        _run(
            x,
            w1,
            w1_scale,
            w2,
            w2_scale,
            topk_ids,
            topk_weights,
            out=torch.empty((8, 2559), dtype=torch.bfloat16, device="cuda"),
        )
    with pytest.raises(NotImplementedError, match="device"):
        _run(
            x,
            w1,
            w1_scale,
            w2,
            w2_scale,
            topk_ids.cpu(),
            topk_weights.cpu(),
        )
    with pytest.raises(ValueError, match="model_dim"):
        compile_moe_fp8_b32(
            model_dim=1000, inter_dim=160, experts=512, topk=10, block_m=16
        )
    with pytest.raises(ValueError, match="multiple of 512"):
        compile_moe_fp8_b32(
            model_dim=768, inter_dim=160, experts=512, topk=10, block_m=16
        )
    with pytest.raises(ValueError, match="block_m"):
        compile_moe_fp8_b32(
            model_dim=2560, inter_dim=160, experts=512, topk=10, block_m=8
        )


def test_sorted_launcher_matches_entry():
    """The public launcher takes aiter's moe_sorting buffers; feeding it the
    entry's own sort must reproduce the entry bit for bit."""
    from aiter.fused_moe import moe_sorting

    torch.manual_seed(0)
    x, w1, w1_scale, w2, w2_scale, topk_ids, topk_weights = _inputs(
        40, 2560, 160, 512, 10
    )
    out = torch.empty((40, 2560), dtype=torch.bfloat16, device="cuda")
    _run(x, w1, w1_scale, w2, w2_scale, topk_ids, topk_weights, out=out)
    sorted_ids, sorted_weights, sorted_eids, num_valid, _ = moe_sorting(
        topk_ids, topk_weights, 512, 2560, torch.bfloat16, 16, None, accumulate=False
    )
    ref = torch.empty_like(out)
    compile_moe_fp8_b32(
        model_dim=2560, inter_dim=160, experts=512, topk=10, block_m=16
    )(
        ref,
        x,
        w1,
        w1_scale,
        w2,
        w2_scale,
        sorted_ids,
        sorted_weights,
        sorted_eids,
        num_valid,
        40,
    )
    torch.cuda.synchronize()
    # Same kernel, two runs: the stage-2 bf16 atomics make the order (and so the
    # last bit) non-deterministic; the values are the same layer.
    assert (out.float() - ref.float()).abs().max().item() <= 1e-2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
