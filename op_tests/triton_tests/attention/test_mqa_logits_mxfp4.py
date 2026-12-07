import pytest
import torch

from aiter.ops.triton.attention.mqa_logits_mxfp4 import (
    mxfp4_mqa_logits,
    mxfp4_paged_mqa_logits,
)
from aiter.ops.triton.utils._triton import arch_info

pytestmark = pytest.mark.skipif(
    arch_info.get_arch() not in ("gfx1250", "gfx1250-strict"), reason="gfx1250 only"
)

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def mxfp4_quant(x: torch.Tensor):
    """[..., D] -> packed e2m1 [..., D / 2] and e8m0 [..., D / 32] (round to nearest)."""
    grid = torch.tensor(_E2M1, device=x.device)
    grid = torch.cat([grid, -grid])
    xb = x.float().reshape(*x.shape[:-1], -1, 32)
    amax = xb.abs().amax(-1, keepdim=True).clamp(min=1e-30)
    e8 = (torch.ceil(torch.log2(amax / 6.0)) + 127).clamp(0, 254)
    nib = (xb / torch.pow(2.0, e8 - 127)).unsqueeze(-1).sub(grid).abs().argmin(-1)
    nib = nib.to(torch.uint8).reshape(x.shape)
    return nib[..., 0::2] | (nib[..., 1::2] << 4), e8.squeeze(-1).to(torch.uint8)


def mxfp4_dequant(packed: torch.Tensor, e8: torch.Tensor):
    grid = torch.tensor(_E2M1, device=packed.device)
    grid = torch.cat([grid, -grid])
    nib = torch.stack([packed & 15, packed >> 4], -1).reshape(*packed.shape[:-1], -1)
    v = grid[nib.long()].reshape(*e8.shape, 32)
    return (v * torch.pow(2.0, e8.float() - 127)[..., None]).reshape(nib.shape)


def calc_diff(x: torch.Tensor, y: torch.Tensor):
    x, y = x.double(), y.double()
    return 1 - 2 * (x * y).sum() / (x * x + y * y).sum()


# fp32 and matrix-core head sums (by the KV bucket), causal tails and packed prompts
@pytest.mark.parametrize(
    "rows,keys,packed",
    [(37, 4096, False), (700, 8192, False), (2048, 19718, False), (3000, 3000, True)],
)
@torch.inference_mode()
def test_mxfp4_mqa_logits(rows, keys, packed):
    g = torch.Generator(device="cuda").manual_seed(rows + keys)
    q4, q4s = mxfp4_quant(torch.randn(rows, 32, 128, device="cuda", generator=g) * 3)
    k4, k4s = mxfp4_quant(torch.randn(keys, 128, device="cuda", generator=g))
    k4s[::7] += 3  # keys whose group scales differ
    weights = torch.randn(rows, 32, device="cuda", generator=g)
    r = torch.arange(rows, device="cuda")
    if packed:
        starts, ends = (r // 1000 * 1000).int(), (r + 1).int()
    else:
        starts, ends = torch.zeros_like(r).int(), (keys - rows + 1 + r).int()
    out = mxfp4_mqa_logits(q4, q4s, k4, k4s, weights, starts, ends)
    s = torch.einsum("mhd,nd->mhn", mxfp4_dequant(q4, q4s), mxfp4_dequant(k4, k4s))
    ref = (s.relu() * weights[:, :, None]).sum(1)
    col = torch.arange(keys, device="cuda")[None, :]
    outside = (col < starts[:, None]) | (col >= ends[:, None])
    ref = ref.masked_fill(outside, float("-inf"))
    assert torch.equal(out == float("-inf"), outside)
    assert calc_diff(out[~outside], ref[~outside]) < 1e-4
    err = (out[~outside] - ref[~outside]).abs().max() / ref[~outside].abs().max()
    assert err < 1e-3, f"max-abs relative error {err:.2e}"


# paged decode over pages a merged cache keeps apart (stride > a page's bytes)
@pytest.mark.parametrize("batch,next_n,ctx", [(1, 1, 100), (2, 4, 1000), (3, 8, 5000)])
@torch.inference_mode()
def test_mxfp4_paged_mqa_logits(batch, next_n, ctx):
    g = torch.Generator(device="cuda").manual_seed(batch * 1000 + ctx)
    bs, max_model_len, stride = 64, 8192, 64 * 68 + 256
    pages = (ctx + bs - 1) // bs
    num_blocks = batch * pages + 3
    k4, k4s = mxfp4_quant(torch.randn(num_blocks, bs, 128, device="cuda", generator=g))
    raw = torch.zeros(num_blocks, stride, dtype=torch.uint8, device="cuda")
    raw[:, : bs * 64] = k4.reshape(num_blocks, -1)
    raw[:, bs * 64 : bs * 68] = k4s.reshape(num_blocks, -1)
    cache = raw.as_strided((num_blocks, bs, 1, 68), (stride, 68, 68, 1))
    perm = torch.randperm(num_blocks, device="cuda", generator=g)
    block_tables = perm[: batch * pages].reshape(batch, pages).int()
    q4, q4s = mxfp4_quant(
        torch.randn(batch, next_n, 32, 128, device="cuda", generator=g)
    )
    weights = torch.randn(batch * next_n, 32, device="cuda", generator=g)
    context_lens = torch.full((batch,), ctx, dtype=torch.int32, device="cuda")
    out = torch.full((batch * next_n, max_model_len), float("nan"), device="cuda")
    mxfp4_paged_mqa_logits(
        q4, q4s, cache, weights, context_lens, block_tables, max_model_len, out=out
    )
    keys = mxfp4_dequant(k4, k4s)[block_tables.long()].reshape(batch, -1, 128)
    s = torch.einsum("bnhd,bkd->bnhk", mxfp4_dequant(q4, q4s), keys).relu()
    ref = (s * weights.view(batch, next_n, 32, 1)).sum(2).reshape(batch * next_n, -1)
    row_ctx = (ctx - next_n + 1 + torch.arange(next_n, device="cuda")).repeat(batch)
    inside = torch.arange(ref.shape[1], device="cuda")[None, :] < row_ctx[:, None]
    got = out[:, : ref.shape[1]]
    assert torch.isnan(got[~inside]).all() and torch.isnan(out[:, ref.shape[1] :]).all()
    err = (got[inside] - ref[inside]).abs().max() / ref[inside].abs().max()
    assert err < 1e-5, f"max-abs relative error {err:.2e}"
