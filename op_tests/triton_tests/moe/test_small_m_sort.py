import pytest
import torch

from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.triton.moe.small_m_sort import small_m_sort


def generate_small_m_sort_inputs(tokens):
    ids = (
        torch.randn(tokens, 384, device="cuda", dtype=torch.float32)
        .topk(6, dim=-1)
        .indices.int()
    )
    weights = torch.rand(tokens, 6, device="cuda", dtype=torch.float32)
    return ids, weights


def small_m_sort_reference(ids, weights, num_experts, block_size):
    """Stable sort of the in-range routes by expert, each expert padded to a block."""
    tokens, topk = ids.shape
    experts = ids.flatten().long()
    routes = ((experts >= 0) & (experts < num_experts)).nonzero().flatten()
    routes = routes[experts[routes].argsort(stable=True)]
    experts = experts[routes]
    counts = experts.bincount(minlength=num_experts)
    padded = (counts + block_size - 1) // block_size * block_size
    extent = int(padded.sum())
    first = counts.cumsum(0) - counts
    start = padded.cumsum(0) - padded
    positions = (start - first)[experts] + torch.arange(routes.numel(), device="cuda")
    sorted_ids = torch.full(
        (extent,), (topk << 24) | tokens, device="cuda", dtype=torch.int32
    )
    sorted_weights = torch.zeros(extent, device="cuda", dtype=torch.float32)
    sorted_ids[positions] = (((routes % topk) << 24) | (routes // topk)).int()
    sorted_weights[positions] = weights.flatten()[routes]
    expert_ids = torch.arange(
        num_experts, device="cuda", dtype=torch.int32
    ).repeat_interleave(padded // block_size)
    valid = torch.tensor([extent, tokens], device="cuda", dtype=torch.int32)
    return sorted_ids, sorted_weights, expert_ids, valid


@pytest.mark.skipif(get_gfx() != "gfx942", reason="gfx942 sorting specialization")
@pytest.mark.parametrize("tokens", [1, 7, 8, 17, 32, 33, 63, 64])
@pytest.mark.parametrize("block_size", [16, 32])
@pytest.mark.parametrize("padding", [False, True])
def test_small_m_sort_preserves_routes_and_graph_output(tokens, block_size, padding):
    torch.manual_seed(337)
    ids, weights = generate_small_m_sort_inputs(tokens)
    storage = torch.full(
        (tokens * 5120 + 32,), 9.0, device="cuda", dtype=torch.bfloat16
    )
    out = storage[16:-16].view(tokens, 5120)
    small_m_sort(ids, weights, 384, 5120, out.dtype, block_size, output=out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = small_m_sort(
            ids, weights, 384, 5120, out.dtype, block_size, output=out
        )
    ids.copy_(ids.roll(1, dims=1))
    if padding:
        ids[-1].fill_(-1)
    weights.mul_(0.75)
    out.fill_(float("nan"))
    graph.replay()
    expected = small_m_sort_reference(ids, weights, 384, block_size)
    extent = expected[0].numel()
    torch.testing.assert_close(actual[3], expected[3], atol=0, rtol=0)
    torch.testing.assert_close(actual[0][:extent], expected[0], atol=0, rtol=0)
    torch.testing.assert_close(actual[1][:extent], expected[1], atol=0, rtol=0)
    torch.testing.assert_close(
        actual[2][: extent // block_size], expected[2], atol=0, rtol=0
    )
    assert out.count_nonzero() == 0
    assert (storage[:16] == 9).all() and (storage[-16:] == 9).all()


@pytest.mark.skipif(get_gfx() != "gfx942", reason="gfx942 sorting specialization")
@pytest.mark.parametrize("tokens", [1, 17, 64])
@pytest.mark.parametrize("block_size", [16, 32])
@pytest.mark.parametrize("all_invalid", [False, True])
def test_small_m_sort_invalid_routes(tokens, block_size, all_invalid):
    route = [-1, 384, 2147483647, -2, 0, 383]
    if all_invalid:
        route[-2:] = [384, -1]
    ids = torch.tensor(route, device="cuda", dtype=torch.int32).repeat(tokens, 1)
    weights = torch.arange(tokens * 6, device="cuda", dtype=torch.float32).view(
        tokens, 6
    )
    actual = small_m_sort(ids, weights, 384, 5120, torch.bfloat16, block_size)
    padded = ((tokens + block_size - 1) // block_size) * block_size
    extent = 0 if all_invalid else 2 * padded
    expected_counts = torch.tensor([extent, tokens], device="cuda", dtype=torch.int32)
    torch.testing.assert_close(actual[3], expected_counts, atol=0, rtol=0)
    assert actual[4].count_nonzero() == 0
    if all_invalid:
        return
    token_ids = torch.arange(tokens, device="cuda", dtype=torch.int32)
    for group, slot, expert in [(0, 4, 0), (1, 5, 383)]:
        start = group * padded
        torch.testing.assert_close(
            actual[0][start : start + tokens], (slot << 24) | token_ids, atol=0, rtol=0
        )
        torch.testing.assert_close(
            actual[1][start : start + tokens], weights[:, slot], atol=0, rtol=0
        )
        assert (
            actual[0][start + tokens : start + padded] == ((6 << 24) | tokens)
        ).all()
        assert actual[1][start + tokens : start + padded].count_nonzero() == 0
        assert (
            actual[2][start // block_size : (start + padded) // block_size] == expert
        ).all()
