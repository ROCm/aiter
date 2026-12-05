"""Persistent paged MQA schedule laid out by XCD (``GroupByXCD``).

``GroupByXCD`` only reorders the persistent CTA table: every entry of the
default table appears exactly once, the next_n rows of one K range sit one XCD
count apart, and the logits do not change.
"""

import pytest
import torch
import triton
from packaging.version import Version

from aiter import dtypes
from aiter.ops.triton.attention.pa_mqa_logits import (
    deepgemm_fp8_paged_mqa_logits,
    deepgemm_fp8_paged_mqa_logits_persistent_schedule,
    enable_jit_gluon_pa_mqa_logits_kernel,
)
from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.device_info import get_num_xcds

ARCHES = ("gfx942", "gfx950")
ROW_ALIGN = 256


@pytest.mark.parametrize("next_n", (1, 2, 6))
@torch.inference_mode()
def test_persistent_schedule_group_by_xcd(next_n: int) -> None:
    if arch_info.get_arch() not in ARCHES:
        pytest.skip(f"PersistentSchedule runs on {ARCHES}")
    if not enable_jit_gluon_pa_mqa_logits_kernel:
        pytest.skip("Requires the Gluon JIT paged MQA kernel")
    if Version(triton.__version__) < Version("3.5.0"):
        pytest.skip("PersistentSchedule requires Triton >= 3.5")

    device = "cuda"
    generator = torch.Generator(device=device).manual_seed(8545)
    heads, hidden_dim, block_size = 32, 128, 64
    # empty, shorter than next_n, one page, chunk boundaries and long rows
    context_lengths = (3000, 257, 64, 3, 0, 1500, 2049, 700)
    batch = len(context_lengths)
    max_model_len = -(-max(context_lengths) // ROW_ALIGN) * ROW_ALIGN
    max_pages = max_model_len // block_size
    num_blocks = batch * max_pages

    q = torch.randn(
        batch,
        next_n,
        heads,
        hidden_dim,
        generator=generator,
        device=device,
        dtype=torch.bfloat16,
    ).to(dtypes.fp8)
    kv = torch.randn(
        num_blocks,
        block_size,
        hidden_dim,
        generator=generator,
        device=device,
        dtype=torch.bfloat16,
    ).to(dtypes.fp8)
    scales = 0.25 + torch.rand(
        num_blocks, block_size, generator=generator, device=device, dtype=torch.float32
    )
    weights = torch.randn(
        batch * next_n, heads, generator=generator, device=device, dtype=torch.float32
    )
    packed = torch.empty(
        num_blocks, block_size * (hidden_dim + 4), dtype=torch.uint8, device=device
    )
    value_bytes = block_size * hidden_dim
    packed[:, :value_bytes] = kv.reshape(num_blocks, -1).view(torch.uint8)
    packed[:, value_bytes:] = scales.view(torch.uint8)
    cache = packed.view(num_blocks, block_size, 1, hidden_dim + 4)
    block_tables = (
        torch.randperm(num_blocks, generator=generator, device=device)
        .view(batch, max_pages)
        .to(torch.int32)
    )
    seq_lens = torch.tensor(context_lengths, dtype=torch.int32, device=device)

    default = deepgemm_fp8_paged_mqa_logits_persistent_schedule(
        batch, next_n, seq_lens, max_model_len
    )
    grouped = deepgemm_fp8_paged_mqa_logits_persistent_schedule(
        batch, next_n, seq_lens, max_model_len, GroupByXCD=True
    )
    assert grouped.shape == default.shape

    # The same entries, each as often as in the default table.
    for got, want in zip(
        torch.unique(grouped, dim=0, return_counts=True),
        torch.unique(default, dim=0, return_counts=True),
    ):
        torch.testing.assert_close(got, want, rtol=0, atol=0)

    if next_n == 1:
        torch.testing.assert_close(grouped, default, rtol=0, atol=0)
    else:
        assert not torch.equal(grouped, default)
        xcds = get_num_xcds()
        slots = grouped.shape[0] // next_n
        full = slots // xcds * xcds
        assert full > 0
        # [group, row of the range, XCD, field]: CTA ids one XCD count apart
        # run on one XCD, and hold the next_n rows of one K range in order.
        by_xcd = grouped[: full * next_n].view(full // xcds, next_n, xcds, 4)
        assert (by_xcd[..., 1:] == by_xcd[:, :1, :, 1:]).all()
        valid = by_xcd[..., 2] > 0
        assert valid.any()
        row_offsets = torch.arange(next_n, dtype=torch.int32, device=device)
        assert (
            (by_xcd[..., 0] - by_xcd[:, :1, :, 0] == row_offsets[None, :, None])
            | ~valid
        ).all()
        # Slots past the last full group keep the default order.
        torch.testing.assert_close(
            grouped[full * next_n :], default[full * next_n :], rtol=0, atol=0
        )

    def run(schedule):
        out = torch.full(
            (batch * next_n, max_model_len),
            float("-inf"),
            device=device,
            dtype=torch.float32,
        )
        deepgemm_fp8_paged_mqa_logits(
            q,
            cache,
            weights,
            out,
            seq_lens,
            block_tables,
            max_model_len,
            KVBlockSize=block_size,
            PersistentSchedule=schedule,
        )
        return out

    torch.testing.assert_close(run(grouped), run(default), rtol=0, atol=0)
