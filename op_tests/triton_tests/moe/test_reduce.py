import pytest
import torch

from aiter.ops.triton.moe.reduce import reduce_grouped
from aiter.ops.triton.utils._triton.arch_info import get_arch, is_tdm_avail


# (split-k B, rows of x, N, groups, gates per group, live groups)
@pytest.mark.parametrize(
    "B, M, N, groups, K, live",
    [
        (1, 1024, 2048, 128, 8, 0),
        (1, 1024, 2048, 128, 8, 77),
        (1, 1024, 2048, 128, 8, 128),
        (1, 1024, 1901, 128, 8, 77),
        (3, 1 << 18, 4096, 16, 4, 16),
    ],
)
@pytest.mark.parametrize("has_residual", [False, True])
def test_reduce_grouped_valid(B, M, N, groups, K, live, has_residual):
    """EP combine: the residual plus the live gates of each group, past `num_rows` nothing is written."""
    if get_arch() not in ("gfx950", "gfx1250", "gfx1250-strict"):
        pytest.skip("MOE stack not fully implemented on non-CDNA4 arch yet.")
    torch.manual_seed(0)
    indx = torch.randint(0, M, (groups, K), device="cuda").int()
    valid = (torch.rand((groups, K), dtype=torch.float32, device="cuda") < 0.6).int()
    # B * M * N above 2**31 elements: the batch offset needs 64 bits
    x = torch.empty((B, M, N), dtype=torch.bfloat16, device="cuda")
    rows = indx.flatten().long()
    x[:, rows] = torch.randn((B, rows.numel(), N), dtype=torch.bfloat16, device="cuda")
    fill = -7.0
    # The columns past N are a guard: the reduce must not write them.
    padded = torch.full((groups, N + 8), fill, dtype=torch.bfloat16, device="cuda")
    out = padded[:, :N]
    num_rows = torch.tensor([live], dtype=torch.int32, device="cuda")

    residual = None
    if has_residual:
        # Rows with a stride: every second row of a larger tensor.
        residual = torch.randn((2 * groups, N), dtype=torch.bfloat16, device="cuda")[
            ::2
        ]

    reduce_grouped(x, indx, out, residual=residual, indx_valid=valid, num_rows=num_rows)

    # same order as the kernels: gate by gate, split-k inside
    ref = torch.zeros((groups, N), dtype=torch.float32, device="cuda")
    for k in range(K):
        part = x[:, indx[:, k].long()].float().sum(0)
        ref += torch.where(valid[:, k, None].bool(), part, 0.0)
    if has_residual:
        ref += residual.float()
    torch.testing.assert_close(out[:live], ref[:live].to(torch.bfloat16))
    assert bool((padded[:, N:] == fill).all()), "columns past N were written"
    if is_tdm_avail():
        assert bool((out[live:] == fill).all()), "rows past num_rows were written"
