import itertools

import pytest
import torch

from aiter import flash_attn_varlen_func
from aiter.jit.utils.chip_info import get_gfx_runtime


@pytest.mark.skipif(get_gfx_runtime() != "gfx942", reason="gfx942 CK dispatch")
@pytest.mark.parametrize("window", [(-1, -1), (4095, 0)])
@pytest.mark.parametrize("length", [63, 3584])
@torch.inference_mode()
def test_varlen_batch_invariance(length, window):
    rng = torch.Generator(device="cuda").manual_seed(355)

    def sample(n):
        return tuple(
            torch.randn(n, h, 128, device="cuda", dtype=torch.bfloat16, generator=rng)
            for h in (32, 4, 4)
        )

    target = sample(length)

    def run(peers, first):
        batch = [target, *peers] if first else [*peers, target]
        lengths = [len(row[0]) for row in batch]
        offsets = torch.tensor(
            list(itertools.accumulate(lengths, initial=0)),
            device="cuda",
            dtype=torch.int32,
        )
        q, k, v = map(torch.cat, zip(*batch))
        out = flash_attn_varlen_func(
            q,
            k,
            v,
            offsets,
            offsets,
            max(lengths),
            max(lengths),
            causal=True,
            window_size=window,
            deterministic=True,
        )
        return (out[:length] if first else out[-length:]).view(torch.int16)

    # Cross CK's 304-CU occupancy threshold or the ASM/CK window boundary.
    if length == 63:
        peers = [sample(64) for _ in range(9)]
        cases = [peers[:-1], peers]
    else:
        cases = [[sample(127), sample(n)] for n in (4095, 4096, 6144)]
    expected = run([], True)
    assert torch.equal(expected, run([], True))
    for peers in cases:
        for first in (True, False):
            assert torch.equal(expected, run(peers, first))
