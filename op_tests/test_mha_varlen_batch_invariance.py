import itertools
from unittest.mock import Mock

import pytest
import torch

from aiter import flash_attn_varlen_func
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops import mha


@pytest.mark.skipif(get_gfx_runtime() != "gfx942", reason="gfx942 CK dispatch")
@pytest.mark.parametrize("window", [(-1, -1), (4095, 0)])
@pytest.mark.parametrize("length", [63, 3584])
@torch.inference_mode()
def test_varlen_batch_invariance(length, window, monkeypatch):
    # Full attention retains ASM; even a short local window must stay on CK.
    full = window == (-1, -1)
    backend = "fmha_v3_varlen_fwd" if full else "mha_varlen_fwd_fixed_d128"
    launch = Mock(wraps=getattr(mha, backend))
    monkeypatch.setattr(mha, backend, launch)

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
        launch.reset_mock()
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
        launch.assert_called_once()
        return (out[:length] if first else out[-length:]).view(torch.int16)

    # Cross CK occupancy, ASM tuning and window normalization boundaries.
    if length == 63:
        peers = [sample(64) for _ in range(9)]
        cases = [peers[:-1], peers]
    elif full:
        # With the 3584-token target, total packed Q is 16384 or 16385.
        prefix = [sample(4096), sample(4096)]
        cases = [[*prefix, sample(n)] for n in (4608, 4609)]
    else:
        cases = [[sample(127), sample(n)] for n in (4095, 4096, 6144)]
    expected = run([], True)
    assert torch.equal(expected, run([], True))
    for peers in cases:
        for first in (True, False):
            assert torch.equal(expected, run(peers, first))
