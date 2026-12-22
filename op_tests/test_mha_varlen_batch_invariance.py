import itertools
from unittest.mock import Mock

import pytest
import torch

from aiter import flash_attn_varlen_func
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.jit.utils.mha_recipes import get_mha_varlen_prebuild_variants_by_names
from aiter.ops import mha


def test_fixed_d128_recipe():
    name = "mha_varlen_fwd_bf16_nlogits_nbias_mask_lse_ndropout_nskip_nqscale"
    default, fixed = get_mha_varlen_prebuild_variants_by_names(
        [name, name + "_fixed_d128"], "ck"
    )
    assert fixed["md_name"] == name + "_fixed_d128"
    assert "--filter *bf16*" in default["blob_gen_cmd"][0]
    assert (
        "--filter fmha_fwd_d128_bf16_group_b128x128*_nlogits*_nbias*_mask*_lse*"
        in fixed["blob_gen_cmd"][0]
    )


@pytest.mark.skipif(get_gfx_runtime() != "gfx942", reason="gfx942 CK dispatch")
@pytest.mark.parametrize(
    "window,length,kv_length",
    [
        ((-1, -1), 63, 63),
        ((-1, -1), 3584, 3584),
        ((4095, 0), 63, 63),
        ((4095, 0), 3584, 3584),
        ((4095, 0), 64, 16384),
    ],
)
@torch.inference_mode()
def test_varlen_batch_invariance(length, kv_length, window, monkeypatch):
    # Full attention retains ASM; even a short local window must stay on CK.
    full = window == (-1, -1)
    backend = "fmha_v3_varlen_fwd" if full else "mha_varlen_fwd_fixed_d128"
    launch = Mock(wraps=getattr(mha, backend))
    monkeypatch.setattr(mha, backend, launch)

    rng = torch.Generator(device="cuda").manual_seed(355)

    def sample(q_len, kv=None):
        return tuple(
            torch.randn(n, h, 128, device="cuda", dtype=torch.bfloat16, generator=rng)
            for n, h in ((q_len, 32), (kv or q_len, 4), (kv or q_len, 4))
        )

    target = sample(length, kv_length)

    def run(peers, first):
        batch = [target, *peers] if first else [*peers, target]

        def metadata(index):
            lengths = [len(row[index]) for row in batch]
            offsets = torch.tensor(
                list(itertools.accumulate(lengths, initial=0)),
                device="cuda",
                dtype=torch.int32,
            )
            return offsets, max(lengths)

        cu_q, max_q = metadata(0)
        cu_k, max_k = metadata(1)
        q, k, v = map(torch.cat, zip(*batch))
        launch.reset_mock()
        out = flash_attn_varlen_func(
            q,
            k,
            v,
            cu_q,
            cu_k,
            max_q,
            max_k,
            causal=True,
            window_size=window,
            deterministic=True,
        )
        launch.assert_called_once()
        return (out[:length] if first else out[-length:]).view(torch.int16)

    # Cross CK occupancy, ASM tuning and window normalization boundaries.
    if length <= 64:
        peers = [sample(64, max(64, kv_length)) for _ in range(9)]
        cases = [peers[:-1], peers]
    elif full:
        # With the 3584-token target, total packed Q is 16384 or 16385.
        prefix = [sample(4096), sample(4096)]
        cases = [[*prefix, sample(n)] for n in (4608, 4609)]
    else:
        cases = [[sample(127), sample(n)] for n in (4095, 4096, 6144)]
    expected = run([], True)
    # Check the final query against FP32 without materializing a quadratic mask.
    q, k, v = target
    start = 0 if full else max(0, kv_length - window[0] - 1)
    scores = torch.einsum(
        "hgd,thd->hgt", q[-1].float().view(4, 8, 128), k[start:].float()
    )
    prob = (scores * 128**-0.5).softmax(-1)
    ref = torch.einsum("hgt,thd->hgd", prob, v[start:].float()).reshape(32, 128)
    actual = expected[-1].view(torch.bfloat16).float()
    torch.testing.assert_close(actual, ref, atol=0.003, rtol=0.01)
    assert torch.equal(expected, run([], True))
    for peers in cases:
        for first in (True, False):
            assert torch.equal(expected, run(peers, first))
