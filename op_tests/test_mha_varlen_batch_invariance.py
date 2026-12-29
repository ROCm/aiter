import itertools
from unittest.mock import Mock

import pytest
import torch

from aiter import flash_attn_varlen_deterministic_supported, flash_attn_varlen_func
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops import mha


@pytest.mark.parametrize("bound,mask", [(-1, "nmask"), (4095, "mask")])
def test_fixed_d128_recipe(bound, mask):
    x = torch.empty(2, 4, 128, dtype=torch.bfloat16)
    cu = torch.tensor([0, 2], dtype=torch.int32)
    args = {
        "max_seqlen_q": 2,
        "max_seqlen_k": 2,
        "min_seqlen_q": 0,
        "dropout_p": 0.0,
        "softmax_scale": 128**-0.5,
        "logits_soft_cap": 0.0,
        "zero_tensors": False,
        "is_causal": False,
        "window_size_left": bound,
        "window_size_right": bound,
        "sink_size": 0,
        "return_softmax_lse": True,
        "return_dropout_randval": False,
    }
    default = mha.cmdGenFunc_mha_varlen_fwd(x, x, x, cu, cu, **args)
    fixed = mha.cmdGenFunc_mha_varlen_fwd(x, x, x, cu, cu, fixed_d128=True, **args)
    name = f"mha_varlen_fwd_bf16_nlogits_nbias_{mask}_lse_ndropout_nskip_nqscale"
    assert default["md_name"] == name
    assert fixed["md_name"] == name + "_fixed_d128"
    assert "--filter *bf16*" in default["blob_gen_cmd"][0]
    assert (
        f"--filter fmha_fwd_d128_bf16_group_b128x128*_nlogits*_nbias*_{mask}*_lse*"
        in fixed["blob_gen_cmd"][0]
    )


def test_varlen_deterministic_probe(monkeypatch):
    monkeypatch.setattr(mha, "_FMHA_ARCH", "gfx942")
    monkeypatch.setattr(mha, "_FLYDSL_AVAILABLE", True)
    monkeypatch.setattr(mha, "ENABLE_CK", False)
    x = torch.empty(1, 4, 128, dtype=torch.bfloat16)
    supported = flash_attn_varlen_deterministic_supported
    assert supported(x, x, x, window_size=(4095, 0))
    assert not supported(x.half(), x.half(), x.half())
    assert not supported(x, x, x, sink_ptr=torch.ones(4))
    assert not supported(x, x, x, window_size=(4095, 0, 1))
    assert not supported(x, x, x, block_table=torch.zeros(1, 1))
    assert not supported(x, x, x, dropout_p=0.1)
    assert not supported(x, x, x.requires_grad_())
    with torch.no_grad():
        monkeypatch.setattr(mha, "_FLYDSL_AVAILABLE", False)
        assert not supported(x, x, x)
        monkeypatch.setattr(mha, "ENABLE_CK", True)
        assert supported(x, x, x, window_size=(4095, 0))


@pytest.mark.skipif(get_gfx_runtime() != "gfx942", reason="gfx942 batch invariance")
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize(
    "window,length,kv_length",
    [
        ((-1, -1), 1, 4609),
        ((-1, -1), 63, 63),
        ((-1, -1), 3584, 3584),
        # Window normalizes to causal. Adding peers would disable Split-KV.
        ((4095, 0), 8, 512),
        # A finite right window can cover all of K but only part of Q.
        pytest.param(
            (127, 64),
            129,
            63,
            marks=pytest.mark.skipif(not mha._FLYDSL_AVAILABLE, reason="FlyDSL mask"),
        ),
        ((4095, 0), 63, 63),
        ((4095, 0), 3584, 3584),
        # Noncausal: a 4096-token peer switches normalized nmask to mask.
        ((4095, 4095), 3584, 3584),
        ((4095, 0), 64, 16384),
        ((4096, 0), 4098, 4098),
        ((-1, -1), 64, 4609),
    ],
)
@torch.inference_mode()
def test_varlen_batch_invariance(length, kv_length, window, causal, monkeypatch):
    # Even a window covering the entire batch must stay on the fixed tile.
    full = window == (-1, -1)
    if not (mha._FLYDSL_AVAILABLE or mha.ENABLE_CK):
        pytest.skip("batch invariance requires FlyDSL or CK")
    if full:
        module, backend = mha, "fmha_v3_varlen_fwd"
    elif mha._FLYDSL_AVAILABLE:
        from aiter.ops.flydsl import fmha_kernels

        module, backend = fmha_kernels, "flydsl_mha_varlen_fwd"
    else:
        module, backend = mha, "mha_varlen_fwd_fixed_d128"
    launch = Mock(wraps=getattr(module, backend))
    monkeypatch.setattr(module, backend, launch)

    rng = torch.Generator(device="cuda").manual_seed(355)

    def sample(q_len, kv=None):
        return tuple(
            torch.randn(n, h, 128, device="cuda", dtype=torch.bfloat16, generator=rng)
            for n, h in ((q_len, 32), (kv or q_len, 4), (kv or q_len, 4))
        )

    target = sample(length, kv_length)

    def run(peers, first, padded=False):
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
        pad_q = pad_k = None
        if padded:
            # The padded route goes through the autograd wrapper. Leave a
            # different gap before the target in Q and KV.
            pad_q, pad_k = cu_q.clone(), cu_k.clone()
            pad_q[-2:] += 3
            pad_k[-2:] += 5
            q = torch.cat((q[:-length], q[:3], q[-length:]))
            k = torch.cat((k[:-kv_length], k[:5], k[-kv_length:]))
            v = torch.cat((v[:-kv_length], v[:5], v[-kv_length:]))
        launch.reset_mock()
        out, lse = flash_attn_varlen_func(
            q,
            k,
            v,
            cu_q,
            cu_k,
            max_q,
            max_k,
            causal=causal,
            window_size=window,
            deterministic=True,
            return_lse=True,
            cu_seqlens_q_padded=pad_q,
            cu_seqlens_k_padded=pad_k,
        )
        launch.assert_called_once()
        if not full and mha._FLYDSL_AVAILABLE:
            assert launch.call_args.kwargs["batch_invariant"]
        rows = slice(0, length) if first else slice(-length, None)
        return out[rows].view(torch.int16), lse[:, rows].view(torch.int32)

    # Cross occupancy, ASM tuning and window normalization boundaries.
    if length == 1:
        # Identical packed Q/K/V, but only [1, 1, 1] takes ASM's
        # max_seqlen_q == 1 shortcut for causal attention.
        peer = sample(2, 64)
        a, b = zip(*(x.chunk(2) for x in peer))
        cases = [[a, b], [peer]]
    elif length <= 64:
        peers = [sample(64, max(64, kv_length)) for _ in range(9)]
        cases = [peers[:-1], peers]
    elif full:
        # With the 3584-token target, total packed Q is 16384 or 16385.
        prefix = [sample(4096), sample(4096)]
        cases = [[*prefix, sample(n)] for n in (4608, 4609)]
    else:
        cases = [[sample(127), sample(n)] for n in (4095, 4096, 6144)]
    expected = run([], True)
    # Check rows around the first evicted key without a quadratic mask.
    q, k, v = target
    rows = {0, length // 2, length - 1}
    edge = window[0] + 1 - (kv_length - length)
    if not full and 0 < edge < length:
        rows.update((edge - 1, edge))
    for row in rows:
        center = kv_length - length + row
        start = 0 if full else max(0, center - window[0])
        right = 0 if causal else window[1]
        end = kv_length if right < 0 else max(0, min(kv_length, center + right + 1))
        scores = torch.einsum(
            "hgd,thd->hgt", q[row].float().view(4, 8, 128), k[start:end].float()
        )
        prob = (scores * 128**-0.5).softmax(-1)
        ref = torch.einsum("hgt,thd->hgd", prob, v[start:end].float()).reshape(32, 128)
        actual = expected[0][row].view(torch.bfloat16).float()
        torch.testing.assert_close(actual, ref, atol=0.003, rtol=0.01)

    def check(result):
        assert torch.equal(expected[0], result[0])
        assert torch.equal(expected[1], result[1])

    check(run([], True))
    if length == 8 and mha._FLYDSL_AVAILABLE:
        check(run([sample(7, 17)], first=False, padded=True))
    for peers in cases:
        for first in (True, False):
            check(run(peers, first))
