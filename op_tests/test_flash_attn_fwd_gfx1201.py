# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from unittest.mock import patch

import pytest
import torch

from aiter.jit.utils.chip_info import get_gfx_runtime_for_device
from aiter.ops.flash_attn_fwd_gfx1201 import (
    flash_attn_fwd_gfx1201,
    flash_attn_fwd_gfx1201_supported,
)

HEAD_SIZE = 128

pytestmark = pytest.mark.skipif(
    torch.version.hip is None
    or not torch.cuda.is_available()
    or get_gfx_runtime_for_device() != "gfx1201",
    reason="gfx1201 HIP kernel",
)


def _make(b, sq, sk, hq, hkv, layout="bshd", seed=0, k_ramp=0.0):
    """BF16 q [b, sq, hq, 128] and k/v [b, sk, hkv, 128] views in the requested memory layout.

    bshd: contiguous; bhsd: k/v stored [b, h, s, d] and viewed transposed (token stride 128);
    packed: q is a [b * sq, hq, 128] buffer viewed as [b, sq, hq, 128]. k_ramp > 0 scales the
    keys up along the sequence so the row maxima keep rising (exercises the rescale)."""
    g = torch.Generator(device="cuda").manual_seed(seed)

    def rnd(*shape):
        return torch.randn(*shape, generator=g, device="cuda", dtype=torch.float32)

    if layout == "packed":
        q = rnd(b * sq, hq, HEAD_SIZE).view(b, sq, hq, HEAD_SIZE)
    else:
        q = rnd(b, sq, hq, HEAD_SIZE)
    if layout in ("bhsd", "packed"):
        k = rnd(b, hkv, sk, HEAD_SIZE).transpose(1, 2)
        v = rnd(b, hkv, sk, HEAD_SIZE).transpose(1, 2)
    else:
        k = rnd(b, sk, hkv, HEAD_SIZE)
        v = rnd(b, sk, hkv, HEAD_SIZE)
    if k_ramp:
        ramp = 1.0 + k_ramp * torch.arange(sk, device="cuda") / max(sk - 1, 1)
        k = k * ramp.view(1, sk, 1, 1)
    return q.bfloat16(), k.bfloat16(), v.bfloat16()


def _ref(q, k, v, scale, causal):
    """FP32 attention of the BF16 inputs (causal mask aligned to the bottom right)."""
    hq, hkv = q.shape[2], k.shape[2]
    qf = q.float().transpose(1, 2)
    kf = k.float().transpose(1, 2).repeat_interleave(hq // hkv, 1)
    vf = v.float().transpose(1, 2).repeat_interleave(hq // hkv, 1)
    s = torch.matmul(qf, kf.transpose(-1, -2)) * scale
    if causal:
        sq, sk = q.shape[1], k.shape[1]
        row = torch.arange(sq, device="cuda").view(-1, 1)
        col = torch.arange(sk, device="cuda").view(1, -1)
        s = s.masked_fill(col > row + (sk - sq), float("-inf"))
    lse = torch.logsumexp(s, dim=-1)
    out = torch.matmul(torch.softmax(s, dim=-1), vf).transpose(1, 2)
    return out, lse


def _check(q, k, v, causal, scale=None):
    out, lse = flash_attn_fwd_gfx1201(q, k, v, softmax_scale=scale, causal=causal)
    ref_out, ref_lse = _ref(
        q, k, v, HEAD_SIZE**-0.5 if scale is None else scale, causal
    )
    assert out.shape == q.shape and out.dtype == torch.bfloat16
    assert (
        lse.shape == (q.shape[0], q.shape[2], q.shape[1]) and lse.dtype == torch.float32
    )
    assert torch.isfinite(out).all() and torch.isfinite(lse).all()
    # the forward contract of test_mha_dao_ai: BF16 output against the FP32 reference
    torch.testing.assert_close(out, ref_out.bfloat16(), atol=1e-2, rtol=1e-2)
    # P is BF16 (truncated), so the normalizer is off by at most about 2^-8 relative
    torch.testing.assert_close(lse, ref_lse, atol=1e-2, rtol=0)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    "b, sq, sk, hq, hkv",
    [
        (1, 128, 128, 2, 2),  # one full block, full key tiles
        (2, 200, 200, 3, 3),  # partial query block and key tile
        (1, 100, 333, 8, 2),  # GQA 4, seqlen_q < seqlen_k (bottom-right causal)
        (1, 1, 77, 2, 1),  # single query row
        (1, 400, 1000, 4, 4),  # several blocks, partial first causal block
        (1, 3600, 3600, 2, 2),  # 16-row last block (bench c2 sequence length)
    ],
)
def test_shapes(b, sq, sk, hq, hkv, causal):
    q, k, v = _make(b, sq, sk, hq, hkv)
    _check(q, k, v, causal)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("layout", ["bhsd", "packed"])
def test_strided_layouts(layout, causal):
    # the bench_017 layout: q from a [b * s, h, d] buffer, k/v [b, h, s, d] viewed transposed
    q, k, v = _make(2, 333, 333, 4, 4, layout=layout, seed=1)
    _check(q, k, v, causal)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("scale", [0.02, 0.3])
def test_scale_and_rising_max(scale, causal):
    # keys grow along the sequence: the row max rises past the lazy-rescale threshold repeatedly
    q, k, v = _make(1, 300, 1500, 2, 2, seed=2, k_ramp=6.0)
    _check(q, k, v, causal, scale=scale)


def test_short_keys():
    q, k, v = _make(2, 64, 1, 2, 2, seed=3)
    _check(q, k, v, causal=False)
    q, k, v = _make(1, 1, 1, 2, 2, seed=4)
    _check(q, k, v, causal=True)


def test_out_in_place():
    q, k, v = _make(1, 160, 160, 2, 2, seed=5)
    out = torch.empty_like(q)
    res, _ = flash_attn_fwd_gfx1201(q, k, v, out, causal=True)
    assert res.data_ptr() == out.data_ptr()
    ref_out, _ = _ref(q, k, v, HEAD_SIZE**-0.5, True)
    torch.testing.assert_close(out, ref_out.bfloat16(), atol=1e-2, rtol=1e-2)


def test_route(monkeypatch):
    """AITER_FLASH_ATTN_HIP=1 sends supported FA3 forwards to the HIP kernel unchanged."""
    from aiter.ops.triton.attention.mha_v3 import _flash_attn_forward

    q, k, v = _make(2, 300, 300, 4, 2, layout="bhsd", seed=6)
    direct, direct_lse = flash_attn_fwd_gfx1201(q, k, v, causal=True)
    monkeypatch.setenv("AITER_FLASH_ATTN_HIP", "1")
    out, lse = _flash_attn_forward(q, k, v, HEAD_SIZE**-0.5, True)
    assert torch.equal(out, direct) and torch.equal(lse, direct_lse)
    # a window is not supported: the Triton path takes the call
    out_w, _ = _flash_attn_forward(
        q, k, v, HEAD_SIZE**-0.5, False, window_size_left=64, window_size_right=0
    )
    assert out_w.shape == q.shape
    monkeypatch.delenv("AITER_FLASH_ATTN_HIP")
    out_t, lse_t = _flash_attn_forward(q, k, v, HEAD_SIZE**-0.5, True)
    torch.testing.assert_close(out_t, direct, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(lse_t, direct_lse, atol=1e-2, rtol=0)


def _hip_route_ok(q, k, v, out):
    from aiter.ops.triton._triton_kernels.attention.dao_ai.interface_v3 import (
        _hip_fwd_call_ok,
    )

    return _hip_fwd_call_ok(
        q,
        k,
        v,
        out,
        causal=True,
        softmax_scale=HEAD_SIZE**-0.5,
        window_size_left=-1,
        window_size_right=-1,
        softcap=0.0,
        extras_unset=True,
    )


def test_output_layout():
    q, k, v = _make(1, 64, 64, 2, 2)
    padded = q.new_empty((*q.shape[:-1], HEAD_SIZE + 8))
    assert _hip_route_ok(q, k, v, padded[..., :HEAD_SIZE])
    for out in (
        q.new_empty((*q.shape[:-1], HEAD_SIZE + 1))[..., :HEAD_SIZE],
        padded[..., 1 : HEAD_SIZE + 1],
        q.new_empty((*q.shape[:-1], HEAD_SIZE * 2))[..., ::2],
        torch.empty_like(q[:, :-1]),
        torch.empty_like(q, dtype=torch.float16),
    ):
        assert not _hip_route_ok(q, k, v, out)
        with pytest.raises(ValueError, match="out"):
            flash_attn_fwd_gfx1201(q, k, v, out)


@pytest.mark.parametrize("name", ["q", "k", "v", "out"])
@pytest.mark.parametrize("other_gpu", [False, True], ids=["cpu", "other_gpu"])
def test_wrong_device(name, other_gpu):
    if other_gpu and torch.cuda.device_count() < 2:
        pytest.skip("requires a second GPU")
    q, k, v = _make(1, 64, 64, 2, 2)
    tensors = {"q": q, "k": k, "v": v, "out": torch.empty_like(q)}
    device = (
        torch.device("cuda", 1 if q.device.index == 0 else 0) if other_gpu else "cpu"
    )
    tensors[name] = tensors[name].to(device)
    with patch("aiter.ops.flash_attn_fwd_gfx1201._flash_attn_fwd_gfx1201") as launch:
        with pytest.raises(ValueError, match="device"):
            flash_attn_fwd_gfx1201(**tensors)
        launch.assert_not_called()
    if name != "out":
        assert not flash_attn_fwd_gfx1201_supported(
            tensors["q"], tensors["k"], tensors["v"]
        )
    assert not _hip_route_ok(**tensors)


def test_unsupported():
    q, k, v = _make(1, 64, 64, 2, 2, seed=7)
    assert flash_attn_fwd_gfx1201_supported(q, k, v)
    k3 = k[:, :, :1].expand(1, 64, 3, HEAD_SIZE)
    v3 = v[:, :, :1].expand(1, 64, 3, HEAD_SIZE)
    bad = [
        ((q.half(), k.half(), v.half()), {}),  # dtype
        ((q[..., :64], k[..., :64], v[..., :64]), {}),  # head size
        ((q, k[:, :32], v[:, :32]), {"causal": True}),  # causal, seqlen_q > seqlen_k
        ((q, k3, v3), {}),  # heads_q not a multiple of heads_kv
        ((q, k, v), {"softmax_scale": 0.0}),
        ((q, k, v), {"softmax_scale": -0.1}),
        ((q, k, v), {"window_size": (16, 0)}),
        ((q, k, v), {"softcap": 30.0}),
        ((q, k, v), {"dropout_p": 0.1}),
    ]
    for tensors, kw in bad:
        assert not flash_attn_fwd_gfx1201_supported(*tensors, **kw)
    with pytest.raises(ValueError):
        flash_attn_fwd_gfx1201(q.half(), k.half(), v.half())
    with pytest.raises(ValueError):
        flash_attn_fwd_gfx1201(q, k, v, softmax_scale=-1.0)
    # rows must be 16-byte aligned: an odd token stride is rejected
    buf = torch.randn(1, 64, 2, HEAD_SIZE + 1, device="cuda").bfloat16()
    assert not flash_attn_fwd_gfx1201_supported(buf[..., :HEAD_SIZE], k, v)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-q"]))
