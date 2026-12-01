from types import SimpleNamespace

import pytest
import torch

from aiter.ops.triton.utils.unified_attention_utils import (
    _get_unified_attention_config_cached,
    _load,
    _unified_attention_config_filename,
    get_unified_attention_config,
)


@pytest.mark.parametrize(
    "arch,backend", [("gfx942", "triton"), ("gfx950", "triton"), ("gfx942", "gluon")]
)
@pytest.mark.parametrize("profile", ["", "gemma4_muse"])
def test_unified_attention_profile(monkeypatch, arch, backend, profile):
    monkeypatch.setenv("AITER_UNIFIED_ATTENTION_PROFILE", profile)
    expected = (
        "GEMMA4_MUSE.json"
        if (profile, arch, backend) == ("gemma4_muse", "gfx942", "triton")
        else "DEFAULT.json"
    )
    assert _unified_attention_config_filename(arch, backend) == expected


def test_unknown_unified_attention_profile(monkeypatch):
    monkeypatch.setenv("AITER_UNIFIED_ATTENTION_PROFILE", "unknown")
    with pytest.raises(ValueError, match="must be empty or gemma4_muse"):
        _unified_attention_config_filename("gfx942", "triton")


@pytest.fixture
def profile_params(monkeypatch):
    monkeypatch.setenv("AITER_UNIFIED_ATTENTION_PROFILE", "gemma4_muse")
    _get_unified_attention_config_cached.cache_clear()
    yield SimpleNamespace(
        head_size=64,
        head_size_v=64,
        max_seqlen_q=2048,
        max_seqlen_k=6144,
        sliding_window=0,
        shuffled_kv_cache=False,
        q_dtype=torch.bfloat16,
        kv_cache_dtype=torch.bfloat16,
        block_size=16,
        num_sms=304,
        num_2d_prgms=256,
        num_queries_per_kv=8,
    )
    _get_unified_attention_config_cached.cache_clear()


def test_shuffled_prefill_profile(profile_params):
    plain = get_unified_attention_config("attn_2d", profile_params, arch="gfx942")
    assert plain["SPLIT_UNMASKED_LOOP"]
    profile_params.shuffled_kv_cache = True
    shuffled = get_unified_attention_config("attn_2d", profile_params, arch="gfx942")
    assert not shuffled.get("SPLIT_UNMASKED_LOOP", False)
    assert shuffled == {k: v for k, v in plain.items() if k != "SPLIT_UNMASKED_LOOP"}


@pytest.mark.parametrize("op", ["attn_2d", "attn_3d", "reduce", "kv_split"])
def test_profile_preserves_default_rows(monkeypatch, op):
    monkeypatch.setenv("AITER_UNIFIED_ATTENTION_PROFILE", "")
    baseline, _, _ = _load(op, "triton", "gfx942")
    monkeypatch.setenv("AITER_UNIFIED_ATTENTION_PROFILE", "gemma4_muse")
    profile, _, _ = _load(op, "triton", "gfx942")
    assert baseline.items() <= profile.items()


@pytest.mark.parametrize("window", [0, 128])
@pytest.mark.parametrize("shuffled", [False, True])
def test_fp8_prefill_keeps_default_selection(
    monkeypatch, profile_params, window, shuffled
):
    # Use the public lookup, so schema precedence and tile derivation are covered.
    from aiter.ops.triton.utils.types import e4m3_dtype

    profile_params.head_size = profile_params.head_size_v = 128
    profile_params.q_dtype = profile_params.kv_cache_dtype = e4m3_dtype
    profile_params.sliding_window = window
    profile_params.shuffled_kv_cache = shuffled
    monkeypatch.setenv("AITER_UNIFIED_ATTENTION_PROFILE", "")
    baseline = get_unified_attention_config("attn_2d", profile_params, arch="gfx942")
    _get_unified_attention_config_cached.cache_clear()
    monkeypatch.setenv("AITER_UNIFIED_ATTENTION_PROFILE", "gemma4_muse")
    assert (
        get_unified_attention_config("attn_2d", profile_params, arch="gfx942")
        == baseline
    )


@pytest.mark.parametrize("head_size", [257, 320, 511])
@pytest.mark.parametrize("op", ["attn_3d", "kv_split", "reduce"])
def test_untuned_decode_keeps_default_selection(
    monkeypatch, profile_params, head_size, op
):
    profile_params.head_size = profile_params.head_size_v = head_size
    profile_params.max_seqlen_q = 1
    monkeypatch.setenv("AITER_UNIFIED_ATTENTION_PROFILE", "")
    baseline = get_unified_attention_config(op, profile_params, arch="gfx942")
    _get_unified_attention_config_cached.cache_clear()
    monkeypatch.setenv("AITER_UNIFIED_ATTENTION_PROFILE", "gemma4_muse")
    assert get_unified_attention_config(op, profile_params, arch="gfx942") == baseline


@pytest.mark.parametrize("head_size", [256, 320, 512])
def test_window_decode_keeps_default_selection(monkeypatch, profile_params, head_size):
    profile_params.head_size = profile_params.head_size_v = head_size
    profile_params.max_seqlen_q = 1
    profile_params.sliding_window = 1024
    monkeypatch.setenv("AITER_UNIFIED_ATTENTION_PROFILE", "")
    baseline = get_unified_attention_config("attn_2d", profile_params, arch="gfx942")
    _get_unified_attention_config_cached.cache_clear()
    monkeypatch.setenv("AITER_UNIFIED_ATTENTION_PROFILE", "gemma4_muse")
    assert (
        get_unified_attention_config("attn_2d", profile_params, arch="gfx942")
        == baseline
    )
