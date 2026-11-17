import pytest

from aiter.ops.triton.utils.unified_attention_utils import (
    _unified_attention_config_filename,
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
