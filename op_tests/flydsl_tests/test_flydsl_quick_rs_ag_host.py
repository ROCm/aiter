# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Host-side checks on the FlyDSL Lamport reduce-scatter and all-gather
(``kernels/comm/quick_rs_ag_mesh.py``) that need no GPU: which kernels the
builder accepts, which kernels a call launches and construction compiles, and
the vote on the first load of a kernel.

Run with ``pytest op_tests/flydsl_tests/test_flydsl_quick_rs_ag_host.py``.
"""

from __future__ import annotations

import pytest

from aiter.ops.flydsl import quick_rs_ag as F
from aiter.ops.flydsl.kernels.comm import quick_rs_ag_mesh as K
from aiter.ops.flydsl.kernels.comm.shared_codec import GROUP


def _build(block, codec="int4", op="ag"):
    return K.make_quick_rs_ag_kernel(
        op=op, world_size=2, rank=0, grid=1, codec=codec, block=block
    )


@pytest.mark.parametrize("block", [64, 192])
def test_block_with_a_partial_scale_sector_is_rejected(block):
    """A scale plane short of a whole sector would push padding that no
    reader re-arms, so the builder refuses the block."""
    with pytest.raises(ValueError, match="multiple of 128"):
        _build(block)


@pytest.mark.parametrize("block", [128, 256, 512])
@pytest.mark.parametrize("codec", K.RS_AG_CODECS)
def test_accepted_blocks_push_only_polled_dwords(block, codec):
    """At every accepted block the builder takes each codec, and a scaled
    codec's scale plane, the last of its packet, has no padding: every dword
    a packet pushes is one its reader polls and re-arms."""
    _build(block, codec, op="rs" if codec in K.RS_CODECS else "ag")
    c = K.rs_ag_codec(codec, block)
    if c.has_scale:
        assert c.rank_tile_i32 - c.scale_i32_off == block // GROUP


# ---- support probe -------------------------------------------------------------


@pytest.mark.parametrize(
    "world, arch, link, expect",
    [
        (2, "gfx950", "xgmi", True),
        (8, "gfx950", "xgmi", True),
        (2, "gfx950", "pcie", False),
        (2, "gfx942", "xgmi", False),
        (3, "gfx950", "xgmi", False),
    ],
)
def test_supported_checks_world_arch_and_link(monkeypatch, world, arch, link, expect):
    """``supported`` says yes only where the constructor would not refuse the
    platform, so a caller that asks first never meets that refusal."""
    import aiter.jit.utils.chip_info as chip_info
    from aiter.dist.device_communicators.flydsl_backends import FlyDSLQuickRsAg
    from aiter.ops.flydsl import quick_rs_ag as F

    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: arch)
    monkeypatch.setattr(F, "resolve_link", lambda link_=None: link)
    assert F.FlyQuickRsAg.supported(world) is expect
    assert FlyDSLQuickRsAg.supported(world) is expect


# ---- which kernels a call takes ------------------------------------------------


@pytest.mark.parametrize(
    "tiles, grid, pipelined",
    [(1, 1, False), (2, 1, True), (512, 512, False), (513, 512, True)],
)
def test_rs_prefetch_is_quantized_and_more_tiles_than_blocks(tiles, grid, pipelined):
    """The pipelined reduce-scatter runs only where it can hide a quantize
    behind a block's next tile: a quantized level with more tiles than
    blocks. The exact codec never takes it."""
    assert not F._rs_prefetch("bf16", tiles, grid)
    for codec in K.RS_CODECS:
        if codec != "bf16":
            assert F._rs_prefetch(codec, tiles, grid) is pipelined


@pytest.mark.parametrize("level", [F.FP, F.INT8, F.INT6, F.INT4])
def test_compile_builds_every_reduce_scatter_a_call_picks(level):
    """``compile`` builds every kernel a call at its level can launch, so no
    call compiles inside a graph capture: both reduce-scatters of a quantized
    level, with and without a halo, and both all-gathers."""
    codec = F.LEVEL_CODECS[level]
    built = set(
        F.FlyQuickRsAg._compile_variants(
            (level,), halo=True, stacked=True, reduce_scatter=True
        )
    )
    for tiles in (1, 512, 513):
        for halo in (False, True):
            assert F._rs_variant(codec, tiles, 512, halo) in built
    assert {("ag", codec, False, stk, False) for stk in (False, True)} <= built
    gathers = F.FlyQuickRsAg._compile_variants(
        (level,), halo=True, stacked=True, reduce_scatter=False
    )
    assert {v for v in gathers} == {v for v in built if v[0] == "ag"}


def test_raw_compiles_all_gathers_only():
    built = F.FlyQuickRsAg._compile_variants(
        (F.RAW,), halo=True, stacked=True, reduce_scatter=True
    )
    assert built == [
        ("ag", "raw", False, False, False),
        ("ag", "raw", False, True, False),
    ]


# ---- the vote on a kernel's first load -------------------------------------------

_SPEC = {"launch": object(), "tag": "rs_int4"}
_HINTS = {"waves_per_eu": 2}


def _engine(monkeypatch, *, fail=None, peers_ok=True):
    """An engine on the CPU whose loads succeed unless *fail* is given, and
    whose peers vote *peers_ok*. Returns it and the votes it cast."""
    eng = object.__new__(F.FlyQuickRsAg)
    eng._hints = {}
    eng.group = None
    eng.grid, eng.block, eng._cu_count = 1, 256, 1
    votes = []

    def _all_reduce(t, op=None, group=None):
        votes.append(int(t.item()))
        if not peers_ok:
            t.zero_()

    def _load(*_, **__):
        if fail is not None:
            raise fail
        return dict(_HINTS)

    monkeypatch.setattr(F.dist, "all_reduce", _all_reduce)
    monkeypatch.setattr(F, "load_resident", _load)
    monkeypatch.setattr(F, "check_launch_outside_capture", lambda *_, **__: None)
    monkeypatch.setattr(F, "kernel_symbol", lambda _: "quick_rs_ag_rs_int4")
    return eng, votes


def test_first_load_is_voted_once(monkeypatch):
    eng, votes = _engine(monkeypatch)
    assert eng._load_checked(_SPEC, ()) == _HINTS
    assert eng._load_checked(_SPEC, ()) == _HINTS
    assert votes == [1]


def test_a_load_that_fails_on_one_rank_raises_on_every_rank(monkeypatch):
    """A compile or load that fails on one rank alone would leave its peers
    waiting in their launch: the failing rank raises its own error, and its
    peers raise too."""
    eng, votes = _engine(monkeypatch, fail=OSError("no space left on device"))
    with pytest.raises(OSError, match="no space left"):
        eng._load_checked(_SPEC, ())
    assert votes == [0]
    eng, votes = _engine(monkeypatch, peers_ok=False)
    with pytest.raises(RuntimeError, match="on a peer rank"):
        eng._load_checked(_SPEC, ())
    assert votes == [1] and eng._hints == {}
