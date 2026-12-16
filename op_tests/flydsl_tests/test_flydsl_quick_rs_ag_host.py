# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""GPU-free host-side checks of the FlyDSL Lamport reduce-scatter and
all-gather (``kernels/comm/quick_rs_ag_mesh.py``): kernels the builder
accepts, kernels a call launches and construction compiles, and the vote on a
kernel's first load.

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
    """Builder rejects a block whose scale plane is not a whole sector
    (padding would be pushed and never re-armed by a reader)."""
    with pytest.raises(ValueError, match="multiple of 128"):
        _build(block)


@pytest.mark.parametrize("block", [128, 256, 512])
@pytest.mark.parametrize("codec", K.RS_AG_CODECS)
def test_accepted_blocks_push_only_polled_dwords(block, codec):
    """Builder accepts every codec at every accepted block. A scaled codec's
    scale plane (last in the packet) has no padding: every pushed dword is
    polled and re-armed by its reader."""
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
    """``supported`` is true only where the constructor accepts the platform."""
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
    """Pipelined reduce-scatter runs only where a quantize can hide behind a
    block's next tile: quantized level, more tiles than blocks. Never for the
    exact codec."""
    assert not F._rs_prefetch("bf16", tiles, grid)
    for codec in K.RS_CODECS:
        if codec != "bf16":
            assert F._rs_prefetch(codec, tiles, grid) is pipelined


@pytest.mark.parametrize("level", [F.FP, F.INT8, F.INT6, F.INT4])
def test_compile_builds_every_reduce_scatter_a_call_picks(level):
    """``compile`` builds every kernel a call at its level can launch (no
    compile inside a graph capture): both reduce-scatters of a quantized
    level, with and without halo, and both all-gathers."""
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
    """CPU engine. Loads succeed unless *fail* is given; peers vote *peers_ok*.
    Returns the engine and the votes it cast."""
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
    """A compile/load failing on one rank would leave peers waiting in launch.
    The failing rank raises its own error; peers raise too."""
    eng, votes = _engine(monkeypatch, fail=OSError("no space left on device"))
    with pytest.raises(OSError, match="no space left"):
        eng._load_checked(_SPEC, ())
    assert votes == [0]
    eng, votes = _engine(monkeypatch, peers_ok=False)
    with pytest.raises(RuntimeError, match="on a peer rank"):
        eng._load_checked(_SPEC, ())
    assert votes == [1] and eng._hints == {}
