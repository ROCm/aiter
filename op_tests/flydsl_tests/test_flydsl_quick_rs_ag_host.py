# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""GPU-free checks of the FlyDSL Lamport reduce-scatter and all-gather: the
policy (``rs_ag_policy``), the engine's host side (``FlyQuickRsAg``) and the
communicator (``FlyDSLQuickRsAg``). Policy table and overrides, rank-uniform
gates, the votes before a launch, what the direct setup compiles, and the
checks before the first launch.

Run with ``pytest op_tests/flydsl_tests/test_flydsl_quick_rs_ag_host.py``.
"""

from __future__ import annotations

import pytest
import torch

from aiter.dist.device_communicators import flydsl_backends as B
from aiter.ops.flydsl import quick_rs_ag as F
from aiter.ops.flydsl import rs_ag_policy as P
from aiter.ops.flydsl.collectives_shared_policy import (
    MAX_PAYLOAD_BYTES,
    SUPPORTED_WORLDS,
    NoPolicyError,
)
from aiter.ops.flydsl.kernels.comm import quick_rs_ag_mesh as K
from aiter.ops.flydsl.kernels.comm.shared_codec import GROUP
from aiter.ops.flydsl.rs_ag_policy import RsAgOp, Window

_ENV = (
    P.LEVEL_ENV,
    "AITER_FLY_RS_MIN_BYTES",
    "AITER_FLY_RS_MAX_BYTES",
    "AITER_FLY_AG_MIN_BYTES",
    "AITER_FLY_AG_MAX_BYTES",
)
_OPEN = Window(0, None)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _on_cpu():
    """Backends here live on the CPU. Other suites in the same session set the
    default device to CUDA on import."""
    with torch.device("cpu"):
        yield


@pytest.fixture
def _gfx950_xgmi(monkeypatch):
    monkeypatch.setattr(P, "detect_arch", lambda: "gfx950")
    monkeypatch.setattr(P, "resolve_link", lambda link=None: "xgmi")


# ---- policy ----------------------------------------------------------------------


def test_policy_table():
    """One row per supported (arch, link, world, level); windows start at
    whole atoms per rank; a narrower wire format never starts serving at a
    larger size."""
    keys = [(r.arch, r.link, r.world_size, r.level) for r in P.RS_AG_POLICIES]
    assert len(keys) == len(set(keys))
    for arch in P.SUPPORTED_ARCHS:
        for link in P.SUPPORTED_LINKS:
            for world in SUPPORTED_WORLDS:
                for level in P.LEVELS:
                    assert (arch, link, world, level) in keys
    for row in P.RS_AG_POLICIES:
        for window in row.windows().values():
            assert window.min % (16 * row.world_size) == 0
    for world in SUPPORTED_WORLDS:
        for op in (RsAgOp.ReduceScatter, RsAgOp.AllGather):
            mins = [
                w.min
                for level in ("INT8", "INT6", "INT4")
                if (
                    w := P.rs_ag_policy(
                        arch="gfx950", link="xgmi", world_size=world, level=level
                    ).window(op)
                )
            ]
            assert mins == sorted(mins, reverse=True)
    with pytest.raises(NoPolicyError):
        P.rs_ag_policy(arch="gfx942", link="xgmi", world_size=8, level="INT4")
    with pytest.raises(NoPolicyError):
        P.rs_ag_policy(arch="gfx950", link="pcie", world_size=8, level="INT4")


@pytest.mark.parametrize(
    "raw, level",
    [(None, None), ("0", None), ("none", None), (" int4 ", "INT4"), ("RAW", None)],
)
def test_level_from_env(monkeypatch, raw, level):
    if raw is not None:
        monkeypatch.setenv(P.LEVEL_ENV, raw)
    assert P.level_from_env() == level


def test_overrides(monkeypatch):
    """Overrides move a window, close one (a maximum of 0), or open one the
    table lacks. The AG variables move the RAW window too."""
    monkeypatch.setenv("AITER_FLY_RS_MIN_BYTES", "4096")
    monkeypatch.setenv("AITER_FLY_RS_MAX_BYTES", "1048576")
    monkeypatch.setenv("AITER_FLY_AG_MAX_BYTES", "0")
    policy = P.resolve_rs_ag_policy(
        world_size=4, level="INT4", arch="gfx950", link="xgmi"
    )
    assert policy.windows() == {RsAgOp.ReduceScatter: Window(4096, 1048576)}
    for name in _ENV[1:]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AITER_FLY_AG_MIN_BYTES", "0")
    policy = P.resolve_rs_ag_policy(
        world_size=2, level="FP", arch="gfx950", link="xgmi"
    )
    assert policy.windows() == {RsAgOp.AllGather: _OPEN, RsAgOp.RawGather: _OPEN}


# ---- the dispatcher's gates ------------------------------------------------------


def _backend(world, windows, max_bytes=MAX_PAYLOAD_BYTES):
    """Served backend on the CPU, no engine."""
    b = object.__new__(B.FlyDSLQuickRsAg)
    b.disabled = False
    b.engine = None
    b.policy = None
    b.world_size = world
    b.max_bytes = max_bytes
    b.device = torch.device("cpu")
    b.windows = windows
    b._tag = "FlyDSL quick RS/AG (INT4)"
    return b


def test_gates_look_at_shapes_dtypes_and_sizes_only():
    """The gates decide on what every rank shares, so all ranks take the same
    path. Address and strides differ between ranks and must not count."""
    b = _backend(4, {op: Window(64 << 10, None) for op in RsAgOp}, max_bytes=64 << 10)
    x = torch.empty((64, 512), dtype=torch.bfloat16)  # 64 KiB
    shard, raw = x[:16], torch.empty((16, 256), dtype=torch.int32)
    assert b.should_fly_rs(x, 0) and b.should_fly_rs(x.view(1, 64, 512), 1)
    assert b.should_fly_ag(shard, 0) and b.should_fly_ag(raw, 0)
    assert not b.should_fly_rs(x, 1)  # the split is not a flat block
    assert not b.should_fly_rs(x[:32], 0)  # below the window
    assert not b.should_fly_rs(x.float(), 0)  # the reduce-scatter takes bf16
    b_open = _backend(4, {op: _OPEN for op in RsAgOp})
    # Rows split evenly into whole 16 B atoms per rank.
    assert not b_open.should_fly_rs(torch.empty((66, 512), dtype=torch.bfloat16), 0)
    assert not b_open.should_fly_rs(torch.empty((4, 1), dtype=torch.bfloat16), 0)
    assert not b_open.should_fly_ag(torch.empty((3,), dtype=torch.int32), 0)
    # An open window has no upper end; the engine's max_bytes is one.
    b.max_bytes -= 16
    assert not b.should_fly_rs(x, 0) and not b.should_fly_ag(shard, 0)
    b.max_bytes += 16
    # Misaligned and strided tensors take the path; the engine stages them.
    buf = torch.empty(64 * 512 + 8, dtype=torch.bfloat16)
    misaligned = buf[1 : 1 + 64 * 512].view(64, 512)
    assert misaligned.data_ptr() % 16
    strided = torch.empty((512, 64), dtype=torch.bfloat16).t()
    for t in (misaligned, strided):
        assert b.should_fly_rs(t, 0)
    b.disabled = True
    assert not b.should_fly_rs(x, 0) and not b.should_fly_ag(shard, 0)


# ---- what the ranks agree on before a launch -------------------------------------


def _engine_for_votes(monkeypatch, *, fail=None, peers_ok=True):
    """CPU engine whose loads succeed unless *fail* is given; peers vote
    *peers_ok*. Returns the engine and the votes it cast."""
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
        return {"waves_per_eu": 2}

    monkeypatch.setattr(F.dist, "all_reduce", _all_reduce)
    monkeypatch.setattr(F, "load_resident", _load)
    monkeypatch.setattr(F, "check_launch_outside_capture", lambda *_, **__: None)
    monkeypatch.setattr(F, "kernel_symbol", lambda _: "quick_rs_ag_rs_int4")
    return eng, votes


def test_a_kernel_load_that_fails_on_one_rank_raises_on_every_rank(monkeypatch):
    """A compile or load failing on one rank would leave its peers waiting in
    the launch. The first load of a kernel is voted once; the failing rank
    raises its own error and its peers raise too."""
    spec = {"launch": object(), "tag": "rs_int4"}
    eng, votes = _engine_for_votes(monkeypatch)
    assert eng._load_checked(spec, ()) == eng._load_checked(spec, ())
    assert votes == [1]
    eng, votes = _engine_for_votes(monkeypatch, fail=OSError("no space left"))
    with pytest.raises(OSError, match="no space left"):
        eng._load_checked(spec, ())
    assert votes == [0]
    eng, votes = _engine_for_votes(monkeypatch, peers_ok=False)
    with pytest.raises(RuntimeError, match="on a peer rank"):
        eng._load_checked(spec, ())
    assert votes == [1] and eng._hints == {}


def _direct_vote(monkeypatch, peers=None):
    """Run ``_agree_direct``'s vote on one rank. *peers* maps this rank's
    digest to ``(highest, lowest)``; default: every rank holds it. Returns
    the digests this rank voted."""
    voted = []

    def _vote(digest, group):
        voted.append(digest)
        return (digest, digest) if peers is None else peers(digest)

    monkeypatch.setattr(B, "_vote", _vote)
    return voted


def _direct(level="INT4"):
    b = object.__new__(B.FlyDSLQuickRsAg)
    b._tag = f"FlyDSL quick RS/AG ({level})"
    return b


@pytest.mark.parametrize(
    "level, max_bytes, needle",
    [
        ("RAW", 1 << 20, "all-gather level only"),
        ("INT9", 1 << 20, "level must be one of"),
        ("INT4", B.FlyDSLQuickRsAg.MAX_BYTES + 1, "max_bytes"),
        ("INT4", None, "max_bytes"),
    ],
)
def test_direct_setup_votes_before_raising(
    _gfx950_xgmi, monkeypatch, level, max_bytes, needle
):
    """A rank refusing its own arguments votes the declined marker first, so
    its peers raise instead of waiting in the engine's construction. A peer
    that refused or set up differently makes every rank raise."""
    voted = _direct_vote(monkeypatch)
    with pytest.raises(ValueError, match=needle):
        _direct(level)._agree_direct(None, 2, level, max_bytes)
    assert voted == [B._POLICY_DECLINED]
    _direct_vote(monkeypatch, peers=lambda d: (d, B._POLICY_DECLINED))
    with pytest.raises(RuntimeError, match="peer rank refused"):
        _direct()._agree_direct(None, 2, "INT4", 1 << 20)
    _direct_vote(monkeypatch, peers=lambda d: (d + 1, d))
    with pytest.raises(ValueError, match="differ across ranks"):
        _direct()._agree_direct(None, 2, "INT4", 1 << 20)


@pytest.mark.parametrize("level", ["FP", "INT8", "INT6", "INT4"])
def test_direct_setup_compiles_every_kernel_a_call_takes(
    _gfx950_xgmi, monkeypatch, level
):
    """Set up directly, any call may be the first one inside a graph capture:
    construction compiles the level's reduce-scatters (with and without halo)
    and the plain and stacked all-gathers of every level."""
    variants = F.FlyQuickRsAg._compile_variants
    built = set()

    class _Fly:
        device = torch.device("cpu")
        inbox_bytes = 0

        def __init__(self, group, max_bytes, level, device=None, gather_levels=None):
            self.level = level

        def compile(self, levels, *, halo=False, stacked=False, reduce_scatter=True):
            built.update(
                variants(
                    self.level,
                    levels,
                    halo=halo,
                    stacked=stacked,
                    reduce_scatter=reduce_scatter,
                )
            )

        def close(self):
            pass

    monkeypatch.setattr(F, "FlyQuickRsAg", _Fly)
    monkeypatch.setattr(B.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(B, "all_ranks_agree", lambda ok, group: ok)
    _direct_vote(monkeypatch)
    assert not B.FlyDSLQuickRsAg(None, level=level, max_bytes=1 << 20).disabled
    codec = F.LEVEL_CODECS[getattr(F, level)]
    for tiles in (1, 1 << 20):
        for halo in (False, True):
            assert F._rs_variant(codec, tiles, 512, halo) in built
    for name in B._GATHER_LEVELS:
        c = F.GATHER_CODECS[getattr(F, name)]
        assert {("ag", c, False, stk, False) for stk in (False, True)} <= built
    assert {v[1] for v in built if v[0] == "rs"} == {codec}


@pytest.mark.parametrize("block", [64, 192])
def test_a_block_with_a_partial_scale_sector_is_rejected(block):
    """A scale plane that is not whole sectors would push padding that no
    reader polls or re-arms. At an accepted block every pushed dword of a
    scaled codec is polled."""
    with pytest.raises(ValueError, match="multiple of 128"):
        K.check_block(block)
    for ok in (128, 256, 512):
        K.check_block(ok)
        for codec in K.RS_AG_CODECS:
            c = K.rs_ag_codec(codec, ok)
            if c.has_scale:
                assert c.rank_tile_i32 - c.scale_i32_off == ok // GROUP


# ---- the row-block API ---------------------------------------------------------


class _Engine:
    """CPU engine that records the calls a backend makes."""

    def __init__(self, world=2, max_bytes=1 << 20):
        self.world_size = world
        self.max_bytes = max_bytes
        self.device = torch.device("cpu")
        self.sent = []

    def all_gather(self, shard, out=None, level=None):
        self.sent.append((shard.clone(), level))
        return out


@pytest.mark.parametrize(
    "parts, needle",
    [
        ((), "1 to 4 parts"),
        ((torch.zeros((4, 16), dtype=torch.uint8),) * 5, "1 to 4 parts"),
        (
            (
                torch.zeros((4, 16), dtype=torch.uint8),
                torch.zeros((4, 3), dtype=torch.uint8),
            ),
            "multiple of 16 bytes",
        ),
        (
            (
                torch.zeros((4, 16), dtype=torch.uint8),
                torch.zeros((1 << 19, 16), dtype=torch.uint8),
            ),
            "over max_bytes",
        ),
    ],
)
def test_parts_are_all_checked_before_the_first_launch(parts, needle):
    """A refusal after a launch would leave the peers waiting."""
    b = _backend(2, {})
    b.engine = _Engine()
    with pytest.raises(ValueError, match=needle):
        b.all_gather_parts(*parts)
    assert b.engine.sent == []
