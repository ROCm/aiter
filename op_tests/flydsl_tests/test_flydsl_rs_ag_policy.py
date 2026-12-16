# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Checks on the dispatch policy of the FlyDSL reduce-scatter and all-gather
(``rs_ag_policy``) and on the gates of their communicator backend
(``FlyDSLQuickRsAg``): ``AITER_FLY_RS_AG``, the policy table and its
overrides, and the shape gates.

Run with ``pytest op_tests/flydsl_tests/test_flydsl_rs_ag_policy.py``.
"""

from __future__ import annotations

import pytest
import torch

from aiter.dist.device_communicators import flydsl_backends as B
from aiter.ops.flydsl import allreduce_policy as AP
from aiter.ops.flydsl import rs_ag_policy as P
from aiter.ops.flydsl.collectives_shared_policy import MAX_PAYLOAD_BYTES
from aiter.ops.flydsl.rs_ag_policy import RsAgOp, Window

_ENV = (
    P.LEVEL_ENV,
    "AITER_FLY_RS_MIN_BYTES",
    "AITER_FLY_RS_MAX_BYTES",
    "AITER_FLY_AG_MIN_BYTES",
    "AITER_FLY_AG_MAX_BYTES",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _on_cpu():
    """The backends here live on the CPU. Some suites of the same session set
    the default device to CUDA when they are imported."""
    with torch.device("cpu"):
        yield


@pytest.mark.parametrize(
    "raw, level",
    [
        (None, None),
        ("", None),
        ("0", None),
        ("none", None),
        ("FP", "FP"),
        ("int4", "INT4"),
        (" INT8 ", "INT8"),
        ("INT3", None),
        ("RAW", None),
    ],
)
def test_level_from_env(monkeypatch, raw, level):
    if raw is not None:
        monkeypatch.setenv(P.LEVEL_ENV, raw)
    assert P.level_from_env() == level


def test_every_supported_platform_and_level_has_one_policy():
    keys = [(r.arch, r.link, r.world_size, r.level) for r in P.RS_AG_POLICIES]
    assert len(keys) == len(set(keys))
    for arch in P.SUPPORTED_ARCHS:
        for link in P.SUPPORTED_LINKS:
            for world in AP.SUPPORTED_WORLDS:
                for level in P.LEVELS:
                    assert (arch, link, world, level) in keys


@pytest.mark.parametrize(
    "row", P.RS_AG_POLICIES, ids=lambda r: f"TP{r.world_size}-{r.level}"
)
def test_windows_are_whole_atoms_per_rank(row):
    for window in row.windows().values():
        assert window.min % (16 * row.world_size) == 0


@pytest.mark.parametrize("world", AP.SUPPORTED_WORLDS)
def test_quantized_windows_widen_with_compression(world):
    """A narrower wire format never starts serving later."""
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


def test_unsupported_platforms_raise():
    with pytest.raises(AP.NoPolicyError):
        P.rs_ag_policy(arch="gfx942", link="xgmi", world_size=8, level="INT4")
    with pytest.raises(AP.NoPolicyError):
        P.rs_ag_policy(arch="gfx950", link="pcie", world_size=8, level="INT4")
    with pytest.raises(ValueError):
        P.rs_ag_policy(arch="gfx950", link="xgmi", world_size=6, level="INT4")
    with pytest.raises(ValueError):
        P.rs_ag_policy(arch="gfx950", link="xgmi", world_size=8, level="RAW")


def test_overrides(monkeypatch):
    monkeypatch.setenv("AITER_FLY_RS_MIN_BYTES", "4096")
    monkeypatch.setenv("AITER_FLY_RS_MAX_BYTES", "1048576")
    monkeypatch.setenv("AITER_FLY_AG_MAX_BYTES", "0")
    policy = P.resolve_rs_ag_policy(
        world_size=4, level="INT4", arch="gfx950", link="xgmi"
    )
    assert policy.window(RsAgOp.ReduceScatter) == Window(4096, 1048576)
    # A maximum of 0 turns the all-gather off, RAW with it.
    assert policy.window(RsAgOp.AllGather) is None
    assert policy.window(RsAgOp.RawGather) is None


def test_override_opens_a_missing_window(monkeypatch):
    policy = P.resolve_rs_ag_policy(
        world_size=2, level="FP", arch="gfx950", link="xgmi"
    )
    assert policy.windows() == {}
    monkeypatch.setenv("AITER_FLY_AG_MIN_BYTES", "0")
    policy = P.resolve_rs_ag_policy(
        world_size=2, level="FP", arch="gfx950", link="xgmi"
    )
    assert policy.windows() == {
        RsAgOp.AllGather: Window(0, None),
        RsAgOp.RawGather: Window(0, None),
    }


def test_policy_does_not_import_the_all_reduce_policy():
    """The reduce-scatter / all-gather policy shares code with the all-reduce
    policy only through ``collectives_shared_policy``."""
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(P))
    imported = {
        node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
    } | {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert not any("allreduce_policy" in name for name in imported), imported
    assert "collectives_shared_policy" in imported


@pytest.mark.parametrize(
    "shape, dim, expect",
    [
        ((8, 4), 0, 0),
        ((8, 4), -2, 0),
        ((1, 8, 4), 1, 1),
        ((8, 4), 1, None),
        ((1, 4), 1, 1),
        ((8,), 0, 0),
        ((8, 4), 2, None),
        ((), 0, None),
    ],
)
def test_split_dim(shape, dim, expect):
    assert B._split_dim(torch.empty(shape), dim) == expect


def _backend(world, windows, max_bytes=MAX_PAYLOAD_BYTES):
    """A served backend on the CPU, without an engine."""
    b = object.__new__(B.FlyDSLQuickRsAg)
    b.disabled = False
    b.engine = None
    b.policy = None
    b.world_size = world
    b.max_bytes = max_bytes
    b.device = torch.device("cpu")
    b.windows = windows
    return b


_OPEN = Window(0, None)


def test_gates():
    w = 4
    big = Window(64 << 10, None)
    b = _backend(w, {op: big for op in RsAgOp})
    x = torch.empty((64, 512), dtype=torch.bfloat16)  # 64 KiB
    assert b.should_fly_rs(x, 0)
    assert b.should_fly_rs(x.view(1, 64, 512), 1)
    assert not b.should_fly_rs(x, 1)
    assert not b.should_fly_rs(x[:32], 0)  # below the window
    assert not b.should_fly_rs(x.float(), 0)  # fp32
    assert not b.should_fly_rs(torch.empty((66, 512), dtype=torch.bfloat16), 0)
    # 16 B blocks: 4 ranks x 4 B is not enough.
    assert not b.should_fly_rs(torch.empty((4, 1), dtype=torch.bfloat16), 0)

    shard = torch.empty((16, 512), dtype=torch.bfloat16)  # 64 KiB gathered
    assert b.should_fly_ag(shard, 0)
    assert b.should_fly_ag(shard.view(1, 16, 512), 1)
    assert not b.should_fly_ag(shard, -1)
    assert not b.should_fly_ag(shard[:8], 0)
    # Other dtypes go through RAW, in its window.
    assert b.should_fly_ag(torch.empty((16, 256), dtype=torch.int32), 0)
    assert not b.should_fly_ag(torch.empty((3,), dtype=torch.int32), 0)


def test_gates_ignore_the_address_and_strides():
    """The address and strides of a call do not change the path, or ranks
    whose allocations or views differ would part ways."""
    b = _backend(2, {RsAgOp.ReduceScatter: _OPEN, RsAgOp.AllGather: _OPEN})
    buf = torch.empty(1024 + 8, dtype=torch.bfloat16)
    x = buf[1 : 1 + 1024].view(64, 16)
    assert x.data_ptr() % 16
    assert b.should_fly_rs(x, 0)
    assert b.should_fly_ag(x, 0)
    strided = torch.empty((16, 64), dtype=torch.bfloat16).t()
    assert not strided.is_contiguous()
    assert b.should_fly_rs(strided, 0)
    assert b.should_fly_ag(strided, 0)


def test_rs_ag_skew_names_its_variables(monkeypatch):
    """A digest skew of the reduce-scatter / all-gather names its own
    variables, not the all-reduce's."""

    def _skewed(t, **_):
        t[0] += 1  # the highest digest is not the lowest

    warned = []
    monkeypatch.setattr(B.dist, "all_reduce", _skewed)
    monkeypatch.setattr(B.logger, "warning", lambda msg, *a: warned.append(msg % a))
    assert not B.vote_on_digest(7, None, tag="rs/ag", env=B._RS_AG_ENV)
    assert len(warned) == 1
    assert "AITER_FLY_RS_AG" in warned[0] and "AITER_FLY_AR" not in warned[0]


def test_gates_decline_when_disabled_or_missing():
    b = _backend(2, {RsAgOp.ReduceScatter: _OPEN})
    x = torch.empty((64, 16), dtype=torch.bfloat16)
    assert not b.should_fly_ag(x, 0)  # no ag window
    assert not b.should_fly_ag(x.to(torch.int16), 0)  # no raw window
    b.disabled = True
    assert not b.should_fly_rs(x, 0)


def test_gates_decline_past_max_bytes():
    """An open window has no upper end, but the engine refuses a call past
    its max_bytes, on every rank: the gates send that call to the fallback."""
    x = torch.empty((64, 512), dtype=torch.bfloat16)  # 64 KiB
    shard, raw = x[:16], torch.empty((16, 256), dtype=torch.int32)
    b = _backend(4, {op: _OPEN for op in RsAgOp}, max_bytes=64 << 10)
    assert b.should_fly_rs(x, 0)
    assert b.should_fly_ag(shard, 0)  # 64 KiB gathered
    assert b.should_fly_ag(raw, 0)
    b.max_bytes -= 16
    assert not b.should_fly_rs(x, 0)
    assert not b.should_fly_ag(shard, 0)
    assert not b.should_fly_ag(raw, 0)


@pytest.mark.parametrize(
    "row", P.RS_AG_POLICIES, ids=lambda r: f"tp{r.world_size}-{r.level}"
)
def test_raw_is_compiled_only_with_a_raw_window(row):
    """The backend compiles the RAW gather only where a policy can route a
    call to it."""
    lv = getattr(B.quick_rs_ag, row.level)
    levels = B._rs_ag_compile_levels(lv, row.windows())
    assert levels[0] == lv
    assert (B.quick_rs_ag.RAW in levels) == (
        row.raw is not None and not row.raw.is_empty
    )


def test_an_ag_override_compiles_raw(monkeypatch):
    """The AG overrides move the RAW window too, so they turn RAW on."""
    monkeypatch.setenv("AITER_FLY_AG_MIN_BYTES", "0")
    policy = P.resolve_rs_ag_policy(
        world_size=2, level="INT4", arch="gfx950", link="xgmi"
    )
    levels = B._rs_ag_compile_levels(B.quick_rs_ag.INT4, policy.windows())
    assert levels == (B.quick_rs_ag.INT4, B.quick_rs_ag.RAW)


# ---- the direct setup ----------------------------------------------------------


@pytest.fixture
def _gfx950_xgmi(monkeypatch):
    monkeypatch.setattr(P, "detect_arch", lambda: "gfx950")
    monkeypatch.setattr(P, "resolve_link", lambda link=None: "xgmi")


def test_direct_policy_serves_every_op_up_to_max_bytes(_gfx950_xgmi, monkeypatch):
    # No environment variable applies to the direct setup.
    monkeypatch.setenv("AITER_FLY_AG_MAX_BYTES", "0")
    policy = P.direct_policy(world_size=4, level="INT4", max_bytes=1 << 20)
    assert policy.windows() == {op: Window(0, (1 << 20) + 1) for op in RsAgOp}
    assert policy.window(RsAgOp.AllGather).contains(1 << 20)
    assert not policy.window(RsAgOp.AllGather).contains((1 << 20) + 1)


def test_direct_policy_refuses_what_the_kernels_do_not_run(monkeypatch):
    monkeypatch.setattr(P, "detect_arch", lambda: "gfx942")
    monkeypatch.setattr(P, "resolve_link", lambda link=None: "xgmi")
    with pytest.raises(AP.NoPolicyError):
        P.direct_policy(world_size=2, level="FP", max_bytes=1 << 20)
    with pytest.raises(ValueError):
        P.direct_policy(world_size=2, level="RAW", max_bytes=1 << 20, arch="gfx950")
    with pytest.raises(ValueError):
        P.direct_policy(world_size=6, level="FP", max_bytes=1 << 20, arch="gfx950")


def _direct_vote(monkeypatch, peers=None):
    """Run ``_agree_direct``'s vote on one rank. *peers* maps this rank's
    digest to ``(highest, lowest)``; by default every rank holds it. Returns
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


def test_direct_digest_tracks_the_level_and_max_bytes(_gfx950_xgmi, monkeypatch):
    voted = _direct_vote(monkeypatch)
    for level, max_bytes in (("INT4", 1 << 20), ("INT4", 1 << 21), ("FP", 1 << 20)):
        policy, mb = _direct(level)._agree_direct(None, 2, level, max_bytes)
        assert mb == max_bytes and policy.level == level
    assert len(set(voted)) == 3 and B._POLICY_DECLINED not in voted


@pytest.mark.parametrize(
    "level, max_bytes, needle",
    [
        ("RAW", 1 << 20, "all-gather level only"),
        ("INT9", 1 << 20, "level must be one of"),
        ("INT4", 0, "max_bytes"),
        ("INT4", B.FlyDSLQuickRsAg.MAX_BYTES + 1, "max_bytes"),
        ("INT4", None, "max_bytes"),
    ],
)
def test_direct_refusals_vote_before_raising(
    _gfx950_xgmi, monkeypatch, level, max_bytes, needle
):
    """A rank that refuses its arguments votes the declined marker first, so
    its peers raise with it rather than wait in the engine's construction."""
    voted = _direct_vote(monkeypatch)
    with pytest.raises(ValueError, match=needle):
        _direct(level)._agree_direct(None, 2, level, max_bytes)
    assert voted == [B._POLICY_DECLINED]


def test_direct_raises_with_a_peer_that_refused_or_differs(_gfx950_xgmi, monkeypatch):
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
    """Set up directly, any call may be the first inside a graph capture, so
    construction compiles every kernel a row-block call can launch: the
    reduce-scatters of its level, with and without a halo, and the plain and
    stacked all-gathers of every level ``all_gather`` takes."""
    F = B.quick_rs_ag
    variants = F.FlyQuickRsAg._compile_variants
    built = set()

    class _Fly:
        device = torch.device("cpu")
        inbox_bytes = 0

        def __init__(self, group, max_bytes, level, device=None):
            self.level = level

        def compile(self, levels, *, halo=False, stacked=False, reduce_scatter=True):
            built.update(
                variants(
                    levels, halo=halo, stacked=stacked, reduce_scatter=reduce_scatter
                )
            )

        def close(self):
            pass

    monkeypatch.setattr(F, "FlyQuickRsAg", _Fly)
    monkeypatch.setattr(B.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(B, "all_ranks_agree", lambda ok, group: ok)
    _direct_vote(monkeypatch)
    b = B.FlyDSLQuickRsAg(None, level=level, max_bytes=1 << 20)
    assert not b.disabled
    codec = F.LEVEL_CODECS[getattr(F, level)]
    for tiles in (1, 1 << 20):
        for halo in (False, True):
            assert F._rs_variant(codec, tiles, 512, halo) in built
    for name in B._GATHER_LEVELS:
        c = F.LEVEL_CODECS[getattr(F, name)]
        assert {("ag", c, False, stk, False) for stk in (False, True)} <= built
    assert {v[1] for v in built if v[0] == "rs"} == {codec}


def test_max_bytes_needs_a_level():
    with pytest.raises(TypeError, match="level"):
        B.FlyDSLQuickRsAg(None, max_bytes=1 << 20)


def test_supported_is_false_without_flydsl(monkeypatch):
    monkeypatch.setattr(B, "_FLY_IMPORT_OK", False)
    assert not B.FlyDSLQuickRsAg.supported(2)


# ---- the row-block API ---------------------------------------------------------


class _Engine:
    """Records the calls a backend makes, on the CPU."""

    def __init__(self, world=2, max_bytes=1 << 20):
        self.world_size = world
        self.max_bytes = max_bytes
        self.device = torch.device("cpu")
        self.calls = []

    def all_gather(self, shard, out=None, level=None):
        self.calls.append(("ag", level))
        return out

    def reduce_scatter(self, full, out=None, halo_rows=0):
        self.calls.append(("rs", halo_rows))
        return out


def _served(world=2):
    b = _backend(world, {})
    b._tag = "FlyDSL quick RS/AG (INT4)"
    b.engine = _Engine(world)
    return b


def test_row_block_gather_levels():
    """No level is the set-up level for bf16 and RAW for any other dtype; a
    named level reaches the engine as its constant."""
    b = _served()
    Q = B.quick_rs_ag
    b.all_gather(torch.empty((4, 8), dtype=torch.bfloat16))
    b.all_gather(torch.empty((4, 8), dtype=torch.int32))
    b.all_gather(torch.empty((4, 8), dtype=torch.bfloat16), level="FP")
    b.all_gather(torch.empty((4, 8), dtype=torch.uint8), level="RAW")
    assert b.engine.calls == [("ag", None), ("ag", Q.RAW), ("ag", Q.FP), ("ag", Q.RAW)]
    with pytest.raises(ValueError, match="level must be one of"):
        b.all_gather(torch.empty((4, 8), dtype=torch.bfloat16), level="INT9")
    b.reduce_scatter(torch.empty((4, 8), dtype=torch.bfloat16), halo_rows=3)
    assert b.engine.calls[-1] == ("rs", 3)


def test_row_block_calls_raise_when_disabled():
    b = _served()
    b.engine = None
    with pytest.raises(RuntimeError, match="disabled or closed"):
        b.reduce_scatter(torch.empty((4, 8), dtype=torch.bfloat16))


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
                torch.zeros((0, 16), dtype=torch.uint8),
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
        (
            (torch.zeros((4, 16), dtype=torch.uint8), torch.zeros(())),
            r"\(S, \.\.\.\) tensors",
        ),
    ],
)
def test_parts_are_all_checked_before_the_first_launch(parts, needle):
    b = _served()
    with pytest.raises(ValueError, match=needle):
        b.all_gather_parts(*parts)
    assert b.engine.calls == []


def test_parts_gather_as_raw_bytes_one_row_per_rank():
    b = _served(world=4)
    parts = (
        torch.zeros((4, 16), dtype=torch.uint8),
        torch.zeros((4, 8), dtype=torch.float32),
    )
    outs = b.all_gather_parts(*parts)
    assert [o.shape for o in outs] == [(16, 16), (16, 8)]
    assert [o.dtype for o in outs] == [torch.uint8, torch.float32]
    assert b.engine.calls == [("ag", B.quick_rs_ag.RAW)] * 2
