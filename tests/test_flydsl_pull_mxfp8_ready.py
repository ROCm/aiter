# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""When the pull AR + Gemma RMSNorm serves its MXFP8 output: which kernels
``preload`` builds (MXFP8 only when asked), ``mxfp8_loaded`` over the reachable rungs, a
failed MXFP8 build leaving the bf16 kernels, and the lazy all-ranks build. No GPU:
the launchers and the collective are stubs."""

import contextlib
from types import SimpleNamespace

import pytest

from aiter.dist.device_communicators import flydsl_backends as fb
from aiter.ops.flydsl import pull_allreduce_rmsnorm as par

ROW = par.ROW_BYTES


def _engine(monkeypatch, fail_mxfp8_rows=()):
    """A PullAllReduceRMSNorm without __init__: a 3-rung ladder (first rows 1,
    12 and 37), stub launchers keyed (rows, mxfp8), and a loader that records
    what it built and fails the MXFP8 build of ``fail_mxfp8_rows``."""
    eng = object.__new__(par.PullAllReduceRMSNorm)
    eng._ladders = {
        par.HIDDEN: [
            SimpleNamespace(min_bytes=0, cfg=("oneshot",)),
            SimpleNamespace(min_bytes=12 * ROW, cfg=("pull", False)),
            SimpleNamespace(min_bytes=37 * ROW, cfg=("pull", True)),
        ]
    }
    eng.max_rows = 64
    eng._device_index = 0
    eng._preloaded = ()
    eng.mxfp8_enabled = True
    eng._launcher = lambda rows, mxfp8=False: ((rows, mxfp8), 0, 0)
    eng._args = lambda *a, **k: ()
    built = set()

    def load(launch, *args):
        if launch[1] and launch[0] in fail_mxfp8_rows:
            raise RuntimeError("build failed")
        built.add(launch)

    monkeypatch.setattr(par, "preload_launcher", load)
    monkeypatch.setattr(par, "launcher_loaded", lambda launch: launch in built)
    monkeypatch.setattr(par, "Stream", lambda s: s)
    monkeypatch.setattr(
        par.torch.cuda, "device", lambda i: contextlib.nullcontext(), raising=False
    )
    monkeypatch.setattr(par.torch.cuda, "current_stream", lambda *a: None)
    return eng, built


@pytest.mark.parametrize("mxfp8", [False, True])
def test_preload_builds_mxfp8_kernels_only_when_asked(monkeypatch, mxfp8):
    eng, built = _engine(monkeypatch)
    eng.preload(par.HIDDEN, mxfp8=mxfp8)
    assert eng._preloaded == (1, 12, 37)
    want = {(r, False) for r in (1, 12, 37)}
    if mxfp8:
        want |= {(r, True) for r in (1, 12, 37)}
    assert built == want
    assert eng.mxfp8_loaded() is mxfp8


def test_mxfp8_loaded_reads_only_the_rungs_the_window_reaches(monkeypatch):
    eng, built = _engine(monkeypatch)
    eng.preload(par.HIDDEN, payload_range=(ROW, 20 * ROW), mxfp8=True)
    assert eng._preloaded == (1, 12)
    assert (37, True) not in built and eng.mxfp8_loaded()


def test_a_failed_mxfp8_build_keeps_the_bf16_kernels(monkeypatch):
    eng, built = _engine(monkeypatch, fail_mxfp8_rows=(12,))
    eng.preload(par.HIDDEN, mxfp8=True)
    assert {(r, False) for r in (1, 12, 37)} <= built
    assert not eng.mxfp8_loaded()


def test_mxfp8_loaded_is_false_before_any_preload(monkeypatch):
    eng, _ = _engine(monkeypatch)
    assert not eng.mxfp8_loaded()


def _backend(monkeypatch, *, builds=True, everywhere=True, capturing=False):
    """A FlyDSLPullAllReduceRMSNorm without __init__ over a stub pull engine."""
    pull = SimpleNamespace(mxfp8_enabled=True, mxfp8_loaded=lambda: builds)
    preloads, votes = [], []

    def preload(hidden, mxfp8=False):
        preloads.append((hidden, mxfp8))

    be = object.__new__(fb.FlyDSLPullAllReduceRMSNorm)
    be.disabled, be._mxfp8, be._hiddens, be.group = False, None, (6144,), "group"
    be._tag = "pull"
    be._engine = SimpleNamespace(
        _registered_engine=pull,
        preload=preload,
        accepts=lambda *a, **k: k.get("mxfp8", False) and pull.mxfp8_enabled,
    )
    monkeypatch.setattr(
        fb, "all_ranks_agree", lambda ok, g: votes.append(ok) or (ok and everywhere)
    )
    monkeypatch.setattr(fb.torch.cuda, "is_current_stream_capturing", lambda: capturing)
    return be, pull, preloads, votes


def test_no_mxfp8_kernels_are_built_until_an_mxfp8_call(monkeypatch):
    be, _, preloads, votes = _backend(monkeypatch)
    be.should_fly_pull_rms(None, None, None)
    assert preloads == [] and votes == [] and be._mxfp8 is None


def test_the_first_eager_mxfp8_call_builds_and_votes_once(monkeypatch):
    be, pull, preloads, votes = _backend(monkeypatch)
    assert be.should_fly_pull_rms(None, None, None, mxfp8=True)
    be.should_fly_pull_rms(None, None, None, mxfp8=True)
    assert preloads == [(6144, True)] and votes == [True]
    assert be._mxfp8 is True and pull.mxfp8_enabled is True


@pytest.mark.parametrize("builds, everywhere", [(False, True), (True, False)])
def test_mxfp8_is_served_only_where_every_rank_built_it(
    monkeypatch, builds, everywhere
):
    be, pull, _, votes = _backend(monkeypatch, builds=builds, everywhere=everywhere)
    assert not be.should_fly_pull_rms(None, None, None, mxfp8=True)
    assert votes == [builds] and be._mxfp8 is False and pull.mxfp8_enabled is False


def test_a_capture_neither_builds_nor_votes(monkeypatch):
    be, _, preloads, votes = _backend(monkeypatch, capturing=True)
    be.prepare_mxfp8()
    assert preloads == [] and votes == [] and be._mxfp8 is None
