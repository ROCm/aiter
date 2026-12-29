# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The multi-GPU test arguments in aiter.test_common. CPU only: the arch and the GPU
count are passed in, not read from the device."""

import argparse

import pytest
import torch

from aiter.test_common import (
    add_multigpu_args,
    multigpu_default_tp,
    resolve_multigpu_args,
)


def _parse(argv, **kwargs):
    parser = argparse.ArgumentParser()
    add_multigpu_args(parser, **kwargs)
    return parser.parse_args(argv)


@pytest.mark.parametrize(
    "gfx,n_gpu,want",
    [
        ("gfx942", 8, 8),
        ("gfx950", 8, 8),
        ("gfx950", 4, 4),
        ("gfx1250", 8, 4),
        ("gfx1250", 2, 2),
        ("gfx1201", 8, 8),
    ],
)
def test_default_tp(gfx, n_gpu, want):
    assert multigpu_default_tp(gfx, n_gpu) == want


def test_default_tp_reads_the_running_gpu(monkeypatch):
    # GPU_ARCHS="gfx950;gfx1250" on a gfx950 host: get_gfx (the last build target)
    # would say gfx1250 and cap the run at 4.
    from aiter.jit.utils import chip_info

    monkeypatch.setattr(chip_info, "get_gfx", lambda: "gfx1250")
    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: "gfx950")
    assert multigpu_default_tp(n_gpu=8) == 8


def test_default_tp_does_not_probe_without_two_gpus(monkeypatch):
    from aiter.jit.utils import chip_info

    def no_device():
        raise RuntimeError("no GPU to probe")

    monkeypatch.setattr(chip_info, "get_gfx_runtime", no_device)
    assert multigpu_default_tp(n_gpu=0) == 0
    assert multigpu_default_tp(n_gpu=1) == 1


def test_default_run_is_one_tp_and_one_dtype():
    args = _parse([], dtypes=("bf16", "fp16"))
    assert resolve_multigpu_args(args, "gfx950", 8) == ([8], [torch.bfloat16])
    assert resolve_multigpu_args(args, "gfx1250", 8) == ([4], [torch.bfloat16])


def test_default_dtype_is_settable():
    args = _parse([], dtypes=("bf16", "fp16"), default_dtype="fp16")
    assert resolve_multigpu_args(args, "gfx950", 8)[1] == [torch.float16]


def test_full_takes_every_choice_that_fits():
    args = _parse(["--full"], dtypes=("bf16", "fp16"))
    assert resolve_multigpu_args(args, "gfx950", 8) == (
        [2, 4, 8],
        [torch.bfloat16, torch.float16],
    )
    assert resolve_multigpu_args(args, "gfx1250", 4)[0] == [2, 4]


def test_explicit_args_win_over_full():
    args = _parse(["--full", "-t", "6", "-d", "fp16"], dtypes=("bf16", "fp16"))
    assert resolve_multigpu_args(args, "gfx950", 8) == ([6], [torch.float16])


def test_one_gpu_leaves_nothing_to_run():
    assert resolve_multigpu_args(_parse([]), "gfx950", 1)[0] == []
    assert resolve_multigpu_args(_parse(["--full"]), "gfx950", 1)[0] == []


def test_default_is_the_largest_choice_under_the_cap():
    # a test that supports TP 2 and 4 only runs 4 on gfx9, not 8
    assert resolve_multigpu_args(_parse([], tp_choices=(2, 4)), "gfx950", 8)[0] == [4]
    # six GPUs: the cap is 6, so a test that supports 6 runs it
    args = _parse([], tp_choices=(2, 4, 6, 8))
    assert resolve_multigpu_args(args, "gfx950", 6)[0] == [6]
    # no supported size fits: nothing to run
    assert resolve_multigpu_args(_parse([], tp_choices=(8,)), "gfx1250", 4)[0] == []


def test_default_max_tp_caps_only_the_default_run():
    parser = argparse.ArgumentParser()
    add_multigpu_args(parser, dtypes=None, default_max_tp=4)
    assert resolve_multigpu_args(parser.parse_args([]), "gfx950", 8)[0] == [4]
    args = parser.parse_args(["--full"])
    assert resolve_multigpu_args(args, "gfx950", 8)[0] == [2, 4, 8]


def test_existing_flags_are_kept():
    parser = argparse.ArgumentParser()
    add_multigpu_args(parser, tp_flags=("-w", "--world-sizes"), dtypes=None)
    args = parser.parse_args(["-w", "2", "4"])
    assert resolve_multigpu_args(args, "gfx950", 8) == ([2, 4], [])
    with pytest.raises(SystemExit):
        parser.parse_args(["-d", "bf16"])


def test_unknown_dtype_is_rejected():
    with pytest.raises(SystemExit):
        _parse(["-d", "fp32"], dtypes=("bf16", "fp16"))
