# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Runtime correctness for ``FlyQuickAllReduce.reduce_scatter`` / ``all_gather``.

``python3`` this file runs untimed validity, then, with ``-s``, a timed sweep
that ends in a markdown table. Every rank is a ``multiprocessing`` spawn worker
with its own ``FlyQuickAllReduce`` engines; the oracle is an untimed fp32 NCCL
all-reduce / all-gather of the same per-rank inputs. INT4 is lossy, so accuracy
is NMSE against the exact fp32 result (plus ``checkAllclose`` with the
all-reduce test's tolerances); the other checks are exact. Inputs are normal,
heavy-tailed (Student-t, 3 degrees of freedom), ranged (rank r's partial is
``4**(r % 4)`` times as large, so that the rounding order of the sum shows) and
all zeros:

* RS block placement and accuracy: rank r holds rows ``[r*T/W, (r+1)*T/W)`` of
  the sum, NMSE below a bound that a wrong block, offset or store would exceed
  by two orders of magnitude;
* a row's RS value does not depend on its owner: rolling the input row blocks
  by one block rolls the outputs by one rank, bit for bit;
* AG accuracy, bitwise-equal output on every rank, and the own block is
  round-tripped through the codec (it does not equal the input);
* all-zero inputs give all-zero outputs (either sign: the codec's zero group
  decodes to ``-0.0``, which still compares equal to zero), never NaN or a
  stray value;
* inputs unchanged, and every output element written and nothing past it (the
  outputs start as a sentinel and are followed by a guard);
* back-to-back launches of both modes, alternating between two inputs, with
  one rank delayed (``torch.cuda._sleep``, a private torch API), each
  reproduce the isolated output of their own input bit for bit;
* tensors the engine must refuse are refused: wrong size ratio, a partial
  tile, a payload past the 4 GiB buffer window, overlapping and misaligned
  buffers; so are engines the modes cannot run on (the ring, a fine-grained
  inbox);
* after ``compile_sp`` (which launches nothing and leaves its tensors alone)
  both modes capture into one CUDA graph, and every replay with new inputs
  equals an eager run of the same inputs bit for bit; capturing on an engine
  that has not passed the preflight is refused, also when the capture is open
  only on the stream passed to the call (a torch stream, a FlyDSL ``Stream``
  or a raw handle) or on the engine's device while another device is current;
* ``compile_sp``, and the first eager call without it, is a collective
  preflight: when one rank's tensors are invalid, or valid but of another size
  or mode than its peers', or a build or its residency check fails on one rank
  only, every rank raises (the failing one its own exception) and none reaches
  a launch; the engine is then not ready and refuses a capture, a retry on
  which the ranks agree passes the preflight, runs the residency check on the
  reduce-scatter build and then the all-gather build, and is correct, and
  launches on a ready engine vote no more; ``compile_sp`` inside a capture is
  refused before any vote or module load and leaves a ready engine ready. The
  residency comparison is also run against stub artifacts, without a device;
* the refusals above also hold on an engine that has passed the preflight, where
  each launch's own check of its tensors refuses them, and none of them reaches a
  launch;
* all-reduce, reduce-scatter and all-gather alternate on one engine in every
  ordered pair, with each rank slowed in turn, and every output equals the
  isolated result of its call bit for bit: once on a one-rung ST=1 engine at a
  small grid cap (several tiles per block), once on the shipping ladder;
* with ``--full``, a slow reader (TP2, first, in two process groups of its own,
  which end after ``SLOW_READER_TIMEOUT_S``):
  a copy of the kernel source with one edit, which must match once, makes rank 1
  sleep between its data wait and its reads in every round of the single-phase
  loop. Built under its own FlyDSL cache (which must hold its kernels
  afterwards), it runs back-to-back reduce-scatters and all-gathers of two
  alternating inputs on the cap-64 engine, each into its own output buffer with
  no sync in between. Every output equals the isolated output of its input bit
  for bit, the isolated outputs equal those of the unpatched kernel, and a
  stalled launch takes at least ``_STALL_MIN_EXTRA_US`` longer than an unpatched
  one, so a hook that stopped stalling fails the test instead of passing it. A
  launch that reuses an inbox slot before every reader has left it shows as a
  mismatch, a hang as the pool's timeout. It runs before the other phases so
  that such a defect is reported by its outputs before a phase that can hang on
  it is reached.

``rows * hidden * 2`` must be a whole number of 32 KiB tiles and ``rows`` a
multiple of the world size; the default hidden 2560 needs rows % 32 == 0.
Needs at least TP GPUs. Runs on gfx942/gfx950 at TP in {2, 4, 8}; other archs
skip.

The default run (the CI run) is one process group at TP2 (``_DEFAULT_TP``),
in which every check above but the slow reader runs. ``--full`` runs every
world size that the visible GPUs can run, one process group each, and the slow
reader. ``--tp`` names the world sizes instead, and a named size that cannot
run is an error. ``-s`` adds the timed sweep inside the same process groups;
``-s`` alone sweeps ``_SWEEP_SHAPES``.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import importlib.util
import itertools
import os
import re
import sys
import tempfile
import time
import types
from contextlib import ExitStack, closing
from functools import partial
from multiprocessing import freeze_support, get_context
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
# The repo root for ``aiter``, this directory for ``flydsl_allreduce_bench``.
# The ranks are spawned, so they re-import this file and need the same paths.
for _path in (_REPO_ROOT, _HERE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import flydsl_allreduce_bench as fab
import pandas as pd
import torch

import aiter
from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.allreduce_policy import (
    MAX_PAYLOAD_BYTES,
    SUPPORTED_WORLDS,
    TwoShotRung,
)
from aiter.ops.flydsl.kernels.comm.transport import BLOCK, TILE_BYTES
from aiter.test_common import (
    add_multigpu_args,
    checkAllclose,
    resolve_multigpu_args,
    run_perftest,
)

try:
    ARCH = get_gfx_runtime()
except (KeyError, RuntimeError):
    ARCH = None
SUPPORTED_ARCHS = ("gfx942", "gfx950")
# The default grid cap of the one-rung engines: four workgroups on each of 304
# CUs, above the resident grid of every supported device, so the residency clamp
# (clamp_grid_cap) sets the grid.
DEFAULT_GRID_CAP = 304 * 4
# Expected NMSE of one INT4 group-16 E5M2-scale codec application on N(0, sigma)
# data is about 6.5e-3 for the RS sum of two partials (and for an AG round trip),
# and about 1.1e-2 on Student-t(3) data; 2e-2 is a bound a correct kernel stays
# under with margin and a wrong block / offset (NMSE ~ 1-2) exceeds.
NMSE_MAX = 2e-2
# checkAllclose tolerances as in test_flydsl_quick_allreduce.py: calibrated
# to the INT4 group-16 codec, not bit identity. NMSE stays the accuracy gate.
CLOSE_RTOL = 1e-1
CLOSE_ATOL = 1e-1
CLOSE_ERR_RATIO = 0.5
_FILLS = ("normal", "heavy", "ranged", "zeros")
# Output buffers start as this value, exactly representable in bf16 and far from
# the data (std 0.1), so a tile the kernel never wrote shows as a huge NMSE.
_SENTINEL = -7.0
_GUARD_ELEMS = 64
# Launches of each mode per delayed-rank round (a count, not tuned).
_BACK_TO_BACK = 40
# Argument of torch.cuda._sleep: device clock cycles, not calibrated here. It
# only has to be long against one launch (tens to hundreds of microseconds).
_SKEW_CYCLES = 20_000_000
# Fixed so the refusal cases below hit the check they name at every TP: 3 * tp
# rows are never a whole number of 32 KiB tiles at this width, 32 * tp rows are.
_REFUSE_HIDDEN = 2560
# (tokens, hidden). At TP2 the grid is 3 resident workgroups on each of 256 CUs
# (768; 4 per CU, 1024, at TP4/8): 1024 is 160 tiles (one per block), 4928 is
# 770 tiles (just above the TP2 grid: some blocks run two) and 16384 gives 3-4
# tiles per block. The validity pass at _PINNED_CAP gives many tiles per block.
# The single-phase kernels are super_tile=1 only, so the engine is built with it.
_VALIDITY_SHAPES = {
    2: [(1024, 2560), (4928, 2560), (16384, 2560)],
    4: [(1024, 2560), (4928, 2560)],
    8: [(1024, 2560), (4928, 2560)],
}
# The world size of the default run (CI's): the one with the most validity
# shapes. --full runs every world size that fits, and the slow reader.
_DEFAULT_TP = 2
# The (tokens, hidden) pairs of the timed sweep when -s names none.
_SWEEP_SHAPES = ((1024, 2560), (8192, 2560), (16384, 2560))
# Graph test: rows of the full tensor (160 tiles at hidden 2560, a whole number
# of tiles and of ranks at every TP) and replays, each with new inputs.
_GRAPH_ROWS = 1024
_GRAPH_REPLAYS = 4
# Interleave test. The ordered-transition cycle repeats this often. The pinned
# engine runs at this grid cap, so a block runs several tiles of the
# single-phase size; the shipping ladder runs the larger one, which is above the
# TP2 and TP8 caps.
_INTERLEAVE_ROUNDS = 3
_PINNED_CAP = 64
_INTERLEAVE_SP_ROWS = {"pinned": 1024, "shipped": 4096}
# All-reduce sizes tried for each engine, largest first: one is kept for every
# distinct binary they select (_ar_rows). On the shipped xGMI ladders one of them
# is the ST=1 engine that the single-phase modes share.
_AR_ROW_CANDIDATES = (16384, 1024, 32)
# fp32 matmuls the slowed rank runs on a side stream: real work that competes
# with its kernels for the CUs, like the drag of the all-reduce test's run-ahead.
_DRAG_STEPS = 200
_OPS = ("ar", "rs", "ag")
_OP_METHODS = {"ar": "allreduce", "rs": "reduce_scatter", "ag": "all_gather"}
# Slow-reader test: the copy of the kernel makes this rank sleep (this many
# s_sleep(127), about 3 us each) between its data wait and its reads, in every
# round of the single-phase loop. Rows of the full tensor: the cap-64 engine
# gives each block several tiles. Back-to-back launches per mode; a stalled
# launch must take at least _STALL_MIN_EXTRA_US longer than an unstalled one,
# or the hook did not take effect. The pools of this test end after this many
# seconds, a hang included.
_STALL_RANK = 1
_STALL_ITERS = 40
_STALL_ROWS = 512
_STALL_LAUNCHES = 256
_STALL_MIN_EXTRA_US = 50.0
SLOW_READER_TIMEOUT_S = 600.0


def _make_inp(
    tokens: int, hidden: int, *, rank: int, salt: int, fill: str, device
) -> torch.Tensor:
    if fill == "zeros":
        return torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
    gen = torch.Generator().manual_seed(1000 * salt + rank)
    z = torch.randn((tokens, hidden), generator=gen, dtype=torch.float32)
    if fill == "heavy":
        # Student-t: a normal over sqrt(chi-square / dof); a few large values
        # stretch the scale of their group of 16.
        chi = sum(
            torch.randn((tokens, hidden), generator=gen, dtype=torch.float32) ** 2
            for _ in range(3)
        )
        z = z / torch.sqrt(chi / 3.0)
    if fill == "ranged":
        # Rank r's partial is 4**(r % 4) times as large, up to 64x (the values stay
        # far below the fp16 maximum). A dequantized product is exact in fp16 and
        # a sum of terms of similar magnitude rarely rounds, so for the other
        # fills the result barely depends on the accumulation order; terms of
        # very different magnitude round, so with this one the order (rank order
        # for every owner) shows in the bits.
        z = z * 4.0 ** (rank % 4)
    return (z * 0.1).to(device=device, dtype=torch.bfloat16)


def _sentinel_buffer(shape: tuple[int, int], device):
    """A sentinel-filled bf16 tensor of *shape* and the guard elements after it."""
    n = shape[0] * shape[1]
    buf = torch.full(
        (n + _GUARD_ELEMS,), _SENTINEL, dtype=torch.bfloat16, device=device
    )
    return buf[:n].view(shape), buf[n:]


def _nmse(got: torch.Tensor, ref: torch.Tensor) -> float:
    got, ref = got.double(), ref.double()
    return float(((got - ref) ** 2).sum() / (ref**2).sum())


def _close_err(ref: torch.Tensor, got: torch.Tensor, msg: str) -> float:
    return float(
        checkAllclose(
            ref,
            got.float(),
            rtol=CLOSE_RTOL,
            atol=CLOSE_ATOL,
            tol_err_ratio=CLOSE_ERR_RATIO,
            printLog=False,
            msg=msg,
        )
    )


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16)


def _gather(t: torch.Tensor, world: int) -> list[torch.Tensor]:
    parts = [torch.empty_like(t) for _ in range(world)]
    torch.distributed.all_gather(parts, t.contiguous())
    return parts


def _expect_refused(call, pattern: str, label: str) -> None:
    try:
        call()
    except ValueError as exc:
        if not re.search(pattern, str(exc)):
            raise AssertionError(f"{label}: refused with another error: {exc}") from exc
    else:
        raise AssertionError(f"{label}: accepted")


def _no_launch(fly):
    """Any launch through *fly* raises: a call that must be refused would
    otherwise launch a persistent kernel on invalid tensors, or against peers
    that do not, and show up as a fault or a hang instead of an assertion."""
    return mock.patch.object(
        type(fly), "_launch_eng", side_effect=AssertionError("a launch was reached")
    )


def _nonfinite(*tensors: torch.Tensor) -> int:
    """How many of *tensors* hold a NaN or an inf."""
    return sum(not bool(torch.isfinite(t).all()) for t in tensors)


def _zeros_rows(n_rows: int, dtype=torch.bfloat16, *, device) -> torch.Tensor:
    """Zeros of *n_rows* rows at the refusal width."""
    return torch.zeros((n_rows, _REFUSE_HIDDEN), dtype=dtype, device=device)


def _check_refusals(fly, tp: int, device) -> None:
    """Malformed tensors raise ValueError before any launch (all ranks alike)."""
    rows = 32 * tp  # a whole number of tiles at hidden 2560
    shard_rows = rows // tp
    zeros = partial(_zeros_rows, device=device)

    full, shard = zeros(rows), zeros(shard_rows)
    big_shard = zeros(2 * shard_rows)  # the full tensor is not tp times this
    part, part_shard = zeros(3 * tp), zeros(3)  # tp * 3 rows are a partial tile
    # a shard that starts 16 bytes (8 elements) into the full tensor
    overlap_full = zeros(rows)
    overlap_shard = overlap_full.view(-1)[8 : 8 + shard.numel()].view_as(shard)
    # a full tensor that starts one element (2 bytes) into its allocation
    raw = torch.zeros(full.numel() + 8, dtype=torch.bfloat16, device=device)
    skewed = raw[1 : 1 + full.numel()].view_as(full)
    # whole tiles, tp times the shard, and one step past the 4 GiB buffer window;
    # never read, because it is refused before any launch
    step_rows = 32 * tp
    huge_rows = step_rows * (MAX_PAYLOAD_BYTES // (step_rows * _REFUSE_HIDDEN * 2) + 1)
    huge = torch.empty((huge_rows, _REFUSE_HIDDEN), dtype=torch.bfloat16, device=device)
    huge_shard = torch.empty(
        (huge_rows // tp, _REFUSE_HIDDEN), dtype=torch.bfloat16, device=device
    )

    ratio, tile, window = "times the shard", "whole number of", "4 GiB"
    overlap, align = "non-overlapping", "16-byte-aligned"
    cases = (
        ("rs size ratio", lambda: fly.reduce_scatter(full, big_shard), ratio),
        ("ag size ratio", lambda: fly.all_gather(big_shard, full), ratio),
        ("rs partial tile", lambda: fly.reduce_scatter(part, part_shard), tile),
        ("ag partial tile", lambda: fly.all_gather(part_shard, part), tile),
        ("rs payload window", lambda: fly.reduce_scatter(huge, huge_shard), window),
        ("ag payload window", lambda: fly.all_gather(huge_shard, huge), window),
        (
            "rs overlap",
            lambda: fly.reduce_scatter(overlap_full, overlap_shard),
            overlap,
        ),
        (
            "ag overlap",
            lambda: fly.all_gather(overlap_shard, overlap_full),
            overlap,
        ),
        ("rs misaligned input", lambda: fly.reduce_scatter(skewed, shard), align),
        ("ag misaligned output", lambda: fly.all_gather(shard, skewed), align),
    )
    with _no_launch(fly):
        for label, call, pattern in cases:
            _expect_refused(call, pattern, label)


def _measure(
    fly, tp: int, rank: int, ntok: int, hidden: int, fill: str, *, device, time_it
) -> dict:
    import torch.distributed as dist

    shard_rows = ntok // tp
    row = {
        "tokens": ntok,
        "hidden": hidden,
        "fill": fill,
        "us_rs": None,
        "us_ag": None,
    }

    # reduce-scatter against the exact fp32 sum
    x = _make_inp(ntok, hidden, rank=rank, salt=1, fill=fill, device=device)
    x0 = x.clone()
    out, out_tail = _sentinel_buffer((shard_rows, hidden), device)
    fly.reduce_scatter(x, out)
    torch.cuda.synchronize()
    ref = x.float().clone()
    dist.all_reduce(ref)
    ref = ref[rank * shard_rows : (rank + 1) * shard_rows]
    row["rs_nmse"] = _nmse(out.float(), ref)
    row["rs_err"] = _close_err(ref, out, f"rs rank {rank}")
    row["rs_zero"] = bool((out == 0).all())
    if fill == "zeros":
        row["rs_zero_bits"] = torch.unique(_bits(out)).tolist()
    row["rs_clean"] = torch.equal(_bits(x), _bits(x0)) and bool(
        (out_tail == _SENTINEL).all()
    )

    # a row's value does not depend on the owner: rolled input -> rolled output
    rolled = torch.roll(x, -shard_rows, dims=0).contiguous()
    out_rolled = torch.empty_like(out)
    fly.reduce_scatter(rolled, out_rolled)
    torch.cuda.synchronize()
    first, second = _gather(out.contiguous(), tp), _gather(out_rolled, tp)
    row["rs_owner_independent"] = all(
        torch.equal(_bits(second[r]), _bits(first[(r + 1) % tp])) for r in range(tp)
    )

    # all-gather against the exact concatenation
    s = _make_inp(shard_rows, hidden, rank=rank, salt=2, fill=fill, device=device)
    s0 = s.clone()
    full, full_tail = _sentinel_buffer((ntok, hidden), device)
    fly.all_gather(s, full)
    torch.cuda.synchronize()
    ref_ag = torch.cat([p.float() for p in _gather(s, tp)])
    row["ag_nmse"] = _nmse(full.float(), ref_ag)
    row["ag_err"] = _close_err(ref_ag, full, f"ag rank {rank}")
    row["ag_zero"] = bool((full == 0).all())
    if fill == "zeros":
        row["ag_zero_bits"] = torch.unique(_bits(full)).tolist()
    outs = _gather(full, tp)
    row["ag_ranks_equal"] = all(torch.equal(_bits(outs[0]), _bits(o)) for o in outs[1:])
    own = full[rank * shard_rows : (rank + 1) * shard_rows]
    row["ag_own_equal_frac"] = float((own.float() == s.float()).float().mean())
    row["ag_clean"] = torch.equal(_bits(s), _bits(s0)) and bool(
        (full_tail == _SENTINEL).all()
    )

    # back-to-back launches, one rank delayed, alternating between two inputs:
    # a launch that read a stale or half-overwritten payload of its neighbour
    # differs from the isolated result of its own input
    x2 = _make_inp(ntok, hidden, rank=rank, salt=3, fill=fill, device=device)
    s2 = _make_inp(shard_rows, hidden, rank=rank, salt=4, fill=fill, device=device)
    out2, full2 = torch.empty_like(out), torch.empty_like(full)
    fly.reduce_scatter(x2, out2)
    fly.all_gather(s2, full2)
    torch.cuda.synchronize()
    # the odd launches below are compared with out2 / full2, so the same NaN in
    # them and in a later launch would pass
    row["b2b_nonfinite"] = _nonfinite(out2, full2)
    pairs = ((x, s, out, full), (x2, s2, out2, full2))
    bad = 0
    for slow in range(tp):
        dist.barrier()
        if rank == slow:
            torch.cuda._sleep(_SKEW_CYCLES)
        rs_outs = [torch.empty_like(out) for _ in range(_BACK_TO_BACK)]
        ag_outs = [torch.empty_like(full) for _ in range(_BACK_TO_BACK)]
        for i in range(_BACK_TO_BACK):
            src_rs, src_ag, _, _ = pairs[i % 2]
            fly.reduce_scatter(src_rs, rs_outs[i])
            fly.all_gather(src_ag, ag_outs[i])
        torch.cuda.synchronize()
        for i in range(_BACK_TO_BACK):
            _, _, want_rs, want_ag = pairs[i % 2]
            bad += not torch.equal(_bits(rs_outs[i]), _bits(want_rs))
            bad += not torch.equal(_bits(ag_outs[i]), _bits(want_ag))
    row["back_to_back_mismatches"] = bad
    dist.barrier()

    if time_it:
        for key, op, src, dst in (
            ("us_rs", fly.reduce_scatter, x, out),
            ("us_ag", fly.all_gather, s, full),
        ):
            dist.barrier()
            torch.cuda.synchronize()

            def _call(op=op, src=src, dst=dst):
                op(src, dst)
                return dst

            # use_cuda_event is mandatory: run_perftest's default timer
            # collects no device rows inside a spawn worker.
            _, us = run_perftest(_call, use_cuda_event=True)
            row[key] = float(us)
    return row


def _chain_text(exc: BaseException) -> str:
    """The messages of *exc* and of what it was raised from or during."""
    texts = []
    while exc is not None:
        texts.append(str(exc))
        exc = exc.__cause__ or exc.__context__
    return " | ".join(texts)


def _graph_replay(fly, rank: int, tp: int, device, gloo) -> dict:
    """``compile_sp``, then both modes captured into one CUDA graph and replayed.

    Every replay gets new inputs written in place and must reproduce an eager
    run of the same inputs bit for bit and stay within NMSE_MAX of a fresh fp32
    reference: a graph that baked in the capture-time data, or a launch that was
    captured wrongly, fails one of the two. No eager launch precedes the
    capture, so it also shows that ``compile_sp`` alone keeps the JIT and the
    module load out of it.
    """
    import torch.distributed as dist

    rows, hidden = _GRAPH_ROWS, _REFUSE_HIDDEN
    shard_rows = rows // tp
    x = torch.zeros((rows, hidden), dtype=torch.bfloat16, device=device)
    s = torch.zeros((shard_rows, hidden), dtype=torch.bfloat16, device=device)
    rs_out, ag_out = torch.empty_like(s), torch.empty_like(x)
    # compile_sp launches nothing and leaves its tensors alone
    full, shard = torch.full_like(x, _SENTINEL), torch.full_like(s, _SENTINEL)
    fly.compile_sp(full, shard)
    torch.cuda.synchronize()
    res = {
        "capture_error": None,
        "compile_sp_untouched": bool(
            (full == _SENTINEL).all() and (shard == _SENTINEL).all()
        ),
        "replay_mismatches": 0,
        "compile_capture_refused": None,
        # one value per replay and mode, none dropped by a max(): see
        # _assert_extras
        "replay_nmse": [],
    }
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
            fly.reduce_scatter(x, rs_out)
            fly.all_gather(s, ag_out)
    except Exception as exc:  # noqa: BLE001 -- reported, and ends the test
        res["capture_error"] = f"{type(exc).__name__}: {exc}"
    errors = [None] * tp
    dist.all_gather_object(errors, res["capture_error"], group=gloo)
    # A rank that replays alone hangs on its peers' kernels.
    if any(errors):
        return res
    for k in range(_GRAPH_REPLAYS):
        x.copy_(
            _make_inp(
                rows, hidden, rank=rank, salt=10 + k, fill="normal", device=device
            )
        )
        s.copy_(
            _make_inp(
                shard_rows, hidden, rank=rank, salt=20 + k, fill="normal", device=device
            )
        )
        graph.replay()
        torch.cuda.synchronize()
        rs_eager, ag_eager = torch.empty_like(rs_out), torch.empty_like(ag_out)
        fly.reduce_scatter(x, rs_eager)
        fly.all_gather(s, ag_eager)
        torch.cuda.synchronize()
        res["replay_mismatches"] += int(
            not torch.equal(_bits(rs_out), _bits(rs_eager))
        ) + int(not torch.equal(_bits(ag_out), _bits(ag_eager)))
        ref = x.float().clone()
        dist.all_reduce(ref)
        ref_ag = torch.cat([p.float() for p in _gather(s, tp)])
        res["replay_nmse"] += [
            _nmse(rs_out.float(), ref[rank * shard_rows : (rank + 1) * shard_rows]),
            _nmse(ag_out.float(), ref_ag),
        ]
    res["compile_capture_refused"] = _compile_capture_refused(fly, x, s)
    return res


def _compile_capture_refused(fly, full, shard) -> bool:
    """``compile_sp`` inside a capture, on an engine that is ready, is refused
    before any vote and any module load (it needs both, which a capture cannot
    do), so every rank refuses alike, and the engine stays ready."""
    import torch.distributed as dist

    from aiter.ops.flydsl import quick_allreduce as host

    with ExitStack() as stack:
        votes = stack.enter_context(mock.patch.object(dist, "all_gather_object"))
        loads = stack.enter_context(mock.patch.object(host, "preload_launcher"))
        try:
            with torch.cuda.graph(torch.cuda.CUDAGraph(), stream=torch.cuda.Stream()):
                fly.compile_sp(full, shard)
        except Exception as exc:  # noqa: BLE001 -- the text of the refusal is checked
            text = _chain_text(exc)
            return (
                fly._sp_ready
                and not votes.called
                and not loads.called
                and "capture" in text
                and "compile_sp" in text
            )
    return False


def _cold_capture_refused(fly, tp: int, device) -> bool:
    """A capture of a single-phase mode on an engine that has not passed the
    preflight (no ``compile_sp``, no eager launch) is refused with a message
    that names ``compile_sp``: the preflight cannot run under capture."""
    full = torch.zeros(
        (_GRAPH_ROWS, _REFUSE_HIDDEN), dtype=torch.bfloat16, device=device
    )
    shard = torch.empty(
        (_GRAPH_ROWS // tp, _REFUSE_HIDDEN), dtype=torch.bfloat16, device=device
    )
    try:
        with torch.cuda.graph(torch.cuda.CUDAGraph(), stream=torch.cuda.Stream()):
            fly.reduce_scatter(full, shard)
    except Exception as exc:  # noqa: BLE001 -- the text of the refusal is checked
        return "compile_sp" in _chain_text(exc)
    return False


def _capture_elsewhere_refused(fly, rank: int, tp: int, device) -> dict:
    """A capture that the calling thread's current stream does not show is
    refused too, before any vote or module load: one open on the stream passed
    to the call (a torch stream, a FlyDSL ``Stream`` of it, its raw handle)
    while another stream is current, and one open on the engine's device while
    another device is current (``compile_sp``). The engine has not passed the
    preflight and stays so. Whether each case was refused, by case."""
    import torch.distributed as dist
    from flydsl.expr.typing import Stream

    from aiter.ops.flydsl import quick_allreduce as host

    full = torch.zeros(
        (_GRAPH_ROWS, _REFUSE_HIDDEN), dtype=torch.bfloat16, device=device
    )
    shard = torch.empty(
        (_GRAPH_ROWS // tp, _REFUSE_HIDDEN), dtype=torch.bfloat16, device=device
    )
    capture = torch.cuda.Stream(device=device)
    idle = torch.cuda.Stream(device=device)
    other = torch.device(f"cuda:{(rank + 1) % tp}")
    # (call, what is current inside the capture)
    cases = {
        "stream_torch": (
            lambda: fly.reduce_scatter(full, shard, stream=capture),
            lambda: torch.cuda.stream(idle),
        ),
        "stream_flydsl": (
            lambda: fly.all_gather(shard, full, stream=Stream(capture)),
            lambda: torch.cuda.stream(idle),
        ),
        "stream_handle": (
            lambda: fly.reduce_scatter(full, shard, stream=capture.cuda_stream),
            lambda: torch.cuda.stream(idle),
        ),
        "other_device": (
            lambda: fly.compile_sp(full, shard),
            lambda: torch.cuda.device(other),
        ),
    }
    res = {}
    for case, (call, current) in cases.items():
        res[case] = False
        with ExitStack() as stack:
            votes = stack.enter_context(mock.patch.object(dist, "all_gather_object"))
            loads = stack.enter_context(mock.patch.object(host, "preload_launcher"))
            try:
                with (
                    torch.cuda.graph(torch.cuda.CUDAGraph(), stream=capture),
                    current(),
                ):
                    call()
            except Exception as exc:  # noqa: BLE001 -- its text is checked
                res[case] = (
                    not fly._sp_ready
                    and not votes.called
                    and not loads.called
                    and "compile_sp" in _chain_text(exc)
                )
    return res


def _op_rows(op: str, rows: int, tp: int) -> tuple[int, int]:
    """(input rows, output rows) of *op* on a *rows*-row full tensor."""
    return {"ar": (rows, rows), "rs": (rows, rows // tp), "ag": (rows // tp, rows)}[op]


def _ar_rows(fly) -> list[int]:
    """The all-reduce row counts that run each distinct binary *fly* would pick."""
    seen, rows_for = set(), []
    for rows in _AR_ROW_CANDIDATES:
        symbol = fly.variant(rows * _REFUSE_HIDDEN * 2).split("/")[0]
        if symbol not in seen:
            seen.add(symbol)
            rows_for.append(rows)
    return rows_for


def _interleave_ops(ar_rows: list[int], sp_rows: int) -> list[tuple[str, int]]:
    """``(op, full-tensor rows)`` calls: for every all-reduce size a cycle through
    all six ordered transitions between the three ops, repeated."""
    ops = [
        step
        for rows in ar_rows
        for step in (
            ("ar", rows),
            ("rs", sp_rows),
            ("ag", sp_rows),
            ("ar", rows),
            ("ag", sp_rows),
            ("rs", sp_rows),
        )
    ] * _INTERLEAVE_ROUNDS
    pairs = {(a, b) for (a, _), (b, _) in itertools.pairwise(ops)}
    assert pairs == {(a, b) for a in _OPS for b in _OPS if a != b}, pairs
    return ops


def _interleave(fly, rank: int, tp: int, device, sp_rows: int) -> dict:
    """Back-to-back all-reduce / reduce-scatter / all-gather calls with no sync
    between them, each with its own input, one rank slowed in turn; every output
    must equal the isolated result of its call bit for bit.

    The three modes share the engine's inbox and colors, so a launch that starts
    on its neighbour's leftovers (a slow reader, a flag of the other mode) reads
    the payload of the wrong call and differs. The slowed rank runs fp32 matmuls
    on a side stream.
    """
    import torch.distributed as dist

    ops = _interleave_ops(_ar_rows(fly), sp_rows)
    ins, isolated = [], []
    for i, (op, rows) in enumerate(ops):
        n_in, n_out = _op_rows(op, rows, tp)
        ins.append(
            _make_inp(
                n_in,
                _REFUSE_HIDDEN,
                rank=rank,
                salt=100 + i,
                fill="normal",
                device=device,
            )
        )
        out = torch.empty((n_out, _REFUSE_HIDDEN), dtype=torch.bfloat16, device=device)
        dist.barrier()
        getattr(fly, _OP_METHODS[op])(ins[-1], out)
        torch.cuda.synchronize()
        isolated.append(out)
    # Every comparison below is against these outputs, so a kernel that writes
    # the same NaN in the isolated and the back-to-back run would pass them.
    nonfinite = _nonfinite(*isolated)
    mismatches = 0
    for slow in range(tp):
        outs = [torch.empty_like(o) for o in isolated]
        dist.barrier()
        if rank == slow:
            with torch.cuda.stream(torch.cuda.Stream()):
                drag = torch.randn(2048, 2048, device=device)
                for _ in range(_DRAG_STEPS):
                    drag = drag @ drag.T * 1e-6
        for (op, _), inp, out in zip(ops, ins, outs):
            getattr(fly, _OP_METHODS[op])(inp, out)
        torch.cuda.synchronize()
        mismatches += sum(
            not torch.equal(_bits(o), _bits(iso)) for o, iso in zip(outs, isolated)
        )
    return {
        "launches": len(ops) * tp,
        "mismatches": mismatches,
        "nonfinite": nonfinite,
    }


def _check_unsupported_engines(rank: int, tp: int, device, gloo) -> None:
    """Engines the single-phase modes cannot run on refuse them before any
    launch: the ring, a fine-grained inbox (validated on the uncached one) and a
    codec other than INT4."""
    from aiter.ops.flydsl import FlyQuickAllReduce

    full = torch.zeros((32 * tp, _REFUSE_HIDDEN), dtype=torch.bfloat16, device=device)
    shard = torch.zeros((32, _REFUSE_HIDDEN), dtype=torch.bfloat16, device=device)
    # The ring has no default ladder on xGMI.
    ring_rung = TwoShotRung(
        min_bytes=0, super_tile=8, grid_cap=_PINNED_CAP, block=BLOCK
    )
    for label, pattern, kw in (
        (
            "fine-grained inbox",
            "uncached inbox",
            {
                "algorithm": "mesh",
                "inbox_memory": "finegrained",
                "ladder": _sp_ladder(_PINNED_CAP),
            },
        ),
        ("ring", "mesh algorithm", {"algorithm": "ring", "ladder": (ring_rung,)}),
        (
            "INT5 mesh",
            "codec='int4'",
            {
                "algorithm": "mesh",
                "rs_codec": "int5",
                "ladder": _sp_ladder(_PINNED_CAP),
            },
        ),
    ):
        with closing(
            FlyQuickAllReduce(group=gloo, device=device, rank=rank, world_size=tp, **kw)
        ) as fly, _no_launch(fly):
            for name, call in (
                ("reduce_scatter", partial(fly.reduce_scatter, full, shard)),
                ("all_gather", partial(fly.all_gather, shard, full)),
                ("compile_sp", partial(fly.compile_sp, full, shard)),
            ):
                _expect_refused(call, pattern, f"{label}: {name}")


def _init_rank(rank: int, tp: int, init_method: str):
    """Set up this rank's device and process groups; (device, gloo group)."""
    import torch.distributed as dist

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="nccl",
        init_method=init_method,
        world_size=tp,
        rank=rank,
        device_id=device,
    )
    # FlyQuickAllReduce exchanges IPC metadata over a non-NCCL group;
    # NCCL stays for the fp32 references.
    return device, dist.new_group(backend="gloo")


def _sp_ladder(grid_cap: int):
    """The single-phase kernels are super_tile=1 only."""
    return (TwoShotRung(min_bytes=0, super_tile=1, grid_cap=grid_cap, block=BLOCK),)


def _validity(
    rank: int,
    tp: int,
    device,
    gloo,
    pairs,
    *,
    fills: tuple[str, ...],
    grid_cap: int,
    time_it: bool,
) -> list[dict]:
    """The refusals, then ``_measure`` of each (tokens, hidden) pair of *pairs*
    and each fill, on a one-rung engine at *grid_cap*: one row each."""
    import torch.distributed as dist

    from aiter.ops.flydsl import FlyQuickAllReduce

    fly = FlyQuickAllReduce(
        group=gloo,
        device=device,
        rank=rank,
        world_size=tp,
        algorithm="mesh",
        ladder=_sp_ladder(grid_cap),
    )
    rows = []
    try:
        _check_refusals(fly, tp, device)
        for i, (ntok, hidden) in enumerate(pairs):
            fly.compile_sp(
                torch.zeros((ntok, hidden), dtype=torch.bfloat16, device=device),
                torch.zeros((ntok // tp, hidden), dtype=torch.bfloat16, device=device),
            )
            dist.barrier()
            if i == 0:
                # Ready now: these refusals come from the check every launch
                # makes of its own tensors, not from the preflight's copy of it.
                _check_refusals(fly, tp, device)
            for fill in fills:
                row = _measure(
                    fly,
                    tp,
                    rank,
                    ntok,
                    hidden,
                    fill,
                    device=device,
                    time_it=time_it and fill == "normal",
                )
                row["grid_cap"] = grid_cap
                rows.append(row)
                torch.cuda.empty_cache()
    finally:
        fly.close()
    return rows


def _extras(rank: int, tp: int, device, gloo) -> dict:
    """The graph, interleave, unsupported-engine and capture checks of one rank."""
    import torch.distributed as dist

    from aiter.ops.flydsl import FlyQuickAllReduce

    res = {}
    with ExitStack() as stack:
        # Pinned: the one ST=1 rung the single-phase modes need, at a small
        # grid cap; the all-reduce runs on the same engine.
        pinned = stack.enter_context(
            closing(
                FlyQuickAllReduce(
                    group=gloo,
                    device=device,
                    rank=rank,
                    world_size=tp,
                    algorithm="mesh",
                    ladder=_sp_ladder(_PINNED_CAP),
                )
            )
        )
        res["graph"] = _graph_replay(pinned, rank, tp, device, gloo)
        res["interleave_pinned"] = _interleave(
            pinned, rank, tp, device, _INTERLEAVE_SP_ROWS["pinned"]
        )
        # min_bytes=0: the smallest all-reduce of _AR_ROW_CANDIDATES (160 KiB)
        # is below the policy's floor on some platforms (512 KiB at gfx950
        # TP2), and it is the size that reaches the ladder's smallest rung.
        shipped = stack.enter_context(
            closing(
                FlyQuickAllReduce(
                    group=gloo,
                    device=device,
                    rank=rank,
                    world_size=tp,
                    algorithm="mesh",
                    min_bytes=0,
                )
            )
        )
        res["interleave_shipped"] = _interleave(
            shipped, rank, tp, device, _INTERLEAVE_SP_ROWS["shipped"]
        )
        _check_unsupported_engines(rank, tp, device, gloo)
        # Last, on an engine nothing has launched on: a refused capture must
        # not leave the others in a state that fails their checks.
        cold = stack.enter_context(
            closing(
                FlyQuickAllReduce(
                    group=gloo,
                    device=device,
                    rank=rank,
                    world_size=tp,
                    algorithm="mesh",
                    ladder=_sp_ladder(_PINNED_CAP),
                )
            )
        )
        res["capture_elsewhere_refused"] = _capture_elsewhere_refused(
            cold, rank, tp, device
        )
        res["cold_capture_refused"] = _cold_capture_refused(cold, tp, device)
        dist.barrier()
    return res


def _check_residency_stub() -> None:
    """``_check_sp_residency`` against stub artifacts, without a device: a build
    that fits fewer blocks per CU than the grid needs is refused, naming the
    build, and one that fits as many passes. The needed counts are worked out
    by hand for 256 and 512 CUs."""
    from aiter.ops.flydsl.quick_allreduce import _check_sp_residency

    def launch(*fits):
        return types.SimpleNamespace(
            func=types.SimpleNamespace(__name__="launch_residency_stub"),
            _mem_cache={
                i: types.SimpleNamespace(max_blocks_per_cu=lambda n=n: n)
                for i, n in enumerate(fits)
            },
        )

    # (blocks per CU that each artifact fits, grid, CUs, whether it must pass)
    cases = (
        ((4,), 1024, 256, True),  # needs 4
        ((5,), 1024, 256, True),
        ((3,), 1024, 256, False),
        ((4, 3), 1024, 256, False),  # every artifact counts, in either order
        ((3, 4), 1024, 256, False),
        ((4,), 1025, 256, False),  # one block over rounds up: needs 5
        ((5,), 1025, 256, True),
        ((1,), 256, 256, True),  # needs 1
        ((1,), 257, 256, False),  # needs 2
        ((2,), 1024, 512, True),  # needs 2
        ((2,), 1025, 512, False),  # needs 3
    )
    for fits, grid, cus, passes in cases:
        try:
            _check_sp_residency(launch(*fits), grid, cus)
        except RuntimeError as exc:
            refused, named = True, "residency_stub" in str(exc)
        else:
            refused, named = False, True
        if refused == passes or not named:
            raise AssertionError(
                f"_check_sp_residency: artifacts fitting {fits} blocks per CU, "
                f"grid {grid} on {cus} CUs: "
                f"{'refused' if refused else 'accepted'}, "
                f"{'naming' if named else 'not naming'} the build"
            )


def _preflight(rank: int, tp: int, device, gloo) -> dict:
    """One rank's side of the single-phase preflight checks.

    Each case builds a fresh engine and makes rank 1 differ from the others;
    the outcome of every rank's call is returned for ``_assert_preflight``. The
    cases that must fail run with a stub that raises at any launch, so a guard
    that fails shows up as an error and not as a persistent kernel waiting on a
    peer; only the retry and the steady-state calls launch. A preflight that
    does not vote leaves the others waiting on rank 1 in a gloo
    collective, which ends at gloo's own timeout (30 minutes by default) or at
    ``FLYDSL_QR_TIMEOUT`` (``_run_pool``), whichever comes first.
    """
    import torch.distributed as dist

    from aiter.ops.flydsl import FlyQuickAllReduce
    from aiter.ops.flydsl import quick_allreduce as host

    odd = rank == 1
    rows, shard_rows = 32 * tp, 32

    def engine():
        return closing(
            FlyQuickAllReduce(
                group=gloo,
                device=device,
                rank=rank,
                world_size=tp,
                algorithm="mesh",
                ladder=_sp_ladder(_PINNED_CAP),
            )
        )

    zeros = partial(_zeros_rows, device=device)

    def outcome(fly, call) -> dict:
        try:
            with _no_launch(fly):
                call()
        except Exception as exc:  # noqa: BLE001 -- recorded, checked by the caller
            error, text = type(exc).__name__, str(exc)
        else:
            error, text = None, ""
        return {"error": error, "text": text, "ready": fly._sp_ready}

    res = {}
    # Valid on every rank, then valid on each but of another size on rank 1:
    # only the comparison of the sizes can tell, and the engine, ready after
    # the first call, must stop being ready.
    with engine() as fly:
        res["first"] = outcome(
            fly, lambda: fly.compile_sp(zeros(rows), zeros(shard_rows))
        )
        rows_here = 2 * rows if odd else rows
        res["sizes"] = outcome(
            fly,
            lambda: fly.compile_sp(zeros(rows_here), zeros(rows_here // tp)),
        )
        res["sizes"]["capture_refused"] = _cold_capture_refused(fly, tp, device)
    # Tensors that rank 1 alone cannot launch: through compile_sp, and
    # through the first eager call, which runs the same preflight.
    dtype = torch.float16 if odd else torch.bfloat16
    with engine() as fly:
        res["compile_invalid"] = outcome(
            fly, lambda: fly.compile_sp(zeros(rows, dtype), zeros(shard_rows))
        )
    with engine() as fly:
        res["lazy_invalid"] = outcome(
            fly, lambda: fly.reduce_scatter(zeros(rows, dtype), zeros(shard_rows))
        )
        # The same engine, all ranks agreeing: the call passes the preflight
        # (which checks the residency of both builds) and is correct.
        x = _make_inp(
            rows, _REFUSE_HIDDEN, rank=rank, salt=40, fill="normal", device=device
        )
        out, full = zeros(shard_rows), zeros(rows)
        with mock.patch.object(
            host, "_check_sp_residency", wraps=host._check_sp_residency
        ) as residency:
            fly.reduce_scatter(x, out)
            torch.cuda.synchronize()
        ref = x.float().clone()
        dist.all_reduce(ref)
        eng = fly._by_cfg[(1, BLOCK)]
        calls = residency.call_args_list
        res["retry"] = {
            "ready": fly._sp_ready,
            "nmse": _nmse(out.float(), ref[rank * shard_rows :][:shard_rows]),
            # (grid, CUs) of each check, and whether the checks were made on
            # the reduce-scatter build and then the all-gather build
            "residency_args": [c.args[1:] for c in calls],
            "residency_builds": [
                c.args[0] is fly._sp_launch[mode]
                for c, mode in zip(calls, (host.MODE_RS, host.MODE_AG))
            ],
            "grid_and_cus": (eng.grid, fly._cu_count),
            "cu_count_matches_device": fly._cu_count
            == torch.cuda.get_device_properties(device).multi_processor_count,
        }
        # Ready: the launches no longer vote.
        with mock.patch.object(
            dist, "all_gather_object", wraps=dist.all_gather_object
        ) as votes:
            fly.reduce_scatter(x, out)
            fly.all_gather(out, full)
            torch.cuda.synchronize()
        res["steady_votes"] = votes.call_count
    # A build, or the residency check of one, that fails on rank 1 alone:
    # only the vote can tell the others.
    for case, name in (
        ("build_local", "preload_launcher"),
        ("residency_local", "_check_sp_residency"),
    ):
        with engine() as fly, ExitStack() as stack:
            if odd:
                stack.enter_context(
                    mock.patch.object(host, name, side_effect=RuntimeError(case))
                )
            res[case] = outcome(
                fly, lambda: fly.compile_sp(zeros(rows), zeros(shard_rows))
            )
    # Different modes as the first call: valid on its own rank.
    with engine() as fly:
        full, shard = zeros(rows), zeros(shard_rows)
        call = (
            (lambda: fly.all_gather(shard, full))
            if odd
            else (lambda: fly.reduce_scatter(full, shard))
        )
        res["modes"] = outcome(fly, call)
    dist.barrier()
    return res


def _run_rank(rank: int, tp: int, init_method: str, grid_cap: int, sweep) -> dict:
    """One rank of the run at *tp*: every check but the slow reader, in one
    process group. The validity pass runs at *grid_cap* and at the cap-64 grid,
    then the timed pass over the (tokens, hidden) pairs of *sweep* if any, the
    extras, and last the preflight cases, whose calls fail on purpose."""
    import torch.distributed as dist

    device, gloo = _init_rank(rank, tp, init_method)
    validity = partial(_validity, rank, tp, device, gloo)
    res = {}
    try:
        res["validity"] = {
            cap: validity(
                _VALIDITY_SHAPES[tp], fills=_FILLS, grid_cap=cap, time_it=False
            )
            for cap in dict.fromkeys((grid_cap, _PINNED_CAP))
        }
        if sweep:
            res["sweep"] = validity(
                sweep, fills=_FILLS[:1], grid_cap=grid_cap, time_it=True
            )
        res["extras"] = _extras(rank, tp, device, gloo)
        res["preflight"] = _preflight(rank, tp, device, gloo)
    finally:
        dist.destroy_process_group()
    return res


def _preflight_failures(where, res, case, error, needle) -> list[str]:
    """What is wrong with the outcome of *case*: it must be *error*, naming
    *needle*, and leave the engine not ready."""
    got, fails = res[case], []
    if got["error"] != error or needle not in got["text"]:
        fails.append(
            f"{where}: {case}: expected {error} naming {needle!r}, got "
            f"{got['error']}: {got['text'][:240]}"
        )
    if got["ready"]:
        fails.append(f"{where}: {case}: still ready after the failure")
    return fails


def _assert_preflight(ranks, *, world_size) -> None:
    fails = []
    for rank, res in enumerate(ranks):
        where = f"tp={world_size} rank {rank}"
        if res["first"]["error"] or not res["first"]["ready"]:
            fails.append(f"{where}: a valid compile_sp did not pass: {res['first']}")
        fails += _preflight_failures(where, res, "sizes", "RuntimeError", "full_bytes")
        if not res["sizes"]["capture_refused"]:
            fails.append(f"{where}: capture after a failed preflight was not refused")
        for case in ("compile_invalid", "lazy_invalid"):
            # rank 1 raises its own exception, the others name it
            args = (
                ("ValueError", "bf16")
                if rank == 1
                else ("RuntimeError", "rank 1: ValueError")
            )
            fails += _preflight_failures(where, res, case, *args)
        for case in ("build_local", "residency_local"):
            # a failure on rank 1 alone: rank 1 raises it, the others name it
            args = (
                ("RuntimeError", case)
                if rank == 1
                else ("RuntimeError", f"rank 1: RuntimeError: {case}")
            )
            fails += _preflight_failures(where, res, case, *args)
        fails += _preflight_failures(where, res, "modes", "RuntimeError", "kind")
        retry = res["retry"]
        # written so that a NaN fails
        if not retry["nmse"] <= NMSE_MAX:
            fails.append(f"{where}: retry NMSE {retry['nmse']}")
        if not retry["ready"]:
            fails.append(f"{where}: not ready after a preflight that passed")
        if retry["residency_args"] != [retry["grid_and_cus"]] * 2:
            fails.append(
                f"{where}: residency checked with {retry['residency_args']}, "
                f"want both builds at {retry['grid_and_cus']}"
            )
        if retry["residency_builds"] != [True, True]:
            fails.append(
                f"{where}: residency checks were not made on the reduce-scatter "
                f"and then the all-gather build: {retry['residency_builds']}"
            )
        if not retry["cu_count_matches_device"]:
            fails.append(f"{where}: the CU count in use is not the device's")
        if res["steady_votes"]:
            fails.append(f"{where}: {res['steady_votes']} votes on ready launches")
    if fails:
        raise AssertionError("; ".join(fails))


# The kernel text the stall hook goes between: the data wait of the single-phase
# loop (the first all-gather-phase wait, followed by the mode switch).
_STALL_ANCHOR = (
    "                _wait_release(PHASE_ALL_GATHER, color)\n"
    "                if const_expr(mode == MODE_RS):\n"
)


def _slow_reader_source(src: str) -> str:
    """*src*, the kernel source, with one edit: rank ``_STALL_RANK`` sleeps between
    the data wait of the single-phase loop and its reads. The anchor must occur
    once, so a kernel edit that moves or repeats it fails here instead of testing
    nothing."""
    found = src.count(_STALL_ANCHOR)
    if found != 1:
        raise AssertionError(f"the stall hook's anchor occurs {found} times, want 1")
    wait, switch = _STALL_ANCHOR.splitlines(keepends=True)
    hook = (
        f"                if const_expr(self_rank == {_STALL_RANK}):\n"
        f"                    for _ in range_constexpr({_STALL_ITERS}):\n"
        "                        rocdl.s_sleep(127)\n"
    )
    return src.replace(_STALL_ANCHOR, wait + hook + switch)


def _load_stall_kernel(directory: str):
    """The kernel module of this tree, loaded from a copy of its source in
    *directory* with the stall hook, under another module name; the module the
    engines normally build from stays as it is. FlyDSL reads the source file of
    the factory while it builds, so the copy must stay until the last build."""
    from aiter.ops.flydsl.kernels.comm import quick_allreduce_mesh as kern

    with open(kern.__file__) as f:
        src = _slow_reader_source(f.read())
    path = os.path.join(directory, "quick_allreduce_mesh_slow_reader.py")
    with open(path, "w") as f:
        f.write(src)
    name = f"{kern.__package__}.quick_allreduce_mesh_slow_reader"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _digest(t: torch.Tensor) -> str:
    return hashlib.sha256(_bits(t).cpu().numpy().tobytes()).hexdigest()


def _own_cache_entries(cache: str) -> int | None:
    """How many compiled kernels FlyDSL wrote to the directory *cache*, or
    ``None`` when its disk cache is off (nothing can be served stale then)."""
    from flydsl.utils import env as flydsl_env

    if not flydsl_env.runtime.enable_cache:
        return None
    return len(glob.glob(os.path.join(cache, "*", "*.pkl")))


def _slow_reader_burst(fly, op: str, rank: int, tp: int, device) -> dict:
    """Isolated outputs of two inputs, then ``_STALL_LAUNCHES`` launches of *op*
    back to back, alternating between the inputs, each into its own output
    buffer, with no host sync until the last. Returns the digests of the
    isolated outputs, how many launches differ from the isolated output of their
    input, the time per launch and how many isolated outputs are not finite."""
    import torch.distributed as dist

    n_in, n_out = _op_rows(op, _STALL_ROWS, tp)
    call = getattr(fly, _OP_METHODS[op])
    ins = [
        _make_inp(
            n_in, _REFUSE_HIDDEN, rank=rank, salt=7 + k, fill="normal", device=device
        )
        for k in range(2)
    ]
    isolated = []
    for inp in ins:
        out = torch.empty((n_out, _REFUSE_HIDDEN), dtype=torch.bfloat16, device=device)
        dist.barrier()
        call(inp, out)
        torch.cuda.synchronize()
        isolated.append(out)
    outs = [
        torch.empty((n_out, _REFUSE_HIDDEN), dtype=torch.bfloat16, device=device)
        for _ in range(_STALL_LAUNCHES)
    ]
    dist.barrier()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for i, out in enumerate(outs):
        call(ins[i % 2], out)
    torch.cuda.synchronize()
    us = (time.perf_counter() - start) / _STALL_LAUNCHES * 1e6
    return {
        "digests": [_digest(t) for t in isolated],
        "mismatches": sum(
            not torch.equal(_bits(out), _bits(isolated[i % 2]))
            for i, out in enumerate(outs)
        ),
        "us": us,
        "nonfinite": _nonfinite(*isolated),
    }


def _run_rank_slow_reader(rank: int, tp: int, init_method: str, variant: str) -> dict:
    """One rank of the slow-reader test: back-to-back reduce-scatters and
    all-gathers on a one-rung cap-64 engine (several tiles per block). *variant*
    ``"reference"`` builds the shipped kernel, ``"stall"`` the copy with the hook,
    under its own FlyDSL cache, for the whole life of the engine (the single-phase
    builds are made on first use)."""
    import torch.distributed as dist

    from aiter.ops.flydsl import FlyQuickAllReduce

    host = importlib.import_module("aiter.ops.flydsl.quick_allreduce")
    device, gloo = _init_rank(rank, tp, init_method)
    res = {"own_cache_entries": None}
    try:
        with ExitStack() as stack:
            if variant == "stall":
                directory = stack.enter_context(
                    tempfile.TemporaryDirectory(prefix="flydsl_slow_reader_")
                )
                cache = os.path.join(directory, "cache")
                os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = cache
                stack.enter_context(
                    mock.patch.object(
                        host,
                        "make_quick_allreduce_mesh_kernel",
                        _load_stall_kernel(directory).make_quick_allreduce_mesh_kernel,
                    )
                )
            fly = stack.enter_context(
                closing(
                    FlyQuickAllReduce(
                        group=gloo,
                        device=device,
                        rank=rank,
                        world_size=tp,
                        algorithm="mesh",
                        ladder=_sp_ladder(_PINNED_CAP),
                    )
                )
            )
            fly.compile_sp(
                _zeros_rows(_STALL_ROWS, device=device),
                _zeros_rows(_STALL_ROWS // tp, device=device),
            )
            if variant == "stall":
                res["own_cache_entries"] = _own_cache_entries(cache)
            dist.barrier()
            for op in ("rs", "ag"):
                res[op] = _slow_reader_burst(fly, op, rank, tp, device)
                torch.cuda.empty_cache()
            dist.barrier()
    finally:
        dist.destroy_process_group()
    return res


def _check_slow_reader(tps) -> None:
    """The slow-reader test, when TP2 is among the world sizes *tps* (the hook
    delays rank 1 of two; ``--tp`` names what runs, so it is not run otherwise)."""
    if 2 not in tps:
        return
    ranks = {
        variant: _run_pool(
            2, _run_rank_slow_reader, timeout=SLOW_READER_TIMEOUT_S, variant=variant
        )
        for variant in ("reference", "stall")
    }
    _assert_slow_reader(ranks["reference"], ranks["stall"], world_size=2)


def _assert_slow_reader(reference, stall, *, world_size) -> None:
    fails = []
    for rank in range(world_size):
        for op in ("rs", "ag"):
            where = f"slow reader tp={world_size} rank {rank} {op}"
            ref, got = reference[rank][op], stall[rank][op]
            for name, res in (("unpatched", ref), ("stalled", got)):
                if res["mismatches"]:
                    fails.append(
                        f"{where}: {name}: {res['mismatches']} of {_STALL_LAUNCHES} "
                        "launches differ from the isolated output of their input"
                    )
                if res["nonfinite"]:
                    fails.append(
                        f"{where}: {name}: {res['nonfinite']} isolated outputs are "
                        "not finite"
                    )
            if got["digests"] != ref["digests"]:
                fails.append(
                    f"{where}: the isolated outputs of the stalled kernel differ "
                    "from the unpatched kernel's"
                )
    for rank in range(world_size):
        if stall[rank]["own_cache_entries"] == 0:
            fails.append(
                f"slow reader tp={world_size} rank {rank}: the stalled build wrote "
                "nothing to its own FlyDSL cache, so it was not built under it"
            )
    for op in ("rs", "ag"):
        base = max(reference[rank][op]["us"] for rank in range(world_size))
        slow = min(stall[rank][op]["us"] for rank in range(world_size))
        if slow < base + _STALL_MIN_EXTRA_US:
            fails.append(
                f"slow reader tp={world_size} {op}: a stalled launch takes {slow:.1f} "
                f"us, an unpatched one {base:.1f} us: less than {_STALL_MIN_EXTRA_US} "
                "us apart, so the stall did not take effect"
            )
    if fails:
        raise AssertionError("; ".join(fails))


def _run_pool(world_size, worker, *, timeout=None, **kwds):
    """Run *worker* on every rank of a fresh spawn pool; its results by rank.
    The pool ends after ``FLYDSL_QR_TIMEOUT`` seconds (default 3600), or after
    *timeout* if that is shorter."""
    if world_size not in SUPPORTED_WORLDS:
        raise ValueError(f"unsupported world_size={world_size}")
    n_gpu = torch.cuda.device_count()
    if n_gpu < world_size:
        raise RuntimeError(f"FlyQuickAllReduce needs {world_size} GPUs, have {n_gpu}")
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    limit = float(os.environ.get("FLYDSL_QR_TIMEOUT", "3600"))
    if timeout is not None:
        limit = min(limit, timeout)
    # A local spawn context: the ranks need spawn (CUDA), the process need not
    # have its global start method changed for it.
    pool = get_context("spawn").Pool(processes=world_size)
    try:
        results = [
            pool.apply_async(
                worker,
                kwds={
                    "rank": rank,
                    "tp": world_size,
                    "init_method": init_method,
                    **kwds,
                },
            )
            for rank in range(world_size)
        ]
        ranks = [fut.get(timeout=limit) for fut in results]
    except Exception:
        pool.terminate()
        raise
    else:
        pool.close()
    finally:
        pool.join()
    return ranks


def _assert_validity(ranks, *, world_size, label) -> None:
    fails = []
    for rank, rows in enumerate(ranks):
        for row in rows:
            where = (
                f"{label} tp={world_size} rank {rank} tokens={row['tokens']} "
                f"hidden={row['hidden']} fill={row['fill']}"
            )
            if row["fill"] == "zeros":
                # NMSE is 0 / 0 here: the all-zero check is the accuracy gate
                if not row["rs_zero"]:
                    fails.append(
                        f"{where}: RS of all-zero partials is not zero "
                        f"(int16 bit patterns {row['rs_zero_bits']})"
                    )
                if not row["ag_zero"]:
                    fails.append(
                        f"{where}: AG of all-zero shards is not zero "
                        f"(int16 bit patterns {row['ag_zero_bits']})"
                    )
            else:
                # written so that a NaN fails
                if not row["rs_nmse"] <= NMSE_MAX:
                    fails.append(f"{where}: RS NMSE {row['rs_nmse']:.3e} > {NMSE_MAX}")
                if not row["ag_nmse"] <= NMSE_MAX:
                    fails.append(f"{where}: AG NMSE {row['ag_nmse']:.3e} > {NMSE_MAX}")
                if row["ag_own_equal_frac"] > 0.3:
                    fails.append(
                        f"{where}: own AG block equals its input "
                        f"({row['ag_own_equal_frac']:.2f}); no codec round trip"
                    )
            for mode in ("rs", "ag"):
                if row[f"{mode}_err"] >= CLOSE_ERR_RATIO:
                    fails.append(
                        f"{where}: {mode.upper()} checkAllclose err "
                        f"{row[f'{mode}_err']:.3f} >= {CLOSE_ERR_RATIO}"
                    )
            if not row["rs_clean"]:
                fails.append(f"{where}: RS modified its input or wrote past its output")
            if not row["ag_clean"]:
                fails.append(f"{where}: AG modified its input or wrote past its output")
            if not row["rs_owner_independent"]:
                fails.append(
                    f"{where}: a row's RS value depends on the rank that owns it"
                )
            if not row["ag_ranks_equal"]:
                fails.append(f"{where}: AG output differs between ranks")
            if row["back_to_back_mismatches"]:
                fails.append(
                    f"{where}: {row['back_to_back_mismatches']} delayed "
                    "back-to-back outputs differ from their isolated result"
                )
            if row["b2b_nonfinite"]:
                fails.append(
                    f"{where}: {row['b2b_nonfinite']} of the two reference outputs "
                    "of the back-to-back launches are not finite"
                )
    if fails:
        raise AssertionError("; ".join(fails))


def _assert_extras(ranks, *, world_size) -> None:
    fails = []
    # a rank whose peer failed to capture never replays: only the capture error
    # is reported then
    any_capture_error = any(res["graph"]["capture_error"] for res in ranks)
    for rank, res in enumerate(ranks):
        where = f"tp={world_size} rank {rank}"
        graph = res["graph"]
        if graph["capture_error"]:
            fails.append(f"{where}: graph capture failed: {graph['capture_error']}")
        elif not any_capture_error:
            if graph["replay_mismatches"]:
                fails.append(
                    f"{where}: {graph['replay_mismatches']} graph replay outputs "
                    "differ from an eager run of the same inputs"
                )
            # each value is tested on its own so that a NaN fails: max() skips a
            # NaN, or returns it, by its position
            bad = [v for v in graph["replay_nmse"] if not v <= NMSE_MAX]
            if bad:
                fails.append(f"{where}: graph replay NMSE {bad} > {NMSE_MAX}")
            if not graph["compile_capture_refused"]:
                fails.append(f"{where}: compile_sp inside a capture was not refused")
            if len(graph["replay_nmse"]) != 2 * _GRAPH_REPLAYS:
                fails.append(
                    f"{where}: {len(graph['replay_nmse'])} graph replay NMSE values, "
                    f"want {2 * _GRAPH_REPLAYS}"
                )
        if not graph["compile_sp_untouched"]:
            fails.append(f"{where}: compile_sp wrote to its tensors")
        for name in ("interleave_pinned", "interleave_shipped"):
            if res[name]["mismatches"]:
                fails.append(
                    f"{where}: {name}: {res[name]['mismatches']} of "
                    f"{res[name]['launches']} outputs differ from their isolated result"
                )
            if res[name]["nonfinite"]:
                fails.append(
                    f"{where}: {name}: {res[name]['nonfinite']} isolated outputs "
                    "are not finite"
                )
        if not res["cold_capture_refused"]:
            fails.append(f"{where}: capture without compile_sp was not refused")
        for case, refused in res["capture_elsewhere_refused"].items():
            if not refused:
                fails.append(f"{where}: a capture open on {case} was not refused")
    if fails:
        raise AssertionError("; ".join(fails))


def _sweep_row(cells, tp) -> dict:
    """The summary row of one (tokens, hidden) pair of the sweep, from its row
    on every rank: the slowest rank's time and the worst rank's error."""
    tokens, hidden = cells[0]["tokens"], cells[0]["hidden"]
    nbytes = tokens * hidden * 2
    # (tp - 1) adds per element of the reduce-scatter sum, none in the
    # all-gather; codec ALU work is not counted. TB/s counts the full tensor.
    flops = tokens * hidden * (tp - 1)
    us_rs = max(c["us_rs"] for c in cells)
    us_ag = max(c["us_ag"] for c in cells)
    return {
        "tokens": tokens,
        "hidden": hidden,
        "dtype": torch.bfloat16,
        "tp": tp,
        "grid_cap": cells[0]["grid_cap"],
        "gfx": ARCH,
        "flydsl rs us": us_rs,
        "flydsl rs TFLOPS": (flops / us_rs / 1e6) if us_rs else 0.0,
        "flydsl rs TB/s": (nbytes / us_rs / 1e6) if us_rs else 0.0,
        "flydsl rs err": max(c["rs_err"] for c in cells),
        "flydsl rs nmse": max(c["rs_nmse"] for c in cells),
        "flydsl ag us": us_ag,
        "flydsl ag TB/s": (nbytes / us_ag / 1e6) if us_ag else 0.0,
        "flydsl ag err": max(c["ag_err"] for c in cells),
        "flydsl ag nmse": max(c["ag_nmse"] for c in cells),
    }


def main():
    if ARCH not in SUPPORTED_ARCHS:
        aiter.logger.warning("FlyQuickAllReduce unsupported on %s; skipping", ARCH)
        return
    n_gpu = torch.cuda.device_count()
    parser = argparse.ArgumentParser(
        description="FlyDSL INT4 reduce-scatter / all-gather"
    )
    # --tp and --full; bf16 only, so no dtype argument. The default run is one
    # process group at _DEFAULT_TP. A world size that is named but cannot run
    # is an error.
    add_multigpu_args(
        parser,
        tp_choices=SUPPORTED_WORLDS,
        dtypes=None,
        tp_flags=("--tp",),
        default_max_tp=_DEFAULT_TP,
    )
    parser.add_argument(
        "-s",
        "--mnk",
        type=lambda v: tuple(int(p) for p in v.split(",")),
        nargs="*",
        default=None,
        help="Run the timed sweep over these (tokens, hidden) pairs, or over\n"
        f"{list(_SWEEP_SHAPES)} when none is given. No sweep without -s.\n"
        "    e.g.: -s 8192,2560",
    )
    parser.add_argument("--grid-cap", type=int, default=DEFAULT_GRID_CAP)
    args = parser.parse_args()
    if any(len(mnk) != 2 for mnk in args.mnk or ()):
        parser.error("-s takes tokens,hidden pairs")

    tps, _ = resolve_multigpu_args(args, gfx=ARCH, n_gpu=n_gpu)
    tps = fab.select_world_sizes(
        args.tp or tps,
        explicit=bool(args.tp),
        n_gpu=n_gpu,
        supported=SUPPORTED_WORLDS,
    )
    _check_residency_stub()
    if args.full:
        # First: a defect of the slot-reuse handshake is reported here, by its
        # outputs, before a phase that can hang on it is reached.
        _check_slow_reader(tps)

    shapes = [] if args.mnk is None else args.mnk or list(_SWEEP_SHAPES)
    df = []
    for tp in tps:
        sweep = []
        for tokens, hidden in shapes:
            if tokens % tp or (tokens * hidden * 2) % TILE_BYTES:
                aiter.logger.warning(
                    "skipping %sx%s: not a whole number of tiles at tp=%s",
                    tokens,
                    hidden,
                    tp,
                )
            else:
                sweep.append((tokens, hidden))
        ranks = _run_pool(tp, _run_rank, grid_cap=args.grid_cap, sweep=sweep)
        for cap in ranks[0]["validity"]:
            _assert_validity(
                [res["validity"][cap] for res in ranks],
                world_size=tp,
                label=f"validity cap={cap}",
            )
        _assert_extras([res["extras"] for res in ranks], world_size=tp)
        _assert_preflight([res["preflight"] for res in ranks], world_size=tp)
        if sweep:
            rows = [res["sweep"] for res in ranks]
            _assert_validity(rows, world_size=tp, label="sweep")
            df += [_sweep_row(cells, tp) for cells in zip(*rows, strict=True)]
    if df:
        aiter.logger.info(
            "flydsl quick reduce-scatter / all-gather INT4 summary (markdown):\n%s",
            pd.DataFrame(df).to_markdown(index=False),
        )


if __name__ == "__main__":
    freeze_support()
    main()
