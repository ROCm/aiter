# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Correctness and performance coverage for the two-launch FlyDSL GDN prefill.

Each case runs ``gdn_two_pass_prefill_fwd`` on an fp32 or a bf16 state pool, with
q/k/v taken as strided views of one packed projection, and checks it seven ways:

  loaded    every slot loaded, against an fp32 token-by-token recurrence: the
            output, the final states and the tracked chunk-boundary states
  snapshot  the tracked states bit for bit: equal to the kernel's own final
            states on the sequences cut there, and, on an fp32 pool, a prefill
            resumed from them gives the rest of the output and the same final states
  pools     on a bf16 pool, bit for bit what an fp32 pool of the same values gives,
            the final states rounded once
  rows      the snapshots written to rows of the pool itself, bit for bit
  isolated  bit for bit the same with NaN in every token of the other sequences
  skipped   new sequences (NaN in their slots, has_initial_state False) and
            padding rows (slot -1, NaN in their tokens) in one batch
  staged    accuracy and time beside the multi-kernel path on the same pool

Every buffer the wrapper allocates starts as NaN, its scratch included, so that
an element read or returned without being written fails the comparison. The
comment at each check names a fault in the kernel that it catches.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
from types import SimpleNamespace
from unittest import mock

import pandas as pd
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import aiter
from aiter.aot.flydsl.gdn_fused_prefill import DEFAULT_SHAPES
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl import gdn_two_pass_prefill as op
from aiter.ops.flydsl.gdn_two_pass_prefill import (
    gdn_two_pass_prefill_fwd,
    gdn_two_pass_prefill_supported,
)
from aiter.test_common import benchmark, checkAllclose, run_perftest

# CI runs this file as a script, which puts only op_tests/ on sys.path.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from op_tests.test_gdn_fused_prefill import (
    BT,
    SEQ_REL_L2_TOL,
    SLOTS,
    VS_MULTI_KERNEL_SLACK,
    FusedShape,
    K,
    V,
    _assert_accurate,
    _make_inputs,
    _opt_vk_candidate,
    _rel_l2,
    _seq_errors,
    run_torch_reference,
)

torch.set_default_device("cuda")

# Absolute part of the bound on an element's error, beside 1 % of its value. States
# reach about 1 here and outputs 0.1.
STATE_ABS_TOL = 1e-2
O_ABS_TOL = 1e-3

# Around the 16-token blocks, the 64-token chunks, and the two or three chunks the
# walk unrolls. A batch of one sequence is another binary than a larger one.
SEAMS = (1, 2, 15, 16, 17, 63, 64, 65, 127, 128, 129, 191, 192, 193, 255, 256, 257)
SHAPES = {
    **{f"seam_{t}": FusedShape((t,), 16, 48) for t in SEAMS},
    **{f"seams_{i}": FusedShape(SEAMS[i::3], 16, 48) for i in range(3)},
    # Every head shape of the single-launch kernel's AOT list, which has this one's.
    **{
        f"h{h}_hg{hg}_{name}": FusedShape(seq_lens, hg, h)
        for shapes in DEFAULT_SHAPES.values()
        for h, hg in shapes
        for name, seq_lens in (("one", (333,)), ("many", (300, 64, 1, 193)))
    },
    # More than 256 sequences are another binary: a deeper search of the sequence a
    # chunk belongs to.
    "sequences_260": FusedShape(tuple(i * 5 % 67 + 1 for i in range(260)), 2, 4),
    "dense_16k": FusedShape((16384,), 16, 48),
    # The narrow walk fits one sequence, or four when told that one is long.
    "long_mixed": FusedShape((8192, 512, 1000, 65), 16, 48),
}
# The walk's width and its grouping by XCD on 256 CUs, a batch per condition of the
# choice: (H, Hg, lengths), then what a call takes without max_seqlen and with it.
ONE_LONG = (14336, *(256,) * 8)
WALKS = (
    ((48, 16, (16384,)), (32, True), (32, True)),
    ((32, 16, (8192, 8192)), (32, True), (32, True)),
    ((32, 8, (8192, 8192)), (32, False), (32, False)),
    ((8, 4, ONE_LONG), (64, False), (32, False)),
)
# Batches at the limits of supported: (H, Hg, tokens, pool slots), whether it fits.
LIMITS = (
    ((8, 2, BT, 2**14 - 1), True),
    ((8, 2, BT, 2**14), False),  # 2^31 elements
    ((24, 8, BT * 10919, 1), True),
    # The walk's last round of chunks ends past 4 GiB of output.
    ((24, 8, BT * 10920 + 1, 1), False),
    # The LDS of the first kernel.
    ((21, 1, BT, 1), True),
    ((22, 1, BT, 1), False),
)


@contextlib.contextmanager
def _nan_filled_allocations():
    """torch.empty and new_empty return NaN inside it."""
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(False)


def _inputs(shape: FusedShape, state_dtype=torch.float32):
    """``_make_inputs`` with a pool of ``state_dtype`` and track rows of every kind."""
    *tensors, cu, pool, idx, _ = _make_inputs(shape)
    n = len(shape.seq_lens)
    if n > SLOTS // 2:  # its slots would repeat
        pool = 0.05 * torch.randn(n + 1, *pool.shape[1:], dtype=torch.float32)
        idx = torch.arange(n, 0, -1, dtype=torch.int32)
    # States a bf16 value cannot hold, so that one rounded on the way differs.
    if state_dtype is torch.float32:
        pool = pool.float() * (1 + 2.0**-12)
    pool = pool.to(state_dtype)
    # A middle chunk, the last one, one past the end and none, in turn.
    track_idx = []
    for i, length in enumerate(shape.seq_lens):
        chunks = (length + BT - 1) // BT
        track_idx.append((chunks // 2, chunks - 1, chunks, -1)[(i + length) % 4])
    return *tensors, cu, pool, idx, torch.tensor(track_idx, dtype=torch.int32)


def _same_bits(a, b):
    dtype = {2: torch.int16, 4: torch.int32}[a.element_size()]
    return torch.equal(a.contiguous().view(dtype), b.contiguous().view(dtype))


def _assert_close(name, pairs):
    """No element off by more than the bounds, which a relative L2 can hide."""
    for what, got, want, atol in pairs:
        err = checkAllclose(
            want.float(), got.float(), rtol=1e-2, atol=atol, msg=f"{name} {what}: "
        )
        assert err == 0, f"{name}: {what} differs in {err:.1e} of its elements"


def _part(inputs, cu, starts, stops):
    """The tokens [starts[i], stops[i]) of each sequence as a batch: the
    inputs, their offsets and where the tokens were."""
    rows = [
        torch.arange(int(cu[i]) + a, int(cu[i]) + b)
        for i, (a, b) in enumerate(zip(starts, stops))
    ]
    offsets = [0]
    for row in rows:
        offsets.append(offsets[-1] + row.numel())
    where = torch.cat(rows)
    part_cu = torch.tensor(offsets, dtype=torch.int32)
    return [x[:, where] for x in inputs], part_cu, where


def _check_snapshot(name, inputs, cu, pool0, idx, track, tracked, o, pool, run):
    """``track[i]``, for each i -> chunk of ``tracked``, bit for bit."""
    lens = cu.diff().tolist()
    # Up to the tracked chunks. A sequence without a chunk before its own, or
    # without one at all, stays whole.
    cut = {i: BT * c for i, c in tracked.items() if c > 0}
    stops = [cut.get(i, length) for i, length in enumerate(lens)]
    part, part_cu, _ = _part(inputs, cu, [0] * len(lens), stops)
    prefix = pool0.clone()
    run(prefix, inputs=part, cu_seqlens=part_cu)
    for i, chunk in tracked.items():
        want = (prefix if chunk > 0 else pool0)[int(idx[i])]
        # Fails if the snapshot is rounded to bf16 on an fp32 pool, or is of the chunk
        # beside.
        got = track[i].to(pool.dtype)
        assert _same_bits(got, want), f"{name}: snapshot {i} is not the prefix's"
    if pool.dtype is torch.bfloat16:
        return  # the walk goes on with the fp32 state, not with what the pool holds

    # From the tracked chunks on, the other sequences from their start.
    starts = [cut.get(i, 0) for i in range(len(lens))]
    part, part_cu, where = _part(inputs, cu, starts, lens)
    resumed = pool0.clone()
    for i in tracked:
        resumed[int(idx[i])] = track[i]
    o_rest = run(resumed, inputs=part, cu_seqlens=part_cu)
    # Fails if the state is rounded to bf16 when it is loaded or stored.
    assert _same_bits(o_rest, o[:, where]), f"{name}: resumed output differs"
    assert _same_bits(resumed, pool), f"{name}: resumed final states differ"


@benchmark()
def test_gdn_two_pass_prefill(name, seq_lens, hg, h, state_dtype):
    shape = FusedShape(tuple(seq_lens), hg, h)
    q, k, v, g, beta, cu, pool0, idx, track_idx = _inputs(shape, state_dtype)
    inputs = (q, k, v, g, beta)
    n = len(seq_lens)
    assert gdn_two_pass_prefill_supported(*inputs, pool0), f"{name}: unsupported"

    def run(pool, inputs=inputs, cache_indices=idx, cu_seqlens=cu, **kwargs):
        with _nan_filled_allocations():
            return gdn_two_pass_prefill_fwd(
                *inputs,
                ssm_states=pool,
                cache_indices=cache_indices,
                cu_seqlens=cu_seqlens,
                **kwargs,
            )

    def nan_rows():
        return torch.full((n, h, V, K), float("nan"), dtype=torch.float32)

    # ---- loaded ----
    o_ref, final_ref, track_ref = run_torch_reference(
        *inputs, cu, pool0, idx, track_idx
    )
    tracked = {i: int(track_idx[i]) for i in range(n) if track_ref[i] is not None}
    pool, track = pool0.clone(), nan_rows()
    o = run(pool, track_state=track, track_chunk_idx=track_idx)
    # Fails if a term of the recurrence is left out, if a chunk past a sequence's
    # end takes the next one's factors, or if the kernel assumes 48 value heads.
    assert torch.isfinite(o).all(), f"{name}: non-finite output"
    o_errs, s_errs, max_abs = _seq_errors(o, o_ref, pool, final_ref, cu, idx, range(n))
    _assert_accurate(name, o_errs, s_errs, max_abs)
    # Fails if the state is stored one chunk early or late.
    track_errs = [_rel_l2(track[i], track_ref[i]) for i in tracked]
    err_track = max(track_errs, default=float("nan"))
    assert all(e < SEQ_REL_L2_TOL for e in track_errs), f"{name}: track {err_track:.3e}"
    live = idx.long()
    pairs = [("o", o, o_ref, O_ABS_TOL)]
    pairs.append(("states", pool[live], final_ref, STATE_ABS_TOL))
    pairs += [(f"track {i}", track[i], track_ref[i], STATE_ABS_TOL) for i in tracked]
    _assert_close(name, pairs)
    # Fails if an index past the end is not dropped: the walk's last iteration
    # runs past the sequence's chunks.
    opted_out = [i for i in range(n) if i not in tracked]
    assert torch.isnan(track[opted_out]).all(), f"{name}: wrote opted-out track rows"
    # Fails if the pool is written at the sequence's index instead of its slot.
    others = torch.ones(len(pool0), dtype=torch.bool)
    others[idx.long()] = False
    assert _same_bits(pool[others], pool0[others]), f"{name}: stray writes"

    # ---- snapshot ----
    # Fails if the variant that stores snapshots rounds the state it walks on with,
    # or if the walk's other width gives other values.
    lengths = {"max_seqlen": max(seq_lens)}
    for what, kwargs in (("track_state", {}), ("max_seqlen", lengths)):
        alone = pool0.clone()
        assert _same_bits(run(alone, **kwargs), o), f"{name}: {what} changes the output"
        assert _same_bits(alone, pool), f"{name}: {what} changes the states"
    _check_snapshot(name, inputs, cu, pool0, idx, track, tracked, o, pool, run)

    # ---- pools ----
    # Fails if a walk from a bf16 pool rounds its state between chunks or its fp32
    # snapshots.
    if state_dtype is torch.bfloat16:
        pool32, track32 = pool0.float(), nan_rows()
        o32 = run(pool32, track_state=track32, track_chunk_idx=track_idx)
        for what, got, want in (
            ("output", o, o32),
            ("states", pool, pool32.bfloat16()),
            ("snapshots", track, track32),
        ):
            assert _same_bits(got, want), f"{name}: {what} unlike an fp32 pool's"

    # ---- rows ----
    # The snapshots go to free slots past those of pool0, the second one nowhere. Row 0
    # is the pool's second slot, so that a write to row -1 stays in the pool, and one
    # shape has 4 GiB of fp32 slots before all others. Fails if a snapshot goes to row n
    # or if the negative row is written.
    first = 2**16 // h if name.startswith("h4_hg2_many") else 1
    free = first + len(pool0)
    rows = torch.arange(free + n - 1, free - 1, -1, dtype=torch.int32) - 1
    rows[1:2] = -1
    big = torch.full((free + n, h, V, K), float("nan"), dtype=state_dtype)
    big[first:free] = pool0
    want = big.clone()
    want[first:free] = pool
    for i in tracked:
        if rows[i] >= 0:
            want[int(rows[i]) + 1] = track[i]
    o_rows = run(
        big,
        cache_indices=idx + first,
        track_state=big[1:],
        track_chunk_idx=track_idx,
        track_state_indices=rows,
    )
    assert _same_bits(o_rows, o), f"{name}: snapshot rows change the output"
    assert _same_bits(big, want), f"{name}: pool with snapshot rows differs"
    del big, want

    # ---- isolated ----
    # NaN in all the odd sequences' tokens, the last one's among them for an even number.
    # Fails if a row past a sequence's end is the next sequence's in either launch, or if
    # the slot past all ends keeps the last sequence's rows.
    if n > 1:
        clean = torch.arange(n) % 2 == 0
        token_clean = clean.repeat_interleave(cu.diff())
        dirty = [x.clone() for x in inputs]
        for x in dirty:
            x[:, ~token_clean] = float("nan")
        pool_clean = pool0.clone()
        o_clean = run(pool_clean, inputs=dirty)
        kept = idx[clean].long()
        assert _same_bits(
            o_clean[:, token_clean], o[:, token_clean]
        ), f"{name}: another sequence's NaN changes the output"
        assert _same_bits(
            pool_clean[kept], pool[kept]
        ), f"{name}: another sequence's NaN changes the states"

    # ---- skipped ----
    # Even rows are new and every third row, from the third on, is padding.
    has_init = torch.arange(n) % 2 == 1
    idx_pad = torch.where(torch.arange(n) % 3 == 2, -1, idx)
    rows = (idx_pad >= 0).nonzero().flatten().tolist()
    padded = [i for i in range(n) if i not in rows]
    pool_nan = pool0.clone()
    pool_nan[idx[~has_init].long()] = float("nan")
    # A padding row's tokens can hold anything.
    token_padded = (idx_pad < 0).repeat_interleave(cu.diff())
    dirty = [x.clone() for x in inputs]
    for x in dirty:
        x[:, token_padded] = float("nan")
    new_ref, new_final_ref, _ = run_torch_reference(
        *inputs, cu, pool0, idx, track_idx, has_init
    )
    others = torch.ones(len(pool0), dtype=torch.bool)
    others[idx_pad[rows].long()] = False
    for tokens in (inputs, dirty):
        pool, track = pool_nan.clone(), nan_rows()
        o = run(
            pool,
            inputs=tokens,
            cache_indices=idx_pad,
            track_state=track,
            track_chunk_idx=track_idx,
            has_initial_state=has_init,
        )
        # Fails if a new sequence's slot is scaled by has_initial_state, not ignored.
        _assert_accurate(
            f"{name} padded batch",
            *_seq_errors(o, new_ref, pool, new_final_ref, cu, idx_pad, rows),
        )
        # With the clean tokens, fails if a padding row walks its chunks: it would
        # write o and its track row.
        for i in padded:
            row = o[0, int(cu[i]) : int(cu[i + 1])]
            assert torch.isnan(row).all(), f"{name}: o {i}"
        assert torch.isnan(track[padded]).all(), f"{name}: padding wrote track rows"
        # Fails if a padding row stores its state, which goes to slot 0.
        same = _same_bits(pool[others], pool_nan[others])
        assert same, f"{name}: padding leaked"

    # ---- staged ----
    def fused(pool):
        return gdn_two_pass_prefill_fwd(
            *inputs, ssm_states=pool, cache_indices=idx, cu_seqlens=cu, **lengths
        )

    candidates = {"fused": fused}
    for backend in ("triton", "flydsl"):
        candidates[f"opt_vk_{backend}"] = _opt_vk_candidate(
            *inputs, cu, seq_lens, idx, backend, state_dtype
        )

    t = sum(seq_lens)
    # Counted as in test_gdn_fused_prefill.py, with k k^T and q k^T once per K head.
    flops = t * (hg * 4 * BT * K + h * (4 * BT * V + 6 * K * V))
    nbytes = (
        (q[0].numel() + k[0].numel() + 2 * v[0].numel()) * q.element_size()
        + (g.numel() + beta.numel()) * g.element_size()
        + 2 * n * h * V * K * pool0.element_size()
    )
    ret = {
        "gfx": get_gfx_runtime(),
        "tokens": t,
        # Worst sequence for each.
        "o_rel_l2": max(o_errs.values()),
        "state_rel_l2": max(s_errs.values()),
        "track_rel_l2": err_track,
        "o_max_abs": max_abs,
    }
    seq_errs = {}
    for cname, fn in candidates.items():
        pool = pool0.clone()
        errs = _seq_errors(fn(pool), o_ref, pool, final_ref, cu, idx, range(n))
        _assert_accurate(f"{name}: {cname}", *errs)
        seq_errs[cname] = errs
        _, us = run_perftest(fn, pool0.clone(), num_iters=21, num_warmup=3)
        ret[f"{cname} us"] = us
        ret[f"{cname} TFLOPS"] = flops / us / 1e6
        ret[f"{cname} TB/s"] = nbytes / us / 1e6
        ret[f"{cname} err"] = max(errs[0].values())

    # Fails on an error under the absolute bounds, e.g. a scale 0.8 % too large. Over
    # the batch, as the rounding of one or two tokens varies from path to path.
    for what, part in (("o", 0), ("state", 1)):
        err, staged = (
            sum(seq_errs[cname][part].values()) / n
            for cname in ("fused", "opt_vk_flydsl")
        )
        assert err <= VS_MULTI_KERNEL_SLACK * staged, (
            f"{name}: fused {what} rel_l2 {err:.3e}, the mean of {n} sequences, "
            f"exceeds multi-kernel FlyDSL {staged:.3e}"
        )
    return ret


def _batch(h, hg, seq_lens, slots):
    """Operands, state pool and the indices of a batch, inside a FakeTensorMode."""
    t, n = sum(seq_lens), len(seq_lens)
    q = torch.empty(1, t, hg, K, dtype=torch.bfloat16)
    v = torch.empty(1, t, h, V, dtype=torch.bfloat16)
    g = torch.empty(1, t, h, dtype=torch.float32)
    pool = torch.empty(slots, h, V, K, dtype=torch.float32)
    idx, cu = (torch.empty(m, dtype=torch.int32) for m in (n, n + 1))
    return (q, q, v, g, g), pool, {"cache_indices": idx, "cu_seqlens": cu}


def _run_contract_checks():
    """What a call declines and how it splits the work, on tensors without memory."""
    supported = gdn_two_pass_prefill_supported
    with FakeTensorMode():
        for (h, hg, t, slots), fits in LIMITS:
            inputs, pool, _ = _batch(h, hg, (t,), slots)
            assert supported(*inputs, pool) is fits, f"{h}:{hg}, {t} tokens, {slots}"

        (q, k, v, g, beta), pool, batch = _batch(8, 2, (300, 64, 1, 193), 16)
        assert supported(q, k, v, g, beta, pool), "batch declined"
        for what, operands in {
            "fp32 q": (q.float(), k, v, g, beta, pool),
            "bf16 g": (q, k, v, g.bfloat16(), beta, pool),
            "fp16 pool": (q, k, v, g, beta, pool.half()),
            "strided pool": (q, k, v, g, beta, pool.transpose(-1, -2)),
            "K=64": (q[..., :64], k[..., :64], v, g, beta, pool),
        }.items():
            assert not supported(*operands), f"{what} accepted"

        idx = batch["cache_indices"]
        track = {"track_state": pool, "track_chunk_idx": idx}
        many = idx.new_empty(2**15)
        for what, bad in {
            "fp16 pool": {"ssm_states": pool.half()},
            "4 GiB of scratch": {"cache_indices": many, "cu_seqlens": many},
            "GPU max_seqlen": {"max_seqlen": idx[0]},
            "track_state alone": {"track_state": pool},
            "bf16 track_state": {**track, "track_state": pool.bfloat16()},
            "rows without track_state": {"track_state_indices": idx},
            "3 rows for 4 sequences": {**track, "track_state_indices": idx[:3]},
        }.items():
            try:
                gdn_two_pass_prefill_fwd(
                    q, k, v, g, beta, **{"ssm_states": pool, **batch, **bad}
                )
            except ValueError:
                continue
            raise AssertionError(f"{what} did not raise")

        # Fails if the width follows the number of sequences where max_seqlen is
        # given, or if the grouping leaves out one of its three conditions.
        taken = []
        factory = SimpleNamespace(
            lazy=lambda **key: taken.append((key["BV"], key["REMAP"]))
        )
        with mock.patch.multiple(
            op,
            compile_gdn_two_pass_prefill=factory,
            _run_compiled=lambda *args, **kwargs: None,
            _num_cus=lambda device: 256,
        ):
            for (h, hg, seq_lens), *want in WALKS:
                inputs, pool, batch = _batch(h, hg, seq_lens, len(seq_lens))
                taken.clear()
                for max_seqlen in (None, max(seq_lens)):
                    gdn_two_pass_prefill_fwd(
                        *inputs, ssm_states=pool, max_seqlen=max_seqlen, **batch
                    )
                assert taken == want, f"walk of {h}:{hg}, {seq_lens}: {taken}"

            # Fails if a batch of padding is launched on a pool without slots: the walk
            # would read slot 0.
            taken.clear()
            gdn_two_pass_prefill_fwd(*inputs, ssm_states=pool[:0], **batch)
            assert not taken, "launched on an empty pool"


def _check_other_stream():
    """Launches on another stream than the current one."""
    *inputs, cu, pool0, idx, _ = _inputs(SHAPES["long_mixed"])
    slots = {"cache_indices": idx.long(), "cu_seqlens": cu.long()}
    want_pool = pool0.clone()
    want = gdn_two_pass_prefill_fwd(*inputs, ssm_states=want_pool, **slots)
    scratch = op._slots(inputs[0].shape[1], len(idx)) * pool0.shape[1] * op.TP_ELEMS
    side = torch.cuda.Stream()
    for busy in (False, True):
        pool = pool0.clone()
        side.wait_stream(torch.cuda.current_stream())
        if busy:
            # Can fail if the wrapper converts the indices on the current stream: the
            # launch would not wait for them.
            work = torch.rand(8192, 8192)
            for _ in range(20):
                work = work @ work
        o = gdn_two_pass_prefill_fwd(*inputs, ssm_states=pool, stream=side, **slots)
        if not busy:
            # Can fail if the scratch is the current stream's: this would be the same
            # memory, while the launch still uses it.
            torch.full((scratch,), float("nan"), dtype=torch.bfloat16)
        torch.cuda.synchronize()
        assert _same_bits(o, want), f"other stream: output differs, {busy=}"
        assert _same_bits(pool, want_pool), f"other stream: states differ, {busy=}"


def main():
    if get_gfx_runtime() != "gfx950":
        aiter.logger.warning("FlyDSL GDN prefill needs gfx950; skipping")
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="Two-launch FlyDSL GDN prefill, correctness and performance",
    )
    parser.add_argument(
        "-s",
        "--shapes",
        type=str,
        nargs="*",
        choices=list(SHAPES),
        default=list(SHAPES),
        help="Shape labels.",
    )
    args = parser.parse_args()

    _run_contract_checks()
    _check_other_stream()
    rows = []
    for name in args.shapes:
        shape = SHAPES[name]
        # The pool's dtype changes only the walk's first load and last store, so the
        # lengths one by one run on one pool.
        dtypes = {"fp32": torch.float32, "bf16": torch.bfloat16}
        if name.startswith("seam_"):
            del dtypes["bf16"]
        for pool, dtype in dtypes.items():
            rows.append(
                test_gdn_two_pass_prefill(
                    f"{name}_{pool}", list(shape.seq_lens), shape.hg, shape.h, dtype
                )
            )
    aiter.logger.info(
        "gdn_two_pass_prefill summary:\n%s", pd.DataFrame(rows).to_markdown()
    )


if __name__ == "__main__":
    main()
