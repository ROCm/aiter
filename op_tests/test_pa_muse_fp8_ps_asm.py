# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Functional + perf test for pa_muse_fp8_ps_asm (Muse Spark FP8 PA, PS8 persistent scheduling, gfx1250).

Same kernel contract as pa_muse_fp8_asm (FP8 e4m3fn Q/K/V, BF16 out, head_dim 64, page 64, GQA 8,
kv_heads 2/4, q_len 1/8, window_left -1/2047). One launch: attention + fused split reduce (fp16
split_o, device-scope counters that every launch leaves zero, sinks on every row), PS6's
cost-aware host metadata and default schedule (get_pa_muse_fp8_ps_metadata). PS8 = PS7R (PS6 with
a wait mode that survives non-resident workgroups, timeout fallback, see below) + PS7H's Hkv 2
verify object (ps8_h2: two metadata workers per workgroup, pair-aware metadata) + PS7K's cluster
launch (clusters of 16, grid padded with empty workers; plain on CU-masked streams) + PS7E's WMMA
reuse + PS7S's per-path metadata charge (verify 16, decode 12).

Checks
  * the metadata with item_pages=0 equals aiter.get_pa_metadata_v1 (CU-count workers);
  * every output element against an FP64 dense reference (optionally with attention sinks), within
    the error bound of the kernel's FP8 rounding of P * 256 plus BF16 rounding;
  * against the grid entry pa_muse_fp8_asm (splits = 1): every row within twice that bound (PS6's
    stale reference max makes rows differ from V5 in the last bits, so no bitwise check);
  * verify == decode bitwise: each verify row (one worker, direct rows) equals the same row run
    as a q_len 1 decode with the KV length shortened accordingly;
  * repeated launches on the same (shared) counters: bitwise identical outputs, counters zero after
    every check; wait mode, last-arrival mode (forced, and the automatic fallback with 512 Hkv 4
    workers), workers 256 / 512 and the PS6 default schedule;
  * cache padding (page tails, unused pages) holds FP8 NaN, so any unmasked read poisons the output;
  * non-resident workgroups (PS7R): wait mode on a CU-masked stream (half the CUs, as when TP
    communication kernels hold CUs) with a 1 ms poll limit: bitwise equal to last-arrival mode on all
    CUs, counters zero, the status words show the timed-out mergers (b1v always times out: one group
    of 256 pieces, 128 resident workgroups), and check=True warns about them; a 1 us poll limit on
    all CUs (most waiting mergers time out) still gives correct, repeatable outputs;
  * PS8: the Hkv 2 verify object (wait mode) is bitwise equal to the main object (last-arrival mode)
    on the same metadata, also with sinks / a window / 1 us poll limits; cluster launches are
    bitwise equal to plain launches for all three objects; padded work_indptr (empty workers);
    metadata defaults (charges 16 / 12, stall 8 only with ps8_h2); on a CU-masked stream the launch
    is plain (a cluster launch there may never start) and stays correct;
  * dispatch: the default is "ps" (PS always, verify == decode bitwise); with the opt-in
    dispatch="auto", equal-length decode with small K+V or many short requests, whose grid
    workgroups fill whole waves, runs the grid entry (bitwise equal to
    pa_muse_fp8_asm with the same split count, within the reference bound); with sinks / a window /
    dispatch="ps" / verify / ragged lengths / large K+V / partial grid waves it stays on PS.
Perf: CUDA-graph replays timed with HIP events, cold KV (each launch reads another copy of the
caches, >= 2 GiB rotated), PS8 (one launch) against every grid split count (attention + reduce),
interleaved rounds.
"""

import argparse
import statistics
import sys

import torch

import aiter
from aiter import dtypes

FP8 = dtypes.fp8
PAGE, DIM, GQA = 64, 64, 8
NAN_FP8 = 0x7F
TRACE = [249250, 315438, 295399, 68036, 157358, 142716, 26298, 39036, 333757,
         52145, 236547, 193191, 47231, 117780, 231219, 171885, 302781]  # fmt: skip


def gather(t, index):
    """Advanced indexing of an FP8 tensor through its byte view."""
    return t.view(torch.uint8)[index].view(FP8)


class Inputs:
    """Shuffled physical pages (NaN padding), page table for the grid entry and
    kv_indptr / kv_indices for the PS entry."""

    def __init__(self, lengths, q_len, kv_heads, seed=0, copies=1, randn=False):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        self.lengths, self.q_len, self.kv_heads = list(lengths), q_len, kv_heads
        batch = len(lengths)
        pages = [(n + PAGE - 1) // PAGE for n in lengths]
        total = sum(pages)
        perm = torch.randperm(total, generator=gen).to(torch.int32)
        self.table = torch.full((batch, max(pages) + 2), total, dtype=torch.int32)
        starts = [0]
        for b, n in enumerate(pages):
            self.table[b, :n] = perm[starts[-1] : starts[-1] + n]
            starts.append(starts[-1] + n)
        self.kv_indptr = torch.tensor(starts, dtype=torch.int32)
        self.kv_indices = perm.clone()
        self.kv_lens = torch.tensor(lengths, dtype=torch.int32)
        shape = (total + 1, PAGE, kv_heads, DIM)
        self.k, self.v = [], []
        for _ in range(copies):
            for caches in (self.k, self.v):
                cache = torch.full(shape, NAN_FP8, dtype=torch.uint8)
                if randn:  # bench: whole pages, randn as in the aiter tests
                    for c in range(0, total, 4096):
                        e = min(total, c + 4096)
                        cache[c:e] = (
                            torch.randn((e - c,) + shape[1:], generator=gen)
                            .to(FP8)
                            .view(torch.uint8)
                        )
                else:  # valid tokens only, padding stays NaN
                    for b, n in enumerate(lengths):
                        tok = torch.arange(n)
                        phys, slot = self.table[b, tok // PAGE].long(), tok % PAGE
                        vals = torch.rand(n, kv_heads, DIM, generator=gen) * 4 - 2
                        cache[phys, slot] = vals.to(FP8).view(torch.uint8)
                caches.append(cache.view(FP8))
        rows = batch * q_len
        self.q = (torch.rand(rows, kv_heads * GQA, DIM, generator=gen) * 4 - 2).to(FP8)


def reference(inp, window_left, sinks=None):
    """FP64 dense attention and the per-element FP8-P error bound, [rows, heads, 64]."""
    q_len, hkv = inp.q_len, inp.kv_heads
    out = torch.empty(inp.q.shape, dtype=torch.float64)
    bound = torch.empty(inp.q.shape, dtype=torch.float64)
    sink = None if sinks is None else sinks.double().view(hkv, GQA, 1)
    for b, length in enumerate(inp.lengths):
        tok = torch.arange(length)
        phys, slot = inp.table[b, tok // PAGE].long(), tok % PAGE
        kb = gather(inp.k[0], (phys, slot)).double()  # [L, Hkv, 64]
        vb = gather(inp.v[0], (phys, slot)).double()
        for i in range(q_len):
            pos = length - q_len + i
            first = 0 if window_left < 0 else max(0, pos - window_left)
            qi = inp.q[b * q_len + i].double().view(hkv, GQA, DIM)
            s = torch.einsum("kgd,tkd->kgt", qi, kb[first : pos + 1]) * 0.125
            m = s.amax(dim=-1, keepdim=True)
            if sink is not None:
                m = torch.maximum(m, sink)
            e = torch.exp(s - m)
            den = e.sum(dim=-1, keepdim=True)
            if sink is not None:
                den = den + torch.exp(sink - m)
            p = e / den
            vs = vb[first : pos + 1]
            out[b * q_len + i] = torch.einsum("kgt,tkd->kgd", p, vs).reshape(-1, DIM)
            bound[b * q_len + i] = torch.einsum(
                "kgt,tkd->kgd", p / 16 + 2.0**-18, vs.abs()
            ).reshape(-1, DIM)
    return out, bound


def run_ps(
    inp, window_left, meta, sinks=None, copy=0, out=None, fuse_mode=None, timeout_us=None,
    check_launch=None,
):  # fmt: skip
    return aiter.pa_muse_fp8_ps_asm(
        inp.q,
        inp.k[copy],
        inp.v[copy],
        inp.kv_lens,
        inp.kv_indptr,
        inp.kv_indices,
        metadata=meta,
        output=out,
        sinks=sinks,
        q_len=inp.q_len,
        window_left=window_left,
        fuse_mode=fuse_mode,
        timeout_us=timeout_us,
        check=check_launch,
    )


def run_grid(inp, window_left, splits, copy=0, out=None):
    return aiter.pa_muse_fp8_asm(
        inp.q,
        inp.k[copy],
        inp.v[copy],
        inp.table,
        inp.kv_lens,
        inp.q_len,
        window_left,
        splits,
        out=out,
    )


def check_metadata(lengths, q_len):
    """item_pages=0 -> exactly aiter.get_pa_metadata_v1 (num_heads_k=1, GQA 8, 64-token pages)."""
    cus = torch.cuda.get_device_properties(0).multi_processor_count
    b = len(lengths)
    pages = [(n + PAGE - 1) // PAGE for n in lengths]
    kv_indptr = torch.tensor(
        [0] + torch.tensor(pages).cumsum(0).tolist(), dtype=torch.int32
    )
    qo_indptr = torch.arange(0, (b + 1) * q_len, q_len, dtype=torch.int32)
    kv_lens = torch.tensor(lengths, dtype=torch.int32)
    bufs = [torch.empty(s, dtype=t) for s, t in aiter.get_pa_metadata_info_v1(b, 1)]
    wmp, w_indptr, w_info, r_indptr, f_map, p_map = bufs
    aiter.get_pa_metadata_v1(
        qo_indptr, kv_indptr, kv_lens, GQA, 1, True, wmp, w_indptr, w_info, r_indptr, f_map,
        p_map, kv_granularity=64, block_size=64, max_seqlen_qo=q_len, uni_seqlen_qo=q_len,
        fast_mode=True, max_split_per_batch=-1,
    )  # fmt: skip
    m = aiter.get_pa_muse_fp8_ps_metadata(
        lengths, q_len, 4, num_workers=cus, item_pages=0
    )
    n, groups = m.num_items, m.groups
    ok = (
        not m.balanced
        and m.work_indptr.tolist() == w_indptr.tolist()
        and torch.equal(m.work_info[:n], w_info[:n])
        and m.reduce_indptr.tolist() == r_indptr.tolist()
        and torch.equal(m.reduce_final_map[:groups], f_map[:groups])
        and torch.equal(m.reduce_partial_map[: r_indptr[-1]], p_map[: r_indptr[-1]])
    )
    print(
        f"{'PASS' if ok else 'FAIL'} metadata item_pages=0 == get_pa_metadata_v1 q_len={q_len} "
        f"B={b} items={n} groups={groups}"
    )
    return ok


def make_sinks(heads, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed + 99)
    return torch.rand(heads, generator=gen, dtype=torch.float32) * 8 - 2


def check(
    lengths, q_len, kv_heads, window_left, workers=None, sinks=False, fuse_mode=None,
    repeats=3, seed=0, expect=None, timeout_us=None,
):  # fmt: skip
    """`expect`: optional {"mode": .., "q8": .., "h2": .., "cluster": ..} the launch must have used.
    timeout_us: poll limit (a short one makes waiting mergers time out: fallback merges, same
    results)."""
    inp = Inputs(lengths, q_len, kv_heads, seed=seed)
    heads = kv_heads * GQA
    sink_t = make_sinks(heads, seed) if sinks else None
    meta = aiter.get_pa_muse_fp8_ps_metadata(inp.kv_lens, q_len, kv_heads, workers)
    outs = []
    for _ in range(repeats):  # same counters every time; NaN-filled output
        out = torch.full(inp.q.shape, float("nan"), dtype=torch.bfloat16)
        run_ps(inp, window_left, meta, sink_t, out=out, fuse_mode=fuse_mode, timeout_us=timeout_us)
        outs.append(out)
    launch = dict(meta.last_launch)
    repeat_ok = all(
        torch.equal(o.view(torch.int16), outs[0].view(torch.int16)) for o in outs
    )
    counters_ok = not bool(meta.counters.any())
    out = outs[0]
    ref, bound = reference(inp, window_left, sink_t)
    got = out.double()
    err = (got - ref).abs()
    tol = bound + 2e-3 + 8e-3 * ref.abs()
    ok = bool(torch.isfinite(got).all()) and bool((err <= tol).all())
    ok &= repeat_ok and counters_ok
    if expect is not None:
        ok &= all(launch[k] == v for k, v in expect.items())

    info = meta.work_info[: meta.num_items].cpu()
    note = (
        f" | items={meta.num_items} split_items={int((info[:, 1] >= 0).sum())} "
        f"groups={meta.groups} {'cost' if meta.balanced else 'aiter'}-metadata "
        f"mode={launch['mode']} q8={int(launch['q8'])} h2={int(launch['h2'])} "
        f"cluster={launch['cluster']} repeats={repeats} "
        f"bitwise={repeat_ok} counters0={counters_ok}"
    )
    if timeout_us is not None:
        st = aiter.pa_muse_fp8_ps_status(meta)
        note += (
            f" timeout_us={timeout_us} timed_out={st['timed_out_mergers']} "
            f"fallback_merges={st['fallback_merges']}"
        )
    if not sinks:
        grid = run_grid(inp, window_left, 1)
        gdiff = (got - grid.double()).abs()
        grid_ok = bool((gdiff <= 2 * tol).all())
        direct = info[info[:, 1] < 0, 0].tolist()
        rows = torch.tensor(
            [b * q_len + i for b in direct for i in range(q_len)], dtype=torch.long
        )
        same = int(
            (out[rows].view(torch.int16) == grid[rows].view(torch.int16))
            .flatten(1)
            .all(-1)
            .sum()
        )
        ok &= grid_ok
        # PS6's loops use PS4C's stale reference max: direct rows are not V5's bits (info only).
        note += (
            f" | vs grid S=1 max_diff={gdiff.max().item():.3g} "
            f"(direct rows bitwise {same}/{rows.numel()})"
        )
    lens_txt = (
        str(lengths)
        if len(lengths) <= 6
        else f"{len(lengths)} x [{min(lengths)}..{max(lengths)}]"
    )
    print(
        f"{'PASS' if ok else 'FAIL'} q_len={q_len} Hkv={kv_heads} window={window_left:5d} "
        f"workers={meta.num_workers:3d} sinks={int(sinks)} fuse={fuse_mode or 'auto'} "
        f"lens={lens_txt} max_err={err.max().item():.3g} "
        f"err/tol={(err / tol).max().item():.3f}" + note
    )
    return ok


def check_verify_vs_decode(lengths, kv_heads, window_left):
    """One worker (aiter metadata): every q_len 8 row is bitwise the q_len 1 decode of that row."""
    q_len = 8
    inp = Inputs(lengths, q_len, kv_heads, seed=3)
    meta = aiter.get_pa_muse_fp8_ps_metadata(
        inp.kv_lens, q_len, kv_heads, num_workers=1, item_pages=0
    )
    verify = run_ps(inp, window_left, meta)
    q8 = meta.last_launch["q8"]
    ok = True
    for i in range(q_len):
        short = [n - (q_len - 1 - i) for n in lengths]
        pages = [(n + PAGE - 1) // PAGE for n in short]
        kv_indptr = torch.tensor(
            [0] + torch.tensor(pages).cumsum(0).tolist(), dtype=torch.int32
        )
        kv_indices = torch.cat([inp.table[b, :p] for b, p in enumerate(pages)])
        kv_lens = torch.tensor(short, dtype=torch.int32)
        rows = torch.arange(len(lengths)) * q_len + i
        dmeta = aiter.get_pa_muse_fp8_ps_metadata(
            kv_lens, 1, kv_heads, num_workers=1, item_pages=0
        )
        one = aiter.pa_muse_fp8_ps_asm(
            gather(inp.q, (rows,)), inp.k[0], inp.v[0], kv_lens, kv_indptr, kv_indices,
            metadata=dmeta, q_len=1, window_left=window_left,
        )  # fmt: skip
        ok &= torch.equal(one.view(torch.int16), verify[rows].view(torch.int16))
    print(
        f"{'PASS' if ok else 'FAIL'} verify == decode bitwise Hkv={kv_heads} window={window_left} "
        f"lens={lengths} (workers=1, verify object q8={int(q8)})"
    )
    return ok


def check_stress(lengths, q_len, kv_heads, launches=20):
    """Back-to-back launches (no sync between them) with sinks: bitwise equal, counters zero."""
    inp = Inputs(lengths, q_len, kv_heads, seed=11)
    sink_t = make_sinks(kv_heads * GQA, 11)
    meta = aiter.get_pa_muse_fp8_ps_metadata(inp.kv_lens, q_len, kv_heads)
    outs = [torch.empty(inp.q.shape, dtype=torch.bfloat16) for _ in range(launches)]
    for out in outs:
        run_ps(inp, -1, meta, sink_t, out=out)
    ok = all(torch.equal(o.view(torch.int16), outs[0].view(torch.int16)) for o in outs)
    ok &= not bool(meta.counters.any())
    print(
        f"{'PASS' if ok else 'FAIL'} {launches} back-to-back launches q_len={q_len} Hkv={kv_heads} "
        f"sinks=1 B={len(lengths)} mode={meta.last_launch['mode']}: bitwise equal, counters zero"
    )
    return ok


def _hip():
    """The HIP runtime library torch loaded (ctypes), for hipExtStreamCreateWithCUMask."""
    import ctypes

    with open("/proc/self/maps") as maps:
        for line in maps:
            if "libamdhip64.so" in line:
                return ctypes.CDLL(line.split()[-1])
    return ctypes.CDLL("libamdhip64.so")


def cu_masked_stream(cu_count):
    """A torch stream whose kernels may only use the first `cu_count` CUs (plus its destructor)."""
    import ctypes

    cus = torch.cuda.get_device_properties(0).multi_processor_count
    words = (ctypes.c_uint32 * ((cus + 31) // 32))()
    for c in range(cu_count):
        words[c // 32] |= 1 << (c % 32)
    hip, handle = _hip(), ctypes.c_void_p()
    rc = hip.hipExtStreamCreateWithCUMask(
        ctypes.byref(handle), ctypes.c_uint32(len(words)), words
    )
    assert rc == 0, f"hipExtStreamCreateWithCUMask failed ({rc})"
    return torch.cuda.ExternalStream(handle.value), lambda: hip.hipStreamDestroy(handle)


def check_nonresident(
    lengths, q_len, kv_heads, cu_count, launches=2, expect_timeouts=False, workers=None,
    expect_exit_check=False,
):  # fmt: skip
    """Wait mode with only `cu_count` CUs (CU-masked stream: the host's occupancy assumes all of
    them, as when other streams hold CUs) and a 1 ms poll limit: every launch bitwise equal to
    last-arrival mode on all CUs, counters zero; the status words count the timed-out mergers
    and check=True warns about them. expect_timeouts: the shape must time out (b1v: one group
    of 256 pieces with 128 resident workgroups). expect_exit_check: the group's last arrival
    must be a deferred (non-returning) one, completed by its worker's exit check (PS6 left
    those counters non-zero and every later launch on them wrong)."""
    import warnings

    inp = Inputs(lengths, q_len, kv_heads, seed=21)
    meta = aiter.get_pa_muse_fp8_ps_metadata(inp.kv_lens, q_len, kv_heads, workers, dispatch="ps")
    ref = run_ps(inp, -1, meta, fuse_mode="last")
    torch.cuda.synchronize()
    stream, destroy = cu_masked_stream(cu_count)
    ok, timed_out, warned = meta.fuse_mode == "wait", 0, 0
    try:
        for _ in range(launches):
            out = torch.full(inp.q.shape, float("nan"), dtype=torch.bfloat16)
            torch.cuda.synchronize()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with torch.cuda.stream(stream):
                    run_ps(inp, -1, meta, out=out, timeout_us=1000, check_launch=True)
                    stream.synchronize()
            warned += sum("timed out" in str(w.message) for w in caught)
            ok &= torch.equal(out.view(torch.int16), ref.view(torch.int16))
            ok &= meta.last_launch["mode"] == "wait"
            ok &= meta.last_launch["cluster"] == 0  # CU-masked stream: plain launch
            ok &= meta.last_launch["h2"] == meta.use_h2
    finally:
        torch.cuda.synchronize()
        destroy()
    st = aiter.pa_muse_fp8_ps_status(meta)
    timed_out = st["timed_out_mergers"]
    ok &= st["counter_groups_nonzero"] == 0 and (warned > 0) == (timed_out > 0)
    if expect_timeouts:
        ok &= timed_out > 0
    if expect_exit_check:
        ok &= st["fallback_merges"][2] > 0
    # the same counters afterwards on all CUs, default limit
    after = run_ps(inp, -1, meta)
    ok &= torch.equal(after.view(torch.int16), ref.view(torch.int16))
    ok &= not bool(meta.counters.any())
    print(
        f"{'PASS' if ok else 'FAIL'} non-resident wait mode: {cu_count} CUs, timeout 1 ms, "
        f"q_len={q_len} Hkv={kv_heads} B={len(lengths)} workers={meta.num_workers} "
        f"groups={meta.groups} h2={int(meta.use_h2)}: {launches} launches (plain: masked stream) "
        f"== last mode bitwise, counters zero, "
        f"timed-out mergers {timed_out}, fallback merges {st['fallback_merges']}, "
        f"check=True warned {warned}x, next launch on all CUs ok"
    )
    return ok


def check_dispatch(lengths, q_len, kv_heads, expect, window_left=-1, sinks=False, dispatch=None):
    """Default schedule with `dispatch` (None: the default, env AITER_PA_MUSE_PS_DISPATCH unset):
    metadata.dispatch and the launch actually used must be `expect` ("grid" / "ps"); grid
    launches equal pa_muse_fp8_asm with the same split count bitwise."""
    import os

    inp = Inputs(lengths, q_len, kv_heads, seed=31)
    sink_t = make_sinks(kv_heads * GQA, 31) if sinks else None
    saved = os.environ.pop("AITER_PA_MUSE_PS_DISPATCH", None) if dispatch is None else None
    try:
        meta = aiter.get_pa_muse_fp8_ps_metadata(inp.kv_lens, q_len, kv_heads, dispatch=dispatch)
    finally:
        if saved is not None:
            os.environ["AITER_PA_MUSE_PS_DISPATCH"] = saved
    out = run_ps(inp, window_left, meta, sink_t)
    used = "grid" if meta.last_launch["mode"] == "grid" else "ps"
    ref, bound = reference(inp, window_left, sink_t)
    err = (out.double() - ref).abs()
    ok = used == expect and bool((err <= bound + 2e-3 + 8e-3 * ref.abs()).all())
    if used == "grid":
        grid = run_grid(inp, window_left, meta.grid_splits)
        ok &= torch.equal(out.view(torch.int16), grid.view(torch.int16))
    print(
        f"{'PASS' if ok else 'FAIL'} dispatch q_len={q_len} Hkv={kv_heads} window={window_left} "
        f"sinks={int(sinks)} B={len(lengths)} x {max(lengths)} dispatch={dispatch or 'default'}: "
        f"metadata {meta.dispatch}, ran {used} (expected {expect})"
        + (f" S={meta.grid_splits}, == pa_muse_fp8_asm bitwise" if used == "grid" else "")
    )
    return ok


def check_h2_bitwise(lengths, window_left, sinks=False, workers=None, timeout_us=None):
    """Hkv 2 verify: the ps8_h2 object (wait mode) is bitwise equal to the main object in
    last-arrival mode on the same (pair-aware) metadata, and to ps8_h2 without clusters."""
    inp = Inputs(lengths, 8, 2, seed=41)
    sink_t = make_sinks(2 * GQA, 41) if sinks else None
    meta = aiter.get_pa_muse_fp8_ps_metadata(inp.kv_lens, 8, 2, workers)
    h2 = run_ps(inp, window_left, meta, sink_t, timeout_us=timeout_us)
    used = dict(meta.last_launch)
    main = run_ps(inp, window_left, meta, sink_t, fuse_mode="last")
    plain_meta = aiter.get_pa_muse_fp8_ps_metadata(inp.kv_lens, 8, 2, workers, cluster=0)
    plain = run_ps(inp, window_left, plain_meta, sink_t, timeout_us=timeout_us)
    ok = meta.use_h2 and used["h2"] and used["mode"] == "wait" and used["cluster"] == meta.cluster
    ok &= not meta.last_launch["h2"] and meta.last_launch["mode"] == "last"
    ok &= plain_meta.last_launch["h2"] and plain_meta.last_launch["cluster"] == 0
    ok &= torch.equal(h2.view(torch.int16), main.view(torch.int16))
    ok &= torch.equal(h2.view(torch.int16), plain.view(torch.int16))
    ok &= not bool(meta.counters.any())
    ref, bound = reference(inp, window_left, sink_t)
    ok &= bool(((h2.double() - ref).abs() <= bound + 2e-3 + 8e-3 * ref.abs()).all())
    print(
        f"{'PASS' if ok else 'FAIL'} ps8_h2 Hkv=2 q_len=8 window={window_left} sinks={int(sinks)} "
        f"B={len(lengths)} workers={meta.num_workers} stall={meta.stall_pages} cluster={used['cluster']}"
        f"{'' if timeout_us is None else f' timeout_us={timeout_us}'}: == main object (last mode) "
        f"bitwise, == plain launch bitwise, within the reference bound"
    )
    return ok


def check_cluster_bitwise(lengths, q_len, kv_heads, workers=None):
    """A cluster launch (padded grid) gives the bits of a plain launch on the same metadata."""
    inp = Inputs(lengths, q_len, kv_heads, seed=43)
    mc = aiter.get_pa_muse_fp8_ps_metadata(inp.kv_lens, q_len, kv_heads, workers, cluster=16)
    mp = aiter.get_pa_muse_fp8_ps_metadata(inp.kv_lens, q_len, kv_heads, workers, cluster=0)
    a = run_ps(inp, -1, mc)
    b = run_ps(inp, -1, mp)
    pad_ok = mc.work_indptr.numel() - 1 == (
        mc.num_workers if mc.use_h2 else -(-mc.num_workers // 16) * 16
    )
    n = mc.num_workers
    pad_ok &= mc.work_indptr[: n + 1].tolist() == mp.work_indptr.tolist()
    pad_ok &= bool((mc.work_indptr[n:] == mc.work_indptr[n]).all())
    ok = pad_ok and torch.equal(a.view(torch.int16), b.view(torch.int16))
    ok &= mc.last_launch["cluster"] == 16 and mp.last_launch["cluster"] == 0
    ok &= mc.last_launch["mode"] == mp.last_launch["mode"]
    ok &= not bool(mc.counters.any())
    obj = "h2" if mc.last_launch["h2"] else "q8" if mc.last_launch["q8"] else "main"
    print(
        f"{'PASS' if ok else 'FAIL'} cluster launch q_len={q_len} Hkv={kv_heads} B={len(lengths)} "
        f"workers={n} (grid workers {mc.work_indptr.numel() - 1}) object={obj} "
        f"mode={mc.last_launch['mode']}: == plain launch bitwise, padding ok={pad_ok}"
    )
    return ok


def check_metadata_ps8():
    """PS8 metadata defaults: verify charge 16, decode 12, stall 8 only for ps8_h2, padding."""
    import os

    cus = torch.cuda.get_device_properties(0).multi_processor_count
    saved = {k: os.environ.pop(k, None) for k in ("AITER_PA_MUSE_PS_CLUSTER", "AITER_PA_MUSE_PS_H2")}
    try:
        v = aiter.get_pa_muse_fp8_ps_metadata(TRACE, 8, 4)
        d = aiter.get_pa_muse_fp8_ps_metadata(TRACE, 1, 4)
        h = aiter.get_pa_muse_fp8_ps_metadata(TRACE, 8, 2)
        hd = aiter.get_pa_muse_fp8_ps_metadata(TRACE, 1, 2)
        p = aiter.get_pa_muse_fp8_ps_metadata([8, 1100, 4100], 8, 4, num_workers=9)
        os.environ["AITER_PA_MUSE_PS_CLUSTER"] = "0"
        p0 = aiter.get_pa_muse_fp8_ps_metadata([8, 1100, 4100], 8, 4, num_workers=9)
        os.environ["AITER_PA_MUSE_PS_H2"] = "0"
        h0 = aiter.get_pa_muse_fp8_ps_metadata(TRACE, 8, 2)
    finally:
        for k, val in saved.items():
            os.environ.pop(k, None)
            if val is not None:
                os.environ[k] = val
    ok = v.item_pages == 16 and d.item_pages == 12 and h.item_pages == 16 and hd.item_pages == 12
    ok &= h.use_h2 and h.stall_pages == 8 and not v.use_h2 and not hd.use_h2 and hd.stall_pages == 0
    ok &= h.num_workers == 2 * cus and h.fuse_mode == "wait"
    ok &= v.cluster == 16 and p.work_indptr.numel() == 17 and p0.work_indptr.numel() == 10
    ok &= p0.cluster == 0 and not h0.use_h2 and h0.stall_pages == 0
    print(
        f"{'PASS' if ok else 'FAIL'} PS8 metadata defaults: charge verify {v.item_pages} / decode "
        f"{d.item_pages}, trace_h2 h2={int(h.use_h2)} stall={h.stall_pages} workers={h.num_workers} "
        f"mode={h.fuse_mode}, cluster {v.cluster}, 9 workers padded to {p.work_indptr.numel() - 1} "
        f"(cluster=0: {p0.work_indptr.numel() - 1}), AITER_PA_MUSE_PS_H2=0 -> h2={int(h0.use_h2)}"
    )
    return ok


def gpu_time(graph, launches, reps=5):
    """Median per-launch time (us) of a graph replay holding `launches` launches."""
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(reps):
        start.record()
        graph.replay()
        stop.record()
        stop.synchronize()
        times.append(start.elapsed_time(stop) * 1e3 / launches)
    return statistics.median(times)


def capture(fn, copies, launches):
    graph = torch.cuda.CUDAGraph()
    fn(0)  # warm-up / JIT outside the capture
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        for i in range(launches):
            fn(i % copies)
    torch.cuda.synchronize()
    return graph


PERF_SHAPES = {
    "trace": (TRACE, 8, 4),
    "traced": (TRACE, 1, 4),
    "b8v": ([131072] * 8, 8, 4),
    "b17v": ([131072] * 17, 8, 4),
    "b64v": ([131072] * 64, 8, 4),
    "b1024d": ([16384] * 1024, 1, 4),
    "trace_h2": (TRACE, 8, 2),
    "b8v_h2": ([131072] * 8, 8, 2),
    "b64v_h2": ([131072] * 64, 8, 2),
}


def perf(name, rounds=5):
    lengths, q_len, kv_heads = PERF_SHAPES[name]
    pages = sum((n + PAGE - 1) // PAGE for n in lengths)
    kv_bytes = pages * PAGE * kv_heads * DIM * 2
    copies = max(2, -(-(2 << 30) // kv_bytes))
    inp = Inputs(lengths, q_len, kv_heads, seed=7, copies=copies, randn=True)
    out = torch.empty(inp.q.shape, dtype=torch.bfloat16)
    ref_out = torch.empty(inp.q.shape, dtype=torch.bfloat16)
    launches = max(copies, 20 // copies * copies)
    meta = aiter.get_pa_muse_fp8_ps_metadata(inp.kv_lens, q_len, kv_heads)
    variants = []  # the graphs hold raw pointers: `meta` stays alive in this frame
    ps_label = f"PS8 w={meta.num_workers}"
    variants.append(
        (
            ps_label,
            capture(lambda c: run_ps(inp, -1, meta, copy=c, out=out), copies, launches),
        )
    )
    mode = dict(meta.last_launch)
    auto = aiter.pa_muse_fp8_splits(
        len(lengths), q_len, kv_heads, max(lengths), -1
    )
    max_pages = -(-max(lengths) // PAGE)
    rows = len(lengths) * q_len * kv_heads * GQA
    for s in (1, 2, 4, 8, 16, 32):
        if s > max_pages or rows * s * 64 * 4 > 1 << 30:
            continue
        label = f"grid S={s}{'*' if s == auto else ''}"
        variants.append(
            (
                label,
                capture(
                    lambda c, s=s: run_grid(inp, -1, s, copy=c, out=ref_out),
                    copies,
                    launches,
                ),
            )
        )
    results = {label: [] for label, _ in variants}
    for _ in range(rounds):  # interleaved
        for label, graph in variants:
            results[label].append(gpu_time(graph, launches))
    run_ps(inp, -1, meta, out=out)
    run_grid(inp, -1, auto, out=ref_out)
    diff = (out.float() - ref_out.float()).abs().max().item()
    med = {label: statistics.median(ts) for label, ts in results.items()}
    grid_best = min((t, label) for label, t in med.items() if label.startswith("grid"))
    print(
        f"perf {name:8s} q_len={q_len} Hkv={kv_heads} B={len(lengths)} {pages} pages, cold KV "
        f"({copies} copies), PS8 mode={mode['mode']} q8={int(mode['q8'])} h2={int(mode['h2'])} "
        f"cluster={mode['cluster']}, max|PS8 - grid|={diff:.3g}"
    )
    for label, ts in results.items():
        t = med[label]
        print(
            f"    {label:14s} {t:8.1f} us  {kv_bytes / t / 1e6:6.2f} TB/s  "
            f"(rounds: {', '.join(f'{x:.1f}' for x in ts)})"
        )
    ps = med[ps_label]
    print(
        f"    => PS8 {ps:.1f} us vs best grid {grid_best[1]} {grid_best[0]:.1f} us: "
        f"{(ps / grid_best[0] - 1) * 100:+.1f}%"
    )
    return name, ps, grid_best


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--skip-perf", action="store_true")
    parser.add_argument("--skip-check", action="store_true")
    parser.add_argument(
        "--skip-trace", action="store_true", help="skip the trace-shape checks"
    )
    parser.add_argument(
        "--perf-shapes", default="trace,traced,b8v,b17v,b64v,b1024d,trace_h2,b8v_h2,b64v_h2"
    )
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()

    if aiter.get_gfx() != "gfx1250":
        print(
            f"Skipping test_pa_muse_fp8_ps_asm.py: requires gfx1250, got {aiter.get_gfx()}"
        )
        return 0
    torch.set_default_device("cuda")
    cus = torch.cuda.get_device_properties(0).multi_processor_count

    results = []
    if not args.skip_check:
        results.append(check_metadata(TRACE, 8))
        results.append(check_metadata([1, 63, 64, 65, 257, 70000, 3000] * 40, 1))
        for kv_heads in (2, 4):
            for workers in (cus, 2 * cus):
                results += [
                    # decode, full, ragged
                    check([1, 63, 64, 65, 257], 1, kv_heads, -1, workers),
                    check([1, 65, 32769, 200000], 1, kv_heads, -1, workers),
                    # decode, window
                    check([2047, 2048, 2049, 2085], 1, kv_heads, 2047, workers),
                    check([2049, 4160, 70001], 1, kv_heads, 2047, workers),
                    # verify, full, ragged
                    check([8, 63, 65, 68, 131], 8, kv_heads, -1, workers),
                    check([8, 1100, 4100, 90000], 8, kv_heads, -1, workers),
                    # verify, window
                    check([2047, 2048, 2049, 2115, 50000], 8, kv_heads, 2047, workers),
                    # uniform batches
                    check([8192] * 8, 1, kv_heads, -1, workers),
                    check([4096] * 64, 8, kv_heads, -1, workers),
                    # sinks (every row)
                    check([65, 1000, 32769], 1, kv_heads, -1, workers, sinks=True),
                    check([8, 5000, 70000], 8, kv_heads, 2047, workers, sinks=True),
                    check([4096] * 16, 8, kv_heads, -1, workers, sinks=True),
                ]
            # PS8 default schedule; forced last-arrival mode; verify == decode
            results += [
                check_verify_vs_decode([8, 63, 65, 68, 131, 4100], kv_heads, -1),
                check_verify_vs_decode([2047, 2048, 2049, 2115, 5000], kv_heads, 2047),
                check([8, 1100, 4100, 90000], 8, kv_heads, -1),
                check([1, 65, 32769, 200000], 1, kv_heads, -1, sinks=True),
                check([8, 1100, 4100, 90000], 8, kv_heads, -1, fuse_mode="last",
                      expect={"mode": "last"}),
                check([2049, 4160, 70001], 1, kv_heads, 2047, sinks=True, fuse_mode="last",
                      expect={"mode": "last"}),
            ]  # fmt: skip
        if not args.skip_trace:
            results += [
                # default: Hkv 4 -> 256 workers, Q8P object, wait mode
                check(TRACE, 8, 4, -1, seed=5, expect={"mode": "wait", "q8": True}),
                check(TRACE, 8, 4, -1, sinks=True, seed=6),
                # 512 Hkv 4 workers are not all resident -> last-arrival fallback, 256-VGPR object
                check(
                    TRACE,
                    8,
                    4,
                    -1,
                    2 * cus,
                    seed=5,
                    expect={"mode": "last", "q8": False},
                ),
                check(TRACE, 8, 4, -1, 2 * cus, sinks=True, seed=6),
                check(TRACE, 1, 4, -1, seed=5),  # traced
                check(
                    TRACE, 8, 2, -1, seed=5, expect={"mode": "wait", "h2": True, "cluster": 16}
                ),  # trace_h2: 512 workers, ps8_h2
                check(TRACE, 8, 2, -1, sinks=True, seed=6, expect={"h2": True}),
                check_h2_bitwise(TRACE, -1),
                check_stress(TRACE, 8, 4),
                check_stress([131072] * 8, 8, 4),
            ]
        # PS8: ps8_h2 bitwise / cluster launch / metadata defaults
        results += [
            check_metadata_ps8(),
            check_h2_bitwise([8, 63, 65, 68, 131, 4100], -1),
            check_h2_bitwise([2047, 2048, 2049, 2115, 50000], 2047, sinks=True),
            check_h2_bitwise([8, 1100, 4100, 90000], -1, workers=7),
            check_h2_bitwise([131072] * 8, -1, timeout_us=1),
            check_h2_bitwise([4096] * 64 + [131072], -1, timeout_us=1),
            check_cluster_bitwise(TRACE, 8, 4),  # q8 object, 256 workers
            check_cluster_bitwise(TRACE, 1, 4),  # main object (decode)
            check_cluster_bitwise(TRACE, 8, 2),  # ps8_h2, 512 workers -> 256 workgroups
            check_cluster_bitwise([8, 1100, 4100, 90000], 8, 4, workers=9),  # 9 -> 16 workers
            check_cluster_bitwise([8, 1100, 4100, 90000], 8, 2, workers=9),  # h2: 5 -> 16 groups
            check_cluster_bitwise([16384] * 64, 1, 2),
            check([8, 1100, 4100, 90000], 8, 2, -1, workers=cus, expect={"h2": True}),
            check([8, 1100, 4100, 90000], 8, 2, -1, workers=cus, fuse_mode="last",
                  expect={"h2": False, "mode": "last"}),
        ]  # fmt: skip
        # PS7R: wait mode with fewer resident workgroups than assumed / very short poll limits
        half = cus // 2
        results += [
            check_nonresident([131072], 8, 4, half, expect_timeouts=True),  # b1v
            check_nonresident([131072], 1, 4, half),  # b1d
            check_nonresident([131072] + [4096] * 64, 8, 4, cus // 4),  # deferred arrivals
            check_nonresident([65536] * 4, 1, 2, half),
            # 9 workers on 8 CUs: the 8 mergers of request 0 time out, its tail piece (worker 8's
            # first item, a deferred arrival) arrives last -> exit-check merge
            check_nonresident([34816, 2048], 8, 4, 8, workers=9, expect_timeouts=True,
                              expect_exit_check=True),
            check([8, 1100, 4100, 90000], 8, 4, -1, timeout_us=1),
            check([1, 65, 32769, 200000], 1, 4, -1, sinks=True, timeout_us=1),
            check([131072] + [4096] * 64, 8, 4, -1, timeout_us=1, seed=4),
            check([65536] * 4, 8, 2, -1, timeout_us=1),
            # PS8: ps8_h2 with a quarter of the CUs (256 workers = 128 workgroups on 64 CUs)
            check_nonresident([131072], 8, 2, cus // 4, expect_timeouts=True),
            check_nonresident([131072] + [4096] * 64, 8, 2, cus // 4),
            check_nonresident(TRACE, 8, 2, cus // 4),
            check(TRACE, 8, 2, -1, timeout_us=1, seed=8, expect={"h2": True}),
        ]
        # dispatch: default "ps" (also for grid-eligible shapes); opt-in "auto" rule
        a = "auto"
        results += [
            check_dispatch([16384] * 32, 1, 4, "ps"),  # default: PS even where auto picks grid
            check_dispatch([16384] * 32, 1, 4, "ps", dispatch="ps"),
            check_dispatch([16384] * 32, 1, 4, "grid", dispatch=a),
            check_dispatch([16384] * 64, 1, 2, "grid", dispatch=a),
            check_dispatch([4096] * 1024, 1, 4, "grid", dispatch=a),  # many short requests
            check_dispatch([131072] * 12, 1, 4, "ps", dispatch=a),  # 384 grid WGs: partial wave
            check_dispatch([16384] * 32, 1, 4, "ps", sinks=True, dispatch=a),
            check_dispatch([16384] * 32, 1, 4, "ps", window_left=2047, dispatch=a),
            check_dispatch([16384] * 32, 8, 4, "ps", dispatch=a),  # verify
            check_dispatch([16384] * 31 + [16000], 1, 4, "ps", dispatch=a),  # unequal pages
            check_dispatch([16384] * 256, 1, 4, "ps", dispatch=a),  # 256 pages per CU
            check_dispatch([16384] * 8, 1, 4, "grid", dispatch="grid"),
        ]
        print(f"{sum(results)}/{len(results)} checks passed")

    if not args.skip_perf:
        summary = [perf(s, args.rounds) for s in args.perf_shapes.split(",") if s]
        print(
            "summary (median of rounds, cold KV, us): shape | PS8 | best grid | PS8 vs grid"
        )
        for name, ps, (g, label) in summary:
            print(
                f"    {name:8s} | {ps:7.1f} | {g:7.1f} ({label}) | {(ps / g - 1) * 100:+.1f}%"
            )

    ok = all(results)
    print("ALL PASS" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
