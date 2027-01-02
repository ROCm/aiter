# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""AITER_MLA_DECODE_GFX942_FAST: routing, max error vs float64, plan updates, HIP graph replay."""

import math

import torch

import aiter
from aiter import dtypes, mla_fast
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.attention import decode_update_mla_metadata_v1

torch.set_default_device("cuda")

NHEAD, DIM, V_DIM, NUM_KV, SPLITS = 16, 576, 512, 1 << 20, 16
PLAN_ORDER = (
    "work_meta_data",
    "work_info_set",
    "work_indptr",
    "reduce_indptr",
    "reduce_final_map",
    "reduce_partial_map",
)


def indptrs(kv_lens, qlen=1):
    batch = len(kv_lens)
    return (
        torch.arange(batch + 1).int() * qlen,
        torch.tensor([0] + kv_lens).cumsum(0).int(),
        torch.ones(batch, dtype=torch.int),
    )


def make_plan(kv_lens, qlen, plan=None, topk=-1):
    batch = len(kv_lens)
    if plan is None:
        info = aiter.get_mla_metadata_info_v1(
            batch,
            qlen,
            NHEAD,
            dtypes.bf16,
            dtypes.fp8,
            is_sparse=False,
            fast_mode=True,
            num_kv_splits=SPLITS,
        )
        names = [PLAN_ORDER[i] for i in (0, 2, 1, 3, 4, 5)]
        plan = {n: torch.empty(s, dtype=t) for n, (s, t) in zip(names, info)}
    aiter.get_mla_metadata_v1(
        *indptrs(kv_lens, qlen),
        NHEAD,
        1,
        True,
        *(plan[n] for n in PLAN_ORDER),
        page_size=1,
        kv_granularity=16,
        max_seqlen_qo=qlen,
        uni_seqlen_qo=qlen,
        fast_mode=True,
        topk=topk,
        max_split_per_batch=SPLITS,
        dtype_q_nope=dtypes.bf16,
        dtype_kv_nope=dtypes.fp8,
    )
    return plan


def update_plan(plan, new_lens, reject):
    decode_update_mla_metadata_v1(
        *indptrs(new_lens),
        NHEAD,
        1,
        True,
        *(plan[n] for n in PLAN_ORDER),
        dtype_q=dtypes.bf16,
        dtype_kv=dtypes.fp8,
        num_reject_tokens=torch.tensor(reject).int(),
    )


class Decode:
    def __init__(self):
        kv, self.kv_scale = aiter.per_tensor_quant(
            torch.randn((NUM_KV, DIM)) * 0.5, quant_dtype=dtypes.fp8
        )
        self.kv = kv.view(-1, 1, 1, DIM)
        self.kv64 = kv.double() * self.kv_scale.double()
        self.calls = 0

    def __call__(self, q, ptrs, kv_indices, qlen, sm_scale, plan, out=None, **kwargs):
        if out is None:
            out = torch.full((q.shape[0], NHEAD, V_DIM), math.nan, dtype=torch.bfloat16)
        qo_indptr, kv_indptr, last_page_lens = ptrs
        aiter.mla.mla_decode_fwd(
            q,
            self.kv,
            out,
            qo_indptr,
            kv_indptr,
            kv_indices,
            last_page_lens,
            qlen,
            sm_scale=sm_scale,
            kv_scale=self.kv_scale,
            num_kv_splits=SPLITS,
            **plan,
            **kwargs,
        )
        return out

    def max_error(self, q, kv_lens, kv_indices, sm_scale, out):
        err, start = 0.0, 0
        for b, length in enumerate(kv_lens):
            kv = self.kv64[kv_indices[start : start + length].long()]
            p = torch.softmax(q[b].double() @ kv.T * sm_scale, dim=-1)
            ref = p @ kv[:, :V_DIM]
            err = max(err, float((out[b].double() - ref).abs().max()))
            start += length
        return err

    def check_error(self, name, q, kv_lens, kv_indices, sm_scale, outs):
        assert bool(torch.isfinite(outs[1]).all()), f"{name}: non-finite output"
        off, on = (self.max_error(q, kv_lens, kv_indices, sm_scale, o) for o in outs)
        print(f"{name}: max error vs fp64: default {off:.4e} fast {on:.4e}")
        assert on <= off, f"{name}: larger max error than the default path"


def random_inputs(kv_lens, qlen=1):
    q = (torch.randn((len(kv_lens) * qlen, NHEAD, DIM)) * 0.5).to(torch.bfloat16)
    return q, torch.randint(0, NUM_KV, (sum(kv_lens),)).int()


def check_routes_and_error(decode):
    lo, hi, scale = mla_fast.MIN_BATCH, mla_fast.MAX_BATCH, 1.0 / math.sqrt(192)
    cases = [
        ([8192] * 64, 1, scale),
        ([8191] * 64, 1, scale),
        ([4097] * hi, 1, scale),
        ([60000] + [16] * 63, 1, scale),
        ([1] * 64, 1, scale),
        (torch.randint(1, 9000, (64,)).tolist(), 1, 0.5),
        (torch.randint(3000, 9000, (lo,)).tolist(), 1, scale),
        ([300] * (lo - 1), 1, scale),
        ([300] * (hi + 1), 1, scale),
        ([300] * 64, 2, scale),
    ]
    for kv_lens, qlen, sm_scale in cases:
        batch = len(kv_lens)
        q, kv_indices = random_inputs(kv_lens, qlen)
        outs = []
        for on in (False, True):
            mla_fast.set_enabled(on)
            decode.calls = 0
            plan = make_plan(kv_lens, qlen)
            ptrs = indptrs(kv_lens, qlen)
            outs.append(decode(q, ptrs, kv_indices, qlen, sm_scale, plan))
            expected = int(on and qlen == 1 and lo <= batch <= hi)
            assert decode.calls == expected, (batch, qlen, on, decode.calls)
        name = f"batch {batch} kv {kv_lens[:2]} qlen {qlen} scale {sm_scale:.3f}"
        if decode.calls:
            decode.check_error(name, q, kv_lens, kv_indices, sm_scale, outs)
        else:
            assert torch.equal(outs[0], outs[1]), name


def check_pool_limit(decode):
    kv_lens = [300] * 64
    q, kv_indices = random_inputs(kv_lens)
    mla_fast.set_enabled(True)
    plan, limit = make_plan(kv_lens, 1), mla_fast.MAX_KV_BYTES
    decode.calls = 0
    for mla_fast.MAX_KV_BYTES in (NUM_KV * DIM - 1, NUM_KV * DIM):
        decode(q, indptrs(kv_lens), kv_indices, 1, 0.5, plan)
    mla_fast.MAX_KV_BYTES = limit
    assert decode.calls == 1, ("pool limit", decode.calls)


def check_empty_requests(decode):
    scale, full = 1.0 / math.sqrt(192), [300] * 64
    q, kv_indices = random_inputs(full)
    failed = []

    def fail_if(bad, name):
        print(f"empty requests, {name}: {'FAILED' if bad else 'ok'}", flush=True)
        if bad:
            failed.append(name)

    mla_fast.set_enabled(True)
    for name, kv_lens in (
        ("one at the end", full[:63] + [0]),
        ("16 at the end", full[:48] + [0] * 16),
        ("one at the start", [0] + full[:63]),
        ("three in a row between requests", full[:30] + [0] * 3 + full[:31]),
        ("all", [0] * 64),
    ):
        ones, rows, start = [max(n, 1) for n in kv_lens], [], 0
        for n in kv_lens:
            rows += range(start, start + n) if n else [max(start - 1, 0)]
            start += n
        real = torch.tensor(kv_lens) > 0
        plan = make_plan(ones, 1)
        want = decode(q, indptrs(ones), kv_indices[rows], 1, scale, plan)
        plan = make_plan(full, 1)
        make_plan(kv_lens, 1, plan)
        out = torch.full((64, NHEAD, V_DIM), 7.0, dtype=torch.bfloat16)
        decode(q, indptrs(kv_lens), kv_indices, 1, scale, plan, out)
        fail_if(not torch.equal(out[real], want[real]), f"{name}, after another plan")
        fail_if(not (out[~real] == 7.0).all(), f"{name}, rows left alone")
        plan = make_plan(kv_lens, 1)
        tab = mla_fast._live[plan["work_info_set"].data_ptr()]
        tab.work.fill_(-7)
        tab.merge.fill_(-7)
        make_plan(kv_lens, 1, plan)
        written = not bool((tab.work == -7).any() or (tab.merge == -7).any())
        fail_if(not written, f"{name}, first plan")
        if written:
            out = decode(q, indptrs(kv_lens), kv_indices, 1, scale, plan)
            fail_if(not torch.equal(out[real], want[real]), f"{name}, first call")
        if 0 < int(real.sum()) and written:
            keep = [n for n in kv_lens if n]
            mla_fast.set_enabled(False)
            off = decode(
                q[real], indptrs(keep), kv_indices, 1, scale, make_plan(keep, 1)
            )
            mla_fast.set_enabled(True)
            outs = (off, out[real])
            decode.check_error(name, q[real], keep, kv_indices, scale, outs)
    assert not failed, "empty requests: " + "; ".join(failed)


def check_long_requests():
    mla_fast.set_enabled(True)
    for kv_lens in ([2_000_000] * 128, [7_456_426] * 24, [7_456_426] + [1] * 127):
        key = torch.empty(1, dtype=torch.int32)
        mla_fast.plan(indptrs(kv_lens)[1], key, True, -1)
        blocks = 0
        for row in mla_fast._live[key.data_ptr()].work.tolist():
            waves = row[4], 4 - row[4]
            for n, k, m in zip(row[2:4], waves, row[11:13]):
                for j in range(k if n else 0):
                    got = ((n + k - 1 - j) * m % 2**32) >> 16
                    assert got == max(n - j + k - 1, 0) // k, ("long requests", n, k)
                blocks += n
        assert blocks == sum((n + 15) // 16 for n in kv_lens), "long requests"


def check_batch_kernels(decode):
    scale, launch, seen = 1.0 / math.sqrt(192), mla_fast._launch, []

    def spy(co, symbol, *args):
        seen.append(symbol)
        return launch(co, symbol, *args)

    mla_fast.set_enabled(True)
    mla_fast._launch = spy
    try:
        for kv_lens in ([300] * 63, [300] * 64, [300] * 65, [300] * 128):
            q, kv_indices = random_inputs(kv_lens)
            plan = make_plan(kv_lens, 1)
            seen.clear()
            decode(q, indptrs(kv_lens), kv_indices, 1, scale, plan)
            b64 = [symbol.endswith("_b64_fast") for symbol in seen]
            assert b64 == [len(kv_lens) == 64] * 2, (len(kv_lens), seen)
    finally:
        mla_fast._launch = launch
    most = 0
    for kv_lens in (
        [8192] * 64,
        [60000] + [16] * 63,
        [9000, 40] * 32,
        [90000] * 3 + [500] * 61,
    ):
        plan = make_plan(kv_lens, 1)
        tab = mla_fast._live[plan["work_info_set"].data_ptr()]
        rows = [row[1 : 1 + row[0]] for row in tab.merge.tolist()]
        places = [place for row in rows for place in row]
        assert len(set(places)) == len(places), "two partials in one place"
        assert max(places) < tab.num_partials, "partial out of the buffer"
        for b, row in enumerate(rows):
            if len(row) <= mla_fast.SLOTS:
                first = b * mla_fast.SLOTS
                assert row == list(range(first, first + len(row))), "slot"
        most = max(most, *(len(row) for row in rows))
    assert most > mla_fast.SLOTS, "no request with more partials than slots"


def check_declined(decode):
    kv_lens, scale = [300] * 64, 1.0 / math.sqrt(192)
    q, kv_indices = random_inputs(kv_lens)
    ptrs = indptrs(kv_lens)

    def run(calls, name, plan, **kwargs):
        decode.calls = 0
        out = decode(q, ptrs, kv_indices, 1, scale, plan, **kwargs)
        assert decode.calls == calls, (name, decode.calls)
        return out

    mla_fast.set_enabled(False)
    default = run(0, "switch off", make_plan(kv_lens, 1))
    mla_fast.set_enabled(True)
    plan = make_plan(kv_lens, 1)
    run(1, "covered call", plan)
    out = run(0, "return_logits", plan, return_logits=True)
    assert torch.equal(out, default), "return_logits"
    for name, extra in (("return_lse", True), ("g_kv_indptr", ptrs[1])):
        try:
            run(0, name, plan, **{name: extra})
        except RuntimeError as e:
            print(f"{name}: {str(e)[:80]}")
            assert decode.calls == 0, name
    args = [None, q, decode.kv, out, NHEAD, 1, 1, 1, decode.kv_scale, 1, kv_indices]
    args[0] = plan["work_info_set"]
    assert mla_fast.table(*args) is not None, "covered arguments"
    args[5] = 2
    assert mla_fast.table(*args) is None, "two KV heads"
    args[3], args[5] = out.half(), 1
    assert mla_fast.table(*args) is None, "fp16 output"
    args[3] = torch.cat([out, out[:1]])
    assert mla_fast.table(*args) is None, "extra output row"
    args[2], args[3] = decode.kv.view(-1, 2, 1, DIM), out
    assert mla_fast.table(*args) is None, "two KV rows per page"
    args[2] = decode.kv
    for i, name in ((0, "plan"), (1, "q"), (2, "kv"), (3, "o"), (8, "scale")):
        moved = [*args]
        moved[i] = args[i].cpu()
        assert mla_fast.table(*moved) is None, f"{name} on the CPU"
    assert mla_fast.table(*args[:-1], kv_indices.cpu()) is None, "indices on the CPU"
    assert mla_fast.table(*args) is not None, "covered arguments again"
    mla_fast.plan(ptrs[1].cpu(), args[0], True)
    assert mla_fast.table(*args) is None, "plan from kv_indptr on the CPU"
    make_plan(kv_lens, 1, plan, topk=300)
    out = run(0, "topk plan in the same buffers", plan)
    assert torch.equal(out, default), "topk plan"
    update_plan(plan, kv_lens, [1] * 64)
    run(0, "update of a topk plan", plan)
    make_plan(kv_lens, 1, plan)
    run(1, "covered call again", plan)


def check_update(decode):
    sm_scale = 1.0 / math.sqrt(192)
    kv_lens = torch.randint(2, 9000, (64,)).tolist()
    reject = [b % 3 for b in range(64)]
    new_lens = [n + 1 - r for n, r in zip(kv_lens, reject)]
    q, kv_indices = random_inputs(new_lens)
    outs = []
    for on in (False, True):
        mla_fast.set_enabled(on)
        decode.calls = 0
        plan = make_plan(kv_lens, 1)
        update_plan(plan, new_lens, reject)
        outs.append(decode(q, indptrs(new_lens), kv_indices, 1, sm_scale, plan))
        assert decode.calls == int(on), ("update", on, decode.calls)
    decode.check_error("in-place update", q, new_lens, kv_indices, sm_scale, outs)


def check_graph(decode):
    sm_scale = 1.0 / math.sqrt(192)
    lens = [[1] * 64, *(torch.randint(1, 4000, (64,)).tolist() for _ in range(3))]
    lens.append([n + 1 for n in lens[-1]])
    lens.append(lens[1][:40] + [1] * 24)
    inputs = [random_inputs(n) for n in lens]
    mla_fast.set_enabled(True)
    decode.calls = 0
    q = inputs[0][0].clone()
    kv_indices = torch.zeros(64 * 4000, dtype=torch.int)
    out = torch.empty((64, NHEAD, V_DIM), dtype=torch.bfloat16)
    ptrs = indptrs(lens[0])
    plan = make_plan(lens[0], 1)
    decode(q, ptrs, kv_indices, 1, sm_scale, plan, out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        decode(q, ptrs, kv_indices, 1, sm_scale, plan, out)
    assert decode.calls == 2, ("graph", decode.calls)
    for kv_lens, (new_q, new_indices) in zip(lens, inputs):
        q.copy_(new_q)
        kv_indices[: new_indices.numel()].copy_(new_indices)
        make_plan(kv_lens, 1, plan)
        out.fill_(math.nan)
        graph.replay()
        fresh, ptrs = make_plan(kv_lens, 1), indptrs(kv_lens)
        eager = decode(new_q, ptrs, new_indices, 1, sm_scale, fresh)
        assert torch.equal(out, eager), "graph replay differs from the eager call"
    print("graph replay: same bits as the eager call after every re-plan")


def main():
    if get_gfx_runtime() != "gfx942":
        print("skipped: gfx942 only")
        return
    torch.manual_seed(0)
    decode = Decode()
    stage1, was_on = mla_fast.stage1, mla_fast.enabled()

    def counted(*args):
        decode.calls += 1
        return stage1(*args)

    mla_fast.stage1 = counted
    try:
        check_update(decode)
        check_graph(decode)
        check_routes_and_error(decode)
        check_pool_limit(decode)
        check_batch_kernels(decode)
        check_declined(decode)
        check_empty_requests(decode)
        check_long_requests()
    finally:
        mla_fast.stage1 = stage1
        mla_fast.set_enabled(was_on)
    print("gfx942 fast MLA decode: all checks pass")


if __name__ == "__main__":
    main()
