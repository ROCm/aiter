# SPDX-License-Identifier: MIT
"""Correctness of the fused all-reduce + AttnRes read on one node: the decode op (OneShotAllReduceAttnRes: the one-shot all-reduce with the AttnRes epilogue) directly, and
both kernels through the entry point CustomAllreduce.fused_allreduce_attn_res and its policy.

The fused kernel runs up to FUSED_MAX_TOKENS tokens; above that the op returns None and the caller keeps its own
all-reduce + read, which the test checks too. Every call gets new inputs, so a kernel that reads a peer's data
from an earlier call fails; the same holds for CUDA-graph replays. The reference reduces in fp32 over the ranks,
rounds the sum and the prefix to bf16 as the op does, and runs the read in fp64. Fused calls: the prefix bit for
bit, the read within 0.03 of the reference. As in tensor parallelism, the weights, the residual and the bank are the
same on every rank and only the partial sums differ; every rank is graded. The CUDA graph holds several calls with
different nvb, so a call that reuses an earlier call's slots or flags fails. The public entry point
CustomAllreduce.fused_allreduce_attn_res is checked the same way. A row must give the same bits at any batch size.

    python op_tests/multigpu_tests/test_flydsl_allreduce_attn_res.py --tp 8
    python op_tests/multigpu_tests/test_flydsl_allreduce_attn_res.py --tp 8 --bench [--shapes 1:8 2048:3] [--csv shapes.csv]
    add --hidden H for another hidden size (a multiple of 512; the policy fuses only at 7168, so another width
    tests the kernels directly and the entry point returns None)
"""

import argparse
import os
import time

import torch
import torch.distributed as dist
from torch.multiprocessing import Pool, set_start_method

H = 7168  # --hidden; the policy has rules for 7168 (Kimi-K3) only, other widths never fuse there
NB = 9
TOL = 3e-2
# The default run (CI) takes one case per path the dispatch runs (decode M <= 8, prefill M > 8, a declined call);
# --full adds the sweeps (aiter PR #9516's convention for multi-GPU tests).
CASES_M_FULL = (1, 3, 8, 9, 28, 32)
CASES_NVB_FULL = tuple(range(1, 9))
CASES_M = (1, 8, 9)
CASES_NVB = (1, 8)
GRAPH_M = (1, 8)
GRAPH_NVB_FULL = (1, 5, 8)  # one call each, captured in one graph
GRAPH_NVB = (1, 8)
FACADE_M_FULL = (1, 8, 9)
FACADE_M = (1, 9)
# Eager calls through the entry point and its policy (allreduce_policy.fused_attn_res_takes): (place, tokens, nvb, fused?)
POLICY_CASES_FULL = (
    ("after_attention", 1024, 1, True),
    ("after_attention", 64, 8, True),
    ("after_attention", 2048, 2, False),
    ("after_attention", 2048, 3, True),
    ("after_moe", 1024, 8, False),
    ("after_moe", 2048, 3, True),
    ("after_moe", 4096, 8, False),
    ("after_attention", 4096, 8, False),
    ("after_moe", 4, 8, False),
    # token counts that are not a multiple of the world size (padded inside the kernel)
    ("after_attention", 65, 1, True),
    ("after_attention", 1027, 8, True),
    ("after_attention", 2049, 3, True),
    ("after_moe", 2055, 8, True),
    ("after_attention", 4001, 8, True),
)
# default run: a fused prefill, one the policy declines, one past its largest M, a decode call it declines, and an M
# that is not a multiple of the world size
POLICY_CASES = (
    ("after_attention", 1024, 1, True),
    ("after_attention", 2048, 2, False),
    ("after_moe", 4096, 8, False),
    ("after_moe", 4, 8, False),
    ("after_attention", 2049, 3, True),
)


def _reference(parts_sum, residual, bank, nvb, cw, ow, eps=1e-6):
    prefix = (residual.float() + parts_sum.bfloat16().float()).bfloat16()
    cand = torch.cat([bank[:, :nvb], prefix[:, None]], 1).double()
    dot = (cand * cw.double()).sum(-1)
    score = dot / torch.sqrt((cand * cand).sum(-1) / H + eps)
    w = torch.softmax(score, -1)
    mix = (w[..., None] * cand).sum(1)
    out = mix / torch.sqrt((mix * mix).sum(-1, keepdim=True) / H + eps) * ow.double()
    return out, prefix


def _worker(rank, world, init_method, hidden=H, full=False):
    global H, CASES_M, CASES_NVB, GRAPH_NVB, FACADE_M, POLICY_CASES
    H = hidden
    if full:
        CASES_M, CASES_NVB, GRAPH_NVB = CASES_M_FULL, CASES_NVB_FULL, GRAPH_NVB_FULL
        FACADE_M, POLICY_CASES = FACADE_M_FULL, POLICY_CASES_FULL
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        "gloo", init_method=init_method, world_size=world, rank=rank
    )
    group = dist.group.WORLD
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce
    from aiter.jit.utils.chip_info import get_gfx
    from aiter.ops.flydsl import allreduce_policy as policy
    from aiter.ops.flydsl.one_shot_allreduce import (
        ATTN_RES_MAX_TOKENS as FUSED_MAX_TOKENS,
    )
    from aiter.ops.flydsl.one_shot_allreduce import OneShotAllReduceAttnRes

    def policy_fuses(place, m, nvb):
        return policy.fused_attn_res_takes(
            place,
            m,
            nvb,
            graph=torch.cuda.is_current_stream_capturing(),
            arch=get_gfx(),
            link=policy.detect_link(),
            world_size=world,
            hidden=H,
        )

    ca = CustomAllreduce(group, dev)
    op = OneShotAllReduceAttnRes(
        group=group,
        device=dev,
        rank=rank,
        world_size=world,
        hidden=H,
    )
    # shared: the same stream on every rank (weights, residual, bank); own: this rank's partial sums
    shared = torch.Generator().manual_seed(1000)
    own = torch.Generator().manual_seed(2000 + rank)

    def rnd(*shape, scale=1.0, gen=shared):
        return (torch.randn(*shape, generator=gen) * scale).to(dev)

    cw = rnd(H, scale=0.05).float()
    ow = (1.0 + 0.1 * rnd(H)).float()

    def fresh(m, inp, residual, bank):
        inp.copy_(rnd(m, H, scale=2.0, gen=own))
        residual.copy_(rnd(m, H, scale=4.0))
        bank.copy_(rnd(m, NB, H, scale=4.0))
        # the kernel sums in fp32 in rank order 0..world-1; a reduction in another order can round differently
        parts = [torch.empty(m, H) for _ in range(world)]
        dist.all_gather(parts, inp.float().cpu(), group=group)
        total = parts[0]
        for p in parts[1:]:
            total = total + p
        return total.to(dev)

    def check(tag, got, parts_sum, inp, residual, bank, nvb):
        if not op.fuses(inp.shape[0], nvb):
            return (tag + " returns None", 0.0, True, got is None)
        if got is None:
            return (tag + " returned None", float("nan"), False, False)
        ref_out, ref_prefix = _reference(parts_sum, residual, bank, nvb, cw, ow)
        e_out = (got[0].double() - ref_out).abs().max().item()
        exact = torch.equal(got[1], ref_prefix)
        return (tag, e_out, exact, e_out <= TOL and exact)

    rows = []
    for m in CASES_M:
        for nvb in CASES_NVB:
            inp = torch.empty(m, H, dtype=torch.bfloat16, device=dev)
            residual = torch.empty_like(inp)
            bank = torch.empty(m, NB, H, dtype=torch.bfloat16, device=dev)
            branch = "fused" if op.fuses(m, nvb) else "not fused"
            for call in range(3):
                s = fresh(m, inp, residual, bank)
                got = op(inp, residual, bank, nvb, cw, ow)
                torch.cuda.synchronize()
                rows.append(
                    check(
                        f"M={m} nvb={nvb} {branch} eager call {call}",
                        got,
                        s,
                        inp,
                        residual,
                        bank,
                        nvb,
                    )
                )
    # Batch invariance: the rows of a batch of k give the same bits as the same rows inside a batch of
    # FUSED_MAX_TOKENS (a row's sums must not depend on the batch size).
    nvb, mb = 8, FUSED_MAX_TOKENS
    inp = torch.empty(mb, H, dtype=torch.bfloat16, device=dev)
    residual = torch.empty_like(inp)
    bank = torch.empty(mb, NB, H, dtype=torch.bfloat16, device=dev)
    fresh(mb, inp, residual, bank)
    full = op(inp, residual, bank, nvb, cw, ow)[0].clone()
    for k in range(1, mb):
        got = op(inp[:k].clone(), residual[:k].clone(), bank[:k].clone(), nvb, cw, ow)
        torch.cuda.synchronize()
        same = torch.equal(got[0], full[:k])
        diff = (got[0].float() - full[:k].float()).abs().max().item()
        rows.append(
            (f"M={k} nvb={nvb} rows equal to the same rows of M={mb}", diff, same, same)
        )
    # The public entry point: CustomAllreduce.fused_allreduce_attn_res runs the fused kernel where it takes the
    # shapes and returns None elsewhere, so the caller keeps its own all-reduce + read.
    for m in FACADE_M:
        nvb = 8
        inp = torch.empty(m, H, dtype=torch.bfloat16, device=dev)
        residual = torch.empty_like(inp)
        bank = torch.empty(m, NB, H, dtype=torch.bfloat16, device=dev)
        s = fresh(m, inp, residual, bank)
        got = ca.fused_allreduce_attn_res(inp, residual, bank, nvb, cw, ow)
        torch.cuda.synchronize()
        tag = f"M={m} nvb={nvb} CustomAllreduce.fused_allreduce_attn_res"
        if policy_fuses("after_attention", m, nvb):
            rows.append(check(tag, got, s, inp, residual, bank, nvb))
        else:
            rows.append((tag + " returns None (policy)", 0.0, True, got is None))
    # Inputs the kernels do not take (an fp16 stream, a strided residual) get None, so the caller keeps its own
    # path, instead of an error.
    for tag, dt, strided in (
        ("fp16 input", torch.float16, False),
        ("strided residual", torch.bfloat16, True),
    ):
        m, nvb = 8, 8
        inp = torch.zeros(m, H, dtype=dt, device=dev)
        residual = (
            torch.zeros(m, 2 * H, dtype=dt, device=dev)[:, ::2]
            if strided
            else torch.zeros_like(inp)
        )
        bank = torch.zeros(m, NB, H, dtype=torch.bfloat16, device=dev)
        got = ca.fused_allreduce_attn_res(inp, residual, bank, nvb, cw, ow)
        rows.append((f"M={m} nvb={nvb} {tag} returns None", 0.0, True, got is None))
    # The policy, eager calls: prefill through FlyQuickAllReduceAttnResPrefill where it pays, None elsewhere, at both places of a layer.
    for place, m, nvb, fused in POLICY_CASES:
        inp = torch.empty(m, H, dtype=torch.bfloat16, device=dev)
        residual = torch.empty_like(inp)
        bank = torch.empty(m, NB, H, dtype=torch.bfloat16, device=dev)
        s = fresh(m, inp, residual, bank)
        got = ca.fused_allreduce_attn_res(inp, residual, bank, nvb, cw, ow, place=place)
        torch.cuda.synchronize()
        fused = (
            fused and H == 7168
        )  # the table is the 7168 entry; other widths have none
        tag = f"M={m} nvb={nvb} {place} policy {'fused' if fused else 'None'}"
        if not fused:
            rows.append((tag, 0.0, True, got is None))
            continue
        if got is None:
            rows.append((tag + " returned None", float("nan"), False, False))
            continue
        ref_out, ref_prefix = _reference(s, residual, bank, nvb, cw, ow)
        e_out = (got[0].double() - ref_out).abs().max().item()
        exact = torch.equal(got[1], ref_prefix)
        rows.append((tag, e_out, exact, e_out <= TOL and exact))
    # Counter wrap: the prefill kernel's call counters (start / end flags, cpq epoch) and its grid-barrier generation
    # are preset just below the i32 wrap, and tmp is poisoned before every call. A wait that missed the wrap would
    # pass at once and read the poisoned tmp, so each call across the wrap must still match the reference.
    pf = ca._fly_attn_res._prefill.get(H) if ca._fly_attn_res is not None else None
    if pf is not None:
        from aiter.ops.flydsl.kernels.comm.fused_attn_res_layout import (
            CHE_OFF,
            CHF_OFF,
            CHQ_MAX,
            CNT_OFF,
            END_OFF,
            GBAR_OFF,
            START_OFF,
        )
        from aiter.ops.flydsl.kernels.comm.transport import WORLD as SLOTS

        m, nvb = 2048, 3  # fused eagerly after attention
        inp = torch.empty(m, H, dtype=torch.bfloat16, device=dev)
        residual = torch.empty_like(inp)
        bank = torch.empty(m, NB, H, dtype=torch.bfloat16, device=dev)
        top = 2**31 - 1
        torch.cuda.synchronize()
        dist.barrier(group=group)
        f = pf.flags
        for nwg, gb in pf._gslot.items():
            # as after a call: count c, the peers' start flags c - 1 and end flags c. The next call's start flag
            # is top, its end flag wraps to INT_MIN, the call after starts past the wrap.
            c = top - 1
            f[CNT_OFF : CNT_OFF + nwg] = c
            f[START_OFF : START_OFF + nwg * SLOTS] = c - 1
            f[END_OFF : END_OFF + nwg * SLOTS] = c
            f[CHE_OFF + gb] = top  # cpq epoch: the next call's wraps
            chf = CHF_OFF + gb * CHQ_MAX * SLOTS
            f[chf : chf + CHQ_MAX * SLOTS] = top
            f[GBAR_OFF + gb * 2 + 1] = top  # barrier generation
        torch.cuda.synchronize()
        dist.barrier(group=group)
        for call in range(3):
            s = fresh(m, inp, residual, bank)
            pf.tmp.fill_(float("nan"))
            torch.cuda.synchronize()
            dist.barrier(group=group)
            got = ca.fused_allreduce_attn_res(inp, residual, bank, nvb, cw, ow)
            torch.cuda.synchronize()
            tag = f"M={m} nvb={nvb} prefill counters across the i32 wrap, call {call}"
            if got is None:
                rows.append((tag + " returned None", float("nan"), False, False))
                continue
            ref_out, ref_prefix = _reference(s, residual, bank, nvb, cw, ow)
            e_out = (got[0].double() - ref_out).abs().max().item()
            exact = torch.equal(got[1], ref_prefix)
            rows.append((tag, e_out, exact, e_out <= TOL and exact))
    # A failure on one rank only (rank 1): a compile that fails, then an IPC allocation that fails. Every rank
    # must decline the width (None from then on) instead of hanging in the kernel or in the buffer exchange.
    if H == 7168 and world > 1:
        from aiter.dist.device_communicators.flydsl_backends import (
            FlyDSLAllReduceAttnRes,
        )
        from aiter.ops.flydsl.communication_ops_host_utils import IpcSymmetricHeap
        from aiter.ops.flydsl.one_shot_allreduce import (
            OneShotAllReduceAttnRes as dec_cls,
        )

        def boom(*a, **k):
            raise RuntimeError("injected failure on rank 1")

        from aiter.ops.flydsl.fused_ar_attn_res_prefill import (
            FlyQuickAllReduceAttnResPrefill as pf_cls,
        )

        for what, owner, name in (
            ("kernel build (local, before the engines' collectives)", dec_cls, "_spec"),
            ("compile", dec_cls, "compile_only"),
            ("prefill compile", pf_cls, "compile_only"),
            ("IPC allocation", IpcSymmetricHeap, "create_tensor"),
        ):
            torch.cuda.synchronize()
            dist.barrier(group=group)
            backend = FlyDSLAllReduceAttnRes(group=group, device=dev)
            orig = getattr(owner, name)
            if rank == 1:
                setattr(owner, name, boom)
            try:
                primed = backend.prime(H)
            finally:
                setattr(owner, name, orig)
            m, nvb = 8, 8
            inp = torch.empty(m, H, dtype=torch.bfloat16, device=dev)
            residual = torch.empty_like(inp)
            bank = torch.empty(m, NB, H, dtype=torch.bfloat16, device=dev)
            fresh(m, inp, residual, bank)
            declined = not primed and not backend.ready(H)
            backend.close()
            rows.append(
                (
                    f"hidden={H} {what} failure on rank 1: every rank declines",
                    0.0,
                    True,
                    declined,
                )
            )
        # A second eps pair of a width failing on rank 1 must not release the engines the first pair is serving:
        # the first pair stays ready and correct (decode and prefill).
        torch.cuda.synchronize()
        dist.barrier(group=group)
        backend = FlyDSLAllReduceAttnRes(group=group, device=dev)
        primed_a = backend.prime(H)
        orig = dec_cls.compile_only
        if rank == 1:
            dec_cls.compile_only = boom
        try:
            primed_b = backend.prime(H, 1e-5, 1e-5)
        finally:
            dec_cls.compile_only = orig
        for m, nvb in ((8, 8), (2048, 8)):
            tag = (
                f"hidden={H} eps B fails on rank 1, eps A still serves M={m} nvb={nvb}"
            )
            inp = torch.empty(m, H, dtype=torch.bfloat16, device=dev)
            residual = torch.empty_like(inp)
            bank = torch.empty(m, NB, H, dtype=torch.bfloat16, device=dev)
            s = fresh(m, inp, residual, bank)
            if not (primed_a and not primed_b and backend.ready(H)):
                rows.append(
                    (tag + f": primed A {primed_a} B {primed_b}", 0.0, False, False)
                )
                continue
            got = backend.run(inp, residual, bank, nvb, cw, ow, 1e-6, 1e-6)
            torch.cuda.synchronize()
            ref_out, ref_prefix = _reference(s, residual, bank, nvb, cw, ow)
            e_out = (got[0].double() - ref_out).abs().max().item()
            exact = torch.equal(got[1], ref_prefix)
            rows.append((tag, e_out, exact, e_out <= TOL and exact))
        backend.close()
    # Under CUDA graph capture the policy keeps the separate path from 9 to 2047 tokens (only GPU time counts there):
    # a decode batch of 64 requests captured into a graph gets None, while the same call eagerly fuses.
    m, nvb = 64, 8
    inp = torch.empty(m, H, dtype=torch.bfloat16, device=dev)
    residual = torch.empty_like(inp)
    bank = torch.empty(m, NB, H, dtype=torch.bfloat16, device=dev)
    fresh(m, inp, residual, bank)
    torch.cuda.synchronize()
    dist.barrier(group=group)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with ca.capture(), torch.cuda.graph(graph, stream=stream):
        got = ca.fused_allreduce_attn_res(inp, residual, bank, nvb, cw, ow)
    torch.cuda.current_stream().wait_stream(stream)
    rows.append(
        (
            f"M={m} nvb={nvb} under graph capture returns None (policy)",
            0.0,
            True,
            got is None,
        )
    )
    # Prefill under a graph capture (the policy fuses 2048-4095 tokens there), replayed on fresh inputs: a call of
    # M % world == 0 reads the ranks' inputs in place (registered when the capture ends, no copy-in); another M
    # copies its input in, inside the graph.
    pf = ca._fly_attn_res._prefill.get(H) if ca._fly_attn_res is not None else None
    for m in (2048, 2050):
        calls = []
        for nvb in (3, 8):
            inp = torch.empty(m, H, dtype=torch.bfloat16, device=dev)
            residual = torch.empty_like(inp)
            bank = torch.empty(m, NB, H, dtype=torch.bfloat16, device=dev)
            fresh(m, inp, residual, bank)
            ca.fused_allreduce_attn_res(inp, residual, bank, nvb, cw, ow)
            calls.append((nvb, inp, residual, bank))
        torch.cuda.synchronize()
        dist.barrier(group=group)
        rows0 = pf._graph._filled if pf is not None else 0
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with ca.capture(), torch.cuda.graph(graph, stream=stream):
            outs = [
                ca.fused_allreduce_attn_res(inp, residual, bank, nvb, cw, ow)
                for nvb, inp, residual, bank in calls
            ]
        torch.cuda.current_stream().wait_stream(stream)
        registered = (pf._graph._filled - rows0) if pf is not None else 0
        mode = "in place" if m % world == 0 else "copy-in"
        want = len(calls) if m % world == 0 else 0
        rows.append(
            (
                f"M={m} prefill graph capture: {registered} inputs registered ({mode}, want {want})",
                0.0,
                True,
                registered == want and all(o is not None for o in outs),
            )
        )
        if not all(o is not None for o in outs):
            continue
        for replay in range(3):
            sums = [fresh(m, inp, residual, bank) for _, inp, residual, bank in calls]
            for got in outs:
                got[0].fill_(float("nan"))
            torch.cuda.synchronize()
            dist.barrier(group=group)
            graph.replay()
            torch.cuda.synchronize()
            for (nvb, inp, residual, bank), got, s in zip(calls, outs, sums):
                ref_out, ref_prefix = _reference(s, residual, bank, nvb, cw, ow)
                e_out = (got[0].double() - ref_out).abs().max().item()
                exact = torch.equal(got[1], ref_prefix)
                rows.append(
                    (
                        f"M={m} nvb={nvb} prefill graph replay {replay} ({mode})",
                        e_out,
                        exact,
                        e_out <= TOL and exact,
                    )
                )
    # With quick-reduce enabled for this size, the communicator's fused route defers (None): the deployment chose a
    # lossy all-reduce, and the fused policy was tuned against the exact one. Fakes stand in for the two comms.
    import types

    from aiter.dist.device_communicators.communicator_cuda import CudaCommunicator

    called = []
    fake_ca = types.SimpleNamespace(
        disabled=False,
        fused_allreduce_attn_res=lambda *a, **k: called.append(1) or ("out", "prefix"),
    )
    for qr_takes in (True, False):
        fake_qr = types.SimpleNamespace(
            disabled=False, should_quick_allreduce=lambda x, t=qr_takes: t
        )
        me = types.SimpleNamespace(ca_comm=fake_ca, qr_comm=fake_qr)
        x = torch.empty(2048, H, dtype=torch.bfloat16, device=dev)
        got = CudaCommunicator.fused_allreduce_attn_res(me, x, x, x, 3, x, x)
        want = None if qr_takes else ("out", "prefix")
        rows.append(
            (
                (
                    f"quick-reduce {'takes' if qr_takes else 'declines'} the size: "
                    f"fused route {'defers' if qr_takes else 'runs'}"
                ),
                0.0,
                True,
                got == want,
            )
        )
    # The kill switch: without AITER_FLY_AR=1 the backend is off on every rank (it still votes), like the other
    # FlyDSL backends.
    from aiter.dist.device_communicators.flydsl_backends import (
        FlyDSLAllReduceAttnRes as _Backend,
    )

    saved = os.environ.pop("AITER_FLY_AR", None)
    try:
        off = _Backend(group=group, device=dev)
        switched_off = off.disabled and not off.ready(H)
        off.close()
    finally:
        if saved is not None:
            os.environ["AITER_FLY_AR"] = saved
    rows.append(("AITER_FLY_AR unset: the backend is off", 0.0, True, switched_off))
    # Light sync (lsync, cpq_l) is correct only on the uncached data heap: a policy entry or a launch that pairs it
    # with finegrained memory is refused instead of corrupting the output.
    import copy

    import aiter.ops.flydsl.allreduce_policy as policy_mod
    from aiter.ops.flydsl.fused_ar_attn_res_prefill import check_light_sync

    table = policy_mod._attn_res_table()
    cell_key = None
    if ca._fly_attn_res is not None:
        c = ca._fly_attn_res._cell
        cell_key = (c["arch"], c["link"], c["world_size"], H)
    refused = []
    if cell_key in table and table[cell_key].get("prefill_config"):
        orig = table[cell_key]["prefill_config"]
        bad = copy.deepcopy(orig)
        bad["data_mem"] = "finegrained"
        table[cell_key]["prefill_config"] = bad
        try:
            policy_mod.fused_attn_res_prefill_config(hidden=H, **ca._fly_attn_res._cell)
            refused.append(False)
        except ValueError:
            refused.append(True)
        finally:
            table[cell_key]["prefill_config"] = orig
    try:
        check_light_sync({"lsync": 2}, "finegrained", owner="test")
        refused.append(False)
    except ValueError:
        refused.append(True)
    rows.append(
        (
            "light sync on finegrained data memory refused (policy and launch)",
            0.0,
            True,
            len(refused) == 2 and all(refused),
        )
    )
    # A prefill grid that cannot be resident (every workgroup waits for all others at the grid barrier) is
    # refused before its first launch instead of hanging: nwg 640 at nvb 3 on gfx950 (512 fit).
    if pf is not None:
        import aiter.ops.flydsl.allreduce_policy as policy

        cfg = policy.fused_attn_res_prefill_config(hidden=H, **ca._fly_attn_res._cell)
        try:
            pf.compile_only(
                H, 3, 640, cfg["nwaves"], knobs=cfg["knobs"], wpe=cfg["wpe"]
            )
            refused = False
        except RuntimeError as e:
            refused = "would hang" in str(e)
        rows.append(
            (
                "prefill nwg 640 (not resident) refused before launch",
                0.0,
                True,
                refused,
            )
        )
    for m in GRAPH_M:
        calls = []
        for nvb in GRAPH_NVB:
            inp = torch.empty(m, H, dtype=torch.bfloat16, device=dev)
            residual = torch.empty_like(inp)
            bank = torch.empty(m, NB, H, dtype=torch.bfloat16, device=dev)
            fresh(m, inp, residual, bank)
            op(inp, residual, bank, nvb, cw, ow)  # warm up: build before capture
            calls.append((nvb, inp, residual, bank))
        torch.cuda.synchronize()
        dist.barrier(group=group)
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with ca.capture(), torch.cuda.graph(graph, stream=stream):
            outs = [
                op(inp, residual, bank, nvb, cw, ow)
                for nvb, inp, residual, bank in calls
            ]
        torch.cuda.current_stream().wait_stream(stream)
        for replay in range(3):
            sums = [fresh(m, inp, residual, bank) for _, inp, residual, bank in calls]
            for got in outs:
                got[0].fill_(float("nan"))
            torch.cuda.synchronize()
            dist.barrier(group=group)
            graph.replay()
            torch.cuda.synchronize()
            for (nvb, inp, residual, bank), got, s in zip(calls, outs, sums):
                rows.append(
                    check(
                        f"M={m} nvb={nvb} fused graph replay {replay}"
                        f" (call {GRAPH_NVB.index(nvb) + 1} of {len(GRAPH_NVB)})",
                        got,
                        s,
                        inp,
                        residual,
                        bank,
                        nvb,
                    )
                )
    dist.barrier(group=group)
    op.close()
    ca.close()
    return rows, FUSED_MAX_TOKENS


# --bench: one fused call (CustomAllreduce.fused_allreduce_attn_res) against the unfused path it replaces, aiter's
# custom all-reduce followed by aiter's Triton AttnRes read (attn_res_gate with the all-reduce folded in as
# add_hidden), on the same inputs (--graph: a CUDA graph at every size, as a decode batch runs). Up to 8 tokens both
# arms run in a CUDA graph (decode); above, eagerly (prefill).
# The fused arm is timed whether or not the policy fuses at that shape; the policy column says what the entry point
# does there. us per call on the slowest rank, median over rounds, the two arms interleaved.
BENCH_DEFAULT = [
    (m, nvb, "after_attention")
    for m in (1, 4, 8, 1024, 2048, 4000)
    for nvb in (1, 3, 8)
]


def _read_shapes(args):
    rows = []
    for item in args.shapes or []:
        parts = item.split(":")
        rows.append(
            (
                int(parts[0]),
                int(parts[1]),
                parts[2] if len(parts) > 2 else "after_attention",
            )
        )
    if args.csv:
        import csv

        with open(args.csv) as f:
            for r in csv.DictReader(f):
                rows.append(
                    (
                        int(r["tokens"]),
                        int(r["nvb"]),
                        r.get("place") or "after_attention",
                    )
                )
    return rows or BENCH_DEFAULT


def _bench_worker(
    rank, world, init_method, shapes, calls, rounds, hidden=H, graph=False
):
    global H
    H = hidden
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        "gloo", init_method=init_method, world_size=world, rank=rank
    )
    group = dist.group.WORLD
    import aiter.ops.flydsl.allreduce_policy as policy
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce
    from aiter.jit.utils.chip_info import get_gfx
    from aiter.ops.triton.fusions.attn_res import attn_res_gate

    ca = CustomAllreduce(group, dev, max_size=1024 * 1024 * 1024)
    takes = policy.fused_attn_res_takes
    prefill_config = policy.fused_attn_res_prefill_config
    shared = torch.Generator().manual_seed(1000)
    own = torch.Generator().manual_seed(2000 + rank)

    def rnd(*shape, scale=1.0, gen=shared):
        return (torch.randn(*shape, generator=gen) * scale).to(dev)

    cw = rnd(H, scale=0.05).float()
    ow = (1.0 + 0.1 * rnd(H)).float()
    rows = []
    for m, nvb, place in shapes:
        inp = rnd(m, H, scale=2.0, gen=own).bfloat16()
        residual = rnd(m, H, scale=4.0).bfloat16()
        bank = rnd(m, NB, H, scale=4.0).bfloat16()
        decision = takes(
            place,
            m,
            nvb,
            graph=m <= 8
            or graph,  # the bench's mode: a graph up to 8 tokens, or every size with --graph
            arch=get_gfx(),
            link=policy.detect_link(),
            world_size=world,
            hidden=H,
        )

        def main_arm(inp=inp, residual=residual, bank=bank, nvb=nvb):
            ar = ca.custom_all_reduce(inp)
            return attn_res_gate(
                residual,
                bank[:, :nvb],
                cw,
                1e-6,
                add_hidden=ar,
                output_rms_weight=ow,
                output_rms_eps=1e-6,
            )

        def fused_arm(inp=inp, residual=residual, bank=bank, nvb=nvb, place=place):
            return ca.fused_allreduce_attn_res(
                inp, residual, bank, nvb, cw, ow, place=place
            )

        # an untuned width runs the prefill launch tuned for 7168
        policy.fused_attn_res_prefill_config = lambda **k: prefill_config(
            **k
        ) or prefill_config(**{**k, "hidden": 7168})
        policy.fused_attn_res_takes = (
            lambda *a, **k: True
        )  # time the kernel at every shape
        try:
            ref = main_arm()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            got = (
                fused_arm()
            )  # the first call at this shape: builds and sets up before capture
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            fused_arm()  # an eager call after the build: host time per call outside a graph
            torch.cuda.synchronize()
            first_ms, eager_ms = (t1 - t0) * 1e3, (time.perf_counter() - t1) * 1e3
            diff = (
                float("nan")
                if got is None
                else (got[0].float() - ref[0].float()).abs().max().item()
            )
            arms = {"main": main_arm}
            if got is not None:
                arms["fused"] = fused_arm
            runners = {}
            for name, fn in arms.items():
                if m <= 8 or graph:
                    cuda_graph = torch.cuda.CUDAGraph()
                    stream = torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    with ca.capture(), torch.cuda.graph(cuda_graph, stream=stream):
                        for _ in range(calls):
                            fn()
                    torch.cuda.current_stream().wait_stream(stream)
                    runners[name] = cuda_graph.replay
                else:

                    def eager(fn=fn):
                        for _ in range(calls):
                            fn()

                    runners[name] = eager
            times = {name: [] for name in runners}
            for _ in range(rounds):
                for name, run in runners.items():
                    torch.cuda.synchronize()
                    dist.barrier(group=group)
                    t0 = torch.cuda.Event(enable_timing=True)
                    t1 = torch.cuda.Event(enable_timing=True)
                    t0.record()
                    run()
                    t1.record()
                    torch.cuda.synchronize()
                    times[name].append(t0.elapsed_time(t1) * 1000.0 / calls)
        finally:
            policy.fused_attn_res_takes = takes
            policy.fused_attn_res_prefill_config = prefill_config
        rows.append((m, nvb, place, decision, times, diff, first_ms, eager_ms))
    dist.barrier(group=group)
    ca.close()
    return rows


def bench(args, init_method):
    shapes = _read_shapes(args)
    with Pool(processes=args.tp) as pool:
        results = pool.starmap(
            _bench_worker,
            [
                (
                    r,
                    args.tp,
                    init_method,
                    shapes,
                    args.calls,
                    args.rounds,
                    args.hidden,
                    args.graph,
                )
                for r in range(args.tp)
            ],
        )
    print(
        f"| tokens | nvb | place | policy | main (Triton read) us | fused us |"
        f" fused vs main | max abs diff | fused first call ms | fused eager call ms |"
        f"  (tp {args.tp}, H {args.hidden}, {'CUDA graph' if args.graph else 'graph up to 8 tokens, eager above'}, slowest rank, median of {args.rounds} rounds of {args.calls} calls)"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for per_rank in zip(*results):
        m, nvb, place, decision, _, diff, first_ms, eager_ms = per_rank[0]
        first_ms = max(r[6] for r in per_rank)
        eager_ms = max(r[7] for r in per_rank)

        def slowest(name, per_rank=per_rank):
            if name not in per_rank[0][4]:
                return None
            per_round = zip(*(r[4][name] for r in per_rank))
            vals = sorted(max(v) for v in per_round)
            return vals[len(vals) // 2]

        t_main, t_fused = slowest("main"), slowest("fused")

        def us(t):
            return "-" if t is None else f"{t:.1f}"

        def vs(base, t_fused=t_fused):
            if t_fused is None or base is None:
                return "-"
            return f"{(t_fused / base - 1) * 100:+.1f} %"

        print(
            f"| {m} | {nvb} | {place} | {'fused' if decision else 'None'} | {us(t_main)} |"
            f" {us(t_fused)} | {vs(t_main)} | {diff:.4f} | {first_ms:.1f} | {eager_ms:.2f} |"
        )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--tp", type=int, default=8)
    parser.add_argument(
        "--full",
        action="store_true",
        help="test: also the M x nvb, graph and policy sweeps (the default run, which CI runs, takes one case per "
        "dispatched path)",
    )
    parser.add_argument(
        "--hidden", type=int, default=H, help="hidden size, a multiple of 512"
    )
    parser.add_argument(
        "--bench",
        action="store_true",
        help="time the fused call against custom all-reduce + attn_res_gate instead of testing",
    )
    parser.add_argument(
        "--shapes",
        nargs="*",
        help="bench shapes tokens:nvb[:place], e.g. 1:8 2048:3:after_moe",
    )
    parser.add_argument("--csv", help="bench shapes from a CSV with tokens,nvb[,place]")
    parser.add_argument("--calls", type=int, default=20, help="bench: calls per round")
    parser.add_argument("--rounds", type=int, default=15, help="bench: rounds")
    parser.add_argument(
        "--graph",
        action="store_true",
        help="bench: CUDA graph at every size (default: graph up to 8 tokens, eager above, as decode and prefill run)",
    )
    args = parser.parse_args()
    set_start_method("spawn", force=True)
    # the FlyDSL backends are off unless AITER_FLY_AR=1; the spawned ranks inherit it
    os.environ.setdefault("AITER_FLY_AR", "1")
    from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port

    init_method = get_distributed_init_method(get_ip(), get_open_port())
    if args.bench:
        bench(args, init_method)
        return
    with Pool(processes=args.tp) as pool:
        results = pool.starmap(
            _worker,
            [(r, args.tp, init_method, args.hidden, args.full) for r in range(args.tp)],
        )
    # every rank graded: a case passes when it passes on all ranks; the error shown is the largest over the ranks
    max_fused = results[0][1]
    rows = []
    for per_rank in zip(*(r[0] for r in results)):
        tag = per_rank[0][0]
        e_out = max(r[1] for r in per_rank)
        exact = all(r[2] for r in per_rank)
        ok = all(r[3] for r in per_rank)
        bad = [k for k, r in enumerate(per_rank) if not r[3]]
        rows.append(
            (tag + (f" (fails on ranks {bad})" if bad else ""), e_out, exact, ok)
        )
    print(
        f"| case (FUSED_MAX_TOKENS = {max_fused}, tp {args.tp}, H {args.hidden}) | out max_abs | prefix exact | pass |"
    )
    print("|---|---|---|---|")
    for tag, e_out, exact, ok in rows:
        print(f"| {tag} | {e_out:.4f} | {exact} | {ok} |")
    fails = [r for r in rows if not r[3]]
    print(f"{len(rows) - len(fails)} of {len(rows)} passed")
    raise SystemExit(1 if fails else 0)


if __name__ == "__main__":
    main()
