# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Paged FP8-KV prefill attention with bf16 queries (``aiter.ops.flydsl.flydsl_fp8kv_prefill``, gfx950): 8 query
heads per KV head, d128, 32-token e4m3 pages, called as vLLM calls it (bf16 q, bf16 new K/V as strided slices of
1280-wide qkv rows, prefix from scattered cache pages, no splits passed).

Shapes: the global-layer prefill calls of a GQA-8 / d128 model at TP8 with Ulysses attention (per rank, a few
2144-row chunks over a ~62k-token cached prefix, ragged), guards (2K:0, 8K:24K, 2K:140K, 16x512:30K, 8x64:62K) and
ragged batches whose short sequences end inside their last 256-row q-block (idle waves), the latter at every split.
K/V descales: unit, and distinct non-unit values (k 0.37, v 1.9), with the cache's bytes quantized from N(0, 1)
divided by the descale, so a descale applied to the wrong operand, to the bf16 new K/V or not at all fails.

Per shape and candidate: every sequence against the fp64 reference on sampled rows (``checkAllclose`` per element,
plus relative L2 <= 0.006 and cosine >= 0.99998 per sequence), every row written and finite (``out`` starts as NaN),
two runs bitwise equal, and time per call. Candidates: ``flydsl`` (this op) and, when the amd-kernels package
``amd_kernels.attention.fp8kv_prefill_bf16mfma_gqa8_d128_p32`` is installed, ``amd_kernels``: the kernel this op was
ported from, whose output and split plan must equal this op's bit for bit. Without the package that candidate is
skipped.

Also: ``plan_splits`` checks (host only; they run on any machine) and the host contract checks (malformed inputs
raise ValueError before launch; e4m3 and uint8 views of one cache give the same bits).
"""

import argparse
import itertools

import pandas as pd
import torch

import aiter
from aiter import dtypes, test_common

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx950"]
H, D, PAGE, BLOCK_M, QKV_STRIDE = 8, 128, 32, 256, 1280
SCALE = D**-0.5
# Per sequence against the fp64 reference: relative L2 and cosine on the sampled rows, and per element
# |out - ref| <= ATOL + RTOL * |ref| (one bf16 ulp of the output plus the rounding of P to bf16).
REF_REL_L2_TOL = 0.006
REF_COS_MIN = 0.99998
RTOL, ATOL = 2e-2, 5e-3

# name: (new tokens per sequence, KV length per sequence)
_C = 62048
SHAPES = {
    "s0": ([2144, 2144, 2144, 1751], [_C, _C, _C, 61655]),
    "s1": ([393, 2144, 2144, 2144, 1331], [_C, _C, _C, _C, 61235]),
    "s2": ([813, 2144, 2144, 2144, 875], [_C, _C, _C, _C, 60779]),
    "s3": ([1269, 2144, 2144, 2144, 383], [_C, _C, _C, _C, 60287]),
    "s4": ([1761, 2144, 2144, 1999], [_C, _C, _C, 61903]),
    "s5": ([145, 2144, 2144, 2144, 1444], [_C, _C, _C, _C, 61348]),
    "s6": ([700, 2144, 2144, 2144, 853], [_C, _C, _C, _C, 60757]),
    "s6t": ([700], [_C]),
    "2K:0": ([2048], [2048]),
    "8K:24K": ([8192], [32768]),
    "2K:140K": ([2048], [141312]),
    "16x512:30K": ([512] * 16, [31232] * 16),
    "8x64:62K": ([64] * 8, [_C] * 8),
    # ragged tails: 393 / 145 / 1 / 33 / 257 rows end inside a q-block (waves with no rows)
    "tail20k": ([393, 2144, 145, 1331], [20048, 20000, 20000, 20000]),
    "tiny_tail": ([1, 2144, 33, 257], [9001, 6144, 33, 3257]),
    # a sequence with no new tokens (prefix only) between two that have some
    "zero_new": ([300, 0, 64], [900, 500, 64]),
}
SPLIT_SWEEP = ("tail20k", "tiny_tail")  # also run at every split count
DESCALES = ["1,1", "0.37,1.9"]  # "k_descale,v_descale"


def _gfx():
    from aiter.jit.utils.chip_info import get_gfx_runtime

    return get_gfx_runtime()


def make_inputs(q_lens, kv_lens, seed=0, k_descale=1.0, v_descale=1.0):
    """The call's inputs as the model passes them: q contiguous [T, 8, 128]; k_new / v_new [T, 1, 128] strided slices
    of 1280-wide bf16 qkv rows; uint8 cache [pages, 1, 32, 256] with each sequence's pages scattered over the pool and
    e4m3 NaN bytes in the unused rows of its last page. Cache bytes are N(0, 1) / descale in e4m3, so the dequantized
    K and V are about N(0, 1) and a misapplied descale moves the output."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    T, B = sum(q_lens), len(q_lens)
    pages = [-(-L // PAGE) for L in kv_lens]
    npg = sum(pages) + 8
    kv = torch.empty(npg, 1, PAGE, 2 * D, dtype=torch.uint8)
    for i in range(0, npg, 4096):
        j = min(npg, i + 4096)
        kk = torch.randn(j - i, 1, PAGE, D, generator=g) / k_descale
        vv = torch.randn(j - i, 1, PAGE, D, generator=g) / v_descale
        kv[i:j] = (
            torch.cat([kk, vv], -1)
            .clamp(-448, 448)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )
    perm = torch.randperm(npg, generator=g).int()
    # the narrowest table the op accepts: the page count rounded up to 4 (the kernel reads page ids in quads)
    bt = torch.zeros(B, -(-max(pages) // 4) * 4, dtype=torch.int32)
    off = 0
    for b, (p, L) in enumerate(zip(pages, kv_lens)):
        bt[b, :p] = perm[off : off + p]
        kv[int(perm[off + p - 1]), 0, L - (p - 1) * PAGE :] = 0x7F
        off += p
    qkv = torch.randn(T, QKV_STRIDE, generator=g).bfloat16()
    q = qkv[:, : H * D].view(T, H, D).contiguous()
    kn = qkv[:, H * D : H * D + D].view(T, 1, D)
    vn = qkv[:, H * D + D :].view(T, 1, D)
    cu = torch.tensor([0] + torch.tensor(q_lens).cumsum(0).tolist(), dtype=torch.int32)
    sl = torch.tensor(kv_lens, dtype=torch.int32)
    kd = torch.full((1,), float(k_descale))
    vd = torch.full((1,), float(v_descale))
    return {
        "q": q,
        "kv": kv,
        "bt": bt,
        "cu": cu,
        "sl": sl,
        "kn": kn,
        "vn": vn,
        "kd": kd,
        "vd": vd,
        "mq": max(q_lens),
        "mk": max(kv_lens),
    }


def sample_rows(q_lens, kv_lens):
    """All rows of short problems; for long ones each sequence's first / last 48 rows, every 256-row block edge, a
    middle run and its tail q-block."""
    if sum(n * L for n, L in zip(q_lens, kv_lens)) <= 2048 * 40000:
        return None
    out = []
    for n in q_lens:
        sp = {(0, min(n, 48)), (max(0, n - 48), n), (n // 2, min(n, n // 2 + 32))}
        for e in range(256, n, 256):
            sp.add((e - 16, min(n, e + 16)))
        sp.add(((n - 1) // 256 * 256, n))
        out.append(sorted(sp))
    return out


def run_torch(
    q,
    kv_cache,
    block_table,
    cu_seqlens_q,
    seq_lens,
    k_descale,
    v_descale,
    softmax_scale,
    chunk=128,
    rows=None,
    k_new=None,
    v_new=None,
):
    """fp64 reference: the bf16 queries, the dequantized cache K / V (e4m3 times the descale) and the bf16 new K / V
    in fp64; output rounded to bf16 ``[T, 8, 128]``. ``rows``: per sequence, the local query ranges to compute (other
    rows stay zero; for long sequences)."""
    out = torch.zeros(q.shape, dtype=torch.bfloat16, device=q.device)
    cu = cu_seqlens_q.tolist()
    lens = seq_lens.tolist()
    kd, vd = float(k_descale), float(v_descale)
    for b in range(len(lens)):
        s0, s1, L = cu[b], cu[b + 1], lens[b]
        n = s1 - s0
        if n == 0:
            continue
        pages = -(-L // PAGE)
        kv = kv_cache[block_table[b, :pages].long(), 0].reshape(pages * PAGE, 2 * D)[:L]
        kv = kv.view(torch.float8_e4m3fn).double()
        k, v = kv[:, :D] * kd, kv[:, D:] * vd
        if k_new is not None:
            k[L - n :] = k_new[s0:s1, 0].double()
            v[L - n :] = v_new[s0:s1, 0].double()
        spans = [(0, n)] if rows is None else rows[b]
        for c0, c1 in (
            (a, min(e, a + chunk)) for s_, e in spans for a in range(s_, e, chunk)
        ):
            qq = q[s0 + c0 : s0 + c1].double()
            hi = L - n + c1
            sc = torch.einsum("thd,kd->thk", qq, k[:hi]) * softmax_scale
            pos = L - n + torch.arange(c0, c1, device=q.device)
            mask = torch.arange(hi, device=q.device)[None, :] > pos[:, None]
            sc.masked_fill_(mask[:, None, :], float("-inf"))
            out[s0 + c0 : s0 + c1] = torch.einsum(
                "thk,kd->thd", sc.softmax(-1), v[:hi]
            ).to(torch.bfloat16)
    return out


def row_index(cu, rows):
    """Packed row indices of the sampled rows (all rows when ``rows`` is None), per sequence."""
    out = []
    for b in range(len(cu) - 1):
        s0 = int(cu[b])
        spans = [(0, int(cu[b + 1]) - s0)] if rows is None else rows[b]
        out.append(torch.cat([torch.arange(s0 + a, s0 + e) for a, e in spans]).long())
    return out


def check_ref(out, ref, idx):
    """Worst (relative L2, cosine) over sequences on the sampled rows, and whether both are within the gate."""
    worst = (0.0, 1.0)
    for i in idx:
        if i.numel() == 0:  # a sequence with no new tokens has no rows to compare
            continue
        o, r = out[i].double().flatten(), ref[i].double().flatten()
        rel = ((o - r).norm() / r.norm()).item()
        cos = torch.nn.functional.cosine_similarity(o, r, dim=0).item()
        worst = (max(worst[0], rel), min(worst[1], cos))
    return worst, worst[0] <= REF_REL_L2_TOL and worst[1] >= REF_COS_MIN


def _amd_kernels_host():
    """The source package's host module, or None when it is not installed (the candidate is then skipped)."""
    try:
        from amd_kernels.attention.fp8kv_prefill_bf16mfma_gqa8_d128_p32 import host
    except ImportError:
        return None
    return host


def candidates_for(names):
    from aiter.ops.flydsl import fp8kv_prefill as port

    out = {}
    for n in names:
        if n == "flydsl":
            out[n] = (port.flydsl_fp8kv_prefill, port.plan_splits)
        elif n == "amd_kernels":
            h = _amd_kernels_host()
            if h is None:
                aiter.logger.warning(
                    "amd_kernels: the amd-kernels package is not installed; skipping that candidate"
                )
                continue
            out[n] = (h.fp8kv_prefill, h.plan_splits)
    return out


@test_common.benchmark()
def test_fp8kv_prefill(shape, kv_mode, splits, descale, cands=None):
    q_lens, kv_lens = SHAPES[shape]
    kd, vd = (float(v) for v in descale.split(","))
    x = make_inputs(
        q_lens, kv_lens, seed=list(SHAPES).index(shape), k_descale=kd, v_descale=vd
    )
    rows = sample_rows(q_lens, kv_lens)
    new = kv_mode == "new"
    ref = run_torch(
        x["q"],
        x["kv"],
        x["bt"],
        x["cu"],
        x["sl"],
        x["kd"],
        x["vd"],
        SCALE,
        rows=rows,
        k_new=x["kn"] if new else None,
        v_new=x["vn"] if new else None,
    )
    idx = row_index(x["cu"], rows)
    checked = torch.zeros(x["q"].shape[0], dtype=torch.bool)
    checked[torch.cat(idx)] = True
    sp = None if splits == "auto" else int(splits)
    cus = torch.cuda.get_device_properties(x["q"].device).multi_processor_count
    T = x["q"].shape[0]
    keys = sum(n * (L - n) + n * (n + 1) // 2 for n, L in zip(q_lens, kv_lens))
    flops = 4 * H * D * keys
    nbytes = sum(kv_lens) * 2 * D + T * H * D * 2 * 2 + (T * 2 * D * 2 if new else 0)

    ret = {"gfx": _gfx(), "seqs": len(q_lens), "tokens": T}
    outs = {}
    for name, (fn, plan) in cands.items():
        planned = (
            plan(len(q_lens), x["mq"], x["mk"], cus, total_q=T) if sp is None else sp
        )
        # NaN sentinel: a row the kernel does not write fails the finiteness and run-to-run checks.
        out = torch.full_like(x["q"], float("nan"))

        def call(out=out, fn=fn):
            fn(
                x["q"],
                x["kv"],
                x["bt"],
                x["cu"],
                x["sl"],
                x["mq"],
                x["mk"],
                out,
                None,
                x["kd"],
                x["vd"],
                SCALE,
                k_new=x["kn"] if new else None,
                v_new=x["vn"] if new else None,
                splits=sp,
            )
            return out

        first = call().clone()
        again = call().clone()
        _, us = test_common.run_perftest(call, num_iters=20, num_warmup=2)
        tag = f"{name} {shape} {kv_mode} splits={planned} descale={descale}"
        assert torch.isfinite(first).all(), f"{tag}: non-finite or unwritten rows"
        assert torch.equal(first, again), f"{tag}: two runs differ"
        assert torch.equal(first, out), f"{tag}: timed runs changed the output"
        err = test_common.checkAllclose(
            ref.to(dtypes.fp32),
            first.to(dtypes.fp32),
            rtol=RTOL,
            atol=ATOL,
            tol_err_ratio=0.0,
            mask=checked[:, None, None],
            msg=f"{tag}: ",
        )
        assert err == 0, f"{tag}: {err:.2%} of checked elements outside rtol/atol"
        (rel, cos), ok = check_ref(first, ref, idx)
        assert ok, f"{tag}: rel L2 {rel:.2e} cos {cos:.7f} vs fp64 reference"
        outs[name] = first
        ret[f"{name} splits"] = planned
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
        ret[f"{name} rel L2"] = rel
    if "amd_kernels" in outs:
        same = bool(torch.equal(outs["flydsl"], outs["amd_kernels"]))
        ret["bitwise flydsl == amd_kernels"] = same
        assert (
            ret["flydsl splits"] == ret["amd_kernels splits"]
        ), f"{shape}: split plans differ"
        assert (
            same
        ), f"{shape} {kv_mode} splits={splits} descale={descale}: flydsl output differs from amd_kernels"
    return ret


def check_plan_splits():
    """Host-only checks of ``plan_splits`` (no GPU): it plans on the non-empty q-blocks of a ragged batch, and equals
    the amd-kernels package's plan when that package is installed."""
    from aiter.ops.flydsl.fp8kv_prefill import (
        plan_splits,
        v_image_bytes,
        workspace_elems,
    )

    cus = 256

    def plan(q_lens, kv_lens, total=True):
        return plan_splits(
            len(q_lens),
            max(q_lens),
            max(kv_lens),
            cus,
            total_q=sum(q_lens) if total else None,
        )

    # five sequences, one short: the max-only plan sees 5 x 9 q-blocks (2 splits); 33 of them hold rows (8)
    for name in ("s1", "s5"):
        assert plan(*SHAPES[name], total=False) == 2, name
        assert plan(*SHAPES[name]) == 8, name
    # when every q-block of the grid holds rows, total_q changes nothing
    for name in ("s0", "s6t", "2K:0", "8K:24K", "2K:140K", "16x512:30K", "8x64:62K"):
        assert plan(*SHAPES[name]) == plan(*SHAPES[name], total=False), name
    # total_q=None and total_q = every row of the grid are the max-length plan
    for n, mq, mk in ((1, 1, 1), (3, 257, 9000), (5, 2144, _C), (7, 8192, 143360)):
        base = plan_splits(n, mq, mk, cus)
        assert plan_splits(n, mq, mk, cus, total_q=n * mq) == base
    # the plan sees min(grid q-blocks, ceil(total_q / BLOCK_M) + seqs - 1) q-blocks
    for q_lens in ([393, 2144, 2144, 2144, 1331], [145, 2144], [1, 1, 1, 2144]):
        for kv in (2048, 9000, _C, 141312):
            n, m, t = len(q_lens), max(q_lens), sum(q_lens)
            blocks = min(-(-m // BLOCK_M) * n, -(-t // BLOCK_M) + n - 1)
            want = plan_splits(1, blocks * BLOCK_M, kv, cus)
            assert plan_splits(n, m, kv, cus, total_q=t) == want, (q_lens, kv)
    # fewer non-empty q-blocks never call for fewer splits
    for short in (1, 31, 145, 255, 256, 257, 393, 1331):
        for kv in (4096, 20000, _C):
            q_lens = [short, 2144, 2144]
            assert plan(q_lens, [kv] * 3) >= plan(q_lens, [kv] * 3, total=False)
    ak = _amd_kernels_host()
    if ak is None:
        aiter.logger.info("plan_splits checks passed (amd-kernels not installed)")
        return
    for seqs, mq, mk, c, tq in itertools.product(
        (1, 2, 3, 5, 8, 16, 33),
        (1, 31, 145, 256, 257, 700, 2144, 8192),
        (2048, 9000, 31232, _C, 141312, 307200),
        (80, 256, 304),
        ("none", "one", "third", "all"),
    ):
        tq = {"none": None, "one": mq, "third": (seqs - 1) * mq // 3 + mq}.get(
            tq, seqs * mq
        )
        args = (seqs, mq, max(mk, mq), c)
        assert plan_splits(*args, total_q=tq) == ak.plan_splits(*args, total_q=tq)
    assert workspace_elems(5, 2144, 8) == ak.workspace_elems(5, 2144, 8)
    assert v_image_bytes(8573, 5) == ak.v_image_bytes(8573, 5)
    aiter.logger.info("plan_splits checks passed, equal to amd-kernels' plan")


def check_host_contract():
    """Malformed inputs raise ValueError before launch; the e4m3 and uint8 views of one cache give the same bits (each
    dtype gets its own compiled handle, whichever comes first)."""
    from aiter.ops.flydsl.fp8kv_prefill import (
        flydsl_fp8kv_prefill,
        fp8kv_prefill_supported,
    )

    x = make_inputs([64], [164], seed=70, k_descale=0.37, v_descale=1.9)
    cpu = torch.device("cpu")

    def call(**kw):
        a = {
            k: x[k]
            for k in ("q", "kv", "bt", "cu", "sl", "kd", "vd", "kn", "vn", "mq", "mk")
        }
        a.update(out=torch.empty_like(x["q"]), qd=None, ws=None, vi=None, splits=2)
        a.update(kw)
        flydsl_fp8kv_prefill(
            a["q"],
            a["kv"],
            a["bt"],
            a["cu"],
            a["sl"],
            a["mq"],
            a["mk"],
            a["out"],
            a["qd"],
            a["kd"],
            a["vd"],
            SCALE,
            k_new=a["kn"],
            v_new=a["vn"],
            splits=a["splits"],
            workspace=a["ws"],
            v_image=a["vi"],
        )
        return a["out"]

    q, kv, kn = x["q"], x["kv"], x["kn"]
    # one page with a 2 GiB page stride (the bytes past page 0 are never addressed: the call is rejected first)
    huge = kv[:1].as_strided((1,) + kv.shape[1:], (1 << 31,) + kv.stride()[1:])
    bad = {
        "fp32 q": {"q": q.float()},
        "strided q": {"q": q.transpose(0, 1).contiguous().transpose(0, 1)},
        "fp16 out": {"out": torch.empty(q.shape, dtype=torch.float16)},
        "half pages": {"kv": kv[..., :128]},
        "page stride 2 GiB": {"kv": huge},
        "int64 block table": {"bt": x["bt"].long()},
        "int64 cu_seqlens": {"cu": x["cu"].long()},
        "short seq_lens": {"sl": x["sl"][:0]},
        "2-element descale": {"kd": torch.ones(2)},
        "q_descale": {"qd": x["kd"]},
        "v_new missing": {"vn": None},
        "fp32 k_new": {"kn": kn.float()},
        "k_new on host": {"kn": kn.to(cpu)},
        "v_new on host": {"vn": x["vn"].to(cpu)},
        "descale on host": {"vd": x["vd"].to(cpu)},
        "bf16 workspace": {"ws": torch.empty(1 << 20, dtype=torch.bfloat16)},
        "strided workspace": {"ws": torch.empty(1 << 21)[::2]},
        "workspace on host": {"ws": torch.empty(1 << 20, device=cpu)},
        "bf16 v_image": {"vi": torch.empty(1 << 20, dtype=torch.bfloat16)},
        "strided v_image": {"vi": torch.empty(1 << 21, dtype=torch.uint8)[::2]},
        "v_image on host": {"vi": torch.empty(1 << 20, dtype=torch.uint8, device=cpu)},
        "out wrong shape": {
            "out": torch.empty(q.shape[0] + 1, H, D, dtype=torch.bfloat16)
        },
        "strided out": {
            "out": torch.empty(q.shape[0], H, 2 * D, dtype=torch.bfloat16)[..., :D]
        },
        "kv on host": {"kv": kv.to(cpu)},
        "block table column stride 2": {"bt": x["bt"].repeat_interleave(2, 1)[:, ::2]},
        "block table on host": {"bt": x["bt"].to(cpu)},
        "block table one column short": {"bt": x["bt"][:, : x["bt"].shape[1] - 1]},
        "cu_seqlens on host": {"cu": x["cu"].to(cpu)},
        "seq_lens on host": {"sl": x["sl"].to(cpu)},
        "strided cu_seqlens": {"cu": x["cu"].repeat_interleave(2)[::2]},
        "cu_seqlens one short": {"cu": x["cu"][:1]},
        "k_new wrong T": {"kn": kn[:-1]},
        "k_new head stride 2": {
            "kn": torch.empty(q.shape[0], 1, 2 * D, dtype=torch.bfloat16)[..., ::2]
        },
        "v_new without k_new": {"kn": None},
        "splits 3": {"splits": 3},
        "fp16 descale": {"kd": x["kd"].half()},
        "float descale": {"kd": 0.37},
        "max_seqlen_q 0": {"mq": 0},
        "max_seqlen_kv below max_seqlen_q": {"mk": x["mq"] - 1},
        "bf16 kv cache": {"kv": torch.zeros(kv.shape, dtype=torch.bfloat16)},
        "sparse token rows": {
            "kv": torch.zeros(kv.shape[0], 1, PAGE, 4 * D, dtype=torch.uint8)[
                ..., : 2 * D
            ]
        },
        "kv with no pages": {"kv": kv[:0]},
        "out on host": {"out": torch.empty(q.shape, dtype=torch.bfloat16, device=cpu)},
        "block table row stride not a multiple of 4": {
            "bt": torch.zeros(1, x["bt"].shape[1] + 1, dtype=torch.int32)[
                :, : x["bt"].shape[1]
            ]
        },
        "block table not 16-byte aligned": {
            "bt": torch.zeros(1, x["bt"].shape[1] * 2 + 4, dtype=torch.int32)[
                :, 1 : 1 + x["bt"].shape[1]
            ]
        },
        "tokens but no sequences": {
            "bt": x["bt"][:0],
            "cu": x["cu"][:1],
            "sl": x["sl"][:0],
        },
    }
    for name, kw in bad.items():
        try:
            call(**kw)
        except ValueError:
            continue
        raise AssertionError(f"{name}: not rejected")
    # empty batches return out untouched, without a launch: no module may be built or called
    from aiter.ops.flydsl import fp8kv_prefill as op

    def no_launch(*a, **k):
        raise AssertionError("an empty batch reached the kernel")

    built, op._module = op._module, no_launch
    sentinel = torch.full_like(q[:0], 7.0)
    no_tokens = {
        "q": q[:0],
        "out": sentinel,
        "kn": kn[:0],
        "vn": x["vn"][:0],
        "cu": torch.zeros(2, dtype=torch.int32),
    }
    assert call(**no_tokens) is sentinel
    none = torch.empty(0, H, D, dtype=torch.bfloat16)
    no_seqs = {
        "q": none,
        "out": none,
        "kn": None,
        "vn": None,
        "bt": x["bt"][:0],
        "cu": x["cu"][:1],
        "sl": x["sl"][:0],
    }
    assert call(**no_seqs) is none
    op._module = built
    # the gate agrees with the contract on the layouts it is given
    assert fp8kv_prefill_supported(q, kv, kn, x["vn"], x["bt"], x["cu"], x["sl"])
    for args in (
        (q.float(), kv),
        (q.transpose(0, 1).contiguous().transpose(0, 1), kv),
        (q, kv[..., :128]),
        (q, huge),
        (q, kv, kn, None),
        (q, kv, None, None, x["bt"].long()),
        (q, kv, None, None, x["bt"], x["cu"].long()),
    ):
        assert not fp8kv_prefill_supported(*args)
    # one cache as uint8 (the layout of the shape sweep) and as e4m3: same bits, at 1 and 2 splits, both orders
    e4m3 = kv.view(torch.float8_e4m3fn)
    for s in (1, 2):
        u = call(splits=s).clone()
        e = call(kv=e4m3, splits=s).clone()
        assert torch.equal(u, e) and torch.equal(u, call(splits=s)), s
    aiter.logger.info("host contract checks passed (%d malformed inputs)", len(bad))


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="paged FP8-KV prefill attention, bf16 queries, GQA 8, d128, 32-token pages",
    )
    parser.add_argument(
        "-s",
        "--shape",
        nargs="*",
        default=list(SHAPES),
        choices=list(SHAPES),
        help="batches by name (default: all)",
    )
    parser.add_argument(
        "-k",
        "--kv",
        nargs="*",
        default=["new", "cache"],
        choices=["new", "cache"],
        help="new: bf16 k_new / v_new for the new tokens (the served call); cache: read them back "
        "from the cache (k_new=None)",
    )
    parser.add_argument(
        "--splits",
        nargs="*",
        default=["auto"],
        choices=["auto", "1", "2", "4", "8"],
        help="KV splits (auto: the op's plan_splits, as the model calls it); "
        f"{', '.join(SPLIT_SWEEP)} also run at 1, 2, 4 and 8",
    )
    parser.add_argument(
        "-q",
        "--descale",
        nargs="*",
        default=DESCALES,
        help="K and V descales as 'k,v' (default: %(default)s)",
    )
    parser.add_argument(
        "-c",
        "--candidates",
        nargs="*",
        default=["flydsl", "amd_kernels"],
        choices=["flydsl", "amd_kernels"],
        help="amd_kernels (the source package, bitwise reference) is skipped when not installed",
    )
    args = parser.parse_args()

    check_plan_splits()  # host only: runs on every machine
    gfx = _gfx() if torch.cuda.is_available() else "no GPU"
    if gfx not in SUPPORTED_GFX:
        aiter.logger.warning(
            "fp8kv_prefill runs on gfx950 only (got %s); skipping", gfx
        )
        return
    cands = candidates_for(["flydsl"] + [c for c in args.candidates if c != "flydsl"])
    aiter.logger.info("candidates: %s", ", ".join(cands))
    check_host_contract()

    rows = []
    for descale, kv_mode, shape, splits in itertools.product(
        args.descale, args.kv, args.shape, args.splits
    ):
        rows.append(test_fp8kv_prefill(shape, kv_mode, splits, descale, cands=cands))
        if shape in SPLIT_SWEEP and args.splits == ["auto"]:
            for s in ("1", "2", "4", "8"):
                rows.append(test_fp8kv_prefill(shape, kv_mode, s, descale, cands=cands))
    df = pd.DataFrame(rows).drop(columns=["cands"], errors="ignore")
    aiter.logger.info(
        "fp8kv_prefill summary (markdown):\n%s", df.to_markdown(index=False)
    )


if __name__ == "__main__":
    main()
