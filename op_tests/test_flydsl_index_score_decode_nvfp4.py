# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3 decode indexer over the NVFP4 index cache (gfx1250), end to end.

``aiter.ops.flydsl.index_score_decode.index_topk_decode_nvfp4`` as ATOM calls
it. Its scores against an FP32 torch reference: score[h, b * q + t, blk] = max
over the block's keys before the row's cutoff (seq_len - q + t + 1) of
(hi + lo / 16) . dequant(K), times sm_scale * log2(e), hi / lo the query's two
E4M3 terms. The kernel's dots are the hardware's 128-deep scaled WMMA, the
reference's an FP32 matmul, so a score is graded against the WMMA's error
envelope (``SCALED_DOT_REL`` of the sum of the products' magnitudes), not bit
for bit. Its ids, table rows and context lengths against a torch model of
ATOM's Triton selector over the op's own scores: exactly.

Shapes are the model's: 4 index heads x 8 query rows a request at TP1 (DSpark
K = 7), 1 x 8 on a TP4 rank, plain decode (1 row), contexts of 50K-600K tokens,
the 9216 B pages of ATOM's NVFP4 index pool (payload and scales two byte views
of one buffer).

Run with: python op_tests/test_flydsl_index_score_decode_nvfp4.py
"""

import argparse
import itertools

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import benchmark, checkAllclose, run_perftest

SUPPORTED_GFX = ["gfx1250"]
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
PAGE, D = 128, 128
PAGE_BYTES = PAGE * (D // 2 + D // 16)


def dequant(payload, scale):
    """[..., 128, 64] e2m1 pairs and [..., 128, 8] E4M3 scales -> fp32 keys,
    exactly (op_tests/msa_nvfp4_ref.py rounds K to E4M3: not this kernel's K)."""
    table = torch.tensor(E2M1, device=payload.device)
    codes = torch.stack([payload & 15, payload >> 4], -1).flatten(-2).long()
    values = table[codes & 7] * torch.where(codes >= 8, -1.0, 1.0)
    values = values.reshape(*values.shape[:-1], -1, 16)
    return (values * scale.view(torch.float8_e4m3fn).float()[..., None]).flatten(-2)


def make_inputs(lens, query_len, heads, dev="cuda", seed=0):
    """The pool as ATOM lays it out: one [pages, 9216] byte buffer, the payload
    its first 8192 bytes a page and the scales the last 1024; pages of a
    request scattered by the block table."""
    g = torch.Generator().manual_seed(seed)
    nbs = [-(-n // PAGE) for n in lens]
    pages = sum(nbs) + 2
    pool = torch.randint(0, 256, (pages, PAGE_BYTES), dtype=torch.uint8, generator=g)
    pool[:, PAGE * D // 2 :] = (
        (torch.rand(pages, PAGE * D // 16, generator=g) * 2 + 0.01)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )  # finite scales of mixed magnitude: a constant one would hide a scale-row
    # mix-up, a NaN one the comparison
    pool = pool.to(dev)
    payload = pool[:, : PAGE * D // 2].unflatten(1, (PAGE, D // 2))
    scale = pool[:, PAGE * D // 2 :].unflatten(1, (PAGE, D // 16))
    # A few queries outside E4M3's range (the clamp) and a few zero rows (+-0
    # scores: ties for the selector).
    q = torch.randn(len(lens) * query_len, heads, D, generator=g) * 3
    q[::7, :, ::31] = 600.0
    q[3::11] = 0
    q = q.to(torch.bfloat16).to(dev)
    perm = torch.randperm(pages, generator=g).int()
    bt = torch.zeros(len(lens), max(nbs), dtype=torch.int32)
    s = 0
    for i, nb in enumerate(nbs):
        bt[i, :nb] = perm[s : s + nb]
        bt[i, 1:nb:3] = bt[i, 0 : max(nb - 1, 0) : 3]  # a third of the blocks tie
        s += nb
    return q, payload, scale, bt.to(dev), torch.tensor(lens, dtype=torch.int32).to(dev)


# The scaled WMMA does not sum its 128 products exactly in fp32: on MI455X a dot
# lands ~2^-12 of the sum of the products' magnitudes from the exact one. A
# score is graded against this fraction of that sum.
SCALED_DOT_REL = 2.0**-9


def run_torch(q, payload, scale, bt, lens, sm_scale, query_len, max_block):
    """Reference only: FP32 math on CPU tensors (a GPU matmul does not repeat
    run to run). Returns (score, live, tol) -- the value of each block the
    kernel must write (the rest of ``score`` is NaN), which those are, and the
    error a WMMA score may have there."""
    from aiter.ops.flydsl.kernels.index_nvfp4_gfx1250 import sm_scale_log2e

    rows, heads, _ = q.shape
    q32 = q.float().clamp(-448, 448)
    hi = q32.to(torch.float8_e4m3fn).float()
    lo = ((q32 - hi) * 16).to(torch.float8_e4m3fn).float()
    q_eff = hi + lo / 16
    q_mag = hi.abs() + lo.abs() / 16
    c = sm_scale_log2e(sm_scale)
    score = torch.full((heads, rows, max_block), float("nan"))
    tol = torch.zeros_like(score)
    live = torch.zeros_like(score, dtype=torch.bool)
    t = torch.arange(query_len)
    for b, n in enumerate(lens):
        nb = min(-(-n // PAGE), max_block)
        if nb == 0:
            continue
        pages = bt[b, :nb].long()
        k = dequant(payload[pages], scale[pages]).reshape(-1, D)
        r = slice(b * query_len, (b + 1) * query_len)
        # [query rows, 1, keys]: the keys at or past each row's cutoff
        hidden = torch.arange(nb * PAGE) >= (n - query_len + t + 1)[:, None]
        hidden = hidden[:, None]
        dots = (q_eff[r] @ k.T).masked_fill(hidden, float("-inf"))
        mags = (q_mag[r] @ k.abs().T).masked_fill(hidden, 0.0)
        best = dots.view(-1, heads, nb, PAGE).amax(-1).transpose(0, 1)
        score[:, r, :nb] = best * c
        mags = mags.view(-1, heads, nb, PAGE).amax(-1).transpose(0, 1)
        tol[:, r, :nb] = mags * c * SCALED_DOT_REL
        live[:, r, :nb] = True
    return score, live, tol + 1e-6


def ref_select(score, seq_lens, query_len, topk, init_blocks, local_blocks):
    """ATOM's decode selection (``_score_tile_keys`` + ``_pack_score_key`` +
    ``tl.topk``) in torch: [heads, rows, topk] ids, -1 past the row's blocks."""
    heads, _, max_block = score.shape
    rows = seq_lens.numel() * query_len
    s = score[:, :rows].clone()
    r = torch.arange(rows, device=score.device)
    t = r % query_len
    valid = (seq_lens.long()[r // query_len] - query_len + t + PAGE) // PAGE
    valid = valid.clamp(max=max_block)  # at most the blocks the op is given
    idx = torch.arange(max_block, device=score.device)
    live = idx[None] < valid[:, None]
    local_start = (valid - local_blocks).clamp(min=0)
    s = torch.where(live & (idx[None] < init_blocks), 1e30, s)
    s = torch.where(live & (idx[None] >= local_start[:, None]), 1e29, s)
    bits = s.view(torch.int32).long() & 0xFFFFFFFF
    bits = torch.where(bits == 0x80000000, 0, bits)
    ordered = bits ^ torch.where(bits >> 31 != 0, 0xFFFFFFFF, 0x80000000)
    ordered = torch.where((bits & 0x7FFFFFFF) > 0x7F800000, 0, ordered)
    key = (1 << 48) | (ordered << 16) | (idx + 1)
    key = torch.where(live, key, 0)
    k = min(topk, max_block)
    top = key.topk(k, dim=-1).values
    ids = ((top & 0xFFFF) - 1).int()
    ids = torch.where(
        torch.arange(k, device=score.device) < valid.clamp(max=topk)[:, None], ids, -1
    )
    out = torch.full((heads, rows, topk), -1, dtype=torch.int32, device=score.device)
    out[..., :k] = ids
    return out


def ref_emit(topk_idx, seq_lens, bt, query_len, pages_per_block, block_page_stride):
    """``_emit_sparse_block_table_row`` in torch: (table rows, context lengths)
    of row ``r * heads + h``."""
    heads, rows, topk = topk_idx.shape
    sbt = torch.zeros(rows * heads, topk * pages_per_block, dtype=torch.int32)
    sctx = torch.zeros(rows * heads, dtype=torch.int32)
    ids, lens, btc = topk_idx.cpu(), seq_lens.cpu().tolist(), bt.cpu()
    for r in range(rows):
        b, t = divmod(r, query_len)
        causal = lens[b] - query_len + t + 1
        self_blk = int((causal - 1) / PAGE)  # Triton's division truncates
        for h in range(heads):
            blk = ids[h, r].tolist()
            ok = [causal > 0 and 0 <= x <= self_blk for x in blk]
            full = [o and x < self_blk for o, x in zip(ok, blk)]
            n_full, n_ok = sum(full), sum(ok)
            e = r * heads + h
            seen = 0
            for o, f, x in zip(ok, full, blk):
                if not o:
                    continue
                slot = seen if f else n_full
                seen += f
                base = int(btc[b, x]) * block_page_stride * heads + h
                for j in range(pages_per_block):
                    sbt[e, slot * pages_per_block + j] = base + j * heads
            has_tail = any(o and x == self_blk for o, x in zip(ok, blk))
            ctx = (
                n_full * PAGE + causal - self_blk * PAGE
                if has_tail
                else min(n_ok * PAGE, causal)
            )
            sctx[e] = max(ctx, 0)
    return sbt, sctx


@benchmark()
def test_index_topk_decode_nvfp4(
    batch, context, query_len, heads, topk, pins, emit, lens, table=0, cus=0, dev="cuda"
):
    """``table``: the block table is a view of that many columns (the op then
    serves that many blocks; the view's guard columns hold valid pages);
    ``cus``: the CU count the scorer's grid is sized for (1: its widest split)."""
    import aiter.ops.flydsl.index_score_decode as op

    sm_scale = D**-0.5
    q, payload, scale, bt, seq_lens = make_inputs(lens, query_len, heads, dev)
    rows, max_block = batch * query_len, bt.shape[1]
    bt = bt[:, :table] if table else bt
    blocks = bt.shape[1]
    # NaN / -7 poison and a guard row: what the op must not write shows.
    score = op.index_topk_decode_score_plane(heads, rows + 1, max_block, dev)
    score.fill_(float("nan"))
    ids = torch.full((heads, rows + 1, topk), -7, dtype=torch.int32, device=dev)
    kw = {}
    if emit:
        sbt = torch.full(
            (rows * heads + 1, topk * emit[0]), -7, dtype=torch.int32, device=dev
        )
        sctx = torch.full((rows * heads + 1,), -7, dtype=torch.int32, device=dev)
        kw = {
            "sparse_bt": sbt,
            "sparse_ctx": sctx,
            "pages_per_block": emit[0],
            "block_page_stride": emit[1],
        }
    assert op.index_topk_decode_nvfp4_supported(
        q, payload, scale, score, query_len, topk
    )
    get_cu_num = op.get_cu_num
    if cus:
        op.get_cu_num = lambda: cus
    try:
        _, us = run_perftest(
            op.index_topk_decode_nvfp4,
            q, payload, scale, score, bt, seq_lens, sm_scale, query_len, ids, *pins,
            **kw,
        )  # fmt: skip
    finally:
        op.get_cu_num = get_cu_num

    host = (x.cpu() for x in (q, payload, scale, bt))
    ref, live, tol = run_torch(*host, lens, sm_scale, query_len, blocks)
    out = score[:, :rows, :blocks].cpu()
    unwritten = score.isnan().cpu()
    assert unwritten[:, rows:].all() and unwritten[:, :rows, blocks:].all()
    assert torch.equal(unwritten[:, :rows, :blocks], ~live), "written blocks differ"
    # A row whose cutoff is not positive sees no key: -inf, exactly.
    hidden = live & (ref == float("-inf"))
    assert (out[hidden] == float("-inf")).all(), "a hidden block scored"
    # The error in units of the WMMA's envelope at each block: within 1.
    err = checkAllclose(
        torch.zeros_like(ref),
        ((out - ref) / tol).nan_to_num(0.0, posinf=2.0, neginf=-2.0),
        rtol=0,
        atol=1.0,
        mask=live & ~hidden,
        msg=f"index_topk_decode_nvfp4 b{batch} ctx{context} q{query_len} h{heads}",
    )
    assert err == 0, f"{err:.2%} of the scores outside the WMMA bound"
    # The selection of the op's own scores (they are not bitwise the reference's).
    want = ref_select(out, seq_lens.cpu(), query_len, topk, *pins)
    assert torch.equal(ids[:, :rows].cpu(), want), "top-k ids differ from ATOM's"
    assert (ids[:, rows:] == -7).all(), "wrote a row past the batch"
    if emit:
        rsbt, rsctx = ref_emit(want, seq_lens, bt, query_len, *emit)
        assert torch.equal(sbt[:-1].cpu(), rsbt), "sparse table differs"
        assert torch.equal(sctx[:-1].cpu(), rsctx), "context differs"
        assert (sbt[-1] == -7).all() and sctx[-1] == -7
    scored = sum(min(-(-n // PAGE), blocks) for n in lens)
    nbytes = scored * PAGE_BYTES + q.numel() * 2 + int(live.sum()) * 4
    # Two scaled dots (hi, lo) a (row, head, key).
    flops = 2 * 2 * heads * query_len * scored * PAGE * D
    return {
        "gfx": get_gfx_runtime(),
        "us": us,
        "TFLOPS": flops / us / 1e6,
        "TB/s": nbytes / us / 1e6,
        "err": err,
    }


def check_refusals():
    """Inputs the op must refuse before it compiles anything. The arch is
    faked, so this runs on any GPU."""
    import aiter.ops.flydsl.index_nvfp4 as host
    import aiter.ops.flydsl.index_score_decode as op

    for value in ("3", "7", "-4", "4.0", ""):  # AITER_M3_SCORE_PLAN_WG_PER_CU
        try:
            op._plan_wg_per_cu(value)
        except ValueError:
            continue
        raise AssertionError(f"plan cap {value!r} was not refused")
    assert [op._plan_wg_per_cu(v) for v in "0456"] == [0, 4, 5, 6]
    q, payload, scale, bt, seq_lens = make_inputs([300, 77], 8, 4)
    score = op.index_topk_decode_score_plane(4, 16, bt.shape[1], "cuda")
    ids = torch.zeros(4, 16, 16, dtype=torch.int32, device="cuda")
    base = [q, payload, scale, score, bt, seq_lens, D**-0.5, 8, ids, 1, 1]
    saved = host.get_gfx_runtime, op.launch
    host.get_gfx_runtime = lambda: "gfx1250"
    op.launch = None  # a call that gets past the check fails
    try:
        assert op.index_topk_decode_nvfp4_supported(q, payload, scale, score, 8, 16)
        for at, bad in (
            (1, payload[:-1]),  # pages differ from the scales'
            (3, score.contiguous()),  # rows not padded to whole steps
            (4, bt.cpu()),  # not on the query's GPU
            (4, bt[:1]),  # fewer rows than requests
            (5, seq_lens.long()),
            (8, ids[:, :15]),  # fewer rows than the batch's
            ("sparse_ctx", ids[0, :, 0]),  # context lengths without a table
        ):
            kw = {at: bad} if isinstance(at, str) else {}
            args = base if kw else base[:at] + [bad] + base[at + 1 :]
            try:
                op.index_topk_decode_nvfp4(*args, **kw)
            except ValueError:
                continue
            raise AssertionError(f"argument {at} was not refused")
    finally:
        host.get_gfx_runtime, op.launch = saved


def check_tuned_builds_bitwise(dev="cuda"):
    """The M3.1 D builds of both kernels (``index_score_decode._TUNED``: the
    scorer's XCD placement and short store tail, the selector's rank cut and
    atomic survivor list) against the 12-08 builds, bit for bit: the written
    plane, ids, table rows and context lengths. D's shapes (1-12 requests of 8
    rows x 4 index heads at 160K / 300K, the 4096-column plane of a 512K
    model) and the odd ones of ``main``."""
    import aiter.ops.flydsl.index_score_decode as op

    cells = [
        (lens, 8, 4, 16, (0, 1), (1, 1), 4096)
        for batch in (1, 2, 3, 5, 12)
        for ctx in (160000, 300000)
        for lens in ([ctx] * batch,)
    ]
    cells += [
        ([160000, 129, 1, 300000, 0], 8, 4, 16, (0, 1), (1, 1), 4096),
        (request_lens(15, 88000, True), 8, 4, 13, (2, 3), (8, 16), 0),
        (request_lens(16, 88000, False), 8, 4, 16, (0, 0), None, 0),
        (request_lens(5, 4000, True), 3, 5, 16, (1, 1), (1, 1), 0),
        (request_lens(44, 20000, True), 8, 4, 16, (1, 1), (1, 1), 0),
    ]
    tuned = op._TUNED, op._SCORE_TAIL, op._SELECT_TUNED
    for lens, query_len, heads, topk, pins, emit, width in cells:
        q, payload, scale, bt, seq_lens = make_inputs(lens, query_len, heads, dev)
        if width:  # the graph's block table: max_model_len / 128 columns
            wide = torch.zeros(len(lens), width, dtype=torch.int32, device=dev)
            wide[:, : bt.shape[1]] = bt
            bt = wide
        rows = len(lens) * query_len
        outs = []
        for on in (False, True):
            op._TUNED, op._SCORE_TAIL, op._SELECT_TUNED = (
                tuned if on else (False, False, {})
            )
            score = op.index_topk_decode_score_plane(heads, rows, bt.shape[1], dev)
            score.fill_(float("nan"))
            ids = torch.full((heads, rows, topk), -7, dtype=torch.int32, device=dev)
            kw = {}
            if emit:
                kw = {
                    "sparse_bt": torch.full(
                        (rows * heads, topk * emit[0]),
                        -7,
                        dtype=torch.int32,
                        device=dev,
                    ),
                    "sparse_ctx": torch.full(
                        (rows * heads,), -7, dtype=torch.int32, device=dev
                    ),
                    "pages_per_block": emit[0],
                    "block_page_stride": emit[1],
                }
            op.index_topk_decode_nvfp4(
                q, payload, scale, score, bt, seq_lens, D**-0.5, query_len, ids,
                *pins, **kw,
            )  # fmt: skip
            outs.append(
                [score.view(torch.int32).clone(), ids]
                + [kw[k] for k in ("sparse_bt", "sparse_ctx") if k in kw]
            )
        op._TUNED, op._SCORE_TAIL, op._SELECT_TUNED = tuned
        for name, a, b in zip(("plane", "ids", "table", "ctx"), *outs):
            assert torch.equal(a, b), f"{name} differs, lens {lens[:4]}..x{len(lens)}"
    aiter.logger.info("tuned decode indexer builds: bit for bit the 12-08 ones")


def request_lens(batch, context, ragged):
    """``batch`` request lengths: all ``context``, or ragged below it (down to
    one token, block boundaries included) with a graph pad request last."""
    if not ragged:
        return [context] * batch
    edge = [context, context - 1, 129, 1, context // 2 + 1, 128, 7, 127]
    g = torch.Generator().manual_seed(batch + context)
    rest = torch.randint(1, context + 1, (max(0, batch - len(edge)),), generator=g)
    return (edge + rest.tolist())[: batch - 1] + [0]


def check_score_plan_bitwise(dev="cuda"):
    """The shared scorer plan (``index_topk_decode_score_plan``, ATOM's
    ``ATOM_M3_DECODE_INDEX_SHARED_PLAN``): a call that writes the records
    (``_pw``) and a later call that reads them (``_pr``) against the call
    without a plan, bit for bit: the written plane, ids, table rows and
    context lengths. A reader takes its records, not the lengths or the block
    table: on zeroed records it scores no block, and on a zeroed block table it
    scores the same plane, so a ``_pr`` launch that fell back to planning itself
    or reloaded its window would show. Records too few for the grid are refused."""
    import aiter.ops.flydsl.index_score_decode as op

    cells = [
        ([160000] * 8, 8, 4, (1, 1), 4096),
        ([160000, 129, 1, 300000, 0], 8, 4, (1, 1), 4096),
        (request_lens(16, 88000, False), 8, 4, None, 0),
        (request_lens(5, 4000, True), 3, 5, (1, 1), 0),
    ]
    for lens, query_len, heads, emit, width in cells:
        q, payload, scale, bt, seq_lens = make_inputs(lens, query_len, heads, dev)
        if width:  # the graph's block table: max_model_len / 128 columns
            wide = torch.zeros(len(lens), width, dtype=torch.int32, device=dev)
            wide[:, : bt.shape[1]] = bt
            bt = wide
        rows = len(lens) * query_len
        plan = op.index_topk_decode_score_plan(len(lens), bt.shape[1], dev)
        outs = []
        for kw in (
            {},
            {"score_plan": plan, "score_plan_write": True},
            {"score_plan": plan},
        ):
            score = op.index_topk_decode_score_plane(heads, rows, bt.shape[1], dev)
            score.fill_(float("nan"))
            ids = torch.full((heads, rows, 16), -7, dtype=torch.int32, device=dev)
            if emit:
                kw = {
                    **kw,
                    "sparse_bt": torch.full(
                        (rows * heads, 16 * emit[0]), -7, dtype=torch.int32, device=dev
                    ),
                    "sparse_ctx": torch.full(
                        (rows * heads,), -7, dtype=torch.int32, device=dev
                    ),
                    "pages_per_block": emit[0],
                    "block_page_stride": emit[1],
                }
            op.index_topk_decode_nvfp4(
                q, payload, scale, score, bt, seq_lens, D**-0.5, query_len, ids,
                1, 1, **kw,
            )  # fmt: skip
            outs.append(
                [score.view(torch.int32).clone(), ids]
                + [kw[k] for k in ("sparse_bt", "sparse_ctx") if k in kw]
            )
        for name, a, *rest in zip(("plane", "ids", "table", "ctx"), *outs):
            for b in rest:
                assert torch.equal(
                    a, b
                ), f"{name} differs, lens {lens[:4]}..x{len(lens)}"
        score.fill_(float("nan"))
        op.index_topk_decode_nvfp4(
            q, payload, scale, score, bt, seq_lens, D**-0.5, query_len, ids, 1, 1,
            score_plan=torch.zeros_like(plan),
        )  # fmt: skip
        assert torch.isnan(score).all(), f"_pr ignored its records, lens {lens[:4]}"
        score.fill_(float("nan"))
        op.index_topk_decode_nvfp4(
            q, payload, scale, score, torch.zeros_like(bt), seq_lens, D**-0.5,
            query_len, ids, 1, 1, score_plan=plan,
        )  # fmt: skip
        assert torch.equal(
            score.view(torch.int32), outs[0][0]
        ), f"_pr read the block table, lens {lens[:4]}"
    try:
        op.index_topk_decode_nvfp4(
            q, payload, scale, score, bt, seq_lens, D**-0.5, query_len, ids, 1, 1,
            score_plan=plan[:1],
        )  # fmt: skip
    except ValueError as e:
        assert "score_plan" in str(e), e
    else:
        raise AssertionError("records too few for the grid were not refused")
    aiter.logger.info("shared decode scorer plan: bit for bit the unplanned scorer")


def check_score_plan_cap_bitwise(dev="cuda", seed=7):
    """``AITER_M3_SCORE_PLAN_WG_PER_CU`` = 4, 5, 6 (read at import into
    ``index_score_decode._PLAN_WG_PER_CU``, set here between calls): the scorer
    cuts its splits for k workgroups a CU, one dispatch round, where the split
    fits the window. Its plane without a plan, writing the shared plan (``_pw``)
    and reading it (``_pr``), against the switch off, bit for bit, on wide-range
    data: every e2m1 code, every finite E4M3 scale code (negative, zero,
    subnormal, 448) and queries of 2^-24 to 2^14 (the E4M3 clamp and underflow).
    On an 8192-block plane: 26 x 145K (at 256 CUs 1,638 splits against 1,536
    co-resident workgroups), 26 ragged, 26 x the whole plane (the window refuses
    the cap), 1 x 7, 17 and 32 mixed. At equal lengths the written records'
    longest split must be the capped size where k x CUs is below the grid and
    that size fits the window, else the uncapped one: the cap engaged, or was
    refused, as the plan says. gfx1250 only, the kernel's arch (``main`` skips
    it elsewhere); the whole-plane cell takes about 2 GB of device memory."""
    import random

    import aiter.ops.flydsl.index_score_decode as op

    blocks, query_len, heads = 8192, 8, 4
    r = random.Random(seed)
    edge = [1, 7, 8, 9, 127, 128, 129, 4096, 145000, 300000]
    cells = {
        "26 x 145K": [145000] * 26,
        "26 ragged": [r.choice(edge) + r.randrange(0, 200000) for _ in range(26)],
        "26 x whole plane": [blocks * PAGE] * 26,
        "1 x 7": [7],
        "17 mixed": [r.randrange(1, 400000) for _ in range(17)],
        "32 mixed": [r.randrange(1, 250000) for _ in range(32)],
    }
    g = torch.Generator(device=dev).manual_seed(seed)
    saved = op._PLAN_WG_PER_CU
    try:
        for name, lens in cells.items():
            batch, rows = len(lens), len(lens) * query_len
            nbs = [-(-n // PAGE) for n in lens]
            pool = torch.randint(
                0,
                256,
                (sum(nbs), PAGE_BYTES),
                dtype=torch.uint8,
                device=dev,
                generator=g,
            )
            sc = pool[:, PAGE * D // 2 :]
            sc.sub_(((sc & 0x7F) == 0x7F).to(torch.uint8))  # NaN codes -> +-448
            payload = pool[:, : PAGE * D // 2].unflatten(1, (PAGE, D // 2))
            scale = sc.unflatten(1, (PAGE, D // 16))
            q = torch.randn(rows, heads, D, device=dev, generator=g) * torch.exp2(
                torch.randint(
                    -24, 15, (rows, heads, D), device=dev, generator=g
                ).float()
            )
            q = q.to(torch.bfloat16)
            perm = torch.randperm(sum(nbs), device=dev, generator=g).int()
            bt = torch.zeros(batch, blocks, dtype=torch.int32, device=dev)
            for i, first in enumerate(itertools.accumulate([0] + nbs[:-1])):
                bt[i, : nbs[i]] = perm[first : first + nbs[i]]
            seq_lens = torch.tensor(lens, dtype=torch.int32, device=dev)
            ids = torch.full((heads, rows, 16), -7, dtype=torch.int32, device=dev)
            outs = {}
            for k in (0, 4, 5, 6):
                op._PLAN_WG_PER_CU = k
                plan = op.index_topk_decode_score_plan(batch, blocks, dev)
                planes = []
                for kw in (
                    {},
                    {"score_plan": plan, "score_plan_write": True},
                    {"score_plan": plan},
                ):
                    score = op.index_topk_decode_score_plane(heads, rows, blocks, dev)
                    score.fill_(float("nan"))
                    op.index_topk_decode_nvfp4(
                        q, payload, scale, score, bt, seq_lens, D**-0.5, query_len,
                        ids, 1, 1, **kw,
                    )  # fmt: skip
                    planes.append(score.view(torch.int32).clone())
                outs[k] = planes, plan
            total, grid = sum(nbs), op.score_programs(batch, blocks)
            for k in (4, 5, 6):
                for call, a, b in zip(
                    ("no plan", "_pw", "_pr"), outs[0][0], outs[k][0]
                ):
                    assert torch.equal(a, b), f"k = {k}, {call}: plane differs, {name}"
                if len(set(lens)) == 1:  # equal lengths: the longest split is S
                    cap = min(grid, k * op.get_cu_num())
                    s = -(-total // (grid - batch))
                    if (
                        batch < cap < grid
                        and -(-total // (cap - batch)) <= op.MAX_BLOCKS
                    ):
                        s = -(-total // (cap - batch))
                    got = int(outs[k][1][:, 2].max())  # a record's third word: blocks
                    assert got == s, f"k = {k}: splits of {got} blocks, not {s}, {name}"
    finally:
        op._PLAN_WG_PER_CU = saved
    aiter.logger.info("scorer plan cap 4 / 5 / 6: bit for bit the uncapped scorer")


def main():
    if torch.cuda.is_available():
        check_refusals()
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "index_topk_decode_nvfp4 unsupported on %s; skipping", get_gfx_runtime()
        )
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument("-b", "--batch", type=int, nargs="*", default=[4, 16])
    parser.add_argument(
        "-c",
        "--context",
        type=int,
        nargs="*",
        default=[50000, 150000, 600000],
        help="context tokens a request",
    )
    parser.add_argument(
        "-q",
        "--rows",
        type=dtypes.str2tuple,
        nargs="*",
        default=[(8, 4), (8, 1), (1, 4)],
        help="(query rows a request, index heads), e.g. 8,4",
    )
    args = parser.parse_args()
    check_tuned_builds_bitwise()
    check_score_plan_bitwise()
    check_score_plan_cap_bitwise()

    # (batch, context, (query rows, heads), ragged, top-k, pins, emit, options)
    cells = [
        (batch, context, rows, 1, 16, (1, 1), (1, 1), {})
        for batch, context, rows in itertools.product(
            args.batch, args.context, args.rows
        )
    ]
    cells += [
        # page-16 emit, an odd top-k and other pins; no emit; a 3 x 5 request
        (15, 88000, (8, 4), 1, 13, (2, 3), (8, 16), {}),
        (16, 88000, (8, 4), 0, 16, (0, 0), None, {}),
        (5, 4000, (3, 5), 1, 16, (1, 1), (1, 1), {}),
        # the scorer's widest split (S = 128) and more than a wave of requests
        (4, 256 * PAGE, (8, 4), 0, 16, (1, 1), (1, 1), {"cus": 1}),
        (44, 20000, (8, 4), 1, 16, (1, 1), (1, 1), {}),
        # a block table narrower than the plane
        (4, 50000, (8, 4), 1, 16, (1, 1), (1, 1), {"table": 200}),
        # an 8192-column plane: the selector's LDS past 64 KiB
        (2, 8192 * PAGE, (8, 4), 1, 16, (1, 1), (1, 1), {}),
    ]
    if torch.cuda.device_count() > 1:  # not the current device
        cells.append((4, 50000, (8, 4), 1, 16, (1, 1), (1, 1), {"dev": "cuda:1"}))
    df = []
    for batch, context, (query_len, heads), ragged, topk, pins, emit, kw in cells:
        lens = request_lens(batch, context, ragged)
        df.append(
            test_index_topk_decode_nvfp4(
                batch, context, query_len, heads, topk, pins, emit, lens, **kw
            )
        )
    df = pd.DataFrame(df).drop(columns=["lens"], errors="ignore")
    try:
        table = df.to_markdown(index=False)
    except ImportError:  # pandas' markdown needs tabulate
        table = df.to_string(index=False)
    aiter.logger.info("index_topk_decode_nvfp4 summary:\n%s", table)


if __name__ == "__main__":
    main()
