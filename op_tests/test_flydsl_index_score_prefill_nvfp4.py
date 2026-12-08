# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse

import pandas as pd
import torch

import aiter
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import benchmark, checkAllclose, run_perftest

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# One-hot Q: every dot is one product, exact in the WMMA; covers clamp and E4M3.
ONEHOT = (1.0, -2.0, 0.375, 448.0, -1000.0, 3.3, float("inf"), float("-inf"))
# (new rows, cached prefix) per request, heads, payload/scale in one paged cache
CASES = {
    "1req": ([(64, 4096)], 1, False),
    "ends_empty": ([(77, 1000), (259, 5000), (0, 700)], 1, False),
    "paged_3h": ([(0, 500), (513, 127), (1, 0), (300, 128)], 3, True),
}


# Fused scorer + top-16: batches and (init, local) pins
TOPK_CASES = {
    "1req": [(300, 0)],
    "ends_empty": [(77, 1000), (259, 5000), (0, 9), (40, 100)],
    "2k_40k": [(2048, 40000)],
    # MiniMax-M3.1 prefill: a ragged batch, contexts 50K-300K
    "m31_ragged": [(1100, 48900), (900, 149100), (1024, 299000)],
}
TOPK_PINS = [(0, 1), (2, 3), (0, 0)]


def make(reqs, heads, paged, onehot, dev="cuda", ties=False):
    g = torch.Generator().manual_seed(0)
    nbs = [(c + n + 127) // 128 for n, c in reqs]
    pages = sum(nbs) + 2
    payload = torch.randint(0, 256, (pages, 128, 64), dtype=torch.uint8, generator=g)
    scale = torch.rand(pages, 128, 8, generator=g) * 0.5 + 0.01
    scale = scale.to(torch.float8_e4m3fn).view(torch.uint8)
    if paged:
        cache = torch.cat([payload.flatten(1), scale.flatten(1)], 1).to(dev)
        payload = cache[:, : 128 * 64].unflatten(1, (128, 64))
        scale = cache[:, 128 * 64 :].unflatten(1, (128, 8))
    total = sum(n for n, _ in reqs)
    q = torch.randn(total, heads, 128, generator=g) * 3
    if onehot:
        rows, head = torch.arange(total)[:, None], torch.arange(heads)
        value = torch.tensor(ONEHOT)[(rows + head) % len(ONEHOT)]
        q = torch.zeros_like(q).scatter_(
            2, ((rows * 7 + head * 13) % 128)[..., None], value[..., None]
        )
    perm = torch.randperm(pages, generator=g).int()
    bt = torch.zeros(len(reqs), max(nbs), dtype=torch.int32)
    for i, nb in enumerate(nbs):
        bt[i, :nb] = perm[sum(nbs[:i]) : sum(nbs[: i + 1])]
        if ties:  # every third block is its neighbour's page again
            bt[i, 1:nb:3] = bt[i, 0 : nb - 1 : 3]
    if ties:
        q[::7] = 0  # and every seventh query row zero (+-0 scores)
    lens = torch.tensor([n for n, _ in reqs], dtype=torch.int32)
    cu = torch.cat([lens.new_zeros(1), lens.cumsum(0)]).int()
    prefix = torch.tensor([c for _, c in reqs], dtype=torch.int32)
    meta = (bt, cu, prefix, prefix + lens)
    # idx_q as a strided view (a wider tensor's first ``heads`` heads)
    return (
        torch.cat([q, q[:, :1]], 1).bfloat16().to(dev)[:, :heads],
        payload.to(dev),
        scale.to(dev),
        *(t.to(dev) for t in meta),
    )


def run_torch(reqs, q, payload, scale, bt, cu, c, max_block, block_q=256):
    """FP32 scores on the CPU; NaN where the scorer must not write."""
    codes = torch.stack([payload & 15, payload >> 4], -1).flatten(-2).long()
    k = torch.tensor(E2M1)[codes & 7] * torch.where(codes >= 8, -1.0, 1.0)
    k = k.unflatten(-1, (-1, 16)) * scale.view(torch.float8_e4m3fn).float()[..., None]
    k = k.flatten(-2)
    qe = q.float().clamp(-448, 448).to(torch.float8_e4m3fn).float()
    ref = torch.full((q.shape[1], q.shape[0], max_block), float("nan"))
    for b, (n, cached) in enumerate(reqs):
        nb = (cached + n + 127) // 128
        kb = k[bt[b, :nb].long()].reshape(-1, 128)
        local = torch.arange(n)
        visible = torch.arange(nb * 128)[None] <= (cached + local)[:, None]
        last = torch.clamp((local // block_q + 1) * block_q, max=n) + cached
        written = torch.arange(nb)[None] < ((last + 127) // 128)[:, None]
        dots = torch.einsum("nhd,kd->hnk", qe[cu[b] : cu[b + 1]], kb)
        blk = dots.masked_fill(~visible, float("-inf")).unflatten(-1, (nb, 128))
        blk = (blk.amax(-1) * c).masked_fill(~written, float("nan"))
        nb = min(nb, max_block)
        ref[:, cu[b] : cu[b + 1], :nb] = blk[..., :nb]
    return ref


@benchmark()
def test_index_score_prefill_nvfp4(case, onehot, blocks=0, dev="cuda"):
    from aiter.ops.flydsl.index_score_prefill import index_score_prefill_nvfp4
    from aiter.ops.flydsl.kernels.index_nvfp4_gfx1250 import sm_scale_log2e

    reqs, heads, paged = CASES[case]
    q, payload, scale, bt, cu, prefix, seq = make(reqs, heads, paged, onehot, dev)
    # ``blocks``: the score and the table hold fewer blocks than a request has.
    max_block = blocks or (int(seq.max()) + 127) // 128
    # A strided, over-long view: the guard row and columns show a write past it.
    full = torch.full(
        (heads, q.shape[0] + 1, bt.shape[1] + 3), float("nan"), device=dev
    )
    score = full[:, :, :max_block]
    args = (q, payload, scale, score, bt[:, :max_block], cu, seq, prefix, 128**-0.5)
    max_q, chunk = max(n for n, _ in reqs), 5 if onehot else 37  # 37 -> CHUNK_MAX
    _, us = run_perftest(index_score_prefill_nvfp4, *args, max_q, chunk)
    assert full[:, -1].isnan().all() and full[:, :, max_block:].isnan().all()
    score = score[:, :-1].cpu()
    host = (t.cpu() for t in (q, payload, scale, bt, cu))
    ref = run_torch(reqs, *host, sm_scale_log2e(128**-0.5), max_block)
    assert torch.equal(score.isnan(), ref.isnan()), "written blocks differ"
    assert torch.equal(score == -torch.inf, ref == -torch.inf), "masked blocks differ"
    atol, rtol = (0, 0) if onehot else (2e-3, 1e-4)  # dense: 128-deep WMMA sum
    err = checkAllclose(ref, score, rtol=rtol, atol=atol, mask=ref.isfinite())
    assert err == 0, f"{case} onehot={onehot}: {err:.2%} mismatched"
    return {"gfx": get_gfx_runtime(), "us": us, "err": err}


def triton_selection(score, valid_blocks, init_blocks, local_blocks, k=16):
    """ATOM's Triton top-k of block scores ``[rows, blocks]``: by score, then the
    larger block; -0.0 as 0.0, a NaN under -inf; the first ``init_blocks`` and
    a row's last ``local_blocks`` blocks pinned over every score; -1 pads."""
    col = torch.arange(score.shape[1], device=score.device)[None]
    vb = valid_blocks[:, None]
    valid = col < vb
    s = torch.where(valid & (col < init_blocks), 1e30, score)
    s = torch.where(valid & (col >= vb - local_blocks), 1e29, s)
    bits = s.view(torch.int32).long() & 0xFFFFFFFF
    bits = torch.where(bits == 0x80000000, 0, bits)
    ordered = bits ^ torch.where(bits >> 31 != 0, 0xFFFFFFFF, 0x80000000)
    ordered = torch.where((bits & 0x7FFFFFFF) > 0x7F800000, 0, ordered)
    key = torch.where(valid, (1 << 48) | (ordered << 16) | (col + 1), 0)
    key = torch.nn.functional.pad(key, (0, max(0, k - key.shape[1])))
    top = key.sort(dim=1, descending=True)[0][:, :k]
    idx = (top & 0xFFFF) - 1
    return idx.masked_fill(torch.arange(k, device=score.device)[None] >= vb, -1)


@benchmark()
def test_index_topk_prefill_nvfp4(case, pins, chunk_blocks=None, table=0):
    """The 16 largest keys of a row are, index for index and in order, ATOM's
    Triton selection of the scores ``index_score_prefill_nvfp4`` writes.
    ``table``: the fused op's block table is a view of that many columns."""
    from aiter.ops.flydsl.index_score_prefill import (
        index_score_prefill_nvfp4,
        index_topk_prefill_chunk_blocks,
        index_topk_prefill_nvfp4,
    )

    reqs, heads = TOPK_CASES[case], 4
    q, payload, scale, bt, cu, prefix, seq = make(reqs, heads, True, False, ties=True)
    max_q = max(n for n, _ in reqs)
    max_block = (int(seq.max()) + 127) // 128
    score = torch.full((heads, q.shape[0], max_block), float("nan"), device="cuda")
    meta = (bt, cu, seq, prefix, 128**-0.5, max_q)
    index_score_prefill_nvfp4(q, payload, scale, score, *meta, 32)
    chunk = chunk_blocks or index_topk_prefill_chunk_blocks(
        q, max_q, len(reqs), max_block
    )
    blocks = table or max_block  # the blocks the fused op is given
    keys, us = run_perftest(
        index_topk_prefill_nvfp4, q, payload, scale, bt[:, :blocks], *meta[1:],
        max_block, *pins, chunk_blocks=chunk_blocks,
    )  # fmt: skip
    assert keys.shape == (heads, q.shape[0], -(-max_block // chunk) * 16)
    for b, (n, cached) in enumerate(reqs):
        rows = slice(int(cu[b]), int(cu[b + 1]))
        vb = (cached + torch.arange(n, device="cuda") + 128) // 128
        # A row's lists: of the chunks it reaches (the others are not written).
        reached = (
            torch.arange(keys.shape[2], device="cuda")[None]
            < ((vb.clamp(max=blocks) + chunk - 1) // chunk * 16)[:, None]
        )
        for h in range(heads):
            want = triton_selection(score[h, rows, :blocks], vb, *pins)
            top = keys[h, rows].masked_fill(~reached, 0).sort(1, True)[0][:, :16]
            got = ((top & 0xFFFF) - 1).masked_fill(
                torch.arange(16, device="cuda")[None] >= vb[:, None], -1
            )
            assert torch.equal(got, want), (case, pins, chunk, b, h)
    return {"gfx": get_gfx_runtime(), "us": us}


def check_refusals():
    """Inputs the op must refuse before it compiles anything (the fused op
    shares the check). The arch is faked, so this runs on any GPU."""
    import aiter.ops.flydsl.index_nvfp4 as host
    import aiter.ops.flydsl.index_score_prefill as op

    q, payload, scale, bt, cu, prefix, seq = make(CASES["1req"][0], 1, True, False)
    score = torch.empty(1, q.shape[0], bt.shape[1], device="cuda")
    base = [q, payload, scale, score, bt, cu, seq, prefix, 128**-0.5]
    saved = host.get_gfx_runtime, op.launch
    host.get_gfx_runtime = lambda: "gfx1250"
    op.launch = None  # a call that gets past the check fails
    try:
        assert op.index_score_prefill_nvfp4_supported(*base)
        # pages differ from the scales'; not on the query's GPU; not 2-D; int64
        for at, bad in ((1, payload[:-1]), (4, bt.cpu()), (4, bt[0]), (6, seq.long())):
            args = base[:at] + [bad] + base[at + 1 :]
            try:
                op.index_score_prefill_nvfp4(*args, 64, 32)
            except ValueError:
                continue
            raise AssertionError(f"argument {at} was not refused")
        fused = base[:3] + base[4:]  # the fused op takes no score
        assert op.index_topk_prefill_nvfp4_supported(*fused, 16, 0xFFFF)
        assert not op.index_topk_prefill_nvfp4_supported(*fused, 16, 0x10000)
        try:  # a block id past the key's 16 bits
            op.index_topk_prefill_nvfp4(*fused, 64, 0x10000, 0, 1)
        except ValueError:
            return
        raise AssertionError("max_block 0x10000 was not refused")
    finally:
        host.get_gfx_runtime, op.launch = saved


def main():
    names = list(dict.fromkeys([*CASES, *TOPK_CASES]))
    parser = argparse.ArgumentParser(description="NVFP4 prefill index scores")
    parser.add_argument("-c", "--case", nargs="*", default=names, choices=names)
    args = parser.parse_args()
    if torch.cuda.is_available():
        check_refusals()
    if get_gfx_runtime() != "gfx1250":
        aiter.logger.warning(
            "NVFP4 prefill index scorer runs on gfx1250 only; skipping"
        )
        return
    cases = [c for c in args.case if c in CASES]
    cells = [(c, o, {}) for c in cases for o in (1, 0)]
    # The score and the table narrower than a request; not the current device.
    cells += [("ends_empty", 0, {"blocks": 33})] * ("ends_empty" in cases)
    cells += [(c, 0, {"dev": "cuda:1"}) for c in cases[: torch.cuda.device_count() > 1]]
    df = [test_index_score_prefill_nvfp4(c, o, **kw) for c, o, kw in cells]
    aiter.logger.info(
        "index_score_prefill_nvfp4:\n%s", pd.DataFrame(df).to_markdown(index=False)
    )
    # Every pin set at the default chunk, the first also at a short one.
    runs = [(p, None) for p in TOPK_PINS] + [(TOPK_PINS[0], 64)]
    cases = [c for c in args.case if c in TOPK_CASES]
    df = [test_index_topk_prefill_nvfp4(c, p, o) for c in cases for p, o in runs]
    # A block table narrower than max_block: its second chunk holds one block.
    if "ends_empty" in cases:
        df.append(test_index_topk_prefill_nvfp4("ends_empty", (2, 3), table=33))
    aiter.logger.info(
        "index_topk_prefill_nvfp4:\n%s", pd.DataFrame(df).to_markdown(index=False)
    )


if __name__ == "__main__":
    main()
