# The gfx942 short-query path of unified_attention (kernel_unified_attention_short_q
# and, from _GFX942_SHORT_Q_BALANCED_MIN_SEQS sequences on, the equal-work split
# kernel_unified_attention_short_q_balanced): speculative-decode verify batches
# (q_len 2-4) against an fp32 torch reference and against the 3D split-KV launch they
# took before, on gpt-oss shapes (64/8 heads, head 64, page 64, BF16 KV, with and
# without sinks), each split forced on every case.
import pytest
import torch

import aiter.ops.triton.attention.unified_attention as ua
from aiter.ops.triton.utils._triton import arch_info

NUM_HEADS, NUM_KV_HEADS, HEAD_SIZE, BLOCK_SIZE = 64, 8, 64, 64

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or arch_info.get_arch() != "gfx942",
    reason="the short-query path is gfx942's",
)


def _batch(rows, pad_seqs=0, pad_tokens=0, seed=0, dtype=torch.bfloat16):
    """rows: (q_len, context before the query). CUDA-graph padding: pad_seqs
    sequences of query length 0 and seq_len 0, pad_tokens query rows past the
    real ones."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    q_lens = [q for q, _ in rows] + [0] * pad_seqs
    kv_lens = [q + c for q, c in rows] + [0] * pad_seqs
    num_blks = [max(1, (k + BLOCK_SIZE - 1) // BLOCK_SIZE) for k in kv_lens]
    total = sum(num_blks) + 8
    kv = torch.randn(
        total,
        NUM_KV_HEADS,
        BLOCK_SIZE,
        2 * HEAD_SIZE,
        device="cuda",
        dtype=dtype,
        generator=g,
    )
    # [num_blocks, block_size, num_kv_heads, head_size] strided views, as vLLM's
    k, v = kv.transpose(1, 2).split(HEAD_SIZE, dim=-1)
    block_table = torch.zeros(
        len(q_lens), max(num_blks), dtype=torch.int32, device="cuda"
    )
    perm = torch.randperm(total, device="cuda", generator=g).int()
    off = 0
    for i, n in enumerate(num_blks):
        block_table[i, :n] = perm[off : off + n]
        off += n
    cu_seqlens_q = torch.tensor(
        [0, *torch.tensor(q_lens).cumsum(0).tolist()], dtype=torch.int32, device="cuda"
    )
    num_tokens = sum(q_lens) + pad_tokens
    q = torch.randn(
        num_tokens, NUM_HEADS, HEAD_SIZE, device="cuda", dtype=dtype, generator=g
    )
    seqused_k = torch.tensor(kv_lens, dtype=torch.int32, device="cuda")
    return {
        "q": q,
        "k": k,
        "v": v,
        "cu_seqlens_q": cu_seqlens_q,
        "seqused_k": seqused_k,
        "block_table": block_table,
        "max_seqlen_q": max(q_lens),
        "max_seqlen_k": max(kv_lens),
    }


def _sinks(seed=7):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(NUM_HEADS, device="cuda", dtype=torch.float32, generator=g)


def _unified_attention(b, sinks):
    out = torch.full_like(b["q"], 7.0)
    one = torch.ones((), device="cuda")
    ua.unified_attention(
        q=b["q"],
        k=b["k"],
        v=b["v"],
        out=out,
        cu_seqlens_q=b["cu_seqlens_q"],
        max_seqlen_q=b["max_seqlen_q"],
        seqused_k=b["seqused_k"],
        max_seqlen_k=b["max_seqlen_k"],
        softmax_scale=HEAD_SIZE**-0.5,
        causal=True,
        window_size=(-1, -1),
        block_table=b["block_table"],
        softcap=0,
        q_descale=None,
        k_descale=one,
        v_descale=one,
        sinks=sinks,
    )
    return out


def _torch_ref(rows, b, sinks):
    out = torch.full(b["q"].shape, float("nan"), dtype=torch.float32, device="cuda")
    G = NUM_HEADS // NUM_KV_HEADS
    start = 0
    for i, (q_len, ctx) in enumerate(rows):
        kv_len = q_len + ctx
        blocks = b["block_table"][i, : (kv_len + BLOCK_SIZE - 1) // BLOCK_SIZE].long()
        k = b["k"][blocks].reshape(-1, NUM_KV_HEADS, HEAD_SIZE)[:kv_len].float()
        v = b["v"][blocks].reshape(-1, NUM_KV_HEADS, HEAD_SIZE)[:kv_len].float()
        qi = (
            b["q"][start : start + q_len]
            .float()
            .view(q_len, NUM_KV_HEADS, G, HEAD_SIZE)
        )
        s = torch.einsum("qcgd,kcd->cgqk", qi, k).reshape(NUM_HEADS, q_len, kv_len)
        s = s * HEAD_SIZE**-0.5
        pos = torch.arange(kv_len, device="cuda")
        allowed = pos[None, :] <= torch.arange(ctx, kv_len, device="cuda")[:, None]
        s = s.masked_fill(~allowed[None], float("-inf"))
        if sinks is not None:
            s = torch.cat([s, sinks[:, None, None].expand(NUM_HEADS, q_len, 1)], -1)
        p = torch.softmax(s, -1)[..., :kv_len].view(NUM_KV_HEADS, G, q_len, kv_len)
        out[start : start + q_len] = torch.einsum("cgqk,kcd->qcgd", p, v).reshape(
            q_len, NUM_HEADS, HEAD_SIZE
        )
        start += q_len
    return out


def _within_ulp(a, b, atol=2e-3):
    """|a - b| <= max(atol, one BF16 ULP of the larger magnitude)."""
    a, b = a.float(), b.float()
    mag = torch.maximum(a.abs(), b.abs()).clamp_min(2.0**-126)
    ulp = torch.exp2(torch.floor(torch.log2(mag)) - 7)
    return bool(((a - b).abs() <= torch.clamp(ulp, min=atol)).all())


def _uniform(n, ctx, q_len=3):
    return [(q_len, ctx)] * n


def _ragged(n, lo=2000, hi=130000, q_len=3, seed=0):
    """A serving batch's context mix: n contexts spread over [lo, hi)."""
    g = torch.Generator().manual_seed(seed)
    ctx = torch.randint(lo, hi, (n,), generator=g).tolist()
    return [(q_len, c) for c in ctx]


# the split each test forces: the fixed segment count, or the equal-work split
SPLITS = {"fixed": 1 << 30, "balanced": 1}


def _force_split(monkeypatch, split):
    monkeypatch.setattr(ua, "_GFX942_SHORT_Q_BALANCED_MIN_SEQS", SPLITS[split])


CASES = {
    "q3 35 seqs @46.4k": _uniform(35, 46400),
    "q3 1 seq @47.6k (64 segments)": _uniform(1, 47600),
    "q3 4 + 1 seqs (segment threshold)": _uniform(4, 9000) + _uniform(1, 9001),
    "q3 48 seqs (segment threshold)": _uniform(48, 3000),
    "q3 49 seqs (segment threshold + 1)": _uniform(49, 3000),
    "q3 page edges": [(3, c) for c in (61, 62, 63, 64, 65, 125, 126, 127, 128, 4093)],
    "q3 short and fresh": [(3, 0), (3, 1), (3, 5), (3, 60), (3, 64), (3, 200)],
    "q 1-4 mixed": [(4, 9000), (1, 3000), (2, 8000), (3, 47600), (4, 70), (1, 0)],
    "q2 34 seqs @47.6k": _uniform(34, 47600, 2),
    "q4 34 seqs @47.6k": _uniform(34, 47600, 4),
    "q3 35 seqs ragged 2k-130k": _ragged(35),
    "q3 1 seq @130k among 8 short (chunk from the longest)": _uniform(8, 2000)
    + _uniform(1, 130000),
    "q3 segment ends at the causal limit": [(3, 64 * m - 1) for m in (2, 17, 200)]
    + [(3, 64 * m) for m in (2, 17, 200)]
    + _uniform(2, 3000),
    "q 1-4 mixed over 9 seqs": [
        (4, 9000),
        (1, 3000),
        (2, 8000),
        (3, 47600),
        (4, 70),
        (1, 0),
        (2, 130000),
        (3, 64),
        (4, 20000),
    ],
}


@pytest.mark.parametrize("split", list(SPLITS))
@pytest.mark.parametrize("use_sinks", [True, False])
@pytest.mark.parametrize("name", list(CASES))
def test_short_q_matches_reference_and_3d(name, use_sinks, split, monkeypatch):
    rows = CASES[name]
    b = _batch(rows)
    sinks = _sinks() if use_sinks else None
    _force_split(monkeypatch, split)
    calls = []
    for fn in (
        "_unified_attention_short_q_triton",
        "_unified_attention_short_q_balanced_triton",
    ):
        orig = getattr(ua, fn)
        monkeypatch.setattr(
            ua,
            fn,
            lambda *a, _fn=fn, _orig=orig, **k: calls.append(_fn) or _orig(*a, **k),
        )
    out = _unified_attention(b, sinks)
    assert calls, "the batch did not take the short-query path"
    assert (split == "balanced") == (
        "_unified_attention_short_q_balanced_triton" in calls
    )
    ref = _torch_ref(rows, b, sinks)
    monkeypatch.setattr(ua, "use_short_q_kernel", lambda *a, **k: False)
    out_3d = _unified_attention(b, sinks)
    torch.cuda.synchronize()
    assert (out.float() - ref).abs().max().item() <= 3e-2
    assert _within_ulp(out, out_3d)


@pytest.mark.parametrize("split", list(SPLITS))
def test_short_q_padded_batch(split, monkeypatch):
    """CUDA-graph padding (seq_len 0 sequences, trailing token rows): the real
    rows match the 3D launch; the padded rows get what its reduce writes (the
    fixed split) or zeros (the equal-work split)."""
    _force_split(monkeypatch, split)
    rows = _ragged(29, hi=60000)
    b = _batch(rows, pad_seqs=3, pad_tokens=9)
    sinks = _sinks()
    out = _unified_attention(b, sinks)
    monkeypatch.setattr(ua, "use_short_q_kernel", lambda *a, **k: False)
    out_3d = _unified_attention(b, sinks)
    torch.cuda.synchronize()
    n = 3 * 29
    assert _within_ulp(out[:n], out_3d[:n])
    if split == "balanced":
        assert torch.equal(out[n:], torch.zeros_like(out[n:]))
    else:
        assert torch.equal(out[n:].isnan(), out_3d[n:].isnan())
        assert torch.equal(out[n:].nan_to_num(), out_3d[n:].nan_to_num())


@pytest.mark.parametrize("num_seqs", [7, 8])
def test_short_q_balanced_threshold(num_seqs, monkeypatch):
    """The equal-work split from _GFX942_SHORT_Q_BALANCED_MIN_SEQS sequences on."""
    calls = []
    orig = ua._unified_attention_short_q_balanced_triton
    monkeypatch.setattr(
        ua,
        "_unified_attention_short_q_balanced_triton",
        lambda *a, **k: calls.append(1) or orig(*a, **k),
    )
    b = _batch(_uniform(num_seqs, 3000))
    _unified_attention(b, _sinks())
    assert bool(calls) == (num_seqs >= ua._GFX942_SHORT_Q_BALANCED_MIN_SEQS)


@pytest.mark.parametrize("split", list(SPLITS))
def test_short_q_dominant_sink(split, monkeypatch):
    """A sink far above every score: counted once per row on both splits."""
    _force_split(monkeypatch, split)
    rows = _ragged(12, hi=40000)
    b = _batch(rows)
    sinks = torch.full((NUM_HEADS,), 12.0, device="cuda")
    out = _unified_attention(b, sinks)
    ref = _torch_ref(rows, b, sinks)
    torch.cuda.synchronize()
    assert (out.float() - ref).abs().max().item() <= 3e-2


@pytest.mark.parametrize("num_seqs", [1, 8, 35, 48, 64])
def test_short_q_graph_replay(num_seqs):
    """Captured once, replayed on other context lengths (uniform and ragged) and
    queries of the same shapes: identical to an eager launch."""
    sinks = _sinks()
    b = _batch(_uniform(num_seqs, 47600), seed=4)
    out = torch.empty_like(b["q"])
    one = torch.ones((), device="cuda")

    def run(o):
        ua.unified_attention(
            q=b["q"],
            k=b["k"],
            v=b["v"],
            out=o,
            cu_seqlens_q=b["cu_seqlens_q"],
            max_seqlen_q=3,
            seqused_k=b["seqused_k"],
            max_seqlen_k=b["max_seqlen_k"],
            softmax_scale=HEAD_SIZE**-0.5,
            causal=True,
            window_size=(-1, -1),
            block_table=b["block_table"],
            softcap=0,
            q_descale=None,
            k_descale=one,
            v_descale=one,
            sinks=sinks,
        )
        return o

    run(out)  # compile outside the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(out)
    ragged = torch.tensor(
        [c + 3 for _, c in _ragged(num_seqs, hi=47600, seed=num_seqs)],
        dtype=torch.int32,
        device="cuda",
    )
    for ctx in (47600, 20000, 64, 0, "ragged"):
        if ctx == "ragged":
            b["seqused_k"].copy_(ragged)
        else:
            b["seqused_k"].fill_(ctx + 3)
        b["q"].normal_()
        graph.replay()
        eager = run(torch.empty_like(out))
        torch.cuda.synchronize()
        assert torch.equal(out, eager), (num_seqs, ctx)


def test_short_q_gate():
    b = _batch(_uniform(3, 500))

    def params(**kw):
        p = {
            "q": b["q"],
            "k": b["k"],
            "v": b["v"],
            "out": b["q"],
            "cu_seqlens_q": b["cu_seqlens_q"],
            "seqused_k": b["seqused_k"],
            "block_table": b["block_table"],
            "softmax_scale": HEAD_SIZE**-0.5,
            "softcap": 0,
            "causal": True,
            "sliding_window": 0,
            "max_seqlen_q": 3,
            "max_seqlen_k": 503,
            "num_tokens": 9,
            "num_query_heads": NUM_HEADS,
            "num_kv_heads": NUM_KV_HEADS,
            "num_queries_per_kv": NUM_HEADS // NUM_KV_HEADS,
            "head_size": HEAD_SIZE,
            "head_size_v": HEAD_SIZE,
            "num_seqs": 3,
            "total_num_q_blocks": 7,
            "num_2d_prgms": 56,
            "num_blocks": b["k"].shape[0],
            "block_size": BLOCK_SIZE,
            "k_width": 8,
            "scale_k_width": 4,
            "block_scales_size": 16,
            "q_dtype": torch.bfloat16,
            "kv_cache_dtype": torch.bfloat16,
            "v_cache_dtype": torch.bfloat16,
            "all_decode": False,
            "spec_decode": True,
            "shuffled_kv_cache": False,
            "use_alibi_slopes": False,
            "use_qq_bias": False,
            "num_sms": 304,
            "target_num_prgms": 1216,
        }
        p.update(kw)
        return ua._UAParams(**{k: v for k, v in p.items() if k in ua._UAParams._fields})

    ok = ua.use_short_q_kernel
    assert ok(params()) and ok(params(max_seqlen_q=2)) and ok(params(max_seqlen_q=4))
    assert not ok(params(), backend="gluon")
    assert not ok(params(max_seqlen_q=1, all_decode=True))
    assert not ok(params(max_seqlen_q=5))
    assert not ok(params(num_queries_per_kv=16))  # 3 x 16 rows > 32
    assert not ok(params(sliding_window=128))
    assert not ok(params(kv_cache_dtype=torch.float8_e4m3fnuz))
    if "v_cache_dtype" in ua._UAParams._fields:
        assert not ok(params(v_cache_dtype=torch.float8_e4m3fnuz))
    assert not ok(params(softcap=30.0))
    assert not ok(params(use_alibi_slopes=True))
    assert not ok(params(output_scale=torch.ones(())))
    assert not ok(params(shuffled_kv_cache=True))
    assert not ok(params(head_size=128, head_size_v=128))
    assert not ok(params(block_size=16))
    assert not ok(params(skip_reduce=True))
