# The gfx942 prefill path of unified_attention (kernel_unified_attention_2d_gfx942):
# prefill batches against the 2D kernel they took before and an fp32 torch reference,
# on gpt-oss shapes (64/8 heads, head 64, sinks), BF16 KV on page 64 and FP8 x FP8 on
# page 128, across the 2D/3D gate, the launch-config switch, page and tile edges and
# mixed batches with decode and verify rows; the BF16 KV split (segment counts, sinks
# on and off, ragged batches), the fixed reference's online rerun, the single
# short BF16 chunk taken from the 3D kernel, and both BF16 P converts (rounded, and
# truncated with AITER_UA2D_GFX942_BF16_P_TRUNC) on 100-120k-token contexts; the
# INT8 Q.K^T of qk_int8 against the fp32 reference (sinks on and off, a per-channel K
# offset, the KV split) and its gate; the short-chunk launch configs (bit-identical
# to the configs they replace), the qk_int8 gate by rows x keys on both sides of its
# threshold, the K statistics against torch, and rows past a KV segment's causal
# horizon without sinks.
from types import SimpleNamespace

import pytest
import torch

import aiter.ops.triton.attention.unified_attention as ua
from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.device_info import get_num_sms
from aiter.ops.triton.utils.types import e4m3_dtype

NUM_HEADS, NUM_KV_HEADS, HEAD_SIZE = 64, 8, 64
# rows of each sequence checked against the fp32 reference (all rows against 2D)
REF_ROWS = 48
REF_TOL = 2e-3

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or arch_info.get_arch() != "gfx942",
    reason="the gfx942 prefill path is gfx942's",
)


def _batch(rows, dtype=torch.bfloat16, seed=0):
    """rows: (q_len, context before the query) per sequence; the KV layout
    [blocks, KV heads, page, 2 x head] viewed as (blocks, page, KV heads, head)."""
    block_size = 64 if dtype == torch.bfloat16 else 128
    g = torch.Generator(device="cuda").manual_seed(seed)
    q_lens = [q for q, _ in rows]
    kv_lens = [q + c for q, c in rows]
    num_blks = [max(1, (k + block_size - 1) // block_size) for k in kv_lens]
    total = sum(num_blks) + 8
    kv = torch.randn(
        total,
        NUM_KV_HEADS,
        block_size,
        2 * HEAD_SIZE,
        device="cuda",
        dtype=torch.bfloat16,
        generator=g,
    ).to(dtype)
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
    q = torch.randn(
        sum(q_lens),
        NUM_HEADS,
        HEAD_SIZE,
        device="cuda",
        dtype=torch.bfloat16,
        generator=g,
    ).to(dtype)
    return {
        "q": q,
        "k": k,
        "v": v,
        "cu_seqlens_q": cu_seqlens_q,
        "seqused_k": torch.tensor(kv_lens, dtype=torch.int32, device="cuda"),
        "block_table": block_table,
        "max_seqlen_q": max(q_lens),
        "max_seqlen_k": max(kv_lens),
        "block_size": block_size,
    }


def _sinks(seed=7):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(NUM_HEADS, device="cuda", dtype=torch.float32, generator=g)


def _scales(fp8, qs=1.0, ks=1.0, vs=1.0):
    def t(x):
        return torch.full((1,), x, device="cuda", dtype=torch.float32)

    return {"q_descale": t(qs) if fp8 else None, "k_descale": t(ks), "v_descale": t(vs)}


def _unified_attention(b, sinks, scales, **kw):
    out = torch.full(b["q"].shape, 7.0, device="cuda", dtype=torch.bfloat16)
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
        sinks=sinks,
        **scales,
        **kw,
    )
    return out


def _torch_ref_rows(rows, b, sinks, scales):
    """fp32 reference on the first and last REF_ROWS rows of each sequence
    (dequantized cache and query); NaN elsewhere."""
    out = torch.full(b["q"].shape, float("nan"), dtype=torch.float32, device="cuda")
    bs = b["block_size"]
    qs = scales["q_descale"].item() if scales["q_descale"] is not None else 1.0
    ks, vs = scales["k_descale"].item(), scales["v_descale"].item()
    G = NUM_HEADS // NUM_KV_HEADS
    start = 0
    for i, (q_len, ctx) in enumerate(rows):
        kv_len = q_len + ctx
        blocks = b["block_table"][i, : (kv_len + bs - 1) // bs].long()
        k = b["k"][blocks].reshape(-1, NUM_KV_HEADS, HEAD_SIZE)[:kv_len].float() * ks
        v = b["v"][blocks].reshape(-1, NUM_KV_HEADS, HEAD_SIZE)[:kv_len].float() * vs
        sel = sorted(
            set(range(min(REF_ROWS, q_len)))
            | set(range(max(0, q_len - REF_ROWS), q_len))
        )
        sel_t = torch.tensor(sel, device="cuda")
        qi = b["q"][start + sel_t].float().view(len(sel), NUM_KV_HEADS, G, HEAD_SIZE)
        s = torch.einsum("qcgd,kcd->cgqk", qi * qs, k).reshape(
            NUM_HEADS, len(sel), kv_len
        )
        s = s * HEAD_SIZE**-0.5
        allowed = torch.arange(kv_len, device="cuda")[None, :] <= (ctx + sel_t)[:, None]
        s = s.masked_fill(~allowed[None], float("-inf"))
        if sinks is not None:
            s = torch.cat([s, sinks[:, None, None].expand(NUM_HEADS, len(sel), 1)], -1)
        p = torch.softmax(s, -1)[..., :kv_len].view(NUM_KV_HEADS, G, len(sel), kv_len)
        out[start + sel_t] = torch.einsum("cgqk,kcd->qcgd", p, v).reshape(
            len(sel), NUM_HEADS, HEAD_SIZE
        )
        start += q_len
    return out


def _rms(x):
    return x.float().pow(2).mean().sqrt().item()


def _bf16_close(out, ref, tref, sel, rms_ratio=1.5):
    """BF16 against the online-softmax kernels: by the distance of both to the fp32
    reference, not element by element. The gfx942 loop takes P against a fixed
    reference and rounds it to BF16 (or truncates it, its mean bias taken back),
    where the online loop's top key has P = 1 exactly: rows concentrated on a few
    keys keep up to
    ~1.4x the 2D kernel's rms distance to the reference, at the level of the BF16
    output's own rounding."""
    rms, stock_rms = _rms((out.float() - tref)[sel]), _rms((ref.float() - tref)[sel])
    return rms <= rms_ratio * stock_rms, f"rms {rms:.3e} vs 2D {stock_rms:.3e}"


def _within_ulp(a, b, atol=REF_TOL):
    """|a - b| <= max(atol, one BF16 ULP of the larger magnitude)."""
    a, b = a.float(), b.float()
    mag = torch.maximum(a.abs(), b.abs()).clamp_min(2.0**-126)
    ulp = torch.exp2(torch.floor(torch.log2(mag)) - 7)
    return bool(((a - b).abs() <= torch.clamp(ulp, min=atol)).all())


# one sequence takes the 2D path from tokens // 2 + 1 > 4 x CUs / 8 KV heads on
# (BLOCK_Q 2 at 8 query heads per KV head): 304 tokens on a 304-CU MI300X
ONE_SEQ_2D = 4 * 304 // NUM_KV_HEADS * 2
CASES = {
    # gpt-oss-120b prefill chunks at 32 concurrent coding-agent conversations
    "16k chunk on 41k": [(16300, 24988)],
    "fresh 16k prompt": [(16273, 0)],
    "5.9k chunk on 71k": [(5886, 65020)],
    "2.1k chunk on 55k": [(2107, 53120)],
    "624 chunk on 71k": [(624, 70528)],
    # the 2D gate: one sequence of ONE_SEQ_2D tokens, contexts of 512 or less
    "2D gate: 304 tokens on 40k": [(ONE_SEQ_2D, 40000)],
    "max_seqlen_k <= 512: 300 tokens on 200": [(300, 200)],
    # the BF16 launch-config switch: (tokens // 32 + seqs) x 8 heads against CUs
    "1215 tokens (one program per CU)": [(1215, 30000)],
    "1216 tokens (more programs than CUs)": [(1216, 30000)],
    # the diagonal tile straddling pages, a partial last page
    "page edges": [(1000, c) for c in (63, 64, 65, 127, 128, 129)],
    # several sequences: short before long and the reverse, decode and verify rows
    # in the same launch
    "short then long": [(17, 30), (310, 5000), (4000, 20000)],
    "long then short": [(4000, 20000), (310, 5000), (2, 47000), (1, 3000)],
    "decodes and a chunk": [(1, 47000)] * 6 + [(3, 40000)] * 4 + [(2048, 10000)],
}
DTYPES = [torch.bfloat16, e4m3_dtype]


def _against_2d(rows, dtype, sinks, scales, monkeypatch, seed=0):
    b = _batch(rows, dtype, seed)
    calls = []
    run = ua._unified_attention_2d_gfx942
    monkeypatch.setattr(
        ua,
        "_unified_attention_2d_gfx942",
        lambda p, **kw: calls.append(1) or run(p, **kw),
    )
    out = _unified_attention(b, sinks, scales)
    assert calls, "the call did not take the gfx942 2D path"
    monkeypatch.setattr(ua, "use_2d_gfx942_kernel", lambda p, backend="triton": False)
    if dtype != torch.bfloat16:
        # FP8 P is rounded against the running row max, so FP8 outputs depend on the
        # key tile: the 2D kernel runs at the same 128-key tile as the gfx942 path
        config = ua.get_unified_attention_config

        def config_128(name, params, **kw):
            cfg = config(name, params, **kw)
            return {**cfg, "TILE_SIZE": 128} if name == "attn_2d" else cfg

        monkeypatch.setattr(ua, "get_unified_attention_config", config_128)
    ref = _unified_attention(b, sinks, scales)
    tref = _torch_ref_rows(rows, b, sinks, scales)
    torch.cuda.synchronize()
    sel = ~tref.isnan()
    diff = (out.float() - ref.float()).abs().max().item()
    out_ref = (out.float() - tref)[sel].abs().max().item()
    stock_ref = (ref.float() - tref)[sel].abs().max().item()
    if dtype == torch.bfloat16:
        ok, msg = _bf16_close(out, ref, tref, sel)
        assert ok, msg
    else:
        assert _within_ulp(out, ref), f"max|gfx942 - 2D| {diff:.3e}"
    # as close to the fp32 reference as the 2D kernel
    assert out_ref <= max(REF_TOL, 1.5 * stock_ref), f"max|gfx942 - ref| {out_ref:.3e}"


@pytest.mark.parametrize("dtype", DTYPES, ids=["bf16", "fp8"])
@pytest.mark.parametrize("name", list(CASES))
def test_matches_2d_and_reference(name, dtype, monkeypatch):
    fp8 = dtype != torch.bfloat16
    # FP8: non-unit scales, as a calibrated cache passes them
    scales = _scales(fp8, 0.75, 1.25, 0.5) if fp8 else _scales(fp8)
    _against_2d(CASES[name], dtype, _sinks(), scales, monkeypatch)


@pytest.mark.parametrize("dtype", DTYPES, ids=["bf16", "fp8"])
def test_no_sinks(dtype, monkeypatch):
    rows = [(2048, 30000), (500, 0)]
    _against_2d(rows, dtype, None, _scales(dtype != torch.bfloat16), monkeypatch, 3)


def _params(rows, dtype=torch.bfloat16, b=None, **kw):
    b = _batch(rows, dtype) if b is None else b
    p = ua._UAParams(
        q=b["q"],
        k=b["k"],
        v=b["v"],
        out=torch.empty_like(b["q"], dtype=torch.bfloat16),
        cu_seqlens_q=b["cu_seqlens_q"],
        seqused_k=b["seqused_k"],
        block_table=b["block_table"],
        softmax_scale=HEAD_SIZE**-0.5,
        softcap=0,
        causal=True,
        sliding_window=0,
        max_seqlen_q=b["max_seqlen_q"],
        max_seqlen_k=b["max_seqlen_k"],
        num_tokens=b["q"].shape[0],
        num_query_heads=NUM_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        num_queries_per_kv=NUM_HEADS // NUM_KV_HEADS,
        head_size=HEAD_SIZE,
        head_size_v=HEAD_SIZE,
        num_seqs=b["block_table"].shape[0],
        total_num_q_blocks=0,
        num_2d_prgms=0,
        num_blocks=b["k"].shape[0],
        block_size=b["block_size"],
        k_width=0,
        scale_k_width=0,
        block_scales_size=0,
        q_dtype=dtype,
        kv_cache_dtype=dtype,
        v_cache_dtype=dtype,
        all_decode=b["max_seqlen_q"] == 1,
        spec_decode=False,
        shuffled_kv_cache=False,
        use_alibi_slopes=False,
        use_qq_bias=False,
        num_sms=304,
        target_num_prgms=4 * 304,
    )
    return p._replace(**kw)


def test_gate():
    rows = [(2048, 4000)]
    assert ua.use_2d_gfx942_kernel(_params(rows))
    assert ua.use_2d_gfx942_kernel(_params(rows, e4m3_dtype))
    assert not ua.use_2d_gfx942_kernel(_params(rows), backend="gluon")
    assert not ua.use_2d_gfx942_kernel(_params([(1, 4000)] * 3))  # decode
    assert not ua.use_2d_gfx942_kernel(_params(rows, sliding_window=128))
    assert not ua.use_2d_gfx942_kernel(_params(rows, softcap=30.0))
    assert not ua.use_2d_gfx942_kernel(_params(rows, use_alibi_slopes=True))
    assert not ua.use_2d_gfx942_kernel(_params(rows, use_qq_bias=True))
    assert not ua.use_2d_gfx942_kernel(_params(rows, output_scale=torch.ones(())))
    assert not ua.use_2d_gfx942_kernel(_params(rows, shuffled_kv_cache=True))
    assert not ua.use_2d_gfx942_kernel(_params(rows, head_size=128))
    assert not ua.use_2d_gfx942_kernel(_params(rows, num_queries_per_kv=32))
    # BF16 query on an FP8 cache; FP8 on page 64; BF16 on page 128
    assert not ua.use_2d_gfx942_kernel(_params(rows, kv_cache_dtype=e4m3_dtype))
    assert not ua.use_2d_gfx942_kernel(_params(rows, e4m3_dtype, block_size=64))
    assert not ua.use_2d_gfx942_kernel(_params(rows, block_size=128))
    assert not ua.use_2d_gfx942_kernel(_params(rows, v_cache_dtype=e4m3_dtype))


def test_launch_config():
    cfg = ua._gfx942_2d_launch_config
    sched = ua._gfx942_hip_fn_attrs("amdgpu-sched-strategy=iterative-ilp")
    one_per_cu = {
        "BLOCK_M": 256,
        "TILE_SIZE": 128,
        "num_warps": 8,
        "num_stages": 2,
        "waves_per_eu": 0,
        **sched,
    }
    more = {
        "BLOCK_M": 256,
        "TILE_SIZE": 64,
        "num_warps": 4,
        "num_stages": 1,
        "waves_per_eu": 2,
        "kpack": 2,
        **sched,
    }
    assert cfg(_params([(1215, 30000)])) == one_per_cu
    assert cfg(_params([(1216, 30000)])) == more
    assert cfg(_params([(300, 30000)], e4m3_dtype))["BLOCK_M"] == 128


def test_dispatch(monkeypatch):
    """2D calls take the gfx942 kernel, and so does a single BF16 chunk of 64 tokens
    or more that the gate sends to 3D; shorter or several short chunks, FP8 short
    chunks and decode stay with the 3D kernel."""
    calls = []
    monkeypatch.setattr(
        ua, "_unified_attention_2d_gfx942", lambda p, **kw: calls.append(p.num_tokens)
    )
    sinks, scales = _sinks(), _scales(False)
    _unified_attention(_batch([(2048, 4000)]), sinks, scales)
    _unified_attention(_batch([(100, 4000)]), sinks, scales)  # short chunk
    assert calls == [2048, 100]
    _unified_attention(_batch([(63, 4000)]), sinks, scales)  # 3D: under 64 tokens
    _unified_attention(_batch([(100, 4000)] * 2), sinks, scales)  # 3D: two chunks
    fp8 = _batch([(100, 4000)], e4m3_dtype)
    _unified_attention(fp8, sinks, _scales(True))  # 3D: FP8
    _unified_attention(_batch([(1, 4000)] * 3), sinks, scales)  # decode
    assert calls == [2048, 100]


def test_short_chunk_gate():
    one = [(100, 4000)]
    assert ua.use_2d_gfx942_short_chunk(_params(one))
    assert ua.use_2d_gfx942_short_chunk(_params([(64, 4000)]))
    assert not ua.use_2d_gfx942_short_chunk(_params([(63, 4000)]))
    assert not ua.use_2d_gfx942_short_chunk(_params(one * 2))
    assert not ua.use_2d_gfx942_short_chunk(_params(one, e4m3_dtype))
    assert not ua.use_2d_gfx942_short_chunk(_params(one, sliding_window=128))
    assert not ua.use_2d_gfx942_short_chunk(_params(one), backend="gluon")


def test_segments():
    """Whole launches at 0.8 of a wave or more; short chunks on long contexts split
    (one wave where they can, else at most 4 segments); short contexts do not."""

    def segs(num_tokens, max_seqlen_k):
        programs = (num_tokens // 32 + 1) * NUM_KV_HEADS
        tile = 128 if programs <= 304 else 64  # _gfx942_2d_launch_config's BF16 tiles
        return ua._gfx942_2d_segments(programs, 304, -(-max_seqlen_k // tile))

    tokens = (64, 128, 274, 300, 369, 580, 625, 771, 948, 1194, 1630, 2390, 2854)
    assert {t: segs(t, 50000) for t in (*tokens, 4159, 16384)} == {
        64: 8,
        128: 7,
        274: 4,
        300: 3,
        369: 3,
        580: 2,
        625: 3,
        771: 3,
        948: 1,
        1194: 1,
        1630: 2,
        2390: 1,
        2854: 2,
        4159: 1,
        16384: 1,
    }
    assert segs(369, 2000) == 1  # under 16 tiles per segment


def _run_gfx942(b, sinks, scales, num_segments, **kw):
    out = torch.full(b["q"].shape, 7.0, device="cuda", dtype=torch.bfloat16)
    p = _params(None, b=b, out=out, sinks=sinks, num_sms=get_num_sms(), **scales)
    ua._unified_attention_2d_gfx942(p, num_segments, **kw)
    return out


SPLIT_CASES = {
    "300 on 50k": [(300, 50000)],
    "1194 on 98k": [(1194, 98000)],
    "ragged": [(700, 40000), (310, 5000), (2, 47000), (1, 3000)],
    "page edges": [(200, c) for c in (2047, 2048, 2049, 4095, 4096, 4097)],
}


@pytest.mark.parametrize("use_sinks", [True, False], ids=["sinks", "no sinks"])
@pytest.mark.parametrize("name", list(SPLIT_CASES))
def test_kv_split(name, use_sinks, monkeypatch):
    """The BF16 KV split at 2-8 segments against the whole launch, the 2D kernel and
    the fp32 reference."""
    rows = SPLIT_CASES[name]
    b = _batch(rows)
    sinks = _sinks() if use_sinks else None
    scales = _scales(False)
    whole = _run_gfx942(b, sinks, scales, 1)
    monkeypatch.setattr(ua, "use_2d_gfx942_kernel", lambda p, backend="triton": False)
    monkeypatch.setattr(ua, "use_2d_kernel", lambda p, backend="triton": True)
    ref = _unified_attention(b, sinks, scales)
    tref = _torch_ref_rows(rows, b, sinks, scales)
    sel = ~tref.isnan()
    stock_ref = (ref.float() - tref)[sel].abs().max().item()
    for segs in (2, 3, 5, 8):
        out = _run_gfx942(b, sinks, scales, segs)
        torch.cuda.synchronize()
        assert not out.isnan().any(), segs
        assert _within_ulp(out, whole), segs
        ok, msg = _bf16_close(out, ref, tref, sel)
        assert ok, f"{segs} segments: {msg}"
        out_ref = (out.float() - tref)[sel].abs().max().item()
        assert out_ref <= max(REF_TOL, 1.5 * stock_ref), segs


def _spike_batch(rows, gap, seed=11):
    """BF16 batch with a few keys per KV head `gap` nats above the rest, away from
    the first tile and the last unmasked tile (the fixed reference's tiles): P
    against the reference reaches e^gap."""
    b = _batch(rows, seed=seed)
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randn(NUM_KV_HEADS, HEAD_SIZE, device="cuda", generator=g)
    w = w / w.norm(dim=-1, keepdim=True)
    G = NUM_HEADS // NUM_KV_HEADS
    q = 4.0 * w.repeat_interleave(G, 0)[None] + torch.randn(
        b["q"].shape, device="cuda", generator=g
    )
    b["q"] = q.to(torch.bfloat16)
    bs = b["block_size"]
    for i, (q_len, ctx) in enumerate(rows):
        blocks = b["block_table"][i, : (q_len + ctx + bs - 1) // bs].long()
        k = b["k"][blocks].reshape(-1, NUM_KV_HEADS, HEAD_SIZE).float()
        pos = torch.randint(ctx // 4, ctx // 2, (8,), device="cuda", generator=g)
        k[pos] = (2.0 * gap) * w + torch.randn(
            8, NUM_KV_HEADS, HEAD_SIZE, device="cuda", generator=g
        )
        b["k"][blocks] = k.view(len(blocks), bs, NUM_KV_HEADS, HEAD_SIZE).to(
            torch.bfloat16
        )
    return b


@pytest.mark.parametrize(
    "gap", [20.0, 60.0, 120.0], ids=["P 2^29", "P 2^87: rerun", "P 2^173: rerun"]
)
@pytest.mark.parametrize("segs", [1, 3])
def test_fixed_reference_spikes(gap, segs, monkeypatch):
    """Scores far above the fixed reference: exact while L stays under 2^64, the
    online rerun above it (also per KV segment)."""
    rows = [(1024, 40000)]
    b = _spike_batch(rows, gap)
    sinks, scales = _sinks(), _scales(False)
    out = _run_gfx942(b, sinks, scales, segs)
    monkeypatch.setattr(ua, "use_2d_gfx942_kernel", lambda p, backend="triton": False)
    ref = _unified_attention(b, sinks, scales)
    tref = _torch_ref_rows(rows, b, sinks, scales)
    torch.cuda.synchronize()
    sel = ~tref.isnan()
    assert not out.isnan().any()
    ok, msg = _bf16_close(out, ref, tref, sel)
    assert ok, msg
    stock_ref = (ref.float() - tref)[sel].abs().max().item()
    # a few keys dominate: their P is rounded where the online loop's is 1
    assert (out.float() - tref)[sel].abs().max().item() <= max(REF_TOL, 2 * stock_ref)


@pytest.mark.parametrize("rows", [[(64, 50000)], [(300, 97000)]], ids=str)
def test_short_chunk_matches_3d_and_reference(rows, monkeypatch):
    """A single short BF16 chunk: the gfx942 kernel with its KV split against the 3D
    kernel it took before and the fp32 reference."""
    b = _batch(rows)
    sinks, scales = _sinks(), _scales(False)
    calls = []
    run = ua._unified_attention_2d_gfx942
    monkeypatch.setattr(
        ua,
        "_unified_attention_2d_gfx942",
        lambda p, **kw: calls.append(1) or run(p, **kw),
    )
    out = _unified_attention(b, sinks, scales)
    assert calls, "the chunk did not take the gfx942 2D path"
    monkeypatch.setattr(
        ua, "use_2d_gfx942_short_chunk", lambda p, backend="triton": False
    )
    ref = _unified_attention(b, sinks, scales)
    tref = _torch_ref_rows(rows, b, sinks, scales)
    torch.cuda.synchronize()
    sel = ~tref.isnan()
    ok, msg = _bf16_close(out, ref, tref, sel)
    assert ok, msg
    stock_ref = (ref.float() - tref)[sel].abs().max().item()
    assert (out.float() - tref)[sel].abs().max().item() <= max(REF_TOL, 1.5 * stock_ref)


@pytest.mark.parametrize("p_trunc", [False, True], ids=["rounded", "truncated"])
@pytest.mark.parametrize(
    "rows", [[(1024, 119000)], [(16384, 100000)]], ids=["1k on 119k", "16k on 100k"]
)
def test_bf16_p_convert_long_context(rows, p_trunc, monkeypatch):
    """Both BF16 P converts at 100-120k-token contexts: as close to the fp32
    reference as the 2D kernel, and no row-wise scale bias (the mean over rows of
    <out - ref, ref> / <ref, ref>) beyond 1e-4."""
    monkeypatch.setattr(ua, "_GFX942_2D_BF16_P_TRUNC", p_trunc)
    b = _batch(rows, seed=5)
    sinks, scales = _sinks(), _scales(False)
    calls = []
    run = ua._unified_attention_2d_gfx942
    monkeypatch.setattr(
        ua,
        "_unified_attention_2d_gfx942",
        lambda p, **kw: calls.append(1) or run(p, **kw),
    )
    out = _unified_attention(b, sinks, scales)
    assert calls, "the call did not take the gfx942 2D path"
    monkeypatch.setattr(ua, "use_2d_gfx942_kernel", lambda p, backend="triton": False)
    ref = _unified_attention(b, sinks, scales)
    tref = _torch_ref_rows(rows, b, sinks, scales)
    torch.cuda.synchronize()
    sel = ~tref.isnan()
    ok, msg = _bf16_close(out, ref, tref, sel)
    assert ok, msg
    rsel = sel.all(-1)
    o, r = out.float()[rsel], tref[rsel]
    bias = (((o - r) * r).sum(-1) / r.pow(2).sum(-1)).mean().item()
    assert abs(bias) <= 1e-4, f"mean row scale error {bias:+.2e}"


QK_INT8_CASES = {
    "16k chunk on 41k": [(16300, 24988)],
    "fresh 16k prompt": [(16273, 0)],
    "5.9k chunk on 71k": [(5886, 65020)],
    "624 chunk on 71k": [(624, 70528)],
    "single 300 chunk on 97k": [(300, 97000)],
    "page and tile edges": [(1000, c) for c in (63, 64, 65, 127, 128, 129)],
    "mixed with decode and verify rows": [
        (4000, 20000),
        (310, 5000),
        (2, 47000),
        (1, 3000),
    ],
}
# relative rms distance to the fp32 reference on random data (MI300X: 0.013, BF16
# Q.K^T 0.0023)
QK_INT8_RMS = 0.025


@pytest.mark.parametrize("k_offset", [0.0, 3.0], ids=["k", "k + channel offset"])
@pytest.mark.parametrize("use_sinks", [True, False], ids=["sinks", "no sinks"])
@pytest.mark.parametrize("name", list(QK_INT8_CASES))
def test_qk_int8(name, use_sinks, k_offset):
    """qk_int8: Q.K^T on the INT8 MFMA, through unified_attention and at 1 and 3 KV
    segments, within QK_INT8_RMS of the fp32 reference; also with a per-channel K
    offset (a K projection with a bias), which the mean K taken out absorbs. The
    split's segments agree with the whole launch."""
    rows = QK_INT8_CASES[name]
    b = _batch(rows, seed=13)
    if k_offset:
        g = torch.Generator(device="cuda").manual_seed(17)
        off = k_offset * torch.randn(
            NUM_KV_HEADS, HEAD_SIZE, device="cuda", generator=g
        )
        b["k"] += off.to(torch.bfloat16)[None, None]
    sinks = _sinks() if use_sinks else None
    scales = _scales(False)
    tref = _torch_ref_rows(rows, b, sinks, scales)
    sel = ~tref.isnan()
    ref_rms = _rms(tref[sel])
    bf16_rel = (
        _rms((_unified_attention(b, sinks, scales).float() - tref)[sel]) / ref_rms
    )
    outs = {"dispatch": _unified_attention(b, sinks, scales, qk_int8=True)}
    for segs in (1, 3):
        outs[segs] = _run_gfx942(b, sinks, scales, segs, qk_int8=True)
    torch.cuda.synchronize()
    for key, out in outs.items():
        rel = _rms((out.float() - tref)[sel]) / ref_rms
        assert not out.isnan().any(), key
        assert rel <= QK_INT8_RMS, f"{key}: rel rms {rel:.4f} (BF16 {bf16_rel:.4f})"
    split_rel = _rms((outs[3].float() - outs[1].float())[sel]) / ref_rms
    assert split_rel <= 0.25 * QK_INT8_RMS, split_rel


def test_qk_int8_bf16_only():
    """qk_int8 changes nothing on an FP8 call (the INT8 path is BF16's), and
    unified_attention defaults to BF16 Q.K^T."""
    rows = [(2048, 4000)]
    b = _batch(rows, e4m3_dtype)
    sinks = _sinks()
    scales = _scales(True)
    fp8 = _unified_attention(b, sinks, scales)
    assert torch.equal(fp8, _unified_attention(b, sinks, scales, qk_int8=True))
    b = _batch(rows)
    scales = _scales(False)
    assert torch.equal(
        _unified_attention(b, sinks, scales), _run_gfx942(b, sinks, scales, None)
    )


def test_short_config():
    """Which launches take which short-chunk config: the 4-warp BF16 config only."""
    sc = ua._gfx942_2d_short_config

    def cfg(num_tokens, segs, qk_int8=False):
        config = ua._gfx942_2d_launch_config(_params([(num_tokens, 30000)]))
        return sc(config, num_tokens, segs, qk_int8)

    assert cfg(948, 1) == {} and cfg(948, 2, True) == {}  # 8 warps
    assert cfg(1630, 2) == {"num_stages": 2, "PAGE_ASM": True, "waves_per_eu": 1}
    assert cfg(4159, 1) == {"num_stages": 2, "PAGE_ASM": True}
    assert cfg(16300, 1) == {}
    assert cfg(1630, 2, True) == cfg(16300, 1, True)
    assert cfg(16300, 1, True) == {"num_stages": 2, "PAGE_ASM": True}
    assert cfg(1393, 4, True) == {}
    fp8 = ua._gfx942_2d_launch_config(_params([(4159, 30000)], e4m3_dtype))
    assert sc(fp8, 4159, 1, False) == {}


SHORT_CASES = {
    "8 warps (one wave)": [(948, 46388)],
    "4 warps, KV split": [(1630, 57118)],
    "4 warps, whole": [(4159, 38527)],
    "4 warps, whole, 16k": [(16300, 24988)],
    "short then long": [(17, 30), (310, 5000), (4000, 20000)],
    "page edges": [(1000, c) for c in (63, 64, 65, 127, 128, 129)],
}


@pytest.mark.parametrize("qk_int8", [False, True], ids=["bf16", "qk_int8"])
@pytest.mark.parametrize("name", list(SHORT_CASES))
def test_short_config_bit_identical(name, qk_int8, monkeypatch):
    """The short-chunk configs (two stages, the page id by a scalar load, one wave
    per EU in KV segments) change no bit of the output."""
    b = _batch(SHORT_CASES[name], seed=31)
    sinks, scales = _sinks(), _scales(False)
    on = _run_gfx942(b, sinks, scales, None, qk_int8=qk_int8)
    monkeypatch.setattr(ua, "_gfx942_2d_short_config", lambda *a: {})
    off = _run_gfx942(b, sinks, scales, None, qk_int8=qk_int8)
    torch.cuda.synchronize()
    assert torch.equal(on, off)


def _gate_rows(ctx):
    """The fewest query rows on ctx keys of context that qk_int8 takes."""
    q = 1
    while not ua._gfx942_2d_int8_pays(
        SimpleNamespace(num_tokens=q, num_seqs=1, max_seqlen_k=q + ctx)
    ):
        q += 1
    return q


def test_int8_pays():
    """rows x keys >= 140 x keys + 1.3M per sequence, with the call's longest
    sequence; per call, not per sequence."""

    def pays(num_tokens, num_seqs, max_seqlen_k):
        return ua._gfx942_2d_int8_pays(
            SimpleNamespace(
                num_tokens=num_tokens, num_seqs=num_seqs, max_seqlen_k=max_seqlen_k
            )
        )

    assert [_gate_rows(c) for c in (5000, 20000, 45000, 110000)] == [382, 205, 169, 152]
    assert pays(245, 1, 45245) and not pays(323, 1, 323)
    # two sequences: 2 x (140 x 30300 + 1.3M) = 11.08M against rows x 30300
    assert pays(400, 2, 30300) and not pays(360, 2, 30300)


@pytest.mark.parametrize(
    "rows,int8",
    [
        ([(_gate_rows(40000) - 1, 40000)], False),
        ([(_gate_rows(40000), 40000)], True),
        ([(_gate_rows(5000) - 1, 5000)], False),
        ([(_gate_rows(5000), 5000)], True),
        ([(60, 9000), (300, 30000)], False),
        ([(100, 9000), (300, 30000)], True),
    ],
    ids=[
        "cutoff-1 on 40k",
        "cutoff on 40k",
        "cutoff-1 on 5k",
        "cutoff on 5k",
        "two sequences, BF16",
        "two sequences, INT8",
    ],
)
def test_qk_int8_gate(rows, int8):
    """unified_attention with qk_int8: a call under the gate keeps BF16 Q.K^T (the
    BF16 output, bit for bit); at the gate it runs the INT8 path."""
    b = _batch(rows, seed=41)
    sinks, scales = _sinks(), _scales(False)
    out = _unified_attention(b, sinks, scales, qk_int8=True)
    bf16 = _unified_attention(b, sinks, scales)
    i8 = _run_gfx942(b, sinks, scales, None, qk_int8=True)
    torch.cuda.synchronize()
    assert torch.equal(out, i8 if int8 else bf16)
    assert not torch.equal(i8, bf16)


@pytest.mark.parametrize("tile", [64, 128])
@pytest.mark.parametrize(
    "rows",
    [[(16300, 24988)], [(17, 30), (310, 5000), (4000, 20000), (1, 3000)]],
    ids=["16k chunk on 41k", "ragged"],
)
def test_k_stats(rows, tile):
    """The qk_int8 K pass: the mean K and the per-channel scale sqrt(amax |k -
    mean|) per sequence and KV head against torch, with a per-channel K offset, and
    the INT8 K and its tile scales; keys past each sequence are not read."""
    b = _batch(rows, seed=19)
    g = torch.Generator(device="cuda").manual_seed(23)
    off = 3.0 * torch.randn(NUM_KV_HEADS, HEAD_SIZE, device="cuda", generator=g)
    b["k"] += off.to(torch.bfloat16)[None, None]
    k8, ks, mean, chan = ua._gfx942_2d_quantize_k(_params(None, b=b), tile)
    torch.cuda.synchronize()
    bs = b["block_size"]
    for i, n in enumerate(b["seqused_k"].tolist()):
        blocks = b["block_table"][i, : (n + bs - 1) // bs].long()
        K = b["k"][blocks].reshape(-1, NUM_KV_HEADS, HEAD_SIZE)[:n].float()
        rmean = K.mean(0)
        rchan = (
            torch.maximum(K.amax(0) - rmean, rmean - K.amin(0)).clamp(min=1e-6).sqrt()
        )
        torch.testing.assert_close(mean[:, i], rmean, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(chan[:, i], rchan, rtol=1e-5, atol=1e-6)
        x = (K - mean[:, i][None]) / chan[:, i][None]
        t = (n + tile - 1) // tile
        xs = torch.zeros(t * tile, NUM_KV_HEADS, HEAD_SIZE, device="cuda")
        xs[:n] = x
        sc = xs.view(t, tile, NUM_KV_HEADS, HEAD_SIZE).abs().amax(dim=(1, 3)) / 127
        torch.testing.assert_close(ks[:, i, :t], sc.T, rtol=1e-5, atol=0)
        q8 = torch.round(
            xs.view(t, tile, NUM_KV_HEADS, HEAD_SIZE) / sc[:, None, :, None]
        )
        q8 = q8.clamp(-127, 127).view(-1, NUM_KV_HEADS, HEAD_SIZE)[:n]
        d = (k8[:, i, :n].float() - q8.permute(1, 0, 2)).abs()
        assert d.max() <= 1 and (d > 0).float().mean() < 1e-4, i


def _horizon_batch(rows, logit=-128.0, seed=37):
    """Every score at logit: K one vector per KV head, Q its negative multiple."""
    b = _batch(rows, seed=seed)
    g = torch.Generator(device="cuda").manual_seed(seed)
    kv = torch.nn.functional.normalize(
        torch.randn(NUM_KV_HEADS, HEAD_SIZE, device="cuda", generator=g), dim=-1
    )
    b["k"][:] = (4.0 * kv).to(torch.bfloat16)[None, None]
    kf = b["k"][0, 0].float()
    qv = kf * (logit / (HEAD_SIZE**-0.5 * kf.pow(2).sum(-1, keepdim=True)))
    b["q"][:] = qv.repeat_interleave(NUM_HEADS // NUM_KV_HEADS, 0).to(torch.bfloat16)[
        None
    ]
    return b


@pytest.mark.parametrize("qk_int8", [False, True], ids=["bf16", "qk_int8"])
@pytest.mark.parametrize("use_sinks", [True, False], ids=["sinks", "no sinks"])
def test_kv_split_rows_past_segment(use_sinks, qk_int8):
    """A KV segment that starts inside a query block's keys: the block's first rows
    see none of it. With every logit at -128 and no sinks, the segment stores
    reference -inf for those rows, so the combine does not take 0 as their max and
    underflow their real segments to 0 / 0."""
    rows = [(4096, 16)]  # two segments of 32 tiles: 2048 lies inside a query block
    b = _horizon_batch(rows)
    sinks, scales = (_sinks() if use_sinks else None), _scales(False)
    tref = _torch_ref_rows(rows, b, sinks, scales)
    sel = ~tref.isnan()
    out = _run_gfx942(b, sinks, scales, 2, qk_int8=qk_int8)
    whole = _run_gfx942(b, sinks, scales, 1, qk_int8=qk_int8)
    torch.cuda.synchronize()
    assert not out.isnan().any()
    assert (out.float() - tref)[sel].abs().max().item() <= REF_TOL
    assert _within_ulp(out, whole)
