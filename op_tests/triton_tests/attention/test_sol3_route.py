"""
Sol^3 routing (sol3_prepare): agreement with an independent PyTorch reference, consistency of
the kernel inputs it builds, the token capacity fallback, and torch.compile traceability.
The ASM kernel is not involved.
"""

import math

import pytest
import torch
import torch._dynamo

from aiter.ops.triton.attention.sol3_route import SOL3_TS_KV, SOL3_TS_QO, sol3_prepare

LOG2E = 1.4426950408889634
SHAPES = [
    (1, 1024, 1024, 2, 2),
    (2, 1000, 1000, 4, 2),
    (1, 512, 2048, 2, 1),
    (1, 300, 4133, 8, 1),
    # More KV blocks than one finalize split covers.
    (1, 512, 20000, 2, 1),
]
# The BF16 row pools 64-key blocks, the MXFP6 row 128-key ones.
BLOCK_NS = [SOL3_TS_KV, 128]


@pytest.fixture(autouse=True)
def reset_dynamo():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


def _operands(batch, seqlen_q, seqlen_k, nhead_q, nhead_kv, d=128, seed=0):
    """BF16 BSHD Q/K/V whose scores follow a smooth position term, so routing has structure."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    n = max(seqlen_q, seqlen_k)
    walk = torch.randn(
        batch, n, nhead_kv, d, generator=g, dtype=torch.float32, device="cuda"
    )
    traj = walk.cumsum(dim=1)
    traj = traj / traj.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    gqa = nhead_q // nhead_kv
    q = 2.0 * traj[:, :seqlen_q].repeat_interleave(gqa, dim=2) + torch.randn(
        batch, seqlen_q, nhead_q, d, generator=g, dtype=torch.float32, device="cuda"
    )
    k = 3.0 * traj[:, :seqlen_k] + torch.randn(
        batch, seqlen_k, nhead_kv, d, generator=g, dtype=torch.float32, device="cuda"
    )
    v = torch.randn(
        batch, seqlen_k, nhead_kv, d, generator=g, dtype=torch.float32, device="cuda"
    )
    return q.bfloat16(), k.bfloat16(), v.bfloat16()


def _blocks(x, block):
    """(seqlen, d) fp32 -> zero-padded (num_blocks, block, d), real lengths, validity mask."""
    s, d = x.shape
    nb = math.ceil(s / block)
    xp = torch.nn.functional.pad(x.float(), (0, 0, 0, nb * block - s)).view(
        nb, block, d
    )
    n = (s - torch.arange(nb, device=x.device) * block).clamp(max=block).float()
    valid = (torch.arange(nb * block, device=x.device) < s).view(nb, block, 1)
    return xp, n, valid


def _reference_blocks(q, k, v, beta1, beta2, scale, BM, BN):
    """Full and Mixed (num_q_tiles, num_kv_blocks) for one query head and its KV head."""
    s2 = scale * LOG2E
    qb, nq, _ = _blocks(q, BM)
    kb, n, valid = _blocks(k, BN)
    vb, _, _ = _blocks(v, BN)
    qm = qb.sum(1) / nq[:, None]
    kc = kb.sum(1) / n[:, None]
    vm = vb.sum(1) / n[:, None]
    kvar = (((kb - kc[:, None]) ** 2) * valid).sum(1) / n[:, None]
    vstd = ((((vb - vm[:, None]) ** 2) * valid).sum((1, 2)) / (n * q.shape[1])).sqrt()
    proxy = s2 * (qm @ kc.T)
    mu = s2 * (qm @ kc.mean(0))
    sigma = torch.sqrt(s2 * s2 * ((qm * qm) @ kc.var(0, unbiased=False)) + 1e-6)
    i = torch.arange(qm.shape[0], device=q.device)[:, None]
    j = torch.arange(kc.shape[0], device=q.device)[None, :]
    band = ((j + 1) * BN > i * BM - BN) & (j * BN < (i + 1) * BM + BN)
    full = (proxy > (mu + beta1 * sigma)[:, None]) | band
    risk = (
        proxy
        + torch.log2(n * vstd.clamp_min(1e-6))[None, :]
        + 0.5 * scale * scale * LOG2E * ((qm * qm) @ kvar.T)
    )
    th = risk.mean(1)
    if beta2:
        th = th + beta2 * torch.sqrt(risk.var(1, unbiased=False) + 1e-6)
    return full, ~full & (risk >= th[:, None]), qm


def _reference_tokens(qm, k, mixed, beta3, scale, BN):
    """
    Selected keys (num_q_tiles, seqlen_k) inside the given Mixed blocks, against the cut from
    block statistics: exact block mean scores, and per-channel block variances scaled by the
    covariance ratio sampled over every 16th whole block, or at least 32 of them.
    """
    s2 = scale * LOG2E
    kb, n, valid = _blocks(k, BN)
    kc = kb.sum(1) / n[:, None]
    kvar = (((kb - kc[:, None]) ** 2) * valid).sum(1) / n[:, None]
    qb = qm.bfloat16().float()
    whole = k.shape[0] // BN
    sampled = torch.arange(0, whole, min(16, max(1, whole // 32)), device=k.device)
    centered = (kb[sampled] - kc[sampled, None]).bfloat16().float().flatten(0, 1)
    num = ((qb @ centered.T) ** 2).sum(1)
    den = BN * ((qm * qm) @ kvar[sampled].sum(0))
    ratio = torch.where(den > 0, num / den, 1.0)
    proxy = s2 * (qm @ kc.T)
    var_j = s2 * s2 * ratio[:, None] * ((qm * qm) @ kvar.T)
    w = mixed * n[None, :]
    cnt = w.sum(1)
    mean = (w * proxy).sum(1) / cnt.clamp_min(1)
    ex2 = (w * ((proxy - mean[:, None]) ** 2 + var_j)).sum(1) / cnt.clamp_min(1)
    cut = torch.where(cnt > 0, mean + beta3 * torch.sqrt(ex2 + 1e-6), math.inf)
    score = s2 * (qb @ k.float().T)
    elig = mixed[:, torch.arange(k.shape[0], device=k.device) // BN]
    return elig & (score > cut[:, None])


def _exact_tokens(qm, k, mixed, beta3, scale, BN):
    """Selected keys against the cut from the moments of every eligible key's score."""
    score = scale * LOG2E * (qm.bfloat16().float() @ k.float().T)
    elig = mixed[:, torch.arange(k.shape[0], device=k.device) // BN]
    cnt = elig.sum(1).float()
    mean = torch.where(elig, score, 0.0).sum(1) / cnt.clamp_min(1)
    var = torch.where(elig, (score - mean[:, None]) ** 2, 0.0).sum(1) / cnt.clamp_min(1)
    cut = torch.where(cnt > 0, mean + beta3 * torch.sqrt(var + 1e-6), math.inf)
    return elig & (score > cut[:, None])


def _selected(plan, seqlen_k):
    """The token table back as a bool (num_work_items, seqlen_k) mask."""
    items = plan["token_start"].numel()
    out = torch.zeros(items, seqlen_k, dtype=torch.bool, device="cuda")
    start, count = plan["token_start"].tolist(), plan["token_count"].tolist()
    ids = plan["token_ids"]
    for w in range(items):
        if count[w]:
            out[w, ids[start[w] : start[w] + count[w]].long()] = True
    return out


def _per_head(q, k, v):
    gqa = q.shape[2] // k.shape[2]
    for b in range(q.shape[0]):
        for h in range(q.shape[2]):
            yield b, h, q[b, :, h], k[b, :, h // gqa], v[b, :, h // gqa]


@pytest.mark.parametrize("block_n", BLOCK_NS)
@pytest.mark.parametrize("batch,seqlen_q,seqlen_k,nhead_q,nhead_kv", SHAPES)
def test_block_routing_matches_reference(
    batch, seqlen_q, seqlen_k, nhead_q, nhead_kv, block_n
):
    q, k, v = _operands(batch, seqlen_q, seqlen_k, nhead_q, nhead_kv)
    plan = sol3_prepare(q, k, v, beta2=0.25, BLOCK_N=block_n, token_capacity=q.numel())
    scale = q.shape[-1] ** -0.5
    flips = total = 0
    for b, h, qh, kh, vh in _per_head(q, k, v):
        full, mixed, _ = _reference_blocks(
            qh, kh, vh, 1.9, 0.25, scale, SOL3_TS_QO, block_n
        )
        flips += (full != plan["full_mask"][b, h]).sum().item()
        flips += (mixed != plan["mixed_mask"][b, h]).sum().item()
        total += full.numel()
    assert flips <= 1e-3 * total, f"{flips} of {total} block decisions differ"
    assert plan["full_mask"].any() and plan["mixed_mask"].any()
    assert (~plan["full_mask"] & ~plan["mixed_mask"]).any(), "no Pure block"


@pytest.mark.parametrize("block_n", BLOCK_NS)
@pytest.mark.parametrize("batch,seqlen_q,seqlen_k,nhead_q,nhead_kv", SHAPES)
def test_token_selection_matches_reference(
    batch, seqlen_q, seqlen_k, nhead_q, nhead_kv, block_n
):
    q, k, v = _operands(batch, seqlen_q, seqlen_k, nhead_q, nhead_kv, seed=1)
    plan = sol3_prepare(q, k, v, BLOCK_N=block_n, token_capacity=q.numel())
    assert plan["token_overflow"].item() == 0
    selected = _selected(plan, seqlen_k)
    nq = plan["num_q_tiles"]
    scale = q.shape[-1] ** -0.5
    flips = eligible = 0
    for b, h, qh, kh, vh in _per_head(q, k, v):
        _, _, qm = _reference_blocks(qh, kh, vh, 1.9, 0.0, scale, SOL3_TS_QO, block_n)
        mixed = plan["mixed_mask"][b, h]
        ref = _reference_tokens(qm, kh, mixed, 1.125, scale, block_n)
        w = (b * q.shape[2] + h) * nq
        flips += (ref != selected[w : w + nq]).sum().item()
        eligible += mixed.sum().item() * block_n
    assert selected.any()
    assert flips <= 1e-4 * eligible, f"{flips} of {eligible} eligible keys differ"


@pytest.mark.parametrize("block_n", BLOCK_NS)
@pytest.mark.parametrize("batch,seqlen_q,seqlen_k,nhead_q,nhead_kv", SHAPES)
def test_token_cut_tracks_exact_moments(
    batch, seqlen_q, seqlen_k, nhead_q, nhead_kv, block_n
):
    """The cut from block statistics selects close to the cut from every key's score."""
    q, k, v = _operands(batch, seqlen_q, seqlen_k, nhead_q, nhead_kv, seed=1)
    plan = sol3_prepare(q, k, v, BLOCK_N=block_n, token_capacity=q.numel())
    selected = _selected(plan, seqlen_k)
    nq = plan["num_q_tiles"]
    scale = q.shape[-1] ** -0.5
    flips = chosen = 0
    for b, h, qh, kh, vh in _per_head(q, k, v):
        _, _, qm = _reference_blocks(qh, kh, vh, 1.9, 0.0, scale, SOL3_TS_QO, block_n)
        exact = _exact_tokens(qm, kh, plan["mixed_mask"][b, h], 1.125, scale, block_n)
        w = (b * q.shape[2] + h) * nq
        flips += (exact != selected[w : w + nq]).sum().item()
        chosen += exact.sum().item()
    assert (
        flips <= 0.1 * chosen
    ), f"{flips} flips against {chosen} exactly selected keys"


@pytest.mark.parametrize("block_n", BLOCK_NS)
@pytest.mark.parametrize("batch,seqlen_q,seqlen_k,nhead_q,nhead_kv", SHAPES)
def test_kernel_inputs_agree(batch, seqlen_q, seqlen_k, nhead_q, nhead_kv, block_n):
    q, k, v = _operands(batch, seqlen_q, seqlen_k, nhead_q, nhead_kv, seed=2)
    plan = sol3_prepare(q, k, v, BLOCK_N=block_n)
    nk = plan["num_kv_blocks"]
    full = plan["full_mask"].reshape(-1, nk)
    mixed = plan["mixed_mask"].reshape(-1, nk)
    selected = _selected(plan, seqlen_k)

    starts, counts = plan["lut_start"].tolist(), plan["lut_count"].tolist()
    idx = plan["kv_block_indices"]
    for w in range(full.shape[0]):
        row = idx[starts[w] : starts[w] + counts[w]]
        assert torch.equal(row, torch.nonzero(full[w]).flatten().int()), w

    counts = plan["token_count"]
    assert torch.equal(plan["token_start"], (torch.cumsum(counts, 0) - counts).int())
    assert selected.sum(1).int().equal(counts)
    tok_block = torch.arange(seqlen_k, device="cuda") // block_n
    assert not (selected & ~mixed[:, tok_block]).any(), "a key outside a Mixed block"

    pad = nk * block_n - seqlen_k
    per_block = (
        torch.nn.functional.pad(selected, (0, pad)).view(-1, nk, block_n).sum(-1)
    )
    block_len = (seqlen_k - torch.arange(nk, device="cuda") * block_n).clamp(
        max=block_n
    )
    remaining = plan["block_remaining"]
    assert remaining.shape[1] == plan["remaining_Ds"]
    assert plan["remaining_Ds"] % block_n == 0
    assert torch.equal(
        remaining[:, :nk].long(), torch.where(full, 0, block_len - per_block)
    )
    assert not remaining[:, nk:].any()
    assert plan["mean_k"].dtype == torch.bfloat16 and plan["mean_k"].is_contiguous()
    assert plan["mean_k"].shape == (batch, nk, nhead_kv, q.shape[-1])


def test_pooled_kv_matches_block_means():
    q, k, v = _operands(1, 512, 1000, 2, 1)
    plan = sol3_prepare(q, k, v)
    for x, pooled in ((k, plan["mean_k"]), (v, plan["mean_v"])):
        xb, n, _ = _blocks(x[0, :, 0], SOL3_TS_KV)
        ref = (xb.sum(1) / n[:, None]).bfloat16()
        torch.testing.assert_close(pooled[0, :, 0], ref, atol=0, rtol=1e-2)


@pytest.mark.parametrize("block_n", BLOCK_NS)
def test_v_absmax_is_the_block_channel_max_and_changes_nothing_else(block_n):
    q, k, v = _operands(2, 300, 4133, 4, 2)
    plain = sol3_prepare(q, k, v, BLOCK_N=block_n)
    plan = sol3_prepare(q, k, v, BLOCK_N=block_n, v_absmax=True)
    assert plain["v_absmax"] is None

    # The two overallocated tables are only meaningful inside their spans.
    def used(p, name):
        if name == "token_ids":
            return p[name][: int(p["token_count"].sum())]
        spans = zip(p["lut_start"].tolist(), p["lut_count"].tolist())
        return torch.cat([p[name][s : s + n] for s, n in spans])

    for name, value in plain.items():
        if isinstance(value, torch.Tensor):
            if name in ("token_ids", "kv_block_indices"):
                assert torch.equal(used(plan, name), used(plain, name)), name
            else:
                assert torch.equal(plan[name], value), name
    for b in range(v.shape[0]):
        for h in range(v.shape[2]):
            xb, _, _ = _blocks(v[b, :, h].abs(), block_n)
            assert torch.equal(plan["v_absmax"][b * v.shape[2] + h], xb.amax(1))


def test_force_block_mask_is_full():
    q, k, v = _operands(1, 1024, 1024, 2, 1)
    base = sol3_prepare(q, k, v)
    forced = torch.zeros_like(base["full_mask"][:1, :1])
    forced[..., -1] = True
    plan = sol3_prepare(q, k, v, force_block_mask=forced)
    assert torch.equal(plan["full_mask"], base["full_mask"] | forced)
    assert not (plan["mixed_mask"] & forced).any()


@pytest.mark.parametrize("seqlen_k", [2048, 20000])
def test_capacity_overflow_promotes_to_full(seqlen_k):
    q, k, v = _operands(1, 2048, seqlen_k, 4, 2, seed=3)
    ample = sol3_prepare(q, k, v, token_capacity=q.numel())
    total = ample["token_count"].sum().item()
    assert total > 0
    plan = sol3_prepare(q, k, v, token_capacity=total // 2)
    assert plan["token_overflow"].item() > 0
    fits = torch.cumsum(ample["token_count"].long(), 0) <= total // 2
    assert torch.equal(plan["token_count"], torch.where(fits, ample["token_count"], 0))
    nk = plan["num_kv_blocks"]
    full, mixed = ample["full_mask"].reshape(-1, nk), ample["mixed_mask"].reshape(
        -1, nk
    )
    selected = _selected(ample, k.shape[1])
    pad = nk * SOL3_TS_KV - k.shape[1]
    hit = torch.nn.functional.pad(selected, (0, pad)).view(-1, nk, SOL3_TS_KV).any(-1)
    expected = full | (mixed & hit & ~fits[:, None])
    assert torch.equal(plan["full_mask"].reshape(-1, nk), expected)
    assert torch.equal(_selected(plan, k.shape[1]), selected & fits[:, None])
    spans = zip(plan["lut_start"].tolist(), plan["lut_count"].tolist())
    for w, (s, n) in enumerate(spans):
        row = plan["kv_block_indices"][s : s + n]
        assert torch.equal(row, torch.nonzero(expected[w]).flatten().int()), w


@pytest.mark.parametrize("batch,seqlen_q,seqlen_k,nhead_q,nhead_kv", SHAPES[:2])
def test_shapes_do_not_depend_on_values(batch, seqlen_q, seqlen_k, nhead_q, nhead_kv):
    q, k, v = _operands(batch, seqlen_q, seqlen_k, nhead_q, nhead_kv)
    a = sol3_prepare(q, k, v)
    b = sol3_prepare(q * 0, k * 0, v * 0)
    for name, value in a.items():
        if isinstance(value, torch.Tensor):
            assert value.shape == b[name].shape, name
        else:
            assert value == b[name], name


def test_compiles_fullgraph_and_matches_eager():
    q, k, v = _operands(2, 1000, 1000, 4, 2)
    eager = sol3_prepare(q, k, v)
    compiled = torch.compile(sol3_prepare, fullgraph=True, dynamic=False)(q, k, v)
    sel_e, sel_c = _selected(eager, 1000), _selected(compiled, 1000)
    assert torch.equal(sel_e, sel_c)
    for name, value in eager.items():
        if name in ("token_ids", "kv_block_indices"):
            continue
        if isinstance(value, torch.Tensor):
            assert torch.equal(compiled[name], value), name
        else:
            assert compiled[name] == value, name


def test_compiled_routing_is_one_opaque_op():
    # Inductor would recompile the routing kernels without their AMD buffer loads.
    q, k, v = _operands(1, 512, 512, 2, 1)
    targets = []

    def backend(gm, example_inputs):
        targets.extend(str(node.target) for node in gm.graph.nodes)
        return gm.forward

    plan = torch.compile(sol3_prepare, backend=backend, fullgraph=True)(
        q, k, v, v_absmax=True
    )
    assert "aiter.sol3_prepare.default" in targets
    assert not any("triton_kernel_wrapper" in t for t in targets)
    assert plan["v_absmax"] is not None
    assert (
        torch.compile(sol3_prepare, backend=backend, fullgraph=True)(q, k, v)[
            "v_absmax"
        ]
        is None
    )


def test_rejects_bad_inputs():
    q, k, v = _operands(1, 256, 256, 2, 1)
    with pytest.raises(ValueError):
        sol3_prepare(q.float(), k, v)
    with pytest.raises(ValueError):
        sol3_prepare(
            q[:, :, :1].expand(1, 256, 3, 128).contiguous(),
            k[:, :, :1].expand(1, 256, 2, 128).contiguous(),
            v[:, :, :1].expand(1, 256, 2, 128).contiguous(),
        )
    with pytest.raises(ValueError):
        sol3_prepare(q, k, v, token_capacity=0)
