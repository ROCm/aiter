# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Large batches of Qwen3.8-Flash-Next's A8W4 grouped MoE on gfx1250: the tuned prefill
rows and the worker loop that reads its next tile's lookup ahead. Both must give the
bytes of the default tiles in the plain grid."""

import importlib.util
from pathlib import Path

import pytest
import torch

from aiter import ActivationType, QuantType, dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl import grouped_gemm_mxfp4 as gemm
from aiter.ops.flydsl import grouped_moe_gfx1250 as grouped

E, TOPK, DIM = 513, 11, 2560

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires an AMD GPU"
)


@pytest.fixture(autouse=True)
def _gfx1250():
    if get_gfx_runtime() != "gfx1250":
        pytest.skip("gfx1250 only")


def _tiles(tokens, inter_dim):
    return grouped.resolve_tdm_tiles(
        csv_token_count=tokens,
        split_m=None,
        model_dim=DIM,
        inter_dim=inter_dim,
        experts=E,
        topk=TOPK,
        activation=ActivationType.Silu,
        dtype=torch.bfloat16,
        q_dtype_a=dtypes.fp8,
        q_dtype_w=dtypes.fp4x2,
        quant_type=QuantType.per_1x32,
        ep_fused=False,
    )


def _moe_inputs(tokens, inter_dim, seed=0):
    """Weights, rows and an uneven routing: a few busy experts, some without a row,
    the shared expert (512) in every row, and unrouted pad rows at the end."""
    g = torch.Generator(device="cuda").manual_seed(seed)

    def rand(lo, hi, *shape):
        return torch.empty(shape, dtype=torch.uint8, device="cuda").random_(
            lo, hi, generator=g
        )

    w = [
        rand(0, 256, E, 2 * inter_dim, DIM // 2),
        rand(0, 256, E, DIM, inter_dim // 2),
        rand(118, 123, E, 2 * inter_dim, DIM // 32),
        rand(118, 123, E, DIM, inter_dim // 32),
    ]
    x = torch.randn(tokens, DIM, device="cuda", generator=g).to(torch.bfloat16)
    score = 2 * torch.randn(1, 512, device="cuda", generator=g)
    score = score + torch.randn(tokens, 512, device="cuda", generator=g)
    top, ids = score.topk(TOPK - 1, dim=1)
    ids = torch.cat([ids, torch.full((tokens, 1), 512, device="cuda")], 1).int()
    ids[tokens - tokens // 16 :] = -1
    top = torch.cat([top.softmax(1), torch.ones(tokens, 1, device="cuda")], 1)
    return x, w, top, ids


def _run(inputs, inter_dim):
    x, (w1, w2, s1, s2), top, ids = inputs
    return grouped.grouped_gemm_gfx1250_a8w4(
        x,
        w1,
        w2,
        top,
        ids,
        E=E,
        model_dim=DIM,
        inter_dim=inter_dim,
        dtype=torch.bfloat16,
        activation=ActivationType.Silu,
        quant_type=QuantType.per_1x32,
        q_dtype_a=dtypes.fp8,
        q_dtype_w=dtypes.fp4x2,
        isG1U1=True,
        doweight_stage1=False,
        w1_scale=s1,
        w2_scale=s2,
        expert_mask=None,
        hidden_pad=0,
        intermediate_pad=0,
        bias1=None,
        bias2=None,
    ).clone()


_SPIED = ("tile_m", "persistent_workers", "persistent_lookahead")


def _spy(monkeypatch):
    """What the GEMMs and the reduce are launched with, newest last."""
    calls = {"gemm": [], "reduce": []}
    launch, reduce = (
        gemm.flydsl_grouped_gemm_a8w4_masked,
        grouped._get_compiled_gather_reduce,
    )

    def spy_gemm(*args, **kwargs):
        calls["gemm"].append(tuple(kwargs[k] for k in _SPIED))
        return launch(*args, **kwargs)

    def spy_reduce(*args):
        calls["reduce"].append(args[-1])
        return reduce(*args)

    monkeypatch.setattr(gemm, "flydsl_grouped_gemm_a8w4_masked", spy_gemm)
    monkeypatch.setattr(grouped, "_get_compiled_gather_reduce", spy_reduce)
    return calls


def _with_tiles(monkeypatch, knobs):
    """Every call takes ``knobs`` in place of its table row."""
    monkeypatch.setattr(grouped, "resolve_tdm_tiles", lambda **_: (None, dict(knobs)))


@pytest.mark.parametrize("inter_dim", [640, 768])
@pytest.mark.parametrize("tokens", [1025, 2048, 3001, 4096, 8192, 10001, 16384])
def test_prefill_row_gives_the_default_tiles_bytes(monkeypatch, tokens, inter_dim):
    """Through the table, as a prefill calls it, with pad rows at the end."""
    calls = _spy(monkeypatch)
    inputs = _moe_inputs(tokens, inter_dim)
    tuned = _run(inputs, inter_dim)
    assert [bool(w and ahead) for _, w, ahead in calls["gemm"]] == [True, True]
    assert calls["reduce"] == [DIM // 8]
    _with_tiles(monkeypatch, {})
    monkeypatch.setattr(grouped, "_choose_gather_reduce_block", lambda *a: 256)
    assert torch.equal(tuned, _run(inputs, inter_dim))
    assert calls["gemm"][2:] == [(64, 0, 0), (64, 0, 0)] and calls["reduce"][1] == 256
    assert tuned.isfinite().all() and not tuned[tokens - tokens // 16 :].any()


@pytest.mark.parametrize("tokens", [2048, 8192, 16384])
def test_fused_moe_takes_the_prefill_row(monkeypatch, tmp_path, tokens):
    """The model's call, fused_moe, in a process whose AITER_CONFIG_GROUPED_FMOE names
    another model's table, as SGLang sets it when it loads its models."""
    other = tmp_path / "other_model_fmoe.csv"
    with open(grouped._QWEN38_PREFILL_CSV) as f:
        other.write_text(f.readline())
    monkeypatch.setenv("AITER_CONFIG_GROUPED_FMOE", str(other))
    monkeypatch.setenv("AITER_FORCE_A8W4", "1")
    caches = (grouped._find_grouped_config, grouped._qwen38_prefill_row)
    grouped._GROUPED_CONFIG_CACHE.clear()
    for cache in caches:
        cache.cache_clear()
    path = Path(__file__).parent / "flydsl_tests" / "test_flydsl_grouped_gemm.py"
    spec = importlib.util.spec_from_file_location("_prefill_grouped_moe", path)
    runner = importlib.util.module_from_spec(spec)
    device = torch.get_default_device()
    try:
        spec.loader.exec_module(runner)
        # The bytes are compared above and in the grouped GEMM tests.
        monkeypatch.setattr(runner, "_torch_moe_ref", lambda x, *a, **k: x * 0)
        calls = _spy(monkeypatch)
        out, *_ = runner._run_grouped_via_fused_moe(
            experts=E,
            tokens=tokens,
            topk=TOPK,
            model_dim=DIM,
            inter_dim=640,
            data_format="a8w4",
            activation=ActivationType.Silu,
            use_bias=False,
            shared_experts=1,
        )
    finally:
        torch.set_default_device(device)
        grouped._GROUPED_CONFIG_CACHE.clear()
        for cache in caches:
            cache.cache_clear()
    knobs = _tiles(tokens, 640)[1]
    assert calls["gemm"] == [tuple(knobs[k + end] for k in _SPIED) for end in ("", "2")]
    assert all(workers and ahead for _, workers, ahead in calls["gemm"])
    assert calls["reduce"] == [DIM // 8] and out.isfinite().all()


def test_up_to_1024_tokens_nothing_changes(monkeypatch):
    calls = _spy(monkeypatch)
    _run(_moe_inputs(1024, 640), 640)
    assert calls == {"gemm": [(64, 0, 0), (64, 0, 0)], "reduce": [256]}


@pytest.mark.parametrize("lookahead", [1, 2])
@pytest.mark.parametrize("workers", [96, 4096])
@pytest.mark.parametrize("tile_m,tile_m2", [(64, 64), (128, 64)])
def test_lookahead_loop(monkeypatch, tile_m, tile_m2, workers, lookahead):
    """Fewer workers than tasks and more; a GEMM2 tile finer than the row alignment
    meets tiles without a valid row."""
    inputs = _moe_inputs(700, 640, seed=tile_m + workers)
    knobs = {
        "tile_m": tile_m,
        "tile_n": 256,
        "tile_k": 128,
        "n_warp": 4,
        "num_buffers": 3,
        "tile_m2": tile_m2,
    }
    _with_tiles(monkeypatch, knobs)
    plain = _run(inputs, 640)
    knobs.update(
        packed_expert_map=1,
        persistent_workers=workers,
        persistent_workers2=workers,
        persistent_lookahead=lookahead,
    )
    _with_tiles(monkeypatch, knobs)
    assert torch.equal(plain, _run(inputs, 640))


# (tile, (m_warp, n_warp), buffers) of GEMM1 and GEMM2: K stages that do and do not
# divide into the buffers, so that a tile starts at any of them.
CHAINS = [
    ((128, 256, 256), (2, 2), 2, (128, 512, 128), (2, 2), 3),
    ((64, 256, 128), (1, 4), 3, (64, 512, 128), (1, 4), 2),
    ((128, 256, 128), (2, 4), 3, (128, 256, 128), (2, 2), 2),
    ((64, 256, 256), (1, 4), 4, (64, 256, 128), (1, 4), 4),
]


@pytest.mark.parametrize("inter_dim", [640, 768])
@pytest.mark.parametrize("workers", [1, 96, 1024])
@pytest.mark.parametrize("chain", CHAINS)
def test_chained_tiles(monkeypatch, chain, workers, inter_dim):
    """One worker for all tiles, more tiles than workers, and workers without one."""
    t1, w1, nb1, t2, w2, nb2 = chain
    inputs = _moe_inputs(700 if workers > 1 else 40, inter_dim, seed=workers)
    knobs = {
        "tile_m": t1[0],
        "tile_n": 256,
        "tile_k": 128,
        "n_warp": 4,
        "num_buffers": 3,
        "tile_m2": t2[0],
    }
    _with_tiles(monkeypatch, knobs)
    plain = _run(inputs, inter_dim)
    chained = {
        "packed_expert_map": 1,
        "tile_m": t1[0],
        "tile_n": t1[1],
        "tile_k": t1[2],
        "m_warp": w1[0],
        "n_warp": w1[1],
        "num_buffers": nb1,
        "tile_m2": t2[0],
        "tile_n2": t2[1],
        "tile_k2": t2[2],
        "m_warp2": w2[0],
        "n_warp2": w2[1],
        "num_buffers2": nb2,
        "persistent_workers": workers,
        "persistent_workers2": workers,
        "persistent_lookahead": 3,
        "persistent_lookahead2": 3,
    }
    _with_tiles(monkeypatch, chained)
    for _ in range(3):
        assert torch.equal(plain, _run(inputs, inter_dim))


def test_chain_needs_more_stages_than_buffers(monkeypatch):
    """With as many K tiles as buffers nothing retires the last output store in time."""
    knobs = {
        "tile_m": 64,
        "tile_n": 256,
        "tile_k": 128,
        "n_warp": 4,
        "num_buffers": 3,
        "tile_k2": 256,
        "packed_expert_map": 1,
        "persistent_workers2": 256,
        "persistent_lookahead2": 3,
    }
    _with_tiles(monkeypatch, knobs)
    with pytest.raises(ValueError, match="more K tiles than buffers"):
        _run(_moe_inputs(64, 768), 768)


def test_chain_needs_tiles_as_tall_as_the_row_alignment(monkeypatch):
    """Experts padded to 128 rows leave 64-row tiles without a row."""
    knobs = {
        "tile_m": 128,
        "tile_n": 256,
        "tile_k": 128,
        "n_warp": 4,
        "num_buffers": 3,
        "tile_m2": 64,
        "packed_expert_map": 1,
        "persistent_workers2": 256,
        "persistent_lookahead2": 3,
    }
    _with_tiles(monkeypatch, knobs)
    with pytest.raises(ValueError, match="as tall as the row alignment"):
        _run(_moe_inputs(64, 640), 640)


@pytest.mark.parametrize(
    "name,value",
    [
        ("AITER_TDM_TILE_M", "64"),
        ("AITER_GROUPED_GEMM_AS_PROLOGUE", "1"),
        ("AITER_TDM_NEXT_STAGE_PREFETCH", "1"),
    ],
)
def test_an_override_runs_on_the_default_tiles(monkeypatch, name, value):
    inputs = _moe_inputs(8192, 640)
    tuned = _run(inputs, 640)
    monkeypatch.setenv(name, value)
    calls = _spy(monkeypatch)
    assert torch.equal(tuned, _run(inputs, 640))
    assert calls["gemm"] == [(64, 0, 0), (64, 0, 0)]


def _decode_tokens():
    return sorted({int(row["token"]) for row in grouped._qwen38_smallm_rows()})


@pytest.mark.parametrize("inter_dim", [640, 768])
@pytest.mark.parametrize("tokens", [t for t in _decode_tokens() if t >= 128])
def test_decode_row_gives_the_default_tiles_bytes(monkeypatch, tokens, inter_dim):
    row, knobs = _tiles(tokens, inter_dim)
    assert int(row["token"]) == tokens and knobs["tile_m"] != 64
    inputs = _moe_inputs(tokens, inter_dim)
    tuned = _run(inputs, inter_dim)
    _with_tiles(monkeypatch, {})
    assert torch.equal(tuned, _run(inputs, inter_dim))
    assert tuned.isfinite().all() and tuned[0].any()


@pytest.mark.parametrize("tokens,inter_dim", [(8192, 768), (16384, 640)])
def test_lookahead_in_a_replayed_graph(monkeypatch, tokens, inter_dim):
    """The row count of a replay is read on the device, not at capture."""
    calls = _spy(monkeypatch)
    x, w, top, ids = _moe_inputs(tokens, inter_dim)
    more, fewer = ids.clone(), ids.clone()
    fewer[300:] = -1
    want = {}
    for name, routes in (("more", more), ("fewer", fewer)):
        want[name] = _run((x, w, top, routes), inter_dim)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _run((x, w, top, ids), inter_dim)
    assert all(ahead for _, _, ahead in calls["gemm"])
    for name, routes in (("fewer", fewer), ("more", more), ("fewer", fewer)):
        ids.copy_(routes)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, want[name]), name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
