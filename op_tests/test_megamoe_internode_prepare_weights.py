# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU unit tests for ``MegaMoEInternode.prepare_weights``,
``MegaMoEInternode.required_vmm_bytes`` and ``CcoBufferSet``'s allocation order.

``op_tests/multigpu_tests/test_megamoe_internode.py`` requires two nodes and is
skipped by standard CI; this file exercises ``prepare_weights`` directly on CPU
against the operator's own weight-byte contract and layout invariants.
"""

import dataclasses
import importlib
import importlib.util
import sys
import types

import pytest
import torch

pytest.importorskip("flydsl", reason="MegaMoEInternode is built with FlyDSL")


def _mori_cco_ready() -> bool:
    parts = ("mori", "mori.cco", "mori.cco.device", "mori.cco.device.flydsl")
    for mod_name in parts:
        if importlib.util.find_spec(mod_name) is None:
            return False
    cco = importlib.import_module("mori.cco.device.flydsl")
    return hasattr(cco, "CoopScope") and hasattr(cco, "Team")


def _load_megamoe_internode():
    """Import ``MegaMoEInternode``, stubbing ``mori`` when absent or older.

    Standard 1-GPU CI installs FlyDSL without ``amd-mori``, while
    ``mega_moe_internode`` imports its device kernel modules at module load.
    ``prepare_weights`` itself is pure PyTorch on the caller's device.
    """
    if _mori_cco_ready():
        from aiter.ops.flydsl.kernels.mega_moe_internode import MegaMoEInternode

        return MegaMoEInternode

    mori_mod = types.ModuleType("mori")
    mori_mod.__path__ = []
    cco_mod = types.ModuleType("mori.cco")
    cco_mod.__path__ = []
    device_mod = types.ModuleType("mori.cco.device")
    device_mod.__path__ = []
    flydsl_mod = types.ModuleType("mori.cco.device.flydsl")
    flydsl_mod.CoopScope = types.SimpleNamespace(WARP=0)
    flydsl_mod.Team = types.SimpleNamespace(GDA=0)
    mori_mod.cco = cco_mod
    cco_mod.device = device_mod
    device_mod.flydsl = flydsl_mod

    stubs = {
        "mori": mori_mod,
        "mori.cco": cco_mod,
        "mori.cco.device": device_mod,
        "mori.cco.device.flydsl": flydsl_mod,
    }
    saved = {name: sys.modules.get(name) for name in stubs}
    sys.modules.update(stubs)
    try:
        from aiter.ops.flydsl.kernels.mega_moe_internode import MegaMoEInternode

        return MegaMoEInternode
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


MegaMoEInternode = _load_megamoe_internode()

SHAPES = [
    (2, 256, 512),
    (3, 512, 1024),
]

DTYPE_PAIRS = [(torch.uint8, torch.uint8)]
if hasattr(torch, "float4_e2m1fn_x2") and hasattr(torch, "float8_e8m0fnu"):
    DTYPE_PAIRS.append((torch.float4_e2m1fn_x2, torch.float8_e8m0fnu))


def _rand_bytes(shape, dtype, generator):
    raw = torch.randint(0, 256, shape, dtype=torch.uint8, generator=generator)
    return raw.view(dtype)


def _raw_weights(
    experts: int,
    inter_dim: int,
    model_dim: int,
    *,
    w_dtype=torch.uint8,
    s_dtype=torch.uint8,
    seed: int = 0,
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w1 = _rand_bytes((experts, 2 * inter_dim, model_dim // 2), w_dtype, gen)
    w1_scale = _rand_bytes((experts, 2 * inter_dim, model_dim // 32), s_dtype, gen)
    w2 = _rand_bytes((experts, model_dim, inter_dim // 2), w_dtype, gen)
    w2_scale = _rand_bytes((experts, model_dim, inter_dim // 32), s_dtype, gen)
    return w1, w1_scale, w2, w2_scale


def _bare_op(experts: int, inter_dim: int, model_dim: int, device: torch.device):
    op = object.__new__(MegaMoEInternode)
    op.device = device
    op.epr = experts
    op.inter_dim = inter_dim
    op.model_dim = model_dim
    op.quant = "a8w4"
    return op


@pytest.mark.parametrize("experts,inter_dim,model_dim", SHAPES)
@pytest.mark.parametrize("w_dtype,s_dtype", DTYPE_PAIRS)
def test_output_contract_matches_check_weight_bytes(
    experts, inter_dim, model_dim, w_dtype, s_dtype
):
    w1, w1s, w2, w2s = _raw_weights(
        experts, inter_dim, model_dim, w_dtype=w_dtype, s_dtype=s_dtype, seed=7
    )
    out = MegaMoEInternode.prepare_weights(w1, w1s, w2, w2s)
    assert len(out) == 4
    w1_out, w1s_out, w2_out, w2s_out = out

    assert w1_out.shape == (experts, 2 * inter_dim, model_dim // 2)
    assert w1s_out.shape == (experts * 2 * inter_dim, model_dim // 32)
    assert w2_out.shape == (experts, model_dim, inter_dim // 2)
    assert w2s_out.shape == (experts * model_dim, inter_dim // 32)
    assert (w1_out.dtype, w1s_out.dtype, w2_out.dtype, w2s_out.dtype) == (
        w_dtype,
        s_dtype,
        w_dtype,
        s_dtype,
    )
    for tensor in out:
        assert tensor.is_contiguous()
        assert tensor.element_size() == 1
        assert tensor.device == w1.device

    op = _bare_op(experts, inter_dim, model_dim, w1.device)
    op._check_weight_bytes(*out)

    with pytest.raises(ValueError, match="invalid A8W4 weight sizes in bytes"):
        op._check_weight_bytes(w1_out[:-1].contiguous(), w1s_out, w2_out, w2s_out)


@pytest.mark.parametrize("experts,inter_dim,model_dim", SHAPES)
def test_2d_and_3d_scales_match_bitwise(experts, inter_dim, model_dim):
    w_dtype, s_dtype = DTYPE_PAIRS[-1]
    w1, w1s_3d, w2, w2s_3d = _raw_weights(
        experts, inter_dim, model_dim, w_dtype=w_dtype, s_dtype=s_dtype, seed=19
    )
    w1s_2d = w1s_3d.reshape(-1, w1s_3d.shape[-1])
    w2s_2d = w2s_3d.reshape(-1, w2s_3d.shape[-1])

    out_3d = MegaMoEInternode.prepare_weights(w1, w1s_3d, w2, w2s_3d)
    out_2d = MegaMoEInternode.prepare_weights(w1, w1s_2d, w2, w2s_2d)

    for t3, t2 in zip(out_3d, out_2d, strict=True):
        assert t3.shape == t2.shape
        assert t3.dtype == t2.dtype
        assert torch.equal(t3.view(torch.uint8), t2.view(torch.uint8))


def test_reorders_bytes_losslessly():
    w1, w1s, w2, w2s = _raw_weights(2, 256, 512, seed=31)
    out = MegaMoEInternode.prepare_weights(w1, w1s, w2, w2s)

    for name, raw, prepared in zip(
        ("w1", "w1_scale", "w2", "w2_scale"), (w1, w1s, w2, w2s), out, strict=True
    ):
        raw_flat = raw.view(torch.uint8).reshape(-1)
        out_flat = prepared.view(torch.uint8).reshape(-1)
        assert not torch.equal(out_flat, raw_flat), f"{name} was not reordered"
        assert torch.equal(
            out_flat.sort().values, raw_flat.sort().values
        ), f"{name} did not preserve byte multiset"


def test_row_halves_and_experts_stay_separate():
    experts, inter_dim, model_dim = 2, 256, 512
    gen = torch.Generator(device="cpu").manual_seed(43)

    def _top_half_nonzero(shape):
        t = torch.zeros(shape, dtype=torch.uint8)
        half = shape[1] // 2
        t[:, :half, :] = torch.randint(
            1, 256, (shape[0], half, shape[2]), dtype=torch.uint8, generator=gen
        )
        return t

    w1 = _top_half_nonzero((experts, 2 * inter_dim, model_dim // 2))
    w1s = _top_half_nonzero((experts, 2 * inter_dim, model_dim // 32))
    w2 = _top_half_nonzero((experts, model_dim, inter_dim // 2))
    w2s = _top_half_nonzero((experts, model_dim, inter_dim // 32))

    w1_out, w1s_out, w2_out, w2s_out = MegaMoEInternode.prepare_weights(
        w1, w1s, w2, w2s
    )
    # Neither w1 nor w2 is gate/up interleaved, so zeroing the second half of
    # each expert's rows keeps the second half of its output zero.
    for name, tensor, rows in (
        ("w1", w1_out, 2 * inter_dim),
        ("w1_scale", w1s_out.view(experts, 2 * inter_dim, -1), 2 * inter_dim),
        ("w2", w2_out, model_dim),
        ("w2_scale", w2s_out.view(experts, model_dim, -1), model_dim),
    ):
        half = rows // 2
        assert tensor[:, :half, :].any(), f"{name} first half unexpectedly empty"
        assert not tensor[:, half:, :].any(), f"{name} leaked into second row half"

    # Perturbing only expert 1 must leave expert 0's output untouched.
    w1_b, w1s_b, w2_b, w2s_b = (t.clone() for t in (w1, w1s, w2, w2s))
    for t in (w1_b, w1s_b, w2_b, w2s_b):
        t[1, 0, 0] ^= 0xFF
    out_b = MegaMoEInternode.prepare_weights(w1_b, w1s_b, w2_b, w2s_b)

    for name, a, b, rows in (
        ("w1", w1_out, out_b[0], 2 * inter_dim),
        (
            "w1_scale",
            w1s_out.view(experts, 2 * inter_dim, -1),
            out_b[1].view(experts, 2 * inter_dim, -1),
            2 * inter_dim,
        ),
        ("w2", w2_out, out_b[2], model_dim),
        (
            "w2_scale",
            w2s_out.view(experts, model_dim, -1),
            out_b[3].view(experts, model_dim, -1),
            model_dim,
        ),
    ):
        assert torch.equal(a[0], b[0]), f"{name} expert 0 changed when expert 1 mutated"
        assert not torch.equal(a[1], b[1]), f"{name} expert 1 did not reflect mutation"


_MI = sys.modules[MegaMoEInternode.__module__]
_GRANULE = 2 << 20  # CCO VMM allocation granularity on gfx95x
_V41_FLASH = {
    "world_size": 16,
    "model_dim": 5120,
    "inter_dim": 2304,
    "experts": 384,
    "topk": 6,
    "quant": "a8w4",
}


@pytest.fixture
def pinned_tile(monkeypatch):
    """The Stage1 tile group comes from the chip's tune table; pin it and
    record what it was asked."""
    calls = []

    def select(**kwargs):
        calls.append(kwargs)
        return {"tile_group": 4, "split_local": True, "fanout_ctas_per_dest": 1}

    monkeypatch.setattr(_MI, "select_stage1_tile", select)
    return calls


def _layout(mtpr, routes=None):
    return _MI.build_window_layout(
        **_V41_FLASH,
        max_tok_per_rank=mtpr,
        max_recv_routes_per_rank=routes,
        tile_group=4,
    )


@pytest.mark.parametrize("mtpr", [32, 128, 1024])
@pytest.mark.parametrize("routes", [None, 64])
def test_required_vmm_one_window(pinned_tile, mtpr, routes):
    layout = _layout(mtpr, routes)
    window = -(-layout.total_bytes // _GRANULE) * _GRANULE
    need = MegaMoEInternode.required_vmm_bytes(
        **{**_V41_FLASH, "quant": "A8W4"},
        max_tok_per_rank=mtpr,
        max_recv_routes_per_rank=routes,
    )
    assert need == window + _GRANULE
    if routes is not None:
        assert layout.total_bytes < _layout(mtpr).total_bytes
    assert pinned_tile == [
        {
            "token": mtpr * 6,
            "model_dim": 5120,
            "inter_dim": 2304,
            "expert": 24,
            "topk": 6,
            "quant": "a8w4",
            "world_size": 16,
            "gpus_per_node": 8,
        }
    ]


@pytest.mark.parametrize("mtpr", [2048, 4096])
def test_required_vmm_counts_only_rail_windows(pinned_tile, mtpr):
    layout = _layout(mtpr)
    plan = _MI.CcoBufferPlan.create(layout.stage1, layout.stage2)
    rail = sum(w.allocation_bytes for w in plan.windows if w.cco and w.rdma_register)
    need = MegaMoEInternode.required_vmm_bytes(**_V41_FLASH, max_tok_per_rank=mtpr)
    assert need == rail + _GRANULE
    assert need < layout.total_bytes


def test_a_missing_sdma_queue_stops_before_the_rail_communicator(monkeypatch):
    """The rail communicator may be a caller's, sized exactly, which does not
    return freed VMM: without the local SDMA queue the operator rebuilds, so
    the first attempt must not have allocated there."""
    layout = _layout(2048)
    plan = _MI.CcoBufferPlan.create(layout.stage1, layout.stage2)
    plan = dataclasses.replace(plan, windows=tuple(w for w in plan.windows if w.cco))
    log = []

    class Comm:
        rank, nranks = 0, 16

        def __init__(self, name):
            self.name = name

        def alloc_mem(self, size):
            log.append((self.name, "alloc_mem", size))
            return types.SimpleNamespace(ptr=0, size=size, close=lambda: None)

        def register_window(self, ptr, size, rdma_register=False):
            return types.SimpleNamespace(local_ptr=ptr, handle=0, close=lambda: None)

        def create_dev_comm(self, req):
            log.append((self.name, "create_dev_comm"))
            return types.SimpleNamespace(sdma_num_queue=0, close=lambda: None)

    cco = types.ModuleType("mori.cco")
    cco.GDA_CONNECTION_NONE, cco.GDA_CONNECTION_RAIL = 0, 1
    cco.GDA_CONNECTION_CROSSNODE = 2
    cco.CCODevCommRequirements = types.SimpleNamespace
    monkeypatch.setitem(sys.modules, "mori", types.ModuleType("mori"))
    monkeypatch.setitem(sys.modules, "mori.cco", cco)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_: None)
    cco_buffers = sys.modules[_MI.CcoBufferSet.__module__]

    with pytest.raises(RuntimeError, match="SDMA queue"):
        cco_buffers.CcoBufferSet(plan, Comm("local"), Comm("rail"), sdma_queue_count=1)
    local = [w for w in plan.windows if not w.rdma_register]
    assert log == [
        *(("local", "alloc_mem", w.allocation_bytes) for w in local),
        ("local", "create_dev_comm"),
    ]


def test_required_vmm_rejects_what_the_constructor_rejects(pinned_tile):
    with pytest.raises(ValueError, match="quant"):
        MegaMoEInternode.required_vmm_bytes(
            **{**_V41_FLASH, "quant": "fp8"}, max_tok_per_rank=128
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))


def test_compile_only_preserves_cached_launcher(monkeypatch):
    op = object.__new__(MegaMoEInternode)
    op._launchers = {"single": object()}
    op._compiled = {}
    calls = []
    flags = types.SimpleNamespace(compile_only=False)
    monkeypatch.setattr(_MI, "env", types.SimpleNamespace(compile=flags))

    def compile_and_keep(launcher, *args):
        assert launcher is op._launchers["single"]
        calls.append(("compile", args))
        return lambda *args: calls.append(("launch", args))

    monkeypatch.setattr(_MI, "_compile_and_keep", compile_and_keep)
    op._launch("single", (1, 2))
    cached = op._compiled["single"]
    flags.compile_only = True
    op._launch("single", (3, 4))
    assert op._compiled["single"] is cached
    flags.compile_only = False
    op._launch("single", (5, 6))
    assert calls == [("compile", (1, 2)), ("compile", (3, 4)), ("launch", (5, 6))]


def test_record_launcher_specializations(monkeypatch):
    op = object.__new__(MegaMoEInternode)
    op._launchers = {}
    op.model_dim, op.topk, op._activation_dtype = 5120, 6, "fp8"
    op.mtpr, op.epr = 256, 24
    op._internode_only = False
    calls = []

    def build(*args, **kwargs):
        calls.append(kwargs)
        return object()

    monkeypatch.setattr(_MI, "get_rail_record_quant", build)
    for padded in (False, True):
        for prequant, n in ((False, 1), (True, 0), (True, 1)):
            key = op._record_launcher(padded, n, prequant=prequant)
            assert key == op._record_launcher(padded, n, prequant=prequant)
            assert calls[-1] == {
                "pad_tokens": 256 if padded else 0,
                "replica": n,
                "epr": 24 if n else 0,
                "internode_only": None,
                "prequant": prequant,
            }
    assert len(calls) == len(op._launchers) == 6
