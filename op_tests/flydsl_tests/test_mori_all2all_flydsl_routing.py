# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Which implementation MoriAll2AllManager.get_handle hands out (CPU only).

Supported intra-node high-throughput handles go to the FlyDSL kernels without
touching mori; every other case (inter-node, low latency, a config the FlyDSL
op rejects, an unsupported arch, ``backend="mori"``) builds a mori handle after initialising mori's shmem heap.
The FlyDSL decision is the op's own static config check, the op accepts
mori's ``dispatch(x, w, None, ids)`` on a handle configured with scales, and
the manager keeps its FlyDSL ops until ``destroy()``. Also the launch
geometry the op picks on a device with fewer CUs, the one combine key the
preload and the launch share, and the wiring that initialises mori's shmem heap
over the EP group before anything reads its PE.

flydsl is a pinned requirement of aiter: a build without it fails this file
(the import below) rather than skipping it.

    python -m pytest -q op_tests/flydsl_tests/test_mori_all2all_flydsl_routing.py
"""

import gc
import importlib
import itertools
import sys
import types

import flydsl  # noqa: F401 - required: a missing flydsl must fail here, not skip
import pytest
import torch

from aiter.dist.device_communicators import all2all
from aiter.dist.device_communicators.base_device_communicator import (
    Cache,
)
from aiter.ops.flydsl.kernels import (
    flydsl_dispatch_combine_intranode_op as op_mod,
)


class _Handle:
    """Stand-in handle (the handle cache keeps weak references)."""

    def __init__(self, impl):
        self.impl = impl


BASE = {
    "rank": 0,
    "num_ep_ranks": 8,
    "input_dtype": torch.bfloat16,
    "quant_dtype": torch.float8_e4m3fn,
    "token_hidden_size": 5120,
    "scale_dim": 160,
    "scale_type_size": 1,
    "max_num_tokens_per_dp_rank": 1024,
    "num_local_experts": 48,
    "num_experts_per_token": 6,
    "gpu_per_node": 8,
    "low_latency": False,
}

# ATOM's handle for a model whose routed rows travel in bf16 while its experts
# take FP8 block-scale activations (e.g. DeepSeek-R1 FP8 on EP8): scales are
# configured (hidden // 128 fp32 values) but dispatch() is called with None.
BF16_WIRE = {
    **BASE,
    "quant_dtype": torch.bfloat16,
    "token_hidden_size": 7168,
    "scale_dim": 7168 // 128,
    "scale_type_size": 4,
    "max_num_tokens_per_dp_rank": 256,
    "num_local_experts": 32,
    "num_experts_per_token": 8,
}


def _bare_manager(monkeypatch, internode=False):
    monkeypatch.setattr(all2all, "_has_module", lambda name: True)
    monkeypatch.setattr("aiter.jit.utils.chip_info.get_gfx_runtime", lambda: "gfx950")
    # EP rank 0 of BASE / BF16_WIRE on its own device
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    m = all2all.MoriAll2AllManager.__new__(all2all.MoriAll2AllManager)
    m.internode = internode
    m.cpu_group = None
    m.handle_cache = Cache()
    m._flydsl_handles = []
    return m


@pytest.fixture
def manager(monkeypatch):
    calls = {"shmem": 0}

    def fake_shmem():
        calls["shmem"] += 1

    monkeypatch.setattr(all2all, "ensure_mori_shmem", fake_shmem)
    m = _bare_manager(monkeypatch)
    monkeypatch.setattr(
        m,
        "_make_flydsl_handle",
        lambda impl, **kw: _Handle("flydsl"),
        raising=False,
    )
    monkeypatch.setattr(m, "_make_all2all_kwargs", lambda **kw: kw)
    monkeypatch.setattr(m, "_make_handle", lambda **kw: _Handle("mori"))
    return m, calls


def _impl(m, **override):
    kwargs = {**BASE, **override}
    backend = kwargs.pop("backend", "auto")
    handle = m.get_handle(kwargs, backend=backend)
    return handle.impl


def test_supported_intranode_uses_flydsl(manager):
    m, calls = manager
    assert _impl(m) == "flydsl"
    assert _impl(m, quant_type="fp8_direct_cast") == "flydsl"
    assert _impl(m, quant_dtype=torch.bfloat16, scale_dim=0, scale_type_size=0) == (
        "flydsl"
    )
    assert calls["shmem"] == 0


@pytest.mark.parametrize(
    "override",
    [
        {"backend": "mori"},
        {"low_latency": True},
        {"quant_type": "fp8_blockwise"},
        {"num_ep_ranks": 16},
        {"token_hidden_size": 5124},
        {"input_dtype": torch.float16},
        {"scale_dim": 512, "scale_type_size": 4},
        # gpt-oss MXFP4 rows: 90 B of e8m0 scales, not whole 4-byte words
        {
            "quant_dtype": torch.float4_e2m1fn_x2,
            "token_hidden_size": 2880,
            "scale_dim": 90,
            "scale_type_size": 1,
            "num_local_experts": 16,
            "num_experts_per_token": 4,
        },
        # the op's check rejects an fp8 combine cast of fp32 experts' output
        {"input_dtype": torch.float32, "quant_type": "fp8_direct_cast"},
    ],
)
def test_other_handles_use_mori(manager, override):
    m, calls = manager
    assert _impl(m, **override) == "mori"
    assert calls["shmem"] == 1


def test_internode_uses_mori(manager):
    m, calls = manager
    m.internode = True
    assert _impl(m) == "mori"
    assert calls["shmem"] == 1


def test_gate_does_not_depend_on_the_device(manager, monkeypatch):
    """Building a handle is collective, so every rank must pick the same
    implementation: the gate does not look at the current device (one visible
    GPU per process, a strided EP group), and the op runs on that device."""
    m, _ = manager
    for device in (0, 1, 5):
        monkeypatch.setattr(torch.cuda, "current_device", lambda d=device: d)
        assert _impl(m, rank=3) == "flydsl"


def test_unsupported_arch_uses_mori(manager, monkeypatch):
    m, _ = manager
    monkeypatch.setattr("aiter.jit.utils.chip_info.get_gfx_runtime", lambda: "gfx1250")
    assert _impl(m) == "mori"


def test_missing_flydsl_uses_mori(manager, monkeypatch):
    """Without the flydsl module the gate declines (mori handle) instead of
    importing the op module, which imports flydsl at its top level."""
    m, calls = manager
    monkeypatch.setattr(all2all, "_has_module", lambda name: name != "flydsl")
    assert _impl(m) == "mori"
    assert calls["shmem"] == 1


def test_bad_backend_rejected(manager):
    m, _ = manager
    with pytest.raises(ValueError, match="backend"):
        _impl(m, backend="flydsl")


def test_gate_matches_op_check(manager):
    """get_handle picks FlyDSL exactly when the op's static check accepts the
    config, and never raises for a config the op rejects."""
    m, _ = manager
    dtypes = (
        torch.bfloat16,
        torch.float32,
        torch.float16,
        torch.float8_e4m3fn,
        torch.float4_e2m1fn_x2,
    )
    grid = itertools.product(
        (2, 8, 9),  # ranks
        dtypes[:3],  # experts' output (combine) dtype
        dtypes,  # wire (dispatch) dtype
        (7168, 5124),  # hidden
        ((0, 0), (56, 4), (90, 1), (512, 4)),  # scale_dim, scale_type_size
        ("none", "fp8_direct_cast", "fp8_blockwise"),
        (8, 65),  # top-k
    )
    n_fly = n_mori = 0
    for world, in_dt, wire, hidden, (sd, sts), qt, k in grid:
        kwargs = {
            **BF16_WIRE,
            "num_ep_ranks": world,
            "gpu_per_node": world,
            "input_dtype": in_dt,
            "quant_dtype": wire,
            "token_hidden_size": hidden,
            "scale_dim": sd,
            "scale_type_size": sts,
            "num_experts_per_token": k,
            "quant_type": qt,
        }
        got = m.get_handle(kwargs).impl
        cfg_kwargs = all2all._flydsl_op_kwargs(
            **{
                key: v
                for key, v in kwargs.items()
                if key not in ("gpu_per_node", "low_latency")
            }
        )
        try:
            op_mod.FlyDSLDispatchCombineIntraNodeOp.check_config(
                op_mod.FlyDSLDispatchCombineConfig(**cfg_kwargs), arch="gfx950"
            )
            want = "flydsl"
        except (ValueError, NotImplementedError, RuntimeError):
            want = "mori"
        assert got == want, kwargs
        n_fly += got == "flydsl"
        n_mori += got == "mori"
    assert n_fly and n_mori


def test_bf16_wire_with_configured_scales(manager):
    """ATOM's bf16-wire handle goes to FlyDSL, and the op accepts its
    dispatch(a1, w, None, ids) call (mori does)."""
    m, _ = manager
    assert m.get_handle(dict(BF16_WIRE)).impl == "flydsl"

    cfg = op_mod.FlyDSLDispatchCombineConfig(
        **all2all._flydsl_op_kwargs(
            **{
                k: v
                for k, v in BF16_WIRE.items()
                if k not in ("gpu_per_node", "low_latency")
            }
        )
    )
    op = op_mod.FlyDSLDispatchCombineIntraNodeOp.__new__(
        op_mod.FlyDSLDispatchCombineIntraNodeOp
    )
    op.cfg = cfg
    op._check_tensor_device = lambda name, t: None  # CPU tensors stand in
    T, K = 5, cfg.num_experts_per_token
    a1 = torch.zeros(T, cfg.hidden_dim, dtype=torch.bfloat16)
    w = torch.zeros(T, K, dtype=torch.float32)
    ids = torch.zeros(T, K, dtype=torch.int32)
    op._check_dispatch_inputs(a1, w, None, ids, None)  # must not raise
    scales = torch.zeros(T, cfg.scale_dim, dtype=torch.float32)
    op._check_dispatch_inputs(a1, w, scales, ids, None)

    # a scales tensor on a handle without scales is still a caller error
    op.cfg = op_mod.FlyDSLDispatchCombineConfig(
        **{**cfg.__dict__, "scale_dim": 0, "scale_type_size": 0}
    )
    with pytest.raises(ValueError, match="scales"):
        op._check_dispatch_inputs(a1, w, scales, ids, None)


class _FakeOp:
    built = closed = 0
    check_config = staticmethod(op_mod.FlyDSLDispatchCombineIntraNodeOp.check_config)

    def __init__(self, cfg, group=None):
        _FakeOp.built += 1
        self.cfg = cfg

    def close(self):
        _FakeOp.closed += 1


def test_flydsl_ops_live_until_destroy(monkeypatch):
    """A handle the caller dropped is returned again (no second collective
    allocation); destroy() closes every op once."""
    m = _bare_manager(monkeypatch)
    monkeypatch.setattr(all2all, "ensure_mori_shmem", lambda: None)
    monkeypatch.setattr(op_mod, "FlyDSLDispatchCombineIntraNodeOp", _FakeOp)
    _FakeOp.built = _FakeOp.closed = 0

    h = m.get_handle(dict(BASE))
    op = h._op
    del h
    gc.collect()
    assert m.get_handle(dict(BASE))._op is op
    assert _FakeOp.built == 1
    assert m.get_handle(dict(BASE), index=1)._op is not op
    assert _FakeOp.built == 2

    m.destroy()
    assert _FakeOp.closed == 2
    m.destroy()  # idempotent
    assert _FakeOp.closed == 2
    assert m.get_handle(dict(BASE))._op is not op
    assert _FakeOp.built == 3


def _fake_mori(monkeypatch, calls):
    """A mori whose shmem heap records what is called, with the module's heap
    state (registered group, initialised flag) reset for the test."""
    shmem = types.ModuleType("mori.shmem")
    shmem.shmem_mype = lambda: calls.append("mype") or 1
    shmem.shmem_npes = lambda: calls.append("npes") or 2
    shmem.shmem_torch_process_group_init = lambda name: calls.append(("init", name))
    shmem.mori_shmem_create_tensor = lambda *a, **k: calls.append("create")
    mori = types.ModuleType("mori")
    mori.shmem = shmem
    monkeypatch.setitem(sys.modules, "mori", mori)
    monkeypatch.setitem(sys.modules, "mori.shmem", shmem)
    monkeypatch.setattr(
        torch._C._distributed_c10d,
        "_register_process_group",
        lambda name, group: calls.append(("register", name, group)),
    )
    monkeypatch.setattr(all2all, "_is_gfx125x", lambda: False)
    monkeypatch.setattr(all2all, "_MORI_SHMEM_GROUP", None)
    monkeypatch.setattr(all2all, "_MORI_SHMEM_READY", False)


def _stub_manager_base(monkeypatch):
    """EP managers without a process group: the base class only records it."""

    def init(self, cpu_group):
        self.cpu_group = cpu_group
        self.internode = False

    monkeypatch.setattr(all2all.All2AllManagerBase, "__init__", init)


@pytest.mark.parametrize(
    "manager_cls", [all2all.MoriAll2AllManager, all2all.FlyDSLAll2AllManager]
)
def test_ep_managers_register_their_group_for_mori_shmem(monkeypatch, manager_cls):
    """Both EP managers register their CPU group (the FlyDSL one only when mori
    is installed) for ``ensure_mori_shmem``, and registering initialises
    nothing: a process whose handles all go to FlyDSL never starts the heap."""
    calls = []
    _fake_mori(monkeypatch, calls)
    _stub_manager_base(monkeypatch)
    monkeypatch.setattr(all2all, "_has_module", lambda name: True)
    manager_cls("ep group")
    assert all2all._MORI_SHMEM_GROUP == "ep group"
    assert calls == []

    if manager_cls is all2all.FlyDSLAll2AllManager:
        monkeypatch.setattr(all2all, "_MORI_SHMEM_GROUP", None)
        monkeypatch.setattr(all2all, "_has_module", lambda name: name != "mori")
        manager_cls("ep group")
        assert all2all._MORI_SHMEM_GROUP is None


def test_mori_heap_is_initialised_over_the_registered_group_before_its_pe_is_read(
    monkeypatch,
):
    """A FlyDSL EP manager registers the group; the first thing that reads
    mori's PE (the MoRI symmetric heap) then initialises the heap over it, once."""
    from aiter.ops.flydsl import communication_ops_host_utils as heaps

    calls = []
    _fake_mori(monkeypatch, calls)
    _stub_manager_base(monkeypatch)
    monkeypatch.setattr(all2all, "_has_module", lambda name: True)
    all2all.FlyDSLAll2AllManager("ep group")

    heaps.MoriSymmetricHeap(rank=1, world_size=2, device="cpu", group=None)
    assert calls[:3] == [("register", "mori", "ep group"), ("init", "mori"), "mype"]
    heaps.MoriSymmetricHeap(rank=1, world_size=2, device="cpu", group=None)
    assert calls.count(("init", "mori")) == 1


def test_attention_output_a2a_initialises_mori_before_reading_its_pe(monkeypatch):
    """The attention-output all-to-all keeps its buffers on mori's heap: it
    initialises the heap over the registered EP group before it reads the PE
    (here a PE that differs from the op's rank, so construction ends there)."""
    package, name = "aiter.ops.flydsl", "attention_output_a2a_intranode"
    calls = []
    _fake_mori(monkeypatch, calls)
    _stub_manager_base(monkeypatch)
    monkeypatch.setattr(all2all, "_has_module", lambda name: True)
    all2all.FlyDSLAll2AllManager("ep group")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: types.SimpleNamespace(gcnArchName="gfx950:sramecc+:xnack-"),
    )
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 0)
    # The kernel modules it imports pull in Triton, which needs a GPU driver to
    # import; the constructor builds nothing from them before its PE check.
    for kernel, names in (
        ("attention_a2a_intranode_kernel", ("make_attention_a2a_reuse_jit",)),
        (
            "attention_output_a2a_intranode_kernel",
            (
                "make_attention_output_a2a_jit",
                "make_attention_output_packed_copy_jit",
                "mxfp6_pack_extents",
            ),
        ),
    ):
        stub = types.ModuleType(kernel)
        for attr in names:
            setattr(stub, attr, None)
        monkeypatch.setitem(sys.modules, f"{package}.kernels.{kernel}", stub)
    # The module binds mori's shmem when it is imported: import it with the
    # fake one, and leave neither it nor the fake behind.
    monkeypatch.delitem(sys.modules, f"{package}.{name}", raising=False)
    monkeypatch.setattr(sys.modules[package], name, None, raising=False)
    try:
        attention = importlib.import_module(f"{package}.{name}")
        group = types.SimpleNamespace(size=lambda: 2)
        with pytest.raises(ValueError, match="MoRI PE/npes"):
            attention.AttentionOutputA2AIntraNodeOp(
                rank=0, world_size=2, shape=(1, 8, 4, 128), group=group
            )
    finally:
        sys.modules.pop(f"{package}.{name}", None)
    assert calls[:3] == [("register", "mori", "ep group"), ("init", "mori"), "mype"]


def test_mori_symmetric_heap_initialises_mori_first(monkeypatch):
    """The attention all-to-all's MoRI heap initialises mori's shmem (over the
    registered EP group) before it reads mori's PE and npes."""
    import sys
    import types

    from aiter.ops.flydsl import communication_ops_host_utils as heaps

    calls = []
    shmem = types.ModuleType("mori.shmem")
    shmem.shmem_mype = lambda: calls.append("mype") or 1
    shmem.shmem_npes = lambda: calls.append("npes") or 2
    mori = types.ModuleType("mori")
    mori.shmem = shmem
    monkeypatch.setitem(sys.modules, "mori", mori)
    monkeypatch.setitem(sys.modules, "mori.shmem", shmem)
    monkeypatch.setattr(all2all, "ensure_mori_shmem", lambda: calls.append("init"))

    heaps.MoriSymmetricHeap(rank=1, world_size=2, device="cpu", group=None)
    assert calls[0] == "init" and calls.count("init") == 1
    with pytest.raises(ValueError, match="MoRI"):
        heaps.MoriSymmetricHeap(rank=0, world_size=2, device="cpu", group=None)


def _table(dispatch, combine):
    from aiter.ops.flydsl.kernels.communication_ops_utils import GeometryTuningTable

    return GeometryTuningTable(dispatch=dispatch, combine=combine)


def test_geometry_capped_at_cu_count(monkeypatch):
    """Tuned rows and the default target a full device: on a device with
    fewer CUs (MI308X: 80) the block count is capped, so the grid-wide barrier
    still has every block resident. A pinned geometry is not capped (the
    residency check rejects it)."""
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(op_mod, "_device_cu_count", lambda _i: 80)
    table = _table({8: (256, 4), 4096: (64, 8)}, {})
    resolve = op_mod._resolve_launch_geometry
    assert resolve("dispatch", None, None, table, 8, 128, 4) == (80, 4)
    assert resolve("dispatch", None, None, table, 100, 128, 4) == (64, 8)
    assert resolve("combine", None, None, table, 8, 128, 8) == (80, 8)
    assert resolve("combine", 256, 8, table, 8, 128, 8) == (256, 8)
    with pytest.raises(ValueError, match="CU count"):
        op_mod._check_block_num_resident("combine", 256)


def _bare_op(monkeypatch, **cfg_kwargs):
    """An op without buffers: what the CPU tests below need of one."""
    cfg = op_mod.FlyDSLDispatchCombineConfig(
        **{
            "rank": 0,
            "world_size": 8,
            "hidden_dim": 2048,
            "max_num_inp_token_per_rank": 64,
            "num_experts_per_rank": 4,
            "num_experts_per_token": 4,
            **cfg_kwargs,
        }
    )
    op = op_mod.FlyDSLDispatchCombineIntraNodeOp.__new__(
        op_mod.FlyDSLDispatchCombineIntraNodeOp
    )
    op.cfg = cfg
    op._disp_compiled_cache, op._comb_compiled_cache = {}, {}
    op._disp_jit_cache, op._comb_jit_cache, op._loaded = {}, {}, set()
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(op_mod, "_device_cu_count", lambda _i: 80)
    return op


def test_every_tuned_geometry_is_preloaded(monkeypatch):
    """Building the op loads the dispatch / combine kernel of every geometry a
    token count can pick (capped), not just one; a new variant loads all of
    them on its first call."""
    op = _bare_op(
        monkeypatch,
        tuning_table=_table(
            {4: (64, 4), 1024: (128, 4), 2048: (128, 8), 4096: (256, 4)},
            {8: (64, 4), 1024: (128, 16)},
        ),
    )
    monkeypatch.setattr(op_mod, "_device_cu_count", lambda _i: 160)
    loaded = []
    monkeypatch.setattr(op, "_preload_dispatch", lambda key: loaded.append(key))
    monkeypatch.setattr(op, "_preload_combine", lambda key: loaded.append(key))
    variant = op._default_variant()
    op._preload_geometries([(torch.bfloat16, False)], [variant])
    assert {tuple(k[2:]) for k in loaded if isinstance(k, op_mod._DispatchKey)} == {
        (64, 4),
        (128, 4),
        (128, 8),
        (160, 4),
    }
    assert {
        (k.block_num, k.warp_num_per_block)
        for k in loaded
        if isinstance(k, op_mod._CombineKey)
    } == {(64, 4), (128, 16)}
    assert all(
        k.variant == variant for k in loaded if isinstance(k, op_mod._CombineKey)
    )

    # no rows: the default geometry, capped
    op = _bare_op(monkeypatch)
    op.cfg.tuning_table = None
    assert op._launch_geometries("dispatch") == [(80, 4)]
    assert op._launch_geometries("combine") == [(80, 8)]


def test_combine_launches_the_preloaded_variant(monkeypatch):
    """combine(x, None, ids), the call ATOM makes, launches the combine variant
    the op preloads (``_default_variant``) under a key the preload built, so
    the first live call compiles nothing while its peers wait."""
    op = _bare_op(monkeypatch, combine_dtype=torch.bfloat16)
    op.cfg.tuning_table = None
    op._dev = torch.device("cpu")
    op._check_tensor_device = lambda name, t: None  # CPU tensors stand in
    mt, h, k = 64, 2048, 4
    op.shmem_disp_out_wts = torch.zeros(8 * mt * k)
    op.shmem_comb_out_tok = torch.zeros(mt * h, dtype=torch.int16)
    op.shmem_comb_out_wts = torch.zeros(mt * k)
    op._zero_row = torch.zeros(h, dtype=torch.bfloat16)
    op._combine_args = lambda *a, **kw: ()
    op._get_combine_jit = lambda key: key
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: None)
    preloads, launches = [], []
    monkeypatch.setattr(op_mod, "_preload_compiled", lambda fn, *a: preloads.append(fn))
    monkeypatch.setattr(
        op_mod.flyc,
        "compile",
        lambda fn, *a: launches.append(fn) or (lambda *b: launches.append(fn)),
    )
    variant = op._default_variant()
    assert variant.fast_path
    op._preload_geometries([], [variant])
    assert [key.variant for key in preloads] == [variant]
    x = torch.zeros(16, h, dtype=torch.bfloat16)
    for _ in range(2):
        op.combine(x, None, None, cur_tok=16)
    # the live calls launched the preloaded key, and nothing else compiled
    assert launches == preloads * 2 and len(preloads) == 1


class _RecordingOp:
    """Stand-in op that records what ``combine`` receives."""

    def __init__(self):
        self.calls = []

    def combine(self, input, weights, indices):
        self.calls.append((input, weights, indices))
        return "combined"


def test_mori_call_surface_forwards_combine_weights():
    """The handle hands ``combine``'s arguments to the op as they are: the
    weights are indexed by received row, as in mori's intra-node combine, so
    there is nothing to remap, and ``weights=None`` (what ATOM passes) stays
    ``None``."""
    op = _RecordingOp()
    handle = all2all._FlyDSLMoriCallSurface(op)
    x = torch.zeros(4, 8)
    ids = torch.zeros(4, 6, dtype=torch.int32)
    w = torch.zeros(32, 6)
    assert handle.combine(x, None, ids, block_num=64, warp_per_block=16) == "combined"
    assert handle.combine(x, w, ids) == "combined"
    without_weights, with_weights = op.calls
    assert [a is b for a, b in zip(without_weights, (x, None, ids))] == [True] * 3
    assert [a is b for a, b in zip(with_weights, (x, w, ids))] == [True] * 3


def test_combine_weights_must_cover_every_receive_slot(monkeypatch):
    """The combine kernel reads weights row i for the i-th received row, up to
    the receive-slot count, so a tensor with fewer rows (a caller's own
    [tokens, topk] routing rows, say) is refused instead of read out of
    bounds."""
    op = _bare_op(monkeypatch, combine_dtype=torch.bfloat16)
    op._check_tensor_device = lambda name, t: None  # CPU tensors stand in
    cfg = op.cfg
    slots, k = cfg.effective_max_recv, cfg.num_experts_per_token
    x = torch.zeros(5, cfg.combine_token_view_dim, dtype=torch.bfloat16)
    ids = torch.zeros(5, k, dtype=torch.int32)

    op._check_combine_inputs(x, None, ids, None)
    op._check_combine_inputs(x, torch.zeros(slots, k), ids, None)  # dispatch()'s
    with pytest.raises(ValueError, match="receive slots"):
        op._check_combine_inputs(x, torch.zeros(5, k), ids, None)
    with pytest.raises(ValueError, match="receive slots"):
        op._check_combine_inputs(x, torch.zeros(slots - 1, k), ids, None)
    with pytest.raises(ValueError, match="effective_max_recv"):
        op._check_combine_inputs(x, torch.zeros(slots, k + 1), ids, None)


class _HeapBuilt(Exception):
    """Raised by a stand-in heap factory: the op got past its group checks."""


@pytest.mark.parametrize("group_rank, group_size", [(1, 8), (0, 4)])
def test_op_refuses_a_group_of_another_rank_or_size(
    monkeypatch, group_rank, group_size
):
    """The op's rank and world size must be its group's: a mismatch is refused
    before any buffer is allocated, a matching group goes on to the heap."""
    cfg = op_mod.FlyDSLDispatchCombineConfig(
        rank=0,
        world_size=8,
        hidden_dim=2048,
        max_num_inp_token_per_rank=64,
        num_experts_per_rank=4,
        num_experts_per_token=4,
    )

    def no_heap(*args, **kwargs):
        raise _HeapBuilt

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(op_mod, "get_rocm_arch", lambda: "gfx950")
    monkeypatch.setattr(op_mod, "_make_heap", no_heap)
    monkeypatch.setattr(op_mod.dist, "get_rank", lambda group=None: group_rank)
    monkeypatch.setattr(op_mod.dist, "get_world_size", lambda group=None: group_size)
    with pytest.raises(ValueError, match="group rank/size"):
        op_mod.FlyDSLDispatchCombineIntraNodeOp(cfg, group=object())

    monkeypatch.setattr(op_mod.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(op_mod.dist, "get_world_size", lambda group=None: 8)
    with pytest.raises(_HeapBuilt):
        op_mod.FlyDSLDispatchCombineIntraNodeOp(cfg, group=object())


@pytest.mark.parametrize("shared", ["gm_payload_arena", "combine_input"])
def test_shared_mori_buffers_need_no_group(shared):
    """The buffers MegaMoE v2 shares between ops (a group-major payload arena,
    a combine input) live on mori's heap: an op with a group (HIP IPC buffers)
    rejects them before it allocates anything."""
    cfg = op_mod.FlyDSLDispatchCombineConfig(
        rank=0,
        world_size=8,
        hidden_dim=2048,
        max_num_inp_token_per_rank=64,
        num_experts_per_rank=4,
        num_experts_per_token=4,
    )
    with pytest.raises(ValueError, match="only supported without a group"):
        op_mod.FlyDSLDispatchCombineIntraNodeOp(
            cfg, group=object(), **{shared: object()}
        )


def test_group_major_arena_needs_mori_heap():
    """A group-major op on a heap with a group (HIP IPC) rejects the arena."""
    from types import SimpleNamespace

    with pytest.raises(ValueError, match="only supported without a group"):
        op_mod.FlyDSLDispatchGroupMajorOp(
            rank=0,
            world_size=8,
            hidden_dim=2048,
            max_tok_per_rank=64,
            experts_per_rank=4,
            topk=4,
            data_type=torch.float8_e4m3fn,
            unit_size=32,
            scale_dim=64,
            device=0,
            heap=SimpleNamespace(group="ep group", device=torch.device("cuda", 0)),
            payload_arena=object(),
        )


def test_group_major_heap_device_mismatch_refused():
    """A group-major op refuses a heap that is not on the op's device, before
    it allocates anything."""
    from types import SimpleNamespace

    with pytest.raises(ValueError, match="symmetric heap is on device"):
        op_mod.FlyDSLDispatchGroupMajorOp(
            rank=0,
            world_size=8,
            hidden_dim=2048,
            max_tok_per_rank=64,
            experts_per_rank=4,
            topk=4,
            data_type=torch.float8_e4m3fn,
            unit_size=32,
            scale_dim=64,
            device=1,
            heap=SimpleNamespace(group=None, device=torch.device("cuda", 0)),
        )


def test_resolve_device_matches_heap():
    """An explicit device is used as given, with or without a heap; a heap on
    another device is refused."""
    from types import SimpleNamespace

    heap = SimpleNamespace(device=torch.device("cuda", 3))
    assert op_mod._resolve_device(3, heap) == torch.device("cuda", 3)
    assert op_mod._resolve_device(3, None) == torch.device("cuda", 3)
    with pytest.raises(ValueError, match="symmetric heap is on device"):
        op_mod._resolve_device(2, heap)


def test_resolve_device_defaults_to_current_device(monkeypatch):
    """Without a device the op lives on the current device: a heap on the
    plain ``cuda`` device (no index) is that device, a heap on another device
    is refused."""
    from types import SimpleNamespace

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    assert op_mod._resolve_device(None, None) == torch.device("cuda", 2)
    heap = SimpleNamespace(device=torch.device("cuda"))
    assert op_mod._resolve_device(None, heap) == torch.device("cuda", 2)
    with pytest.raises(ValueError, match="symmetric heap is on device"):
        op_mod._resolve_device(None, SimpleNamespace(device=torch.device("cuda", 0)))
