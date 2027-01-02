# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU tests for packing misaligned raw inputs into separate IOD buffers."""

import gc
import importlib.util
import sys
import weakref
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

_PATH = (
    Path(__file__).resolve().parents[1] / "aiter" / "ops" / "flydsl" / "iod_locality.py"
)


@pytest.fixture
def iod_runtime(monkeypatch):
    # Load the module on its own: importing aiter.ops.flydsl needs a build.
    spec = importlib.util.spec_from_file_location(
        "_iod_locality_cpu", _PATH, submodule_search_locations=[str(_PATH.parent)]
    )
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, mod)
    spec.loader.exec_module(mod)
    placed = []

    def pack(w, s, out_w, out_s, interleave):
        placed.append((w.data_ptr(), s.data_ptr(), interleave))
        mod.pack_reference(w, s, out_w, out_s, interleave)

    monkeypatch.setenv("AITER_MOE_IOD_ALIGN_CHECK", "1")
    monkeypatch.setattr(mod, "_runtime_ok", lambda device: True)
    monkeypatch.setattr(mod, "partition", lambda index: None)
    monkeypatch.setitem(
        sys.modules,
        "aiter.jit.utils.hip_runtime",
        SimpleNamespace(get_hip_runtime_version=lambda: (7, 17, 26405)),
    )
    monkeypatch.setattr(mod, "misaligned", lambda t: "offset" if mod._fail else None)
    monkeypatch.setattr(mod, "pack", pack)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    mod._fail = False
    mod._calls = placed
    return mod


@pytest.fixture
def iod(iod_runtime, monkeypatch):
    monkeypatch.setattr(
        iod_runtime, "contiguous_empty", lambda n, device: _misaligned(n, 0)
    )
    return iod_runtime


def _misaligned(nbytes, skew, dtype=torch.uint8, shape=None):
    """A tensor of nbytes starting ``skew`` B past a 64 KiB boundary."""
    raw = torch.empty(nbytes + 2 * 65536, dtype=torch.uint8)
    off = (-raw.data_ptr()) % 65536 + skew
    t = raw[off : off + nbytes]
    t.copy_(torch.randint(0, 256, (nbytes,), dtype=torch.uint8))
    return t.view(dtype).view(shape or (-1,))


@pytest.mark.parametrize("w_skew,s_skew", [(0, 6656), (13312, 0), (512, 2560)])
def test_misaligned_inputs_pack_into_separate_buffers(iod, w_skew, s_skew):
    E, N, K = 8, 512, 512
    w = _misaligned(E * N * K // 2, w_skew, shape=(E, N, K // 2))
    s = _misaligned(E * N * K // 32, s_skew, shape=(E, N, K // 32))
    before = [(t.data_ptr(), t.clone()) for t in (w, s)]
    out, scale = iod.place(w, s, E)
    for t, (ptr, contents) in zip((w, s), before):
        assert t.data_ptr() == ptr and torch.equal(t, contents)
    assert out.shape == w.shape and scale.shape == (E, N // 32, K)
    assert out.data_ptr() % 65536 == scale.data_ptr() % 65536 == 0
    assert len({t.untyped_storage().data_ptr() for t in (w, s, out, scale)}) == 4
    assert iod._calls == [(w.data_ptr(), s.data_ptr(), False)]
    assert iod.lookup(out, scale, N, K, 256, 256) == (1, iod.GROUP)
    assert iod.is_placed(out) and not iod.is_placed(w)


def test_lookup_rejects_partial_tiles(iod):
    E, N, K = 8, 1280, 2560
    w = _misaligned(E * N * K // 2, 0, shape=(E, N, K // 2))
    s = _misaligned(E * N // 32 * K, 0, shape=(E, N, K // 32))
    w, s = iod.place(w, s, E)
    assert iod.lookup(w, s, N, K, 256, 256)[0] == 1
    with pytest.raises(ValueError, match="tile_n"):
        iod.lookup(w, s, N, K, 512, 256)
    with pytest.raises(ValueError, match="tile_k"):
        iod.lookup(w, s, N, K, 256, 1024)


def test_registry_entry_lives_with_the_storages(iod):
    E, N, K = 4, 4608, 5120
    w = _misaligned(E * N * K // 2, 0, shape=(E, N, K // 2))
    s = _misaligned(E * N // 32 * K, 0, shape=(E, N, K // 32))
    w, s = iod.place(w, s, E)
    v = w.view(torch.int8)
    del w
    gc.collect()
    assert iod.is_placed(v)
    del v
    gc.collect()
    assert not iod._PLACED


def test_scale_lives_with_the_weight(iod):
    E, N, K = 4, 4608, 5120
    w = _misaligned(E * N * K // 2, 0, shape=(E, N, K // 2))
    s = _misaligned(E * N // 32 * K, 0, shape=(E, N, K // 32))
    w, s = iod.place(w, s, E)
    s_view = s.view(torch.uint8)
    storage = weakref.ref(s.untyped_storage())
    del s
    gc.collect()
    assert storage() is not None
    assert iod.lookup(w, s_view, N, K, 256, 256)[0] == 1
    del s_view
    gc.collect()
    assert storage() is not None and iod.is_placed(w)
    del w
    gc.collect()
    assert not iod._PLACED and storage() is None


def test_failed_placement_leaves_tensors_untouched(iod):
    iod._fail = True
    E, N, K = 4, 4608, 5120
    w = _misaligned(E * N * K // 2, 0, shape=(E, N, K // 2))
    s = _misaligned(E * N // 32 * K, 2560, shape=(E, N, K // 32))
    ptrs = (w.data_ptr(), s.data_ptr())
    assert not iod.place(w, s, E)
    assert (w.data_ptr(), s.data_ptr()) == ptrs
    assert iod.lookup(w, s, N, K, 256, 256) == (0, 0)


@pytest.mark.parametrize(
    "case", ["mxfp8", "2d", "experts", "short_scale", "flat_scale", "scale_dtype"]
)
def test_invalid_pair_never_reaches_placement(iod, case):
    # Both buffers still occupy whole granule pairs, even for the short scale.
    w = torch.randint(256, (8, 512, 256), dtype=torch.uint8)
    s = torch.randint(256, (8, 512, 16), dtype=torch.uint8)
    experts = 8
    if case == "mxfp8":
        w = w.view(torch.float8_e4m3fn)
        s = s[:, :, :8].contiguous()
    elif case == "2d":
        w = w.flatten(0, 1)
        experts = None
    elif case == "experts":
        experts = 4
    elif case == "short_scale":
        s = s[:, :, :8].contiguous()
    elif case == "flat_scale":
        s = s.flatten()
    elif case == "scale_dtype":
        s = s.to(torch.int32)
    before = [(t.data_ptr(), t.view(torch.uint8).clone()) for t in (w, s)]
    assert not iod.place(w, s, experts)
    assert not iod._calls and not iod.is_placed(w)
    for t, (ptr, contents) in zip((w, s), before):
        assert t.data_ptr() == ptr
        assert torch.equal(t.view(torch.uint8), contents)


def test_unsupported_shape_stays_unplaced(iod):
    # Split column with odd k-blocks has no balanced per-expert layout.
    E, N, K = 1, 1280, 640
    assert not iod.supported(N, K)
    w = _misaligned(E * N * K // 2, 512, shape=(E, N, K // 2))
    s = _misaligned(E * N // 32 * K, 0, shape=(E, N, K // 32))
    ptrs = (w.data_ptr(), s.data_ptr())
    assert not iod.place(w, s, E)
    assert (w.data_ptr(), s.data_ptr()) == ptrs
    assert not iod._calls


@pytest.mark.parametrize("E,N,K", [(1, 4608, 5120), (5, 5120, 2304)])
@pytest.mark.parametrize("scale_oom", [False, True])
def test_partial_scale_granule_pair_places(
    shuffle, iod_runtime, monkeypatch, E, N, K, scale_oom
):
    iod = iod_runtime
    calls = []

    def alloc(n, device):
        calls.append(n)
        if scale_oom and len(calls) == 2:
            return None
        return torch.full((n,), 0xCC, dtype=torch.uint8, device=device)

    real_empty = torch.empty

    def poisoned_empty(*args, **kwargs):
        t = real_empty(*args, **kwargs)
        if (
            scale_oom
            and t.dtype == torch.uint8
            and t.numel() == iod.scale_bytes(E, N, K)
        ):
            t.fill_(0xCC)
        return t

    monkeypatch.setattr(iod, "contiguous_empty", alloc)
    monkeypatch.setattr(torch, "empty", poisoned_empty)
    w = torch.randint(256, (E, N, K // 2), dtype=torch.uint8)
    s = torch.randint(256, (E * N, K // 32), dtype=torch.uint8)
    out, scale = shuffle.moe_shuffle_weight_scale(w, s, E, True, True)
    s_bytes = iod.scale_bytes(E, N, K)
    assert s_bytes > s.numel()
    assert calls == [w.numel(), s_bytes]
    assert out.shape == (E, N, K // 2) and scale.shape == (E, N // 32, K)
    assert scale.untyped_storage().nbytes() == s_bytes
    assert iod.lookup(out, scale, N, K, 256, 128) == (1, iod.GROUP)
    # Unused slots in the partial tail granule pair are zeroed; used slots match.
    ref_w = torch.empty_like(out)
    ref_s_buf = torch.zeros(s_bytes, dtype=torch.uint8)
    iod.pack_reference(w, s, ref_w, ref_s_buf, True)
    assert torch.equal(out, ref_w)
    assert torch.equal(iod.scale_slots(scale, E, N, K), ref_s_buf.view(-1, iod.SC_UNIT))


@pytest.fixture
def gfx1250(monkeypatch):
    fake = type(sys)("aiter.jit.utils.chip_info")
    fake.get_gfx = lambda: "gfx950"  # first target of a multi-arch build
    fake.get_gfx_runtime = lambda: "gfx1250"
    monkeypatch.setitem(sys.modules, "aiter.jit.utils.chip_info", fake)


@pytest.fixture
def shuffle(iod_runtime, gfx1250, monkeypatch):
    # Load the production shuffles without importing aiter's GPU extensions.
    from types import SimpleNamespace as NS

    monkeypatch.setenv("AITER_IOD_PLACE", "1")
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl", NS(iod_locality=iod_runtime))
    monkeypatch.setitem(sys.modules, "aiter.ops.moe_nvfp4_common", NS(scale_gs=None))
    monkeypatch.setitem(
        sys.modules,
        "aiter.jit.utils.build_targets",
        NS(is_gfx1250_family=lambda arch: arch.startswith("gfx1250")),
    )
    spec = importlib.util.spec_from_file_location(
        "_shuffle", _PATH.parents[1] / "shuffle.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("failure", ["weight", "scale", "both_scale_allocations"])
@pytest.mark.parametrize("gate_up", [False, True])
def test_contiguous_oom_fallback(shuffle, iod_runtime, monkeypatch, failure, gate_up):
    # Inject the HIP status on the failed call. Stand in for a successful
    # weight allocation with a CPU tensor and track its storage lifetime.
    iod = iod_runtime
    hip = sys.modules["aiter.jit.utils.hip_runtime"]
    cleared = []
    monkeypatch.setattr(
        hip,
        "load_hip_runtime",
        lambda: SimpleNamespace(
            hipExtMallocWithFlags=lambda *_: 2,  # hipErrorOutOfMemory
            hipGetLastError=lambda: cleared.append(True),
        ),
        raising=False,
    )
    allocate = iod.contiguous_empty
    calls, live, checked = [], [], []

    def fail_one(n, device):
        calls.append(n)
        if failure == "weight" or len(calls) == 2:
            return allocate(n, device)
        buf = torch.empty(n, dtype=torch.uint8)
        live.append(weakref.ref(buf.untyped_storage()))
        return buf

    monkeypatch.setattr(iod, "contiguous_empty", fail_one)
    monkeypatch.setattr(iod, "misaligned", lambda t: checked.append(t.numel()))
    w = torch.randint(256, (1, 4096, 128), dtype=torch.uint8)
    s = torch.randint(256, (4096, 8), dtype=torch.uint8)
    args = (w, s, 1, gate_up, gate_up)
    expected = shuffle.moe_shuffle_weight_scale(*args, allow_relayout=False)
    stock_weight = shuffle.moe_shuffle_weight

    def check_released(*args, **kwargs):
        assert all(ref() is None for ref in live)
        return stock_weight(*args, **kwargs)

    monkeypatch.setattr(shuffle, "moe_shuffle_weight", check_released)
    if failure == "both_scale_allocations":
        empty = torch.empty

        def fail_scale(size, *args, **kwargs):
            if size == s.numel():
                raise torch.OutOfMemoryError("ordinary scale")
            return empty(size, *args, **kwargs)

        monkeypatch.setattr(torch, "empty", fail_scale)

    out, scale = shuffle.moe_shuffle_weight_scale(*args)
    assert calls == ([w.numel()] if failure == "weight" else [w.numel(), s.numel()])
    assert cleared == [True]
    if failure == "scale":
        assert checked == [w.numel()]
        assert live[0]() is out.untyped_storage()
        assert scale.untyped_storage().nbytes() == s.numel()
        assert iod.lookup(out, scale, 4096, 256, 256, 128) == (1, iod.GROUP)
        ref_w, ref_s = torch.empty_like(out), torch.empty_like(scale)
        iod.pack_reference(w, s, ref_w, ref_s, gate_up)
        assert torch.equal(out, ref_w) and torch.equal(scale, ref_s)
        scale_ref = weakref.ref(scale.untyped_storage())
        del scale
        assert scale_ref() is not None
        del out
        gc.collect()
        assert not iod._PLACED and live[0]() is None and scale_ref() is None
    else:
        assert not iod._calls and not iod._PLACED
        assert torch.equal(out, expected[0]) and torch.equal(scale, expected[1])


@pytest.mark.parametrize("rc", [1, 0], ids=["invalid_value", "null_on_success"])
def test_contiguous_non_oom_errors_propagate(shuffle, iod_runtime, monkeypatch, rc):
    hip = sys.modules["aiter.jit.utils.hip_runtime"]
    monkeypatch.setattr(
        hip,
        "load_hip_runtime",
        lambda: SimpleNamespace(
            hipExtMallocWithFlags=lambda *_: rc,
        ),
        raising=False,
    )
    w = torch.empty((1, 4096, 128), dtype=torch.uint8)
    s = torch.empty((4096, 8), dtype=torch.uint8)
    with pytest.raises(MemoryError, match=f"hipError {rc}"):
        shuffle.moe_shuffle_weight_scale(w, s, 1)
    assert not iod_runtime._calls and not iod_runtime._PLACED


def test_gugu_and_placement_use_live_gpu(shuffle, iod):
    w = torch.randint(256, (8, 512, 256), dtype=torch.uint8)
    s = torch.randint(256, (8 * 512, 16), dtype=torch.uint8)
    out, scale = shuffle.moe_shuffle_weight_scale(w, s, 8, True, True)
    assert iod.is_placed(out)
    assert iod._calls == [(w.data_ptr(), s.data_ptr(), True)]
    out, scale = shuffle.moe_shuffle_weight_scale(
        w, s, 8, True, True, allow_relayout=False
    )
    assert not iod.is_placed(out) and len(iod._calls) == 1
    assert torch.equal(out, shuffle.shuffle_weight(shuffle.interleave_gate_up_rows(w)))
    assert torch.equal(scale, shuffle.shuffle_scale_n32k4(s, 8, True, True))


@pytest.mark.parametrize("fp8", [False, True])
def test_shuffle_only_for_2d_fp4_and_mxfp8(shuffle, iod, fp8):
    w = torch.randint(256, (8, 512, 256), dtype=torch.uint8)
    if fp8:
        w = w.view(torch.float8_e4m3fn)
    else:
        w = w.flatten(0, 1).view(torch.float4_e2m1fn_x2)
    s = torch.randint(256, (8 * 512, 8 if fp8 else 16), dtype=torch.uint8)
    out, scale = shuffle.moe_shuffle_weight_scale(w, s, 8)
    assert not iod._calls and not iod.is_placed(out)
    assert torch.equal(
        out.view(torch.uint8), shuffle.shuffle_weight(w).view(torch.uint8)
    )
    assert torch.equal(scale, shuffle.shuffle_scale_n32k4(s, 8))


def test_switch_turns_placement_off(iod, gfx1250, monkeypatch):
    monkeypatch.setenv("AITER_IOD_PLACE", "0")
    assert iod.mode() == 0


@pytest.mark.parametrize("value", [None, "1"])
def test_placement_on_by_default(iod, gfx1250, monkeypatch, value):
    if value is None:
        monkeypatch.delenv("AITER_IOD_PLACE", raising=False)
    else:
        monkeypatch.setenv("AITER_IOD_PLACE", value)
    assert iod.mode() == 1


def test_live_w13_mask_scoped_by_device_geometry_stage_and_storage(iod_runtime):
    il = iod_runtime
    device = torch.device("cpu")
    w = torch.empty((2, 4), device=device)
    s = torch.empty((2, 1), device=device)
    phase = torch.zeros(1, dtype=torch.int32, device=device)

    def mask():
        return il.live_layout_mask(device, 2, 512, 256)

    assert mask() == 0
    w2 = w.clone()
    il.register(w2, s, 512, 256, phase=phase, w13=False)
    assert mask() == 0
    il.register(w, s, 512, 256, w13=True)
    assert mask() == 1
    assert il.live_layout_mask(device, 1, 512, 256) == 0
    assert il.live_layout_mask(device, 2, 256, 512) == 0
    assert il.live_layout_mask(torch.device("meta"), 2, 512, 256) == 0
    loc = w.clone()
    il.register(loc, s, 512, 256, phase=phase, w13=True)
    assert mask() == 3
    alias = w.view(-1)
    del w
    gc.collect()
    assert mask() == 3
    del alias
    gc.collect()
    assert mask() == 2
    del loc
    gc.collect()
    assert mask() == 0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
