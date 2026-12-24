# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU-only tests for IOD placement of a weight / scale whose storage is not
64 KiB aligned: it is moved to an aligned copy the caller's tensor is rebound
to, and left untouched when placement fails."""

import gc
import importlib.util
import sys
import weakref
from pathlib import Path

import pytest
import torch

_PATH = (
    Path(__file__).resolve().parents[1] / "aiter" / "ops" / "flydsl" / "iod_locality.py"
)


@pytest.fixture
def iod(monkeypatch):
    # Load the module on its own: importing aiter.ops.flydsl needs a build.
    spec = importlib.util.spec_from_file_location("_iod_locality_cpu", _PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    align = 4 * mod.GRAN

    def unfit(t):
        nbytes = t.numel() * t.element_size()
        if t.data_ptr() % align:
            return f"starts {t.data_ptr() % align} B past a 64 KiB boundary"
        if nbytes % (2 * mod.GRAN):
            return f"{nbytes} B is not whole 32 KiB granule pairs"
        return None

    placed = []

    def place(w, s, E, N, K):
        placed.append((w.data_ptr(), s.data_ptr(), E, N, K))
        return None if mod._fail else torch.zeros(4, dtype=torch.int32)

    monkeypatch.setattr(mod, "_storage_unfit", unfit)
    monkeypatch.setattr(mod, "_place", place)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    mod._fail = False
    mod._calls = placed
    return mod


def _misaligned(nbytes, skew, dtype=torch.uint8, shape=None):
    """A tensor of nbytes starting ``skew`` B past a 64 KiB boundary."""
    raw = torch.empty(nbytes + 2 * 65536, dtype=torch.uint8)
    off = (-raw.data_ptr()) % 65536 + skew
    t = raw[off : off + nbytes]
    t.copy_(torch.randint(0, 256, (nbytes,), dtype=torch.uint8))
    return t.view(dtype).view(shape or (-1,))


def test_aligned_copy(iod):
    src = _misaligned(3 * 65536, 2560, torch.int32, (4, 3 * 4096))
    out = iod._aligned_copy(src)
    assert out.data_ptr() % 65536 == 0
    assert out.shape == src.shape and out.dtype == src.dtype
    assert torch.equal(out, src)


def test_misaligned_scale_is_realigned_and_rebound(iod):
    # The DSpark draft shapes: w13 (32, 4608, 2560) at K 5120, scale (32, 144, 5120);
    # 4 experts here keep the test small, same N and K (whole granule pairs).
    E, N, K = 4, 4608, 5120
    w = torch.nn.Parameter(_misaligned(E * N * K // 2, 0, shape=(E, N, K // 2)), False)
    s = torch.nn.Parameter(
        _misaligned(E * N // 32 * K, 6656, shape=(E, N // 32, K)), False
    )
    w_ptr, s_bytes = w.data_ptr(), s.detach().clone()
    assert iod.place(w, s, E)
    assert w.data_ptr() == w_ptr
    assert s.data_ptr() % 65536 == 0
    assert torch.equal(s.detach(), s_bytes)
    assert iod._calls[-1][:2] == (w.data_ptr(), s.data_ptr())
    table, b_placed, g = iod.lookup(w, s, N, K, 256, 256)
    assert table is not None and b_placed == 1 and g == iod.GROUP
    assert iod.is_placed(w)


def test_misaligned_weight_is_realigned_and_rebound(iod):
    E, N, K = 4, 5120, 2304
    w = _misaligned(E * N * K // 2, 13312, shape=(E, N, K // 2))
    s = _misaligned(E * N // 32 * K, 0, shape=(E, N // 32, K))
    w_bytes, s_ptr = w.clone(), s.data_ptr()
    assert iod.place(w, s, E)
    assert w.data_ptr() % 65536 == 0 and s.data_ptr() == s_ptr
    assert torch.equal(w, w_bytes)
    assert iod.is_placed(w)


def test_lookup_rejects_partial_tiles(iod):
    E, N, K = 8, 1280, 2560
    w = _misaligned(E * N * K // 2, 0, shape=(E, N, K // 2))
    s = _misaligned(E * N // 32 * K, 0, shape=(E, N // 32, K))
    assert iod.place(w, s, E)
    assert iod.lookup(w, s, N, K, 256, 256)[1] == 1
    with pytest.raises(ValueError, match="tile_n"):
        iod.lookup(w, s, N, K, 512, 256)
    with pytest.raises(ValueError, match="tile_k"):
        iod.lookup(w, s, N, K, 256, 1024)


def test_registry_entry_lives_with_the_storages(iod):
    E, N, K = 4, 4608, 5120
    w = _misaligned(E * N * K // 2, 0, shape=(E, N, K // 2))
    s = _misaligned(E * N // 32 * K, 0, shape=(E, N // 32, K))
    assert iod.place(w, s, E)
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
    s = _misaligned(E * N // 32 * K, 0, shape=(E, N // 32, K))
    assert iod.place(w, s, E)
    s_view = s.view(torch.uint8)
    storage = weakref.ref(s.untyped_storage())
    del s
    gc.collect()
    assert storage() is not None
    assert iod.lookup(w, s_view, N, K, 256, 256)[1] == 1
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
    s = _misaligned(E * N // 32 * K, 2560, shape=(E, N // 32, K))
    ptrs = (w.data_ptr(), s.data_ptr())
    assert not iod.place(w, s, E)
    assert (w.data_ptr(), s.data_ptr()) == ptrs
    assert iod.lookup(w, s, N, K, 256, 256) == (None, 0, 0)


@pytest.mark.parametrize(
    "case", ["mxfp8", "2d", "experts", "short_scale", "flat_scale", "scale_dtype"]
)
def test_invalid_pair_never_reaches_placement(iod, case):
    # Both buffers still occupy whole granule pairs, even for the short scale.
    w = torch.randint(256, (8, 512, 256), dtype=torch.uint8)
    s = torch.randint(256, (8, 16, 512), dtype=torch.uint8)
    experts = 8
    if case == "mxfp8":
        w = w.view(torch.float8_e4m3fn)
        s = s[:, :, :256].contiguous()
    elif case == "2d":
        w = w.flatten(0, 1)
        experts = None
    elif case == "experts":
        experts = 4
    elif case == "short_scale":
        s = s[:, :, :256].contiguous()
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


def test_not_whole_granule_pairs_stays_unplaced(iod):
    # 1 x 4608 x 2528 weight bytes are not whole 32 KiB pairs: no copy can fix it.
    E, N, K = 1, 4608, 5056
    w = _misaligned(E * N * K // 2, 512, shape=(E, N, K // 2))
    s = _misaligned(E * N // 32 * K, 0, shape=(E, N // 32, K))
    ptrs = (w.data_ptr(), s.data_ptr())
    monkey_supported = iod.supported
    iod.supported = lambda *a, **k: True
    try:
        assert not iod.place(w, s, E)
    finally:
        iod.supported = monkey_supported
    assert (w.data_ptr(), s.data_ptr()) == ptrs
    assert not iod._calls


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


@pytest.fixture
def gfx1250(monkeypatch):
    fake = type(sys)("aiter.jit.utils.chip_info")
    fake.get_gfx = lambda: "gfx950"  # first target of a multi-arch build
    fake.get_gfx_runtime = lambda: "gfx1250"
    monkeypatch.setitem(sys.modules, "aiter.jit.utils.chip_info", fake)


@pytest.fixture
def shuffle(iod, gfx1250, monkeypatch):
    # Load the production shuffles without importing aiter's GPU extensions.
    from types import SimpleNamespace as NS

    monkeypatch.setenv("AITER_IOD_PLACE", "1")
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl", NS(iod_locality=iod))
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


def test_gugu_and_placement_use_live_gpu(shuffle, iod):
    w = torch.randint(256, (8, 512, 256), dtype=torch.uint8)
    s = torch.randint(256, (8 * 512, 16), dtype=torch.uint8)
    out, scale = shuffle.moe_shuffle_weight_scale(w, s, 8, True, True)
    assert iod.is_placed(out)
    # _place is stubbed, so its inputs must still be WMMA / n32k4, not CK.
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
