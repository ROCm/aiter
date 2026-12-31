# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""CPU tests of the IOD-placed MoE weight layout (aiter.ops.flydsl.iod_locality):
unit addresses and homes, the packer against the stock shuffles, reading and
writing placed experts in the stock layout, and the kernels' schedule."""

import gc
import sys
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from aiter.ops.flydsl import iod_locality as il
from aiter.ops.flydsl.kernels.iod.compact_math import (
    column_plan,
    compact_units,
    origin_half,
)
from aiter.ops.shuffle import (
    interleave_gate_up_rows,
    shuffle_scale_n32k4,
    shuffle_weight,
)

# Per-expert (N, K) of the gfx1250 tuned MXFP4 MoE stages that have a layout:
# DSv4 / DSR1 / gpt-oss / Kimi K3 / Qwen3.8 / MiniMax M3, stage 1 then 2.
SHAPES = [
    (4608, 5120),
    (5120, 2304),
    (4096, 7168),
    (7168, 2048),
    (6144, 3072),
    (3072, 3072),
    (3584, 3072),
    (1280, 2560),
    (2560, 640),
    (6144, 6144),
    (6144, 768),
]


def _ternary(c, a, b):
    return a if c else b


def _alloc_scale(E, N, K, device, fill):
    """Allocate scale_bytes(E, N, K) backing storage and its [E, N/32, K] view."""
    buf = torch.full((il.scale_bytes(E, N, K),), fill, dtype=torch.uint8, device=device)
    return buf, buf[: E * (N // 32) * K].view(E, N // 32, K)


def _stock_units(ref_w, ref_s, E, N, K):
    nc, ka = N // il.UNIT_N, K // il.UNIT_K
    ref_b = (
        ref_w.reshape(E, nc, 16, ka, 1024).permute(0, 1, 3, 2, 4).reshape(-1, il.GRAN)
    )
    ref_sc = (
        ref_s.reshape(E, nc, 8, ka, 128).permute(0, 1, 3, 2, 4).reshape(-1, il.SC_UNIT)
    )
    return ref_b, ref_sc


def _home(off):
    """home(addr) = a14 ^ a17 ^ a20 ^ a23 ^ a26 from a 128 MiB-aligned origin."""
    off = np.asarray(off)
    return ((off >> 14) ^ (off >> 17) ^ (off >> 20) ^ (off >> 23) ^ (off >> 26)) & 1


def _unit_domains(E, N, K):
    nc, ka = N // il.UNIT_N, K // il.UNIT_K
    cdom = il.column_domains(nc)
    a = np.arange(ka)
    dom = np.where(cdom[:, None] >= 0, cdom[:, None], a[None, :] & 1)
    return np.broadcast_to(dom, (E, nc, ka)).reshape(-1)


@pytest.mark.parametrize("group", [1, 2, 4, 8])
def test_column_domains_balance(group):
    for nc in range(1, 41):
        dom = il.column_domains(nc, group)
        assert int((dom == 0).sum()) == int((dom == 1).sum()), (nc, group, dom)
        assert int((dom < 0).sum()) == nc % 2
        if nc % (2 * group) == 0:
            assert (dom == (np.arange(nc) // group) % 2).all()


@pytest.mark.parametrize("E", [1, 4])
@pytest.mark.parametrize("N,K", SHAPES)
def test_every_unit_homed_on_its_domain(N, K, E):
    nu = E * (N // il.UNIT_N) * (K // il.UNIT_K)
    s_slots = il.scale_bytes(E, N, K) // il.SC_UNIT
    b_slot, s_slot = il.unit_slots(E, N, K)
    # B fills exact granule pairs; scales fit within scale_bytes(E, N, K).
    assert np.array_equal(np.sort(b_slot), np.arange(nu))
    assert np.unique(s_slot).size == nu
    assert int(s_slot.min()) == 0 and int(s_slot.max()) < s_slots
    # Domain d's units on home d ^ 1, the domains split as column_domains does.
    dom = _unit_domains(E, N, K)
    assert (_home(b_slot * il.GRAN) == dom ^ 1).all()
    assert (_home(s_slot * il.SC_UNIT) == dom ^ 1).all()


@pytest.mark.parametrize("N,K", SHAPES)
def test_kernel_scalar_addresses_match_host(N, K):
    E = 3
    nc, ka = N // il.UNIT_N, K // il.UNIT_K
    b_slot, s_slot = il.unit_slots(E, N, K)
    rng = np.random.default_rng(N * 7 + K)
    for i in rng.choice(b_slot.size, min(256, b_slot.size), replace=False):
        e, c, a = int(i) // (nc * ka), int(i) // ka % nc, int(i) % ka
        d, q, u = compact_units(column_plan(e, c, nc, ka, _ternary), a, ka, _ternary)
        qs = u >> 4
        assert (q << 15) + (origin_half(q, d) << 14) == b_slot[i] * il.GRAN
        s_off = (qs << 15) + (origin_half(qs, d) << 14) + ((u & 15) << 10)
        assert s_off == s_slot[i] * il.SC_UNIT


@pytest.mark.parametrize(
    "N,K,E", [(1280, 2560, 1), (2560, 640, 3), (3584, 1024, 2), (5120, 2304, 5)]
)
@pytest.mark.parametrize("gate_up", [False, True])
def test_pack_matches_stock_shuffles(N, K, E, gate_up):
    w, s, ref_w, ref_s = _raw_and_stock(E, N, K, gate_up, N + K + E + gate_up)
    out_w = torch.empty_like(w)
    # Carve from a non-zero storage_offset to pin offset-aware slot views.
    raw = torch.full((il.scale_bytes(E, N, K) + 4096,), 0x77, dtype=torch.uint8)
    out_s = raw[4096 : 4096 + s.numel()].view(E, N // 32, K)
    il.pack_reference(w, s, out_w, out_s, interleave=gate_up, chunk_bytes=1 << 20)
    ref_b, ref_sc = _stock_units(ref_w, ref_s, E, N, K)
    b_slot, s_slot = (torch.from_numpy(x) for x in il.unit_slots(E, N, K))
    assert torch.equal(out_w.reshape(-1, il.GRAN)[b_slot], ref_b)
    assert torch.equal(raw[4096:].view(-1, il.SC_UNIT)[s_slot], ref_sc)
    assert (raw[:4096] == 0x77).all()
    with pytest.raises(ValueError, match="contiguous"):
        il.pack_reference(w, s, out_w, out_s.transpose(1, 2), interleave=gate_up)
    if il.scale_bytes(E, N, K) > s.numel():
        short_s = torch.empty((E, N // 32, K), dtype=torch.uint8)
        with pytest.raises(ValueError, match="needs .* B of storage"):
            il.pack_reference(w, s, out_w, short_s, interleave=gate_up)
        tight = torch.empty(il.scale_bytes(E, N, K), dtype=torch.uint8)
        shifted_short = tight[4096 : 4096 + s.numel()].view(E, N // 32, K)
        with pytest.raises(ValueError, match="needs .* B of storage"):
            il.pack_reference(w, s, out_w, shifted_short, interleave=gate_up)


@pytest.mark.parametrize("N,K,E", [(2560, 640, 3), (5120, 2304, 5)])
@pytest.mark.parametrize("gate_up", [False, True])
def test_loc1_partial_scale_granule_pair(monkeypatch, N, K, E, gate_up):
    from aiter.ops import shuffle as shuf
    from aiter.ops.flydsl import iod_loc1

    monkeypatch.setattr(il, "_PLACED", {})
    # Run the real _storage_unfit and aligned_empty without importing flydsl.compiler.
    probe_mod = SimpleNamespace(probe_windows=lambda *_: (0, 1, 0, 0), WIN=256 << 10)
    monkeypatch.setitem(
        sys.modules, "aiter.ops.flydsl.kernels.iod.probe_loc1", probe_mod
    )
    real_new_empty = torch.Tensor.new_empty

    def poisoned_new_empty(self, *args, **kwargs):
        t = real_new_empty(self, *args, **kwargs)
        if t.dtype == torch.uint8:
            t.fill_(0xCC)
        return t

    monkeypatch.setattr(torch.Tensor, "new_empty", poisoned_new_empty)

    w, s, ref_w, ref_s = _raw_and_stock(E, N, K, gate_up, N * 3 + K + E + gate_up)
    rng = np.random.default_rng(N + K + E)
    probed = []

    def probe(t):
        ph = rng.integers(0, 2, t.nbytes // iod_loc1.PAGE + 2)
        probed.append((t.nbytes, ph, (t.data_ptr() % iod_loc1.PAGE) // (2 * il.GRAN)))
        assert t.nbytes % (2 * iod_loc1.GRAN) == 0
        return ph, 0, np.ones(1), [0]

    monkeypatch.setattr(shuf, "get_gfx_runtime", lambda: "gfx1250")
    monkeypatch.setattr(iod_loc1, "_probe", probe)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    pw, ps = iod_loc1.try_place(w, s, E, gate_up)
    assert [n for n, _, _ in probed] == [w.numel(), il.scale_bytes(E, N, K)]
    assert pw.shape == (E, N, K // 2) and ps.shape == (E, N // 32, K)
    assert pw.data_ptr() % (4 * il.GRAN) == 0 and ps.data_ptr() % (4 * il.GRAN) == 0
    assert il.lookup(pw, ps, N, K, 256, 128) == (2, il.GROUP)
    assert il.live_layout_mask(pw.device, E, N, K) == (2 if gate_up else 0)
    lay = iod_loc1.Layout(E, N, K)
    exp_tab = torch.from_numpy(
        np.ascontiguousarray(
            iod_loc1.table(lay, probed[0][1], probed[0][2], probed[1][1], probed[1][2])
        ).reshape(-1)
    )
    assert torch.equal(il.phase_table(pw), exp_tab)
    dom, lu = lay.dom.reshape(-1), lay.lu.reshape(-1)
    b_slot = 2 * lu + iod_loc1.granule_bit(dom, lu, probed[0][1], probed[0][2])
    sg = lu // il.SC_PER_GRAN
    s_slot = (
        2 * sg + iod_loc1.granule_bit(dom, sg, probed[1][1], probed[1][2])
    ) * il.SC_PER_GRAN + (lu & (il.SC_PER_GRAN - 1))
    ref_b, ref_sc = _stock_units(ref_w, ref_s, E, N, K)
    slots = il.scale_slots(ps, E, N, K)
    assert torch.equal(pw.reshape(-1, il.GRAN)[torch.from_numpy(b_slot)], ref_b)
    assert torch.equal(slots[torch.from_numpy(s_slot)], ref_sc)
    used = {int(x) for x in s_slot}
    unused = [i for i in range(slots.shape[0]) if i not in used]
    assert unused and all(int(slots[i].sum()) == 0 for i in unused)
    # Refusal control: probe_windows returning None makes real _storage_unfit reject.
    probe_mod.probe_windows = lambda *_: None
    assert iod_loc1.try_place(w, s, E, gate_up) is None


def _raw_and_stock(E, N, K, gate_up, seed):
    g = torch.Generator().manual_seed(seed)
    w = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, generator=g)
    s = torch.randint(0, 256, (E, N, K // 32), dtype=torch.uint8, generator=g)
    ref_w = shuffle_weight(
        interleave_gate_up_rows(w) if gate_up else w, layout=(16, 16)
    )
    ref_s = shuffle_scale_n32k4(s, E, is_guinterleave=gate_up, gate_up=gate_up)
    return w, s, ref_w, ref_s


def _check_experts_round_trip(monkeypatch, pw, ps, ref_w, ref_s, expected=None):
    """read_experts gives the stock experts; after write_experts of permuted
    stock experts, every expert reads back permuted, and the placement equals
    ``expected(perm)`` (the permuted experts placed) when given. Exercises both
    default ``_CHUNK_BYTES`` and forced multi-chunk boundaries."""
    E = ref_w.shape[0]
    empty = torch.empty(0, dtype=torch.long)
    il.read_experts(pw, ps, empty, ref_w[:0].clone(), ref_s[:0].clone())
    il.write_experts(pw, ps, empty, ref_w[:0], ref_s[:0])
    pick = torch.arange(E - 1).flip(0) if E > 3 else torch.tensor([E - 1, 0])
    out_w = torch.empty((len(pick), *ref_w.shape[1:]), dtype=ref_w.dtype)
    out_s = torch.empty((len(pick), *ref_s.shape[1:]), dtype=ref_s.dtype)
    il.read_experts(pw, ps, pick, out_w, out_s)
    assert torch.equal(out_w, ref_w[pick])
    assert torch.equal(out_s, ref_s[pick])
    every = torch.arange(E)
    perm = every.flip(0)
    il.write_experts(pw, ps, perm, ref_w, ref_s)
    back_w, back_s = torch.empty_like(ref_w), torch.empty_like(ref_s)
    il.read_experts(pw, ps, every, back_w, back_s)
    assert torch.equal(back_w, ref_w[perm])
    assert torch.equal(back_s, ref_s[perm])
    N, K = ref_w.shape[1], ref_w.shape[2] * 2
    if expected is not None:
        exp_w, exp_s = expected(perm)
        assert torch.equal(pw, exp_w)
        assert torch.equal(il.scale_slots(ps, E, N, K), il.scale_slots(exp_s, E, N, K))
    # Forced multi-chunk round-trip (with partial tail when E > 3).
    want_step = 2 if E > 3 else 1
    expert_bytes = ref_w.shape[1] * ref_w.shape[2]
    chunk = want_step * expert_bytes
    assert il._experts_per_chunk(expert_bytes // il.GRAN, 0) == 1
    if want_step > 1:
        assert (
            il._experts_per_chunk(expert_bytes // il.GRAN, chunk - 1) == want_step - 1
        )
    with monkeypatch.context() as mp:
        mp.setattr(il, "_CHUNK_BYTES", chunk)
        assert il._experts_of(pw, ps, pick, out_w, out_s)[2] == want_step
        out_w.zero_()
        out_s.zero_()
        il.read_experts(pw, ps, pick, out_w, out_s)
        assert torch.equal(out_w, ref_w[perm[pick]])
        assert torch.equal(out_s, ref_s[perm[pick]])
        il.write_experts(pw, ps, every, ref_w, ref_s)
        back_w.zero_()
        back_s.zero_()
        il.read_experts(pw, ps, every, back_w, back_s)
        assert torch.equal(back_w, ref_w)
        assert torch.equal(back_s, ref_s)
        if expected is not None:
            exp_w, exp_s = expected(every)
            assert torch.equal(pw, exp_w)
            assert torch.equal(
                il.scale_slots(ps, E, N, K), il.scale_slots(exp_s, E, N, K)
            )


@pytest.mark.parametrize("N,K", [(1280, 2560), (2560, 640), (4608, 5120)])
@pytest.mark.parametrize("gate_up", [False, True])
def test_compact_experts_in_stock_layout(monkeypatch, N, K, gate_up):
    E = 5
    w, s, ref_w, ref_s = _raw_and_stock(E, N, K, gate_up, N + K)

    def place(w, s):
        out_w = torch.empty_like(w)
        _, out_s = _alloc_scale(E, N, K, "cpu", 0)
        il.pack_reference(w, s, out_w, out_s, interleave=gate_up)
        return out_w, out_s

    pw, ps = place(w, s)
    il.register(pw, ps, N, K, w13=gate_up)
    _check_experts_round_trip(
        monkeypatch, pw, ps, ref_w, ref_s, lambda p: place(w[p], s[p])
    )


@pytest.mark.parametrize("N,K,gate_up", [(5120, 2304, False), (4608, 5120, True)])
def test_partial_granule_pair_experts_round_trip(monkeypatch, N, K, gate_up):
    """E=25 partial-pair read_experts / write_experts including tail expert e=24."""
    monkeypatch.setattr(il, "_PLACED", {})
    E = 25
    w, s, ref_w, ref_s = _raw_and_stock(E, N, K, gate_up, N + K + E)
    pw = torch.empty_like(w)
    s_buf, ps = _alloc_scale(E, N, K, "cpu", 0)
    il.pack_reference(w, s, pw, ps, interleave=gate_up)
    il.register(pw, ps, N, K, w13=gate_up)

    _, s_slot = il.unit_slots(E, N, K)
    assert int(s_slot.max()) >= s.numel() // il.SC_UNIT
    used = {int(x) for x in s_slot}
    unused = [i for i in range(s_buf.numel() // il.SC_UNIT) if i not in used]
    assert unused

    pick = torch.tensor([E - 1, 0, E - 2])
    out_w = torch.empty((len(pick), N, K // 2), dtype=torch.uint8)
    out_s = torch.empty((len(pick), N // 32, K), dtype=torch.uint8)
    il.read_experts(pw, ps, pick, out_w, out_s)
    assert torch.equal(out_w, ref_w[pick])
    assert torch.equal(out_s, ref_s[pick])

    # Swap tail expert e=24 with e=0 in place and verify readback and zero tail.
    swap = torch.tensor([0, E - 1])
    il.write_experts(pw, ps, swap, ref_w[swap.flip(0)], ref_s[swap.flip(0)])
    back_w = torch.empty((2, N, K // 2), dtype=torch.uint8)
    back_s = torch.empty((2, N // 32, K), dtype=torch.uint8)
    il.read_experts(pw, ps, swap, back_w, back_s)
    assert torch.equal(back_w, ref_w[swap.flip(0)])
    assert torch.equal(back_s, ref_s[swap.flip(0)])
    slots = il.scale_slots(ps, E, N, K)
    assert all(int(slots[i].sum()) == 0 for i in unused)


def test_experts_refuse_unplaced_pair():
    N, K, E = 2560, 640, 2
    w, s, ref_w, ref_s = _raw_and_stock(E, N, K, False, 0)
    pw = torch.empty_like(w)
    _, ps = _alloc_scale(E, N, K, "cpu", 0)
    il.pack_reference(w, s, pw, ps)
    il.register(pw, ps, N, K, w13=False)
    one = torch.tensor([0])
    out_w, out_s = ref_w[:1].clone(), ref_s[:1].clone()
    for weight, scale in ((ref_w, ref_s), (pw, ref_s)):
        with pytest.raises(ValueError, match="not IOD-placed together"):
            il.read_experts(weight, scale, one, out_w, out_s)
        with pytest.raises(ValueError, match="not IOD-placed together"):
            il.write_experts(weight, scale, one, out_w, out_s)
    # Same byte count, wrong shape.
    flat_w = out_w.view(1, 2 * N, K // 4)
    flat_s = out_s.view(1, N, K // 32)
    for io in (il.read_experts, il.write_experts):
        with pytest.raises(ValueError, match="experts take"):
            io(pw, ps, one, flat_w, out_s)
        with pytest.raises(ValueError, match="experts take"):
            io(pw, ps, one, out_w, flat_s)
        with pytest.raises(ValueError, match="experts take"):
            io(pw, ps, one, out_w, out_s[:, :1])


@pytest.mark.parametrize("N,K", [(1280, 2560), (2560, 640), (4608, 5120), (768, 8192)])
@pytest.mark.parametrize("gate_up", [False, True])
def test_loc1_experts_in_stock_layout(monkeypatch, N, K, gate_up):
    from aiter.ops import shuffle as shuf
    from aiter.ops.flydsl import iod_loc1

    E = 5
    raw_w, raw_s, ref_w, ref_s = _raw_and_stock(E, N, K, gate_up, N * K)
    rng = np.random.default_rng(N + K)
    phases = {}

    def probe(t):
        pages = t.nbytes // iod_loc1.PAGE + 2
        phase = phases.setdefault(t.nbytes, rng.integers(0, 2, pages))
        return phase, 0, np.ones(1), [0]

    monkeypatch.setattr(shuf, "get_gfx_runtime", lambda: "gfx1250")
    monkeypatch.setattr(iod_loc1, "_probe", probe)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    monkeypatch.setattr(iod_loc1, "_storage_unfit", lambda t: None)
    pw, ps = iod_loc1.try_place(raw_w, raw_s, E, gate_up)
    assert not torch.equal(pw, ref_w)
    _check_experts_round_trip(monkeypatch, pw, ps, ref_w, ref_s)

    key, one = pw.data_ptr(), torch.tensor([0])
    assert key in il._UNIT_INDEX
    out_w, out_s = ref_w[:1].clone(), ref_s[:1].clone()
    # Re-registering as Compact drops the cached LOC1 device index.
    il.register(pw, ps, N, K, w13=gate_up)
    assert key not in il._UNIT_INDEX
    il.read_experts(pw, ps, one, out_w, out_s)
    assert key not in il._UNIT_INDEX
    # Freeing the weight drops its cached device index with its entry.
    pw2, ps2 = iod_loc1.try_place(raw_w, raw_s, E, gate_up)
    key2 = pw2.data_ptr()
    assert key2 not in il._UNIT_INDEX
    il.read_experts(pw2, ps2, one, out_w, out_s)
    assert key2 in il._UNIT_INDEX
    del pw, ps, pw2, ps2
    gc.collect()
    assert key2 not in il._UNIT_INDEX


def test_weight_and_scale_lifetime(monkeypatch):
    """The registry pins the scale only as long as a weight alias survives."""
    # Scale down the 1080 MiB weight and its 67.5 MiB scales by 1024.
    monkeypatch.setattr(il, "PERIOD", 128 << 10)
    monkeypatch.setattr(il, "_PLACED", {})
    monkeypatch.setenv("AITER_MOE_IOD_ALIGN_CHECK", "1")
    monkeypatch.setattr(
        il,
        "contiguous_empty",
        lambda n, device: torch.empty(n, dtype=torch.uint8, device=device),
    )
    checked = []
    monkeypatch.setattr(il, "misaligned", lambda x: checked.append(x.numel()))
    size = 1080 << 10
    weight, scale = il._storage(size, size // 16, "cpu")
    assert weight.untyped_storage() is not scale.untyped_storage()
    assert checked == [size, size // 16]

    key = weight.data_ptr()
    scale_ref = weakref.ref(scale)
    il.register(weight, scale, 4608, 5120)
    alias = weight.detach()
    del weight, scale
    gc.collect()
    assert il.is_placed(alias) and scale_ref() is not None
    del alias
    gc.collect()
    assert key not in il._PLACED
    assert scale_ref() is None


def test_runtime_and_partition_gate(monkeypatch, tmp_path):
    from aiter.jit.utils import hip_runtime

    class FakeHip:
        def hipDeviceGetPCIBusId(self, buf, length, device):
            buf.value = b"0000:0A:00.0"
            return 0

    def sysfs(compute, memory):
        d = tmp_path / "0000:0a:00.0"
        d.mkdir(exist_ok=True)
        (d / "current_compute_partition").write_text(compute + "\n")
        (d / "current_memory_partition").write_text(memory + "\n")
        il.partition.cache_clear()

    monkeypatch.setattr(hip_runtime, "load_hip_runtime", FakeHip)
    monkeypatch.setattr(hip_runtime, "get_hip_runtime_version", lambda: (7, 17, 26405))
    monkeypatch.setattr(il, "_SYSFS_PCI", str(tmp_path))
    monkeypatch.setattr(il, "_WARNED", set())
    monkeypatch.setattr(il, "_NOTED", set())
    sysfs("spx", "nps1")
    assert il.partition(0) == ("SPX", "NPS1") and il._runtime_ok("cuda:0")
    sysfs("CPX", "NPS4")
    assert not il._runtime_ok("cuda:0")
    # An unreadable partition (no sysfs in the container) places anyway.
    monkeypatch.setattr(il, "_SYSFS_PCI", str(tmp_path / "missing"))
    il.partition.cache_clear()
    assert il.partition(0) is None and il._runtime_ok("cuda:0")
    monkeypatch.setattr(hip_runtime, "get_hip_runtime_version", lambda: (7, 16, 26315))
    assert not il._runtime_ok("cuda:0")
    il.partition.cache_clear()


def test_probe_sample_catches_any_offset():
    for pages in (1, 31, 64, 610):
        head, tail = il.probe_sample(pages)
        p = np.concatenate([head, tail])
        assert p.size == np.unique(p).size == min(pages, 64)
        assert p.min() == 0 and p.max() < pages
    # An origin s pages into its 128 MiB period breaks more of the first 32
    # pages' phases than the check tolerates (a sixteenth).
    head, _ = il.probe_sample(610)
    phase = lambda q: ((q >> 2) ^ (q >> 5) ^ 1) & 1
    for s in range(1, 64):
        assert int((phase(head + s) != phase(head)).sum()) * 16 > head.size, s


def test_align_check_switch(monkeypatch):
    monkeypatch.delenv("AITER_MOE_IOD_ALIGN_CHECK", raising=False)
    assert not il.align_check_enabled()
    monkeypatch.setenv("AITER_MOE_IOD_ALIGN_CHECK", "1")
    assert il.align_check_enabled()


def test_placed_tdm_counts():
    from aiter.ops.flydsl.kernels.mxfp4_preshuffle_gfx1250_tdm import (
        placed_tdm_counts_fit as fit,
    )

    for n_piece in (1, 2, 4, 8):
        assert fit(4, 2, False, n_piece)  # B / B-scale on waves 2, 3 only
        assert fit(4, 2, True, n_piece)  # As prologue: TDM_PER 1
        assert fit(1, 1, False, n_piece) and fit(2, 1, False, n_piece)
    # Two waves sharing all four tensors: wave 1 issues only A and A-scale.
    assert not fit(2, 2, False, 1) and fit(2, 2, False, 2)
    # Four waves per tensor: waves past the boxes issue two of four loads.
    assert not fit(4, 4, False, 2) and fit(4, 4, False, 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize(
    "N,K,E",
    [
        (4608, 5120, 4),
        (4608, 5120, 25),
        (5120, 2304, 8),
        (5120, 2304, 25),
        (3584, 1024, 32),
    ],
)
@pytest.mark.parametrize("gate_up", [False, True])
def test_gpu_pack_matches_reference(N, K, E, gate_up):
    _check_gpu_pack(N, K, E, gate_up)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_gpu_pack_reuses_launcher(monkeypatch):
    """An odd k-block count and a split column must use the same executable."""
    from aiter.ops.flydsl.kernels import tensor_shim
    from aiter.ops.flydsl.kernels.iod.pack import build_pack

    _check_gpu_pack(2048, 384, 4, True)

    def unexpected_compile(*args, **kwargs):
        pytest.fail("changing the shape and row order recompiled the IOD packer")

    monkeypatch.setattr(tensor_shim, "_compile_and_run", unexpected_compile)
    # Clearing the factory cache would force JIT for the rest of the process.
    # Also catch a second disk lookup or export on the AOT path.
    monkeypatch.setattr(build_pack.aot_cache, "_resolve", unexpected_compile)
    _check_gpu_pack(2304, 512, 8, False)


def _check_gpu_pack(N, K, E, gate_up):
    g = torch.Generator(device="cuda").manual_seed(N ^ K ^ E)
    kw = {"dtype": torch.uint8, "generator": g, "device": "cuda"}
    w = torch.randint(0, 256, (E, N, K // 2), **kw)
    s = torch.randint(0, 256, (E, N, K // 32), **kw)
    out_w = torch.full_like(w, 0xA5)
    ref_w = torch.empty_like(w)
    s_buf, out_s = _alloc_scale(E, N, K, "cuda", 0x5A)
    ref_s_buf, ref_s = _alloc_scale(E, N, K, "cuda", 0x5A)
    il.pack(w, s, out_w, out_s, interleave=gate_up)
    il.pack_reference(w, s, ref_w, ref_s, interleave=gate_up)
    torch.cuda.synchronize()
    assert torch.equal(out_w, ref_w) and torch.equal(s_buf, ref_s_buf)
    if il.scale_bytes(E, N, K) > s.numel():
        short_s = torch.empty((E, N // 32, K), dtype=torch.uint8, device="cuda")
        with pytest.raises(ValueError, match="needs .* B of storage"):
            il.pack(w, s, out_w, short_s, interleave=gate_up)


@pytest.mark.parametrize("N", [1280, 2560, 3584, 4096, 4608, 5120, 6144, 7168])
def test_schedule_covers_every_task_once(N):
    nc_dom = il.column_domains(N // il.UNIT_N)
    for tn in (64, 128, 256, 512):
        for cn in (1, 2, 3, 4):
            nt = N // tn
            if nt % cn:
                continue
            if not il.schedule_fits(tn, cn):
                assert cn == 3 and tn < 512, (tn, cn)
                continue
            run = il.schedule_run(tn, cn)
            for n_mu in (1, 2, 3, 7):
                seen, local = [], 0
                for d in range(2):
                    _, _, tasks = il.domain_tile(0, d, n_mu, nt, run, cn, _ternary)
                    for t in range(tasks):
                        mu, n, _ = il.domain_tile(t, d, n_mu, nt, run, cn, _ternary)
                        assert 0 <= mu < n_mu and n % cn == 0 and 0 <= n < nt
                        seen.append((mu, n))
                        cols = range(n * tn // 256, ((n + cn) * tn - 1) // 256 + 1)
                        local += all(nc_dom[c] == d for c in cols)
                assert sorted(seen) == [
                    (m, n) for m in range(n_mu) for n in range(0, nt, cn)
                ], (N, tn, cn, n_mu)
                # Every cluster within one run of the layout reads its domain.
                if run * tn <= il.GROUP * il.UNIT_N and N % (2 * il.GROUP * 256) == 0:
                    assert local == len(seen)


def test_production_expert_counts_scale_bytes():
    # Whole-granule-pair EP4 counts keep exact size; unaligned EP16/EP8 counts
    # round up to whole 32 KiB granule pairs.
    for (N, K), E, extra in [
        ((4608, 5120), 96, 0),
        ((5120, 2304), 96, 0),
        ((4096, 7168), 64, 0),
        ((7168, 2048), 64, 0),
        ((6144, 3072), 32, 0),
        ((3584, 3072), 112, 0),
        ((4608, 5120), 25, 16 * 1024),
        ((5120, 2304), 25, 24 * 1024),
        ((5120, 2304), 26, 16 * 1024),
        ((5120, 2304), 27, 8 * 1024),
        ((5120, 2304), 49, 24 * 1024),
    ]:
        logical = E * (N // 32) * K
        assert il.scale_bytes(E, N, K) == logical + extra, (N, K, E)


def test_unsupported():
    assert not il.supported(1152, 5120)  # 4.5 columns
    assert not il.supported(4096, 8320)  # 65 k-blocks
    assert il.supported(1280, 2560) and il.supported(2560, 640)
    assert not il.supported(1280, 640)  # split column, 5 k-blocks
    assert not il.readable(384, 128) and not il.readable(256, 64)


@pytest.mark.parametrize("ka", [1, 2, 3, 5, 6])
@pytest.mark.parametrize("nc", range(1, 33))
def test_supported_shapes_place_every_unit(nc, ka):
    N, K = nc * il.UNIT_N, ka * il.UNIT_K
    if not il.supported(N, K):
        return
    b_slot, s_slot = il.unit_slots(1, N, K)
    assert np.array_equal(np.sort(b_slot), np.arange(b_slot.size))
    assert np.unique(s_slot).size == s_slot.size
    assert int(s_slot.min()) == 0
    assert int(s_slot.max()) < il.scale_bytes(1, N, K) // il.SC_UNIT
    dom = _unit_domains(1, N, K)
    assert int((dom == 0).sum()) == int((dom == 1).sum())
    assert (_home(b_slot * il.GRAN) == dom ^ 1).all()
    assert (_home(s_slot * il.SC_UNIT) == dom ^ 1).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("gate_up", [False, True])
@pytest.mark.parametrize(
    "route, expected",
    [
        ("compact", 1),
        ("old_hip", 2),
        ("weight_oom", 2),
        ("scale_oom", 1),
        ("loc1_unavailable", 0),
    ],
)
def test_static_iod_fallback(monkeypatch, gate_up, route, expected):
    """Exercise both stages with the real packer and the real LOC1 fallback."""
    from aiter.jit.utils import hip_runtime
    from aiter.ops.flydsl import iod_loc1
    from aiter.ops.shuffle import moe_shuffle_weight_scale

    monkeypatch.setenv("AITER_IOD_PLACE", "1")
    dev = torch.cuda.current_device()
    if not il.mode() or il.partition(dev) != ("SPX", "NPS1"):
        pytest.skip("requires gfx1250 SPX/NPS1")
    if not il._runtime_ok(torch.device("cuda", dev)):
        pytest.skip("Compact needs a supported HIP runtime")
    if route == "old_hip":
        monkeypatch.setattr(hip_runtime, "get_hip_runtime_version", lambda: (7, 16, 0))
    if route == "loc1_unavailable":
        monkeypatch.setattr(iod_loc1, "try_place", lambda *args: None)

    e = 25
    n, k = (4608, 5120) if gate_up else (5120, 2304)
    w = torch.empty((e, n, k // 2), dtype=torch.uint8, device="cuda")
    s = torch.empty((e * n, k // 32), dtype=torch.uint8, device="cuda")
    alloc = il.contiguous_empty
    calls = []

    def allocate(size, device):
        calls.append(size)
        if route in ("weight_oom", "loc1_unavailable") or (
            route == "scale_oom" and len(calls) == 2
        ):
            return None
        return alloc(size, device)

    monkeypatch.setattr(il, "contiguous_empty", allocate)
    out, scale = moe_shuffle_weight_scale(
        w, s, e, is_guinterleave=True, gate_up=gate_up
    )
    torch.cuda.synchronize()
    assert (
        len(calls)
        == {
            "old_hip": 0,
            "weight_oom": 1,
            "loc1_unavailable": 1,
            "compact": 2,
            "scale_oom": 2,
        }[route]
    )
    assert il.is_placed(out) == bool(expected)
    assert il.lookup(out, scale, n, k, 256, 128) == (
        expected,
        il.GROUP if expected else 0,
    )
    if expected:
        assert (il.phase_table(out) is not None) == (expected == 2)
        assert out.shape == (e, n, k // 2) and scale.shape == (e, n // 32, k)
        with pytest.raises(ValueError, match="scale"):
            il.lookup(out, scale.clone(), n, k, 256, 128)
