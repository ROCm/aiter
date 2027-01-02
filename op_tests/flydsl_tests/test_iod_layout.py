# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""CPU tests of the IOD-placed MoE weight layout (aiter.ops.flydsl.iod_locality):
unit addresses and homes, the packer against the stock shuffles, reading and
writing placed experts in the stock layout, and the kernels' schedule."""

import gc
import weakref
from unittest.mock import Mock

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


def _experts(N, K):
    """The fewest experts whose scales fill whole granule pairs."""
    return next(e for e in range(1, 2 * il.SC_PER_GRAN + 1) if il.fits(e, N, K))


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


@pytest.mark.parametrize("N,K", SHAPES)
def test_every_unit_homed_on_its_domain(N, K):
    E = _experts(N, K)
    nu = E * (N // il.UNIT_N) * (K // il.UNIT_K)
    b_slot, s_slot = il.unit_slots(E, N, K)
    # One granule / scale slot per unit, within the weight's / scale's bytes.
    assert np.array_equal(np.sort(b_slot), np.arange(nu))
    assert np.array_equal(np.sort(s_slot), np.arange(nu))
    # Domain d's units on home d ^ 1, the domains split as column_domains does.
    dom = _unit_domains(E, N, K)
    assert (_home(b_slot * il.GRAN) == dom ^ 1).all()
    assert (_home(s_slot * il.SC_UNIT) == dom ^ 1).all()


@pytest.mark.parametrize("N,K", SHAPES)
def test_kernel_scalar_addresses_match_host(N, K):
    E = _experts(N, K)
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


@pytest.mark.parametrize("N,K", [(1280, 2560), (2560, 640), (3584, 1024)])
@pytest.mark.parametrize("gate_up", [False, True])
def test_pack_matches_stock_shuffles(N, K, gate_up):
    E = _experts(N, K)
    g = torch.Generator().manual_seed(N + K + gate_up)
    cpu = {"dtype": torch.uint8, "generator": g, "device": "cpu"}
    w = torch.randint(0, 256, (E, N, K // 2), **cpu)
    s = torch.randint(0, 256, (E, N, K // 32), **cpu)
    out_w, out_s = torch.empty_like(w), torch.empty_like(s)
    il.pack_reference(w, s, out_w, out_s, interleave=gate_up, chunk_bytes=1 << 20)
    # The stock layouts the unplaced GEMMs read, cut into units.
    ref_w = shuffle_weight(
        interleave_gate_up_rows(w) if gate_up else w, layout=(16, 16)
    )
    ref_s = shuffle_scale_n32k4(s, E, is_guinterleave=gate_up, gate_up=gate_up)
    nc, ka = N // il.UNIT_N, K // il.UNIT_K
    ref_b = (
        ref_w.reshape(E, nc, 16, ka, 1024).permute(0, 1, 3, 2, 4).reshape(-1, il.GRAN)
    )
    ref_sc = ref_s.reshape(E, nc, 8, ka, 128).permute(0, 1, 3, 2, 4)
    ref_sc = ref_sc.reshape(-1, il.SC_UNIT)
    b_slot, s_slot = (torch.from_numpy(x) for x in il.unit_slots(E, N, K))
    assert torch.equal(out_w.reshape(-1, il.GRAN)[b_slot], ref_b)
    assert torch.equal(out_s.reshape(-1, il.SC_UNIT)[s_slot], ref_sc)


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
    if expected is not None:
        exp_w, exp_s = expected(perm)
        assert torch.equal(pw, exp_w)
        assert torch.equal(ps, exp_s)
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
            assert torch.equal(ps, exp_s)


@pytest.mark.parametrize("N,K", [(1280, 2560), (2560, 640), (4608, 5120)])
@pytest.mark.parametrize("gate_up", [False, True])
def test_compact_experts_in_stock_layout(monkeypatch, N, K, gate_up):
    E = next(e for e in range(2, 4 * il.SC_PER_GRAN) if il.fits(e, N, K))
    w, s, ref_w, ref_s = _raw_and_stock(E, N, K, gate_up, N + K)

    def place(w, s):
        out_w = torch.empty_like(w)
        out_s = torch.empty((E, N // 32, K), dtype=torch.uint8)
        il.pack_reference(w, s, out_w, out_s, interleave=gate_up)
        return out_w, out_s

    pw, ps = place(w, s)
    il.register(pw, ps, N, K, w13=gate_up)
    _check_experts_round_trip(
        monkeypatch, pw, ps, ref_w, ref_s, lambda p: place(w[p], s[p])
    )


def test_experts_refuse_unplaced_pair():
    N, K = 2560, 640
    E = next(e for e in range(2, 4 * il.SC_PER_GRAN) if il.fits(e, N, K))
    w, s, ref_w, ref_s = _raw_and_stock(E, N, K, False, 0)
    pw, ps = torch.empty_like(w), torch.empty((E, N // 32, K), dtype=torch.uint8)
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

    E = next(e for e in range(2, 4 * il.SC_PER_GRAN) if il.fits(e, N, K))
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


def test_probe_page_validity(monkeypatch):
    """A few weak pages among 64 can pass every pool-wide class check."""
    from aiter.ops.flydsl.kernels.iod import probe

    def measure(_kernel, _base, lat, _pages, count, line, _stream, **kwargs):
        # Rotation zero: the first four probers prefer even granules for phase 0.
        t = lat[:-8].numpy().reshape(8, count, 16)
        t[:4] = [10, 20] * 4 + [20, 10] * 4
        t[4:] = 30 - t[:4]
        t[:, 0] = 30 - t[:, 0]  # Strong phase 1 next to weak pages.
        t[:, 1] = 10  # Equal odd/even medians.
        if line in (1, 2):
            t[:, 2] = 30 - t[:, 2]  # Two passes for each phase.
        if line == 1:
            t[:, 3] = 30 - t[:, 3]  # Only 24 of 32 agree.
        t[0, 4] = 10  # Four ties would all look like phase 0 with a strict '<'.
        if line in (1, 2, 3):
            t[0, 5] = 30 - t[0, 5]  # 29 of 32 agree.

    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    monkeypatch.setattr(probe.fx, "Stream", Mock())
    monkeypatch.setattr(probe, "_drain_dirty_lines", Mock())
    monkeypatch.setattr(probe, "ptr_arg", lambda t: t)
    monkeypatch.setattr(probe, "_run_compiled", measure)
    pages = np.arange(64)
    legacy = probe.probe_pages(0, pages, "cpu")
    phase, valid = probe.probe_pages(0, pages, "cpu", return_validity=True)
    assert legacy.tolist() == [1] + [0] * 63
    assert np.array_equal(phase, legacy)
    assert np.flatnonzero(~valid).tolist() == [1, 2, 3, 4]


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
@pytest.mark.parametrize("N,K,E", [(4608, 5120, 4), (5120, 2304, 8), (3584, 1024, 32)])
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
    g = torch.Generator(device="cuda").manual_seed(N ^ K)
    kw = {"dtype": torch.uint8, "generator": g, "device": "cuda"}
    w = torch.randint(0, 256, (E, N, K // 2), **kw)
    s = torch.randint(0, 256, (E, N, K // 32), **kw)
    out_w, out_s = torch.full_like(w, 0xA5), torch.full_like(s, 0x5A)
    ref_w, ref_s = torch.empty_like(w), torch.empty_like(s)
    il.pack(w, s, out_w, out_s, interleave=gate_up)
    il.pack_reference(w, s, ref_w, ref_s, interleave=gate_up)
    torch.cuda.synchronize()
    assert torch.equal(out_w, ref_w) and torch.equal(out_s, ref_s)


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


def test_production_expert_counts_fit():
    # EP4 per-rank expert counts of the tuned models.
    for (N, K), E in [
        ((4608, 5120), 96),
        ((5120, 2304), 96),
        ((4096, 7168), 64),
        ((7168, 2048), 64),
        ((6144, 3072), 32),
        ((3584, 3072), 112),
    ]:
        assert il.fits(E, N, K), (N, K, E)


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
    E = _experts(N, K)
    b_slot, s_slot = il.unit_slots(E, N, K)
    assert np.array_equal(np.sort(b_slot), np.arange(b_slot.size))
    assert np.array_equal(np.sort(s_slot), np.arange(s_slot.size))
    dom = _unit_domains(E, N, K)
    assert int((dom == 0).sum()) == int((dom == 1).sum())
    assert (_home(b_slot * il.GRAN) == dom ^ 1).all()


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

    e = 32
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
        with pytest.raises(ValueError, match="scale"):
            il.lookup(out, scale.clone(), n, k, 256, 128)
