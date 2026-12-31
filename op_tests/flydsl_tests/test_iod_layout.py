# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""CPU tests of the IOD-placed MoE weight layout (aiter.ops.flydsl.iod_locality):
unit addresses and homes, the packer against the stock shuffles, reading and
writing placed experts in the stock layout, and the kernels' schedule."""

import gc
import weakref

import numpy as np
import pytest
import torch

from aiter.ops.flydsl import iod_locality as il
from aiter.ops.flydsl.kernels.iod.compact_math import (
    column_plan,
    compact_units,
    k4_units,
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


@pytest.mark.parametrize(
    "N,K,panel",
    [(1280, 2560, 0), (2560, 640, 0), (4608, 5120, 0), (768, 8192, 0)]
    + [(512, 5120, p) for p in (1, 2, 4)],
)
@pytest.mark.parametrize("gate_up", [False, True])
def test_loc1_experts_in_stock_layout(monkeypatch, N, K, panel, gate_up):
    from aiter.ops import shuffle as shuf
    from aiter.ops.flydsl import iod_loc1

    if panel:
        # Whole panels with both low and high words of the B mask in use.
        E = 8
        monkeypatch.setattr(iod_loc1, "loc1_layout", lambda *_: il.Loc1Layout(8, panel))
    else:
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


def test_layout_csv_is_unique_and_complete(tmp_path):
    csv = tmp_path / "layouts.csv"
    header = "expert,n,k,k_stride,k_panel,group\n"
    row = "24,4608,5120,8,4,4\n"
    csv.write_text(header + row + row)
    with pytest.raises(ValueError, match="duplicate"):
        il._layout_rows(csv)
    csv.write_text(header + "24,4608,5120,7,4,4\n")
    with pytest.raises(ValueError, match="incomplete"):
        il._layout_rows(csv)


def test_loc1_csv_default_and_reader_identity(monkeypatch):
    monkeypatch.delenv("AITER_CONFIG_MOE_IOD", raising=False)
    monkeypatch.delenv("EXP_W13", raising=False)
    monkeypatch.delenv("EXP_W2", raising=False)
    il.loc1_layout.cache_clear()
    try:
        assert il.loc1_layout(192, 4608, 5120) == il.Loc1Layout()
        assert il.loc1_layout(96, 4096, 7168) == il.Loc1Layout()
        for e in (24, 48, 96):
            for n, k in ((4608, 5120), (5120, 2304)):
                layout = il.loc1_layout(e, n, k)
                assert layout == (8, 4, 4)
                w, scale, phase = torch.empty(e), torch.empty(1), torch.empty(1)
                phase.iod_code, phase.iod_group = layout.code, layout.group
                il.register(w, scale, n, k, phase=phase, w13=n == 4608)
                assert il.is_k4_placed(w)
                for grouped in (True, False):
                    assert il.lookup(w, scale, n, k, 256, 128, grouped=grouped) == (
                        138,
                        4,
                    )
        # A subsequent tuning override must not change an existing reader.
        monkeypatch.setenv("EXP_W13", "0:1:4")
        assert il.loc1_layout(24, 4608, 5120) == il.K4_LAYOUT
    finally:
        il.loc1_layout.cache_clear()


def test_k4_schedule_is_exact_and_isolated(monkeypatch):
    from aiter import ActivationType, QuantType, dtypes
    from aiter.jit.utils import chip_info
    from aiter.ops.flydsl import grouped_moe_gfx1250 as gm

    monkeypatch.setattr(gm, "get_gfx", lambda: "gfx1250")
    monkeypatch.setattr(chip_info, "get_cu_num", lambda: 256)
    monkeypatch.setattr(gm, "_load_grouped_config_rows", list)
    monkeypatch.delenv("AITER_CONFIG_MOE_IOD_SCHEDULE", raising=False)
    il.k4_schedules.cache_clear()
    gm._find_grouped_config.cache_clear()
    try:
        for row in il.k4_schedules():
            if row["ep_fused"] == "1":
                continue  # Checked separately against the compact EP base tile.
            keys = {
                "token_num": int(row["token"]),
                "model_dim": 5120,
                "inter_dim": 2304,
                "experts": int(row["expert"]),
                "topk": int(row["topk"]),
                "activation": ActivationType.Silu,
                "dtype": dtypes.bf16,
                "q_dtype_a": dtypes.fp4x2,
                "q_dtype_w": dtypes.fp4x2,
                "quant_type": QuantType.per_1x32,
            }
            assert gm._find_grouped_config(**keys, iod_k4=True) == row
            assert gm._find_grouped_config(**keys) is None
            assert gm._find_grouped_config(**keys, iod_k4=True, ep_fused=True) is None
            assert gm._find_grouped_config(**keys, iod_k4=True, split_m=1) is None
            keys["token_num"] += 1
            assert gm._find_grouped_config(**keys, iod_k4=True) is None
    finally:
        gm._find_grouped_config.cache_clear()
        il.k4_schedules.cache_clear()


def test_k4_ep4_s1f_scatter_rows(monkeypatch):
    from aiter.ops.flydsl import grouped_moe_gfx1250 as gm

    monkeypatch.delenv("AITER_CONFIG_MOE_IOD_SCHEDULE", raising=False)
    il.k4_schedules.cache_clear()
    try:
        rows = [
            r for r in il.k4_schedules() if r["ep_fused"] == "1" and r["expert"] == "96"
        ]
        assert sorted(int(r["token"]) for r in rows) == [1920, 2304, 2688, 3072]
        for row in rows:
            recv = int(row["token"])
            base = dict(row, token=str(gm._get_padded_m(recv)), topk="-1", ep_fused="")
            tm = 64 if recv == 1920 else 96
            tdm = {
                "tile_m": tm,
                "tile_m2": tm,
                "tile_n2": 256,
                "tile_k2": 256,
                "m_warp2": 1,
                "n_warp2": 4,
                "num_buffers2": 3,
            }
            lookup = gm._k4_s1f_scatter_row
            assert lookup(base, tdm, recv, 6, 4) is row
            assert lookup(base, tdm, recv + 1, 6, 4) is None
            assert lookup(base, tdm, recv, -1, 4) is None
            assert lookup(base, tdm, recv, 6, 16) is None
            assert lookup(dict(base, expert="24"), tdm, recv, 6, 4) is None
            assert lookup(base, dict(tdm, tile_m2=128), recv, 6, 4) is None
        monkeypatch.setenv("AITER_CONFIG_MOE_IOD_SCHEDULE", "")
        il.k4_schedules.cache_clear()
        assert lookup(base, tdm, recv, 6, 4) is None
    finally:
        il.k4_schedules.cache_clear()


def test_ep16_default_k4_scatter(monkeypatch):
    from aiter import ActivationType, QuantType, dtypes
    from aiter.jit.utils import chip_info
    from aiter.ops.flydsl import grouped_moe_gfx1250 as gm
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import s1f_ctl

    for name in (
        "AITER_CONFIG_MOE_IOD_SCHEDULE",
        "AITER_CONFIG_GROUPED_FMOE",
        "AITER_S1F_MAX_RECV",
        "AITER_MEGA_S1F",
        "AITER_TDM_TILE_M",
        "AITER_TDM_TILE_M2",
        "AITER_TDM_NUM_BUFFERS",
        "AITER_TDM_NUM_BUFFERS2",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(gm, "get_gfx", lambda: "gfx1250")
    monkeypatch.setattr(chip_info, "get_cu_num", lambda: 256)
    il.k4_schedules.cache_clear()
    gm._find_grouped_config.cache_clear()
    recv = 16 * 960
    assert s1f_ctl.read_s1f_mode() and s1f_ctl.s1f_max_recv(16, 6) >= recv
    base, tdm = gm.resolve_tdm_tiles(
        csv_token_count=recv,
        split_m=recv,
        model_dim=5120,
        inter_dim=2304,
        experts=24,
        topk=-1,
        activation=ActivationType.Silu,
        dtype=dtypes.bf16,
        q_dtype_a=dtypes.fp4x2,
        q_dtype_w=dtypes.fp4x2,
        quant_type=QuantType.per_1x32,
        ep_fused=True,
    )
    assert int(base["token"]) == 16384
    lookup = gm._k4_s1f_scatter_row
    row = lookup(base, tdm, recv, 6, 16)
    assert row["iod_workers"] == "1280" and row["rolled_drain"] == "1"
    assert lookup(base, tdm, recv, 6, 4) is None
    assert lookup(base, tdm, recv - 16, 6, 16) is None
    assert lookup(base, tdm, recv, 7, 16) is None
    assert lookup(base, dict(tdm, num_buffers2=2), recv, 6, 16) is None


@pytest.mark.parametrize("world", [4, 16])
def test_k4_e24_fused_launch_and_preload(monkeypatch, world):
    from unittest.mock import Mock

    pytest.importorskip("flydsl")
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import s1f_ctl, s1f_stage1

    for name in ("LOC_STATIC", "LOC_QUEUE", "XCC_QUEUE", "WARPS"):
        monkeypatch.delenv("AITER_MEGA_S1F_" + name, raising=False)
    monkeypatch.setattr(s1f_stage1, "make_s1f_stage1", lambda **kw: kw)
    monkeypatch.setattr(il, "loc1_layout", lambda *args: il.K4_LAYOUT)
    dispatch = Mock()
    cfg = dispatch.config
    cfg.world_size, cfg.topk, cfg.experts_per_rank = world, 6, 24
    cfg.hidden_dim, cfg.geometry.inter_dim = 5120, 2304
    cfg.dispatch_token_nbytes, cfg.dispatch_scale_nbytes = 2560, 160
    cfg.max_tokens_per_rank = 2048
    fusion = s1f_ctl._Stage1Fusion(dispatch)
    fusion.cu = 256
    w, s = torch.empty(24), torch.empty(1)
    phase = torch.zeros(16, dtype=torch.int32)
    phase.iod_code = il.K4_LAYOUT.code
    phase.iod_group = il.K4_LAYOUT.group
    il.register(w, s, 4608, 5120, phase=phase)
    table, tag, mega = fusion._w1_placement(w, s, 4608, 5120)
    assert table is phase and tag == -il.GROUP and mega == (0, 1)

    def launch(tokens, loc=tag):
        return fusion._launcher(
            tile_m=128,
            tokens=tokens,
            group_m=8,
            stage1_act=1,
            quant_wmma_rep=8,
            tdm_b_th=0,
            iod_loc=loc,
        )

    # A capture at exactly 960 cannot compile a missing variant.
    for tokens in fusion._variant_tokens():
        launch(tokens)
    count = len(fusion.launches)
    tuned = launch(960)
    assert len(fusion.launches) == count
    assert tuned["grouped_layout"] and tuned["b_placed"] == il.K4_LAYOUT.code
    assert tuned["loc_group"] == il.K4_LAYOUT.group
    assert (tuned["workers"], tuned["producers"]) == (512, 256)
    assert tuned["loc_static"] == tuned["loc_queues"] == 0
    assert tuned["rolled_drain"] == 1
    assert launch(959)["loc_static"] == launch(961)["loc_static"] == 1
    assert launch(960, 0)["producers"] == launch(960, il.GROUP)["producers"] == 64
    monkeypatch.setenv("AITER_MEGA_S1F_LOC_STATIC", "1")
    assert launch(960)["loc_static"] == 1
    monkeypatch.delenv("AITER_MEGA_S1F_LOC_STATIC")
    monkeypatch.setattr(il, "loc1_layout", lambda *args: il.Loc1Layout())
    assert launch(960)["producers"] == 64
    assert 960 not in fusion._variant_tokens()


@pytest.mark.parametrize("n,k", [(4608, 5120), (5120, 2304)])
@pytest.mark.parametrize("experts", [24, 48, 96])
def test_contiguous_k4_reader_and_packer(experts, n, k):
    from aiter.ops.flydsl.iod_loc1 import contiguous_k4_table

    nc, ka = n // 256, k // 128
    e, c, a = np.indices((experts, nc, ka), dtype=np.int64)
    d, q, u = k4_units(e, c, a, nc, ka, np.where)
    pairs = experts * nc * ka // 2
    b = 2 * q + origin_half(q, d)
    s = 32 * (u >> 4) + 16 * origin_half(pairs + (u >> 4), d) + (u & 15)
    for slots in (b, s):
        assert np.array_equal(np.sort(slots.ravel()), np.arange(slots.size))
    # Decode the reader table independently of the GPU packer's addresses.
    phase = contiguous_k4_table(experts, n, k).clone()
    phase.iod_code = il.K4_LAYOUT.code
    wb, ws = il.loc1_unit_slots(phase, experts, n, k)
    assert np.array_equal(wb.numpy().ravel(), b.ravel())
    assert np.array_equal(ws.numpy().ravel(), s.ravel())
    tab = phase.numpy().reshape(experts, nc, 16)
    words = tab.astype(np.uint32).astype(np.int64)
    base = words[..., 0, None] + a * 8
    g = (base & ~27) | ((base & 3) << 3) | ((base >> 3) & 3)
    assert np.array_equal(2 * g + ((words[e, c, 3 + a // 32] >> (a % 32)) & 1), b)
    first = words[..., 1, None]
    scale = first + a
    shift = (scale >> 4) - (first >> 4)
    bit = (words[..., 2, None] >> shift) & 1
    assert np.array_equal(32 * (scale >> 4) + 16 * bit + (scale & 15), s)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_k4_default_no_probe(monkeypatch):
    from aiter.ops.flydsl import iod_loc1
    from aiter.ops.shuffle import moe_shuffle_weight_scale

    monkeypatch.delenv("AITER_IOD_PLACE", raising=False)
    monkeypatch.delenv("AITER_MOE_IOD_ALIGN_CHECK", raising=False)
    dev = torch.cuda.current_device()
    if (
        not il.mode()
        or il.partition(dev) != ("SPX", "NPS1")
        or not il._runtime_ok("cuda")
    ):
        pytest.skip("requires gfx1250 SPX/NPS1 with cached contiguous memory")
    monkeypatch.setattr(iod_loc1, "_probe", lambda *a: pytest.fail("unexpected probe"))
    # The E24 W2 scale starts in the middle of a 2 MiB page.
    e, n, k = 24, 5120, 2304
    w = torch.empty((e, n, k // 2), dtype=torch.uint8, device="cuda")
    s = torch.empty((e, n, k // 32), dtype=torch.uint8, device="cuda")
    out, scale = moe_shuffle_weight_scale(w, s, e)
    assert il.is_k4_placed(out)
    ptr = out.data_ptr()
    assert scale.data_ptr() == ptr + w.numel()
    assert il.lookup(out, scale, n, k, 256, 256) == (138, 4)
    del out
    gc.collect()
    assert ptr not in il._PLACED
    scale.fill_(7)
    assert scale.flatten()[0].item() == 7


@pytest.mark.parametrize("N,K", [(4608, 5120), (5120, 2304)])
@pytest.mark.parametrize("experts", [24, 48, 96])
def test_k4_prefill_offsets(N, K, experts):
    from aiter.ops.flydsl import iod_loc1 as loc

    lay = loc.Layout(experts, N, K)
    rng = np.random.default_rng(experts + K)
    ph = rng.integers(0, 2, size=lay.per_domain // 64 + 2)
    sh = rng.integers(0, 2, size=lay.per_domain // 1024 + 2)
    tab, order = loc._interleave(
        lay, 8, False, ph, 31, loc.table(lay, ph, 31, sh, 9), True
    )
    assert np.array_equal(np.sort(order.ravel()), np.arange(order.size))
    bpair = np.empty_like(lay.lu)
    bpair.reshape(-1)[order] = np.arange(lay.per_domain)
    w = tab.transpose(2, 0, 1).astype(np.int64)
    for a in range(lay.KA):
        q = w[0] + a * 8
        g = (q & ~27) | ((q & 3) << 3) | ((q >> 3) & 3)
        b = (g << 1) | ((w[3 + a // 32] >> (a % 32)) & 1)
        slot = w[1] + a
        sg = slot >> 4
        s = (sg << 5) + (((w[2] >> (sg - (w[1] >> 4))) & 1) << 4) + (slot & 15)
        d, p, u = lay.dom[..., a], bpair[..., a], lay.lu[..., a]
        assert np.array_equal(b, 2 * p + loc.granule_bit(d, p, ph, 31))
        assert np.array_equal(
            s, (2 * (u >> 4) + loc.granule_bit(d, u >> 4, sh, 9)) * 16 + u % 16
        )


@pytest.mark.parametrize("strip", (1, 2, 4, 8, 16))
def test_strip_preserves_domain_and_tail(strip):
    for nt, cn in ((1, 1), (9, 1), (18, 2), (20, 4), (36, 4), (20, 1)):
        own = nt // cn // 2
        for n_mu in (0, 1, 7, 8, 15, 16, 17, 35):
            for d in (0, 1):
                _, _, count = il.domain_tile(0, d, n_mu, nt, 4, cn, _ternary)
                order = [
                    il.strip_task(t, n_mu, own, strip, _ternary) for t in range(count)
                ]
                assert sorted(order) == list(range(count))
                tail = n_mu // strip * strip * own
                assert order[tail:] == list(range(tail, count))
                if tail:
                    assert order[:strip] == [m * own for m in range(strip)]


@pytest.mark.parametrize("strip", (2, 4, 8, 16))
def test_striped_grid_replay(strip):
    for nt, cn in ((1, 1), (18, 1), (18, 2), (20, 2), (20, 4), (36, 4)):
        capacity = 35
        rounded = -(-capacity // strip) * strip
        count = rounded * (nt // cn) // 2
        grid = -(-count // 4) * 4
        for d in (0, 1):
            slots = [
                il.striped_domain_tile(t, d, nt, 4, cn, strip, _ternary)
                for t in range(grid)
            ]
            for live in (0, 1, 3, 8, 9, 17, 31, 32, 34, capacity):
                expected = il.domain_tile(0, d, live, nt, 4, cn, _ternary)[2]
                tasks = sorted(
                    il.domain_tile(t, d, live, nt, 4, cn, _ternary)[:2]
                    for t in range(expected)
                )
                assert sorted((m, n) for m, n in slots if m < live) == tasks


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
