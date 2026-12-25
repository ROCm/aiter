# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Check how AITER_CUSTOM_{AR,AG,RS}_MAX_SIZE size the custom allreduce input
pool and route each collective between the custom kernels and RCCL, and the
gfx1250 plain all-reduce default that applies while AITER_CUSTOM_AR_MAX_SIZE is
unset.

Single process, no process group: the resolver is a pure function and the size
gates only read attributes the constructor sets.

Run with: python3 op_tests/multigpu_tests/test_custom_allreduce_size_env.py
      or: pytest op_tests/multigpu_tests/test_custom_allreduce_size_env.py
"""

import os
from contextlib import contextmanager

import torch

from aiter.dist.device_communicators.custom_all_reduce import (
    _FLY_IMPORT_OK,
    CustomAllreduce,
    _resolve_custom_sizes,
    _resolve_plain_ar_max_size,
)

MiB = 1 << 20
GiB = 1 << 30
ENV_VARS = (
    "AITER_CUSTOM_AR_MAX_SIZE",
    "AITER_CUSTOM_AG_MAX_SIZE",
    "AITER_CUSTOM_RS_MAX_SIZE",
    "AITER_CUSTOM_AR_MIN_SIZE",
    "AITER_CUSTOM_AR_TWO_SHOT_MAX_SIZE",
)


@contextmanager
def size_env(**values):
    """Set the given AITER_CUSTOM_* vars (AR_MAX="..." etc.) and clear the rest."""
    saved = {k: os.environ.get(k) for k in ENV_VARS}
    try:
        for k in ENV_VARS:
            os.environ.pop(k, None)
        for short, v in values.items():
            os.environ[f"AITER_CUSTOM_{short}_SIZE"] = str(v)
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def resolve(gfx1250, ws=4, max_size=GiB, **env):
    with size_env(**env):
        return _resolve_custom_sizes(gfx1250, ws, max_size)


def test_defaults_unchanged():
    for gfx1250 in (True, False):
        s = resolve(gfx1250)
        assert s.pool == GiB, s
        assert s.ar == 64 * MiB and s.ar_prefill == 64 * MiB, s
        assert s.rs == 64 * MiB, s
        # max_size / (2 * world_size), the cap should_custom_ag always used.
        assert s.ag == GiB // 8, s
    assert resolve(True, ws=8).ag == 64 * MiB
    assert resolve(True, ws=2).ag == 256 * MiB
    # A small constructor pool (test_sp_head_exchange passes 64 MiB) is kept,
    # and the defaults are capped to it.
    s = resolve(True, max_size=64 * MiB)
    assert s.pool == 64 * MiB and s.ag == 8 * MiB, s
    s = resolve(False, max_size=16 * MiB)
    assert s.pool == 16 * MiB and s.ar == 16 * MiB and s.ar_prefill == 8 * MiB, s


def test_gfx1250_pool_grows_to_largest_set_cutoff():
    s = resolve(True, AG_MAX=2 * GiB)
    assert s.pool == 2 * GiB and s.ag == 2 * GiB, s
    # The other ops keep their own defaults.
    assert s.ar == 64 * MiB and s.rs == 64 * MiB, s

    rs_max = 3 * GiB + 512 * MiB
    s = resolve(True, AR_MAX=3 * GiB, AG_MAX=2 * GiB, RS_MAX=rs_max)
    assert (s.pool, s.ar, s.ag, s.rs) == (rs_max, 3 * GiB, 2 * GiB, rs_max), s

    # Rounded up to 2 MiB.
    s = resolve(True, RS_MAX=2 * GiB + 1)
    assert s.pool == 2 * GiB + 2 * MiB and s.rs == 2 * GiB + 1, s


def test_gfx1250_pool_never_shrinks():
    s = resolve(True, AR_MAX=16 * MiB, AG_MAX=16 * MiB, RS_MAX=16 * MiB)
    assert s.pool == GiB, s
    # 0 disables an op and does not size the pool.
    s = resolve(True, AR_MAX=0)
    assert s.pool == GiB and s.ar == 0 and s.ar_prefill == 0, s


def test_gfx1250_prefill_not_halved():
    s = resolve(True, AR_MAX=2 * GiB)
    assert s.pool == 2 * GiB and s.ar == 2 * GiB and s.ar_prefill == 2 * GiB, s


INT32_MAX = (1 << 31) - 1


def test_gfx1250_caps_at_kernel_index_range():
    # AG: the output in 16-byte packs must fit int32, per rank
    # 16 * (INT32_MAX // world_size) bytes, whatever the dtype.
    for ws in (2, 4, 8):
        s = resolve(True, ws=ws, AG_MAX=64 * GiB)
        cap = 16 * (INT32_MAX // ws)
        assert s.ag == cap, (ws, s)
        assert (cap // 16) * ws <= INT32_MAX < (cap // 16 + 1) * ws, ws
        assert s.pool == (cap + 2 * MiB - 1) // (2 * MiB) * (2 * MiB), (ws, s)
    # AR / RS: the element count must fit int32 for 2-byte dtypes.
    s = resolve(True, AR_MAX=8 * GiB, RS_MAX=8 * GiB)
    assert s.ar == s.ar_prefill == s.rs == 2 * INT32_MAX, s
    assert s.pool == 4 * GiB, s
    # Below the caps nothing changes.
    s = resolve(True, ws=8, AG_MAX=2 * GiB, AR_MAX=3 * GiB)
    assert s.ag == 2 * GiB and s.ar == 3 * GiB, s
    # gfx9 keeps its pool cap and is not affected.
    s = resolve(False, ws=8, AG_MAX=64 * GiB)
    assert s.pool == GiB and s.ag == GiB, s


def test_gfx1250_ag_gate_takes_large_bf16():
    # 1.25 GiB of bf16 a rank at world_size 4 is 2.68e9 output elements, past
    # int32, but only 3.4e8 16-byte packs, which the kernels index. The gate is
    # in bytes and admits it.
    ca = _stub(AG_MAX=2 * GiB)
    inp = torch.empty(5 * GiB // 8, dtype=torch.bfloat16)
    assert inp.numel() * 4 > INT32_MAX
    assert ca.should_custom_ag(inp)


def test_gfx9_pool_fixed_and_cutoffs_capped():
    s = resolve(False, AR_MAX=4 * GiB, AG_MAX=4 * GiB, RS_MAX=4 * GiB)
    assert s.pool == GiB, s
    assert s.ar == GiB and s.ag == GiB and s.rs == GiB, s
    # 2-stage write mode needs the 2x tmp region: prefill stays at half.
    assert s.ar_prefill == GiB // 2, s

    s = resolve(False, AR_MAX=256 * MiB)
    assert s.ar == 256 * MiB and s.ar_prefill == 256 * MiB, s


def test_ops_are_independent():
    # RS does not follow AR, in either direction.
    s = resolve(True, AR_MAX=0)
    assert s.rs == 64 * MiB, s
    s = resolve(True, AR_MAX=512 * MiB)
    assert s.rs == 64 * MiB and s.ag == GiB // 8, s
    s = resolve(True, RS_MAX=0)
    assert s.ar == 64 * MiB and s.rs == 0, s


def test_bad_values_fall_back_to_defaults():
    s = resolve(True, AR_MAX="abc", AG_MAX="-5", RS_MAX="1.5e9")
    assert s.ar == 64 * MiB and s.ag == GiB // 8 and s.rs == 64 * MiB, s
    assert s.pool == GiB, s


def ll_ar_max_bytes(ws):
    """kLLArMaxBytes, as the gfx1250 binding returns."""
    return 4 * MiB


def plain_max(gfx1250=True, ws=4, ll_max=ll_ar_max_bytes, **env):
    s = resolve(gfx1250, ws=ws, **env)
    return _resolve_plain_ar_max_size(gfx1250, ws, s, ll_max if gfx1250 else None)


def test_gfx1250_plain_ar_default_only_when_env_unset():
    # Unset: the measured RCCL crossover, at TP2, TP4 and TP8.
    assert plain_max(ws=2) == 4 * MiB
    assert plain_max(ws=4) == 4 * MiB
    assert plain_max(ws=8) == 4 * MiB
    assert plain_max(ws=6) == 64 * MiB
    # A value that does not parse counts as unset.
    assert plain_max(ws=8, AR_MAX="abc") == 4 * MiB
    # Set: the value keeps its meaning, above or below the default.
    for ws in (2, 4, 6, 8):
        for v in (64 * MiB, 6 * MiB, MiB, 0):
            assert plain_max(ws=ws, AR_MAX=v) == v, (ws, v)
    # gfx9 keeps the AR cutoff.
    assert plain_max(gfx1250=False, ws=8) == 64 * MiB
    # Never above what the LL one-shot takes, nor above the AR cutoff.
    assert plain_max(ws=8, ll_max=lambda ws: 2 * MiB) == 2 * MiB
    assert plain_max(ws=8, max_size=4 * MiB) == 4 * MiB


def bf16(nbytes):
    return torch.empty(nbytes // 2, dtype=torch.bfloat16)


def test_gfx1250_plain_ar_gate():
    for ws, cut in ((2, 4 * MiB), (4, 4 * MiB), (8, 4 * MiB)):
        ca = _stub(ws=ws)
        assert ca.should_custom_plain_ar(bf16(cut)), ws
        assert not ca.should_custom_plain_ar(bf16(cut + 16)), ws
        # The fused paths keep should_custom_ar and its 64 MiB default.
        assert ca.should_custom_ar(bf16(cut + 16))
        assert ca.should_custom_ar(bf16(64 * MiB))
        ca = _stub(ws=ws, AR_MAX=64 * MiB)
        assert ca.should_custom_plain_ar(bf16(64 * MiB)), ws
    ca = _stub(ws=6)
    assert ca.should_custom_plain_ar(bf16(64 * MiB))


def test_ar_gate_rejects_non_float():
    # vLLM all-reduces FP8 rows as raw int8 bytes; the kernels would raise.
    ca = _stub()
    for dtype in (torch.int8, torch.uint8, torch.int32):
        assert not ca.should_custom_ar(torch.empty(4096, dtype=dtype)), dtype
        assert not ca.should_custom_plain_ar(torch.empty(4096, dtype=dtype)), dtype
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        assert ca.should_custom_ar(torch.empty(4096, dtype=dtype)), dtype


def test_gfx1250_plain_ar_gate_lamport():
    # Above the plain all-reduce cutoff, inputs the Lamport all-reduce takes
    # (up to world_size x its cap; fp32 on the two-shot) stay on the custom
    # path; everything else still goes to RCCL there.
    def fp32(n):
        return torch.empty(n // 4, dtype=torch.float32)

    for ws, cap in ((2, 16 * MiB), (4, 8 * MiB), (8, 4 * MiB)):
        ca = _stub(ws=ws, lamport_max_bytes=cap)
        cut = ca._plain_ar_max_size
        assert ca.should_custom_plain_ar(bf16(cut + 16)), ws
        assert ca.should_custom_plain_ar(bf16(ws * cap)), ws
        assert ca.should_custom_plain_ar(torch.empty(cut // 2 + 8, dtype=torch.half))
        assert not ca.should_custom_plain_ar(bf16(ws * cap + 16)), ws
        assert ca.should_custom_plain_ar(fp32(cut + 16)), ws  # the two-shot
        assert ca.select_lamport_ar(fp32(cut + 16))[0], ws
        assert not ca.should_custom_plain_ar(fp32(ws * cap + 16)), ws
        assert not ca.should_custom_plain_ar(bf16(2 * cut + 32)[::2]), ws  # strided
        # The Lamport cap at 0 (AITER_CUSTOM_AR_LAMPORT_RMS_MAX_SIZE=0) turns it off
        assert not _stub(ws=ws).should_custom_plain_ar(bf16(cut + 16)), ws
    # AITER_CUSTOM_AR_MAX_SIZE still bounds it.
    ca = _stub(ws=4, lamport_max_bytes=8 * MiB, AR_MAX=6 * MiB)
    assert ca.should_custom_plain_ar(bf16(6 * MiB))
    assert not ca.should_custom_plain_ar(bf16(6 * MiB + 16))


def test_gfx1250_lamport_ar_route():
    # select_lamport_ar: (two_shot, split) by size and dtype, or None.
    def t(n, dtype):
        return torch.empty(
            n // torch.tensor([], dtype=dtype).element_size(), dtype=dtype
        )

    bf16, fp32 = torch.bfloat16, torch.float32
    ca = _stub(ws=8, lamport_max_bytes=4 * MiB)
    route = ca.select_lamport_ar
    assert route(t(768 * 1024, bf16)) == (False, False)  # the one-shot
    assert route(t(768 * 1024 + 512, bf16)) == (True, True)  # split to 4 MiB
    assert route(t(4 * MiB, bf16)) == (True, True)
    assert route(t(4 * MiB + 512, bf16)) == (True, False)  # fused above
    assert route(t(32 * MiB, bf16)) == (True, False)
    assert route(t(32 * MiB + 512, bf16)) is None
    assert route(t(512, fp32)) == (True, True)  # fp32: split from any size
    assert route(t(4 * MiB, fp32)) == (True, True)
    assert route(t(4 * MiB + 512, fp32)) == (True, False)
    ca = _stub(ws=4, lamport_max_bytes=8 * MiB)
    assert ca.select_lamport_ar(t(1280 * 1024, bf16)) == (False, False)
    assert ca.select_lamport_ar(t(4 * MiB, bf16)) == (True, False)
    assert ca.select_lamport_ar(t(4 * MiB + 512, bf16)) == (True, True)
    assert ca.select_lamport_ar(t(8 * MiB + 512, bf16)) == (True, False)
    assert ca.select_lamport_ar(t(512, fp32)) == (True, False)
    assert ca.select_lamport_ar(t(4 * MiB + 512, fp32)) == (True, True)
    ca = _stub(ws=2, lamport_max_bytes=16 * MiB)
    assert ca.select_lamport_ar(t(9 * MiB, bf16)) == (False, False)
    assert ca.select_lamport_ar(t(9 * MiB + 512, bf16)) == (True, False)
    assert ca.select_lamport_ar(t(MiB, fp32)) is None  # the LL one-shot
    assert ca.select_lamport_ar(t(MiB + 512, fp32)) == (True, False)
    assert ca.select_lamport_ar(t(2 * MiB + 512, fp32)) == (True, True)  # to 4 MiB
    assert ca.select_lamport_ar(t(4 * MiB + 512, fp32)) == (True, False)
    # unmeasured world sizes: fp32 on the LL one-shot up to the one-shot's bound
    ca = _stub(ws=6, lamport_max_bytes=2 * MiB)
    assert ca.select_lamport_ar(t(2 * MiB, fp32)) is None
    assert ca.select_lamport_ar(t(2 * MiB + 512, fp32)) == (True, False)
    # every rank decides from the shape alone: no address, no strides past it
    assert ca.select_lamport_ar(t(16 * MiB, bf16)[::2]) is None


def test_gfx1250_fly_two_shot_route():
    # bf16 in the FlyDSL two-shot's range leaves the older Lamport kernels and RCCL
    # for it, also above the 64 MiB custom window, which the fused paths keep.
    fly = (True, False, True)
    ca = _stub(ws=4, lamport_max_bytes=8 * MiB)
    assert ca.select_lamport_ar(bf16(64 * MiB)) is None
    assert not ca.should_custom_ar(bf16(112 * MiB))
    ca._fly_two_shot, ca._fly_two_shot_range = object(), (3 * MiB, 128 * MiB)
    assert ca.select_lamport_ar(bf16(3 * MiB - 16)) == (True, False)
    for n in (3 * MiB, 8 * MiB, 112 * MiB, 128 * MiB):
        assert ca.select_lamport_ar(bf16(n)) == fly, n
        assert ca.should_custom_ar(bf16(n)) and ca.should_custom_plain_ar(bf16(n)), n
        assert ca.should_custom_fused_ar(bf16(n)) == (n <= 64 * MiB), n
    for x in (
        bf16(128 * MiB + 16),
        bf16(112 * MiB + 8),  # not whole 16B packs
        bf16(224 * MiB)[::2],
        bf16(112 * MiB).to(torch.float16),
        torch.empty(28 * MiB, dtype=torch.float32),
    ):
        assert ca.select_lamport_ar(x) is None and not ca.should_custom_ar(x)
    half = torch.empty(8 * MiB, dtype=torch.float16)
    assert ca.select_lamport_ar(half) == (True, False)
    # every rank decides from the shape alone, not from the address
    assert ca.select_lamport_ar(bf16(8 * MiB + 16)[8:]) == fly
    # AITER_CUSTOM_AR_LAMPORT_RMS_MAX_SIZE=0 turns it off with the others
    ca._lamport_ar_max_bytes = 0
    assert ca.select_lamport_ar(bf16(8 * MiB)) is None


def test_gfx1250_fly_two_shot_range():
    if not _FLY_IMPORT_OK:
        return

    def payload_range(ws=4, min_size=0, lamport_max_bytes=8 * MiB, **env):
        ca = _stub(ws=ws, min_size=min_size, lamport_max_bytes=lamport_max_bytes)
        with size_env(**env):
            plan = ca._fly_two_shot_plan()
        return None if isinstance(plan, str) else plan["payload_range"]

    assert payload_range(ws=2) == payload_range() == (3 * MiB, 128 * MiB)
    assert payload_range(AR_TWO_SHOT_MAX=0) is None
    assert payload_range(AR_TWO_SHOT_MAX=256 * MiB) == (3 * MiB, 256 * MiB)
    assert payload_range(AR_TWO_SHOT_MAX="abc") == (3 * MiB, 128 * MiB)
    # not measured at TP8: off until a size is set
    assert payload_range(ws=8) is None
    assert payload_range(ws=8, AR_TWO_SHOT_MAX=64 * MiB) == (4 * MiB, 64 * MiB)
    # inside the custom window where that is set
    assert payload_range(AR_MAX=16 * MiB) == (3 * MiB, 16 * MiB)
    assert payload_range(AR_MAX=0) is None
    assert payload_range(min_size=8 * MiB) == (8 * MiB + 1, 128 * MiB)
    assert payload_range(lamport_max_bytes=0) is None


def test_gfx1250_fly_two_shot_layout():
    if not _FLY_IMPORT_OK:
        return
    from aiter.ops.flydsl.two_shot_allreduce import (
        TWO_SHOT_LADDER,
        two_shot_inbox_bytes,
        two_shot_slot_bytes,
    )

    KiB = 1 << 10
    for ws, ladder in TWO_SHOT_LADDER.items():
        # one setting for every size
        floors = [setting.min_bytes for setting in ladder]
        assert floors[0] == 0 and floors == sorted(set(floors)), ws
        for n in (16, 5 * MiB + 16, 112 * MiB, 128 * MiB, 256 * MiB):
            slot = two_shot_slot_bytes(ws, n)
            # a slot holds the longest segment, whole rows of 512 B
            assert slot >= (n + 512 * ws - 1) // (512 * ws) * 512, (ws, n)
            assert two_shot_inbox_bytes(ws, n) == 3 * (ws - 1) * slot, (ws, n)
            # the peers' slots start at 64 KiB steps, all different modulo 512 KiB
            starts = [peer * slot % (512 * KiB) for peer in range(ws - 1)]
            assert all(at % (64 * KiB) == 0 for at in starts), (ws, n)
            assert len(set(starts)) == ws - 1, (ws, n)


def _stub(gfx1250=True, ws=4, min_size=0, lamport_max_bytes=0, **env):
    """A CustomAllreduce with only what the size gates read; the Lamport inbox
    off unless lamport_max_bytes sets its cap."""
    ca = CustomAllreduce.__new__(CustomAllreduce)
    s = resolve(gfx1250, ws=ws, **env)
    ca.disabled = False
    ca._is_gfx1250 = gfx1250
    ca._lamport_max_bytes = lamport_max_bytes
    ca._lamport_ar_max_bytes = lamport_max_bytes
    ca.world_size = ws
    ca.fully_connected = True
    ca.max_size = s.pool
    ca._car_max_size = s.ar
    ca._car_prefill_max_size = s.ar_prefill
    ca._plain_ar_max_size = _resolve_plain_ar_max_size(
        gfx1250, ws, s, ll_ar_max_bytes if gfx1250 else None
    )
    ca._cag_max_size = s.ag
    ca._crs_max_size = s.rs
    ca._crs_first_dim_max_size = s.rs_first_dim
    ca._car_min_size = min_size
    return ca


def _t(nbytes):
    # CPU tensors: the gates only look at size and layout. A stride-0 view
    # stands in for a big input without allocating it.
    return torch.empty(1, dtype=torch.uint8).expand(nbytes)


def test_gates_use_their_own_cutoff():
    ca = _stub(AR_MAX=32 * MiB, AG_MAX=16 * MiB, RS_MAX=128 * MiB)
    assert ca.should_custom_ar(bf16(32 * MiB))
    assert not ca.should_custom_ar(bf16(32 * MiB + 16))
    assert ca.should_custom_rs(bf16(128 * MiB), 0)
    assert not ca.should_custom_rs(bf16(128 * MiB + 64), 0)
    assert ca.should_custom_ag(bf16(16 * MiB))
    assert not ca.should_custom_ag(bf16(16 * MiB + 16))


def test_zero_disables_only_that_op():
    small = bf16(4 * MiB)
    ca = _stub(AR_MAX=0)
    assert not ca.should_custom_ar(small)
    assert ca.should_custom_rs(small, 0) and ca.should_custom_ag(small)
    ca = _stub(RS_MAX=0)
    assert not ca.should_custom_rs(small, 0)
    assert ca.should_custom_ar(small) and ca.should_custom_ag(small)
    ca = _stub(AG_MAX=0)
    assert not ca.should_custom_ag(small)
    assert ca.should_custom_ar(small) and ca.should_custom_rs(small, 0)


def test_ar_min_applies_to_ar_only():
    small = bf16(1 * MiB)
    ca = _stub(min_size=2 * MiB)
    assert not ca.should_custom_ar(small)
    assert ca.should_custom_rs(small, 0) and ca.should_custom_ag(small)


def test_gfx9_prefill_gate():
    ca = _stub(gfx1250=False, AR_MAX=4 * GiB)
    big = _t(768 * MiB)
    assert ca._fits_custom_ar_size(big)
    assert not ca._fits_custom_ar_size(big, prefill_support=True)
    assert not ca._fits_custom_ar_size(_t(GiB + 16))


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)} passed")
