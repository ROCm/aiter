# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU tests of the decode MoE chain's tuning configs (names, legality, candidates). No GPU."""

import pytest

from aiter.ops.flydsl.kernels.mega_moe_tp.decode_moe_cfg import (
    LDS_LIMIT,
    ROUTE_PREFIX,
    RouterCfg,
    router_candidates,
)

ALL_ROWS = (8, 9, 16, 17, 24, 32, 33, 57, 58, 64, 65, 96, 128)


@pytest.mark.parametrize("n", ALL_ROWS)
def test_defaults_round_trip_and_are_legal(n):
    r = RouterCfg.default(n)
    assert r.fits(n) and RouterCfg.parse(r.name()) == r


@pytest.mark.parametrize("n", (8, 16, 32, 64, 128))
def test_candidates_start_with_default_and_are_unique_and_legal(n):
    rc = router_candidates(n)
    assert rc[0] == RouterCfg.default(n)
    assert len(set(rc)) == len(rc)
    assert all(c.fits(n) and RouterCfg.parse(c.name()) == c for c in rc)
    # the split-K factor is a tuning field: more than the default's is enumerated
    assert len({c.split_k for c in rc}) > 1


@pytest.mark.parametrize(
    "bad", ["", "x", "sbm16_skw4", "sbm17_skw4_spf2_stn64_g1pf3_g2tn256_g2pf2_prion"]
)
def test_bad_names_are_rejected(bad):
    with pytest.raises(ValueError):
        RouterCfg.parse(bad)


def test_direct_router_needs_the_kernels_split_k():
    """The ``direct`` kernel asserts split_k == 48 at compile time: a name with another split-K does not fit."""
    assert RouterCfg("direct", 48, 64).fits(8)
    for split_k in (8, 16, 24, 32, 96):
        assert not RouterCfg("direct", split_k, 64).fits(8), split_k


def test_zero_valued_names_do_not_divide_by_zero():
    for name in (
        "nblocks_s0_bk64_w2_nb1_q0",
        "nblocks_s48_bk0_w2_nb1_q0",
        "direct_s0_bk0",
    ):
        cfg = RouterCfg.parse(ROUTE_PREFIX + name)
        for m in (8, 16, 32, 100):
            assert not cfg.fits(m), (name, m)


def test_router_configs_must_fit_the_lds():
    """``decode_router_gemm_nblocks`` keeps ``nbw`` n-blocks of the whole split-K slice in LDS: a name whose
    footprint exceeds the workgroup's LDS (here 598016 B for s8 / bk64 / w2 / nb8) is not a candidate.
    """
    big = RouterCfg("nblocks", 8, 64, 2, 8, 0)
    assert big.lds_bytes() == 598016
    assert not big.fits(32)
    assert RouterCfg.default(32).lds_bytes() <= LDS_LIMIT
    for m in ALL_ROWS:
        assert all(c.lds_bytes() <= LDS_LIMIT for c in router_candidates(m))
