# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx1250 MegaMoE compact-plan launch geometry, requiring no launches.

The geometry (``compact_plan_blocks``, ``compact_plan_route_cap``,
``compact_plan_route_table``) lives in ``mega_moe_gfx1250/config.py``, which
imports nothing but ``os``. It is loaded from its own path, so these tests run
without FlyDSL, MoRI or a GPU. The last ones, on the plan's LDS budget with a
route cap, import the kernel modules and skip without FlyDSL; none launches.

The property under test: a decode step of an arena built for a large
``max_tokens_per_rank`` (a server's --max-num-batched-tokens, e.g. 32768, so
max_routes 131072 at top-4) keeps its routes in the plan's LDS route table, and
no launch ever carries more routes than the table its build sized.

    python -m pytest op_tests/test_mega_moe_compact_plan_policy.py
"""

import importlib.util
import pathlib

import pytest

_CONFIG = (
    pathlib.Path(__file__).resolve().parents[1]
    / "aiter/ops/flydsl/kernels/mega_moe_gfx1250/config.py"
)


def _load_config():
    spec = importlib.util.spec_from_file_location("_mega_moe_gfx1250_config", _CONFIG)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cfg = _load_config()

TOPK = 4
ARENA_MAX_ROUTES = 32768 * TOPK  # a server built at max_tokens_per_rank 32768


def _table_before_route_cap(max_routes, plan_blocks):
    """compile_tdm_compact_plan's route table before ``route_cap`` (cc79345f3)."""
    max_routes = max(1, int(max_routes))
    route_vec = 4 if max_routes % 4 == 0 else 2 if max_routes % 2 == 0 else 1
    per_block = -(-max_routes // plan_blocks)
    chunk_cap = -(-per_block // route_vec) * route_vec
    return route_vec, chunk_cap, chunk_cap <= 8192


def _block_chunk(n_routes, plan_blocks, route_vec):
    """Routes one block of the kernel takes at run time (compact_plan.py tally)."""
    per_blk = -(-n_routes // plan_blocks)
    return -(-per_blk // route_vec) * route_vec


@pytest.fixture(autouse=True)
def _blocks_follow_routes(monkeypatch):
    monkeypatch.delenv("AITER_TDM_COMPACT_PLAN_BLOCKS", raising=False)


@pytest.mark.parametrize("tokens", [1, 8, 32, 96, 128, 160, 1024, 2048])
def test_decode_keeps_its_routes_in_lds(tokens):
    routes = tokens * TOPK
    blocks = cfg.compact_plan_blocks(routes)
    cap = cfg.compact_plan_route_cap(blocks)
    assert blocks == 1 and cap == cfg._LDS_ROUTE_CAP and routes <= cap
    # the build without the launch bound tallies through tok_map ...
    assert _table_before_route_cap(ARENA_MAX_ROUTES, blocks)[2] is False
    # ... and with it keeps the routes and the send list in LDS
    route_vec, chunk_cap, merge = cfg.compact_plan_route_table(
        max_routes=ARENA_MAX_ROUTES, plan_blocks=blocks, route_cap=cap
    )
    assert (route_vec, chunk_cap, merge) == (4, cfg._LDS_ROUTE_CAP, True)
    assert _block_chunk(routes, blocks, route_vec) <= chunk_cap


@pytest.mark.parametrize(
    "max_routes", [1, 3, 6, 512, 8190, 8192, 8196, 24576, 131072, 393216]
)
@pytest.mark.parametrize("plan_blocks", [1, 2, 3, 16])
def test_without_a_route_cap_the_table_is_unchanged(max_routes, plan_blocks):
    got = cfg.compact_plan_route_table(max_routes=max_routes, plan_blocks=plan_blocks)
    assert got == _table_before_route_cap(max_routes, plan_blocks)


@pytest.mark.parametrize("max_routes", [1, 512, 6144, 8192])
def test_a_cap_at_or_above_max_routes_changes_nothing(max_routes):
    """An arena already small enough (a bench at -tpr <= 2048) builds the same table."""
    got = cfg.compact_plan_route_table(
        max_routes=max_routes, plan_blocks=1, route_cap=cfg._LDS_ROUTE_CAP
    )
    assert got == _table_before_route_cap(max_routes, 1)


def _route_counts():
    edges = [1, 2, 3, 4, 96, 97, 384, 385, 8191, 8192, 8193, 16384, 16385]
    return sorted(set(range(1, ARENA_MAX_ROUTES + 1, 997)) | set(edges))


def test_every_launch_fits_the_table_its_build_sized():
    """Whatever the step's routes: the block count it gets, the cap that count
    proves and the chunk the build sizes from it hold every block's routes."""
    for routes in _route_counts():
        blocks = cfg.compact_plan_blocks(routes)
        cap = cfg.compact_plan_route_cap(blocks)
        if cap is not None:
            assert routes <= cap, (routes, blocks, cap)
        route_vec, chunk_cap, merge = cfg.compact_plan_route_table(
            max_routes=ARENA_MAX_ROUTES, plan_blocks=blocks, route_cap=cap
        )
        assert _block_chunk(routes, blocks, route_vec) <= chunk_cap, routes
        if blocks < cfg._PLAN_MAX_BLOCKS:  # decode, and prefill up to 15 blocks
            assert merge, (routes, chunk_cap)
        else:  # the clamped count: the build (and kernel) it had before
            assert (route_vec, chunk_cap, merge) == _table_before_route_cap(
                ARENA_MAX_ROUTES, blocks
            ), routes


@pytest.mark.parametrize("blocks", [1, 2, 3, 8, 15])
def test_a_launch_below_the_block_limit_is_capped_per_block(blocks):
    """b blocks prove at most b * _LDS_ROUTE_CAP routes, so each block's chunk
    fits the LDS route table whatever the arena's max_routes."""
    cap = cfg.compact_plan_route_cap(blocks)
    assert cap == blocks * cfg._LDS_ROUTE_CAP
    _, chunk_cap, merge = cfg.compact_plan_route_table(
        max_routes=ARENA_MAX_ROUTES, plan_blocks=blocks, route_cap=cap
    )
    assert merge and chunk_cap <= cfg._LDS_ROUTE_CAP


def test_the_clamped_block_count_is_not_capped():
    """At _PLAN_MAX_BLOCKS the count is clamped: a launch there may carry any
    number of routes, so it keeps its build, and its kernel, unchanged."""
    assert cfg.compact_plan_blocks(ARENA_MAX_ROUTES) == cfg._PLAN_MAX_BLOCKS
    assert cfg.compact_plan_route_cap(cfg._PLAN_MAX_BLOCKS) is None


@pytest.mark.parametrize("override", ["1", "2", "16"])
def test_a_block_override_proves_nothing(monkeypatch, override):
    """$AITER_TDM_COMPACT_PLAN_BLOCKS decouples the block count from the routes:
    one forced block may carry 131072 routes, so no cap may be claimed."""
    monkeypatch.setenv("AITER_TDM_COMPACT_PLAN_BLOCKS", override)
    assert cfg.compact_plan_blocks(ARENA_MAX_ROUTES) == int(override)
    for blocks in range(1, 17):
        assert cfg.compact_plan_route_cap(blocks) is None


def test_an_empty_block_override_is_unset(monkeypatch):
    """compact_plan_blocks treats an empty $AITER_TDM_COMPACT_PLAN_BLOCKS as unset;
    the cap must agree, or it would refuse decode's LDS path for nothing."""
    monkeypatch.setenv("AITER_TDM_COMPACT_PLAN_BLOCKS", "")
    assert cfg.compact_plan_blocks(512) == 1
    assert cfg.compact_plan_route_cap(1) == cfg._LDS_ROUTE_CAP


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


# --- the plan's LDS budget with a route cap (these import FlyDSL) -----------


def _plan_modules():
    """``compact_plan`` (the LDS budget) and the dispatch stage that picks the
    cap. Both import FlyDSL, so the tests below skip without it."""
    pytest.importorskip("flydsl")
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import compact_plan
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.stages import dispatch_compact

    return compact_plan, dispatch_compact


def _budget(compact_plan, **over):
    args = {
        "npes": 4,
        "experts_per_rank": 32,
        "compact_cap": 65536,
        "max_routes": ARENA_MAX_ROUTES,
        "tile_m": 32,
        "plan_blocks": 1,
        "emit_runs": True,
        "s1f": True,
    }
    args.update(over)
    return compact_plan.compact_plan_lds_bytes(**args)


@pytest.mark.parametrize("emit_runs, tables", [(True, 2), (False, 1)])
def test_the_lds_budget_counts_the_tables_a_route_cap_adds(emit_runs, tables):
    """A decode launch of a large arena has no LDS route table without a cap.
    With one it has the table, and the staged send list where the plan emits
    runs: ``chunk_cap`` dwords each, which the budget must count."""
    compact_plan, _ = _plan_modules()
    s1f = emit_runs  # compile_tdm_compact_plan: s1f implies emit_runs
    base = _budget(compact_plan, emit_runs=emit_runs, s1f=s1f)
    capped = _budget(compact_plan, emit_runs=emit_runs, s1f=s1f, route_cap=8192)
    grown = capped - base
    assert 0 <= grown - tables * 8192 * 4 < tables * 16  # 16-byte aligned tables


def test_a_cap_that_binds_nothing_leaves_the_lds_budget_alone():
    compact_plan, _ = _plan_modules()
    assert _budget(compact_plan, route_cap=ARENA_MAX_ROUTES) == _budget(compact_plan)
    # A small arena already keeps its routes in LDS: the cap adds nothing.
    small = {"max_routes": 4096}
    assert _budget(compact_plan, route_cap=8192, **small) == _budget(
        compact_plan, **small
    )


def _dispatch(max_routes=ARENA_MAX_ROUTES):
    from types import SimpleNamespace

    return SimpleNamespace(
        config=SimpleNamespace(world_size=4, experts_per_rank=32),
        compact=SimpleNamespace(max_routes=max_routes, cap=65536),
    )


@pytest.mark.parametrize("plan_s1f", [True, False])
def test_the_route_cap_is_taken_only_where_its_tables_fit_the_lds(
    monkeypatch, plan_s1f
):
    """The step's tile is chosen for the plan without a cap. A cap whose route
    table and send list no longer fit beside the plan's other tables is not
    taken: that launch keeps the global route path."""
    compact_plan, dispatch_compact = _plan_modules()
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.s1f_stage1 import s1f_flag_m

    pick = dispatch_compact._CompactDispatch._plan_route_cap
    tile = s1f_flag_m(32) if plan_s1f else 32
    shape = {"tile_m": tile, "emit_runs": plan_s1f, "s1f": plan_s1f}
    need = _budget(compact_plan, route_cap=8192, **shape)
    assert need > _budget(compact_plan, **shape)

    monkeypatch.setattr(compact_plan, "compact_plan_lds_limit", lambda: need)
    assert pick(_dispatch(), 1, 32, plan_s1f) == 8192
    monkeypatch.setattr(compact_plan, "compact_plan_lds_limit", lambda: need - 1)
    assert pick(_dispatch(), 1, 32, plan_s1f) is None


def test_no_route_cap_where_the_block_count_proves_none(monkeypatch):
    compact_plan, dispatch_compact = _plan_modules()
    pick = dispatch_compact._CompactDispatch._plan_route_cap
    monkeypatch.setattr(compact_plan, "compact_plan_lds_limit", lambda: 1 << 30)
    assert pick(_dispatch(), 2, 32, True) == 2 * 8192
    assert pick(_dispatch(), 16, 32, True) is None  # the clamped block count
    assert pick(_dispatch(max_routes=4096), 1, 32, True) is None  # binds nothing
