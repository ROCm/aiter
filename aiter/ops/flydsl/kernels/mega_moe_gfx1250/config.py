# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250-only launch geometry for Stage2-fused MegaMoE."""

import os

_WAVE_SIZE = 32
_LANE_MASK = _WAVE_SIZE - 1
_LOG2_WAVE_SIZE = 5


def route_weight_bits(w_bits):
    """A routing weight's f32 bits, rounded to bf16 precision (still f32 bits).

    The non-compact grouped path applies ``topk_weight.to(bf16)`` (fused into
    its route kernel as ``w_f32.to(BFloat16).to(Float32)``, see
    ``moe_fused_route_quant_scatter``), and so does the DeepSeek reference gate
    (``weights.type_as(x)``). The compact / S1F / megakernel dispatches must
    round the same way, or every routed expert's gemm2 contribution differs by
    up to one bf16 ulp from the mori path -- enough to cost DSR1 ~0.7 MLPerf
    exact_match. Takes and returns an i32 (``fx.Int32``-convertible) value.
    """
    import flydsl.expr as fx

    return (
        fx.Int32(w_bits)
        .bitcast(fx.Float32)
        .to(fx.BFloat16)
        .to(fx.Float32)
        .bitcast(fx.Int32)
    )


# The FlyDSL dispatch uses TDM and has a tight LDS budget (one hidden-dim payload
# tile per warp). From a gfx1250 EP4 hidden-7168 geometry sweep; topk does not
# move the dispatch half.
#   ct      64x8  128x8  64x16 128x16     (dispatch us, graph)
#   64      50.0   49.8   57.6   56.6
#   512     53.3   53.2   63.5   62.5
#   1024    73.2   65.5   72.5   72.1
#   2048   108.8   91.8  113.3   99.6
#   4096   187.3  157.6  155.6  161.2
_DISPATCH_EP4_TDM = (
    (512, 128, 8),
    (2048, 128, 8),
    (4096, 64, 16),
    (None, 128, 16),
)

# EP8 TDM: no dedicated sweep yet, so the EP4 columns carry over with the 4096
# bucket folded into the tail.
_DISPATCH_EP8_TDM = (
    (512, 128, 8),
    (2048, 128, 8),
    (None, 128, 16),
)

# Compact (stage1_fused) dispatch: (bound, block, warp, route_parallel). One
# warp's remote TDM stores retire serially, so decode walks routes and wants
# about one warp per route (tokens * topk); prefill keeps the token-major walk,
# where one load feeds all topk stores. EP4 h7168 topk6 fp4 wire, dispatch us:
#   tpr   token-major 64x8   route 64x8   96x16   192x8   192x16   384x8
#   1           27.3            10.7
#   64          29.6            11.8
#   128                                           13.2
#   256         31.0            21.2      16.3    14.4
#   512         32.0            34.2                       18.6     18.8
#
# The tail entry covers everything above 512, which the rows above never
# reached. Retuned for the prefill sizes, dispatch us at inter 2048, random
# routing:
#
#   tpr     128x16 tok-major   128x16 route   192x16 tok-major   192x16 route
#   4096        87.2              90.4             96.9              85.2
#   16384      299.0             314.0            297.2             294.2
#
# Both fields matter: either change on its own is slower than the entry it
# replaces at both sizes. 384x16 is slower again, 54.0us at tpr 1536 vs 48.7.
# EP2 top-6 and EP4 top-9 keep their own tables below; this generic tail is
# the one the mid-size route overlay (_COMPACT_ROUTE_SPEC) refines.
_DISPATCH_COMPACT = (
    (64, 64, 8, True),
    (256, 192, 8, True),
    (512, 192, 16, True),
    (None, 192, 16, True),
)
# The compact dispatch refines the schedule above: up to _COMPACT_ROUTE_UPTO
# tokens per rank, the steps past 256 walk routes with (block, warp) =
# _COMPACT_ROUTE_SPEC; above it the tail entry applies. From DSV4.1-Flash DEP4
# on MI455X, MLPerf Endpoints agentic c512.
_COMPACT_ROUTE_UPTO = 1024
_COMPACT_ROUTE_SPEC = (384, 16)

# EP4 h7168 topk9 (topk8 + the fused shared expert) fp4 wire. Route-parallel
# wins at every size here, prefill included; the topk8 table's 384-block decode
# geometry loses to 1024x8. Dispatch us, MegaMoE microbenchmark (eager):
#   tpr    old table            this table
#   64     22.7 (64x8)          15.9 (256x8)
#   256    24.0 (192x8)         17.8 (256x16)
#   1024   37.9 (384x16)        31.9 (1024x8)
#   1536   47.8 (384x16)        38.5 (1024x8)
#   8192   171.7 (128x16 tok)   100.3 (512x16)
#   16384  314 (128x16 tok)     182 (512x16)
_DISPATCH_COMPACT_EP4_TOPK9 = (
    (64, 256, 8, True),
    (256, 256, 16, True),
    (2048, 1024, 8, True),
    (4096, 256, 16, True),
    (None, 512, 16, True),
)


# EP2 h5120 topk6 fp4 (DSV4.1 Flash). The EP4 tail is token-major 128x16 past
# 4096 tokens/rank. On this geometry that tail is slower than 256x16, and
# route-parallel grids (256/384/512/1024) are slower still: each token hits
# about two peers, so fanning six routes does not hide the deduped stores.
# MegaMoE microbenchmark, scatter compact path, tpr 8192, per layer:
#   128x16 token-major  1075 us
#   256x16 token-major  1059 us
#   512x16 route        1072 us
_DISPATCH_COMPACT_EP2_TOPK6 = (
    (64, 64, 8, True),
    (256, 192, 8, True),
    (512, 192, 16, True),
    (1536, 384, 16, True),
    (4096, 256, 16, True),
    (None, 256, 16, False),
)


def _compact_dispatch_schedule(world_size: int, topk: int):
    if (int(world_size), int(topk)) == (4, 9):
        return _DISPATCH_COMPACT_EP4_TOPK9
    if (int(world_size), int(topk)) == (2, 6):
        return _DISPATCH_COMPACT_EP2_TOPK6
    return _DISPATCH_COMPACT
#: Routes one compact-plan workgroup keeps in LDS (the route table and the
#: staged send list). A launch whose workgroups can carry more tallies them
#: through tok_map in global memory instead.
_LDS_ROUTE_CAP = 8192
#: Most workgroups one compact-plan launch runs the plan on.
_PLAN_MAX_BLOCKS = 16


def compact_plan_blocks(routes: int) -> int:
    """Workgroups for ``tdm_compact_plan``: one per ``_LDS_ROUTE_CAP`` routes.

    A single workgroup keeps decode on the one-CU path; past the LDS route cap
    the tally and the tok_map rewrite are bound by one CU's memory throughput,
    so prefill splits the routes across blocks.
    """
    env = os.environ.get("AITER_TDM_COMPACT_PLAN_BLOCKS")
    if env:
        return max(1, min(_PLAN_MAX_BLOCKS, int(env)))
    routes = max(1, int(routes))
    return max(1, min(_PLAN_MAX_BLOCKS, -(-routes // _LDS_ROUTE_CAP)))


def early_rows_limit(topk: int) -> int:
    """Most rows a rank can send early from the plan's own launch
    (AITER_FLYDSL_S1F_EARLY 3 and 4).

    A thread writes one route slot, and the peers wait for every slot of a row,
    used or not. The stage-1 plan launches 16 waves up to 96 rows and more above,
    so it is the narrow steps that set the limit: at 160 rows they would never
    finish, while a test of full steps alone passes. AITER_TDM_COMPACT_PLAN_WAVES
    sets the width of every launch, never below those 16."""
    env = os.environ.get("AITER_TDM_COMPACT_PLAN_WAVES")
    waves = max(16, int(env)) if env else 16
    return waves * _WAVE_SIZE // int(topk)


def compact_plan_route_cap(plan_blocks: int) -> int | None:
    """The most routes a compact-plan launch of ``plan_blocks`` workgroups can
    carry, when the block count itself proves it; else None.

    ``compact_plan_blocks`` gives a single workgroup only to a launch of at most
    ``_LDS_ROUTE_CAP`` routes, so such a launch never needs the global route
    path, whatever ``max_routes`` the arena was sized for. Every decode step is
    one. With $AITER_TDM_COMPACT_PLAN_BLOCKS set the block count no longer
    follows the routes, and nothing is proven.
    """
    if os.environ.get("AITER_TDM_COMPACT_PLAN_BLOCKS") or int(plan_blocks) != 1:
        return None
    return _LDS_ROUTE_CAP


def compact_plan_route_table(
    *, max_routes: int, plan_blocks: int, route_cap: int | None = None
) -> tuple[int, int, bool]:
    """``(route_vec, chunk_cap, merge_routes)`` of a compact-plan build.

    ``route_vec`` is the tally's vector width and follows ``max_routes`` alone.
    ``chunk_cap`` bounds one workgroup's routes: ``max_routes`` (or
    ``route_cap``, the launch's own bound, when smaller) split over
    ``plan_blocks``, rounded up to ``route_vec``. ``merge_routes``: the chunk fits
    the LDS route table.
    """
    max_routes = max(1, int(max_routes))
    if max_routes % 4 == 0:
        route_vec = 4
    elif max_routes % 2 == 0:
        route_vec = 2
    else:
        route_vec = 1
    bound = max_routes if route_cap is None else min(max_routes, int(route_cap))
    per_block = -(-bound // int(plan_blocks))
    chunk_cap = -(-per_block // route_vec) * route_vec
    return route_vec, chunk_cap, chunk_cap <= _LDS_ROUTE_CAP


_DISPATCH_TDM_SCHEDULES = {
    (4, 7168, 8): _DISPATCH_EP4_TDM,
    (4, 7168, 6): _DISPATCH_EP4_TDM,
    (8, 7168, 8): _DISPATCH_EP8_TDM,
    (8, 7168, 6): _DISPATCH_EP8_TDM,
}


def _select_dispatch_config(
    world_size: int, hidden_dim: int, topk: int
) -> dict[str, object]:
    schedule = _DISPATCH_TDM_SCHEDULES.get((world_size, hidden_dim, topk))
    if schedule is None:
        schedule = _DISPATCH_EP8_TDM if world_size == 8 else _DISPATCH_EP4_TDM
    _, block, warp = schedule[-1]
    return {
        "dispatch_block_num": block,
        "dispatch_warp_num_per_block": warp,
        "schedule": schedule,
    }
