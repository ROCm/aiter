# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250-only launch geometry for Stage2-fused MegaMoE."""

import os

_WAVE_SIZE = 32
_LANE_MASK = _WAVE_SIZE - 1
_LOG2_WAVE_SIZE = 5


def read_megakernel() -> bool:
    return os.environ.get("AITER_MEGAKERNEL", "0").strip() in ("1", "true", "True")


def read_megakernel_min_experts() -> int:
    raw = os.environ.get("AITER_MEGAKERNEL_MIN_EXPERTS", "").strip()
    if not raw:
        return 0
    value = int(raw)
    if value < 0:
        raise ValueError(
            f"AITER_MEGAKERNEL_MIN_EXPERTS must be non-negative, got {raw!r}"
        )
    return value


def megakernel_admits_experts(num_experts: int) -> bool:
    return int(num_experts) >= read_megakernel_min_experts()


def route_weight_bits(w_bits, round_bf16=True):
    """A routing weight's f32 bits, rounded to bf16 precision (still f32 bits).

    Staged launchers keep the original f32 bits unless the megakernel is
    enabled. The non-compact grouped path applies ``topk_weight.to(bf16)`` (fused into
    its route kernel as ``w_f32.to(BFloat16).to(Float32)``, see
    ``moe_fused_route_quant_scatter``), and so does the DeepSeek reference gate
    (``weights.type_as(x)``). The compact / S1F / megakernel dispatches must
    round the same way, or every routed expert's gemm2 contribution differs by
    up to one bf16 ulp from the mori path -- enough to cost DSR1 ~0.7 MLPerf
    exact_match. Takes and returns an i32 (``fx.Int32``-convertible) value.
    """
    import flydsl.expr as fx

    if not round_bf16:
        return fx.Int32(w_bits)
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
