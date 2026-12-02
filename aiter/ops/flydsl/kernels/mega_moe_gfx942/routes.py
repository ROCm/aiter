# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Which path a MegaMoEGfx942 call runs, from the rows every EP rank passes in it.

The three paths run different protocols, so every rank must take the same one: the
caller passes the rows of every rank (the same list on every rank, as sglang's DP counts
are) and ``RoutePolicy.pick`` decides from them alone:

- small_M up to ``small_max`` rows on the busiest rank (and the small-input capacity);
- the main path up to ``main_max`` rows on the busiest rank and ``main_total`` rows over
  all ranks: its time follows the routes it receives, about total x top-k / world_size
  rows per rank;
- large_M above: its time follows the 256-row blocks of the busiest rank, at least one per
  local expert, almost whatever the rows (MI308X, DeepSeek-V4.1-Flash on 4 ranks: about
  4.4 ms per layer from 128 to 4096 rows per rank). It pays once every rank brings many
  rows, not while one rank prefills and the others decode (4096, 2, 2, 2: main 3.5 ms,
  large_M 5.5 ms).

The thresholds are measured per (CUs, EP ranks, H, I, experts per rank, top-k, quant) by
``op_tests/multigpu_tests/bench_mega_moe_gfx942.py --tune``. A layer without a row takes
the row of the same layer with the nearest experts per rank (redundant experts change
that count), else its device's default.
"""

from dataclasses import dataclass

SMALL_M, MAIN, LARGE_M = "small_M", "main", "large_M"
ROUTES = (SMALL_M, MAIN, LARGE_M)
# Above any call: max_tok_per_rank is at most 16384.
UNBOUNDED = 1 << 30


@dataclass(frozen=True)
class RoutePolicy:
    """Row thresholds of the paths (module docstring). The default sends every call that
    small_M cannot take to large_M, as MegaMoEV2's routes do."""

    small_max: int = UNBOUNDED
    main_max: int = 0
    main_total: int = UNBOUNDED

    def pick(self, counts, *, small_rows=0, large=True):
        """The path of a call whose EP ranks pass ``counts`` rows (a rank without rows
        passes one padding row); ``small_rows``: small_M's capacity (0: no small_M);
        ``large``: whether large_M may run."""
        rows = [max(int(c), 1) for c in counts]
        busiest, total = max(rows), sum(rows)
        if busiest <= min(self.small_max, small_rows):
            return SMALL_M
        if large and (busiest > self.main_max or total > self.main_total):
            return LARGE_M
        return MAIN


# (CUs, EP ranks, H, I, experts per rank, top-k, quant) -> RoutePolicy
_TUNED = {
    # MI308X, DeepSeek-V4.1-Flash, 4 ranks: --tune with the top-6 sampled from expert
    # distributions sglang recorded on the model (random-token prompts; LongBench-v2
    # documents fit the same), the experts placed by load. The main path wins up to
    # 12290 rows over the ranks (4096 x 3 + 2: 6.0 vs 6.5 ms) and wherever one rank
    # prefills (8192, 2, 2, 2: 5.4 vs 6.2 ms); large_M from 16384 (8192, 8192, 2, 2:
    # 7.9 vs 8.1 ms). Uniform routing would move the bound to about 10.7k rows.
    (80, 4, 5120, 2304, 96, 6, "a8w4"): RoutePolicy(512, UNBOUNDED, 14338),
}
# The devices' defaults (not measured for the layer): on MI300X / MI325X large_M is
# faster than the main path from about 1000 tokens per rank (DeepSeek-V4-Flash, 8 ranks,
# uniform routing); on MI308X past 2048 (DeepSeek-V4.1-Flash, 4 ranks alike).
_DEFAULT = {304: RoutePolicy(main_max=1024), 80: RoutePolicy(512, 2048)}


def policy_for(*, cus, world_size, model_dim, inter_dim, experts, topk, quant):
    """The measured RoutePolicy of a layer, else that of the same layer with the nearest
    experts per rank, else the device's default."""
    local = experts // world_size
    key = (cus, world_size, model_dim, inter_dim, local, topk, quant)
    if key in _TUNED:
        return _TUNED[key]
    same = [k for k in _TUNED if k[:4] + k[5:] == key[:4] + key[5:]]
    if same:
        return _TUNED[min(same, key=lambda k: (abs(k[4] - local), k[4]))]
    return _DEFAULT.get(cus, RoutePolicy())
