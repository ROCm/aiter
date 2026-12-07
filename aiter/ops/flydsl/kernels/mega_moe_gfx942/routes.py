# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Which path a MegaMoEGfx942 call runs, from every EP rank's rows (the same list on
every rank, as sglang's DP counts are): small_M up to ``small_max`` on the busiest rank,
main up to ``main_max`` there and ``main_total`` over all ranks, large_M above (on
MI308X, DeepSeek-V4.1-Flash EP4: about 4.4 ms per layer from 128 to 4096 rows per rank,
against 3.5 ms on main while one rank prefills: 4096, 2, 2, 2). With ``hybrid`` (and an
instance that has the hybrid path) every call small_M does not take runs the hybrid
path. The thresholds are measured per (CUs, EP ranks, H, I, experts per rank, top-k) by
``bench_mega_moe_gfx942.py --tune``; a layer without a row takes the nearest one's.
Where the busiest rank passes ``hybrid_main_pct`` percent of the rows or more (one rank
prefilling), the call runs main tasks only: the other ranks' combine then goes
to one rank, over one link each, and bounds the call, and main tasks return rows
sooner than large_M tasks (MI300X, EP4 DeepSeek-V4-Flash, rank 0 sending 192 rows to
every expert: large_M 13% slower than main). So it does up to ``hybrid_main_max`` rows
on the busiest rank: a large_M task of a busy expert then lengthens a short call.
Those calls run on the main path itself: the hybrid kernel's main tasks keep the ratio
loads pass by pass and carry large_M's code (more spills), 0.3-2.6% slower (MI300X,
DeepSeek-V4.1-Flash on 4 and 8 ranks, 384 rows per rank and one rank prefilling).
"""

from dataclasses import dataclass

SMALL_M, MAIN, LARGE_M, HYBRID = "small_M", "main", "large_M", "hybrid"
ROUTES = (SMALL_M, MAIN, LARGE_M, HYBRID)
# Above any call: max_tok_per_rank is at most 16384.
UNBOUNDED = 1 << 30


@dataclass(frozen=True)
class RoutePolicy:
    """Row thresholds of the paths (module docstring). The default sends every call that
    small_M cannot take to large_M, as MegaMoEV2's routes do."""

    small_max: int = UNBOUNDED
    main_max: int = 0
    main_total: int = UNBOUNDED
    hybrid: bool = False
    hybrid_main_pct: int = 0
    hybrid_main_max: int = 0

    def hybrid_main_only(self, counts):
        """Whether a call whose ranks pass ``counts`` rows runs main tasks only (``pick``:
        on the main path; an explicit hybrid call: the hybrid kernel's main tasks): the
        busiest rank passes at least ``hybrid_main_pct`` percent of the rows (0: never)
        or at most ``hybrid_main_max`` rows."""
        rows = [max(int(c), 1) for c in counts]
        busiest, pct = max(rows), self.hybrid_main_pct
        return busiest <= self.hybrid_main_max or (
            0 < pct and 100 * busiest >= pct * sum(rows)
        )

    def pick(self, counts, *, small_rows=0, large=True, hybrid=False):
        """The path of a call whose ranks pass ``counts`` rows (no rows: one padding
        row); ``small_rows``: small_M's capacity (0: none); ``large`` / ``hybrid``:
        large_M / the hybrid path may run.
        """
        rows = [max(int(c), 1) for c in counts]
        busiest, total = max(rows), sum(rows)
        if busiest <= min(self.small_max, small_rows):
            return SMALL_M
        if hybrid and self.hybrid:
            return MAIN if self.hybrid_main_only(counts) else HYBRID
        if large and (busiest > self.main_max or total > self.main_total):
            return LARGE_M
        return MAIN


# (CUs, EP ranks, H, I, experts per rank, top-k) -> RoutePolicy
_TUNED = {
    # MI308X, DeepSeek-V4.1-Flash, 4 ranks: --tune with the top-6 sampled from expert
    # distributions sglang recorded on the model (random-token prompts; LongBench-v2
    # documents fit the same), the experts placed by load. The main path wins up to
    # 12290 rows over the ranks (4096 x 3 + 2: 6.0 vs 6.5 ms) and wherever one rank
    # prefills (8192, 2, 2, 2: 5.4 vs 6.2 ms); large_M from 16384 (8192, 8192, 2, 2:
    # 7.9 vs 8.1 ms). Uniform routing would move the bound to about 10.7k rows. With
    # the main tasks' row variants every 16 rows (bench_mega_moe_gfx942.py, 8 layers,
    # top-6 from the random-token and LongBench-v2 distributions, experts placed by
    # load, and uniform routing; ABBA or two rounds): the hybrid path is 5-10% faster
    # than the faster of main / large_M over 256 to 8192 rows per rank and the
    # rank-imbalanced calls of the recorded distributions; large_M wins only where the
    # experts have the same rows past about 192 (uniform routing, 3072 x 4: 1.4% with
    # tail_min 192; every expert at 224 / 256 / 448 / 512 rows: 2.4-3.4%). small_M
    # beats the hybrid path up to 288 / 352 / 448 rows per rank (random-token /
    # LongBench-v2 / uniform; 512: 11-13% slower). The main path beats it from 75% of
    # the rows on one rank (4096, 2, 2, 2: 0.7-4.1%; 2048, 512, 2, 2 and 4096, 1024,
    # 2, 2: 0.5-3.2%; 8192, 2048, 2, 2: -4.4..+2.9%) and up to 512 rows per rank
    # (LongBench-v2 and uniform 2-2.5%, random-token about even).
    (80, 4, 5120, 2304, 96, 6): RoutePolicy(
        320, UNBOUNDED, 14338, hybrid=True, hybrid_main_pct=75, hybrid_main_max=512
    )
}
# The devices' defaults (not measured for the layer): on MI300X / MI325X large_M is
# faster than the main path from about 1000 tokens per rank (DeepSeek-V4-Flash, 8 ranks,
# uniform routing); on MI308X past 2048 (DeepSeek-V4.1-Flash, 4 ranks alike). On MI300X
# the hybrid path is within 2.5% of the faster of the two on every extend step measured
# (bench_mega_moe_gfx942.py: DeepSeek-V4-Flash, -V4.1-Flash and MiMo-V2.6-Flash on 4
# and 8 ranks, 256 to 8192 rows per rank, uniform, random-token and LongBench-v2
# routing) and 1.5-4% faster over the steps of the recorded distributions, with main
# tasks only from 75% of the rows on one rank (DeepSeek-V4.1-Flash, random-token
# routing: 4096, 2, 2, 2 on 4 ranks 1.06 -> 0.99 of main, 8192 and 2 on 8 ranks 1.085
# -> 0.99, 4096, 1024, 2, 2 1.04 -> 0.99; 4096, 4096, 2, 2 0.95 -> 1.0) and up to 448
# rows per rank (384 on 4 ranks 1.06 -> 1.02 of main, 256 on 8 ranks 1.07 -> 0.98; 512
# on 8 ranks 0.93 -> 0.96). small_M there is the fastest path up to 256 rows per rank
# and 5-8% slower than main at 512 (DeepSeek-V4.1-Flash on 4 and 8 ranks, -V4-Flash on
# 8). On MI308X the hybrid path is 6% faster than the faster of main / large_M over 256
# to 8192 rows per rank (DeepSeek-V4-Flash and MiMo-V2.6-Flash on 4 ranks, uniform
# routing; 8 ranks not measured), with the main path's 2-3% at up to 512 rows and 1% on
# one rank's prefill as on DeepSeek-V4.1-Flash (_TUNED); small_M beats main up to about
# 320 / 224 rows per rank (DeepSeek-V4-Flash / MiMo-V2.6-Flash; at 256 rows 13% faster
# / 4% slower).
_DEFAULT = {
    304: RoutePolicy(256, 1024, hybrid=True, hybrid_main_pct=75, hybrid_main_max=448),
    80: RoutePolicy(256, 2048, hybrid=True, hybrid_main_pct=75, hybrid_main_max=512),
}


def policy_for(*, cus, world_size, model_dim, inter_dim, experts, topk):
    """The layer's measured RoutePolicy, else its nearest one's, else the device's."""
    local = experts // world_size
    key = (cus, world_size, model_dim, inter_dim, local, topk)
    if key in _TUNED:
        return _TUNED[key]
    same = [k for k in _TUNED if k[:4] + k[5:] == key[:4] + key[5:]]
    if same:
        return _TUNED[min(same, key=lambda k: (abs(k[4] - local), k[4]))]
    return _DEFAULT.get(cus, RoutePolicy())
