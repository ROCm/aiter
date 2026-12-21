# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Which path a MegaMoEGfx942 call runs, from every EP rank's rows: small_M up to
``small_max`` on the busiest rank, the hybrid path above (with ``hybrid``; else the main
path). The picks need the rows, the same list on every rank, which a call passes as
``counts`` (or ``max_tokens`` for every rank): a call with neither runs the hybrid path
with every large_M task its split takes (the main path without ``hybrid``), never
small_M or the main-only rule below. The thresholds are measured per (CUs, EP ranks, H,
I, experts per rank, top-k) by ``bench_mega_moe_gfx942.py --tune``; a layer without a
row takes the nearest one's. Where the busiest rank passes ``hybrid_main_pct`` percent
of the rows or more (one rank prefilling), the call runs main tasks only: the other
ranks' combine then goes to one rank, over one link each, and bounds the call, and main
tasks return rows sooner than large_M tasks (MI300X, EP4 DeepSeek-V4-Flash, rank 0
sending 192 rows to every expert: large_M 13% slower than main). So it does up to
``hybrid_main_max`` rows on the busiest rank: a large_M task of a busy expert then
lengthens a short call. Those calls run on the main path itself: the hybrid kernel's
main tasks keep the ratio loads pass by pass and carry large_M's code (more spills),
0.3-2.6% slower (MI300X, DeepSeek-V4.1-Flash on 4 and 8 ranks, 384 rows per rank and one
rank prefilling). large_M runs only as the hybrid path's tasks: alone it was the fastest
path only where every expert has the same rows past about 192 (MI308X, uniform routing,
2.4-3.4%) or every rank but one 4096 (MI300X, 2-3%), never on the recorded expert
distributions.
"""

from dataclasses import KW_ONLY, dataclass

SMALL_M, MAIN, HYBRID = "small_M", "main", "hybrid"
ROUTES = (SMALL_M, MAIN, HYBRID)
# Above any call: max_tok_per_rank is at most 16384.
UNBOUNDED = 1 << 30


@dataclass(frozen=True)
class RoutePolicy:
    """Row thresholds of the paths (module docstring), all but ``small_max`` by keyword.
    The default sends every call that small_M cannot take to the hybrid path."""

    small_max: int = UNBOUNDED
    _: KW_ONLY
    hybrid: bool = True
    hybrid_main_pct: int = 0
    hybrid_main_max: int = 0

    def hybrid_main_only(self, counts):
        """Whether a call whose ranks pass ``counts`` rows runs main tasks only
        (``pick``: on the main path; an explicit hybrid call: the hybrid kernel's main
        tasks): the busiest rank passes at least ``hybrid_main_pct`` percent of the rows
        (0: never) or at most ``hybrid_main_max`` rows."""
        rows = [max(int(c), 1) for c in counts]
        busiest, pct = max(rows), self.hybrid_main_pct
        return busiest <= self.hybrid_main_max or (
            0 < pct and 100 * busiest >= pct * sum(rows)
        )

    def pick(self, counts, *, small_rows=0):
        """The path of a call whose ranks pass ``counts`` rows (no rows: one padding
        row); ``small_rows``: small_M's capacity (0: none)."""
        busiest = max(max(int(c), 1) for c in counts)
        if busiest <= min(self.small_max, small_rows):
            return SMALL_M
        if self.hybrid and not self.hybrid_main_only(counts):
            return HYBRID
        return MAIN


# (CUs, EP ranks, H, I, experts per rank, top-k) -> RoutePolicy
_TUNED = {
    # MI308X, DeepSeek-V4.1-Flash, 4 ranks (bench_mega_moe_gfx942.py, 8 layers, top-6
    # from the expert distributions sglang recorded on the model: random-token prompts
    # and LongBench-v2 documents, the experts placed by load; and uniform routing; ABBA
    # or two rounds; the main tasks' row variants every 16 rows): the hybrid path is
    # 5-10% faster than the faster of main / large_M over 256 to 8192 rows per rank and
    # the rank-imbalanced calls of the recorded distributions; large_M wins only where
    # the experts have the same rows past about 192 (uniform routing, 3072 x 4: 1.4%
    # with tail_min 192; every expert at 224 / 256 / 448 / 512 rows: 2.4-3.4%). small_M
    # beats the hybrid path up to 288 / 352 / 448 rows per rank (random-token /
    # LongBench-v2 / uniform; 512: 11-13% slower). The main path beats it from 75% of
    # the rows on one rank (4096, 2, 2, 2: 0.7-4.1%; 2048, 512, 2, 2 and 4096, 1024,
    # 2, 2: 0.5-3.2%; 8192, 2048, 2, 2: -4.4..+2.9%) and up to 512 rows per rank
    # (LongBench-v2 and uniform 2-2.5%, random-token about even).
    (80, 4, 5120, 2304, 96, 6): RoutePolicy(
        320, hybrid_main_pct=75, hybrid_main_max=512
    )
}
# The devices' defaults (not measured for the layer). On MI300X the hybrid path is
# within 2.5% of the faster of main / large_M on every extend step measured
# (bench_mega_moe_gfx942.py: DeepSeek-V4-Flash, -V4.1-Flash and MiMo-V2.6-Flash on 4 and
# 8 ranks, 256 to 8192 rows per rank, uniform, random-token and LongBench-v2 routing;
# DeepSeek-V4.1-Flash again with and without the experts placed by load and with
# rank-imbalanced calls: 0.92-1.04 of it) and 1.5-4% faster over the steps of the
# recorded distributions, with main tasks only from 75% of the rows on one rank
# (DeepSeek-V4.1-Flash, random-token routing: 4096, 2, 2, 2 on 4 ranks 1.06 -> 0.99 of
# main, 8192 and 2 on 8 ranks 1.085 -> 0.99, 4096, 1024, 2, 2 1.04 -> 0.99; 4096, 4096,
# 2, 2 0.95 -> 1.0) and up to 448 rows per rank (384 on 4 ranks 1.06 -> 1.02 of main,
# 256 on 8 ranks 1.07 -> 0.98; 512 on 8 ranks 0.93 -> 0.96). small_M there is the
# fastest path up to 256 rows per rank and 5-8% slower than main at 512
# (DeepSeek-V4.1-Flash on 4 and 8 ranks, -V4-Flash on 8). On MI308X the hybrid path is
# 6% faster than the faster of main / large_M over 256 to 8192 rows per rank
# (DeepSeek-V4-Flash and MiMo-V2.6-Flash on 4 ranks, uniform routing; 8 ranks not
# measured), with the main path's 2-3% at up to 512 rows and 1% on one rank's prefill as
# on DeepSeek-V4.1-Flash (_TUNED); small_M beats main up to about 320 / 224 rows per
# rank (DeepSeek-V4-Flash / MiMo-V2.6-Flash; at 256 rows 13% faster / 4% slower).
_DEFAULT = {
    304: RoutePolicy(256, hybrid_main_pct=75, hybrid_main_max=448),
    80: RoutePolicy(256, hybrid_main_pct=75, hybrid_main_max=512),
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
