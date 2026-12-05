# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Launch configs of the decode-shape (8-128 row) MoE chain: E128 top-4, H6144 / I768, MXFP4 routed experts plus
an MXFP8 shared expert (MiniMax-M3.1 at TP4).

* ``ExpertCfg``: the routed / shared tile knobs of the GEMM1 + GEMM2 pair (``decode_expert_gemms``).
* ``RouterCfg``: the split-K router GEMM (``decode_router_gemm*``) and where the input quant runs.

The tuned config of every row count is the table of ``decode_small``. Pure Python, no torch / flydsl import.
"""

from dataclasses import dataclass

H, I, E, TOPK = 6144, 768, 128, 4


@dataclass(frozen=True)
class ExpertCfg:
    """Tile knobs of the routed + shared-expert GEMM pair. All outputs are bit-identical for every legal value
    (the K order is kept), so these only trade latency.

    sh_bm: rows per shared gate/up tile; sh_kw: its K-waves; sh_pf: its prefetch depth; sh_tn: columns per shared
    down tile; g1_pf: routed GEMM1 prefetch; g2_tn: routed GEMM2 columns per tile; g2_pf: its prefetch;
    g1_prio: GEMM1 prologue issue priority ``(a, b)`` or None.
    """

    sh_bm: int
    sh_kw: int
    sh_pf: int
    sh_tn: int
    g1_pf: int
    g2_tn: int
    g2_pf: int
    g1_prio: tuple | None = None

    def to_tiles(self) -> dict:
        """The ``tiles`` dict of ``decode_expert_gemms.get_plan``."""
        tiles = {
            "sh_bm": self.sh_bm,
            "sh_kw": self.sh_kw,
            "sh_pf": self.sh_pf,
            "sh_tn": self.sh_tn,
            "g1_pf": self.g1_pf,
            "g2_tn": self.g2_tn,
            "g2_pf": self.g2_pf,
        }
        if self.g1_prio is not None:
            tiles["g1_prio"] = self.g1_prio
        return tiles


@dataclass(frozen=True)
class RouterCfg:
    """The split-K router GEMM (x bf16 [m, 6144] x gate fp32 [128, 6144], bf16x3) and the input-quant placement.

    kind: ``direct`` (1-16 rows, no LDS, line-layout gate copy) or ``nblocks`` (any rows, the generic tile);
    split_k / block_k: the K split and the K per step (the partials' sum order); waves: waves per workgroup (each
    takes whole 16-row m-tiles); nbw: n-blocks per workgroup; quant: 0 the quant stays in the top-k launch,
    1 appended to the router launch. ``direct`` ignores waves / nbw / quant (kept 0).
    """

    kind: str
    split_k: int
    block_k: int
    waves: int = 0
    nbw: int = 0
    quant: int = 0

    @property
    def uses_lines(self) -> bool:
        """Reads the line-layout copy of the gate (``router_line_layout``)."""
        return self.kind == "direct"

    def fits(self, m: int) -> bool:
        """``direct`` is the 16-row tile whose quant stays in the top-k launch; ``nblocks`` takes any row count."""
        if self.kind == "direct":
            return m <= 16 and self.quant == 0
        return self.kind == "nblocks"
