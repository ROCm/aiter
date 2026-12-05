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
# gfx950 LDS budget of a workgroup (same value as ``mega_moe_tp.LDS_LIMIT``; not imported to keep this module CPU-only)
LDS_LIMIT = 160 * 1024
ROUTER_MAX_ROWS = 128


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

    def legal(self) -> bool:
        """Static legality (n-independent): every value the tile bodies were written and verified for."""
        return (
            self.sh_bm in (16, 32, 64)
            and self.sh_kw in (2, 4)
            and 1 <= self.sh_pf <= 4
            # measured: a 64-row shared tile with prefetch >= 3 is not bit-identical (n = 128)
            and not (self.sh_bm == 64 and self.sh_pf >= 3)
            and self.sh_tn in (64, 128, 256)
            and 1 <= self.g1_pf <= 6
            and self.g2_tn in (128, 256)
            and 1 <= self.g2_pf <= 3
            and (self.g1_prio is None or tuple(self.g1_prio) == (3, 0))
        )


@dataclass(frozen=True)
class RouterCfg:
    """The split-K router GEMM (x bf16 [m, 6144] x gate fp32 [128, 6144], bf16x3) and the input-quant placement.

    kind: ``direct`` (1-16 rows, no LDS, line-layout gate copy) or ``nblocks`` (any rows, the generic tile);
    split_k / block_k: the K split and the K per step (the partials' sum order); waves: waves per workgroup (each
    takes whole 16-row m-tiles); nbw: n-blocks per workgroup; quant: 0 the quant stays in the top-k launch,
    1 appended / 2 prepended to the router launch; x_direct: the four-wave kernel reads x directly.
    ``direct`` ignores waves / nbw / quant / x_direct (kept 0 / False).
    """

    kind: str
    split_k: int
    block_k: int
    waves: int = 0
    nbw: int = 0
    quant: int = 0
    x_direct: bool = False

    @property
    def uses_lines(self) -> bool:
        """Reads the line-layout copy of the gate (``router_line_layout``)."""
        return self.kind == "direct"

    def token_major(self, m: int) -> bool:
        """Partials are written token-major [m, split_k, 128] (the top-k reads constant split offsets): up to 64
        rows, and always when the quant rides in the router launch."""
        return m <= 64 or self.quant != 0

    def fits(self, m: int) -> bool:
        """Static legality for ``m`` rows: the compile-time asserts of ``decode_router_gemm_nblocks`` /
        ``_direct`` and the row coverage."""
        if not (1 <= m <= ROUTER_MAX_ROWS):
            return False
        if self.kind not in ("direct", "nblocks"):
            return False
        # positive bounds first: zero split / block values must not reach a modulo
        if not (0 < self.split_k <= 96 and self.block_k > 0):
            return False
        if self.split_k % 8 or H % self.split_k:
            return False
        kc = H // self.split_k
        if self.block_k % 32 or kc % self.block_k or not 32 <= self.block_k <= 128:
            return False
        if self.kind == "direct":
            # 16-row tiles, no LDS; the kernel's fixed split-K (compile-time assert) and its verified block_k
            return (
                m <= 16
                and self.split_k == 48
                and self.waves == 0
                and self.block_k <= 64
                # the quant never rides in the ``direct`` launch: its fields stay at their defaults
                and self.quant == 0
                and self.nbw == 0
                and not self.x_direct
            )
        if self.nbw not in (1, 2, 4, 8) or self.quant not in (0, 1, 2):
            return False
        if self.waves not in (2, 4, 8):
            return False
        # W_PIECES / X_PIECES of the tile: whole 16-byte pieces per lane
        w_dwords = self.nbw * 16 * self.block_k // 4
        if w_dwords % (64 * self.waves) or 16 * self.block_k // 8 // 64 < 1:
            return False
        # measured: nbw >= 4 at 65-128 rows faults the GPU (the weight tile outgrows the LDS next to the x tile)
        if m > 64 and self.nbw > 2:
            return False
        return self.lds_bytes() <= LDS_LIMIT and not (
            self.x_direct and not 33 <= m <= 57
        )

    def lds_bytes(self) -> int:
        """LDS of the ``nblocks`` kernel (``decode_router_gemm_nblocks.Shared``: weight ring + double-buffered x)."""
        spb = self.block_k // 32
        nstep = H // self.split_k // self.block_k
        return (self.nbw * nstep * 3 * spb * 64 * 4 + 2 * self.waves * spb * 64 * 4) * 4
