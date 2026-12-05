# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Tuning configs and kernel names of the decode-shape (8-128 row) MoE chain: E128 top-4, H6144 / I768, MXFP4
routed experts plus an MXFP8 shared expert (MiniMax-M3.1 at TP4).

Every knob the chain's kernels take is a field here, not a per-row-count table: a tuned CSV row carries the
config's *name* (``RouterCfg.name`` / ``RouterCfg.parse``; ``router_candidates``
lists the configs worth timing). The default configs reproduce the former
hard-coded per-row-count tiers, so a shape without a row runs exactly what it ran before.

* ``RouterCfg`` (``flydsl_m3route_<name>``): the split-K router GEMM
  (``decode_router_gemm*``) and where the input quant runs.

Pure Python, no torch / flydsl import, so names and candidates can be built on a machine without a GPU stack.
"""

import re
from dataclasses import dataclass, replace

H, I, E, TOPK = 6144, 768, 128, 4
# gfx950 LDS budget of a workgroup (same value as ``mega_moe_tp.LDS_LIMIT``; not imported to keep this module CPU-only)
LDS_LIMIT = 160 * 1024
ROWS = (8, 128)  # rows the expert tiles cover (the router covers 1-128)
ROUTER_MAX_ROWS = 128
ROUTE_PREFIX = "flydsl_m3route_"

# ---------------------------------------------------------------- router GEMM


@dataclass(frozen=True)
class RouterCfg:
    """The split-K router GEMM (x bf16 [m, 6144] x gate fp32 [128, 6144], bf16x3) and the input-quant placement.

    kind: ``direct`` (1-16 rows, no LDS, line-layout gate copy), ``lines`` (17-32 rows, line-layout gate copy) or
    ``nblocks`` (any rows, the generic tile); split_k / block_k: the K split and the K per step (the partials'
    sum order); waves: waves per workgroup (each takes whole 16-row m-tiles); nbw: n-blocks per workgroup; quant: 0 the quant stays in the
    top-k launch, 1 appended / 2 prepended to the router launch; x_direct: the four-wave kernel reads x directly.
    ``direct`` / ``lines`` ignore waves / nbw / quant / x_direct (kept 0 / False for a canonical name).
    """

    kind: str
    split_k: int
    block_k: int
    waves: int = 0
    nbw: int = 0
    quant: int = 0
    x_direct: bool = False

    _RE = re.compile(
        r"(?P<kind>direct|lines|nblocks)_s(?P<split_k>\d+)_bk(?P<block_k>\d+)"
        r"(?:_w(?P<waves>\d+)_nb(?P<nbw>\d+)_q(?P<quant>\d)(?P<xd>_xd)?)?"
    )

    def name(self) -> str:
        s = f"{self.kind}_s{self.split_k}_bk{self.block_k}"
        if self.kind == "nblocks":
            s += f"_w{self.waves}_nb{self.nbw}_q{self.quant}" + (
                "_xd" if self.x_direct else ""
            )
        return ROUTE_PREFIX + s

    @classmethod
    def parse(cls, name: str) -> "RouterCfg":
        if not name.startswith(ROUTE_PREFIX):
            raise ValueError(f"not a decode router config name: {name!r}")
        m = cls._RE.fullmatch(name[len(ROUTE_PREFIX) :])
        if m is None:
            raise ValueError(f"not a decode router config name: {name!r}")
        g = m.groupdict()
        nb = g["kind"] == "nblocks"
        if nb != (g["waves"] is not None):
            raise ValueError(f"not a decode router config name: {name!r}")
        return cls(
            kind=g["kind"],
            split_k=int(g["split_k"]),
            block_k=int(g["block_k"]),
            waves=int(g["waves"] or 0),
            nbw=int(g["nbw"] or 0),
            quant=int(g["quant"] or 0),
            x_direct=g["xd"] is not None,
        )

    @property
    def uses_lines(self) -> bool:
        """Reads the line-layout copy of the gate (``router_line_layout``)."""
        return self.kind in ("direct", "lines")

    def token_major(self, m: int) -> bool:
        """Partials are written token-major [m, split_k, 128] (the top-k reads constant split offsets): up to 64
        rows, and always when the quant rides in the router launch."""
        return m <= 64 or self.quant != 0

    def fits(self, m: int) -> bool:
        """Static legality for ``m`` rows: the compile-time asserts of ``decode_router_gemm_nblocks`` /
        ``_direct`` / ``_lines`` and the row coverage."""
        if not (1 <= m <= ROUTER_MAX_ROWS):
            return False
        # positive bounds first: names parse to zero split / block values, which must not reach a modulo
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
            )
        if self.kind == "lines":
            return 17 <= m <= 32 and self.split_k == 48 and self.block_k == 64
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

    @classmethod
    def default(cls, m: int) -> "RouterCfg":
        """The former tier table (``decode_router_gemm`` / ``decode_router_chain``)."""
        split_k, block_k = (48, 64) if m <= 64 else (16, 128)
        quant = 1 if 58 <= m <= 64 else 2 if m > 64 else 0
        if quant == 0:
            if m <= 16:
                return cls("direct", 48, 64)
            if m <= 32:
                return cls("lines", 48, 64)
        waves = 2 if m <= 32 else 8 if (m + 15) // 16 > 8 else 4
        return cls("nblocks", split_k, block_k, waves, 1, quant, x_direct=33 <= m <= 57)


def router_partials_default(m: int) -> RouterCfg:
    """``RouterCfg.default`` with the quant left to the top-k launch (the partials-only router launch)."""
    return replace(RouterCfg.default(m), quant=0)


_ROUTER_SPLITS = ((8, 64), (16, 64), (16, 128), (24, 64), (32, 64), (48, 64), (48, 128))


def router_candidates(m: int) -> list:
    """Router configs for ``m`` rows (default first): the default plus one-knob changes (split-K / block-K pairs,
    waves, n-blocks per workgroup, quant placement, x_direct, and the direct / lines kernels where they apply).
    """
    base = RouterCfg.default(m)
    out = [base]

    def add(cfg):
        if cfg.fits(m) and cfg not in out:
            out.append(cfg)

    nb = base if base.kind == "nblocks" else RouterCfg("nblocks", 48, 64, 2, 1, 0)
    for s, bk in _ROUTER_SPLITS:
        add(replace(nb, split_k=s, block_k=bk))
    for w in (2, 4, 8):
        add(replace(nb, waves=w))
    for nbw in (1, 2, 4, 8):
        add(replace(nb, nbw=nbw))
    for q in (0, 1, 2):
        add(replace(nb, quant=q))
    add(replace(nb, x_direct=not nb.x_direct))
    add(RouterCfg("direct", 48, 64))
    add(RouterCfg("lines", 48, 64))
    return out
