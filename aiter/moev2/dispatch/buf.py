# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Boundary formats between segments.

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

from dataclasses import dataclass

from ..problem import ScaleSpec

# What a boundary holds: "tokens", the activations, one row per token (GEMM1's
# input); "sorted", the sort's routing (sorted ids, weights, expert ids); "inter",
# the intermediate (GEMM2's input); "routed_out", each route's output, before the
# combine sums it; "p2p_scatter", that output written into the peers' slots;
# "out", the output.
KINDS = ("tokens", "sorted", "inter", "routed_out", "p2p_scatter", "out")
# How a boundary's rows and scales are arranged: "default", the kind's plain one;
# "aux_sorted", the MXFP4 sort with its auxiliary outputs; "unsorted", the topk ids and
# weights unsorted, for kernels that route themselves (`sort.flat`); "route_blocks", a
# sorting block per route, the topk ids as the block experts (`mxmoe.gemm1_unsorted`
# writes it with its intermediate); "v2_sorted" and
# "mxmoe_sorted", an intermediate in the FlyDSL v2 or the MXMOE stage 1 arrangement,
# read by their stage 2; "token_major" and "expert_grouped", a dispatch's received
# rows (the gfx1250 `BatchLayout`); "comb_staging", the gfx1250 combine's staging rows.
LAYOUTS = (
    "default",
    "aux_sorted",
    "unsorted",
    "route_blocks",
    "v2_sorted",
    "mxmoe_sorted",
    "token_major",
    "expert_grouped",
    "comb_staging",
)


@dataclass(frozen=True)
class Buf:
    """A boundary between segments: what one produces (`Segment.produces`, or
    `Segment.side_outputs`) and a later one reads (`Segment.reads`)."""

    # fmt None: "sorted" (routing, not values), the caller's own hidden_states, or, in
    # `Segment.reads`/`reads_with`, any format. There only, layout None: any layout; a
    # frozenset: any of those layouts; block_m None: any block_m.
    kind: str
    fmt: ScaleSpec | None
    layout: str | frozenset | None = "default"  # LAYOUTS
    block_m: int | None = None

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown Buf kind {self.kind!r}; known: {KINDS}")
        layouts = self.layout if isinstance(self.layout, frozenset) else {self.layout}
        if self.layout is not None and not (
            layouts and all(x in LAYOUTS for x in layouts)
        ):
            raise ValueError(f"unknown Buf layout {self.layout!r}; known: {LAYOUTS}")

    def mismatch(self, have: "Buf | None") -> str | None:
        """Why `have` cannot be read where this `Buf` is required, or None."""
        if have is None:
            return f"reads {self}, which no earlier segment produces"
        layouts = self.layout if isinstance(self.layout, frozenset) else {self.layout}
        if (
            (self.layout is not None and have.layout not in layouts)
            or (self.fmt is not None and have.fmt != self.fmt)
            or (self.block_m is not None and have.block_m != self.block_m)
        ):
            return f"reads {self}, gets {have}"
        return None

    def __str__(self):
        parts = [self.kind]
        if self.fmt is not None:
            parts.append(str(self.fmt))
        if self.layout is None:
            parts.append("any layout")
        elif isinstance(self.layout, frozenset):
            parts.append("|".join(sorted(self.layout)))
        elif self.layout != "default":
            parts.append(self.layout)
        if self.block_m is not None:
            parts.append(f"bm={self.block_m}")
        return ":".join(parts)


# The caller's hidden_states, before any segment.
CALL_INPUT = Buf("tokens", None)
