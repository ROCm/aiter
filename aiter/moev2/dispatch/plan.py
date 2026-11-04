# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Plans: the segments that cover the op chain, with their parameters.

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

from dataclasses import dataclass, field

from ..segments.base import Params, Segment
from .buf import Buf

# Where a plan comes from: "tuned", the call's exact tuned row; "default", the
# default ranking (no tuned row), or a path's only plan; "override", the ranking
# while AITER_BYPASS_TUNE_CONFIG ignores a tuned row; "profile" and "online" are
# reserved (nothing produces them yet).
SOURCES = ("override", "tuned", "profile", "online", "default")


@dataclass(frozen=True)
class SegmentChoice:
    """A segment of a plan, with its segment-local parameters (the kernel name, ...)."""

    segment: Segment
    params: Params = field(default_factory=Params)

    def __str__(self):
        shown = {k: v for k, v in self.params.items() if v not in ("", None)}
        if not shown:
            return self.segment.name
        return f"{self.segment.name}({', '.join(f'{k}={v}' for k, v in shown.items())})"


# A plan's structure: the segment names, boundaries and boundary (structure) parameters.
# Two plans with the same structure differ only in segment-local parameters.
StructureKey = tuple


@dataclass(frozen=True)
class MoePlan:
    """What v2 runs for a problem: `segments` cover the op chain (`ops.chain`) in
    order, `boundaries` are the `Buf`s between consecutive segments (each segment's
    primary output), `side_outputs` each one's side outputs (a tuple of `Buf`s per
    boundary, or empty for none at all), `params` the structure parameters they share,
    and `source` where the plan came from."""

    segments: tuple  # SegmentChoice, in chain order
    source: str
    params: Params = field(
        default_factory=Params
    )  # structure parameters (block_m, ...)
    boundaries: tuple = ()  # Buf between consecutive segments
    side_outputs: tuple = ()  # per boundary, the Bufs handed on besides it

    def __post_init__(self):
        if self.source not in SOURCES:
            raise ValueError(f"unknown plan source {self.source!r}")
        for b in self.boundaries + sum(self.side_outputs, ()):
            if not isinstance(b, Buf):
                raise TypeError(f"boundary {b!r} is not a Buf")
            if not b.concrete:
                raise ValueError(f"boundary {b} has an open field")
        if self.side_outputs and len(self.side_outputs) != len(self.boundaries):
            raise ValueError("side outputs are not one tuple per boundary")

    def structure(self) -> StructureKey:
        return (
            tuple(c.segment.name for c in self.segments),
            self.boundaries,
            self.side_outputs,
            tuple(sorted(self.params.items())),
        )

    def handed_on(self, i) -> tuple:
        """The `Buf`s segment `i` hands on: its primary output, then its side
        outputs."""
        sides = self.side_outputs[i] if self.side_outputs else ()
        return (self.boundaries[i], *sides)

    def segment(self, name) -> SegmentChoice | None:
        for choice in self.segments:
            if choice.segment.name == name:
                return choice
        return None

    def starting(self, op) -> SegmentChoice | None:
        """The segment whose span starts at `op`."""
        for choice in self.segments:
            if choice.segment.covers[0] == op:
                return choice
        return None

    def covering(self, op) -> SegmentChoice | None:
        """The segment whose span includes `op`."""
        for choice in self.segments:
            first, last = choice.segment.covers
            if first <= op <= last:
                return choice
        return None

    def describe(self) -> str:
        chain = " | ".join(str(c) for c in self.segments)
        params = ", ".join(f"{k}={v}" for k, v in self.params.items())
        return f"{chain}  [{params}] (source={self.source})"
