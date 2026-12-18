# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host-only execution bounds over a fixed EP communication allocation."""

from dataclasses import dataclass
from functools import lru_cache


EXECUTION_BUCKETS = (
    4096, 4621, 5119, 5987, 6144, 6653, 7177, 7717, 8192,
    10211, 12289, 14387, 16384, 20483, 24593, 28687, 32768,
)
ROUTED_GEMM_BUCKETS = EXECUTION_BUCKETS
LEGACY_ROUTED_BUCKETS = (4096, 6144, 8192, 16384)

# Each retained representative owns one complete inference profile. Entries
# are selected offline from representative and boundary measurements, never
# from request-time timing or exact token counts. Capacity is immutable.
# Final three-round representative/boundary validation keeps an interval
# change only above 0.1%; other intervals reuse the maximum template.
_INFERENCE_SCHEMES = {
    16384: {
        4096: "max_shared", 4621: "interval", 5119: "pair_512_256",
        5987: "fixed_max", 6144: "pair_256_256", 6653: "pair_256_256",
        7177: "pair_256_256", 7717: "fixed_max", 8192: "fixed_max",
        10211: "pair_256_256", 12289: "pair_256_512", 14387: "fixed_max",
        16384: "fixed_max",
    },
    32768: {
        4096: "max_shared", 4621: "interval", 5119: "fixed_max",
        5987: "fixed_max", 6144: "pair_256_256", 6653: "pair_256_256",
        7177: "pair_256_256", 7717: "max_shared_tail", 8192: "max_shared_tail",
        10211: "max_tail", 12289: "fixed_max", 14387: "pair_256_512",
        16384: "fixed_max", 20483: "fixed_max", 24593: "fixed_max",
        28687: "fixed_max", 32768: "fixed_max",
    },
}


def inference_scheme(token_capacity, hidden, bucket):
    if hidden != 5120:
        return "interval"
    arena = 16384 if token_capacity <= 16384 else 32768
    return _INFERENCE_SCHEMES[arena].get(bucket, "interval")


@dataclass(frozen=True)
class ExecutionProfile:
    """Fixed compiler profiles for the components of one token interval."""

    common: int
    shared: int
    tail: int
    routed: int
    routed_workers: tuple[int, int] | None


@lru_cache(maxsize=64)
def execution_intervals(token_capacity):
    """Nearest retained representative, bounded by a fixed inference arena.

    Adjacent representatives meet at their integer midpoint. Every interval
    is left-closed and right-open; the final upper limit includes capacity.
    """
    if type(token_capacity) is not int or not 4096 <= token_capacity <= 32768:
        raise ValueError("Four-stage configuration requires capacity in [4096, 32768]")
    points = tuple(point for point in EXECUTION_BUCKETS if point <= token_capacity)
    edges = (4096,) + tuple((a + b + 1) // 2 for a, b in zip(points, points[1:])) + (token_capacity + 1,)
    return tuple(zip(points, edges, edges[1:]))


@dataclass(frozen=True)
class ExecutionConfiguration:
    """Finite compiler specialization; per-request counts are never a key."""

    token_capacity: int
    bucket: int
    lossless_scatter: bool

    @classmethod
    def of(cls, token_capacity, hidden, *, bucket=None):
        if type(token_capacity) is not int or not 4096 <= token_capacity <= 32768:
            raise ValueError("Four-stage configuration requires capacity in [4096, 32768]")
        # Allocation or a graph's explicitly chosen bucket owns specialization.
        # Do not derive compiler metadata from any rank's live token count.
        if bucket is None:
            bucket = next(b for b in reversed(EXECUTION_BUCKETS) if token_capacity >= b)
        if type(bucket) is not int or bucket not in EXECUTION_BUCKETS or bucket > token_capacity:
            raise ValueError("Configuration bucket must be preselected within the allocation")
        # The raw BF16 profile is an interval decision, never an exact-count key.
        return cls(token_capacity, bucket, not (hidden == 7168 and bucket == 8192))

    @classmethod
    def for_execution(cls, token_capacity, hidden, execution_width):
        """Select one finite interval; exact counts never enter a compiler key.

        The retained aligned and nonaligned points define finite intervals.
        Graph capture selects from its padded execution width; eager selects
        from the EP group's maximum host width. An interval shares code.
        """
        if type(execution_width) is not int or not 4096 <= execution_width <= token_capacity:
            raise ValueError("Four-stage execution width must be within [4096, capacity]")
        bucket = next(point for point, lower, upper in execution_intervals(token_capacity)
                      if lower <= execution_width < upper)
        return cls.of(token_capacity, hidden, bucket=bucket)

    @property
    def route_tokens(self):
        return next(upper - 1 for point, _, upper in execution_intervals(self.token_capacity)
                    if point == self.bucket)

    @property
    def routed_bucket(self):
        return next(point for point in reversed(LEGACY_ROUTED_BUCKETS) if self.bucket >= point)

    def profile(self, hidden):
        """Map an interval to startup-compiled components, including reuse."""
        maximum = max(point for point in EXECUTION_BUCKETS if point <= self.token_capacity)
        scheme = inference_scheme(self.token_capacity, hidden, self.bucket)
        common = maximum if scheme == "fixed_max" else self.bucket
        shared = maximum if scheme in ("max_shared", "max_shared_tail") else common
        tail = maximum if scheme in ("max_tail", "max_shared_tail") else common
        workers = tuple(map(int, scheme.split("_")[1:])) if scheme.startswith("pair_") else None
        return ExecutionProfile(common, shared, tail, common, workers)


@dataclass(frozen=True)
class ExecutionExtent:
    token_capacity: int
    token_counts: tuple[int, ...]
    rank: int

    @classmethod
    def of(cls, capacity, world, rank, local_tokens, token_counts=None):
        if any(type(v) is not int for v in (capacity, world, rank, local_tokens)):
            raise TypeError("Execution dimensions must be host integers")
        if not 4096 <= capacity <= 32768 or world != 4:
            raise ValueError("Four-stage execution requires EP4 and capacity in [4096, 32768]")
        counts = (local_tokens,) * world if token_counts is None else tuple(token_counts)
        if (not 0 <= rank < world or len(counts) != world
                or any(type(n) is not int or not 0 <= n <= capacity for n in counts)
                or not 0 <= local_tokens <= capacity or counts[rank] != local_tokens):
            raise ValueError("EP execution widths must match each rank's input and allocation")
        if max(counts) < 4096:
            raise ValueError("An EP group below 4096 tokens must use two-stage S1F")
        return cls(capacity, counts, rank)

    @property
    def tokens(self):
        return max(self.token_counts)

    @property
    def local_tokens(self):
        return self.token_counts[self.rank]

    def routed_rows(self, experts, route_k):
        return (sum(self.token_counts) * route_k + experts * 255 + 255) // 256 * 256

    def physical_row(self, peer, token):
        return peer * self.token_capacity + token

    @property
    def shared_rows(self):
        # Empty origins still execute the communication protocol. One zero
        # tile keeps the shared descriptor ABI valid without reading input.
        return max(256, (self.local_tokens + 255) // 256 * 256)

