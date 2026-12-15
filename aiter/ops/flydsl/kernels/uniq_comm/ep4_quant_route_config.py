# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Accepted EP4 Quant/Route geometries; no runtime tuning environment is needed."""

_QUANT = {
    5120: [(16384, ("dual_wide", 256, 5120, 5))],
    7168: [
        (4096, ("apre_wide", 256, 3584, 7)),
        (6144, ("apre", 256, 1792, 7)),
        (8192, ("apre_wide", 256, 3584, 7)),
        (16384, ("apre", 256, 1792, 7)),
    ],
}
_ROUTE = {
    (5120, 96, 6): [(16384, ("split", 768))],
    (7168, 64, 8): [
        (8192, ("split", 512)),
        (16384, ("cooperative", 512, 4, 1)),
        # Keep the faster established geometry until the bounded producer
        # is needed; the final profile also covers every larger token count.
        (32768, ("cooperative", 256, 8, 2)),
    ],
}


def _bucket(profiles, tokens):
    for limit, profile in profiles:
        if tokens <= limit:
            return profile
    return profiles[-1][1] if profiles else None


def quant_profile(tokens, hidden):
    if tokens < 4096:
        return None
    return _bucket(_QUANT.get(hidden, ()), tokens)


def route_profile(tokens, hidden, experts, route_k):
    if tokens < 4096:
        return None
    return _bucket(_ROUTE.get((hidden, experts, route_k), ()), tokens)
