# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Random routing of the fused MoE tuner inputs."""

import os

import torch

TUNE_MOE_EXPERT_BALANCE = (
    os.environ.get("TUNE_MOE_EXPERT_BALANCE", "False").lower() == "true"
)


def first_pass_seed():
    """The seed TUNE_MOE_ROUTING_SEED gives routing 0, or None."""
    env_seed = os.environ.get("TUNE_MOE_ROUTING_SEED")
    return None if env_seed is None else int(env_seed)


def distinct_routings(start, count, taken=()):
    """The first ``count`` routings from ``start`` up, skipping ``taken`` and
    the one that would draw routing 0's scores again.

    Routing r >= 1 seeds its own generator with r, and TUNE_MOE_ROUTING_SEED=s
    seeds routing 0 with s, so routing s repeats routing 0.
    """
    if start < 1:
        raise ValueError(f"start must be >= 1, got {start}")
    skip = set(taken) | {first_pass_seed()}
    routings, routing = [], start
    while len(routings) < count:
        if routing not in skip:
            routings.append(routing)
        routing += 1
    return routings


def routing_score(token, expert, routing_seed, dtype, device):
    """Router scores of random routing number ``routing_seed``.

    Routing 0 is the routing the tuner has always used: it continues the global
    generator, which the input generators seed with 0 and then advance by drawing
    the input and both weights, so it depends on those shapes.
    TUNE_MOE_ROUTING_SEED reseeds it first. Routings 1 and up use their own
    generator, so they do not depend on anything drawn before. They still draw
    routing 0's scores from the global generator and drop them, so what the
    input generators draw after the routing (the Swiglu fp8 bias) is the same
    on every routing.
    """
    if routing_seed < 0:
        raise ValueError(f"routing_seed must be >= 0, got {routing_seed}")
    env_seed = first_pass_seed()
    if env_seed is not None:
        torch.manual_seed(env_seed)
    score_0 = torch.randn((token, expert), dtype=dtype, device=device)
    if routing_seed == 0:
        return score_0
    gen = torch.Generator(device=device).manual_seed(routing_seed)
    return torch.randn((token, expert), generator=gen, dtype=dtype, device=device)
