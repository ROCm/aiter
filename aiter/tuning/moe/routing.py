# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Random routing of the fused MoE tuner inputs."""

import os

import torch

TUNE_MOE_EXPERT_BALANCE = (
    os.environ.get("TUNE_MOE_EXPERT_BALANCE", "False").lower() == "true"
)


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
    env_seed = os.environ.get("TUNE_MOE_ROUTING_SEED")
    if env_seed is not None:
        torch.manual_seed(int(env_seed))
    score_0 = torch.randn((token, expert), dtype=dtype, device=device)
    if routing_seed == 0:
        return score_0
    gen = torch.Generator(device=device).manual_seed(routing_seed)
    return torch.randn((token, expert), generator=gen, dtype=dtype, device=device)
