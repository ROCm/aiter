# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Where the fused all-reduce + AttnRes read pays off: by place in the layer, decode or prefill, token count and the
number of valid blocks (nvb). The rules are in ``configs/comm/fused_attn_res_policy.json``; an arch or world size
without rules never fuses."""

import functools
import json
import os

PLACES = ("after_attention", "after_moe")
_POLICY = os.path.join(
    os.path.dirname(__file__), "configs", "comm", "fused_attn_res_policy.json"
)


@functools.cache
def _rules() -> dict:
    with open(_POLICY) as f:
        return json.load(f)


def fused_attn_res_takes(
    place: str, num_tokens: int, nvb: int, *, decode: bool, arch: str, world_size: int
) -> bool:
    """Whether the fused kernel should run for this call; the same answer on every rank of the group."""
    if place not in PLACES:
        raise ValueError(f"place must be one of {PLACES}, got {place!r}")
    rules = _rules().get(arch, {}).get(str(world_size), {}).get(place, {})
    for rule in rules.get("decode" if decode else "prefill", []):
        top = rule["max_tokens"]
        if (
            rule["min_tokens"] <= num_tokens
            and (top is None or num_tokens <= top)
            and nvb >= rule["min_nvb"]
        ):
            return True
    return False


def fused_attn_res_prefill_config(*, arch: str, world_size: int) -> dict | None:
    """The tuned FusedARAttnRes launch (nwg, nwaves, wpe, data_mem, knobs) for this arch and world size, or None."""
    return _rules().get(arch, {}).get(str(world_size), {}).get("prefill_config")
