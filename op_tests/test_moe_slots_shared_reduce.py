# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import itertools

import torch


def test_moe_slots_shared_reduce():
    """moe_slots_shared_reduce == fp32 sequential sum of the slots then the shared expert, rounded once to bf16
    (bitwise), against a torch reference."""
    from aiter.ops.flydsl.kernels.moe_slots_shared_reduce import moe_slots_shared_reduce

    for M, topk, H in itertools.product((1, 7, 16, 33, 128, 512), (4, 6), (2048, 6144)):
        parts = (torch.randn(M, topk, H, device="cuda") * 3).bfloat16()
        shared = (torch.randn(M, H, device="cuda") * 3).bfloat16()
        acc = torch.zeros(M, H, device="cuda", dtype=torch.float32)
        for k in range(topk):
            acc += parts[:, k].float()
        ref = (acc + shared.float()).bfloat16()
        out = moe_slots_shared_reduce(parts, shared)
        assert torch.equal(
            out, ref
        ), f"slots+shared reduce mismatch M={M} topk={topk} H={H}"


def test_moe_slots_shared_reduce_dropped_routes():
    """With ``topk_ids``, a slot whose id is outside [0, E) adds zero (even if its row holds NaN); valid slots keep
    the unmasked kernel's bits."""
    from aiter.ops.flydsl.kernels.moe_slots_shared_reduce import moe_slots_shared_reduce

    E = 128
    for M, topk, H in itertools.product((1, 16, 128), (4,), (2048, 6144)):
        parts = (torch.randn(M, topk, H, device="cuda") * 3).bfloat16()
        shared = (torch.randn(M, H, device="cuda") * 3).bfloat16()
        ids = torch.randint(0, E, (M, topk), dtype=torch.int32, device="cuda")
        # all valid: same bits as the unmasked kernel
        assert torch.equal(
            moe_slots_shared_reduce(parts, shared, topk_ids=ids, num_experts=E),
            moe_slots_shared_reduce(parts, shared),
        )
        bad = ids.clone()
        bad[:, 1] = -1
        bad[0, :] = E
        if M > 2:
            bad[2, 3] = 2**20
        valid = (bad >= 0) & (bad < E)
        poisoned = parts.clone()
        poisoned[~valid] = float("nan")
        acc = torch.zeros(M, H, device="cuda", dtype=torch.float32)
        for k in range(topk):
            acc += torch.where(valid[:, k, None], parts[:, k].float(), 0.0)
        ref = (acc + shared.float()).bfloat16()
        out = moe_slots_shared_reduce(poisoned, shared, topk_ids=bad, num_experts=E)
        assert torch.equal(out, ref), f"dropped-route reduce mismatch M={M} H={H}"


if __name__ == "__main__":
    test_moe_slots_shared_reduce()
    test_moe_slots_shared_reduce_dropped_routes()
