# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Compare chunk_gated_delta_rule_opt_vk at the Qwen3.8 GQA heads with the PyTorch
recurrence. One case sets ``CU_NUM=80``, so every gfx942 runs the 80-CU tile."""

import pytest
import torch
import torch.nn.functional as F

from aiter.ops.triton.gated_delta_net import chunk_gated_delta_rule_opt_vk
from aiter.ops.triton.utils._triton.arch_info import get_arch
from op_tests.triton_tests.utils.gated_delta_rule_ref import (
    recurrent_gated_delta_rule_ref,
)
from op_tests.triton_tests.utils.test_common_utils import (
    assert_no_gpu_memory_fault,
    run_in_subprocess,
)


@pytest.mark.parametrize("T", [256, 1000])
@pytest.mark.parametrize(
    ("H", "Hg"),
    [(48, 16), (24, 8), (12, 4), (6, 2)],
    ids=["tp1", "tp2", "tp4", "tp8"],
)
def test_qwen38_gqa_matches_reference(H: int, Hg: int, T: int):
    check_against_reference(H, Hg, T)


@pytest.mark.skipif(
    not torch.cuda.is_available() or get_arch() != "gfx942",
    reason="the published chunk_o tiles are for gfx942",
)
def test_qwen38_gqa_80cu_tile_matches_reference(monkeypatch):
    # The CU count is read once per process: a child process with CU_NUM=80 reads
    # the 80-CU rules, so TP1 at 1000 tokens (NT * B * H >= 24) runs the tile.
    monkeypatch.setenv("CU_NUM", "80")
    result = run_in_subprocess(
        "from op_tests.triton_tests.gated_delta_net."
        "test_gated_delta_rule_qwen38_gqa import check_against_reference; "
        "check_against_reference(48, 16, 1000)",
        timeout=900,
    )
    assert_no_gpu_memory_fault(result, "the 80-CU chunk_o tile faulted")


def check_against_reference(H: int, Hg: int, T: int):
    """Run the public op at ``(H, Hg)`` heads and ``T`` tokens and compare it
    with the PyTorch recurrence."""
    torch.manual_seed(0)
    D, scale = 128, 128**-0.5
    q = torch.randn((1, T, Hg, D), dtype=torch.bfloat16, device="cuda")
    k = torch.randn((1, T, Hg, D), dtype=torch.bfloat16, device="cuda")
    v = torch.randn((1, T, H, D), dtype=torch.bfloat16, device="cuda")
    beta = torch.rand((1, T, H), dtype=torch.bfloat16, device="cuda").sigmoid()
    g = F.logsigmoid(torch.rand((1, T, H), dtype=torch.float32, device="cuda"))
    h0 = 0.1 * torch.randn((1, H, D, D), dtype=torch.float32, device="cuda")

    o, ht = chunk_gated_delta_rule_opt_vk(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=h0.transpose(-1, -2).contiguous(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    # the reference has one q/k head per value head
    q_ref, k_ref = (
        F.normalize(x.float(), p=2, dim=-1).repeat_interleave(H // Hg, dim=2)
        for x in (q, k)
    )
    ref_o, ref_ht = recurrent_gated_delta_rule_ref(
        q=q_ref,
        k=k_ref,
        v=v,
        beta=beta,
        g=g,
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
    )

    torch.testing.assert_close(o.float(), ref_o, atol=1e-3, rtol=1e-2)
    # the op returns the state as [N, H, V, K]
    torch.testing.assert_close(ht.transpose(-1, -2), ref_ht, atol=1e-2, rtol=1e-2)
