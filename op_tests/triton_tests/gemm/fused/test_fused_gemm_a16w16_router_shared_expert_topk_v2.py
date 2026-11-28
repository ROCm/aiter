# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aiter.ops.flydsl.grouped_moe_gfx1250 import fused_topk_route_quant
from aiter.ops.triton.gemm.fused.fused_gemm_a16w16_router_shared_expert_topk_v2 import (
    EXPERTS,
    FEAT,
    TOPK,
    fused_gemm_a16w16_router_shared_expert_topk_v2,
    fused_gemm_a16w16_router_shared_expert_topk_v2_supported,
)

N_ROUTER = EXPERTS + 1  # 256 routed experts + the shared expert gate
SHARED_I = 512


def _contiguous_m(m, align_m):
    rows = m * TOPK + EXPERTS * align_m - TOPK
    return -(-rows // align_m) * align_m


def _scale_dwords(r, wmma_rep):
    """Dword indices of grouped row r's e8m0 scales (FEAT // 128 dwords), as the route tiles store them."""
    tile = r // (16 * wmma_rep)
    rit = r - tile * (16 * wmma_rep)
    base = tile * (16 * wmma_rep) * 16 + (rit // 16) * 16 + (rit % 16)
    return base + torch.arange(FEAT // 128, device=r.device) * (wmma_rep * 16)


@pytest.mark.parametrize("quant_mode", ["fp4", "fp8"])
@pytest.mark.parametrize("m", [1, 2, 4, 8, 12, 16, 20, 24, 32, 40, 48])
@pytest.mark.parametrize("align_m, wmma_rep", [(16, 1), (32, 2)])
@pytest.mark.parametrize("padded", [False, True])
def test_routed_matches_fused_topk_route_quant(
    quant_mode, m, align_m, wmma_rep, padded, monkeypatch
):
    """The kernel's top-k, routing tables and MXFP4 / MXFP8 grouped rows equal those of fused_topk_route_quant
    on the router logits it returns, bit for bit."""
    monkeypatch.setenv("ATOM_FOLD_ROUTER_MAX_ROWS", "48")
    torch.manual_seed(m * 7 + align_m)
    x = torch.randn((m, FEAT), dtype=torch.bfloat16, device="cuda")
    w_router = torch.zeros((272, FEAT), dtype=torch.bfloat16, device="cuda")
    w_router[:N_ROUTER] = (
        torch.randn((N_ROUTER, FEAT), dtype=torch.bfloat16, device="cuda") * 0.05
    )
    w_gate_up = (
        torch.randn((2 * SHARED_I, FEAT), dtype=torch.bfloat16, device="cuda") * 0.05
    )
    w_down = torch.randn((FEAT, SHARED_I), dtype=torch.bfloat16, device="cuda") * 0.05
    if not fused_gemm_a16w16_router_shared_expert_topk_v2_supported(
        x, w_router, w_gate_up, w_down, N_ROUTER, align_m
    ):
        pytest.skip("the v2 router kernel does not serve this shape on this device")
    nvr = torch.tensor([m - 1 if padded else m], dtype=torch.int32, device="cuda")
    cm = _contiguous_m(m, align_m)
    logits, _, routed = fused_gemm_a16w16_router_shared_expert_topk_v2(
        x,
        w_router,
        w_gate_up,
        w_down,
        N_ROUTER,
        align_m=align_m,
        contiguous_m=cm,
        wmma_rep=wmma_rep,
        num_valid_rows=nvr,
        quant_mode=quant_mode,
    )
    tw, tid, mm, rows, ps, payload, scale = routed
    ref = fused_topk_route_quant(
        logits[:, :EXPERTS],
        x,
        TOPK,
        align_m=align_m,
        contiguous_m=cm,
        wmma_rep=wmma_rep,
        quant_mode=quant_mode,
        num_valid_rows=nvr,
    )
    rtw, rtid, rmm, rrows, rps, rpayload, rscale = ref
    torch.testing.assert_close(tw, rtw, rtol=0, atol=0)
    assert torch.equal(tid, rtid)
    assert torch.equal(mm, rmm)
    assert torch.equal(ps, rps)
    assert torch.equal(rows.reshape(-1), rrows.reshape(-1))
    assert payload.shape == rpayload.shape
    assert payload.shape[-1] == (FEAT if quant_mode == "fp8" else FEAT // 2)
    live = rows.reshape(-1)
    live = live[live >= 0].long()
    if live.numel() == 0:  # every row padded: nothing grouped
        return
    assert torch.equal(
        payload[0, live], rpayload[0, live]
    ), "grouped payload rows differ"
    sd = torch.stack([_scale_dwords(r, wmma_rep) for r in live])
    s32, r32 = scale.view(torch.int32).reshape(-1), rscale.view(torch.int32).reshape(-1)
    assert torch.equal(s32[sd], r32[sd]), "grouped e8m0 scales differ"
