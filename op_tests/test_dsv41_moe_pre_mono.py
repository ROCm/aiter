# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""GPU correctness, ReqGraph replay, and 40-layer cold-L2 benchmark for dsv41_moe_pre_mono."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

if __name__ != "__main__" and torch.version.hip is None:
    raise unittest.SkipTest("Requires ROCm GPU")

from aiter.ops import dsv41_moe_pre_mono as mono
from aiter.ops.mega_mhc import mega_mhc, mega_mhc_shuffle_fn
from aiter.ops.topk import topk_gating


def _make_inputs(rows: int, device: torch.device, seed: int):
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    residual = (
        torch.randn((rows, 4, 5120), dtype=torch.bfloat16, device=device, generator=g)
        * 0.25
    )
    sublayer = (
        torch.randn((rows, 5120), dtype=torch.bfloat16, device=device, generator=g)
        * 0.25
    )
    pre_mix = torch.sigmoid(
        torch.randn((rows, 4), dtype=torch.float32, device=device, generator=g)
    )
    post_mix = torch.sigmoid(
        torch.randn((rows, 4), dtype=torch.float32, device=device, generator=g)
    )
    comb = torch.softmax(
        torch.randn((rows, 4, 4), dtype=torch.float32, device=device, generator=g),
        dim=-1,
    )
    hc_fn = (
        torch.randn((24, 4 * 5120), dtype=torch.float32, device=device, generator=g)
        * 0.02
    )
    hc_fn_packed = mega_mhc_shuffle_fn(hc_fn)
    hc_scale = torch.tensor([0.8, 0.9, 1.1], dtype=torch.float32, device=device)
    hc_base = torch.randn((24,), dtype=torch.float32, device=device, generator=g) * 0.1
    norm_w = torch.ones(
        (5120,), dtype=torch.bfloat16, device=device
    ) + 0.05 * torch.randn((5120,), dtype=torch.bfloat16, device=device, generator=g)
    gate_w = (
        torch.randn((384, 5120), dtype=torch.bfloat16, device=device, generator=g)
        * 0.05
    )
    bias = torch.randn((384,), dtype=torch.float32, device=device, generator=g) * 0.1
    return {
        "residual": residual,
        "sublayer": sublayer,
        "pre_mix": pre_mix,
        "post_mix": post_mix,
        "comb": comb,
        "hc_fn_packed": hc_fn_packed,
        "hc_scale": hc_scale,
        "hc_base": hc_base,
        "norm_w": norm_w,
        "gate_w": gate_w,
        "bias": bias,
    }


def _ref_forward(
    inp: dict, num_valid_rows: torch.Tensor | None, hip_mhc_only: bool = True
):
    rows = inp["residual"].shape[0]
    old_asm = os.environ.get("AITER_MEGA_MHC_ASM")
    if hip_mhc_only:
        os.environ["AITER_MEGA_MHC_ASM"] = "0"
    try:
        res_out, post_out, comb_out, (normed, q_out, q_scale), next_pre = mega_mhc(
            inp["residual"],
            inp["hc_fn_packed"],
            inp["hc_scale"],
            inp["hc_base"],
            1e-20,
            1e-6,
            1e-6,
            2.0,
            20,
            inp["pre_mix"],
            sublayer_out=inp["sublayer"],
            post_layer_mix=inp["post_mix"],
            comb_res_mix=inp["comb"],
            norm_weight=inp["norm_w"],
            norm_eps=1e-20,
            out_dtype="mxfp8",
            w_preshuffle_bf16=True,
            scale_row_major=True,
        )
    finally:
        if old_asm is None:
            os.environ.pop("AITER_MEGA_MHC_ASM", None)
        else:
            os.environ["AITER_MEGA_MHC_ASM"] = old_asm

    logits = F.linear(normed, inp["gate_w"])
    tw = torch.empty((rows, 6), dtype=torch.float32, device=normed.device)
    ti = torch.empty((rows, 6), dtype=torch.int32, device=normed.device)
    topk_gating(
        tw,
        ti,
        logits,
        inp["bias"],
        need_renorm=True,
        routed_scaling_factor=1.5,
        score_func="sqrtsoftplus",
        num_shared_experts=0,
        num_valid_rows=num_valid_rows,
    )
    return (
        res_out,
        normed,
        q_out,
        q_scale.view(torch.float8_e8m0fnu),
        next_pre,
        post_out,
        comb_out,
        tw,
        ti,
    )


class TestDsv41MoePreMono(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.dict(os.environ, AITER_DSV41_PROFILE="dep4", AITER_DEP4_PHASE2="1")
        )
        if not mono.supported_device(0):
            self.skipTest("Requires gfx1250 256-CU device")
        self.device = torch.device("cuda", 0)
        mono.reset_stats()
        self.assertTrue(mono.prepare_moe_pre_mono(self.device))

    def test_rtk_eager_two_streams(self):
        # Host-only setup: distinct one-hot inputs select disjoint expert sets.
        rows = 6
        x = torch.zeros((2, rows, 5120), dtype=torch.bfloat16, device="cpu")
        x[0, :, 0] = 1
        x[1, :, 1] = 1
        gate = torch.zeros((384, 5120), dtype=torch.bfloat16, device="cpu")
        scores = torch.arange(10, 4, -1, dtype=torch.bfloat16, device="cpu")
        gate[:6, 0] = scores
        gate[6:12, 1] = scores
        bias = torch.zeros((384,), dtype=torch.float32, device="cpu")
        a, b = (inp.to(self.device) for inp in x)
        gate_device = gate.to(self.device)
        bias_device = bias.to(self.device)
        side = torch.cuda.Stream(device=self.device)

        def launch(inp):
            return mono.try_rtk_mono(
                x=inp,
                gate_weight=gate_device,
                correction_bias=bias_device,
                routed_scaling_factor=1.5,
            )

        def readback(result):
            self.assertIsNotNone(result)
            return tuple(t.cpu() for t in result)

        ref_a = readback(launch(a))
        ref_b = readback(launch(b))
        self.assertFalse(torch.equal(ref_a[1], ref_b[1]))
        pending_a = launch(a)
        with torch.cuda.stream(side):
            self.assertIsNone(launch(b))
        pending_b = launch(b)
        for result, ref in ((pending_a, ref_a), (pending_b, ref_b)):
            weights, ids = readback(result)
            self.assertTrue(torch.equal(ids, ref[1]))
            self.assertTrue(torch.equal(weights, ref[0]))

    def test_rtk_2op_buckets_and_padding_masks(self):
        for rows in mono.RTK_BUCKETS:
            inp = _make_inputs(rows, self.device, seed=1000 + rows)
            x = inp["sublayer"]
            logits = F.linear(x, inp["gate_w"])
            for valid in (None, rows, rows // 2, 1, 0):
                nvr = (
                    None
                    if valid is None
                    else torch.tensor([valid], dtype=torch.int32, device=self.device)
                )
                tw_ref = torch.empty((rows, 6), dtype=torch.float32, device=self.device)
                ti_ref = torch.empty((rows, 6), dtype=torch.int32, device=self.device)
                topk_gating(
                    tw_ref,
                    ti_ref,
                    logits,
                    inp["bias"],
                    need_renorm=True,
                    routed_scaling_factor=1.5,
                    score_func="sqrtsoftplus",
                    num_shared_experts=0,
                    num_valid_rows=nvr,
                )
                got = mono.try_rtk_mono(
                    x=x,
                    gate_weight=inp["gate_w"],
                    correction_bias=inp["bias"],
                    routed_scaling_factor=1.5,
                    topk=6,
                    renormalize=True,
                    scoring_func="sqrtsoftplus",
                    num_fused_shared_experts=0,
                    num_valid_rows=nvr,
                    layer_id=rows % 40,
                )
                self.assertIsNotNone(got, f"RTK declined rows={rows}")
                torch.cuda.synchronize()
                eff_valid = rows if valid is None else valid
                if eff_valid < rows:
                    self.assertTrue(torch.all(got[1][eff_valid:] == -1).item())
                    self.assertTrue(torch.all(got[0][eff_valid:] == 0.0).item())
                if eff_valid > 0:
                    torch.testing.assert_close(
                        got[0][:eff_valid].sum(dim=-1),
                        torch.full(
                            (eff_valid,), 1.5, dtype=torch.float32, device=self.device
                        ),
                        atol=1e-5,
                        rtol=1e-5,
                    )
                    ids = got[1][:eff_valid].detach().cpu()
                    matched = ids == ti_ref[:eff_valid].detach().cpu()
                    match_rate = matched.float().mean().item()
                    torch.testing.assert_close(
                        got[0][:eff_valid].detach().cpu()[matched],
                        tw_ref[:eff_valid].detach().cpu()[matched],
                        atol=1e-5,
                        rtol=1e-5,
                    )
                    self.assertGreater(
                        match_rate, 0.98, f"RTK match {match_rate:.4f} at rows={rows}"
                    )

    def test_r2_3op_buckets_and_padding_masks(self):
        for rows in mono.R2_BUCKETS:
            inp = _make_inputs(rows, self.device, seed=2000 + rows)
            for valid in (None, rows, rows // 2, 1, 0):
                nvr = (
                    None
                    if valid is None
                    else torch.tensor([valid], dtype=torch.int32, device=self.device)
                )
                ref = _ref_forward(inp, nvr, hip_mhc_only=True)
                got = mono.try_moe_pre_mono(
                    residual=inp["residual"],
                    pre_mix=inp["pre_mix"],
                    sublayer_output=inp["sublayer"],
                    post_mix=inp["post_mix"],
                    combination=inp["comb"],
                    hc_fn_packed=inp["hc_fn_packed"],
                    hc_scale=inp["hc_scale"],
                    hc_base=inp["hc_base"],
                    norm_weight=inp["norm_w"],
                    rms_eps=1e-20,
                    hc_eps=1e-6,
                    sinkhorn_iters=20,
                    post_mult=2.0,
                    norm_eps=1e-20,
                    gate_weight=inp["gate_w"],
                    correction_bias=inp["bias"],
                    routed_scaling_factor=1.5,
                    topk=6,
                    renormalize=True,
                    scoring_func="sqrtsoftplus",
                    num_fused_shared_experts=0,
                    num_valid_rows=nvr,
                    layer_id=rows % 40,
                )
                self.assertIsNotNone(got, f"R2 declined rows={rows}")
                torch.cuda.synchronize()
                for idx_out, name in (
                    (0, "residual_out"),
                    (1, "layer_input"),
                    (2, "quant_out"),
                    (3, "quant_scale"),
                    (4, "next_pre"),
                    (5, "post_out"),
                    (6, "comb_out"),
                ):
                    self.assertTrue(
                        torch.equal(
                            got[idx_out].view(torch.uint8),
                            ref[idx_out].reshape_as(got[idx_out]).view(torch.uint8),
                        ),
                        f"mHC {name} byte mismatch at rows={rows}, valid={valid}",
                    )
                eff_valid = rows if valid is None else valid
                if eff_valid < rows:
                    self.assertTrue(torch.all(got[8][eff_valid:] == -1).item())
                    self.assertTrue(torch.all(got[7][eff_valid:] == 0.0).item())
                if eff_valid > 0:
                    match_rate = (
                        (got[8][:eff_valid] == ref[8][:eff_valid]).float().mean().item()
                    )
                    self.assertGreater(
                        match_rate, 0.98, f"R2 match {match_rate:.4f} at rows={rows}"
                    )

    def test_40_layer_cudagraph_replay_both_tiers(self):
        # Declined unbucketed row counts (e.g. 54) return None cleanly
        inp_54 = _make_inputs(54, self.device, seed=54)
        self.assertIsNone(
            mono.try_rtk_mono(
                x=inp_54["sublayer"],
                gate_weight=inp_54["gate_w"],
                correction_bias=inp_54["bias"],
                routed_scaling_factor=1.5,
            )
        )
        # Test 40-layer CUDAGraph + changing-input replay + eager interleave for RTK (30, 42, 48, 72) and R2 (336)
        for r_cg in (30, 42, 48, 72):
            layers_rtk = [
                _make_inputs(r_cg, self.device, seed=3000 + 100 * r_cg + l)
                for l in range(8)
            ]
            sx_rtk = layers_rtk[0]["sublayer"].clone()
            nvr_rtk = torch.tensor([r_cg - 6], dtype=torch.int32, device=self.device)
            g_rtk = torch.cuda.CUDAGraph()
            out_rtk = None
            with torch.cuda.graph(g_rtk):
                mono.reset_moe_pre_mono_step(self.device)
                for l in range(40):
                    b = layers_rtk[l % 8]
                    out_rtk = mono.try_rtk_mono(
                        x=sx_rtk,
                        gate_weight=b["gate_w"],
                        correction_bias=b["bias"],
                        routed_scaling_factor=1.5,
                        num_valid_rows=nvr_rtk,
                        layer_id=l,
                    )
                mono.end_moe_pre_mono_step(self.device)
            for step_i in range(4):
                nx = torch.randn_like(sx_rtk) * 0.2
                sx_rtk.copy_(nx)
                nvr_rtk.fill_(r_cg - 6 * (step_i % 2))
                g_rtk.replay()
                torch.cuda.synchronize()
                got_w = out_rtk[0].clone()
                got_ids = out_rtk[1].clone()
                e_out = mono.try_rtk_mono(
                    x=nx,
                    gate_weight=layers_rtk[39 % 8]["gate_w"],
                    correction_bias=layers_rtk[39 % 8]["bias"],
                    routed_scaling_factor=1.5,
                    num_valid_rows=nvr_rtk,
                    layer_id=39,
                )
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(got_ids, e_out[1]))
                self.assertTrue(
                    torch.equal(got_w.view(torch.uint8), e_out[0].view(torch.uint8))
                )

        layers336 = [_make_inputs(336, self.device, seed=4000 + l) for l in range(4)]
        sres = layers336[0]["residual"].clone()
        ssub = layers336[0]["sublayer"].clone()
        nvr336 = torch.tensor([300], dtype=torch.int32, device=self.device)
        g336 = torch.cuda.CUDAGraph()
        out336 = None
        with torch.cuda.graph(g336):
            mono.reset_moe_pre_mono_step(self.device)
            cur = sres
            for l in range(40):
                b = layers336[l % 4]
                out336 = mono.try_moe_pre_mono(
                    residual=cur,
                    pre_mix=b["pre_mix"],
                    sublayer_output=ssub,
                    post_mix=b["post_mix"],
                    combination=b["comb"],
                    hc_fn_packed=b["hc_fn_packed"],
                    hc_scale=b["hc_scale"],
                    hc_base=b["hc_base"],
                    norm_weight=b["norm_w"],
                    rms_eps=1e-20,
                    hc_eps=1e-6,
                    sinkhorn_iters=20,
                    post_mult=2.0,
                    norm_eps=1e-20,
                    gate_weight=b["gate_w"],
                    correction_bias=b["bias"],
                    routed_scaling_factor=1.5,
                    topk=6,
                    renormalize=True,
                    scoring_func="sqrtsoftplus",
                    num_fused_shared_experts=0,
                    num_valid_rows=nvr336,
                    layer_id=l,
                )
                cur = out336[0]
            mono.end_moe_pre_mono_step(self.device)
        for step_i in range(3):
            nr = torch.randn_like(sres) * 0.2
            ns = torch.randn_like(ssub) * 0.2
            sres.copy_(nr)
            ssub.copy_(ns)
            g336.replay()
            torch.cuda.synchronize()
            got_r = out336[0].clone()
            cur_e = nr.clone()
            for l in range(40):
                b = layers336[l % 4]
                oe = mono.try_moe_pre_mono(
                    residual=cur_e,
                    pre_mix=b["pre_mix"],
                    sublayer_output=ns,
                    post_mix=b["post_mix"],
                    combination=b["comb"],
                    hc_fn_packed=b["hc_fn_packed"],
                    hc_scale=b["hc_scale"],
                    hc_base=b["hc_base"],
                    norm_weight=b["norm_w"],
                    rms_eps=1e-20,
                    hc_eps=1e-6,
                    sinkhorn_iters=20,
                    post_mult=2.0,
                    norm_eps=1e-20,
                    gate_weight=b["gate_w"],
                    correction_bias=b["bias"],
                    routed_scaling_factor=1.5,
                    topk=6,
                    renormalize=True,
                    scoring_func="sqrtsoftplus",
                    num_fused_shared_experts=0,
                    num_valid_rows=nvr336,
                    layer_id=l,
                )
                cur_e = oe[0]
            torch.cuda.synchronize()
            self.assertTrue(
                torch.equal(got_r.view(torch.uint8), cur_e.view(torch.uint8))
            )


if __name__ == "__main__":
    unittest.main()
