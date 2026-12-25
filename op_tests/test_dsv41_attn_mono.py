# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Unit tests for DeepSeek-V4.1 persistent attention (`7-op plain` + `0-ULP sandwich IOD`)."""

from __future__ import annotations

import math
import os
import unittest
from types import SimpleNamespace

import numpy as np
import torch

if __name__ != "__main__" and torch.version.hip is None:
    raise unittest.SkipTest("Requires ROCm GPU")

from aiter import QuantType
from aiter.ops.batched_gemm_op_a8w8 import (
    batched_gemm_a8w8_mxscale_bpreshuffle_fused_quant,
)
from aiter.ops.dsv41_attn_mono import (
    PLAIN_BUCKETS,
    QKV_Q_BUCKETS,
    WO_AB_BUCKETS,
    end_attn_mono_step,
    prepare_attn_mono,
    reset_attn_mono_step,
    stats,
    try_attn_mono,
    try_qkv_q_iod_mono,
    try_wo_ab_iod_mono,
)
from aiter.ops.flydsl import dep4
from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale_bpreshuffle
from aiter.ops.mla_sparse_prefill_v41_asm import _asm_sparse_prefill_v41
from aiter.ops.shuffle import shuffle_weight


def _make_mx_weight(
    n: int, k: int, device: torch.device, gen: torch.Generator, batch: int = 1
):
    if batch == 1:
        w = (
            torch.randn((n, k), dtype=torch.bfloat16, device=device, generator=gen)
            * 0.02
        ).to(torch.float8_e4m3fn)
        ws = torch.full((n // 32, k // 32), 125, dtype=torch.uint8, device=device).view(
            torch.float8_e8m0fnu
        )
        return shuffle_weight(w, layout=(16, 16)), ws
    wl, sl = [], []
    for _ in range(batch):
        w, s = _make_mx_weight(n, k, device, gen, 1)
        wl.append(w)
        sl.append(s)
    return torch.stack(wl, dim=0).contiguous(), torch.stack(sl, dim=0).contiguous()


@unittest.skipUnless(torch.cuda.is_available(), "CUDA/HIP device required")
class TestDSV41AttnMono(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        try:
            import atom.model_ops.blockscale
            import atom.model_ops.deepseek_v41.rope_window
            import atom.model_ops.layernorm  # noqa: F401
        except ModuleNotFoundError as exc:
            raise unittest.SkipTest(f"ATOM reference ops unavailable: {exc}") from exc
        cls._prev_dep4_env = os.environ.get("AITER_DEP4_PHASE2")
        cls._prev_sand_env = os.environ.get("ATOM_DSV41_ATTN_SANDWICH_IOD")
        cls._prev_woab_env = os.environ.get("ATOM_DSV41_ATTN_WO_AB_IOD")
        os.environ["AITER_DEP4_PHASE2"] = "1"
        os.environ["ATOM_DSV41_ATTN_SANDWICH_IOD"] = "1"
        os.environ["ATOM_DSV41_ATTN_WO_AB_IOD"] = "1"
        cls.dev = torch.device("cuda", 0)
        if not prepare_attn_mono(cls.dev, max_rows=480):
            raise unittest.SkipTest("dsv41_attn_mono not supported on this GPU")

    @classmethod
    def tearDownClass(cls) -> None:
        dep4._captures.clear()
        for k, prev in (
            ("AITER_DEP4_PHASE2", getattr(cls, "_prev_dep4_env", None)),
            ("ATOM_DSV41_ATTN_SANDWICH_IOD", getattr(cls, "_prev_sand_env", None)),
            ("ATOM_DSV41_ATTN_WO_AB_IOD", getattr(cls, "_prev_woab_env", None)),
        ):
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev

    def _make_bank(self, seed: int) -> dict:
        from atom.model_ops.layernorm import DualRMSNormMXFP8

        g = torch.Generator(device=self.dev)
        g.manual_seed(seed)
        wqkv, wqkv_s = _make_mx_weight(1792, 5120, self.dev, g)
        wqb, wqb_s = _make_mx_weight(32768, 1280, self.dev, g)
        woa, woa_s = _make_mx_weight(1024, 4096, self.dev, g, batch=8)
        wob, wob_s = _make_mx_weight(5120, 8192, self.dev, g)
        qn = SimpleNamespace(
            weight=torch.ones((1280,), dtype=torch.bfloat16, device=self.dev),
            eps=1e-20,
            quant_type=QuantType.per_1x32,
            params_dtype=torch.float8_e4m3fn,
        )
        kn = SimpleNamespace(
            weight=torch.ones((512,), dtype=torch.bfloat16, device=self.dev), eps=1e-20
        )
        return {
            "wqkv": wqkv,
            "wqkv_s": wqkv_s,
            "wqb": wqb,
            "wqb_s": wqb_s,
            "woa": woa,
            "woa_2d": woa.view(8192, 4096),
            "woa_s": woa_s,
            "wob": wob,
            "wob_s": wob_s,
            "qn": qn,
            "kn": kn,
            "dual_norm": DualRMSNormMXFP8(qn, kn, f"l{seed}.qk", amax_floor=1e-10),
            "sink": torch.zeros((64,), dtype=torch.float32, device=self.dev),
        }

    def test_zero_ulp_sandwich_iod_long_kv_and_padding(self) -> None:
        from atom.model_ops.attentions.token_layout.batch_ids import build_query_layout
        from atom.model_ops.blockscale import quantize_fp8
        from atom.model_ops.deepseek_v41.rope_window import (
            norm_rope_quant_window,
            rope_quant_window,
        )

        if not dep4.partition_supported(0):
            self.skipTest("SPX/NPS1 partition required for IOD sandwich test")

        torch.manual_seed(17)
        scale = 1.0 / math.sqrt(512.0)
        cos = (
            (
                torch.cos(
                    torch.arange(32768 * 32, device=self.dev, dtype=torch.float32)
                    * 0.01
                ).view(32768, 32)
            )
            .to(torch.bfloat16)
            .contiguous()
        )
        sin = (
            (
                torch.sin(
                    torch.arange(32768 * 32, device=self.dev, dtype=torch.float32)
                    * 0.01
                ).view(32768, 32)
            )
            .to(torch.bfloat16)
            .contiguous()
        )
        csa_data = torch.randint(
            0, 255, (32768, 256), dtype=torch.uint8, device=self.dev
        )
        csa_scale = (
            torch.ones((32768, 32), dtype=torch.bfloat16, device=self.dev) * 0.05
        ).to(torch.float8_e4m3fn)
        banks = [self._make_bank(200 + i) for i in range(2)]
        win = SimpleNamespace(
            ring_start=0, ring_slots=133, slot_rows=133, ring_stride=133, run_rows=133
        )

        # Outside dep4.decode_scope, both qkv_q_iod and wo_ab_iod MUST decline without packing
        x144, s144 = quantize_fp8(
            torch.randn((144, 5120), dtype=torch.bfloat16, device=self.dev) * 0.2
        )
        self.assertIsNone(
            try_qkv_q_iod_mono(
                x_fp8=x144,
                x_scale=s144,
                wqkv_w=banks[0]["wqkv"],
                wqkv_ws=banks[0]["wqkv_s"],
                q_norm_w=banks[0]["qn"].weight,
                k_norm_w=banks[0]["kn"].weight,
                eps_q=1e-20,
                eps_k=1e-20,
                amax_floor=1e-10,
                wqb_w=banks[0]["wqb"],
                wqb_ws=banks[0]["wqb_s"],
                cos_cache=cos,
                sin_cache=sin,
                positions=torch.zeros((144,), dtype=torch.int64, device=self.dev),
                ring_data=torch.zeros((4096, 512), dtype=torch.uint8, device=self.dev),
                ring_scale=torch.full(
                    (4096, 16), 125, dtype=torch.uint8, device=self.dev
                ),
                batch_ids=torch.zeros((144,), dtype=torch.int32, device=self.dev),
                cu_seqlens_q=torch.arange(
                    0, 150, 6, dtype=torch.int32, device=self.dev
                ),
                slots=torch.arange(24, dtype=torch.int32, device=self.dev),
                ring_start=0,
                ring_slots=133,
                slot_rows=133,
                ring_stride=133,
                run_rows=133,
                leading_shape=(144,),
            )
        )
        ox144 = torch.zeros((144, 8, 4096), dtype=torch.float8_e4m3fn, device=self.dev)
        os144 = torch.full((144, 8, 128), 125, dtype=torch.uint8, device=self.dev)
        self.assertIsNone(
            try_wo_ab_iod_mono(
                x_fp8=ox144,
                x_scale=os144,
                woa_w=banks[0]["woa_2d"],
                woa_ws=banks[0]["woa_s"],
                wob_w=banks[0]["wob"],
                wob_ws=banks[0]["wob_s"],
                leading_shape=(144,),
            )
        )

        # Verify 0-ULP BIT-EXACT match across all QKV_Q_BUCKETS (144..384) and WO_AB_BUCKETS (144..480)
        # at 2048 CSA prefix keys + padded / idle rows!
        dep4.reset_stats()
        for rows in sorted(set(QKV_Q_BUCKETS) | set(WO_AB_BUCKETS)):
            for valid_rows in (rows, rows // 2, 0) if rows in (144, 384) else (rows,):
                running_bs = rows // 6
                sched_bs = valid_rows // 6
                cu_np = np.zeros((running_bs + 1,), dtype=np.int32)
                b_np = np.zeros((rows,), dtype=np.int32)
                build_query_layout(
                    np.full((sched_bs,), 6, dtype=np.int32),
                    running_bs,
                    rows,
                    cu_seqlens_q=cu_np,
                    batch_ids=b_np,
                )
                cu = torch.from_numpy(cu_np).to(self.dev)
                batches = torch.from_numpy(b_np).to(self.dev)
                positions = torch.zeros((rows,), dtype=torch.int64, device=self.dev)
                if valid_rows:
                    positions[:valid_rows] = (
                        torch.arange(valid_rows, device=self.dev) % 6 + 16384
                    )
                slots = torch.tensor(
                    list(range(sched_bs)) + [0] * (running_bs - sched_bs),
                    dtype=torch.int32,
                    device=self.dev,
                )
                step_mock = SimpleNamespace(
                    batch_ids=batches, cu_seqlens_q=cu, slots=slots
                )

                p_ind = torch.zeros((rows + 1,), dtype=torch.int32, device=self.dev)
                e_ind = torch.zeros((rows + 1,), dtype=torch.int32, device=self.dev)
                if valid_rows:
                    for r in range(valid_rows + 1):
                        p_ind[r] = r * 2048
                        e_ind[r] = r * 128
                    p_ind[valid_rows:] = valid_rows * 2048
                    e_ind[valid_rows:] = valid_rows * 128
                p_idx = (
                    torch.zeros((0,), dtype=torch.int32, device=self.dev)
                    if not valid_rows
                    else torch.randint(
                        0,
                        32768,
                        (valid_rows * 2048,),
                        dtype=torch.int32,
                        device=self.dev,
                    )
                )
                e_idx = (
                    torch.zeros((0,), dtype=torch.int32, device=self.dev)
                    if not valid_rows
                    else torch.randint(
                        0,
                        12000,
                        (valid_rows * 128,),
                        dtype=torch.int32,
                        device=self.dev,
                    )
                )

                xs = [
                    quantize_fp8(
                        torch.randn((rows, 5120), dtype=torch.bfloat16, device=self.dev)
                        * 0.2
                    )
                    for _ in range(2)
                ]
                rd_init = (
                    torch.randn((12000, 512), dtype=torch.bfloat16, device=self.dev)
                    * 0.05
                ).to(torch.float8_e4m3fn)
                rs_init = torch.full(
                    (12000, 16), 125, dtype=torch.uint8, device=self.dev
                )
                rd_m, rs_m = rd_init.clone(), rs_init.clone()
                rd_r, rs_r = rd_init.clone(), rs_init.clone()

                with dep4.decode_scope(prepare=True):
                    reset_attn_mono_step(self.dev)
                    mono_outs = []
                    for l in range(2):
                        b = banks[l]
                        if rows in QKV_Q_BUCKETS:
                            q_raw = try_qkv_q_iod_mono(
                                x_fp8=xs[l][0],
                                x_scale=xs[l][1],
                                wqkv_w=b["wqkv"],
                                wqkv_ws=b["wqkv_s"],
                                q_norm_w=b["qn"].weight,
                                k_norm_w=b["kn"].weight,
                                eps_q=1e-20,
                                eps_k=1e-20,
                                amax_floor=1e-10,
                                wqb_w=b["wqb"],
                                wqb_ws=b["wqb_s"],
                                cos_cache=cos,
                                sin_cache=sin,
                                positions=positions,
                                ring_data=rd_m.view(torch.uint8),
                                ring_scale=rs_m,
                                batch_ids=batches,
                                cu_seqlens_q=cu,
                                slots=slots,
                                ring_start=0,
                                ring_slots=133,
                                slot_rows=133,
                                ring_stride=133,
                                run_rows=133,
                                leading_shape=(rows,),
                            )
                            self.assertIsNotNone(q_raw)
                        else:
                            qkv = gemm_a8w8_blockscale_bpreshuffle(
                                xs[l][0],
                                b["wqkv"],
                                xs[l][1].view(torch.float8_e8m0fnu),
                                b["wqkv_s"],
                                torch.bfloat16,
                            )
                            ql, kvp = torch.split(qkv, [1280, 512], dim=-1)
                            qr, qrs, kvn = b["dual_norm"](ql, kvp)
                            rope_quant_window(
                                kvn.new_empty((rows, 0, 512)),
                                kvn,
                                cos,
                                sin,
                                positions,
                                rope_dim=64,
                                ring=((rd_m.view(torch.uint8), rs_m), step_mock, win),
                            )
                            q_raw = gemm_a8w8_blockscale_bpreshuffle(
                                qr, b["wqb"], qrs, b["wqb_s"], torch.bfloat16
                            ).view(rows, 64, 512)
                        ox = torch.empty(
                            (rows, 8, 4096), dtype=torch.float8_e4m3fn, device=self.dev
                        )
                        oscl = torch.empty(
                            (rows, 8, 128), dtype=torch.uint8, device=self.dev
                        )
                        _asm_sparse_prefill_v41(
                            q_raw,
                            cos,
                            sin,
                            positions,
                            csa_data,
                            csa_scale,
                            rd_m,
                            rs_m.view(torch.uint8),
                            p_ind,
                            p_idx,
                            e_ind,
                            e_idx,
                            b["sink"],
                            scale,
                            out=ox.view(rows, 64, 512),
                            out_scale=oscl.view(rows, 64, 16),
                        )
                        if rows in WO_AB_BUCKETS:
                            out_m = try_wo_ab_iod_mono(
                                x_fp8=ox,
                                x_scale=oscl,
                                woa_w=b["woa_2d"],
                                woa_ws=b["woa_s"],
                                wob_w=b["wob"],
                                wob_ws=b["wob_s"],
                                leading_shape=(rows,),
                            )
                            self.assertIsNotNone(out_m)
                        else:
                            y8, ys = batched_gemm_a8w8_mxscale_bpreshuffle_fused_quant(
                                ox,
                                b["woa"],
                                oscl.view(torch.float8_e8m0fnu),
                                b["woa_s"],
                            )
                            out_m = gemm_a8w8_blockscale_bpreshuffle(
                                y8.view(rows, 8192),
                                b["wob"],
                                ys.view(rows, 256),
                                b["wob_s"],
                                torch.bfloat16,
                            )
                        mono_outs.append(out_m)
                    end_attn_mono_step(self.dev)

                    ref_outs = []
                    for l in range(2):
                        b = banks[l]
                        qkv = gemm_a8w8_blockscale_bpreshuffle(
                            xs[l][0],
                            b["wqkv"],
                            xs[l][1].view(torch.float8_e8m0fnu),
                            b["wqkv_s"],
                            torch.bfloat16,
                        )
                        ql, kvp = torch.split(qkv, [1280, 512], dim=-1)
                        if rows <= 240:
                            qr, qrs = norm_rope_quant_window(
                                ql,
                                kvp,
                                b["qn"],
                                b["kn"],
                                cos,
                                sin,
                                positions,
                                rope_dim=64,
                                q_amax_floor=1e-10,
                                ring=((rd_r.view(torch.uint8), rs_r), step_mock, win),
                            )
                        else:
                            qr, qrs, kvn = b["dual_norm"](ql, kvp)
                            rope_quant_window(
                                kvn.new_empty((rows, 0, 512)),
                                kvn,
                                cos,
                                sin,
                                positions,
                                rope_dim=64,
                                ring=((rd_r.view(torch.uint8), rs_r), step_mock, win),
                            )
                        q_raw = gemm_a8w8_blockscale_bpreshuffle(
                            qr, b["wqb"], qrs, b["wqb_s"], torch.bfloat16
                        ).view(rows, 64, 512)
                        ox = torch.empty(
                            (rows, 8, 4096), dtype=torch.float8_e4m3fn, device=self.dev
                        )
                        oscl = torch.empty(
                            (rows, 8, 128), dtype=torch.uint8, device=self.dev
                        )
                        _asm_sparse_prefill_v41(
                            q_raw,
                            cos,
                            sin,
                            positions,
                            csa_data,
                            csa_scale,
                            rd_r,
                            rs_r.view(torch.uint8),
                            p_ind,
                            p_idx,
                            e_ind,
                            e_idx,
                            b["sink"],
                            scale,
                            out=ox.view(rows, 64, 512),
                            out_scale=oscl.view(rows, 64, 16),
                        )
                        y8, ys = batched_gemm_a8w8_mxscale_bpreshuffle_fused_quant(
                            ox, b["woa"], oscl.view(torch.float8_e8m0fnu), b["woa_s"]
                        )
                        ref_outs.append(
                            gemm_a8w8_blockscale_bpreshuffle(
                                y8.view(rows, 8192),
                                b["wob"],
                                ys.view(rows, 256),
                                b["wob_s"],
                                torch.bfloat16,
                            )
                        )

                torch.cuda.synchronize()
                fb = dep4.stats(0)["fallbacks_by_reason"]
                self.assertFalse(
                    any(k.startswith("rejected_or_mutated:") for k in fb), fb
                )
                for l in range(2):
                    if valid_rows:
                        self.assertTrue(
                            torch.equal(
                                ref_outs[l][:valid_rows], mono_outs[l][:valid_rows]
                            ),
                            f"0-ULP mismatch at rows={rows} valid={valid_rows} l={l}: maxd={(ref_outs[l][:valid_rows].float() - mono_outs[l][:valid_rows].float()).abs().max().item()}",
                        )
                    self.assertFalse(torch.isnan(mono_outs[l]).any())
                self.assertTrue(
                    torch.equal(rd_r.view(torch.uint8), rd_m.view(torch.uint8))
                )
                self.assertTrue(torch.equal(rs_r, rs_m))

    def test_plain_buckets_and_sandwich_cudagraph_interleave(self) -> None:
        from atom.model_ops.blockscale import quantize_fp8

        if not dep4.partition_supported(0):
            self.skipTest("SPX/NPS1 partition required")

        torch.manual_seed(29)
        scale = 1.0 / math.sqrt(512.0)
        cos = torch.ones((4096, 32), dtype=torch.bfloat16, device=self.dev) * 0.7
        sin = torch.ones((4096, 32), dtype=torch.bfloat16, device=self.dev) * 0.7
        csa_data = torch.randint(
            0, 255, (4096, 256), dtype=torch.uint8, device=self.dev
        )
        csa_scale = (
            torch.ones((4096, 32), dtype=torch.bfloat16, device=self.dev) * 0.05
        ).to(torch.float8_e4m3fn)
        b = self._make_bank(77)

        # Verify all 10 PLAIN_BUCKETS (6..96)
        for rows in PLAIN_BUCKETS:
            bs = rows // 6
            x_fp8, x_s = quantize_fp8(
                torch.randn((rows, 5120), dtype=torch.bfloat16, device=self.dev) * 0.2
            )
            pos = (torch.arange(rows, device=self.dev, dtype=torch.int64) % 6) + 128
            bat = torch.arange(rows, device=self.dev, dtype=torch.int32) // 6
            cu = torch.arange(0, rows + 6, 6, device=self.dev, dtype=torch.int32)
            sl = torch.arange(bs, device=self.dev, dtype=torch.int32)
            pi = torch.arange(
                0, (rows + 1) * 128, 128, device=self.dev, dtype=torch.int32
            )
            px = torch.randint(
                0, 4096, (rows * 128,), device=self.dev, dtype=torch.int32
            )
            ei = torch.arange(
                0, (rows + 1) * 64, 64, device=self.dev, dtype=torch.int32
            )
            ex = torch.randint(
                0, 4096, (rows * 64,), device=self.dev, dtype=torch.int32
            )
            rd = (
                torch.randn((4096, 512), dtype=torch.bfloat16, device=self.dev) * 0.05
            ).to(torch.float8_e4m3fn)
            rs = torch.full((4096, 16), 125, dtype=torch.uint8, device=self.dev)
            reset_attn_mono_step(self.dev)
            out = try_attn_mono(
                x_fp8=x_fp8,
                x_scale=x_s,
                wqkv_w=b["wqkv"],
                wqkv_ws=b["wqkv_s"],
                q_norm_w=b["qn"].weight,
                k_norm_w=b["kn"].weight,
                eps_q=1e-20,
                eps_k=1e-20,
                amax_floor=1e-10,
                wqb_w=b["wqb"],
                wqb_ws=b["wqb_s"],
                cos_cache=cos,
                sin_cache=sin,
                positions=pos,
                ring_data=rd.view(torch.uint8),
                ring_scale=rs,
                batch_ids=bat,
                cu_seqlens_q=cu,
                slots=sl,
                ring_start=0,
                ring_slots=133,
                slot_rows=133,
                ring_stride=133,
                run_rows=133,
                csa_data=csa_data,
                csa_scale=csa_scale,
                kv_indptr_prefix=pi,
                kv_indices_prefix=px,
                kv_indptr_extend=ei,
                kv_indices_extend=ex,
                attn_sink=b["sink"],
                softmax_scale=scale,
                woa_w=b["woa_2d"],
                woa_ws=b["woa_s"],
                wob_w=b["wob"],
                wob_ws=b["wob_s"],
                leading_shape=(rows,),
            )
            end_attn_mono_step(self.dev)
            self.assertIsNotNone(out)

        # Capture & interleave asymmetric counts (2 qkv_q launches + 3 wo_ab launches at r=192, mirroring 32 SWA + 8 FULL!)
        rows = 192
        bs = rows // 6
        x_fp8, x_s = quantize_fp8(
            torch.randn((rows, 5120), dtype=torch.bfloat16, device=self.dev) * 0.2
        )
        pos = (torch.arange(rows, device=self.dev, dtype=torch.int64) % 6) + 128
        bat = torch.arange(rows, device=self.dev, dtype=torch.int32) // 6
        cu = torch.arange(0, rows + 6, 6, device=self.dev, dtype=torch.int32)
        sl = torch.arange(bs, device=self.dev, dtype=torch.int32)
        rd = (
            torch.randn((8192, 512), dtype=torch.bfloat16, device=self.dev) * 0.05
        ).to(torch.float8_e4m3fn)
        rs = torch.full((8192, 16), 125, dtype=torch.uint8, device=self.dev)
        ox = (
            torch.randn((rows, 8, 4096), dtype=torch.bfloat16, device=self.dev) * 0.1
        ).to(torch.float8_e4m3fn)
        oscl = torch.full((rows, 8, 128), 125, dtype=torch.uint8, device=self.dev)

        s = torch.cuda.Stream(device=self.dev)
        with torch.cuda.stream(s), dep4.decode_scope(prepare=True):
            reset_attn_mono_step(self.dev)
            _ = try_qkv_q_iod_mono(
                x_fp8=x_fp8,
                x_scale=x_s,
                wqkv_w=b["wqkv"],
                wqkv_ws=b["wqkv_s"],
                q_norm_w=b["qn"].weight,
                k_norm_w=b["kn"].weight,
                eps_q=1e-20,
                eps_k=1e-20,
                amax_floor=1e-10,
                wqb_w=b["wqb"],
                wqb_ws=b["wqb_s"],
                cos_cache=cos,
                sin_cache=sin,
                positions=pos,
                ring_data=rd.view(torch.uint8),
                ring_scale=rs,
                batch_ids=bat,
                cu_seqlens_q=cu,
                slots=sl,
                ring_start=0,
                ring_slots=133,
                slot_rows=133,
                ring_stride=133,
                run_rows=133,
                leading_shape=(rows,),
            )
            _ = try_wo_ab_iod_mono(
                x_fp8=ox,
                x_scale=oscl,
                woa_w=b["woa_2d"],
                woa_ws=b["woa_s"],
                wob_w=b["wob"],
                wob_ws=b["wob_s"],
                leading_shape=(rows,),
            )
            end_attn_mono_step(self.dev)
        s.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s), dep4.decode_scope(prepare=False):
            reset_attn_mono_step(self.dev)
            for _ in range(2):
                gq = try_qkv_q_iod_mono(
                    x_fp8=x_fp8,
                    x_scale=x_s,
                    wqkv_w=b["wqkv"],
                    wqkv_ws=b["wqkv_s"],
                    q_norm_w=b["qn"].weight,
                    k_norm_w=b["kn"].weight,
                    eps_q=1e-20,
                    eps_k=1e-20,
                    amax_floor=1e-10,
                    wqb_w=b["wqb"],
                    wqb_ws=b["wqb_s"],
                    cos_cache=cos,
                    sin_cache=sin,
                    positions=pos,
                    ring_data=rd.view(torch.uint8),
                    ring_scale=rs,
                    batch_ids=bat,
                    cu_seqlens_q=cu,
                    slots=sl,
                    ring_start=0,
                    ring_slots=133,
                    slot_rows=133,
                    ring_stride=133,
                    run_rows=133,
                    leading_shape=(rows,),
                )
            for _ in range(3):
                gw = try_wo_ab_iod_mono(
                    x_fp8=ox,
                    x_scale=oscl,
                    woa_w=b["woa_2d"],
                    woa_ws=b["woa_s"],
                    wob_w=b["wob"],
                    wob_ws=b["wob_s"],
                    leading_shape=(rows,),
                )
            end_attn_mono_step(self.dev)
        s.synchronize()

        nx, ns = quantize_fp8(
            torch.randn((rows, 5120), dtype=torch.bfloat16, device=self.dev) * 0.2
        )
        x_fp8.copy_(nx)
        x_s.copy_(ns)
        with torch.cuda.stream(s):
            g.replay()
        s.synchronize()
        snap_q, snap_w = gq.clone(), gw.clone()

        with dep4.decode_scope(prepare=False):
            reset_attn_mono_step(self.dev)
            eq = try_qkv_q_iod_mono(
                x_fp8=x_fp8,
                x_scale=x_s,
                wqkv_w=b["wqkv"],
                wqkv_ws=b["wqkv_s"],
                q_norm_w=b["qn"].weight,
                k_norm_w=b["kn"].weight,
                eps_q=1e-20,
                eps_k=1e-20,
                amax_floor=1e-10,
                wqb_w=b["wqb"],
                wqb_ws=b["wqb_s"],
                cos_cache=cos,
                sin_cache=sin,
                positions=pos,
                ring_data=rd.view(torch.uint8),
                ring_scale=rs,
                batch_ids=bat,
                cu_seqlens_q=cu,
                slots=sl,
                ring_start=0,
                ring_slots=133,
                slot_rows=133,
                ring_stride=133,
                run_rows=133,
                leading_shape=(rows,),
            )
            ew = try_wo_ab_iod_mono(
                x_fp8=ox,
                x_scale=oscl,
                woa_w=b["woa_2d"],
                woa_ws=b["woa_s"],
                wob_w=b["wob"],
                wob_ws=b["wob_s"],
                leading_shape=(rows,),
            )
            end_attn_mono_step(self.dev)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(snap_q, eq))
        self.assertTrue(torch.equal(snap_w, ew))

        with torch.cuda.stream(s):
            g.replay()
        s.synchronize()
        self.assertTrue(torch.equal(gq, eq))
        self.assertTrue(torch.equal(gw, ew))
        st = stats()
        self.assertGreater(st["hits_qkv_q_by_rows"].get(192, 0), 0)
        self.assertGreater(st["hits_wo_ab_by_rows"].get(192, 0), 0)

    def test_wo_ab_default_disabled(self) -> None:
        from aiter.ops.dsv41_attn_mono import wo_ab_iod_enabled

        prev = os.environ.pop("ATOM_DSV41_ATTN_WO_AB_IOD", None)
        try:
            self.assertFalse(wo_ab_iod_enabled(0))
            os.environ["ATOM_DSV41_ATTN_WO_AB_IOD"] = "0"
            self.assertFalse(wo_ab_iod_enabled(0))
            os.environ["ATOM_DSV41_ATTN_WO_AB_IOD"] = "1"
            self.assertTrue(wo_ab_iod_enabled(0))
        finally:
            if prev is None:
                os.environ.pop("ATOM_DSV41_ATTN_WO_AB_IOD", None)
            else:
                os.environ["ATOM_DSV41_ATTN_WO_AB_IOD"] = prev


if __name__ == "__main__":
    unittest.main()
