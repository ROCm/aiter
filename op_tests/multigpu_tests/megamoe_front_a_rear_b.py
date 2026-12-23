# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Benchmark-only composition of the unchanged four-stage front and S1F rear."""

from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import torch


class FrontARearB:
    def __init__(self, pipe):
        self.pipe = pipe
        self.unique = pipe.mega._uniq
        if self.unique is None or pipe.mega._ep is None:
            raise ValueError("The hybrid requires ATOM's routed-only dual implementation")
        self.combine = pipe.mega._ep._combine
        if not getattr(self.combine, "adds_shared", False):
            raise ValueError("The S1F rear must support fused shared_add")
        self.payload = torch.empty_like(self.unique.a2)
        self.scales = torch.empty_like(self.unique.s2)
        self.rowmap = torch.empty((self.unique.capacity + 1, 2), dtype=torch.int32, device=pipe.dev)
        self.psum = torch.empty_like(self.unique.ends)
        self.adapter = self.gemm_options = self.scatter = None
        self.configuration = None

    def prepare(self):
        """Observe B's resolved GEMM2 outside timing; never rerun B's front in replay."""
        import aiter.ops.flydsl.grouped_moe_gfx1250 as grouped
        import aiter.ops.flydsl.grouped_gemm_mxfp4 as launchers
        from aiter.ops.flydsl.kernels.uniq_comm.s1f_rear_adapter import build_s1f_rear_adapter

        original, backend = launchers.flydsl_grouped_gemm_a8w4_masked, self.pipe.actual_backend
        observed = []

        def record(*args, **kwargs):
            if kwargs.get("stage1_act", 0) == 0 and kwargs.get("stage2_scatter") is not None:
                observed.append(dict(kwargs))
            return original(*args, **kwargs)

        launchers.flydsl_grouped_gemm_a8w4_masked = record
        self.pipe.actual_backend = "s1f"
        try:
            self.pipe._stage_pair_plain_call()
            torch.cuda.synchronize()
            if not self.pipe.mega._ep._dispatch.fusion.eligible(None, None):
                raise RuntimeError("The observed B rear did not follow an eligible S1F front")
        finally:
            self.pipe.actual_backend = backend
            launchers.flydsl_grouped_gemm_a8w4_masked = original
        if len(observed) != 1:
            raise RuntimeError(f"Expected one resolved S1F GEMM2, observed {len(observed)}")
        options = observed[0]
        if options["n_experts"] != self.unique.experts or options["N"] != self.unique.hidden or options["K"] != self.unique.inter:
            raise ValueError("The S1F rear does not match the four-stage expert geometry")
        if options.get("a_preshuffled", 0) or options.get("a_is_fp4") != 1:
            raise ValueError("The measured B rear requires row-major MXFP4 input")
        if 256 % options["tile_m"]:
            raise ValueError("B's GEMM2 tile must divide A's canonical M256 padding")
        scale_rep = grouped.get_wmma_m_rep(
            options["tile_m"], options["tile_n"], options["m_warp"], options["n_warp"], "hybrid GEMM2")
        self.scatter = replace(options.pop("stage2_scatter"),
            compact_masked_m=self.unique.counts, compact_psum=self.psum,
            compact_ep_rowmap=self.rowmap, compact_align_m=256,
            compact_rows=self.unique.capacity, compact_row_gather=False)
        options.pop("ep_row_map", None)
        options.pop("contiguous_m", None)
        options["m_align"] = 256 if options["tile_m"] < 256 else 0
        self.gemm_options = options
        self.scale_rep = scale_rep
        self.adapter = build_s1f_rear_adapter(inter=self.unique.inter,
            experts=self.unique.experts, route_k=self.unique.route_k, scale_rep=scale_rep)
        self.configuration = {key: value for key, value in options.items()
                              if value is None or isinstance(value, (bool, int, float, str))}
        self.configuration.update(scale_rep=scale_rep, input_layout="row_major",
            adapter="bit_preserving_APRE_payload_and_route_slot_map",
            adapter_in_timing=True, shared_add="A_shared_out", front="unchanged_four_stage")

    def gemm2(self, weights):
        import flydsl.expr as fx
        from aiter.ops.flydsl.grouped_gemm_mxfp4 import flydsl_grouped_gemm_a8w4_masked
        from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg

        u, plan = self.unique, self.unique._active_plan
        rows = plan["routed_rows"]
        payload = self.payload.reshape(-1)[:rows * u.inter // 2].view(1, rows, u.inter // 2)
        scales = (plan["s2"] if self.scale_rep == 8 else
                  self.scales.reshape(-1)[:rows * u.inter // 32].view(1, rows // self.scale_rep, u.inter // 32 * self.scale_rep))
        _run_compiled(self.adapter, ptr_arg(plan["a2"]), ptr_arg(plan["s2"]),
            ptr_arg(u.inverse, fx.Int32), ptr_arg(u.routes, fx.Int32),
            ptr_arg(plan["row_weights"], fx.Int32), ptr_arg(u.starts, fx.Int32), ptr_arg(u.counts, fx.Int32),
            ptr_arg(payload), ptr_arg(scales), ptr_arg(self.rowmap, fx.Int32), ptr_arg(self.psum, fx.Int32),
            rows, current_stream_arg())
        flydsl_grouped_gemm_a8w4_masked(plan["grouped"], payload, weights[1][0],
            scales, weights[3][0], self.psum, contiguous_m=rows,
            stage2_scatter=self.scatter, ep_row_map=self.rowmap, **self.gemm_options)

    def finish(self):
        u, plan = self.unique, self.unique._active_plan
        count = plan["extent"].local_tokens
        plan["output"] = self.combine.finish(SimpleNamespace(token_count=count), 0,
            shared_add=u.shared_out[0, :count])

    @contextmanager
    def bind(self):
        if self.adapter is None:
            raise RuntimeError("Resolve the hybrid rear during eager warmup before capture")
        u = self.unique
        original = u._gemm, u._reduce_and_scatter, u._final_combine

        def gemm(stage, weights):
            return original[0](stage, weights) if stage == 1 else self.gemm2(weights)

        u._gemm = gemm
        u._reduce_and_scatter = lambda: None
        u._final_combine = lambda ids: self.finish()
        try:
            yield
        finally:
            u._gemm, u._reduce_and_scatter, u._final_combine = original
