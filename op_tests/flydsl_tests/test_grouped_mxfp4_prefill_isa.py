# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Compile the gfx1250 DSv4.1 EP4 prefill kernels without allocating a model."""

import re

import pytest
import torch


@pytest.mark.parametrize("stage", [1, 2])
@pytest.mark.parametrize("schedule", ["compact", "ordinary", "k4", "k4_strip"])
def test_persistent_prefill_no_scratch(stage, schedule, tmp_path, monkeypatch):
    pytest.importorskip("flydsl")
    if stage == 2:
        pytest.importorskip("mori")

    from aiter.aot.flydsl.dry_run import dry_run
    from aiter.ops.flydsl import iod_locality
    from aiter.ops.flydsl.grouped_gemm_mxfp4 import flydsl_grouped_gemm_a8w4_masked
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.types import Stage2ScatterContext
    from aiter.ops.flydsl.kernels.mxfp4_preshuffle_gfx1250_tdm import (
        launch_gemm_a8w4_tdm,
    )

    # Inspect a fresh compilation, never the user's AOT or JIT cache.
    monkeypatch.setattr(launch_gemm_a8w4_tdm, "_aiter_aot", None, raising=False)
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    monkeypatch.setenv("FLYDSL_DEBUG_DUMP_ASM", "1")
    monkeypatch.setenv("FLYDSL_DUMP_DIR", str(tmp_path))
    ordinary = schedule == "ordinary"
    monkeypatch.setenv("AITER_IOD_PLACE", "0" if ordinary else "1")
    for key in (
        "AITER_MOE_LOC_PW",
        "EXP_LOC_SINGLE",
        "AITER_FLYDSL_MXFP4_CLUSTER_M",
        "AITER_FLYDSL_MXFP4_CLUSTER_N",
        "AITER_FLYDSL_PERSISTENT_WORKERS",
        f"AITER_FLYDSL_PERSISTENT_WORKERS{stage}",
    ):
        monkeypatch.delenv(key, raising=False)
    # FakeTensor has no physical placement. Model only the placement metadata;
    # use the real scheduler, tile implementation and compiler.
    k4 = schedule in ("k4", "k4_strip")
    code = iod_locality.K4_LAYOUT.code if k4 else 1
    monkeypatch.setattr(iod_locality, "lookup", lambda *args, **kwargs: (code, 4))
    with dry_run("gfx1250", 256):
        experts = 96
        rows = 4 * 16384 * 6 + experts * 256
        n, k = (4608, 5120) if stage == 1 else (5120, 2304)

        def buf(*shape, dtype=torch.uint8):
            return torch.empty(shape, dtype=dtype, device="cuda:0")

        if stage == 1:
            output = buf(rows, n // 4)
            opts = {
                "stage1_act": 1,
                "stage1_quant_out": 1,
                "quant_scale": buf(rows, n // 64),
                "quant_wmma_rep": 8,
                "row_major_ascale": 1,
                "cluster_m": 4,
                "cluster_n": 2,
            }
        else:
            output = buf(rows, n, dtype=torch.bfloat16)
            row_map = buf(rows, 2, dtype=torch.int32)
            opts = {
                "cluster_m": 1,
                "cluster_n": 4,
                "ep_row_map": row_map,
                "ep_destination_stride": 16384 * 6,
                "stage2_scatter": Stage2ScatterContext(
                    arena_handle=1,
                    combine_input_offset=0,
                    slot_stride_bytes=16384,
                    max_tokens_per_rank=16384,
                    world_size=4,
                    source_token_map=row_map,
                ),
            }
        if ordinary:
            opts.update(cluster_m=1, cluster_n=1, persistent_workers=1024)
        elif k4:
            phase = buf(experts, dtype=torch.int32)
            monkeypatch.setattr(iod_locality, "phase_table", lambda w: phase)
            # EP4 uses the default grid; also check the tuned strip variant.
            if schedule == "k4_strip":
                opts.update(cluster_m=4, cluster_n=2, iod_m_strip=-16)
        flydsl_grouped_gemm_a8w4_masked(
            output,
            buf(rows, k // 2),
            buf(experts, n, k // 2),
            buf(rows, k // 128, dtype=torch.int32),
            buf(experts, n, k // 128, dtype=torch.int32),
            buf(experts, dtype=torch.int32),
            n_experts=experts,
            contiguous_m=rows,
            N=n,
            K=k,
            tile_m=256,
            tile_n=256,
            tile_k=256,
            m_warp=2,
            n_warp=2,
            a_is_fp4=1,
            num_buffers=4,
            waves_per_tensor_tdm=2,
            next_stage_prefetch=1,
            lds_soa_load_interleave=1,
            **opts,
        )
    files = list(tmp_path.rglob("*final_isa.s"))
    assert files, "FlyDSL did not dump the final ISA"
    for path in files:
        isa = path.read_text()
        assert "_regpart" in isa and "_pw" in isa
        reader = f"_bp{code}g4_grouped"
        assert reader in isa
        if ordinary:
            assert f"{reader}_ls" not in isa
        else:
            loc_sched = 27 if schedule == "k4_strip" else 1
            assert f"{reader}_ls{loc_sched}" in isa
        scratch = re.search(r"\.private_segment_fixed_size:\s+(\d+)", isa)
        assert scratch and int(scratch[1]) == 0, f"GEMM{stage}: {scratch}"
