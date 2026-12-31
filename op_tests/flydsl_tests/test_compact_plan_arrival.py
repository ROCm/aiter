# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Check the EP4 histogram arrival protocol without allocating a peer arena."""

import pytest


@pytest.mark.parametrize(
    "npes,experts,topk,tile_m,tokens,expect_done",
    [
        (4, 96, 6, 16, 480, True),
        (4, 96, 6, 256, 16384, True),
        (4, 32, 3, 64, 560, True),
        (4, 32, 3, 16, 80, True),
        (4, 64, 6, 16, 480, False),
        (2, 32, 3, 64, 560, False),
    ],
)
def test_compact_plan_arrival(
    npes, experts, topk, tile_m, tokens, expect_done, tmp_path, monkeypatch
):
    pytest.importorskip("flydsl")
    pytest.importorskip("mori")
    import flydsl.expr as fx

    from aiter.aot.flydsl.dry_run import dry_run
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.compact_plan import (
        compact_hist_stride,
        compile_tdm_compact_plan,
    )
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    monkeypatch.setenv("FLYDSL_DEBUG_DUMP_ASM", "1")
    monkeypatch.setenv("FLYDSL_DUMP_DIR", str(tmp_path))
    shape = {"npes": npes, "experts_per_rank": experts, "max_routes": 16384 * topk}
    with dry_run("gfx1250", 256):
        launch = compile_tdm_compact_plan(
            **shape,
            rank=1,
            topk=topk,
            tile_m=tile_m,
            compact_cap=npes * shape["max_routes"] + experts * 256,
            off_hist=0,
            off_done=0x4000,
            hist_stride=compact_hist_stride(**shape),
            hist_pingpong=False,
        )
        _run_compiled(launch, *([1] * 8), 1, tokens, fx.Stream(None))
    files = list(tmp_path.rglob("*final_isa.s"))
    assert files
    for path in files:
        isa = path.read_text()
        assert "tdm_compact_plan" in isa
        # The single-block path has only LDS atomics for tallying routes.
        # A system atomic signals completion of the peer histogram write.
        assert ("global_atomic_add" in isa) == expect_done
