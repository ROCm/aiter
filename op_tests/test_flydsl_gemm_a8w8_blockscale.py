# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Correctness and resources of the FlyDSL 8-wave FP8 blockscale GEMM (gfx950).

Calls the kernel directly, without tuned-CSV dispatch. The correctness cases
cover K=256, partial M and N tiles, N below one tile (N <= 128, with and
without the rotated K walk of K >= 1024), last N tiles of 64 and 128 columns
on the half-N body, plain B's N % 16 == 8, M <= 128 with each of 32, 64 and
128 live rows, narrow 256x128 tiles (all rows or 128 live rows) and short
32, 64 and 128-row tiles of 128 columns, the latter with and without the
four-slot LDS ring, and mixed grids (full tiles, then the last M tiles as
256x128 tiles), each in at least one B layout and output dtype. Each case
pins its plan, so every body runs at the tails whatever the planner picks
there. C sits at
the front of a sentinel-filled buffer, so the test also catches unwritten elements and
stores past the end of C. Launchers are reused across M, as the adapter's cache
of one launcher per plan does in serving. A K=256 grid that fills the GPU is
launched 400 times with idle gaps and every launch must match the first, which
catches intermittent races. The planner test checks the plan of the MiMo shapes.
The resource test compiles every plan without a GPU and requires zero scratch
at the 8-wave register budget.

Run:
    python op_tests/test_flydsl_gemm_a8w8_blockscale.py
"""

import os
import re
import subprocess
import sys
import textwrap
import time

import pytest
import torch

import aiter.ops.flydsl.gemm_a8w8_blockscale as adapter
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.gemm_a8w8_blockscale import run_gemm_a8w8_blockscale
from aiter.ops.flydsl.gemm_tune.flydsl_gemm_a8w8_blockscale_common import (
    VALIDATED_CU_NUM,
    kernel_fits_shape,
    kernelInstance,
)
from aiter.ops.flydsl.kernels.blockscale_8wave.plan import FULL_TILE, Plan, plan_gemm
from aiter.ops.shuffle import shuffle_weight

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_gfx_runtime() != "gfx950"
    or torch.cuda.get_device_properties(0).multi_processor_count != VALIDATED_CU_NUM,
    reason="FlyDSL blockscale GEMM requires a 256-CU gfx950 (MI350X/MI355X)",
)

BF16, FP16 = torch.bfloat16, torch.float16

FULL = FULL_TILE
NARROW = Plan(tile_n=128)


def live(rows, tile_n=256):
    return Plan(tile_n=tile_n, live_rows=rows)


def short(rows):
    return Plan(tile_m=rows, tile_n=128, live_rows=rows)


# (M, N, K, preshuffle_b, out dtype, plan).
CASES = [
    # 256x256 tiles
    (256, 512, 256, False, BF16, FULL),  # whole tiles, single-iteration K loop
    (256, 512, 256, True, FP16, FULL),
    (257, 576, 512, False, BF16, FULL),  # one-row M tail, 64-column N tail
    (257, 576, 512, True, BF16, FULL),
    (300, 384, 1024, False, FP16, FULL),  # 128-column N tail: half-N body, both repeats
    (300, 384, 1024, True, BF16, FULL),
    (
        600,
        3392,
        1024,
        True,
        BF16,
        FULL,
    ),  # MiMo QKV N: 64-column tail on the half-N body
    (1000, 1344, 2048, False, FP16, FULL),  # M and N tails together
    (1000, 1344, 2048, True, BF16, FULL),
    (300, 200, 512, False, BF16, FULL),  # N % 16 == 8, plain B only
    (
        257,
        64,
        256,
        False,
        FP16,
        FULL,
    ),  # N <= 128: the right half of every tile is padding
    (257, 128, 256, True, BF16, FULL),
    (300, 128, 512, True, BF16, FULL),
    (300, 80, 1024, True, FP16, FULL),  # K >= 1024: K walk rotated per XCD
    (520, 120, 2048, False, BF16, FULL),
    # M <= 128: one M tile with 32, 64 or 128 live rows
    (
        1,
        208,
        1024,
        True,
        BF16,
        live(32),
    ),  # one row; N below one tile and one scale block
    (1, 208, 1024, False, FP16, live(32)),
    (
        32,
        576,
        256,
        True,
        BF16,
        live(32),
    ),  # 32 rows: dword A loads; single-iteration K loop
    (17, 384, 512, False, FP16, live(32)),
    (33, 1344, 1024, True, FP16, live(64)),  # 64 rows: one live M slice
    (64, 1344, 2048, False, BF16, live(64)),  # plain B: K walk rotated per N tile
    (100, 3392, 512, False, FP16, live(128)),  # 128 rows: no bottom half
    (128, 3392, 1024, True, BF16, live(128)),
    (65, 120, 2048, False, BF16, live(128)),  # 128 rows and N <= 128: LDS ring
    (128, 64, 256, True, FP16, live(128)),
    (64, 128, 1024, False, BF16, live(64)),  # one live slice, N <= 128: LDS ring
    # 256x128 tiles: every row, or one M tile with 128 live rows
    (257, 576, 512, False, BF16, NARROW),  # rows past M skipped, 64-column N tail
    (300, 384, 1024, True, FP16, NARROW),
    (1000, 1344, 2048, False, FP16, NARROW),
    (300, 200, 512, False, BF16, NARROW),
    (65, 1344, 256, True, BF16, live(128, 128)),  # single-iteration K loop
    (100, 3392, 512, False, FP16, live(128, 128)),  # ScaleA in fragment order
    (128, 3392, 1024, True, BF16, live(128, 128)),  # LDS ring, two live slices
    # Short tiles of 32, 64 or 128 rows by 128 columns: two-slot body at K=256,
    # the LDS ring at K >= 512 (one live slice) or K >= 1024 (two)
    (256, 512, 256, False, BF16, short(32)),
    (257, 576, 512, True, BF16, short(32)),  # one-trip ring, one-row M tail
    (1000, 1344, 2048, False, FP16, short(32)),
    (600, 3392, 256, True, BF16, short(64)),
    (300, 384, 1024, True, FP16, short(64)),
    (520, 200, 512, False, BF16, short(64)),  # N % 16 == 8
    (300, 576, 256, True, BF16, short(128)),
    (1000, 1344, 512, False, FP16, short(128)),  # two slots, ScaleA in fragment order
    (600, 3392, 1024, True, BF16, short(128)),  # LDS ring, two live slices
    (2048, 2048, 2048, False, BF16, short(128)),
    (1024, 3392, 4096, True, BF16, short(128)),  # K walk rotated per XCD
    # Mixed grids: 256x256 tiles on the first M tiles, then 256x128 tiles
    (600, 576, 512, False, BF16, Plan(mixed=(2, 3))),  # M tail and 64-column N tail
    (520, 384, 1024, True, FP16, Plan(mixed=(1, 3))),  # 128-column N tail
    (1000, 1344, 2048, True, BF16, Plan(mixed=(3, 4))),
    (300, 200, 512, False, BF16, Plan(mixed=(1, 2))),  # N % 16 == 8
    (4616, 3392, 6144, False, BF16, Plan(mixed=(18, 19))),  # the planner's choice
]

# About one output rounding step: half a BF16 ulp, one FP16 ulp.
RTOL = {BF16: 2**-8, FP16: 2**-10}


def make_inputs(m, n, k):
    g = torch.Generator(device="cuda").manual_seed(m * 7 + n * 3 + k)
    x = (torch.randn(m, k, device="cuda", generator=g) * 2).to(torch.float8_e4m3fn)
    w = (torch.randn(n, k, device="cuda", generator=g) * 2).to(torch.float8_e4m3fn)
    x_scale = torch.rand(m, k // 128, device="cuda", generator=g) * 0.02 + 0.001
    w_scale = torch.rand(-(-n // 128), k // 128, device="cuda", generator=g) * 0.02
    return x, w, x_scale, w_scale + 0.001


def reference(x, w, x_scale, w_scale):
    n = w.shape[0]
    a = x.float() * x_scale.repeat_interleave(128, 1)
    b = w.float() * w_scale.repeat_interleave(128, 0)[:n].repeat_interleave(128, 1)
    return a @ b.T


def prepare(m, n, k, preshuffle_b):
    x, w, x_scale, w_scale = make_inputs(m, n, k)
    ref = reference(x, w, x_scale, w_scale)

    if preshuffle_b:
        wq = shuffle_weight(w, layout=(16, 16))
        # Preshuffled B takes x_scale as [K/128, M] memory under an (M, K/128) view.
        xs = x_scale.transpose(0, 1).contiguous().view(m, k // 128)
    else:
        wq, xs = w, x_scale
    return x, wq, xs, w_scale, ref


def run_and_check(m, n, k, preshuffle_b, out_dtype, plan=None, monkeypatch=None):
    """plan: the plan to run instead of the planner's (needs monkeypatch)."""
    if plan is not None:
        monkeypatch.setattr(adapter, "plan_gemm", lambda *shape: plan)
    x, wq, xs, w_scale, ref = prepare(m, n, k, preshuffle_b)

    guard = 256 * n
    buf = torch.full((m * n + guard,), float("nan"), dtype=out_dtype, device="cuda")
    out = buf[: m * n].view(m, n)
    name = kernelInstance(preshuffle_b).name
    run_gemm_a8w8_blockscale(x, wq, xs, w_scale, out, name, preshuffle_b)
    torch.cuda.synchronize()

    assert buf[m * n :].isnan().all(), "kernel stored past the end of C"
    torch.testing.assert_close(
        out.float(),
        ref,
        rtol=RTOL[out_dtype],
        atol=1e-3 * ref.abs().max().item(),
    )


@pytest.mark.parametrize("m,n,k,preshuffle_b,out_dtype,plan", CASES)
def test_flydsl_gemm_a8w8_blockscale(
    m, n, k, preshuffle_b, out_dtype, plan, monkeypatch
):
    run_and_check(m, n, k, preshuffle_b, out_dtype, plan, monkeypatch)


def test_flydsl_gemm_a8w8_blockscale_reuses_launcher_across_m():
    # M is a runtime argument: one (N, K, layout, dtype, plan) launcher serves
    # every M of its plan.
    for m in (256, 257, 1):
        run_and_check(m, 576, 512, False, BF16)


# (N, K, preshuffle_b, out dtype, M in call order) on the cached launchers. The M
# values go up and down across 1, 2, 4, 16/17, 32-128, 300, 512/513, 2000-2305 and
# 4000-4616 rows, and at N=7168 K=256 past 256 full tiles.
REUSE = [
    (520, 7168, False, FP16, (16, 2000, 100, 300, 48, 4000, 1)),
    (2048, 512, True, BF16, (1, 300, 3, 17, 2000, 16, 2, 100)),
    (512, 512, False, BF16, (1, 17, 513, 300, 16, 512)),
    (3392, 6144, True, BF16, (4616, 1, 2305, 4, 4616)),
    (7168, 256, False, BF16, (2305, 1, 2048, 32768, 16, 2305)),
]


@pytest.mark.parametrize("n,k,preshuffle_b,out_dtype,ms", REUSE)
def test_flydsl_gemm_a8w8_blockscale_reuses_launcher_across_variants(
    n, k, preshuffle_b, out_dtype, ms
):
    for m in ms:
        run_and_check(m, n, k, preshuffle_b, out_dtype)


@pytest.mark.parametrize("m", [4096, 4608])
@pytest.mark.parametrize("preshuffle_b", [False, True])
def test_flydsl_gemm_a8w8_blockscale_k256_repeated(preshuffle_b, m):
    # An intermittent race shows only over many launches of a grid that fills the
    # GPU (256 work-groups at M=4096; 288 tiles at M=4608, more than the CUs), and
    # most often in a launch that follows an idle GPU. The kernel is deterministic:
    # every launch must match the first.
    n, k = 4096, 256
    x, wq, xs, w_scale, ref = prepare(m, n, k, preshuffle_b)
    name = kernelInstance(preshuffle_b).name
    first = torch.full((m, n), float("nan"), dtype=BF16, device="cuda")
    run_gemm_a8w8_blockscale(x, wq, xs, w_scale, first, name, preshuffle_b)
    torch.testing.assert_close(
        first.float(), ref, rtol=RTOL[BF16], atol=1e-3 * ref.abs().max().item()
    )
    out, differ = torch.empty_like(first), 0
    for i in range(400):
        if i % 50 == 0:
            torch.cuda.synchronize()
            time.sleep(0.5)
        out.fill_(float("nan"))
        run_gemm_a8w8_blockscale(x, wq, xs, w_scale, out, name, preshuffle_b)
        differ += (out.view(torch.int16) != first.view(torch.int16)).any()
    assert int(differ) == 0, f"{int(differ)} of 400 launches differ from the first"


@pytest.mark.parametrize("cu_num", [128, 192])
def test_flydsl_gemm_a8w8_blockscale_rejects_unvalidated_cu_count(cu_num):
    ki = kernelInstance(False)
    assert kernel_fits_shape(ki, 256, 512, 256, "gfx950", VALIDATED_CU_NUM)
    assert not kernel_fits_shape(ki, 256, 512, 256, "gfx950", cu_num)


# (N, K) -> {M: (tile_m, tile_n, live_rows) or plan} at the MiMo shapes and
# the planner's edges: live rows up to M = 128 (narrow from M = 65), short
# tiles while their grid fits one round of the CUs, then narrow tiles while
# 256x256 tiles fill at most half the CUs; past that, a mixed grid when the
# last round of full tiles is partial and fits one round of 256x128 tiles.
_MS = (1, 16, 17, 32, 33, 64, 65, 128, 129, 256, 512, 1024, 2048, 4096, 20464)
_PLAN_TABLE = {
    (3392, 6144): (
        *[(256, 256, 32)] * 4,
        *[(256, 256, 64)] * 2,
        *[(256, 128, 128)] * 2,
        (32, 128, 32),
        (32, 128, 32),
        (64, 128, 64),
        (128, 128, 128),
        (256, 128, 256),
        (256, 256, 256),
        Plan(mixed=(73, 80)),
    ),
    (32768, 6144): (
        *[(256, 256, 32)] * 4,
        *[(256, 256, 64)] * 2,
        *[(256, 128, 128)] * 2,
        (256, 128, 256),
        (256, 128, 256),
        *[(256, 256, 256)] * 5,
    ),
    (6144, 16384): (
        *[(256, 256, 32)] * 4,
        *[(256, 256, 64)] * 2,
        *[(256, 128, 128)] * 2,
        (32, 128, 32),
        (64, 128, 64),
        (128, 128, 128),
        (256, 128, 256),
        *[(256, 256, 256)] * 3,
    ),
}
# (M, N, K, preshuffle_b) -> plan
PLANS = [
    ((m, n, k, ps), plan if isinstance(plan, Plan) else Plan(*plan))
    for (n, k), plans in _PLAN_TABLE.items()
    for m, plan in zip(_MS, plans, strict=True)
    for ps in (False, True)
] + [
    ((131072, 128, 1024, False), FULL),  # N <= 128 is never narrow
    ((64, 128, 1024, True), live(64)),
    ((19104, 3392, 6144, True), Plan(mixed=(73, 75))),
    ((16384, 3392, 6144, False), FULL),  # the narrow part would exceed one round
    ((20464, 3392, 2048, False), FULL),  # K < 4096
]


@pytest.mark.parametrize("shape,plan", PLANS)
def test_flydsl_gemm_a8w8_blockscale_plan(shape, plan):
    assert plan_gemm(*shape) == plan


# Every M up to 1024 and the larger M the 63-shape and MiMo sets use.
PLAN_MS = (*range(1, 1025), 2048, 4096, 8192, 16384, 19104, 20464, 32768)
# (N, K) of the resource test: the full and half-N bodies of N=3392's tail with
# both ScaleA layouts (K=256, K=512), N <= 128 with and without the rotated K
# walk (K=256, K=1024), and every plan of the MiMo QKV shape (mixed grids
# included).
RESOURCE_NK = ((3392, 256), (3392, 512), (128, 256), (128, 1024), (3392, 6144))


def plan_ms(n, k, preshuffle_b):
    """The smallest M of every plan the planner picks over PLAN_MS."""
    first = {}
    for m in PLAN_MS:
        first.setdefault(plan_gemm(m, n, k, preshuffle_b), m)
    return sorted(first.values())


# Compiles each (N, K, layout, dtype, plan) with the GPUs hidden and dumps its
# final ISA. argv: dump root, then N:K:preshuffle_b:M,M,... per (N, K, layout).
_DUMP_SCRIPT = textwrap.dedent("""
    import os, sys, torch
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.gemm_a8w8_blockscale import _compile_gemm
    from aiter.ops.flydsl.gemm_tune.flydsl_gemm_a8w8_blockscale_common import (
        kernelInstance,
    )
    from aiter.ops.flydsl.kernels.blockscale_8wave.plan import plan_gemm

    root = sys.argv[1]
    for spec in sys.argv[2:]:
        n, k, ps, ms = spec.split(":")
        n, k, ps = int(n), int(k), ps == "1"
        for m in map(int, ms.split(",")):
            plan = plan_gemm(m, n, k, ps)
            for dt in (torch.bfloat16, torch.float16):
                os.environ["FLYDSL_DUMP_DIR"] = os.path.join(
                    root, f"n{n}_k{k}_ps{ps}_{dt}_m{m}"
                )
                launch = _compile_gemm(n, k, kernelInstance(ps).name, 0, dt, plan)
                out_type = fx.BFloat16 if dt == torch.bfloat16 else fx.Float16
                launch(
                    flyc.from_c_void_p(fx.Uint8, 0),
                    flyc.from_c_void_p(fx.Uint8, 0),
                    flyc.from_c_void_p(out_type, 0),
                    flyc.from_c_void_p(fx.Float32, 0),
                    flyc.from_c_void_p(fx.Float32, 0),
                    m,
                    fx.Stream(None),
                )
    """)


def test_flydsl_gemm_a8w8_blockscale_resources(tmp_path):
    specs = {(n, k, ps): plan_ms(n, k, ps) for n, k in RESOURCE_NK for ps in (0, 1)}
    env = dict(
        os.environ,
        FLYDSL_GPU_ARCH="gfx950",
        FLYDSL_RUNTIME_ENABLE_CACHE="0",
        FLYDSL_DEBUG_DUMP_ASM="1",
        COMPILE_ONLY="1",
        HIP_VISIBLE_DEVICES="99",
        CUDA_VISIBLE_DEVICES="99",
        ROCR_VISIBLE_DEVICES="99",
    )
    subprocess.run(
        [sys.executable, "-c", _DUMP_SCRIPT, str(tmp_path)]
        + [
            f"{n}:{k}:{ps}:{','.join(map(str, ms))}" for (n, k, ps), ms in specs.items()
        ],
        env=env,
        check=True,
    )
    configs = sorted(p for p in tmp_path.iterdir() if p.is_dir())
    assert len(configs) == 2 * sum(map(len, specs.values()))
    for config in configs:
        (isa,) = config.rglob("*final_isa.s")
        meta = {
            key: int(value)
            for key, value in re.findall(
                r"^\s+\.(\w+):\s+(\d+)$", isa.read_text(), re.MULTILINE
            )
        }
        # An 8-wave workgroup puts two waves on each SIMD, leaving each wave at
        # most 256 of the SIMD's 512 VGPRs.
        assert meta["vgpr_count"] <= 256, (config.name, meta)
        assert meta["private_segment_fixed_size"] == 0, (config.name, meta)
        assert meta["vgpr_spill_count"] == 0, (config.name, meta)
        assert meta["sgpr_spill_count"] == 0, (config.name, meta)
        assert meta["group_segment_fixed_size"] <= 160 * 1024, (config.name, meta)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
