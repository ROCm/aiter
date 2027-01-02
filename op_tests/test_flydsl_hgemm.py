# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Correctness + perf for arch-dispatched FlyDSL A16W16 HGEMM.

The model path (``tuned_gemm.flydsl_gemm``) is BF16 x BF16:

    a    : [M, K]  contiguous
    w    : [N, K]  contiguous
    out  : [M, N]  preallocated
    y    = flydsl_hgemm(a, w, out=out, ...)   # kernel sees w.t() as NT

Run:
    python op_tests/test_flydsl_hgemm.py
    python op_tests/test_flydsl_hgemm.py -s 128,4096,4096
    python op_tests/test_flydsl_hgemm.py -s 32,384,7168
"""

import argparse
import contextlib
import functools
import itertools
from unittest.mock import patch

import pandas as pd
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.ops.flydsl import flydsl_hgemm
from aiter.ops.flydsl.gemm_a16w16_band import band_stream_config
from aiter.ops.flydsl.gemm_kernels import (
    SMALL_M_POLICIES,
    _packed_aligned,
    flydsl_hgemm_kernel_name,
    flydsl_hgemm_policy_runs_on,
    get_flydsl_hgemm_kernel_params,
    small_m_hgemm_kwargs,
)
from aiter.ops.flydsl.kernels.gemm_a16w16_gfx950 import (
    GEMM_A16W16_DTYPE_BF16,
    split_k_workspace_supported,
)
from aiter.ops.flydsl.kernels.gemm_a16w16_small_m import SMALL_M_ARCHS
from aiter.ops.shuffle import shuffle_weight
from aiter.test_common import (
    benchmark,
    checkAllclose,
    run_perftest,
)

# The public wrapper selects the architecture; unsupported cards skip in main.
SUPPORTED_GFX = ["gfx950", "gfx1250"]
SEED = 0

# (m, n, k, block_m, block_n, block_k, stages, split_k, m_waves, n_waves, k_waves,
#  group_m, hti)
_TUNED = [
    # Group-M below, at, and above the 256-workgroup XCD remap threshold.
    (384, 1152, 1024, 128, 128, 64, 2, 1, 2, 4, 1, 8, False),
    (2048, 2048, 1024, 128, 128, 64, 2, 1, 2, 4, 1, 8, False),
    (2176, 2176, 1024, 128, 128, 64, 2, 1, 2, 4, 1, 8, False),
    (8, 4096, 4096, 16, 16, 256, 4, 1, 1, 1, 2, 4, False),
    (16, 4096, 4096, 16, 16, 256, 4, 1, 1, 1, 2, 4, False),
    (32, 4096, 4096, 16, 32, 256, 4, 1, 1, 2, 2, 4, False),
    (64, 4096, 4096, 32, 32, 128, 6, 1, 2, 2, 1, 4, False),
    (128, 4096, 4096, 32, 64, 128, 4, 1, 1, 4, 1, 0, False),
    (256, 4096, 4096, 64, 64, 128, 4, 1, 4, 2, 1, 0, False),
    (512, 4096, 4096, 64, 128, 64, 5, 1, 2, 4, 1, 4, False),
    (1024, 4096, 4096, 128, 128, 64, 4, 1, 2, 4, 1, 4, False),
    (2048, 4096, 4096, 256, 128, 64, 3, 1, 4, 2, 2, 0, False),
    (1024, 1024, 1024, 64, 64, 64, 4, 1, 1, 4, 1, 4, False),
    (2048, 2048, 2048, 128, 128, 64, 4, 1, 2, 4, 1, 0, False),
    (4096, 4096, 4096, 256, 256, 64, 2, 1, 2, 4, 1, 4, True),
    (4096, 4096, 8192, 256, 256, 64, 2, 1, 2, 4, 1, 4, True),
    (8192, 8192, 8192, 256, 256, 64, 2, 1, 2, 4, 1, 4, True),
    # C crosses the signed 32-bit element-offset boundary in both policies.
    (31777, 67584, 512, 128, 128, 64, 2, 1, 2, 2, 1, 4, False),
    (31777, 67584, 512, 256, 256, 64, 2, 1, 2, 4, 1, 4, True),
    (8, 7168, 2048, 16, 16, 64, 8, 1, 1, 1, 1, 4, False),
    (32, 384, 7168, 16, 16, 256, 4, 1, 1, 1, 2, 0, False),
    (32, 14336, 4096, 32, 64, 128, 5, 1, 2, 2, 1, 4, False),
    (16, 28672, 4096, 16, 64, 256, 2, 1, 1, 2, 2, 4, False),
    (4096, 256, 4096, 64, 64, 128, 4, 1, 4, 2, 1, 4, False),
    (1, 5120, 2880, 16, 64, 64, 7, 3, 1, 2, 1, 0, False),
    (2, 5120, 2880, 16, 64, 64, 7, 3, 1, 2, 1, 0, False),
    (4, 5120, 2880, 16, 64, 64, 7, 3, 1, 2, 1, 0, False),
    (8, 5120, 2880, 16, 64, 64, 8, 3, 1, 2, 1, 0, False),
    (16, 5120, 2880, 16, 64, 64, 8, 3, 1, 2, 1, 0, False),
    (32, 5120, 2880, 16, 32, 64, 8, 1, 1, 2, 1, 0, False),
    (48, 5120, 2880, 16, 64, 64, 8, 1, 1, 2, 1, 0, False),
    (32, 384, 7168, 32, 32, 64, 8, 8, 2, 1, 1, 0, False),
    (32, 384, 16384, 32, 32, 64, 8, 8, 1, 2, 1, 0, False),
    (800, 384, 7168, 64, 96, 64, 4, 4, 2, 2, 1, 0, False),
    (32, 7168, 2048, 32, 32, 64, 8, 1, 2, 1, 1, 0, False),
    (32, 2880, 2048, 32, 32, 64, 8, 2, 1, 2, 1, 0, False),
    (1798, 6288, 7168, 256, 256, 64, 2, 1, 2, 4, 1, 0, True),
    (576, 20480, 7168, 192, 256, 64, 2, 1, 4, 4, 1, 0, False),
    (4032, 2880, 7168, 192, 256, 64, 2, 1, 4, 4, 1, 0, False),
    (2079, 6288, 7168, 224, 256, 64, 2, 1, 2, 4, 1, 0, False),
    (543, 6288, 7168, 128, 128, 64, 3, 1, 2, 2, 2, 1, False),
    (635, 6288, 7168, 128, 128, 64, 3, 1, 4, 4, 1, 1, False),
    (640, 6288, 7168, 128, 128, 64, 3, 1, 4, 4, 1, 1, False),
    (4033, 2880, 7168, 256, 192, 64, 2, 1, 4, 4, 1, 0, False),
    (3079, 8448, 7168, 288, 192, 64, 2, 1, 2, 4, 1, 0, False),
    (4609, 3584, 7168, 320, 224, 64, 2, 1, 4, 2, 1, 2, False),
    (5758, 2880, 7168, 320, 224, 64, 2, 1, 4, 2, 1, 16, False),
    (5762, 2880, 7168, 224, 320, 64, 2, 1, 2, 4, 1, 8, False),
    (1025, 8448, 7168, 224, 192, 64, 3, 1, 2, 6, 1, 0, False),
    (2686, 2880, 7168, 160, 192, 64, 3, 1, 2, 4, 1, 16, False),
    (2689, 3072, 512, 192, 192, 64, 3, 1, 3, 4, 1, 0, False),
    (5381, 3072, 512, 320, 224, 64, 2, 1, 4, 2, 1, 4, False),
    # Split-K tuner tiles. The second and third cases have partial DMA rounds.
    (279, 7168, 35840, 320, 192, 64, 2, 5, 4, 2, 1, 0, False),
    (312, 6288, 7168, 320, 192, 64, 2, 7, 4, 4, 1, 0, False),
    (386, 6288, 7168, 400, 128, 64, 2, 4, 5, 2, 1, 0, False),
    (322, 6288, 7168, 384, 192, 64, 2, 7, 8, 1, 1, 0, False),
    # Additional workspace reduction cases.
    (670, 3584, 7168, 256, 256, 64, 2, 4, 2, 4, 1, 0, True),
    (320, 6288, 7168, 320, 192, 64, 2, 7, 4, 4, 1, 0, False),
    (384, 6288, 7168, 384, 192, 64, 2, 7, 8, 1, 1, 0, False),
    (264, 8448, 7168, 320, 192, 64, 2, 4, 4, 4, 1, 0, False),
    (248, 8448, 7168, 256, 256, 64, 2, 7, 4, 2, 1, 0, False),
    (255, 8448, 7168, 256, 256, 64, 2, 7, 2, 4, 1, 0, False),
    (256, 8448, 7168, 256, 256, 64, 2, 7, 4, 2, 1, 0, False),
    (706, 2880, 7168, 256, 256, 64, 2, 7, 4, 2, 1, 0, False),
    (1152, 2112, 7168, 320, 192, 64, 2, 4, 4, 4, 1, 0, False),
    (522, 8448, 7168, 320, 192, 64, 2, 2, 4, 4, 1, 0, False),
    (1024, 3584, 7168, 256, 256, 64, 2, 4, 2, 4, 1, 16, True),
    (640, 2272, 7168, 384, 128, 64, 2, 7, 2, 4, 1, 2, True),
    (704, 6284, 7168, 384, 160, 64, 2, 3, 4, 2, 1, 0, False),
    (544, 6284, 7168, 192, 320, 64, 2, 4, 2, 4, 1, 1, False),
    (192, 6016, 7168, 192, 128, 64, 3, 5, 4, 2, 1, 0, False),
]
_CONCURRENT_COPY_MNK = [(8192, 8192, 128)]
# (block_m, block_n, m_waves, n_waves)
_CONCURRENT_COPY_TILES = [(256, 256, 2, 4)]
# Small 2x2 tile: a wave has few instructions between its LDS reads and the next
# barrier. Then a tile where one C store pass has fewer rows than one M step.
_CONCURRENT_COPY_SMALL_MNK = [(995, 3584, 7168)]
_CONCURRENT_COPY_SMALL_TILES = [(64, 64, 2, 2), (64, 256, 2, 2)]
# GLM-5.3 / K3.1 Pro indexer wq_b: N = 32 heads * 128, K = q_lora_rank.
_PRESHUFFLE_MNK = [(m, 4096, k) for m in (6, 32, 512) for k in (1536, 2048)] + [
    (33, 80, 1536),
    (513, 4112, 2048),
]

# Skinny ("sk") policy: one workgroup per block_n columns with the full K, which
# k_waves waves split; no split_k, M/N waves or group_m.
# (m, n, k, block_m, block_n, block_k, stages, k_waves)
_SKINNY = [
    # GLM-5.2 o_proj decode (N=6144, K=2048): each block_m tier the tuned rows use,
    # at its top and with m well below it (rows >= m are masked, not computed)
    (1, 6144, 2048, 8, 24, 64, 4, 4),
    (8, 6144, 2048, 8, 24, 64, 4, 4),
    (9, 6144, 2048, 16, 24, 64, 4, 4),
    (16, 6144, 2048, 16, 24, 64, 4, 4),
    (18, 6144, 2048, 24, 24, 64, 3, 4),
    (24, 6144, 2048, 24, 24, 64, 3, 4),
    (17, 6144, 2048, 32, 24, 64, 3, 4),
    (32, 6144, 2048, 32, 24, 64, 3, 4),
    # GLM-5.2 qkv_a_proj decode (N=2624, K=6144): the tuned rows, including the
    # M that reach a row through padding (3 -> 4, 7 -> 8)
    (1, 2624, 6144, 4, 16, 128, 3, 4),
    (3, 2624, 6144, 4, 16, 128, 4, 4),
    (6, 2624, 6144, 8, 16, 128, 3, 8),
    (7, 2624, 6144, 8, 16, 128, 2, 4),
    # 171 slabs: not a multiple of the 8 XCDs, so the linear slab mapping runs
    (5, 4104, 2048, 8, 24, 64, 4, 4),
    # other slab widths, deeper K, two waves
    (16, 4096, 7168, 16, 32, 64, 4, 4),
    (32, 7168, 4096, 32, 16, 64, 3, 4),
    (3, 2048, 8192, 8, 32, 128, 2, 2),
]


def _policy(hti):
    return "hti" if hti else "ft"


def _unpack(row):
    (
        m,
        n,
        k,
        block_m,
        block_n,
        block_k,
        stages,
        split_k,
        m_waves,
        n_waves,
        k_waves,
        group_m,
        hti,
    ) = row
    tile = {
        "block_m": block_m,
        "block_n": block_n,
        "block_k": block_k,
        "stages": stages,
        "split_k": split_k,
        "m_waves": m_waves,
        "n_waves": n_waves,
        "k_waves": k_waves,
        "group_m": group_m,
        "use_half_tile_interleaved": hti,
    }
    return m, n, k, _policy(hti), split_k, tile


def _unpack_skinny(row):
    m, n, k, block_m, block_n, block_k, stages, k_waves = row
    tile = {
        "block_m": block_m,
        "block_n": block_n,
        "block_k": block_k,
        "stages": stages,
        "split_k": 1,
        "m_waves": 1,
        "n_waves": 1,
        "k_waves": k_waves,
        "group_m": 0,
        "use_half_tile_interleaved": False,
    }
    return m, n, k, "sk", 1, tile


def _all_rows():
    return [_unpack(row) for row in _TUNED] + [_unpack_skinny(row) for row in _SKINNY]


def _default_mnk():
    seen = []
    got = set()
    for m, n, k, *_rest in _all_rows():
        key = (m, n, k)
        if key not in got:
            got.add(key)
            seen.append(key)
    return seen


def _tile_for(m, n, k, policy, split_k):
    for rm, rn, rk, rpolicy, rsplit_k, tile in _all_rows():
        if (rm, rn, rk, rpolicy, rsplit_k) == (m, n, k, policy, split_k):
            return tile
    return None


def run_torch(a, w, dtype):
    # Reference only: fp32 math, cast back. Not timed, not in the table.
    return torch.mm(a.to(dtypes.fp32), w.t().to(dtypes.fp32)).to(dtype)


@benchmark()
def test_hgemm_preshuffle(m, n, k, dtype):
    """One AITER weight layout for a native BF16 GEMM and a Mono indexer."""
    torch.manual_seed(SEED)
    a = torch.randn(m, k, dtype=dtype, device="cuda") * 0.1
    raw = torch.randn(n, k, dtype=dtype, device=a.device) * 0.1
    weight = shuffle_weight(raw)
    out = torch.full((m, n), float("nan"), dtype=dtype, device=a.device)
    config = {
        "block_m": (8 if m <= 8 else 32) if m <= 32 else 128,
        "block_n": 16 if m <= 32 else 128,
        "block_k": 64,
        "stages": 3 if m <= 32 else 2,
        "m_waves": 1 if m <= 32 else 2,
        "n_waves": 1 if m <= 32 else 2,
        "k_waves": 4 if m <= 32 else 1,
        "policy": "sk" if m <= 32 else "ft",
    }

    def eager():
        return flydsl_hgemm(a, weight, out=out, bpreshuffle=True, **config)

    eager()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        eager()
    a.mul_(0.75)
    out.fill_(float("nan"))
    ref = run_torch(a, raw, dtype)

    def replay():
        graph.replay()
        return out

    ret = {"gfx": get_gfx_runtime()}
    flops = 2 * m * n * k
    nbytes = (m * k + n * k + m * n) * 2
    for name, fn in {"preshuffle_graph": replay, "preshuffle": eager}.items():
        actual, us = run_perftest(fn)
        assert actual.data_ptr() == out.data_ptr()
        err = checkAllclose(ref.float(), actual.float(), atol=0.003, rtol=0.02)
        assert err == 0
        ret.update(
            {
                f"{name} us": us,
                f"{name} TFLOPS": flops / us / 1e6,
                f"{name} TB/s": nbytes / us / 1e6,
                f"{name} err": err,
            }
        )
    return ret


def check_preshuffle_compiled_dispatch():
    """A strided 3D input must not send shuffled bytes through F.linear."""
    from aiter import tuned_gemm as tg

    a = torch.randn(2, 3, 1536, dtype=dtypes.bf16, device="cuda").transpose(0, 1)
    raw = torch.randn(4096, 1536, dtype=a.dtype, device=a.device) * 0.02
    weight = torch.nn.Parameter(shuffle_weight(raw), requires_grad=False)
    weight.is_shuffled = True
    out = torch.empty(3, 2, 4096, dtype=a.dtype, device=a.device)
    config = {
        "block_m": 8,
        "block_n": 16,
        "block_k": 64,
        "stages": 3,
        "split_k": 1,
        "m_waves": 1,
        "n_waves": 1,
        "k_waves": 4,
        "group_m": 0,
        "policy": "sk",
    }
    name = flydsl_hgemm_kernel_name(
        dtype=a.dtype,
        out_dtype=a.dtype,
        config=config,
        has_bias=False,
        target_gfx="gfx950",
    )

    def lookup(**kwargs):
        assert kwargs["bpreshuffle"]
        return {"libtype": "flydsl", "solidx": 0, "kernelName": name}

    compiled = torch.compile(lambda x, w, y: tg.tgemm.mm(x, w, out=y), fullgraph=True)
    with patch.object(tg, "get_GEMM_A16W16_config", lookup):
        compiled(a, weight, out)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            compiled(a, weight, out)
        a.neg_()
        out.fill_(float("nan"))
        graph.replay()
        ref = torch.nn.functional.linear(a.float(), raw.float())
        assert checkAllclose(ref, out.float(), rtol=0.02, atol=0.003) == 0
    for override in ({"policy": "ht"}, {"split_k": 2}, {"k_waves": 2}):
        try:
            flydsl_hgemm(
                a.reshape(6, 1536),
                weight,
                bpreshuffle=True,
                **({"policy": "ft"} | override),
            )
        except ValueError:
            continue
        raise AssertionError(
            f"preshuffle accepted unsupported configuration: {override}"
        )


def _atol_rtol(k, split_k, k_waves, dtype):
    k_scale = (k / 8192) ** 0.5 * split_k * k_waves
    if dtype is dtypes.bf16:
        return 2e-1 * k_scale, 2e-1
    return 5e-2 * k_scale, 5e-2


# The small-M kernels do not split K: they sum in FP32 and round once, as the references below do, so they may
# differ from the reference by one BF16 rounding (below 0.4 %). Their bound is that, not the split-K one.
SMALL_M_ATOL, SMALL_M_RTOL = 1e-2, 1e-2


# Small-M policies (smw: one wave per column group, smbm: a 4x4x4 MFMA block), compiled for an exact M = 1..5. The
# kernels run on a compact set of synthetic cases that covers every kernel path (K and N tails, smw stages 2 and a
# 4-column tile, smbm with A in LDS and persistent over N) with each operand variant; the shipped rows are
# checked for their names and the dispatcher's choice without compiling them (--small-m-rows runs them too).
def _small_m_rows():
    import csv
    import glob
    import os

    configs = os.path.join(os.path.dirname(aiter.__file__), "configs")
    rows = []
    for path in sorted(
        glob.glob(os.path.join(configs, "**", "*bf16_tuned_gemm.csv"), recursive=True)
    ):
        with open(path) as f:
            for r in csv.DictReader(f):
                params = (
                    get_flydsl_hgemm_kernel_params(r["kernelName"])
                    if r["libtype"] == "flydsl"
                    else None
                )
                if (
                    params is not None
                    and params["policy"] in SMALL_M_POLICIES
                    and r["gfx"] == get_gfx_runtime()
                    and int(r["cu_num"]) == get_cu_num()
                ):
                    rows.append(
                        (int(r["M"]), int(r["N"]), int(r["K"]), r["kernelName"])
                    )
    return rows


def _small_m_cases():
    """(M, N, K, kernel name) of the synthetic small-M cases of this arch."""
    gfx950 = get_gfx_runtime() == "gfx950"
    smbm_stages = 2 if gfx950 else 1
    common = {
        "split_k": 1,
        "m_waves": 1,
        "k_stagger": 0,
        "use_half_tile_interleaved": False,
    }
    smw = {**common, "policy": "smw", "n_waves": 1, "k_waves": 1, "group_m": 0}
    smbm = {
        **common,
        "policy": "smbm",
        "block_m": 4,
        "stages": smbm_stages,
        "group_m": 1,
    }
    cases = [
        # one row, K a multiple of the K tile
        (1, 512, 1024, dict(smw, block_m=1, block_n=1, block_k=8, stages=0)),
        # a 2x2 register tile per wave, a K tail, non-temporal B
        (4, 512, 1000, dict(smw, block_m=2, block_n=2, block_k=8, stages=0)),
        # gfx950: two K tiles in flight; gfx942: a 4-column tile with 4-element K vectors
        (
            (3, 512, 1024, dict(smw, block_m=3, block_n=1, block_k=8, stages=2))
            if gfx950
            else (2, 512, 1024, dict(smw, block_m=2, block_n=4, block_k=4, stages=0))
        ),
        # A read directly
        (2, 512, 1024, dict(smbm, block_n=1, block_k=8, n_waves=8, k_waves=2)),
        # A in LDS, K and N tails (N is not a multiple of the 16 columns of a workgroup); K = 1002 leaves two
        # elements per row past the last 8-element vector, so A's scalar tail is staged into LDS too
        (5, 520, 1002, dict(smbm, block_n=2, block_k=4, n_waves=8, k_waves=1)),
        # persistent over N: twice the workgroups of the CUs, so two turns
        (
            4,
            8 * get_cu_num(),
            512,
            dict(smbm, block_n=1, block_k=8, n_waves=4, k_waves=2),
        ),
    ]
    extra = [
        {"waves_per_eu": 4},
        {"waves_per_eu": 2, "b_non_temporal": True},
        {"waves_per_eu": 2},
        {"waves_per_eu": 2},
        {"waves_per_eu": 0, "a_lds": True},
        {"waves_per_eu": 0, "a_lds": True, "persistent_n": True},
    ]
    return [
        (
            m,
            n,
            k,
            flydsl_hgemm_kernel_name(
                dtype=dtypes.bf16,
                out_dtype=dtypes.bf16,
                config={**config, **more},
                has_bias=False,
            ),
        )
        for (m, n, k, config), more in zip(cases, extra)
    ]


def _small_m_call(name, a, w, config_overrides=None, **kwargs):
    params = get_flydsl_hgemm_kernel_params(name)
    assert params is not None, f"{name}: not a kernel name the parser reads"
    params = {**params, **(config_overrides or {})}
    fields = (
        "block_m",
        "block_n",
        "block_k",
        "stages",
        "split_k",
        "m_waves",
        "n_waves",
        "k_waves",
        "group_m",
        "k_stagger",
        "b_non_temporal",
    )
    return flydsl_hgemm(
        a,
        w,
        policy=params["policy"],
        **{key: params[key] for key in fields},
        **small_m_hgemm_kwargs(params),
        **kwargs,
    )


@benchmark()
def test_hgemm_small_m(m, n, k, name):
    """One small-M kernel with a packed A, with bias, with a column slice of a wider A, and with both."""
    params = get_flydsl_hgemm_kernel_params(name)
    assert (
        flydsl_hgemm_kernel_name(
            dtype=dtypes.bf16, out_dtype=dtypes.bf16, config=params, has_bias=False
        )
        == name
    ), f"name round trip of {name}"
    torch.manual_seed(SEED)
    wide = torch.empty((m, k + 128), dtype=dtypes.bf16, device="cuda").uniform_(-1, 1)
    w = torch.empty((n, k), dtype=dtypes.bf16, device="cuda").uniform_(-1, 1)
    # Large next to A @ W.T (about sqrt(K)), so a dropped or misplaced bias falls far outside the tolerance.
    bias = torch.empty((n,), dtype=dtypes.bf16, device="cuda").uniform_(-1000, 1000)
    atol, rtol = SMALL_M_ATOL, SMALL_M_RTOL
    us = None
    for what, a, b in (
        ("packed A", wide[:, :k].contiguous(), None),
        ("bias", wide[:, :k].contiguous(), bias),
        ("column-slice A", wide[:, 64 : 64 + k], None),
        ("bias + column-slice A", wide[:, 64 : 64 + k], bias),
    ):
        # the kernels add the bias to the FP32 sum and round once, so the reference does too
        ref = torch.mm(a.float(), w.float().t())
        if b is not None:
            ref = ref + b.float()
        ref = ref.to(dtypes.bf16).float()
        out = torch.randn((m, n), dtype=dtypes.bf16, device="cuda")  # dirty
        if us is None:
            y, us = run_perftest(
                lambda a=a, out=out: _small_m_call(name, a, w, out=out)
            )
        else:
            y = _small_m_call(name, a, w, out=out, bias=b)
        err = checkAllclose(
            ref,
            y.float(),
            rtol=rtol,
            atol=atol,
            msg=f"small-M {params['policy']} {what}",
        )
        assert err == 0, f"{name} with {what}: {err:.2%} of elements outside tolerance"
    return {
        "policy": params["policy"],
        "us": us,
        "TB/s": (m * k + n * k + m * n) * 2 / us / 1e6,
    }


def _shipped_small_m_rows_or_skip(check):
    """The shipped small-M rows of this GPU; when it has none (another arch or CU count), the checks built on them
    say they are skipped instead of passing without checking anything."""
    rows = _small_m_rows()
    if not rows:
        aiter.logger.warning(
            "%s skipped: no shipped small-M row for %s with %d CUs",
            check,
            get_gfx_runtime(),
            get_cu_num(),
        )
    return rows


def check_small_m_shipped_rows():
    """Every shipped small-M row of this arch: its name parses and round-trips, and the dispatcher picks it for its
    exact M. Its kernel is not compiled here."""
    from aiter.tuned_gemm import get_GEMM_A16W16_tuned_config

    rows = _shipped_small_m_rows_or_skip("small-M shipped rows")
    for m, n, k, name in rows:
        params = get_flydsl_hgemm_kernel_params(name)
        assert (
            flydsl_hgemm_kernel_name(
                dtype=dtypes.bf16, out_dtype=dtypes.bf16, config=params, has_bias=False
            )
            == name
        ), f"name round trip of {name}"
        cfg = get_GEMM_A16W16_tuned_config(m, n, k, False, dtypes.bf16, dtypes.bf16)
        assert (
            cfg is not None and cfg.get("kernelName") == name
        ), f"dispatcher did not pick {name}: {cfg}"
    aiter.logger.info("small-M: %d shipped rows parse and are dispatched", len(rows))


def check_small_m_config_validation():
    """Malformed small-M configs get a reason, not an exception or a pass: smw block_m 0 (it divides M), a missing
    field (not read as a valid zero), and a bool where a size goes or an int where a flag goes.
    """
    from aiter.ops.flydsl.kernels.gemm_a16w16_small_m import (
        small_m_config_error,
        small_m_name_error,
    )

    arch = get_gfx_runtime()
    for m, n, k, name in _small_m_cases():
        config = get_flydsl_hgemm_kernel_params(name)
        assert small_m_config_error(m, n, k, arch, config) is None, name
        bad = {"block_m": 0, "block_n": True}
        if config["policy"] == "smbm":
            bad["a_lds"] = int(config["a_lds"])
        for field, value in bad.items():
            error = small_m_config_error(m, n, k, arch, {**config, field: value})
            assert error is not None, f"{name}: {field}={value!r} must be rejected"
        for field in ("stages", "group_m", "waves_per_eu", "block_m"):
            missing = {key: v for key, v in config.items() if key != field}
            assert small_m_name_error(missing, arch) is not None, f"{name}: no {field}"
    aiter.logger.info(
        "small-M configs: zero block_m, missing fields and bool/int mix-ups rejected"
    )


def check_small_m_rejects():
    """The small-M wrapper raises, rather than writing out of bounds, on an output that overlaps an input and on a
    tile that does not divide the shape; another policy raises on a small-M option instead of ignoring it.
    """
    m, n, k, name = _small_m_cases()[0]
    torch.manual_seed(SEED)
    a = torch.empty((m, k), dtype=dtypes.bf16, device="cuda").uniform_(-1, 1)
    w = torch.empty((n, k), dtype=dtypes.bf16, device="cuda").uniform_(-1, 1)
    rejected = []
    # each case names the reason it must be refused for, so a case that is refused for another reason fails
    for what, reason, call in (
        # out is the first row of B
        (
            "out overlapping B",
            "must not overlap",
            lambda: _small_m_call(name, a, w, out=w[0, :n].view(m, n)),
        ),
        (
            "smw tile not dividing N",
            f"block_n=4 must divide N={n - 2}",
            lambda: _small_m_call(name.replace("t1x1x", "t1x4x"), a, w[: n - 2]),
        ),
        # a packed six-row A: an A from expand() has a zero row stride and is refused by the layout check first
        (
            "M above 5",
            "exact M in [1, 5]",
            lambda: _small_m_call(
                name,
                torch.empty((6, k), dtype=dtypes.bf16, device="cuda").uniform_(-1, 1),
                w,
            ),
        ),
        # True == 1 for the launcher cache: the valid block_m=1 call fills it first
        (
            "block_m=True after a valid block_m=1 call",
            "block_m=True is not one of",
            lambda: (
                _small_m_call(name, a, w),
                _small_m_call(name, a, w, config_overrides={"block_m": True}),
            ),
        ),
    ):
        try:
            call()
        except ValueError as e:
            assert reason in str(e), f"{what}: refused for another reason: {e}"
            rejected.append(what)
    assert len(rejected) == 4, f"small-M rejected only: {rejected}"
    aiter.logger.info("small-M rejects: %s", ", ".join(rejected))
    # the small-M options are refused, not ignored, by every other policy; ft does not run on every small-M arch
    # (not on gfx942), where its architecture check raises before the option check
    if not flydsl_hgemm_policy_runs_on("ft", get_gfx_runtime()):
        aiter.logger.warning(
            "small-M option rejection by policy ft skipped: ft does not run on %s",
            get_gfx_runtime(),
        )
        return
    for option in ({"waves_per_eu": 2}, {"a_lds": True}, {"persistent_n": True}):
        try:
            flydsl_hgemm(a, w, policy="ft", **option)
            raise AssertionError(f"policy ft must reject {option}")
        except ValueError:
            pass
    aiter.logger.info("small-M options rejected by policy ft")


def check_small_m_large_b():
    """A, B and C are addressed with 32-bit element offsets: from 2**31 elements of B the wrapper raises, the
    dispatcher's layout check falls back and the catalog offers no small-M config; an A row slice reaching past
    2**31 elements and a C of 2**31 elements or more are refused the same way, and so is N above 2**30 (smbm's column
    coordinates). Below the limit the Kimi-K3 lm_head (N 163840, K 7168, 2.19 GiB, a byte offset above 2**31) runs
    and matches the reference."""
    from aiter.ops.flydsl.gemm_a16w16_policy import get_flydsl_small_m_configs
    from aiter.ops.flydsl.kernels.gemm_a16w16_small_m import (
        SMALL_M_MAX_ELEMENTS,
        SMALL_M_MAX_N,
        small_m_layout_supported,
        small_m_shape_error,
    )

    limit = SMALL_M_MAX_ELEMENTS
    # The limits on shapes alone (no memory needed): A's span with its row stride, C = M x N, and N.
    assert small_m_shape_error(2, 512, 1024, limit - 1024) is not None, "A span 2**31"
    assert small_m_shape_error(2, 512, 1024, limit - 1025) is None, "A span 2**31 - 1"
    assert small_m_shape_error(3, limit // 3 + 1, 2) is not None, "C of 2**31 elements"
    assert small_m_shape_error(1, SMALL_M_MAX_N + 1, 1) is not None, "N above 2**30"
    assert small_m_shape_error(1, SMALL_M_MAX_N, 1) is None, "N = 2**30"
    assert not get_flydsl_small_m_configs(3, limit // 3 + 1, 2)
    # The layout check sees A's row stride: a row slice reaching past 2**31 elements falls back (meta tensors).
    meta = torch.empty(limit, dtype=dtypes.bf16, device="meta")
    w = torch.empty((512, 1024), dtype=dtypes.bf16, device="meta")
    far = meta.as_strided((2, 1024), (limit - 1024, 1))
    assert not small_m_layout_supported(
        far, w
    ), "an A reaching 2**31 elements must fall back"
    assert small_m_layout_supported(meta.as_strided((2, 1024), (limit - 1025, 1)), w)
    m, _, _, name = _small_m_cases()[0]
    torch.manual_seed(SEED)
    k = 1024
    a = torch.empty((m, k), dtype=dtypes.bf16, device="cuda").uniform_(-1, 1)
    big = torch.empty((limit // k, k), dtype=dtypes.bf16, device="cuda")
    assert not small_m_layout_supported(a, big), "a 2**31-element B must fall back"
    try:
        _small_m_call(name, a, big)
        raise AssertionError("a 2**31-element B must be rejected")
    except ValueError:
        pass
    del big
    assert not get_flydsl_small_m_configs(1, limit // k, k)
    n, k = 163840, 7168
    a = torch.empty((m, k), dtype=dtypes.bf16, device="cuda").uniform_(-1, 1)
    w = torch.empty((n, k), dtype=dtypes.bf16, device="cuda").uniform_(-1, 1)
    y = _small_m_call(name, a, w)
    ref = torch.mm(a.float(), w.float().t()).to(dtypes.bf16).float()
    err = checkAllclose(
        ref,
        y.float(),
        rtol=SMALL_M_RTOL,
        atol=SMALL_M_ATOL,
        msg=f"small-M lm_head M={m} N={n} K={k}",
    )
    assert err == 0, f"lm_head shape: {err:.2%} of elements outside tolerance"
    aiter.logger.info(
        "small-M 32-bit limits: A, B, C and N past them rejected; lm_head %d x %d runs",
        n,
        k,
    )


def check_small_m_layout_fallback():
    """A small-M row met with a B its kernels cannot read (strided rows) must fall back, not raise."""
    from aiter.tuned_gemm import tgemm

    rows = _shipped_small_m_rows_or_skip("check_small_m_layout_fallback")
    if not rows:
        return
    m, n, k, _ = rows[0]
    torch.manual_seed(SEED)
    a = torch.empty((m, k), dtype=dtypes.bf16, device="cuda").uniform_(-1, 1)
    w = torch.empty((n, k + 64), dtype=dtypes.bf16, device="cuda").uniform_(-1, 1)[
        :, :k
    ]
    atol, rtol = SMALL_M_ATOL, SMALL_M_RTOL
    err = checkAllclose(
        run_torch(a, w, dtypes.bf16).float(),
        tgemm.mm(a, w).float(),
        rtol=rtol,
        atol=atol,
        msg="small-M row, strided B: fallback",
    )
    assert (
        err == 0
    ), f"strided B on the small-M row of {(m, n, k)}: {err:.2%} outside tolerance"


def check_small_m_batched_out():
    """A contiguous batched out= ([1, M, N] for a [1, M, K] A) keeps its small-M row: the layout check sees the [M, N]
    view the kernel writes, not the 3D tensor."""
    from aiter.ops.flydsl import gemm_kernels
    from aiter.tuned_gemm import gemm_a16w16_out

    rows = _shipped_small_m_rows_or_skip("check_small_m_batched_out")
    if not rows:
        return
    m, n, k, _ = rows[0]
    torch.manual_seed(SEED)
    a = torch.empty((1, m, k), dtype=dtypes.bf16, device="cuda").uniform_(-1, 1)
    w = torch.empty((n, k), dtype=dtypes.bf16, device="cuda").uniform_(-1, 1)
    out = torch.empty((1, m, n), dtype=dtypes.bf16, device="cuda")
    policies = []
    hgemm = gemm_kernels.flydsl_hgemm

    def spy(*args, **kwargs):
        policies.append(kwargs.get("policy"))
        return hgemm(*args, **kwargs)

    gemm_kernels.flydsl_hgemm = spy
    try:
        gemm_a16w16_out(a, w, out)
    finally:
        gemm_kernels.flydsl_hgemm = hgemm
    assert (
        policies and policies[0] in SMALL_M_POLICIES
    ), f"batched out= on the small-M row of {(m, n, k)} left it: {policies}"
    err = checkAllclose(
        run_torch(a[0], w, dtypes.bf16).float(),
        out[0].float(),
        rtol=SMALL_M_RTOL,
        atol=SMALL_M_ATOL,
        msg="small-M row, batched out=",
    )
    assert err == 0, f"batched out= on {(m, n, k)}: {err:.2%} outside tolerance"


def check_small_m_unfused_bias():
    """A bias of another dtype than A is added after the GEMM, not by the kernel, so it must not move a small-M row to
    torch. The shipped rows are all without bias, so a row with bias is made here from one of them.
    """
    from aiter import tuned_gemm

    rows = _shipped_small_m_rows_or_skip("check_small_m_unfused_bias")
    if not rows:
        return
    m, n, k, name = rows[0]
    table = tuned_gemm.get_GEMM_A16W16_config_()
    key = (get_gfx_runtime(), get_cu_num(), m, n, k, False)
    base = next(
        index
        for index, row in table.items()
        if index[:6] == key
        and row["kernelName"] == name
        and index[6] == index[7] == str(dtypes.bf16)
    )
    with_bias = (*base[:5], True, *base[6:])
    table[with_bias] = table[base]
    tuned_gemm.get_GEMM_A16W16_config.cache_clear()

    def no_torch(*args, **kwargs):
        raise AssertionError(f"{name} with an fp32 bias fell back to torch")

    torch_entry = tuned_gemm.solMap["torch"]
    tuned_gemm.solMap["torch"] = no_torch
    try:
        torch.manual_seed(SEED)
        a = torch.empty((m, k), dtype=dtypes.bf16, device="cuda").uniform_(-1, 1)
        w = torch.empty((n, k), dtype=dtypes.bf16, device="cuda").uniform_(-1, 1)
        bias = torch.empty((n,), dtype=dtypes.fp32, device="cuda").uniform_(-1000, 1000)
        y = tuned_gemm.tgemm.mm(a, w, bias=bias)
    finally:
        tuned_gemm.solMap["torch"] = torch_entry
        del table[with_bias]
        tuned_gemm.get_GEMM_A16W16_config.cache_clear()
    # the output is bf16, so the sum is rounded to bf16 as the dispatcher returns it
    ref = (run_torch(a, w, dtypes.bf16).float() + bias).to(dtypes.bf16).float()
    atol, rtol = SMALL_M_ATOL, SMALL_M_RTOL
    err = checkAllclose(
        ref,
        y.float(),
        rtol=rtol,
        atol=atol,
        msg="small-M row, fp32 bias after the GEMM",
    )
    assert err == 0, f"{name} with an fp32 bias: {err:.2%} outside tolerance"


def check_small_m_aot_strided_a():
    """The AOT prebuild replays a small-M row of M > 1 with a column-slice A as well, whose kernel is another one;
    without it, a strided A misses the cache under FLYDSL_RUNTIME_RUN_ONLY=1."""
    import glob
    import os

    from aiter.aot.flydsl import gemm as aot_gemm

    configs = os.path.join(os.path.dirname(aiter.__file__), "configs")
    strided = set()
    for path in sorted(
        glob.glob(os.path.join(configs, "**", "*bf16_tuned_gemm.csv"), recursive=True)
    ):
        strided.update(
            (job["m"], job["n"], job["k"], job["kernel_name"])
            for job in aot_gemm.parse_csv(path)
            if job.get("strided_a")
        )
    for m, n, k, name in _shipped_small_m_rows_or_skip("check_small_m_aot_strided_a"):
        replayed = (m, n, k, name) in strided
        # one row of A has no row stride: the dispatcher serves it with the packed kernel
        assert replayed == (
            m > 1
        ), f"{name} at M={m}: strided-A AOT replay {'present' if replayed else 'missing'}"


def check_small_m_exact_m():
    """A small-M row is compiled for its M: a smaller M that pads up to it must not get that row."""
    from aiter.tuned_gemm import get_GEMM_A16W16_tuned_config

    shipped = {
        (m, n, k)
        for m, n, k, _ in _shipped_small_m_rows_or_skip("check_small_m_exact_m")
    }
    checked = 0
    for m, n, k in sorted(shipped):
        for smaller in range(1, m):
            if (smaller, n, k) in shipped:
                continue
            cfg = get_GEMM_A16W16_tuned_config(
                smaller, n, k, False, dtypes.bf16, dtypes.bf16
            )
            if cfg is not None and cfg.get("libtype") == "flydsl":
                params = get_flydsl_hgemm_kernel_params(cfg["kernelName"])
                assert (
                    params is None or params["policy"] not in SMALL_M_POLICIES
                ), f"M={smaller} ({n},{k}) got the small-M row of M={m}: {cfg['kernelName']}"
            checked += 1
    aiter.logger.info("small-M exact-M rule holds for %d padded lookups", checked)
    _check_small_m_exact_m_isolated(shipped)


def _check_small_m_exact_m_isolated(shipped):
    """The same rule on a table that holds one M=4 small-M row and nothing else, so no other row of the shape can
    win the lookup first: M=4 selects the row, and every smaller M that pads to 4 gets no tuned match. (On the
    shipped tables of gfx950 the one padded lookup, M=3 2112 x 7168, has an exact pft row of its own, so the shipped
    check passed even without the guard.) Row selection only, no GPU launch."""
    from aiter import tuned_gemm
    from aiter.tuned_gemm import get_GEMM_A16W16_tuned_config, get_padded_m

    table = tuned_gemm.get_GEMM_A16W16_config_()
    pick = None
    for m, n, k in sorted(shipped):
        smaller = [
            s
            for s in range(1, m)
            if any(get_padded_m(s, n, k, gl) == m for gl in (0, 1))
        ]
        if m == 4 and smaller:
            key = next(
                (
                    key
                    for key, row in table.items()
                    if key[:6] == (get_gfx_runtime(), get_cu_num(), m, n, k, False)
                    and key[6] == key[7] == str(dtypes.bf16)
                    and row["libtype"] == "flydsl"
                ),
                None,
            )
            if key is not None:
                pick = (key, table[key], smaller)
                break
    if pick is None:
        aiter.logger.warning(
            "small-M exact-M isolated check skipped: no shipped M=4 small-M row that a smaller M pads to on %s with "
            "%d CUs",
            get_gfx_runtime(),
            get_cu_num(),
        )
        return
    key, row, smaller = pick
    m, n, k = key[2:5]
    # get_GEMM_A16W16_tuned_config is not cached; it reads the table through get_GEMM_A16W16_config_
    with patch.object(tuned_gemm, "get_GEMM_A16W16_config_", lambda: {key: row}):
        cfg = get_GEMM_A16W16_tuned_config(m, n, k, False, dtypes.bf16, dtypes.bf16)
        assert (
            cfg is not None and cfg.get("kernelName") == row["kernelName"]
        ), f"M={m} ({n},{k}) did not select its own row: {cfg}"
        for s in smaller:
            cfg = get_GEMM_A16W16_tuned_config(s, n, k, False, dtypes.bf16, dtypes.bf16)
            assert (
                cfg is None
            ), f"M={s} ({n},{k}) padded to the small-M row of M={m}: {cfg}"
    aiter.logger.info(
        "small-M exact-M rule holds on an isolated M=%d row (%d, %d): M=%s get no tuned match",
        m,
        n,
        k,
        smaller,
    )


def _check_concurrent_graphs(a, w, out, launch, reference):
    # Graphs captured on one stream can replay on different streams.
    capture_stream = torch.cuda.Stream(device=a.device)
    streams = [torch.cuda.Stream(device=a.device) for _ in range(2)]
    graphs, slots = [], []
    for sign in (1, -1):
        x, weights, y = a * sign, w.clone(), torch.empty_like(out)
        expected = reference(x, weights)
        torch.cuda.synchronize(a.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            junk = torch.empty(4096, device=a.device)
            junk.fill_(999)
            del junk
            launch(x, weights, y, capture_stream)
        graphs.append(graph)
        slots.append((x, weights, y, expected))
    for _ in range(20):
        for stream, graph in zip(streams, graphs):
            with torch.cuda.stream(stream):
                graph.replay()
    torch.cuda.synchronize(a.device)
    for stream, (x, weights, y, expected) in zip(streams, slots):
        torch.testing.assert_close(y, expected, rtol=0, atol=0)
        launch(x, weights, y, stream)
    torch.cuda.synchronize(a.device)
    for _, _, y, expected in slots:
        torch.testing.assert_close(y, expected, rtol=0, atol=0)
    for graph in graphs:
        graph.reset()


@benchmark()
def test_hgemm(m, n, k, dtype, policy, split_k):
    tile = _tile_for(m, n, k, policy, split_k)
    assert tile is not None, f"no tuned tile for {(m, n, k, policy, split_k)}"

    torch.manual_seed(SEED)
    a = torch.empty((m, k), dtype=dtype, device="cuda").uniform_(-1, 1)
    w = torch.empty((n, k), dtype=dtype, device="cuda").uniform_(-1, 1)
    large_output = m * n > 2**31
    if large_output:
        # Sample both sides of the offset boundary without a second full C.
        row, col = divmod(2**31, n)
        rows = torch.tensor([0, row - 1, row, m - 1], device=a.device)
        cols = torch.tensor([0, max(0, col - 1), col, n - 1], device=a.device)
        out = torch.full((m, n), float("nan"), dtype=dtype, device=a.device)
        ref = run_torch(a[rows], w[cols], dtype)
    else:
        # Dirty preallocated C, as the model passes out= a buffer it owns.
        out = torch.randn((m, n), dtype=dtype, device=a.device)
        ref = run_torch(a, w, dtype)

    kwargs = {
        "block_m": tile["block_m"],
        "block_n": tile["block_n"],
        "block_k": tile["block_k"],
        "stages": tile["stages"],
        "split_k": tile["split_k"],
        "m_waves": tile["m_waves"],
        "n_waves": tile["n_waves"],
        "k_waves": tile["k_waves"],
        "group_m": tile["group_m"],
        "policy": policy,
    }

    def _run_flydsl():
        return flydsl_hgemm(a, w, out=out, **kwargs)

    def _graph_candidate(**extra):
        # The eager call first compiles the kernel outside the capture.
        out_graph = torch.randn((m, n), dtype=dtype, device="cuda")
        flydsl_hgemm(a, w, out=out_graph, **kwargs, **extra)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            flydsl_hgemm(a, w, out=out_graph, **kwargs, **extra)
        out_graph.normal_()

        def _run_flydsl_graph():
            graph.replay()
            return out_graph

        return _run_flydsl_graph

    candidates = {"flydsl": _run_flydsl}
    if policy == "sk":
        # Decode GEMMs run inside a CUDA graph: capture one call and replay it.
        candidates["flydsl_graph"] = _graph_candidate()
    if dtype is dtypes.bf16 and split_k_workspace_supported(
        m, n, split_k, GEMM_A16W16_DTYPE_BF16, False
    ):
        candidates["flydsl_skws"] = lambda: flydsl_hgemm(
            a, w, out=out, split_k_workspace=True, **kwargs
        )
        # The reduction is a second kernel: a replay must run both launches.
        candidates["flydsl_skws_graph"] = _graph_candidate(split_k_workspace=True)
        if (m, n, k) in ((670, 3584, 7168), (704, 6284, 7168)):
            from aiter.ops.flydsl.kernels import tensor_shim

            captured_workspaces = []
            ptr_arg = tensor_shim.ptr_arg

            def record_workspace(tensor):
                if tensor.ndim == 1 and torch.cuda.is_current_stream_capturing():
                    captured_workspaces.append(tensor.data_ptr())
                return ptr_arg(tensor)

            def workspace_launch(x, weights, y, stream=None):
                return flydsl_hgemm(
                    x, weights, out=y, stream=stream, split_k_workspace=True, **kwargs
                )

            with patch.object(tensor_shim, "ptr_arg", record_workspace):
                _check_concurrent_graphs(
                    a,
                    w,
                    out,
                    workspace_launch,
                    lambda x, w: workspace_launch(x, w, None),
                )
            assert len(captured_workspaces) == len(set(captured_workspaces)) == 2

    flops = 2 * m * n * k
    nbytes = (
        m * k * a.element_size() + n * k * w.element_size() + m * n * out.element_size()
    )
    if policy == "sk":
        # partials are summed in fp32 inside the workgroup: one bf16 rounding
        atol, rtol = _atol_rtol(k, 1, 1, dtype)
    else:
        atol, rtol = _atol_rtol(k, split_k, tile["k_waves"], dtype)
    ret = {
        "gfx": get_gfx_runtime(),
        "tile": (
            f"{tile['block_m']}x{tile['block_n']}x{tile['block_k']}s{tile['stages']}"
        ),
        "waves": f"{tile['m_waves']}x{tile['n_waves']}x{tile['k_waves']}",
    }
    for name, fn in candidates.items():
        if name == "flydsl_skws":
            out.fill_(float("nan"))
        # Not `out`: `_run_flydsl` closes over the preallocated buffer.
        y, us = run_perftest(fn)
        if large_output:
            y = y[rows[:, None], cols]
        err = checkAllclose(
            ref.to(dtypes.fp32),
            y.to(dtypes.fp32),
            rtol=rtol,
            atol=atol,
            msg=f"{name}: flydsl hgemm",
        )
        assert err == 0, f"{name}: {err:.2%} of elements outside tolerance"
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


@benchmark()
def test_hgemm_concurrent_copy(m, n, k, dtype, block_m, block_n, m_waves, n_waves):
    # An HTI LDS race (a read before its load is complete, or after the next load)
    # shows best with memory traffic from another stream. Two K tiles run the tail
    # only; more K tiles run the main loop. Without split-K the output is
    # deterministic, so every launch must match the idle-GPU output bitwise.
    tile = {
        "block_m": block_m,
        "block_n": block_n,
        "block_k": 64,
        "stages": 2,
        "split_k": 1,
        "m_waves": m_waves,
        "n_waves": n_waves,
        "k_waves": 1,
        "group_m": 0,
    }
    torch.manual_seed(SEED)
    a = torch.empty((m, k), dtype=dtype, device="cuda").uniform_(-1, 1)
    w = torch.empty((n, k), dtype=dtype, device="cuda").uniform_(-1, 1)
    golden = flydsl_hgemm(a, w, **tile, policy="hti")
    atol, rtol = _atol_rtol(k, 1, 1, dtype)
    err = checkAllclose(
        run_torch(a, w, dtype).to(dtypes.fp32),
        golden.to(dtypes.fp32),
        rtol=rtol,
        atol=atol,
        msg="flydsl: idle hgemm",
    )
    assert err == 0, f"idle hgemm: {err:.2%} of elements outside tolerance"

    side_stream = torch.cuda.Stream()
    src = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
    dst = torch.empty_like(src)
    out = torch.empty_like(golden)
    launches = 1000
    bad_launches = torch.zeros((), dtype=torch.int64, device="cuda")
    for _ in range(launches):
        with torch.cuda.stream(side_stream):
            dst.copy_(src)
        out.fill_(float("nan"))
        flydsl_hgemm(a, w, out=out, **tile, policy="hti")
        bad_launches += (out != golden).any()
    torch.cuda.synchronize()
    bad = bad_launches.item()
    assert bad == 0, f"{bad} of {launches} launches differ from the idle-GPU output"
    return {
        "gfx": get_gfx_runtime(),
        "tile": (
            f"{tile['block_m']}x{tile['block_n']}x{tile['block_k']}s{tile['stages']}"
        ),
        "flydsl err": err,
        "launches": launches,
        "bad launches": bad,
    }


def check_skinny_rejects():
    """Shapes the skinny policy cannot run must raise, not compute a wrong C."""
    sk = _SKINNY_CONFIG
    cases = {
        "N not a multiple of block_n": {"m": 4, "n": 6148, "k": 2048},
        "K not a multiple of k_waves*block_k": {"m": 4, "n": 6144, "k": 2000},
        "M above block_m": {"m": 9, "n": 6144, "k": 2048},
        "bias": {"m": 4, "n": 6144, "k": 2048, "bias": True},
        "fp16 input": {"m": 4, "n": 6144, "k": 2048, "dtype": dtypes.fp16},
    }
    for what, c in cases.items():
        dtype = c.get("dtype", dtypes.bf16)
        a = torch.randn((c["m"], c["k"]), dtype=dtype)
        w = torch.randn((c["n"], c["k"]), dtype=dtype)
        bias = torch.randn((c["n"],), dtype=dtype) if c.get("bias") else None
        try:
            flydsl_hgemm(a, w, bias=bias, **sk)
        except ValueError:
            continue
        raise AssertionError(f"skinny policy accepted an unsupported input: {what}")

    # the launch hands the kernel raw pointers, so a host tensor that gets past
    # here is a GPU memory fault rather than an exception
    host = {
        "b on cpu": lambda: flydsl_hgemm(
            torch.randn((4, 2048), dtype=dtypes.bf16),
            torch.randn((6144, 2048), dtype=dtypes.bf16, device="cpu"),
            **sk,
        ),
        "out on cpu": lambda: flydsl_hgemm(
            torch.randn((4, 2048), dtype=dtypes.bf16),
            torch.randn((6144, 2048), dtype=dtypes.bf16),
            out=torch.empty((4, 6144), dtype=dtypes.bf16, device="cpu"),
            **sk,
        ),
    }
    for what, call in host.items():
        try:
            call()
        except ValueError:
            continue
        raise AssertionError(f"skinny policy accepted a host tensor: {what}")

    aiter.logger.info(
        "skinny policy rejects all %d unsupported inputs", len(cases) + len(host)
    )


def check_skinny_large_weight():
    """A weight past 2 GiB must not wrap the DMA's 32-bit offset.

    B's byte offset is cast to a signed i32, so a descriptor based at the tensor
    goes negative once the workgroup's slab passes 2 GiB and the load silently
    reads elsewhere. N here is the smallest multiple of block_n that crosses it.
    """
    n, k = 131088, 8192
    need = n * k * 2 + (1 << 28)
    free, _ = torch.cuda.mem_get_info()
    if free < need:
        aiter.logger.info(
            "skipping the >2 GiB skinny weight check: %.1f GiB free, %.1f GiB needed",
            free / 2**30,
            need / 2**30,
        )
        return
    sk = _SKINNY_CONFIG
    torch.manual_seed(SEED)
    a = torch.empty((1, k), dtype=dtypes.bf16).uniform_(-1, 1)
    w = torch.empty((n, k), dtype=dtypes.bf16).uniform_(-1, 1)
    y = flydsl_hgemm(a, w, **sk)
    atol, rtol = _atol_rtol(k, 1, 1, dtypes.bf16)
    checkAllclose(
        run_torch(a, w, dtypes.bf16).to(dtypes.fp32),
        y.to(dtypes.fp32),
        rtol=rtol,
        atol=atol,
        msg=f"flydsl: skinny N={n} K={k} ({n * k * 2 / 2**30:.2f} GiB weight)",
    )
    del a, w, y
    torch.cuda.empty_cache()


# K-stagger/streaming regression geometries. The first two are Kimi-K3
# row-major BF16 projection shapes; the rest exercise K wraps,
# short final split partitions, slice-K and HTI pipeline boundaries.
# Same row schema as _TUNED.
_MEMORY_TILES = [
    (16, 18432, 1536, 16, 96, 64, 6, 1, 1, 2, 1, 0, False),
    (32, 18432, 1536, 32, 96, 64, 4, 1, 2, 2, 1, 0, False),
    (19, 120, 128, 32, 64, 64, 3, 1, 2, 2, 1, 0, False),
    (19, 120, 1088, 32, 64, 64, 2, 9, 2, 2, 1, 0, False),
    (33, 136, 448, 32, 64, 64, 3, 1, 2, 2, 1, 0, False),
    (35, 136, 1344, 32, 64, 64, 3, 3, 2, 2, 1, 0, False),
    (32, 128, 640, 32, 64, 128, 3, 1, 2, 2, 2, 0, False),
    (65, 264, 768, 32, 64, 64, 5, 1, 2, 2, 1, 4, False),
    (513, 520, 128, 128, 128, 64, 2, 1, 2, 4, 1, 4, True),
    (257, 264, 768, 128, 128, 64, 2, 3, 2, 4, 1, 4, True),
    (512, 512, 640, 128, 128, 64, 2, 1, 2, 4, 1, 4, True),
]


@benchmark()
def test_hgemm_memory(
    m, n, k, dtype, out_dtype, policy, split_k, k_stagger, b_non_temporal
):
    tile = next(
        tile
        for rm, rn, rk, rp, rs, tile in map(_unpack, _MEMORY_TILES)
        if (rm, rn, rk, rp, rs) == (m, n, k, policy, split_k)
    )
    kwargs = {
        key: value for key, value in tile.items() if key != "use_half_tile_interleaved"
    }
    kwargs.update(policy=policy, out_dtype=out_dtype)
    torch.manual_seed(SEED)
    a = torch.empty((m, k), dtype=dtype, device="cuda").uniform_(-1, 1)
    w = torch.empty((n, k), dtype=dtype, device="cuda").uniform_(-1, 1)
    bias = torch.empty((n,), dtype=dtype, device="cuda").uniform_(-1, 1)
    ref = (a.float() @ w.float().t() + bias.float()).to(out_dtype)
    # Contiguous model-owned output, with guards before and after the view.
    guard = torch.full((m * n + 32,), 8192, dtype=out_dtype, device="cuda")
    out = guard[16:-16].view(m, n)
    base_out = torch.empty_like(out)
    candidates = {
        "flydsl_base": lambda: flydsl_hgemm(a, w, out=base_out, bias=bias, **kwargs),
        "flydsl_memory": lambda: flydsl_hgemm(
            a,
            w,
            out=out,
            bias=bias,
            k_stagger=k_stagger,
            b_non_temporal=b_non_temporal,
            **kwargs,
        ),
    }
    flops = 2 * m * n * k
    nbytes = (m * k + n * k + n) * a.element_size() + m * n * out.element_size()
    atol, rtol = _atol_rtol(k, split_k, tile["k_waves"], dtype)
    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates.items():
        y, us = run_perftest(fn)
        err = checkAllclose(
            ref.float(), y.float(), rtol=rtol, atol=atol, msg=f"{name}: hgemm memory"
        )
        assert err == 0, f"{name}: {err} elements outside the reference tolerance"
        assert err == 0, f"{name}: {err:.2%} of elements outside tolerance"
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    assert torch.all(guard[:16] == 8192) and torch.all(
        guard[-16:] == 8192
    ), "output guard overwritten"

    # Exact binary fractions expose missing/repeated K tiles without depending
    # on a relaxed BF16 split-K tolerance. Check repeated dirty-output launches.
    a.copy_(torch.randint(-2, 3, a.shape, device=a.device).to(dtype) / 8)
    w.copy_(torch.randint(-2, 3, w.shape, device=w.device).to(dtype) / 8)
    bias.copy_(torch.randint(-2, 3, bias.shape, device=bias.device).to(dtype) / 8)
    exact = (a.float() @ w.float().t() + bias.float()).to(out_dtype)
    for _ in range(3):
        out.fill_(8192)
        y = candidates["flydsl_memory"]()
        err = checkAllclose(
            exact.float(),
            y.float(),
            rtol=0,
            atol=0,
            msg="K tile coverage",
            tol_err_ratio=0,
        )
        assert err == 0, f"K tile coverage mismatch: {err}"

    captured_exact = exact.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        candidates["flydsl_memory"]()
    a.neg_()
    out.fill_(8192)
    graph.replay()
    exact = (a.float() @ w.float().t() + bias.float()).to(out_dtype)
    if out_dtype == dtypes.bf16 and split_k > 1:
        # Packed BF16 atomic split-K may add the same partials in a different
        # order during graph replay. Accept only the two adjacent BF16 values;
        # the exact launches above still catch missing or repeated K tiles.
        lower = torch.nextafter(exact, torch.full_like(exact, -float("inf")))
        upper = torch.nextafter(exact, torch.full_like(exact, float("inf")))
        within_one_ulp = (out == exact) | (out == lower) | (out == upper)
        assert torch.isfinite(out).all(), "graph replay produced a non-finite value"
        assert within_one_ulp.all(), (
            "graph replay exceeded one BF16 ULP: "
            f"{(~within_one_ulp).sum().item()} mismatched elements"
        )
    else:
        err = checkAllclose(
            exact.float(),
            out.float(),
            rtol=0,
            atol=0,
            msg="changed-input graph",
            tol_err_ratio=0,
        )
        assert err == 0, f"graph replay mismatch: {err}"
    assert torch.any(out != captured_exact), "graph replay reused the captured input"
    return ret


# Kimi-K3 tuned rows and M values that reach them through padding.
_TUNED_MEMORY_MNK = [
    (m, n, k)
    for m, (n, k) in itertools.product(
        (12, 16, 24, 32, 48, 64, 112, 120, 128),
        ((18432, 1536), (20480, 7168)),
    )
]


@benchmark()
def test_hgemm_tuned_memory(m, n, k, dtype):
    from aiter.tuned_gemm import gemm_a16w16_out

    torch.manual_seed(SEED)
    a = torch.empty((m, k), dtype=dtype, device="cuda").uniform_(-1, 1)
    w = torch.empty((n, k), dtype=dtype, device="cuda").uniform_(-1, 1)
    out = torch.empty((m, n), dtype=dtype, device="cuda")
    ref = run_torch(a, w, dtype)

    # Follow the actual tuned lookup, including M padding, rather than
    # launching a hand-selected tile that the model might never use.
    def launch():
        gemm_a16w16_out(a, w, out, otype=dtype)
        return out

    candidates = {"aiter_tuned": launch}
    ret = {"gfx": get_gfx_runtime()}
    flops = 2 * m * n * k
    nbytes = (m * k + n * k + m * n) * a.element_size()
    for name, fn in candidates.items():
        y, us = run_perftest(fn)
        err = checkAllclose(ref.float(), y.float(), rtol=1e-2, atol=1e-2, msg=name)
        assert err == 0, f"{name}: tuned memory row mismatch {err}"
        assert err == 0, f"{name}: {err:.2%} of elements outside tolerance"
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


_BAND_MNK = [
    (m, n, k)
    for m, (n, k) in itertools.product(
        (
            1,
            7,
            8,
            12,
            16,
            21,
            24,
            32,
            35,
            40,
            48,
            49,
            56,
            64,
            80,
            96,
            98,
            112,
            120,
            128,
        ),
        ((18432, 1536), (20480, 7168)),
    )
]


@benchmark()
def test_hgemm_band(m, n, k, dtype):
    config = band_stream_config(m, n, k)
    config.pop("use_half_tile_interleaved")
    torch.manual_seed(SEED)
    a = torch.empty((m, k), dtype=dtype, device="cuda").uniform_(-1, 1)
    w = torch.empty((n, k), dtype=dtype, device="cuda").uniform_(-1, 1)
    ref = run_torch(a, w, dtype)
    guard = torch.full((m * n + 32,), 8192, dtype=dtype, device="cuda")
    out = guard[16:-16].view(m, n)
    candidates = {"flydsl_band": lambda: flydsl_hgemm(a, w, out=out, **config)}
    ret = {"gfx": get_gfx_runtime()}
    flops = 2 * m * n * k
    nbytes = (m * k + n * k + m * n) * a.element_size()
    for name, fn in candidates.items():
        y, us = run_perftest(fn)
        err = checkAllclose(ref.float(), y.float(), rtol=1e-2, atol=1e-2, msg=name)
        assert err == 0, f"{name}: mismatch {err}"
        assert err == 0, f"{name}: {err:.2%} of elements outside tolerance"
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    golden = out.clone()
    for _ in range(10):
        out.fill_(float("nan"))
        candidates["flydsl_band"]()
        assert torch.equal(out, golden), "band-stream is not deterministic"
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        candidates["flydsl_band"]()
    a.neg_()
    ref = run_torch(a, w, dtype)
    for _ in range(10):
        out.fill_(float("nan"))
        graph.replay()
        err = checkAllclose(
            ref.float(),
            out.float(),
            rtol=1e-2,
            atol=1e-2,
            msg="band graph",
            printLog=False,
        )
        assert err == 0, f"band graph mismatch {err}"
    assert torch.all(guard[:16] == 8192) and torch.all(
        guard[-16:] == 8192
    ), "band output overrun"
    return ret


def _strided_operand(rows, k, dtype, kind):
    """[rows, k]: transposed ("t"), every second column ("s"), packed ("c"), packed from an
    odd element ("o"), or all but the first column of a wider buffer ("p")."""
    if kind == "t":
        return torch.empty((k, rows), dtype=dtype, device="cuda").uniform_(-1, 1).t()
    if kind in ("c", "o"):
        flat = torch.empty(rows * k + 1, dtype=dtype, device="cuda").uniform_(-1, 1)
        return (flat[1:] if kind == "o" else flat[:-1]).view(rows, k)
    if kind == "p":
        wide = torch.empty((rows, k + 1), dtype=dtype, device="cuda")
        return wide.uniform_(-1, 1)[:, 1:]
    wide = torch.empty((rows, k * 2), dtype=dtype, device="cuda").uniform_(-1, 1)
    return wide[:, ::2]


# The full-tile config of the tuned gfx950 rows for M 1 to 16, N 2560, K 640
_FULL_TILE_CONFIG = {
    "block_m": 16,
    "block_n": 16,
    "block_k": 128,
    "stages": 6,
    "split_k": 1,
    "m_waves": 1,
    "n_waves": 1,
    "k_waves": 1,
    "group_m": 0,
    "policy": "ft",
}


_SKINNY_CONFIG = {
    "block_m": 8,
    "block_n": 24,
    "block_k": 64,
    "stages": 4,
    "split_k": 1,
    "m_waves": 1,
    "n_waves": 1,
    "k_waves": 4,
    "group_m": 0,
    "policy": "sk",
}


@contextlib.contextmanager
def _pinned_row(m, n, k, dtype, config):
    """The tuned table holds one FlyDSL row, ``config``'s, for this shape."""
    import aiter.tuned_gemm as tuned
    from aiter.ops.opus._arch import _device_arch_and_cu

    # gemm_a16w16_out looks up the live device's CU count, whatever CU_NUM says.
    gfx, cu_num = _device_arch_and_cu(torch.cuda.current_device())
    name = flydsl_hgemm_kernel_name(
        dtype=dtype,
        out_dtype=dtype,
        has_bias=False,
        target_gfx=gfx,
        config={"use_half_tile_interleaved": False, **config},
    )
    key = (gfx, cu_num, m, n, k, False, str(dtype), str(dtype))
    row = {"libtype": "flydsl", "solidx": 0, "splitK": 1, "kernelName": name}
    tuned.get_GEMM_A16W16_config.cache_clear()
    try:
        with patch.object(
            tuned,
            "get_GEMM_A16W16_config_",
            return_value={(*key, False, False): row},
        ):
            selected = tuned.get_GEMM_A16W16_config(
                m, n, k, False, str(dtype), str(dtype), gfx=gfx, cu_num=cu_num
            )
            assert selected["kernelName"] == name, f"{selected} runs, not {name}"
            yield
    finally:
        tuned.get_GEMM_A16W16_config.cache_clear()


@benchmark()
def test_hgemm_tuned_strides(m, n, k, dtype, layout):
    from aiter.tuned_gemm import gemm_a16w16_out

    torch.manual_seed(SEED)
    a = _strided_operand(m, k, dtype, layout[0])
    w = _strided_operand(n, k, dtype, layout[1])
    out = torch.empty((m, n), dtype=dtype, device="cuda")
    ref = run_torch(a, w, dtype)

    def launch():
        gemm_a16w16_out(a, w, out, otype=dtype)
        return out

    ret = {"gfx": get_gfx_runtime()}
    candidates = {"tuned_strided": launch}
    flops = 2 * m * n * k
    # Logical bytes; normalization adds physical traffic not counted here.
    nbytes = (m * k + n * k + m * n) * a.element_size()
    for name, fn in candidates.items():
        y, us = run_perftest(fn)
        err = checkAllclose(ref.float(), y.float(), rtol=1e-2, atol=1e-2, msg=name)
        assert err == 0, f"{name}: {err} mismatches"
        assert err == 0, f"{name}: {err:.2%} of elements outside tolerance"
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        launch()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch()
        a.neg_()
        out.fill_(float("nan"))
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    ref = run_torch(a, w, dtype)
    err = checkAllclose(
        ref.float(), out.float(), rtol=1e-2, atol=1e-2, msg="strided graph"
    )
    assert err == 0, f"strided graph mismatch {err}"
    return ret


def check_packed_aligned():
    """A copy only where a launcher needs one: ``row_stride`` decides for a single row
    whose base is aligned and whose stride is not."""
    row = torch.zeros((1, 1537), dtype=dtypes.bf16, device="cuda")[:, :1536]
    assert _packed_aligned(row).data_ptr() == row.data_ptr()
    copy = _packed_aligned(row, row_stride=True)
    assert copy.data_ptr() != row.data_ptr() and copy.stride(0) == 1536
    packed = torch.zeros((16, 640), dtype=dtypes.bf16, device="cuda")
    assert _packed_aligned(packed, row_stride=True).data_ptr() == packed.data_ptr()


class _StreamsUsed(TorchDispatchMode):
    """Records the current stream at each ``clone`` and at each ``empty``."""

    def __init__(self):
        super().__init__()
        self.clones, self.empties = [], []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.clone.default:
            self.clones.append(torch.cuda.current_stream())
        elif func is torch.ops.aten.empty.memory_format:
            self.empties.append(torch.cuda.current_stream())
        return func(*args, **(kwargs or {}))


def check_launch_stream(call, m, n, k, kind, with_bias=False):
    """``call``, an ``flydsl_hgemm`` policy, given a ``stream``: it copies operands of
    ``_strided_operand``'s ``kind`` and a strided bias on that stream, and allocates a result
    there. Nothing orders the launch after work on the caller's current stream."""
    torch.manual_seed(SEED)
    dtype = dtypes.bf16
    a = _strided_operand(m, k, dtype, kind)
    w = _strided_operand(n, k, dtype, kind)
    bias = _strided_operand(1, n, dtype, "s")[0] if with_bias else None
    ref = a.float() @ w.float().t()
    if with_bias:
        ref += bias.float()
    stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    for out in (torch.empty((m, n), dtype=dtype, device="cuda"), None):
        with _StreamsUsed() as used:
            y = call(a, w, out=out, bias=bias, stream=stream)
        stream.synchronize()
        copies = 0 if kind == "c" else 3 if with_bias else 2
        assert used.clones == [stream] * copies, f"copies made on {used.clones}"
        assert out is not None or used.empties, "no allocation of the result seen"
        assert set(used.empties) <= {stream}, f"allocated on {used.empties}"
        err = checkAllclose(
            ref, y.float(), rtol=1e-2, atol=1e-2, msg="explicit launch stream"
        )
        assert err == 0, f"explicit launch stream: {err:.2%} outside tolerance"


def check_band_rejects():
    config = band_stream_config(16, 18432, 1536)
    config.pop("use_half_tile_interleaved")
    a = torch.zeros((16, 1536), dtype=dtypes.bf16, device="cuda")
    w = torch.zeros((18432, 1536), dtype=dtypes.bf16, device="cuda")
    for override in (
        {"split_k": 2},
        {"k_waves": 2},
        {"group_m": 4},
        {"b_non_temporal": False},
        {"out_dtype": dtypes.fp32},
        {"bias": torch.zeros(18432, device="cuda", dtype=dtypes.bf16)},
    ):
        try:
            flydsl_hgemm(a, w, **(config | override))
        except ValueError:
            continue
        raise AssertionError(f"band-stream accepted {override}")
    for x, weight in (
        (a.half(), w.half()),
        (a[:, ::2], w[:, ::2]),
        (a, w[:1024]),
        (a.cpu(), w.cpu()),
    ):
        try:
            flydsl_hgemm(x, weight, **config)
        except (ValueError, RuntimeError):
            continue
        raise AssertionError("band-stream accepted unsupported tensors")
    aiter.logger.info("band-stream rejects unsupported input/configurations")


def check_hgemm_memory_options():
    """Legacy names, tuning options and unsupported architectures stay explicit."""
    config = _unpack(_MEMORY_TILES[0])[-1]

    def name(cfg, gfx="gfx950"):
        return flydsl_hgemm_kernel_name(
            dtype=dtypes.bf16,
            out_dtype=dtypes.bf16,
            config=cfg,
            has_bias=False,
            target_gfx=gfx,
        )

    legacy = name(config)
    for stagger, nt in itertools.product((0, 1, 3, 127), (False, True)):
        cfg = dict(config, k_stagger=stagger, b_non_temporal=nt)
        encoded = name(cfg)
        parsed = get_flydsl_hgemm_kernel_params(encoded)
        assert {key: parsed[key] for key in cfg} == cfg, encoded
        if stagger == 0 and not nt:
            assert encoded == legacy
    for cfg, gfx in [
        (dict(config, k_stagger=-1), "gfx950"),
        (dict(config, k_stagger=1.5), "gfx950"),
        (dict(config, k_stagger=True), "gfx950"),
        (dict(config, b_non_temporal=1), "gfx950"),
        (dict(config, k_stagger=1), "gfx1250"),
        (dict(config, b_non_temporal=True), "gfx1250"),
        (dict(config, k_stagger=1, policy="sk"), "gfx950"),
        (dict(config, b_non_temporal=True, policy="sk"), "gfx950"),
    ]:
        try:
            name(cfg, gfx)
        except (ValueError, TypeError):
            continue
        raise AssertionError(f"accepted unsupported memory config: {cfg}, {gfx}")
    aiter.logger.info("hgemm memory-option names and rejection checks passed")


# Existing #7851 CSV keys (M is decode tokens, N=128, K=4096) and the
# supplied short-K reference; all are ordinary --mnk sweep entries.
_TDM_FP32_MNK = [
    (1, 128, 4096),
    (2, 128, 4096),
    (4, 128, 4096),
    (8, 128, 4096),
    (16, 128, 4096),
    # DSV4.1's first 12 existing gfx1250 CSV rows, in file order:
    # decode M tokens, weight[N=32,K=5120], no preshuffle.
    *[(m, 32, 5120) for m in (6, 12, 18, 24, 30, 36, 42, 48, 72, 96, 128, 144)],
]

_TDM_MNK = _TDM_FP32_MNK + [
    (1, 128, 128),
    (137, 144, 768),
    (131, 139, 512),
    (257, 264, 2304),
    (8, 4096, 4096),
    (8192, 8192, 8192),
]


def _tdm_config(m, n, k, split_k, stages):
    block_k = 128 if k % (128 * split_k) == 0 else 64
    if k % (block_k * split_k) or k // split_k < (stages - 1) * block_k:
        return None
    tile = 256 if min(m, n, k) >= 4096 else 128
    return {
        "block_m": tile,
        "block_n": tile,
        "block_k": block_k,
        "stages": stages,
        "m_waves": 2,
        "n_waves": 2,
        "k_waves": 1,
        "group_m": 0,
        "split_k": split_k,
    }


def _guarded_matrix(rows, cols, dtype):
    pitch = (cols + 7) // 8 * 8 + 16
    storage = torch.full((rows + 2, pitch), 17, device="cuda", dtype=dtype)
    return storage[1 : rows + 1, 8 : cols + 8], storage


def _assert_guards(storage, cols):
    assert torch.all(storage[0] == 17) and torch.all(storage[-1] == 17)
    assert torch.all(storage[:, :8] == 17) and torch.all(storage[:, cols + 8 :] == 17)


def run_torch_tdm(a, weight, bias, dtype, split_k, with_rounding_budget=False):
    # Each split retains FP32 partials; round only after fixed-order reduction.
    # Legacy tdma/tdmia names execute this same path.
    if split_k == 1:
        product = a.float() @ weight.float().t()
        torch.cuda.current_stream(a.device).synchronize()
        partial_magnitude = product.abs()
    else:
        width = a.shape[1] // split_k
        product = torch.zeros(
            a.shape[0], weight.shape[0], device=a.device, dtype=torch.float32
        )
        partial_magnitude = torch.zeros_like(product)
        for part in range(split_k):
            start = part * width
            partial = (
                a[:, start : start + width].float()
                @ weight[:, start : start + width].float().t()
            )
            torch.cuda.current_stream(a.device).synchronize()
            partial_magnitude += partial.abs()
            product += partial
    result = product.to(dtype)
    if bias is not None:
        result = (result.float() + bias.float()).to(dtype)
    if with_rounding_budget:
        # Bound independent FP32 dot-product order error separately from final
        # output rounding. No input-dtype rounding budget per split.
        magnitude = partial_magnitude + product.abs()
        if bias is not None:
            magnitude = magnitude + bias.float().abs()
        # Retain the existing componentwise budget, without the former
        # split_k multiplier for BF16 atomic-update rounding.
        return result, torch.finfo(dtype).eps * magnitude
    return result


@benchmark()
def test_hgemm_tdm(m, n, k, dtype, has_bias, layout, split_k, stages, interleave):
    config = _tdm_config(m, n, k, split_k, stages)
    assert config is not None, "K must contain complete TDM tiles in every split"
    torch.manual_seed(SEED)
    a, a_storage = _guarded_matrix(m, k, dtype)
    a.uniform_(-0.25, 0.25)
    if layout == "nt":
        weight, w_storage = _guarded_matrix(n, k, dtype)
    else:
        transposed, w_storage = _guarded_matrix(k, n, dtype)
        weight = transposed.t()
    weight.uniform_(-0.25, 0.25)
    bias = (
        torch.empty(n, device="cuda", dtype=dtype).uniform_(-0.25, 0.25)
        if has_bias
        else None
    )
    ref, rounding_budget = run_torch_tdm(
        a, weight, bias, dtype, split_k, with_rounding_budget=True
    )
    out, storage = _guarded_matrix(m, n, dtype)

    def launch():
        if layout == "nn":
            from aiter.ops.flydsl import flydsl_gemm_a16w16_tdm

            kwargs = {key: value for key, value in config.items() if key != "k_waves"}
            return flydsl_gemm_a16w16_tdm(
                a, weight.t(), out, bias, layout="nn", interleave=interleave, **kwargs
            )
        return flydsl_hgemm(
            a,
            weight,
            out=out,
            bias=bias,
            policy="tdmi" if interleave else "tdm",
            **config,
        )

    candidates = {"tdm": launch}
    outputs = {"tdm": (out, storage)}
    flops = 2 * m * n * k
    nbytes = (m * k + n * k + m * n + (n if has_bias else 0)) * a.element_size()
    ret = {
        "gfx": get_gfx_runtime(),
        "tile": f"{config['block_m']}x{config['block_n']}x{config['block_k']}",
    }
    for name, fn in candidates.items():
        out, storage = outputs[name]
        out.fill_(float("nan"))
        y = fn()
        assert y.data_ptr() == out.data_ptr()
        y, us = run_perftest(fn)
        atol = 0.012 if dtype == dtypes.bf16 else 0.002
        rtol = 0.02 if dtype == dtypes.bf16 else 0.003
        if split_k > 1:
            # All policy names use the same FP32 partial reduction.
            budget = atol + rounding_budget
            normalized_error = (ref.float() - y.float()).abs() / budget
            err = checkAllclose(
                torch.zeros_like(normalized_error),
                normalized_error,
                atol=1,
                rtol=0,
                msg=f"{name} componentwise rounding budget",
                tol_err_ratio=0,
            )
        else:
            err = checkAllclose(
                ref.float(),
                y.float(),
                atol=atol,
                rtol=rtol,
                msg=name,
                tol_err_ratio=0,
            )
        assert torch.isfinite(y).all() and err == 0, f"{name}: reference mismatch {err}"
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
        _assert_guards(storage, n)
    _assert_guards(a_storage, k)
    _assert_guards(w_storage, k if layout == "nt" else n)

    # Each split contributes a distinct exact product. Repeated poisoned-output
    # replays detect missing/reread splits, stale bias and output accumulation.
    a.zero_()
    weight.zero_()
    width = k // split_k
    row_factor = ((torch.arange(m, device="cuda") % 3) - 1).to(dtype)
    col_factor = ((torch.arange(n, device="cuda") % 3) - 1).to(dtype)
    for part in range(split_k):
        a[:, part * width] = row_factor * (part + 1) / 16
        weight[:, part * width] = col_factor / 16
    if bias is not None:
        bias.copy_(col_factor / 8)
    exact = run_torch_tdm(a, weight, bias, dtype, split_k)
    for name, fn in candidates.items():
        out, storage = outputs[name]
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                fn()
            for _ in range(3):
                out.fill_(float("nan"))
                graph.replay()
                err = checkAllclose(
                    exact.float(),
                    out.float(),
                    atol=0,
                    rtol=0,
                    tol_err_ratio=0,
                    msg=f"{name} exact split coverage",
                )
                assert err == 0
            a.neg_()
            if bias is not None:
                bias.neg_()
            changed = run_torch_tdm(a, weight, bias, dtype, split_k)
            out.fill_(float("nan"))
            graph.replay()
            err = checkAllclose(
                changed.float(),
                out.float(),
                atol=0,
                rtol=0,
                tol_err_ratio=0,
                msg=f"{name} changed graph",
            )
            assert err == 0
            a.neg_()
            if bias is not None:
                bias.neg_()
            _assert_guards(storage, n)
        finally:
            graph.reset()
    return ret


@benchmark()
def test_hgemm_tdm_tuned(m, n, k, dtype, has_bias, interleave):
    from unittest import mock

    import aiter.tuned_gemm as tuned
    from aiter.jit.utils.chip_info import get_cu_num

    config = {
        "block_m": 128,
        "block_n": 128,
        "block_k": 128,
        "stages": 2,
        "split_k": 3,
        "m_waves": 2,
        "n_waves": 2,
        "k_waves": 1,
        "group_m": 0,
    }
    a = torch.zeros(m, k, device="cuda", dtype=dtype)
    weight = torch.zeros(n, k, device="cuda", dtype=dtype)
    row = ((torch.arange(m, device="cuda") % 3) - 1).to(dtype)
    col = ((torch.arange(n, device="cuda") % 3) - 1).to(dtype)
    for part in range(3):
        a[:, part * (k // 3)] = row * (part + 1) / 16
        weight[:, part * (k // 3)] = col / 16
    bias = col / 8 if has_bias else None
    reference = run_torch_tdm(a, weight, bias, dtype, 3)
    policies = ("tdmi" if interleave else "tdm",)
    outputs = {
        policy: torch.full((m, n), float("nan"), device="cuda", dtype=dtype)
        for policy in policies
    }
    ret = {"gfx": get_gfx_runtime()}
    flops = 2 * m * n * k
    nbytes = (m * k + n * k + m * n + (n if has_bias else 0)) * a.element_size()
    key = (
        get_gfx_runtime(),
        get_cu_num(),
        m,
        n,
        k,
        has_bias,
        str(dtype),
        str(dtype),
        False,
        False,
    )
    for policy in policies:
        name = flydsl_hgemm_kernel_name(
            dtype=dtype,
            out_dtype=dtype,
            has_bias=has_bias,
            target_gfx=get_gfx_runtime(),
            config={**config, "policy": policy},
        )
        table = {
            key: {"libtype": "flydsl", "solidx": 0, "splitK": 3, "kernelName": name}
        }
        out = outputs[policy]

        def launch(out=out):
            tuned.gemm_a16w16_out(a, weight, out, bias=bias, otype=dtype)
            return out

        candidates = {policy: launch}
        tuned.get_GEMM_A16W16_config.cache_clear()
        try:
            with mock.patch.object(
                tuned, "get_GEMM_A16W16_config_", return_value=table
            ):
                selected = tuned.get_GEMM_A16W16_tuned_config(
                    m,
                    n,
                    k,
                    has_bias,
                    str(dtype),
                    str(dtype),
                    gfx=get_gfx_runtime(),
                    cu_num=get_cu_num(),
                )
                assert selected["kernelName"] == name
                for candidate, fn in candidates.items():
                    y, us = run_perftest(fn)
                    err = checkAllclose(
                        reference.float(),
                        y.float(),
                        atol=0,
                        rtol=0,
                        tol_err_ratio=0,
                        msg=f"{candidate} tuned dispatch",
                    )
                    assert y.data_ptr() == out.data_ptr() and err == 0
                    ret[f"{candidate} us"] = us
                    ret[f"{candidate} TFLOPS"] = flops / us / 1e6
                    ret[f"{candidate} TB/s"] = nbytes / us / 1e6
                    ret[f"{candidate} err"] = err
        finally:
            tuned.get_GEMM_A16W16_config.cache_clear()
    return ret


def run_torch_tdm_fp32(a, weight, bias, dtype, policy="tdm"):
    product = a.to(dtypes.fp32) @ weight.to(dtypes.fp32).t()
    # Preserve each backend's public bias convention. The original FT/HT
    # path fuses bias in FP32; TDM rounds the product before adding bias.
    if policy in ("ft", "ht"):
        return (product if bias is None else product + bias.float()).to(dtype)
    product = product.to(dtype)
    return product if bias is None else (product.float() + bias.float()).to(dtype)


@benchmark()
def test_hgemm_tdm_fp32(m, n, k, dtype, has_bias):
    """Model decode outputs and the split5 short-K reference; no CSV dependency."""
    # #7851: M=1/2/4/8/16, N=128, K=4096. The user's separate short-K
    # reference is M=6,N=32,K=5120, with four K tiles per split.
    split_k = 5 if k == 5120 else 8
    block_k = 256 if k == 5120 else 128
    cfg = {
        "block_m": 16,
        "block_n": 16,
        "block_k": block_k,
        "stages": 5,
        "m_waves": 1,
        "n_waves": 1,
        "k_waves": 1,
        "split_k": split_k,
        "policy": "tdm",
    }
    a, a_store = _guarded_matrix(m, k, dtype)
    weight, w_store = _guarded_matrix(n, k, dtype)
    out, o_store = _guarded_matrix(m, n, dtype)
    a.zero_()
    weight.zero_()
    row_sign = (1 - 2 * (torch.arange(m, device="cuda") % 2)).to(dtype)
    col_sign = (1 - 2 * (torch.arange(n, device="cuda") % 2)).to(dtype)
    factor_a = 1 / 16 if dtype == dtypes.bf16 else 1 / 32
    factor_b = 1 / 16 if dtype == dtypes.bf16 else 1 / 64
    for part in range(3):
        a[:, part * (k // split_k)] = row_sign
        weight[:, part * (k // split_k)] = col_sign
        a[:, part * (k // split_k) + 1] = row_sign * factor_a
        weight[:, part * (k // split_k) + 1] = col_sign * factor_b
    bias = col_sign / 2 if has_bias else None
    ref = run_torch_tdm_fp32(a, weight, bias, dtype)
    # Mutation guard: same-dtype partial rounding MUST disagree with the
    # independent reference for these deliberately constructed inputs.
    # Three nonzero partitions avoid the power-of-two split8 midpoint trap.
    old_rounding = (row_sign[:, None] * col_sign[None, :] * 3).to(dtype)
    if bias is not None:
        old_rounding = (old_rounding.float() + bias.float()).to(dtype)
    assert torch.any(old_rounding != ref), "precision regression input lost sensitivity"

    # Exercise the original FT/HT backend alongside cluster TDM, using the
    # same valid tile/partition and independent reference. These names are
    # different backends, not additional TDM split-K reduction policies.
    candidates = {
        name: (
            lambda name=name: flydsl_hgemm(
                a, weight, out=out, bias=bias, **{**cfg, "policy": name}
            )
        )
        for name in ("tdm", "ft", "ht")
    }
    ret = {"gfx": get_gfx_runtime(), "split_k": split_k, "tile": f"16x16x{block_k}"}
    flops = 2 * m * n * k
    nbytes = (m * k + n * k + m * n + (n if has_bias else 0)) * a.element_size()
    for name, fn in candidates.items():
        candidate_ref = run_torch_tdm_fp32(a, weight, bias, dtype, policy=name)
        out.fill_(float("nan"))
        y, us = run_perftest(fn)
        err = checkAllclose(
            candidate_ref.to(dtypes.fp32),
            y.to(dtypes.fp32),
            atol=0,
            rtol=0,
            tol_err_ratio=0,
            msg=f"{name} FP32 partials",
        )
        assert err == 0 and y.data_ptr() == out.data_ptr() and torch.isfinite(y).all()
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        for _ in range(6):
            a.neg_()
            if bias is not None:
                bias.neg_()
            expected = run_torch_tdm_fp32(a, weight, bias, dtype, policy=name)
            out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            assert (
                checkAllclose(
                    expected.float(),
                    out.float(),
                    atol=0,
                    rtol=0,
                    tol_err_ratio=0,
                    msg=f"{name} modified-input graph",
                )
                == 0
            )
        graph.reset()

    _check_concurrent_graphs(
        a,
        weight,
        out,
        lambda x, w, y, stream: flydsl_hgemm(
            x, w, out=y, bias=bias, stream=stream, **cfg
        ),
        lambda x, w: run_torch_tdm_fp32(x, w, bias, dtype).to(out.dtype),
    )
    for backing, cols in ((a_store, k), (w_store, k), (o_store, n)):
        _assert_guards(backing, cols)
    return ret


def check_tdm_contracts(dtype):
    from aiter.ops.flydsl import flydsl_gemm_a16w16_tdm as gemm

    a = torch.zeros(128, 768, device="cuda", dtype=dtype)
    w = torch.zeros(128, 768, device="cuda", dtype=dtype)
    out = torch.empty(128, 128, device="cuda", dtype=dtype)
    cfg = {
        "block_m": 128,
        "block_n": 128,
        "block_k": 128,
        "stages": 2,
        "m_waves": 2,
        "n_waves": 2,
        "split_k": 3,
    }
    calls = {
        "host input": lambda: gemm(a.cpu(), w.t(), out, **cfg),
        "overlap": lambda: gemm(a, w.t(), a[:, :128], **cfg),
        "bad bias": lambda: gemm(
            a, w.t(), out, torch.zeros(127, device="cuda", dtype=dtype), **cfg
        ),
        "invalid K": lambda: gemm(a[:, :767], w[:, :767].t(), out, **cfg),
        "invalid interleave type": lambda: gemm(a, w.t(), out, interleave="yes", **cfg),
    }
    for reason, call in calls.items():
        try:
            call()
        except (ValueError, RuntimeError):
            continue
        raise AssertionError(f"TDM accepted {reason}")
    # Fractional contributions survive FP32 partial storage. Old same-dtype
    # partials rounded each term down, changing the final answer.
    factor = 1 / 16 if dtype == dtypes.bf16 else 1 / 64
    for part in range(3):
        a[:, part * 256] = w[:, part * 256] = 1
        a[:, part * 256 + 1] = w[:, part * 256 + 1] = factor
    y = gemm(a, w.t(), out, **cfg)
    assert (
        checkAllclose(
            torch.full_like(y, 3 * (1 + factor * factor)).float(),
            y.float(),
            atol=0,
            rtol=0,
            tol_err_ratio=0,
            msg="FP32 workspace preserves partials",
        )
        == 0
    )
    a.zero_()
    w.zero_()
    a[:, 0] = w[:, 0] = 1
    a[:, 1] = w[:, 1] = factor
    bias = torch.full((128,), -1.0, device="cuda", dtype=dtype)
    unsplit = {**cfg, "split_k": 1}
    for interleave in (False, True):
        y = gemm(a, w.t(), out, bias, interleave=interleave, **unsplit)
        assert (
            checkAllclose(
                torch.zeros_like(y).float(),
                y.float(),
                atol=0,
                rtol=0,
                tol_err_ratio=0,
                msg="round before bias",
            )
            == 0
        )
    deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        normal = gemm(a, w.t(), **cfg)
        again = gemm(a, w.t(), **cfg)
        torch.testing.assert_close(again, normal, atol=0, rtol=0)
    finally:
        torch.use_deterministic_algorithms(deterministic)
    a.zero_()
    w.zero_()
    a[:, 0] = 1
    w[:, 0] = 1
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    outputs = [torch.empty_like(out), torch.empty_like(out)]
    for stream, target in zip(streams, outputs):
        stream.wait_stream(torch.cuda.current_stream())
        gemm(a, w.t(), target, stream=stream, **cfg)
    for stream in streams:
        torch.cuda.current_stream().wait_stream(stream)
    for target in outputs:
        assert (
            checkAllclose(
                torch.ones_like(target).float(),
                target.float(),
                atol=0,
                rtol=0,
                tol_err_ratio=0,
                msg="TDM two streams",
            )
            == 0
        )


def check_tdm_swiglu(dtype):
    """The fused SwiGLU epilogue must match running the GEMM and SwiGLU apart.

    ``swiglu_col`` splits B's columns into a plain block and (gate, up) pairs,
    so the plain block has to stay bit-identical to the unfused GEMM, and the
    activated block has to match ``silu(gate) * up`` of those same rounded
    products. ``swiglu_col == 0`` activates every column.

    Shapes mirror sgl-project/sglang#51476: unequal plain/pairs widths, ``out2``
    as a column-offset view of a wider buffer, an M that ends on a partial tile,
    and both consumer tile configs.
    """
    from aiter.ops.flydsl import flydsl_gemm_a16w16_tdm as gemm

    # Consumer tile configs from flydsl_swiglu_linear (sglang#51476).
    consumer_cfgs = (
        {
            "name": "main",
            "block_m": 256,
            "block_n": 256,
            "block_k": 128,
            "stages": 2,
            "m_waves": 2,
            "n_waves": 2,
            "group_m": 8,
            "interleave": True,
            # One full tile plus a 16-row remainder, as in the FLUX.2 leftover path.
            "m": 272,
        },
        {
            "name": "tail",
            "block_m": 64,
            "block_n": 256,
            "block_k": 128,
            "stages": 2,
            "m_waves": 1,
            "n_waves": 4,
            "group_m": 1,
            "interleave": True,
            "m": 16,
        },
    )
    # Unequal widths so out and out2 cannot share a leading stride by accident.
    k, plain, pairs, prefix = 512, 256, 512, 64

    def _interleave(w):
        interleaved = w.clone()
        interleaved[plain:] = torch.stack(
            (w[plain : plain + pairs], w[plain + pairs :]), dim=1
        ).flatten(0, 1)
        return interleaved

    for case in consumer_cfgs:
        cfg = {key: case[key] for key in case if key not in ("name", "m")}
        m = case["m"]
        torch.manual_seed(0)
        a = torch.randn(m, k, device="cuda", dtype=dtype) / k**0.5
        w = torch.randn(plain + 2 * pairs, k, device="cuda", dtype=dtype) / k**0.5
        interleaved = _interleave(w)
        reference = gemm(a, w.t(), **cfg)
        expected = (
            torch.nn.functional.silu(reference[:, plain : plain + pairs].float())
            * reference[:, plain + pairs :].float()
        )

        out = torch.empty(m, plain, device="cuda", dtype=dtype)
        # Column-offset view: leading stride is prefix + pairs, wider than pairs.
        packed = torch.empty(m, prefix + pairs, device="cuda", dtype=dtype)
        activated = packed[:, prefix:]
        assert activated.stride(0) == prefix + pairs
        assert activated.stride(0) != out.stride(0)

        gemm(a, interleaved.t(), out, swiglu_col=plain, out2=activated, **cfg)
        assert torch.equal(
            out, reference[:, :plain]
        ), f"{case['name']}: swiglu changed the plain columns"
        assert (
            checkAllclose(
                expected,
                activated.float(),
                # Median silu(gate)*up is ~4e-4 under 1/sqrt(k) inputs; atol=2**-7
                # is ~4000 ulps there and accepts a swapped pair order.
                atol=1e-6,
                rtol=2**-7,
                msg=f"fused swiglu epilogue ({case['name']})",
            )
            == 0
        )

        all_activated = torch.empty(m, pairs, device="cuda", dtype=dtype)
        gemm(a, interleaved[plain:].t(), swiglu_col=0, out2=all_activated, **cfg)
        assert torch.equal(
            all_activated, activated
        ), f"{case['name']}: swiglu_col 0 disagrees with a split"

    # Rejection cases: shapes isolate the named check; assert its message.
    cfg = {
        key: consumer_cfgs[0][key]
        for key in consumer_cfgs[0]
        if key not in ("name", "m")
    }
    m = 256
    torch.manual_seed(1)
    a = torch.randn(m, k, device="cuda", dtype=dtype) / k**0.5
    w = torch.randn(plain + 2 * pairs, k, device="cuda", dtype=dtype) / k**0.5
    interleaved = _interleave(w)
    out = torch.empty(m, plain, device="cuda", dtype=dtype)
    activated = torch.empty(m, pairs, device="cuda", dtype=dtype)
    all_activated = torch.empty(m, pairs, device="cuda", dtype=dtype)
    out_full = torch.empty(m, plain + 2 * pairs, device="cuda", dtype=dtype)

    # Partial-N: N is not tile-aligned; out/out2 match the truncated N.
    partial_n_w = interleaved[:-2]
    partial_n = partial_n_w.shape[0]
    partial_pairs = (partial_n - plain) // 2
    partial_out = torch.empty(m, plain, device="cuda", dtype=dtype)
    partial_activated = torch.empty(m, partial_pairs, device="cuda", dtype=dtype)

    # Off-grid swiglu_col: N tile-aligned, swiglu_col not a multiple of block_n.
    off_col = plain + 2
    off_pairs = (plain + 2 * pairs - off_col) // 2
    off_out = torch.empty(m, off_col, device="cuda", dtype=dtype)
    off_activated = torch.empty(m, off_pairs, device="cuda", dtype=dtype)

    # Misaligned out2: start one BF16/FP16 element past a 16-byte boundary.
    misaligned_storage = torch.empty(m * pairs + 8, device="cuda", dtype=dtype)
    misaligned = misaligned_storage[1 : 1 + m * pairs].view(m, pairs)
    assert misaligned.data_ptr() % 16 != 0

    cases = {
        "no out2": (
            lambda: gemm(a, interleaved.t(), out, swiglu_col=plain, **cfg),
            "swiglu epilogue requires out2",
        ),
        "out at swiglu_col 0": (
            lambda: gemm(
                a, interleaved[plain:].t(), out, swiglu_col=0, out2=all_activated, **cfg
            ),
            "out must be None at swiglu_col == 0",
        ),
        "out2 without swiglu_col": (
            lambda: gemm(a, w.t(), out_full, out2=all_activated, **cfg),
            "out2 requires swiglu_col",
        ),
        "partial N tile": (
            lambda: gemm(
                a,
                partial_n_w.t(),
                partial_out,
                swiglu_col=plain,
                out2=partial_activated,
                **cfg,
            ),
            "N to be a multiple of block_n",
        ),
        "swiglu_col off the tile grid": (
            lambda: gemm(
                a,
                interleaved.t(),
                off_out,
                swiglu_col=off_col,
                out2=off_activated,
                **cfg,
            ),
            "swiglu_col must be a multiple of block_n",
        ),
        "swiglu without interleave": (
            lambda: gemm(
                a,
                interleaved.t(),
                out,
                swiglu_col=plain,
                out2=activated,
                **{**cfg, "interleave": False},
            ),
            "requires interleave=True",
        ),
        "swiglu with split-K": (
            lambda: gemm(
                a,
                interleaved.t(),
                out,
                swiglu_col=plain,
                out2=activated,
                **{**cfg, "split_k": 2},
            ),
            "requires split_k == 1",
        ),
        "swiglu with bias": (
            lambda: gemm(
                a,
                interleaved.t(),
                out,
                torch.zeros(plain + 2 * pairs, device="cuda", dtype=dtype),
                swiglu_col=plain,
                out2=activated,
                **cfg,
            ),
            "does not support bias",
        ),
        "misaligned out2": (
            lambda: gemm(
                a, interleaved.t(), out, swiglu_col=plain, out2=misaligned, **cfg
            ),
            "16-byte aligned",
        ),
        "overlapping out2": (
            lambda: gemm(a, interleaved.t(), out, swiglu_col=plain, out2=a, **cfg),
            "out2 must not overlap",
        ),
    }
    for reason, (call, needle) in cases.items():
        try:
            call()
        except (ValueError, RuntimeError) as err:
            assert needle in str(err), f"{reason}: expected {needle!r} in {err!r}"
            continue
        raise AssertionError(f"TDM swiglu accepted {reason}")


def summarize(title, rows):
    df = pd.DataFrame(rows)
    if df.empty:
        return
    aiter.logger.info("%s summary (markdown):\n%s", title, df.to_markdown(index=False))


def _run_small_m_checks(all_rows=False):
    summarize(
        "small-M hgemm cases (smw / smbm)",
        [test_hgemm_small_m(*case) for case in _small_m_cases()],
    )
    if all_rows:
        summarize(
            "small-M shipped rows (smw / smbm)",
            [test_hgemm_small_m(*row) for row in _small_m_rows()],
        )
    m, n, k, name = _small_m_cases()[0]
    check_launch_stream(functools.partial(_small_m_call, name), m, n, k, "c")
    check_small_m_shipped_rows()
    check_small_m_config_validation()
    check_small_m_rejects()
    check_small_m_large_b()
    check_small_m_exact_m()
    check_small_m_layout_fallback()
    check_small_m_batched_out()
    check_small_m_unfused_bias()
    check_small_m_aot_strided_a()


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        if get_gfx_runtime() in SMALL_M_ARCHS:
            # An arch with the small-M policies and no other hgemm tests here; one
            # that gets them joins SUPPORTED_GFX and runs both below.
            torch.set_default_device("cuda")
            parser = argparse.ArgumentParser()
            parser.add_argument("--small-m-rows", action="store_true")
            _run_small_m_checks(parser.parse_known_args()[0].small_m_rows)
            return
        aiter.logger.warning(
            "flydsl hgemm unsupported on %s; skipping", get_gfx_runtime()
        )
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument(
        "-d",
        "--dtype",
        type=dtypes.str2Dtype,
        choices=[dtypes.bf16, dtypes.fp16],
        nargs="*",
        default="bf16,fp16," if get_gfx_runtime() == "gfx1250" else "bf16,",
        metavar="{bf16,fp16}",
        help="""Data type.
        e.g.: -d bf16""",
    )
    parser.add_argument(
        "-s",
        "--mnk",
        type=dtypes.str2tuple,
        nargs="*",
        default=(
            _TDM_MNK
            if get_gfx_runtime() == "gfx1250"
            else (
                _default_mnk()
                + _CONCURRENT_COPY_MNK
                + _CONCURRENT_COPY_SMALL_MNK
                + [row[:3] for row in _MEMORY_TILES]
                + _TUNED_MEMORY_MNK
                + _BAND_MNK
                + _PRESHUFFLE_MNK
            )
        ),
        help="""Shape of mnk.
        e.g.:   -s 128,4096,4096
                --mnk 32,384,7168""",
    )
    parser.add_argument("--k-stagger", type=int, nargs="*", default=[1, 3, 127])
    parser.add_argument(
        "--b-non-temporal", type=dtypes.str2bool, nargs="*", default=[False, True]
    )
    parser.add_argument(
        "--out-dtype", type=dtypes.str2Dtype, nargs="*", default="bf16,fp32,"
    )
    parser.add_argument(
        "--layout", nargs="*", choices=["nt", "nn"], default=["nt", "nn"]
    )
    parser.add_argument(
        "--bias", nargs="*", type=dtypes.str2bool, default=[False, True]
    )
    parser.add_argument(
        "--interleave", nargs="*", type=dtypes.str2bool, default=[False, True]
    )
    parser.add_argument(
        "--split-k", nargs="*", type=int, choices=range(1, 10), default=[1, 3, 8]
    )
    parser.add_argument(
        "--stages", nargs="*", type=int, choices=range(2, 10), default=[2]
    )
    parser.add_argument(
        "--small-m-rows",
        action="store_true",
        help="also run the kernel of every shipped small-M row of this arch",
    )
    args = parser.parse_args()
    if get_gfx_runtime() == "gfx1250":
        for dtype in args.dtype:
            rows = []
            for (
                (m, n, k),
                bias,
                layout,
                split_k,
                stages,
                interleave,
            ) in itertools.product(
                args.mnk,
                args.bias,
                args.layout,
                args.split_k,
                args.stages,
                args.interleave,
            ):
                # NN has no interleaved schedule; exclude it before launch.
                if layout == "nn" and interleave:
                    aiter.logger.warning(
                        "Skipping NN interleave: TDM supports interleave only for NT"
                    )
                    continue
                if _tdm_config(m, n, k, split_k, stages) is None:
                    aiter.logger.warning(
                        "Skipping unsupported TDM K partition: %s",
                        (m, n, k, split_k, stages),
                    )
                    continue
                rows.append(
                    test_hgemm_tdm(
                        m, n, k, dtype, bias, layout, split_k, stages, interleave
                    )
                )
            assert rows, "no valid TDM cases selected"
            summarize(f"TDM HGEMM {dtype}", rows)
            dispatch_rows = [
                test_hgemm_tdm_tuned(m, n, k, dtype, bias, interleave)
                for (m, n, k), bias, interleave in itertools.product(
                    args.mnk, args.bias, args.interleave
                )
                if k % 384 == 0 and m <= 257 and n % 8 == 0 and n <= 512
            ]
            summarize(f"TDM tuned dispatch {dtype}", dispatch_rows)
            precision_rows = [
                test_hgemm_tdm_fp32(m, n, k, dtype, bias)
                for (m, n, k), bias in itertools.product(args.mnk, args.bias)
                if (m, n, k) in _TDM_FP32_MNK
            ]
            summarize(f"TDM FP32 partials {dtype}", precision_rows)
            check_tdm_contracts(dtype)
            check_tdm_swiglu(dtype)
        return
    torch.set_default_device("cuda")
    wanted = set(args.mnk)
    if get_gfx_runtime() == "gfx950" and dtypes.bf16 in args.dtype:
        check_preshuffle_compiled_dispatch()
        summarize(
            "AITER BF16 preshuffle HGEMM",
            [
                test_hgemm_preshuffle(m, n, k, dtypes.bf16)
                for m, n, k in _PRESHUFFLE_MNK
                if (m, n, k) in wanted
            ],
        )

    for dtype in args.dtype:
        rows = []
        for m, n, k, policy, split_k, _tile in _all_rows():
            if (m, n, k) not in wanted:
                continue
            rows.append(test_hgemm(m, n, k, dtype, policy, split_k))
        summarize(f"flydsl_hgemm {dtype}", rows)
        rows = [
            test_hgemm_concurrent_copy(m, n, k, dtype, *tile)
            for (m, n, k), tile in itertools.chain(
                itertools.product(_CONCURRENT_COPY_MNK, _CONCURRENT_COPY_TILES),
                itertools.product(
                    _CONCURRENT_COPY_SMALL_MNK, _CONCURRENT_COPY_SMALL_TILES
                ),
            )
            if (m, n, k) in wanted
        ]
        summarize(f"flydsl_hgemm {dtype} with a concurrent copy", rows)
    for dtype, out_dtype in itertools.product(args.dtype, args.out_dtype):
        if out_dtype not in (dtype, dtypes.fp32):
            continue
        rows = [
            test_hgemm_memory(m, n, k, dtype, out_dtype, policy, split_k, stagger, nt)
            for (m, n, k, policy, split_k, _), stagger, nt in itertools.product(
                map(_unpack, _MEMORY_TILES), args.k_stagger, args.b_non_temporal
            )
            if (m, n, k) in wanted
        ]
        summarize(f"flydsl_hgemm memory {dtype} -> {out_dtype}", rows)
    for dtype in args.dtype:
        if dtype == dtypes.bf16:
            summarize(
                f"tuned hgemm memory {dtype}",
                [
                    test_hgemm_tuned_memory(m, n, k, dtype)
                    for m, n, k in _TUNED_MEMORY_MNK
                    if (m, n, k) in wanted
                ],
            )
    # the band-stream kernel is built for gfx950 with 256 CUs only
    band = (
        get_gfx_runtime() == "gfx950"
        and torch.cuda.get_device_properties(0).multi_processor_count == 256
    )
    if not band:
        aiter.logger.info("band-stream HGEMM needs gfx950 with 256 CUs: skipped")
    for dtype in args.dtype:
        if band and dtype == dtypes.bf16:
            summarize(
                "band-stream HGEMM",
                [
                    test_hgemm_band(m, n, k, dtype)
                    for m, n, k in _BAND_MNK
                    if (m, n, k) in wanted
                ],
            )
    strides = []
    if band:
        # Pinned rows: a change to the tuned tables must not send a case to torch.
        for m, n, k in (
            (16, 18432, 1536),
            (112, 20480, 7168),
            (16, 2560, 640),
            (1, 2560, 640),  # contiguous() keeps a single row's stride
        ):
            config = band_stream_config(m, n, k) or _FULL_TILE_CONFIG
            with _pinned_row(m, n, k, dtypes.bf16, config):
                strides += [
                    test_hgemm_tuned_strides(m, n, k, dtypes.bf16, layout)
                    for layout in ("ss", "st", "ts", "tt", "oo", "pp")
                ]
        check_packed_aligned()
        band_config = band_stream_config(16, 18432, 1536)
        band_config.pop("use_half_tile_interleaved")
        for config, m, n, k, kind, with_bias in (
            (_FULL_TILE_CONFIG, 16, 2560, 640, "o", True),
            (band_config, 16, 18432, 1536, "o", False),
            (_SKINNY_CONFIG, 4, 6144, 2048, "s", False),
        ):
            call = functools.partial(flydsl_hgemm, **config)
            check_launch_stream(call, m, n, k, kind, with_bias)
    else:
        strides += [
            test_hgemm_tuned_strides(m, n, k, dtypes.bf16, layout)
            for (m, n, k), layout in itertools.product(
                ((16, 18432, 1536), (112, 20480, 7168)), ("ss", "st", "ts", "tt")
            )
        ]
    summarize("tuned HGEMM strided inputs", strides)
    if get_gfx_runtime() in SMALL_M_ARCHS and dtypes.bf16 in args.dtype:
        _run_small_m_checks(args.small_m_rows)
    if band:
        check_band_rejects()
    check_hgemm_memory_options()
    check_skinny_rejects()
    check_skinny_large_weight()


if __name__ == "__main__":
    main()
