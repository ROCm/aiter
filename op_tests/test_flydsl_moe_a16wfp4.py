# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""FlyDSL-side coverage for the a16w4 (bf16 A x MXFP4 W) SiTUv2 MoE kernel.

Exercises the NEW shared a16w-mix a16w4 kernel
(``aiter/ops/flydsl/kernels/moe_2stage_a16wmix``) through the production
``fused_moe`` a16w4 path (the standard 2-stage FlyDSL dispatch:
``get_2stage_cfgs`` -> ``fused_moe_2stages`` -> the a16w4 branches of
``_flydsl_moe_stage{1,2}_impl`` -> ``flydsl_a16w4_gemm{1,2}``, built via
``compile_flydsl_moe_stage{1,2}``), in the SiTUv2 / SEPARATED bf16-activation x
mxfp4-weight configuration, against a bf16 SiTUv2 torch reference with a strict
cos/logits_diff gate.

This is the explicit FlyDSL-side test complementing the routed a16w4 rows of
``op_tests/test_moe_2stage.py``. It goes through ``fused_moe`` (or
``flydsl_a16w4_gemm1/2``), NOT the removed low-level ``compile_mixed_moe_gemm1_a16w4``
API.

Run:
    python -m pytest op_tests/test_flydsl_moe_a16wfp4.py -q
"""

import argparse
import functools
import glob
import itertools
import os
import re

import pandas as pd
import pytest
import torch
from torch.nn import functional

import aiter
from aiter import ActivationType, QuantType, dtypes
from aiter.fused_moe import (
    fused_moe,
    fused_topk,
    moe_sorting,
    swiglu,
    torch_moe_stage1,
    torch_moe_stage2,
)
from aiter.jit.utils.chip_info import get_cu_num, get_gfx, get_gfx_runtime
from aiter.ops.flydsl.kernels.moe_2stage_a16wmix import (
    flydsl_a16w4_gemm1,
    flydsl_a16w4_gemm2,
    flydsl_a16w4_moe,
)
from aiter.ops.flydsl.moe_a16w4_policy import A16W4Tiles, get_a16w4_tuned_tiles
from aiter.ops.flydsl.moe_common import GateMode
from aiter.ops.shuffle import (
    pack_int8_to_packed_int4,
    shuffle_scale,
    shuffle_scale_a16w4,
    shuffle_scale_for_int4,
    shuffle_weight,
    shuffle_weight_a16w4,
)
from aiter.test_common import benchmark, checkAllclose, run_perftest
from aiter.utility.fp4_utils import e8m0_to_f32, mxfp4_to_f32

_SKIP = pytest.mark.skipif(
    get_gfx() not in ("gfx942", "gfx950"),
    reason="CDNA (gfx942/gfx950) + FlyDSL required for a16w4 SiTUv2",
)


@pytest.mark.parametrize("stage", [1, 2])
@pytest.mark.parametrize("weight_dtype", ["fp4", "int4"])
@pytest.mark.parametrize("tile_k", [-128, 0, 16, 32, 64, 96, 192])
def test_packed_k_tile_rejected_before_stage_compile(
    monkeypatch, stage, weight_dtype, tile_k
):
    from aiter.ops.flydsl.kernels import moe_2stage_a16wmix as kernels

    def unexpected_compile(**kwargs):
        raise AssertionError("unsupported K tile reached the compiler")

    monkeypatch.setattr(kernels, "get_rocm_arch", lambda: "gfx942")
    monkeypatch.setattr(kernels, f"compile_gemm{stage}_a16w4_port", unexpected_compile)
    common = {
        "sorted_expert_ids": None,
        "cumsum_tensor": None,
        "NE": 8,
        "D_HIDDEN": 256,
        "D_INTER": 384,
        "topk": 2,
        "tile_n": 128 if stage == 1 else 256,
        "tile_k": tile_k,
        "w_dtype": weight_dtype,
    }
    with pytest.raises(ValueError, match="positive multiple of 128"):
        if stage == 1:
            kernels.flydsl_a16w4_gemm1(
                a_bf16=None,
                w1_u8=None,
                w1_scale_u8=None,
                m_indices=None,
                inter_sorted_bf16=None,
                n_tokens=3,
                **common,
            )
        else:
            kernels.flydsl_a16w4_gemm2(
                inter_sorted_bf16=None,
                w2_u8=None,
                w2_scale_u8=None,
                sorted_token_ids=None,
                sorted_weights=None,
                flat_out=None,
                M_logical=3,
                max_sorted=32,
                **common,
            )


@pytest.mark.parametrize("stage", [1, 2])
@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
@pytest.mark.parametrize("weight_dtype", ["fp4", "int4"])
@pytest.mark.parametrize("tile_k", [-128, 0, 16, 32, 64, 96, 192, 128, 256])
def test_packed_k_tile_compile_boundary(monkeypatch, stage, arch, weight_dtype, tile_k):
    from aiter.ops.flydsl.kernels.moe_2stage_a16wmix import gemm1, gemm2

    module = gemm1 if stage == 1 else gemm2

    def reached_ir_boundary(*args, **kwargs):
        raise RuntimeError("reached IR construction")

    monkeypatch.setattr(module.fx, "struct", reached_ir_boundary)
    arguments = {
        "NE": 8,
        "D_INTER": 768,
        "TILE_N": 128 if stage == 1 else 256,
        "TILE_K": tile_k,
        "w_dtype": weight_dtype,
        "rocm_arch": arch,
    }
    if stage == 1:
        compile_stage = module.compile_gemm1_a16w4_port
        arguments.update(D_HIDDEN=768, TOPK=2)
    else:
        compile_stage = module.compile_gemm2_a16w4_port
        arguments.update(N_OUT=256)
    if tile_k in (128, 256):
        with pytest.raises(RuntimeError, match="reached IR construction"):
            compile_stage(**arguments)
    else:
        with pytest.raises(ValueError, match="positive multiple of 128"):
            compile_stage(**arguments)


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
@pytest.mark.parametrize(
    "stage1_k,stage2_k",
    [(16, 128), (64, 128), (128, 16), (128, 64), (0, 128), (128, 0), (128, 128)],
)
def test_explicit_moe_k_tiles_rejected_before_sort(
    monkeypatch, arch, stage1_k, stage2_k
):
    import importlib

    from aiter.jit.utils import chip_info

    def reached_sort(*args, **kwargs):
        raise RuntimeError("reached MoE sorting")

    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: arch)
    monkeypatch.setattr(
        importlib.import_module("aiter.fused_moe"), "moe_sorting", reached_sort
    )
    arguments = {
        "hidden_states": torch.empty((3, 256), dtype=torch.bfloat16),
        "w1": torch.empty((8, 768, 128), dtype=torch.uint8),
        "w2": torch.empty((8, 256, 192), dtype=torch.uint8),
        "w1_scale": torch.empty((8, 768, 8), dtype=torch.uint8),
        "w2_scale": torch.empty((8, 256, 16), dtype=torch.uint8),
        "topk_ids": torch.zeros((3, 2), dtype=torch.int32),
        "topk_weights": torch.ones((3, 2), dtype=torch.float32),
        "swiglu_limit": 10.0,
        "tiles": A16W4Tiles(32, 128, stage1_k, 256, stage2_k),
    }
    if (stage1_k, stage2_k) == (128, 128):
        with pytest.raises(RuntimeError, match="reached MoE sorting"):
            flydsl_a16w4_moe(**arguments)
    else:
        with pytest.raises(ValueError, match="MXFP4 K tiles"):
            flydsl_a16w4_moe(**arguments)


@pytest.mark.parametrize("activation_bf16", [False, True])
def test_compile_stage1_forwards_activation_bf16(monkeypatch, activation_bf16):
    from flydsl.runtime import device

    from aiter.ops.flydsl import moe_kernels
    from aiter.ops.flydsl.kernels.moe_2stage_a16wmix import gemm1

    monkeypatch.setattr(device, "get_rocm_arch", lambda: "gfx942")
    monkeypatch.setattr(gemm1, "compile_gemm1_a16w4_port", lambda **kwargs: kwargs)
    options = {"activation_bf16": True} if activation_bf16 else {}
    compiled = moe_kernels.compile_flydsl_moe_stage1(
        model_dim=5120,
        inter_dim=384,
        experts=384,
        topk=6,
        tile_m=32,
        tile_n=128,
        tile_k=256,
        doweight_stage1=False,
        a_dtype="bf16",
        b_dtype="fp4",
        out_dtype="bf16",
        act="silu_clamped",
        **options,
    )
    assert compiled["activation_bf16"] is activation_bf16
    assert compiled["act"] == "silu_clamped"


@pytest.mark.parametrize(
    "a_dtype,b_dtype,act,activation_bf16,message",
    [
        ("bf16", "fp4", "silu", True, "activation_bf16 requires silu_clamped"),
        ("fp8", "fp4", "silu_clamped", False, "silu_clamped requires bf16 A"),
        ("bf16", "fp8", "silu_clamped", True, "silu_clamped requires bf16 A"),
    ],
)
def test_compile_stage1_rejects_unsupported_rounding(
    a_dtype, b_dtype, act, activation_bf16, message
):
    from aiter.ops.flydsl.moe_kernels import compile_flydsl_moe_stage1

    with pytest.raises(ValueError, match=message):
        compile_flydsl_moe_stage1(
            model_dim=5120,
            inter_dim=384,
            experts=384,
            topk=6,
            tile_m=32,
            tile_n=128,
            tile_k=256,
            doweight_stage1=False,
            a_dtype=a_dtype,
            b_dtype=b_dtype,
            out_dtype="bf16",
            act=act,
            activation_bf16=activation_bf16,
        )


@pytest.mark.parametrize(
    "act,activation_bf16,limit",
    [
        ("silu", False, None),
        ("silu_clamped", False, 10.0),
        ("silu_clamped", True, 10.0),
    ],
)
def test_runtime_stage1_forwards_activation_bf16(
    monkeypatch, act, activation_bf16, limit
):
    from aiter.ops.flydsl import moe_kernels
    from aiter.ops.flydsl.kernels import moe_2stage_a16wmix

    captured = {}

    def capture_launch(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(moe_2stage_a16wmix, "flydsl_a16w4_gemm1", capture_launch)
    options = {"activation_bf16": True} if activation_bf16 else {}
    output = moe_kernels.flydsl_moe_stage1(
        a=torch.empty((1, 5120), dtype=torch.bfloat16, device="cpu"),
        w1=torch.empty((2, 768, 2560), dtype=torch.uint8, device="cpu"),
        sorted_token_ids=torch.zeros(32, dtype=torch.int32, device="cpu"),
        sorted_expert_ids=torch.zeros(1, dtype=torch.int32, device="cpu"),
        num_valid_ids=torch.ones(1, dtype=torch.int32, device="cpu"),
        tile_m=32,
        tile_n=128,
        tile_k=256,
        a_dtype="bf16",
        b_dtype="fp4",
        out_dtype="bf16",
        act=act,
        swiglu_limit=limit,
        **options,
    )
    assert captured["activation_bf16"] is activation_bf16
    assert captured["act"] == act
    assert captured["swiglu_limit"] == (float("inf") if limit is None else limit)
    assert output is captured["inter_sorted_bf16"]
    assert output.shape == (32, 384)


@pytest.mark.parametrize("limit", [None, 0.0, -1.0, float("nan")])
def test_runtime_stage1_rejects_invalid_clamp(limit):
    from aiter.ops.flydsl.moe_kernels import flydsl_moe_stage1

    with pytest.raises(ValueError, match="silu_clamped requires swiglu_limit > 0"):
        flydsl_moe_stage1(
            None,
            None,
            None,
            None,
            None,
            a_dtype="bf16",
            b_dtype="fp4",
            act="silu_clamped",
            activation_bf16=True,
            swiglu_limit=limit,
        )


def test_a16w4_policy_csv_validation(tmp_path):
    from aiter.ops.flydsl import moe_a16w4_policy as policy

    path = tmp_path / "tiles.csv"
    assert policy._load_tuned_tiles(path) == {}
    source = (
        policy.Path(policy.__file__).resolve().parents[2]
        / "configs"
        / "tuned_flydsl_moe_a16w4.csv"
    ).read_text(encoding="utf-8")
    path.write_text(source, encoding="utf-8")
    assert policy._load_tuned_tiles(path) == policy._TUNED_TILES
    path.write_text(
        source.rstrip("\r\n") + "\n" + source.splitlines()[1] + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate"):
        policy._load_tuned_tiles(path)
    path.write_text(source.replace("silu_clamped", "silu"), encoding="utf-8")
    with pytest.raises(ValueError, match="semantics"):
        policy._load_tuned_tiles(path)


def test_a16w4_policy_optional_stage1_columns(tmp_path):
    from aiter.ops.flydsl import moe_a16w4_policy as policy

    header = (
        "gfx,cu_num,token,hidden_dim,inter_dim,logical_inter,experts,topk,"
        "swiglu_limit,act,activation_bf16,w_dtype,w_layout,block_m,stage1_n,"
        "stage1_k,stage2_n,stage2_k,reuse_lds"
    )
    row = "gfx942,304,1,5120,384,288,384,6,10.0,silu_clamped,1,fp4,standard,16,32,128,256,128,0"
    path = tmp_path / "tiles.csv"
    path.write_text(f"{header}\n{row}\n", encoding="utf-8")
    (legacy,) = policy._load_tuned_tiles(path).values()
    assert (legacy.stage1_k_wave, legacy.stage1_prefetch) == (1, 1)
    path.write_text(
        f"{header},stage1_k_wave,stage1_prefetch\n{row},2,3\n", encoding="utf-8"
    )
    (tiles,) = policy._load_tuned_tiles(path).values()
    assert tiles == policy.A16W4Tiles(16, 32, 128, 256, 128, False, 2, 3)
    for k_wave, prefetch in (("3", "1"), ("2", "0"), ("1", "5")):
        path.write_text(
            f"{header},stage1_k_wave,stage1_prefetch\n{row},{k_wave},{prefetch}\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="semantics"):
            policy._load_tuned_tiles(path)


def test_a16w4_policy_decode_entry_and_boundaries(monkeypatch):
    from aiter.jit.utils import chip_info
    from aiter.ops.flydsl import moe_a16w4_policy as policy

    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: "gfx942")
    monkeypatch.setattr(chip_info, "get_cu_num", lambda: 304)
    for token_num in (1, 2, 7, 8, 9, 31, 32, 33, 1024, 4096):
        selected = policy.get_a16w4_tuned_tiles(
            token_num,
            5120,
            384,
            288,
            384,
            6,
            act="silu_clamped",
            activation_bf16=True,
            swiglu_limit=10.0,
        )
        expected = {
            1: policy.A16W4Tiles(16, 32, 128, 256, 128, False, 4, 1),
            8: policy.A16W4Tiles(16, 64, 256, 128, 128, True, 1, 4),
            32: policy.A16W4Tiles(16, 32, 128, 128, 128, True, 2, 3),
        }.get(token_num)
        assert selected == expected


def test_a16w4_policy_preserves_unvalidated_fallback(monkeypatch):
    from aiter.jit.utils import chip_info
    from aiter.ops.flydsl import moe_a16w4_policy as policy

    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: "gfx942")
    monkeypatch.setattr(chip_info, "get_cu_num", lambda: 304)
    monkeypatch.setattr(policy, "_TUNED_TILES", {})
    assert (
        policy.get_a16w4_tuned_tiles(
            8,
            5120,
            384,
            288,
            384,
            6,
            act="silu_clamped",
            activation_bf16=True,
            swiglu_limit=10.0,
        )
        is None
    )


def test_a16w4_policy_matches_full_shape_and_semantics(monkeypatch):
    from aiter.jit.utils import chip_info
    from aiter.ops.flydsl import moe_a16w4_policy as policy

    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: "gfx942")
    monkeypatch.setattr(chip_info, "get_cu_num", lambda: 304)
    tiles = policy.A16W4Tiles(16, 64, 128, 256, 128)
    monkeypatch.setattr(
        policy,
        "_TUNED_TILES",
        {("gfx942", 304, 8, 5120, 384, 288, 384, 6, True, 10.0): tiles},
    )
    arguments = {
        "token_num": 8,
        "model_dim": 5120,
        "inter_dim": 384,
        "logical_inter_dim": 288,
        "experts": 384,
        "topk": 6,
        "act": "silu_clamped",
        "activation_bf16": True,
        "swiglu_limit": 10.0,
    }
    assert policy.get_a16w4_tuned_tiles(**arguments) == tiles
    for changes in (
        {"token_num": 7},
        {"token_num": 9},
        {"model_dim": 4096},
        {"inter_dim": 512},
        {"logical_inter_dim": 384},
        {"experts": 128},
        {"topk": 8},
        {"swiglu_limit": 7.0},
        {"activation_bf16": False},
        {"act": "silu"},
        {"w_dtype": "int4"},
        {"w_layout": "guinterleave"},
    ):
        assert policy.get_a16w4_tuned_tiles(**(arguments | changes)) is None
    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: "gfx950")
    assert policy.get_a16w4_tuned_tiles(**arguments) is None
    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: "gfx942")
    monkeypatch.setattr(chip_info, "get_cu_num", lambda: 80)
    assert policy.get_a16w4_tuned_tiles(**arguments) is None


def test_a16w4_policy_80cu_default_false(monkeypatch):
    from aiter.jit.utils import chip_info
    from aiter.ops.flydsl import moe_a16w4_policy as policy

    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: "gfx942")
    monkeypatch.setattr(chip_info, "get_cu_num", lambda: 80)

    expected = {
        1: policy.A16W4Tiles(16, 32, 128, 128, 128, True, 4, 1),
        2: policy.A16W4Tiles(16, 32, 128, 256, 128, False, 4, 1),
        4: policy.A16W4Tiles(16, 64, 256, 128, 128, True, 1, 4),
        8: policy.A16W4Tiles(16, 64, 128, 128, 128, True, 1, 3),
    }

    for token_num, tiles in expected.items():
        selected = policy.get_a16w4_tuned_tiles(
            token_num,
            5120,
            640,
            576,
            384,
            6,
            act="silu_clamped",
            activation_bf16=False,
            swiglu_limit=10.0,
        )
        assert selected == tiles, f"token={token_num}"

    # True must not borrow False rows
    for token_num in expected:
        assert (
            policy.get_a16w4_tuned_tiles(
                token_num,
                5120,
                640,
                576,
                384,
                6,
                act="silu_clamped",
                activation_bf16=True,
                swiglu_limit=10.0,
            )
            is None
        )

    # Wrong geometry for 80CU false falls back
    assert (
        policy.get_a16w4_tuned_tiles(
            1,
            5120,
            384,
            288,
            384,
            6,
            act="silu_clamped",
            activation_bf16=False,
            swiglu_limit=10.0,
        )
        is None
    )

    # Wrong CU count for false geometry falls back
    monkeypatch.setattr(chip_info, "get_cu_num", lambda: 304)
    assert (
        policy.get_a16w4_tuned_tiles(
            1,
            5120,
            640,
            576,
            384,
            6,
            act="silu_clamped",
            activation_bf16=False,
            swiglu_limit=10.0,
        )
        is None
    )

    # Wrong arch falls back
    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(chip_info, "get_cu_num", lambda: 80)
    assert (
        policy.get_a16w4_tuned_tiles(
            1,
            5120,
            640,
            576,
            384,
            6,
            act="silu_clamped",
            activation_bf16=False,
            swiglu_limit=10.0,
        )
        is None
    )


@pytest.mark.parametrize(
    "block_m,tile_n,required", [(128, 256, 131072), (256, 128, 131072)]
)
def test_stage2_rejects_oversized_lds(block_m, tile_n, required):
    from aiter.ops.flydsl.kernels.moe_2stage_a16wmix import compile_gemm2_a16w4_port

    with pytest.raises(NotImplementedError, match=f"requires {required} LDS bytes"):
        compile_gemm2_a16w4_port(
            BM=block_m,
            NE=384,
            N_OUT=5120,
            D_INTER=384,
            TILE_N=tile_n,
            TILE_K=128,
            rocm_arch="gfx942",
            reuse_lds=True,
        )


def test_default_shared_tile_n_bounds():
    from aiter.ops.flydsl.kernels.moe_2stage_a16wmix import (
        a16w4_default_shared_tile_n,
    )

    # MiniMax-M3.1 TP4: stage-1 N 768 (step 32 at k_wave 2), stage-2 N 6144 (step 64).
    assert a16w4_default_shared_tile_n(128, 768, step=32) == 32
    assert a16w4_default_shared_tile_n(256, 6144, step=64) == 64
    # tile_n / 4 (64) is above N: the search starts at N.
    assert a16w4_default_shared_tile_n(256, 32, step=32) == 32
    # 64 does not divide 160: the search goes up to the next divisor.
    assert a16w4_default_shared_tile_n(256, 160, step=32) == 160
    for n in (0, 48, 100):
        with pytest.raises(ValueError, match="positive multiple of 32"):
            a16w4_default_shared_tile_n(256, n, step=32)


def test_stage1_shared_rejects_oversized_lds():
    from aiter.ops.flydsl.kernels.moe_2stage_a16wmix import compile_gemm1_a16w4_port

    # 1 K-wave x 2 stages x 256 rows x 512 K x 2 bytes.
    with pytest.raises(NotImplementedError, match="requires 524288 LDS bytes"):
        compile_gemm1_a16w4_port(
            BM=16,
            D_HIDDEN=6144,
            D_INTER=768,
            NE=128,
            TOPK=4,
            TILE_N=128,
            TILE_K=256,
            rocm_arch="gfx950",
            shared_tile_n=64,
            shared_tile_m=256,
            shared_tile_k=512,
            shared_k_wave=1,
        )


def test_stage2_shared_rejects_oversized_lds():
    from aiter.ops.flydsl.kernels.moe_2stage_a16wmix import compile_gemm2_a16w4_port

    # 256 x 256 bf16 A tile + 256 x 512 fp32 accumulator tile.
    with pytest.raises(NotImplementedError, match="requires 655360 LDS bytes"):
        compile_gemm2_a16w4_port(
            BM=16,
            NE=128,
            N_OUT=6144,
            D_INTER=768,
            TILE_N=256,
            TILE_K=128,
            rocm_arch="gfx950",
            shared_tile_n=512,
            shared_tile_m=256,
            shared_tile_k=256,
        )


@pytest.mark.parametrize(
    "arch,weight_dtype,epilog",
    [
        ("gfx950", "fp4", "atomic"),
        ("gfx942", "bf16", "atomic"),
        ("gfx942", "int4", "atomic"),
        ("gfx942", "fp4", "reduce"),
    ],
)
def test_stage2_reuse_rejects_unqualified_modes(arch, weight_dtype, epilog):
    from aiter.ops.flydsl.kernels.moe_2stage_a16wmix import compile_gemm2_a16w4_port

    with pytest.raises(NotImplementedError, match="gfx942 fp4 atomic"):
        compile_gemm2_a16w4_port(
            BM=32,
            NE=8,
            N_OUT=256,
            D_INTER=384,
            TILE_N=256,
            TILE_K=128,
            rocm_arch=arch,
            w_dtype=weight_dtype,
            epilog=epilog,
            topk=6,
            reuse_lds=True,
        )


def test_stage2_lds_variants_have_distinct_cache_keys():
    # FlyDSL >= 0.5.0 keys its cache on the traced IR, so the key is taken from
    # a launch stopped at it (nothing is compiled or run).
    from aiter.aot.flydsl.dry_run import dry_run
    from aiter.aot.flydsl.replay import identified_kernels
    from aiter.ops.flydsl.kernels.moe_2stage_a16wmix import compile_gemm2_a16w4_port

    keys = []
    with dry_run("gfx942", 304):
        for reuse in (False, True):
            launcher = compile_gemm2_a16w4_port(
                BM=32,
                NE=384,
                N_OUT=5120,
                D_INTER=384,
                TILE_N=256,
                TILE_K=128,
                rocm_arch="gfx942",
                reuse_lds=reuse,
            )
            with identified_kernels() as launched:
                launcher(0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, torch.cuda.current_stream())
            keys.append(launched)
    assert keys[0] and keys[1] and keys[0].isdisjoint(keys[1])


@pytest.mark.parametrize(
    "arch,epilog,shared_tile_n,reuse",
    [
        ("gfx942", "atomic", None, True),
        ("gfx942", "reduce", None, False),
        ("gfx942", "atomic", 256, False),
        ("gfx950", "atomic", None, False),
    ],
)
def test_stage2_reuse_lds_default(arch, epilog, shared_tile_n, reuse):
    # reuse_lds=None must trace to the kernel of an explicit reuse_lds=True on gfx942
    # fp4 atomic, and to that of reuse_lds=False elsewhere. The cache key covers the
    # kernel name and its LDS allocation; nothing is compiled or run.
    from aiter.aot.flydsl.dry_run import dry_run
    from aiter.aot.flydsl.replay import identified_kernels
    from aiter.ops.flydsl.kernels.moe_2stage_a16wmix import compile_gemm2_a16w4_port

    shared_args = () if shared_tile_n is None else (0, 0, 0)

    def kernels(reuse_lds):
        launcher = compile_gemm2_a16w4_port(
            BM=32,
            NE=384,
            N_OUT=5120,
            D_INTER=384,
            TILE_N=256,
            TILE_K=128,
            rocm_arch=arch,
            epilog=epilog,
            topk=6,
            reuse_lds=reuse_lds,
            shared_tile_n=shared_tile_n,
        )
        with identified_kernels() as launched:
            launcher(
                *(0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0),
                *shared_args,
                torch.cuda.current_stream(),
            )
        return launched

    with dry_run(arch, 304 if arch == "gfx942" else 256):
        default = kernels(None)
        assert default and default == kernels(reuse)
        if reuse:
            assert default.isdisjoint(kernels(False))


def _cos_diff(x, y):
    x, y = x.double(), y.double()
    denom = (x * x + y * y).sum()
    return float(1 - 2 * (x * y).sum() / denom)


def _quantize_mxfp4_by_expert(weight):
    experts, rows, columns = weight.shape
    packed = torch.empty(
        (experts, rows, columns // 2), dtype=torch.uint8, device=weight.device
    )
    scales = torch.empty(
        (experts, rows, columns // 32), dtype=torch.uint8, device=weight.device
    )
    quantize = aiter.get_torch_quant(QuantType.per_1x32)
    for expert in range(experts):
        expert_packed, expert_scales = quantize(
            weight[expert], quant_dtype=dtypes.fp4x2
        )
        packed[expert].copy_(expert_packed.view(torch.uint8).reshape(rows, -1))
        scales[expert].copy_(expert_scales.view(torch.uint8).reshape(rows, -1))
    return packed.view(dtypes.fp4x2), scales.flatten(0, 1).view(dtypes.fp8_e8m0)


@pytest.mark.parametrize("token", [1, 16, 32])
@pytest.mark.parametrize("situ_beta,situ_linear_beta", [(1.0, 1.0), (4.0, 25.0)])
@pytest.mark.parametrize(
    "shuffled,both_shuffled", [(False, False), (True, True), (True, False)]
)
@pytest.mark.parametrize(
    "kernel,flat",
    [
        ("_ZN5aiter46fmoe_bf16_pertokenMXfp4_g1u1_flat_situv2_16x32E", 1),
        ("_ZN5aiter52fmoe_bf16_pertokenMXfp4_g1u1_emsort_vs_situv2_16x128E", 2),
    ],
)
def test_situv2_tuned_asm_weight_layout(
    monkeypatch,
    token,
    situ_beta,
    situ_linear_beta,
    shuffled,
    both_shuffled,
    kernel,
    flat,
):
    import aiter.fused_moe as moe

    monkeypatch.setenv("AITER_BYPASS_TUNE_CONFIG", "0")
    monkeypatch.setattr(moe, "get_gfx", lambda: "gfx950")
    monkeypatch.setattr(moe, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(moe, "get_cu_num", lambda: 256)
    key = (
        "gfx950",
        256,
        token,
        3584,
        384,
        896,
        16,
        str(ActivationType.Situv2),
        str(dtypes.bf16),
        str(dtypes.bf16),
        str(dtypes.fp4x2),
        str(QuantType.per_1x32),
        True,
        False,
    )
    monkeypatch.setattr(
        moe,
        "cfg_2stages",
        (
            {
                key: {
                    "block_m": 16,
                    "ksplit": 0,
                    "kernelName1": kernel,
                    "kernelName2": "",
                    "run_1stage": True,
                    "xbf16": 1,
                    "flat": flat,
                }
            },
            {},
        ),
    )
    moe.get_2stage_cfgs.cache_clear()
    try:
        dispatch = functools.partial(
            moe.get_2stage_cfgs,
            token,
            3584,
            384,
            896,
            16,
            dtypes.bf16,
            dtypes.bf16,
            dtypes.fp4x2,
            QuantType.per_1x32,
            True,
            ActivationType.Situv2,
            False,
            0,
            0,
            is_shuffled=shuffled,
            opus_weights_shuffled=both_shuffled,
            gate_mode=GateMode.SEPARATED.value,
            gate_up_interleave=False if shuffled else None,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
        )
        if shuffled and not both_shuffled:
            with pytest.raises(ValueError, match="both w1 and w2"):
                dispatch()
            return
        if not shuffled and (situ_beta, situ_linear_beta) != (4.0, 25.0):
            with pytest.raises(ValueError, match="fixed beta"):
                dispatch()
            return
        selected = dispatch()
        if shuffled:
            assert selected.run_1stage is False
            assert selected.stage1.func is moe._flydsl_stage1_wrapper
            assert selected.stage2.func is moe._flydsl_stage2_wrapper
            assert selected.stage1.keywords["activation"] == ActivationType.Situv2
            assert "abf16_wfp4" in selected.stage1.keywords["kernelName"]
            for options in (
                {"gate_mode": GateMode.INTERLEAVE.value},
                {"gate_up_interleave": True},
            ):
                with pytest.raises(ValueError, match="separated"):
                    dispatch(**options)
        else:
            assert selected.run_1stage
            assert selected.stage1.func is moe.fused_moe_1stage
            assert selected.stage1.keywords["kernelName"] == kernel
    finally:
        moe.get_2stage_cfgs.cache_clear()


@pytest.mark.parametrize("token", [1, 16, 32, 64, 128])
@pytest.mark.parametrize("inter_dim", [384, 512])
def test_situv2_real_csv_preserves_compatible_rows(monkeypatch, token, inter_dim):
    from pathlib import Path

    import aiter.fused_moe as moe

    path = (
        Path(moe.__file__).parent / "configs/model_configs/kimik3_a16w4_tuned_fmoe.csv"
    )
    monkeypatch.setenv("AITER_CONFIG_FMOE", str(path))
    monkeypatch.setenv("AITER_BYPASS_TUNE_CONFIG", "0")
    monkeypatch.setattr(moe, "get_gfx", lambda: "gfx950")
    monkeypatch.setattr(moe, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(moe, "get_cu_num", lambda: 256)
    monkeypatch.setattr(moe, "cfg_2stages", None)
    moe.get_2stage_cfgs.cache_clear()
    try:
        selected = moe.get_2stage_cfgs(
            token,
            3584,
            inter_dim,
            896,
            16,
            dtypes.bf16,
            dtypes.bf16,
            dtypes.fp4x2,
            QuantType.per_1x32,
            True,
            ActivationType.Situv2,
            False,
            0,
            0,
            is_shuffled=True,
            opus_weights_shuffled=True,
            gate_mode=GateMode.SEPARATED.value,
            gate_up_interleave=False,
            situ_beta=4.0,
            situ_linear_beta=25.0,
        )
        assert not selected.run_1stage
        assert selected.stage1.func is moe._flydsl_stage1_wrapper
        assert selected.stage2.func is moe._flydsl_stage2_wrapper
        if token >= 64 or inter_dim == 512:
            rows = pd.read_csv(path)
            row = rows[
                (rows["token"] == token) & (rows["inter_dim"] == inter_dim)
            ].iloc[0]
            assert selected.stage1.keywords["kernelName"] == row["kernelName1"]
            assert selected.stage2.keywords["kernelName"] == row["kernelName2"]
            assert selected.block_m == row["block_m"]
    finally:
        moe.get_2stage_cfgs.cache_clear()


@pytest.mark.parametrize("situ_beta,situ_linear_beta", [(1.0, 1.0), (4.0, 25.0)])
def test_situv2_runtime_betas_reach_a16w4(monkeypatch, situ_beta, situ_linear_beta):
    from aiter.ops.flydsl import moe_kernels
    from aiter.ops.flydsl.kernels import moe_2stage_a16wmix

    captured = {}
    monkeypatch.setattr(
        moe_2stage_a16wmix,
        "flydsl_a16w4_gemm1",
        lambda **kwargs: captured.update(kwargs),
    )
    moe_kernels.flydsl_moe_stage1(
        a=torch.empty((1, 256), dtype=torch.bfloat16, device="cpu"),
        w1=torch.empty((2, 256, 128), dtype=torch.uint8, device="cpu"),
        sorted_token_ids=torch.zeros(32, dtype=torch.int32, device="cpu"),
        sorted_expert_ids=torch.zeros(1, dtype=torch.int32, device="cpu"),
        num_valid_ids=torch.ones(1, dtype=torch.int32, device="cpu"),
        tile_m=32,
        tile_n=128,
        tile_k=256,
        a_dtype="bf16",
        b_dtype="fp4",
        out_dtype="bf16",
        act="situv2",
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
    )
    assert captured["act"] == "situv2"
    assert captured["situ_beta"] == situ_beta
    assert captured["situ_linear_beta"] == situ_linear_beta


@_SKIP
def test_mxfp4_reference_chunking_is_exact():
    torch.manual_seed(31)
    weight = torch.randn((4, 256, 384), dtype=torch.bfloat16, device="cuda")
    expected, expected_scales = aiter.get_torch_quant(QuantType.per_1x32)(
        weight, quant_dtype=dtypes.fp4x2
    )
    actual, actual_scales = _quantize_mxfp4_by_expert(weight)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(
        actual_scales.view(torch.uint8), expected_scales.view(torch.uint8)
    )


@_SKIP
@pytest.mark.parametrize("model_dim,inter_dim", [(3584, 512), (3584, 384)])
@pytest.mark.parametrize("token", [1, 16, 128])
# (1,1) = plain tanh; (4,25) = kimi-k3 production betas, which exercise the
# runtime situ_beta/situ_linear_beta f32 args (beta is NOT a compile key, so this
# adds no extra kernel compiles).
@pytest.mark.parametrize("situ_beta,situ_linear_beta", [(1.0, 1.0), (4.0, 25.0)])
def test_flydsl_a16wfp4_situv2_e2e(
    model_dim, inter_dim, token, situ_beta, situ_linear_beta
):
    """a16w4 SiTUv2 SEPARATED end-to-end through fused_moe vs a bf16 SiTUv2 ref."""
    E, topk = 896, 16
    dtype = dtypes.bf16
    torch.manual_seed(0)
    torch.cuda.manual_seed(0)

    inp = torch.randn((token, model_dim), dtype=dtype, device="cuda")
    w1 = torch.randn((E, inter_dim * 2, model_dim), dtype=dtype, device="cuda")
    w2 = torch.randn((E, model_dim, inter_dim), dtype=dtype, device="cuda")
    score = torch.randn((token, E), dtype=dtype, device="cuda")
    topk_weights, topk_ids = fused_topk(inp, score, topk, True)

    w1_qt, w1_scale = _quantize_mxfp4_by_expert(w1)
    w2_qt, w2_scale = _quantize_mxfp4_by_expert(w2)
    del w1, w2
    w1_qt = w1_qt.view(E, inter_dim * 2, model_dim // 2)
    w2_qt = w2_qt.view(E, model_dim, inter_dim // 2)
    w1_scale_e = w1_scale.view(E, inter_dim * 2, model_dim // 32)
    w2_scale_e = w2_scale.view(E, model_dim, inter_dim // 32)

    # bf16 SiTUv2 SEPARATED reference
    o1 = torch_moe_stage1(
        inp.to(dtype),
        w1_qt.view(dtypes.fp4x2),
        w2_qt.view(dtypes.fp4x2),
        topk_weights,
        topk_ids,
        dtype=dtype,
        activation=ActivationType.Situv2,
        quant_type=QuantType.per_1x32,
        a1_scale=None,
        w1_scale=w1_scale_e,
        doweight=False,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
    )
    ref = torch_moe_stage2(
        o1.view(token, topk, inter_dim),
        w1_qt.view(dtypes.fp4x2),
        w2_qt.view(dtypes.fp4x2),
        topk_weights,
        topk_ids,
        dtype=dtype,
        quant_type=QuantType.per_1x32,
        w2_scale=w2_scale_e,
        a2_scale=None,
        doweight=True,
    )

    # caller contract: standard GGUU (separated gate/up) W1 layout, matching main
    w1_gui = shuffle_weight_a16w4(w1_qt, 16, False)
    w2_gui = shuffle_weight_a16w4(w2_qt, 16, False)
    w1_scale_gui = shuffle_scale_a16w4(w1_scale, E, False)
    w2_scale_gui = shuffle_scale_a16w4(w2_scale, E, False)

    import aiter.fused_moe as moe

    metadata = moe.get_2stage_cfgs(
        moe.get_padded_M(token),
        model_dim,
        inter_dim,
        E,
        topk,
        dtype,
        dtypes.bf16,
        dtypes.fp4x2,
        QuantType.per_1x32,
        True,
        ActivationType.Situv2,
        False,
        0,
        0,
        is_shuffled=True,
        opus_weights_shuffled=True,
        gate_mode=GateMode.SEPARATED.value,
        gate_up_interleave=False,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
    )
    assert not metadata.run_1stage
    assert metadata.stage1.func is moe._flydsl_stage1_wrapper
    assert metadata.stage2 is not None

    out = fused_moe(
        inp,
        w1_gui,
        w2_gui,
        topk_weights,
        topk_ids,
        w1_scale=w1_scale_gui,
        w2_scale=w2_scale_gui,
        quant_type=QuantType.per_1x32,
        activation=ActivationType.Situv2,
        doweight_stage1=False,
        gate_mode=GateMode.SEPARATED.value,
        beta=situ_beta,
        linear_beta=situ_linear_beta,
    )

    assert not out.isnan().any().item(), "a16w4 SiTUv2 output contains NaN"
    ld = _cos_diff(ref.float(), out.float())
    assert ld < 1e-2, f"a16w4 SiTUv2 cos/logits_diff too large: {ld:.3e}"


def _stage1_reference(hidden, weight, expert_ids, limit, activation_bf16):
    projected = torch.empty(
        (hidden.shape[0], expert_ids.shape[1], weight.shape[1]),
        dtype=torch.float32,
        device=hidden.device,
    )
    for expert in range(weight.shape[0]):
        token_ids, slots = torch.where(expert_ids == expert)
        projected[token_ids, slots] = (
            hidden[token_ids].float() @ weight[expert].float().T
        )
    if activation_bf16:
        projected = projected.to(torch.bfloat16).float()
    gate, up = projected.chunk(2, dim=-1)
    return (functional.silu(gate.clamp(max=limit)) * up.clamp(-limit, limit)).to(
        torch.bfloat16
    )


@benchmark()
def benchmark_stage1_clamped_silu(
    token,
    model_dim,
    inter_dim,
    experts,
    topk,
    weight_dtype,
    activation_bf16,
    logical_inter=0,
    dtype=dtypes.bf16,
):
    """Measure useful FLOPs and unique routed-expert bytes, not DRAM counters.

    DeepSeek-V4.1-Flash TP8: H=5120, I=2304/8=288 padded to 384,
    E=384, topk=6. Zero-pad gate and up separately before packing weights.

    Compare using two bf16 relative ULPs plus 0.002 row RMS for cancellation.
    Different f32 GEMM reduction orders can straddle a bf16 rounding midpoint.
    Rounding before activation and on output can each contribute one ULP.
    """
    assert dtype == dtypes.bf16
    assert 0 <= logical_inter <= inter_dim
    assert 0 < topk <= experts
    torch.manual_seed(17)
    hidden = torch.randn((token, model_dim), dtype=dtype, device="cuda")
    weight = torch.randn(
        (experts, 2 * inter_dim, model_dim),
        dtype=dtype,
        device=hidden.device,
    )
    if logical_inter:
        weight[:, logical_inter:inter_dim] = 0
        weight[:, inter_dim + logical_inter :] = 0
    scores = torch.randn((token, experts), device=hidden.device)
    routing_ids = scores.topk(topk, dim=-1).indices.to(torch.int32)
    routing_weights = torch.rand((token, topk), device=hidden.device)
    routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
    if weight_dtype == "fp4":
        quantize = aiter.get_torch_quant(QuantType.per_1x32)
        packed, scales = quantize(weight, quant_dtype=dtypes.fp4x2)
        packed = packed.view(experts, 2 * inter_dim, model_dim // 2)
        scales = scales.view(experts, 2 * inter_dim, model_dim // 32)
        reference_weight = (
            (
                mxfp4_to_f32(packed).view(experts, 2 * inter_dim, -1, 32)
                * e8m0_to_f32(scales).unsqueeze(-1)
            )
            .reshape_as(weight)
            .to(torch.bfloat16)
        )
        shuffled_weight = shuffle_weight_a16w4(packed, 16, False)
        shuffled_scale = shuffle_scale_a16w4(
            scales.reshape(-1, scales.shape[-1]), experts, False
        )
    else:
        from aiter.ops.shuffle import shuffle_weight

        reference_weight = weight
        shuffled_weight = shuffle_weight(weight, (16, 16))
        shuffled_scale = torch.empty(0, dtype=torch.uint8, device=hidden.device)
    block_m = 32
    sorted_ids, _, sorted_experts, cumsum, _ = moe_sorting(
        routing_ids,
        routing_weights,
        experts,
        model_dim,
        dtypes.bf16,
        block_m,
    )
    sorted_size = sorted_experts.numel() * block_m
    guard = 64
    canary = -123.0
    storage = torch.full(
        (sorted_size * inter_dim + 2 * guard,),
        canary,
        dtype=torch.bfloat16,
        device=hidden.device,
    )
    output = storage[guard:-guard].view(sorted_size, inter_dim)
    valid_size = int(cumsum[0])
    packed_ids = sorted_ids[:valid_size].long()
    token_ids = packed_ids & 0x00FFFFFF
    slots = packed_ids >> 24
    valid = token_ids < token
    valid_positions = torch.arange(valid_size, device=hidden.device)[valid]
    padded = torch.ones(sorted_size, device=hidden.device, dtype=torch.bool)
    padded[valid_positions] = False
    launch = functools.partial(
        flydsl_a16w4_gemm1,
        a_bf16=hidden,
        w1_u8=shuffled_weight.view(torch.uint8),
        w1_scale_u8=shuffled_scale.view(torch.uint8),
        sorted_expert_ids=sorted_experts,
        cumsum_tensor=cumsum,
        m_indices=sorted_ids,
        inter_sorted_bf16=output,
        n_tokens=token,
        NE=experts,
        D_HIDDEN=model_dim,
        D_INTER=inter_dim,
        topk=topk,
        tile_m=block_m,
        tile_n=128,
        tile_k=256,
        act="silu_clamped",
        activation_bf16=activation_bf16,
        w_dtype=weight_dtype,
    )
    candidates = {"flydsl": launch}
    result = {"gfx": get_gfx()}
    flops = 4 * token * topk * model_dim * inter_dim
    active_experts = routing_ids.unique().numel()
    nbytes = (
        hidden.nbytes
        + active_experts * (shuffled_weight.nbytes + shuffled_scale.nbytes) // experts
        + token * topk * inter_dim * output.element_size()
    )
    for name, candidate in candidates.items():
        max_normalized_error = 0.0
        for limit in (10.0, 2.0, float("inf"), 10.0):
            reference = _stage1_reference(
                hidden, reference_weight, routing_ids, limit, activation_bf16
            )
            candidate(swiglu_limit=limit)
            torch.cuda.synchronize()
            actual = output[valid_positions]
            expected = reference[token_ids[valid], slots[valid]]
            assert torch.isfinite(actual).all().item()
            rms = (
                expected.float()
                .square()
                .mean(dim=-1, keepdim=True)
                .sqrt()
                .clamp_min(1e-6)
            )
            error = checkAllclose(
                expected.float() / rms,
                actual.float() / rms,
                rtol=2 * torch.finfo(dtype).eps,
                atol=0.002,
                msg=f"{name}: clamped SiLU limit={limit}",
            )
            max_normalized_error = max(
                max_normalized_error,
                ((expected.float() - actual.float()).abs() / rms).max().item(),
            )
            assert error == 0, error
            assert (storage[:guard] == canary).all().item()
            assert (storage[-guard:] == canary).all().item()
            assert (output[padded] == canary).all().item()
            if logical_inter:
                assert (actual[:, logical_inter:] == 0).all().item()
            if limit == float("inf") and not activation_bf16:
                candidate(act="silu", swiglu_limit=float("inf"))
                torch.testing.assert_close(
                    output[valid_positions], actual, rtol=0, atol=0
                )
        for invalid_limit in (0.0, -1.0, float("nan")):
            with pytest.raises(ValueError, match="swiglu_limit > 0"):
                candidate(swiglu_limit=invalid_limit)
        _, latency = run_perftest(candidate, swiglu_limit=10.0)
        result[f"{name} us"] = latency
        result[f"{name} TFLOPS"] = flops / latency / 1e6
        result[f"{name} TB/s"] = nbytes / latency / 1e6
        result[f"{name} err"] = error
        result[f"{name} max normalized err"] = max_normalized_error
    return result


@_SKIP
@pytest.mark.parametrize("token", [1, 8, 31, 32, 33, 65])
@pytest.mark.parametrize("activation_bf16", [False, True])
def test_stage1_clamped_silu(token, activation_bf16):
    result = benchmark_stage1_clamped_silu(
        token, 256, 256, 8, 6, "fp4", activation_bf16, logical_inter=192
    )
    aiter.logger.info(
        "Clamped SiLU stage1 summary (markdown):\n%s",
        pd.DataFrame([result]).to_markdown(index=False),
    )


@pytest.mark.parametrize(
    "prefetch,arch,weight_dtype",
    [
        (0, "gfx942", "fp4"),
        (5, "gfx942", "fp4"),
        (2, "gfx950", "fp4"),
        (2, "gfx942", "int4"),
        (2, "gfx942", "bf16"),
    ],
)
def test_compile_stage1_prefetch_scope(prefetch, arch, weight_dtype):
    from aiter.ops.flydsl.kernels.moe_2stage_a16wmix.gemm1 import (
        compile_gemm1_a16w4_port,
    )

    with pytest.raises(AssertionError, match="prefetch"):
        compile_gemm1_a16w4_port(
            BM=16,
            D_HIDDEN=1024,
            D_INTER=256,
            NE=8,
            TOPK=6,
            TILE_N=64,
            TILE_K=128,
            w_dtype=weight_dtype,
            rocm_arch=arch,
            prefetch=prefetch,
        )


@pytest.mark.skipif(get_gfx() != "gfx942", reason="gfx942 VGPR-staged pipeline")
@pytest.mark.parametrize("token", [1, 8, 33])
@pytest.mark.parametrize(
    "tile_m,tile_n,tile_k,k_wave",
    [(16, 64, 256, 1), (32, 128, 256, 1), (16, 32, 128, 2)],
)
@pytest.mark.parametrize("prefetch", [2, 3, 4])
def test_stage1_prefetch_is_bitwise(token, tile_m, tile_n, tile_k, k_wave, prefetch):
    model_dim, inter_dim, experts, topk = 1024, 256, 8, 6
    torch.manual_seed(23)
    hidden = torch.randn((token, model_dim), dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(
        (experts, 2 * inter_dim, model_dim), dtype=torch.bfloat16, device="cuda"
    )
    weight[:, 192:inter_dim] = 0
    weight[:, inter_dim + 192 :] = 0
    packed, scales = aiter.get_torch_quant(QuantType.per_1x32)(
        weight, quant_dtype=dtypes.fp4x2
    )
    packed = packed.view(experts, 2 * inter_dim, model_dim // 2)
    scales = scales.view(-1, model_dim // 32)
    routing_ids = torch.randn((token, experts), device="cuda").topk(topk).indices
    routing_weights = torch.rand((token, topk), device="cuda")
    sorted_ids, _, sorted_experts, cumsum, _ = moe_sorting(
        routing_ids.to(torch.int32),
        routing_weights,
        experts,
        model_dim,
        dtypes.bf16,
        tile_m,
    )
    outputs = []
    for depth in (1, prefetch):
        output = torch.full(
            (sorted_experts.numel() * tile_m, inter_dim),
            -123.0,
            dtype=torch.bfloat16,
            device="cuda",
        )
        flydsl_a16w4_gemm1(
            a_bf16=hidden,
            w1_u8=shuffle_weight_a16w4(packed, 16, False).view(torch.uint8),
            w1_scale_u8=shuffle_scale_a16w4(scales, experts, False).view(torch.uint8),
            sorted_expert_ids=sorted_experts,
            cumsum_tensor=cumsum,
            m_indices=sorted_ids,
            inter_sorted_bf16=output,
            n_tokens=token,
            NE=experts,
            D_HIDDEN=model_dim,
            D_INTER=inter_dim,
            topk=topk,
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            k_wave=k_wave,
            act="silu_clamped",
            activation_bf16=True,
            swiglu_limit=10.0,
            prefetch=depth,
        )
        outputs.append(output)
    torch.cuda.synchronize()
    assert torch.equal(outputs[0].view(torch.int16), outputs[1].view(torch.int16))


def _pack_mxfp4_reference(weight, gate_up=False):
    experts, rows, columns = weight.shape
    packed, scales = _quantize_mxfp4_by_expert(weight)
    packed = packed.view(experts, rows, columns // 2)
    scales = scales.view(experts, rows, columns // 32)
    dequantized = torch.empty_like(weight, dtype=torch.bfloat16)
    for expert in range(experts):
        dequantized[expert].copy_(
            (
                mxfp4_to_f32(packed[expert]).view(rows, -1, 32)
                * e8m0_to_f32(scales[expert]).unsqueeze(-1)
            ).reshape(rows, columns)
        )
    return (
        shuffle_weight_a16w4(packed, 16, gate_up),
        shuffle_scale_a16w4(scales.flatten(0, 1), experts, gate_up),
        dequantized,
    )


def _moe_reference(hidden, weight1, weight2, routing_ids, routing_weights, rounding):
    intermediate = _stage1_reference(hidden, weight1, routing_ids, 10.0, rounding)
    contributions = torch.empty(
        (*routing_ids.shape, hidden.shape[1]),
        dtype=torch.float32,
        device=hidden.device,
    )
    for expert in range(weight2.shape[0]):
        token_ids, slots = torch.where(routing_ids == expert)
        contributions[token_ids, slots] = (
            intermediate[token_ids, slots].float() @ weight2[expert].float().T
        ) * routing_weights[token_ids, slots, None]
    return contributions.sum(dim=1).to(hidden.dtype)


@_SKIP
def test_moe_experts_past_4gib_of_weights():
    """Experts past 4 GiB of w1/w2 (Kimi-K3.1 TP1: 9.9 GB w1, 4.9 GB w2) read their own
    weights. Only the routed tail experts carry data; the preshuffles are expert-major.
    """
    token, model_dim, inter_dim, experts, topk, tail = 64, 3584, 3072, 896, 8, 16
    assert experts * model_dim * inter_dim // 2 > 2**32  # w2, so w1 too
    torch.manual_seed(29)
    hidden = torch.randn((token, model_dim), dtype=dtypes.bf16, device="cuda")
    weight1 = torch.randn(
        (tail, 2 * inter_dim, model_dim), dtype=dtypes.bf16, device="cuda"
    )
    weight2 = torch.randn(
        (tail, model_dim, inter_dim), dtype=dtypes.bf16, device="cuda"
    )
    packed1, scales1, reference1 = _pack_mxfp4_reference(weight1)
    packed2, scales2, reference2 = _pack_mxfp4_reference(weight2)

    def at_tail(tensor, *shape):
        rows = tensor.view(torch.uint8).reshape(tail, -1)
        full = torch.zeros((experts, rows.shape[1]), dtype=torch.uint8, device="cuda")
        full[-tail:] = rows
        return full.view(*shape)

    local_ids = torch.stack(
        [torch.randperm(tail, device="cuda")[:topk] for _ in range(token)]
    ).to(torch.int32)
    routing_weights = torch.rand((token, topk), device="cuda")
    routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
    actual = flydsl_a16w4_moe(
        hidden_states=hidden,
        w1=at_tail(packed1, experts, 2 * inter_dim, model_dim // 2),
        w2=at_tail(packed2, experts, model_dim, inter_dim // 2),
        w1_scale=at_tail(scales1, experts * 2 * inter_dim, model_dim // 32),
        w2_scale=at_tail(scales2, experts * model_dim, inter_dim // 32),
        topk_ids=local_ids + (experts - tail),
        topk_weights=routing_weights,
        swiglu_limit=10.0,
    )
    reference = _moe_reference(
        hidden, reference1, reference2, local_ids, routing_weights, False
    )
    _check_moe_output(reference.float(), actual, "a16w4 experts past 4 GiB")


@_SKIP
def test_stage1_guinterleave_experts_past_4gib_of_weights():
    """GUGU stage 1 with W1 past 4 GiB: W1 is indexed per expert, its scales globally."""
    token, model_dim, inter_dim, experts, topk, tail, block_m = (
        64,
        3584,
        3072,
        896,
        8,
        16,
        32,
    )
    assert experts * 2 * inter_dim * model_dim // 2 > 2**32
    torch.manual_seed(37)
    hidden = torch.randn((token, model_dim), dtype=dtypes.bf16, device="cuda")
    weight = torch.randn(
        (tail, 2 * inter_dim, model_dim), dtype=dtypes.bf16, device="cuda"
    )
    packed, scales, reference_weight = _pack_mxfp4_reference(weight, gate_up=True)

    def at_tail(tensor):
        rows = tensor.view(torch.uint8).reshape(tail, -1)
        full = torch.zeros((experts, rows.shape[1]), dtype=torch.uint8, device="cuda")
        full[-tail:] = rows
        return full

    local_ids = torch.stack(
        [torch.randperm(tail, device="cuda")[:topk] for _ in range(token)]
    ).to(torch.int32)
    routing_weights = torch.full((token, topk), 1.0 / topk, device="cuda")
    sorted_ids, _, sorted_experts, cumsum, _ = moe_sorting(
        local_ids + (experts - tail),
        routing_weights,
        experts,
        model_dim,
        dtypes.bf16,
        block_m,
    )
    output = torch.empty(
        (sorted_experts.numel() * block_m, inter_dim),
        dtype=torch.bfloat16,
        device="cuda",
    )
    flydsl_a16w4_gemm1(
        a_bf16=hidden,
        w1_u8=at_tail(packed),
        w1_scale_u8=at_tail(scales),
        sorted_expert_ids=sorted_experts,
        cumsum_tensor=cumsum,
        m_indices=sorted_ids,
        inter_sorted_bf16=output,
        n_tokens=token,
        NE=experts,
        D_HIDDEN=model_dim,
        D_INTER=inter_dim,
        topk=topk,
        tile_m=block_m,
        tile_n=128,
        tile_k=256,
        act="silu_clamped",
        swiglu_limit=10.0,
        w_layout="guinterleave",
    )
    torch.cuda.synchronize()
    packed_ids = sorted_ids[: int(cumsum[0])].long()
    token_ids, slots = packed_ids & 0x00FFFFFF, packed_ids >> 24
    valid = token_ids < token
    reference = _stage1_reference(hidden, reference_weight, local_ids, 10.0, False)
    _check_moe_output(
        reference[token_ids[valid], slots[valid]].float(),
        output[: int(cumsum[0])][valid],
        "a16w4 guinterleave stage 1 past 4 GiB",
    )


@benchmark()
def benchmark_moe_clamped_silu(
    token,
    model_dim,
    inter_dim,
    experts,
    topk,
    activation_bf16,
    logical_inter=0,
    dtype=dtypes.bf16,
    tile_m=32,
    tile_n=128,
    tile_k=256,
    reuse_lds=False,
):
    """Full routed TP-local MoE, including sorting, both GEMMs and output zeroing.

    Inputs to the routing interface are top-k IDs and weights. The upstream
    router scoring and the TP all-reduce are outside this operator measurement.
    """
    assert dtype == dtypes.bf16
    assert 0 <= logical_inter <= inter_dim
    assert 0 < topk <= experts
    torch.manual_seed(23)
    hidden = torch.randn((token, model_dim), dtype=dtype, device="cuda")
    weight1 = torch.randn(
        (experts, 2 * inter_dim, model_dim), dtype=dtype, device=hidden.device
    )
    weight2 = torch.randn(
        (experts, model_dim, inter_dim), dtype=dtype, device=hidden.device
    )
    if logical_inter:
        weight1[:, logical_inter:inter_dim] = 0
        weight1[:, inter_dim + logical_inter :] = 0
        weight2[:, :, logical_inter:] = 0
    packed1, scales1, reference1 = _pack_mxfp4_reference(weight1)
    packed2, scales2, reference2 = _pack_mxfp4_reference(weight2)
    scores = torch.randn((token, experts), device=hidden.device)
    routing_ids = scores.topk(topk, dim=-1).indices.to(torch.int32)
    routing_weights = torch.rand((token, topk), device=hidden.device)
    routing_weights *= 1.5 / routing_weights.sum(dim=-1, keepdim=True)
    reference = _moe_reference(
        hidden, reference1, reference2, routing_ids, routing_weights, activation_bf16
    )
    metadata = moe_sorting(
        routing_ids, routing_weights, experts, model_dim, dtype, tile_m
    )
    sorted_size = metadata[2].numel() * tile_m
    intermediate = torch.empty(
        (sorted_size, inter_dim), dtype=dtype, device=hidden.device
    )
    guard = 64
    canary = -123.0
    storage = torch.full(
        (token * model_dim + 2 * guard,), canary, dtype=dtype, device=hidden.device
    )
    output = storage[guard:-guard].view(token, model_dim)

    def run_flydsl():
        sorted_ids, sorted_weights, sorted_experts, cumsum, _ = moe_sorting(
            routing_ids, routing_weights, experts, model_dim, dtype, tile_m
        )
        output.zero_()
        flydsl_a16w4_gemm1(
            a_bf16=hidden,
            w1_u8=packed1.view(torch.uint8),
            w1_scale_u8=scales1.view(torch.uint8),
            sorted_expert_ids=sorted_experts,
            cumsum_tensor=cumsum,
            m_indices=sorted_ids,
            inter_sorted_bf16=intermediate,
            n_tokens=token,
            NE=experts,
            D_HIDDEN=model_dim,
            D_INTER=inter_dim,
            topk=topk,
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            act="silu_clamped",
            swiglu_limit=10.0,
            activation_bf16=activation_bf16,
        )
        return flydsl_a16w4_gemm2(
            inter_sorted_bf16=intermediate,
            w2_u8=packed2.view(torch.uint8),
            w2_scale_u8=scales2.view(torch.uint8),
            sorted_expert_ids=sorted_experts,
            cumsum_tensor=cumsum,
            sorted_token_ids=sorted_ids,
            sorted_weights=sorted_weights,
            flat_out=output,
            M_logical=token,
            max_sorted=sorted_size,
            NE=experts,
            D_HIDDEN=model_dim,
            D_INTER=inter_dim,
            topk=topk,
            tile_m=tile_m,
            tile_n=256,
            tile_k=128,
            reuse_lds=reuse_lds,
        )

    candidates = {
        "flydsl_moe": run_flydsl,
        "flydsl_dispatch": functools.partial(
            flydsl_a16w4_moe,
            hidden_states=hidden,
            w1=packed1.view(torch.uint8),
            w2=packed2.view(torch.uint8),
            w1_scale=scales1.view(torch.uint8),
            w2_scale=scales2.view(torch.uint8),
            topk_ids=routing_ids,
            topk_weights=routing_weights,
            swiglu_limit=10.0,
            logical_inter_dim=logical_inter or inter_dim,
            activation_bf16=activation_bf16,
            out=output,
            intermediate=intermediate,
            tiles=A16W4Tiles(tile_m, tile_n, tile_k, 256, 128, reuse_lds),
        ),
    }
    automatic_tiles = get_a16w4_tuned_tiles(
        token,
        model_dim,
        inter_dim,
        logical_inter or inter_dim,
        experts,
        topk,
        act="silu_clamped",
        activation_bf16=activation_bf16,
        swiglu_limit=10.0,
    ) or A16W4Tiles(32, 128, 256, 256, 128)
    automatic_rows = (
        moe_sorting(
            routing_ids,
            routing_weights,
            experts,
            model_dim,
            dtype,
            automatic_tiles.block_m,
        )[2].numel()
        * automatic_tiles.block_m
    )
    automatic_intermediate = torch.empty(
        (automatic_rows, inter_dim), dtype=dtype, device=hidden.device
    )
    candidates["flydsl_csv"] = functools.partial(
        flydsl_a16w4_moe,
        hidden_states=hidden,
        w1=packed1.view(torch.uint8),
        w2=packed2.view(torch.uint8),
        w1_scale=scales1.view(torch.uint8),
        w2_scale=scales2.view(torch.uint8),
        topk_ids=routing_ids,
        topk_weights=routing_weights,
        swiglu_limit=10.0,
        logical_inter_dim=logical_inter or inter_dim,
        activation_bf16=activation_bf16,
        out=output,
        intermediate=automatic_intermediate,
    )
    result = {"gfx": get_gfx()}
    flops = 6 * token * topk * model_dim * inter_dim
    active_experts = routing_ids.unique().numel()
    nbytes = (
        hidden.nbytes
        + output.nbytes
        + 2 * token * topk * inter_dim * hidden.element_size()
        + active_experts
        * (packed1.nbytes + scales1.nbytes + packed2.nbytes + scales2.nbytes)
        // experts
    )
    rms = reference.float().square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
    for name, candidate in candidates.items():
        for initial in (0.0, 17.0):
            output.fill_(initial)
            actual = candidate()
            torch.cuda.synchronize()
            error = checkAllclose(
                reference.float() / rms,
                actual.float() / rms,
                rtol=0.03,
                atol=0.03,
                msg=f"{name}: routed clamped SiLU",
            )
            assert error == 0
            assert torch.isfinite(actual).all().item()
            assert (storage[:guard] == canary).all().item()
            assert (storage[-guard:] == canary).all().item()
        _, latency = run_perftest(candidate, num_rotate_args=1)
        result[f"{name} us"] = latency
        result[f"{name} TFLOPS"] = flops / latency / 1e6
        result[f"{name} TB/s"] = nbytes / latency / 1e6
        result[f"{name} err"] = error
    return result


@_SKIP
@pytest.mark.parametrize("token,topk", [(1, 6), (3, 2), (8, 6), (33, 6)])
@pytest.mark.parametrize("tile_m,reuse_lds", [(32, False), (32, True), (64, True)])
def test_moe_clamped_silu(token, topk, tile_m, reuse_lds):
    if reuse_lds and get_gfx() != "gfx942":
        pytest.skip("LDS reuse is qualified only on gfx942")
    result = benchmark_moe_clamped_silu(
        token,
        256,
        384,
        8,
        topk,
        True,
        logical_inter=288,
        tile_m=tile_m,
        tile_k=128,
        reuse_lds=reuse_lds,
    )
    aiter.logger.info(
        "Clamped SiLU full MoE summary (markdown):\n%s",
        pd.DataFrame([result]).to_markdown(index=False),
    )


@_SKIP
@pytest.mark.parametrize("token", [1, 8, 32])
def test_moe_csv_real_shape(token):
    selected = get_a16w4_tuned_tiles(
        token,
        5120,
        384,
        288,
        384,
        6,
        act="silu_clamped",
        activation_bf16=True,
        swiglu_limit=10.0,
    )
    if get_gfx() == "gfx942" and get_cu_num() == 304:
        expected = {
            1: A16W4Tiles(16, 32, 128, 256, 128, False, 4, 1),
            8: A16W4Tiles(16, 64, 256, 128, 128, True, 1, 4),
            32: A16W4Tiles(16, 32, 128, 128, 128, True, 2, 3),
        }[token]
        assert selected == expected
    else:
        assert selected is None
    result = benchmark_moe_clamped_silu(
        token, 5120, 384, 384, 6, True, logical_inter=288
    )
    assert result["flydsl_csv err"] == 0
    aiter.logger.info(
        "Real-shape CSV dispatch summary (markdown):\n%s",
        pd.DataFrame([result]).to_markdown(index=False),
    )


@benchmark()
def benchmark_stage2_weight_formats(token, weight_dtype, tile_m):
    model_dim, inter_dim, experts, topk = 256, 384, 8, 6
    torch.manual_seed(47)
    hidden = torch.randn((token, topk, inter_dim), dtype=dtypes.bf16, device="cuda")
    weights = torch.randn(
        (experts, model_dim, inter_dim), dtype=hidden.dtype, device=hidden.device
    )
    if weight_dtype == "fp4":
        packed, scales, reference_weights = _pack_mxfp4_reference(weights)
    elif weight_dtype == "int4":
        integers = torch.randint(
            -8, 8, weights.shape, dtype=torch.int8, device=hidden.device
        )
        group_scales = (
            torch.randint(
                1, 5, (experts, inter_dim // 32, model_dim), device=hidden.device
            ).to(hidden.dtype)
            / 4
        )
        packed = pack_int8_to_packed_int4(shuffle_weight(integers, (16, 16)))
        scales = shuffle_scale_for_int4(group_scales)
        reference_weights = (
            (
                integers.float().view(experts, model_dim, inter_dim // 32, 32)
                * group_scales.transpose(1, 2).float().unsqueeze(-1)
            )
            .reshape_as(weights)
            .to(hidden.dtype)
        )
    else:
        assert weight_dtype == "bf16"
        packed = shuffle_weight(weights, (16, 16))
        scales = torch.empty(1, dtype=torch.uint8, device=hidden.device)
        reference_weights = weights

    scores = torch.randn((token, experts), device=hidden.device)
    routing_ids = scores.topk(topk, dim=-1).indices.to(torch.int32)
    routing_weights = torch.rand((token, topk), device=hidden.device)
    routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
    sorted_ids, sorted_weights, sorted_experts, cumsum, _ = moe_sorting(
        routing_ids, routing_weights, experts, model_dim, hidden.dtype, tile_m
    )
    sorted_size = sorted_experts.numel() * tile_m
    valid_size = int(cumsum[0])
    packed_ids = sorted_ids[:valid_size].long()
    sorted_tokens = packed_ids & 0x00FFFFFF
    sorted_slots = packed_ids >> 24
    valid = sorted_tokens < token
    valid_positions = torch.arange(valid_size, device=hidden.device)[valid]
    assert valid_positions.numel() == token * topk
    assert ((sorted_slots[valid] >= 0) & (sorted_slots[valid] < topk)).all().item()
    intermediate = torch.zeros(
        (sorted_size, inter_dim), dtype=hidden.dtype, device=hidden.device
    )
    intermediate[valid_positions] = hidden[sorted_tokens[valid], sorted_slots[valid]]
    contributions = torch.zeros(
        (token, topk, model_dim), dtype=torch.float32, device=hidden.device
    )
    for expert in range(experts):
        token_ids, slots = torch.where(routing_ids == expert)
        contributions[token_ids, slots] = (
            hidden[token_ids, slots].float() @ reference_weights[expert].float().T
        ) * routing_weights[token_ids, slots, None]
    reference = contributions.sum(dim=1).to(hidden.dtype)
    guard, canary = 64, -123.0
    storage = torch.full(
        (token * model_dim + 2 * guard,),
        canary,
        dtype=hidden.dtype,
        device=hidden.device,
    )
    output = storage[guard:-guard].view(token, model_dim)
    launch = functools.partial(
        flydsl_a16w4_gemm2,
        inter_sorted_bf16=intermediate,
        w2_u8=packed,
        w2_scale_u8=scales,
        sorted_expert_ids=sorted_experts,
        cumsum_tensor=cumsum,
        sorted_token_ids=sorted_ids,
        sorted_weights=sorted_weights,
        flat_out=output,
        M_logical=token,
        max_sorted=sorted_size,
        NE=experts,
        D_HIDDEN=model_dim,
        D_INTER=inter_dim,
        topk=topk,
        tile_m=tile_m,
        tile_n=256,
        tile_k=128,
        w_dtype=weight_dtype,
    )

    def run(reuse_lds=False):
        output.zero_()
        return launch(reuse_lds=reuse_lds)

    candidates = {"default": run}
    if get_gfx() == "gfx942" and weight_dtype == "fp4":
        candidates["lds_reuse"] = functools.partial(run, reuse_lds=True)
    result = {"gfx": get_gfx()}
    flops = 2 * token * topk * model_dim * inter_dim
    nbytes = intermediate.nbytes + packed.nbytes + scales.nbytes + output.nbytes
    rms = reference.float().square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
    for name, candidate in candidates.items():
        for initial in (0.0, 17.0):
            output.fill_(initial)
            actual = candidate()
            torch.cuda.synchronize()
            error = checkAllclose(
                reference.float() / rms,
                actual.float() / rms,
                rtol=0.03,
                atol=0.03,
                msg=f"stage2 {weight_dtype}/{name}",
            )
            assert error == 0
            assert torch.isfinite(actual).all().item()
            assert (storage[:guard] == canary).all().item()
            assert (storage[-guard:] == canary).all().item()
        _, latency = run_perftest(candidate, num_rotate_args=1)
        result[f"{name} us"] = latency
        result[f"{name} TFLOPS"] = flops / latency / 1e6
        result[f"{name} TB/s"] = nbytes / latency / 1e6
        result[f"{name} err"] = error
    return result


@_SKIP
@pytest.mark.parametrize("token", [1, 33])
@pytest.mark.parametrize("tile_m", [16, 32])
@pytest.mark.parametrize("weight_dtype", ["fp4", "int4", "bf16"])
def test_stage2_weight_formats(token, tile_m, weight_dtype):
    result = benchmark_stage2_weight_formats(token, weight_dtype, tile_m)
    aiter.logger.info(
        "GEMM2 dtype regression summary (markdown):\n%s",
        pd.DataFrame([result]).to_markdown(index=False),
    )


def _single_token_routing_reference(route_ids, route_weights, experts, block_m):
    routes = len(route_ids)
    ids = torch.full((routes * block_m,), 1, dtype=torch.int32, device="cpu")
    weights = torch.zeros(routes * block_m, dtype=torch.float32, device="cpu")
    groups = torch.full((routes,), -1, dtype=torch.int32, device="cpu")
    valid = sorted(
        (expert, slot) for slot, expert in enumerate(route_ids) if 0 <= expert < experts
    )
    group, offset, previous = -1, 0, None
    for expert, slot in valid:
        if expert != previous:
            group += 1
            offset = 0
            previous = expert
            groups[group] = expert
        ids[group * block_m + offset] = slot << 24
        weights[group * block_m + offset] = route_weights[slot]
        offset += 1
    counts = torch.tensor(
        [(group + 1) * block_m, len(valid)], dtype=torch.int32, device="cpu"
    )
    return ids, weights, groups, counts


@benchmark()
def benchmark_single_token_routing(experts, topk, block_m):
    from aiter.ops.flydsl.moe_routing_single import prepare_single_token_routing

    route_ids = [slot % max(1, experts // 2) for slot in range(topk)]
    if topk > 2:
        route_ids[0], route_ids[-1] = -1, experts
    route_weights = [(slot - 2) * 0.125 for slot in range(topk)]
    route_weights[min(1, topk - 1)] = -0.0
    ids = torch.tensor([route_ids], dtype=torch.int32, device="cuda")
    weights = torch.tensor([route_weights], dtype=torch.float32, device=ids.device)
    reference = _single_token_routing_reference(
        route_ids, route_weights, experts, block_m
    )
    candidates = {
        "FlyDSL single-token": lambda: prepare_single_token_routing(
            ids, weights, experts, block_m
        )
    }
    # Logical integer-indexing/copy I/O, not measured HBM traffic or GEMM FLOPs.
    nbytes = 4 * (2 * topk + 2 * topk * block_m + topk + 2)
    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates.items():
        actual, us = run_perftest(fn)
        for value, expected in zip(actual, reference):
            assert value.device == ids.device and value.dtype == expected.dtype
            assert torch.equal(
                value.cpu().view(torch.int32), expected.view(torch.int32)
            )
        err = checkAllclose(
            reference[1].to(ids.device), actual[1], rtol=0, atol=0, msg=name
        )
        assert err == 0
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = 0.0
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


@pytest.mark.skipif(
    get_gfx_runtime() != "gfx942",
    reason="gfx942 single-token routing specialization",
)
@pytest.mark.parametrize("block_m", [16, 32])
@pytest.mark.parametrize(
    "route_ids",
    [[5], [5, 1, 5, -1, 3, 384], [-1] * 6, [383, 0, 382, 1, 383, 0], [2] * 16],
)
def test_single_token_routing_exact_metadata(route_ids, block_m):
    """Stable-sort metadata matches the CPU prefix proof on the host module."""
    from aiter.ops.flydsl.moe_routing_single import prepare_single_token_routing

    r = len(route_ids)
    for repeat in range(2):
        values = [(slot - 2) * 0.125 + repeat * 0.25 for slot in range(r)]
        values[0] = -0.0
        ids = torch.tensor([route_ids], device="cuda", dtype=torch.int32)
        weights = torch.tensor([values], device=ids.device, dtype=torch.float32)
        expected_ids = torch.full((r * block_m,), 1, dtype=torch.int32)
        expected_weights = torch.zeros(r * block_m, dtype=torch.float32)
        expected_experts = torch.full((r,), -1, dtype=torch.int32)
        group, offset, previous = -1, 0, None
        valid = sorted(
            (expert, slot) for slot, expert in enumerate(route_ids) if 0 <= expert < 384
        )
        for expert, slot in valid:
            if expert != previous:
                group += 1
                offset = 0
                previous = expert
                expected_experts[group] = expert
            expected_ids[group * block_m + offset] = slot << 24
            expected_weights[group * block_m + offset] = values[slot]
            offset += 1
        expected_counts = torch.tensor(
            [(group + 1) * block_m, len(valid)], dtype=torch.int32
        )
        actual = prepare_single_token_routing(ids, weights, 384, block_m)
        torch.cuda.synchronize()
        expected = (expected_ids, expected_weights, expected_experts, expected_counts)
        for tensor, ref in zip(actual, expected):
            assert tensor.dtype == ref.dtype and tensor.shape == ref.shape
            assert tensor.device == ids.device
            assert torch.equal(tensor.cpu().view(torch.int32), ref.view(torch.int32))
        err = checkAllclose(
            expected_weights.to(ids.device),
            actual[1],
            rtol=0,
            atol=0,
            msg="single-token routing weight copy",
        )
        assert err == 0


@pytest.mark.skipif(
    get_gfx_runtime() != "gfx942", reason="gfx942 single-token routing specialization"
)
@pytest.mark.parametrize("block_m", [16, 32])
def test_single_token_routing_graph_replay(block_m):
    from aiter.ops.flydsl.moe_routing_single import prepare_single_token_routing

    ids = torch.tensor([[5, 1, 5, -1, 3, 384]], dtype=torch.int32, device="cuda")
    weights = torch.tensor(
        [[0.25, -0.0, 0.5, 1.0, -0.125, 0.75]], dtype=torch.float32, device=ids.device
    )
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream(device=ids.device)
    with torch.cuda.graph(graph, stream=stream):
        actual = prepare_single_token_routing(ids, weights, 384, block_m)
    for route_ids, route_weights in (
        ([5, 1, 5, -1, 3, 384], [0.25, -0.0, 0.5, 1.0, -0.125, 0.75]),
        ([383, 0, 383, 2, -1, 384], [0.5, 0.25, -0.0, 0.75, 1.0, -0.5]),
        ([-1] * 6, [1.0] * 6),
    ):
        ids.copy_(torch.tensor([route_ids], dtype=ids.dtype, device=ids.device))
        weights.copy_(
            torch.tensor([route_weights], dtype=weights.dtype, device=weights.device)
        )
        graph.replay()
        torch.cuda.synchronize()
        reference = _single_token_routing_reference(
            route_ids, route_weights, 384, block_m
        )
        for value, expected in zip(actual, reference):
            assert torch.equal(
                value.cpu().view(torch.int32), expected.view(torch.int32)
            )


_DIRECT_A_SKIP = pytest.mark.skipif(
    get_gfx_runtime() != "gfx942", reason="gfx942 direct-A specialization"
)


@_DIRECT_A_SKIP
@pytest.mark.parametrize(
    "token,activation_bf16", [(2, False), (2, True), (4, False), (4, True)]
)
def test_direct_a_small_m_clamped_silu(token, activation_bf16):
    """gfx942 fp4 small-M direct-A is numerically identical to the stock path."""
    result = benchmark_stage1_clamped_silu(
        token, 256, 256, 8, 6, "fp4", activation_bf16, logical_inter=192
    )
    aiter.logger.info(
        "Direct-A small-M stage1 summary (markdown):\n%s",
        pd.DataFrame([result]).to_markdown(index=False),
    )


@_DIRECT_A_SKIP
@pytest.mark.parametrize("token", [1, 2, 4, 8])
def test_direct_a_small_m_full_moe(token):
    """gfx942 fp4 small-M full MoE through the stock path (direct_a set by host)."""
    result = benchmark_moe_clamped_silu(
        token, 256, 384, 8, 6, False, logical_inter=288, tile_m=32, tile_k=128
    )
    aiter.logger.info(
        "Direct-A small-M full MoE summary (markdown):\n%s",
        pd.DataFrame([result]).to_markdown(index=False),
    )


@_DIRECT_A_SKIP
@pytest.mark.parametrize("token", [1, 2, 4, 8])
def test_direct_a_small_m_non_constant_scales(token):
    """Small-M direct-A with per-expert varying scales and clamp edges."""
    assert get_gfx_runtime() == "gfx942"
    torch.manual_seed(41)
    model_dim, inter_dim, experts, topk = 256, 256, 8, 6
    hidden = torch.randn((token, model_dim), dtype=dtypes.bf16, device="cuda")
    weight = torch.randn(
        (experts, 2 * inter_dim, model_dim), dtype=dtypes.bf16, device=hidden.device
    )
    # Vary per-expert scales to ensure direct-A does not assume constant scale
    weight *= torch.arange(1, experts + 1, device=weight.device).view(-1, 1, 1) * 0.3
    packed, scales = aiter.get_torch_quant(QuantType.per_1x32)(
        weight, quant_dtype=dtypes.fp4x2
    )
    packed = packed.view(experts, 2 * inter_dim, model_dim // 2)
    scales = scales.view(experts, 2 * inter_dim, model_dim // 32)
    reference_weight = (
        (
            mxfp4_to_f32(packed).view(experts, 2 * inter_dim, -1, 32)
            * e8m0_to_f32(scales).unsqueeze(-1)
        )
        .reshape_as(weight)
        .to(torch.bfloat16)
    )
    shuffled_weight = shuffle_weight_a16w4(packed, 16, False)
    shuffled_scale = shuffle_scale_a16w4(
        scales.reshape(-1, scales.shape[-1]), experts, False
    )
    scores = torch.randn((token, experts), device=hidden.device)
    routing_ids = scores.topk(topk, dim=-1).indices.to(torch.int32)
    routing_weights = torch.rand((token, topk), device=hidden.device)
    routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
    block_m = 16 if token <= 4 else 32
    sorted_ids, _, sorted_experts, cumsum, _ = moe_sorting(
        routing_ids,
        routing_weights,
        experts,
        model_dim,
        dtypes.bf16,
        block_m,
    )
    sorted_size = sorted_experts.numel() * block_m
    guard = 64
    canary = -123.0
    storage = torch.full(
        (sorted_size * inter_dim + 2 * guard,),
        canary,
        dtype=torch.bfloat16,
        device=hidden.device,
    )
    output = storage[guard:-guard].view(sorted_size, inter_dim)
    valid_size = int(cumsum[0])
    packed_ids = sorted_ids[:valid_size].long()
    token_ids = packed_ids & 0x00FFFFFF
    slots = packed_ids >> 24
    valid = token_ids < token
    valid_positions = torch.arange(valid_size, device=hidden.device)[valid]
    padded = torch.ones(sorted_size, device=hidden.device, dtype=torch.bool)
    padded[valid_positions] = False
    # Force a clamp that triggers on some values
    limit = 2.0
    reference = _stage1_reference(
        hidden, reference_weight, routing_ids, limit, activation_bf16=False
    )
    flydsl_a16w4_gemm1(
        a_bf16=hidden,
        w1_u8=shuffled_weight.view(torch.uint8),
        w1_scale_u8=shuffled_scale.view(torch.uint8),
        sorted_expert_ids=sorted_experts,
        cumsum_tensor=cumsum,
        m_indices=sorted_ids,
        inter_sorted_bf16=output,
        n_tokens=token,
        NE=experts,
        D_HIDDEN=model_dim,
        D_INTER=inter_dim,
        topk=topk,
        tile_m=block_m,
        tile_n=128,
        tile_k=256,
        act="silu_clamped",
        swiglu_limit=limit,
    )
    torch.cuda.synchronize()
    actual = output[valid_positions]
    expected = reference[token_ids[valid], slots[valid]]
    rms = expected.float().square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
    err = checkAllclose(
        expected.float() / rms,
        actual.float() / rms,
        rtol=2 * torch.finfo(dtypes.bf16).eps,
        atol=0.002,
        msg=f"direct-A varying-scales clamp={limit} M={token}",
    )
    assert err == 0, err
    assert (storage[:guard] == canary).all().item()
    assert (storage[-guard:] == canary).all().item()
    assert (output[padded] == canary).all().item()


@_DIRECT_A_SKIP
@pytest.mark.parametrize("token", [1, 2, 4, 8])
def test_direct_a_small_m_packed_id_canary(token):
    """Invalid packed tokens (24-bit large value) must not OOB read the A buffer."""
    assert get_gfx_runtime() == "gfx942"
    torch.manual_seed(43)
    model_dim, inter_dim, experts, topk = 256, 256, 8, 6
    hidden = torch.randn((token, model_dim), dtype=dtypes.bf16, device="cuda")
    weight = torch.randn(
        (experts, 2 * inter_dim, model_dim), dtype=dtypes.bf16, device=hidden.device
    )
    quantize = aiter.get_torch_quant(QuantType.per_1x32)
    packed, scales = quantize(weight, quant_dtype=dtypes.fp4x2)
    packed = packed.view(experts, 2 * inter_dim, model_dim // 2)
    scales = scales.view(experts, 2 * inter_dim, model_dim // 32)
    shuffled_weight = shuffle_weight_a16w4(packed, 16, False)
    shuffled_scale = shuffle_scale_a16w4(
        scales.reshape(-1, scales.shape[-1]), experts, False
    )
    scores = torch.randn((token, experts), device=hidden.device)
    routing_ids = scores.topk(topk, dim=-1).indices.to(torch.int32)
    routing_weights = torch.rand((token, topk), device=hidden.device)
    routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
    block_m = 16 if token <= 4 else 32
    sorted_ids, _, sorted_experts, cumsum, _ = moe_sorting(
        routing_ids,
        routing_weights,
        experts,
        model_dim,
        dtypes.bf16,
        block_m,
    )
    valid_size = int(cumsum[0])
    packed_ids = sorted_ids[:valid_size].long()
    valid = (packed_ids & 0x00FFFFFF) < token
    valid_positions = torch.arange(valid_size, device=hidden.device)[valid]
    valid_tokens = packed_ids[valid] & 0x00FFFFFF
    valid_slots = packed_ids[valid] >> 24
    reference_weight = (
        mxfp4_to_f32(packed).view(experts, 2 * inter_dim, -1, 32)
        * e8m0_to_f32(scales).unsqueeze(-1)
    ).reshape_as(weight)
    reference = _stage1_reference(hidden, reference_weight, routing_ids, 10.0, False)
    # Poison only padding, leaving every live sorted route intact.
    padding_ids = torch.ones_like(sorted_ids, dtype=torch.bool)
    padding_ids[valid_positions] = False
    sorted_ids[padding_ids] = 0x00FFFFFF
    sorted_size = sorted_experts.numel() * block_m
    guard = 64
    canary = -123.0
    storage = torch.full(
        (sorted_size * inter_dim + 2 * guard,),
        canary,
        dtype=torch.bfloat16,
        device=hidden.device,
    )
    output = storage[guard:-guard].view(sorted_size, inter_dim)
    flydsl_a16w4_gemm1(
        a_bf16=hidden,
        w1_u8=shuffled_weight.view(torch.uint8),
        w1_scale_u8=shuffled_scale.view(torch.uint8),
        sorted_expert_ids=sorted_experts,
        cumsum_tensor=cumsum,
        m_indices=sorted_ids,
        inter_sorted_bf16=output,
        n_tokens=token,
        NE=experts,
        D_HIDDEN=model_dim,
        D_INTER=inter_dim,
        topk=topk,
        tile_m=block_m,
        tile_n=128,
        tile_k=256,
        act="silu_clamped",
        swiglu_limit=10.0,
    )
    torch.cuda.synchronize()
    assert (storage[:guard] == canary).all().item()
    assert (storage[-guard:] == canary).all().item()
    padding_output = torch.ones(sorted_size, dtype=torch.bool, device=hidden.device)
    padding_output[valid_positions] = False
    assert (output[padding_output] == canary).all()
    expected = reference[valid_tokens, valid_slots].float()
    actual = output[valid_positions].float()
    rms = expected.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
    err = checkAllclose(
        expected / rms,
        actual / rms,
        rtol=2 * torch.finfo(dtypes.bf16).eps,
        atol=0.002,
        msg="direct-A invalid-row canary",
    )
    assert err == 0


# ---- Optional shared expert (bf16 or MXFP8) in the a16w4 gemm1/gemm2 launches ----

_SHARED_SKIP = pytest.mark.skipif(
    get_gfx_runtime() != "gfx950",
    reason="the a16w4 shared expert is validated on gfx950 only",
)
# MiniMax-M3.1 TP4 kernel names (minimax_m3_a16w4_tuned_fmoe.csv, 6144/768, top-4).
_M3_STAGE1 = "flydsl_moe1_abf16_wfp4_bf16_t16x128x256_w2_xcd1"
_M3_STAGE2 = "flydsl_moe2_abf16_wfp4_bf16_t16x256x128_atomic_bnt2_xcd4"
_SHARED_SUFFIX_RE = re.compile(r"_sh\d+x\d+x\d+(?:kw\d+)?$")


def test_shared_tile_kernel_name_suffix():
    from aiter.ops.flydsl.moe_kernels import (
        a16w4_shared_tile_from_params,
        get_flydsl_kernel_params,
    )

    base1 = get_flydsl_kernel_params(_M3_STAGE1)
    base2 = get_flydsl_kernel_params(_M3_STAGE2)
    tile1 = {
        "shared_tile_m": 32,
        "shared_tile_n": 16,
        "shared_tile_k": 128,
        "shared_k_wave": 2,
    }
    tile2 = {"shared_tile_m": 64, "shared_tile_n": 64, "shared_tile_k": 128}
    named1 = get_flydsl_kernel_params(_M3_STAGE1 + "_kw4_sh32x16x128kw2")
    named2 = get_flydsl_kernel_params(_M3_STAGE2 + "_sh64x64x128")
    assert named1 == {**base1, "k_wave": 4, **tile1}
    assert named2 == {**base2, **tile2}
    assert a16w4_shared_tile_from_params(named1) == tile1
    assert a16w4_shared_tile_from_params(named2) == tile2
    assert a16w4_shared_tile_from_params(base1) == {}
    assert get_flydsl_kernel_params(_M3_STAGE1 + "_sh32x16") is None

    # Every shipped ``_sh`` row resolves to a known kernel and a shared tile.
    config_dir = os.path.join(os.path.dirname(aiter.__file__), "configs")
    names = set()
    for path in glob.glob(f"{config_dir}/**/*fmoe*.csv", recursive=True):
        table = pd.read_csv(path)
        for column in ("kernelName1", "kernelName2"):
            if column in table:
                names.update(
                    name
                    for name in table[column].dropna().astype(str)
                    if _SHARED_SUFFIX_RE.search(name)
                )
    assert names, "no tuned row uses a shared-expert tile"
    for name in sorted(names):
        params = get_flydsl_kernel_params(name)
        assert params is not None, name
        assert params["a_dtype"] == "bf16" and params["b_dtype"] == "fp4", name
        assert a16w4_shared_tile_from_params(params), name


@pytest.mark.parametrize("stage", [1, 2])
def test_shared_tile_suffix_without_shared_weights(monkeypatch, stage):
    """A ``_sh`` kernel name without shared weights builds the routed-only kernel.

    The build arguments match the base name, so the compile cache entry, the kernel
    and its launch signature do not change. With shared weights, the same name
    builds the shared variant with the tile from the suffix.
    """
    from aiter.fused_moe import _flydsl_stage1_wrapper, _flydsl_stage2_wrapper
    from aiter.jit.utils import chip_info
    from aiter.ops.flydsl.kernels import moe_2stage_a16wmix as kernels

    class Built(Exception):
        pass

    def capture_build(**kwargs):
        raise Built(kwargs)

    monkeypatch.setattr(kernels, "get_rocm_arch", lambda: "gfx950")
    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(kernels, f"compile_gemm{stage}_a16w4_port", capture_build)
    tokens, experts, model_dim, inter_dim, topk = 4, 8, 256, 256, 2
    bf16, u8, i32 = torch.bfloat16, torch.uint8, torch.int32
    fp8 = torch.float8_e4m3fn
    w1 = torch.empty((experts, 2 * inter_dim, model_dim // 2), dtype=u8)
    w2 = torch.empty((experts, model_dim, inter_dim // 2), dtype=u8)
    sorting = (
        torch.zeros(64, dtype=i32),
        torch.zeros(4, dtype=i32),
        torch.full((2,), 64, dtype=i32),
    )
    shared_inter = torch.empty((tokens, inter_dim), dtype=bf16)
    if stage == 1:
        name, suffix = _M3_STAGE1, "_sh32x16x128kw4"
        tile = {
            "shared_tile_m": 32,
            "shared_tile_n": 16,
            "shared_tile_k": 128,
            "shared_k_wave": 4,
        }
        shared = {
            "fused_shared_w1": torch.empty((2 * inter_dim, model_dim), dtype=bf16),
            "shared_inter_bf16": shared_inter,
        }
        shared_mx = {
            "fused_shared_w1": torch.empty((2 * inter_dim, model_dim), dtype=fp8),
            "fused_shared_w1_scale": torch.empty(
                2 * inter_dim * model_dim // 32, dtype=u8
            ),
            "shared_inter_bf16": shared_inter,
        }
    else:
        name, suffix = _M3_STAGE2, "_sh64x64x128"
        tile = {"shared_tile_m": 64, "shared_tile_n": 64, "shared_tile_k": 128}
        shared = {
            "fused_shared_w2": torch.empty((model_dim, inter_dim), dtype=bf16),
            "shared_inter_bf16": shared_inter,
        }
        shared_mx = {
            "fused_shared_w2": torch.empty((model_dim, inter_dim), dtype=fp8),
            "fused_shared_w2_scale": torch.empty(model_dim * inter_dim // 32, dtype=u8),
            "shared_inter_bf16": shared_inter,
        }

    def build(kernel_name, **extra):
        with pytest.raises(Built) as built:
            if stage == 1:
                _flydsl_stage1_wrapper(
                    torch.empty((tokens, model_dim), dtype=bf16),
                    w1,
                    w2,
                    *sorting,
                    None,
                    topk,
                    kernelName=kernel_name,
                    activation=ActivationType.Swiglu,
                    w1_scale=torch.empty(w1.numel() // 16, dtype=u8),
                    swiglu_limit=7.0,
                    **extra,
                )
            else:
                _flydsl_stage2_wrapper(
                    torch.empty((64, inter_dim), dtype=bf16),
                    w1,
                    w2,
                    *sorting,
                    torch.empty((tokens, model_dim), dtype=bf16),
                    topk,
                    kernelName=kernel_name,
                    w2_scale=torch.empty(w2.numel() // 16, dtype=u8),
                    sorted_weights=torch.empty(64, dtype=torch.float32),
                    block_m=16,
                    **extra,
                )
        return built.value.args[0]

    routed = build(name)
    assert not any(key.startswith("shared") for key in routed)
    assert build(name + suffix) == routed
    assert build(name + suffix, **shared) == {**routed, **tile}
    # MXFP8 shared weights select the fp8 variant of the same tile.
    mxfp8 = {**routed, **tile, "shared_w_dtype": "fp8"}
    assert build(name + suffix, **shared_mx) == mxfp8


def test_shared_expert_rejects_unsupported_calls(monkeypatch):
    from aiter.jit.utils import chip_info
    from aiter.ops.flydsl.kernels import moe_2stage_a16wmix as kernels

    monkeypatch.setattr(kernels, "get_rocm_arch", lambda: "gfx950")
    tokens, model_dim, inter_dim = 4, 256, 256
    bf16 = torch.bfloat16
    fused_shared_w1 = torch.empty((2 * inter_dim, model_dim), dtype=bf16)
    shared_inter = torch.empty((tokens, inter_dim), dtype=bf16)

    def gemm1(**shared):
        kernels.flydsl_a16w4_gemm1(
            a_bf16=torch.empty((tokens, model_dim), dtype=bf16),
            w1_u8=None,
            w1_scale_u8=None,
            sorted_expert_ids=None,
            cumsum_tensor=None,
            m_indices=None,
            inter_sorted_bf16=None,
            n_tokens=tokens,
            NE=8,
            D_HIDDEN=model_dim,
            D_INTER=inter_dim,
            topk=2,
            tile_m=16,
            tile_n=128,
            tile_k=256,
            act="swiglu",
            **shared,
        )

    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: "gfx942")
    with pytest.raises(NotImplementedError, match="gfx950 only"):
        gemm1(fused_shared_w1=fused_shared_w1, shared_inter_bf16=shared_inter)
    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: "gfx950")
    with pytest.raises(ValueError, match="given together"):
        gemm1(fused_shared_w1=fused_shared_w1)
    with pytest.raises(ValueError, match="contiguous bf16"):
        gemm1(fused_shared_w1=fused_shared_w1.float(), shared_inter_bf16=shared_inter)
    with pytest.raises(ValueError, match="contiguous bf16"):
        gemm1(fused_shared_w1=fused_shared_w1, shared_inter_bf16=shared_inter[:2])
    # MXFP8: e4m3 codes need their e8m0 scales, and only they take scales.
    codes = torch.empty((2 * inter_dim, model_dim), dtype=torch.float8_e4m3fn)
    scales = torch.empty(2 * inter_dim * model_dim // 32, dtype=torch.uint8)
    with pytest.raises(ValueError, match="needs fused_shared_w1_scale"):
        gemm1(fused_shared_w1=codes, shared_inter_bf16=shared_inter)
    with pytest.raises(ValueError, match="only for an fp8"):
        gemm1(
            fused_shared_w1=fused_shared_w1,
            fused_shared_w1_scale=scales,
            shared_inter_bf16=shared_inter,
        )
    with pytest.raises(ValueError, match="contiguous uint8"):
        gemm1(
            fused_shared_w1=codes,
            fused_shared_w1_scale=scales[:-1],
            shared_inter_bf16=shared_inter,
        )

    g1 = {
        "BM": 16,
        "D_HIDDEN": model_dim,
        "D_INTER": inter_dim,
        "NE": 8,
        "TOPK": 2,
        "TILE_N": 128,
        "TILE_K": 256,
        "act": "swiglu",
        "rocm_arch": "gfx950",
    }
    g2 = {
        "BM": 16,
        "NE": 8,
        "N_OUT": model_dim,
        "D_INTER": inter_dim,
        "TILE_N": 128,
        "TILE_K": 256,
        "rocm_arch": "gfx950",
    }
    with pytest.raises(AssertionError, match="shared_tile_n"):
        kernels.compile_gemm1_a16w4_port(**g1, shared_tile_n=48)
    with pytest.raises(AssertionError, match="fp8 shared_tile_k"):
        kernels.compile_gemm1_a16w4_port(
            **g1, shared_tile_n=64, shared_tile_k=64, shared_w_dtype="fp8"
        )
    with pytest.raises(AssertionError, match="epilog='atomic'"):
        kernels.compile_gemm2_a16w4_port(
            **g2, shared_tile_n=64, epilog="reduce", topk=2
        )


def _swiglu_intermediate(hidden, weight):
    # Rounded to bf16: the kernels keep the intermediate in bf16.
    gate, up = (hidden.float() @ weight.float().T).chunk(2, dim=-1)
    return swiglu(gate, up).to(torch.bfloat16)


def _routed_swiglu_reference(hidden, weight1, weight2, routing_ids, routing_weights):
    output = torch.zeros(
        (hidden.shape[0], weight2.shape[1]), dtype=torch.float32, device=hidden.device
    )
    for expert in range(weight1.shape[0]):
        token_ids, slots = torch.where(routing_ids == expert)
        if token_ids.numel():
            intermediate = _swiglu_intermediate(hidden[token_ids], weight1[expert])
            output.index_add_(
                0,
                token_ids,
                (intermediate.float() @ weight2[expert].float().T)
                * routing_weights[token_ids, slots, None],
            )
    return output


def _mxfp8_weight(rows, columns, std, device="cuda"):
    """A random MXFP8 weight as a checkpoint stores it: e4m3 codes ``[rows, columns]``
    and e8m0 scales ``[rows, columns / 32]`` (about ``std``), plus its bf16 upcast
    (exact: an e4m3 value times a power of two is a bf16 value)."""
    codes = (torch.randn((rows, columns), device=device) * 2.0).to(torch.float8_e4m3fn)
    exponent = 127 + round(torch.log2(torch.tensor(std / 2.0)).item())
    scales = torch.randint(
        exponent - 1, exponent + 2, (rows, columns // 32), device=device
    ).to(torch.uint8)
    upcast = codes.float().view(rows, -1, 32) * e8m0_to_f32(scales).unsqueeze(-1)
    return codes, scales, upcast.view(rows, columns).to(dtypes.bf16)


def _shared_weights(shared1, shared2):
    """The shared-expert kernel arguments of MXFP8 weights ``(codes, scales, upcast)``:
    bf16 (the exact upcast) and MXFP8 (codes + e8m0 scales), all preshuffled."""
    out = {}
    for stage, (codes, scales, upcast) in ((1, shared1), (2, shared2)):
        out[f"fused_shared_w{stage}"] = shuffle_weight(upcast, layout=(16, 16))
        out[f"shared_w{stage}_mx"] = shuffle_weight(codes, layout=(16, 16))
        out[f"fused_shared_w{stage}_scale"] = shuffle_scale(scales)
    return out


def _shared_extra_args(case, shared_dtype, shared_inter):
    """``_stage1_extra_args`` / ``_stage2_extra_args`` of the shared expert."""
    if shared_dtype == "mxfp8":
        extra1 = {
            "fused_shared_w1": case["shared_w1_mx"],
            "fused_shared_w1_scale": case["fused_shared_w1_scale"],
        }
        extra2 = {
            "fused_shared_w2": case["shared_w2_mx"],
            "fused_shared_w2_scale": case["fused_shared_w2_scale"],
        }
    else:
        extra1 = {"fused_shared_w1": case["fused_shared_w1"]}
        extra2 = {"fused_shared_w2": case["fused_shared_w2"]}
    extra1["shared_inter_bf16"] = extra2["shared_inter_bf16"] = shared_inter
    return extra1, extra2


def _shared_expert_case(token, model_dim, inter_dim, experts, topk, seed=31):
    torch.manual_seed(seed)
    device = "cuda"
    hidden = torch.randn((token, model_dim), dtype=dtypes.bf16, device=device)
    # Projection std ~3: the SwiGLU clamp at 7 acts on a few elements.
    scale1, scale2 = 3.0 / model_dim**0.5, 1.0 / inter_dim**0.5
    weight1 = torch.randn((experts, 2 * inter_dim, model_dim), device=device) * scale1
    weight2 = torch.randn((experts, model_dim, inter_dim), device=device) * scale2
    packed1, scales1, reference1 = _pack_mxfp4_reference(weight1.to(dtypes.bf16))
    packed2, scales2, reference2 = _pack_mxfp4_reference(weight2.to(dtypes.bf16))
    del weight1, weight2
    packed1.is_shuffled = packed2.is_shuffled = True
    # MXFP8 shared weights, as the checkpoint holds them; bf16 = their exact upcast.
    shared_mx1 = _mxfp8_weight(2 * inter_dim, model_dim, scale1)
    shared_mx2 = _mxfp8_weight(model_dim, inter_dim, scale2)
    shared1, shared2 = shared_mx1[2], shared_mx2[2]
    routing_ids = (
        torch.randn((token, experts), device=device)
        .topk(topk, dim=-1)
        .indices.to(torch.int32)
    )
    routing_weights = torch.rand((token, topk), device=device)
    routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
    shared_inter = _swiglu_intermediate(hidden, shared1)
    routed = _routed_swiglu_reference(
        hidden, reference1, reference2, routing_ids, routing_weights
    )
    return {
        "hidden": hidden,
        "w1": packed1,
        "w1_scale": scales1,
        "w2": packed2,
        "w2_scale": scales2,
        **_shared_weights(shared_mx1, shared_mx2),
        "routing_ids": routing_ids,
        "routing_weights": routing_weights,
        "reference_shared_inter": shared_inter,
        "reference_routed": routed,
        "reference": routed + shared_inter.float() @ shared2.float().T,
    }


def _check_moe_output(reference, actual, msg):
    rms = reference.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
    error = checkAllclose(
        reference / rms, actual.float() / rms, rtol=0.03, atol=0.03, msg=msg
    )
    assert error == 0, f"{msg}: {error:.2%} of elements outside rtol/atol"
    return error


@benchmark()
def benchmark_moe_shared_expert(
    token, model_dim, inter_dim, experts, topk, kernel1, kernel2
):
    """Routed A16W4 MoE with and without the fused shared expert (bf16 or MXFP8).

    The candidates call fused_moe's FlyDSL stage wrappers, as ``fused_moe_2stages``
    does with ``_stage1_extra_args`` / ``_stage2_extra_args``. The reference is FP32
    with the MXFP4 weights dequantized and bf16 intermediates. The MXFP8 shared
    weights are the bf16 ones' exact source, so the shared intermediate of both
    formats must be bitwise equal.
    """
    from aiter.fused_moe import _flydsl_stage1_wrapper, _flydsl_stage2_wrapper
    from aiter.ops.flydsl.moe_kernels import get_flydsl_kernel_params

    case = _shared_expert_case(token, model_dim, inter_dim, experts, topk)
    hidden = case["hidden"]
    block_m = get_flydsl_kernel_params(kernel1)["tile_m"]
    sorted_ids, sorted_weights, sorted_experts, cumsum, _ = moe_sorting(
        case["routing_ids"],
        case["routing_weights"],
        experts,
        model_dim,
        hidden.dtype,
        block_m,
    )
    guard, canary = 64, -123.0
    storage = torch.full(
        (token * model_dim + 2 * guard,), canary, dtype=hidden.dtype, device="cuda"
    )
    output = storage[guard:-guard].view(token, model_dim)
    shared_inter = torch.empty((token, inter_dim), dtype=hidden.dtype, device="cuda")

    def run(shared, stage2_name=kernel2):
        extra1 = extra2 = {}
        if shared:
            extra1, extra2 = _shared_extra_args(case, shared, shared_inter)
        output.zero_()
        intermediate = _flydsl_stage1_wrapper(
            hidden,
            case["w1"],
            case["w2"],
            sorted_ids,
            sorted_experts,
            cumsum,
            None,
            topk,
            kernelName=kernel1,
            activation=ActivationType.Swiglu,
            w1_scale=case["w1_scale"],
            swiglu_limit=7.0,
            **extra1,
        )
        _flydsl_stage2_wrapper(
            intermediate,
            case["w1"],
            case["w2"],
            sorted_ids,
            sorted_experts,
            cumsum,
            output,
            topk,
            kernelName=stage2_name,
            w2_scale=case["w2_scale"],
            sorted_weights=sorted_weights,
            block_m=block_m,
            **extra2,
        )
        return intermediate, output

    # The same stage-2 tile on the persistent grid (strided over shared + routed work).
    shared_tile = _SHARED_SUFFIX_RE.search(kernel2)
    persist_name = re.sub(r"_xcd\d+$", "", _SHARED_SUFFIX_RE.sub("", kernel2))
    persist_name += "_persist" + (shared_tile.group(0) if shared_tile else "")
    assert get_flydsl_kernel_params(persist_name) is not None, persist_name
    candidates = {
        "routed": (functools.partial(run, None), case["reference_routed"]),
        "routed+shared": (functools.partial(run, "bf16"), case["reference"]),
        "routed+shared mxfp8": (functools.partial(run, "mxfp8"), case["reference"]),
        "routed+shared persist": (
            functools.partial(run, "bf16", persist_name),
            case["reference"],
        ),
        "routed+shared mxfp8 persist": (
            functools.partial(run, "mxfp8", persist_name),
            case["reference"],
        ),
    }
    # Valid sorted rows of the routed stage-1 intermediate (padding is not written).
    valid_rows = (sorted_ids.long() & 0x00FFFFFF) < token
    valid_rows[int(cumsum[0]) :] = False
    routed_rows = None
    result = {"gfx": get_gfx_runtime()}
    flops = 6 * token * (topk + 1) * model_dim * inter_dim
    routed_bytes = sum(case[k].nbytes for k in ("w1", "w1_scale", "w2", "w2_scale"))
    active = case["routing_ids"].unique().numel()
    nbytes = hidden.nbytes + output.nbytes + routed_bytes * active // experts
    shared_bytes = {
        "": 0,
        "bf16": case["fused_shared_w1"].nbytes + case["fused_shared_w2"].nbytes,
        "mxfp8": sum(
            case[k].nbytes
            for k in (
                "shared_w1_mx",
                "fused_shared_w1_scale",
                "shared_w2_mx",
                "fused_shared_w2_scale",
            )
        ),
    }
    shared_bf16_inter = None
    for name, (candidate, reference) in candidates.items():
        shared_dtype = (
            "" if name == "routed" else "mxfp8" if "mxfp8" in name else "bf16"
        )
        for initial in (0.0, 17.0):
            output.fill_(initial)
            shared_inter.fill_(float("nan"))
            intermediate, actual = candidate()
            torch.cuda.synchronize()
            error = _check_moe_output(reference, actual, f"{name} {kernel1}")
            assert torch.isfinite(actual).all().item()
            assert (storage[:guard] == canary).all().item()
            assert (storage[-guard:] == canary).all().item()
        rows = intermediate[valid_rows[: intermediate.shape[0]]]
        if name == "routed":
            routed_rows = rows.clone()
        else:
            # The shared tiles do not change the routed stage-1 rows.
            assert torch.equal(rows, routed_rows), name
            shared_error = checkAllclose(
                case["reference_shared_inter"].float(),
                shared_inter.float(),
                rtol=0.02,
                atol=0.02,
                msg=f"{name}: shared intermediate",
            )
            assert shared_error == 0
            # MXFP8 scales its codes to the bf16 weights exactly: same bits out.
            if shared_bf16_inter is None:
                shared_bf16_inter = shared_inter.clone()
            assert torch.equal(
                shared_inter.view(torch.int16), shared_bf16_inter.view(torch.int16)
            ), f"{name}: shared intermediate differs from the bf16 weights'"
        _, latency = run_perftest(candidate, num_rotate_args=1)
        result[f"{name} us"] = latency
        result[f"{name} TFLOPS"] = flops / latency / 1e6
        result[f"{name} TB/s"] = (nbytes + shared_bytes[shared_dtype]) / latency / 1e6
        result[f"{name} err"] = error
    return result


# (token, model_dim, inter_dim, experts, topk, kernel1, kernel2). The M3.1 dims use
# 16 experts to keep the reference small. Token 128 makes stage 2 persistent.
_SHARED_CASES = [
    (1, 1024, 256, 8, 2, _M3_STAGE1, _M3_STAGE2),
    (37, 1024, 256, 8, 2, _M3_STAGE1, _M3_STAGE2),
    (37, 1024, 256, 8, 2, _M3_STAGE1 + "_sh32x16x128kw4", _M3_STAGE2 + "_sh64x64x128"),
    (
        24,
        6144,
        768,
        16,
        4,
        _M3_STAGE1 + "_sh32x16x128kw4",
        _M3_STAGE2 + "_sh64x64x128",
    ),
    (
        48,
        6144,
        768,
        16,
        4,
        "flydsl_moe1_abf16_wfp4_bf16_t16x64x256_w2_xcd1_kw2_sh64x32x128kw2",
        "flydsl_moe2_abf16_wfp4_bf16_t16x256x128_atomic_bnt2_sh64x64x128",
    ),
    (
        128,
        6144,
        768,
        16,
        4,
        "flydsl_moe1_abf16_wfp4_bf16_t16x192x128_w2_xcd1_sh16x32x128kw2",
        "flydsl_moe2_abf16_wfp4_bf16_t16x256x256_atomic_bnt2_xcd4_sh32x64x256",
    ),
]


@_SHARED_SKIP
@pytest.mark.parametrize(
    "token,model_dim,inter_dim,experts,topk,kernel1,kernel2", _SHARED_CASES
)
def test_moe_shared_expert(
    token, model_dim, inter_dim, experts, topk, kernel1, kernel2
):
    result = benchmark_moe_shared_expert(
        token, model_dim, inter_dim, experts, topk, kernel1, kernel2
    )
    aiter.logger.info(
        "A16W4 fused shared expert summary (markdown):\n%s",
        pd.DataFrame([result]).to_markdown(index=False),
    )


@_SHARED_SKIP
@pytest.mark.parametrize("shared_dtype", ["bf16", "mxfp8"])
@pytest.mark.parametrize("token", [32, 64])
def test_moe_shared_expert_m3_tuned_rows(token, shared_dtype):
    """The tuned M3.1 ``_sh`` rows through ``fused_moe`` (no shared weights, as
    callers without the feature run them) and through ``fused_moe_2stages`` with
    the shared expert (as the decode path passes it)."""
    from aiter.fused_moe import fused_moe_2stages

    model_dim, inter_dim, experts, topk = 6144, 768, 128, 4
    case = _shared_expert_case(token, model_dim, inter_dim, experts, topk)
    hidden = case["hidden"]
    common = {
        "activation": ActivationType.Swiglu,
        "quant_type": QuantType.per_1x32,
        "w1_scale": case["w1_scale"],
        "w2_scale": case["w2_scale"],
        "swiglu_limit": 7.0,
    }
    routed = fused_moe(
        hidden,
        case["w1"],
        case["w2"],
        case["routing_weights"],
        case["routing_ids"],
        quant_dtype_a=dtypes.bf16,
        **common,
    )
    _check_moe_output(case["reference_routed"], routed, f"fused_moe M={token}")

    block_m = 16
    sorted_ids, sorted_weights, sorted_experts, cumsum, moe_buf = moe_sorting(
        case["routing_ids"],
        case["routing_weights"],
        experts,
        model_dim,
        hidden.dtype,
        block_m,
    )
    shared_inter = torch.full(
        (token, inter_dim), float("nan"), dtype=hidden.dtype, device="cuda"
    )
    extra1, extra2 = _shared_extra_args(case, shared_dtype, shared_inter)
    fused = fused_moe_2stages(
        hidden,
        case["w1"],
        case["w2"],
        topk,
        sorted_ids,
        sorted_weights,
        sorted_experts,
        cumsum,
        moe_buf,
        True,
        block_m,
        q_dtype_a=dtypes.bf16,
        q_dtype_w=case["w1"].dtype,
        topk_ids=case["routing_ids"],
        topk_weights=case["routing_weights"],
        _stage1_extra_args=extra1,
        _stage2_extra_args=extra2,
        **common,
    )
    _check_moe_output(
        case["reference"], fused, f"fused_moe_2stages {shared_dtype} M={token}"
    )


# MiniMax-M3.1 TP4 decode rows (bf16 activations) of minimax_m3_a16w4_tuned_fmoe.csv.
_M3_DECODE_TOKENS = [1, 2, 4, 8, 16, 32, 40, 48, 56, 64, 72, 80, 112, 128, 136, 144]
_M3_DECODE_TOKENS += [152, 160, 168, 256]


def _m3_tuned_kernels(token):
    """kernelName1 / kernelName2 of the shipped MiniMax-M3.1 TP4 bf16 row for ``token``."""
    path = os.path.join(
        os.path.dirname(aiter.__file__),
        "configs",
        "model_configs",
        "minimax_m3_a16w4_tuned_fmoe.csv",
    )
    table = pd.read_csv(path)
    row = table[
        (table.token == token)
        & (table.model_dim == 6144)
        & (table.inter_dim == 768)
        & (table.expert == 128)
        & (table.topk == 4)
        & table.kernelName1.astype(str).str.startswith("flydsl_moe1_abf16")
    ]
    assert len(row) == 1, f"{len(row)} M3.1 rows for token {token}"
    return row.kernelName1.iloc[0], row.kernelName2.iloc[0]


@pytest.fixture(scope="module")
def m3_moe_weights():
    """Random MiniMax-M3.1 TP4 MoE weights: routed MXFP4 bytes and E8M0 scales (their
    values do not matter here) and an MXFP8 shared expert in both kernel formats."""
    torch.manual_seed(7)
    model_dim, inter_dim, experts = 6144, 768, 128

    def randint(low, high, shape):
        return torch.randint(low, high, shape, device="cuda").to(torch.uint8)

    w1 = randint(0, 256, (experts, 2 * inter_dim, model_dim // 2)).view(dtypes.fp4x2)
    w2 = randint(0, 256, (experts, model_dim, inter_dim // 2)).view(dtypes.fp4x2)
    w1.is_shuffled = w2.is_shuffled = True
    shared = _shared_weights(
        _mxfp8_weight(2 * inter_dim, model_dim, 3.0 / model_dim**0.5),
        _mxfp8_weight(model_dim, inter_dim, inter_dim**-0.5),
    )
    return {
        "w1": w1,
        "w1_scale": randint(118, 122, (w1.numel() // 16,)),
        "w2": w2,
        "w2_scale": randint(118, 122, (w2.numel() // 16,)),
        **shared,
    }


@_SHARED_SKIP
@pytest.mark.parametrize("token", _M3_DECODE_TOKENS)
def test_moe_shared_expert_mxfp8_bitwise_m3(m3_moe_weights, token):
    """MXFP8 shared weights give the bf16 (exact upcast) weights' bits, at the
    MiniMax-M3.1 TP4 decode rows and their ``_sh`` tiles.

    Stage 1: the shared intermediate and the routed rows are bitwise equal. Stage 2
    adds every contribution with bf16 atomics in launch order, so it is compared
    bitwise with the shared expert alone (no routed tiles: one add per element) and
    within the atomic-order rounding with the routed experts.
    """
    from aiter.fused_moe import _flydsl_stage1_wrapper, _flydsl_stage2_wrapper
    from aiter.ops.flydsl.moe_kernels import get_flydsl_kernel_params

    case = m3_moe_weights
    model_dim, inter_dim, experts, topk = 6144, 768, 128, 4
    kernel1, kernel2 = _m3_tuned_kernels(token)
    block_m = get_flydsl_kernel_params(kernel1)["tile_m"]
    hidden = torch.randn((token, model_dim), dtype=dtypes.bf16, device="cuda")
    routing_ids = (
        torch.randn((token, experts), device="cuda")
        .topk(topk, dim=-1)
        .indices.to(torch.int32)
    )
    routing_weights = torch.rand((token, topk), device="cuda") * 0.5
    sorted_ids, sorted_weights, sorted_experts, cumsum, _ = moe_sorting(
        routing_ids, routing_weights, experts, model_dim, hidden.dtype, block_m
    )
    no_routed = torch.zeros_like(cumsum)
    valid_rows = (sorted_ids.long() & 0x00FFFFFF) < token
    valid_rows[int(cumsum[0]) :] = False

    results = {}
    for shared_dtype in ("bf16", "mxfp8"):
        shared_inter = torch.full(
            (token, inter_dim), float("nan"), dtype=hidden.dtype, device="cuda"
        )
        extra1, extra2 = _shared_extra_args(case, shared_dtype, shared_inter)
        intermediate = _flydsl_stage1_wrapper(
            hidden,
            case["w1"],
            case["w2"],
            sorted_ids,
            sorted_experts,
            cumsum,
            None,
            topk,
            kernelName=kernel1,
            activation=ActivationType.Swiglu,
            w1_scale=case["w1_scale"],
            swiglu_limit=7.0,
            **extra1,
        )
        outputs = []
        for valid in (no_routed, cumsum):
            output = torch.zeros((token, model_dim), dtype=hidden.dtype, device="cuda")
            _flydsl_stage2_wrapper(
                intermediate,
                case["w1"],
                case["w2"],
                sorted_ids,
                sorted_experts,
                valid,
                output,
                topk,
                kernelName=kernel2,
                w2_scale=case["w2_scale"],
                sorted_weights=sorted_weights,
                block_m=block_m,
                **extra2,
            )
            outputs.append(output)
        torch.cuda.synchronize()
        results[shared_dtype] = (
            shared_inter,
            intermediate[valid_rows[: intermediate.shape[0]]],
            *outputs,
        )
    bf16, mxfp8 = results["bf16"], results["mxfp8"]
    names = ("shared intermediate", "routed rows", "stage 2, shared only")
    for name, ref, out in zip(names, bf16, mxfp8):
        assert torch.isfinite(ref).all().item(), f"M={token} {name}: not finite"
        assert torch.equal(
            ref.view(torch.int16), out.view(torch.int16)
        ), f"M={token} {name}: MXFP8 differs from bf16"
    # With the routed experts: equal up to the bf16 rounding of the atomic adds.
    ref, out = bf16[3].float(), mxfp8[3].float()
    rms = ref.square().mean().sqrt().item()
    torch.testing.assert_close(out, ref, rtol=2**-6, atol=rms * 2**-6)


def main():
    if get_gfx_runtime() not in ("gfx942", "gfx950"):
        aiter.logger.warning(
            "FlyDSL a16w-mix unsupported on %s; skipping", get_gfx_runtime()
        )
        return
    parser = argparse.ArgumentParser(description="Clamped SiLU a16w-mix stage1")
    parser.add_argument(
        "-d",
        "--dtype",
        type=dtypes.str2Dtype,
        nargs="+",
        default=[dtypes.bf16],
        choices=[dtypes.bf16],
    )
    parser.add_argument("-b", "--batch", type=int, nargs="+", default=[1, 8, 33, 128])
    parser.add_argument(
        "-s", "--mnk", type=dtypes.str2tuple, nargs="+", default=[(5120, 384)]
    )
    parser.add_argument("--experts", type=int, nargs="+", default=[8, 384])
    parser.add_argument("--topk", type=int, nargs="+", default=[6])
    parser.add_argument(
        "--weight-dtype", choices=["fp4", "bf16"], nargs="+", default=["fp4"]
    )
    parser.add_argument(
        "--activation-bf16", type=int, choices=[0, 1], nargs="+", default=[0, 1]
    )
    parser.add_argument("--logical-inter", type=int, nargs="+", default=[0])
    parser.add_argument("--stages", type=int, choices=[1, 2], nargs="+", default=[1])
    parser.add_argument("--tile-m", type=int, nargs="+", default=[32])
    parser.add_argument("--tile-n", type=int, nargs="+", default=[128])
    parser.add_argument("--tile-k", type=int, nargs="+", default=[256])
    args = parser.parse_args()
    if get_gfx_runtime() == "gfx942":
        routing_rows = [
            benchmark_single_token_routing(experts, topk, block_m)
            for experts, topk, block_m in itertools.product(
                args.experts, args.topk, args.tile_m
            )
            if 1 <= topk <= min(experts, 16) and block_m in (16, 32, 64, 128)
        ]
        aiter.logger.info(
            "Single-token routing summary (logical I/O, markdown):\n%s",
            pd.DataFrame(routing_rows).to_markdown(index=False),
        )
    if 2 in args.stages:
        assert args.weight_dtype == ["fp4"], "full MoE sweep requires fp4 weights"
        rows = [
            benchmark_moe_clamped_silu(
                token,
                model_dim,
                inter_dim,
                experts,
                topk,
                bool(rounding),
                logical_inter,
                dtype,
                tile_m,
                tile_n,
                tile_k,
            )
            for token, (
                model_dim,
                inter_dim,
            ), experts, topk, rounding, logical_inter, dtype, tile_m, tile_n, tile_k in itertools.product(
                args.batch,
                args.mnk,
                args.experts,
                args.topk,
                args.activation_bf16,
                args.logical_inter,
                args.dtype,
                args.tile_m,
                args.tile_n,
                args.tile_k,
            )
        ]
        aiter.logger.info(
            "Clamped SiLU full MoE summary (markdown):\n%s",
            pd.DataFrame(rows).to_markdown(index=False),
        )
    if 1 not in args.stages:
        return
    rows = [
        benchmark_stage1_clamped_silu(
            token,
            model_dim,
            inter_dim,
            experts,
            topk,
            weight_dtype,
            bool(rounding),
            logical_inter,
            dtype,
        )
        for token, (
            model_dim,
            inter_dim,
        ), experts, topk, weight_dtype, rounding, logical_inter, dtype in itertools.product(
            args.batch,
            args.mnk,
            args.experts,
            args.topk,
            args.weight_dtype,
            args.activation_bf16,
            args.logical_inter,
            args.dtype,
        )
    ]
    aiter.logger.info(
        "Clamped SiLU stage1 summary (markdown):\n%s",
        pd.DataFrame(rows).to_markdown(index=False),
    )


if __name__ == "__main__":
    main()
