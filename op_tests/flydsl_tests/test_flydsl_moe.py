# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL MOE a8w4 (fp8 activation, fp4 weight, GUI shuffle) regression tests.

Covers stage2 tile_k auto-resolve for non-256-aligned inter_dim (e.g. DSV4
inter=640) and FlyDSL stage2 / E2E with GUI preshuffle on gfx950.

Usage:
    pytest op_tests/flydsl_tests/test_flydsl_moe.py -q
    pytest op_tests/flydsl_tests/test_flydsl_moe.py -k tile_k
"""

from __future__ import annotations

import os

import pytest
import torch

from aiter import ActivationType, QuantType, dtypes
from aiter.fused_moe import fused_topk, moe_sorting, torch_moe_stage1, torch_moe_stage2
from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.flydsl.moe_kernels import (
    pick_flydsl_stage2_tile_k,
    resolve_flydsl_stage2_tile_k,
)
from aiter.ops.quant import (
    mxfp4_moe_sort_fwd,
    per_1x32_f4_quant,
    per_1x32_f8_scale_f8_quant,
)
from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight, shuffle_weight_a16w4
from aiter.test_common import checkAllclose
from aiter.utility import fp4_utils
from aiter.utility.fp4_utils import e8m0_shuffle

Q_TYPE = QuantType.per_1x32

_SKIP_GFX950_FLYDSL = pytest.mark.skipif(
    get_gfx() not in ("gfx950",),
    reason="gfx950 FlyDSL required",
)


def _inter_pad(inter_dim: int) -> int:
    return ((inter_dim + 255) // 256 * 256) - inter_dim


def _stage1_tile_k(model_dim: int) -> int:
    return 512 if (model_dim % 512 == 0) else 256


def _check_close(ref, out, label, atol=1.0, rtol=0.05, max_err_ratio=0.05):
    assert not out.isnan().any(), f"{label}: output has NaN"
    assert not out.isinf().any(), f"{label}: output has Inf"
    err = checkAllclose(ref, out, msg=label, atol=atol, rtol=rtol)
    assert (
        err == 0 or err <= max_err_ratio
    ), f"{label}: checkAllclose failed (err={err}, max={max_err_ratio})"


def _generate_a8w4_gui_data(
    token: int,
    model_dim: int,
    inter_dim: int,
    E: int,
    topk: int,
    block_m: int,
    seed: int = 0,
    dtype=torch.bfloat16,
):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    inter_pad = _inter_pad(inter_dim)

    inp = torch.randn(token, model_dim, dtype=dtype, device="cuda") / 4
    w1 = torch.randn(E, inter_dim * 2, model_dim, dtype=dtype, device="cuda") / 4
    w2 = torch.randn(E, model_dim, inter_dim, dtype=dtype, device="cuda") / 4
    if inter_pad:
        w1[:, -inter_pad:, :] = 0
        w1[:, inter_dim - inter_pad : inter_dim, :] = 0
        w2[:, :, -inter_pad:] = 0

    score = torch.randn(token, E, dtype=dtype, device="cuda")
    topk_weights, topk_ids = fused_topk(inp, score, topk, True)
    sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, _ = moe_sorting(
        topk_ids, topk_weights, E, model_dim, dtype, block_m
    )

    a_q, a_scale = per_1x32_f8_scale_f8_quant(
        inp, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
    )
    w1_q, w1_scale = per_1x32_f4_quant(w1, quant_dtype=dtypes.fp4x2)
    w2_q, w2_scale = per_1x32_f4_quant(w2, quant_dtype=dtypes.fp4x2)
    w1_q = w1_q.view(E, inter_dim * 2, model_dim // 2)
    w2_q = w2_q.view(E, model_dim, inter_dim // 2)

    ref_stage1 = torch_moe_stage1(
        a_q,
        w1_q,
        w2_q,
        topk_weights,
        topk_ids,
        dtype=dtype,
        activation=ActivationType.Swiglu,
        quant_type=Q_TYPE,
        a1_scale=a_scale,
        w1_scale=w1_scale,
    )
    ref_stage2 = torch_moe_stage2(
        ref_stage1,
        w1_q,
        w2_q,
        topk_weights,
        topk_ids,
        dtype=dtype,
        quant_type=Q_TYPE,
        w2_scale=w2_scale,
        a2_scale=None,
        doweight=True,
    )

    a2_q, a2_scale = per_1x32_f8_scale_f8_quant(
        ref_stage1, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
    )
    a2_q = a2_q.view(token, topk, inter_dim)

    a_scale_sort = mxfp4_moe_sort_fwd(
        a_scale,
        sorted_ids=sorted_ids,
        num_valid_ids=num_valid_ids,
        token_num=token,
        cols=model_dim,
    )
    w1_shuf = shuffle_weight_a16w4(w1_q, 16, True)
    w1_scale_shuf = shuffle_scale_a16w4(w1_scale, E, True)
    w2_shuf = shuffle_weight_a16w4(w2_q, 16, False)
    w2_scale_shuf = shuffle_scale_a16w4(w2_scale, E, False)
    a2_scale_sort = mxfp4_moe_sort_fwd(
        a2_scale,
        sorted_ids=sorted_ids,
        num_valid_ids=num_valid_ids,
        token_num=token,
        cols=inter_dim,
    )

    return {
        "inter_pad": inter_pad,
        "topk": topk,
        "a_q": a_q,
        "a_scale_sort": a_scale_sort,
        "w1_shuf": w1_shuf,
        "w1_scale_shuf": w1_scale_shuf,
        "w2_shuf": w2_shuf,
        "w2_scale_shuf": w2_scale_shuf,
        "a2_q": a2_q,
        "a2_scale_sort": a2_scale_sort,
        "sorted_ids": sorted_ids,
        "sorted_weights": sorted_weights,
        "sorted_expert_ids": sorted_expert_ids,
        "num_valid_ids": num_valid_ids,
        "ref_stage1": ref_stage1,
        "ref_stage2": ref_stage2,
        "token": token,
        "inter_dim": inter_dim,
        "model_dim": model_dim,
    }


@pytest.fixture(autouse=True)
def _a8w4_env():
    old_bound = os.environ.get("AITER_BF16_FP8_MOE_BOUND")
    old_aot = os.environ.get("FLYDSL_RUNTIME_RUN_ONLY")
    os.environ["AITER_BF16_FP8_MOE_BOUND"] = "0"
    os.environ.pop("FLYDSL_RUNTIME_RUN_ONLY", None)
    yield
    if old_bound is None:
        os.environ.pop("AITER_BF16_FP8_MOE_BOUND", None)
    else:
        os.environ["AITER_BF16_FP8_MOE_BOUND"] = old_bound
    if old_aot is None:
        os.environ.pop("FLYDSL_RUNTIME_RUN_ONLY", None)
    else:
        os.environ["FLYDSL_RUNTIME_RUN_ONLY"] = old_aot


def test_pick_flydsl_stage2_tile_k():
    assert pick_flydsl_stage2_tile_k(256) == 256
    assert pick_flydsl_stage2_tile_k(512) == 256
    assert pick_flydsl_stage2_tile_k(640) == 128
    assert pick_flydsl_stage2_tile_k(384) == 128
    assert pick_flydsl_stage2_tile_k(896) == 128
    assert pick_flydsl_stage2_tile_k(1024) == 256
    assert resolve_flydsl_stage2_tile_k(640, 256) == 128
    assert resolve_flydsl_stage2_tile_k(256, 256) == 256
    assert resolve_flydsl_stage2_tile_k(512, 128) == 128


@pytest.mark.parametrize(
    "inter_dim,seed",
    [
        pytest.param(256, 101, id="i256"),
        pytest.param(384, 102, id="i384"),
        pytest.param(640, 0, id="i640_dsv4"),
    ],
)
@_SKIP_GFX950_FLYDSL
def test_flydsl_stage2_a8w4_gui(inter_dim, seed):
    from aiter.ops.flydsl.moe_kernels import flydsl_moe_stage2

    token, model_dim, E, topk, block_m = 16, 512, 8, 2, 32
    data = _generate_a8w4_gui_data(
        token, model_dim, inter_dim, E, topk, block_m, seed=seed
    )
    out = flydsl_moe_stage2(
        inter_states=data["a2_q"],
        w2=data["w2_shuf"],
        sorted_token_ids=data["sorted_ids"],
        sorted_expert_ids=data["sorted_expert_ids"],
        num_valid_ids=data["num_valid_ids"],
        topk=topk,
        tile_m=32,
        tile_n=256,
        tile_k=256,
        a_dtype="fp8",
        b_dtype="fp4",
        out_dtype="bf16",
        mode="atomic",
        w2_scale=data["w2_scale_shuf"],
        a2_scale=data["a2_scale_sort"],
        sorted_weights=data["sorted_weights"],
        inter_dim_pad=data["inter_pad"],
        model_dim_pad=0,
    )
    torch.cuda.synchronize()
    _check_close(data["ref_stage2"], out, f"stage2_a8w4_gui_i{inter_dim}")


@pytest.mark.parametrize("block_m", [16, 32, 64, 128])
@pytest.mark.parametrize(
    ("inter_dim", "tile_k"),
    [
        pytest.param(384, 128, id="bk128"),
        pytest.param(512, 256, id="bk256"),
    ],
)
@_SKIP_GFX950_FLYDSL
def test_flydsl_v2_stage2_a8w4_full_tile(block_m, inter_dim, tile_k):
    from aiter.ops.flydsl.kernels.mxmoe_dispatcher import mxfp4_moe_gemm2

    torch.manual_seed(123)
    torch.cuda.manual_seed(123)
    token, model_dim, E, topk = block_m, 128, 1, 1
    a2 = torch.randn((token, topk, inter_dim), dtype=torch.bfloat16, device="cuda") / 4
    w1 = torch.zeros((E, inter_dim * 2, model_dim), dtype=torch.bfloat16, device="cuda")
    w2 = torch.randn((E, model_dim, inter_dim), dtype=torch.bfloat16, device="cuda") / 4
    topk_ids = torch.zeros((token, topk), dtype=torch.int32, device="cuda")
    topk_weights = torch.ones((token, topk), dtype=torch.float32, device="cuda")
    sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, _ = moe_sorting(
        topk_ids, topk_weights, E, model_dim, torch.bfloat16, block_m
    )

    a2_q, a2_scale = per_1x32_f8_scale_f8_quant(
        a2, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
    )
    w1_q, _ = per_1x32_f4_quant(w1, quant_dtype=dtypes.fp4x2)
    w2_q, w2_scale = per_1x32_f4_quant(w2, quant_dtype=dtypes.fp4x2)
    w1_q = w1_q.view(E, inter_dim * 2, model_dim // 2)
    w2_q = w2_q.view(E, model_dim, inter_dim // 2)

    a2_dequant = (
        a2_q.float().view(token, topk, inter_dim // 32, 32)
        * fp4_utils.e8m0_to_f32(a2_scale).view(token, topk, inter_dim // 32, 1)
    ).view(token, topk, inter_dim)
    ref = torch_moe_stage2(
        a2_dequant,
        w1_q,
        w2_q,
        topk_weights,
        topk_ids,
        dtype=torch.bfloat16,
        quant_type=Q_TYPE,
        w2_scale=w2_scale,
        a2_scale=None,
        doweight=True,
    )

    a2_sorted = a2_q.reshape(token * topk, inter_dim)
    a2_scale_sorted = mxfp4_moe_sort_fwd(
        a2_scale,
        sorted_ids=sorted_ids,
        num_valid_ids=num_valid_ids,
        token_num=token,
        cols=inter_dim,
    )
    w2_shuffled = shuffle_weight_a16w4(w2_q, 16, False)
    w2_scale_shuffled = shuffle_scale_a16w4(w2_scale, E, False)
    out = torch.zeros((token, model_dim), dtype=torch.bfloat16, device="cuda")

    mxfp4_moe_gemm2(
        inter_sorted_quant=a2_sorted,
        inter_sorted_shuffled_scale=a2_scale_sorted,
        w2_u8=w2_shuffled,
        w2_scale_u8=w2_scale_shuffled,
        sorted_expert_ids=sorted_expert_ids,
        cumsum_tensor=num_valid_ids,
        sorted_token_ids=sorted_ids,
        sorted_weights=sorted_weights,
        out=out,
        M_logical=token,
        max_sorted=a2_sorted.shape[0],
        NE=E,
        D_HIDDEN=model_dim,
        D_INTER=inter_dim,
        topk=topk,
        BM=block_m,
        BN=128,
        BK=tile_k,
        use_nt=True,
        a_dtype="fp8",
        epilog="atomic",
        SBM=block_m,
        persist=False,
    )
    torch.cuda.synchronize()
    _check_close(
        ref.float(),
        out.float(),
        f"v2_stage2_a8w4_bm{block_m}_bk{tile_k}",
    )


def _a4w4_scatter_stage2_inputs(token, model_dim, inter_dim, E, topk, seed):
    """MXFP4 stage-2 inputs in the sorted BM=128 layout of the v2 scatter GEMM2."""
    from aiter.ops.shuffle import shuffle_scale

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    scores = torch.randn((token, E), dtype=torch.float32, device="cuda")
    topk_ids = scores.topk(topk, dim=1).indices.to(torch.int32)
    topk_weights = torch.softmax(
        torch.randn((token, topk), dtype=torch.float32, device="cuda"), dim=1
    )
    sti, sw, sei, nvi, _, _, rev = moe_sorting(
        topk_ids,
        topk_weights,
        E,
        model_dim,
        torch.bfloat16,
        block_size=128,
        accumulate=False,
        output_aux="opus",
    )
    a2 = torch.randn((token * topk, inter_dim), dtype=torch.bfloat16, device="cuda")
    a2_q, a2_s = per_1x32_f4_quant(a2, quant_dtype=dtypes.fp4x2)
    a2_q = a2_q.view(torch.uint8).view(token * topk, inter_dim // 2)
    max_sorted = sti.shape[0]
    pos = torch.arange(max_sorted, device="cuda")
    tok = (sti & 0xFFFFFF).long()
    row = (tok * topk + (sti >> 24).long()).clamp(max=token * topk - 1)
    valid = (pos < nvi[0]) & (tok < token)
    inter_q = torch.zeros(
        (max_sorted, inter_dim // 2), dtype=torch.uint8, device="cuda"
    )
    inter_q[valid] = a2_q[row[valid]]
    inter_s = mxfp4_moe_sort_fwd(
        a2_s.view(token * topk, inter_dim // 32),
        sorted_ids=sti,
        num_valid_ids=nvi,
        token_num=token,
        cols=inter_dim,
    )
    w2 = torch.randn((E, model_dim, inter_dim), dtype=torch.bfloat16, device="cuda")
    w2_q, w2_scale = per_1x32_f4_quant(w2, quant_dtype=dtypes.fp4x2)
    w2_q = w2_q.view(E, model_dim, inter_dim // 2)
    w2_sh = shuffle_weight(w2_q, (16, 16), is_guinterleave=False, gate_up=False)
    w2_ssh = shuffle_scale(w2_scale, E, is_guinterleave=False, gate_up=False)
    # fp32 reference on the dequantized operands
    a_f = (
        fp4_utils.mxfp4_to_f32(a2_q).view(token * topk, inter_dim // 32, 32)
        * fp4_utils.e8m0_to_f32(a2_s.view(torch.uint8)).view(
            token * topk, inter_dim // 32, 1
        )
    ).view(token, topk, inter_dim)
    w_f = (
        fp4_utils.mxfp4_to_f32(w2_q.view(torch.uint8)).view(
            E, model_dim, inter_dim // 32, 32
        )
        * fp4_utils.e8m0_to_f32(w2_scale.view(torch.uint8)).view(
            E, model_dim, inter_dim // 32, 1
        )
    ).view(E, model_dim, inter_dim)
    ref = torch.zeros((token, model_dim), dtype=torch.float32, device="cuda")
    for e in range(E):
        t, k = (topk_ids == e).nonzero(as_tuple=True)
        if t.numel():
            ref.index_add_(0, t, (a_f[t, k] @ w_f[e].T) * topk_weights[t, k][:, None])
    return {
        "sti": sti,
        "sw": sw,
        "sei": sei,
        "nvi": nvi,
        "rev": rev,
        "inter_q": inter_q,
        "inter_s": inter_s,
        "w2_sh": w2_sh,
        "w2_ssh": w2_ssh,
        "topk_weights": topk_weights,
        "ref": ref,
    }


@pytest.mark.parametrize("token", [1, 37, 300])
@pytest.mark.parametrize(("model_dim", "inter_dim"), [(512, 256), (6144, 768)])
@pytest.mark.parametrize(
    ("tile_n", "tile_k"), [(256, 256), (128, 256), (256, 128), (128, 128)]
)
@_SKIP_GFX950_FLYDSL
def test_flydsl_v2_stage2_scatter_ldspa(token, model_dim, inter_dim, tile_n, tile_k):
    """The _ldspa scatter epilogue writes the same bf16 intermediate as the stock one.

    The stage-2 output of the production wrapper is also the same, and it agrees
    with an fp32 reference."""
    from aiter.fused_moe import _mxfp4_a4w4_stage2_fw
    from aiter.ops.flydsl.kernels.mxmoe_dispatcher import mxfp4_moe_gemm2

    E, topk = 16, 4
    d = _a4w4_scatter_stage2_inputs(token, model_dim, inter_dim, E, topk, seed=7)
    max_sorted = d["sti"].shape[0]
    flats = {}
    for ldspa in (False, True):
        flat = torch.full(
            (max_sorted, model_dim), float("nan"), dtype=torch.bfloat16, device="cuda"
        )
        mxfp4_moe_gemm2(
            inter_sorted_quant=d["inter_q"],
            inter_sorted_shuffled_scale=d["inter_s"].view(torch.uint8),
            w2_u8=d["w2_sh"].view(torch.uint8),
            w2_scale_u8=d["w2_ssh"].view(torch.uint8),
            sorted_expert_ids=d["sei"],
            cumsum_tensor=d["nvi"],
            sorted_token_ids=d["sti"],
            sorted_weights=d["sw"],
            out=flat,
            M_logical=token,
            max_sorted=max_sorted,
            NE=E,
            D_HIDDEN=model_dim,
            D_INTER=inter_dim,
            topk=topk,
            BM=128,
            BN=tile_n,
            BK=tile_k,
            a_dtype="fp4",
            b_dtype="fp4",
            epilog="scatter",
            SBM=128,
            g2_scatter_lds_pairs=ldspa,
        )
        flats[ldspa] = flat
    torch.cuda.synchronize()
    nv = int(d["nvi"][0])
    # Compare bits. Sort-padding rows can hold NaN because the scale sort does not
    # write their A scales.
    assert torch.equal(
        flats[False][:nv].view(torch.int16), flats[True][:nv].view(torch.int16)
    ), "ldspa intermediate differs"
    if model_dim != 6144:
        return  # mxfp4_moe_scatter_reduce has instances for model shapes only

    outs = {}
    w1_carrier = torch.empty((E, 2 * inter_dim, 1), dtype=torch.uint8, device="cuda")
    base = f"flydsl_moe2_layout_afp4_wfp4_bf16_t128x{tile_n}x{tile_k}_scatter_sbm128"
    for name in (base, base + "_ldspa"):
        out = torch.empty((token, model_dim), dtype=torch.bfloat16, device="cuda")
        _mxfp4_a4w4_stage2_fw(
            d["inter_q"],
            w1_carrier,
            d["w2_sh"],
            d["sti"],
            d["sei"],
            d["nvi"],
            out,
            topk,
            w2_scale=d["w2_ssh"],
            a2_scale=d["inter_s"],
            block_m=128,
            sorted_weights=d["sw"],
            topk_weights=d["topk_weights"],
            kernelName2=name,
            reverse_sorted=d["rev"],
        )
        outs[name] = out
    torch.cuda.synchronize()
    assert torch.equal(outs[base], outs[base + "_ldspa"])
    _check_close(d["ref"], outs[base + "_ldspa"].float(), f"scatter_ldspa_t{token}")


def test_ldspa_kernel_names_match_the_generator():
    """_ldspa names parse only where get_flydsl_stage2_v2_kernels makes them."""
    from aiter.ops.flydsl.moe_kernels import get_flydsl_stage2_v2_kernels
    from aiter.ops.flydsl.mxfp4_kname import parse_flydsl_v2_gemm2_kernel

    made = []
    for a_dtype, b_dtype in (("fp4", "fp4"), ("fp8", "fp4"), ("fp8", "fp8")):
        for out_dtype in ("bf16", "fp4"):
            for block_m in (16, 32, 64, 128):
                made += get_flydsl_stage2_v2_kernels(
                    a_dtype, b_dtype, out_dtype, block_m, 6144, 768
                )
    ldspa = [name for name in made if name.endswith("_ldspa")]
    assert ldspa
    for name in ldspa:
        parsed = parse_flydsl_v2_gemm2_kernel(name)
        assert parsed["scatter_lds_pairs"] and parsed["a_dtype"] == "fp4", name
        assert (
            parse_flydsl_v2_gemm2_kernel(name[: -len("_ldspa")])["scatter_lds_pairs"]
            is False
        )
    for name in (
        "flydsl_moe2_layout_afp8_wfp4_bf16_t128x256x256_scatter_sbm128_ldspa",
        "flydsl_moe2_layout_afp4_wfp4_fp4_t128x256x256_scatter_sbm128_ldspa",
        "flydsl_moe2_layout_afp4_wfp4_bf16_t128x256x256_atomic_sbm128_ldspa",
    ):
        with pytest.raises(ValueError, match="_ldspa needs"):
            parse_flydsl_v2_gemm2_kernel(name)


@_SKIP_GFX950_FLYDSL
@pytest.mark.parametrize("streaming", [False, True])
def test_flydsl_v2_replay_weighted_fp8(monkeypatch, streaming):
    """The sorted V2 handoff must not change route rounding or consume the K tail."""
    from aiter.fused_moe import _flydsl_v2_stage2_wrapper
    from aiter.ops.flydsl import moe_common, moe_kernels

    # Exercise both reduction wrappers without a >192 MiB test allocation.
    monkeypatch.setattr(moe_common, "_STAGE2_FP8_REDUCE_STREAMING_MIN_MIB", 0)
    monkeypatch.setenv("AITER_FLYDSL_STAGE2_FP8_REDUCE_STREAMING", str(int(streaming)))
    monkeypatch.setenv("AITER_FLYDSL_STAGE2_FP8", "1")
    monkeypatch.setenv("AITER_MOE_SKIP_INTER_PAD", "1")
    reduce = moe_kernels._run_moe_reduction
    choices = []

    def checked_reduce(*args, **kwargs):
        choices.append(kwargs["streaming_loads"])
        return reduce(*args, **kwargs)

    monkeypatch.setattr(moe_kernels, "_run_moe_reduction", checked_reduce)
    torch.manual_seed(128)
    # Keep the replay's 128 x top-7 routes and 576/640 K tail. Two N tiles
    # and eight experts suffice to test arbitrary sorted rows and weights.
    m, topk, e, n, k = 128, 7, 8, 512, 640
    x = torch.randn(m, topk, k, device="cuda", dtype=torch.bfloat16) / 4
    w = torch.randn(e, n, k, device="cuda", dtype=torch.bfloat16) / 4
    x[..., 576:] = 0
    w[..., 576:] = 0
    weights, ids = torch.rand(m, e, device="cuda").topk(topk)
    weights = weights.softmax(-1)
    sid, sw, se, valid, _ = moe_sorting(ids.int(), weights, e, n, dtypes.bf16, 32)
    a, sa = per_1x32_f8_scale_f8_quant(
        x, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
    )
    wq, ws = per_1x32_f4_quant(w, quant_dtype=dtypes.fp4x2)
    sa = mxfp4_moe_sort_fwd(
        sa, sorted_ids=sid, num_valid_ids=valid, token_num=m, cols=k
    )
    common = dict(
        w2=shuffle_weight_a16w4(wq.view(e, n, k // 2), 16, False),
        w2_scale=shuffle_scale_a16w4(ws, e, False),
        sorted_token_ids=sid,
        sorted_expert_ids=se,
        num_valid_ids=valid,
        sorted_weights=sw,
        topk=topk,
        inter_dim_pad=64,
        a2_scale=sa,
    )
    ref = moe_kernels.flydsl_moe_stage2(
        inter_states=a.view(m, topk, k),
        tile_m=32,
        tile_n=256,
        tile_k=128,
        b_nt=2,
        a_dtype="fp8",
        b_dtype="fp4",
        mode="reduce",
        **common,
    )
    # Model the nine-tile producer: the 64 omitted columns are uninitialized.
    sorted_a = torch.full((se.numel() * 32, k), 255, dtype=torch.uint8, device="cuda")
    packed = sid[: int(valid[0])]
    rows = torch.where((packed & 0xFFFFFF) < m)[0]
    route = (packed[rows] & 0xFFFFFF) * topk + (packed[rows] >> 24)
    sorted_a[rows, :576] = a.view(torch.uint8).view(-1, k)[route, :576]
    out = torch.empty_like(ref)
    for weighted in (False, True, False, True):
        _flydsl_v2_stage2_wrapper(
            inter_states=sorted_a.view(dtypes.fp8),
            w1=None,
            out=out,
            kernelName="flydsl_moe2_layout_afp8_wfp4_bf16_t32x256x128_reduce",
            model_dim=n,
            inter_dim=k,
            num_experts=e,
            block_m=32,
            weighted_fp8_s8=weighted,
            topk_weights=weights,
            **common,
        )
        assert torch.isfinite(out).all()
        if weighted:
            torch.testing.assert_close(out, ref, atol=0, rtol=0)
    assert choices == [streaming] * 5


@_SKIP_GFX950_FLYDSL
def test_flydsl_stage2_fp8_ep_reduction():
    from aiter.ops.flydsl.kernels.mxfp4_gemm_common import fp8out_row_bytes
    from aiter.ops.flydsl.moe_kernels import _run_moe_reduction

    token, topk, model_dim = 2, 4, 128
    values = torch.tensor([1, 7, 2, 9], dtype=dtypes.fp8, device="cuda")
    target = torch.empty(
        (token * topk, fp8out_row_bytes(model_dim)), dtype=torch.uint8, device="cuda"
    )
    target[:, :model_dim] = values.repeat(token).view(torch.uint8)[:, None]
    target[:, model_dim:] = 127  # E8M0 scale 1.0
    expert_mask = torch.tensor([1, 0, 1, 0], dtype=torch.int32, device="cuda")
    topk_ids = torch.arange(topk, dtype=torch.int32, device="cuda").repeat(token, 1)
    out = torch.empty((token, model_dim), dtype=torch.bfloat16, device="cuda")

    _run_moe_reduction(
        target,
        out,
        token,
        topk,
        model_dim,
        expert_mask=expert_mask,
        topk_ids=topk_ids,
        is_fp8=True,
    )
    torch.testing.assert_close(out, torch.full_like(out, 3.0))


def test_stage2_fp8_reduce_streaming_threshold(monkeypatch):
    import aiter.fused_moe as fm
    from aiter.ops.flydsl import moe_common
    from aiter.ops.flydsl.kernels.mxfp4_gemm_common import fp8out_row_bytes

    flag = "AITER_FLYDSL_STAGE2_FP8_REDUCE_STREAMING"
    monkeypatch.delenv(flag, raising=False)
    monkeypatch.setattr(moe_common, "_STAGE2_FP8_REDUCE_STREAMING_MIN_MIB", 192)
    limit = 192 * 2**20
    assert not fm._use_streaming_reduce_loads(limit, True)
    assert fm._use_streaming_reduce_loads(limit + 1, True)
    assert not fm._use_streaming_reduce_loads(16 * limit, False)

    # Kimi-K3 MoE (hidden 3584, top-16): streaming loads measured as a loss at
    # 2048 tokens and as a gain from 4096 tokens.
    k3_route_bytes_per_token = 16 * fp8out_row_bytes(3584)
    assert not fm._use_streaming_reduce_loads(2048 * k3_route_bytes_per_token, True)
    assert fm._use_streaming_reduce_loads(4096 * k3_route_bytes_per_token, True)

    # DSv4.1 uses weighted scale-8 rows for replay and the legacy fallback.
    s8 = 7 * fp8out_row_bytes(5120, scale_blk=8, pitch_align=0)
    s32 = 7 * fp8out_row_bytes(5120)
    assert not fm._use_streaming_reduce_loads(16384 * s8, True, legacy=True)
    for value, enabled in (("1", True), ("0", False)):
        monkeypatch.setenv(flag, value)
        assert not fm._use_streaming_reduce_loads(128 * s8, True)
        assert not fm._use_streaming_reduce_loads(1024 * s32, True)
        for tokens in (16384, 32768):
            assert fm._use_streaming_reduce_loads(tokens * s32, True) is enabled
            assert fm._use_streaming_reduce_loads(tokens * s8, True, legacy=True) is enabled


@_SKIP_GFX950_FLYDSL
def test_flydsl_stage2_fp8_reduction_streaming_loads_bit_equal():
    from aiter.ops.flydsl.kernels.mxfp4_gemm_common import fp8out_row_bytes
    from aiter.ops.flydsl.moe_kernels import _run_moe_reduction

    torch.manual_seed(7)
    token, topk, model_dim = 96, 16, 3584
    target = torch.zeros(
        (token * topk, fp8out_row_bytes(model_dim)), dtype=torch.uint8, device="cuda"
    )
    values = torch.randn(token * topk, model_dim, device="cuda").to(dtypes.fp8)
    target[:, :model_dim] = values.view(torch.uint8)
    num_scales = model_dim // 32
    target[:, model_dim : model_dim + num_scales] = torch.randint(
        120, 130, (token * topk, num_scales), dtype=torch.uint8, device="cuda"
    )
    topk_weights = torch.rand(token, topk, dtype=torch.float32, device="cuda")

    def reduce(streaming_loads):
        out = torch.full(
            (token, model_dim), float("nan"), dtype=torch.bfloat16, device="cuda"
        )
        _run_moe_reduction(
            target,
            out,
            token,
            topk,
            model_dim,
            is_fp8=True,
            topk_weights=topk_weights,
            streaming_loads=streaming_loads,
        )
        torch.cuda.synchronize()
        return out

    reference = reduce(streaming_loads=False)
    assert torch.isfinite(reference).all()
    assert torch.equal(reduce(streaming_loads=True), reference)


@pytest.mark.parametrize("inter_dim", [256, 384, 640])
@_SKIP_GFX950_FLYDSL
def test_flydsl_e2e_a8w4_gui(inter_dim):
    from aiter.ops.flydsl.moe_kernels import flydsl_moe_stage1, flydsl_moe_stage2

    token, model_dim, E, topk, block_m, seed = 16, 512, 8, 2, 32, 0
    data = _generate_a8w4_gui_data(
        token, model_dim, inter_dim, E, topk, block_m, seed=seed
    )
    stage1_out = flydsl_moe_stage1(
        a=data["a_q"],
        w1=data["w1_shuf"],
        sorted_token_ids=data["sorted_ids"],
        sorted_expert_ids=data["sorted_expert_ids"],
        num_valid_ids=data["num_valid_ids"],
        topk=topk,
        tile_m=32,
        tile_n=256,
        tile_k=_stage1_tile_k(model_dim),
        a_dtype="fp8",
        b_dtype="fp4",
        out_dtype="bf16",
        act="swiglu",
        gate_mode="interleave",
        w1_scale=data["w1_scale_shuf"],
        a1_scale=data["a_scale_sort"],
        inter_dim_pad=data["inter_pad"],
        model_dim_pad=0,
    )
    a2_q, a2_scale = per_1x32_f8_scale_f8_quant(
        stage1_out, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
    )
    a2_q = a2_q.view(token, topk, inter_dim)
    a2_scale_sort = mxfp4_moe_sort_fwd(
        a2_scale,
        sorted_ids=data["sorted_ids"],
        num_valid_ids=data["num_valid_ids"],
        token_num=token,
        cols=inter_dim,
    )
    out = flydsl_moe_stage2(
        inter_states=a2_q,
        w2=data["w2_shuf"],
        sorted_token_ids=data["sorted_ids"],
        sorted_expert_ids=data["sorted_expert_ids"],
        num_valid_ids=data["num_valid_ids"],
        topk=topk,
        tile_m=32,
        tile_n=256,
        tile_k=256,
        a_dtype="fp8",
        b_dtype="fp4",
        out_dtype="bf16",
        mode="atomic",
        w2_scale=data["w2_scale_shuf"],
        a2_scale=a2_scale_sort,
        sorted_weights=data["sorted_weights"],
        inter_dim_pad=data["inter_pad"],
        model_dim_pad=0,
    )
    torch.cuda.synchronize()
    _check_close(data["ref_stage2"], out, f"e2e_a8w4_gui_i{inter_dim}")


# ---------------------------------------------------------------------------
# SiTUv2 activation fused into the FlyDSL MXFP4 MoE stage1 (a8w4 + host ref).
# Migrated from the former test_flydsl_moe_situv2.py.
#
# SiTUv2 (fp32 intermediate, cast back at the end):
#     situ_g    = beta * tanh(gate / beta) * sigmoid(gate)
#     up_scaled = linear_beta * tanh(up / linear_beta)
#     out       = situ_g * up_scaled
# ---------------------------------------------------------------------------
SITUV2_BETA = 2.0
SITUV2_LINEAR_BETA = 1.5


def test_situv2_reference():
    """Verify aiter.fused_moe.situv2 matches the closed-form SiTUv2 in fp32.

    Host-only (no GPU / gfx950 required)."""
    from aiter.fused_moe import situv2

    torch.manual_seed(0)
    d = 512
    passed = True
    for beta in (0.5, 1.0, 2.0):
        for linear_beta in (0.5, 1.0, 2.0):
            gate = torch.randn(4, d) * 3.0
            up = torch.randn(4, d) * 3.0
            got = situv2(gate, up, beta=beta, linear_beta=linear_beta)
            g = gate.float()
            u = up.float()
            situ_g = beta * torch.tanh(g / beta) * torch.sigmoid(g)
            up_scaled = linear_beta * torch.tanh(u / linear_beta)
            expect = situ_g * up_scaled
            max_delta = (got.float() - expect).abs().max().item()
            ok = max_delta < 1e-5
            passed = passed and ok
    # Bounded intermediates property (mxfp4-friendly): |out| <= beta*linear_beta.
    beta, linear_beta = 1.5, 0.8
    gate = torch.randn(8, d) * 20.0
    up = torch.randn(8, d) * 20.0
    out = situv2(gate, up, beta=beta, linear_beta=linear_beta)
    bound = beta * linear_beta + 1e-4
    within = bool(out.abs().max().item() <= bound)
    assert passed and within, "situv2 reference mismatch or bound violated"


# (token, model_dim, inter_dim, E, topk, block_m, tile_m, tile_n, tile_k,
#  gate_mode, out_dtype, seed, situ_beta, situ_linear_beta)
A8W4_SITUV2_VEC4_CASES = [
    pytest.param(
        16,
        256,
        128,
        8,
        2,
        32,
        32,
        256,
        256,
        "separated",
        "bf16",
        1,
        SITUV2_BETA,
        SITUV2_LINEAR_BETA,
        id="t16_sep_bf16_default_beta",
    ),
    pytest.param(
        64,
        512,
        256,
        16,
        4,
        32,
        32,
        256,
        256,
        "separated",
        "bf16",
        2,
        SITUV2_BETA,
        SITUV2_LINEAR_BETA,
        id="t64_sep_bf16",
    ),
    pytest.param(
        16,
        256,
        128,
        8,
        2,
        64,
        64,
        128,
        256,
        "separated",
        "bf16",
        3,
        SITUV2_BETA,
        SITUV2_LINEAR_BETA,
        id="tile64_n128_sep_bf16",
    ),
    pytest.param(
        32,
        256,
        128,
        8,
        2,
        32,
        32,
        128,
        256,
        "separated",
        "f16",
        4,
        SITUV2_BETA,
        SITUV2_LINEAR_BETA,
        id="t32_sep_f16",
    ),
    pytest.param(
        16,
        256,
        128,
        8,
        2,
        32,
        32,
        256,
        256,
        "separated",
        "bf16",
        5,
        1.0,
        1.0,
        id="t16_sep_bf16_unit_beta",
    ),
    pytest.param(
        16,
        256,
        128,
        8,
        2,
        32,
        32,
        256,
        256,
        "interleave",
        "bf16",
        6,
        SITUV2_BETA,
        SITUV2_LINEAR_BETA,
        id="t16_interleave_bf16",
    ),
    pytest.param(
        # non-256-aligned inter_dim (DSV4 TP8); exercises fix-k K-tiling.
        64,
        512,
        640,
        16,
        4,
        32,
        32,
        256,
        256,
        "interleave",
        "bf16",
        7,
        SITUV2_BETA,
        SITUV2_LINEAR_BETA,
        id="t64_i640_interleave_bf16",
    ),
]


def _make_routes(hidden: torch.Tensor, experts: int, topk: int, block_m: int):
    score = torch.randn(
        (hidden.shape[0], experts), dtype=hidden.dtype, device=hidden.device
    )
    topk_weights, topk_ids = fused_topk(hidden, score, topk, True)
    sorted_ids, _, sorted_expert_ids, num_valid_ids, _ = moe_sorting(
        topk_ids, topk_weights, experts, hidden.shape[1], hidden.dtype, block_m
    )
    return topk_weights, topk_ids, sorted_ids, sorted_expert_ids, num_valid_ids


def _generate_a8w4_situv2_vec4_data(
    token: int,
    model_dim: int,
    inter_dim: int,
    E: int,
    topk: int,
    block_m: int,
    *,
    seed: int = 1,
    dtype=torch.bfloat16,
    situ_beta: float = SITUV2_BETA,
    situ_linear_beta: float = SITUV2_LINEAR_BETA,
    gate_mode: str = "separated",
):
    """a8w4 data for vec4 SiTUv2 epilogue (tile / gate_mode variants)."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    inp = torch.randn((token, model_dim), dtype=dtype, device="cuda") / 4
    w1 = torch.randn((E, inter_dim * 2, model_dim), dtype=dtype, device="cuda") / 4
    w2 = torch.randn((E, model_dim, inter_dim), dtype=dtype, device="cuda") / 4
    topk_weights, topk_ids, sorted_ids, sorted_expert_ids, num_valid_ids = _make_routes(
        inp, E, topk, block_m
    )

    a_q, a_scale = per_1x32_f8_scale_f8_quant(
        inp, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
    )
    w1_q, w1_scale = per_1x32_f4_quant(w1, quant_dtype=dtypes.fp4x2)
    w1_q = w1_q.view(E, inter_dim * 2, model_dim // 2)
    w2_q, _w2_scale = per_1x32_f4_quant(w2, quant_dtype=dtypes.fp4x2)
    w2_q = w2_q.view(E, model_dim, inter_dim // 2)

    ref_stage1 = torch_moe_stage1(
        a_q,
        w1_q,
        w2_q,
        topk_weights,
        topk_ids,
        dtype=dtype,
        activation=ActivationType.Situv2,
        quant_type=Q_TYPE,
        a1_scale=a_scale,
        w1_scale=w1_scale,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
    )
    a_scale_sort = mxfp4_moe_sort_fwd(
        a_scale,
        sorted_ids=sorted_ids,
        num_valid_ids=num_valid_ids,
        token_num=token,
        cols=model_dim,
    )

    w1_q_shuf = shuffle_weight(w1_q, (16, 16))
    if gate_mode == "interleave":
        w1_q_shuf = shuffle_weight(w1_q, (16, 16), is_guinterleave=True, gate_up=True)

    return {
        "ref_stage1": ref_stage1,
        "a_q": a_q,
        "a_scale_sort": a_scale_sort,
        "w1_q_shuf": w1_q_shuf,
        "w1_scale_shuf": e8m0_shuffle(w1_scale),
        "sorted_ids": sorted_ids,
        "sorted_expert_ids": sorted_expert_ids,
        "num_valid_ids": num_valid_ids,
        "topk": topk,
    }


@pytest.mark.parametrize(
    "token,model_dim,inter_dim,E,topk,block_m,tile_m,tile_n,tile_k,"
    "gate_mode,out_dtype,seed,situ_beta,situ_linear_beta",
    A8W4_SITUV2_VEC4_CASES,
)
@_SKIP_GFX950_FLYDSL
def test_flydsl_situv2_a8w4_stage1_vec4(
    token,
    model_dim,
    inter_dim,
    E,
    topk,
    block_m,
    tile_m,
    tile_n,
    tile_k,
    gate_mode,
    out_dtype,
    seed,
    situ_beta,
    situ_linear_beta,
):
    """a8w4 SiTUv2 stage1 via mixed_moe_gemm_2stage vec4 activation path."""
    from aiter.ops.flydsl.moe_kernels import flydsl_moe_stage1

    torch.set_default_device("cuda")
    label = (
        f"a8w4_situv2_vec4 token={token} tile={tile_m}x{tile_n}x{tile_k} "
        f"gate={gate_mode} out={out_dtype} beta=({situ_beta},{situ_linear_beta})"
    )
    data = _generate_a8w4_situv2_vec4_data(
        token=token,
        model_dim=model_dim,
        inter_dim=inter_dim,
        E=E,
        topk=topk,
        block_m=block_m,
        seed=seed,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
        gate_mode=gate_mode,
    )
    out = flydsl_moe_stage1(
        a=data["a_q"],
        w1=data["w1_q_shuf"],
        sorted_token_ids=data["sorted_ids"],
        sorted_expert_ids=data["sorted_expert_ids"],
        num_valid_ids=data["num_valid_ids"],
        topk=data["topk"],
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        a_dtype="fp8",
        b_dtype="fp4",
        out_dtype=out_dtype,
        act="situv2",
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
        w1_scale=data["w1_scale_shuf"],
        a1_scale=data["a_scale_sort"],
        gate_mode=gate_mode,
    )
    torch.cuda.synchronize()
    # ref is bf16 while out may be f16 (t32_sep_f16 case); compare in fp32.
    _check_close(data["ref_stage1"].float(), out.float(), label)


# ---------------------------------------------------------------------------
# Regression: a8w4 SiTUv2 end-to-end (stage1 -> stage2) numeric check, both
# gate_modes, over 128-multiple inter_dim.
#
# Guards the non-256 inter_dim bug where stage1 tile_n was not downgraded for
# a8w4 (fp8 x mxfp4) -> OOB on the N (gate/up) axis -> ~30% wrong final output
# or GPU memfault at inter=384/640 (separated). The previous a8w4 suite only
# exercised inter=640 in INTERLEAVE mode, which masked this. Here we compare the
# FULL E2E output against the torch reference (not just NaN) across aligned
# (256/512) and non-256 (128/384/640) inter_dim, in BOTH separated and
# interleave gate_modes, on the no-pad path (kernel resolves tile_n internally).
# ---------------------------------------------------------------------------
def _generate_a8w4_situv2_e2e_data(
    token,
    model_dim,
    inter_dim,
    E,
    topk,
    block_m,
    *,
    seed=11,
    gate_mode="separated",
    situ_beta=SITUV2_BETA,
    situ_linear_beta=SITUV2_LINEAR_BETA,
    dtype=torch.bfloat16,
):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    inp = torch.randn((token, model_dim), dtype=dtype, device="cuda") / 4
    w1 = torch.randn((E, inter_dim * 2, model_dim), dtype=dtype, device="cuda") / 4
    w2 = torch.randn((E, model_dim, inter_dim), dtype=dtype, device="cuda") / 4

    topk_weights, topk_ids, sorted_ids, sorted_expert_ids, num_valid_ids = _make_routes(
        inp, E, topk, block_m
    )
    sorted_weights = moe_sorting(topk_ids, topk_weights, E, model_dim, dtype, block_m)[
        1
    ]

    a_q, a_scale = per_1x32_f8_scale_f8_quant(
        inp, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
    )
    w1_q, w1_scale = per_1x32_f4_quant(w1, quant_dtype=dtypes.fp4x2)
    w2_q, w2_scale = per_1x32_f4_quant(w2, quant_dtype=dtypes.fp4x2)
    w1_q = w1_q.view(E, inter_dim * 2, model_dim // 2)
    w2_q = w2_q.view(E, model_dim, inter_dim // 2)

    ref1 = torch_moe_stage1(
        a_q,
        w1_q,
        w2_q,
        topk_weights,
        topk_ids,
        dtype=dtype,
        activation=ActivationType.Situv2,
        quant_type=Q_TYPE,
        a1_scale=a_scale,
        w1_scale=w1_scale,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
    )
    ref2 = torch_moe_stage2(
        ref1,
        w1_q,
        w2_q,
        topk_weights,
        topk_ids,
        dtype=dtype,
        quant_type=Q_TYPE,
        w2_scale=w2_scale,
        a2_scale=None,
        doweight=True,
    )

    a_scale_sort = mxfp4_moe_sort_fwd(
        a_scale,
        sorted_ids=sorted_ids,
        num_valid_ids=num_valid_ids,
        token_num=token,
        cols=model_dim,
    )
    # Interleave uses the a16w4-style GUI shuffle (shuffle_weight_a16w4 gate_up
    # + shuffle_scale_a16w4). The shuffle_weight(is_guinterleave=...) variant is
    # only approximately correct at stage1 and corrupts stage2 (~25% E2E error).
    if gate_mode == "interleave":
        w1_shuf = shuffle_weight_a16w4(w1_q, 16, True)
        w1_scale_shuf = shuffle_scale_a16w4(w1_scale, E, True)
    else:
        w1_shuf = shuffle_weight(w1_q, (16, 16))
        w1_scale_shuf = e8m0_shuffle(w1_scale)
    return {
        "token": token,
        "inter_dim": inter_dim,
        "topk": topk,
        "a_q": a_q,
        "a_scale_sort": a_scale_sort,
        "w1_shuf": w1_shuf,
        "w1_scale_shuf": w1_scale_shuf,
        "w2_shuf": shuffle_weight_a16w4(w2_q, 16, False),
        "w2_scale_shuf": shuffle_scale_a16w4(w2_scale, E, False),
        "sorted_ids": sorted_ids,
        "sorted_weights": sorted_weights,
        "sorted_expert_ids": sorted_expert_ids,
        "num_valid_ids": num_valid_ids,
        "ref_stage1": ref1,
        "ref_stage2": ref2,
    }


# Both gate_modes. Separated is the production/customer SiTUv2 path (fused_moe
# routes SiTUv2 -> separated). Interleave uses the a16w4-style GUI weight shuffle
# (see generator); the earlier shuffle_weight(is_guinterleave) recipe corrupted
# stage2, which is a test-recipe issue, not a kernel bug.
@pytest.mark.parametrize("gate_mode", ["separated", "interleave"])
@pytest.mark.parametrize(
    "inter_dim,seed",
    [
        pytest.param(128, 11, id="i128_non256"),
        pytest.param(256, 12, id="i256_aligned"),
        pytest.param(384, 13, id="i384_non256"),
        pytest.param(512, 14, id="i512_aligned"),
        pytest.param(640, 15, id="i640_non256"),
    ],
)
@_SKIP_GFX950_FLYDSL
def test_flydsl_e2e_a8w4_situv2(inter_dim, seed, gate_mode):
    """a8w4 SiTUv2 E2E (stage1->stage2), numeric vs torch ref.

    Caller passes tile_n=256; the kernel must internally downgrade for non-256
    inter_dim. Regression guard for the a8w4 separated non-256 OOB bug.
    """
    from aiter.ops.flydsl.moe_kernels import flydsl_moe_stage1, flydsl_moe_stage2

    torch.set_default_device("cuda")
    token, model_dim, E, topk, block_m = 1024, 512, 8, 2, 32
    d = _generate_a8w4_situv2_e2e_data(
        token, model_dim, inter_dim, E, topk, block_m, seed=seed, gate_mode=gate_mode
    )
    topk = d["topk"]

    s1 = flydsl_moe_stage1(
        a=d["a_q"],
        w1=d["w1_shuf"],
        sorted_token_ids=d["sorted_ids"],
        sorted_expert_ids=d["sorted_expert_ids"],
        num_valid_ids=d["num_valid_ids"],
        topk=topk,
        tile_m=32,
        tile_n=256,
        tile_k=256,
        a_dtype="fp8",
        b_dtype="fp4",
        out_dtype="bf16",
        act="situv2",
        situ_beta=SITUV2_BETA,
        situ_linear_beta=SITUV2_LINEAR_BETA,
        w1_scale=d["w1_scale_shuf"],
        a1_scale=d["a_scale_sort"],
        gate_mode=gate_mode,
    )
    torch.cuda.synchronize()
    _check_close(
        d["ref_stage1"].float(), s1.float(), f"situv2_{gate_mode}_stage1_i{inter_dim}"
    )

    a2_q, a2_scale = per_1x32_f8_scale_f8_quant(
        s1, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
    )
    a2_q = a2_q.view(token, topk, inter_dim)
    a2_scale_sort = mxfp4_moe_sort_fwd(
        a2_scale,
        sorted_ids=d["sorted_ids"],
        num_valid_ids=d["num_valid_ids"],
        token_num=token,
        cols=inter_dim,
    )
    out = flydsl_moe_stage2(
        inter_states=a2_q,
        w2=d["w2_shuf"],
        sorted_token_ids=d["sorted_ids"],
        sorted_expert_ids=d["sorted_expert_ids"],
        num_valid_ids=d["num_valid_ids"],
        topk=topk,
        tile_m=32,
        tile_n=256,
        tile_k=256,
        a_dtype="fp8",
        b_dtype="fp4",
        out_dtype="bf16",
        mode="atomic",
        w2_scale=d["w2_scale_shuf"],
        a2_scale=a2_scale_sort,
        sorted_weights=d["sorted_weights"],
        inter_dim_pad=0,
        model_dim_pad=0,
    )
    torch.cuda.synchronize()
    _check_close(
        d["ref_stage2"].float(), out.float(), f"situv2_{gate_mode}_e2e_i{inter_dim}"
    )
