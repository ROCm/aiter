# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import itertools
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import textwrap
import time

import pandas as pd
import torch
import torch._dynamo
import torch._dynamo.testing

import aiter
import aiter.ops.mha_v4 as mha_v4_module
import aiter.ops.mha_v4_quant as mha_v4_quant_module
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx, get_gfx_runtime
from aiter.ops.mha_v4 import (
    _K_SMOOTH_MIN_COMMON,
    _K_SMOOTH_SAMPLE_ROWS,
    MHA_V4_BLOCK_SPARSE_MODES,
    MHA_V4_SOL_MODE,
    MHA_V4_SPARSE_MODE,
    AttentionFormat,
    AttentionPack,
    AttentionScaleMode,
    _k_mean,
    _RawRecipeKind,
    _resolve_raw_recipe,
    mha_v4,
    mha_v4_kv_splits,
    mha_v4_kv_tile,
    mha_v4_operands,
    mha_v4_packed,
    native_fp8_format,
    scale_modes_for_formats,
)
from aiter.ops.mha_v4_quant import (
    MHA_V4_KV_SCALE_LOOKAHEAD_ROWS,
    MHA_V4_KV_TILE_ROWS,
    MHA_V4_LOG2E,
    MHA_V4_MXFP4_K_SCALE_SLACK_BYTES,
    MHA_V4_MXFP4_V_SCALE_SLACK_BYTES,
    MHA_V4_MXFP4_V_SCALE_TILE_BYTES,
    MHA_V4_MXFP6_FP6_P_V_SCALE_SLACK_BYTES,
    MHA_V4_MXFP6_V_BUFFER_SLACK_BYTES,
    MHA_V4_MXFP8_HD256_K_DATA_BYTES,
    MHA_V4_MXFP8_HD256_K_TILE_BYTES,
    MHA_V4_QUERY_TILE_ROWS,
    _mxfp6_quant_chain_fits,
    _mxfp8_quant_chain_grid_fits,
    k_smooth_mean,
    mha_v4_q_multiplier,
    mxfp4_k_view,
    mxfp4_v_view,
    mxfp6_k_view,
    mxfp6_quant_chain_applies,
    mxfp8_k_view_hd256,
    mxfp8_quant_chain_applies,
    quantize_fp8,
    quantize_fp8_rotated,
    quantize_int8,
    quantize_mxfp4_k,
    quantize_mxfp4_q,
    quantize_mxfp6_k,
    quantize_mxfp6_q,
    quantize_mxfp6_qkv,
    quantize_mxfp8_k,
    quantize_mxfp8_k_hd256,
    quantize_mxfp8_q,
    quantize_mxfp8_qkv,
    quantize_v_fp8,
    quantize_v_mxfp4_fp6_p,
    quantize_v_mxfp6,
    quantize_v_mxfp6_fp6_p,
    rotate_activation_hd128,
    rotate_activation_mxfp6_quant,
)
from aiter.ops.triton.attention.utils import block_attn_mask_to_ragged_lut
from aiter.ops.triton.quant.mxfp6_fmha_pack import (
    _v_direct_kvtab,
    fp6_k_raw_buffer_sizes,
    quantize_fp6_v_clean_triton,
    quantize_fp6_v_data_scale_triton,
    reorder_fp6_k_lds_order_triton,
)
from aiter.ops.triton.quant.quant import dynamic_mxfp8_quant
from aiter.ops.triton.quant.sage_attention_quant_wrappers import (
    fp4_v_padded_sequence,
    fp4_v_raw_buffer_size,
    pack_v_mxfp4_colmajor_raw,
)
from aiter.test_common import benchmark, checkAllclose, run_perftest

try:
    from mha_v4_check_harness import (
        CheckRegistry,
        expect_raises,
        param,
        parametrize,
        patched_attr,
        skipif,
    )
except ModuleNotFoundError as e:
    if e.name != "mha_v4_check_harness":
        raise
    from op_tests.mha_v4_check_harness import (
        CheckRegistry,
        expect_raises,
        param,
        parametrize,
        patched_attr,
        skipif,
    )


def _e2m1_code_ties_low(value):
    magnitude = value.abs()
    code = sum(
        magnitude > midpoint for midpoint in (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
    ).to(torch.uint8)
    return code | ((value < 0).to(torch.uint8) << 3)


def _rotate_hd128_reference(value):
    rotated = value.float()
    group_size = 1
    while group_size < 128:
        pairs = rotated.reshape(*value.shape[:-1], -1, 2, group_size)
        left = pairs[..., 0, :]
        right = pairs[..., 1, :]
        rotated = torch.cat((left + right, left - right), dim=-1).reshape(value.shape)
        group_size *= 2
    return (rotated / 128**0.5).to(value.dtype)


# Dynamo caches compiled entries per code object and this file compiles mha_v4 under many format
# combinations, so a shared cache drifts toward the recompile limit and whichever check compiles
# last fails under fullgraph. The kv-tile caches are cleared because patched_attr restores get_gfx
# but not a tile it may have warmed, and a stale tile is wrong mask geometry or a wrong kv_splits
# bound rather than an error.
def _clear_kv_tile_caches():
    mha_v4_module.mha_v4_kv_tile.cache_clear()
    mha_v4_module._mha_v4_dense_kv_tile.cache_clear()


_CHECKS = CheckRegistry(setup=torch._dynamo.reset, teardown=_clear_kv_tile_caches)


def test_attention_format_ids_are_stable():
    assert int(AttentionFormat.FP32) == 0
    assert int(AttentionFormat.FP16) == 1
    assert int(AttentionFormat.BF16) == 2
    assert int(AttentionFormat.FP8_E4M3) == 3
    assert AttentionFormat.FP8 is AttentionFormat.FP8_E4M3
    assert int(AttentionFormat.FP8_E4M3_FNUZ) == 4
    assert int(AttentionFormat.FP8_E5M2) == 5
    assert int(AttentionFormat.FP8_E5M2_FNUZ) == 6
    assert int(AttentionFormat.FP6_E2M3) == 7
    assert AttentionFormat.MXFP6 is AttentionFormat.FP6_E2M3
    assert int(AttentionFormat.FP6_E3M2) == 8
    assert AttentionFormat.MXBF6 is AttentionFormat.FP6_E3M2
    assert int(AttentionFormat.FP4_E2M1) == 9
    assert AttentionFormat.MXFP4 is AttentionFormat.FP4_E2M1
    assert int(AttentionFormat.INT8) == 10
    assert int(AttentionFormat.UINT8) == 11
    assert int(AttentionFormat.INT4) == 12
    assert int(AttentionFormat.UINT4) == 13
    assert int(AttentionPack.DEFAULT) == 0
    assert int(AttentionPack.V_FOR_FP6_P) == 1


def test_mha_v4_q_multiplier_recipe():
    softmax_scale = 128**-0.5
    assert mha_v4_q_multiplier(softmax_scale) == softmax_scale * MHA_V4_LOG2E


def test_mha_v4_f8f6_scale_recipe():
    assert scale_modes_for_formats(
        AttentionFormat.FP8, AttentionFormat.FP8, AttentionFormat.MXFP6
    ) == (
        AttentionScaleMode.F32_PER_TENSOR,
        AttentionScaleMode.F32_PER_TENSOR,
        AttentionScaleMode.E8M0_PER_1X32,
    )


def test_mha_v4_bf16_scale_recipe():
    assert scale_modes_for_formats(
        AttentionFormat.BF16, AttentionFormat.BF16, AttentionFormat.BF16
    ) == (
        AttentionScaleMode.NONE,
        AttentionScaleMode.NONE,
        AttentionScaleMode.NONE,
    )


def test_mha_v4_bf16fp8_scale_recipe():
    assert scale_modes_for_formats(
        AttentionFormat.BF16, AttentionFormat.BF16, AttentionFormat.FP8
    ) == (
        AttentionScaleMode.NONE,
        AttentionScaleMode.NONE,
        AttentionScaleMode.F32_PER_TENSOR,
    )


@parametrize(
    ("q_format", "v_format", "sparse", "kind", "v_pack"),
    [
        (
            AttentionFormat.BF16,
            AttentionFormat.BF16,
            False,
            _RawRecipeKind.BF16,
            AttentionPack.DEFAULT,
        ),
        (
            AttentionFormat.FP8,
            AttentionFormat.MXFP6,
            False,
            _RawRecipeKind.FP8,
            AttentionPack.V_FOR_FP6_P,
        ),
        (
            AttentionFormat.FP8,
            AttentionFormat.MXFP6,
            True,
            _RawRecipeKind.FP8,
            AttentionPack.V_FOR_FP6_P,
        ),
        # All-MXFP4 consumes FP6 probabilities against MXFP4 V, so both modes need the repacked V.
        (
            AttentionFormat.MXFP4,
            AttentionFormat.MXFP4,
            False,
            _RawRecipeKind.MXFP4,
            AttentionPack.V_FOR_FP6_P,
        ),
        (
            AttentionFormat.MXFP4,
            AttentionFormat.MXFP4,
            True,
            _RawRecipeKind.MXFP4,
            AttentionPack.V_FOR_FP6_P,
        ),
        (
            AttentionFormat.MXFP6,
            AttentionFormat.MXFP4,
            False,
            _RawRecipeKind.MXFP6,
            AttentionPack.V_FOR_FP6_P,
        ),
        (
            AttentionFormat.MXFP6,
            AttentionFormat.MXFP4,
            True,
            _RawRecipeKind.MXFP6,
            AttentionPack.V_FOR_FP6_P,
        ),
        # MXFP6 Q/K/V ships an FP6-P object in both modes, so sparse keeps the repacked V.
        (
            AttentionFormat.MXFP6,
            AttentionFormat.MXFP6,
            True,
            _RawRecipeKind.MXFP6,
            AttentionPack.V_FOR_FP6_P,
        ),
    ],
)
def test_mha_v4_resolves_raw_recipe(q_format, v_format, sparse, kind, v_pack):
    recipe = _resolve_raw_recipe(
        q_format,
        q_format,
        v_format,
        None,
        None,
        None,
        sparse=sparse,
    )
    assert recipe.kind == kind
    assert recipe.v_pack == v_pack
    assert recipe.scale_modes == scale_modes_for_formats(q_format, q_format, v_format)


@parametrize(
    ("v_format", "kind"),
    [
        (
            AttentionFormat.BF16,
            _RawRecipeKind.BF16,
        ),
        (
            native_fp8_format(),
            _RawRecipeKind.BF16_FP8,
        ),
    ],
)
def test_mha_v4_resolves_bf16_sparse_recipe(v_format, kind):
    recipe = _resolve_raw_recipe(
        AttentionFormat.BF16,
        AttentionFormat.BF16,
        v_format,
        None,
        None,
        None,
        sparse=True,
    )
    assert recipe.kind == kind
    assert recipe.v_pack == AttentionPack.DEFAULT


@parametrize("sparse", [False, True])
def test_mha_v4_rejects_unimplemented_mxfp4_mxfp6_recipe(sparse):
    with expect_raises(NotImplementedError, match="MXFP4 Q/K requires MXFP4 V"):
        _resolve_raw_recipe(
            AttentionFormat.MXFP4,
            AttentionFormat.MXFP4,
            AttentionFormat.MXFP6,
            None,
            None,
            None,
            sparse=sparse,
        )


def test_mha_v4_rejects_f8f4_format_pair():
    with expect_raises(ValueError, match="matching FP8 or MXFP6 V"):
        scale_modes_for_formats(
            AttentionFormat.FP8, AttentionFormat.FP8, AttentionFormat.MXFP4
        )


def test_mha_v4_f8f6_v_kv_table_matches_live_p_pack():
    expected = []
    for lane in range(64):
        row = []
        for field in range(32):
            physical = 32 * (lane // 32) + field
            paired = (
                (physical & 0x0F) | ((physical & 0x10) << 1) | ((physical & 0x20) >> 1)
            )
            group, byte = divmod(paired, 32)
            row.append(
                32 * (byte // 16) + 8 * ((byte % 16) // 4) + byte % 4 + 4 * group
            )
        expected.append(row)

    assert _v_direct_kvtab().tolist() == expected


@skipif(get_gfx() != "gfx950", reason="gfx950 MXFP6 V packing")
def test_mha_v4_mxfp6_v_layout_contract():
    value = torch.randn((1, 256, 2, 128), device="cuda", dtype=torch.bfloat16)

    packed, scale = quantize_v_mxfp6(value)

    assert packed.shape == value.shape
    assert packed.dtype == torch.uint8
    assert packed.stride() == (2 * 2 * 12288, 96, 2 * 12288, 1)
    assert scale.shape == (1, 2, 2 * 512)
    assert scale.dtype == torch.uint8


@skipif(get_gfx() != "gfx950", reason="gfx950 MXFP6 V packing")
@parametrize("sequence", [256, 257])
@parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mha_v4_mxfp6_fp6_p_layout_matches_permuted_canonical(sequence, dtype):
    torch.manual_seed(41)
    value = torch.randn((1, sequence, 2, 128), device="cuda", dtype=dtype)

    canonical, canonical_scale = quantize_v_mxfp6(value)
    packed, scale = quantize_v_mxfp6_fp6_p(value)
    token = torch.arange(value.shape[1], device=value.device)
    within_block = token % 64
    paired = (
        (within_block & ~0x24)
        | ((within_block & 0x04) << 3)
        | ((within_block & 0x20) >> 3)
    )
    source_token = torch.minimum(
        token - within_block + paired, token.new_tensor(sequence - 1)
    )
    permuted = value[:, source_token].contiguous()
    expected, expected_scale = quantize_v_mxfp6(permuted)
    tiles = (sequence + 127) // 128
    data_size = value.shape[0] * value.shape[2] * tiles * 12288

    assert torch.equal(
        packed.as_strided((data_size,), (1,)),
        expected.as_strided((data_size,), (1,)),
    )
    assert torch.equal(scale.reshape(-1), expected_scale.reshape(-1))
    assert not torch.equal(packed, canonical)
    assert not torch.equal(scale, canonical_scale)

    # The producer zeroes trailing slack for the ASM's speculative reads, and comparing only
    # data_size bytes would let a regression there pass unnoticed.
    slack = MHA_V4_MXFP6_V_BUFFER_SLACK_BYTES
    assert packed.untyped_storage().nbytes() == data_size + slack
    assert torch.equal(
        packed.as_strided((slack,), (1,), data_size),
        torch.zeros(slack, device=packed.device, dtype=torch.uint8),
    )


@skipif(get_gfx() != "gfx950", reason="gfx950 F8F6 kernel")
def test_mha_v4_f8f6_raw_compile_parity():
    torch.manual_seed(43)
    q = torch.randn((1, 256, 2, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((1, 256, 2, 128), device="cuda", dtype=torch.bfloat16)
    v = torch.randn((1, 256, 2, 128), device="cuda", dtype=torch.bfloat16)
    eager_out = torch.empty_like(q)
    compiled_out = torch.empty_like(q)
    fp8_format = native_fp8_format()

    eager = mha_v4(
        q,
        k,
        v,
        fp8_format,
        fp8_format,
        AttentionFormat.MXFP6,
        out=eager_out,
    )
    compiled = torch.compile(mha_v4, fullgraph=True)(
        q,
        k,
        v,
        fp8_format,
        fp8_format,
        AttentionFormat.MXFP6,
        out=compiled_out,
    )
    torch.cuda.synchronize()

    assert eager.data_ptr() == eager_out.data_ptr()
    assert compiled.data_ptr() == compiled_out.data_ptr()
    assert torch.equal(compiled, eager)
    assert torch.isfinite(compiled).all()


@skipif(get_gfx() != "gfx950", reason="gfx950 MXFP6 V packing")
@parametrize("sequence", [256, 257])
def test_mha_v4_mxfp6_v_direct_buffers_match_combined_reference(sequence):
    torch.manual_seed(sequence)
    value = torch.randn((1, sequence, 2, 128), device="cuda", dtype=torch.bfloat16)
    tiles = (sequence + 127) // 128
    if sequence % 128:
        reference_value = torch.cat(
            [value, value[:, -1:].expand(-1, tiles * 128 - sequence, -1, -1)],
            dim=1,
        )
    else:
        reference_value = value

    combined = quantize_fp6_v_clean_triton(reference_value, direct_p=True).view(
        1, 2, tiles, 12800
    )
    data, scale = quantize_fp6_v_data_scale_triton(value)
    expected_data = combined[..., :12288].contiguous().view(-1)

    scale_tail = combined[..., 12288:].view(1, 2, tiles, 128, 4)
    lane = torch.arange(64, device=value.device)
    channel = lane[:, None] % 32 + 32 * torch.arange(4, device=value.device)[None, :]
    expected_scale = torch.stack(
        [scale_tail[..., channel, 2 * half + lane[:, None] // 32] for half in range(2)],
        dim=-3,
    ).contiguous()

    assert torch.equal(data[: expected_data.numel()], expected_data)
    assert torch.count_nonzero(data[expected_data.numel() :]) == 0
    assert torch.equal(scale, expected_scale.view(-1))


@skipif(get_gfx() != "gfx950", reason="gfx950 per-tensor quantization")
@parametrize("clip", [1.0, 0.9])
def test_mha_v4_int8_quantization_matches_torch(clip):
    torch.manual_seed(17)
    value = torch.randn((2, 257, 3, 128), device="cuda", dtype=torch.bfloat16)
    expected_scale = value.float().abs().max() * clip / 127.0
    expected = torch.clamp(torch.round(value.float() / expected_scale), -128, 127).to(
        torch.int8
    )

    actual, scale = quantize_int8(value, clip)

    assert torch.equal(actual, expected)
    assert torch.equal(scale, expected_scale.reshape(1))


@skipif(get_gfx() != "gfx950", reason="gfx950 per-tensor quantization")
def test_mha_v4_fp8_quantization_matches_torch():
    torch.manual_seed(19)
    value = torch.randn((2, 257, 3, 128), device="cuda", dtype=torch.bfloat16)
    expected_scale = value.float().abs().max() / torch.finfo(torch.float8_e4m3fn).max
    expected = (value.float() / expected_scale).to(torch.float8_e4m3fn)

    actual, scale = quantize_fp8(value)

    assert torch.equal(actual, expected)
    assert torch.equal(scale, expected_scale.reshape(1))


@parametrize("sequence,heads", [(1, 1), (257, 3), (1024, 2)])
def test_mha_v4_v_fp8_quantization_matches_torch(sequence, heads):
    torch.manual_seed(29)
    value = torch.randn((2, sequence, heads, 128), device="cuda", dtype=torch.bfloat16)
    fp8_max = torch.finfo(dtypes.fp8).max
    expected_scale = value.float().abs().amax(dim=1).clamp_min(1e-12) * (1.0 / fp8_max)

    actual, scale = quantize_v_fp8(value)

    assert torch.equal(scale, expected_scale)
    assert torch.equal(actual, (value.float() / scale[:, None]).to(dtypes.fp8))


@skipif(
    get_gfx() not in ("gfx942", "gfx950"),
    reason="gfx942/gfx950 hd128 rotation",
)
@parametrize("dtype", [torch.bfloat16, torch.float16])
@parametrize("sequence,heads", [(1, 1), (129, 5), (2048, 1)])
def test_mha_v4_rotation_matches_an_explicit_hadamard_matrix(dtype, sequence, heads):
    """The rotation is the orthonormal hd128 Walsh-Hadamard transform, not merely self-consistent.

    Checked against a Sylvester matrix applied as an fp32 matmul, which shares no code with the
    kernel's butterfly. That pins the transform and its 1/sqrt(128) normalization, where comparing
    against another kernel would only pin the two against each other -- and the recipe test below
    cannot help, because it evaluates the same rotation on both sides.

    The comparison allows one output ULP: the matmul reduces in a different order than the
    kernel's butterfly, and that only cancels when the 128 inputs share an exponent range.
    """
    torch.manual_seed(31)
    value = torch.randn((1, sequence, heads, 128), device="cuda", dtype=dtype)
    rotated = torch.empty_like(value)
    rotate_activation_hd128(rotated, value)

    index = torch.arange(128, device=value.device)
    overlap = index.view(-1, 1) & index.view(1, -1)
    parity = torch.zeros_like(overlap)
    for bit in range(7):
        parity ^= (overlap >> bit) & 1
    hadamard = torch.where(parity.bool(), -1.0, 1.0)
    assert torch.equal(
        hadamard @ hadamard.T / 128, torch.eye(128, device=value.device)
    ), "the reference matrix is not an orthonormal Hadamard matrix"

    expected = (value.float().reshape(-1, 128) @ hadamard) / math.sqrt(128)
    # One output ULP, not bitwise: an fp32 sum of 128 mixed-exponent 16-bit values is only exact
    # when they share an exponent range, so the matmul's order and the butterfly's can land a bit
    # apart. Demanding equality just pins the kernel to whatever order the installed torch picks.
    torch.testing.assert_close(
        rotated.float(),
        expected.to(dtype).reshape(value.shape).float(),
        rtol=torch.finfo(dtype).eps,
        atol=torch.finfo(dtype).tiny,
    )


# Only the scale diverges on gfx942; the rotated values and the quantized codes match bitwise.
@skipif(
    get_gfx() != "gfx950",
    reason="gfx942 rotated FP8 scale is unexplained, tracked for the MI300X pass",
)
@parametrize("sequence,heads", [(257, 3), (512, 1), (2048, 1)])
def test_mha_v4_rotated_fp8_quantization_matches_reference(sequence, heads):
    torch.manual_seed(23)
    value = torch.randn((1, heads, sequence, 128), device="cuda", dtype=torch.bfloat16)
    value = value.permute(0, 2, 1, 3).contiguous()
    expected_rotated = _rotate_hd128_reference(value)
    rotated = torch.empty_like(value)
    rotate_activation_hd128(rotated, value)
    expected, expected_scale = quantize_fp8(expected_rotated)

    actual, scale = quantize_fp8_rotated(value)

    assert torch.equal(rotated, expected_rotated)
    assert torch.equal(actual, expected)
    # Values in the message: a bare equality failure here is not reproducible off the arch that saw it.
    assert torch.equal(
        scale, expected_scale
    ), f"scale {scale.item():.9e} vs expected {expected_scale.item():.9e}"


def test_mha_v4_rotated_fp8_quantization_rejects_noncontiguous_input():
    value = torch.randn((1, 1, 128, 2), device="cuda", dtype=torch.bfloat16)
    value = value.transpose(-1, -2)

    with expect_raises(ValueError, match="requires contiguous hd128 input"):
        quantize_fp8_rotated(value)


# The MX quantizers AITER_CHECK on gfx950, and that check aborts rather than raising.
@skipif(get_gfx() != "gfx950", reason="gfx950 MX quantization")
@parametrize(
    "quantize",
    [
        "quantize_fp8_rotated",
        "quantize_mxfp8_k",
        "quantize_mxfp4_k",
        "quantize_mxfp6_k",
    ],
)
def test_mha_v4_k_quantizers_reject_an_off_device_mean(quantize):
    """A host mean reached the kernel as a device pointer and faulted the GPU.

    Out of process because these checks abort rather than raise, as every AITER_CHECK in that
    translation unit does. All four quantizers share one validator, so all four are covered.
    """
    source = textwrap.dedent(f"""
        import torch
        from aiter.ops.mha_v4_quant import {quantize} as quantize

        value = torch.randn((1, 128, 2, 128), device="cuda", dtype=torch.bfloat16)
        quantize(value, torch.zeros((1, 2, 128), dtype=torch.float32))
        torch.cuda.synchronize()
        """)
    finished = subprocess.run(
        [sys.executable, "-c", source],
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
    )

    assert finished.returncode != 0
    assert "same GPU as input" in finished.stderr, finished.stderr[-2000:]


@skipif(
    get_gfx() not in ("gfx942", "gfx950"),
    reason="gfx942/gfx950 activation rotation",
)
def test_mha_v4_rotate_activation_hd128_accepts_empty_input():
    value = torch.empty((1, 0, 1, 128), device="cuda", dtype=torch.bfloat16)
    rotated = torch.empty_like(value)

    rotate_activation_hd128(rotated, value)

    assert rotated.shape == value.shape
    assert rotated.numel() == 0


# Runs out-of-process: the regression is a GPU memory fault, which aborts the interpreter rather
# than failing an assertion, and would take the rest of the session down with it.
_K_MEAN_OOB_PROBE = """
import os, sys
os.environ["PYTORCH_NO_CUDA_MEMORY_CACHING"] = "1"
import torch
from aiter.ops.mha_v4_quant import (
    quantize_mxfp4_k,
    quantize_mxfp6_k,
    quantize_mxfp8_k,
    rotate_activation_hd128,
)

seq, heads = {seq}, {heads}
k = torch.randn(1, seq, heads, 128, device="cuda", dtype=torch.bfloat16)
# Park the mean flush against the end of its own allocation so an over-read faults instead of
# silently landing in a neighbour's memory.
buf = torch.zeros(2 * 1024 * 1024 // 4, device="cuda")
mean = buf[-heads * 128 :].view(1, heads, 128)

if "{kernel}" == "hd128":
    out = torch.empty_like(k)
    rotate_activation_hd128(out, k, mean)
else:
    {{"mxfp8": quantize_mxfp8_k, "mxfp6": quantize_mxfp6_k, "mxfp4": quantize_mxfp4_k}}[
        "{kernel}"
    ](k, mean)
torch.cuda.synchronize()
"""


_K_MEAN_OOB_SHAPES = [(3975, 3), (999, 3), (1001, 5)]
_K_MEAN_OOB_KERNELS = [
    "hd128",
    param("mxfp8", skip=get_gfx() != "gfx950"),
    param("mxfp6", skip=get_gfx() != "gfx950"),
    param("mxfp4", skip=get_gfx() != "gfx950"),
]


def check_k_mean_bound(kernel, seq, heads):
    """The rotate kernels work in blocks of 8 rows and subtract the K mean before the row < m
    guard, so a row count that is not a multiple of 8 used to read a mean row past the end.
    """
    assert (
        seq * heads
    ) % 8, "shape must leave a partial 8-row block to exercise the bound"
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            _K_MEAN_OOB_PROBE.format(seq=seq, heads=heads, kernel=kernel),
        ],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert probe.returncode == 0, (
        f"{kernel} faulted at seq={seq} heads={heads} "
        f"(rows={seq * heads}, rows%8={seq * heads % 8}): {probe.stderr[-400:]}"
    )


@skipif(
    get_gfx() not in ("gfx942", "gfx950"),
    reason="gfx942/gfx950 activation rotation",
)
@parametrize("kernel", _K_MEAN_OOB_KERNELS)
@parametrize("seq,heads", _K_MEAN_OOB_SHAPES)
def test_mha_v4_rotate_kernels_bound_the_k_mean_read(kernel, seq, heads):
    check_k_mean_bound(kernel, seq, heads)


@skipif(
    get_gfx() not in ("gfx942", "gfx950"),
    reason="gfx942/gfx950 FP8 recipe validation",
)
def test_mha_v4_fp8_raw_recipe_matches_rotated_packed():
    torch.manual_seed(29)
    q = torch.randn((1, 512, 5, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    fp8_format = native_fp8_format()

    # mha_v4 smooths K before quantizing; packed callers pass the same mean themselves.
    q_quantized, q_descale = quantize_fp8_rotated(q)
    k_quantized, k_descale = quantize_fp8_rotated(k, _k_mean(k, _RawRecipeKind.FP8))
    v_quantized, v_descale = quantize_fp8(v)
    expected = mha_v4_packed(
        q_quantized,
        k_quantized,
        v_quantized,
        q_descale,
        k_descale,
        v_descale,
        fp8_format,
        fp8_format,
        fp8_format,
        *scale_modes_for_formats(fp8_format, fp8_format, fp8_format),
    )

    actual = mha_v4(q, k, v, fp8_format, fp8_format, fp8_format)
    compiled = torch.compile(mha_v4, fullgraph=True)(
        q, k, v, fp8_format, fp8_format, fp8_format
    )
    torch.cuda.synchronize()

    assert torch.equal(actual, expected)
    assert torch.equal(compiled, expected)


_MX_RECIPE_FORMATS = {"mxfp4": AttentionFormat.MXFP4, "mxfp6": AttentionFormat.MXFP6}
# MXFP8 is selected by the E8M0 scale modes, not by a distinct format.
_MXFP8_SCALE_MODES = {
    "q_scale_mode": AttentionScaleMode.E8M0_PER_1X32,
    "k_scale_mode": AttentionScaleMode.E8M0_PER_1X32,
    "v_scale_mode": AttentionScaleMode.F32_PER_TENSOR,
}


def _mx_recipe_args(recipe):
    """(formats, scale-mode keywords) that select an MX recipe through mha_v4."""
    if recipe == "mxfp8":
        # MXFP8 rows are OCP E4M3 on every arch, and native_fp8_format() is FNUZ on gfx942.
        return (AttentionFormat.FP8_E4M3,) * 3, _MXFP8_SCALE_MODES
    return (_MX_RECIPE_FORMATS[recipe],) * 3, {}


def _k_smooth_mean_reference(k):
    stride = max(1, k.shape[1] // _K_SMOOTH_SAMPLE_ROWS)
    sample = k[:, ::stride].float()
    mean = sample.mean(dim=1)
    row_sq = sample.pow(2).sum(dim=-1).mean(dim=1)
    gate = mean.pow(2).sum(dim=-1) > _K_SMOOTH_MIN_COMMON**2 * row_sq
    return mean * gate.unsqueeze(-1)


@skipif(
    get_gfx() not in ("gfx942", "gfx950"),
    reason="gfx942/gfx950 MHA v4 K smoothing",
)
@parametrize(
    "batch,seq,heads,head_dim,misaligned",
    [
        (1, 100, 3, 128, False),
        (2, 2048, 4, 256, False),
        (1, 4096, 16, 256, False),
        (1, 65536, 5, 128, False),
        (1, 3000, 4, 128, True),
    ],
)
def test_mha_v4_k_smooth_mean_matches_reference(
    batch, seq, heads, head_dim, misaligned
):
    """The fused gate keeps the strided-sample definition, on a head-sliced (strided) K view."""
    torch.manual_seed(5)
    shape = (batch, seq, heads + 2, head_dim)
    wide = torch.randn(shape, device="cuda")
    direction = torch.randn((batch, 1, heads + 2, head_dim), device="cuda")
    # Odd heads carry a dominant shared direction, so both gate outcomes run.
    common = (torch.arange(heads + 2, device="cuda") % 2 * 16.0).view(1, 1, -1, 1)
    wide = (wide + common * direction).to(torch.bfloat16)
    if misaligned:
        # One element of offset takes the rows off 16-byte alignment.
        storage = torch.empty(wide.numel() + 1, device="cuda", dtype=torch.bfloat16)
        storage[1:].view(shape).copy_(wide)
        wide = storage[1:].view(shape)
    k = wide[:, :, 1 : heads + 1]

    expected = _k_smooth_mean_reference(k)
    actual = _k_mean(k, _RawRecipeKind.FP8)

    gated = expected.abs().amax(dim=-1) > 0
    assert gated.any() and not gated.all(), "case must exercise both gate outcomes"
    assert torch.equal(actual.abs().amax(dim=-1) > 0, gated)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@skipif(
    get_gfx() not in ("gfx942", "gfx950"),
    reason="gfx942/gfx950 MHA v4 K smoothing",
)
@parametrize(
    "batch,seq,heads,head_dim",
    [
        (40, 2048, 4, 256),
        (200, 300, 5, 128),
        (70, 3000, 8, 64),
    ],
)
def test_mha_v4_k_smooth_mean_ignores_the_batch(batch, seq, heads, head_dim):
    """A sequence's mean is bitwise the same alone and in any batch."""
    torch.manual_seed(7)
    one = torch.randn((1, seq, heads, head_dim), device="cuda")
    one = one + 16.0 * torch.randn((1, 1, heads, head_dim), device="cuda")
    one = one.to(torch.bfloat16)
    alone = _k_mean(one, _RawRecipeKind.FP8)
    assert (alone.abs().amax(dim=-1) > 0).all(), "a closed gate compares zeros"
    batched = _k_mean(one.expand(batch, -1, -1, -1).contiguous(), _RawRecipeKind.FP8)
    assert torch.equal(batched, alone.expand(batch, -1, -1))


@skipif(
    get_gfx() not in ("gfx942", "gfx950") or torch.cuda.device_count() < 2,
    reason="gfx942/gfx950 MHA v4 K smoothing on two devices",
)
def test_mha_v4_k_smooth_mean_runs_on_k_device():
    """K on another device than the current one, which has a side stream current."""
    torch.manual_seed(5)
    k = torch.randn((1, 2048, 4, 128), device="cuda:1").to(torch.bfloat16)
    expected = _k_smooth_mean_reference(k)
    with torch.cuda.device(0), torch.cuda.stream(torch.cuda.Stream(0)):
        actual = _k_mean(k, _RawRecipeKind.FP8)
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)
    assert actual.device == k.device
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@skipif(
    get_gfx() not in ("gfx942", "gfx950"),
    reason="gfx942/gfx950 MHA v4 K smoothing",
)
def test_mha_v4_k_smooth_mean_rejects_unsupported_inputs():
    """Arguments the HIP op would abort the process on raise instead."""
    k = torch.zeros((1, 64, 2, 128), device="cuda", dtype=torch.bfloat16)
    cases = [
        (k.cpu(), _K_SMOOTH_SAMPLE_ROWS, "BSHD input on a GPU"),
        (k[0], _K_SMOOTH_SAMPLE_ROWS, "BSHD input on a GPU"),
        (k.float(), _K_SMOOTH_SAMPLE_ROWS, "BF16 or FP16 input"),
        (k[..., :96], _K_SMOOTH_SAMPLE_ROWS, "head dimension 64, 128 or 256"),
        (k[..., ::2], _K_SMOOTH_SAMPLE_ROWS, "contiguous last dimension"),
        (k, 0, "positive sample_rows"),
    ]
    for bad, sample_rows, match in cases:
        with expect_raises(ValueError, match=match):
            k_smooth_mean(bad, sample_rows, _K_SMOOTH_MIN_COMMON)


@skipif(
    get_gfx() not in ("gfx942", "gfx950"),
    reason="gfx942/gfx950 FP8 recipe validation",
)
# The FP8 arm is real gfx942 coverage; the MX arms would reach quantizers that AITER_CHECK on
# gfx950, and that check aborts the process rather than raising.
@parametrize(
    "recipe,head_dim",
    [
        ("fp8", 128),
        param("mxfp8", 128, skip=get_gfx() != "gfx950"),
        param("mxfp4", 128, skip=get_gfx() != "gfx950"),
        # hd256 routes K and its mean through a half-head view a 128 head never exercises.
        param("mxfp4", 256, skip=get_gfx() != "gfx950"),
        param("mxfp6", 256, skip=get_gfx() != "gfx950"),
        param("mxfp8", 256, skip=get_gfx() != "gfx950"),
    ],
)
def test_mha_v4_quantized_tolerates_k_common_mode(recipe, head_dim):
    """A direction shared by every key must not cost accuracy.

    Softmax is shift invariant in such a component, so the reference barely moves; only the
    quantizers care. Without the mean subtraction the error grows several-fold here, so this
    is the tripwire for silently dropping it.
    """
    torch.manual_seed(17)
    q = torch.randn((1, 1024, 4, head_dim), device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(q)
    base_k = torch.randn_like(q)
    direction = torch.randn((1, 1, 4, head_dim), device="cuda", dtype=torch.bfloat16)

    if recipe == "fp8":
        formats = (native_fp8_format(),) * 3
        scale_modes = {}
    else:
        formats, scale_modes = _mx_recipe_args(recipe)

    errors = []
    for common in (0.0, 16.0):
        k = base_k + common * direction
        reference = _dense_reference(q.float(), k.float(), v.float(), k.shape[1])
        out = mha_v4(q, k, v, *formats, **scale_modes)
        errors.append(
            ((out.float() - reference).norm() / reference.norm()).item(),
        )

    assert errors[1] < 1.5 * errors[0], (
        f"{recipe} degrades under a shared K direction: "
        f"{errors[0]:.4f} -> {errors[1]:.4f}; is K smoothing still applied?"
    )


# gfx942 stores LSE on every dense row it has, but has no MX rows.
_GFX950_ONLY = get_gfx() != "gfx950"


@skipif(get_gfx() not in ("gfx942", "gfx950"), reason="gfx942/gfx950 LSE")
@parametrize(
    "recipe,head_dim",
    [
        ("fp8", 128),
        param("mxfp8", 128, skip=_GFX950_ONLY),
        param("mxfp4", 128, skip=_GFX950_ONLY),
        param("mxfp4", 256, skip=_GFX950_ONLY),
        param("mxfp6", 256, skip=_GFX950_ONLY),
        param("mxfp8", 256, skip=_GFX950_ONLY),
    ],
)
def test_mha_v4_lse_survives_k_common_mode(recipe, head_dim):
    """K smoothing must not leak into the exported LSE.

    Smoothing runs the kernel against k - k_mean, shifting every score by the per-query constant
    q @ k_mean. Output cannot see it -- a shift shared by all keys cancels in the softmax -- so
    only the LSE carries it. Chunked consumers weight each chunk by exp(lse) and derive their own
    k_mean per chunk, so an uncorrected shift mis-weights the chunks; ring attention lost a third
    of its output norm this way while every output test stayed green.
    """
    torch.manual_seed(17)
    q = torch.randn((1, 1024, 4, head_dim), device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(q)
    base_k = torch.randn_like(q)
    direction = torch.randn((1, 1, 4, head_dim), device="cuda", dtype=torch.bfloat16)

    if recipe == "fp8":
        formats = (native_fp8_format(),) * 3
        scale_modes = {}
    else:
        formats, scale_modes = _mx_recipe_args(recipe)

    softmax_scale = q.shape[-1] ** -0.5
    errors = []
    for common in (0.0, 16.0):
        k = base_k + common * direction
        scores = (
            q.float().permute(0, 2, 1, 3) @ k.float().permute(0, 2, 3, 1)
        ) * softmax_scale
        reference = torch.logsumexp(scores, dim=-1)
        _, lse = mha_v4(
            q,
            k,
            v,
            *formats,
            return_lse=True,
            softmax_scale=softmax_scale,
            **scale_modes,
        )
        errors.append((lse.float() - reference).abs().max().item())

    assert (
        _k_mean(base_k + 16.0 * direction, _RawRecipeKind.FP8).abs().max() > 0
    ), "K smoothing did not engage, so this case cannot detect the leak"
    assert errors[1] < errors[0] + 0.5, (
        f"{recipe} LSE degrades under a shared K direction: "
        f"{errors[0]:.4f} -> {errors[1]:.4f} nats; is the k_mean shift still "
        "added back into the LSE?"
    )


@skipif(get_gfx() != "gfx950", reason="gfx950 MXFP8 quantization")
@parametrize("case", ["random", "zero", "powers", "extreme"])
def test_mha_v4_mxfp8_q_matches_unfused_pipeline(case):
    from aiter import dtypes

    if case == "random":
        torch.manual_seed(29)
        value = torch.randn((1, 129, 5, 128), device="cuda", dtype=torch.bfloat16)
    elif case == "zero":
        value = torch.zeros((1, 7, 5, 128), device="cuda", dtype=torch.bfloat16)
    elif case == "powers":
        powers = torch.tensor(
            [0.0] + [2.0**exponent for exponent in range(-12, 13)],
            device="cuda",
            dtype=torch.bfloat16,
        )
        value = powers.repeat((128 + powers.numel() - 1) // powers.numel())[:128]
        value = value.reshape(1, 1, 1, 128)
    else:
        # The butterfly grows intermediates 128x before its final divide, and bf16 shares f32's
        # exponent range, so bf16.max here rotates to inf/NaN and the two paths then only agree
        # on an encoding neither of them promises. This is the largest input that stays finite.
        value = torch.full(
            (1, 1, 1, 128),
            torch.finfo(torch.bfloat16).max / 128,
            device="cuda",
            dtype=torch.bfloat16,
        )

    multiplier = mha_v4_q_multiplier(128**-0.5)
    rotated = torch.empty_like(value)
    rotate_activation_hd128(rotated, value)
    expected, expected_scale = dynamic_mxfp8_quant(
        rotated * multiplier, quant_dtype=dtypes.fp8
    )

    actual, scale = quantize_mxfp8_q(value, multiplier)

    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(scale, expected_scale)


@skipif(get_gfx() != "gfx950", reason="gfx950 MXFP8 quantization")
@parametrize("case", ["random", "zero", "extreme"])
def test_mha_v4_mxfp8_k_matches_unfused_pipeline(case):
    from aiter import dtypes

    if case == "random":
        torch.manual_seed(41)
        value = torch.randn((1, 129, 5, 128), device="cuda", dtype=torch.bfloat16)
    elif case == "zero":
        value = torch.zeros((1, 7, 5, 128), device="cuda", dtype=torch.bfloat16)
    else:
        # Largest input the butterfly keeps finite; see the Q case above.
        value = torch.full(
            (1, 1, 1, 128),
            torch.finfo(torch.bfloat16).max / 128,
            device="cuda",
            dtype=torch.bfloat16,
        )

    rotated = torch.empty_like(value)
    rotate_activation_hd128(rotated, value)
    expected, expected_scale = dynamic_mxfp8_quant(rotated, quant_dtype=dtypes.fp8)

    actual, scale = quantize_mxfp8_k(value)

    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(scale, expected_scale)


@skipif(get_gfx() != "gfx950", reason="gfx950 per-tensor quantization")
@parametrize("quantize", [quantize_int8, quantize_fp8, quantize_fp8_rotated])
def test_mha_v4_per_tensor_quantization_handles_zero(quantize):
    value = torch.zeros((1, 128, 2, 128), device="cuda", dtype=torch.bfloat16)

    actual, scale = quantize(value)

    assert torch.count_nonzero(actual) == 0
    assert torch.equal(scale, torch.ones_like(scale))


def _stock_mxfp8_operands(q, k, v, multiplier):
    """mha_v4's MXFP8 hd128 quantize calls without the fused chain, in its order."""
    k_mean = k_smooth_mean(k, _K_SMOOTH_SAMPLE_ROWS, _K_SMOOTH_MIN_COMMON)
    v_quantized, v_scale = quantize_fp8(v)
    q_quantized, q_scale = quantize_mxfp8_q(q, multiplier)
    k_quantized, k_scale = quantize_mxfp8_k(k, k_mean)
    return q_quantized, q_scale, k_quantized, k_scale, v_quantized, v_scale, k_mean


def _storage_bytes(tensor):
    """Every byte of a tensor's storage: for the Q scales, the zeroed gather slack too."""
    return torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
        tensor.untyped_storage()
    )


def _quant_chain_inputs(case, batch, sequence, heads, dtype):
    """Q, K and V for one input case of the quantize chains' byte checks."""
    shape = (batch, sequence, heads, 128)
    q = torch.randn(shape, device="cuda", dtype=dtype)
    k = torch.randn(shape, device="cuda", dtype=dtype)
    v = torch.randn(shape, device="cuda", dtype=dtype)
    if case == "outliers":
        q[..., 7] *= 4
        k[..., 3] *= 4
        v[..., 11] *= 20
        # V also holds +0 and -0 among its normal values.
        v.view(-1)[::7] = 0.0
        v.view(-1)[::11] = -0.0
    elif case in ("shared", "near_gate"):
        # A per-(head, channel) offset shared by every key opens the K-mean gate; at noise
        # 0.62 the sample sits near its 0.85 threshold, on either side per head.
        noise = 0.3 if case == "shared" else 0.62
        offset = torch.randn((1, 1, heads, 128), device="cuda", dtype=torch.float32)
        k = (k.float() * noise + offset).to(dtype)
    elif case == "zero_k":
        k.zero_()
    elif case == "tiny_k":
        # Keys of order 1e-6: on fp16 some rotated values underflow to -0, which main's fp16
        # kernel writes as +0 codes.
        k = (k.float() * 1e-6).to(dtype)
    elif case == "zero_v":
        v.zero_()
    elif case == "v_midpoints":
        # Every normal value of the dtype up to 448 * 7/256, each with both signs, largest first,
        # so the V scale is 7/256 at every shape. Some products land next to fp8 rounding
        # midpoints, where the hardware reciprocal of 7/256 rounds otherwise than IEEE 1 / scale.
        ends = torch.tensor([448 * 7 / 256, torch.finfo(dtype).tiny], dtype=dtype)
        top, tiny = ends.view(torch.int16).tolist()
        magnitudes = torch.arange(top, tiny - 1, -1, dtype=torch.int16).view(dtype)
        values = torch.stack([magnitudes, -magnitudes], dim=1).flatten()
        tiles = -(-v.numel() // values.numel())
        v = values.repeat(tiles)[: v.numel()].reshape(shape).to("cuda")
    elif case == "signed_zeros":
        # +0 and -0 among normal values of Q, K and V; Q's first row and one 32-token V block
        # of channel 0 are all -0.
        for t in (q, k, v):
            t.view(-1)[::7] = 0.0
            t.view(-1)[::11] = -0.0
        q[0, 0, 0] = -0.0
        v[0, :32, 0, 0] = -0.0
    elif case == "subnormal":
        # Every fifth element of Q, K and V a subnormal of the dtype, of either sign.
        tiny = torch.finfo(dtype).tiny / 8
        for t in (q, k, v):
            t.view(-1)[::5] = tiny
            t.view(-1)[::10] = -tiny
    elif case == "v_at_limit":
        # One element at the chain's documented limit, 448 * 2^-116: with a largest |v| from there
        # up, every bf16 subnormal rounds to a zero code. The rest is the largest bf16 subnormal,
        # which the chain flushes and the stock calls keep. fp16 has no value as small as the
        # limit, so there the rest is fp16's largest subnormal, which neither flushes.
        info = torch.finfo(dtype)
        v.fill_(info.tiny * (1 - info.eps))
        v.view(-1)[::2] *= -1
        v[0, 0, 0, 0] = 448 * 2.0**-116 if dtype == torch.bfloat16 else info.tiny
    elif case == "wide":
        # Each row scaled by a power of two from 2^-20 to 2^20 (2^-12 to 2^12 in fp16, where
        # 2^20 overflows), so the E8M0 scales span a wide range.
        top = 20 if dtype == torch.bfloat16 else 12
        power = torch.randint(-top, top + 1, shape[:3] + (1,), device="cuda")
        q, k, v = ((t.float() * torch.exp2(power.float())).to(dtype) for t in (q, k, v))
    elif case == "v_tail_max":
        # V's largest value in each head's last token, which the MXFP6 V pack repeats into the
        # tokens past the sequence in the last tile.
        v[:, -1, :, 0] = 100.0
    elif case in ("misaligned_q", "misaligned_k", "misaligned_v"):
        # A contiguous view 4 bytes into its buffer. K takes the moments kernel's scalar loads,
        # and quantize_mxfp8_qkv routes such a V to the stock calls.
        operands = {"q": q, "k": k, "v": v}
        source = operands[case[-1]]
        buffer = torch.empty(source.numel() + 2, device="cuda", dtype=dtype)
        operands[case[-1]] = buffer[2:].view(shape).copy_(source)
        q, k, v = operands["q"], operands["k"], operands["v"]
    return q, k, v


_MXFP8_CHAIN_CASES = (
    "gauss",
    "outliers",
    "shared",
    "near_gate",
    "zero_k",
    "tiny_k",
    "zero_v",
    "v_midpoints",
    "subnormal",
    "v_at_limit",
    "misaligned_k",
    "misaligned_v",
)


@skipif(get_gfx_runtime() != "gfx950", reason="gfx950 MXFP8 quantization")
@parametrize("case", _MXFP8_CHAIN_CASES)
@parametrize(
    "batch,sequence,heads,dtype",
    [
        # Two attention shapes of FLUX.3 [klein] at 2048x2048 in xDiT under Ulysses 4: each rank
        # holds 6 of its 24 heads, and the SDMA all-to-all runs them in 2 groups of 3.
        (1, 16464, 3, torch.bfloat16),
        (1, 16384, 3, torch.bfloat16),
        # Q-scale slack of 0, 1020 and 4 bytes per head at 256, 257 and 255 rows; every K row
        # in the sample (S <= 4095) or one in 2 (S = 4096..6143); and one to 8 chunks.
        (1, 255, 2, torch.bfloat16),
        (1, 256, 2, torch.bfloat16),
        (1, 257, 2, torch.bfloat16),
        (1, 4095, 1, torch.bfloat16),
        (1, 4096, 1, torch.bfloat16),
        (2, 1000, 24, torch.bfloat16),
        (1, 333, 1, torch.bfloat16),
        (3, 700, 5, torch.bfloat16),
        (1, 1, 1, torch.bfloat16),
        (1, 15, 1, torch.bfloat16),
        (1, 16464, 3, torch.float16),
        (3, 700, 5, torch.float16),
    ],
)
def test_mha_v4_mxfp8_quant_chain_matches_stock(case, batch, sequence, heads, dtype):
    """The fused chain writes every byte the stock calls write, the Q-scale slack included."""
    torch.manual_seed(batch * 1009 + sequence * 31 + heads)
    q, k, v = _quant_chain_inputs(case, batch, sequence, heads, dtype)
    multiplier = mha_v4_q_multiplier(128**-0.5)
    assert mxfp8_quant_chain_applies(q, k, v, _K_SMOOTH_SAMPLE_ROWS)

    expected = _stock_mxfp8_operands(q, k, v, multiplier)
    actual = quantize_mxfp8_qkv(
        q, k, v, multiplier, _K_SMOOTH_SAMPLE_ROWS, _K_SMOOTH_MIN_COMMON
    )

    names = ("q", "q_scale", "k", "k_scale", "v", "v_scale", "k_mean")
    for name, want, got in zip(names, expected, actual):
        assert got.shape == want.shape and got.dtype == want.dtype, name
        assert torch.equal(got.view(torch.uint8), want.view(torch.uint8)), name
    assert torch.equal(
        _storage_bytes(actual[1]), _storage_bytes(expected[1])
    ), "Q slack"
    if case in ("shared", "gauss") and sequence > 1:
        # The gate opens on the shared offset and stays shut on noise; a one-row sample is its
        # own mean, which opens the gate on any K.
        assert bool(actual[6].any()) == (case == "shared")


# Per recipe: its formats and scale modes, the predicate mha_v4 asks, and a kernel of its chain.
_QUANT_CHAIN_RECIPES = {
    "mxfp8": (
        *_mx_recipe_args("mxfp8"),
        "mxfp8_quant_chain_applies",
        "mxfp8_quant_chain_kv",
    ),
    "mxfp6": (
        *_mx_recipe_args("mxfp6"),
        "mxfp6_quant_chain_applies",
        "mxfp6_quant_chain_kq",
    ),
    # MXFP6 Q and K with an MXFP4 or FP8 V: the MXFP6 chain does not apply.
    "f6f4": (
        (AttentionFormat.MXFP6,) * 2 + (AttentionFormat.MXFP4,),
        {},
        "mxfp6_quant_chain_applies",
        "mxfp6_quant_chain_kq",
    ),
    "f6f8": (
        (AttentionFormat.MXFP6,) * 2 + (AttentionFormat.FP8_E4M3,),
        {},
        "mxfp6_quant_chain_applies",
        "mxfp6_quant_chain_kq",
    ),
}


@skipif(get_gfx_runtime() != "gfx950", reason="gfx950 MX validation")
@parametrize(
    "recipe,head_dim,fused",
    [
        ("mxfp8", 128, True),
        ("mxfp8", 256, False),
        ("mxfp6", 128, True),
        ("mxfp6", 256, False),
        ("f6f4", 128, False),
        ("f6f8", 128, False),
    ],
)
def test_mha_v4_mx_takes_the_quant_chain(recipe, head_dim, fused):
    """mha_v4 runs a recipe's fused chain at hd128, MXFP6's only with an MXFP6 V, and the stock
    calls elsewhere; each gives the output and LSE it gives with the chain switched off.
    """
    torch.manual_seed(37)
    q = torch.randn((1, 512, 4, head_dim), device="cuda", dtype=torch.bfloat16)
    k = (torch.randn_like(q).float() * 0.3 + 1.0).to(torch.bfloat16)
    v = torch.randn_like(q)
    formats, modes, predicate, kernel = _QUANT_CHAIN_RECIPES[recipe]

    def run():
        return mha_v4(q, k, v, *formats, return_lse=True, **modes)

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as profile:
        out, lse = run()
        torch.cuda.synchronize()
    launched = any(kernel in event.name for event in profile.events())
    assert launched == fused

    with patched_attr(mha_v4_module, predicate, lambda *_: False):
        stock_out, stock_lse = run()
    assert torch.equal(out, stock_out)
    assert torch.equal(lse, stock_lse)


# One case per condition of the chains' predicates: each input fails that condition alone.
_QUANT_CHAIN_REFUSED = (
    "not_4d",
    "head_dim_64",
    "shapes_differ",
    "zero_rows",
    "fp32",
    "mixed_dtype",
    "cpu",
    "k_on_cpu",
    "strided_q",
    "strided_k",
    "strided_v",
    "no_sample",
    "gfx942",
    "grid",
)
# Per chain: its predicate, its op, and the size bound its predicate calls.
_QUANT_CHAINS = {
    "mxfp8": (
        mxfp8_quant_chain_applies,
        quantize_mxfp8_qkv,
        "_mxfp8_quant_chain_grid_fits",
    ),
    "mxfp6": (mxfp6_quant_chain_applies, quantize_mxfp6_qkv, "_mxfp6_quant_chain_fits"),
}


@parametrize("chain", list(_QUANT_CHAINS))
@parametrize("case", _QUANT_CHAIN_REFUSED)
def test_mha_v4_mx_quant_chain_refuses_with_value_error(chain, case):
    """Each chain's op raises ValueError for what its predicate refuses, where its launcher's
    checks would abort the process. Off gfx950 (a stub of the live arch here) and past the size
    bound (a stub of the bound) it refuses operands it otherwise takes."""
    applies, op, bound = _QUANT_CHAINS[chain]
    shape = {
        "not_4d": (64, 2, 128),
        "head_dim_64": (1, 64, 2, 64),
        "zero_rows": (1, 0, 2, 128),
    }.get(case, (1, 64, 2, 128))
    dtype = torch.float32 if case == "fp32" else torch.bfloat16
    device = "cpu" if case == "cpu" else "cuda"
    q, k, v = (torch.randn(shape, device=device, dtype=dtype) for _ in range(3))
    if case == "shapes_differ":
        k = torch.randn((1, 32, 2, 128), device=device, dtype=dtype)
    elif case == "mixed_dtype":
        k = k.half()
    elif case == "k_on_cpu":
        k = k.cpu()
    elif case.startswith("strided_"):
        operands = {"strided_q": q, "strided_k": k, "strided_v": v}
        strided = operands[case].transpose(1, 2).contiguous().transpose(1, 2)
        q, k, v = (strided if role == case else t for role, t in operands.items())
    sample_rows = 0 if case == "no_sample" else _K_SMOOTH_SAMPLE_ROWS
    name, value = {
        "gfx942": ("get_gfx_runtime", lambda: "gfx942"),
        "grid": (bound, lambda *_: False),
    }.get(case, ("get_gfx_runtime", mha_v4_quant_module.get_gfx_runtime))
    with patched_attr(mha_v4_quant_module, name, value):
        assert not applies(q, k, v, sample_rows)
        with expect_raises(ValueError, match=f"quantize_{chain}_qkv takes"):
            op(q, k, v, 1.0, sample_rows, _K_SMOOTH_MIN_COMMON)


@parametrize(
    "sequence,first_too_large",
    [(1, 16_268_814), (4, 14_913_080), (16, 11_184_810), (4096, 87_382)],
)
def test_mha_v4_mxfp8_quant_chain_grid_bound(sequence, first_too_large):
    """Past a size, a chain launch outgrows HSA's 32-bit work-item count (the gate launch at
    short sequences, the kv launch at long ones); the predicate refuses that size."""
    rows = _K_SMOOTH_SAMPLE_ROWS
    assert _mxfp8_quant_chain_grid_fits(first_too_large - 1, sequence, rows)
    assert not _mxfp8_quant_chain_grid_fits(first_too_large, sequence, rows)


def _stock_mxfp6_operands(q, k, v, multiplier):
    """mha_v4's MXFP6 hd128 quantize calls without the fused chain, in its order."""
    k_mean = k_smooth_mean(k, _K_SMOOTH_SAMPLE_ROWS, _K_SMOOTH_MIN_COMMON)
    q_quantized, q_scale = quantize_mxfp6_q(q, multiplier)
    k_raw, k_scale_raw = quantize_mxfp6_k(k, k_mean)
    v_quantized, v_scale = quantize_v_mxfp6_fp6_p(v)
    return q_quantized, q_scale, k_raw, k_scale_raw, v_quantized, v_scale, k_mean


def _mxfp6_bytes(outputs, batch, sequence, heads):
    """(written, unwritten) bytes of the MXFP6 operands, by name. The stock producers write every
    byte of Q, the Q-scale and V-scale storage with their zeroed slack, the V storage with its
    zeroed slack, and the K mean. Of the 17408-byte K records they leave [12288, 16384) unwritten,
    and the 256 bytes after them; of the K scales, the 64 bytes after them."""
    q_quantized, q_scale, k_raw, k_scale_raw, v_quantized, v_scale, k_mean = outputs
    tiles = -(-sequence // 128)
    records = k_raw[: batch * heads * tiles * 17408].view(-1, 17408)
    k_scale_bytes = batch * sequence * heads * 4
    written = {
        "q": q_quantized.view(-1),
        "q_scale": _storage_bytes(q_scale),
        "k": torch.cat((records[:, :12288], records[:, 16384:]), dim=1).view(-1),
        "k_scale": k_scale_raw[:k_scale_bytes],
        "v": _storage_bytes(v_quantized),
        "v_scale": _storage_bytes(v_scale),
        "k_mean": k_mean.view(torch.uint8).view(-1),
    }
    unwritten = {
        "k_reserved": records[:, 12288:16384].reshape(-1),
        "k_slack": k_raw[records.numel() :],
        "k_scale_slack": k_scale_raw[k_scale_bytes:],
    }
    return written, unwritten


_MXFP6_CHAIN_CASES = (
    "gauss",
    "outliers",
    "shared",
    "near_gate",
    "zero_k",
    "tiny_k",
    "zero_v",
    "signed_zeros",
    "subnormal",
    "wide",
    "v_tail_max",
    "misaligned_q",
    "misaligned_k",
    "misaligned_v",
)


@skipif(get_gfx_runtime() != "gfx950", reason="gfx950 MXFP6 quantization")
@parametrize("case", _MXFP6_CHAIN_CASES)
@parametrize(
    "batch,sequence,heads,dtype",
    [
        # The attention shapes of FLUX.3 [klein] at 2048x2048 in xDiT under Ulysses 4: image and
        # text tokens, or image tokens alone, 3 heads per SDMA group; and the text blocks.
        (1, 16464, 3, torch.bfloat16),
        (1, 16384, 3, torch.bfloat16),
        (1, 80, 24, torch.bfloat16),
        # 1, 0 and 127 K pad tokens per head at 127, 128 and 129 tokens; Q-scale slack of 1, 0
        # and 255 rows at 255, 256 and 257; one or two K blocks per head at 31 and 33.
        (1, 127, 2, torch.bfloat16),
        (1, 128, 2, torch.bfloat16),
        (1, 129, 2, torch.bfloat16),
        (1, 255, 2, torch.bfloat16),
        (1, 256, 2, torch.bfloat16),
        (1, 257, 2, torch.bfloat16),
        (1, 31, 1, torch.bfloat16),
        (1, 33, 1, torch.bfloat16),
        # Every K row in the sample, or one in 2; one to 8 chunks.
        (1, 4095, 1, torch.bfloat16),
        (1, 4096, 1, torch.bfloat16),
        (1, 15, 1, torch.bfloat16),
        (1, 1, 1, torch.bfloat16),
        (2, 1000, 24, torch.bfloat16),
        (3, 700, 5, torch.bfloat16),
        # More pad and slack than 64 blocks of 256 threads zero in one pass.
        (6, 129, 32, torch.bfloat16),
        (1, 16464, 3, torch.float16),
        (3, 700, 5, torch.float16),
    ],
)
def test_mha_v4_mxfp6_quant_chain_matches_stock(case, batch, sequence, heads, dtype):
    """The fused chain writes every byte the stock calls write, the zeroed slack of the Q and V
    scales and K's pad tokens included, and leaves the bytes they leave."""
    torch.manual_seed(batch * 1009 + sequence * 31 + heads)
    q, k, v = _quant_chain_inputs(case, batch, sequence, heads, dtype)
    multiplier = mha_v4_q_multiplier(128**-0.5)
    assert mxfp6_quant_chain_applies(q, k, v, _K_SMOOTH_SAMPLE_ROWS)

    expected = _stock_mxfp6_operands(q, k, v, multiplier)
    actual = quantize_mxfp6_qkv(
        q, k, v, multiplier, _K_SMOOTH_SAMPLE_ROWS, _K_SMOOTH_MIN_COMMON
    )
    names = ("q", "q_scale", "k_raw", "k_scale_raw", "v", "v_scale", "k_mean")
    for name, want, got in zip(names, expected, actual):
        assert got.shape == want.shape and got.stride() == want.stride(), name
        assert got.dtype == want.dtype, name
        assert got.untyped_storage().nbytes() == want.untyped_storage().nbytes(), name
    want, _ = _mxfp6_bytes(expected, batch, sequence, heads)
    got, _ = _mxfp6_bytes(actual, batch, sequence, heads)
    for name in want:
        assert torch.equal(got[name], want[name]), name

    # Again into the same buffers filled with 0xA5 bytes, so that a byte the chain does not
    # write cannot match by chance, and the bytes the stock calls leave stay 0xA5.
    partial = mha_v4_quant_module._k_smooth_mean_partial(k, _K_SMOOTH_SAMPLE_ROWS)
    buffers = (
        actual[0],
        _storage_bytes(actual[1]),
        actual[2],
        actual[3],
        _storage_bytes(actual[4]),
        _storage_bytes(actual[5]),
        actual[6],
        partial,
    )
    for buffer in buffers:
        buffer.view(torch.uint8).fill_(0xA5)
    with torch.cuda.device(q.device):
        mha_v4_quant_module._mxfp6_quant_chain_hip(
            *buffers,
            q,
            k,
            v,
            multiplier,
            _K_SMOOTH_SAMPLE_ROWS,
            _K_SMOOTH_MIN_COMMON,
        )
    got, untouched = _mxfp6_bytes(actual, batch, sequence, heads)
    for name in want:
        assert torch.equal(got[name], want[name]), f"{name} into 0xA5"
    for name, rest in untouched.items():
        assert bool((rest == 0xA5).all()), name
    if case in ("shared", "gauss") and sequence > 1:
        # The gate opens on the shared offset and stays shut on noise; a one-row sample is its
        # own mean, which opens the gate on any K.
        assert bool(actual[6].any()) == (case == "shared")


@parametrize(
    "sequence,first_too_large",
    [
        (1, 5_592_384),
        (16, 5_592_384),
        (33, 5_534_752),
        (128, 2_097_152),
        (129, 1_857_685),
        (16464, 16_297),
    ],
)
def test_mha_v4_mxfp6_quant_chain_launch_limits(sequence, first_too_large):
    """Past a size, an MXFP6 chain launch outgrows HSA's 32-bit work-item count (the stats launch
    at short sequences, the kq launch at longer ones), and past 2^20 heads its K rows lie too far
    apart for one buffer; the predicate refuses those sizes. One head; the batch varies.
    """
    rows = _K_SMOOTH_SAMPLE_ROWS
    assert _mxfp6_quant_chain_fits(first_too_large - 1, sequence, 1, rows)
    assert not _mxfp6_quant_chain_fits(first_too_large, sequence, 1, rows)
    assert _mxfp6_quant_chain_fits(1, 1, 2**20, rows)
    assert not _mxfp6_quant_chain_fits(1, 1, 2**20 + 1, rows)


def test_mha_v4_raw_buffer_sizes_are_stable():
    assert fp6_k_raw_buffer_sizes(1, 128, 1) == (17408 + 256, 128 * 4 + 64)
    assert fp6_k_raw_buffer_sizes(2, 129, 3) == (
        2 * 3 * 2 * 17408 + 256,
        2 * 129 * 3 * 4 + 64,
    )
    assert fp4_v_padded_sequence(128) == 128
    assert fp4_v_padded_sequence(129) == 256
    assert fp4_v_raw_buffer_size(2, 129, 3) == 2 * 256 * 3 * 64 + 64


@parametrize("batch,sequence,heads", [(1, 128, 5), (1, 129, 2), (2, 257, 3)])
def test_mha_v4_mxfp4_v_backing_storage_covers_logical_view(batch, sequence, heads):
    padded_sequence = fp4_v_padded_sequence(sequence)
    payload_size = batch * heads * padded_sequence * 64
    raw_size = fp4_v_raw_buffer_size(batch, sequence, heads)
    max_logical_offset = (
        (batch - 1) * heads * padded_sequence * 64
        + (sequence - 1) * 64
        + (heads - 1) * padded_sequence * 64
        + 127
    )

    assert raw_size == payload_size + 64
    assert max_logical_offset < raw_size


@skipif(get_gfx() != "gfx950", reason="gfx950 MXFP4 V validation")
@parametrize("sequence", [1, 63, 64, 127, 128, 129, 255, 257])
def test_mha_v4_mxfp4_fp6_p_pack_matches_permuted_canonical(sequence):
    torch.manual_seed(sequence)
    value = torch.randn((2, sequence, 3, 128), device="cuda", dtype=torch.bfloat16)
    token = torch.arange(sequence, device=value.device)
    within_block = token % 64
    paired = (
        (within_block & ~0x24)
        | ((within_block & 0x04) << 3)
        | ((within_block & 0x20) >> 3)
    )
    source_token = torch.minimum(
        token - within_block + paired, token.new_tensor(sequence - 1)
    )

    production_raw, production_scale = quantize_v_mxfp4_fp6_p(value)
    compiled_raw, compiled_scale = torch.compile(
        quantize_v_mxfp4_fp6_p, fullgraph=True
    )(value)
    expected_raw, expected_scale = pack_v_mxfp4_colmajor_raw(
        value[:, source_token].contiguous()
    )

    assert torch.equal(production_raw, expected_raw)
    assert torch.equal(production_scale, expected_scale)
    slack = MHA_V4_MXFP4_V_SCALE_SLACK_BYTES
    assert (
        production_scale.untyped_storage().nbytes() == production_scale.numel() + slack
    )
    assert torch.equal(
        production_scale.as_strided((slack,), (1,), production_scale.numel()),
        torch.zeros(slack, device="cuda", dtype=torch.uint8),
    )
    assert torch.equal(compiled_raw, expected_raw)
    assert torch.equal(compiled_scale, expected_scale)


@skipif(get_gfx() != "gfx950", reason="gfx950 MXFP6 K validation")
@parametrize("sequence", [128, 129, 257])
def test_mha_v4_mxfp6_k_raw_views(sequence):
    torch.manual_seed(sequence)
    value = torch.randn((2, sequence, 3, 128), device="cuda", dtype=torch.bfloat16)
    dense = torch.empty((2, sequence, 3, 96), device="cuda", dtype=torch.uint8)
    dense_scale = torch.empty((2, sequence, 3, 4), device="cuda", dtype=torch.uint8)
    rotate_activation_mxfp6_quant(dense, dense_scale, value, 1.0)
    expected_raw, expected_scale_raw = reorder_fp6_k_lds_order_triton(
        dense, dense_scale, return_raw=True
    )
    raw, scale_raw = quantize_mxfp6_k(value)
    packed, scale = mxfp6_k_view(raw, scale_raw, 2, sequence, 3)

    assert packed.shape == (2, sequence, 3, 96)
    assert scale.shape == (2, sequence, 3, 4)
    assert packed.untyped_storage().data_ptr() == raw.untyped_storage().data_ptr()
    assert scale.untyped_storage().data_ptr() == scale_raw.untyped_storage().data_ptr()
    tiles = (sequence + 127) // 128
    for batch_head in range(2 * 3):
        for tile in range(tiles):
            base = batch_head * tiles * 17408 + tile * 17408
            assert torch.equal(
                raw[base : base + 12288], expected_raw[base : base + 12288]
            )
            assert torch.equal(
                raw[base + 16384 : base + 17408],
                expected_raw[base + 16384 : base + 17408],
            )
    assert torch.equal(
        scale_raw[: dense_scale.numel()], expected_scale_raw[: dense_scale.numel()]
    )


@skipif(get_gfx() != "gfx950", reason="gfx950 MXFP4 K validation")
@parametrize("sequence", [1, 127, 128, 129, 257])
def test_mha_v4_mxfp4_k_coalesced_layout(sequence):
    torch.manual_seed(sequence)
    value = torch.randn((2, sequence, 3, 128), device="cuda", dtype=torch.bfloat16)
    dense, dense_scale = quantize_mxfp4_q(value, 1.0)
    raw, scale = quantize_mxfp4_k(value)
    coalesced = mxfp4_k_view(raw, scale)

    tiles = (sequence + 127) // 128
    token = torch.arange(sequence, device="cuda")
    chunk = torch.arange(4, device="cuda")
    byte = torch.arange(16, device="cuda")
    raw_offset = (
        torch.arange(2, device="cuda")[:, None, None, None, None] * (3 * tiles * 8192)
        + torch.arange(3, device="cuda")[None, None, :, None, None] * (tiles * 8192)
        + (token // 128)[None, :, None, None, None] * 8192
        + chunk[None, None, None, :, None] * 2048
        + (token % 128)[None, :, None, None, None] * 16
        + byte[None, None, None, None, :]
    )
    expected = dense.unflatten(-1, (4, 16))
    assert torch.equal(raw[raw_offset], expected)

    assert torch.equal(scale, dense_scale)
    # The gather addresses whole KV tiles plus the producer lookahead, so the backing storage has to
    # cover those rows and read as zero.
    padded = tiles * MHA_V4_KV_TILE_ROWS + MHA_V4_KV_SCALE_LOOKAHEAD_ROWS
    slack = (padded - sequence) * 3 * 4 + MHA_V4_MXFP4_K_SCALE_SLACK_BYTES
    assert scale.untyped_storage().nbytes() == scale.numel() + slack
    assert torch.equal(
        scale.as_strided((slack,), (1,), scale.numel()),
        torch.zeros(slack, device="cuda", dtype=torch.uint8),
    )
    assert coalesced.stride() == (3 * tiles * 8192, 64, tiles * 8192, 1)


def _llvm_objdump():
    rocm = os.environ.get("ROCM_PATH", "/opt/rocm")
    return shutil.which("llvm-objdump") or shutil.which(
        "llvm-objdump", path=f"{rocm}/llvm/bin"
    )


@skipif(_llvm_objdump() is None, reason="llvm-objdump not available")
@parametrize("arch", ["gfx942", "gfx950"])
def test_mha_v4_dispatchable_objects_bound_their_scale_gathers(arch):
    """No DISPATCHABLE fmha_v4 object may fetch a scale with an unguarded global load.

    This is the contract that lets the quant producers allocate Q scales at their logical
    extent: the gather is clamped by its buffer descriptor's num_records, so the query tile's
    overshoot past the sequence end reads zero instead of walking off the tensor. Nothing else
    can catch a regression -- the overshot rows are past seqlen_q, so their values never reach
    the output and every numeric test passes either way; the symptom is a fault at an unrelated
    later synchronization, and only when the over-read crosses an unmapped page.

    Driven off the manifest rather than the directory so that a row commented out there, whose
    object may predate the promotion, cannot be re-enabled without being rebuilt first.
    """
    asm_dir = os.environ.get(
        "AITER_ASM_DIR", os.path.join(mha_v4_module.AITER_ROOT_DIR, "hsa")
    )
    root = os.path.join(asm_dir, arch, "fmha_v4_fwd")
    with open(os.path.join(root, "fmha_v4_fwd.csv"), encoding="utf-8") as manifest:
        rows = [
            line.strip().split(",")
            for line in manifest
            if line.strip() and not line.startswith("#")
        ]
    header, rows = rows[0], rows[1:]
    # Skipped explicitly: the gfx950 sorted-sparse and Sol-Attn objects (every geometry) predate
    # the bounded-gather rebuild and still fetch MX scales with global loads. They are safe only
    # because MHA_V4_QUERY_TILE_ROWS padding and the launcher's Q backing-storage check are
    # kept for them. Drop this exclusion, and that padding, once they are rebuilt.
    if arch == "gfx950":
        rows = [
            row
            for row in rows
            if int(row[header.index("mode")]) not in MHA_V4_BLOCK_SPARSE_MODES
        ]
    # Skipped explicitly: the gfx942 Sol-Attn objects read the block LUT with global loads, and
    # their recipes carry only per-tensor scales, so they have no scale gather to bound. Drop
    # this exclusion if gfx942 gains MX or per-row scales.
    if arch == "gfx942":
        rows = [
            row for row in rows if int(row[header.index("mode")]) != MHA_V4_SOL_MODE
        ]
    co_names = sorted({row[header.index("co_name")] for row in rows})
    assert co_names, f"no dispatchable fmha_v4 rows for {arch}"

    # global_load_lds_dword is the bulk K-tile stage into LDS, not a scale fetch; it is bounded
    # by the FP4 K/V slack the producers still reserve.
    gather = re.compile(r"\bglobal_load_(?:dword|ubyte)\b")
    offenders = {}
    for name in co_names:
        # gfx942 names its objects with an MI300/ prefix; gfx950 does not.
        path = os.path.join(root, name)
        assert os.path.isfile(
            path
        ), f"{arch} manifest names {name}, which is not shipped"
        listing = subprocess.run(
            [_llvm_objdump(), "-d", f"--mcpu={arch}", path],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        hits = len(gather.findall(listing))
        if hits:
            offenders[name] = hits
    assert not offenders, (
        f"{arch} dispatchable objects fetch scales with unguarded global loads: {offenders}; "
        "the quant producers no longer reserve slack for an overshooting Q gather"
    )


@skipif(get_gfx() != "gfx950", reason="gfx950 scale gather validation")
@parametrize("sequence", [1, 255, 256, 257, 513])
@parametrize(
    "quantize",
    [
        param(lambda t: quantize_mxfp8_q(t, 1.0), id="mxfp8"),
        param(lambda t: quantize_mxfp4_q(t, 1.0), id="mxfp4"),
        param(lambda t: quantize_mxfp6_q(t, 1.0), id="mxfp6"),
    ],
)
def test_mha_v4_q_scale_backing_storage_covers_query_tile(quantize, sequence):
    """The gfx950 sorted-sparse Q-scale gather addresses all 256 rows of the tile it is running.

    A partial final tile therefore reads past the logical sequence, so the backing storage must
    cover the padded tile and read as zero. Without it those loads walk off the tensor and fault
    the GPU at an unrelated later synchronization. The dense objects bound this gather in their
    buffer descriptor; the sparse ones predate that and rely on this padding.
    """
    heads = 3
    value = torch.randn((2, sequence, heads, 128), device="cuda", dtype=torch.bfloat16)
    _, scale = quantize(value)

    padded = -(-sequence // MHA_V4_QUERY_TILE_ROWS) * MHA_V4_QUERY_TILE_ROWS
    slack = (padded - sequence) * heads * 4
    assert scale.shape == (2, sequence, heads, 4)
    assert scale.is_contiguous()
    assert scale.untyped_storage().nbytes() == scale.numel() + slack
    assert torch.equal(
        scale.as_strided((slack,), (1,), scale.numel()),
        torch.zeros(slack, device="cuda", dtype=torch.uint8),
    )


@skipif(get_gfx() != "gfx950", reason="gfx950 scale gather validation")
@parametrize("sequence", [1, 128, 129, 257, 512])
@parametrize(
    ("quantize", "slack"),
    [
        param(quantize_v_mxfp4_fp6_p, MHA_V4_MXFP4_V_SCALE_SLACK_BYTES, id="mxfp4"),
        param(
            quantize_v_mxfp6_fp6_p, MHA_V4_MXFP6_FP6_P_V_SCALE_SLACK_BYTES, id="mxfp6"
        ),
    ],
)
def test_mha_v4_mx_v_scale_backing_storage_covers_the_64x64_gather(
    quantize, slack, sequence
):
    """The 64x64 sparse MX-V rows gather V scales through a raw pointer, 512 bytes from the first
    token of each 64-token block. A block in the second half of a 128-token scale tile reads 256
    bytes past it, so the producers back the last tile with zeroed slack.
    """
    heads = 3
    value = torch.randn((2, sequence, heads, 128), device="cuda", dtype=torch.bfloat16)
    _, scale = quantize(value)

    assert slack >= MHA_V4_MXFP4_V_SCALE_TILE_BYTES // 2
    assert scale.is_contiguous()
    assert scale.untyped_storage().nbytes() == scale.numel() + slack
    assert torch.equal(
        scale.as_strided((slack,), (1,), scale.numel()),
        torch.zeros(slack, device="cuda", dtype=torch.uint8),
    )


@skipif(get_gfx() not in ("gfx942", "gfx950"), reason="gfx942/gfx950 MHA v4 validation")
def test_mha_v4_rejects_unsupported_contracts():
    q = torch.empty((1, 128, 2, 128), device="cuda", dtype=torch.bfloat16)
    with expect_raises(ValueError, match="matching Q and K formats"):
        mha_v4(
            q,
            q,
            q,
            AttentionFormat.FP8,
            AttentionFormat.INT8,
            AttentionFormat.FP8,
        )


@skipif(get_gfx() not in ("gfx942", "gfx950"), reason="gfx942/gfx950 MHA v4 validation")
@parametrize(
    ("batch", "rows", "kv_splits"),
    [
        # gfx950's hd128 BF16 row adds its batch offsets in 64 bits: only one batch must fit.
        param(9, 16384, 1, skip=get_gfx() == "gfx950", id="output_past_4gib"),
        param(
            1, 16384, 16, skip=get_gfx() == "gfx950", id="kv_split_partials_past_4gib"
        ),
        param(1, 9 * 16384, 1, id="one_batch_past_4gib"),
    ],
)
def test_mha_v4_rejects_buffers_past_4gib(batch, rows, kv_splits):
    # 512 MiB of BF16 per 16384 rows: the ninth batch, slice or run of rows starts at 4 GiB.
    q = torch.empty((batch, rows, 128, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.empty((batch, rows, 8, 128), device="cuda", dtype=torch.bfloat16)
    with expect_raises(RuntimeError, match="past the 4 GiB"):
        mha_v4(q, k, k, *(AttentionFormat.BF16,) * 3, kv_splits=kv_splits)


@skipif(get_gfx() != "gfx950", reason="gfx950 F8F6 kernel")
def test_mha_v4_rejects_packed_v_tile_past_4gib():
    # Batch 1's one token fits the logical view, but its 12288-byte packed tile ends past 4 GiB.
    fp8 = native_fp8_format()
    q = torch.zeros((2, 1, 1, 128), device="cuda", dtype=dtypes.fp8)
    storage = torch.empty(1 << 32, device="cuda", dtype=torch.uint8)
    v = storage.as_strided((2, 1, 1, 128), ((1 << 32) - 4096, 96, 12288, 1))
    scale = torch.ones(1, device="cuda", dtype=torch.float32)
    v_scale = torch.zeros(
        2 * 512 + MHA_V4_MXFP6_FP6_P_V_SCALE_SLACK_BYTES,
        device="cuda",
        dtype=torch.uint8,
    )[: 2 * 512].view(2, 1, 512)
    out = torch.empty((2, 1, 1, 128), device="cuda", dtype=torch.bfloat16)
    modes = scale_modes_for_formats(fp8, fp8, AttentionFormat.MXFP6)
    with expect_raises(RuntimeError, match="V spans .* past the 4 GiB"):
        torch.ops.aiter.mha_v4_fwd_launch(
            q,
            q,
            v,
            scale,
            scale,
            v_scale,
            out,
            int(fp8),
            int(fp8),
            int(AttentionFormat.MXFP6),
            int(AttentionPack.V_FOR_FP6_P),
            *(int(mode) for mode in modes),
            128**-0.5,
            None,
            None,
        )


@skipif(get_gfx() != "gfx950", reason="gfx950 per-tensor quantization")
def test_mha_v4_fp8_quantization_indexes_past_2_31_elements():
    # The maximum sits past element 2^31, where a 32-bit index would wrap onto the start.
    value = torch.zeros((1 << 31) + 8192, device="cuda", dtype=torch.bfloat16)
    value[5], value[-1] = -3.0, 100.0
    expected_scale = value[-1:].float() / torch.finfo(dtypes.fp8).max

    actual, scale = quantize_fp8(value)

    # A wrapped index misses the 100 and gives 3 / max.
    torch.testing.assert_close(scale, expected_scale, rtol=1e-6, atol=0)
    codes = actual.view(torch.uint8)
    assert torch.count_nonzero(codes) == 2
    for index in (5, -1):
        expected = (value[index].float() * (1.0 / scale)).to(dtypes.fp8)
        assert torch.equal(
            actual[index].view(torch.uint8), expected.view(torch.uint8)[0]
        )


@skipif(get_gfx() != "gfx950", reason="gfx950 MXFP6 V packing")
def test_mha_v4_mxfp6_v_packing_past_2gib_matches_batches_packed_alone():
    # 2.25 GiB of packed data: the second batch's tiles start past 2^31 bytes.
    torch.manual_seed(31)
    value = torch.empty((2, 98304, 128, 128), device="cuda", dtype=dtypes.fp8)
    for batch in range(2):
        value[batch] = torch.randn(
            value.shape[1:], device="cuda", dtype=torch.bfloat16
        ).to(dtypes.fp8)

    data, scale = quantize_fp6_v_data_scale_triton(value)

    assert torch.count_nonzero(data[-256:]) == 0
    for batch in range(2):
        alone_data, alone_scale = quantize_fp6_v_data_scale_triton(
            value[batch : batch + 1]
        )
        data_bytes = alone_data.numel() - 256
        assert torch.equal(
            data[batch * data_bytes : (batch + 1) * data_bytes], alone_data[:-256]
        )
        scale_bytes = alone_scale.numel()
        assert torch.equal(
            scale[batch * scale_bytes : (batch + 1) * scale_bytes], alone_scale
        )


@skipif(get_gfx() not in ("gfx942", "gfx950"), reason="gfx942/gfx950 LSE")
@parametrize(
    ("q_format", "v_format", "scale_modes"),
    [
        (AttentionFormat.BF16, AttentionFormat.BF16, None),
        (AttentionFormat.BF16, native_fp8_format(), None),
        (AttentionFormat.INT8, native_fp8_format(), None),
        (native_fp8_format(), native_fp8_format(), None),
        param(native_fp8_format(), AttentionFormat.MXFP6, None, skip=_GFX950_ONLY),
        param(AttentionFormat.MXFP4, AttentionFormat.MXFP4, None, skip=_GFX950_ONLY),
        param(AttentionFormat.MXFP6_E2M3, native_fp8_format(), None, skip=_GFX950_ONLY),
        param(
            AttentionFormat.MXFP6_E2M3, AttentionFormat.MXFP6, None, skip=_GFX950_ONLY
        ),
        param(
            AttentionFormat.MXFP6_E2M3, AttentionFormat.MXFP4, None, skip=_GFX950_ONLY
        ),
        param(
            native_fp8_format(),
            native_fp8_format(),
            (
                AttentionScaleMode.E8M0_PER_1X32,
                AttentionScaleMode.E8M0_PER_1X32,
                AttentionScaleMode.F32_PER_TENSOR,
            ),
            skip=_GFX950_ONLY,
        ),
    ],
)
def test_mha_v4_dense_lse_matches_reference(q_format, v_format, scale_modes):
    """A wrong LSE does not fail output validation, so it needs its own reference check.

    The quantized rows carry a small systematic bias from the approximate exp2; the bound here is
    wide enough to pass that but far tighter than the failure modes it guards, which are a missing
    log2(L) term (error grows like ln(Sk)) and an unapplied P-pack divisor (a constant ln2 or 2ln2).
    """
    torch.manual_seed(31)
    q = torch.randn((1, 512, 5, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    softmax_scale = 128**-0.5
    qsm, ksm, vsm = scale_modes if scale_modes else (None, None, None)
    kwargs = {
        "softmax_scale": softmax_scale,
        "q_scale_mode": qsm,
        "k_scale_mode": ksm,
        "v_scale_mode": vsm,
    }

    out_only = mha_v4(q, k, v, q_format, q_format, v_format, **kwargs)
    out, lse = mha_v4(q, k, v, q_format, q_format, v_format, return_lse=True, **kwargs)

    scores = torch.matmul(
        q.float().permute(0, 2, 1, 3),
        k.float().permute(0, 2, 1, 3).transpose(-1, -2),
    )
    reference = torch.logsumexp(scores * softmax_scale, dim=-1)

    assert lse.shape == reference.shape
    assert lse.dtype == torch.float32
    assert torch.isfinite(lse).all()
    # Asking for the LSE must not perturb O: the epilogue runs either way and only the store is
    # gated, so its scratch registers must not touch anything O still needs.
    assert torch.equal(out_only, out)
    error = (lse - reference).abs()
    assert error.max().item() < 0.25, error.max().item()
    assert error.mean().item() < 0.05, error.mean().item()


@skipif(get_gfx() not in ("gfx942", "gfx950"), reason="gfx942/gfx950 LSE")
@parametrize(
    ("q_format", "v_format"),
    [
        (AttentionFormat.BF16, AttentionFormat.BF16),
        (AttentionFormat.BF16, native_fp8_format()),
        (AttentionFormat.INT8, native_fp8_format()),
        (native_fp8_format(), native_fp8_format()),
        param(AttentionFormat.MXFP6_E2M3, AttentionFormat.MXFP6, skip=_GFX950_ONLY),
        param(AttentionFormat.MXFP4, AttentionFormat.MXFP4, skip=_GFX950_ONLY),
    ],
)
@parametrize("gqa_ratio", [2, 4])
def test_mha_v4_dense_lse_under_gqa(q_format, v_format, gqa_ratio):
    """K smoothing holds one mean per KV head, so the LSE correction has to expand it.

    Every quantized recipe derives a k_mean; contracting it against Q without expanding across
    the query-head group is a shape error, which is why this needs its own case per recipe
    rather than one BF16 smoke test. BF16 rows carry no k_mean and exercise only the plumbing.
    """
    torch.manual_seed(37)
    heads_k = 2
    heads_q = heads_k * gqa_ratio
    dim = 128
    q = torch.randn((1, 256, heads_q, dim), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((1, 256, heads_k, dim), device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    softmax_scale = dim**-0.5

    _, lse = mha_v4(
        q,
        k,
        v,
        q_format,
        q_format,
        v_format,
        softmax_scale=softmax_scale,
        return_lse=True,
    )

    # Expand the way the kernel does: query head j reads KV head j // ratio.
    expanded = k.repeat_interleave(gqa_ratio, dim=2)
    scores = torch.matmul(
        q.float().permute(0, 2, 1, 3),
        expanded.float().permute(0, 2, 1, 3).transpose(-1, -2),
    )
    reference = torch.logsumexp(scores * softmax_scale, dim=-1)

    assert lse.shape == reference.shape
    assert torch.isfinite(lse).all()
    error = (lse - reference).abs().max().item()
    assert error < 0.25, error


@skipif(get_gfx() not in ("gfx942", "gfx950"), reason="gfx942/gfx950 LSE")
@parametrize(
    ("q_format", "v_format", "max_spread"),
    [
        (AttentionFormat.BF16, AttentionFormat.BF16, 0.05),
        (AttentionFormat.BF16, native_fp8_format(), 0.05),
        (AttentionFormat.INT8, native_fp8_format(), 0.05),
        (native_fp8_format(), native_fp8_format(), 0.75),
        param(native_fp8_format(), AttentionFormat.MXFP6, 0.75, skip=_GFX950_ONLY),
        param(AttentionFormat.MXFP4, AttentionFormat.MXFP4, 0.35, skip=_GFX950_ONLY),
        param(AttentionFormat.MXFP6_E2M3, native_fp8_format(), 0.35, skip=_GFX950_ONLY),
        param(
            AttentionFormat.MXFP6_E2M3, AttentionFormat.MXFP6, 0.35, skip=_GFX950_ONLY
        ),
        param(
            AttentionFormat.MXFP6_E2M3, AttentionFormat.MXFP4, 0.35, skip=_GFX950_ONLY
        ),
    ],
)
def test_mha_v4_lse_bias_is_constant_across_key_chunks(q_format, v_format, max_spread):
    """Ring weights each chunk by exp(lse), so only a bias identical across chunks cancels.

    The absolute bias is allowed to be nonzero and the test above already bounds it; what this
    one pins is that it does not move from chunk to chunk. Keys escalate along the sequence on
    purpose: random ones keep every row diffuse, the frozen-max conversion gate never trips, and
    a rollback missing from the exported max is then invisible. With this input the recipes span
    0.00 to 0.24 nats, while that defect measured 4.55.
    """
    torch.manual_seed(31)
    batch, sequence, heads, head_dim, chunks = 1, 2048, 5, 128, 4
    query = torch.randn(
        (batch, sequence, heads, head_dim), device="cuda", dtype=torch.bfloat16
    )
    value = torch.randn_like(query)
    ramp = torch.linspace(1.0, 6.0, sequence, device="cuda", dtype=torch.float32)
    key = (torch.randn_like(query).float() * ramp.view(1, -1, 1, 1)).to(torch.bfloat16)
    softmax_scale = head_dim**-0.5

    span = sequence // chunks
    biases = []
    for start in range(0, sequence, span):
        key_chunk = key[:, start : start + span]
        _, lse = mha_v4(
            query,
            key_chunk,
            value[:, start : start + span],
            q_format,
            q_format,
            v_format,
            softmax_scale=softmax_scale,
            return_lse=True,
        )
        scores = query.float().permute(0, 2, 1, 3) @ key_chunk.float().permute(
            0, 2, 3, 1
        )
        reference = torch.logsumexp(scores * softmax_scale, dim=-1)
        biases.append((lse.float() - reference).mean().item())

    spread = max(biases) - min(biases)
    assert spread < max_spread, f"per-chunk bias {biases} spans {spread:.4f} nats"


_KV_SPLIT_FORMATS = [
    (AttentionFormat.BF16,) * 3,
    (AttentionFormat.BF16, AttentionFormat.BF16, native_fp8_format()),
    (AttentionFormat.INT8, AttentionFormat.INT8, native_fp8_format()),
    (native_fp8_format(),) * 3,
]
# Absolute LSE slack past the relative bound, by Q format: over 60 seeds on gfx950 the split
# needed up to 0.016 nats with BF16 Q/K, 0.022 with FP8 and 0.058 with INT8.
_KV_SPLIT_LSE_SLACK = {
    AttentionFormat.BF16: 2e-2,
    native_fp8_format(): 4e-2,
    AttentionFormat.INT8: 8e-2,
}


def _patched_cu_count(cus):
    real = torch.cuda.get_device_properties

    class Props:
        multi_processor_count = cus

        # Inductor reads the rest (the name, the arch) when it compiles under the patch.
        def __getattr__(self, name):
            return getattr(real(), name)

    return patched_attr(
        torch.cuda, "get_device_properties", lambda device=None: Props()
    )


@skipif(get_gfx() not in ("gfx942", "gfx950"), reason="gfx942/gfx950 MHA v4 LSE")
@parametrize("formats", _KV_SPLIT_FORMATS)
@parametrize("splits", [2, 3, 4])
@parametrize(
    "batch,query_length,key_length,query_heads,kv_heads",
    [
        param(1, 1000, 1024, 3, 3, id="b1"),
        param(2, 333, 768, 4, 2, id="b2-gqa"),
        param(2, 333, 1001, 4, 2, id="b2-gqa-remainder"),
    ],
)
def test_mha_v4_kv_splits_match_the_unsplit_call(
    formats, splits, batch, query_length, key_length, query_heads, kv_heads
):
    """Splitting the keys costs no accuracy against full-precision attention.

    Operands are quantized once, before the split, so the scales and the LSE bias are those of
    the unsplit call. The result is still not the unsplit one: each partial output is rounded to
    BF16, and a quantized P is scaled by its range's running max rather than the row's. The keys
    escalate along the sequence so the ranges carry very different softmax mass, and a range
    weighted by anything other than its true LSE shows up as a large error. A count that does
    not divide the keys ends the shorter ranges through seqlens_k, on the operands that take it.
    """
    torch.manual_seed(47)
    q = torch.randn(
        (batch, query_length, query_heads, 128), device="cuda", dtype=torch.bfloat16
    )
    ramp = torch.linspace(1.0, 4.0, key_length, device="cuda").view(1, -1, 1, 1)
    k = (torch.randn((batch, key_length, kv_heads, 128), device="cuda") * ramp).to(
        torch.bfloat16
    )
    v = torch.randn_like(k)
    ratio = query_heads // kv_heads
    scores = (
        torch.einsum(
            "bshd,bthd->bhst", q.float(), k.float().repeat_interleave(ratio, dim=2)
        )
        * 128**-0.5
    )
    reference_lse = torch.logsumexp(scores, dim=-1)
    reference = torch.einsum(
        "bhst,bthd->bshd",
        torch.softmax(scores, dim=-1),
        v.float().repeat_interleave(ratio, dim=2),
    )

    def errors(out, lse):
        output = (out.float() - reference).norm() / reference.norm()
        return output.item(), (lse - reference_lse).abs().max().item()

    if key_length % splits and not mha_v4_module._key_lengths_capable(
        formats[0], formats[2]
    ):
        with expect_raises(ValueError, match="divide the key length"):
            mha_v4(q, k, v, *formats, kv_splits=splits)
        return
    unsplit = errors(*mha_v4(q, k, v, *formats, return_lse=True))
    actual, actual_lse = mha_v4(q, k, v, *formats, return_lse=True, kv_splits=splits)
    split = errors(actual, actual_lse)

    assert torch.equal(mha_v4(q, k, v, *formats, kv_splits=splits), actual)
    assert split[0] < unsplit[0] * 1.1 + 1e-3, (split, unsplit)
    # The split moves the LSE error by noise on the order of the recipe's own quantization error
    # (~0.003 nats for BF16, 0.2-0.6 for INT8 and FP8 Q/K), so it is bounded relative to it.
    slack = _KV_SPLIT_LSE_SLACK[formats[0]]
    assert split[1] < unsplit[1] * 1.1 + slack, (split, unsplit)


def test_mha_v4_kv_splits_auto_fills_one_wave():
    """The grid grows to the CU count and no further, in a count that divides the keys if any."""
    with _patched_cu_count(256):
        # 3 heads x 17 query tiles is 51 work-groups: 5 fit, but 4352 splits evenly into 4.
        assert mha_v4_kv_splits(1, 4352, 3, 4352) == 4
        assert mha_v4_kv_splits(1, 4096, 3, 4096) == 4
        # 32 heads already fill two waves.
        assert mha_v4_kv_splits(1, 4352, 32, 4352) == 1
        # A prime key length has no even split.
        assert mha_v4_kv_splits(1, 4352, 3, 4349) == 1
        # Ranges stay at least 512 keys long.
        assert mha_v4_kv_splits(1, 256, 1, 1536) == 3
        assert mha_v4_kv_splits(1, 256, 1, 1000) == 1
        # Operands that take per-batch key lengths still prefer a divisor, and only at batch 1
        # fall back to letting the last range take the rest.
        assert mha_v4_kv_splits(1, 4352, 3, 4352, ragged=True) == 4
        assert mha_v4_kv_splits(1, 4352, 3, 4349, ragged=True) == 5
        assert mha_v4_kv_splits(1, 256, 1, 1000, ragged=True) == 1
        assert mha_v4_kv_splits(2, 4352, 1, 4352, ragged=True) == 4
        assert mha_v4_kv_splits(2, 4352, 1, 4349, ragged=True) == 1


def test_mha_v4_kv_splits_auto_shrinks_a_partial_last_round():
    """Past half a wave, auto splits when the grid ends on a nearly idle round, not when it fills
    whole rounds; the divisor and ragged rules still decide which counts are candidates.
    """
    with _patched_cu_count(256):
        # 3 heads x 86 query tiles is 258 work-groups: two rounds for 1.01 of work.
        assert mha_v4_kv_splits(1, 21890, 3, 21890) == 5
        assert mha_v4_kv_splits(1, 16384, 5, 16384) == 4
        assert mha_v4_kv_splits(1, 16400, 6, 16398) == 3
        # A split costs more keys past batch 1, which copies the queries, and for 8-bit Q/K,
        # whose rows walk a key faster, so both split less.
        assert mha_v4_kv_splits(2, 21890, 3, 21890) == 2
        assert mha_v4_kv_splits(1, 16400, 6, 16398, q_format=AttentionFormat.INT8) == 1
        assert mha_v4_kv_splits(1, 21890, 3, 21890, ragged=True) == 5
        fp8 = AttentionFormat.FP8
        assert mha_v4_kv_splits(1, 21890, 3, 21890, ragged=True, q_format=fp8) == 4
        fp4 = AttentionFormat.FP4_E2M1
        assert mha_v4_kv_splits(1, 21890, 3, 21890, ragged=True, q_format=fp4) == 5
        # Whole rounds gain nothing that pays for the merge.
        assert mha_v4_kv_splits(1, 16384, 4, 16384) == 1
        assert mha_v4_kv_splits(1, 8192, 48, 8192) == 1
        # 21891 = 3 x 7297: without per-batch key lengths only 3 is even.
        assert mha_v4_kv_splits(1, 21891, 3, 21891) == 3
        assert mha_v4_kv_splits(1, 21891, 3, 21891, ragged=True) == 5


def test_mha_v4_kv_splits_auto_runs_a_lone_tail_tile_apart():
    """When the whole query tiles cover at least one round, auto runs the tail rows apart over key
    ranges where the cost model prefers it; where the whole tiles leave room in their last round,
    or past batch 1, it keeps mha_v4_kv_splits()'s split of the whole grid.
    """

    def ranges(batch, rows, heads, q_format=AttentionFormat.BF16):
        return mha_v4_module._lone_tail_kv_splits(
            batch, rows, heads, rows, None, False, q_format
        )

    with _patched_cu_count(256):
        # 3 or 6 heads x 256 whole tiles fill 3 or 6 rounds; the 128-row tail would run another.
        assert ranges(1, 65664, 3) == 76
        assert ranges(1, 65664, 6) == 38
        assert ranges(1, 65664, 3, AttentionFormat.FP8) == 76
        # 300 whole-tile work-groups leave room in their second round: the grid's split wins.
        assert ranges(1, 25728, 3) == 1
        # Fewer whole-tile work-groups than CUs, no tail, a batch.
        assert ranges(1, 16416, 3) == 1
        assert ranges(1, 65536, 3) == 1
        assert ranges(2, 65664, 3) == 1


@skipif(get_gfx() not in ("gfx942", "gfx950"), reason="gfx942/gfx950 MHA v4 LSE")
@parametrize("formats", _KV_SPLIT_FORMATS)
def test_mha_v4_kv_splits_auto_lone_tail_matches_the_unsplit_call(formats):
    """On 4 CUs (patched), 4 whole tiles fill a round and the 32-row tail runs apart over 4 key
    ranges, eager and compiled alike and as accurate as one launch. Asked for the LSE, auto keeps
    the split of the whole grid.
    """
    torch.manual_seed(48)
    q = torch.randn((1, 1056, 1, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((1, 4096, 1, 128), device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    scores = torch.einsum("bshd,bthd->bhst", q.float(), k.float()) * 128**-0.5
    reference = torch.einsum("bhst,bthd->bshd", torch.softmax(scores, -1), v.float())

    def error(out):
        return ((out.float() - reference).norm() / reference.norm()).item()

    with _patched_cu_count(4):
        auto = mha_v4_module._auto_kv_splits(q, k, formats[0], formats[2], False)
        assert auto == -4, auto
        assert mha_v4_module._auto_kv_splits(q, k, formats[0], formats[2], True) > 0
        unsplit = mha_v4(q, k, v, *formats, kv_splits=1)
        eager = mha_v4(q, k, v, *formats, kv_splits="auto")
        torch._dynamo.reset()
        compiled = torch.compile(mha_v4, fullgraph=True)(
            q, k, v, *formats, kv_splits="auto"
        )
        torch.cuda.synchronize()

    assert torch.equal(eager, compiled)
    assert error(eager) < error(unsplit) * 1.1 + 1e-3, (error(eager), error(unsplit))


@parametrize(
    "batch,key_length,splits",
    [(1, 1024, 4), (1, 1001, 3), (2, 1024, 4), (2, 1001, 3)],
)
def test_mha_v4_kv_splits_fold_every_key_once(batch, key_length, splits):
    """Each range starts where the last one ends, and only an uneven batched fold copies."""
    k = torch.randn((batch, key_length, 2, 128), device="cuda", dtype=torch.bfloat16)
    ranges = mha_v4_module._fold_key_ranges(k, splits)
    lengths = mha_v4_module._key_range_lengths(batch, splits, key_length, k.device)
    if lengths is None:
        lengths = torch.full((batch * splits,), ranges.shape[1], dtype=torch.int32)
    lengths = lengths.tolist()

    for b in range(batch):
        keys = [
            ranges[b * splits + i, : lengths[b * splits + i]] for i in range(splits)
        ]
        assert torch.equal(torch.cat(keys), k[b])
    view = ranges.untyped_storage().data_ptr() == k.untyped_storage().data_ptr()
    assert view == (batch == 1 or key_length % splits == 0)


@parametrize(
    "cus,splits",
    [
        param(304, 16, id="MI300X"),
        param(256, 16, id="MI355X"),
        param(228, 8, id="MI300A"),
        param(80, 4, id="MI308X"),
    ],
)
def test_mha_v4_kv_splits_auto_follows_the_cu_count(cus, splits):
    """Each SKU sizes the split by its own CU count: 16 work-groups fill a different wave on each."""
    with _patched_cu_count(cus):
        assert mha_v4_kv_splits(1, 4096, 1, 8192) == splits


def test_mha_v4_kv_splits_follow_the_lse_gate():
    """The ranges merge by their LSE, so where the LSE gate refuses, auto is 1 and a count raises."""
    q = torch.randn((1, 1024, 1, 128), device="cuda", dtype=torch.bfloat16)
    bf16 = (AttentionFormat.BF16,) * 3
    with patched_attr(mha_v4_module, "get_gfx", lambda: "gfx000"):
        recipe = mha_v4_module._resolve_raw_recipe(
            *bf16, None, None, None, sparse=False
        )

        assert (
            mha_v4_module._resolve_kv_splits(
                "auto", recipe, *bf16, q, q, False, False, False
            )
            == 1
        )
        with expect_raises(NotImplementedError, match="not implemented on gfx000"):
            mha_v4(q, q, q, *bf16, kv_splits=2)


def _recipe_operands(*formats):
    """mha_v4_operands() for a per-tensor recipe in its canonical scale modes and V packing."""
    return mha_v4_operands(*formats, *scale_modes_for_formats(*formats))


@skipif(get_gfx() != "gfx950", reason="gfx950 MHA v4 LSE")
def test_mha_v4_kv_splits_auto_leaves_unsupported_calls_unsplit():
    """auto is a performance hint: where splitting is unsupported it must run the plain call."""
    torch.manual_seed(59)
    q = torch.randn((1, 1024, 1, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    formats = (AttentionFormat.MXFP4,) * 3

    assert torch.equal(
        mha_v4(q, k, v, *formats, kv_splits="auto"), mha_v4(q, k, v, *formats)
    )
    bf16 = (AttentionFormat.BF16,) * 3
    kv_tile = mha_v4_kv_tile(_recipe_operands(*bf16), MHA_V4_SPARSE_MODE)
    mask = torch.ones(
        (1, 1024 // 256, 1024 // kv_tile), device="cuda", dtype=torch.bool
    )
    assert torch.equal(
        mha_v4(q, k, v, *bf16, block_mask=mask, kv_splits="auto"),
        mha_v4(q, k, v, *bf16, block_mask=mask),
    )


@skipif(get_gfx() != "gfx950", reason="gfx950 MHA v4 LSE")
@parametrize(
    "kwargs,error,match",
    [
        param({"kv_splits": 0}, ValueError, "positive int", id="zero"),
        param({"kv_splits": "many"}, ValueError, "positive int", id="string"),
        param(
            {"kv_splits": 1025},
            ValueError,
            "at least one 64-key tile: at most 16",
            id="more-than-keys",
        ),
        # The bound is the recipe's own dense KV tile: 64 keys for BF16, 128 for FP8.
        param(
            {"kv_splits": 17},
            ValueError,
            "at least one 64-key tile: at most 16",
            id="shorter-than-a-bf16-tile",
        ),
        param(
            {"kv_splits": 9, "formats": (AttentionFormat.FP8,) * 3},
            ValueError,
            "at least one 128-key tile: at most 8",
            id="shorter-than-an-fp8-tile",
        ),
        param(
            {"kv_splits": 2, "block_mask": torch.ones((1, 4, 8), dtype=torch.bool)},
            NotImplementedError,
            "block_mask",
            id="block-mask",
        ),
        param(
            {"kv_splits": 2, "seqlens_k": torch.tensor([512], dtype=torch.int32)},
            NotImplementedError,
            "seqlens_k",
            id="seqlens-k",
        ),
        param(
            {"kv_splits": 2, "formats": (AttentionFormat.MXFP4,) * 3},
            NotImplementedError,
            "per-tensor",
            id="mxfp4",
        ),
        param(
            {
                "kv_splits": 2,
                "formats": (
                    AttentionFormat.FP8,
                    AttentionFormat.FP8,
                    AttentionFormat.MXFP6,
                ),
            },
            NotImplementedError,
            "per-tensor",
            id="fp8-mxfp6",
        ),
    ],
)
def test_mha_v4_kv_splits_rejects_what_it_cannot_split(kwargs, error, match):
    q = torch.randn((1, 1024, 1, 128), device="cuda", dtype=torch.bfloat16)
    kwargs = dict(kwargs)
    formats = kwargs.pop("formats", (AttentionFormat.BF16,) * 3)
    for name in ("block_mask", "seqlens_k"):
        if name in kwargs:
            kwargs[name] = kwargs[name].cuda()
    with expect_raises(error, match=match):
        mha_v4(q, q, q, *formats, **kwargs)


@skipif(get_gfx() not in ("gfx942", "gfx950"), reason="gfx942/gfx950 MHA v4 LSE")
def test_mha_v4_kv_splits_allow_one_kv_tile_per_range():
    """The bound is inclusive: a count leaving exactly one KV tile per range still splits."""
    torch.manual_seed(67)
    q = torch.randn((1, 1024, 1, 128), device="cuda", dtype=torch.bfloat16)
    bf16 = (AttentionFormat.BF16,) * 3
    splits = 1024 // mha_v4_module._mha_v4_dense_kv_tile(_recipe_operands(*bf16), 128)

    out = mha_v4(q, q, q, *bf16, kv_splits=splits)

    assert not torch.isnan(out).any()
    torch.testing.assert_close(out, mha_v4(q, q, q, *bf16), atol=2e-2, rtol=2e-2)


@skipif(get_gfx() not in ("gfx942", "gfx950"), reason="gfx942/gfx950 MHA v4 LSE")
def test_mha_v4_kv_splits_need_a_divisor_without_per_batch_key_lengths():
    """Every recipe kv_splits takes has per-batch key lengths on gfx950, so a row without them is
    simulated there: its last range has no way to end short, and a count must divide the keys.
    gfx942's FP8 dense row really has none, so there the patch changes nothing.
    """
    q = torch.randn((1, 1024, 1, 128), device="cuda", dtype=torch.bfloat16)
    formats = (native_fp8_format(),) * 3
    with patched_attr(mha_v4_module, "_key_lengths_capable", lambda *formats: False):
        with expect_raises(ValueError, match="divide the key length"):
            mha_v4(q, q, q, *formats, kv_splits=3)
        assert mha_v4(q, q, q, *formats, kv_splits=4).shape == q.shape


@skipif(get_gfx() not in ("gfx942", "gfx950"), reason="gfx942/gfx950 MHA v4 LSE")
@parametrize(
    "formats",
    [
        param((AttentionFormat.BF16,) * 3, id="BF16"),
        param((native_fp8_format(),) * 3, id="FP8"),
    ],
)
def test_mha_v4_kv_splits_compile_parity(formats):
    torch._dynamo.reset()
    torch.manual_seed(61)
    q = torch.randn((1, 1024, 3, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    eager = mha_v4(q, k, v, *formats, return_lse=True, kv_splits=4)
    compiled = torch.compile(mha_v4, fullgraph=True)(
        q, k, v, *formats, return_lse=True, kv_splits=4
    )
    torch.cuda.synchronize()

    assert torch.equal(eager[0], compiled[0])
    assert torch.equal(eager[1], compiled[1])


@skipif(get_gfx() not in ("gfx942", "gfx950"), reason="gfx942/gfx950 MHA v4 BF16")
@parametrize("key_lengths", [param(False, id="dense"), param(True, id="seqlens_k")])
def test_mha_v4_bf16_operands_reach_the_launch_op_without_descales(key_lengths):
    """A BF16 operand is its own descale. Passed again as one, torch.compile stores a caller's
    fused producer of the operand once per argument, so the launch op must get None instead.
    """
    q, k, v = (
        torch.randn((2, 1024, 3, 128), device="cuda", dtype=torch.bfloat16)
        for _ in range(3)
    )
    seqlens_k = (
        torch.tensor([1024, 1000], device="cuda", dtype=torch.int32)
        if key_lengths
        else None
    )
    descales = []

    def record_launch(q, k, v, q_descale, k_descale, v_descale, *rest):
        descales.append((q_descale, k_descale, v_descale))

    with patched_attr(mha_v4_module, "_mha_v4_fwd_launch", record_launch):
        mha_v4(q, k, v, *(AttentionFormat.BF16,) * 3, seqlens_k=seqlens_k)

    assert len(descales) == 1, len(descales)
    assert all(d is None for d in descales[0]), [type(d).__name__ for d in descales[0]]


@skipif(get_gfx() != "gfx950", reason="gfx950 MHA v4 LSE")
def test_mha_v4_kv_splits_auto_cost_model_compiles():
    """The cost-model branch of auto runs inside fullgraph torch.compile and splits as eager."""
    torch._dynamo.reset()
    torch.manual_seed(62)
    # 30 heads x 9 query tiles is 270 work-groups, past one wave of gfx950's 256 CUs.
    q = torch.randn((1, 2304, 30, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((1, 8192, 30, 128), device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    bf16 = (AttentionFormat.BF16,) * 3
    assert mha_v4_kv_splits(1, 2304, 30, 8192, q.device, ragged=True) > 1

    eager = mha_v4(q, k, v, *bf16, kv_splits="auto")
    compiled = torch.compile(mha_v4, fullgraph=True)(q, k, v, *bf16, kv_splits="auto")
    torch.cuda.synchronize()

    assert torch.equal(eager, compiled)


@skipif(get_gfx() != "gfx950", reason="gfx950 MHA v4 LSE")
def test_mha_v4_kv_splits_auto_compiles_once_for_a_dynamic_sequence():
    """Auto under a dynamic sequence: one graph for every length, each split as eager picks.

    A DiT's sequence follows its prompt, so a compiled model sees many key lengths. Traced, the
    pick and the range lengths guard on the length, and the pick's arithmetic on its symbolic
    size breaks the graph. A caller's `out` is filled by a copy from the compiled split.
    """
    torch._dynamo.reset()
    torch.manual_seed(63)
    formats = (AttentionFormat.BF16,) * 3
    counter = torch._dynamo.testing.CompileCounterWithBackend("inductor")
    compiled = torch.compile(mha_v4, backend=counter, fullgraph=True, dynamic=True)
    picks = set()
    # Around one wave of 3-head work-groups, where the pick and its divisibility change.
    for length in (21890, 21891, 22006, 22016, 17794, 4352):
        q = torch.randn((1, length, 3, 128), device="cuda", dtype=torch.bfloat16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        picks.add(
            mha_v4_kv_splits(
                1, length, 3, length, q.device, ragged=True, q_format=formats[0]
            )
        )
        eager = mha_v4(q, k, v, *formats, kv_splits="auto")
        out = torch.full_like(q, float("nan"))
        result = compiled(q, k, v, *formats, out=out, kv_splits="auto")
        assert result.data_ptr() == out.data_ptr(), length
        assert torch.equal(eager, out), length
    assert len(picks) > 1
    assert counter.frame_count == 1


def test_mha_v4_lse_is_gated_off_unsupported_architectures():
    """The architecture gate admits both deployed MHA v4 targets and rejects everything else."""
    q = torch.randn((1, 128, 4, 128), device="cuda", dtype=torch.bfloat16)
    formats = (AttentionFormat.BF16, AttentionFormat.BF16, AttentionFormat.BF16)

    with (
        patched_attr(mha_v4_module, "get_gfx", lambda: "gfx000"),
        expect_raises(NotImplementedError, match="not implemented on gfx000"),
    ):
        mha_v4(q, q, q, *formats, return_lse=True)


@parametrize(
    "q_format",
    [
        AttentionFormat.FP16,
        AttentionFormat.FP8_E5M2,
        AttentionFormat.FP8_E5M2_FNUZ,
        AttentionFormat.UINT8,
        AttentionFormat.INT4,
        AttentionFormat.UINT4,
    ],
)
def test_mha_v4_rejects_reserved_raw_formats(q_format):
    q = torch.empty((1, 128, 2, 128), device="cuda", dtype=torch.bfloat16)
    with expect_raises((ValueError, NotImplementedError)):
        mha_v4(
            q,
            q,
            q,
            q_format,
            q_format,
            AttentionFormat.FP8,
        )


def test_mha_v4_raw_rejects_partial_scale_recipe():
    q = torch.empty((1, 128, 2, 128), device="cuda", dtype=torch.bfloat16)
    with expect_raises(ValueError, match="must all be set or all omitted"):
        mha_v4(
            q,
            q,
            q,
            AttentionFormat.FP8,
            AttentionFormat.FP8,
            AttentionFormat.FP8,
            q_scale_mode=AttentionScaleMode.E8M0_PER_1X32,
        )


def test_mha_v4_raw_rejects_unsupported_scale_recipe():
    q = torch.empty((1, 128, 2, 128), device="cuda", dtype=torch.bfloat16)
    with expect_raises(ValueError, match="unsupported scale recipe"):
        mha_v4(
            q,
            q,
            q,
            AttentionFormat.FP8,
            AttentionFormat.FP8,
            AttentionFormat.FP8,
            q_scale_mode=AttentionScaleMode.E8M0_PER_1X32,
            k_scale_mode=AttentionScaleMode.E8M0_PER_1X32,
            v_scale_mode=AttentionScaleMode.F32_PER_CHANNEL,
        )


@skipif(get_gfx() != "gfx950", reason="gfx950 MHA v4 validation")
def test_mha_v4_packed_rejects_wrong_scale_recipe():
    q = torch.zeros((1, 128, 2, 128), device="cuda", dtype=torch.int8)
    v = torch.zeros((1, 128, 2, 128), device="cuda", dtype=torch.float8_e4m3fn)
    scale = torch.ones(1, device="cuda", dtype=torch.float32)
    with expect_raises(ValueError, match="unsupported scale recipe"):
        mha_v4_packed(
            q,
            q,
            v,
            scale,
            scale,
            scale,
            AttentionFormat.INT8,
            AttentionFormat.INT8,
            AttentionFormat.FP8,
            AttentionScaleMode.E8M0_PER_1X32,
            AttentionScaleMode.E8M0_PER_1X32,
            AttentionScaleMode.F32_PER_CHANNEL,
        )


@skipif(get_gfx() != "gfx950", reason="gfx950 LSE")
def test_mha_v4_packed_rejects_overlapping_lse_views():
    """An expanded [1, 1, Sq] buffer has strides [0, 0, 1], so every (batch, head) row would write
    the same Sq floats. The dense and the sparse launch must both refuse it, and still take a
    contiguous buffer of the same shape."""
    batch, heads, sequence = 2, 3, 256
    q = torch.randn(
        (batch, sequence, heads, 128), device="cuda", dtype=torch.bfloat16
    ).to(torch.float8_e4m3fn)
    scale = torch.ones(1, device="cuda", dtype=torch.float32)
    fp8, per_tensor = AttentionFormat.FP8, AttentionScaleMode.F32_PER_TENSOR
    q_tile, kv_tile = 256, 128
    mask = torch.ones(
        (batch, heads, sequence // q_tile, sequence // kv_tile),
        device="cuda",
        dtype=torch.bool,
    )
    indices, start, count = block_attn_mask_to_ragged_lut(
        mask, num_heads=heads, return_none_if_dense=False
    )
    sparse = {
        "kv_block_indices": indices,
        "lut_start": start,
        "lut_count": count,
        "block_tile": (q_tile, kv_tile),
    }

    def launch(lse, **lut):
        args = (q, q, q, scale, scale, scale, fp8, fp8, fp8, per_tensor, per_tensor)
        mha_v4_packed(*args, per_tensor, lse=lse, return_lse=True, **lut)
        torch.cuda.synchronize()

    overlapping = torch.empty((1, 1, sequence), device="cuda").expand(
        batch, heads, sequence
    )
    assert overlapping.stride() == (0, 0, 1)
    for lut in ({}, sparse):
        with expect_raises(RuntimeError, match="LSE must be contiguous"):
            launch(overlapping, **lut)
        launch(torch.empty((batch, heads, sequence), device="cuda"), **lut)


@skipif(get_gfx() != "gfx950", reason="gfx950 MXFP8 validation")
def test_mha_v4_packed_accepts_mxfp8_scale_recipe():
    q = torch.zeros((1, 128, 2, 128), device="cuda", dtype=torch.float8_e4m3fn)
    # The launcher requires Q-scale backing for the whole 256-row query tile, so back the view
    # with those rows.
    scale_storage = torch.ones(
        MHA_V4_QUERY_TILE_ROWS * 2 * 4, device="cuda", dtype=torch.uint8
    )
    qk_scale = scale_storage[: 128 * 2 * 4].view(1, 128, 2, 4)
    v_scale = torch.ones(1, device="cuda", dtype=torch.float32)
    mha_v4_packed(
        q,
        q,
        q,
        qk_scale,
        qk_scale,
        v_scale,
        AttentionFormat.FP8,
        AttentionFormat.FP8,
        AttentionFormat.FP8,
        AttentionScaleMode.E8M0_PER_1X32,
        AttentionScaleMode.E8M0_PER_1X32,
        AttentionScaleMode.F32_PER_TENSOR,
    )


@skipif(get_gfx() != "gfx950", reason="gfx950 MHA v4 validation")
def test_mha_v4_packed_rejects_wrong_fp8_encoding():
    q = torch.zeros((1, 128, 2, 128), device="cuda", dtype=torch.float8_e4m3fn)
    scale = torch.ones(1, device="cuda", dtype=torch.float32)
    with expect_raises(RuntimeError, match="must be FP8 E4M3 FNUZ"):
        mha_v4_packed(
            q,
            q,
            q,
            scale,
            scale,
            scale,
            AttentionFormat.FP8_E4M3_FNUZ,
            AttentionFormat.FP8_E4M3_FNUZ,
            AttentionFormat.FP8_E4M3_FNUZ,
            AttentionScaleMode.F32_PER_TENSOR,
            AttentionScaleMode.F32_PER_TENSOR,
            AttentionScaleMode.F32_PER_TENSOR,
        )


@skipif(get_gfx() != "gfx950", reason="gfx950 MXFP4 K validation")
def test_mha_v4_packed_rejects_wrong_mxfp4_k_layout():
    q = torch.zeros((1, 128, 2, 64), device="cuda", dtype=torch.uint8)
    scale = torch.ones((1, 128, 2, 4), device="cuda", dtype=torch.uint8)
    v_fp8 = torch.zeros((1, 128, 2, 128), device="cuda", dtype=torch.float8_e4m3fn)
    v_scale = torch.ones((1, 2, 128), device="cuda", dtype=torch.float32)

    for v_format, value, value_scale, v_scale_mode in (
        (AttentionFormat.FP8, v_fp8, v_scale, AttentionScaleMode.F32_PER_CHANNEL),
        (
            AttentionFormat.MXFP4,
            q.new_zeros((1, 128, 2, 128)),
            q.new_zeros((1, 2, 512)),
            AttentionScaleMode.E8M0_PER_1X32,
        ),
    ):
        with expect_raises(ValueError, match="coalesced MHA v4 tile layout"):
            mha_v4_packed(
                q,
                q,
                value,
                scale,
                scale,
                value_scale,
                AttentionFormat.MXFP4,
                AttentionFormat.MXFP4,
                v_format,
                AttentionScaleMode.E8M0_PER_1X32,
                AttentionScaleMode.E8M0_PER_1X32,
                v_scale_mode,
            )

    raw, k_scale = quantize_mxfp4_k(
        torch.zeros((1, 128, 2, 128), device="cuda", dtype=torch.bfloat16)
    )
    coalesced_k = mxfp4_k_view(raw, k_scale)
    assert coalesced_k.stride() == (16384, 64, 8192, 1)


@skipif(get_gfx() != "gfx950", reason="gfx950 MXFP8 K validation")
@parametrize("sequence", [64, 100, 257])
def test_mha_v4_mxfp8_k_hd256_records_place_every_byte(sequence):
    """Every K byte and E8M0 lands where the hd256 MXFP8 kernel reads it.

    Indexed byte by byte here rather than by the producer's permute. An FP8 MFMA operand's scale
    block b is its dwords 4b..4b+3 in BOTH lane halves, unlike FP4/FP6's lane half b, so a lane
    holds two 16-channel runs 32 apart: a record built on the FP6 assumption pairs the wrong
    channels with each scale, which is what the first kernel run did at cosine 0.73.
    """
    torch.manual_seed(46)
    batch, heads = 2, 3
    k = torch.randn((batch, sequence, heads, 256), device="cuda", dtype=torch.bfloat16)
    records, scale = quantize_mxfp8_k_hd256(k)
    half_data, half_scale = quantize_mxfp8_k(k.reshape(batch, sequence, heads * 2, 128))
    data = half_data.view(torch.uint8).reshape(batch, sequence, heads, 256)
    assert torch.equal(scale, half_scale.reshape(batch, sequence, heads, 8))

    tiles = (sequence + 63) // 64
    raw = records.view(torch.uint8).view(
        batch, heads, tiles, MHA_V4_MXFP8_HD256_K_TILE_BYTES
    )
    token = torch.arange(sequence, device="cuda")
    channel = torch.arange(256, device="cuda")
    tile, n, row = token // 64, token % 64 // 32, token % 32
    half, chunk, lane_half, j = (
        channel // 64,
        channel % 64 // 32,
        channel % 32 // 16,
        channel % 16,
    )
    offset = (
        chunk[None] * 8192
        + (half[None] * 2 + n[:, None]) * 1024
        + (lane_half[None] * 32 + row[:, None]) * 16
        + j[None]
    )
    placed = raw[:, :, tile[:, None], offset]  # [batch, heads, sequence, 256]
    assert torch.equal(placed, data.permute(0, 2, 1, 3))

    # Tail: lanes 0-31 read block 2*half from region 0, lanes 32-63 block 2*half + 1 from region 1
    # at the same byte.
    tail = raw[..., MHA_V4_MXFP8_HD256_K_DATA_BYTES:].view(
        batch, heads, tiles, 2, 32, 2, 8
    )
    for block in range(8):
        region, byte = (1, block - 1) if block % 2 else (0, block)
        for region_at, byte_at in ((0, block), (region, byte)):
            got = tail[:, :, tile, region_at, row, n, byte_at]
            assert torch.equal(got, scale[..., block].permute(0, 2, 1)), (
                region_at,
                block,
            )

    view = mxfp8_k_view_hd256(records, batch, sequence, heads)
    head_stride = tiles * MHA_V4_MXFP8_HD256_K_TILE_BYTES
    assert view.stride() == (heads * head_stride, 272, head_stride, 1)


@skipif(get_gfx() != "gfx950", reason="gfx950 MXFP8 K validation")
def test_mha_v4_packed_rejects_natural_hd256_mxfp8_k():
    """A natural BSHD K at hd256 carries no in-record scales, so the kernel would run it unscaled."""
    q = torch.zeros((1, 128, 2, 256), device="cuda", dtype=torch.float8_e4m3fn)
    scale_storage = torch.ones(
        MHA_V4_QUERY_TILE_ROWS * 2 * 8, device="cuda", dtype=torch.uint8
    )
    qk_scale = scale_storage[: 128 * 2 * 8].view(1, 128, 2, 8)
    v_scale = torch.ones(1, device="cuda", dtype=torch.float32)
    with expect_raises(ValueError, match="record view from mxfp8_k_view_hd256"):
        mha_v4_packed(
            q,
            q,
            q,
            qk_scale,
            qk_scale,
            v_scale,
            AttentionFormat.FP8,
            AttentionFormat.FP8,
            AttentionFormat.FP8,
            AttentionScaleMode.E8M0_PER_1X32,
            AttentionScaleMode.E8M0_PER_1X32,
            AttentionScaleMode.F32_PER_TENSOR,
        )


@skipif(get_gfx() != "gfx950", reason="gfx950 MX scale validation")
def test_mha_v4_packed_rejects_unbacked_mxfp4_k_scales():
    """An external caller passing an exact-size MXFP4 K scale would fault the speculative gather.

    clone() keeps the logical shape the size checks look at but drops the producer's
    zeroed slack, which is exactly the shape of a caller-supplied tensor. Q is not checked:
    its gather is bounded by a buffer descriptor, so it needs no slack. V is checked on the
    64x64 rows only; see test_mha_v4_packed_mx_v_scales_need_backing_only_on_64x64_rows.
    """
    torch.manual_seed(5)
    value = torch.randn((1, 257, 2, 128), device="cuda", dtype=torch.bfloat16)

    mxfp4_q, mxfp4_q_scale = quantize_mxfp4_q(value, 1.0)
    mxfp4_raw, mxfp4_k_scale = quantize_mxfp4_k(value)
    mxfp4_v_raw, mxfp4_v_scale = quantize_v_mxfp4_fp6_p(value)
    with expect_raises(RuntimeError, match="MX K descale needs"):
        mha_v4_packed(
            mxfp4_q,
            mxfp4_k_view(mxfp4_raw, mxfp4_k_scale),
            mxfp4_v_view(mxfp4_v_raw, mxfp4_v_scale, value.shape[1]),
            mxfp4_q_scale,
            mxfp4_k_scale.clone(),
            mxfp4_v_scale,
            AttentionFormat.MXFP4,
            AttentionFormat.MXFP4,
            AttentionFormat.MXFP4,
            AttentionScaleMode.E8M0_PER_1X32,
            AttentionScaleMode.E8M0_PER_1X32,
            AttentionScaleMode.E8M0_PER_1X32,
        )


def _mx_fp6_p_packed_operands(fmt, queries, keys):
    """Producer-built (q, k, v, q_descale, k_descale, v_descale) for an MX FP6-P recipe."""
    batch, sequence, heads, _ = keys.shape
    if fmt == AttentionFormat.MXFP4:
        q, q_scale = quantize_mxfp4_q(queries, 1.0)
        k_raw, k_scale = quantize_mxfp4_k(keys)
        v_raw, v_scale = quantize_v_mxfp4_fp6_p(keys)
        k, v = mxfp4_k_view(k_raw, k_scale), mxfp4_v_view(v_raw, v_scale, sequence)
        return q, k, v, q_scale, k_scale, v_scale
    q, q_scale = quantize_mxfp6_q(queries, 1.0)
    k_raw, k_scale_raw = quantize_mxfp6_k(keys)
    k, k_scale = mxfp6_k_view(k_raw, k_scale_raw, batch, sequence, heads)
    v, v_scale = quantize_v_mxfp6_fp6_p(keys)
    return q, k, v, q_scale, k_scale, v_scale


@skipif(get_gfx() != "gfx950", reason="gfx950 MX scale validation")
@parametrize("fmt", [AttentionFormat.MXFP4, AttentionFormat.MXFP6])
def test_mha_v4_packed_mx_v_scales_need_backing_only_on_64x64_rows(fmt):
    """Only the 64x64 sparse rows gather V scales through a raw pointer.

    A 64-token block reads the 512 scale bytes from its first token, so with one 128-token tile
    and only the second block selected the gather ends 256 bytes past the tensor. clone() keeps
    the logical shape and drops the producer's slack, which is the shape of a caller-supplied
    tensor. The dense and 256x128 rows bound the gather with a buffer descriptor, so the compact
    scale is the same launch to them.
    """
    torch.manual_seed(5)
    keys = torch.randn((1, 128, 1, 128), device="cuda", dtype=torch.bfloat16)
    queries = torch.randn((1, 256, 1, 128), device="cuda", dtype=torch.bfloat16)
    q, k, v, q_scale, k_scale, v_scale = _mx_fp6_p_packed_operands(fmt, queries, keys)
    compact = v_scale.clone()
    assert compact.untyped_storage().nbytes() == compact.numel()
    modes = (AttentionScaleMode.E8M0_PER_1X32,) * 3

    def launch(v_descale, **sparse):
        out = mha_v4_packed(
            q,
            k,
            v,
            q_scale,
            k_scale,
            v_descale,
            fmt,
            fmt,
            fmt,
            *modes,
            v_pack=AttentionPack.V_FOR_FP6_P,
            **sparse,
        )
        torch.cuda.synchronize()
        return out

    def lut(q_tile, kv_tile, blocks):
        mask = torch.zeros(
            (1, 1, 256 // q_tile, 128 // kv_tile), device="cuda", dtype=torch.bool
        )
        mask[..., blocks] = True
        indices, start, count = block_attn_mask_to_ragged_lut(
            mask, num_heads=1, return_none_if_dense=False
        )
        return {
            "kv_block_indices": indices,
            "lut_start": start,
            "lut_count": count,
            "block_tile": (q_tile, kv_tile),
        }

    assert torch.equal(launch(compact), launch(v_scale))
    default = lut(256, 128, [0])
    assert torch.equal(launch(compact, **default), launch(v_scale, **default))

    fine = lut(64, 64, [1])
    assert torch.isfinite(launch(v_scale, **fine)).all()
    with expect_raises(RuntimeError, match="64x64 kernel's speculative tile gather"):
        launch(compact, **fine)


@skipif(get_gfx() != "gfx950", reason="gfx950 MHA v4 validation")
@parametrize(
    ("q_format", "v_format"),
    [
        (AttentionFormat.BF16, AttentionFormat.BF16),
        (AttentionFormat.BF16, AttentionFormat.FP8),
        (AttentionFormat.INT8, AttentionFormat.FP8),
        (AttentionFormat.FP8, AttentionFormat.FP8),
    ],
)
def test_mha_v4_zero_inputs_are_finite(q_format, v_format):
    q = torch.zeros((1, 128, 2, 128), device="cuda", dtype=torch.bfloat16)
    out = mha_v4(q, q, q, q_format, q_format, v_format)
    torch.cuda.synchronize()
    assert torch.count_nonzero(out) == 0
    assert torch.isfinite(out).all()


@skipif(get_gfx() != "gfx950", reason="gfx950 MHA v4 validation")
@parametrize(
    ("q_format", "v_format", "scale_modes"),
    [
        (AttentionFormat.BF16, AttentionFormat.BF16, {}),
        (AttentionFormat.BF16, AttentionFormat.FP8, {}),
        (AttentionFormat.INT8, AttentionFormat.FP8, {}),
        (AttentionFormat.FP8, AttentionFormat.FP8, {}),
        (
            AttentionFormat.FP8,
            AttentionFormat.FP8,
            {
                "q_scale_mode": AttentionScaleMode.E8M0_PER_1X32,
                "k_scale_mode": AttentionScaleMode.E8M0_PER_1X32,
                "v_scale_mode": AttentionScaleMode.F32_PER_TENSOR,
            },
        ),
        (AttentionFormat.FP8, AttentionFormat.MXFP6, {}),
        (AttentionFormat.MXFP6, AttentionFormat.FP8, {}),
        (AttentionFormat.MXFP6, AttentionFormat.MXFP6, {}),
        (AttentionFormat.MXFP6, AttentionFormat.MXFP4, {}),
        (AttentionFormat.MXFP4, AttentionFormat.MXFP4, {}),
    ],
)
def test_mha_v4_empty_heads_are_finite(q_format, v_format, scale_modes):
    """Sequence-parallel head padding leaves whole (batch, head) slices zero.

    Only reachable with live heads alongside them: f6f8 returned NaN for exactly half its output
    here, because its per-channel FP8 V quantizer divided by a zero amax while the populated heads
    kept the tensor looking healthy.
    """
    torch.manual_seed(0)
    q = torch.randn((1, 512, 4, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    for tensor in (q, k, v):
        tensor[:, :, 2:] = 0

    out = mha_v4(q, k, v, q_format, q_format, v_format, **scale_modes)
    torch.cuda.synchronize()
    assert torch.isfinite(out).all(), (
        f"{q_format.name}/{v_format.name} produced "
        f"{int(torch.isnan(out).sum())} NaN on padded heads"
    )
    assert torch.count_nonzero(out[:, :, 2:]) == 0
    assert torch.count_nonzero(out[:, :, :2]) > 0


@skipif(
    get_gfx() not in ("gfx942", "gfx950"), reason="gfx942/gfx950 BF16-FP8 validation"
)
@parametrize(("sequence_q", "sequence_k"), [(129, 257), (257, 193)])
def test_mha_v4_bf16fp8_matches_dequantized_reference(sequence_q, sequence_k):
    torch.manual_seed(sequence_q + sequence_k)
    q = torch.randn((1, sequence_q, 5, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((1, sequence_k, 5, 128), device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)

    v_quantized, v_descale = quantize_fp8(v)
    v_dequantized = v_quantized.float() * v_descale
    scores = torch.matmul(
        q.transpose(1, 2).float(), k.transpose(1, 2).float().transpose(-1, -2)
    ) * (128**-0.5)
    reference = torch.matmul(
        torch.softmax(scores, dim=-1), v_dequantized.transpose(1, 2)
    ).transpose(1, 2)

    actual = mha_v4(
        q,
        k,
        v,
        AttentionFormat.BF16,
        AttentionFormat.BF16,
        native_fp8_format(),
    )
    torch.cuda.synchronize()

    cosine = torch.nn.functional.cosine_similarity(
        actual.float().flatten(), reference.flatten(), dim=0
    )
    assert torch.isfinite(actual).all()
    assert cosine > 0.998


_FP8_NATIVE = native_fp8_format()
# (formats, scale modes, head dim, bound): each bound is about twice the recipe's own error
# against float32 attention.
_XCD_RELABEL_RECIPES = [
    param((AttentionFormat.BF16,) * 3, {}, 128, 0.01, id="bf16"),
    param(
        (AttentionFormat.BF16, AttentionFormat.BF16, AttentionFormat.FP8),
        {},
        128,
        0.1,
        id="bf16fp8",
    ),
    param(
        (AttentionFormat.INT8, AttentionFormat.INT8, _FP8_NATIVE),
        {},
        128,
        0.1,
        id="i8fp8",
    ),
    param((_FP8_NATIVE,) * 3, {}, 128, 0.15, id="fp8"),
    param(*_mx_recipe_args("mxfp8"), 128, 0.12, id="mxfp8"),
    param((_FP8_NATIVE, _FP8_NATIVE, AttentionFormat.MXFP6), {}, 128, 0.15, id="f8f6"),
    param(
        (AttentionFormat.MXFP6, AttentionFormat.MXFP6, _FP8_NATIVE),
        {},
        128,
        0.12,
        id="f6f8",
    ),
    param(*_mx_recipe_args("mxfp6"), 128, 0.13, id="mxfp6"),
    param(
        (AttentionFormat.MXFP6, AttentionFormat.MXFP6, AttentionFormat.MXFP4),
        {},
        128,
        0.25,
        id="f6f4",
    ),
    param(*_mx_recipe_args("mxfp4"), 128, 0.4, id="mxfp4"),
    param((AttentionFormat.BF16,) * 3, {}, 256, 0.01, id="bf16_hd256"),
    param(*_mx_recipe_args("mxfp4"), 256, 0.4, id="mxfp4_hd256"),
    param(*_mx_recipe_args("mxfp6"), 256, 0.13, id="mxfp6_hd256"),
    param(*_mx_recipe_args("mxfp8"), 256, 0.12, id="mxfp8_hd256"),
]


_XCD_RELABEL_SEEDS = itertools.count(46)


@skipif(get_gfx() != "gfx950", reason="gfx950 XCD relabel")
@parametrize(
    ("heads", "queries"),
    [
        # Work-groups = heads x Q tiles of 256. The kernels relabel them per XCD: by eighths of
        # the grid when it is a multiple of 8 up to about 32 heads, else in blocks of 64.
        param(8, 2048, id="multiple_of_8"),
        param(5, 3400, id="not_multiple_of_8"),
        param(40, 512, id="40_heads"),
    ],
)
@parametrize(("formats", "scale_modes", "head_dim", "bound"), _XCD_RELABEL_RECIPES)
def test_mha_v4_xcd_relabel_matches_attention(
    heads, queries, formats, scale_modes, head_dim, bound
):
    # New inputs every case: a row that no work-group writes keeps what the allocator left
    # there, which must not be an earlier case's output for the same inputs.
    torch.manual_seed(next(_XCD_RELABEL_SEEDS))
    q = torch.randn((1, queries, heads, head_dim), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((1, 384, heads, head_dim), device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)

    out = mha_v4(q, k, v, *formats, **scale_modes)
    torch.cuda.synchronize()

    reference = _dense_reference(q.float(), k.float(), v.float(), k.shape[1])
    error = ((out.float() - reference).norm() / reference.norm()).item()
    # A work-group on the wrong (Q tile, head) leaves whole rows wrong or unwritten.
    assert error < bound, error


@skipif(get_gfx() != "gfx950", reason="gfx950 GQA validation")
def test_mha_v4_mxfp4_gqa_matches_repeated_kv():
    torch.manual_seed(41)
    q = torch.randn((2, 129, 64, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((2, 257, 4, 128), device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)

    gqa = mha_v4(
        q,
        k,
        v,
        AttentionFormat.MXFP4,
        AttentionFormat.MXFP4,
        AttentionFormat.MXFP4,
    )
    mha = mha_v4(
        q,
        k.repeat_interleave(16, dim=2),
        v.repeat_interleave(16, dim=2),
        AttentionFormat.MXFP4,
        AttentionFormat.MXFP4,
        AttentionFormat.MXFP4,
    )
    torch.cuda.synchronize()

    assert torch.equal(gqa, mha)


@skipif(get_gfx() != "gfx950", reason="gfx950 hd128 FP6 P validation")
@parametrize(
    ("qk_format", "v_format"),
    [
        param(AttentionFormat.MXFP4, AttentionFormat.MXFP4, id="mxfp4"),
        param(AttentionFormat.MXFP6_E2M3, AttentionFormat.MXFP6, id="mxfp6"),
        param(AttentionFormat.MXFP6_E2M3, AttentionFormat.MXFP4, id="f6f4"),
        param(native_fp8_format(), AttentionFormat.MXFP6, id="f8f6"),
    ],
)
def test_mha_v4_fp6_p_keeps_each_rows_largest_weight(qk_format, v_format):
    torch.manual_seed(47)
    q = torch.randn((1, 300, 8, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((1, 384, 8, 128), device="cuda", dtype=torch.bfloat16)
    # An identity V on the first 128 keys returns their attention weights as O.
    v = torch.zeros_like(k)
    v[:, :128] = torch.eye(128, device="cuda", dtype=torch.bfloat16)[None, :, None]

    weights = mha_v4(q, k, v, qk_format, qk_format, v_format)
    torch.cuda.synchronize()

    scores = q.float().permute(0, 2, 1, 3) @ k.float().permute(0, 2, 3, 1)
    reference = torch.softmax(scores * 128**-0.5, dim=-1)[..., :128]
    largest = weights.float().amax(dim=-1) / reference.permute(0, 2, 1, 3).amax(dim=-1)
    # A block max that saturates its FP6 code loses 6% of the weight; over-sharpened Q/K gains some.
    assert abs(largest.mean() - 1) < 0.04, largest.mean()


# hd256 runs a 64-token KV tile where hd128 runs 128, so the aligned/partial split moves.
_HD256_SHAPES = [
    param(1, 256, 256, 1, id="aligned"),
    param(2, 512, 512, 2, id="batched"),
    param(1, 768, 576, 2, id="partial_kv"),
]


@skipif(get_gfx() != "gfx950", reason="gfx950 hd256 MX validation")
@parametrize("recipe", ["mxfp4", "mxfp6", "mxfp8"])
@parametrize(("batch", "sequence_q", "sequence_k", "heads"), _HD256_SHAPES)
def test_mha_v4_mx_hd256_matches_attention(
    recipe, batch, sequence_q, sequence_k, heads
):
    torch.manual_seed(43)
    q = torch.randn(
        (batch, sequence_q, heads, 256), device="cuda", dtype=torch.bfloat16
    )
    k = torch.randn(
        (batch, sequence_k, heads, 256), device="cuda", dtype=torch.bfloat16
    )
    v = torch.randn_like(k)

    formats, scale_modes = _mx_recipe_args(recipe)
    actual = mha_v4(q, k, v, *formats, **scale_modes)
    torch.cuda.synchronize()

    assert actual.shape == (batch, sequence_q, heads, 256)
    assert torch.isfinite(actual).all()
    assert _cosine_against_attention(actual, q, k, v) > _MX_UNALIGNED_COSINE


@skipif(get_gfx() != "gfx950", reason="gfx950 hd256 GQA validation")
@parametrize("recipe", ["bf16", "mxfp4", "mxfp6", "mxfp8"])
def test_mha_v4_hd256_gqa_matches_repeated_kv(recipe):
    torch.manual_seed(44)
    q = torch.randn((1, 257, 16, 256), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((1, 320, 4, 256), device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    if recipe == "bf16":
        formats, scale_modes = (AttentionFormat.BF16,) * 3, {}
    else:
        formats, scale_modes = _mx_recipe_args(recipe)

    gqa = mha_v4(q, k, v, *formats, **scale_modes)
    mha = mha_v4(
        q,
        k.repeat_interleave(4, dim=2),
        v.repeat_interleave(4, dim=2),
        *formats,
        **scale_modes,
    )
    torch.cuda.synchronize()

    assert torch.equal(gqa, mha)


@skipif(get_gfx() != "gfx950", reason="gfx950 hd256 validation")
@parametrize(
    "recipe, causal",
    [(r, False) for r in ("bf16", "mxfp4", "mxfp6", "mxfp8")]
    + [(r, True) for r in ("mxfp4", "mxfp6", "mxfp8")],
)
def test_mha_v4_hd256_addresses_batches_past_4gib(recipe, causal):
    # 1 GiB of output (and BF16 Q) per batch: batch 4 starts at 4 GiB. Shared K/V keep the
    # batch-wide K mean and V scale those of one batch. Causal takes as many keys as queries,
    # so every row sees some.
    torch.manual_seed(54)
    batch = 5
    q = torch.randn((batch, 16384, 128, 256), device="cuda", dtype=torch.bfloat16)
    keys = 16384 if causal else 256
    k = torch.randn((1, keys, 8, 256), device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    if recipe == "bf16":
        formats, scale_modes = (AttentionFormat.BF16,) * 3, {}
    else:
        formats, scale_modes = _mx_recipe_args(recipe)

    out = mha_v4(
        q,
        k.repeat(batch, 1, 1, 1),
        v.repeat(batch, 1, 1, 1),
        *formats,
        causal=causal,
        **scale_modes,
    )
    assert out.nbytes > 2**32
    for b in (0, batch - 1):
        alone = mha_v4(
            q[b : b + 1], k, v, *formats, causal=causal, **scale_modes
        ).float()
        error = (out[b : b + 1].float() - alone).norm() / alone.norm()
        assert error < 1e-2, (b, error.item())


@skipif(get_gfx() != "gfx950", reason="gfx950 hd256 validation")
@parametrize(
    "recipe, sequence_k, causal",
    [
        ("bf16", 1 << 18, False),
        ("mxfp4", 1 << 20, False),
        ("mxfp6", 3 << 18, False),
        ("mxfp8", 1 << 19, False),
        ("mxfp4", 1 << 20, True),
        ("mxfp6", 3 << 18, True),
        ("mxfp8", 1 << 19, True),
    ],
)
def test_mha_v4_hd256_addresses_kv_batches_past_4gib(recipe, sequence_k, causal):
    # At least 1 GiB of packed K and of packed V per batch: batch 4 starts past 4 GiB in both.
    # Each batch's V holds the same largest value, so MXFP8's per-tensor V scale is that of
    # one batch; the K mean is per batch already.
    torch.manual_seed(55)
    batch, heads = 5, 8
    q = torch.randn((batch, 256, heads, 256), device="cuda", dtype=torch.bfloat16)
    k = torch.randn(
        (batch, sequence_k, heads, 256), device="cuda", dtype=torch.bfloat16
    )
    v = torch.randn_like(k)
    v[:, 0, 0, 0] = 16.0
    if recipe == "bf16":
        formats, scale_modes = (AttentionFormat.BF16,) * 3, {}
    else:
        formats, scale_modes = _mx_recipe_args(recipe)

    out = mha_v4(q, k, v, *formats, causal=causal, **scale_modes)
    for b in (0, batch - 1):
        alone = mha_v4(
            q[b : b + 1],
            k[b : b + 1],
            v[b : b + 1],
            *formats,
            causal=causal,
            **scale_modes,
        ).float()
        error = (out[b : b + 1].float() - alone).norm() / alone.norm()
        assert error < 1e-2, (b, error.item())


_HD128_RECIPES_64 = ("mxfp4", "mxfp6", "mxfp8", "fp8", "i8fp8")
# (recipe, causal) of every hd128 row that adds its offsets in 64 bits.
_HD128_ROWS_64 = [(r, c) for r in _HD128_RECIPES_64 for c in (False, True)] + [
    ("bf16", False),
    ("bf16fp8", False),
]


def _hd128_recipe_args(recipe):
    if recipe == "bf16":
        return (AttentionFormat.BF16,) * 3, {}
    if recipe == "bf16fp8":
        return (AttentionFormat.BF16, AttentionFormat.BF16, native_fp8_format()), {}
    return _causal_recipe_args(recipe)


def _pin_per_tensor_scale(x, channel=0):
    """Make row (b, 0, 0) of every batch 128 * e_channel: the largest value of each batch, also
    after FP8's Hadamard rotation (11.3 in every lane), so per-tensor scales are one batch's.
    """
    x[:, 0, 0] = 0
    x[:, 0, 0, channel] = 128.0


@skipif(get_gfx() != "gfx950", reason="gfx950 hd128 validation")
@parametrize("recipe, causal", _HD128_ROWS_64)
def test_mha_v4_hd128_addresses_batches_past_4gib(recipe, causal):
    # 1 GiB of output (and BF16 Q) per batch: batch 4 starts at 4 GiB.
    torch.manual_seed(56)
    batch = 5
    q = torch.randn((batch, 32768, 128, 128), device="cuda", dtype=torch.bfloat16)
    _pin_per_tensor_scale(q)
    keys = 32768 if causal else 256
    k = torch.randn((1, keys, 8, 128), device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    formats, scale_modes = _hd128_recipe_args(recipe)

    out = mha_v4(
        q,
        k.repeat(batch, 1, 1, 1),
        v.repeat(batch, 1, 1, 1),
        *formats,
        causal=causal,
        **scale_modes,
    )
    assert out.nbytes > 2**32
    for b in (0, batch - 1):
        alone = mha_v4(
            q[b : b + 1], k, v, *formats, causal=causal, **scale_modes
        ).float()
        error = (out[b : b + 1].float() - alone).norm() / alone.norm()
        assert error < 1e-2, (b, error.item())


@skipif(get_gfx() != "gfx950", reason="gfx950 hd128 validation")
@parametrize(
    "recipe, sequence_k, causal",
    [
        (r, n, c)
        for r, n in (
            ("mxfp4", 1 << 21),
            ("mxfp6", 3 << 19),
            ("mxfp8", 1 << 20),
            ("fp8", 1 << 20),
            ("i8fp8", 1 << 20),
        )
        for c in (False, True)
    ]
    + [("bf16", 1 << 19, False), ("bf16fp8", 1 << 20, False)],
)
def test_mha_v4_hd128_addresses_kv_batches_past_4gib(recipe, sequence_k, causal):
    # At least 1 GiB of packed K and of packed V per batch: batch 4 starts past 4 GiB in both.
    torch.manual_seed(57)
    batch, heads = 5, 8
    q = torch.randn((batch, 256, heads, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn(
        (batch, sequence_k, heads, 128), device="cuda", dtype=torch.bfloat16
    )
    v = torch.randn_like(k)
    # No query reads channel 0, so the pinned key, which every batch shares, draws no more
    # attention than any other and the output stays each batch's own.
    q[..., 0] = 0
    _pin_per_tensor_scale(q, channel=1)
    _pin_per_tensor_scale(k)
    _pin_per_tensor_scale(v)
    # One KV range: "auto" would split one batch more than five, which FP8 does not repeat.
    formats, scale_modes = _hd128_recipe_args(recipe)
    scale_modes = {**scale_modes, "kv_splits": 1}

    out = mha_v4(q, k, v, *formats, causal=causal, **scale_modes)
    for b in (0, batch - 1):
        alone = mha_v4(
            q[b : b + 1],
            k[b : b + 1],
            v[b : b + 1],
            *formats,
            causal=causal,
            **scale_modes,
        ).float()
        error = (out[b : b + 1].float() - alone).norm() / alone.norm()
        assert error < 1e-2, (b, error.item())


@skipif(get_gfx() != "gfx950", reason="gfx950 hd128 validation")
@parametrize("recipe", ["bf16", "bf16fp8"])
@parametrize(("sequence_q", "sequence_k"), [(60787, 256), (256, 60787)])
def test_mha_v4_hd128_bf16_carries_head_offsets_past_4gib(
    recipe, sequence_q, sequence_k
):
    # 12 heads: batch 23 starts 1 KiB below 4 GiB in the long BF16 operands (and the output, when
    # Q is long), so its head offsets carry into the high half. Power-of-two head counts put a
    # batch at 4 GiB exactly, and no head offset carries.
    torch.manual_seed(58)
    batch, heads = 24, 12
    q = torch.randn(
        (batch, sequence_q, heads, 128), device="cuda", dtype=torch.bfloat16
    )
    k = torch.randn(
        (batch, sequence_k, heads, 128), device="cuda", dtype=torch.bfloat16
    )
    v = torch.randn_like(k)
    _pin_per_tensor_scale(v)
    formats, _ = _hd128_recipe_args(recipe)

    out = mha_v4(q, k, v, *formats, kv_splits=1)
    for b in (0, batch - 1):
        alone = mha_v4(
            q[b : b + 1], k[b : b + 1], v[b : b + 1], *formats, kv_splits=1
        ).float()
        error = (out[b : b + 1].float() - alone).norm() / alone.norm()
        assert error < 1e-2, (b, error.item())


@skipif(get_gfx() != "gfx950", reason="gfx950 hd128 validation")
@parametrize("recipe", _HD128_RECIPES_64)
def test_mha_v4_hd128_causal_kv_splits_past_4gib(recipe):
    # 2 GiB of FP32 partial output per key range: range 2 starts at 4 GiB. A quarter of the heads
    # keeps all five ranges below it.
    torch.manual_seed(59)
    heads_q, heads_kv, parts = 128, 8, 4
    q = torch.randn((1, 32768, heads_q, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((1, 32768, heads_kv, 128), device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    # As above: no query reads the pinned key's channel, and every part has the same largest value.
    q[..., 0] = 0
    slices = [
        (
            slice(i * heads_q // parts, (i + 1) * heads_q // parts),
            slice(i * heads_kv // parts, (i + 1) * heads_kv // parts),
        )
        for i in range(parts)
    ]
    for hq, hkv in slices:
        _pin_per_tensor_scale(q[:, :, hq], channel=1)
        _pin_per_tensor_scale(k[:, :, hkv])
        _pin_per_tensor_scale(v[:, :, hkv])
    formats, scale_modes = _hd128_recipe_args(recipe)
    scale_modes = {**scale_modes, "causal": True, "kv_splits": 5}

    out = mha_v4(q, k, v, *formats, **scale_modes)
    for hq, hkv in slices:
        part = (q[:, :, hq], k[:, :, hkv], v[:, :, hkv])
        alone = mha_v4(*(x.contiguous() for x in part), *formats, **scale_modes).float()
        error = (out[:, :, hq].float() - alone).norm() / alone.norm()
        assert error < 1e-2, (hq, error.item())


# The hd256 BF16 row's own paths: dense-short (under two KV tiles), a single key, a partial
# last query tile and a long anti-phase run with a partial KV tail.
_BF16_HD256_SHAPES = _HD256_SHAPES + [
    param(1, 300, 100, 2, id="dense_short"),
    param(1, 64, 1, 1, id="one_key"),
    param(1, 513, 1088, 3, id="ragged_q"),
    # 8 heads x 2 Q tiles: the kernel relabels its work-groups per XCD.
    param(1, 300, 384, 8, id="xcd_relabel"),
]


def _bf16_hd256_check(q, k, v, valid=None, **kwargs):
    """Relative O error and max LSE error of hd256 BF16 against float32 attention."""
    softmax_scale = 256**-0.5
    out, lse = mha_v4(
        q,
        k,
        v,
        *(AttentionFormat.BF16,) * 3,
        softmax_scale=softmax_scale,
        return_lse=True,
        **kwargs,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out).all() and torch.isfinite(lse).all()
    o_errors, lse_errors = [], []
    for b in range(q.shape[0]):
        n = k.shape[1] if valid is None else valid[b]
        qb, kb, vb = (t[b : b + 1].float() for t in (q, k[:, :n], v[:, :n]))
        reference = _dense_reference(qb, kb, vb, n)
        o_errors.append(
            ((out[b : b + 1].float() - reference).norm() / reference.norm()).item()
        )
        scores = qb.permute(0, 2, 1, 3) @ kb.permute(0, 2, 3, 1)
        lse_ref = torch.logsumexp(scores * softmax_scale, dim=-1)
        lse_errors.append((lse[b : b + 1] - lse_ref).abs().max().item())
    return max(o_errors), max(lse_errors)


@skipif(get_gfx() != "gfx950", reason="gfx950 hd256 BF16 validation")
@parametrize(("batch", "sequence_q", "sequence_k", "heads"), _BF16_HD256_SHAPES)
def test_mha_v4_bf16_hd256_matches_attention(batch, sequence_q, sequence_k, heads):
    torch.manual_seed(45)
    q = torch.randn(
        (batch, sequence_q, heads, 256), device="cuda", dtype=torch.bfloat16
    )
    k = torch.randn(
        (batch, sequence_k, heads, 256), device="cuda", dtype=torch.bfloat16
    )
    v = torch.randn_like(k)

    o_error, lse_error = _bf16_hd256_check(q, k, v)

    # Only P and O are rounded to BF16: a wrong tile or row shows up orders of magnitude above.
    assert o_error < 0.01, o_error
    assert lse_error < 0.01, lse_error


@skipif(get_gfx() != "gfx950", reason="gfx950 hd256 BF16 validation")
def test_mha_v4_bf16_hd256_rebases_a_rising_max():
    """Keys that grow along the sequence lift every row's max by far more than the frozen-max
    threshold, so the out-of-line rebase runs; random keys never reach it."""
    torch.manual_seed(46)
    q = torch.randn((1, 512, 2, 256), device="cuda", dtype=torch.bfloat16)
    ramp = torch.linspace(1.0, 40.0, 2048, device="cuda").view(1, -1, 1, 1)
    k = (torch.randn((1, 2048, 2, 256), device="cuda") * ramp).to(torch.bfloat16)
    v = torch.randn_like(k)

    o_error, lse_error = _bf16_hd256_check(q, k, v)

    assert o_error < 0.01, o_error
    assert lse_error < 0.01, lse_error


@skipif(get_gfx() != "gfx950", reason="gfx950 hd256 BF16 per-batch key lengths")
@parametrize("lengths", [(300, 137), (512, 64), (1, 511), (65, 65)])
def test_mha_v4_bf16_hd256_seqlens_k(lengths):
    torch.manual_seed(47)
    batch = len(lengths)
    q = torch.randn((batch, 512, 2, 256), device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    seqlens_k = torch.tensor(lengths, device="cuda", dtype=torch.int32)

    o_error, lse_error = _bf16_hd256_check(q, k, v, lengths, seqlens_k=seqlens_k)

    assert o_error < 0.01, o_error
    assert lse_error < 0.01, lse_error


@skipif(get_gfx() != "gfx950", reason="gfx950 hd256 BF16 key splits")
@parametrize("splits", [2, 3])
def test_mha_v4_bf16_hd256_kv_splits_match_the_unsplit_call(splits):
    """BF16 is the only hd256 recipe that splits its keys. Three ranges do not divide the keys,
    so the shorter ones end through seqlens_k."""
    torch.manual_seed(48)
    q = torch.randn((1, 300, 3, 256), device="cuda", dtype=torch.bfloat16)
    ramp = torch.linspace(1.0, 4.0, 1024, device="cuda").view(1, -1, 1, 1)
    k = (torch.randn((1, 1024, 3, 256), device="cuda") * ramp).to(torch.bfloat16)
    v = torch.randn_like(k)

    unsplit = _bf16_hd256_check(q, k, v)
    split = _bf16_hd256_check(q, k, v, kv_splits=splits)

    assert split[0] < unsplit[0] * 1.1 + 1e-3, (split, unsplit)
    assert split[1] < unsplit[1] * 1.1 + 2e-2, (split, unsplit)


def _cu_seqlens(seqlens):
    return torch.tensor(
        [0, *itertools.accumulate(seqlens)], device="cuda", dtype=torch.int32
    )


def _thd_pack(seqlens, heads_q, heads_kv, seed):
    """Random hd256 BF16 Q, K and V for documents of `seqlens` tokens, in THD."""
    torch.manual_seed(seed)
    total = sum(seqlens)
    q = torch.randn((total, heads_q, 256), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((total, heads_kv, 256), device="cuda", dtype=torch.bfloat16)
    return q, k, torch.randn_like(k)


def _bf16_hd256_thd_check(
    q, k, v, seqlens, causal, documents=None, max_seqlen=None, **kwargs
):
    """_bf16_hd256_check for THD operands, asserting its tolerance: each of `documents` (default
    all) against float32 attention over its own keys. `max_seqlen` defaults to the longest
    document.

    O is judged on its worst row rather than the pack's norm, which one wrong row of a long
    document would vanish in; a row measures 0.003. The LSE measures 2e-6, so its bound is the
    1e-3 the BF16 scores are documented at.
    """
    softmax_scale = 256**-0.5
    out, lse = mha_v4(
        q,
        k,
        v,
        *(AttentionFormat.BF16,) * 3,
        softmax_scale=softmax_scale,
        return_lse=True,
        cu_seqlens=_cu_seqlens(seqlens),
        max_seqlen=max(seqlens) if max_seqlen is None else max_seqlen,
        causal=causal,
        **kwargs,
    )
    torch.cuda.synchronize()
    assert out.shape == q.shape and lse.shape == (q.shape[1], q.shape[0])
    ratio = q.shape[1] // k.shape[1]
    bounds = [0, *itertools.accumulate(seqlens)]
    o_errors, lse_errors = [], []
    for index in range(len(seqlens)) if documents is None else documents:
        document = slice(bounds[index], bounds[index + 1])
        assert torch.isfinite(out[document]).all()
        assert torch.isfinite(lse[:, document]).all()
        qd = q[document].float().transpose(0, 1)
        kd = k[document].float().repeat_interleave(ratio, dim=1).transpose(0, 1)
        vd = v[document].float().repeat_interleave(ratio, dim=1).transpose(0, 1)
        scores = qd @ kd.transpose(1, 2) * softmax_scale
        if causal:
            future = torch.ones(scores.shape[1:], dtype=torch.bool, device="cuda")
            scores.masked_fill_(future.triu(1), float("-inf"))
        reference = (torch.softmax(scores, dim=-1) @ vd).transpose(0, 1)
        row_error = (out[document].float() - reference).norm(dim=-1)
        o_errors.append((row_error / reference.norm(dim=-1)).max().item())
        lse_ref = torch.logsumexp(scores, dim=-1)
        lse_errors.append((lse[:, document] - lse_ref).abs().max().item())
    assert max(o_errors) < 0.01, o_errors
    assert max(lse_errors) < 1e-3, lse_errors


# Documents shorter than a KV tile, either side of a Q tile, and several Q tiles long, so a pack
# mixes work-groups that own one tile, a mirrored pair and an odd middle tile.
_THD_PACKS = [
    param([1024], id="aligned"),
    param([300], id="one_ragged"),
    param([513, 2048], id="two"),
    param([1, 31, 33, 255, 256, 257, 1000, 3000], id="mixed"),
]


@skipif(get_gfx() != "gfx950", reason="gfx950 hd256 BF16 THD validation")
@parametrize(("heads_q", "heads_kv"), [(24, 4), (12, 2), (6, 1), (4, 4)])
@parametrize("seqlens", _THD_PACKS)
@parametrize("causal", [False, True])
def test_mha_v4_bf16_hd256_thd_matches_attention(heads_q, heads_kv, seqlens, causal):
    q, k, v = _thd_pack(seqlens, heads_q, heads_kv, seed=49)

    _bf16_hd256_thd_check(q, k, v, seqlens, causal)


@skipif(get_gfx() != "gfx950", reason="gfx950 hd256 BF16 THD key slices")
@parametrize("causal", [False, True])
@parametrize("splits", [2, 3, "most"])
def test_mha_v4_bf16_hd256_thd_kv_splits_match_attention(causal, splits):
    """Slices are of the longest document's key walk, so the short documents of this pack leave
    some of theirs empty; "most" is one 256-key tile per slice."""
    seqlens = [300, 2048, 1, 777]
    q, k, v = _thd_pack(seqlens, 6, 1, seed=50)
    if splits == "most":
        splits = 2048 // 256 + causal

    _bf16_hd256_thd_check(q, k, v, seqlens, causal, kv_splits=splits)


# A causal pair runs on kv_splits + 1 work-groups when that fits the CUs, else on kv_splits
# cutting both tiles along one line (at most 3 slices), else unpaired slices. A grid sized by
# max_seqlen also reaches work-groups a shorter document does not own, which must exit.
_THD_CAUSAL_SLICE_LAYOUTS = [
    param(12, 2, [1536], 5, 0, id="s_plus_1_last_chunk_past_the_line"),
    param(6, 1, [1536], 5, 0, id="s_plus_1_last_chunk_past_the_line_6_1"),
    param(6, 1, [1536, 512], 5, 0, id="s_plus_1_last_chunk_in_a_pack"),
    param(24, 4, [1536], 2, 512, id="s_plus_1_under_overstated_max_seqlen"),
    param(12, 2, [2304], 3, 512, id="s_plus_1_under_overstated_max_seqlen_s3"),
    param(24, 4, [3072], 2, 512, id="one_line_under_overstated_max_seqlen"),
    param(24, 4, [1536], 3, 512, id="one_line_under_overstated_max_seqlen_s3"),
    param(24, 4, [2560, 2048, 1792], 3, 0, id="one_line_in_a_pack"),
]


@skipif(get_gfx() != "gfx950", reason="gfx950 hd256 BF16 THD key slices")
@parametrize(
    ("heads_q", "heads_kv", "seqlens", "splits", "overstated"),
    _THD_CAUSAL_SLICE_LAYOUTS,
)
def test_mha_v4_bf16_hd256_thd_causal_slice_layouts(
    heads_q, heads_kv, seqlens, splits, overstated
):
    q, k, v = _thd_pack(seqlens, heads_q, heads_kv, seed=55)

    _bf16_hd256_thd_check(
        q,
        k,
        v,
        seqlens,
        True,
        max_seqlen=max(seqlens) + overstated,
        kv_splits=splits,
    )


@skipif(get_gfx() != "gfx950", reason="gfx950 hd256 BF16 THD key slices")
@parametrize("causal", [False, True])
def test_mha_v4_bf16_hd256_thd_kv_splits_auto_fills_idle_cus(causal):
    """One 1K document of 6 heads launches 12 causal work-groups, so auto slices it. 16 documents
    of 24 heads at 4K fill any GPU, and auto leaves them whole; the count reads only the grid, so
    that pack is not allocated."""
    formats = (AttentionFormat.BF16, AttentionFormat.BF16)
    resolve = mha_v4_module._resolve_thd_kv_splits
    seqlens = [1024]
    q, k, v = _thd_pack(seqlens, 6, 1, seed=51)
    picked = resolve("auto", q, _cu_seqlens(seqlens), 1024, causal, *formats)
    assert 1 < picked <= 1024 // 256 + causal, picked

    _bf16_hd256_thd_check(q, k, v, seqlens, causal, kv_splits="auto")

    q = torch.empty((1, 24, 256), device="cuda", dtype=torch.bfloat16)
    full = resolve("auto", q, _cu_seqlens([4096] * 16), 4096, causal, *formats)
    assert full == 1, full


@skipif(get_gfx() != "gfx950", reason="gfx950 hd256 BF16 THD validation")
@parametrize("causal", [False, True])
def test_mha_v4_bf16_hd256_thd_addresses_documents_past_4gib(causal):
    """Q, K, V and O are each over 4 GiB, so the last documents sit past any 32-bit byte offset.
    Checked on the first document, the one straddling 4 GiB and the last."""
    heads, length = 16, 997
    documents = 2**32 // (heads * 256 * 2 * length) + 10
    seqlens = [length] * documents
    q, k, v = _thd_pack(seqlens, heads, heads, seed=52)
    assert q.nbytes > 2**32

    _bf16_hd256_thd_check(
        q, k, v, seqlens, causal, documents=(0, documents - 10, documents - 1)
    )


@skipif(get_gfx() != "gfx950", reason="gfx950 hd256 BF16 THD validation")
@parametrize("causal", [False, True])
def test_mha_v4_bf16_hd256_thd_compile_parity(causal):
    torch._dynamo.reset()
    seqlens = [300, 1024]
    q, k, v = _thd_pack(seqlens, 6, 1, seed=53)
    kwargs = {
        "cu_seqlens": _cu_seqlens(seqlens),
        "max_seqlen": 1024,
        "causal": causal,
        "return_lse": True,
    }
    formats = (AttentionFormat.BF16,) * 3

    for kv_splits in (1, 2):
        eager = mha_v4(q, k, v, *formats, kv_splits=kv_splits, **kwargs)
        compiled = torch.compile(mha_v4, fullgraph=True)(
            q, k, v, *formats, kv_splits=kv_splits, **kwargs
        )
        torch.cuda.synchronize()

        assert torch.equal(eager[0], compiled[0])
        assert torch.equal(eager[1], compiled[1])


@skipif(get_gfx() != "gfx950", reason="gfx950 hd256 BF16 THD validation")
@parametrize(
    "kwargs,error,match",
    [
        param(
            {"cu_seqlens": None, "max_seqlen": None, "layout": "bshd"},
            NotImplementedError,
            "mask causally in THD",
            id="bshd",
        ),
        param(
            {"cu_seqlens": None, "causal": False},
            ValueError,
            "longest document",
            id="max-seqlen-alone",
        ),
        param({"max_seqlen": None}, ValueError, "needs max_seqlen", id="no-max-seqlen"),
        param(
            {"seqlens_k": torch.tensor([512], dtype=torch.int32)},
            NotImplementedError,
            "does not combine",
            id="seqlens-k",
        ),
        param(
            {"block_mask": torch.ones((1, 2, 8), dtype=torch.bool)},
            NotImplementedError,
            "does not combine",
            id="block-mask",
        ),
        param(
            {
                "formats": (
                    AttentionFormat.BF16,
                    AttentionFormat.BF16,
                    AttentionFormat.FP8,
                )
            },
            NotImplementedError,
            "all-BF16 operands only",
            id="bf16-fp8",
        ),
        param(
            {"formats": (AttentionFormat.MXFP4,) * 3},
            NotImplementedError,
            "all-BF16 operands only",
            id="mxfp4",
        ),
        param({"layout": "bshd"}, ValueError, "expects THD", id="bshd-operands"),
        param({"head_dim": 128}, RuntimeError, "no MHA v4 kernel", id="hd128"),
        param({"head_dim": 64}, ValueError, "head dimension 128 or 256", id="hd64"),
        param({"kv_splits": 0}, ValueError, "positive int", id="zero-slices"),
        param(
            {"kv_splits": 4},
            ValueError,
            "at most 3 for max_seqlen 512 under a causal mask",
            id="slice-under-a-tile",
        ),
        param(
            {"kv_splits": 3, "causal": False},
            ValueError,
            "at most 2 for max_seqlen 512$",
            id="non-causal-slice-under-a-tile",
        ),
        param(
            {"out": torch.empty((511, 2, 256), dtype=torch.bfloat16)},
            ValueError,
            "out must match",
            id="out-shape",
        ),
    ],
)
def test_mha_v4_thd_rejects_what_it_cannot_run(kwargs, error, match):
    kwargs = dict(kwargs)
    shape = (512, 2, kwargs.pop("head_dim", 256))
    if kwargs.pop("layout", "thd") == "bshd":
        shape = (1, *shape)
    q = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    formats = kwargs.pop("formats", (AttentionFormat.BF16,) * 3)
    call = {
        "cu_seqlens": _cu_seqlens([512]),
        "max_seqlen": 512,
        "causal": True,
        **kwargs,
    }
    for name in ("seqlens_k", "block_mask", "out"):
        if name in call:
            call[name] = call[name].cuda()
    with expect_raises(error, match=match):
        mha_v4(q, q, q, *formats, **call)


@skipif(get_gfx() != "gfx950", reason="gfx950 hd256 BF16 THD validation")
def test_mha_v4_thd_launcher_refuses_slices_it_cannot_merge():
    """The slice count is the launcher's argument, not read off a tensor rank: it has to match
    `out`, slices write FP32 partials, and more than one needs the LSE they are merged by.
    """
    q, k, v = _thd_pack([512], 2, 2, seed=54)
    cu_seqlens = _cu_seqlens([512])
    launch = mha_v4_module._fmha_v4_fwd_thd
    sliced = torch.empty((2, *q.shape), device="cuda", dtype=torch.float32)

    with expect_raises(RuntimeError, match="out must be \\[kv_splits, total_tokens"):
        launch(q, k, v, sliced, cu_seqlens, 512, 256**-0.5, True, 1)
    with expect_raises(RuntimeError, match="FP32 partials when kv_splits > 1"):
        launch(q, k, v, sliced.bfloat16(), cu_seqlens, 512, 256**-0.5, True, 2)
    with expect_raises(RuntimeError, match="merged by their LSE"):
        launch(q, k, v, sliced, cu_seqlens, 512, 256**-0.5, True, 2)
    wrong = torch.empty((1, 2, 512), device="cuda", dtype=torch.float32)
    with expect_raises(RuntimeError, match="\\[kv_splits, nhead_q, total_tokens\\]"):
        launch(q, k, v, sliced, cu_seqlens, 512, 256**-0.5, True, 2, wrong)


@parametrize(
    ("qk_format", "v_format"),
    [
        (AttentionFormat.BF16, AttentionFormat.FP8),
        (native_fp8_format(), native_fp8_format()),
    ],
)
def test_mha_v4_rejects_other_head_dim_256_recipes(qk_format, v_format):
    q = torch.empty((1, 256, 1, 256), device="meta", dtype=torch.bfloat16)
    with expect_raises(
        ValueError, match="all-BF16, all-MXFP4, all-MXFP6 or MXFP8 only"
    ):
        mha_v4(q, q, q, qk_format, qk_format, v_format)


def test_mha_v4_rejects_mixed_mxfp6_head_dim_256():
    q = torch.empty((1, 256, 1, 256), device="meta", dtype=torch.bfloat16)
    with expect_raises(
        ValueError, match="all-BF16, all-MXFP4, all-MXFP6 or MXFP8 only"
    ):
        mha_v4(
            q, q, q, AttentionFormat.MXFP6, AttentionFormat.MXFP6, AttentionFormat.MXFP4
        )


@parametrize("recipe", ["mxfp4", "mxfp6", "mxfp8"])
def test_mha_v4_rejects_sparse_head_dim_256(recipe):
    q = torch.empty((1, 256, 1, 256), device="meta", dtype=torch.bfloat16)
    block_mask = torch.ones((1, 1, 1, 2), device="meta", dtype=torch.bool)
    formats, scale_modes = _mx_recipe_args(recipe)
    with expect_raises(ValueError, match="head dimension 256 is dense-only"):
        mha_v4(q, q, q, *formats, block_mask=block_mask, **scale_modes)


@skipif(get_gfx() not in ("gfx942", "gfx950"), reason="gfx942/gfx950 I8FP8 validation")
def test_mha_v4_packed_i8fp8_compile_parity():
    torch.manual_seed(17)
    q = torch.randint(-32, 33, (1, 512, 5, 128), device="cuda", dtype=torch.int8)
    k = torch.randint(-32, 33, (1, 512, 5, 128), device="cuda", dtype=torch.int8)
    v = torch.randn((1, 512, 5, 128), device="cuda").to(dtypes.fp8)
    q_descale = torch.tensor([0.02], device="cuda")
    k_descale = torch.tensor([0.03], device="cuda")
    v_descale = torch.tensor([0.04], device="cuda")
    scale = 128**-0.5
    fp8_format = native_fp8_format()

    eager = mha_v4_packed(
        q,
        k,
        v,
        q_descale,
        k_descale,
        v_descale,
        AttentionFormat.INT8,
        AttentionFormat.INT8,
        fp8_format,
        AttentionScaleMode.F32_PER_TENSOR,
        AttentionScaleMode.F32_PER_TENSOR,
        AttentionScaleMode.F32_PER_TENSOR,
        softmax_scale=scale,
    )
    compiled = torch.compile(mha_v4_packed, fullgraph=True)(
        q,
        k,
        v,
        q_descale,
        k_descale,
        v_descale,
        AttentionFormat.INT8,
        AttentionFormat.INT8,
        fp8_format,
        AttentionScaleMode.F32_PER_TENSOR,
        AttentionScaleMode.F32_PER_TENSOR,
        AttentionScaleMode.F32_PER_TENSOR,
        softmax_scale=scale,
    )
    torch.cuda.synchronize()
    assert torch.equal(eager, compiled)


@skipif(get_gfx() not in ("gfx942", "gfx950"), reason="gfx942/gfx950 FP8 validation")
def test_mha_v4_packed_fp8_compile_parity():
    torch.manual_seed(23)
    q = torch.randn((1, 512, 5, 128), device="cuda").to(dtypes.fp8)
    k = torch.randn((1, 512, 5, 128), device="cuda").to(dtypes.fp8)
    v = torch.randn((1, 512, 5, 128), device="cuda").to(dtypes.fp8)
    q_descale = torch.tensor([0.02], device="cuda")
    k_descale = torch.tensor([0.03], device="cuda")
    v_descale = torch.tensor([0.04], device="cuda")
    fp8_format = native_fp8_format()
    scale_modes = scale_modes_for_formats(fp8_format, fp8_format, fp8_format)
    scale = 128**-0.5

    eager = mha_v4_packed(
        q,
        k,
        v,
        q_descale,
        k_descale,
        v_descale,
        fp8_format,
        fp8_format,
        fp8_format,
        *scale_modes,
        softmax_scale=scale,
    )
    compiled = torch.compile(mha_v4_packed, fullgraph=True)(
        q,
        k,
        v,
        q_descale,
        k_descale,
        v_descale,
        fp8_format,
        fp8_format,
        fp8_format,
        *scale_modes,
        softmax_scale=scale,
    )
    torch.cuda.synchronize()
    assert torch.equal(eager, compiled)


@skipif(get_gfx() != "gfx950", reason="gfx950 MHA v4 validation")
def test_mha_v4_native_schema_mutates_only_out():
    q = torch.zeros((1, 128, 2, 128), device="cuda", dtype=torch.float8_e4m3fn)
    scale = torch.ones(1, device="cuda", dtype=torch.float32)
    mha_v4_packed(
        q,
        q,
        q,
        scale,
        scale,
        scale,
        AttentionFormat.FP8,
        AttentionFormat.FP8,
        AttentionFormat.FP8,
        AttentionScaleMode.F32_PER_TENSOR,
        AttentionScaleMode.F32_PER_TENSOR,
        AttentionScaleMode.F32_PER_TENSOR,
    )

    schema = str(torch.ops.aiter.mha_v4_fwd_launch.default._schema)
    assert "Tensor q" in schema
    assert "Tensor k" in schema
    assert "Tensor v" in schema
    assert "Tensor(a6!) out" in schema
    assert schema.endswith("-> ()")


@skipif(get_gfx() != "gfx950", reason="gfx950 MHA v4 validation")
@parametrize(
    ("q_format", "v_format"),
    [
        (AttentionFormat.BF16, AttentionFormat.BF16),
        (AttentionFormat.BF16, AttentionFormat.FP8),
        (AttentionFormat.INT8, AttentionFormat.FP8),
        (AttentionFormat.FP8, AttentionFormat.FP8),
        (AttentionFormat.FP8, AttentionFormat.MXFP6),
        (AttentionFormat.MXFP4, AttentionFormat.MXFP4),
        (AttentionFormat.MXFP6_E2M3, AttentionFormat.FP8),
        (AttentionFormat.MXFP6_E2M3, AttentionFormat.MXFP6),
        (AttentionFormat.MXFP6_E2M3, AttentionFormat.MXFP4),
    ],
)
def test_mha_v4_raw_compile_parity(q_format, v_format):
    torch._dynamo.reset()
    torch.manual_seed(31)
    q = torch.randn((1, 512, 5, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    eager_out = torch.empty_like(q)
    compiled_out = torch.empty_like(q)

    eager = mha_v4(q, k, v, q_format, q_format, v_format, out=eager_out)
    compiled = torch.compile(mha_v4, fullgraph=True)(
        q, k, v, q_format, q_format, v_format, out=compiled_out
    )
    churn = torch.empty((16 * 1024 * 1024,), device="cuda", dtype=torch.uint8)
    consumed = compiled.contiguous()
    torch.cuda.synchronize()

    assert eager.data_ptr() == eager_out.data_ptr()
    assert compiled.data_ptr() == compiled_out.data_ptr()
    assert torch.equal(eager, compiled)
    assert torch.isfinite(consumed).all()
    assert churn.numel() == 16 * 1024 * 1024


@skipif(get_gfx_runtime() != "gfx950", reason="gfx950 MX validation")
@parametrize("recipe", ["mxfp8", "mxfp6"])
def test_mha_v4_raw_mx_quant_chain_compile_parity(recipe):
    """A ragged hd128 call that takes the recipe's fused chain, eager against fullgraph."""
    torch.manual_seed(41)
    q = torch.randn((1, 257, 5, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    eager_out = torch.empty_like(q)
    compiled_out = torch.empty_like(q)

    formats, modes = _mx_recipe_args(recipe)
    eager = mha_v4(q, k, v, *formats, out=eager_out, **modes)
    compiled = torch.compile(mha_v4, fullgraph=True)(
        q, k, v, *formats, out=compiled_out, **modes
    )
    churn = torch.empty((16 * 1024 * 1024,), device="cuda", dtype=torch.uint8)
    consumed = compiled.contiguous()
    torch.cuda.synchronize()

    assert eager.data_ptr() == eager_out.data_ptr()
    assert compiled.data_ptr() == compiled_out.data_ptr()
    assert torch.equal(eager, compiled)
    assert torch.isfinite(consumed).all()
    assert churn.numel() == 16 * 1024 * 1024


@skipif(get_gfx() != "gfx950", reason="gfx950 hd256 MX validation")
@parametrize("recipe", ["mxfp4", "mxfp6", "mxfp8"])
def test_mha_v4_mx_hd256_compile_parity(recipe):
    """The hd256 producers are custom ops so this path can be traced; only tracing it proves that.

    hd256 reaches its quantizers through a separate trio rather than a head-dim argument, so the
    hd128 parity checks say nothing about whether these ones still carry their schemas.
    """
    torch.manual_seed(45)
    q = torch.randn((1, 257, 4, 256), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((1, 320, 4, 256), device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    eager_out = torch.empty_like(q)
    compiled_out = torch.empty_like(q)
    formats, scale_modes = _mx_recipe_args(recipe)

    eager = mha_v4(q, k, v, *formats, out=eager_out, **scale_modes)
    compiled = torch.compile(mha_v4, fullgraph=True)(
        q, k, v, *formats, out=compiled_out, **scale_modes
    )
    torch.cuda.synchronize()

    assert eager.data_ptr() == eager_out.data_ptr()
    assert compiled.data_ptr() == compiled_out.data_ptr()
    assert torch.equal(eager, compiled)
    assert torch.isfinite(compiled).all()


@skipif(get_gfx() != "gfx950", reason="gfx950 MXFP4 V validation")
@parametrize("q_format", [AttentionFormat.MXFP4, AttentionFormat.MXFP6])
def test_mha_v4_raw_mxfp4_v_supports_unaligned_sequence(q_format):
    torch.manual_seed(37)
    q = torch.randn((1, 129, 2, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((1, 257, 2, 128), device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)

    eager = mha_v4(q, k, v, q_format, q_format, AttentionFormat.MXFP4)
    compiled = torch.compile(mha_v4, fullgraph=True)(
        q, k, v, q_format, q_format, AttentionFormat.MXFP4
    )
    torch.cuda.synchronize()

    assert torch.equal(eager, compiled)
    assert torch.isfinite(compiled).all()
    # Determinism and finiteness alone pass on a wrong-but-stable result, so pin the value too.
    assert _cosine_against_attention(eager, q, k, v) > _MX_UNALIGNED_COSINE


def _cosine_against_attention(actual, q, k, v):
    """Cosine of a BSHD MHA v4 result against full-precision attention."""
    reference = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2).float(),
        k.transpose(1, 2).float(),
        v.transpose(1, 2).float(),
    ).transpose(1, 2)
    return torch.nn.functional.cosine_similarity(
        actual.float().flatten(), reference.flatten(), dim=0
    ).item()


# Loose enough to absorb MXFP4 quantization error, which costs about 0.02 on its own at a
# tile-aligned length, and tight enough that a mishandled partial tile cannot hide.
_MX_UNALIGNED_COSINE = 0.95

_MX_V_RECIPES = [
    param(native_fp8_format(), AttentionFormat.MXFP6, id="f8f6"),
    param(AttentionFormat.MXFP6, AttentionFormat.MXFP6, id="mxfp6"),
    param(AttentionFormat.MXFP6, AttentionFormat.MXFP4, id="f6f4"),
    param(AttentionFormat.MXFP4, AttentionFormat.MXFP4, id="mxfp4"),
]


@skipif(get_gfx() != "gfx950", reason="gfx950 MX V validation")
@parametrize(("qk_format", "v_format"), _MX_V_RECIPES)
@parametrize("tail", [1, 8, 32, 64, 96, 127])
def test_mha_v4_mx_v_partial_kv_tile_matches_attention(qk_format, v_format, tail):
    """Every MX V recipe must stay correct when the last KV tile is partly filled.

    The KV length is one full 128-token tile plus `tail`, so the only thing varying is
    partial-tile occupancy. Recipes with a per-tensor FP8 V are flat across `tail`, so any
    dependence here belongs to the MX V path.
    """
    sequence = 128 + tail
    torch.manual_seed(1234)
    q = torch.randn((1, sequence, 5, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    actual = mha_v4(q, k, v, qk_format, qk_format, v_format)
    torch.cuda.synchronize()

    assert torch.isfinite(actual).all()
    assert _cosine_against_attention(actual, q, k, v) > _MX_UNALIGNED_COSINE


def run_torch_mha_v4(q, k, v, softmax_scale):
    """Compute dense BSHD attention in FP32 for benchmark validation."""
    scores = (
        torch.matmul(
            q.transpose(1, 2).float(), k.transpose(1, 2).float().transpose(-1, -2)
        )
        * softmax_scale
    )
    return torch.matmul(
        torch.softmax(scores, dim=-1), v.transpose(1, 2).float()
    ).transpose(1, 2)


_TOL_ERR_RATIO = 0.05  # matches checkAllclose default tol_err_ratio


def _verdict(err):
    if err == 0:
        return "pass"
    return "warning" if err <= _TOL_ERR_RATIO else "failed"


_KV_SPLIT_RECIPES = ("bf16", "bf16fp8", "i8fp8", "fp8")
_GRAPH_CALLS, _GRAPH_SAMPLES = 10, 100
_EAGER_CALLS, _EAGER_SAMPLES = 20, 50


def _graph_us(fn):
    """Median us per call over replays of one HIP graph holding back-to-back calls."""
    for _ in range(3):
        output = fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(_GRAPH_CALLS):
            fn()
    for _ in range(5):
        graph.replay()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(_GRAPH_SAMPLES):
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1e3 / _GRAPH_CALLS)
    return output, statistics.median(samples)


def _eager_us(fn):
    """Median us per call of back-to-back eager calls: issue to synchronize, and issue alone."""
    for _ in range(10):
        output = fn()
    torch.cuda.synchronize()
    e2e, host = [], []
    for _ in range(_EAGER_SAMPLES):
        start = time.perf_counter()
        for _ in range(_EAGER_CALLS):
            fn()
        issued = time.perf_counter()
        torch.cuda.synchronize()
        done = time.perf_counter()
        e2e.append((done - start) * 1e6 / _EAGER_CALLS)
        host.append((issued - start) * 1e6 / _EAGER_CALLS)
    return output, statistics.median(e2e), statistics.median(host)


def _kv_splits_arg(value):
    return value if value == "auto" else int(value)


@benchmark()
def benchmark_mha_v4(
    batch,
    sequence_q,
    sequence_k,
    heads,
    head_dim,
    dtype,
    kv_splits=1,
    timing="profiler",
):
    """Benchmark every dense MHA v4 recipe against one Torch reference.

    All recipes are timed side by side because they differ only in how Q/K/V are quantized, so
    the interesting number is what each costs at the same shape and what it costs in accuracy.
    The quantized rows time their quantizers too, since that is what mha_v4 runs per call.

    `timing` picks what "us" means: "profiler" is the device time of one call's kernels,
    "graph" the median over HIP-graph replays of _GRAPH_CALLS back-to-back calls, and "eager"
    the median issue-to-synchronize time of _EAGER_CALLS back-to-back calls, with the time to
    issue them alone as "host us". Any `kv_splits` but 1 times only the recipes that split.
    """
    softmax_scale = head_dim**-0.5
    torch.manual_seed(batch + sequence_q + sequence_k + heads)
    q = torch.randn((batch, sequence_q, heads, head_dim), device="cuda", dtype=dtype)
    k = torch.randn((batch, sequence_k, heads, head_dim), device="cuda", dtype=dtype)
    v = torch.randn_like(k)
    reference = run_torch_mha_v4(q, k, v, softmax_scale)

    fp8 = native_fp8_format()
    recipes = {
        "bf16": (AttentionFormat.BF16, AttentionFormat.BF16),
        "bf16fp8": (AttentionFormat.BF16, fp8),
        "i8fp8": (AttentionFormat.INT8, fp8),
        "fp8": (fp8, fp8),
        "f8f6": (fp8, AttentionFormat.MXFP6),
        "f6f8": (AttentionFormat.MXFP6_E2M3, fp8),
        "mxfp6": (AttentionFormat.MXFP6_E2M3, AttentionFormat.MXFP6),
        "f6f4": (AttentionFormat.MXFP6_E2M3, AttentionFormat.MXFP4),
        "mxfp4": (AttentionFormat.MXFP4, AttentionFormat.MXFP4),
    }
    if head_dim != 128:
        # Only all-MXFP6 and all-MXFP4 have kernels past hd128; the rest would raise.
        recipes = {name: recipes[name] for name in ("mxfp6", "mxfp4")}
    if kv_splits != 1:
        recipes = {
            name: formats
            for name, formats in recipes.items()
            if name in _KV_SPLIT_RECIPES
        }
    out = torch.empty_like(q)
    candidates = {
        name: (
            lambda q_format=q_format, v_format=v_format: mha_v4(
                q,
                k,
                v,
                q_format,
                q_format,
                v_format,
                softmax_scale=softmax_scale,
                out=out,
                kv_splits=kv_splits,
            )
        )
        for name, (q_format, v_format) in recipes.items()
    }

    flops = 4 * batch * heads * sequence_q * sequence_k * head_dim
    elements = batch * heads * head_dim * (sequence_q * 2 + sequence_k * 2)
    nbytes = elements * q.element_size()
    ret = {"gfx": get_gfx()}
    for name, candidate in candidates.items():
        if timing == "graph":
            output, us = _graph_us(candidate)
        elif timing == "eager":
            output, us, ret[f"{name} host us"] = _eager_us(candidate)
        else:
            output, us = run_perftest(candidate)
        if kv_splits == "auto":
            q_format, v_format = recipes[name]
            ret[f"{name} splits"] = mha_v4_kv_splits(
                batch,
                sequence_q,
                heads,
                sequence_k,
                ragged=mha_v4_module._key_lengths_capable(q_format, v_format),
                q_format=q_format,
            )
        # Quantized recipes are expected to land well outside a bitwise bound; the err column is
        # what carries their accuracy, so compare loosely and let the number speak.
        # catastrophic_check turns NaN/Inf or delta > ref_max/2 into an AssertionError; catching it
        # here marks the row failed instead of aborting, so the table still shows every recipe.
        accuracy_error = None
        try:
            err = checkAllclose(
                reference,
                output.to(dtypes.fp32),
                rtol=1e-1,
                atol=1e-1,
                msg=f"{name}: dense",
                catastrophic_check=True,
            )
        except AssertionError as exc:
            err = float("nan")
            accuracy_error = str(exc)
            aiter.logger.error("%s: dense: %s", name, accuracy_error)
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
        ret[f"{name} result"] = (
            "failed" if accuracy_error is not None else _verdict(err)
        )
    return ret


@benchmark()
def benchmark_mx_quant_chain(recipe, batch, sequence, heads, dtype):
    """MHA v4's MXFP8 or MXFP6 hd128 operands from the stock calls and from the fused chain.

    Both write the same bytes; `err` is the largest fraction of any output's bytes that differ
    from the stock calls' (for MXFP6, of the bytes the stock calls write). A quantizer does next
    to no arithmetic per byte, so only TB/s is given.
    """
    torch.manual_seed(batch + sequence + heads)
    shape = (batch, sequence, heads, 128)
    q = torch.randn(shape, device="cuda", dtype=dtype)
    k = torch.randn(shape, device="cuda", dtype=dtype)
    v = torch.randn(shape, device="cuda", dtype=dtype)
    multiplier = mha_v4_q_multiplier(128**-0.5)
    stock, chain = {
        "mxfp8": (_stock_mxfp8_operands, quantize_mxfp8_qkv),
        "mxfp6": (_stock_mxfp6_operands, quantize_mxfp6_qkv),
    }[recipe]
    candidates = {
        "stock": lambda: stock(q, k, v, multiplier),
        "chain": lambda: chain(
            q, k, v, multiplier, _K_SMOOTH_SAMPLE_ROWS, _K_SMOOTH_MIN_COMMON
        ),
    }

    def compared(outputs):
        if recipe == "mxfp6":
            return list(_mxfp6_bytes(outputs, batch, sequence, heads)[0].values())
        return [output.view(torch.uint8) for output in outputs]

    expected = compared(stock(q, k, v, multiplier))
    # Q, K and V read once, and V twice for MXFP8 (max, then codes); codes of 8 or 6 bits written,
    # and one E8M0 scale per 32 elements for Q and K, and for MXFP6 also V (MXFP8's V has one
    # fp32 scale).
    elements = q.numel()
    reads, code_bits, scale_sets = (4, 8, 2) if recipe == "mxfp8" else (3, 6, 3)
    nbytes = (
        reads * elements * q.element_size()
        + 3 * elements * code_bits // 8
        + scale_sets * elements // 32
    )
    ret = {"gfx": get_gfx_runtime()}
    for name, candidate in candidates.items():
        outputs, us = run_perftest(candidate)
        err = max(
            checkAllclose(
                want.to(dtypes.fp32),
                got.to(dtypes.fp32),
                rtol=0,
                atol=0,
                msg=f"{name}: {recipe} quantize chain",
            )
            for want, got in zip(expected, compared(outputs))
        )
        ret[f"{name} us"] = us
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


def main():
    if get_gfx() != "gfx950":
        aiter.logger.warning(
            "MHA v4 dense benchmark unsupported on %s; skipping", get_gfx()
        )
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="Benchmark the dense MHA v4 recipes",
    )
    parser.add_argument("-b", "--batch", type=int, nargs="*", default=[1])
    parser.add_argument("--sequence-q", type=int, nargs="*", default=[1024])
    parser.add_argument("--sequence-k", type=int, nargs="*", default=[1024, 4096])
    parser.add_argument("--heads", type=int, nargs="*", default=[8])
    parser.add_argument("--head-dim", type=int, nargs="*", default=[128])
    parser.add_argument(
        "-d", "--dtype", type=dtypes.str2Dtype, nargs="*", default=[dtypes.bf16]
    )
    parser.add_argument(
        "--kv-splits",
        type=_kv_splits_arg,
        nargs="*",
        default=[1],
        help='KV split counts, each a positive int or "auto"; any but 1 times only\n'
        "the recipes that split (bf16, bf16fp8, i8fp8, fp8)",
    )
    parser.add_argument(
        "--timing",
        choices=["profiler", "graph", "eager"],
        nargs="*",
        default=["profiler"],
        help="profiler: device time of one call's kernels\n"
        f"graph: median over HIP-graph replays of {_GRAPH_CALLS} back-to-back calls\n"
        f"eager: median issue-to-synchronize time of {_EAGER_CALLS} back-to-back calls,\n"
        '       plus the time to issue them alone as "host us"',
    )
    args = parser.parse_args()

    rows = []
    for (
        batch,
        sequence_q,
        sequence_k,
        heads,
        head_dim,
        dtype,
        kv_splits,
        timing,
    ) in itertools.product(
        args.batch,
        args.sequence_q,
        args.sequence_k,
        args.heads,
        args.head_dim,
        args.dtype,
        args.kv_splits,
        args.timing,
    ):
        if dtype != dtypes.bf16:
            aiter.logger.warning("MHA v4 dense benchmark skips dtype %s", dtype)
            continue
        rows.append(
            benchmark_mha_v4(
                batch,
                sequence_q,
                sequence_k,
                heads,
                head_dim,
                dtype,
                kv_splits,
                timing,
            )
        )
    if rows:
        frame = pd.DataFrame(rows)
        aiter.logger.info(
            "MHA v4 dense summary (markdown):\n%s",
            frame.to_markdown(index=False),
        )

    chain_rows = [
        benchmark_mx_quant_chain(recipe, batch, sequence, heads, dtype)
        for recipe, batch, sequence, heads, dtype in itertools.product(
            ("mxfp8", "mxfp6"), args.batch, args.sequence_k, args.heads, args.dtype
        )
        if 128 in args.head_dim and dtype in (dtypes.bf16, dtypes.fp16)
    ]
    if chain_rows:
        aiter.logger.info(
            "MHA v4 MX quantize chain summary (markdown):\n%s",
            pd.DataFrame(chain_rows).to_markdown(index=False),
        )
        failed = sorted({row["recipe"] for row in chain_rows if row["chain err"]})
        if failed:
            raise RuntimeError(f"quantize chains {failed} differ from the stock calls")

    # Raised after the table so every recipe is reported, not just the first bad one.
    failed = sorted(
        {
            key.rsplit(" ", 1)[0]
            for row in rows
            for key, value in row.items()
            if key.endswith(" result") and value == "failed"
        }
    )
    if failed:
        raise RuntimeError(
            f"MHA v4 dense correctness failed for {failed}; see the summary above"
        )


def _dense_reference(q, k, v, valid):
    """Attention for one batch over its first `valid` keys, in BSHD."""
    return torch.nn.functional.scaled_dot_product_attention(
        q.permute(0, 2, 1, 3),
        k[:, :valid].permute(0, 2, 1, 3),
        v[:, :valid].permute(0, 2, 1, 3),
    ).permute(0, 2, 1, 3)


@skipif(
    get_gfx() not in ("gfx942", "gfx950"), reason="gfx942/gfx950 per-batch key lengths"
)
@parametrize("fp8_v", [False, True], ids=["bf16", "bf16fp8"])
@parametrize("lengths", [(300, 137), (512, 64), (1, 511), (65, 65)])
def test_mha_v4_seqlens_k_attends_over_each_batch_length(lengths, fp8_v):
    torch.manual_seed(41)
    batch, sequence, heads = len(lengths), 512, 4
    q = torch.randn((batch, sequence, heads, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    seqlens_k = torch.tensor(lengths, device="cuda", dtype=torch.int32)

    out = mha_v4(
        q,
        k,
        v,
        AttentionFormat.BF16,
        AttentionFormat.BF16,
        native_fp8_format() if fp8_v else AttentionFormat.BF16,
        seqlens_k=seqlens_k,
    )
    torch.cuda.synchronize()

    for b, valid in enumerate(lengths):
        reference = _dense_reference(q[b : b + 1], k[b : b + 1], v[b : b + 1], valid)
        cosine = torch.nn.functional.cosine_similarity(
            out[b : b + 1].float().flatten(), reference.float().flatten(), dim=0
        )
        assert cosine > 0.99, f"batch {b} of {lengths}"


@skipif(get_gfx() != "gfx950", reason="gfx950 hd256 MX validation")
@parametrize("recipe", ["mxfp4", "mxfp6", "mxfp8"])
@parametrize(
    "lengths,padded",
    [((192, 128), 256), ((320, 192, 64), 384), ((576, 320, 128, 64), 640)],
)
def test_mha_v4_mx_hd256_seqlens_k_matches_truncated_kv(recipe, lengths, padded):
    """hd256 MX per-batch key lengths, against the same kernel on cut-down K/V.

    A torch reference cannot adjudicate this: MXFP4 sits at a flat ~0.978 cosine whatever the
    length, which is looser than the failure. The hazard is that kv_seq_len also strides the MX
    scale slices, so shrinking it before the bases are built relocates each batch's scale base
    and leaves batch 0 right and batches 1+ wrong -- hence the per-batch comparison.
    """
    torch.manual_seed(41)
    batch, heads = len(lengths), 4
    formats, scale_modes = _mx_recipe_args(recipe)
    q = torch.randn((batch, 256, heads, 256), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((batch, padded, heads, 256), device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    # MXFP8's V scale is per tensor, so a truncated control would requantize V on its own amax;
    # one peak in every batch's first key pins that amax for every slice.
    v[:, 0, 0, 0] = 8.0

    per_batch = mha_v4(
        q,
        k,
        v,
        *formats,
        seqlens_k=torch.tensor(lengths, device="cuda", dtype=torch.int32),
        **scale_modes,
    )
    torch.cuda.synchronize()

    for b, valid in enumerate(lengths):
        truncated = mha_v4(
            q[b : b + 1],
            k[b : b + 1, :valid],
            v[b : b + 1, :valid],
            *formats,
            **scale_modes,
        )
        torch.cuda.synchronize()
        assert torch.equal(
            per_batch[b : b + 1], truncated
        ), f"batch {b} of {lengths} differs from its truncated control"


@skipif(get_gfx() != "gfx950", reason="gfx950 hd256 MX validation")
@parametrize("recipe", ["mxfp4", "mxfp6", "mxfp8"])
def test_mha_v4_mx_hd256_lse_tracks_hd128(recipe):
    """_LSE_CAPABLE_QV is keyed on (q_format, v_format) with no head-dim term, so hd256 inherited
    the MX claims without its epilogue ever being compared against torch.

    Two bounds because they catch different things. The absolute one separates a real LSE from an
    object that never wrote one, which leaves the buffer as torch.empty handed it back. The
    comparison against hd128 is what a constant cannot do: the residual is MX quantization, so
    only a sibling recipe says whether hd256 carries more of it than it should.
    """

    def lse_error(head_dim):
        torch.manual_seed(43)
        q = torch.randn((1, 256, 4, head_dim), device="cuda", dtype=torch.bfloat16)
        k = torch.randn((1, 256, 4, head_dim), device="cuda", dtype=torch.bfloat16)
        v = torch.randn_like(k)
        formats, scale_modes = _mx_recipe_args(recipe)

        _, lse = mha_v4(q, k, v, *formats, return_lse=True, **scale_modes)
        torch.cuda.synchronize()

        scores = q.float().permute(0, 2, 1, 3) @ k.float().permute(
            0, 2, 1, 3
        ).transpose(-1, -2)
        reference = torch.logsumexp(scores * head_dim**-0.5, dim=-1)
        actual = lse.float().reshape(reference.shape)
        assert torch.isfinite(actual).all(), f"hd{head_dim} LSE is not finite"
        error = ((actual - reference).abs().max() / reference.abs().max()).item()
        assert error < 0.1, f"hd{head_dim} LSE relative error {error:.5f}"
        return error

    hd128 = lse_error(128)
    hd256 = lse_error(256)
    assert hd256 < 3 * hd128, f"hd256 LSE error {hd256:.5f} vs hd128 {hd128:.5f}"


def _causal_borders(sequence_q, lengths, block):
    """[batch, Sq] keys each query sees: query i stands at key position i + length - Sq."""
    lengths = torch.tensor(lengths)[:, None]
    position = torch.arange(sequence_q)[None, :] + lengths - sequence_q
    return ((position // block + 1) * block).clamp(min=0).minimum(lengths)


def _causal_operands(borders, sequence_k, heads_q, heads_kv, seed, head_dim=256):
    """Operands on which the mask decides every row's output.

    Each query is one key's K, so it attends to that key alone if it sees it and spreads over
    the keys it does see otherwise. Even queries take the last key they see and odd ones the
    first they do not, so a border one key off either way changes the row.
    """
    torch.manual_seed(seed)
    batch, sequence_q = borders.shape
    k = torch.randn(
        (batch, sequence_k, heads_kv, head_dim), device="cuda", dtype=torch.bfloat16
    )
    v = torch.randn_like(k)
    target = (borders - 1 + torch.arange(sequence_q) % 2).clamp(0, sequence_k - 1)
    q = k.repeat_interleave(heads_q // heads_kv, dim=2)[
        torch.arange(batch)[:, None], target
    ]
    return q.contiguous(), k, v


def _causal_reference(q, k, v, borders):
    """(out BSHD, lse [batch, heads, Sq]) of FP32 attention over each query's first keys."""
    ratio = q.shape[2] // k.shape[2]
    k = k.float().repeat_interleave(ratio, dim=2)
    v = v.float().repeat_interleave(ratio, dim=2)
    scores = torch.einsum("bqhd,bkhd->bhqk", q.float(), k) * q.shape[-1] ** -0.5
    hidden = torch.arange(k.shape[1], device=q.device) >= borders[:, None, :, None]
    scores = scores.masked_fill(hidden, float("-inf"))
    weights = torch.softmax(scores, dim=-1).nan_to_num(0.0)
    return torch.einsum("bhqk,bkhd->bqhd", weights, v), torch.logsumexp(scores, -1)


# batch lengths, Sq, query heads, KV heads
_CAUSAL_SHAPES = [
    param([1024], 1024, 4, 4, id="self_attention"),
    param([1000, 1000], 700, 4, 2, id="kv_cache_gqa"),
    param([520], 900, 2, 2, id="queries_before_the_first_key"),
    param([1100, 517, 64], 300, 4, 4, id="per_batch_key_lengths"),
]
_MX_CAUSAL_ROW_COSINE = 0.8
_MX_CAUSAL_LSE_NATS = 2.0
# A dense call's slices against the unsplit call, as factors on its output and LSE errors. Each
# slice's LSE carries the recipe's own error, so the worst row's moves with the count: up to
# 1.24x measured (MXFP8), either way.
_MX_DENSE_SLICE_ERROR = 1.1
_MX_DENSE_SLICE_LSE_ERROR = 1.5
# (head dimension, recipe) of every dense causal row.
_CAUSAL_ROWS = [
    *(
        param(256, recipe, id=f"hd256-{recipe}")
        for recipe in ("mxfp4", "mxfp6", "mxfp8")
    ),
    *(
        param(128, recipe, id=f"hd128-{recipe}")
        for recipe in ("mxfp4", "mxfp6", "mxfp8", "fp8", "i8fp8")
    ),
]


def _causal_recipe_args(recipe):
    """(formats, scale-mode keywords) that select a dense causal row's recipe through mha_v4."""
    fp8 = native_fp8_format()
    if recipe == "fp8":
        return (fp8,) * 3, {}
    if recipe == "i8fp8":
        return (AttentionFormat.INT8, AttentionFormat.INT8, fp8), {}
    return _mx_recipe_args(recipe)


@skipif(get_gfx() != "gfx950", reason="gfx950 dense causal")
@parametrize(("head_dim", "recipe"), _CAUSAL_ROWS)
@parametrize(("lengths", "sequence_q", "heads_q", "heads_kv"), _CAUSAL_SHAPES)
@parametrize("block", [1, 100])
@parametrize("kv_splits", [1, 3])
def test_mha_v4_causal_matches_attention(
    head_dim, recipe, lengths, sequence_q, heads_q, heads_kv, block, kv_splits
):
    borders = _causal_borders(sequence_q, lengths, block)
    q, k, v = _causal_operands(
        borders, max(lengths), heads_q, heads_kv, seed=57, head_dim=head_dim
    )
    formats, scale_modes = _causal_recipe_args(recipe)
    seqlens_k = None
    if len(set(lengths)) > 1:
        seqlens_k = torch.tensor(lengths, device="cuda", dtype=torch.int32)

    out, lse = mha_v4(
        q,
        k,
        v,
        *formats,
        causal=True,
        causal_block=block,
        kv_splits=kv_splits,
        seqlens_k=seqlens_k,
        return_lse=True,
        **scale_modes,
    )
    torch.cuda.synchronize()

    borders = borders.cuda()
    reference, reference_lse = _causal_reference(q, k, v, borders)
    blind = borders == 0
    assert not out[blind].any(), "a query that sees no key must output 0"
    assert torch.isneginf(lse.transpose(1, 2)[blind]).all()
    cosine = torch.nn.functional.cosine_similarity(out.float(), reference, dim=-1)
    worst = cosine[~blind].min().item()
    assert worst > _MX_CAUSAL_ROW_COSINE, f"worst row cosine {worst:.4f}"
    error = (lse - reference_lse).transpose(1, 2)[~blind].abs().max().item()
    assert error < _MX_CAUSAL_LSE_NATS, f"LSE off by {error:.3f} nats"


@skipif(get_gfx() != "gfx950", reason="gfx950 dense causal")
@parametrize(("head_dim", "recipe"), _CAUSAL_ROWS)
def test_mha_v4_causal_block_past_the_keys_is_dense(head_dim, recipe):
    """A block holding every key hides none, so the causal row must give the dense one's
    answer: the two objects share every phase but the mask. Whole KV tiles: a ragged last tile
    takes the dense object's exact softmax but the causal one's frozen one."""
    torch.manual_seed(58)
    q = torch.randn((2, 600, 4, head_dim), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((2, 1024, 2, head_dim), device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    formats, scale_modes = _causal_recipe_args(recipe)

    dense = mha_v4(q, k, v, *formats, **scale_modes)
    causal = mha_v4(q, k, v, *formats, causal=True, causal_block=1024, **scale_modes)
    torch.cuda.synchronize()

    assert torch.equal(dense, causal)


@skipif(get_gfx() != "gfx950", reason="gfx950 dense causal")
@parametrize(("head_dim", "recipe"), _CAUSAL_ROWS)
def test_mha_v4_causal_compile_parity(head_dim, recipe):
    torch._dynamo.reset()
    torch.manual_seed(59)
    q = torch.randn((1, 1024, 2, head_dim), device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    formats, scale_modes = _causal_recipe_args(recipe)
    kwargs = {"causal": True, "causal_block": 100, "return_lse": True, **scale_modes}

    for kv_splits in (1, 2, "auto"):
        eager = mha_v4(q, k, v, *formats, kv_splits=kv_splits, **kwargs)
        compiled = torch.compile(mha_v4, fullgraph=True)(
            q, k, v, *formats, kv_splits=kv_splits, **kwargs
        )
        torch.cuda.synchronize()

        assert torch.equal(eager[0], compiled[0])
        assert torch.equal(eager[1], compiled[1])


@skipif(get_gfx() != "gfx950", reason="gfx950 hd256 MX causal")
@parametrize(
    ("batch", "query_length", "heads", "key_length", "splits"),
    [
        param(1, 8192, 1, 8192, 6, id="32_work_groups"),
        param(1, 1024, 5, 8192, 8, id="20_work_groups_of_a_kv_cache"),
        param(1, 4096, 5, 4096, 3, id="80_work_groups"),
        param(1, 2048, 16, 2048, 1, id="128_work_groups_of_short_keys"),
        param(1, 4096, 8, 4096, 2, id="128_work_groups"),
        param(1, 8192, 5, 8192, 3, id="160_work_groups_of_long_keys"),
        param(2, 4096, 5, 4096, 1, id="160_work_groups"),
        param(1, 4096, 16, 4096, 1, id="one_wave"),
        param(1, 32768, 5, 32768, 1, id="past_one_wave"),
        param(1, 256, 1, 500, 1, id="under_two_slices_of_256_keys"),
    ],
)
def test_mha_v4_causal_kv_splits_auto_follows_the_grid(
    batch, query_length, heads, key_length, splits
):
    """The counts measured best, or within a few percent of it, on a 256-CU GPU."""
    with _patched_cu_count(256):
        picked = mha_v4_kv_splits(batch, query_length, heads, key_length, causal=True)
    assert picked == splits, picked


@skipif(get_gfx() != "gfx950", reason="gfx950 hd256 MX causal")
@parametrize(
    ("batch", "query_length", "heads", "key_length", "mxfp4", "mxfp8"),
    [
        param(2, 4096, 5, 4096, 1, 2, id="160_work_groups"),
        param(1, 4096, 8, 4096, 2, 3, id="128_work_groups"),
        param(1, 8192, 8, 8192, 1, 2, id="one_wave_of_long_keys"),
        param(1, 4096, 6, 4096, 2, 3, id="96_work_groups"),
        param(1, 4096, 16, 4096, 1, 1, id="one_wave"),
        param(1, 4096, 5, 4096, 3, 3, id="80_work_groups"),
    ],
)
def test_mha_v4_causal_kv_splits_auto_slices_mxfp8_sooner(
    batch, query_length, heads, key_length, mxfp4, mxfp8
):
    """MXFP8 keys are slower, so a merge pays for itself on grids where MXFP4's does not."""
    shape = (batch, query_length, heads, key_length)
    with _patched_cu_count(256):
        picked = [
            mha_v4_kv_splits(*shape, q_format=q_format, causal=True)
            for q_format in (AttentionFormat.MXFP4, AttentionFormat.FP8_E4M3)
        ]
    assert picked == [mxfp4, mxfp8], picked


@skipif(get_gfx() != "gfx950", reason="gfx950 dense causal")
@parametrize(
    ("batch", "query_length", "heads", "key_length", "block", "head_dim", "splits"),
    [
        # One video frame of queries over the frames so far: every work-group walks about
        # every key, so a count whose grid passes the CUs waits a whole walk more.
        param(1, 3600, 5, 75600, 1, 128, 3, id="75_work_groups_of_a_kv_cache"),
        param(1, 3600, 10, 36000, 1, 128, 3, id="150_work_groups_of_a_kv_cache"),
        param(1, 3600, 20, 75600, 1, 128, 4, id="300_work_groups_of_a_kv_cache"),
        param(1, 3600, 10, 75600, 1, 256, 5, id="150_work_groups_of_a_kv_cache_hd256"),
        param(1, 4096, 10, 16384, 1, 128, 3, id="a_quarter_of_the_keys"),
        # A causal block holding the queries makes their walks equal too.
        param(1, 1560, 20, 15600, 1560, 128, 3, id="one_frame_per_block_of_a_kv_cache"),
        param(1, 7200, 5, 36000, 3600, 128, 3, id="two_frames_per_block_of_a_kv_cache"),
        param(1, 36000, 10, 36000, 3600, 128, 1, id="one_frame_per_block"),
    ],
)
def test_mha_v4_causal_kv_splits_auto_counts_whole_rounds(
    batch, query_length, heads, key_length, block, head_dim, splits
):
    """The counts measured best, or within 1% of it, on a 256-CU GPU; the walk-and-merge
    rule of query length = key length was 13-32% above them on all but the first and last.
    """
    with _patched_cu_count(256):
        picked = mha_v4_kv_splits(
            batch,
            query_length,
            heads,
            key_length,
            q_format=AttentionFormat.MXFP4,
            causal=True,
            causal_block=block,
            head_dim=head_dim,
        )
    assert picked == splits, picked


@skipif(get_gfx() != "gfx950", reason="gfx950 dense causal")
@parametrize(
    ("batch", "query_length", "heads", "key_length", "mxfp4", "eight_bit"),
    [
        param(1, 8192, 1, 8192, 6, 7, id="32_work_groups"),
        param(1, 2048, 5, 2048, 3, 3, id="40_work_groups"),
        param(1, 4096, 8, 4096, 1, 2, id="128_work_groups"),
        param(1, 2048, 16, 2048, 1, 1, id="128_work_groups_of_short_keys"),
        param(1, 8192, 5, 8192, 2, 3, id="160_work_groups_of_long_keys"),
        param(1, 8192, 8, 8192, 1, 2, id="one_wave_of_long_keys"),
        param(1, 4096, 16, 4096, 1, 1, id="one_wave"),
    ],
)
def test_mha_v4_causal_kv_splits_auto_at_head_dim_128(
    batch, query_length, heads, key_length, mxfp4, eight_bit
):
    """hd128 keys are faster than hd256's, so a merge pays for itself later; an INT8 Q walks
    its keys as slowly as an FP8 Q. Measured best, or within a few percent of it, on a 256-CU
    GPU."""
    shape = (batch, query_length, heads, key_length)
    with _patched_cu_count(256):
        picked = [
            mha_v4_kv_splits(*shape, q_format=q_format, causal=True, head_dim=128)
            for q_format in (
                AttentionFormat.MXFP4,
                AttentionFormat.FP8_E4M3,
                AttentionFormat.INT8,
            )
        ]
    assert picked == [mxfp4, eight_bit, eight_bit], picked


@skipif(get_gfx() != "gfx950", reason="gfx950 hd256 MX causal")
@parametrize(
    "kwargs,error,match",
    [
        param(
            {"block_mask": torch.ones((1, 2, 8), dtype=torch.bool)},
            NotImplementedError,
            "does not combine with block_mask",
            id="block-mask",
        ),
        param({"causal_block": 0}, ValueError, "positive int", id="zero-block"),
        param({"causal_block": 2.0}, ValueError, "positive int", id="float-block"),
        param({"causal_block": 2**31}, ValueError, "below 2\\*\\*31", id="int32-block"),
        param(
            {"causal": False, "causal_block": 64},
            ValueError,
            "pass causal=True",
            id="block-without-causal",
        ),
        param({"kv_splits": -1}, ValueError, "positive int", id="negative-slices"),
        param({"kv_splits": 0}, ValueError, "positive int", id="zero-slices"),
        param(
            {"kv_splits": 9},
            ValueError,
            "at most 8 for key length 512",
            id="slice-under-a-tile",
        ),
        param(
            {"formats": (AttentionFormat.BF16,) * 3},
            NotImplementedError,
            "mask causally in THD",
            id="bf16",
        ),
        param(
            {
                "head_dim": 128,
                "formats": (
                    AttentionFormat.MXFP6_E2M3,
                    AttentionFormat.MXFP6_E2M3,
                    AttentionFormat.MXFP4,
                ),
            },
            NotImplementedError,
            "no causal dense MHA v4 row",
            id="hd128-f6f4",
        ),
    ],
)
def test_mha_v4_bshd_causal_rejects_what_it_cannot_run(kwargs, error, match):
    kwargs = dict(kwargs)
    q = torch.randn(
        (1, 512, 2, kwargs.pop("head_dim", 256)), device="cuda", dtype=torch.bfloat16
    )
    formats = kwargs.pop("formats", (AttentionFormat.MXFP4,) * 3)
    call = {"causal": True, **kwargs}
    if "block_mask" in call:
        call["block_mask"] = call["block_mask"].cuda()
    with expect_raises(error, match=match):
        mha_v4(q, q, q, *formats, **call)


@skipif(get_gfx() != "gfx950", reason="gfx950 hd256 MX causal")
@parametrize("recipe", ["mxfp4", "mxfp6", "mxfp8"])
@parametrize("splits", [2, 3, 8])
@parametrize(
    "batch,query_length,key_length,query_heads,kv_heads",
    [
        param(1, 1000, 1024, 3, 3, id="b1"),
        param(2, 333, 768, 4, 2, id="b2-gqa"),
        param(2, 333, 1001, 4, 2, id="b2-gqa-ragged-tile"),
    ],
)
def test_mha_v4_mx_hd256_kv_splits_match_the_unsplit_call(
    recipe, splits, batch, query_length, key_length, query_heads, kv_heads
):
    """A dense call's slices cost no accuracy against full-precision attention.

    The keys escalate along the sequence, as in the per-tensor test above, so the slices carry
    very different softmax mass and one weighted by anything but its true LSE shows up as a
    large error.
    """
    torch.manual_seed(47)
    q = torch.randn(
        (batch, query_length, query_heads, 256), device="cuda", dtype=torch.bfloat16
    )
    ramp = torch.linspace(1.0, 4.0, key_length, device="cuda").view(1, -1, 1, 1)
    k = (torch.randn((batch, key_length, kv_heads, 256), device="cuda") * ramp).to(
        torch.bfloat16
    )
    v = torch.randn_like(k)
    borders = torch.full((batch, query_length), key_length, device="cuda")
    reference, reference_lse = _causal_reference(q, k, v, borders)
    formats, scale_modes = _mx_recipe_args(recipe)

    def errors(out, lse):
        output = (out.float() - reference).norm() / reference.norm()
        return output.item(), (lse - reference_lse).abs().max().item()

    unsplit = errors(*mha_v4(q, k, v, *formats, return_lse=True, **scale_modes))
    actual, actual_lse = mha_v4(
        q, k, v, *formats, return_lse=True, kv_splits=splits, **scale_modes
    )
    split = errors(actual, actual_lse)

    # Within one BF16 ulp: Triton 3.9 rounds a few merged values differently with the LSE returned.
    torch.testing.assert_close(
        mha_v4(q, k, v, *formats, kv_splits=splits, **scale_modes),
        actual,
        rtol=2**-7,
        atol=1e-6,
    )
    assert split[0] < unsplit[0] * _MX_DENSE_SLICE_ERROR + 1e-3, (split, unsplit)
    assert split[1] < unsplit[1] * _MX_DENSE_SLICE_LSE_ERROR + 2e-2, (split, unsplit)


@skipif(get_gfx() != "gfx950", reason="gfx950 hd256 MX causal")
@parametrize(
    ("batch", "query_length", "heads", "key_length", "mxfp4", "mxfp8"),
    [
        param(1, 8192, 1, 8192, 5, 6, id="32_work_groups"),
        param(1, 1024, 5, 8192, 8, 8, id="20_work_groups_of_a_kv_cache"),
        param(1, 1024, 5, 1024, 1, 4, id="20_work_groups_of_short_keys"),
        param(1, 4096, 5, 4096, 2, 2, id="80_work_groups"),
        param(1, 4096, 8, 4096, 1, 2, id="128_work_groups"),
        param(1, 2048, 16, 2048, 1, 1, id="128_work_groups_of_short_keys"),
        param(1, 4096, 16, 4096, 1, 1, id="one_wave"),
        param(1, 32768, 5, 32768, 1, 1, id="past_one_wave"),
    ],
)
def test_mha_v4_dense_kv_slices_auto_follows_the_grid(
    batch, query_length, heads, key_length, mxfp4, mxfp8
):
    """The counts measured best, or within a few percent of it, on a 256-CU GPU: fewer than
    under a mask, where a query tile walks half the keys on average."""
    shape = (batch, query_length, heads, key_length)
    with _patched_cu_count(256):
        picked = [
            mha_v4_kv_splits(
                *shape, q_format=q_format, causal=True, causal_block=key_length
            )
            for q_format in (AttentionFormat.MXFP4, AttentionFormat.FP8_E4M3)
        ]
    assert picked == [mxfp4, mxfp8], picked


def test_mha_v4_kv_splits_refuses_causal_block_without_causal():
    with expect_raises(ValueError, match="pass causal=True"):
        mha_v4_kv_splits(1, 4096, 16, 4096, causal_block=4096)


@skipif(get_gfx() != "gfx950", reason="gfx950 hd256 MX causal")
@parametrize("recipe", ["mxfp4", "mxfp6", "mxfp8"])
def test_mha_v4_mx_hd256_kv_splits_auto_slices_what_it_can(recipe):
    """auto runs the count the rule picks, and the plain call where the slices' causal row
    would hide keys: with more queries than keys, or under per-batch key lengths."""
    torch.manual_seed(71)
    q = torch.randn((1, 512, 1, 256), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((1, 4096, 1, 256), device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    formats, scale_modes = _mx_recipe_args(recipe)
    count = mha_v4_kv_splits(
        1, 512, 1, 4096, q.device, q_format=formats[0], causal=True, causal_block=4096
    )
    assert count > 1, count

    auto = mha_v4(q, k, v, *formats, kv_splits="auto", **scale_modes)
    assert torch.equal(auto, mha_v4(q, k, v, *formats, kv_splits=count, **scale_modes))
    assert not torch.equal(auto, mha_v4(q, k, v, *formats, **scale_modes))

    lengths = torch.tensor([4000], device="cuda", dtype=torch.int32)
    assert torch.equal(
        mha_v4(q, k, v, *formats, kv_splits="auto", seqlens_k=lengths, **scale_modes),
        mha_v4(q, k, v, *formats, seqlens_k=lengths, **scale_modes),
    )
    long_q = torch.randn((1, 4352, 1, 256), device="cuda", dtype=torch.bfloat16)
    assert torch.equal(
        mha_v4(long_q, k, v, *formats, kv_splits="auto", **scale_modes),
        mha_v4(long_q, k, v, *formats, **scale_modes),
    )


@skipif(get_gfx() != "gfx950", reason="gfx950 hd256 MX causal")
@parametrize(
    "kwargs,error,match",
    [
        param({"kv_splits": 0}, ValueError, "positive int", id="zero"),
        param({"kv_splits": "many"}, ValueError, "positive int", id="string"),
        param(
            {"kv_splits": 9},
            ValueError,
            "at most 8 for key length 512",
            id="slice-under-a-tile",
        ),
        param(
            {"kv_splits": 2, "seqlens_k": torch.tensor([500], dtype=torch.int32)},
            NotImplementedError,
            "seqlens_k",
            id="seqlens-k",
        ),
        param(
            {"kv_splits": 2, "query_length": 768},
            NotImplementedError,
            "at least as many keys as queries: got 512 for 768",
            id="more-queries-than-keys",
        ),
        param(
            {"kv_splits": 2, "head_dim": 128},
            NotImplementedError,
            "per-tensor",
            id="hd128",
        ),
    ],
)
def test_mha_v4_mx_hd256_kv_splits_rejects_what_it_cannot_slice(kwargs, error, match):
    kwargs = dict(kwargs)
    head_dim = kwargs.pop("head_dim", 256)
    q = torch.randn(
        (1, kwargs.pop("query_length", 512), 2, head_dim),
        device="cuda",
        dtype=torch.bfloat16,
    )
    k = torch.randn((1, 512, 2, head_dim), device="cuda", dtype=torch.bfloat16)
    if "seqlens_k" in kwargs:
        kwargs["seqlens_k"] = kwargs["seqlens_k"].cuda()
    with expect_raises(error, match=match):
        mha_v4(q, k, k, *(AttentionFormat.MXFP4,) * 3, **kwargs)


@skipif(get_gfx() != "gfx950", reason="gfx950 MHA v4 validation")
def test_mha_v4_packed_kv_splits_without_a_slicing_row():
    """A dense FP8 hd128 launch does not slice its keys: a count raises and "auto", or the 0 a
    launch op passes on, runs the plain call."""
    torch.manual_seed(79)
    q, k, v = (
        torch.randn((1, 512, 2, 128), device="cuda").to(dtypes.fp8) for _ in range(3)
    )
    descale = torch.tensor([0.03], device="cuda")
    fp8 = native_fp8_format()
    args = (q, k, v, descale, descale, descale, fp8, fp8, fp8)
    args += tuple(scale_modes_for_formats(fp8, fp8, fp8))

    plain = mha_v4_packed(*args)
    for kv_splits in ("auto", 0):
        assert torch.equal(mha_v4_packed(*args, kv_splits=kv_splits), plain)
    with expect_raises(
        NotImplementedError, match="no dense MHA v4 row that slices its keys"
    ):
        mha_v4_packed(*args, kv_splits=2)


@skipif(get_gfx() != "gfx950", reason="gfx950 MHA v4 validation")
def test_mha_v4_kv_splits_folds_per_tensor_operands_with_a_causal_row():
    """Operands that fold key ranges into the batch keep doing so once they gain a causal row:
    only packed K/V slice a dense call on it."""
    torch.manual_seed(80)
    q, k, v = (
        torch.randn((1, 1024, 2, 256), device="cuda", dtype=torch.bfloat16)
        for _ in range(3)
    )
    formats = (AttentionFormat.BF16,) * 3
    lookup = mha_v4_module._mha_v4_dense_kv_tile

    def with_causal_rows(operands, head_dim, mask=0):
        return 64 if mask else lookup(operands, head_dim, mask)

    folded = mha_v4(q, k, v, *formats, kv_splits=2)
    with patched_attr(mha_v4_module, "_mha_v4_dense_kv_tile", with_causal_rows):
        assert torch.equal(mha_v4(q, k, v, *formats, kv_splits=2), folded)


@skipif(get_gfx() != "gfx950", reason="gfx950 hd256 MX causal")
@parametrize("recipe", ["mxfp4", "mxfp6", "mxfp8"])
def test_mha_v4_mx_hd256_kv_splits_compile_parity(recipe):
    torch._dynamo.reset()
    torch.manual_seed(73)
    q = torch.randn((1, 1024, 2, 256), device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    formats, scale_modes = _mx_recipe_args(recipe)
    kwargs = {"return_lse": True, **scale_modes}

    for kv_splits in (2, "auto"):
        eager = mha_v4(q, k, v, *formats, kv_splits=kv_splits, **kwargs)
        compiled = torch.compile(mha_v4, fullgraph=True)(
            q, k, v, *formats, kv_splits=kv_splits, **kwargs
        )
        torch.cuda.synchronize()

        assert torch.equal(eager[0], compiled[0])
        assert torch.equal(eager[1], compiled[1])


@skipif(get_gfx() != "gfx950", reason="gfx950 hd256 MX causal")
def test_mha_v4_launcher_refuses_dense_slices_it_cannot_merge():
    """Only a causal row slices its keys, into `out` and `lse` sized for the count."""
    q = torch.randn((2, 256, 4, 128), device="cuda", dtype=torch.bfloat16)
    sliced = torch.empty((4, 256, 4, 128), device="cuda", dtype=torch.bfloat16)
    lse = torch.empty((4, 4, 256), device="cuda", dtype=torch.float32)

    with expect_raises(
        RuntimeError, match="out must have shape \\[batch \\* kv_splits"
    ):
        _launch_bf16_dense(q, torch.empty_like(q), None, lse, 0, 2)
    with expect_raises(RuntimeError, match="no in-kernel KV split"):
        _launch_bf16_dense(q, sliced, None, lse, 0, 2)
    with expect_raises(RuntimeError, match="mask=1"):
        _launch_bf16_dense(q, sliced, None, lse, 1, 2)


@skipif(get_gfx() != "gfx950", reason="gfx950 hd256 MX causal")
def test_mha_v4_launcher_refuses_causal_blocks_past_int32():
    """The kernels compare the block as a signed int, so from 2^31 every border would be 0."""
    q = torch.randn((2, 256, 4, 128), device="cuda", dtype=torch.bfloat16)

    with expect_raises(RuntimeError, match="causal_block < 2\\^31"):
        _launch_bf16_dense(q, torch.empty_like(q), None, None, 2**31, 1)


@skipif(_llvm_objdump() is None, reason="llvm-objdump not available")
def test_mha_v4_dense_causal_rows_load_the_mask_and_slice_kernargs(arch="gfx950"):
    """The launcher hands a dense causal row its block size (0x1F0) and, when the row declares
    kv_range, a slice count (0x1E0) with a grid and outputs sized for it. An object that reads
    neither still answers plausibly: token-causal, and one slice's output per Q tile."""
    asm_dir = os.environ.get(
        "AITER_ASM_DIR", os.path.join(mha_v4_module.AITER_ROOT_DIR, "hsa")
    )
    root = os.path.join(asm_dir, arch, "fmha_v4_fwd")
    with open(os.path.join(root, "fmha_v4_fwd.csv"), encoding="utf-8") as manifest:
        rows = [
            line.strip().split(",")
            for line in manifest
            if line.strip() and not line.startswith("#")
        ]
    header, rows = rows[0], rows[1:]
    mask_at, mode_at = header.index("mask"), header.index("mode")
    range_at, co_at = header.index("kv_range"), header.index("co_name")

    causal = [row for row in rows if row[mask_at] == "1" and row[mode_at] == "0"]
    assert causal, f"no dense causal {arch} rows"
    silent = []
    for row in causal:
        listing = subprocess.run(
            [_llvm_objdump(), "-d", f"--mcpu={arch}", os.path.join(root, row[co_at])],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        listing = re.sub(r"//.*", "", listing)
        slots = ["0x1f0"] + (["0x1e0"] if row[range_at] == "1" else [])
        for slot in slots:
            if not re.search(rf"s_load_dword\s+s\d+, s\[0:1\], {slot}\b", listing):
                silent.append((row[co_at], slot))
    assert not silent, f"{arch} dense causal rows never load {silent}"


@skipif(get_gfx() != "gfx950", reason="gfx950 per-batch key lengths")
def test_mha_v4_seqlens_k_at_full_length_is_the_dense_result():
    """A null slot and a slot naming the whole key length must run the same code path."""
    torch.manual_seed(41)
    q = torch.randn((2, 512, 4, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    formats = (AttentionFormat.BF16, AttentionFormat.BF16, AttentionFormat.BF16)

    dense = mha_v4(q, k, v, *formats)
    full = mha_v4(
        q,
        k,
        v,
        *formats,
        seqlens_k=torch.full((2,), 512, device="cuda", dtype=torch.int32),
    )
    torch.cuda.synchronize()
    assert torch.equal(dense, full)


def _i8fp8_sparse_kv_tile():
    """The KV tile of the INT8/FP8 sparse row, which a mask for that recipe has to be cut to."""
    fp8 = native_fp8_format()
    formats = (AttentionFormat.INT8, AttentionFormat.INT8, fp8)
    return mha_v4_kv_tile(_recipe_operands(*formats), MHA_V4_SPARSE_MODE)


@skipif(get_gfx() != "gfx950", reason="gfx950 per-batch key lengths")
def test_mha_v4_key_lengths_gate_follows_the_live_gpu_not_gpu_archs():
    """GPU_ARCHS can name another build target, but the launcher dispatches on the live GPU."""
    formats = (AttentionFormat.BF16, AttentionFormat.BF16)
    with patched_attr(mha_v4_module, "get_gfx", lambda: "gfx942"):
        assert mha_v4_module._key_lengths_capable(*formats)
        torch._dynamo.reset()
        gate = torch.compile(
            lambda x: x + mha_v4_module._key_lengths_capable(*formats), fullgraph=True
        )
        assert gate(torch.zeros(1, device="cuda")).item() == 1


@skipif(get_gfx() != "gfx950", reason="dense key lengths are a gfx950 row")
def test_mha_v4_rejects_unusable_seqlens_k():
    """Off gfx950 the capability gate preempts these, so the dtype and shape messages
    are only reachable here. The sparse rejection below is covered arch-independently
    by test_mha_v4_sparse_rejects_per_batch_key_lengths."""
    q = torch.randn((2, 256, 4, 128), device="cuda", dtype=torch.bfloat16)
    formats = (AttentionFormat.BF16, AttentionFormat.BF16, AttentionFormat.BF16)

    with expect_raises(ValueError, match="int32"):
        mha_v4(
            q, q, q, *formats, seqlens_k=torch.ones(2, device="cuda", dtype=torch.int64)
        )
    with expect_raises(ValueError, match="one entry per batch"):
        mha_v4(
            q, q, q, *formats, seqlens_k=torch.ones(1, device="cuda", dtype=torch.int32)
        )
    with expect_raises(NotImplementedError, match="per-batch key lengths"):
        mha_v4(
            q,
            q,
            q,
            AttentionFormat.INT8,
            AttentionFormat.INT8,
            native_fp8_format(),
            block_mask=torch.ones(
                (2, 4, 1, 256 // _i8fp8_sparse_kv_tile()),
                device="cuda",
                dtype=torch.bool,
            ),
            seqlens_k=torch.ones(2, device="cuda", dtype=torch.int32),
        )


def _launch_bf16_dense(q, out, seqlens_k=None, lse=None, causal_block=0, kv_splits=1):
    """Drive the dense launcher directly, past the screening mha_v4_packed does first."""
    bf16 = int(AttentionFormat.BF16)
    torch.ops.aiter.mha_v4_fwd_launch(
        q,
        q,
        q,
        q,
        q,
        q,
        out,
        bf16,
        bf16,
        bf16,
        int(AttentionPack.DEFAULT),
        0,
        0,
        0,
        128**-0.5,
        seqlens_k,
        lse,
        causal_block,
        kv_splits,
    )


@skipif(get_gfx() != "gfx950", reason="gfx950 per-batch key lengths")
def test_mha_v4_launch_rejects_off_device_seqlens_k():
    """The launcher hands this pointer straight to the GPU, so it guards independently of Python."""
    q = torch.randn((2, 256, 4, 128), device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(q)

    with expect_raises(RuntimeError, match="same device as Q"):
        _launch_bf16_dense(q, out, seqlens_k=torch.full((2,), 256, dtype=torch.int32))


@skipif(get_gfx() != "gfx950", reason="gfx950 LSE")
def test_mha_v4_launch_rejects_off_device_lse():
    """mha_v4_packed takes an LSE buffer from the caller and never checks where it lives."""
    q = torch.randn((2, 256, 4, 128), device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(q)

    with expect_raises(RuntimeError, match="same device as Q"):
        _launch_bf16_dense(q, out, lse=torch.empty((2, 4, 256), dtype=torch.float32))


def check_key_lengths_capable_objects(arch="gfx950"):
    """Every dense row _KEY_LENGTHS_CAPABLE_QV claims must really read the per-batch length.

    The gate is keyed on (q_format, v_format) alone, so a pair that gains a second object -- a
    different head dim, say -- would inherit the claim without being rebuilt. Nothing numeric
    catches that: the kernel just attends over the full padded key length and returns the dense
    answer. Only the emitted object can refute it.
    """
    asm_dir = os.environ.get(
        "AITER_ASM_DIR", os.path.join(mha_v4_module.AITER_ROOT_DIR, "hsa")
    )
    root = os.path.join(asm_dir, arch, "fmha_v4_fwd")
    with open(os.path.join(root, "fmha_v4_fwd.csv"), encoding="utf-8") as manifest:
        rows = [
            line.strip().split(",")
            for line in manifest
            if line.strip() and not line.startswith("#")
        ]
    header, rows = rows[0], rows[1:]
    q_at, v_at = header.index("q_format"), header.index("v_format")
    mode_at, co_at = header.index("mode"), header.index("co_name")

    claimed = sorted(
        {
            row[co_at]
            for row in rows
            if row[mode_at] == "0"
            and (AttentionFormat(int(row[q_at])), AttentionFormat(int(row[v_at])))
            in mha_v4_module._KEY_LENGTHS_CAPABLE_QV
        }
    )
    assert claimed, f"no dense {arch} rows are claimed to take key lengths"

    silent = []
    for name in claimed:
        listing = subprocess.run(
            [_llvm_objdump(), "-d", f"--mcpu={arch}", os.path.join(root, name)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        # Match the load off the kernarg base, not a bare 0x1c0: the literal also shows up as an
        # ordinary VALU immediate, which let an object that never reads seqlens_k pass this.
        if not re.search(
            r"s_load_dword(?:x2)?\s+s\[\d+:\d+\], s\[0:1\], 0x1c0\b",
            re.sub(r"//.*", "", listing),
        ):
            silent.append(name)
    assert not silent, (
        f"{arch} rows claimed in _KEY_LENGTHS_CAPABLE_QV never load kernarg 0x1C0: {silent}; "
        "they would ignore seqlens_k and silently attend over the full padded key length"
    )
    aiter.logger.info(
        "key-length gate: all %d claimed %s rows load kernarg 0x1C0", len(claimed), arch
    )


@skipif(_llvm_objdump() is None, reason="llvm-objdump not available")
@parametrize("arch", ["gfx942", "gfx950"])
def test_mha_v4_key_lengths_capable_rows_load_the_seqlens_k_kernarg(arch):
    check_key_lengths_capable_objects(arch)


def check_lse_capable_objects(arch="gfx950"):
    """Every row whose manifest declares `lse` must really read the LSE kernarg.

    The launcher honours return_lse on the column alone, so a row that declares it without being
    rebuilt passes every output test -- O never reads LSE -- while the returned LSE is whatever
    the buffer held. Matched on the kernarg load rather than a bare literal, and calibrated
    against a pre-LSE object, which reads neither 0x40 nor 0x100.
    """
    asm_dir = os.environ.get(
        "AITER_ASM_DIR", os.path.join(mha_v4_module.AITER_ROOT_DIR, "hsa")
    )
    root = os.path.join(asm_dir, arch, "fmha_v4_fwd")
    with open(os.path.join(root, "fmha_v4_fwd.csv"), encoding="utf-8") as manifest:
        rows = [
            line.strip().split(",")
            for line in manifest
            if line.strip() and not line.startswith("#")
        ]
    header, rows = rows[0], rows[1:]
    lse_at, co_at = header.index("lse"), header.index("co_name")

    claimed = sorted({row[co_at] for row in rows if row[lse_at] == "1"})
    assert claimed, f"no {arch} rows declare lse"

    silent = []
    for name in claimed:
        listing = subprocess.run(
            [_llvm_objdump(), "-d", f"--mcpu={arch}", os.path.join(root, name)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        if not re.search(
            r"s_load_dword(?:x2)?\s+s\[?\d+(?::\d+)?\]?, s\[0:1\], 0x100\b",
            re.sub(r"//.*", "", listing),
        ):
            silent.append(name)
    assert not silent, (
        f"{arch} rows declaring lse never load the LSE kernarg: {silent}; "
        "they would return whatever the LSE buffer already held"
    )
    aiter.logger.info(
        "LSE gate: all %d claimed %s rows load the LSE kernarg", len(claimed), arch
    )


@skipif(get_gfx() not in ("gfx942", "gfx950"), reason="gfx942/gfx950 MHA v4 validation")
@parametrize("arch", ["gfx942", "gfx950"])
def test_mha_v4_lse_capable_rows_load_the_lse_kernarg(arch):
    check_lse_capable_objects(arch)


@skipif(get_gfx() != "gfx950", reason="gfx950 MHA v4 validation")
@parametrize("arch", ["gfx950"])
def test_mha_v4_pair_split_rows_load_the_cu_budget_kernarg(arch):
    """A row declaring pair_split gets a grid of kv_splits + 1 work-groups per causal pair, and
    the kernel picks that layout against cu_budget (0x1EC). An object that hard-codes its CU
    count instead would disagree with the grid on any other count."""
    asm_dir = os.environ.get(
        "AITER_ASM_DIR", os.path.join(mha_v4_module.AITER_ROOT_DIR, "hsa")
    )
    root = os.path.join(asm_dir, arch, "fmha_v4_fwd")
    with open(os.path.join(root, "fmha_v4_fwd.csv"), encoding="utf-8") as manifest:
        rows = [
            line.strip().split(",")
            for line in manifest
            if line.strip() and not line.startswith("#")
        ]
    header, rows = rows[0], rows[1:]
    pair_at, co_at = header.index("pair_split"), header.index("co_name")

    claimed = sorted({row[co_at] for row in rows if row[pair_at] == "1"})
    assert claimed, f"no {arch} rows declare pair_split"

    silent = []
    for name in claimed:
        listing = subprocess.run(
            [_llvm_objdump(), "-d", f"--mcpu={arch}", os.path.join(root, name)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        if not re.search(
            r"s_load_dword\s+s\d+, s\[0:1\], 0x1ec\b", re.sub(r"//.*", "", listing)
        ):
            silent.append(name)
    assert (
        not silent
    ), f"{arch} rows declaring pair_split never load cu_budget: {silent}"


if __name__ == "__main__":
    main()
    # CI runs this file as a script, so the checks only execute if main() invokes them.
    if _CHECKS.run(globals()):
        raise SystemExit(1)
