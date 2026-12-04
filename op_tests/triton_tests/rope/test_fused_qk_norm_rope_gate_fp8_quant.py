# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

import aiter
from aiter import flash_attn_varlen_func
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops import mha as mha_module
from aiter.ops.triton.rope import (
    fused_qk_norm_rope_gate_fp8_quant as fp8_quant_module,
)
from aiter.ops.triton.rope.fused_qk_norm_rope_gate_fp8_quant import (
    FP8_DTYPE,
    FP8_MAX,
    fused_qk_norm_rope_gate_fp8_quant,
)

NUM_QUERY_HEADS = 8
NUM_KV_HEADS = 1
HEAD_DIM = 256
ROTARY_DIM = 64
EPS = 1.0e-6
requires_gfx950 = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() != "gfx950",
    reason="requires gfx950",
)


def _make_cos_sin_cache(tokens: int, device: torch.device) -> torch.Tensor:
    half = ROTARY_DIM // 2
    angles = torch.arange(tokens, dtype=torch.float32, device=device)[
        :, None
    ] * torch.exp(
        -torch.arange(half, dtype=torch.float32, device=device)[None, :]
        * (torch.log(torch.tensor(10000.0, dtype=torch.float32, device=device)) / half)
    )
    return torch.cat((angles.cos(), angles.sin()), dim=-1).to(torch.bfloat16)


def _reference_qk_gate(
    q_gate: torch.Tensor,
    key: torch.Tensor,
    query_norm_weight: torch.Tensor,
    key_norm_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    num_query_heads: int = NUM_QUERY_HEADS,
    num_kv_heads: int = NUM_KV_HEADS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens = q_gate.shape[0]
    q_gate_view = q_gate.view(tokens, num_query_heads, 2 * HEAD_DIM)
    query = q_gate_view[..., :HEAD_DIM]
    gate = q_gate_view[..., HEAD_DIM:]
    key_view = key.view(tokens, num_kv_heads, HEAD_DIM)

    def normalize(values: torch.Tensor, raw_weight: torch.Tensor) -> torch.Tensor:
        inv_rms = torch.rsqrt(values.float().square().mean(dim=-1, keepdim=True) + EPS)
        return (values.float() * inv_rms * (raw_weight.float() + 1.0)).to(values.dtype)

    query = normalize(query, query_norm_weight)
    key_view = normalize(key_view, key_norm_weight)
    half = ROTARY_DIM // 2
    cos = cos_sin_cache[positions, :half].float()
    sin = cos_sin_cache[positions, half:].float()

    def apply_rope(values: torch.Tensor) -> torch.Tensor:
        first = values[..., :half].float()
        second = values[..., half:ROTARY_DIM].float()
        rotated_first = (first * cos[:, None] - second * sin[:, None]).to(values.dtype)
        rotated_second = (second * cos[:, None] + first * sin[:, None]).to(values.dtype)
        return torch.cat(
            (
                rotated_first,
                rotated_second,
                values[..., ROTARY_DIM:],
            ),
            dim=-1,
        )

    return (
        apply_rope(query).reshape(tokens, -1),
        apply_rope(key_view).reshape(tokens, -1),
        gate.reshape(tokens, -1),
    )


def _expected_descales(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cu_seqlens: torch.Tensor,
    quant_sequence_start: int,
    num_query_heads: int = NUM_QUERY_HEADS,
    num_kv_heads: int = NUM_KV_HEADS,
    token_lo: int = 0,
    token_hi: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    query = query.view(-1, num_query_heads, HEAD_DIM).float()
    key = key.view(-1, num_kv_heads, HEAD_DIM).float()
    value = value.view(-1, num_kv_heads, HEAD_DIM).float()
    num_sequences = cu_seqlens.numel() - 1
    gqa_ratio = num_query_heads // num_kv_heads
    output = [
        torch.empty(
            (num_sequences, num_kv_heads),
            dtype=torch.float32,
            device=query.device,
        )
        for _ in range(3)
    ]
    for sequence in range(quant_sequence_start, num_sequences):
        start = max(int(cu_seqlens[sequence].item()), token_lo)
        end = int(cu_seqlens[sequence + 1].item())
        if token_hi is not None:
            end = min(end, token_hi)
        if start >= end:
            for item in output:
                item[sequence].fill_(1.0e-12)
            continue
        for kv_head in range(num_kv_heads):
            q_head_start = kv_head * gqa_ratio
            q_head_end = q_head_start + gqa_ratio
            output[0][sequence, kv_head] = (
                query[start:end, q_head_start:q_head_end].abs().amax() / FP8_MAX
            ).clamp_min(1.0e-12)
            output[1][sequence, kv_head] = (
                key[start:end, kv_head].abs().amax() / FP8_MAX
            ).clamp_min(1.0e-12)
            output[2][sequence, kv_head] = (
                value[start:end, kv_head].abs().amax() / FP8_MAX
            ).clamp_min(1.0e-12)
    return output[0], output[1], output[2]


def _make_inputs(
    lengths: list[int],
    num_query_heads: int = NUM_QUERY_HEADS,
    num_kv_heads: int = NUM_KV_HEADS,
):
    device = torch.device("cuda")
    total_tokens = sum(lengths)
    torch.manual_seed(1234 + total_tokens)
    q_gate = torch.randn(
        total_tokens,
        num_query_heads * 2 * HEAD_DIM,
        dtype=torch.bfloat16,
        device=device,
    )
    key = torch.randn(
        total_tokens,
        num_kv_heads * HEAD_DIM,
        dtype=torch.bfloat16,
        device=device,
    )
    value = torch.randn_like(key)
    query_norm_weight = torch.linspace(
        -0.125,
        0.125,
        HEAD_DIM,
        dtype=torch.bfloat16,
        device=device,
    )
    key_norm_weight = torch.linspace(
        0.125,
        -0.125,
        HEAD_DIM,
        dtype=torch.bfloat16,
        device=device,
    )
    positions = torch.arange(total_tokens, dtype=torch.int64, device=device)
    cos_sin_cache = _make_cos_sin_cache(total_tokens, device)
    cu_seqlens = torch.tensor(
        [0, *torch.tensor(lengths, device=device).cumsum(0).tolist()],
        dtype=torch.int32,
        device=device,
    )
    return (
        q_gate,
        key,
        value,
        query_norm_weight,
        key_norm_weight,
        cos_sin_cache,
        positions,
        cu_seqlens,
    )


@pytest.mark.parametrize("num_kv_heads", [2, 4])
@requires_gfx950
def test_fused_qk_norm_rope_gate_fp8_quant_multiple_kv_heads(num_kv_heads):
    num_query_heads = NUM_QUERY_HEADS
    lengths = [5, 17, 108]
    inputs = _make_inputs(
        lengths,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
    )
    q_gate, key, value, q_weight, k_weight, cache, positions, cu_seqlens = inputs
    output = fused_qk_norm_rope_gate_fp8_quant(
        *inputs,
        num_actual_tokens=sum(lengths),
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        head_dim=HEAD_DIM,
        rotary_dim=ROTARY_DIM,
        eps=EPS,
    )
    torch.cuda.synchronize()

    ref_query, ref_key, ref_gate = _reference_qk_gate(
        q_gate,
        key,
        q_weight,
        k_weight,
        cache,
        positions,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
    )
    torch.testing.assert_close(output.query, ref_query, rtol=1.0e-2, atol=1.0e-2)
    torch.testing.assert_close(output.key, ref_key, rtol=1.0e-2, atol=1.0e-2)
    torch.testing.assert_close(output.gate, ref_gate, rtol=0, atol=0)

    expected_descales = _expected_descales(
        output.query,
        output.key,
        value,
        cu_seqlens,
        quant_sequence_start=0,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
    )
    for actual, expected in zip(
        (
            output.query_descale,
            output.key_descale,
            output.value_descale,
        ),
        expected_descales,
    ):
        torch.testing.assert_close(
            actual[: len(lengths)],
            expected,
            rtol=2.0e-6,
            atol=1.0e-8,
        )

    query = output.query.view(-1, num_query_heads, HEAD_DIM).float()
    output_key = output.key.view(-1, num_kv_heads, HEAD_DIM).float()
    output_value = value.view(-1, num_kv_heads, HEAD_DIM).float()
    gqa_ratio = num_query_heads // num_kv_heads
    for sequence in range(len(lengths)):
        start = int(cu_seqlens[sequence].item())
        end = int(cu_seqlens[sequence + 1].item())
        for kv_head in range(num_kv_heads):
            q_head_start = kv_head * gqa_ratio
            q_head_end = q_head_start + gqa_ratio
            reconstructed_query = (
                output.query_fp8[start:end, q_head_start:q_head_end].float()
                * output.query_descale[sequence, kv_head]
            )
            reconstructed_key = (
                output.key_fp8[start:end, kv_head].float()
                * output.key_descale[sequence, kv_head]
            )
            reconstructed_value = (
                output.value_fp8[start:end, kv_head].float()
                * output.value_descale[sequence, kv_head]
            )
            references = (
                query[start:end, q_head_start:q_head_end],
                output_key[start:end, kv_head],
                output_value[start:end, kv_head],
            )
            reconstructed = (
                reconstructed_query,
                reconstructed_key,
                reconstructed_value,
            )
            for actual, expected in zip(reconstructed, references):
                relative_error = (
                    actual - expected
                ).abs().amax() / expected.abs().amax()
                assert relative_error < 0.04
                assert torch.isfinite(actual).all()


@pytest.mark.parametrize("lengths", [[128], [5, 17, 108], [8193]])
@pytest.mark.parametrize("preallocate_outputs", [False, True])
@requires_gfx950
def test_fused_qk_norm_rope_gate_fp8_quant(lengths, preallocate_outputs):
    inputs = _make_inputs(lengths)
    q_gate, key, value, q_weight, k_weight, cache, positions, cu_seqlens = inputs
    output_kwargs = {}
    expected_outputs = None
    if preallocate_outputs:
        total_tokens = sum(lengths)
        expected_outputs = (
            torch.empty(
                total_tokens,
                NUM_QUERY_HEADS * HEAD_DIM,
                dtype=q_gate.dtype,
                device=q_gate.device,
            ),
            torch.empty_like(key),
            torch.empty(
                total_tokens,
                NUM_QUERY_HEADS * HEAD_DIM,
                dtype=q_gate.dtype,
                device=q_gate.device,
            ),
            torch.empty(
                total_tokens,
                NUM_QUERY_HEADS,
                HEAD_DIM,
                dtype=aiter.dtypes.fp8,
                device=q_gate.device,
            ),
            torch.empty(
                total_tokens,
                NUM_KV_HEADS,
                HEAD_DIM,
                dtype=aiter.dtypes.fp8,
                device=q_gate.device,
            ),
            torch.empty(
                total_tokens,
                NUM_KV_HEADS,
                HEAD_DIM,
                dtype=aiter.dtypes.fp8,
                device=q_gate.device,
            ),
            torch.empty(
                256,
                NUM_KV_HEADS,
                dtype=torch.float32,
                device=q_gate.device,
            ),
            torch.empty(
                256,
                NUM_KV_HEADS,
                dtype=torch.float32,
                device=q_gate.device,
            ),
            torch.empty(
                256,
                NUM_KV_HEADS,
                dtype=torch.float32,
                device=q_gate.device,
            ),
        )
        output_kwargs = {
            "query_out": expected_outputs[0],
            "key_out": expected_outputs[1],
            "gate_out": expected_outputs[2],
            "query_fp8_out": expected_outputs[3],
            "key_fp8_out": expected_outputs[4],
            "value_fp8_out": expected_outputs[5],
            "query_descale_out": expected_outputs[6],
            "key_descale_out": expected_outputs[7],
            "value_descale_out": expected_outputs[8],
        }
    output = fused_qk_norm_rope_gate_fp8_quant(
        *inputs,
        num_actual_tokens=sum(lengths),
        num_query_heads=NUM_QUERY_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        rotary_dim=ROTARY_DIM,
        eps=EPS,
        **output_kwargs,
    )
    torch.cuda.synchronize()
    if expected_outputs is not None:
        for actual, expected in zip(output, expected_outputs):
            assert actual is expected

    ref_query, ref_key, ref_gate = _reference_qk_gate(
        q_gate,
        key,
        q_weight,
        k_weight,
        cache,
        positions,
    )
    torch.testing.assert_close(output.query, ref_query, rtol=1.0e-2, atol=1.0e-2)
    torch.testing.assert_close(output.key, ref_key, rtol=1.0e-2, atol=1.0e-2)
    torch.testing.assert_close(output.gate, ref_gate, rtol=0, atol=0)

    expected_descales = _expected_descales(
        output.query,
        output.key,
        value,
        cu_seqlens,
        quant_sequence_start=0,
    )
    actual_descales = (
        output.query_descale,
        output.key_descale,
        output.value_descale,
    )
    for actual, expected in zip(actual_descales, expected_descales):
        torch.testing.assert_close(
            actual[: len(lengths)],
            expected,
            rtol=2.0e-6,
            atol=1.0e-8,
        )

    references = (
        output.query.view(-1, NUM_QUERY_HEADS, HEAD_DIM).float(),
        output.key.view(-1, NUM_KV_HEADS, HEAD_DIM).float(),
        value.view(-1, NUM_KV_HEADS, HEAD_DIM).float(),
    )
    quantized = (output.query_fp8, output.key_fp8, output.value_fp8)
    for sequence in range(len(lengths)):
        start = int(cu_seqlens[sequence].item())
        end = int(cu_seqlens[sequence + 1].item())
        for reference, fp8, descale in zip(references, quantized, actual_descales):
            reconstructed = fp8[start:end].float() * descale[sequence, 0]
            relative_error = (
                reconstructed - reference[start:end]
            ).abs().amax() / reference[start:end].abs().amax()
            assert relative_error < 0.04
            assert torch.isfinite(reconstructed).all()


@requires_gfx950
def test_fused_qk_norm_rope_gate_fp8_quant_mixed_decode_extend_suffix():
    lengths = [1, 1, 1, 16]
    inputs = _make_inputs(lengths)
    q_gate, key, value, q_weight, k_weight, cache, positions, cu_seqlens = inputs
    output = fused_qk_norm_rope_gate_fp8_quant(
        *inputs,
        num_actual_tokens=sum(lengths),
        quant_token_start=3,
        quant_sequence_start=3,
        num_query_heads=NUM_QUERY_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        rotary_dim=ROTARY_DIM,
        eps=EPS,
    )
    torch.cuda.synchronize()

    ref_query, ref_key, ref_gate = _reference_qk_gate(
        q_gate,
        key,
        q_weight,
        k_weight,
        cache,
        positions,
    )
    torch.testing.assert_close(output.query, ref_query, rtol=0, atol=0)
    torch.testing.assert_close(output.key, ref_key, rtol=0, atol=0)
    torch.testing.assert_close(output.gate, ref_gate, rtol=0, atol=0)

    expected_descales = _expected_descales(
        output.query,
        output.key,
        value,
        cu_seqlens,
        quant_sequence_start=3,
    )
    for actual, expected in zip(
        (
            output.query_descale,
            output.key_descale,
            output.value_descale,
        ),
        expected_descales,
    ):
        torch.testing.assert_close(
            actual[3:4],
            expected[3:4],
            rtol=2.0e-6,
            atol=1.0e-8,
        )

    references = (
        output.query.view(-1, NUM_QUERY_HEADS, HEAD_DIM).float(),
        output.key.view(-1, NUM_KV_HEADS, HEAD_DIM).float(),
        value.view(-1, NUM_KV_HEADS, HEAD_DIM).float(),
    )
    quantized = (output.query_fp8, output.key_fp8, output.value_fp8)
    descales = (
        output.query_descale,
        output.key_descale,
        output.value_descale,
    )
    for reference, fp8, descale in zip(references, quantized, descales):
        reconstructed = fp8[3:].float() * descale[3, 0]
        relative_error = (reconstructed - reference[3:]).abs().amax() / reference[
            3:
        ].abs().amax()
        assert relative_error < 0.04


@pytest.mark.parametrize(
    "lengths, num_decode",
    [
        ([1, 1, 1, 16, 37, 5], 3),
        ([1, 1, 1, 1, 7, 64, 3, 129], 4),
        ([1, 1, 1, 1, 1, 2, 9, 33, 1, 70, 4, 17, 256], 5),
    ],
)
@pytest.mark.parametrize("num_kv_heads", [1, 4])
@requires_gfx950
def test_fused_qk_norm_rope_gate_fp8_quant_decode_prefix_multiple_suffix_sequences(
    lengths, num_decode, num_kv_heads
):
    """Decode prefix followed by several quantized sequences.

    With more than one quantized sequence and ``quant_sequence_start != 0`` the
    offset kernels search ``cu_seqlens`` for each token's sequence. V is scaled
    by a different power of two per sequence, so a token attributed to the
    wrong sequence is quantized against a descale 2x or more off. Comparing
    the FP8 codes, not only the dequantized values, catches both directions.
    """
    num_query_heads = NUM_QUERY_HEADS
    inputs = _make_inputs(
        lengths,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
    )
    q_gate, key, value, q_weight, k_weight, cache, positions, cu_seqlens = inputs
    sequence_scales = torch.tensor(
        [2.0 ** (sequence % 5 - 2) for sequence in range(len(lengths))],
        dtype=torch.float32,
        device=value.device,
    )
    token_scales = torch.repeat_interleave(
        sequence_scales,
        torch.tensor(lengths, device=value.device),
    )
    value = (value.float() * token_scales[:, None]).to(value.dtype)
    inputs = (q_gate, key, value, q_weight, k_weight, cache, positions, cu_seqlens)
    quant_token_start = sum(lengths[:num_decode])
    output = fused_qk_norm_rope_gate_fp8_quant(
        *inputs,
        num_actual_tokens=sum(lengths),
        quant_token_start=quant_token_start,
        quant_sequence_start=num_decode,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        head_dim=HEAD_DIM,
        rotary_dim=ROTARY_DIM,
        eps=EPS,
    )
    torch.cuda.synchronize()

    ref_query, ref_key, ref_gate = _reference_qk_gate(
        q_gate,
        key,
        q_weight,
        k_weight,
        cache,
        positions,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
    )
    torch.testing.assert_close(output.query, ref_query, rtol=1.0e-2, atol=1.0e-2)
    torch.testing.assert_close(output.key, ref_key, rtol=1.0e-2, atol=1.0e-2)
    torch.testing.assert_close(output.gate, ref_gate, rtol=0, atol=0)

    expected_descales = _expected_descales(
        output.query,
        output.key,
        value,
        cu_seqlens,
        quant_sequence_start=num_decode,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
    )
    actual_descales = (
        output.query_descale,
        output.key_descale,
        output.value_descale,
    )
    for actual, expected in zip(actual_descales, expected_descales):
        torch.testing.assert_close(
            actual[num_decode : len(lengths)],
            expected[num_decode:],
            rtol=2.0e-6,
            atol=1.0e-8,
        )

    query = output.query.view(-1, num_query_heads, HEAD_DIM).float()
    output_key = output.key.view(-1, num_kv_heads, HEAD_DIM).float()
    output_value = value.view(-1, num_kv_heads, HEAD_DIM).float()
    gqa_ratio = num_query_heads // num_kv_heads
    for sequence in range(num_decode, len(lengths)):
        start = int(cu_seqlens[sequence].item())
        end = int(cu_seqlens[sequence + 1].item())
        for kv_head in range(num_kv_heads):
            q_head_start = kv_head * gqa_ratio
            q_head_end = q_head_start + gqa_ratio
            codes = (
                output.query_fp8[start:end, q_head_start:q_head_end].float(),
                output.key_fp8[start:end, kv_head].float(),
                output.value_fp8[start:end, kv_head].float(),
            )
            references = (
                query[start:end, q_head_start:q_head_end],
                output_key[start:end, kv_head],
                output_value[start:end, kv_head],
            )
            for code, reference, descale, expected_descale in zip(
                codes, references, actual_descales, expected_descales
            ):
                expected_code = (
                    (reference / expected_descale[sequence, kv_head])
                    .to(FP8_DTYPE)
                    .float()
                )
                torch.testing.assert_close(
                    code, expected_code, rtol=0.125, atol=2.0**-6
                )
                actual = code * descale[sequence, kv_head]
                relative_error = (
                    actual - reference
                ).abs().amax() / reference.abs().amax()
                assert relative_error < 0.04
                assert torch.isfinite(actual).all()


def test_fused_qk_norm_rope_gate_fp8_quant_rejects_cpu_inputs():
    # Pin CPU explicitly so the test does not depend on the process default
    # device. The device check is first; CUDA tensors would pass it and fail
    # a later check instead.
    cpu = torch.device("cpu")
    q_gate = torch.empty(
        1, NUM_QUERY_HEADS * 2 * HEAD_DIM, dtype=torch.float32, device=cpu
    )
    key = torch.empty(1, NUM_KV_HEADS * HEAD_DIM, dtype=torch.float32, device=cpu)
    with pytest.raises(ValueError, match="requires a CUDA/HIP device"):
        fused_qk_norm_rope_gate_fp8_quant(
            q_gate,
            key,
            key,
            torch.empty(HEAD_DIM, dtype=torch.float32, device=cpu),
            torch.empty(HEAD_DIM, dtype=torch.float32, device=cpu),
            torch.empty(1, ROTARY_DIM, dtype=torch.float32, device=cpu),
            torch.zeros(1, dtype=torch.int64, device=cpu),
            torch.tensor([0, 1], dtype=torch.int32, device=cpu),
            num_actual_tokens=1,
            num_query_heads=NUM_QUERY_HEADS,
            num_kv_heads=NUM_KV_HEADS,
            head_dim=HEAD_DIM,
            rotary_dim=ROTARY_DIM,
        )


def test_fused_qk_norm_rope_gate_fp8_quant_rejects_non_gfx950(monkeypatch):
    monkeypatch.setattr(fp8_quant_module, "get_gfx_runtime", lambda: "gfx942")
    with pytest.raises(RuntimeError, match="supported only on gfx950"):
        fp8_quant_module._validate_gfx950_fp8()


def test_fused_qk_norm_rope_gate_fp8_quant_rejects_non_fn_fp8(monkeypatch):
    monkeypatch.setattr(fp8_quant_module, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(aiter.dtypes, "fp8", torch.float8_e4m3fnuz)
    with pytest.raises(RuntimeError, match="requires float8_e4m3fn"):
        fp8_quant_module._validate_gfx950_fp8()


def test_fused_qk_norm_rope_gate_fp8_quant_output_dtype():
    assert FP8_DTYPE == torch.float8_e4m3fn


@requires_gfx950
def test_fused_qk_norm_rope_gate_fp8_quant_rejects_fp16_inputs():
    inputs = _make_inputs([8])
    inputs = tuple(
        tensor.to(torch.float16) if tensor.dtype == torch.bfloat16 else tensor
        for tensor in inputs
    )
    with pytest.raises(ValueError, match="q_gate must use bfloat16"):
        fused_qk_norm_rope_gate_fp8_quant(
            *inputs,
            num_actual_tokens=inputs[0].shape[0],
            num_query_heads=NUM_QUERY_HEADS,
            num_kv_heads=NUM_KV_HEADS,
            head_dim=HEAD_DIM,
            rotary_dim=ROTARY_DIM,
            eps=EPS,
        )


@requires_gfx950
def test_fused_qk_norm_rope_gate_fp8_quant_rejects_noncontiguous_inner_dim():
    inputs = list(_make_inputs([8]))
    q_gate = torch.randn(
        inputs[0].shape[0],
        inputs[0].shape[1] * 2,
        dtype=torch.bfloat16,
        device="cuda",
    )[:, ::2]
    assert q_gate.stride(-1) != 1
    inputs[0] = q_gate
    with pytest.raises(ValueError, match="contiguous innermost dimension"):
        fused_qk_norm_rope_gate_fp8_quant(
            *inputs,
            num_actual_tokens=q_gate.shape[0],
            num_query_heads=NUM_QUERY_HEADS,
            num_kv_heads=NUM_KV_HEADS,
            head_dim=HEAD_DIM,
            rotary_dim=ROTARY_DIM,
            eps=EPS,
        )


@requires_gfx950
def test_fused_qk_norm_rope_gate_fp8_quant_masks_misaligned_suffix():
    """A suffix that starts inside its sequence must not read the prefix.

    lengths [1, 1, 1, 16] with quant_token_start=4 and quant_sequence_start=3
    puts the boundary one token after cu_seqlens[3]. V amax is uninitialized
    for that prefix token, so the sequence scale has to be computed from
    tokens [4, 19) only.
    """
    lengths = [1, 1, 1, 16]
    inputs = _make_inputs(lengths)
    _, _, value, _, _, _, _, cu_seqlens = inputs
    output = fused_qk_norm_rope_gate_fp8_quant(
        *inputs,
        num_actual_tokens=sum(lengths),
        quant_token_start=4,
        quant_sequence_start=3,
        num_query_heads=NUM_QUERY_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        rotary_dim=ROTARY_DIM,
        eps=EPS,
    )
    torch.cuda.synchronize()
    expected_descales = _expected_descales(
        output.query,
        output.key,
        value,
        cu_seqlens,
        quant_sequence_start=3,
        token_lo=4,
    )
    actual_descales = (
        output.query_descale,
        output.key_descale,
        output.value_descale,
    )
    for actual, expected in zip(actual_descales, expected_descales):
        torch.testing.assert_close(
            actual[3:4],
            expected[3:4],
            rtol=2.0e-6,
            atol=1.0e-8,
        )
    references = (
        output.query.view(-1, NUM_QUERY_HEADS, HEAD_DIM).float(),
        output.key.view(-1, NUM_KV_HEADS, HEAD_DIM).float(),
        value.view(-1, NUM_KV_HEADS, HEAD_DIM).float(),
    )
    quantized = (output.query_fp8, output.key_fp8, output.value_fp8)
    for reference, fp8, descale in zip(references, quantized, actual_descales):
        reconstructed = fp8[4:].float() * descale[3, 0]
        relative_error = (reconstructed - reference[4:]).abs().amax() / reference[
            4:
        ].abs().amax()
        assert relative_error < 0.04
        assert torch.isfinite(reconstructed).all()


@requires_gfx950
def test_fused_qk_norm_rope_gate_fp8_quant_bounds_padded_tokens():
    """cu_seqlens[-1] past num_actual_tokens must not enter the scales.

    Two sequences of 8 with num_actual_tokens=12 leaves V amax uninitialized
    for tokens 12-15. Sequence 1's scale is tokens [8, 12) only.
    """
    inputs = _make_inputs([8, 8])
    _, _, value, _, _, _, _, cu_seqlens = inputs
    output = fused_qk_norm_rope_gate_fp8_quant(
        *inputs,
        num_actual_tokens=12,
        num_query_heads=NUM_QUERY_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        rotary_dim=ROTARY_DIM,
        eps=EPS,
    )
    torch.cuda.synchronize()
    expected_descales = _expected_descales(
        output.query,
        output.key,
        value,
        cu_seqlens,
        quant_sequence_start=0,
        token_hi=12,
    )
    actual_descales = (
        output.query_descale,
        output.key_descale,
        output.value_descale,
    )
    for actual, expected in zip(actual_descales, expected_descales):
        torch.testing.assert_close(
            actual[:2],
            expected,
            rtol=2.0e-6,
            atol=1.0e-8,
        )
    references = (
        output.query.view(-1, NUM_QUERY_HEADS, HEAD_DIM).float(),
        output.key.view(-1, NUM_KV_HEADS, HEAD_DIM).float(),
        value.view(-1, NUM_KV_HEADS, HEAD_DIM).float(),
    )
    quantized = (output.query_fp8, output.key_fp8, output.value_fp8)
    spans = ((0, 0, 8), (1, 8, 12))
    for sequence, start, end in spans:
        for reference, fp8, descale in zip(references, quantized, actual_descales):
            reconstructed = fp8[start:end].float() * descale[sequence, 0]
            relative_error = (
                reconstructed - reference[start:end]
            ).abs().amax() / reference[start:end].abs().amax()
            assert relative_error < 0.04
            assert torch.isfinite(reconstructed).all()


def test_flash_attn_varlen_rejects_descales_without_ck(monkeypatch):
    monkeypatch.setattr(mha_module, "ENABLE_CK", False)
    q = torch.empty((1, 1, HEAD_DIM), dtype=FP8_DTYPE, device="cuda")
    descale = torch.ones((1, 1), dtype=torch.float32, device="cuda")
    cu_seqlens = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    with pytest.raises(RuntimeError, match="requires ENABLE_CK=1"):
        mha_module.flash_attn_varlen_func(
            q,
            q,
            q,
            cu_seqlens,
            cu_seqlens,
            1,
            1,
            q_descale=descale,
            k_descale=descale,
            v_descale=descale,
        )


def test_flash_attn_varlen_rejects_partial_descales():
    q = torch.empty((1, 1, HEAD_DIM), dtype=FP8_DTYPE, device="cuda")
    descale = torch.ones((1, 1), dtype=torch.float32, device="cuda")
    cu_seqlens = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    with pytest.raises(
        ValueError, match="requires q_descale, k_descale, and v_descale"
    ):
        mha_module.flash_attn_varlen_func(
            q,
            q,
            q,
            cu_seqlens,
            cu_seqlens,
            1,
            1,
            q_descale=descale,
        )


@requires_gfx950
def test_fused_qk_norm_rope_gate_fp8_quant_fmha_abi():
    lengths = [128]
    inputs = _make_inputs(lengths)
    output = fused_qk_norm_rope_gate_fp8_quant(
        *inputs,
        num_actual_tokens=128,
        num_query_heads=NUM_QUERY_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        rotary_dim=ROTARY_DIM,
        eps=EPS,
    )
    cu_seqlens = inputs[-1]
    attention_kwargs = {
        "cu_seqlens_q": cu_seqlens,
        "cu_seqlens_k": cu_seqlens,
        "max_seqlen_q": 128,
        "max_seqlen_k": 128,
        "min_seqlen_q": 1,
        "dropout_p": 0.0,
        "softmax_scale": HEAD_DIM**-0.5,
        "causal": True,
        "window_size": (-1, -1),
    }
    reference = flash_attn_varlen_func(
        output.query.view(128, NUM_QUERY_HEADS, HEAD_DIM),
        output.key.view(128, NUM_KV_HEADS, HEAD_DIM),
        inputs[2].view(128, NUM_KV_HEADS, HEAD_DIM),
        **attention_kwargs,
    )
    actual = flash_attn_varlen_func(
        output.query_fp8,
        output.key_fp8,
        output.value_fp8,
        q_descale=output.query_descale[:1],
        k_descale=output.key_descale[:1],
        v_descale=output.value_descale[:1],
        **attention_kwargs,
    )
    torch.cuda.synchronize()

    relative_error = (
        actual.float() - reference.float()
    ).abs().amax() / reference.float().abs().amax()
    assert relative_error < 0.08
    assert torch.isfinite(actual).all()
