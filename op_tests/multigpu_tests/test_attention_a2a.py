# SPDX-License-Identifier: MIT
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Multi-rank correctness and timing for attention intranode A2A transport.

One row per (world_size, recipe, sequence, heads). Every row checks the transport
against a torch/packer reference and then times the exchange with run_perftest.

Arguments:
  default  one world size, the largest of 2/4/8 that fits (8 on gfx9 with 8 GPUs),
           heads 40 (what Wan2.2 deploys), the first sequence only (1184), every
           recipe once, --inbox-memory auto: one process group (what CI runs).
  --full   world sizes 2, 4 and 8 (those that fit) with heads 8 and 40, every
           sequence (the FP6-P / tile-tail recipes at each modulus), the API and
           failure checks (_run_rank's extras) and the oversubscribed grid; then,
           with --inbox-memory auto, a second pass that forces the fine-grained
           IPC buffers "auto" picks on PCIe hosts (first sequence and head count
           only, 1184 / 8 by default), so an xGMI host covers that path too. One
           process group per world size and pass.
  -w, --heads, -s, --inbox-memory given explicitly override the above.
  Example: python3 op_tests/multigpu_tests/test_attention_a2a.py -w 4 --heads 8 40
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import gc
import itertools
import math
import os
import socket
from multiprocessing import freeze_support, get_context
from types import SimpleNamespace
from typing import NamedTuple
from unittest import mock

import pandas as pd
import torch
import torch.distributed as dist

import aiter
from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.flydsl.comm_collectives_host_shared import INBOX_MEMORY_MODES
from aiter.ops.mha_v4 import AttentionPack
from aiter.test_common import (
    add_multigpu_args,
    benchmark,
    checkAllclose,
    resolve_multigpu_args,
    run_perftest,
)
from aiter.utility.fp4_utils import _f32_to_floatx_unpacked, e8m0_to_f32

SUPPORTED_GFX = ["gfx942", "gfx950"]


class _PackedCase(NamedTuple):
    name: str
    qk_codec: str
    v_codec: str
    v_pack: AttentionPack = AttentionPack.DEFAULT
    valid_trim: int = 0
    force_sw_fp6: bool = False
    row_scaled: bool = False


_NATIVE_CASES = (
    ("int8", "int8"),
    ("e4m3-mxfp4", ("e4m3", "mxfp4")),
    ("mxfp4-e4m3", ("mxfp4", "e4m3")),
    ("mxfp6-mxfp4", ("mxfp6", "mxfp4")),
    ("mxfp6-mxfp6", ("mxfp6", "mxfp6")),
)
_PACKED_CASES = (
    _PackedCase("int8-e4m3", "int8", "e4m3"),
    _PackedCase("e4m3-e4m3", "e4m3", "e4m3"),
    _PackedCase("mxfp8-e4m3", "mxfp8", "e4m3"),
    _PackedCase("mxfp4-mxfp4", "mxfp4", "mxfp4"),
    _PackedCase("mxfp4-mxfp4-valid", "mxfp4", "mxfp4", AttentionPack.DEFAULT, 176),
    _PackedCase("mxfp8-mxfp4-valid", "mxfp8", "mxfp4", AttentionPack.DEFAULT, 176),
    _PackedCase("mxfp6-mxfp4", "mxfp6", "mxfp4"),
    _PackedCase("mxfp6-mxfp4-fp6p", "mxfp6", "mxfp4", AttentionPack.V_FOR_FP6_P),
    _PackedCase(
        "mxfp6-mxfp4-fp6p-valid",
        "mxfp6",
        "mxfp4",
        AttentionPack.V_FOR_FP6_P,
        176,
    ),
    _PackedCase("e4m3-mxfp6_p", "e4m3", "mxfp6_p", AttentionPack.V_FOR_FP6_P),
    # Software FP6 Q/K and FP6-P V encoders on gfx950 (the path gfx942 would use).
    _PackedCase(
        "mxfp6-mxfp6_p-sw", "mxfp6", "mxfp6_p", AttentionPack.V_FOR_FP6_P, 0, True
    ),
    _PackedCase(
        "mxfp4-mxfp6_p-valid", "mxfp4", "mxfp6_p", AttentionPack.V_FOR_FP6_P, 176
    ),
    # row_scaled_qk: Q and K rows times an FP32 factor, without the op's Hadamard, as the
    # pre-attention monokernel's test builds the op.
    _PackedCase("int8-e4m3-row-scaled", "int8", "e4m3", row_scaled=True),
    _PackedCase("e4m3-e4m3-row-scaled", "e4m3", "e4m3", row_scaled=True),
)
RECIPES = (
    "bf16",
    *(f"native-{name}" for name, _ in _NATIVE_CASES),
    *(f"packed-{case.name}" for case in _PACKED_CASES),
    "fp6p-mxfp4",
    "fp6p-mxfp6_p",
    "fp6p-mxfp6_p-tail",
    "hadamard",
    "reuse",
    "e4m3_pc",
    "v4-consumer-mxfp6_p",
    "v4-consumer-mxfp4",
)
# Per-rank sequence lengths of --full; the default run takes the first.
SEQUENCES = [1184, 1888, 1152, 1200]
_SEQUENCE_DEPENDENT = (
    "packed-mxfp6-mxfp4-fp6p",
    "packed-mxfp6-mxfp4-fp6p-valid",
    "packed-mxfp4-mxfp6_p-valid",
    "packed-e4m3-mxfp6_p",
    "packed-mxfp6-mxfp6_p-sw",
    "fp6p-mxfp4",
    "fp6p-mxfp6_p",
    "e4m3_pc",
    "v4-consumer-mxfp6_p",
    "v4-consumer-mxfp4",
)
# gfx942 has no packed FP6 Q/K oracle, so it runs the BF16, native and first
# two packed recipes only.
_GFX942_RECIPES = (
    "bf16",
    *(f"native-{name}" for name, _ in _NATIVE_CASES),
    "packed-int8-e4m3",
    "packed-e4m3-e4m3",
    "hadamard",
    "reuse",
)

_CTX = SimpleNamespace()
_STATS = SimpleNamespace(checks=0, err=0.0)


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _as_float(tensor):
    if tensor.element_size() == 1:
        tensor = tensor.view(torch.uint8)
    return tensor.float().reshape(-1)


def _exact(actual, expected, label):
    """Zero-tolerance comparison: any differing element fails the run."""
    assert (
        actual.shape == expected.shape
    ), f"{label}: {actual.shape} vs {expected.shape}"
    a, b = _as_float(actual), _as_float(expected)
    if checkAllclose(a, b, rtol=0, atol=0, printLog=False) != 0:
        checkAllclose(a, b, rtol=0, atol=0, msg=f"{label}: ")
        raise AssertionError(f"{label}: mismatch")
    _STATS.checks += 1


def _supported(recipe, world_size, sequence, heads, gfx, first_sequence):
    if heads % world_size:
        return False
    if gfx == "gfx942" and recipe not in _GFX942_RECIPES:
        return False
    # Only the FP6-P layouts depend on the sequence modulus; every other recipe
    # is sequence-independent and runs at the first sequence only.
    if recipe not in _SEQUENCE_DEPENDENT and sequence != first_sequence:
        return False
    if recipe == "fp6p-mxfp6_p-tail":
        # Fixed [1, 32, 2, 128] per rank; the split group needs exactly two ranks.
        return gfx == "gfx950" and world_size == 2
    if recipe.startswith(("packed-", "fp6p-", "v4-consumer")) and sequence % 32:
        return False
    if recipe.startswith("v4-consumer"):
        # Explicit compact lengths exercise nonaligned K/V; keep the legacy padded sweep.
        return _CTX.valid_kv_len is not None or world_size * sequence % 128 == 0
    return True


def _input(rank, heads, sequence, device, salt=0, outliers=True):
    generator = torch.Generator(device="cpu").manual_seed(1103 + rank + salt)
    value = torch.randn((1, sequence, heads, 128), generator=generator)
    value = value.to(torch.bfloat16).to(device)
    if outliers:
        value[:, 0].zero_()
        value[:, -1, :, 13] = (rank + salt + 1) * 3.25
    return value.contiguous()


def _row_scale(rank, sequence, device):
    """Positive FP32 factors per local row, like a Q/K norm's row factor."""
    generator = torch.Generator(device="cpu").manual_seed(2207 + rank)
    return (0.25 + 1.5 * torch.rand(sequence, generator=generator)).to(device)


def _submit_roles(op, inputs, row_scales=None):
    parity = op._epoch % 2
    results = []
    for role, value in enumerate(inputs):
        row_scale = row_scales[role] if row_scales is not None and role < 2 else None
        result = op.submit_role(role, value, row_scale=row_scale)
        results.append(result)
    if not op.return_packed:
        return result
    for role, r in enumerate(results):
        assert r.payload.data_ptr() == op.outputs_sets[parity][role].data_ptr()
        assert r.scale.data_ptr() == op.scales_sets[parity][role].data_ptr()
    prev = getattr(op, "_test_prev_payload_ptrs", None)
    ptrs = tuple(r.payload.data_ptr() for r in results)
    if prev is not None:
        assert ptrs != prev, "consecutive trios must alternate parity buffers"
    op._test_prev_payload_ptrs = ptrs
    return tuple(r.payload for r in results), tuple(r.scale for r in results)


def _from_ranks(tensors, rank, world_size):
    heads_local = tensors[0].shape[2] // world_size
    return (
        torch.cat(tensors, dim=1)[:, :, rank * heads_local : (rank + 1) * heads_local]
        .permute(0, 2, 1, 3)
        .contiguous()
    )


def _all_to_all(tensor, rank, world_size):
    gathered = [torch.empty_like(tensor) for _ in range(world_size)]
    dist.all_gather(gathered, tensor)
    return _from_ranks(gathered, rank, world_size)


def _full_bshd(value, rank, world_size):
    return _all_to_all(value, rank, world_size).permute(0, 2, 1, 3).contiguous()


def _native_reference(codec, value, fp8_dtype, fp8_max):
    if codec == "int8":
        return _mx_int8_reference(value)
    if codec == "e4m3":
        return _mx_fp8_reference(value, fp8_dtype, fp8_max)
    if codec == "mxfp4":
        return _mx_fp4_reference(value)
    if codec == "mxfp6":
        return _mx_fp6_reference(value)
    raise AssertionError(f"unknown codec {codec}")


def _e8m0_reciprocal(exponent):
    return ((254 - exponent) << 23).view(torch.float32)


def _mx_fp8_reference(values, fp8_dtype, fp8_max):
    blocks = values.float().reshape(*values.shape[:-1], -1, 32)
    amax = blocks.abs().amax(dim=-1)
    inv_max = torch.tensor(1.0 / fp8_max, dtype=torch.float32, device=values.device)
    bits = (amax * inv_max).view(torch.int32)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).int()
    reciprocal = _e8m0_reciprocal(exponent.clamp(0, 255))
    payload = (blocks * reciprocal.unsqueeze(-1)).to(fp8_dtype)
    return payload.view(torch.uint8).reshape_as(values), exponent.to(torch.uint8)


def _mx_int8_reference(values):
    blocks = values.float().reshape(*values.shape[:-1], -1, 32)
    need = (blocks.abs().amax(dim=-1) / 127.0).clamp_min(1.0e-30)
    # Exact float-bit ceil(log2): independent of log2/ceil rounding at powers of two.
    bits = need.view(torch.int32)
    exponent = (((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).int()).clamp(0, 254)
    scale = torch.exp2((exponent - 127).float())
    payload = torch.round(blocks / scale.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    return payload.view(torch.uint8).reshape_as(values), exponent.to(torch.uint8)


def _mx_fp4_reference(values):
    blocks = values.float().reshape(*values.shape[:-1], -1, 32)
    amax = blocks.abs().amax(dim=-1)
    inv_max = torch.tensor(0x3E2AAAAB, dtype=torch.int32, device=values.device).view(
        torch.float32
    )
    bits = (amax * inv_max).view(torch.int32)
    exponent = (((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).int()).clamp(0, 255)
    scaled = blocks * _e8m0_reciprocal(exponent).unsqueeze(-1)
    nibble = _f32_to_floatx_unpacked(scaled, 2, 1).reshape_as(values)
    return nibble[..., 0::2] | (nibble[..., 1::2] << 4), exponent.to(torch.uint8)


def _fp6_levels(device):
    codes = torch.arange(32, device=device)
    exponent, mantissa = codes >> 3, codes & 7
    return torch.where(
        exponent == 0,
        mantissa.float() * 2.0**-3,
        (1 + mantissa.float() / 8) * torch.exp2(exponent.float() - 1),
    )


def _mx_fp6_reference(values):
    blocks = values.float().reshape(*values.shape[:-1], -1, 32)
    bits = (blocks.abs().amax(dim=-1) * (1.0 / 7.5)).view(torch.int32)
    exponent = (((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).int()).clamp(0, 255)
    scaled = blocks * _e8m0_reciprocal(exponent).unsqueeze(-1)
    codes = _f32_to_floatx_unpacked(scaled, 2, 3).reshape(-1, 4).int()
    words = codes[:, 0] | (codes[:, 1] << 6) | (codes[:, 2] << 12) | (codes[:, 3] << 18)
    payload = torch.stack((words & 255, (words >> 8) & 255, words >> 16), dim=-1)
    return payload.to(torch.uint8).reshape(
        *values.shape[:-1], values.shape[-1] * 3 // 4
    ), exponent.to(torch.uint8)


def _dequantize(payload, scales, codec, fp8_dtype):
    if codec == "mxfp6":
        triplets = payload.reshape(-1, 3).int()
        words = triplets[:, 0] | (triplets[:, 1] << 8) | (triplets[:, 2] << 16)
        codes = torch.stack([(words >> (6 * i)) & 63 for i in range(4)], dim=-1)
        levels = _fp6_levels(payload.device)
        values = torch.where(
            codes & 32 != 0, -levels[(codes & 31).long()], levels[(codes & 31).long()]
        )
    elif codec == "mxfp4":
        nibbles = torch.stack((payload & 15, payload >> 4), dim=-1).long()
        levels = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=payload.device
        )
        values = levels[nibbles & 7] * torch.where(nibbles & 8 != 0, -1.0, 1.0)
    else:
        values = payload.view(torch.int8 if codec == "int8" else fp8_dtype).float()
    values = values.reshape(*scales.shape, 32)
    return (values * e8m0_to_f32(scales).unsqueeze(-1)).flatten(-2)


def _codecs(pair):
    return (pair, pair, pair) if isinstance(pair, str) else (pair[0], pair[0], pair[1])


def _check_bf16(rank, world_size, heads, sequence, device, op_cls):
    inputs = tuple(
        _input(rank + 19 * role, heads, sequence, device) for role in range(3)
    )
    expected = tuple(_all_to_all(value, rank, world_size) for value in inputs)
    op = op_cls(rank=rank, world_size=world_size, shape=inputs[0].shape)
    actual = _submit_roles(op, inputs)
    torch.cuda.synchronize()
    for role, (got, want) in enumerate(zip(actual, expected, strict=True)):
        _exact(got.view_as(want), want, f"bf16 {'QKV'[role]}")
    return op, lambda: _submit_roles(op, inputs)


def _check_native(rank, world_size, heads, sequence, device, op_cls, name):
    pair = dict(_NATIVE_CASES)[name]
    inputs = tuple(
        _input(rank + 31 * role, heads, sequence, device) for role in range(3)
    )
    if name == "int8":
        # Blocks whose amax/127 is exactly 2^e (127 * 2^e) and the next bf16 above
        # it (2^(e+7)); the INT8 E8M0 exponent must step up by one across each pair.
        boundary = (31.75, 32.0, 127.0, 128.0, 1016.0, 1024.0, 0.5, 0.5078125)
        for value in inputs:
            for head, offset in ((0, 0), (1, 4)):
                for i in range(4):
                    value[:, 1, head, 32 * i : 32 * (i + 1)] = boundary[offset + i]
    codecs = _codecs(pair)
    op = op_cls(
        rank=rank,
        world_size=world_size,
        shape=inputs[0].shape,
        quant=pair,
        hadamard=False,
    )
    actual = _submit_roles(op, inputs)
    torch.cuda.synchronize()
    for role, (codec, value, got) in enumerate(
        zip(codecs, inputs, actual, strict=True)
    ):
        payload, scales = _native_reference(codec, value, _CTX.fp8_dtype, _CTX.fp8_max)
        payload = _all_to_all(payload, rank, world_size)
        scales = _all_to_all(scales, rank, world_size)
        label = f"{name} {'QKV'[role]}"
        _exact(op.outputs_sets[0][role].view_as(payload), payload, f"{label} payload")
        _exact(op.scales_sets[0][role].view_as(scales), scales, f"{label} scales")
        _exact(
            got.view(-1),
            _dequantize(payload, scales, codec, _CTX.fp8_dtype)
            .to(torch.bfloat16)
            .reshape(-1),
            f"{label} dequantized bf16",
        )
    return op, lambda: _submit_roles(op, inputs)


def _assert_scale_backing(scale, required, label):
    backed = scale.untyped_storage().nbytes() - scale.storage_offset()
    assert backed >= required, f"{label}: backed={backed}, required={required}"
    backing = torch.empty(0, dtype=scale.dtype, device=scale.device).set_(
        scale.untyped_storage(), scale.storage_offset(), (backed,), (1,)
    )
    _exact(
        backing[scale.numel() :],
        torch.zeros_like(backing[scale.numel() :]),
        f"{label} scale slack",
    )


def _valid_mxfp4_k_mask(raw, scales):
    batch, sequence, heads, _ = scales.shape
    tiles = (sequence + 127) // 128
    # K bytes are chunk-interleaved in each physical 128-token tile.
    b = torch.arange(batch, device=raw.device).view(-1, 1, 1, 1, 1)
    h = torch.arange(heads, device=raw.device).view(1, -1, 1, 1, 1)
    s = torch.arange(sequence, device=raw.device).view(1, 1, -1, 1, 1)
    chunk = torch.arange(4, device=raw.device).view(1, 1, 1, -1, 1)
    j = torch.arange(16, device=raw.device).view(1, 1, 1, 1, -1)
    offsets = (
        ((b * heads + h) * tiles + s // 128) * 8192 + chunk * 2048 + s % 128 * 16 + j
    )
    mask = torch.zeros_like(raw, dtype=torch.bool)
    mask[offsets.flatten()] = True
    return mask


def _check_v4_fp6_k_bytes(actual, expected, scales, label):
    _, sequence, heads, _ = scales.shape
    tiles = (sequence + 127) // 128
    device = actual.device
    s = torch.arange(sequence, device=device).view(-1, 1, 1, 1)
    h = torch.arange(heads, device=device).view(1, -1, 1, 1)
    g = torch.arange(4, device=device).view(1, 1, -1, 1)
    d = torch.arange(24, device=device).view(1, 1, 1, -1)
    base = (h * tiles + s // 128) * 17408
    offsets = base + torch.where(
        d < 16,
        s % 128 // 32 * 2048 + g * 512 + s % 32 * 16 + d,
        8192 + s % 128 // 32 * 1024 + g * 256 + s % 32 * 8 + d - 16,
    )
    valid = torch.zeros_like(actual, dtype=torch.bool)
    valid[offsets.flatten()] = True
    _exact(actual[offsets], expected[offsets], f"{label} payload")
    slot = s % 32 // 16 * 256 + (s % 16 * 4 + s % 128 // 32) * 4
    first = (base + 16384 + slot + g).squeeze(-1)
    second = first + 512
    logical = scales[0]
    shifted = torch.zeros_like(logical)
    shifted[..., :3] = logical[..., 1:]
    shifted[:-1, :, 3] = logical[1:, :, 0]
    for offsets, values, region in ((first, logical, "A"), (second, shifted, "B")):
        valid[offsets.flatten()] = True
        _exact(actual[offsets], values, f"{label} tail {region}")
        _exact(actual[offsets], expected[offsets], f"{label} tail {region} packer")
    _exact(actual[~valid], torch.zeros_like(actual[~valid]), f"{label} padding")


def _quantize_fp8_qk(value):
    """Per-tensor E4M3 Q or K without the Hadamard: ``quantize_fp8``'s packing with the
    scale the op computes for Q and K, amax * fp32(1/FP8_MAX). ``quantize_fp8`` divides
    by FP8_MAX instead, which differs in the last bit for about half of the amaxes."""
    from aiter import dtypes
    from aiter.ops.mha_v4_quant import _quantize_per_tensor

    partial = value.abs().amax().reshape(1).float()
    return _quantize_per_tensor(
        value, dtypes.fp8, torch.finfo(dtypes.fp8).max, 1.0, partial
    )


def _packed_reference(codec, role, value, softmax_scale, packers):
    if role == 0:
        return (
            packers[codec][0](value, softmax_scale * math.log2(math.e))
            if codec.startswith("mxfp")
            else packers[codec][0](value)
        )
    if role == 1:
        return packers[codec][1](value)
    return packers[codec][2](value)


def _check_packed(rank, world_size, heads, sequence, device, op_cls, name):
    from aiter.ops.mha_v4 import (
        mxfp6_k_view,
        quantize_fp8,
        quantize_fp8_rotated,
        quantize_int8,
        quantize_mxfp4_k,
        quantize_mxfp4_q,
        quantize_mxfp6_k,
        quantize_mxfp6_q,
        quantize_mxfp8_k,
        quantize_mxfp8_q,
    )
    from aiter.ops.mha_v4_quant import (
        MHA_V4_KV_SCALE_LOOKAHEAD_ROWS,
        MHA_V4_KV_TILE_ROWS,
        MHA_V4_MXFP4_K_SCALE_SLACK_BYTES,
        MHA_V4_MXFP4_V_SCALE_SLACK_BYTES,
        _mxfp4_v_buffers,
        _quantize_v_mxfp4_hip,
        quantize_v_mxfp4_fp6_p,
        quantize_v_mxfp6_fp6_p,
    )

    case = next(c for c in _PACKED_CASES if c.name == name)
    qk_codec, v_codec, v_pack = case.qk_codec, case.v_codec, case.v_pack
    inputs = tuple(
        _input(rank + 47 * role, heads, sequence, device) for role in range(3)
    )
    softmax_scale = 0.125
    heads_local = heads // world_size
    seq_full = sequence * world_size
    valid_kv_len = seq_full - case.valid_trim

    def _quantize_v_mxfp4_default(value):
        # Main removed the public DEFAULT-layout MXFP4 V packer; the private HIP
        # producer still emits the token order the DEFAULT transport uses.
        batch, sequence, heads, _ = value.shape
        raw, scale = _mxfp4_v_buffers(value, batch, sequence, heads)
        _quantize_v_mxfp4_hip(raw, scale, value)
        return raw, scale

    packers = {
        "int8": (lambda value: quantize_int8(value), quantize_int8, quantize_fp8),
        "e4m3": (
            lambda value: quantize_fp8_rotated(value),
            quantize_fp8_rotated,
            quantize_fp8,
        ),
        "mxfp4": (quantize_mxfp4_q, quantize_mxfp4_k, _quantize_v_mxfp4_default),
        "mxfp6": (quantize_mxfp6_q, quantize_mxfp6_k, None),
        "mxfp8": (quantize_mxfp8_q, quantize_mxfp8_k, quantize_fp8),
    }
    row_scales = None
    if case.row_scaled:
        row_scales = tuple(
            _row_scale(rank + 47 * role, sequence, device) for role in range(2)
        )
        # Without the Hadamard, E4M3 Q/K are quantized as V is, with the Q/K scale.
        packers["e4m3"] = (_quantize_fp8_qk, _quantize_fp8_qk, quantize_fp8)
    codecs = (qk_codec, qk_codec, v_codec)
    references = []
    for role, (codec, value) in enumerate(zip(codecs, inputs, strict=True)):
        if row_scales is not None and role < 2:
            # The op multiplies the BF16 rows by their factors in FP32 before the amax.
            value = value.float() * row_scales[role][None, :, None, None]
        full = _full_bshd(value, rank, world_size)
        if role:
            full = full[:, :valid_kv_len]
        references.append(
            (
                quantize_v_mxfp6_fp6_p(full)
                if codec == "mxfp6_p"
                else quantize_v_mxfp4_fp6_p(full)
            )
            if role == 2 and v_pack == AttentionPack.V_FOR_FP6_P
            else _packed_reference(codec, role, full, softmax_scale, packers)
        )
    # The software-FP6 switch is read at kernel build time and is part of the JIT
    # key, so it only needs to be set while the op is built and first launched.
    saved_sw = os.environ.get("AITER_A2A_FP6_FORCE_SOFTWARE")
    if case.force_sw_fp6:
        os.environ["AITER_A2A_FP6_FORCE_SOFTWARE"] = "1"
    try:
        op = op_cls(
            rank=rank,
            world_size=world_size,
            shape=inputs[0].shape,
            quant=(qk_codec, v_codec),
            v_pack=v_pack,
            return_packed=True,
            softmax_scale=softmax_scale,
            hadamard=not case.row_scaled,
            valid_kv_len=valid_kv_len,
            row_scaled_qk=case.row_scaled,
        )
        payloads, scales = _submit_roles(op, inputs, row_scales)
        torch.cuda.synchronize()
    finally:
        if saved_sw is None:
            os.environ.pop("AITER_A2A_FP6_FORCE_SOFTWARE", None)
        else:
            os.environ["AITER_A2A_FP6_FORCE_SOFTWARE"] = saved_sw

    for role in (0, 1):
        expected_payload, expected_scales = references[role]
        label = f"{name} {'QK'[role]}"
        codec = codecs[role]
        if role == 0 and codec.startswith("mxfp"):
            _assert_scale_backing(scales[role], expected_scales.numel(), label)
        if role == 1 and codec == "mxfp6":
            _, logical_scales = mxfp6_k_view(
                expected_payload,
                expected_scales,
                1,
                valid_kv_len,
                heads_local,
            )
            _exact(
                scales[role][: logical_scales.numel()].view_as(logical_scales),
                logical_scales,
                f"{label} scales",
            )
            _check_v4_fp6_k_bytes(
                payloads[role], expected_payload, logical_scales, label
            )
            _exact(
                scales[role][logical_scales.numel() :],
                torch.zeros_like(scales[role][logical_scales.numel() :]),
                f"{label} scale slack",
            )
        elif role == 1 and codec == "mxfp4":
            padded_rows = (
                ((valid_kv_len + MHA_V4_KV_TILE_ROWS - 1) // MHA_V4_KV_TILE_ROWS)
                * MHA_V4_KV_TILE_ROWS
                + MHA_V4_KV_SCALE_LOOKAHEAD_ROWS
                - valid_kv_len
            )
            _assert_scale_backing(
                scales[role],
                expected_scales.numel()
                + padded_rows * heads_local * 4
                + MHA_V4_MXFP4_K_SCALE_SLACK_BYTES,
                label,
            )
            actual_scales = scales[role].view_as(expected_scales)
            _exact(actual_scales, expected_scales, f"{label} scales")
            valid = _valid_mxfp4_k_mask(payloads[role], actual_scales)
            _exact(payloads[role][valid], expected_payload[valid], f"{label} payload")
            _exact(
                payloads[role][~valid],
                torch.zeros_like(payloads[role][~valid]),
                f"{label} padding",
            )
        else:
            _exact(
                payloads[role],
                expected_payload.view(torch.uint8).flatten(),
                f"{label} payload",
            )
            _exact(
                scales[role].view_as(expected_scales),
                expected_scales,
                f"{label} scales",
            )

    expected_payload, expected_scales = references[2]
    if v_codec == "e4m3":
        _exact(
            payloads[2],
            expected_payload.view(torch.uint8).flatten(),
            f"{name} V payload",
        )
        _exact(scales[2], expected_scales.flatten(), f"{name} V scales")
    elif v_codec == "mxfp6_p":
        _exact(
            payloads[2],
            expected_payload.as_strided(payloads[2].shape, (1,)),
            f"{name} V payload and slack",
        )
        _exact(
            scales[2].view_as(expected_scales),
            expected_scales,
            f"{name} V scales",
        )
    else:
        _assert_scale_backing(
            scales[2],
            expected_scales.numel() + MHA_V4_MXFP4_V_SCALE_SLACK_BYTES,
            f"{name} V",
        )
        padded = ((valid_kv_len + 127) // 128) * 128
        payload_bytes = heads_local * padded * 64
        # V tokens are permuted across the full tile; invalid tokens are zero.
        _exact(
            payloads[2][:payload_bytes],
            expected_payload[:payload_bytes],
            f"{name} V payload",
        )
        _exact(
            scales[2].view_as(expected_scales),
            expected_scales,
            f"{name} V scales",
        )
        _exact(
            payloads[2][payload_bytes:],
            torch.zeros_like(payloads[2][payload_bytes:]),
            f"{name} V slack",
        )
    if qk_codec == "e4m3" and not case.valid_trim:
        _check_e4m3_scale_rounding(
            op,
            rank,
            world_size,
            heads,
            sequence,
            device,
            inputs[2],
            packers["e4m3"][0],
            case.row_scaled,
        )
    return op, lambda: _submit_roles(op, inputs, row_scales)


def _check_valid_kv_rejections(rank, world_size, op_cls):
    if get_gfx() != "gfx950":
        return
    sequence = 1184
    seq_full = sequence * world_size
    kwargs = {
        "rank": rank,
        "world_size": world_size,
        "shape": (1, sequence, 8, 128),
        "quant": ("mxfp6", "mxfp4"),
        "return_packed": True,
        "v_pack": AttentionPack.V_FOR_FP6_P,
        "softmax_scale": 0.125,
    }
    cases = [
        ({"quant": ("e4m3", "mxfp6_p"), "valid_kv_len": seq_full - 176}, "k=e4m3"),
        ({"valid_kv_len": seq_full - sequence}, "padding confined to the last rank"),
        ({"valid_kv_len": 0}, "valid_kv_len must be in"),
        ({"valid_kv_len": seq_full + 1}, "valid_kv_len must be in"),
        ({"valid_kv_len": 1.5}, "must be an integer"),
        ({"valid_kv_len": True}, "must be an integer"),
        (
            {
                "quant": ("mxfp6", "e4m3"),
                "v_pack": AttentionPack.DEFAULT,
                "valid_kv_len": seq_full - 176,
            },
            "v=e4m3",
        ),
    ]
    for overrides, message in cases:
        try:
            op_cls(**(kwargs | overrides))
        except ValueError as exc:
            assert message in str(exc), str(exc)
            _STATS.checks += 1
        else:
            raise AssertionError(f"accepted invalid valid_kv_len: {overrides}")


def _check_group_disagreement(rank, world_size, op_cls):
    """Differing configs must raise ValueError on every rank before any allocation."""
    failure = None
    # Each case differs on rank 0 only. The inbox_memory one must raise before
    # the heap exists, even where one rank would fail its MoRI check.
    cases = (
        {"block_num": 64 if rank == 0 else _DEFAULT_BLOCKS},
        {"inbox_memory": "uncached" if rank == 0 else "finegrained"},
    )
    for case in cases:
        try:
            op_cls(rank=rank, world_size=world_size, shape=(1, 64, 8, 128), **case)
            failure = f"accepted a config that differs across ranks: {case}"
        except ValueError as exc:
            if "disagree" not in str(exc):
                failure = f"wrong ValueError: {exc}"
        except Exception as exc:  # noqa: BLE001
            failure = f"{type(exc).__name__}: {exc}"
        if failure is not None:
            break
    # Report cross-rank so one rank's failure is seen by all, not just itself.
    flags = torch.zeros(world_size, dtype=torch.int32)
    flags[rank] = failure is not None
    dist.all_reduce(flags, group=_CTX.cpu_group)
    failed = flags.nonzero().flatten().tolist()
    if failed:
        raise AssertionError(
            f"group config-agreement check failed on rank(s) {failed}: {failure}"
        )
    _STATS.checks += 1


def _expect_all_ranks_raise(name, rank, world_size, body, match):
    """body must raise ValueError containing match on every rank (never hang)."""
    failure = None
    try:
        body()
        failure = "did not raise"
    except ValueError as exc:
        if match not in str(exc):
            failure = f"wrong ValueError: {exc}"
    except Exception as exc:  # noqa: BLE001
        failure = f"{type(exc).__name__}: {exc}"
    flags = torch.zeros(world_size, dtype=torch.int32)
    flags[rank] = failure is not None
    dist.all_reduce(flags, group=_CTX.cpu_group)
    failed = flags.nonzero().flatten().tolist()
    if failed:
        raise AssertionError(f"{name} failed on rank(s) {failed}: {failure}")
    _STATS.checks += 1


def _check_negative_construction(rank, world_size, op_cls):
    """Misuse of group/rank/config/stream must raise on every rank, not hang."""
    from aiter.ops.flydsl.attention_a2a_intranode import AttentionA2AIntraNodeOp

    shape = (1, 64, 8, 128)
    _expect_all_ranks_raise(
        "group=None",
        rank,
        world_size,
        lambda: AttentionA2AIntraNodeOp(
            rank=rank, world_size=world_size, shape=shape, group=None
        ),
        "group is required",
    )
    _expect_all_ranks_raise(
        "block_num disagreement",
        rank,
        world_size,
        lambda: op_cls(
            rank=rank,
            world_size=world_size,
            shape=shape,
            block_num=128 if rank == 0 else 256,
        ),
        "disagree",
    )
    _expect_all_ranks_raise(
        "swapped rank",
        rank,
        world_size,
        lambda: op_cls(
            rank=(rank + 1) % world_size, world_size=world_size, shape=shape
        ),
        "rank",
    )
    # Stream rule: a new trio on another stream must raise on role 0, before
    # any launch, so every rank raises without desynchronizing.
    op = op_cls(rank=rank, world_size=world_size, shape=shape)
    x = torch.zeros(shape, dtype=torch.bfloat16, device=_CTX.device)
    for role in range(3):
        op.submit_role(role, x)
    torch.cuda.synchronize()
    side = torch.cuda.Stream(device=_CTX.device)
    _expect_all_ranks_raise(
        "stream change between trios",
        rank,
        world_size,
        lambda: op.submit_role(0, x, stream=side),
        "one stream",
    )
    torch.cuda.synchronize()
    dist.barrier(group=_CTX.cpu_group)
    op.close()


def _agree(name, rank, world_size, failure):
    """Raise on every rank if *failure* is set on any of them."""
    flags = torch.zeros(world_size, dtype=torch.int32)
    flags[rank] = failure is not None
    dist.all_reduce(flags, group=_CTX.cpu_group)
    failed = flags.nonzero().flatten().tolist()
    if failed:
        raise AssertionError(f"{name} failed on rank(s) {failed}: {failure}")
    _STATS.checks += 1


@contextlib.contextmanager
def _counting_ipc_heap(fail_rank=None, fail_after=None):
    """Record the IPC heap's allocations and frees; optionally make allocation
    number *fail_after* (0-based) fail on *fail_rank* alone."""
    from aiter.ops.flydsl.ipc_heap import IpcHeap

    # freed: the addresses freed and not allocated again since. A freed
    # address may be reused by a later allocation.
    counts = {"alloc": [], "free": [], "freed": set()}
    alloc, free = IpcHeap.alloc, IpcHeap.free_device_mem

    def counting_alloc(*args, **kwargs):
        if _CTX.rank == fail_rank and len(counts["alloc"]) == fail_after:
            raise RuntimeError("injected allocation failure")
        ptr = alloc(*args, **kwargs)
        counts["alloc"].append(ptr)
        counts["freed"].discard(ptr)
        return ptr

    def counting_free(ptr):
        free(ptr)
        counts["free"].append(ptr)
        counts["freed"].add(ptr)

    with (
        mock.patch.object(IpcHeap, "alloc", counting_alloc),
        mock.patch.object(IpcHeap, "free_device_mem", counting_free),
    ):
        yield counts


def _trio_outputs_only(rank, world_size, inputs, op_cls, **kwargs):
    """One trio's outputs, as from a helper that keeps no op: the op is closed
    and dropped here. Also returns a copy of each output taken before."""
    op = op_cls(rank=rank, world_size=world_size, shape=inputs[0].shape, **kwargs)
    outputs = _submit_roles(op, inputs)
    torch.cuda.synchronize()
    flat = list(itertools.chain(*outputs)) if op.return_packed else list(outputs)
    copies = [t.clone() for t in flat]
    op.close()
    try:
        op.submit_role(0, inputs[0])
    except RuntimeError as exc:
        assert "closed" in str(exc), str(exc)
    else:
        raise AssertionError("a closed op accepted a submit")
    return flat, copies


def _check_outputs_outlive_op(rank, world_size, device, op_cls):
    """Outputs, and views of them, stay valid after the op is closed and dropped
    on every rank; a fine-grained op frees each buffer after the last of them."""
    from aiter.ops.flydsl.ipc_heap import IpcHeap

    heads, sequence = 8, 64
    inputs = tuple(
        _input(rank + 13 * role, heads, sequence, device) for role in range(3)
    )
    expected = tuple(_all_to_all(value, rank, world_size) for value in inputs)
    finegrained = _CTX.inbox_memory == "finegrained"
    alloc, free = IpcHeap.alloc, IpcHeap.free_device_mem
    failure = None
    try:
        with _counting_ipc_heap() as counts:
            bf16, bf16_copies = _trio_outputs_only(rank, world_size, inputs, op_cls)
            packed, packed_copies = _trio_outputs_only(
                rank,
                world_size,
                inputs,
                op_cls,
                quant="e4m3",
                return_packed=True,
                softmax_scale=0.125,
                hadamard=True,
            )
            # Keep views only: their storage is all that holds the buffers.
            # A per-tensor scale has one element, so it is kept whole.
            kept = [t.view(-1)[int(t.numel() > 1) :] for t in bf16 + packed]
            copies = [
                t.view(-1)[int(t.numel() > 1) :] for t in bf16_copies + packed_copies
            ]
            backing = {t.untyped_storage().data_ptr() for t in kept}
            sizes = [t.untyped_storage().nbytes() for t in kept]
            del bf16, packed
            gc.collect()
            # The op's other buffers go with it; the ones under the views stay.
            if finegrained and backing & counts["freed"]:
                raise AssertionError("buffers freed under live views")
            allocated = list(counts["alloc"])
            # Fresh memory filled with 0xFF: if a buffer had been freed, it may
            # land here and overwrite the views. Not counted.
            churn = [
                alloc(size, IpcHeap._HIP_DEVICE_MALLOC_FINEGRAINED, 0xFF)
                for size in sizes
            ]
            for ptr in churn:
                free(ptr)
            for i, (got, want) in enumerate(zip(kept, copies, strict=True)):
                _exact(got, want, f"output {i} after close")
            for role, (got, want) in enumerate(zip(kept, expected)):
                _exact(got, want.reshape(-1)[1:], f"bf16 {'QKV'[role]} after close")
            # The loop variables hold views too.
            del kept, got, want
            gc.collect()
            if finegrained and (
                not allocated or sorted(counts["free"]) != sorted(allocated)
            ):
                raise AssertionError(
                    f"{len(allocated)} buffers allocated, "
                    f"{len(counts['free'])} freed"
                )
    except Exception as exc:  # noqa: BLE001
        failure = f"{type(exc).__name__}: {exc}"
    _agree("outputs outlive the op", rank, world_size, failure)


def _check_rank_local_alloc_failure(rank, world_size, op_cls):
    """An allocation failing on one rank alone raises on every rank instead of
    leaving the others in publish, and every rank frees what it allocated."""
    if _CTX.inbox_memory != "finegrained":
        return
    failing = world_size - 1
    # The first allocation leaves the failing rank's heap empty.
    for fail_after in (0, 3):
        failure = None
        with _counting_ipc_heap(failing, fail_after) as counts:
            try:
                op_cls(rank=rank, world_size=world_size, shape=(1, 64, 8, 128))
                failure = "did not raise"
            except RuntimeError as exc:
                # The others learn of it from the handle exchange or the vote.
                want = "injected" if rank == failing else "failed to"
                if want not in str(exc):
                    failure = f"wrong RuntimeError: {exc}"
            except Exception as exc:  # noqa: BLE001
                failure = f"{type(exc).__name__}: {exc}"
            gc.collect()
            if failure is None and sorted(counts["free"]) != sorted(counts["alloc"]):
                failure = (
                    f"{len(counts['alloc'])} allocated, {len(counts['free'])} freed"
                )
        _agree(
            f"allocation failure after {fail_after} on rank {failing}",
            rank,
            world_size,
            failure,
        )


def _check_e4m3_scale_rounding(
    op, rank, world_size, heads, sequence, device, v_input, reference, row_scaled
):
    """Per-tensor Q/K scale must be amax * fp32(1/FP8_MAX), not amax / FP8_MAX.

    One nonzero element c per row rotates to +-c/sqrt(128) everywhere, so the BF16
    rotated amax is exactly bf16(c * 0.0883883...). c = 5.75 (FP8_MAX 448) gives 0.5078125
    and c = 6.0 (FP8_MAX 240) gives 0.53125; for these division and reciprocal-multiply
    differ by one fp32 ulp. Without the Hadamard (``row_scaled``) the element is that
    amax itself, with row factors of one.
    """
    fp8_max = _CTX.fp8_max
    c, target, recip_bits = (
        (5.75, 0.5078125, 0x3A94924A)
        if fp8_max == 448.0
        else (6.0, 0.53125, 0x3B111112)
    )
    qk = torch.zeros((1, sequence, heads, 128), dtype=torch.bfloat16, device=device)
    qk[:, 1:, :, 5] = target if row_scaled else c
    full = _full_bshd(qk.float() if row_scaled else qk, rank, world_size)
    expected_payload, expected_scales = reference(full)
    assert expected_scales.view(torch.int32).item() == recip_bits, (
        f"e4m3 rounding case: reference scale {expected_scales.item()} is not the "
        f"reciprocal-multiply value for amax {target}"
    )
    row_scales = None
    if row_scaled:
        ones = torch.ones(sequence, dtype=torch.float32, device=device)
        row_scales = (ones, ones)
    payloads, scales = _submit_roles(op, (qk, qk, v_input), row_scales)
    torch.cuda.synchronize()
    for role in (0, 1):
        label = f"e4m3 scale rounding {'QK'[role]}"
        _exact(
            payloads[role],
            expected_payload.view(torch.uint8).flatten(),
            f"{label} payload",
        )
        _exact(
            scales[role].view_as(expected_scales), expected_scales, f"{label} scales"
        )


# Per-codec (relL2 max, output/reference norm-ratio range) against fp32 SDPA on
# Gaussian inputs; MXFP4 V has fewer mantissa bits, so its bounds are looser.
# The cosine floor is derived, not independent: with the norm ratio near 1,
# cos = 1 - relL2**2 / 2, so 1 - relL2_max**2 / 2 is the cosine implied by the
# relL2 limit and a fixed tighter floor would only reject in-spec codec error.
_V4_CONSUMER_LIMITS = {
    "mxfp6_p": (0.092, (0.97, 1.03)),
    "mxfp4": (0.16, (0.96, 1.03)),
}


def _check_v4_consumer(rank, world_size, heads, sequence, device, op_cls, codec):
    """Feed packed FP6-P A2A outputs through the documented views into dense mha_v4_packed."""
    import torch.nn.functional as F

    from aiter.ops.mha_v4 import (
        AttentionFormat,
        AttentionScaleMode,
        mha_v4,
        mha_v4_packed,
        quantize_mxfp6_k,
        quantize_mxfp6_q,
    )
    from aiter.ops.mha_v4_quant import (
        mxfp4_v_view,
        mxfp6_k_view,
        mxfp6_v_tiles,
        quantize_v_mxfp4_fp6_p,
        quantize_v_mxfp6_fp6_p,
    )

    e8 = AttentionScaleMode.E8M0_PER_1X32
    softmax_scale = 0.125
    seq_full = sequence * world_size
    hl = heads // world_size
    valid_kv_len = seq_full if _CTX.valid_kv_len is None else _CTX.valid_kv_len

    def t(x):
        return x.transpose(1, 2).float()

    inputs = tuple(
        _input(rank + 47 * role, heads, sequence, device, outliers=False)
        for role in range(3)
    )
    full = [_full_bshd(value, rank, world_size) for value in inputs]
    full[1:] = [value[:, :valid_kv_len].contiguous() for value in full[1:]]
    # Bound the FP32 reference's score matrix for Wan-length CLI cases.
    ref = torch.cat(
        [
            F.scaled_dot_product_attention(
                t(query), t(full[1]), t(full[2]), scale=softmax_scale
            ).transpose(1, 2)
            for query in full[0].split(128, dim=1)
        ],
        dim=1,
    )
    op = op_cls(
        rank=rank,
        world_size=world_size,
        shape=inputs[0].shape,
        quant=("mxfp6", codec),
        return_packed=True,
        v_pack=AttentionPack.V_FOR_FP6_P,
        softmax_scale=softmax_scale,
        hadamard=True,
        valid_kv_len=valid_kv_len,
    )
    payloads, scales = _submit_roles(op, inputs)
    torch.cuda.synchronize()
    label = f"rank {rank} v4-consumer {codec}"
    # Strict transport check before the consumer runs: the transported packed
    # bytes must equal the canonical packers' output.
    exp_q, exp_q_scale = quantize_mxfp6_q(full[0], softmax_scale * math.log2(math.e))
    _exact(payloads[0], exp_q.view(torch.uint8).flatten(), f"{label} Q payload")
    _exact(scales[0].view_as(exp_q_scale), exp_q_scale, f"{label} Q scales")
    exp_k, exp_k_scale = quantize_mxfp6_k(full[1])
    _, logical_k_scales = mxfp6_k_view(exp_k, exp_k_scale, 1, valid_kv_len, hl)
    _exact(
        scales[1][: logical_k_scales.numel()].view_as(logical_k_scales),
        logical_k_scales,
        f"{label} K scales",
    )
    _check_v4_fp6_k_bytes(payloads[1], exp_k, logical_k_scales, f"{label} K")
    if codec == "mxfp6_p":
        exp_v, exp_v_scale = quantize_v_mxfp6_fp6_p(full[2])
        _exact(
            payloads[2],
            exp_v.as_strided(payloads[2].shape, (1,)),
            f"{label} V payload",
        )
    else:
        exp_v, exp_v_scale = quantize_v_mxfp4_fp6_p(full[2])
        v_bytes = hl * (((valid_kv_len + 127) // 128) * 128) * 64
        _exact(payloads[2][:v_bytes], exp_v[:v_bytes], f"{label} V payload")
    _exact(scales[2].view_as(exp_v_scale), exp_v_scale, f"{label} V scales")
    q = payloads[0].view(1, seq_full, hl, 96)
    q_scale = scales[0].view(1, seq_full, hl, 4)
    k, k_scale = mxfp6_k_view(payloads[1], scales[1], 1, valid_kv_len, hl)
    if codec == "mxfp6_p":
        tiles = mxfp6_v_tiles(valid_kv_len)
        v = payloads[2].as_strided(
            (1, valid_kv_len, hl, 128), (hl * tiles * 12288, 96, tiles * 12288, 1)
        )
        v_scale = scales[2].view(1, hl, tiles * 512)
        v_format = AttentionFormat.MXFP6
    else:
        v_scale = scales[2].view(1, hl, -1)
        v = mxfp4_v_view(payloads[2], v_scale, valid_kv_len)
        v_format = AttentionFormat.MXFP4
    # Transport check: the fused A2A output, consumed through the packed views,
    # must equal canonical quantize + MHA on this rank's own gathered inputs.
    # Equality relies on mha_v4's K-mean centering gate staying off (Gaussian
    # inputs); the fused path never centers K.
    # Raw formats select canonical packing, so mha_v4 takes no v_pack.
    canonical = mha_v4(
        full[0],
        full[1],
        full[2],
        AttentionFormat.MXFP6,
        AttentionFormat.MXFP6,
        v_format,
        softmax_scale=softmax_scale,
    )
    out = mha_v4_packed(
        q,
        k,
        v,
        q_scale,
        k_scale,
        v_scale,
        AttentionFormat.MXFP6,
        AttentionFormat.MXFP6,
        v_format,
        e8,
        e8,
        e8,
        v_pack=AttentionPack.V_FOR_FP6_P,
        softmax_scale=softmax_scale,
    )
    torch.cuda.synchronize()
    assert torch.equal(out, canonical), (
        f"{label}: fused != canonical, max abs "
        f"{(out.float() - canonical.float()).abs().max().item()}"
    )
    a, b = out.float().flatten(), ref.flatten()
    cos = (torch.dot(a, b) / (a.norm() * b.norm())).item()
    rel = ((a - b).norm() / b.norm()).item()
    norm = (a.norm() / b.norm()).item()
    rel_max, (norm_lo, norm_hi) = _V4_CONSUMER_LIMITS[codec]
    cos_min = 1 - rel_max**2 / 2
    assert cos > cos_min, f"{label}: cosine {cos} <= {cos_min}"
    assert rel < rel_max, f"{label}: relL2 {rel} >= {rel_max}"
    assert norm_lo < norm < norm_hi, f"{label}: norm ratio {norm}"
    _STATS.checks += 4
    _STATS.err = max(_STATS.err, rel)
    return op, lambda: _submit_roles(op, inputs)


def _check_fp6_p_v(rank, world_size, heads, sequence, device, op_cls, codec):
    from aiter.ops.mha_v4_quant import (
        MHA_V4_MXFP4_V_BUFFER_SLACK_BYTES,
        MHA_V4_MXFP4_V_SCALE_SLACK_BYTES,
        MHA_V4_MXFP6_V_BUFFER_SLACK_BYTES,
        MHA_V4_MXFP6_V_TILE_BYTES,
        quantize_v_mxfp4_fp6_p,
        quantize_v_mxfp6_fp6_p,
    )

    is_fp6 = codec == "mxfp6_p"
    quantize = quantize_v_mxfp6_fp6_p if is_fp6 else quantize_v_mxfp4_fp6_p
    tile_bytes = MHA_V4_MXFP6_V_TILE_BYTES if is_fp6 else 8192
    slack_bytes = (
        MHA_V4_MXFP6_V_BUFFER_SLACK_BYTES
        if is_fp6
        else MHA_V4_MXFP4_V_BUFFER_SLACK_BYTES
    )
    scale_slack = 0 if is_fp6 else MHA_V4_MXFP4_V_SCALE_SLACK_BYTES
    payload_bytes = (
        (heads // world_size) * ((sequence * world_size + 127) // 128) * tile_bytes
    )
    op = op_cls(
        rank=rank,
        world_size=world_size,
        shape=(1, sequence, heads, 128),
        quant=("mxfp6", codec),
        return_packed=True,
        v_pack=AttentionPack.V_FOR_FP6_P,
        softmax_scale=0.125,
        hadamard=True,
    )
    # Consecutive calls alternate the flag parity and move the group maximum
    # between the two senders that share a quantization group.
    for epoch in range(3):
        inputs = tuple(
            _input(rank + 47 * role, heads, sequence, device, salt=epoch * 101)
            for role in range(3)
        )
        if epoch == 0:
            inputs[2].zero_()
        else:
            boundary = -32 if rank % 2 == 0 else 0
            amplitude = 64.0 if rank % 2 == epoch % 2 else 2.0
            inputs[2][:, boundary : None if boundary else 32] = amplitude
            inputs[2][:, :, :, 0] = torch.finfo(torch.bfloat16).tiny
            inputs[2][:, :, :, 1] = torch.finfo(torch.bfloat16).max
        expected_payload, expected_scales = quantize(
            _full_bshd(inputs[2], rank, world_size)
        )
        payloads, scales = _submit_roles(op, inputs)
        torch.cuda.synchronize()
        label = f"{codec} FP6-P epoch={epoch}"
        if is_fp6:
            expected_payload = expected_payload.as_strided(
                (payload_bytes + slack_bytes,), (1,)
            )
        assert payloads[2].numel() == payload_bytes + slack_bytes, label
        _exact(
            payloads[2][:payload_bytes],
            expected_payload[:payload_bytes],
            f"{label} payload",
        )
        _exact(scales[2].view_as(expected_scales), expected_scales, f"{label} scales")
        _exact(
            payloads[2][payload_bytes:],
            torch.zeros_like(payloads[2][payload_bytes:]),
            f"{label} payload slack",
        )
        _assert_scale_backing(scales[2], expected_scales.numel() + scale_slack, label)
    return op, lambda: _submit_roles(op, inputs)


def _check_fp6_p_v_tail(rank, world_size, device, op_cls):
    """Split FP6-P group whose second half holds a repeated-final-token tail.

    ws=2, S_local=32, valid_kv_len=33: the last permuted group is token 32
    plus padding clamped to token 32, so its amax is that token's, not zero.
    """
    from aiter.ops.mha_v4_quant import quantize_v_mxfp6_fp6_p

    sequence, heads, valid_kv_len = 32, 2, 33
    op = op_cls(
        rank=rank,
        world_size=world_size,
        shape=(1, sequence, heads, 128),
        quant=("mxfp6", "mxfp6_p"),
        return_packed=True,
        v_pack=AttentionPack.V_FOR_FP6_P,
        softmax_scale=0.125,
        hadamard=True,
        valid_kv_len=valid_kv_len,
    )
    inputs = tuple(
        _input(rank + 47 * role, heads, sequence, device) for role in range(3)
    )
    v = inputs[2]
    v.fill_(1.0)
    if rank == 1:
        v[:, 0] = 64.0  # global token 32
        v[:, 1:] = 3.0  # padding tokens, arbitrary nonzero
    full = _full_bshd(v, rank, world_size)[:, :valid_kv_len]
    expected_payload, expected_scales = quantize_v_mxfp6_fp6_p(full)
    payloads, scales = _submit_roles(op, inputs)
    torch.cuda.synchronize()
    _exact(scales[2].view_as(expected_scales), expected_scales, "fp6p tail V scales")
    _exact(
        payloads[2],
        expected_payload.as_strided(payloads[2].shape, (1,)),
        "fp6p tail V payload and slack",
    )
    return op, lambda: _submit_roles(op, inputs)


def _check_hadamard(rank, world_size, heads, sequence, device, op_cls):
    from aiter.ops.triton.quant.sage_attention_quant_wrappers import (
        create_hadamard_matrix,
    )

    inputs = tuple(
        _input(rank + 71 * role, heads, sequence, device) for role in range(3)
    )
    kwargs = {
        "rank": rank,
        "world_size": world_size,
        "shape": inputs[0].shape,
        "quant": ("mxfp4", "e4m3"),
    }
    off = op_cls(hadamard=False, **kwargs)
    on = op_cls(hadamard=True, **kwargs)
    _submit_roles(off, inputs)
    _submit_roles(on, inputs)
    torch.cuda.synchronize()
    for field in ("outputs_sets", "scales_sets"):
        _exact(
            getattr(off, field)[0][2], getattr(on, field)[0][2], f"hadamard V {field}"
        )
    matrix = create_hadamard_matrix(128, device=device, dtype=torch.float32)
    for role, value in enumerate(inputs[:2]):
        rotated = _all_to_all(value.float() @ matrix * 128**-0.5, rank, world_size)
        payload, scales = _mx_fp4_reference(rotated)
        expected = _dequantize(payload, scales, "mxfp4", _CTX.fp8_dtype)
        actual = _dequantize(
            on.outputs_sets[0][role].view_as(payload),
            on.scales_sets[0][role].view_as(scales),
            "mxfp4",
            _CTX.fp8_dtype,
        )
        # The kernel's butterfly and the reference matmul accumulate the FP32
        # rotation in different orders, so a rare element rounds differently.
        err = checkAllclose(
            actual.to(torch.bfloat16).float(),
            expected.to(torch.bfloat16).float(),
            rtol=0,
            atol=0,
            printLog=False,
        )
        assert err <= 1.0e-4, f"hadamard {'QK'[role]} mismatch_fraction={err:.6g}"
        _STATS.checks += 1
    assert not torch.equal(
        off.outputs_sets[0][0], on.outputs_sets[0][0]
    ), "hadamard Q output did not change"
    _STATS.checks += 1
    return (off, on), lambda: _submit_roles(on, inputs)


def _check_reuse(rank, world_size, heads, sequence, device, op_cls):
    op = op_cls(
        rank=rank,
        world_size=world_size,
        shape=(1, sequence, heads, 128),
        quant="e4m3",
        hadamard=False,
    )
    # Four calls run both flag parities twice; each must see only its own data.
    # Submit all four calls back to back with no host sync between them, so the
    # in-stream reuse handshake (not a host barrier) is what protects the buffers.
    calls = []
    for call in range(4):
        inputs = tuple(
            _input(rank + 97 * role, heads, sequence, device, salt=call)
            for role in range(3)
        )
        payload, scales = _mx_fp8_reference(inputs[0], _CTX.fp8_dtype, _CTX.fp8_max)
        expected = _dequantize(
            _all_to_all(payload, rank, world_size),
            _all_to_all(scales, rank, world_size),
            "e4m3",
            _CTX.fp8_dtype,
        ).to(torch.bfloat16)
        calls.append((inputs, expected))
    torch.cuda.synchronize()
    actuals = [
        _submit_roles(op, inputs)[0]
        .view(1, heads // world_size, sequence * world_size, 128)
        .clone()
        for inputs, _ in calls
    ]
    torch.cuda.synchronize()
    for call, ((_, expected), actual) in enumerate(zip(calls, actuals)):
        _exact(actual, expected, f"reuse call {call}")
    return op, lambda: _submit_roles(op, inputs)


def _check_e4m3_pc(rank, world_size, heads, sequence, device, op_cls):
    from aiter.ops.mha_v4 import (
        AttentionFormat,
        AttentionScaleMode,
        mha_v4,
        mha_v4_packed,
        mxfp6_k_view,
    )
    from aiter.ops.mha_v4_quant import quantize_v_fp8

    hl = heads // world_size
    seq_full = sequence * world_size
    op = op_cls(
        rank=rank,
        world_size=world_size,
        shape=(1, sequence, heads, 128),
        quant=("mxfp6", "e4m3_pc"),
        return_packed=True,
        softmax_scale=0.125,
        hadamard=True,
    )
    for call in range(4):
        inputs = tuple(
            _input(rank + 47 * role, heads, sequence, device, salt=call)
            for role in range(3)
        )
        # Maxima move between ranks and decrease on parity reuse. Tail padding
        # is part of the input sequence; no sender may omit another rank's max.
        inputs[2].mul_(8.0 if rank == call % world_size and call < 2 else 0.25)
        if call < 3:
            inputs[2][..., 7] = 0
            inputs[2][:, -3:] = 0
        full_v = _full_bshd(inputs[2], rank, world_size)
        expected_payload, expected_scales = quantize_v_fp8(full_v)
        payloads, scales = _submit_roles(op, inputs)
        assert scales[2].shape == (1, hl, 128) and scales[2].is_contiguous()
        torch.cuda.synchronize()
        label = f"e4m3_pc call={call}"
        _exact(
            payloads[2],
            expected_payload.view(torch.uint8).flatten(),
            f"{label} payload",
        )
        _exact(scales[2], expected_scales, f"{label} scales")
    # The dense f6f8 attention needs world_size * sequence % 128 == 0.
    if seq_full % 128 == 0:
        full_qk = tuple(_full_bshd(value, rank, world_size) for value in inputs[:2])
        k, k_scale = mxfp6_k_view(payloads[1], scales[1], 1, seq_full, hl)
        actual = mha_v4_packed(
            payloads[0].view(1, seq_full, hl, 96),
            k,
            payloads[2].view(torch.float8_e4m3fn).view(1, seq_full, hl, 128),
            scales[0].view(1, seq_full, hl, 4),
            k_scale,
            scales[2],
            AttentionFormat.MXFP6,
            AttentionFormat.MXFP6,
            AttentionFormat.FP8,
            AttentionScaleMode.E8M0_PER_1X32,
            AttentionScaleMode.E8M0_PER_1X32,
            AttentionScaleMode.F32_PER_CHANNEL,
            softmax_scale=0.125,
        )
        expected = mha_v4(
            *full_qk,
            full_v,
            AttentionFormat.MXFP6,
            AttentionFormat.MXFP6,
            AttentionFormat.FP8,
            softmax_scale=0.125,
        )
        _exact(actual, expected, "e4m3_pc packed/raw f6f8 attention")
    # Zero inputs give zero payload; nonzero inputs below 1e-12 use the clamped
    # scale but need not give zero payload. Runs after the attention check because
    # submissions alias two-deep parity buffers, and a further submit would
    # overwrite the call-3 buffers the consumer reads.
    for label, fill in (("all-zero", None), ("tiny-amax", 1.0e-14)):
        tiny = torch.zeros_like(inputs[2])
        if fill is not None:
            tiny[..., 7] = fill
        expected_payload, expected_scales = quantize_v_fp8(
            _full_bshd(tiny, rank, world_size)
        )
        tiny_payloads, tiny_scales = _submit_roles(op, (inputs[0], inputs[1], tiny))
        torch.cuda.synchronize()
        _exact(
            tiny_payloads[2],
            expected_payload.view(torch.uint8).flatten(),
            f"e4m3_pc {label} payload",
        )
        _exact(tiny_scales[2], expected_scales, f"e4m3_pc {label} scales")
    return op, lambda: _submit_roles(op, inputs)


def _build_check(recipe, rank, world_size, heads, sequence, device, op_cls):
    args = (rank, world_size, heads, sequence, device, op_cls)
    if recipe == "bf16":
        return _check_bf16(*args)
    if recipe.startswith("native-"):
        return _check_native(*args, recipe[len("native-") :])
    if recipe.startswith("packed-"):
        return _check_packed(*args, recipe[len("packed-") :])
    if recipe == "fp6p-mxfp6_p-tail":
        return _check_fp6_p_v_tail(rank, world_size, device, op_cls)
    if recipe.startswith("fp6p-"):
        return _check_fp6_p_v(*args, recipe[len("fp6p-") :])
    if recipe.startswith("v4-consumer-"):
        return _check_v4_consumer(*args, recipe[len("v4-consumer-") :])
    return {
        "hadamard": _check_hadamard,
        "reuse": _check_reuse,
        "e4m3_pc": _check_e4m3_pc,
    }[recipe](*args)


_DEFAULT_BLOCKS = 128  # AttentionA2AIntraNodeOp default block_num
_OVERSUBSCRIBED_BLOCKS = 4096
_OVERSUBSCRIBED_RECIPE = "bf16"


@benchmark()
def test_a2a(world_size, recipe, sequence, heads, blocks):
    """Check one recipe against its reference, then time the exchange itself."""
    _STATS.err = 0.0
    failure = None
    keep = exchange = None
    try:
        keep, exchange = _build_check(
            recipe, _CTX.rank, world_size, heads, sequence, _CTX.device, _CTX.op_cls
        )
    except Exception as exc:  # noqa: BLE001
        failure = exc
    # Ranks must agree on the verdict before any benchmark launch: the exchange
    # waits on every peer, so one rank tearing down on a failed check would leave
    # the rest spinning in the drain handshake forever.
    flags = torch.zeros(world_size, dtype=torch.int32)
    flags[_CTX.rank] = failure is not None
    dist.all_reduce(flags, group=_CTX.cpu_group)
    failed = flags.nonzero().flatten().tolist()
    if failed:
        if failure is not None:
            raise failure
        raise RuntimeError(
            f"{recipe} s={sequence} h={heads}: check failed on rank(s) {failed}"
        )
    # Bytes each rank contributes: Q, K and V in BF16. The transport does no
    # arithmetic, so there is no TFLOPS column.
    nbytes = 3 * sequence * heads * 128 * 2
    out, us = run_perftest(exchange, num_iters=20, use_cuda_event=True)
    # Every rank passed the check, so every rank closes, as close() requires.
    for op in keep if isinstance(keep, tuple) else (keep,):
        op.close()
    del keep, exchange, out
    gc.collect()
    return {
        "gfx": _CTX.gfx,
        "inbox": _CTX.inbox_memory,
        "a2a us": us,
        "a2a TB/s": nbytes / us / 1e6,
        "a2a err": _STATS.err,
    }


def _run_rank(
    rank,
    world_size,
    port,
    recipes,
    sequences,
    heads_list,
    valid_kv_len,
    inbox_memory,
    extras,
):
    _CTX.valid_kv_len = valid_kv_len
    os.environ.setdefault("MORI_SHMEM_HEAP_SIZE", "12G")
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    from aiter.ops.flydsl.attention_a2a_intranode import AttentionA2AIntraNodeOp
    from aiter.ops.flydsl.comm_collectives_host_shared import resolve_inbox_flags

    # Only the uncached (MoRI heap) path needs MoRI.
    _CTX.inbox_memory = resolve_inbox_flags(inbox_memory, world_size)[1]
    ms = None
    if _CTX.inbox_memory == "uncached":
        import mori.shmem as ms

    dist.init_process_group(
        "cpu:gloo,cuda:nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        device_id=device,
    )
    try:
        cpu_group = dist.new_group(backend="gloo")
        if ms is not None:
            torch._C._distributed_c10d._register_process_group("mori", cpu_group)
            ms.shmem_torch_process_group_init("mori")
        gfx = get_gfx()
        _CTX.rank, _CTX.device, _CTX.gfx = rank, device, gfx
        _CTX.cpu_group = cpu_group
        _CTX.fp8_dtype, _CTX.fp8_max = (
            (torch.float8_e4m3fnuz, 240.0)
            if gfx == "gfx942"
            else (torch.float8_e4m3fn, 448.0)
        )
        rows = []
        _CTX.op_cls = functools.partial(
            AttentionA2AIntraNodeOp, group=cpu_group, inbox_memory=inbox_memory
        )
        if extras:
            # API and failure checks (--full): rejected inputs, ranks that
            # disagree, bad construction, outputs outliving the op, one rank
            # failing to allocate.
            _check_valid_kv_rejections(rank, world_size, _CTX.op_cls)
            _check_group_disagreement(rank, world_size, _CTX.op_cls)
            _check_negative_construction(rank, world_size, _CTX.op_cls)
            _check_outputs_outlive_op(rank, world_size, device, _CTX.op_cls)
            _check_rank_local_alloc_failure(rank, world_size, _CTX.op_cls)
        for recipe, sequence, heads in itertools.product(
            recipes, sequences, heads_list
        ):
            if _supported(recipe, world_size, sequence, heads, gfx, sequences[0]):
                rows.append(
                    test_a2a(world_size, recipe, sequence, heads, _DEFAULT_BLOCKS)
                )
        # Forward-progress coverage (--full): waits only read flags from an
        # earlier launch, so a grid far beyond co-residency (256 CUs on gfx950)
        # must still finish. One cheap case; skipped when the sweep excludes bf16.
        if (
            extras
            and _OVERSUBSCRIBED_RECIPE in recipes
            and _supported(
                _OVERSUBSCRIBED_RECIPE,
                world_size,
                sequences[0],
                heads_list[0],
                gfx,
                sequences[0],
            )
        ):
            _CTX.op_cls = functools.partial(
                AttentionA2AIntraNodeOp,
                group=cpu_group,
                inbox_memory=inbox_memory,
                block_num=_OVERSUBSCRIBED_BLOCKS,
            )
            rows.append(
                test_a2a(
                    world_size,
                    _OVERSUBSCRIBED_RECIPE,
                    sequences[0],
                    heads_list[0],
                    _OVERSUBSCRIBED_BLOCKS,
                )
            )
        return rows, _STATS.checks
    finally:
        try:
            if ms is not None:
                ms.shmem_finalize()
        finally:
            dist.destroy_process_group()


def _run_world(
    world_size, recipes, sequences, heads_list, valid_kv_len, inbox_memory, extras
):
    visible = torch.cuda.device_count()
    if visible < world_size:
        aiter.logger.warning(
            "requires %d visible GPUs, found %d; skipping", world_size, visible
        )
        return [], 0
    port = _free_port()
    with get_context("spawn").Pool(processes=world_size) as pool:
        results = pool.starmap(
            _run_rank,
            [
                (
                    rank,
                    world_size,
                    port,
                    recipes,
                    sequences,
                    heads_list,
                    valid_kv_len,
                    inbox_memory,
                    extras,
                )
                for rank in range(world_size)
            ],
        )
    return results[0][0], sum(checks for _, checks in results)


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description=__doc__,
    )
    add_multigpu_args(
        parser, tp_choices=(2, 4, 8), dtypes=None, tp_flags=("-w", "--world-sizes")
    )
    parser.add_argument(
        "-r",
        "--recipes",
        type=str,
        nargs="*",
        choices=RECIPES,
        default=list(RECIPES),
        help="transport recipe (codec pair and check) to run",
    )
    parser.add_argument(
        "-s",
        "--sequences",
        type=int,
        nargs="*",
        default=None,
        help="per-rank sequence lengths. Default: 1184; with --full, "
        f"{SEQUENCES} (FP6-P %%32: 1184, 1888; %%64 control: 1152; e4m3_pc tile "
        "tail: 1200)",
    )
    parser.add_argument(
        "--heads",
        type=int,
        nargs="*",
        default=None,
        help="total head counts (Wan2.2 deploys 40). Default: 40; with --full, 8 and 40",
    )
    parser.add_argument(
        "--valid-kv-len",
        type=int,
        default=None,
        help="compact K/V length for v4-consumer recipes; Q retains the padded length",
    )
    parser.add_argument(
        "--inbox-memory",
        choices=INBOX_MEMORY_MODES,
        default="auto",
        help="memory type of the peer-written buffers (auto: uncached on xGMI,\n"
        "fine-grained on PCIe); only uncached needs MoRI",
    )
    args = parser.parse_args()
    if args.valid_kv_len is not None and any(
        not recipe.startswith("v4-consumer-") for recipe in args.recipes
    ):
        parser.error("--valid-kv-len requires only v4-consumer recipes")
    if not torch.cuda.is_available() or get_gfx() not in SUPPORTED_GFX:
        aiter.logger.warning("attention A2A needs gfx942 or gfx950; skipping")
        return 0
    tps, _ = resolve_multigpu_args(args)
    heads = args.heads or ([8, 40] if args.full else [40])
    sequences = args.sequences or (SEQUENCES if args.full else SEQUENCES[:1])
    rows, checks = [], 0
    for world_size in tps:
        world_rows, world_checks = _run_world(
            world_size,
            args.recipes,
            sequences,
            heads,
            args.valid_kv_len,
            args.inbox_memory,
            args.full,
        )
        rows += world_rows
        checks += world_checks
    if args.full and args.inbox_memory == "auto":
        # Force the fine-grained IPC buffers that "auto" picks on PCIe hosts, so an
        # xGMI host covers that path too; one sequence and head count is enough.
        for world_size in tps:
            world_rows, world_checks = _run_world(
                world_size,
                args.recipes,
                sequences[:1],
                heads[:1],
                args.valid_kv_len,
                "finegrained",
                True,
            )
            rows += world_rows
            checks += world_checks
    df = pd.DataFrame(rows)
    aiter.logger.info(
        "attention A2A summary (markdown):\n%s", df.to_markdown(index=False)
    )
    print(f"completed rows={len(rows)} checks={checks} failures=0", flush=True)
    return 0


if __name__ == "__main__":
    freeze_support()
    raise SystemExit(main())
