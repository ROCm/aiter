# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""
Pool MHA v4's packed MXFP4 and MXFP6 Q, K and FP6-P V along the sequence axis into one row per block
of tokens, for Sol-Attn's pooled operands where only the codes are at hand, as on a receiver of
Attention A2A's input hop: the mean of the dequantized values.

The packers rotate Q and K before quantizing (and fold the softmax multiplier into Q), so their
pooled means are in that rotated basis, which routing does not see: the proxy q_mean . k_mean is
invariant to a positive scale and to the shared orthogonal rotation.

K and V cross the custom op as their raw buffers, as for MHA v4's launch ops: a K or V view ends
before its last tile record does, and a CUDA-graph tree copies only a graph input's view extent.
"""

from __future__ import annotations

import functools

import torch
import triton

from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.triton._triton_kernels.attention.sol_attn_pool_mx import (
    MXFP4_TILE_BYTES,
    MXFP4_V_SCALE_TILE_BYTES,
    MXFP6_K_TILE_BYTES,
    MXFP6_V_SCALE_TILE_BYTES,
    MXFP6_V_TILE_BYTES,
    _sol_attn_pool_mx_qkv_kernel,
)
from aiter.ops.triton.utils.config_utils import load_config_json, resolve_config_dir

__all__ = ["packed_kv_records", "sol_attn_pool_mx_qkv"]

_HEAD_DIM = 128
_TILE_TOKENS = 128
# The formats sol_attn_pool_mx_qkv pools, by the code its kernel takes; 0 is an operand it skips.
_FORMATS = {None: 0, "mxfp4": 4, "mxfp6": 6}
# Bytes per token and head of a row-major Q, by format code.
_Q_ROW_BYTES = {4: _HEAD_DIM // 2, 6: _HEAD_DIM // 32 * 24}
# Bytes of a K or V tile record and the last dim of its producer's view, by operand and format code.
_RECORD_BYTES = {
    ("k", 4): MXFP4_TILE_BYTES,
    ("k", 6): MXFP6_K_TILE_BYTES,
    ("v", 4): MXFP4_TILE_BYTES,
    ("v", 6): MXFP6_V_TILE_BYTES,
}
_VIEW_WIDTH = {("k", 4): 64, ("k", 6): 96, ("v", 4): _HEAD_DIM, ("v", 6): _HEAD_DIM}
_V_SCALE_TILE_BYTES = {4: MXFP4_V_SCALE_TILE_BYTES, 6: MXFP6_V_SCALE_TILE_BYTES}


@functools.cache
def _launch(mxfp6: bool) -> tuple[int, int, int]:
    """(Q_ROWS, KV_ROWS, num_warps) of the launch, from this device's SOL_ATTN_POOL_MX file: its
    "mxfp6" entry when the launch pools an MXFP6 operand, its "mxfp4" entry otherwise. Q_ROWS and
    KV_ROWS are the tokens per step of a program's walk through its block. The gfx950 values were
    measured on MI355X at Wan2.2 I2V's shard (75k tokens, 5 heads); with an MXFP6 operand, 16 KV
    rows took f6f4's pooling from 57 to 37 us against 8."""
    path = f"{resolve_config_dir('attention', 'SOL_ATTN_POOL_MX')}/DEFAULT.json"
    entry = load_config_json(path)["mxfp6" if mxfp6 else "mxfp4"]
    return entry["Q_ROWS"], entry["KV_ROWS"], entry["num_warps"]


def _name(operand: str, code: int) -> str:
    fp6_p = "FP6-P " if operand == "v" else ""
    return f"{fp6_p}MXFP{code} {operand.upper()}"


def _check_codes(name: str, *tensors: torch.Tensor) -> None:
    for tensor in tensors:
        if tensor is None or tensor.dtype != torch.uint8 or not tensor.is_cuda:
            got = None if tensor is None else f"{tensor.dtype} on {tensor.device}"
            raise ValueError(
                f"{name}: MX codes and E8M0 scales are uint8 on a GPU, got {got}"
            )


def _check_aligned(name: str, tensor: torch.Tensor) -> None:
    """The kernels read codes as int32 words."""
    if any(stride % 4 for stride in tensor.stride()[:-1]):
        raise ValueError(
            f"{name} must step on 4-byte boundaries, got strides {tensor.stride()}"
        )
    # A traced tensor has no address; the eager call checks it.
    if not torch.compiler.is_compiling() and tensor.data_ptr() % 4:
        raise ValueError(
            f"{name} must start on a 4-byte boundary, got address {tensor.data_ptr():#x}"
        )


def _check_q(q: torch.Tensor, q_scale: torch.Tensor, code: int) -> None:
    name = f"MXFP{code} Q"
    _check_codes(name, q, q_scale)
    row = _Q_ROW_BYTES[code]
    if q.dim() != 4 or q.shape[-1] != row or q.stride(-1) != 1:
        raise ValueError(
            f"{name} must be (batch, seqlen, heads, {row}) bytes with a contiguous last dim, got "
            f"{tuple(q.shape)} with strides {q.stride()}"
        )
    _check_aligned(name, q)
    if tuple(q_scale.shape) != (*q.shape[:3], _HEAD_DIM // 32):
        raise ValueError(
            f"{name} scale must be {(*q.shape[:3], 4)}, got {tuple(q_scale.shape)}"
        )


def _check_records(name: str, raw: torch.Tensor, size: int) -> None:
    _check_codes(name, raw)
    if raw.dim() != 1 or raw.stride(0) != 1:
        raise ValueError(
            f"{name} must be its producer's raw buffer, a contiguous 1-D uint8 tensor (see "
            f"packed_kv_records), got {tuple(raw.shape)} with strides {raw.stride()}"
        )
    _check_aligned(name, raw)
    if raw.numel() < size:
        raise ValueError(
            f"{name} must hold its {size} bytes of tile records, got {raw.numel()}"
        )


def _check_kv_block(block: int) -> None:
    if block not in (64, _TILE_TOKENS):
        raise ValueError(
            f"packed MX K/V pool in blocks of 64 or 128 tokens, got {block}"
        )


def _check_q_block(block: int) -> None:
    if block < 1 or block & (block - 1):
        raise ValueError(f"MX Q pools in power-of-two blocks, got {block}")


def packed_kv_records(x: torch.Tensor, operand: str, fmt: str) -> torch.Tensor:
    """
    The tile records under MHA v4's view `x` of a packed K or FP6-P V (`operand` "k" or "v") in
    `fmt` "mxfp4" or "mxfp6", as sol_attn_pool_mx_qkv takes them: the batch * heads * tiles
    records from the view's first byte, as a 1-D uint8 tensor. x must be the producer's view
    (mxfp4_k_view, mxfp6_k_view, mxfp4_v_view or quantize_v_mxfp6_fp6_p's), starting at a batch's
    first record of a buffer that holds all of them.
    """
    if operand not in ("k", "v") or fmt not in ("mxfp4", "mxfp6"):
        raise ValueError(
            f"packed K/V records are of operand 'k' or 'v' in 'mxfp4' or 'mxfp6', got "
            f"{operand!r} and {fmt!r}"
        )
    code = _FORMATS[fmt]
    name = _name(operand, code)
    _check_codes(name, x)
    width = _VIEW_WIDTH[operand, code]
    if x.dim() != 4 or x.shape[-1] != width:
        raise ValueError(
            f"{name} must be its producer's (batch, seqlen, heads, {width}) view, got "
            f"{tuple(x.shape)}"
        )
    batch, seqlen, heads, _ = x.shape
    record = _RECORD_BYTES[operand, code]
    tiles = triton.cdiv(seqlen, _TILE_TOKENS)
    batch_bytes = heads * tiles * record
    expected = (batch_bytes, record // _TILE_TOKENS, tiles * record, 1)
    if x.stride() != expected:
        raise ValueError(
            f"{name} must be its producer's view, strides {expected}, got {x.stride()}"
        )
    size = batch * batch_bytes
    # Dynamo traces neither storage_offset() nor the storage; the eager call checks them.
    if not torch.compiler.is_compiling():
        offset = x.storage_offset()
        if offset % batch_bytes:
            raise ValueError(
                f"{name} must start at a batch's first tile record: its storage offset {offset} "
                f"is not a multiple of {batch_bytes} bytes"
            )
        held = x.untyped_storage().nbytes() - offset
        if held < size:
            raise ValueError(
                f"{name}'s buffer must hold its {batch * heads * tiles} tile records of {record} "
                f"bytes from the view's first byte ({size} bytes), got {held}"
            )
    return x.as_strided((size,), (1,))


def sol_attn_pool_mx_qkv(
    q: torch.Tensor | None,
    k: torch.Tensor | None,
    v: torch.Tensor | None,
    q_scale: torch.Tensor | None,
    k_scale: torch.Tensor | None,
    v_scale: torch.Tensor | None,
    q_block: int,
    kv_block: int,
    *,
    kv_shape: tuple[int, int, int] | None = None,
    q_format: str | None = "mxfp4",
    k_format: str | None = "mxfp4",
    v_format: str | None = "mxfp4",
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """
    The mean of the dequantized values of MHA v4's packed Q over each `q_block` tokens and of its
    K and FP6-P V over each `kv_block` (64 or 128) tokens, in one launch: fp32 (batch,
    ceil(seqlen / block), heads, 128) each, a short last block divided by its real token count.
    Each operand in its format, "mxfp4" or "mxfp6", or None for one pooled elsewhere, whose
    tensors are not read and whose mean is None.

    - q: a row-major Q as quantize_mxfp4_q or quantize_mxfp6_q packs it, (batch, seqlen_q,
      heads_q, 64 or 96) bytes on 4-byte boundaries; q_scale its (batch, seqlen_q, heads_q, 4)
      E8M0 scales.
    - k, v: the raw buffers of the K and FP6-P V as quantize_mxfp4_k, quantize_mxfp6_k,
      quantize_v_mxfp4_fp6_p and quantize_v_mxfp6_fp6_p pack them, 1-D uint8 holding the batch *
      heads * tiles 128-token tile records (packed_kv_records takes them from under a view);
      kv_shape their (batch, seqlen, heads).
    - k_scale: an MXFP4 K's (batch, seqlen, heads, 4) scales. An MXFP6 K's scales are in its
      tiles, and k_scale is not read.
    - v_scale: the V's contiguous (batch, heads, tiles * 512) scale records.

    The means are in the packers' basis: rotated, and Q scaled by any multiplier they folded in.
    gfx950 only.

    Under torch.compile this is a custom op, so that the kernel keeps Triton's own launch: Inductor
    recompiles a traced Triton kernel without the JIT's 32-bit pointer-range hints, and without
    them gfx950 addresses every load in 64 bits and this kernel spills (twice as slow in Wan).
    """
    codes = []
    for operand, fmt in (("q", q_format), ("k", k_format), ("v", v_format)):
        if fmt not in _FORMATS:
            raise ValueError(
                f"{operand}_format must be 'mxfp4', 'mxfp6' or None, got {fmt!r}"
            )
        codes.append(_FORMATS[fmt])
    q_code, k_code, v_code = codes
    if not any(codes):
        raise ValueError("sol_attn_pool_mx_qkv needs at least one operand to pool")
    batch = seqlen_q = heads_q = seqlen_kv = heads_kv = 0
    if q_code:
        _check_q(q, q_scale, q_code)
        _check_q_block(q_block)
        batch, seqlen_q, heads_q = q.shape[:3]
    if k_code or v_code:
        if kv_shape is None or len(kv_shape) != 3 or min(kv_shape) < 1:
            raise ValueError(
                f"pooling a packed K or V needs its kv_shape (batch, seqlen, heads), got "
                f"{kv_shape!r}"
            )
        kv_batch, seqlen_kv, heads_kv = kv_shape
        if q_code and kv_batch != batch:
            raise ValueError(
                f"Q and K/V must share the batch, got {batch} and {kv_batch}"
            )
        batch = kv_batch
        _check_kv_block(kv_block)
        tiles = triton.cdiv(seqlen_kv, _TILE_TOKENS)
        if k_code:
            _check_records(
                _name("k", k_code),
                k,
                batch * heads_kv * tiles * _RECORD_BYTES["k", k_code],
            )
        if k_code == 4:
            _check_codes("MXFP4 K scale", k_scale)
            if tuple(k_scale.shape) != (batch, seqlen_kv, heads_kv, _HEAD_DIM // 32):
                raise ValueError(
                    f"MXFP4 K scale must be {(batch, seqlen_kv, heads_kv, 4)}, got "
                    f"{tuple(k_scale.shape)}"
                )
        if v_code:
            name = _name("v", v_code)
            _check_records(
                name, v, batch * heads_kv * tiles * _RECORD_BYTES["v", v_code]
            )
            _check_codes(f"{name} scale", v_scale)
            expected = (batch, heads_kv, tiles * _V_SCALE_TILE_BYTES[v_code])
            if tuple(v_scale.shape) != expected or not v_scale.is_contiguous():
                raise ValueError(
                    f"{name} scale must be a contiguous {expected}, got {tuple(v_scale.shape)} "
                    f"with strides {v_scale.stride()}"
                )
    # The kernel takes a pointer for every operand; one it skips gets any tensor that is pooled.
    present = q if q_code else k if k_code else v
    tensors = [
        present if t is None else t for t in (q, k, v, q_scale, k_scale, v_scale)
    ]
    pool = _pool_qkv_op if torch.compiler.is_compiling() else _pool_qkv
    means = pool(
        *tensors,
        batch,
        seqlen_q,
        heads_q,
        seqlen_kv,
        heads_kv,
        q_block,
        kv_block,
        *codes,
    )
    return tuple([mean if code else None for mean, code in zip(means, codes)])


@torch.library.custom_op("aiter::sol_attn_pool_mx_qkv", mutates_args=())
def _pool_qkv_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    batch: int,
    seqlen_q: int,
    heads_q: int,
    seqlen_kv: int,
    heads_kv: int,
    q_block: int,
    kv_block: int,
    q_format: int,
    k_format: int,
    v_format: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _pool_qkv(
        q,
        k,
        v,
        q_scale,
        k_scale,
        v_scale,
        batch,
        seqlen_q,
        heads_q,
        seqlen_kv,
        heads_kv,
        q_block,
        kv_block,
        q_format,
        k_format,
        v_format,
    )


@_pool_qkv_op.register_fake
def _pool_qkv_op_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    batch: int,
    seqlen_q: int,
    heads_q: int,
    seqlen_kv: int,
    heads_kv: int,
    q_block: int,
    kv_block: int,
    q_format: int,
    k_format: int,
    v_format: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    def mean(code: int, seqlen: int, heads: int, block: int) -> torch.Tensor:
        if not code:
            return q.new_empty((0,), dtype=torch.float32)
        blocks = triton.cdiv(seqlen, block)
        return q.new_empty((batch, blocks, heads, _HEAD_DIM), dtype=torch.float32)

    return (
        mean(q_format, seqlen_q, heads_q, q_block),
        mean(k_format, seqlen_kv, heads_kv, kv_block),
        mean(v_format, seqlen_kv, heads_kv, kv_block),
    )


def _pool_qkv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    batch: int,
    seqlen_q: int,
    heads_q: int,
    seqlen_kv: int,
    heads_kv: int,
    q_block: int,
    kv_block: int,
    q_format: int,
    k_format: int,
    v_format: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    arch = get_gfx_runtime()
    if arch != "gfx950":
        raise RuntimeError(
            f"sol_attn_pool_mx_qkv decodes MX codes with gfx950 instructions, got {arch}"
        )
    device = (q if q_format else k if k_format else v).device
    q_blocks = triton.cdiv(seqlen_q, q_block) if q_format else 0
    kv_blocks = triton.cdiv(seqlen_kv, kv_block) if k_format or v_format else 0
    q_programs = batch * q_blocks * heads_q
    kv_programs = batch * kv_blocks * heads_kv
    k_programs = kv_programs if k_format else 0
    v_programs = kv_programs if v_format else 0

    def mean(code: int, blocks: int, heads: int) -> torch.Tensor:
        # A custom op's outputs may not alias each other, so each skipped one gets its own.
        shape = (batch, blocks, heads, _HEAD_DIM) if code else (0,)
        return torch.empty(shape, dtype=torch.float32, device=device)

    q_mean = mean(q_format, q_blocks, heads_q)
    k_mean = mean(k_format, kv_blocks, heads_kv)
    v_mean = mean(v_format, kv_blocks, heads_kv)
    present = q_mean if q_format else k_mean if k_format else v_mean
    q_rows, kv_rows, num_warps = _launch(6 in (q_format, k_format, v_format))
    _sol_attn_pool_mx_qkv_kernel[(q_programs + k_programs + v_programs,)](
        q,
        q_scale,
        q_mean if q_format else present,
        k,
        k_scale,
        k_mean if k_format else present,
        v,
        v_scale,
        v_mean if v_format else present,
        seqlen_q,
        seqlen_kv,
        heads_q,
        heads_kv,
        q_blocks,
        kv_blocks,
        triton.cdiv(seqlen_kv, _TILE_TOKENS),
        q_programs,
        k_programs,
        *(q.stride()[:3] if q_format else (0, 0, 0)),
        *(q_scale.stride() if q_format else (0, 0, 0, 0)),
        *(k_scale.stride() if k_format == 4 else (0, 0, 0, 0)),
        Q_FORMAT=q_format,
        K_FORMAT=k_format,
        V_FORMAT=v_format,
        Q_BLOCK=q_block,
        KV_BLOCK=kv_block,
        Q_ROWS=min(q_block, q_rows) if q_format else 1,
        KV_ROWS=kv_rows,
        num_warps=num_warps,
    )
    return q_mean, k_mean, v_mean
