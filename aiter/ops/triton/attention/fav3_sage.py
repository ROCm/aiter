# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import os

import torch
import triton

import aiter
from aiter.ops.triton._triton_kernels.attention.fav3_sage_attention import (
    map_dims,
    sage_fwd,
)
from aiter.ops.triton.quant.sage_attention_quant_wrappers import sage_quant
from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.config_utils import (
    AITER_TRITON_CONFIGS_PATH,
    load_config_json,
    resolve_config_dir,
)

_CONFIG_NAME = "FAV3_SAGE"
# Arches with no tuned fav3_sage table of their own read the gfx942 file
_FALLBACK_ARCH = "gfx942"


_GFX11_FLYDSL_ENV = "AITER_SAGE_GFX11_FLYDSL"
# gfx11 parts the FlyDSL Sage kernel was measured on (Radeon Pro W7900, Radeon 8060S).
_GFX11_FLYDSL_ARCHS = ("gfx1100", "gfx1151")
_GFX11_LDS_BYTES = 64 * 1024


def _gfx11_kernel_options(config, causal, head_dim, kv_heads) -> dict:
    """Per-part build options of the gfx11 FlyDSL kernel beyond the table's tiles.

    Non-causal calls walk one head at a time in the block order, which keeps a
    head's K / V in the cache while its query blocks run (1 x 32760 x 12 x 128:
    82.6 against 92.1 ms on gfx1100, 176.6 against 188.4 ms on gfx1151; neutral
    at 16384 and below). Causal calls keep all heads interleaved: their heavy
    diagonal blocks then spread over the machine (0.56 against 0.66 ms at
    1 x 4117 x 8 on gfx1100). gfx1100 (96 CUs) also takes a single LDS buffer,
    so two workgroups share a CU, and ``waves_per_eu`` 4 (0.92 against 0.96 ms
    at 1 x 4096 x 8 x 128); gfx1151 keeps the double-buffered tiles and the
    table's ``waves_per_eu``, and at head dim 64 with K rows of 3 KB and more
    (48 K / V heads and up) runs 16 waves per workgroup, two of the table's
    128-row Q scale blocks, which halves the K / V tile traffic: with 8 waves
    those shapes fall from 35 to 29 TFLOPS (1 x 8192 x 48 x 64: 28.0 against
    23.8 ms; 1 x 17776 x 48 x 64: 156.5 against 118.4; 64 heads 34.1 against
    31.8), while 6 to 40 and 56 heads, batch 2 x 24 heads and head dim 128 run
    8 waves at full speed, 1 to 3% faster than 16.
    """
    head_group = None if causal else 1
    if arch_info.get_arch() == "gfx1100":
        return {"double_buffer": False, "waves_per_eu": 4, "head_group": head_group}
    blkq = int(config["BLOCK_M"])
    wide = (
        head_dim <= 64
        and kv_heads * head_dim >= 3072
        and (256 % blkq == 0 or blkq % 256 == 0)
    )
    return {
        "double_buffer": True,
        "waves_per_eu": int(config.get("waves_per_eu", 1)),
        "head_group": head_group,
        "num_waves": 16 if wide else None,
    }


def _gfx11_flydsl_route(
    v,
    q_descale,
    k_descale,
    bias,
    causal,
    window_size,
    layout,
    use_block_sparse,
    head_size_qk,
    head_size_v,
    seqlen_q,
    seqlen_k,
    block_m,
    block_n,
) -> bool:
    """True when the gfx11 FlyDSL Sage kernel serves this call.

    It takes bshd int8 Q and K with a 16-bit V (any strides; the kernel gets
    contiguous copies), equal head dims (a power of two, at least 16), optional
    causal self-attention and GQA, with or without the LSE output; no bias,
    sliding window or block-sparse LUT. A 16-bit V is passed through unscaled
    by ``sage_quant``, so ``v_descale`` is not applied.
    """
    if arch_info.get_arch() not in _GFX11_FLYDSL_ARCHS:
        return False
    if os.environ.get(_GFX11_FLYDSL_ENV, "1") == "0":
        return False
    if bias is not None or tuple(window_size) != (-1, -1) or use_block_sparse:
        return False
    if layout != "bshd" or v.dtype not in (torch.float16, torch.bfloat16):
        return False
    if head_size_qk != head_size_v or head_size_qk % 16 or head_size_qk < 16:
        return False
    if head_size_qk & (head_size_qk - 1):
        return False
    if seqlen_q < 1 or seqlen_k < 1 or (causal and seqlen_q != seqlen_k):
        return False
    if block_m % 16 or not 16 <= block_m <= 512 or block_n % 16:
        return False
    if q_descale.dtype != torch.float32 or k_descale.dtype != torch.float32:
        return False
    from aiter.ops.flydsl.kernels.sage_attn_gfx11 import sage_lds_bytes

    return sage_lds_bytes(head_size_qk, block_n, False) <= _GFX11_LDS_BYTES


def _gfx11_fast_path(
    layout,
    v_dtype,
    head_dim,
    head_dim_v,
    causal,
    seqlen_q,
    seqlen_k,
    window_size,
    use_block_sparse,
    q_smooth,
    hadamard_rotation,
    block_m,
    block_n,
) -> bool:
    """True when gfx11 quantizes with ``sage_quant_gfx11`` and runs the FlyDSL
    kernel directly: the conditions of ``_gfx11_flydsl_route`` evaluated before
    quantization (no Q smoothing or Hadamard rotation)."""
    if arch_info.get_arch() not in _GFX11_FLYDSL_ARCHS:
        return False
    if os.environ.get(_GFX11_FLYDSL_ENV, "1") == "0":
        return False
    if q_smooth or hadamard_rotation or use_block_sparse:
        return False
    if tuple(window_size) != (-1, -1) or layout != "bshd":
        return False
    if v_dtype not in (torch.float16, torch.bfloat16) or head_dim != head_dim_v:
        return False
    if head_dim % 16 or head_dim < 16 or head_dim & (head_dim - 1):
        return False
    if seqlen_q < 1 or seqlen_k < 1 or (causal and seqlen_q != seqlen_k):
        return False
    if block_m % 16 or not 16 <= block_m <= 512 or block_n % 16:
        return False
    from aiter.ops.flydsl.kernels.sage_attn_gfx11 import sage_lds_bytes

    return sage_lds_bytes(head_dim, block_n, False) <= _GFX11_LDS_BYTES


def _load_sage_fwd_tables() -> dict[str, dict]:
    """Every shipped FAV3_SAGE table, keyed by architecture.

    Read once, at import. ``get_sage_fwd_configs()`` is traced by Dynamo under
    ``torch.compile(fullgraph=True)`` -- see
    op_tests/triton_tests/attention/test_fav3_sage_compile.py -- and Dynamo
    cannot trace the ``open()`` inside ``load_config_json()``. Its ``lru_cache``
    does not help either: Dynamo ignores the wrapper and traces the function
    body. So the read has to happen off the traced path, leaving
    ``get_sage_fwd_configs()`` a plain dict lookup.

    Every arch is loaded rather than just the running one, so the running
    architecture is not baked into import-time state.
    """
    tables = {}
    for entry in sorted(os.scandir(AITER_TRITON_CONFIGS_PATH), key=lambda e: e.name):
        if not entry.is_dir():
            continue
        cfg_dir = resolve_config_dir(
            "attention", _CONFIG_NAME, backend="triton", arch=entry.name
        )
        table = load_config_json(f"{cfg_dir}/DEFAULT.json", required=False)
        if table is not None:
            tables[entry.name] = table

    # get_sage_fwd_configs() falls back to this table for every arch that ships
    # none of its own, and dict.get() evaluates its default eagerly, so a
    # missing gfx942 file would raise KeyError on *every* arch rather than only
    # the untuned ones. Fail here instead, naming the file that is absent.
    assert _FALLBACK_ARCH in tables, (
        f"no {_CONFIG_NAME} table for the fallback architecture "
        f"{_FALLBACK_ARCH!r}: expected "
        f"{resolve_config_dir('attention', _CONFIG_NAME, backend='triton', arch=_FALLBACK_ARCH)}"
        "/DEFAULT.json"
    )
    return tables


_SAGE_FWD_TABLES = _load_sage_fwd_tables()


def get_sage_fwd_configs(
    block_m: int | None = None,
    block_n: int | None = None,
    *,
    a3_tuned: bool = False,
):
    """Return Triton launch config for fav3_sage ``sage_fwd``.

    Default behaviour is unchanged from upstream aiter (gfx942: num_warps=8, etc.).

    Set ``a3_tuned=True`` to opt into MI308/gfx942 perf tuning for 128/64 tiles
    (num_warps=4, waves_per_eu=2). Numerics match the default launch params;
    use this when long sequences (e.g. Qwen edit ~8400 tokens) are register-bound.
    """
    config = _SAGE_FWD_TABLES.get(
        arch_info.get_arch(), _SAGE_FWD_TABLES[_FALLBACK_ARCH]
    )
    # The tables are shared module state; copy before mutating.
    base = dict(config["fwd"])
    if block_m is not None:
        base["BLOCK_M"] = block_m
    if block_n is not None:
        base["BLOCK_N"] = block_n

    # Optional MI308/gfx942 perf preset; off by default so callers keep upstream behaviour.
    if a3_tuned:
        base.update(config["fwd_a3_tuned"])
    return base


class _FAv3SageWrapperFunc(torch.autograd.Function):
    """
    Sage Attention v1 wrapper that maintains high-precision inputs/outputs.

    This wrapper allows users to pass BF16/FP32 tensors and automatically handles
    the quantization internally, maintaining backward compatibility with
    high-precision training workflows.

    Forward: BF16/FP32 -> Int8 (Q & K) + FP8 or 16-bit V -> sage_attn -> FP32 output
    Backward: not supported yet
    """

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        softmax_scale: float | None,
        causal: bool,
        window_size: tuple[int, int],
        attention_chunk: int,
        softcap: float,
        deterministic: bool,
        sm_margin: int,
        return_lse: bool = True,
        layout: str = "bshd",
        config: dict | None = None,
        block_lut: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        smooth_k: bool = True,
        q_smooth: bool = False,
        hadamard_rotation: bool = False,
        R: torch.Tensor | None = None,
        BLOCK_R: int | None = None,
        v_dtype: torch.dtype | None = None,
    ):
        # 1. Dimension Mapping & Config Setup
        bshd_map = [0, 1, 2, 3] if layout == "bshd" else [0, 2, 1, 3]
        batch, seqlen_q, num_q_heads, head_dim = map_dims(q.shape, bshd_map)
        _, seqlen_k, num_kv_heads, _ = map_dims(k.shape, bshd_map)

        if config is None:
            config = get_sage_fwd_configs()

        BLKQ, BLKK = config["BLOCK_M"], config["BLOCK_N"]
        num_q_blocks = (seqlen_q + BLKQ - 1) // BLKQ
        num_k_blocks = (seqlen_k + BLKK - 1) // BLKK

        if block_lut is not None:
            kv_block_indices, lut_start, lut_count = block_lut
            use_block_sparse = True
            if causal or window_size != (-1, -1):
                raise NotImplementedError(
                    "The Triton block-sparse attention path selected by block_lut "
                    "does not support causal or sliding-window masking; "
                    "require causal=False and window_size=(-1, -1)."
                )
        else:
            kv_block_indices = lut_start = lut_count = None
            use_block_sparse = False

        # 2. Validation: Early Exit for unsupported features
        if attention_chunk not in (0, 1):
            raise NotImplementedError("attention_chunk > 1 not supported (0 or 1 only)")
        if softcap != 0.0 or sm_margin != 0:
            raise NotImplementedError(
                "softcap/sm_margin not supported in FP8 high-precision API"
            )

        if (q.requires_grad or k.requires_grad or v.requires_grad) and not return_lse:
            raise ValueError(
                "return_lse must be True during training (requires_grad=True)"
            )

        # 3. Quantization
        # Note: softmax_scale is integrated into quantization descaling
        softmax_scale = softmax_scale or (head_dim**-0.5)
        if v_dtype is None:
            # Without FP8 matrix cores (RDNA3), Triton converts FP8 V to FP16
            # in software. Keep V in FP16 there: it is faster and more accurate.
            v_dtype = aiter.dtypes.fp8 if arch_info.is_fp8_avail() else torch.float16
        if v_dtype in (torch.float16, torch.bfloat16):
            v_dtype_max = None  # V is passed through, not scaled
        elif v_dtype.is_floating_point and v_dtype.itemsize == 1:
            v_dtype_max = torch.finfo(v_dtype).max
        else:
            raise ValueError(f"v_dtype must be FP8, FP16 or BF16, got {v_dtype}")

        if _gfx11_fast_path(
            layout,
            v_dtype,
            head_dim,
            v.shape[-1],
            causal,
            seqlen_q,
            seqlen_k,
            window_size,
            use_block_sparse,
            q_smooth,
            hadamard_rotation,
            BLKQ,
            BLKK,
        ):
            from aiter.ops.flydsl.sage_attn_gfx11 import flydsl_sage_attn_gfx11
            from aiter.ops.triton.quant.sage_quant_gfx11 import sage_quant_gfx11

            quant = sage_quant_gfx11(
                q,
                k,
                v,
                BLKQ=BLKQ,
                BLKK=BLKK,
                sm_scale=softmax_scale,
                smooth_k=smooth_k,
                v_dtype=v_dtype,
                return_lse=return_lse,
            )
            q_int8, q_descale, k_int8, k_descale, v_t = quant[:5]
            result = flydsl_sage_attn_gfx11(
                q_int8,
                q_descale,
                k_int8,
                k_descale,
                v_t,
                causal=causal,
                block_m=BLKQ,
                block_n=BLKK,
                **_gfx11_kernel_options(config, causal, head_dim, num_kv_heads),
                v_transposed=True,
                out_dtype=torch.bfloat16,
                return_lse=return_lse,
            )
            if return_lse:
                # The kernel's LSE is against the smoothed K; the quantization
                # returns the per-row term that shifts it back (see sage_quant).
                out, softmax_lse = result
                return out, softmax_lse + quant[5]
            return result
        sq_result = sage_quant(
            q,
            k,
            v,
            v_dtype,
            v_dtype_max,
            sm_scale=softmax_scale,
            BLKQ=BLKQ,
            BLKK=BLKK,
            layout=layout,
            smooth_k=smooth_k,
            q_smoothing=q_smooth,
            return_lse=return_lse,
            hadamard_rotation=hadamard_rotation,
            R=R,
            BLOCK_R=BLOCK_R,
        )
        q_int8, q_descale, k_int8, k_descale, v_out, v_descale = sq_result[:6]
        rest = sq_result[6:]
        delta_s = None
        sage_lse_delta = None
        if q_smooth:
            delta_s = rest[0]
            rest = rest[1:]
        if return_lse:
            sage_lse_delta = rest[0] if rest else None

        # 4. Verify Descale Shapes (Grouped scaling for GQA/MQA)
        num_q_blocks = (seqlen_q + BLKQ - 1) // BLKQ
        num_k_blocks = (seqlen_k + BLKK - 1) // BLKK

        expected_q_ds = (batch, num_q_heads, num_q_blocks)
        expected_k_ds = (batch, num_kv_heads, num_k_blocks)

        assert (
            q_descale.shape == expected_q_ds
        ), f"q_descale shape {q_descale.shape} != {expected_q_ds}"
        assert (
            k_descale.shape == expected_k_ds
        ), f"k_descale shape {k_descale.shape} != {expected_k_ds}"

        # 5. Execution
        out, softmax_lse = fav3_sage_func(
            q_int8,
            k_int8,
            v_out,
            q_descale,
            k_descale,
            v_descale,
            delta_s,
            softmax_scale,
            causal,
            window_size,
            attention_chunk,
            softcap,
            sm_margin,
            return_lse,
            layout,
            config,
            kv_block_indices=kv_block_indices,
            lut_start=lut_start,
            lut_count=lut_count,
            use_block_sparse=use_block_sparse,
        )

        if return_lse:
            # Recover the un-smoothed LSE. The kernel computed the LSE
            # against (K - k_mean); adding delta = sm_scale * Q . k_mean^T
            # shifts it back so it is consistent with a kernel call on the
            # un-smoothed K (required for correct ring-attention merging).
            if sage_lse_delta is not None:
                softmax_lse = softmax_lse + sage_lse_delta.to(softmax_lse.dtype)
            return out, softmax_lse

        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        return (
            None,  # q
            None,  # k
            None,  # v
            None,  # softmax_scale
            None,  # causal
            None,  # window_size
            None,  # attention_chunk
            None,  # softcap
            None,  # deterministic
            None,  # sm_margin
            None,  # return_lse
            None,  # layout
            None,  # config
            None,  # block_lut
            None,  # smooth_k
            None,  # q_smooth
            None,  # hadamard_rotation
            None,  # R
            None,  # BLOCK_R
            None,  # v_dtype
        )


def fav3_sage_wrapper_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    attention_chunk: int = 0,
    softcap: float = 0.0,
    deterministic: bool = False,
    sm_margin: int = 0,
    return_lse: bool = False,
    layout: str = "bshd",
    config: dict | None = None,
    block_lut: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    smooth_k: bool = True,
    q_smooth: bool = False,
    hadamard_rotation: bool = False,
    R: torch.Tensor | None = None,
    BLOCK_R: int | None = None,
    v_dtype: torch.dtype | None = None,
):
    """
    SageAttention v1 high-precision entry point.

    This function accepts high-precision (BF16/FP32) tensors and internally
    quantizes them to Int8/BF16 for computation. The output and gradients remain
    in high precision (FP32 for output, input dtype for gradients).

    This API is designed for seamless integration with existing training code
    that uses BF16/FP32 tensors, providing FP8 acceleration without requiring
    manual quantization.

    Args:
        q: Query tensor [batch, seqlen, num_q_heads, head_dim] (BF16/FP32)
        k: Key tensor [batch, seqlen, num_kv_heads, head_dim] (BF16/FP32)
        v: Value tensor [batch, seqlen, num_kv_heads, head_dim] (BF16/FP32)
        softmax_scale: Scaling factor for softmax (default: 1/sqrt(head_dim))
        causal: Whether to apply causal masking
        window_size: Sliding window attention size (left, right)
        attention_chunk: Chunking parameter (0 or 1 only)
        softcap: Softcapping value (not yet supported)
        deterministic: Whether to use deterministic backward (not yet supported)
        sm_margin: SM margin parameter (not yet supported)
        return_lse: return softmax_lse if True, otherwise return None
        layout: bshd or bhsd layout for the inputs
        config: Optional kernel configuration dict with keys BLOCK_M, BLOCK_N,
                waves_per_eu, PRE_LOAD_V, num_stages, num_warps
        block_lut: Optional ragged LUT for block-sparse attention,
                (kv_block_indices, lut_start, lut_count) from block_attn_mask_to_ragged_lut.
                When None, dense attention is used.
        smooth_k: Whether to apply k-smoothing to the K tensor (default: True)
        q_smooth: Apply per-block Q centering with delta_s bias correction (default: False)
        hadamard_rotation: Apply normalized Hadamard rotation to Q/K before INT8 quant
        R: Optional pre-built Hadamard matrix (BLOCK_R x BLOCK_R)
        BLOCK_R: Hadamard tile size when hadamard_rotation=True and R is None
        v_dtype: Type of V in the P*V product. With FP8 (``aiter.dtypes.fp8``)
                V is quantized with a per-channel scale. With FP16 or BF16, V
                is passed through without scaling (cast if needed). Default
                None: FP8 when the arch has FP8 (``arch_info.is_fp8_avail()``),
                otherwise FP16. The gfx942 table is sized for FP8 V; a 16-bit
                V there needs a smaller tile, e.g.
                ``config=get_sage_fwd_configs(block_n=64)``.

    Returns:
        out: Output tensor [batch, seqlen, num_q_heads, head_dim] or [batch, num_q_heads, seqlen, head_dim] (FP32)

    Note:
        - Supports GQA/MQA (num_q_heads != num_kv_heads)
        - Automatically handles grouped quantization for GQA/MQA queries
        - backward is not yet supported
        - softcap is not yet supported in FP8 mode
    """

    # Check that inputs are high precision
    assert q.dtype in [torch.float16, torch.bfloat16, torch.float32], (
        f"sage_attn_v1_func expects high-precision inputs (fp16/bf16/fp32), got q.dtype={q.dtype}. "
        f"If you already have Int8 tensors, use sage_attn_v1_func() with q_descale/k_descale parameters instead."
    )
    assert k.dtype in [torch.float16, torch.bfloat16, torch.float32], (
        f"sage_attn_v1_func expects high-precision inputs (fp16/bf16/fp32), got k.dtype={k.dtype}. "
        f"If you already have Int8 tensors, use sage_attn_v1_func() with q_descale/k_descale parameters instead."
    )
    assert v.dtype in [
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ], f"sage_attn_v1_func expects high-precision inputs (fp16/bf16/fp32), got v.dtype={v.dtype}. "

    if sm_margin != 0:
        raise NotImplementedError(
            "sm_margin != 0 not supported in Sage Attention v1 API"
        )

    return _FAv3SageWrapperFunc.apply(
        q,
        k,
        v,
        softmax_scale,
        causal,
        window_size,
        attention_chunk,
        softcap,
        deterministic,
        sm_margin,
        return_lse,
        layout,
        config,
        block_lut,
        smooth_k,
        q_smooth,
        hadamard_rotation,
        R,
        BLOCK_R,
        v_dtype,
    )


def fav3_sage_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_descale: torch.Tensor,
    k_descale: torch.Tensor,
    v_descale: torch.Tensor,
    bias: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    attention_chunk: int = 0,
    softcap: float = 0.0,
    sm_margin: int = 0,
    return_lse: bool = False,
    layout: str = "bshd",
    config: dict | None = None,
    kv_block_indices: torch.Tensor | None = None,
    lut_start: torch.Tensor | None = None,
    lut_count: torch.Tensor | None = None,
    use_block_sparse: bool = False,
):
    """
    SageAttention v1.

    Args:
        q: Query tensor [batch, seqlen, num_q_heads, head_dim] (int8)
        k: Key tensor [batch, seqlen, num_kv_heads, head_dim] (int8)
        v: Value tensor [batch, seqlen, num_kv_heads, head_dim] (BF16/FP16)
        q_descale: Descale factors for Q (float32)
        k_descale: Descale factors for K (float32)
        v_descale: Descale factors for V (float32)
        softmax_scale: Scaling factor for softmax (default: 1/sqrt(head_dim))
        causal: Whether to apply causal masking
        window_size: Sliding window attention size (left, right)
        attention_chunk: Chunking parameter (0 or 1 only)
        softcap: Softcapping value (not yet supported)
        sm_margin: SM margin parameter (not yet supported)
        return_lse: return softmax_lse if True, otherwise return None
        layout: bshd or bhsd layout for the inputs
        config: Optional kernel configuration dict with keys BLOCK_M, BLOCK_N,
                waves_per_eu, PRE_LOAD_V, num_stages, num_warps
        kv_block_indices: Optional ragged LUT for block-sparse attention.
        lut_start: Optional start index for the ragged LUT
        lut_count: Optional count of the ragged LUT
        use_block_sparse: Whether to use block-sparse attention

    Returns:
        out: Output tensor [batch, seqlen, num_q_heads, head_dim] or [batch, num_q_heads, seqlen, head_dim] (FP32)
    """

    # --- 1. Layout & Dimension Mapping ---
    # bshd: [0,1,2,3], bhsd: [0,2,1,3]
    bshd_map = [0, 1, 2, 3] if layout == "bshd" else [0, 2, 1, 3]

    batch, seqlen_q, nheads_q, head_size_qk = map_dims(q.shape, bshd_map)
    _, seqlen_k, nheads_k, _ = map_dims(k.shape, bshd_map)
    _, seqlen_v, nheads_v, head_size_v = map_dims(v.shape, bshd_map)

    # --- 2. Feature & Input Validation ---
    if attention_chunk not in (0, 1) or softcap != 0.0 or sm_margin != 0:
        raise NotImplementedError(
            "Feature (chunking/softcap/sm_margin) not supported in this API."
        )

    assert q.dtype == torch.int8 and k.dtype == torch.int8, "Q and K must be int8"
    assert seqlen_k == seqlen_v, f"K/V seqlen mismatch: {seqlen_k} vs {seqlen_v}"
    assert nheads_k == nheads_v, f"K/V head mismatch: {nheads_k} vs {nheads_v}"
    assert (
        nheads_q % nheads_k == 0
    ), f"GQA/MQA error: {nheads_q} not divisible by {nheads_k}"

    # --- 3. Configuration & Descale Setup ---
    if config is None:
        config = get_sage_fwd_configs()

    BLKQ, BLKK = config["BLOCK_M"], config["BLOCK_N"]
    num_q_blocks = (seqlen_q + BLKQ - 1) // BLKQ
    num_k_blocks = (seqlen_k + BLKK - 1) // BLKK

    assert q_descale.shape == (batch, nheads_q, num_q_blocks)
    assert k_descale.shape == (batch, nheads_k, num_k_blocks)
    if _gfx11_flydsl_route(
        v,
        q_descale,
        k_descale,
        bias,
        causal,
        window_size,
        layout,
        use_block_sparse,
        head_size_qk,
        head_size_v,
        seqlen_q,
        seqlen_k,
        BLKQ,
        BLKK,
    ):
        from aiter.ops.flydsl.sage_attn_gfx11 import flydsl_sage_attn_gfx11
        from aiter.ops.triton.quant.sage_quant_gfx11 import sage_v_transposed_gfx11

        # The kernel reads V as [batch, kv_heads, head_dim, padded seq] rows and
        # dense Q / K; sage_quant keeps the strides of non-dense inputs, so the
        # copies below are no-ops for the usual contiguous case.
        result = flydsl_sage_attn_gfx11(
            q.contiguous(),
            q_descale.contiguous(),
            k.contiguous(),
            k_descale.contiguous(),
            sage_v_transposed_gfx11(v, BLKK),
            causal=causal,
            block_m=BLKQ,
            block_n=BLKK,
            **_gfx11_kernel_options(config, causal, head_size_qk, nheads_k),
            v_transposed=True,
            out_dtype=torch.bfloat16,
            return_lse=return_lse,
        )
        return result if return_lse else (result, None)

    # --- 4. Output Allocation ---
    out_dtype = torch.bfloat16
    if layout == "thd":
        out = torch.zeros(
            (q.shape[0], q.shape[1], v.shape[-1]), dtype=out_dtype, device=q.device
        )
        softmax_lse = (
            torch.zeros((nheads_q, q.shape[0]), device=q.device, dtype=torch.float32)
            if return_lse
            else None
        )
    else:
        out_shape = (q.shape[0], q.shape[1], q.shape[2], v.shape[-1])
        out = torch.zeros(out_shape, dtype=out_dtype, device=q.device)
        softmax_lse = (
            torch.zeros(
                (batch, nheads_q, seqlen_q), device=q.device, dtype=torch.float32
            )
            if return_lse
            else None
        )

    # --- 5. Stride Extraction ---
    stride_qb, stride_qm, stride_qh, stride_qd = map_dims(q.stride(), bshd_map)
    stride_kb, stride_kn, stride_kh, stride_kd = map_dims(k.stride(), bshd_map)
    stride_vb, stride_vn, stride_vh, stride_vd = map_dims(v.stride(), bshd_map)
    stride_ob, stride_om, stride_oh, stride_od = map_dims(out.stride(), bshd_map)

    stride_lse_z, stride_lse_h, stride_lse_m = (
        softmax_lse.stride() if return_lse else (0, 0, 0)
    )
    stride_qsz, stride_qsh, stride_qsblk = q_descale.stride()
    stride_ksz, stride_ksh, stride_ksblk = k_descale.stride()
    stride_vsz, stride_vsh, _ = v_descale.stride()

    if bias is not None:
        USE_BIAS = True
        stride_bz, stride_bh, stride_bm, stride_bn = bias.stride()
    else:
        USE_BIAS = False
        stride_bz, stride_bh, stride_bm, stride_bn = 0, 0, 0, 0

    # --- 6. Padding & Metadata ---
    padded_d_model_qk = max(16, 1 << (head_size_qk - 1).bit_length())
    padded_d_model_v = max(16, 1 << (head_size_v - 1).bit_length())

    window_size_left, window_size_right = int(window_size[0]), int(window_size[1])
    use_sliding_window = window_size_left != -1 or window_size_right != -1

    if use_block_sparse:
        if kv_block_indices is None or lut_start is None or lut_count is None:
            raise ValueError(
                "kv_block_indices, lut_start, and lut_count must be provided "
                "when use_block_sparse=True"
            )
        if causal:
            raise NotImplementedError(
                "The Triton block-sparse attention path selected by block_lut "
                "does not support causal masking."
                "require causal=False."
            )
    else:
        kv_block_indices = torch.zeros(1, dtype=torch.int32, device=q.device)
        lut_start = torch.zeros(1, dtype=torch.int32, device=q.device)
        lut_count = torch.zeros(1, dtype=torch.int32, device=q.device)

    # --- 7. Kernel Launch ---
    def grid(META):
        return (triton.cdiv(seqlen_q, META["BLOCK_M"]), nheads_q, batch)

    sage_fwd[grid](
        q,
        k,
        v,
        bias,
        q_descale,
        k_descale,
        v_descale,
        stride_qsz,
        stride_qsh,
        stride_qsblk,
        stride_ksz,
        stride_ksh,
        stride_ksblk,
        stride_vsz,
        stride_vsh,
        softmax_lse,
        out,
        None,
        None,
        stride_qb,
        stride_qh,
        stride_qm,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_vd,
        stride_ob,
        stride_oh,
        stride_om,
        stride_od,
        stride_bz,
        stride_bh,
        stride_bm,
        stride_bn,
        0,
        0,  # stride_az, stride_ah
        0,
        0,
        0,
        0,  # stride_sz, stride_sh, stride_sm, stride_sn
        stride_lse_z,
        stride_lse_h,
        stride_lse_m,
        None,
        None,
        None,
        None,
        kv_block_indices,
        lut_start,
        lut_count,
        num_q_blocks,
        dropout_p=0.0,
        philox_seed=None,
        philox_offset_base=None,
        RETURN_LSE=return_lse,
        HQ=nheads_q,
        HK=nheads_k,
        ACTUAL_BLOCK_DMODEL_QK=head_size_qk,
        ACTUAL_BLOCK_DMODEL_V=head_size_v,
        MAX_SEQLENS_Q=seqlen_q,
        MAX_SEQLENS_K=seqlen_k,
        IS_CAUSAL=causal,
        USE_SLIDING_WINDOW=use_sliding_window,
        WINDOW_SIZE_LEFT=window_size_left,
        WINDOW_SIZE_RIGHT=window_size_right,
        IS_VARLEN=False,
        BLOCK_DMODEL_QK=padded_d_model_qk,
        BLOCK_DMODEL_V=padded_d_model_v,
        USE_BIAS=USE_BIAS,
        USE_ALIBI=False,
        ENABLE_DROPOUT=False,
        USE_EXP2=True,
        RETURN_SCORES=False,
        USE_SEQUSED=False,
        USE_BLOCK_SPARSE=use_block_sparse,
        **config,
    )

    if return_lse:
        return out, softmax_lse
    else:
        return out, None
