# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
import importlib.util
import math
import os
import threading
from typing import Any

import torch
from torch import Generator, Tensor

from .. import logger
from ..jit.core import (
    AITER_META_DIR,
    CK_DIR,
    ENABLE_CK,
    compile_ops,
    is_experimental_enabled,
)
from ..jit.utils.asm_guard import is_gfx1250_asm_supported, require_gfx1250_asm
from ..jit.utils.chip_info import get_cu_num, get_gfx, get_gfx_runtime
from ..jit.utils.mha_recipes import (
    _ck_targets_flag,
    compose_mha_fwd_variant_suffix_and_filter,
    get_mha_varlen_prebuild_variants_by_names,
)
from ..jit.utils.torch_guard import torch_compile_guard
from ..plugin import route as _route
from ..utility import dtypes
from .mha_hd32 import can_use_fmha_hd32, fmha_fwd_hd32

_FLYDSL_AVAILABLE = importlib.util.find_spec("flydsl") is not None


def _fmha_kv_byte_extent_ge_u32(
    max_seqlen_k: int, k: torch.Tensor, v: torch.Tensor
) -> bool:
    """True when per-head KV row byte extent reaches the 32-bit buffer-offset limit.

    dim -3 is the token axis in both layouts this is called with: dense BSHD
    [B, S, H, D] and packed varlen THD [total, H, D].
    """
    k_bytes = int(max_seqlen_k) * int(k.stride(-3)) * k.element_size()
    v_bytes = int(max_seqlen_k) * int(v.stride(-3)) * v.element_size()
    return k_bytes >= (1 << 32) or v_bytes >= (1 << 32)


def cmdGenFunc_mha_fwd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    dropout_p: float,
    softmax_scale: float,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    sink_size: int,
    return_softmax_lse: bool,
    return_dropout_randval: bool,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_kv: torch.Tensor | None = None,
    out: Tensor | None = None,
    bias: Tensor | None = None,
    alibi_slopes: Tensor | None = None,
    q_descale: Tensor | None = None,
    k_descale: Tensor | None = None,
    v_descale: Tensor | None = None,
    sink_ptr: Tensor | None = None,
    gen: Generator | None = None,
):
    _, seqlen_q, _, _ = q.shape
    # causal=true is the same as causal=false in this case
    causal = is_causal
    if seqlen_q == 1 and alibi_slopes is None:
        causal = False

    md_name = "mha_fwd"
    filter = "*"
    if q.dtype == dtypes.fp16:
        md_name += "_fp16"
        filter += "_fp16*"
    elif q.dtype == dtypes.bf16:
        md_name += "_bf16"
        filter += "_bf16*"
    elif q.dtype == dtypes.fp8:
        if out is None or out.dtype == dtypes.bf16:
            md_name += "_fp8bf16"
            filter += "_fp8bf16*"
        else:
            raise NotImplementedError("Unsupported output dtype for FP8 MHA")
    if bias is not None:
        md_name += "_bias"
        filter += "_bias*"
    elif alibi_slopes is not None:
        md_name += "_alibi"
        filter += "_alibi*"
    else:
        md_name += "_nbias"
        filter += "_nbias*"
    if not causal and window_size_left == -1 and window_size_right == -1:
        md_name += "_nmask"
        filter += "_nmask*"
    else:
        md_name += "_mask"
        filter += "_m*"
    if return_softmax_lse:
        md_name += "_lse"
        filter += "_lse*"
    else:
        md_name += "_nlse"
        filter += "_nlse*"
    if dropout_p == 0:
        md_name += "_ndropout"
        filter += "_ndropout*"
    else:
        md_name += "_dropout"
        filter += "_dropout*"
    if q_descale is None or k_descale is None or v_descale is None:
        md_name += "_nqscale"
        filter += "_nqscale*"
    else:
        # only support per-tensor quantization for now
        md_name += "_pertensor"
        filter += "_pertensor*"

    blob_gen_cmd = [
        f"{CK_DIR}/example/ck_tile/01_fmha/generate.py -d fwd "
        "--receipt 100 --filter {} --output_dir {{}}".format(filter)
        + _ck_targets_flag(),
    ]
    return {
        "md_name": md_name,
        "blob_gen_cmd": blob_gen_cmd,
    }


def common_mha_fwd_fake_tensors(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float,
    return_softmax_lse: bool,
    return_dropout_randval: bool,
    out: torch.Tensor | None = None,
    signed_scores: bool = False,
):
    batch_size = q.size(0)
    seqlen_q = q.size(1)
    num_heads = q.size(2)
    head_size_v = v.size(3)
    seqlen_k = k.size(1)

    if out is not None:
        if q.dtype != dtypes.fp8:
            assert out.dtype == q.dtype, "Output must have the same dtype as inputs"
        assert out.device == q.device, "Output must be on the same device as inputs"
        assert out.stride(-1) == 1, "Output tensor must have contiguous last dimension"
        assert out.shape == (
            batch_size,
            seqlen_q,
            num_heads,
            head_size_v,
        ), "Output tensor has incorrect shape"
    else:
        out_dtype = dtypes.bf16 if q.dtype == dtypes.fp8 else q.dtype
        out = torch.empty(
            (batch_size, seqlen_q, num_heads, head_size_v),
            dtype=out_dtype,
            device=q.device,
            requires_grad=q.requires_grad,
        )

    if return_softmax_lse:
        softmax_lse = torch.empty(
            (batch_size, num_heads, seqlen_q), dtype=torch.float32, device=q.device
        )
    else:
        softmax_lse = torch.empty((0,), dtype=torch.float32, device=q.device)

    if return_dropout_randval:
        assert dropout_p > 0, "return_dropout_randval requires p_dropout > 0"
        p = torch.empty(
            (batch_size, num_heads, seqlen_q, seqlen_k),
            dtype=torch.float32 if signed_scores else torch.uint8,
            device=q.device,
        )
    else:
        p = q.new_empty((0,))

    rng_state = torch.empty((2,), dtype=torch.int64, device=q.device)

    return out, softmax_lse, p, rng_state


def gen_mha_fwd_fake_tensors(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float,
    softmax_scale: float,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    sink_size: int,
    return_softmax_lse: bool,
    return_dropout_randval: bool,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_kv: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    alibi_slopes: torch.Tensor | None = None,
    q_descale: Tensor | None = None,
    k_descale: Tensor | None = None,
    v_descale: Tensor | None = None,
    sink_ptr: Tensor | None = None,
    gen: torch.Generator | None = None,
    signed_scores: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return common_mha_fwd_fake_tensors(
        q,
        k,
        v,
        dropout_p,
        return_softmax_lse,
        return_dropout_randval,
        out,
        signed_scores,
    )


@compile_ops(
    "module_mha_fwd",
    fc_name="mha_fwd",
    gen_func=cmdGenFunc_mha_fwd,
    gen_fake=gen_mha_fwd_fake_tensors,
)
def _mha_fwd_ck(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    dropout_p: float,
    softmax_scale: float,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    sink_size: int,
    return_softmax_lse: bool,
    return_dropout_randval: bool,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_kv: torch.Tensor | None = None,
    out: Tensor | None = None,
    bias: Tensor | None = None,
    alibi_slopes: Tensor | None = None,
    q_descale: Tensor | None = None,
    k_descale: Tensor | None = None,
    v_descale: Tensor | None = None,
    sink_ptr: Tensor | None = None,
    gen: Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]: ...


@torch.compiler.assume_constant_result
def _dense_on_gfx950():
    # Keep ROCm device discovery outside the Dynamo graph.
    return get_gfx_runtime() == "gfx950"


@torch.compiler.assume_constant_result
def _dense_on_gfx942():
    return get_gfx_runtime() == "gfx942"


def _use_dense_flydsl():
    return _FLYDSL_AVAILABLE and (_dense_on_gfx950() or _dense_on_gfx942())


def _dense_triton_compat():
    # gfx942 always exposes the same dense API, including LSE and dropout.
    return not _dense_on_gfx942() and not ENABLE_CK


def _is_dense_fp8(q):
    dtype = torch.float8_e4m3fnuz if _dense_on_gfx942() else torch.float8_e4m3fn
    return q.dtype == dtype


def _supports_dense_flydsl(q, v):
    return (
        _use_dense_flydsl()
        and (
            q.dtype in (torch.bfloat16, torch.float16, torch.float32)
            or _is_dense_fp8(q)
        )
        and (
            (q.size(-1) <= 256 and v.size(-1) <= 256)
            or (
                q.dtype == torch.float8_e4m3fn
                and q.size(-1) == 320
                and v.size(-1) in (64, 96)
            )
        )
    )


def _gfx942_fwd_backend(q, v, causal, descales):
    """Prefer measured v3 paths, subject to the usual ASM capability check."""
    b, sq, h, d = q.shape
    _, sk, hk, dv = v.shape
    if not sk:
        return "flydsl"
    if _is_dense_fp8(q):
        # Causal ASM fails accuracy. Only scalar descales qualify.
        scalar = all(s is not None and s.shape == (1,) for s in descales)
        return "asm" if scalar and not causal else "flydsl"
    if q.dtype != torch.bfloat16:
        return "flydsl"
    if d == dv == 128 and sq == sk:
        if sq <= 512 and (causal or (b * h <= 16 and h > hk)):
            return "flydsl"
        if causal and sq >= 4096 and sq % 128 == 0:
            return "flydsl"
    return "asm"


def _gfx950_bf16_fwd_backend(
    sq, sk, batch_heads, d, dv, causal, *, window_left=-1, sink=None
):
    """MI355X preference. The selected kernel must also pass its capability gate."""
    if window_left >= 0 or sink is not None:
        return "flydsl"
    if dv != 128 or d not in (128, 192) or sq <= 128 or sk == 0:
        return "flydsl"

    # With 128-row tiles, 32768 query rows give one block per CU on MI355X.
    # The crossover differs for causal and full attention.
    rows = batch_heads * sq
    if sq != sk:
        if min(sq, sk) >= 2048:
            if sq < sk:
                return "asm" if d == 192 and not causal else "opus"
            return "asm" if d == 192 and causal else "flydsl"
        return "asm" if d == 192 and not causal and sk >= 256 else "flydsl"

    # Dense uses 64-row tiles on small grids. Causal tiles can use two
    # blocks per CU to balance the work along the diagonal.
    if causal and rows <= 32768:
        return "flydsl"
    if d == 128:
        if causal:
            return "asm" if sq >= 6144 or rows >= 98304 else "opus"
        if rows <= 16384 or sq <= 512 or (sq <= 1024 and rows < 32768):
            return "flydsl"
        return "asm" if sq >= 1536 and rows < 32768 else "opus"

    if causal:
        if 1024 < sq < 2048 and rows >= 98304:
            return "flydsl"
        return "opus" if rows >= 131072 else "asm"
    return "opus" if rows >= 49152 else "asm"


def _gfx950_fp8_fwd_backend(sq, sk, batch_heads, d, dv, causal, descales):
    """Prefer dense E4M3 except for measured MI355X fast paths."""
    # Only per-tensor scales qualify. ASM failed the reference on nonuniform
    # [B, Hkv] scales, and dual-wave only consumes per-tensor scales.
    if any(s is None or s.shape != (1,) for s in descales):
        return "flydsl"

    rows = batch_heads * sq
    if d == dv and d in (128, 256):
        # Dual-wave can split a long KV reduction across workgroups.
        if d == 128 and not causal and 0 < sq <= 128 and sk >= 4096:
            return "native"
        # At 128 rows per block, full attention crosses over at 384 blocks.
        # D128 also benefits on long sequences with fewer query heads.
        if d == 128 and not causal and sq == sk and sq >= 3072 and rows >= 24576:
            return "asm"
        if sq == sk and sq >= 1536 and rows >= (98304 if causal else 49152):
            return "asm"
        if not causal and sq > sk >= 2048 and rows >= 65536:
            return "asm"
        return "flydsl"

    # On wide self-attention grids Dense wins for D64 and D192/V128.
    # D192 needs more than one grid of 256-row blocks on 256 CUs.
    if (
        sq == sk
        and batch_heads >= 16
        and (d == dv == 64 or (d == 192 and dv == 128 and rows > 65536))
    ):
        return "flydsl"

    # Keep dual-wave for small head counts and the intermediate full
    # D192/V128 grids where it still beats Dense.
    if sq == sk and d == 192 and dv == 128:
        if not causal and sq >= 1536 and 49152 <= rows <= 65536:
            return "native"
        if sq >= 4096 and (batch_heads <= 8 or (not causal and rows >= 131072)):
            return "native"
        return "flydsl"

    # The remaining dual-wave wins have a narrow V and long context.
    if (
        dv <= 128
        and min(sq, sk) >= 2048
        and max(sq, sk) >= 4096
        and (not causal or (d == 192 and dv == 96 and sq == sk))
    ):
        return "native"
    return "flydsl"


def mha_fwd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    dropout_p: float,
    softmax_scale: float,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    sink_size: int,
    return_softmax_lse: bool,
    return_dropout_randval: bool,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_kv: torch.Tensor | None = None,
    out: Tensor | None = None,
    bias: Tensor | None = None,
    alibi_slopes: Tensor | None = None,
    q_descale: Tensor | None = None,
    k_descale: Tensor | None = None,
    v_descale: Tensor | None = None,
    sink_ptr: Tensor | None = None,
    gen: Generator | None = None,
    signed_scores: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    if signed_scores and not _use_dense_flydsl():
        raise ValueError("signed dropout scores require gfx942 or gfx950 FlyDSL")
    # Keep aliases visible to Inductor. A custom op cannot both mutate a
    # supplied buffer and return that same tensor as a fresh result.
    compiled = torch.compiler.is_compiling()
    result = _dispatch_mha_fwd(
        q,
        k,
        v,
        dropout_p,
        softmax_scale,
        is_causal,
        window_size_left,
        window_size_right,
        sink_size,
        return_softmax_lse,
        return_dropout_randval,
        cu_seqlens_q,
        cu_seqlens_kv,
        None if compiled else out,
        bias,
        alibi_slopes,
        q_descale,
        k_descale,
        v_descale,
        sink_ptr,
        gen,
        signed_scores=signed_scores,
    )
    if compiled and out is not None:
        value, lse, rand, state = result
        if (
            out.shape != value.shape
            or out.dtype != value.dtype
            or out.device != value.device
        ):
            raise ValueError("invalid output buffer")
        return out.copy_(value), lse, rand, state
    return result


@torch_compile_guard(
    mutates_args=["out"], gen_fake=gen_mha_fwd_fake_tensors, calling_func_=mha_fwd
)
def _dispatch_mha_fwd(*args, **kwargs):
    # Both flash_attn_func's final else and direct calls arrive here. Dynamo
    # traces the custom op and runs this dispatch with concrete device data.
    if _use_dense_flydsl():
        from .flydsl.fmha_kernels import flydsl_mha_fwd

        return flydsl_mha_fwd(*args, **kwargs)
    if _dense_on_gfx942():
        raise RuntimeError("gfx942 dense attention requires FlyDSL")
    return _mha_fwd_ck(*args, **kwargs)


def gen_mha_fwd_native_splitkv_fake_tensors(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor | None,
    softmax_scale: float,
    causal: bool,
    return_lse: bool,
    num_splits: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size, seqlen_q, nhead_q, hdim = q.shape
    o = (
        torch.empty(
            (batch_size, seqlen_q, nhead_q, hdim), dtype=q.dtype, device=q.device
        )
        if out is None
        else out
    )
    if return_lse:
        lse = torch.empty(
            (batch_size, nhead_q, seqlen_q), dtype=torch.float32, device=q.device
        )
    else:
        lse = torch.empty((0,), dtype=torch.float32, device=q.device)
    return o, lse


# torch-free kernel entry: the C++ TU takes aiter_tensor_t views and writes into
# caller-allocated buffers, so all outputs/scratch are allocated Python-side (see
# mha_fwd_native_splitkv below) and passed in.
@compile_ops(
    "module_mha_fwd_native_splitkv",
    fc_name="mha_fwd_native_splitkv",
    develop=True,
)
def _mha_fwd_native_splitkv(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    lse: Tensor,
    scratch_o: Tensor,
    scratch_lse: Tensor,
    softmax_scale: float,
    causal: bool,
    return_lse: bool,
    num_splits: int,
) -> None: ...


@torch_compile_guard(
    mutates_args=["out"],
    device="cuda",
    gen_fake=gen_mha_fwd_native_splitkv_fake_tensors,
)
def mha_fwd_native_splitkv(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor | None,
    softmax_scale: float,
    causal: bool,
    return_lse: bool,
    num_splits: int,
) -> tuple[Tensor, Tensor]:
    # @torch_compile_guard registers this as torch.ops.aiter.mha_fwd_native_splitkv
    # (opaque under torch.compile via the gen_fake above) *and* rebinds this module
    # name to the op dispatcher, so callers keep writing the plain Python name.
    # This eager impl allocates every buffer (the de-torched kernel can no longer
    # allocate) and calls the void kernel.
    batch_size, seqlen_q, nhead_q, hdim = q.shape
    G = int(num_splits)
    o = (
        out
        if out is not None
        else torch.empty(
            (batch_size, seqlen_q, nhead_q, hdim), dtype=q.dtype, device=q.device
        )
    )
    lse = (
        torch.empty(
            (batch_size, nhead_q, seqlen_q), dtype=torch.float32, device=q.device
        )
        if return_lse
        else torch.empty((0,), dtype=torch.float32, device=q.device)
    )
    # split-major fp32 scratch: [G,B,Hq,Sq,D] partial-O + [G,B,Hq,Sq] partial-LSE.
    scratch_o = torch.empty(
        (G, batch_size, nhead_q, seqlen_q, hdim), dtype=torch.float32, device=q.device
    )
    scratch_lse = torch.empty(
        (G, batch_size, nhead_q, seqlen_q), dtype=torch.float32, device=q.device
    )
    _mha_fwd_native_splitkv(
        q,
        k,
        v,
        o,
        lse,
        scratch_o,
        scratch_lse,
        softmax_scale,
        causal,
        return_lse,
        num_splits,
    )
    return o, lse


def gen_fmha_v3_fwd_fake_tensors(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    dropout_p: float,
    softmax_scale: float,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    return_softmax_lse: bool,
    return_dropout_randval: bool,
    how_v3_bf16_cvt: int,
    out: Tensor | None = None,
    bias: Tensor | None = None,
    alibi_slopes: Tensor | None = None,
    q_descale: Tensor | None = None,
    k_descale: Tensor | None = None,
    v_descale: Tensor | None = None,
    gen: Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return common_mha_fwd_fake_tensors(
        q, k, v, dropout_p, return_softmax_lse, return_dropout_randval, out
    )


@compile_ops(
    "module_fmha_v3_fwd", fc_name="fmha_v3_fwd", gen_fake=gen_fmha_v3_fwd_fake_tensors
)
def fmha_v3_fwd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    dropout_p: float,
    softmax_scale: float,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    return_softmax_lse: bool,
    return_dropout_randval: bool,
    how_v3_bf16_cvt: int,
    out: Tensor | None = None,
    bias: Tensor | None = None,
    alibi_slopes: Tensor | None = None,
    q_descale: Tensor | None = None,
    k_descale: Tensor | None = None,
    v_descale: Tensor | None = None,
    gen: Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]: ...


def gen_fmha_fwd_bf16_opus_fwd_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    causal: bool,
    softmax_scale: float,
    lse: Tensor | None = None,
    seqstart_q: Tensor | None = None,
    seqstart_k: Tensor | None = None,
    seqstart_q_pad: Tensor | None = None,
    seqstart_k_pad: Tensor | None = None,
    max_seqlen_q: int = 0,
    max_seqlen_k: int = 0,
    window_size_left: int = -1,
    sink: Tensor | None = None,
) -> None:
    return None


# OPUS gfx950 bf16 forward (shared entry point): low-level @compile_ops stub bound to
# the pybind symbol via fc_name. Dispatches by head dim in C++ to the symmetric
# D_QK = D_V in {64, 128} kernel or the asymmetric D_QK=192/D_V=128 kernel; all take
# batch and group/varlen inputs, and only D=128 implements `window_size_left`. `sink`
# is symmetric-only and excludes a window.
# Writes `out` (and `lse`, when given) in place, returns None.
@compile_ops(
    "module_fmha_fwd_bf16_opus",
    fc_name="fmha_fwd_bf16_opus_fwd",
    gen_fake=gen_fmha_fwd_bf16_opus_fwd_fake,
)
def _fmha_fwd_bf16_opus_fwd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    causal: bool,
    softmax_scale: float,
    lse: Tensor | None = None,
    seqstart_q: Tensor | None = None,
    seqstart_k: Tensor | None = None,
    seqstart_q_pad: Tensor | None = None,
    seqstart_k_pad: Tensor | None = None,
    max_seqlen_q: int = 0,
    max_seqlen_k: int = 0,
    window_size_left: int = -1,
    sink: Tensor | None = None,
) -> None: ...


def fmha_fwd_bf16_opus_fwd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    softmax_scale: float,
    causal: bool,
    out: Tensor | None = None,
    return_lse: bool = False,
    lse: Tensor | None = None,
    window_size_left: int = -1,
    sink: Tensor | None = None,
) -> Tensor | tuple[Tensor, Tensor]:
    """Public wrapper for the OPUS gfx950 bf16 dense (batch) forward: symmetric
    D_QK == D_V in {64, 128}, plus D_QK=192/D_V=128. q/k/v are dense bshd
    [B, S, H, D]; allocates `out` ([B, S, H_q, D_v]) if needed and forwards.
    The kernel applies `softmax_scale` to Q·K^T internally and handles GQA fan-out.

    `lse` is an output buffer for the log-sum-exp of the scaled scores ([B, H_q, S]
    float32, natural log; rows that see no keys get -inf, or the sink logit when a
    sink is set), filled when supplied and allocated here when `return_lse` is set.
    Like `out` it does not change the return type on its own: only `return_lse`
    does, and then the return is `(out, lse)`.

    `window_size_left` >= 0 bounds the causal mask on the left (a query at KV
    coordinate j sees keys [j - window_size_left, j]); -1 is plain causal. It needs
    `causal` and is implemented by the D=128 kernel only.

    `sink` is an optional attention sink: one fp32 logit per query head ([H_q]),
    acting as a valueless extra key in the softmax denominator. It attenuates O
    and raises lse; symmetric kernels only, and not together with a window.

    Varlen / packed inputs go through `fmha_fwd_bf16_opus_varlen_fwd` instead.
    """
    v_head_dim = v.size(-1)
    batch, q_seq_len, q_head_num = q.size(0), q.size(1), q.size(2)

    if out is None:
        out = torch.empty(
            (batch, q_seq_len, q_head_num, v_head_dim),
            dtype=q.dtype,
            device=q.device,
        )

    if return_lse and lse is None:
        lse = torch.empty(
            (batch, q_head_num, q_seq_len), dtype=torch.float32, device=q.device
        )

    _fmha_fwd_bf16_opus_fwd(
        q,
        k,
        v,
        out,
        bool(causal),
        float(softmax_scale),
        lse=lse,
        window_size_left=int(window_size_left),
        sink=sink,
    )
    return (out, lse) if return_lse else out


def fmha_fwd_bf16_opus_varlen_fwd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    softmax_scale: float,
    causal: bool,
    seqstart_q: Tensor,
    seqstart_k: Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    out: Tensor | None = None,
    seqstart_q_pad: Tensor | None = None,
    seqstart_k_pad: Tensor | None = None,
    return_lse: bool = False,
    lse: Tensor | None = None,
    window_size_left: int = -1,
    sink: Tensor | None = None,
) -> Tensor | tuple[Tensor, Tensor]:
    """Public wrapper for the OPUS gfx950 bf16 group/varlen forward: symmetric
    D_QK == D_V in {64, 128}, plus D_QK=192/D_V=128. q/k/v are packed [total, H, D];
    allocates `out` ([total_q, H_q, D_v]) if needed and forwards. The kernel applies
    `softmax_scale` to Q·K^T internally and handles GQA fan-out.

    `lse` is an output buffer for the log-sum-exp of the scaled scores ([H_q, total_q]
    float32, natural log), filled when supplied and allocated here when `return_lse` is
    set. Like `out` it does not change the return type on its own: only `return_lse`
    does, and then the return is `(out, lse)`. Rows that see no keys get -inf, or the
    sink logit when a sink is set; rows in the padding gaps of a KV-padded layout are
    left untouched.

    seqstart_q / seqstart_k          : cumulative REAL sequence lengths (int32, len
                                       num_groups+1; drive masks / tile counts).
    seqstart_q_pad / seqstart_k_pad  : cumulative PHYSICAL row offsets (KV-padding
                                       variant); default to the real arrays when None.
    max_seqlen_q / max_seqlen_k      : upper bounds driving the grid.
    window_size_left                 : >= 0 bounds the causal mask on the left, per
                                       sequence; -1 is plain causal. Needs `causal`
                                       and is implemented by the D=128 kernel only.
    sink                             : optional fp32 [H_q] attention-sink logits, as
                                       for the dense wrapper (symmetric, no window).
    """
    v_head_dim = v.size(-1)
    total_q, q_head_num = q.size(0), q.size(1)

    if out is None:
        out = torch.empty(
            (total_q, q_head_num, v_head_dim), dtype=q.dtype, device=q.device
        )

    if return_lse and lse is None:
        lse = torch.empty((q_head_num, total_q), dtype=torch.float32, device=q.device)

    seqstart_q = seqstart_q.to(torch.int32).contiguous()
    seqstart_k = seqstart_k.to(torch.int32).contiguous()
    if seqstart_q_pad is not None:
        seqstart_q_pad = seqstart_q_pad.to(torch.int32).contiguous()
    if seqstart_k_pad is not None:
        seqstart_k_pad = seqstart_k_pad.to(torch.int32).contiguous()

    _fmha_fwd_bf16_opus_fwd(
        q,
        k,
        v,
        out,
        bool(causal),
        float(softmax_scale),
        lse,
        seqstart_q,
        seqstart_k,
        seqstart_q_pad if seqstart_q_pad is not None else seqstart_q,
        seqstart_k_pad if seqstart_k_pad is not None else seqstart_k,
        int(max_seqlen_q),
        int(max_seqlen_k),
        int(window_size_left),
        sink,
    )
    return (out, lse) if return_lse else out


# ---------------------------------------------------------------------------
# fmha_fwd_with_sink_asm (gfx1250) — single-shot batched FMHA forward.
#
# API contract: q/k/v are **bshd shape** ([batch, seq, head, dim]); strides are
# read directly from the tensor so non-contiguous bshd-shaped views (e.g. of
# sbhd / bhsd allocations) are accepted.  Only `tensor.stride(-1) == 1` is
# required.  softmax_scale is forwarded to the kernel as-is (the kernel
# applies it internally to Q·K^T before softmax).
#
# Memory-allocation policy: all GPU tensors (out, lse, sink) are allocated on
# the Python side; the C++ entry point performs only pointer + stride
# bookkeeping and kernel launch (no torch dependency).  The public wrapper
# `fmha_fwd_with_sink_asm` below handles allocation and the AITER-post-scale →
# kernel-pre-scale conversion for sink (multiply by sqrt(qk_head_dim)).
# ---------------------------------------------------------------------------
@compile_ops(
    "module_fmha_fwd_with_sink_asm",
    fc_name="fmha_fwd_with_sink_asm",
    ffi_type="ctypes",
)
def _fmha_fwd_with_sink_asm(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    lse: Tensor,
    sink: Tensor | None,
    softmax_scale: float,
    is_causal: bool,
    return_lse: bool,
) -> None: ...


def _fmha_fwd_asm_sink(
    sink: Tensor | None, qk_head_dim: int, q_head_num: int, device: torch.device
) -> Tensor | None:
    """The gfx1250 D64 kernels are built with a per-head sink (ENABLE_SINK=1) and
    always read it.  Without a caller sink they get -inf, whose softmax term
    exp(-inf) = 0 leaves plain attention."""
    if sink is not None or qk_head_dim != 64:
        return sink
    return torch.full((q_head_num,), float("-inf"), dtype=torch.float32, device=device)


def fmha_fwd_with_sink_asm(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    softmax_scale: float,
    is_causal: bool,
    return_lse: bool,
    sink: Tensor | None = None,
    out: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Public wrapper: allocates `out`/`lse` buffers as needed and forwards to
    the ctypes-backed kernel entry point.

    Contract details:
      * `sink` is passed through verbatim — it is the value the kernel
        consumes directly (no host-side scaling). It is optional: pass `None`
        for no sink. Whether the kernel reads it is decided inside the `.co`
        (ENABLE_SINK); the D64 kernels always do, so for them `None` becomes
        a -inf sink (no sink term). When provided it must be a 1-D fp32
        tensor of shape [q_head_num].
      * The kernel always accesses `ptr_LSE`, so an LSE buffer is always
        allocated even when `return_lse=False`; in that case the contents are
        undefined and callers should ignore the returned `lse`.
    """
    require_gfx1250_asm("fmha_fwd_with_sink_asm")
    batch, q_seq_len, q_head_num, qk_head_dim = q.shape
    v_head_dim = v.size(3)
    sink = _fmha_fwd_asm_sink(sink, qk_head_dim, q_head_num, q.device)

    if out is None:
        out = torch.empty(
            (batch, q_seq_len, q_head_num, v_head_dim),
            dtype=q.dtype,
            device=q.device,
        )

    lse = torch.empty(
        (batch, q_head_num, q_seq_len), dtype=torch.float32, device=q.device
    )

    _fmha_fwd_with_sink_asm(
        q,
        k,
        v,
        out,
        lse,
        sink,
        float(softmax_scale),
        bool(is_causal),
        bool(return_lse),
    )
    return out, lse


@compile_ops(
    "module_fmha_fwd_with_sink_varlen_asm",
    fc_name="fmha_fwd_with_sink_varlen_asm",
    ffi_type="ctypes",
)
def _fmha_fwd_with_sink_varlen_asm(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    lse: Tensor,
    sink: Tensor | None,
    cu_seqlens_q: Tensor,
    cu_seqlens_k: Tensor,
    max_seqlen_q: int,
    softmax_scale: float,
    is_causal: bool,
    return_lse: bool,
) -> None: ...


def fmha_fwd_with_sink_varlen_asm(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu_seqlens_q: Tensor,
    cu_seqlens_k: Tensor,
    max_seqlen_q: int,
    softmax_scale: float,
    is_causal: bool,
    return_lse: bool,
    sink: Tensor | None = None,
    out: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Public wrapper: varlen / packed BF16 ASM forward (gfx1250).

    Layout is packed [token, head, dim] (THD), batch folded into the token
    axis; per-batch boundaries come from cumulative-length arrays:
      * q   : (total_q, nheads,   hdim_q)
      * k   : (total_k, nheads_k, hdim_q)
      * v   : (total_k, nheads_k, hdim_v)
      * out : (total_q, nheads,   hdim_v)
      * lse : (total_q, nheads, 1)  fp32  (kernel writes packed [total_q, nheads])
      * cu_seqlens_q/k : int32 [batch+1] cumulative (cu[batch] == total)

    Contract details:
      * D64 / D128 take no strides: q/k/v are made dense, `out` must be dense.
      * D192x128 and D256 take strides: q/k/v/out are used in place as views; the
        dispatchers only send tensors `_can_impl_fmha_varlen_asm_d192_strides` accepts.
      * `max_seqlen_q` is the maximum per-batch Q sequence length (caller-
        supplied, e.g. flash_attn_varlen convention) -- it sets the launch tile
        count; the kernel early-exits tiles beyond each batch's actual length.
      * `sink` is passed through verbatim (the value the kernel consumes
        directly, no host-side scaling); optional. Allocation is caller-side,
        except that D64 (whose kernels always read it) gets a -inf sink for
        `None`.
      * The kernel always accesses `ptr_LSE`, so an LSE buffer is always
        allocated even when `return_lse=False`; in that case ignore the result.
    """
    require_gfx1250_asm("fmha_fwd_with_sink_varlen_asm")
    strided = (q.size(-1), v.size(-1)) in ((192, 128), (256, 256))
    if not strided:
        q, k, v = (x.contiguous() for x in (q, k, v))
    cu_seqlens_q = cu_seqlens_q.to(torch.int32).contiguous()
    cu_seqlens_k = cu_seqlens_k.to(torch.int32).contiguous()

    total_q, q_head_num, qk_head_dim = q.shape
    v_head_dim = v.size(2)
    sink = _fmha_fwd_asm_sink(sink, qk_head_dim, q_head_num, q.device)

    if out is None:
        out = torch.empty(
            (total_q, q_head_num, v_head_dim), dtype=q.dtype, device=q.device
        )

    lse = torch.empty((total_q, q_head_num, 1), dtype=torch.float32, device=q.device)

    _fmha_fwd_with_sink_varlen_asm(
        q,
        k,
        v,
        out,
        lse,
        sink,
        cu_seqlens_q,
        cu_seqlens_k,
        int(max_seqlen_q),
        float(softmax_scale),
        bool(is_causal),
        bool(return_lse),
    )
    return out, lse


def _can_impl_fmha_fwd_asm_d256_strides(q, k, v, out=None) -> bool:
    """True if the batch-mode D256 kernels can address the bshd q/k/v and output
    views (mirrors the C++ check): unit last-dim stride, token stride in (0, 2^24)
    bytes, head and batch strides in (0, 2^31) bytes; a dim of size 1 is never
    stepped, so its stride is free.  With `out` None the output is the dense
    [b, sq, hq, dv] buffer `fmha_fwd_with_sink_asm` allocates, checked as such."""
    limits = (0x7FFFFFFF, (1 << 24) - 1, 0x7FFFFFFF)  # batch, seq, head
    views = [(x.shape, x.stride(), x.element_size()) for x in (q, k, v)]
    if out is None:
        b, sq, hq, dv = (*q.shape[:3], v.shape[-1])
        views.append(
            ((b, sq, hq, dv), (sq * hq * dv, hq * dv, dv, 1), q.element_size())
        )
    else:
        views.append((out.shape, out.stride(), out.element_size()))
    for shape, strides, esz in views:
        if strides[-1] != 1:
            return False
        for n, st, lim in zip(shape[:3], strides[:3], limits):
            if n > 1 and not 0 < st * esz <= lim:
                return False
    return True


def _can_impl_fmha_varlen_asm_d192_strides(
    q, k, v, out=None, dense_last_dim_later=False
) -> bool:
    """True if the D192x128 / D256 kernels can use q/k/v (and `out`) in place
    (mirrors the C++ check): unit last-dim stride, token stride in (0, 2^24) bytes,
    head stride in (0, 2^31) bytes.

    dense_last_dim_later: skip the last-dim check of q/k/v (not of `out`);
    `_flash_attn_varlen_forward` fixes q/k/v with `maybe_contiguous` and checks
    again, but uses `out` as given.
    """
    for x in (q, k, v) if out is None else (q, k, v, out):
        s = x.stride()
        if s[-1] != 1:
            if dense_last_dim_later and x is not out:
                continue
            return False
        esz = x.element_size()
        if not (0 < s[0] * esz < (1 << 24) and 0 < s[1] * esz <= 0x7FFFFFFF):
            return False
    return True


# ---------------------------------------------------------------------------
# fmha_fwd_fp8_varlen_asm (gfx1250) — FP8 (e4m3fn) per-tensor-descale varlen
# forward, qk head dim 192 / v head dim 128, bf16 output.
#
# Separate from the bf16 varlen ASM path: its own kernarg ABI (136 B, the bf16
# D192x128 strided layout with q/k/v descale pointers), its own C++ translation
# unit (csrc/py_itfs_cu/asm_fmha_fwd_fp8_varlen.cu) and kernels
# (hsa/gfx1250/fmha_fwd_fp8_varlen).  P is rounded to fp8 before PV and the row
# sum is taken over the rounded P, so the LSE is the log of that sum, an
# approximation of the exact log-sum-exp.
# ---------------------------------------------------------------------------
@compile_ops(
    "module_fmha_fwd_fp8_varlen_asm",
    fc_name="fmha_fwd_fp8_varlen_asm",
    ffi_type="ctypes",
)
def _fmha_fwd_fp8_varlen_asm(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_descale: Tensor,
    k_descale: Tensor,
    v_descale: Tensor,
    out: Tensor,
    lse: Tensor,
    cu_seqlens_q: Tensor,
    cu_seqlens_k: Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    is_causal: bool,
    return_lse: bool,
) -> None: ...


def fmha_fwd_fp8_varlen_asm(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_descale: Tensor,
    k_descale: Tensor,
    v_descale: Tensor,
    cu_seqlens_q: Tensor,
    cu_seqlens_k: Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float | None = None,
    is_causal: bool = False,
    return_lse: bool = False,
    out: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Public wrapper: varlen / packed FP8 ASM forward (gfx1250), D192x128.

    Layout is packed [token, head, dim] (THD), batch folded into the token axis:
      * q   : (total_q, nheads,   192) float8_e4m3fn
      * k   : (total_k, nheads_k, 192) float8_e4m3fn
      * v   : (total_k, nheads_k, 128) float8_e4m3fn
      * q/k/v_descale : one fp32 element each (per-tensor dequant scale)
      * out : (total_q, nheads, 128) bf16
      * lse : (total_q, nheads, 1) fp32, natural log
      * cu_seqlens_q/k : int32 [batch+1] cumulative (cu[batch] == total)

    q/k/v/out are used in place through their strides (contiguous last dim;
    `_can_impl_fmha_varlen_asm_d192_strides` lists the limits).  `max_seqlen_q` sets
    the launch tile count; with `max_seqlen_k`, the head count and the batch it
    also picks the launch order (csrc/py_itfs_cu/asm_fmha_fwd_fp8_varlen.cu).  Causal is
    bottom-right aligned.  The kernel always writes `lse`.
    """
    require_gfx1250_asm("fmha_fwd_fp8_varlen_asm")
    if softmax_scale is None:
        softmax_scale = q.size(-1) ** (-0.5)
    cu_seqlens_q = cu_seqlens_q.to(torch.int32).contiguous()
    cu_seqlens_k = cu_seqlens_k.to(torch.int32).contiguous()

    total_q, q_head_num, _qk_head_dim = q.shape
    v_head_dim = v.size(2)

    if out is None:
        out = torch.empty(
            (total_q, q_head_num, v_head_dim), dtype=torch.bfloat16, device=q.device
        )

    lse = torch.empty((total_q, q_head_num, 1), dtype=torch.float32, device=q.device)

    _fmha_fwd_fp8_varlen_asm(
        q,
        k,
        v,
        q_descale,
        k_descale,
        v_descale,
        out,
        lse,
        cu_seqlens_q,
        cu_seqlens_k,
        int(max_seqlen_q),
        int(max_seqlen_k),
        float(softmax_scale),
        bool(is_causal),
        bool(return_lse),
    )
    return out, lse


# ---------------------------------------------------------------------------
# gfx1250 varlen ASM forward: one gate for both kernels.
#
# flash_attn_varlen_func asks it to send a call to the ASM ahead of FlyDSL,
# _flash_attn_varlen_forward asks it to pick the kernel, and
# flash_attn_varlen_fp8_pertensor_func asks it to bypass Triton when CK is
# disabled.  All of them pass the same arguments, so a call gets the same answer
# everywhere, and each site makes one call.  Which accepted bf16 calls
# flash_attn_varlen_func still offers to FlyDSL first is a routing choice, kept
# apart in _prefer_flydsl_over_gfx1250_bf16_varlen_asm.
# ---------------------------------------------------------------------------
_GFX1250_VARLEN_ASM_BF16 = 1  # fmha_fwd_with_sink_varlen_asm
_GFX1250_VARLEN_ASM_FP8 = 2  # fmha_fwd_fp8_varlen_asm
# (hdim_q, hdim_v) the gfx1250 bf16 ASM backward (fmha_v3_bwd / fmha_v3_varlen_bwd)
# serves.
_GFX1250_BWD_HDIMS = ((64, 64), (128, 128), (192, 128), (256, 256))


def _probe_fmha_arch() -> str | None:
    # The running GPU, not the build target: get_gfx() follows GPU_ARCHS, which
    # can name another arch (or several) than the device in use.
    try:
        return get_gfx_runtime()
    except Exception:  # noqa: BLE001 - no GPU to probe (e.g. a build host)
        return None


# Probed once at import, like asm_guard._ASM_SUPPORTED: the dispatch sites read a
# module-level constant, which costs nothing per call and stays a plain constant
# under torch.compile.
_FMHA_ARCH = _probe_fmha_arch()
_IS_GFX1250_ASM_DEVICE = (
    _FMHA_ARCH in ("gfx1250", "gfx1250-strict") and is_gfx1250_asm_supported()
)


def _select_gfx1250_fmha_fwd_varlen_asm(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor | None,
    *,
    causal: bool,
    max_seqlen_q: int,
    max_seqlen_k: int,
    window_size_left: int,
    window_size_right: int,
    sink_size: int,
    sink_ptr: Tensor | None,
    q_descale: Tensor | None,
    k_descale: Tensor | None,
    v_descale: Tensor | None,
    dropout_p: float,
    logits_soft_cap: float,
    bias: Tensor | None,
    alibi_slopes: Tensor | None,
    block_table: Tensor | None,
    cu_seqlens_q_padded: Tensor | None,
    cu_seqlens_k_padded: Tensor | None,
    return_softmax: bool,
    dense_last_dim_later: bool = False,
) -> int:
    """Which gfx1250 varlen ASM forward serves the call: _GFX1250_VARLEN_ASM_BF16,
    _GFX1250_VARLEN_ASM_FP8, or 0 for neither.

    Windows and the sink-token span follow _flash_attn_varlen_forward and CK: a
    negative value, or one at or beyond max_seqlen_k, is unlimited, and causal
    ignores the right window.  dense_last_dim_later: skip the last-dim stride
    check, for callers ahead of the `maybe_contiguous` in
    _flash_attn_varlen_forward.  Cheap checks first, strides last.
    """
    if not _IS_GFX1250_ASM_DEVICE:
        return 0
    hdim_q, hdim_v = q.shape[-1], v.shape[-1]
    if q.dtype == dtypes.bf16:
        # fmha_fwd_with_sink_varlen_asm: D64 / D128 dense, D192x128 / D256 strided.
        if q_descale is not None or k_descale is not None or v_descale is not None:
            return 0
        if (hdim_q, hdim_v) in ((192, 128), (256, 256)):
            strided = True
        elif hdim_q in (64, 128) and hdim_v == hdim_q:
            strided = False
        else:
            return 0
        # Sink logits: the D64 binaries always read the sink buffer (the wrapper
        # gives them a -inf one when sink is None, but only callers with a sink are
        # sent here); the D128 / D192x128 / D256 binaries never read it.
        if (sink_ptr is not None) != (hdim_q == 64):
            return 0
        kind = _GFX1250_VARLEN_ASM_BF16
    elif q.dtype == torch.float8_e4m3fn:
        # fmha_fwd_fp8_varlen_asm: D192x128, per-tensor fp32 descales, bf16 out.
        if k.dtype != q.dtype or v.dtype != q.dtype:
            return 0
        if q.dim() != 3 or k.dim() != 3 or v.dim() != 3:
            return 0
        if hdim_q != 192 or k.shape[-1] != 192 or hdim_v != 128:
            return 0
        if sink_ptr is not None or (out is not None and out.dtype != torch.bfloat16):
            return 0
        for d in (q_descale, k_descale, v_descale):
            if (
                d is None
                or d.dtype != torch.float32
                or d.numel() != 1
                or d.device != q.device
            ):
                return 0
        strided = True
        kind = _GFX1250_VARLEN_ASM_FP8
    else:
        return 0
    nhead_q, nhead_k = q.shape[-2], k.shape[-2]
    if nhead_q <= 0 or nhead_k <= 0 or nhead_q % nhead_k != 0:
        return 0
    # Attention options: plain or causal (bottom-right) attention only.
    if max_seqlen_q <= 0 or return_softmax:
        return 0
    if dropout_p != 0.0 or logits_soft_cap != 0.0:
        return 0
    if 0 <= window_size_left < max_seqlen_k:
        return 0
    if not causal and 0 <= window_size_right < max_seqlen_k:
        return 0
    if sink_size != 0 and sink_size < max_seqlen_k:
        return 0
    if bias is not None or alibi_slopes is not None or block_table is not None:
        return 0
    if cu_seqlens_q_padded is not None or cu_seqlens_k_padded is not None:
        return 0
    # Strides last: the most expensive check.
    if strided and not _can_impl_fmha_varlen_asm_d192_strides(
        q, k, v, out, dense_last_dim_later
    ):
        return 0
    return kind


def _prefer_flydsl_over_gfx1250_bf16_varlen_asm(q: Tensor, causal: bool) -> bool:
    """bf16 calls the gfx1250 varlen ASM takes but flash_attn_varlen_func offers to
    FlyDSL first: non-causal D64 / D128, and D64 / D128 / D192x128 with
    AITER_ENABLE_EXPERIMENTAL (then the bshd and thd routers agree).  Not D256."""
    hdim_q = q.size(-1)
    if is_experimental_enabled() and hdim_q in (64, 128, 192):
        return True
    return not causal and hdim_q in (64, 128)


# ---------------------------------------------------------------------------
# fmha_fwd_mxfp8_asm (gfx1250) — dedicated MXFP8 FMHA forward.
#
# This is an intentionally separate integration path from both the bf16
# `fmha_fwd_with_sink_asm` and the shared `fmha_v3` paths.  The MXFP8 kernel
# uses its own slot-padded kernarg ABI carrying q/k/v micro-scaling (e8m0)
# descale pointers, expected to diverge further from the MI350 layout — so it
# gets its own C++ translation unit (csrc/py_itfs_cu/asm_fmha_fwd_mxfp8.cu)
# and its own Python entry point here.
#
# API contract of the dense raw op `_fmha_fwd_mxfp8_asm`: q/k/v are **bshd shape**
# ([batch, seq, head, dim]) fp8 (e4m3), in bhsd memory order (stride_head >
# stride_seq); strides are read directly from the tensors.  q/k/v_scale are 1-D
# float8_e8m0fnu descale buffers laid out as the kernel expects (block_size=32
# along head_dim).  All GPU tensors (out, lse, scales) are allocated on the Python
# side.  The paged op `_fmha_fwd_mxfp8_paged_asm` has its own contract (head_major
# KV cache, per-tensor float descales), see `fmha_fwd_mxfp8_asm` below.
# ---------------------------------------------------------------------------
@compile_ops(
    "module_fmha_fwd_mxfp8_asm",
    fc_name="fmha_fwd_mxfp8_asm",
    ffi_type="ctypes",
)
def _fmha_fwd_mxfp8_asm(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_scale: Tensor,
    k_scale: Tensor,
    v_scale: Tensor,
    out: Tensor,
    lse: Tensor,
    softmax_scale: float,
    is_causal: bool,
    return_lse: bool,
) -> None: ...


def fmha_fwd_mxfp8_asm(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_scale: Tensor | float | None,
    k_scale: Tensor | float | None,
    v_scale: Tensor | float | None,
    softmax_scale: float | None = None,
    is_causal: bool = False,
    return_lse: bool = False,
    out: Tensor | None = None,
    *,
    block_table: Tensor | None = None,
    seqlen_k: Tensor | None = None,
    window_left: int = -1,
    max_seqlen_k: int | None = None,
    cu_seqlens_q: Tensor | None = None,
    max_seqlen_q: int | None = None,
    batch_order: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Public wrapper for the gfx1250 MXFP8 ASM FMHA forward.

    Args:
        q: (batch, seqlen_q, nheads, hdim_q) fp8 (e4m3), bhsd memory layout
        k: (batch, seqlen_k, nheads_k, hdim_q) fp8 (e4m3), bhsd memory layout
        v: (batch, seqlen_k, nheads_k, hdim_v) fp8 (e4m3), bhsd memory layout
        q_scale/k_scale/v_scale: float8_e8m0fnu micro-scaling descale buffers
            (paged mode: per-tensor Python floats, see below).
        softmax_scale: softmax scaling; defaults to hdim_q ** -0.5.
        is_causal: causal masking. Dense mode: requires seqlen_q == seqlen_k.
            Paged mode: must be True; Q is the tail of each KV sequence.
        return_lse: whether the returned lse contents are meaningful.
        out: optional preallocated bf16 output [batch, seqlen_q, nheads, hdim_v].

    Paged KV cache (keyword-only; ``block_table`` selects it):
        block_table: int32 [batch, >= ceil(max_seqlen_k / 256)];
            ``block_table[b][p]`` is the physical page holding tokens
            [256p, 256p + 256) of sequence b. Row b only needs valid page ids
            in its first ceil(seqlen_k[b] / 256) entries. Page ids are not
            range-checked on the device.
        seqlen_k: optional contiguous int32 [batch] tensor on q's device
            (one KV length per sequence). If None, every sequence has exactly
            ``max_seqlen_k`` keys. Q occupies the last positions of each KV
            sequence. Each KV length must be at least that sequence's Q length
            and at most ``max_seqlen_k``. Tensor values are not checked on the
            host, so the call can be graph-captured without a device sync.
        max_seqlen_k: required uniform KV length when ``seqlen_k`` is None.
            With a length tensor, this is an upper bound that defaults to
            ``block_table.size(1) * 256``. Pass the longest live length when
            the table is wider: it bounds the KV loop and feeds the split-KV rule.
        window_left: -1 for full causal attention, else query i sees only keys
            i - window_left .. i (as in ``pa_decode_bf16``; 2047 for a
            2048-token sliding window).
        cu_seqlens_q: per-sequence Q lengths (a chunked-prefill batch with
            different chunk sizes, like flash-attn varlen): contiguous int32
            [batch + 1] token offsets on q's device; sequence b owns rows
            cu_seqlens_q[b] .. cu_seqlens_q[b + 1] - 1 of q, out and lse,
            which are then [total_q, nheads, 64], [total_q, nheads, 64] and
            [nheads, total_q]. Each sequence's Q is the tail of its KV
            (0 <= q_b <= seqlen_k[b]); the offsets are not checked.
        max_seqlen_q: with cu_seqlens_q, an upper bound of every q_b (it sizes
            the grid), at most max_seqlen_k. Full causal attention can use a
            second grid of 64-row tiles for one packed sequence on 256 CUs,
            with 32 query heads, 4 KV heads and max_seqlen_q == total_q <= 16384.
            With max_seqlen_k <= 262144, the second grid covers the middle
            for 17/18 or 33/34 256-row Q tiles, or the suffix for 9/10 tiles
            when max_seqlen_k >= 16384.
            Both grids read the live Q length. This does not split KV.
        batch_order: optional contiguous int32 [batch] permutation on q's
            device; sequences are dispatched in this order. With a tensor
            seqlen_k it defaults to longest first,
            ``torch.argsort(seqlen_k, descending=True, stable=True).to(torch.int32)``,
            computed on every call; a model passes the one it builds once per
            step with the rest of its attention metadata.
      Short uniform-Q chunks over a long KV prefix (fewer Q tiles than the CUs
      can run) split each sequence's KV blocks over several workgroups and
      merge bf16 partials (``fmha_fwd_mxfp8_paged_split_kv`` is the rule), with
      a cached ~17 MiB workspace per (device, stream) that lives as long as the
      process, so reuse streams. A graph captured on a stream uses that
      stream's workspace, so do not replay it concurrently with other paged
      calls on that stream.
      In this mode the KV cache is ``pa_decode_bf16``'s head_major cache
      ``kv_cache`` ``[num_pages, 2, nheads_k, 16384]`` fp8 (contiguous, from
      ``pa_decode_bf16_kv_cache`` and written by ``pa_decode_bf16_write_kv``;
      byte order: ``pa_decode_bf16_kv_offsets``), shared by all sequences and
      by the decode kernels: pass k = ``kv_cache[:, 0]`` and
      v = ``kv_cache[:, 1]`` (or k = ``kv_cache`` and v = None), and the same
      page-256 int32 ``block_table`` as the decode. Unused tokens of a page may
      hold anything, also NaN. q has heads of dim 64, the
      number of kv heads and nheads / nheads_k must be powers of two (e.g. the
      tensor-parallel splits 128/16 .. 8/1),
      ``is_causal`` must be True, and q_scale/k_scale/v_scale are per-tensor
      descales given as Python floats (None = 1; tensors are refused, convert
      them once at load time). The logit is softmax_scale * q_scale * k_scale *
      (q . k) and the output is multiplied by v_scale. As in the kernel, P is
      rounded to FP8 e4m3 (scaled by 2^8) before the PV product, while the
      softmax denominator sums the FP32 P. The LSE is always computed. Q must
      be a bshd view of contiguous bhsd memory (varlen Q: contiguous) and
      ``out`` must have its strides. The call does not sync the device, so it
      can be captured in a HIP graph.

    Returns:
        (out, lse). The kernel always touches the lse buffer; when
        return_lse=False its contents are undefined and should be ignored.
    """
    require_gfx1250_asm("fmha_fwd_mxfp8_asm")
    if block_table is not None:
        return _fmha_fwd_mxfp8_paged(
            q, k, v, q_scale, k_scale, v_scale, softmax_scale, is_causal, out,
            block_table, seqlen_k, window_left, max_seqlen_k, cu_seqlens_q,
            max_seqlen_q, batch_order,
        )  # fmt: skip
    if (
        seqlen_k is not None
        or window_left != -1
        or max_seqlen_k is not None
        or cu_seqlens_q is not None
        or max_seqlen_q is not None
        or batch_order is not None
    ):
        raise ValueError(
            "fmha_fwd_mxfp8_asm: seqlen_k, max_seqlen_k, window_left, cu_seqlens_q, "
            "max_seqlen_q and batch_order need a block_table"
        )
    batch, q_seq_len, q_head_num, qk_head_dim = q.shape
    v_head_dim = v.size(3)

    if softmax_scale is None:
        softmax_scale = qk_head_dim ** (-0.5)

    if out is None:
        # bf16 output in bhsd memory layout, returned as a bshd-shaped view.
        out_bhsd = torch.empty(
            (batch, q_head_num, q_seq_len, v_head_dim),
            dtype=torch.bfloat16,
            device=q.device,
        )
        out = out_bhsd.transpose(1, 2)

    lse = torch.empty(
        (batch, q_head_num, q_seq_len), dtype=torch.float32, device=q.device
    )

    _fmha_fwd_mxfp8_asm(
        q,
        k,
        v,
        q_scale,
        k_scale,
        v_scale,
        out,
        lse,
        float(softmax_scale),
        bool(is_causal),
        bool(return_lse),
    )
    return out, lse


@compile_ops(
    "module_fmha_fwd_mxfp8_asm",
    fc_name="fmha_fwd_mxfp8_paged_asm",
    ffi_type="ctypes",
)
def _fmha_fwd_mxfp8_paged_asm(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    block_table: Tensor,
    seqlens_k: Tensor | None,
    cu_seqlens_q: Tensor | None,
    batch_order: Tensor | None,
    split_o_ws: Tensor | None,
    split_lse_ws: Tensor | None,
    out: Tensor,
    lse: Tensor,
    max_seqlen_k: int,
    max_seqlen_q: int,
    scalar: float,
    value_scale: float,
    window_size: int,
    split_kv: int,
) -> None: ...


# Split-KV workspace of the paged kernels (used for short Q chunks over a long KV
# prefix): bf16 O partials and LSE partials behind a fixed 256 KiB region of
# arrival counters that must be zero before the first launch (every launch leaves
# it zero). Sized for the worst case of the launch rule (< 2 slots per CU), one per
# (device, stream): launches on one stream are ordered, and a graph captured on a
# stream reuses that stream's workspace. A capture on a stream without one gets
# its own buffer, zeroed as part of the graph. Entries live as long as the process,
# so callers should reuse their streams.
_FMHA_PAGED_SPLIT_COUNTER_BYTES = 256 << 10
_FMHA_PAGED_SPLIT_MAX_S = 16
_FMHA_PAGED_SPLIT_MAX_TILES = 2048
_FMHA_PAGED_SPLIT_MIN_SPAN = 5120
_FMHA_PAGED_SPLIT_WS: dict = {}
_FMHA_PAGED_SPLIT_WS_LOCK = threading.Lock()
_FMHA_PAGED_CUS: dict = {}
# The current stream's handle without building a Python Stream object; private, so
# fall back to the public spelling.
_fmha_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None) or (
    lambda index: torch.cuda.current_stream(index).cuda_stream
)


def _fmha_paged_cu_count(device: torch.device) -> int:
    cus = _FMHA_PAGED_CUS.get(device)
    if cus is None:
        cus = torch.cuda.get_device_properties(device).multi_processor_count
        _FMHA_PAGED_CUS[device] = cus
    return cus


def fmha_fwd_mxfp8_paged_split_kv(
    cus: int,
    pairs: int,
    seqlen_q: int,
    max_seqlen_k: int,
    window_left: int,
    varlen_q: bool = False,
) -> int:
    """The only split-KV rule of the paged fmha_fwd_mxfp8_asm: returns S, the
    workgroups launched per (head, batch) to share its KV blocks (a sequence
    with U < S two-block KV units uses min(S, U) of them), or 0 (no split).
    pairs = q_heads * batch. Uniform Q only: S = min(CUs / pairs, 16) >= 2, fewer
    256-row Q tiles than S, at most 2048 (head, batch, tile)s, and >= 5120 keys
    for the first Q tile. The C++ entry launches the split-KV object exactly when
    it is given S > 0 and refuses an S the object cannot run."""
    if varlen_q:
        return 0
    s = min(cus // pairs, _FMHA_PAGED_SPLIT_MAX_S)
    tiles = -(-seqlen_q // 256)
    prefix = max_seqlen_k - seqlen_q
    span = (min(window_left + 1, prefix) if window_left >= 0 else prefix) + 256
    if (
        s >= 2
        and tiles < s
        and pairs * tiles <= _FMHA_PAGED_SPLIT_MAX_TILES
        and span >= _FMHA_PAGED_SPLIT_MIN_SPAN
    ):
        return s
    return 0


def _fmha_paged_split_ws(device: torch.device) -> tuple[Tensor, Tensor]:
    key = (device, _fmha_raw_stream(device.index))
    ws = _FMHA_PAGED_SPLIT_WS.get(key)
    if ws is not None:
        return ws
    slots = 2 * _fmha_paged_cu_count(device)
    o_ws = torch.empty(slots << 15, dtype=torch.uint8, device=device)
    lse_ws = torch.empty(
        _FMHA_PAGED_SPLIT_COUNTER_BYTES + (slots << 10),
        dtype=torch.uint8,
        device=device,
    )
    lse_ws[
        :_FMHA_PAGED_SPLIT_COUNTER_BYTES
    ].zero_()  # ordered before use on this stream
    # The counter fill runs on Q's device, which need not be current.
    # A captured fill only runs on replay, so keep its workspace graph-local.
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            return o_ws, lse_ws
    with _FMHA_PAGED_SPLIT_WS_LOCK:
        return _FMHA_PAGED_SPLIT_WS.setdefault(key, (o_ws, lse_ws))


def _fmha_paged_scale(name: str, x) -> float:
    if x is None:
        return 1.0
    if isinstance(x, Tensor) or not isinstance(x, (int, float)):
        raise TypeError(
            f"fmha_fwd_mxfp8_asm: paged {name} must be a Python float (convert a "
            "tensor once, e.g. at load time; reading it here would sync the device)"
        )
    x = float(x)
    if not (math.isfinite(x) and x > 0):
        raise ValueError(f"fmha_fwd_mxfp8_asm: {name} must be finite and positive")
    return x


def _fmha_fwd_mxfp8_paged(
    q, k, v, q_scale, k_scale, v_scale, softmax_scale, is_causal, out,
    block_table, seqlen_k, window_left, max_seqlen_k, cu_seqlens_q=None,
    max_seqlen_q=None, batch_order=None,
) -> tuple[Tensor, Tensor]:  # fmt: skip
    if not is_causal:
        raise ValueError("fmha_fwd_mxfp8_asm: the paged kernels are causal only")
    if block_table.dim() != 2:
        raise ValueError("fmha_fwd_mxfp8_asm: block_table must be [batch, pages]")
    if seqlen_k is not None and not isinstance(seqlen_k, Tensor):
        raise TypeError(
            "fmha_fwd_mxfp8_asm: seqlen_k must be an int32 tensor or None; "
            "pass a uniform KV length as max_seqlen_k"
        )
    if max_seqlen_k is None:
        if seqlen_k is None:
            raise ValueError(
                "fmha_fwd_mxfp8_asm: max_seqlen_k is required when seqlen_k is None"
            )
        max_seqlen_k = block_table.size(1) * 256
    if type(max_seqlen_k) is not int:
        raise ValueError("fmha_fwd_mxfp8_asm: max_seqlen_k must be an integer")
    if type(window_left) is not int or not -1 <= window_left < (1 << 31) - 1:
        raise ValueError("fmha_fwd_mxfp8_asm: window_left must be -1 or a window")
    if v is None and k is not None and k.dim() == 4 and k.size(1) == 2:
        k, v = k[:, 0], k[:, 1]
    varlen_q = cu_seqlens_q is not None
    if (max_seqlen_q is not None) != varlen_q:
        raise ValueError(
            "fmha_fwd_mxfp8_asm: cu_seqlens_q and max_seqlen_q go together"
        )
    if (
        q.dim() != (3 if varlen_q else 4)
        or k is None
        or v is None
        or k.dim() != 3
        or v.dim() != 3
    ):
        raise ValueError(
            "fmha_fwd_mxfp8_asm: q must be [batch, seqlen_q, nheads, 64] (varlen: "
            "[total_q, nheads, 64]) and k / v the views kv_cache[:, 0] / "
            "kv_cache[:, 1] of a head_major [num_pages, 2, nheads_k, 16384] KV cache"
        )
    batch = block_table.size(0)
    if varlen_q:
        total_q, q_heads, head_dim = q.shape
        if type(max_seqlen_q) is not int:
            raise ValueError("fmha_fwd_mxfp8_asm: max_seqlen_q must be an integer")
        if cu_seqlens_q.dim() != 1 or cu_seqlens_q.numel() != batch + 1:
            raise ValueError(
                "fmha_fwd_mxfp8_asm: cu_seqlens_q must be [batch + 1] (batch = "
                "block_table.size(0))"
            )
        q_len = max_seqlen_q
    else:
        q_batch, q_len, q_heads, head_dim = q.shape
        if q_batch != batch:
            raise ValueError("fmha_fwd_mxfp8_asm: block_table must be [batch, pages]")
    kv_heads = k.size(1)
    if batch <= 0 or q_heads <= 0:
        raise ValueError("fmha_fwd_mxfp8_asm: need batch >= 1 and nheads >= 1")
    if not 0 < q_len <= max_seqlen_k <= block_table.size(1) * 256:
        raise ValueError(
            "fmha_fwd_mxfp8_asm: need 0 < seqlen_q (varlen: max_seqlen_q) <= "
            "max_seqlen_k <= block_table.size(1) * 256"
        )
    if kv_heads <= 0 or q_heads % kv_heads:
        raise ValueError("fmha_fwd_mxfp8_asm: nheads must be a multiple of nheads_k")
    # Dispatch longest first unless the caller supplied the order for this step.
    if (
        seqlen_k is not None
        and batch_order is None
        and seqlen_k.dim() == 1
        and seqlen_k.numel() > 1
    ):
        batch_order = torch.argsort(seqlen_k, descending=True, stable=True).to(
            torch.int32
        )
    if softmax_scale is None:
        softmax_scale = head_dim ** (-0.5)
    scalar = (
        _fmha_paged_scale("q_scale", q_scale)
        * _fmha_paged_scale("k_scale", k_scale)
        * _fmha_paged_scale("softmax_scale", softmax_scale)
    )
    value_scale = _fmha_paged_scale("v_scale", v_scale)
    split_kv = fmha_fwd_mxfp8_paged_split_kv(
        _fmha_paged_cu_count(q.device),
        q_heads * batch,
        q_len,
        max_seqlen_k,
        window_left,
        varlen_q,
    )
    split_o_ws = split_lse_ws = None
    if split_kv:
        split_o_ws, split_lse_ws = _fmha_paged_split_ws(q.device)
    if varlen_q:
        if out is None:
            out = torch.empty(
                (total_q, q_heads, head_dim), dtype=torch.bfloat16, device=q.device
            )
        lse = torch.empty((q_heads, total_q), dtype=torch.float32, device=q.device)
    else:
        if out is None:
            out = torch.empty(
                (batch, q_heads, q_len, head_dim),
                dtype=torch.bfloat16,
                device=q.device,
            ).transpose(1, 2)
        lse = torch.empty((batch, q_heads, q_len), dtype=torch.float32, device=q.device)
    _fmha_fwd_mxfp8_paged_asm(
        q,
        k,
        v,
        block_table,
        seqlen_k,
        cu_seqlens_q,
        batch_order,
        split_o_ws,
        split_lse_ws,
        out,
        lse,
        max_seqlen_k,
        q_len,
        float(scalar),
        float(value_scale),
        window_left + 1,
        split_kv,
    )
    return out, lse


def cmdGenFunc_mha_varlen_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor | None,
    max_seqlen_q: int,
    max_seqlen_k: int,
    min_seqlen_q: int,
    dropout_p: float,
    softmax_scale: float,
    logits_soft_cap: float,
    zero_tensors: bool,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    sink_size: int,
    return_softmax_lse: bool,
    return_dropout_randval: bool,
    out: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    alibi_slopes: torch.Tensor | None = None,
    q_descale: torch.Tensor | None = None,
    k_descale: torch.Tensor | None = None,
    v_descale: torch.Tensor | None = None,
    gen: torch.Generator | None = None,
    cu_seqlens_q_padded: torch.Tensor | None = None,
    cu_seqlens_k_padded: torch.Tensor | None = None,
    sink_ptr: torch.Tensor | None = None,
    *,
    fixed_d128: bool = False,
):
    # causal=true is the same as causal=false in this case
    causal = is_causal
    if max_seqlen_q == 1 and alibi_slopes is None:
        causal = False
    if block_table is None:
        if q.dtype == dtypes.fp16:
            dtype_token = "fp16"
        elif q.dtype == dtypes.bf16:
            dtype_token = "bf16"
        elif q.dtype == dtypes.fp8:
            if out is None or out.dtype == dtypes.bf16:
                dtype_token = "fp8bf16"
            else:
                raise NotImplementedError("Unsupported output dtype for FP8 MHA")
        else:
            raise NotImplementedError("Unsupported dtype for MHA")
        logits_positive = 0.0 < logits_soft_cap
        has_bias = bias is not None
        has_alibi = alibi_slopes is not None
        no_mask = (
            (not causal) and (window_size_left == -1) and (window_size_right == -1)
        )
        use_mask = not no_mask
        return_lse = return_softmax_lse
        dropout_zero = dropout_p == 0
        skip_zero = min_seqlen_q == 0
        has_qscale = q_descale is None or k_descale is None or v_descale is None
        suffix, _ = compose_mha_fwd_variant_suffix_and_filter(
            dtype=dtype_token,
            logits_positive=logits_positive,
            has_bias=has_bias,
            has_alibi=has_alibi,
            use_mask=use_mask,
            return_lse=return_lse,
            dropout_zero=dropout_zero,
            skip_zero=skip_zero,
            has_qscale=has_qscale,
            fixed_d128=fixed_d128,
        )
        md_name = f"mha_varlen_fwd{suffix}"
        variants = get_mha_varlen_prebuild_variants_by_names([md_name], CK_DIR)
        blob_gen_cmd = variants[0]["blob_gen_cmd"]
    else:
        md_name = "mha_varlen_fwd"
        filter_fwd_splitkv1 = "*"  # get_fwd_splitkv_combine_blobs()
        filter_fwd_splitkv2 = "*"  # get_fwd_splitkv_blobs()
        if q.dtype == dtypes.fp16:
            md_name += "_fp16"
            filter_fwd_splitkv1 += "_fp16*"
            filter_fwd_splitkv2 += "_fp16*"
        elif q.dtype == dtypes.bf16:
            md_name += "_bf16"
            filter_fwd_splitkv1 += "_bf16*"
            filter_fwd_splitkv2 += "_bf16*"
        else:
            raise NotImplementedError(f"paged KV does not support {q.dtype}")
        if 0.0 < logits_soft_cap:
            md_name += "_logits"
            filter_fwd_splitkv2 += "_logits*"
        else:
            md_name += "_nlogits"
            filter_fwd_splitkv2 += "_nlogits*"
        if bias is not None:
            md_name += "_bias"
            filter_fwd_splitkv2 += "_bias*"
        elif alibi_slopes is not None:
            md_name += "_alibi"
            filter_fwd_splitkv2 += "_alibi*"
        else:
            md_name += "_nbias"
            filter_fwd_splitkv2 += "_nbias*"
        if not causal and window_size_left == -1 and window_size_right == -1:
            md_name += "_nmask"
            filter_fwd_splitkv2 += "_nmask*"
        else:
            md_name += "_mask"
            filter_fwd_splitkv2 += "_m*"
        md_name += "_pagedkv"
        filter_fwd_splitkv2 += "_pagedkv*"
        filter_fwd_splitkv = f"{filter_fwd_splitkv1}@{filter_fwd_splitkv2}"
        blob_gen_cmd = [
            f"{CK_DIR}/example/ck_tile/01_fmha/generate.py -d fwd "
            "--receipt 200 --filter {} --output_dir {{}}".format('" "')
            + _ck_targets_flag()
        ]
        blob_gen_cmd.append(
            f"{CK_DIR}/example/ck_tile/01_fmha/generate.py -d fwd_splitkv "
            "--receipt 200 --filter {} --output_dir {{}}".format(filter_fwd_splitkv)
            + _ck_targets_flag()
        )
    return {
        "md_name": md_name,
        "blob_gen_cmd": blob_gen_cmd,
    }


def gen_mha_varlen_fwd_fake_tensor(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor | None,
    max_seqlen_q: int,
    max_seqlen_k: int,
    min_seqlen_q: int,
    dropout_p: float,
    softmax_scale: float,
    logits_soft_cap: float,
    zero_tensors: bool,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    sink_size: int,
    return_softmax_lse: bool,
    return_dropout_randval: bool,
    out: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    alibi_slopes: torch.Tensor | None = None,
    q_descale: torch.Tensor | None = None,
    k_descale: torch.Tensor | None = None,
    v_descale: torch.Tensor | None = None,
    gen: torch.Generator | None = None,
    cu_seqlens_q_padded: torch.Tensor | None = None,
    cu_seqlens_k_padded: torch.Tensor | None = None,
    sink_ptr: Tensor | None = None,
    *,
    batch_invariant: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    device = q.device
    dtype = q.dtype

    total_q = q.size(0)
    num_heads = q.size(1)
    head_size_v = v.size(-1)

    if out is not None:
        out_tensor = out
    else:
        out_dtype = dtypes.bf16 if dtype == dtypes.fp8 else dtype
        out_shape = (total_q, num_heads, head_size_v)
        out_tensor = torch.empty(out_shape, device=device, dtype=out_dtype)

    if return_softmax_lse:
        softmax_lse_shape = (num_heads, total_q)
        softmax_lse_tensor = torch.empty(
            softmax_lse_shape, device=device, dtype=torch.float32
        )
    else:
        softmax_lse_tensor = torch.empty((0,), device=device, dtype=torch.float32)

    if return_dropout_randval:
        p_shape = (num_heads, total_q, max_seqlen_k)
        p_tensor = torch.empty(p_shape, device=device, dtype=torch.uint8)
    else:
        p_tensor = torch.empty((0,), device=device)

    rng_state_tensor = torch.empty((2,), device=device, dtype=torch.int64)

    return [out_tensor, softmax_lse_tensor, p_tensor, rng_state_tensor]


@compile_ops(
    "module_mha_varlen_fwd",
    fc_name="mha_varlen_fwd",
    gen_func=cmdGenFunc_mha_varlen_fwd,
    gen_fake=gen_mha_varlen_fwd_fake_tensor,
)
def mha_varlen_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor | None,
    max_seqlen_q: int,
    max_seqlen_k: int,
    min_seqlen_q: int,
    dropout_p: float,
    softmax_scale: float,
    logits_soft_cap: float,
    zero_tensors: bool,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    sink_size: int,
    return_softmax_lse: bool,
    return_dropout_randval: bool,
    out: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    alibi_slopes: torch.Tensor | None = None,
    q_descale: torch.Tensor | None = None,
    k_descale: torch.Tensor | None = None,
    v_descale: torch.Tensor | None = None,
    gen: torch.Generator | None = None,
    cu_seqlens_q_padded: torch.Tensor | None = None,
    cu_seqlens_k_padded: torch.Tensor | None = None,
    sink_ptr: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]: ...


@compile_ops(
    "module_mha_varlen_fwd",
    fc_name="mha_varlen_fwd",
    gen_func=functools.partial(cmdGenFunc_mha_varlen_fwd, fixed_d128=True),
    gen_fake=gen_mha_varlen_fwd_fake_tensor,
)
def mha_varlen_fwd_fixed_d128(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor | None,
    max_seqlen_q: int,
    max_seqlen_k: int,
    min_seqlen_q: int,
    dropout_p: float,
    softmax_scale: float,
    logits_soft_cap: float,
    zero_tensors: bool,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    sink_size: int,
    return_softmax_lse: bool,
    return_dropout_randval: bool,
    out: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    alibi_slopes: torch.Tensor | None = None,
    q_descale: torch.Tensor | None = None,
    k_descale: torch.Tensor | None = None,
    v_descale: torch.Tensor | None = None,
    gen: torch.Generator | None = None,
    cu_seqlens_q_padded: torch.Tensor | None = None,
    cu_seqlens_k_padded: torch.Tensor | None = None,
    sink_ptr: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]: ...


# Keep pointer dispatch opaque to torch.compile. The output metadata is
# identical to CK, including its optional dropout bytes and saved RNG state.
@torch_compile_guard(
    mutates_args=["out"], device="cuda", gen_fake=gen_mha_varlen_fwd_fake_tensor
)
def _flydsl_varlen_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor | None,
    max_seqlen_q: int,
    max_seqlen_k: int,
    min_seqlen_q: int,
    dropout_p: float,
    softmax_scale: float,
    logits_soft_cap: float,
    zero_tensors: bool,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    sink_size: int,
    return_softmax_lse: bool,
    return_dropout_randval: bool,
    out: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    alibi_slopes: torch.Tensor | None = None,
    q_descale: torch.Tensor | None = None,
    k_descale: torch.Tensor | None = None,
    v_descale: torch.Tensor | None = None,
    cu_seqlens_q_padded: torch.Tensor | None = None,
    cu_seqlens_k_padded: torch.Tensor | None = None,
    sink_ptr: Tensor | None = None,
    *,
    batch_invariant: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    if not _FLYDSL_AVAILABLE:
        raise RuntimeError(f"{_FMHA_ARCH} varlen forward requires FlyDSL")
    from .flydsl.fmha_kernels import flydsl_mha_varlen_fwd

    result = flydsl_mha_varlen_fwd(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale=softmax_scale,
        causal=is_causal,
        dropout_p=dropout_p,
        logits_soft_cap=logits_soft_cap,
        window_size=(window_size_left, window_size_right, sink_size),
        bias=bias,
        alibi_slopes=alibi_slopes,
        return_lse=return_softmax_lse,
        return_attn_probs=return_dropout_randval,
        block_table=block_table,
        out=out,
        sink_ptr=sink_ptr,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        cu_seqlens_q_padded=cu_seqlens_q_padded,
        cu_seqlens_k_padded=cu_seqlens_k_padded,
        return_aux=True,
        strict=True,
        zero_tensors=zero_tensors,
        batch_invariant=batch_invariant,
    )
    if result is None:
        raise RuntimeError(f"FlyDSL declined the {_FMHA_ARCH} varlen forward")
    return result


def gen_fmha_v3_varlen_fwd_fake_tensor(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    min_seqlen_q: int,
    dropout_p: float,
    softmax_scale: float,
    logits_soft_cap: float,
    zero_tensors: bool,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    return_softmax_lse: bool,
    return_dropout_randval: bool,
    how_v3_bf16_cvt: int,
    out: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    alibi_slopes: torch.Tensor | None = None,
    q_descale: Tensor | None = None,
    k_descale: Tensor | None = None,
    v_descale: Tensor | None = None,
    gen: torch.Generator | None = None,
    cu_seqlens_q_padded: torch.Tensor | None = None,
    cu_seqlens_k_padded: torch.Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    device = q.device
    dtype = q.dtype

    total_q = q.size(0)
    num_heads = q.size(1)
    head_size_v = v.size(-1)

    if out is not None:
        out_tensor = out
    else:
        out_shape = (total_q, num_heads, head_size_v)
        out_tensor = torch.empty(out_shape, device=device, dtype=dtype)

    if return_softmax_lse:
        softmax_lse_shape = (num_heads, total_q)
        softmax_lse_tensor = torch.empty(
            softmax_lse_shape, device=device, dtype=torch.float32
        )
    else:
        softmax_lse_tensor = torch.empty((0,), device=device, dtype=torch.float32)

    if return_dropout_randval:
        p_shape = (num_heads, total_q, max_seqlen_k)
        p_tensor = torch.empty(p_shape, device=device, dtype=torch.uint8)
    else:
        p_tensor = torch.empty((0,), device=device)

    rng_state_tensor = torch.empty((2,), device=device, dtype=torch.int64)

    return [out_tensor, softmax_lse_tensor, p_tensor, rng_state_tensor]


@compile_ops(
    "module_fmha_v3_varlen_fwd",
    fc_name="fmha_v3_varlen_fwd",
    gen_fake=gen_fmha_v3_varlen_fwd_fake_tensor,
)
def fmha_v3_varlen_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    min_seqlen_q: int,
    dropout_p: float,
    softmax_scale: float,
    logits_soft_cap: float,
    zero_tensors: bool,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    return_softmax_lse: bool,
    return_dropout_randval: bool,
    how_v3_bf16_cvt: int,
    out: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    alibi_slopes: torch.Tensor | None = None,
    q_descale: Tensor | None = None,
    k_descale: Tensor | None = None,
    v_descale: Tensor | None = None,
    gen: torch.Generator | None = None,
    cu_seqlens_q_padded: torch.Tensor | None = None,
    cu_seqlens_k_padded: torch.Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]: ...


def cmdGenFunc_mha_bwd(
    dout: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    softmax_lse: Tensor,
    dropout_p: float,
    softmax_scale: float,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    deterministic: bool,
    dq: Tensor | None = None,
    dk: Tensor | None = None,
    dv: Tensor | None = None,
    dbias: Tensor | None = None,
    bias: Tensor | None = None,
    alibi_slopes: Tensor | None = None,
    rng_state: Tensor | None = None,
    gen: Generator | None = None,
    sink: Tensor | None = None,
    d_sink: Tensor | None = None,
):
    md_name = "mha_bwd"
    filter1 = "*"  # get_bwd_dot_do_o_blobs()
    filter2 = "*"  # get_bwd_convert_dq_blobs()
    filter3 = "*"  # get_bwd_dq_dk_dv_blobs()
    if q.dtype == dtypes.fp16:
        md_name += "_fp16"
        filter1 += "fp16*"
        filter2 += "fp16*"
        filter3 += "fp16*"
    elif q.dtype == dtypes.bf16:
        md_name += "_bf16"
        filter1 += "bf16*"
        filter2 += "bf16*"
        filter3 += "bf16*"
    if bias is not None:
        md_name += "_bias"
        filter3 += "_bias*"
    elif alibi_slopes is not None:
        md_name += "_alibi"
        filter3 += "_alibi*"
    else:
        md_name += "_nbias"
        filter3 += "_nbias*"
    if dbias is not None:
        md_name += "_dbias"
        filter3 += "_dbias*"
    else:
        md_name += "_ndbias"
        filter3 += "_ndbias*"
    if not is_causal and window_size_left == -1 and window_size_right == -1:
        md_name += "_nmask"
        filter3 += "_nmask*"
    else:
        md_name += "_mask"
        filter3 += "_mask*"
    if dropout_p == 0:
        md_name += "_ndropout"
        filter3 += "_ndropout*"
    else:
        md_name += "_dropout"
        filter3 += "_dropout*"
    if deterministic:
        md_name += "_deterministic"
        filter2 += "_deterministic*"
        filter3 += "_deterministic*"
    else:
        md_name += "_ndeterministic"
        filter2 += "_ndeterministic*"
        filter3 += "_ndeterministic*"

    filter = f"{filter1}@{filter2}@{filter3}"

    blob_gen_cmd = [
        f"{CK_DIR}/example/ck_tile/01_fmha/generate.py -d bwd "
        "--receipt 300 --filter {} --output_dir {{}}".format(filter)
        + _ck_targets_flag(),
        f"{AITER_META_DIR}/hsa/codegen.py -m fmha_v3_bwd --output_dir {{}}",
    ]
    return {
        "md_name": md_name,
        "blob_gen_cmd": blob_gen_cmd,
        "flags_extra_cc": ["-DONLY_FAV3=0"],
    }


def common_mha_bwd_fake_tensors(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    dq: Tensor | None = None,
    dk: Tensor | None = None,
    dv: Tensor | None = None,
):
    batch_size = q.size(0)
    seqlen_q = q.size(1)
    num_heads = q.size(2)
    head_size_q = q.size(3)
    head_size_v = v.size(3)
    seqlen_k = k.size(1)
    num_heads_k = k.size(2)

    if dq is None:
        dq = torch.empty_like(q)  # (batch_size, seqlen_q, num_heads, head_size_q)
    else:
        assert dq.dtype == q.dtype, "dq must have the same dtype as q"
        assert dq.device == q.device, "dq must be on the same device as q"
        assert dq.stride(-1) == 1, "dq must have contiguous last dimension"
        assert dq.shape == (
            batch_size,
            seqlen_q,
            num_heads,
            head_size_q,
        ), "dq has incorrect shape"

    if dk is None:
        dk = torch.empty_like(k)  # (batch_size, seqlen_k, num_heads_k, head_size_q)
    else:
        assert dk.dtype == q.dtype, "dk must have the same dtype as q"
        assert dk.device == q.device, "dk must be on the same device as q"
        assert dk.stride(-1) == 1, "dk must have contiguous last dimension"
        assert dk.shape == (
            batch_size,
            seqlen_k,
            num_heads_k,
            head_size_q,
        ), "dk has incorrect shape"

    if dv is None:
        dv = torch.empty_like(v)  # (batch_size, seqlen_k, num_heads_k, head_size_v)
    else:
        assert dv.dtype == q.dtype, "dv must have the same dtype as q"
        assert dv.device == q.device, "dv must be on the same device as q"
        assert dv.stride(-1) == 1, "dv must have contiguous last dimension"
        assert dv.shape == (
            batch_size,
            seqlen_k,
            num_heads_k,
            head_size_v,
        ), "dv has incorrect shape"

    softmax_d = torch.empty(
        (batch_size, num_heads, seqlen_q),  # {batch_size, num_heads, seqlen_q}
        dtype=torch.float32,
        device=q.device,
    )

    return [dq, dk, dv, softmax_d]


def gen_mha_bwd_fake_tensors(
    dout: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    softmax_lse: Tensor,
    dropout_p: float,
    softmax_scale: float,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    deterministic: bool,
    dq: Tensor | None = None,
    dk: Tensor | None = None,
    dv: Tensor | None = None,
    dbias: Tensor | None = None,
    bias: Tensor | None = None,
    alibi_slopes: Tensor | None = None,
    rng_state: Tensor | None = None,
    gen: Generator | None = None,
    sink: Tensor | None = None,
    d_sink: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    return common_mha_bwd_fake_tensors(q, k, v, dq, dk, dv)


@compile_ops(
    "module_mha_bwd",
    fc_name="mha_bwd",
    gen_func=cmdGenFunc_mha_bwd,
    gen_fake=gen_mha_bwd_fake_tensors,
)
def _mha_bwd_ck(
    dout: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    softmax_lse: Tensor,
    dropout_p: float,
    softmax_scale: float,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    deterministic: bool,
    dq: Tensor | None = None,
    dk: Tensor | None = None,
    dv: Tensor | None = None,
    dbias: Tensor | None = None,
    bias: Tensor | None = None,
    alibi_slopes: Tensor | None = None,
    rng_state: Tensor | None = None,
    gen: Generator | None = None,
    sink: Tensor | None = None,
    d_sink: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]: ...


def mha_bwd(
    dout: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    softmax_lse: Tensor,
    dropout_p: float,
    softmax_scale: float,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    deterministic: bool,
    dq: Tensor | None = None,
    dk: Tensor | None = None,
    dv: Tensor | None = None,
    dbias: Tensor | None = None,
    bias: Tensor | None = None,
    alibi_slopes: Tensor | None = None,
    rng_state: Tensor | None = None,
    gen: Generator | None = None,
    sink: Tensor | None = None,
    d_sink: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    # Keep aliases visible to Inductor. A custom op cannot both mutate a
    # supplied buffer and return that same tensor as a fresh result.
    compiled = torch.compiler.is_compiling()
    result = _dispatch_mha_bwd(
        dout,
        q,
        k,
        v,
        out,
        softmax_lse,
        dropout_p,
        softmax_scale,
        is_causal,
        window_size_left,
        window_size_right,
        deterministic,
        None if compiled else dq,
        None if compiled else dk,
        None if compiled else dv,
        dbias,
        bias,
        alibi_slopes,
        rng_state,
        gen,
        sink,
        d_sink,
    )
    if compiled:
        gq, gk, gv, delta = result
        return (
            dq.copy_(gq) if dq is not None else gq,
            dk.copy_(gk) if dk is not None else gk,
            dv.copy_(gv) if dv is not None else gv,
            delta,
        )
    return result


@torch_compile_guard(
    mutates_args=["dq", "dk", "dv", "dbias", "d_sink"],
    gen_fake=gen_mha_bwd_fake_tensors,
    calling_func_=mha_bwd,
)
def _dispatch_mha_bwd(*args, **kwargs):
    if _use_dense_flydsl():
        from .flydsl.fmha_kernels import flydsl_mha_bwd

        return flydsl_mha_bwd(*args, **kwargs)
    if _dense_on_gfx942():
        raise RuntimeError("gfx942 dense attention backward requires FlyDSL")
    return _mha_bwd_ck(*args, **kwargs)


def gen_fmha_v3_bwd_fake_tensors(
    dout: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    softmax_lse: Tensor,
    dropout_p: float,
    softmax_scale: float,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    deterministic: bool,
    is_v3_atomic_fp32: bool,
    how_v3_bf16_cvt: int,
    dq: Tensor | None = None,
    dk: Tensor | None = None,
    dv: Tensor | None = None,
    alibi_slopes: Tensor | None = None,
    rng_state: Tensor | None = None,
    gen: Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    return common_mha_bwd_fake_tensors(q, k, v, dq, dk, dv)


@compile_ops(
    "module_fmha_v3_bwd", fc_name="fmha_v3_bwd", gen_fake=gen_fmha_v3_bwd_fake_tensors
)
def fmha_v3_bwd(
    dout: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    softmax_lse: Tensor,
    dropout_p: float,
    softmax_scale: float,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    deterministic: bool,
    is_v3_atomic_fp32: bool,
    how_v3_bf16_cvt: int,
    dq: Tensor | None = None,
    dk: Tensor | None = None,
    dv: Tensor | None = None,
    alibi_slopes: Tensor | None = None,
    rng_state: Tensor | None = None,
    gen: Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]: ...


def cmdGenFunc_mha_varlen_bwd(
    dout: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    softmax_lse: Tensor,
    cu_seqlens_q: Tensor,
    cu_seqlens_k: Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float,
    softmax_scale: float,
    zero_tensors: bool,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    deterministic: bool,
    dq: Tensor | None = None,
    dk: Tensor | None = None,
    dv: Tensor | None = None,
    alibi_slopes: Tensor | None = None,
    rng_state: Tensor | None = None,
    gen: Generator | None = None,
    cu_seqlens_q_padded: Tensor | None = None,
    cu_seqlens_k_padded: Tensor | None = None,
    sink: Tensor | None = None,
    d_sink: Tensor | None = None,
) -> dict[str, Any]:
    md_name = "mha_varlen_bwd"
    filter1 = "*"  # get_bwd_dot_do_o_blobs()
    filter2 = "*"  # get_bwd_convert_dq_blobs()
    filter3 = "*"  # get_bwd_dq_dk_dv_blobs()
    if q.dtype == dtypes.fp16:
        md_name += "_fp16"
        filter1 += "fp16*"
        filter2 += "fp16*"
        filter3 += "fp16*"
    elif q.dtype == dtypes.bf16:
        md_name += "_bf16"
        filter1 += "bf16*"
        filter2 += "bf16*"
        filter3 += "bf16*"
    if alibi_slopes is None:
        md_name += "_nbias"
        filter3 += "_nbias*"
    else:
        md_name += "_alibi"
        filter3 += "_alibi*"
    if not is_causal and window_size_left == -1 and window_size_right == -1:
        md_name += "_nmask"
        filter3 += "_nmask*"
    else:
        md_name += "_mask"
        filter3 += "_mask*"
    if dropout_p == 0:
        md_name += "_ndropout"
        filter3 += "_ndropout*"
    else:
        md_name += "_dropout"
        filter3 += "_dropout*"
    if deterministic:
        md_name += "_deterministic"
        filter2 += "_deterministic*"
        filter3 += "_deterministic*"
    else:
        md_name += "_ndeterministic"
        filter2 += "_ndeterministic*"
        filter3 += "_ndeterministic*"
    filter = f"{filter1}@{filter2}@{filter3}"

    blob_gen_cmd = [
        f"{CK_DIR}/example/ck_tile/01_fmha/generate.py -d bwd "
        "--receipt 400 --filter {} --output_dir {{}}".format(filter)
        + _ck_targets_flag(),
        f"{AITER_META_DIR}/hsa/codegen.py -m fmha_v3_bwd --output_dir {{}}",
    ]
    return {
        "md_name": md_name,
        "blob_gen_cmd": blob_gen_cmd,
        "flags_extra_cc": ["-DONLY_FAV3=0"],
    }


def cmdGenFunc_mha_batch_prefill(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu_seqlens_q: Tensor,
    kv_indptr: Tensor,
    kv_page_indices: Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float,
    softmax_scale: float,
    logits_soft_cap: float,
    zero_tensors: bool,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    sink_size: int,
    return_softmax_lse: bool,
    return_dropout_randval: bool,
    out: Tensor | None = None,
    bias: Tensor | None = None,
    alibi_slopes: Tensor | None = None,
    # Per-tensor descale for PERTENSOR mode (Q/K/V each have one scale value)
    q_descale: Tensor | None = None,  # [1] per-tensor Q descale
    k_descale: Tensor | None = None,  # [1] per-tensor K descale
    v_descale: Tensor | None = None,  # [1] per-tensor V descale
    # Per-page descale for KV_BLOCKSCALE mode (Q per-tensor, K/V per-page)
    # Mutually exclusive with k_descale/v_descale
    kv_block_descale: Tensor | None = None,  # [num_block, num_kv_head, 2]
    kv_last_page_lens: Tensor | None = None,
    block_table: Tensor | None = None,
    seqlen_k: Tensor | None = None,
    sink_ptr: Tensor | None = None,
    gen: Generator | None = None,
):
    # causal=true is the same as causal=false in this case
    causal = is_causal
    if max_seqlen_q == 1 and alibi_slopes is None and sink_ptr is None:
        causal = False
    if window_size_left >= max_seqlen_k:
        window_size_left = -1
    if window_size_right >= max_seqlen_k:
        window_size_right = -1
    md_name = "mha_batch_prefill"
    filter_fwd = "*"  # get_fwd_blobs()
    if q.dtype == torch.float16:
        md_name += "_fp16"
        filter_fwd += "fp16*"
    elif q.dtype == torch.bfloat16:
        md_name += "_bf16"
        filter_fwd += "bf16*"
    elif q.dtype == dtypes.fp8:
        if out is None or out.dtype == dtypes.bf16:
            md_name += "_fp8bf16"
            filter_fwd += "fp8bf16*"
        else:
            raise NotImplementedError("Unsupported output dtype for FP8 MHA")
    if 0.0 < logits_soft_cap:
        md_name += "_logits"
        filter_fwd += "_logits*"
    else:
        md_name += "_nlogits"
        filter_fwd += "_nlogits*"
    if alibi_slopes is None:
        md_name += "_nbias"
        filter_fwd += "_nbias*"
    else:
        md_name += "_alibi"
        filter_fwd += "_alibi*"
    has_mask = (
        causal
        or window_size_left != -1
        or window_size_right != -1
        or sink_ptr is not None
    )
    if not has_mask:
        md_name += "_nmask"
        filter_fwd += "_nmask*"
    else:
        md_name += "_mask"
        filter_fwd += "_mask*"
    if return_softmax_lse:
        md_name += "_lse"
        filter_fwd += "_lse*"
    else:
        md_name += "_nlse"
        filter_fwd += "_nlse*"
    if dropout_p == 0:
        md_name += "_ndropout"
        filter_fwd += "_ndropout*"
    else:
        md_name += "_dropout"
        filter_fwd += "_dropout*"
    if kv_block_descale is not None:
        # KV_BLOCKSCALE: Q per-tensor, K/V per-page
        md_name += "_kv_blockscale"
        filter_fwd += "_kv_blockscale*"
    elif q_descale is None or k_descale is None or v_descale is None:
        md_name += "_nqscale"
        filter_fwd += "_nqscale*"
    else:
        # PERTENSOR: per-tensor quantization
        md_name += "_pertensor"
        filter_fwd += "_pertensor*"
    has_effective_sink = sink_ptr is not None or (sink_size > 0 and has_mask)
    if has_effective_sink:
        md_name += "_sink"
        filter_fwd += "_sink*"
    else:
        md_name += "_nsink"
        filter_fwd += "_nsink*"
    blob_gen_cmd = [
        f"{CK_DIR}/example/ck_tile/01_fmha/generate.py -d batch_prefill "
        "--receipt 200 --filter {} --output_dir {{}}".format(filter_fwd)
    ]
    return {
        "md_name": md_name,
        "blob_gen_cmd": blob_gen_cmd,
    }


def gen_mha_varlen_bwd_fake_tensors_common(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu_seqlens_q: Tensor,
    max_seqlen_q: int,
    zero_tensors: bool,
    dq: Tensor | None = None,
    dk: Tensor | None = None,
    dv: Tensor | None = None,
):
    num_heads = q.size(1)

    batch_size = cu_seqlens_q.numel() - 1
    dq_ = torch.empty_like(q)
    dk_ = torch.empty_like(k)
    dv_ = torch.empty_like(v)
    if dq is not None:
        dq_ = dq
    else:
        dq_ = torch.empty_like(q)

    if dk is not None:
        dk_ = dk
    else:
        dk_ = torch.empty_like(k)

    if dv is not None:
        dv_ = dv
    else:
        dv_ = torch.empty_like(v)

    softmax_d = torch.empty(batch_size, num_heads, max_seqlen_q, dtype=torch.float)

    if zero_tensors:
        dq_.zero_()
        softmax_d.zero_()

    return dq_, dk_, dv_, softmax_d


def gen_mha_varlen_bwd_fake_tensors(
    dout: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    softmax_lse: Tensor,
    cu_seqlens_q: Tensor,
    cu_seqlens_k: Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float,
    softmax_scale: float,
    zero_tensors: bool,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    deterministic: bool,
    dq: Tensor | None = None,
    dk: Tensor | None = None,
    dv: Tensor | None = None,
    alibi_slopes: Tensor | None = None,
    rng_state: Tensor | None = None,
    gen: Generator | None = None,
    sink: Tensor | None = None,
    d_sink: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    return gen_mha_varlen_bwd_fake_tensors_common(
        q, k, v, cu_seqlens_q, max_seqlen_q, zero_tensors, dq, dk, dv
    )
    # return common_mha_bwd_fake_tensors(q, k, v, dq, dk, dv)


@compile_ops(
    "module_mha_varlen_bwd",
    fc_name="mha_varlen_bwd",
    gen_func=cmdGenFunc_mha_varlen_bwd,
    gen_fake=gen_mha_varlen_bwd_fake_tensors,
)
def mha_varlen_bwd(
    dout: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    softmax_lse: Tensor,
    cu_seqlens_q: Tensor,
    cu_seqlens_k: Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float,
    softmax_scale: float,
    zero_tensors: bool,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    deterministic: bool,
    dq: Tensor | None = None,
    dk: Tensor | None = None,
    dv: Tensor | None = None,
    alibi_slopes: Tensor | None = None,
    rng_state: Tensor | None = None,
    gen: Generator | None = None,
    cu_seqlens_q_padded: Tensor | None = None,
    cu_seqlens_k_padded: Tensor | None = None,
    sink: Tensor | None = None,
    d_sink: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]: ...


def gen_fmha_v3_varlen_bwd_fake_tensor(
    dout: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    softmax_lse: Tensor,
    cu_seqlens_q: Tensor,
    cu_seqlens_k: Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float,
    softmax_scale: float,
    zero_tensors: bool,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    deterministic: bool,
    is_v3_atomic_fp32: bool,
    how_v3_bf16_cvt: int,
    dq: Tensor | None = None,
    dk: Tensor | None = None,
    dv: Tensor | None = None,
    alibi_slopes: Tensor | None = None,
    rng_state: Tensor | None = None,
    gen: Generator | None = None,
    cu_seqlens_q_padded: Tensor | None = None,
    cu_seqlens_k_padded: Tensor | None = None,
):
    return gen_mha_varlen_bwd_fake_tensors_common(
        q, k, v, cu_seqlens_q, max_seqlen_q, zero_tensors, dq, dk, dv
    )
    # return common_mha_bwd_fake_tensors(q, k, v, dq, dk, dv)


@compile_ops(
    "module_fmha_v3_varlen_bwd",
    fc_name="fmha_v3_varlen_bwd",
    gen_fake=gen_fmha_v3_varlen_bwd_fake_tensor,
)
def fmha_v3_varlen_bwd(
    dout: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    softmax_lse: Tensor,
    cu_seqlens_q: Tensor,
    cu_seqlens_k: Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float,
    softmax_scale: float,
    zero_tensors: bool,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    deterministic: bool,
    is_v3_atomic_fp32: bool,
    how_v3_bf16_cvt: int,
    dq: Tensor | None = None,
    dk: Tensor | None = None,
    dv: Tensor | None = None,
    alibi_slopes: Tensor | None = None,
    rng_state: Tensor | None = None,
    gen: Generator | None = None,
    cu_seqlens_q_padded: Tensor | None = None,
    cu_seqlens_k_padded: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]: ...


def _reject_sink_autograd(entry, bwd_entry, grad_enabled, sink_ptr, q, k, v):
    """The dense FlyDSL backward can return a sink gradient to autograd."""
    if (
        sink_ptr is not None
        and entry == "flash_attn_func"
        and _supports_dense_flydsl(q, v)
        and q.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return
    if (
        sink_ptr is not None
        and grad_enabled
        and any(t.requires_grad for t in (q, k, v, sink_ptr))
    ):
        raise NotImplementedError(
            f"attention sink is not differentiable through {entry}; call under "
            f"torch.no_grad() for inference, or use {bwd_entry} with d_sink"
        )


def maybe_contiguous(x):
    return x.contiguous() if x is not None and x.stride(-1) != 1 else x


def _one_token_row_stride(x):
    """Give a one-token tensor a token stride of one full row, without a copy.

    The ASM varlen kernels misread a token stride shorter than a row, such as 0
    from `expand()`. One token never steps the stride, so a row-sized stride
    reads the same data.
    """
    if x.size(0) == 1 and x.stride(0) < x.size(-1):
        return x.as_strided(x.shape, (x[0].numel(), *x.stride()[1:]))
    return x


def _native_splitkv_heuristic(batch, nhead_q, seqlen_q, seqlen_k, num_cu):
    # Pick split-KV group count G for the native D64 kernel. G == 0 keeps
    # the regular dense dispatch. Tuned on 100 measured shapes
    # (fmha_native scripts/splitkv_heuristic.py).
    # nwg = workgroups (occupancy); skvt = KV tiles (reduction work to split).
    # Tile sizes are the kernel block geometry: kM0=128 query, kN0=64 key.
    SQ_TILE = 128
    KV_TILE = 64

    def snap(x):
        # Largest split in {2,4,8,16} that is <= x (0 if none).
        g = 0
        for c in (2, 4, 8, 16):
            if c <= x:
                g = c
        return g

    sqt = (seqlen_q + SQ_TILE - 1) // SQ_TILE
    skvt = (seqlen_k + KV_TILE - 1) // KV_TILE
    nwg = batch * nhead_q * sqt

    # Cap G so each split keeps enough KV tiles to amortize combine cost.
    kvdiv = 10 if nwg < 24 else 28
    kv_cap = snap(skvt / kvdiv)

    # Regime A -- undersubscribed: split to fill the machine, capped by KV work.
    if nwg < num_cu:
        occ_cap = snap(3.5 * num_cu / nwg)
        return min(occ_cap, kv_cap)

    # Regime B -- saturated: batch >= 2 has ample independent work, split is loss.
    if batch >= 2:
        return 0

    # batch == 1: a small split hides the long per-CU KV reduction, but only if
    # KV is long enough relative to oversubscription.
    over = nwg / num_cu
    if skvt < 10 * over and over < 30:
        return 0

    # Modest split; fewer heads leave more headroom, extreme corner splits more.
    g = 4 if nhead_q <= 8 else 2
    if over >= 30:
        g = max(g, snap(skvt / 160))
    return min(g, kv_cap) if kv_cap > 0 else 0


# Shortest query and KV lengths that go to the head-dim-32 kernel (see can_impl_fmha_fwd_hd32).
_HD32_MIN_SEQLEN_Q = 512
_HD32_MIN_SEQLEN_K = 4096


@functools.lru_cache(maxsize=1)
def _hd32_kernel_usable() -> bool:
    """Whether the head-dim-32 kernel builds here; builds it on the first call."""
    try:
        t = torch.zeros((1, 1, 1, 32), dtype=torch.bfloat16, device="cuda")
        fmha_fwd_hd32(t, t, t)
    except (RuntimeError, OSError, ImportError) as e:
        logger.warning(f"fmha_fwd_hd32 is not usable, using FlyDSL: {e!r}")
        return False
    return True


def _empty_kv_lse(q, sink, *, scaled_fp8, opus_compatible):
    """Preserve the public empty-KV contract independently of kernel selection."""
    shape = (q.size(0), q.size(2), q.size(1))
    if scaled_fp8 or (ENABLE_CK and opus_compatible):
        # The scaled FP8 and OPUS interfaces report the log of the
        # denominator, including the virtual sink when one is present.
        if sink is not None:
            return (
                sink[None, :, None]
                .expand(shape)
                .clone(memory_format=torch.contiguous_format)
            )
        value = -torch.inf
    else:
        # Historical CK and CK-free frontends use different sentinels.
        value = torch.inf if ENABLE_CK else 0.0
    return q.new_full(shape, value, dtype=torch.float32)


def _flash_attn_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    sink_size: int,
    bias: torch.Tensor | None,
    alibi_slopes: torch.Tensor | None,
    q_descale: torch.Tensor | None,
    k_descale: torch.Tensor | None,
    v_descale: torch.Tensor | None,
    return_lse: bool,
    return_softmax: bool,
    how_v3_bf16_cvt: int | None = 1,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_kv: torch.Tensor | None = None,
    sink_ptr: Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    batch_size, seqlen_q, nhead_q, hdim_q = q.shape
    _, seqlen_k, nhead_k, hdim_v = v.shape
    if sink_ptr is not None:
        assert sink_ptr.device == q.device, "sink_ptr must be on the same device as q"
        assert sink_ptr.shape[0] == nhead_q, "sink_ptr has incorrect shape"
        if sink_ptr.dtype != torch.float32:
            sink_ptr = sink_ptr.to(torch.float32)
    # mask
    window_size_left = -1 if window_size_left >= seqlen_k else window_size_left
    window_size_right = -1 if window_size_right >= seqlen_k else window_size_right
    # mask = causal and window_size_left == -1  # causal mask
    # nmask = not causal and window_size_left == -1 and window_size_right == -1  # no mask
    swa = (window_size_left > 0) or (window_size_right > 0)

    def is_fmha_v3_fp8():
        ret = get_gfx() in ("gfx942", "gfx950")
        ret = ret and (
            (hdim_q == 128 and hdim_v == 128)
            or (hdim_q == 256 and hdim_v == 256 and get_gfx() == "gfx950")
        )
        ret = ret and (q.dtype == dtypes.fp8)
        ret = ret and (
            q_descale is not None and k_descale is not None and v_descale is not None
        )
        # support per tensor and per head quant scale
        ret = ret and (
            q_descale.shape == (1,) or q_descale.shape == (batch_size, nhead_k)
        )
        ret = ret and (
            q_descale.shape == k_descale.shape and q_descale.shape == v_descale.shape
        )
        return ret

    def can_impl_fmha_v3_fwd():
        # basic
        # fmha v3 is hand-written gfx9 ASM; non-gfx9 must fall back to ck-tile.
        ret = get_gfx() in ("gfx942", "gfx950")
        ret = ret and (alibi_slopes is None)
        ret = ret and (bias is None)
        ret = ret and (dropout_p == 0.0)
        ret = ret and (
            (hdim_q == 128 and hdim_v == 128)
            or (hdim_q == 192 and hdim_v == 128)
            or (hdim_q == 256 and hdim_v == 256 and is_fmha_v3_fp8())
        )
        ret = ret and (nhead_q % nhead_k == 0)
        ret = ret and (not swa)
        # A zero bound still masks scores, except the normal causal right edge.
        if _use_dense_flydsl():
            ret = ret and window_size_left < 0 and (causal or window_size_right < 0)
        # The fmha_v3_fwd ASM kernels take no sink arguments: dispatching a call
        # with sink_ptr or sink_size to them would silently drop the sink term.
        # `not swa` does not exclude sinks, since a window that covers the whole
        # sequence is reset to -1 above. mha_fwd applies both sink variants.
        ret = ret and (sink_size == 0 and sink_ptr is None)
        ret = ret and (q.dtype == dtypes.bf16 or is_fmha_v3_fp8())
        ret = ret and (cu_seqlens_q is None and cu_seqlens_kv is None)
        # FP8 ASM kernels assemble the GQA-shift from a fixed log2 table
        # (1,2,4,8,16). Other divisor ratios need the fallback.
        if is_fmha_v3_fp8():
            gqa_ratio = nhead_q // nhead_k
            ret = ret and ((gqa_ratio & (gqa_ratio - 1)) == 0)
        if hdim_q == 192 and hdim_v == 128:
            ret = ret and not _fmha_kv_byte_extent_ge_u32(seqlen_k, k, v)
        return ret

    def can_impl_fmha_fwd_with_sink_asm():
        # gfx1250 ASM bf16 forward (fmha_fwd_with_sink_asm).  Single-shot batched
        # (no varlen / dropout / swa / quant / alibi / bias).  Sink logits
        # (per-Q-head fp32) supported; sink-token (sink_size) not supported.
        ret = get_gfx() in ("gfx1250", "gfx1250-strict") and is_gfx1250_asm_supported()
        ret = ret and (q.dtype == dtypes.bf16)
        ret = ret and (hdim_q in (64, 128, 256))
        ret = ret and (hdim_v == hdim_q)
        ret = ret and (nhead_q % nhead_k == 0)
        ret = ret and (not swa)
        # Windows by the CK convention (>= seqlen_k is -1 here): the kernels mask
        # only bottom-right causal, so no left window, and no right window without
        # causal.
        ret = ret and window_size_left < 0
        ret = ret and (causal or window_size_right < 0)
        ret = ret and (sink_size == 0)
        ret = ret and (alibi_slopes is None and bias is None)
        ret = ret and (dropout_p == 0.0)
        ret = ret and (cu_seqlens_q is None and cu_seqlens_kv is None)
        ret = ret and (q_descale is None and k_descale is None and v_descale is None)
        # Per-hdim sink eligibility:
        #
        #   D128 kernels (`_rxy`) compile ENABLE_SINK=0 -- the kernel ignores
        #   any sink buffer.  Routing a caller's sink_ptr to it would silently
        #   drop the sink term, so we fall back to CK whenever sink_ptr is set.
        #
        #   D64 kernels (`_rxy_sink`) compile ENABLE_SINK=1 -- the kernel
        #   ALWAYS reads SINK and adds `exp((sink - max) * scale)` to the
        #   softmax denominator.  fmha_fwd_with_sink_asm gives it a -inf sink
        #   (no sink term) when sink is None, but this router still sends only
        #   callers with a sink here; D64 without one falls back to CK.
        #
        #   D256 kernels compile ENABLE_SINK=0 like D128, and take only the
        #   strides `_can_impl_fmha_fwd_asm_d256_strides` accepts.
        if hdim_q in (128, 256):
            ret = ret and (sink_ptr is None)
        elif hdim_q == 64:
            ret = ret and (sink_ptr is not None)
        if hdim_q == 256:
            ret = ret and _can_impl_fmha_fwd_asm_d256_strides(q, k, v, out)
        return ret

    def can_impl_fmha_fwd_mxfp8_asm():
        # gfx1250 ASM MXFP8 forward (fmha_fwd_mxfp8_asm).  Dedicated path: fp8
        # (e4m3) q/k/v with microscaling (e8m0) block-scale descale buffers.
        # The e8m0 descale dtype is what distinguishes MXFP8 from the per-tensor
        # fp8 path (is_fmha_v3_fp8, which uses fp32 descales on gfx942/gfx950).
        ret = get_gfx() in ("gfx1250", "gfx1250-strict") and is_gfx1250_asm_supported()
        ret = ret and (q.dtype == dtypes.fp8)
        ret = ret and (
            q_descale is not None and k_descale is not None and v_descale is not None
        )
        ret = ret and (
            q_descale.dtype == dtypes.fp8_e8m0
            and k_descale.dtype == dtypes.fp8_e8m0
            and v_descale.dtype == dtypes.fp8_e8m0
        )

        # The MXFP8 ASM kernel is validated only for BHSD memory order: a
        # bshd-shaped [b, s, h, d] tensor whose head stride exceeds its seq
        # stride (i.e. backed by [b, h, s, d] memory), with a contiguous last
        # dim.  Any other layout (e.g. plain contiguous BSHD) is left to the
        # other forward implementations rather than risking a wrong result.
        def _is_bhsd(t):
            return t.dim() == 4 and t.stride(-1) == 1 and t.stride(2) > t.stride(1)

        ret = ret and _is_bhsd(q) and _is_bhsd(k) and _is_bhsd(v)
        # Both D128 non-causal (mask=0) and causal (mask=1) kernels are
        # registered in fmha_fwd_mxfp8.csv; causal uses seqlen_q == seqlen_k.
        ret = ret and (hdim_q == 128)
        ret = ret and (hdim_v == hdim_q)
        ret = ret and ((not causal) or (seqlen_q == seqlen_k))
        ret = ret and (seqlen_k % 128 == 0)
        ret = ret and (nhead_q % nhead_k == 0)
        ret = ret and (not swa)
        ret = ret and (sink_size == 0 and sink_ptr is None)
        ret = ret and (alibi_slopes is None and bias is None)
        ret = ret and (dropout_p == 0.0)
        ret = ret and (cu_seqlens_q is None and cu_seqlens_kv is None)
        return ret

    def can_impl_fmha_native():
        # Native hand-written HIP D64 split-K forward. gfx942-only, dense bf16, no
        # bias/alibi/swa/dropout/sink/fp8/varlen. See design doc.
        ret = _dense_on_gfx942()
        ret = ret and (
            q.dtype == dtypes.bf16 and k.dtype == dtypes.bf16 and v.dtype == dtypes.bf16
        )
        ret = ret and (q_descale is None and k_descale is None and v_descale is None)
        ret = ret and (hdim_q == 64 and hdim_v == 64)
        ret = ret and (seqlen_q > 0 and seqlen_k > 0)
        ret = ret and (dropout_p == 0.0)
        ret = ret and (bias is None) and (alibi_slopes is None)
        # Native has only two mask modes: full (causal=False) and full causal
        # (causal=True). Require the exact no-window sentinel -- `not swa` is too
        # loose because swa only tests >0, so a finite 0 window (e.g.
        # window_size=(-1, 0), which is semantically causal) would slip through and
        # be computed as unmasked. Leave windows and sinks to the dense path.
        ret = ret and (window_size_left == -1 and window_size_right == -1)
        ret = ret and (sink_size == 0)
        ret = ret and (cu_seqlens_q is None and cu_seqlens_kv is None)
        ret = ret and (sink_ptr is None)
        ret = ret and (nhead_q % nhead_k == 0)
        if causal:
            # sq>sk causal would NaN fully-masked rows in attention_ref but combine
            # returns 0 -> divergence. Leave those to dense attention. Decode/square
            # always satisfy sk>=sq.
            ret = ret and (seqlen_k >= seqlen_q)
        return ret

    def _can_impl_fmha_fwd_hd128_bf16_opus():
        # Symmetric D_QK == D_V in {64, 128}: one kernel template, only the head dim
        # differs. The sliding window exists at D=128 only, and not with a sink.
        # Only the measured gfx950 preference opts in automatically.
        # Explicit 0 still disables symmetric OPUS.
        default = "1" if preferred == "opus" else "0"
        if not int(os.getenv("AITER_ENABLE_FMHA_OPUS", default)):
            return False
        if hdim_q != hdim_v or hdim_q not in (64, 128):
            return False
        if window_size_left >= 0 and (hdim_q == 64 or sink_ptr is not None):
            return False
        # Left-bounded causal window only: LOCAL implies CAUSAL and there is no right-hand
        # window. window_size_right == 0 is itself a right bound, so it needs `causal` too.
        if window_size_right not in (-1, 0):
            return False
        if (window_size_left >= 0 or window_size_right == 0) and not causal:
            return False
        # KV byte extent >= 2^32 wraps the kernel's 32-bit async-load soffset; fall back to
        # v3/CK. Actual seqlen stride (layout-aware, matches the C++ guard).
        kv_stride = max(k.stride(1), v.stride(1))
        return not seqlen_k * kv_stride * k.element_size() >= 1 << 32

    def _can_impl_fmha_fwd_hd192_v128_bf16_opus():
        # OPUS gfx950 dense D_QK=192 / D_V=128 bf16 forward.
        if int(os.environ.get("AITER_DISABLE_FMHA_OPUS", "0")) != 0:
            return False
        # No sliding window or sink on this head-dim pair; only D=128 / symmetric do.
        if not (window_size_left == -1 and window_size_right == -1):
            return False
        if sink_ptr is not None:
            return False
        # Any KV extent: the kernel rebases the buffer descriptor per KV tile, so the
        # 32-bit buffer-offset limit no longer bounds the per-head KV row.
        return hdim_q == 192 and hdim_v == 128

    def can_impl_fmha_fwd_bf16_opus():
        # Shared eligibility for the OPUS gfx950 bf16 forward kernels. LSE is supported
        # ([B, H_q, S] fp32, natural log), so return_lse no longer disqualifies the path;
        # the dropout mask (return_softmax) still does. Cheapest / most-selective gates
        # first so the per-head-dim helpers (which read env vars) are only evaluated once
        # the common conditions already hold.
        ret = get_gfx() == "gfx950"
        ret = ret and (q.dtype == dtypes.bf16)
        ret = ret and (nhead_q % nhead_k == 0)
        ret = ret and (cu_seqlens_q is None and cu_seqlens_kv is None)  # dense here
        ret = ret and (bias is None and alibi_slopes is None)
        ret = ret and (dropout_p == 0.0)
        # sink_size (the "first N keys are sinks" variant) is unsupported. sink_ptr is
        # validated as the launcher reads it ([nhead_q] fp32, unit stride) so a mismatch
        # falls back; the head-dim helpers decide which kernels take one.
        ret = ret and (sink_size == 0)
        ret = ret and (
            sink_ptr is None
            or (
                sink_ptr.dtype == dtypes.fp32
                and sink_ptr.shape == (nhead_q,)
                and sink_ptr.is_contiguous()
            )
        )
        ret = ret and (q_descale is None and k_descale is None and v_descale is None)
        ret = ret and (not return_softmax)
        # The window check is per head dim, so it lives in the helpers below.
        ret = ret and (
            _can_impl_fmha_fwd_hd128_bf16_opus()
            or _can_impl_fmha_fwd_hd192_v128_bf16_opus()
        )
        return ret

    def can_impl_fmha_fwd_hd32():
        # gfx942 bf16 head-dim-32 kernel (csrc/kernels/fmha_fwd_hd32): plain non-causal MHA only,
        # no LSE output. Short queries or a short KV take the dense FlyDSL path. Against FlyDSL,
        # batch 1 near the KV threshold is up to 6% slower (about 6 us); larger batches there
        # gain or break even.
        ret = get_gfx() == "gfx942"
        ret = ret and (q.dtype == dtypes.bf16)
        ret = ret and (hdim_q == 32 and hdim_v == 32 and nhead_q == nhead_k)
        ret = ret and (
            not causal and window_size_left == -1 and window_size_right == -1
        )
        ret = ret and (cu_seqlens_q is None and cu_seqlens_kv is None)
        ret = ret and (bias is None and alibi_slopes is None and dropout_p == 0.0)
        ret = ret and (sink_size == 0 and sink_ptr is None)
        ret = ret and (q_descale is None and k_descale is None and v_descale is None)
        ret = ret and (not return_lse and not return_softmax)
        ret = ret and (
            seqlen_q >= _HD32_MIN_SEQLEN_Q and seqlen_k >= _HD32_MIN_SEQLEN_K
        )
        return ret and can_use_fmha_hd32(q, k, v) and _hd32_kernel_usable()

    q, k, v = [maybe_contiguous(x) for x in (q, k, v)]

    # Validate newly added optional cumulative length / padded arrays if provided.
    # Differences give the logical lengths of padded BSHD sequences.
    def _validate_cu(name: str, x: torch.Tensor | None):
        if x is None:
            return
        assert x.dim() == 1, f"{name} must be 1D"
        assert x.dtype in (torch.int32, torch.int64), f"{name} must be int32/int64"
        # Lightweight monotonicity / length check deferred until integration point.

    _validate_cu("cu_seqlens_q", cu_seqlens_q)
    _validate_cu("cu_seqlens_kv", cu_seqlens_kv)

    assert num_splits >= 0, f"num_splits must be >= 0 (0=auto), got {num_splits}"
    # A rejected preference falls through to the dense kernel.
    preferred = None
    empty_lse = None
    if _dense_on_gfx942():
        preferred = _gfx942_fwd_backend(q, v, causal, (q_descale, k_descale, v_descale))
    elif _supports_dense_flydsl(q, v):
        if seqlen_k == 0:
            # Keep normal argument validation, output and RNG handling in
            # Dense. Allocate the public LSE once, without a backend rewrite.
            preferred = "flydsl"
            if return_lse:
                empty_lse = _empty_kv_lse(
                    q,
                    sink_ptr,
                    scaled_fp8=q.dtype == torch.float8_e4m3fn and q_descale is not None,
                    opus_compatible=can_impl_fmha_fwd_bf16_opus(),
                )
                return_lse = False
        elif q.dtype == torch.bfloat16:
            preferred = _gfx950_bf16_fwd_backend(
                seqlen_q,
                seqlen_k,
                batch_size * nhead_q,
                hdim_q,
                hdim_v,
                causal,
                window_left=window_size_left,
                sink=sink_ptr,
            )
            # OPUS rounds scaled Q to BF16. Backward recomputes unrounded QK.
            if (
                preferred == "opus"
                and return_lse
                and any(t.requires_grad for t in (q, k, v))
            ):
                preferred = "flydsl"
            if preferred == "opus" and int(os.getenv("AITER_DISABLE_FMHA_OPUS", "0")):
                preferred = "flydsl"
        elif q.dtype == torch.float8_e4m3fn:
            preferred = _gfx950_fp8_fwd_backend(
                seqlen_q,
                seqlen_k,
                batch_size * nhead_q,
                hdim_q,
                hdim_v,
                causal,
                (q_descale, k_descale, v_descale),
            )
        else:
            preferred = "flydsl"
    # Split-KV takes precedence over the gfx942 non-split backend preference.
    if can_impl_fmha_native():
        ns = (
            num_splits
            if num_splits >= 1
            else _native_splitkv_heuristic(
                batch_size, nhead_q, seqlen_q, seqlen_k, get_cu_num()
            )
        )
        if ns > 1:
            assert (
                ns <= (seqlen_k + 63) // 64
            ), (  # ceil(seqlen_k/64); don't silently clamp
                f"num_splits={ns} too large for seqlen_k={seqlen_k}"
            )
            out_, softmax_lse = mha_fwd_native_splitkv(
                q, k, v, out, softmax_scale, causal, return_lse, ns
            )
            S_dmask = None
            # grad path needs a real rng_state tensor (dropout=0 -> no-dropout path).
            rng_state = torch.empty((2,), dtype=torch.int64, device=q.device)
            return out_, softmax_lse, S_dmask, rng_state
        # ns <= 1 (0 = heuristic fallback, 1 = forced no-split) -> existing dispatch
    # can_impl_fmha_native() False -> num_splits ignored, existing dispatch
    if preferred is None and can_impl_fmha_fwd_with_sink_asm():
        # gfx1250 ASM bf16 path: q/k/v are bshd; kernel reads strides directly,
        # no API-side permute.  softmax_scale is forwarded as-is (kernel applies
        # it internally to Q·K^T).  sink_ptr is passed through verbatim -- it is
        # the value the kernel consumes directly (no host-side scaling); whether
        # the kernel reads it is decided inside the .co.
        #
        # `can_impl_fmha_fwd_with_sink_asm` still enforces the current-binary
        # (hdim, sink_ptr) matrix (D128 requires sink_ptr is None; D64 requires
        # sink_ptr is not None) so we never feed a null sink to a D64 binary that
        # unconditionally reads it -- forward the caller's sink_ptr unmodified.
        out_, softmax_lse = fmha_fwd_with_sink_asm(
            q,
            k,
            v,
            float(softmax_scale),
            bool(causal),
            True,
            sink_ptr,
            out,
        )
        S_dmask = torch.empty((0,), dtype=torch.float32, device=q.device)
        rng_state = torch.empty((2,), dtype=torch.int64, device=q.device)
    elif preferred is None and can_impl_fmha_fwd_mxfp8_asm():
        # gfx1250 ASM MXFP8 path: fp8 q/k/v with e8m0 block-scale descales.
        # q/k/v are bshd; the kernel reads strides directly (no API-side
        # permute).  Output is bf16; softmax_scale is forwarded as-is.
        out_, softmax_lse = fmha_fwd_mxfp8_asm(
            q,
            k,
            v,
            q_descale,
            k_descale,
            v_descale,
            float(softmax_scale),
            bool(causal),
            True,
            out,
        )
        S_dmask = torch.empty((0,), dtype=torch.float32, device=q.device)
        rng_state = torch.empty((2,), dtype=torch.int64, device=q.device)
    elif preferred in (None, "opus") and can_impl_fmha_fwd_bf16_opus():
        # OPUS gfx950 dense forward (shared entry point; dispatches symmetric D=64/128
        # vs D_QK=192/D_V=128 in C++ by head dim). The S_dmask/rng slots stay unused
        # placeholders (the gate guarantees no dropout mask).
        softmax_lse = torch.empty(
            (batch_size, nhead_q, seqlen_q) if return_lse else (0,),
            dtype=torch.float32,
            device=q.device,
        )
        out_ = fmha_fwd_bf16_opus_fwd(
            q,
            k,
            v,
            softmax_scale=float(softmax_scale),
            causal=bool(causal),
            out=out,
            lse=softmax_lse if return_lse else None,
            window_size_left=int(window_size_left),
            sink=sink_ptr,
        )
        S_dmask = torch.empty((0,), dtype=torch.float32, device=q.device)
        rng_state = torch.empty((2,), dtype=torch.int64, device=q.device)
    elif can_impl_fmha_fwd_hd32():
        out_ = fmha_fwd_hd32(q, k, v, softmax_scale=float(softmax_scale), out=out)
        softmax_lse = torch.empty((0,), dtype=torch.float32, device=q.device)
        S_dmask = torch.empty((0,), dtype=torch.float32, device=q.device)
        rng_state = torch.empty((2,), dtype=torch.int64, device=q.device)
    elif preferred in (None, "asm") and seqlen_q > 128 and can_impl_fmha_v3_fwd():
        out_, softmax_lse, S_dmask, rng_state = fmha_v3_fwd(
            q,
            k,
            v,
            dropout_p,
            softmax_scale,
            causal,
            window_size_left,
            window_size_right,
            return_lse,
            return_softmax,
            how_v3_bf16_cvt,
            out,
            bias,
            alibi_slopes,
            q_descale,
            k_descale,
            v_descale,
            None,
        )
    elif (
        preferred is not None
        and _is_dense_fp8(q)
        and q_descale is not None
        and k_descale is not None
        and v_descale is not None
        and out is None
        and not dropout_p
        and not return_softmax
        and bias is None
        and alibi_slopes is None
        and cu_seqlens_q is None
        and cu_seqlens_kv is None
    ):
        out_, softmax_lse = _dense_fp8_forward(
            q,
            k,
            v,
            q_descale,
            k_descale,
            v_descale,
            softmax_scale,
            causal,
            window_size_left,
            window_size_right,
            sink_size,
            sink_ptr,
            return_lse,
            fp32_output=False,
            prefer_native=preferred == "native",
        )
        S_dmask = q.new_empty((0,))
        rng_state = q.new_empty((2,), dtype=torch.int64)
    else:
        out_, softmax_lse, S_dmask, rng_state = mha_fwd(
            q,
            k,
            v,
            dropout_p,
            softmax_scale,
            causal,
            window_size_left,
            window_size_right,
            sink_size,
            return_lse,
            return_softmax,
            cu_seqlens_q,
            cu_seqlens_kv,
            out,
            bias,
            alibi_slopes,
            q_descale,
            k_descale,
            v_descale,
            sink_ptr,
            None,
            signed_scores=preferred is not None
            and _dense_triton_compat()
            and return_softmax,
        )
    if empty_lse is not None:
        softmax_lse = empty_lse
    return out_, softmax_lse, S_dmask, rng_state


# @torch_compile_guard(mutates_args=[])
def can_impl_fmha_v3_bwd(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dk: torch.Tensor | None,
    dv: torch.Tensor | None,
    dbias: torch.Tensor | None,
    dropout_p: float,
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    bias: torch.Tensor | None,
    alibi_slopes: torch.Tensor | None,
    deterministic: bool,
    is_v3_atomic_fp32: bool | None = True,
    dq: torch.Tensor | None = None,
    sink: torch.Tensor | None = None,
    d_sink: torch.Tensor | None = None,
) -> bool:
    _, seqlen_q, nhead_q, hdim_q = q.shape
    _, seqlen_k, nhead_k, hdim_v = v.shape
    batch_stride_q = q.stride(0)
    stride_q = q.stride(1)
    nhead_stride_q = q.stride(2)

    batch_stride_k = k.stride(0)
    stride_k = k.stride(1)
    nhead_stride_k = k.stride(2)

    batch_stride_v = v.stride(0)
    stride_v = v.stride(1)
    nhead_stride_v = v.stride(2)

    batch_stride_do = dout.stride(0)
    stride_do = dout.stride(1)
    nhead_stride_do = dout.stride(2)

    batch_stride_dk = dk.stride(0)
    nhead_stride_dk = dk.stride(2)

    batch_stride_dv = dv.stride(0)
    nhead_stride_dv = dv.stride(2)

    # mask
    window_size_left = -1 if window_size_left >= seqlen_k else window_size_left
    window_size_right = -1 if window_size_right >= seqlen_k else window_size_right
    mask = causal and window_size_left == -1  # causal mask
    nmask = not causal and window_size_left == -1 and window_size_right == -1  # no mask
    swa = (window_size_left > 0) or (window_size_right > 0)

    def np():
        # bwd_hd128_bf16_a16_rtne
        # bwd_hd128_bf16_a16_rtna
        # bwd_hd128_bf16_a16_rtz
        # bwd_hd128_bf16_a32_rtne
        # bwd_hd128_bf16_a32_rtna
        # bwd_hd128_bf16_a32_rtz
        # bwd_hd128_bf16_causal_a16_rtne
        # bwd_hd128_bf16_causal_a16_rtna
        # bwd_hd128_bf16_causal_a16_rtz
        # bwd_hd128_bf16_causal_a32_rtne
        # bwd_hd128_bf16_causal_a32_rtna
        # bwd_hd128_bf16_causal_a32_rtz
        # bwd_hd128_fp16_a16
        # bwd_hd128_fp16_a32
        # bwd_hd128_fp16_causal_a16
        # bwd_hd128_fp16_causal_a32
        # bwd_hd64_bf16_a16_rtne
        # bwd_hd64_bf16_a16_rtna
        # bwd_hd64_bf16_a16_rtz
        # bwd_hd64_bf16_causal_a16_rtne
        # bwd_hd64_bf16_causal_a16_rtna
        # bwd_hd64_bf16_causal_a16_rtz
        # bwd_hd64_fp16_a16
        # bwd_hd64_fp16_causal_a16
        npssk = seqlen_q == seqlen_k
        npssk &= seqlen_k % 64 == 0
        npssk &= stride_q == stride_do
        npssk &= nhead_stride_q == nhead_stride_do
        npssk &= batch_stride_q == batch_stride_do
        npssk &= stride_k == stride_v
        npssk &= nhead_stride_k == nhead_stride_v
        npssk &= batch_stride_k == batch_stride_v
        npssk &= nhead_stride_k == nhead_stride_dk
        npssk &= nhead_stride_v == nhead_stride_dv
        npssk &= (batch_stride_dk / batch_stride_k) == (nhead_q / nhead_k)
        npssk &= (batch_stride_dv / batch_stride_v) == (nhead_q / nhead_k)

        hd128_case = (hdim_q == 128) and npssk
        hd64_case = (hdim_q == 64 and is_v3_atomic_fp32 == False) and npssk
        ret = hd128_case or hd64_case
        ret &= not swa

        return ret

    def pssk():
        # only for hd64 a32 causal/no causal, fp16/bf16-rtne/rtna/rtz cases
        # FIXME: Currently we only support mask_type == mask_enum::no_mask or causal mask with seqlen_q == seqlen_k
        # Because python side only support mask_enum::bottom_right
        # However v3 kernel only support mask_enum::top_left
        # bwd_hd64_bf16_a32_rtne_pssk
        # bwd_hd64_bf16_a32_rtna_pssk
        # bwd_hd64_bf16_a32_rtz_pssk
        # bwd_hd64_bf16_causal_a32_rtne_pssk
        # bwd_hd64_bf16_causal_a32_rtna_pssk
        # bwd_hd64_bf16_causal_a32_rtz_pssk
        # bwd_hd64_fp16_a32_pssk
        # bwd_hd64_fp16_causal_a32_pssk
        # nhead_stride_dq_acc >= stride_dq_acc must be guaranteed
        ret = hdim_q == 64 and is_v3_atomic_fp32 == True
        ret &= not swa

        return ret

    def pddv():
        # only for a16 causal/no causal, fp16/bf16-rtne/rtna/rtz cases
        # bwd_hd128_bf16_a16_rtne_pddv
        # bwd_hd128_bf16_a16_rtna_pddv
        # bwd_hd128_bf16_a16_rtz_pddv
        # bwd_hd128_bf16_causal_a16_rtne_pddv
        # bwd_hd128_bf16_causal_a16_rtna_pddv
        # bwd_hd128_bf16_causal_a16_rtz_pddv
        # bwd_hd128_fp16_a16_pddv
        # bwd_hd128_fp16_causal_a16_pddv
        ret = is_v3_atomic_fp32 == False
        ret &= hdim_q > 64 and hdim_q < 128
        ret &= seqlen_q == seqlen_k
        ret &= seqlen_k % 64 == 0
        ret &= stride_q == stride_do
        ret &= nhead_stride_q == nhead_stride_do
        ret &= batch_stride_q == batch_stride_do
        ret &= stride_k == stride_v
        ret &= nhead_stride_k == nhead_stride_v
        ret &= batch_stride_k == batch_stride_v
        ret &= nhead_stride_k == nhead_stride_dk
        ret &= nhead_stride_v == nhead_stride_dv
        ret &= (batch_stride_dk / batch_stride_k) == (nhead_q / nhead_k)
        ret &= (batch_stride_dv / batch_stride_v) == (nhead_q / nhead_k)
        ret &= not swa

        return ret

    def psskddv():
        # only for a32 causal/no causal, fp16/bf16-rtne/rtna/rtz cases
        # bwd_hd128_bf16_a32_rtne_psskddv
        # bwd_hd128_bf16_a32_rtna_psskddv
        # bwd_hd128_bf16_a32_rtz_psskddv
        # bwd_hd128_bf16_causal_a32_rtne_psskddv
        # bwd_hd128_bf16_causal_a32_rtna_psskddv
        # bwd_hd128_bf16_causal_a32_rtz_psskddv
        # bwd_hd128_fp16_a32_psskddv
        # bwd_hd128_fp16_causal_a32_psskddv
        # bwd_hd192_fp16_a32_psskddv
        # bwd_hd192_fp16_causal_a32_psskddv
        # bwd_hd192_bf16_a32_rtne_psskddv
        # bwd_hd192_bf16_a32_rtna_psskddv
        # bwd_hd192_bf16_a32_rtz_psskddv
        # bwd_hd192_bf16_causal_a32_rtne_psskddv
        # bwd_hd192_bf16_causal_a32_rtna_psskddv
        # bwd_hd192_bf16_causal_a32_rtz_psskddv
        ret = is_v3_atomic_fp32 == True
        ret &= hdim_q > 64 and hdim_q <= 192
        ret &= nmask or mask or (swa and hdim_q > 64 and hdim_q <= 128)

        return ret

    def g7():
        # gfx942 hdim_q 192 7-GEMM kernels, run for a16 and a32 requests alike
        # bwd_hd192_{bf16,fp16}_{,causal_,causal_br_}[{rtne,rtna,rtz}_]pssk
        # bwd_hd192_128_{bf16,fp16}_{,causal_,causal_br_}[{rtne,rtna,rtz}_]pssk
        # They write dq with q's strides; a missing dq is allocated with empty_like(q).
        ret = hdim_q == 192 and hdim_v in (192, 128)
        dq_ = dq if dq is not None else torch.empty_like(q, device="meta")
        ret &= dq_.stride() == q.stride()
        ret &= nmask or mask

        return ret

    # basic
    ret = get_gfx() == "gfx942"
    ret &= alibi_slopes is None
    ret &= bias is None
    ret &= dbias is None
    ret &= dropout_p == 0.0
    ret &= not deterministic
    # the v3 kernels take no sink, so d_sink would be left unwritten
    ret &= sink is None and d_sink is None
    # 192 / 128 runs the g7 kernels only
    ret &= hdim_q == hdim_v or g7()
    ret &= nhead_q % nhead_k == 0
    ret &= hdim_q >= 64 and hdim_q <= 192 and hdim_q % 8 == 0
    ret &= np() or pssk() or pddv() or psskddv() or g7()
    return ret


def _flash_attn_backward_fake(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    dq: torch.Tensor | None,
    dk: torch.Tensor | None,
    dv: torch.Tensor | None,
    dbias: torch.Tensor | None,
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    bias: torch.Tensor | None,
    alibi_slopes: torch.Tensor | None,
    deterministic: bool,
    rng_state: torch.Tensor | None = None,
    is_v3_atomic_fp32: bool | None = True,
    how_v3_bf16_cvt: int | None = 1,
    sink: Tensor | None = None,
    d_sink: Tensor | None = None,
    cu_q: Tensor | None = None,
    cu_k: Tensor | None = None,
    sink_size: int = 0,
    dslopes: Tensor | None = None,
    dlse: Tensor | None = None,
    use_flydsl: bool = False,
) -> torch.Tensor:
    batch_size = q.size(0)
    seqlen_q = q.size(1)
    num_heads = q.size(2)

    softmax_d = torch.empty(
        (batch_size, num_heads, seqlen_q),  # {batch_size, num_heads, seqlen_q}
        dtype=torch.float32,
        device=q.device,
    )
    return softmax_d


@torch_compile_guard(
    mutates_args=["dq", "dk", "dv", "dbias", "d_sink", "dslopes"],
    gen_fake=_flash_attn_backward_fake,
)
def _flash_attn_backward(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    dq: torch.Tensor | None,
    dk: torch.Tensor | None,
    dv: torch.Tensor | None,
    dbias: torch.Tensor | None,
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    bias: torch.Tensor | None,
    alibi_slopes: torch.Tensor | None,
    deterministic: bool,
    rng_state: torch.Tensor | None = None,
    is_v3_atomic_fp32: bool | None = True,
    how_v3_bf16_cvt: int | None = 1,
    sink: Tensor | None = None,
    d_sink: Tensor | None = None,
    cu_q: Tensor | None = None,
    cu_k: Tensor | None = None,
    sink_size: int = 0,
    dslopes: Tensor | None = None,
    dlse: Tensor | None = None,
    use_flydsl: bool = False,
) -> torch.Tensor:
    # rtna & rtz are deprecated in gfx950
    if get_gfx() == "gfx950" and how_v3_bf16_cvt != 0:
        how_v3_bf16_cvt = 0

    # can_impl_fmha_v3_bwd should before maybe_contiguous to get pure dout, q, k, v, out
    can_impl_fmha_v3_bwd_ = can_impl_fmha_v3_bwd(
        dout,
        q,
        k,
        v,
        dk,
        dv,
        dbias,
        dropout_p,
        causal,
        window_size_left,
        window_size_right,
        bias,
        alibi_slopes,
        deterministic,
        is_v3_atomic_fp32,
        dq=dq,
        sink=sink,
        d_sink=d_sink,
    )

    # dq, dk, dv are allocated by us so they should already be contiguous
    dout, q, k, v, out = [maybe_contiguous(x) for x in (dout, q, k, v, out)]

    _, seqlen_q, nhead_q, hdim_q = q.shape
    _, seqlen_k, nhead_k, hdim_v = v.shape
    # a left size of 0 is a window too, it keeps only the diagonal
    swa = (window_size_left >= 0) or (window_size_right > 0)

    # only 1 block when sk <= 256, thus deterministic
    is_950_1block = (
        get_gfx() == "gfx950"
        and seqlen_k <= 256
        and hdim_q > 64
        and hdim_q <= 128
        and hdim_q % 8 == 0
    )

    def can_impl_fmha_v3_bwd_gfx950():
        ret = get_gfx() == "gfx950"
        ret &= alibi_slopes is None
        ret &= bias is None
        ret &= dbias is None
        ret &= dropout_p == 0.0
        # the v3 kernels take no sink, so d_sink would be left unwritten
        ret &= sink is None and d_sink is None
        ret &= not deterministic or is_950_1block
        ret &= nhead_q % nhead_k == 0
        ret &= (
            (hdim_q > 64 and hdim_q <= 128 and hdim_q == hdim_v)
            or (hdim_q == 192 and hdim_v == 128)
        ) and hdim_q % 8 == 0
        # sliding window kernels are hd128 only
        ret &= not swa or hdim_q <= 128
        return ret

    def can_impl_fmha_v3_bwd_gfx1250():
        # fmha_v3_bwd has no CK fallback, so this must match the gfx1250 kernel
        # set exactly: bf16, no mask or bottom-right causal, no hdim padding.
        wl = -1 if window_size_left >= seqlen_k else window_size_left
        wr = -1 if window_size_right >= seqlen_k else window_size_right
        ret = get_gfx() == "gfx1250" and is_gfx1250_asm_supported()
        ret &= q.dtype == dtypes.bf16
        ret &= alibi_slopes is None
        ret &= bias is None
        ret &= dbias is None
        ret &= dropout_p == 0.0
        ret &= (hdim_q, hdim_v) in _GFX1250_BWD_HDIMS
        ret &= not deterministic or hdim_q != 256  # hd256 has no deterministic build
        ret &= nhead_q % nhead_k == 0
        ret &= wl == -1 and (causal or wr == -1)
        ret &= sink is None and d_sink is None
        return ret

    can_impl_fmha_v3_bwd_ |= can_impl_fmha_v3_bwd_gfx950()
    # ck fmha bwd has optimization for seqlen_q <= 16; gfx1250 builds no such ck tiles
    can_impl_fmha_v3_bwd_ &= seqlen_q > 16
    can_impl_fmha_v3_bwd_ |= can_impl_fmha_v3_bwd_gfx1250()
    # gfx1250 backward only ships a32 (atomic32=1)
    if get_gfx() == "gfx1250":
        is_v3_atomic_fp32 = True

    # ASM cannot consume padding, sink tokens or a gradient of the LSE.
    if use_flydsl and (
        seqlen_k == 0
        or q.dtype == torch.float32
        or not can_impl_fmha_v3_bwd_
        or cu_q is not None
        or cu_k is not None
        or sink_size
        or sink is not None
        or dlse is not None
        or (not causal and window_size_right == 0)
    ):
        from .flydsl.fmha_kernels import flydsl_mha_bwd

        return flydsl_mha_bwd(
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            dropout_p,
            softmax_scale,
            causal,
            window_size_left,
            window_size_right,
            deterministic,
            dq,
            dk,
            dv,
            dbias,
            bias,
            alibi_slopes,
            rng_state,
            sink=sink,
            d_sink=d_sink,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_k,
            sink_size=sink_size,
            dslopes=dslopes,
            dlse=dlse,
        )[3]

    if can_impl_fmha_v3_bwd_:
        if dq is not None:
            dq.zero_()
        (
            dq,
            dk,
            dv,
            softmax_d,
        ) = fmha_v3_bwd(
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            dropout_p,
            softmax_scale,
            causal,
            window_size_left,
            window_size_right,
            False if is_950_1block else deterministic,
            False if is_950_1block else is_v3_atomic_fp32,
            how_v3_bf16_cvt,
            dq,
            dk,
            dv,
            alibi_slopes,
            rng_state,
            None,
        )
    else:
        (
            dq,
            dk,
            dv,
            softmax_d,
        ) = _mha_bwd_ck(
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            dropout_p,
            softmax_scale,
            causal,
            window_size_left,
            window_size_right,
            deterministic,
            dq,
            dk,
            dv,
            dbias,
            bias,
            alibi_slopes,
            rng_state,
            None,
            sink,
            d_sink,
            # custom_build_args={"md_name": md_name, "blob_gen_cmd": blob_gen_cmd},
        )
    return softmax_d


class FlashAttnFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        bias,
        alibi_slopes,
        deterministic,
        return_lse,
        return_softmax,
        is_grad_enabled,
        is_v3_atomic_fp32: bool | None = True,
        how_v3_bf16_cvt: int | None = 1,
        cu_seqlens_q: torch.Tensor | None = None,
        cu_seqlens_kv: torch.Tensor | None = None,
        sink_ptr: Tensor | None = None,
        num_splits: int = 0,
    ):
        is_grad = is_grad_enabled and any(
            t is not None and t.requires_grad
            for t in (q, k, v, bias, alibi_slopes, sink_ptr)
        )
        _reject_sink_autograd(
            "flash_attn_func", "mha_bwd", is_grad_enabled, sink_ptr, q, k, v
        )
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** (-0.5)
        head_size_q_og = q.size(3)
        head_size_v_og = v.size(3)
        if head_size_q_og % 8 != 0:
            q = torch.nn.functional.pad(q, [0, 8 - head_size_q_og % 8])
            k = torch.nn.functional.pad(k, [0, 8 - head_size_q_og % 8])
        if head_size_v_og % 8 != 0:
            v = torch.nn.functional.pad(v, [0, 8 - head_size_v_og % 8])
        out_padded, softmax_lse, S_dmask, rng_state = _flash_attn_forward(
            q,
            k,
            v,
            dropout_p,
            softmax_scale,
            causal=causal,
            window_size_left=int(window_size[0]),
            window_size_right=int(window_size[1]),
            sink_size=int(window_size[2]) if len(window_size) == 3 else 0,
            bias=bias,
            alibi_slopes=alibi_slopes,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            return_lse=return_lse or is_grad,
            return_softmax=return_softmax and dropout_p > 0,
            how_v3_bf16_cvt=how_v3_bf16_cvt,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_kv=cu_seqlens_kv,
            sink_ptr=sink_ptr,  # fwd kernel still uses sink_ptr naming
            num_splits=num_splits,
        )
        if is_grad:
            ctx.set_materialize_grads(False)
            ctx.save_for_backward(
                q,
                k,
                v,
                out_padded,
                softmax_lse,
                rng_state,
                bias,
                alibi_slopes,
                cu_seqlens_q,
                cu_seqlens_kv,
                sink_ptr,
            )
            ctx.use_flydsl = _use_dense_flydsl()
            # The CK-free empty-KV zero is a constant, even with a sink.
            ctx.use_dlse = return_lse and (k.size(1) != 0 or not _dense_triton_compat())
            ctx.head_size_v_og = head_size_v_og
            ctx.dropout_p = dropout_p
            ctx.softmax_scale = softmax_scale
            ctx.causal = causal
            ctx.window_size = window_size
            ctx.deterministic = deterministic
            ctx.head_size_q_og = head_size_q_og
            ctx.is_v3_atomic_fp32 = is_v3_atomic_fp32
            ctx.how_v3_bf16_cvt = how_v3_bf16_cvt
        out = out_padded[..., :head_size_v_og]

        result = [out]
        if return_lse:
            result.append(softmax_lse)
        if return_softmax:
            result.append(None if _dense_triton_compat() and not dropout_p else S_dmask)

        return result[0] if len(result) == 1 else tuple(result)

    @staticmethod
    def backward(ctx, dout, *args):
        q, k, v, out, softmax_lse, rng_state, bias, slopes, cuq, cuk, sink = (
            ctx.saved_tensors
        )
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        dbias = torch.empty_like(bias) if ctx.needs_input_grad[7] else None
        dslopes = (
            torch.empty_like(slopes)
            if ctx.use_flydsl and ctx.needs_input_grad[8]
            else None
        )
        d_sink = torch.empty_like(sink) if ctx.needs_input_grad[17] else None
        head_size_q_og = ctx.head_size_q_og
        head_size_v_og = ctx.head_size_v_og
        if dout is None:
            dout = torch.zeros_like(out[..., :head_size_v_og])
        dout_padded = dout
        if head_size_v_og % 8 != 0:
            dout_padded = torch.nn.functional.pad(dout, [0, 8 - head_size_v_og % 8])
        _flash_attn_backward(
            dout_padded,
            q,
            k,
            v,
            out,
            softmax_lse,
            dq,
            dk,
            dv,
            dbias,
            ctx.dropout_p,
            ctx.softmax_scale,
            ctx.causal,
            int(ctx.window_size[0]),
            int(ctx.window_size[1]),
            bias,
            slopes,
            ctx.deterministic,
            rng_state,
            ctx.is_v3_atomic_fp32,
            ctx.how_v3_bf16_cvt,
            sink=sink,
            d_sink=d_sink,
            cu_q=cuq,
            cu_k=cuk,
            sink_size=int(ctx.window_size[2]) if len(ctx.window_size) == 3 else 0,
            dslopes=dslopes,
            dlse=args[0] if ctx.use_dlse else None,
            use_flydsl=ctx.use_flydsl,
        )
        dq = dq[..., :head_size_q_og]  # We could have padded the head dimension
        dk = dk[..., :head_size_q_og]
        dv = dv[..., :head_size_v_og]
        # Forward positional args order:
        #  1 q
        #  2 k
        #  3 v
        #  4 dropout_p
        #  5 softmax_scale
        #  6 causal
        #  7 window_size (tuple - no grad)
        #  8 bias
        #  9 alibi_slopes
        # 10 deterministic
        # 11 return_lse
        # 12 return_softmax
        # 13 is_grad_enabled
        # 14 is_v3_atomic_fp32
        # 15 how_v3_bf16_cvt
        # 16 cu_seqlens_q
        # 17 cu_seqlens_kv
        # 18 sink_ptr
        # 19 num_splits
        # Need to return exactly 19 gradient entries.
        return (
            dq,  # q
            dk,  # k
            dv,  # v
            None,  # dropout_p
            None,  # softmax_scale
            None,  # causal
            None,  # window_size
            dbias,  # bias
            dslopes,  # alibi_slopes
            None,  # deterministic
            None,  # return_lse
            None,  # return_softmax
            None,  # is_grad_enabled
            None,  # is_v3_atomic_fp32
            None,  # how_v3_bf16_cvt
            None,  # cu_seqlens_q
            None,  # cu_seqlens_kv
            d_sink,  # sink_ptr
            None,  # num_splits
        )


def _dense_fp8_fake(
    q,
    k,
    v,
    q_descale,
    k_descale,
    v_descale,
    scale,
    causal,
    left,
    right,
    sink_size,
    sink,
    return_lse,
    fp32_output,
    prefer_native=False,
):
    dtype = torch.float32 if fp32_output else torch.bfloat16
    return (
        q.new_empty((*q.shape[:-1], v.size(-1)), dtype=dtype),
        q.new_empty(
            (q.size(0), q.size(2), q.size(1)) if return_lse else (0,),
            dtype=torch.float32,
        ),
    )


@torch_compile_guard(mutates_args=[], gen_fake=_dense_fp8_fake)
def _dense_fp8_forward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_descale: Tensor,
    k_descale: Tensor,
    v_descale: Tensor,
    scale: float | None,
    causal: bool,
    left: int,
    right: int,
    sink_size: int,
    sink: Tensor | None,
    return_lse: bool,
    fp32_output: bool,
    prefer_native: bool = False,
) -> tuple[Tensor, Tensor]:
    """Use dual-wave only for eligible fast paths. Dense handles every decline."""
    from .flydsl.fmha_kernels import flydsl_flash_attn_batch_fwd, flydsl_mha_fwd

    if scale is None:
        scale = q.size(-1) ** -0.5
    if prefer_native and not fp32_output:
        native = flydsl_flash_attn_batch_fwd(
            q,
            k,
            v,
            softmax_scale=scale,
            causal=causal,
            return_lse=return_lse,
            window_size=(left, right, sink_size),
            sink=sink,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
        )
        if native is not None:
            return (
                native if return_lse else (native, q.new_empty(0, dtype=torch.float32))
            )
    out, lse, _, _ = flydsl_mha_fwd(
        q,
        k,
        v,
        0.0,
        scale,
        causal,
        left,
        right,
        sink_size,
        return_lse,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        sink_ptr=sink,
        fp32_output=fp32_output,
    )
    return out, lse


def flash_attn_func(
    q,
    k,
    v,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1, 0),  # -1 means infinite context window, 0 means no sink
    bias=None,
    alibi_slopes=None,
    deterministic=True,
    return_lse=False,
    return_attn_probs=False,
    how_v3_bf16_cvt=1,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_kv: torch.Tensor | None = None,
    sink_ptr: Tensor | None = None,
    num_splits: int = 0,
    q_descale: torch.Tensor | None = None,
    k_descale: torch.Tensor | None = None,
    v_descale: torch.Tensor | None = None,
):
    """dropout_p should be set to 0.0 during evaluation

    On gfx942, dense attention selects native split-KV, ASM v3 or FlyDSL
    for either value of ENABLE_CK. Scaled FP8 accepts E4M3 FNUZ and returns BF16.

    On gfx950 with FlyDSL installed, dense attention selects OPUS, ASM v3 or
    FlyDSL by shape for either value of ENABLE_CK. ENABLE_CK=0 retains the
    Triton-style dropout scores and empty-KV LSE. Symmetric BF16 OPUS
    is enabled on measured fast paths unless AITER_ENABLE_FMHA_OPUS=0.
    Dense FlyDSL is the default for scaled E4M3 inference.

    On gfx950 with FlyDSL, an empty KV tensor produces zero output. With
    return_lse=True, scaled FP8 and OPUS-compatible BF16 with CK enabled
    return -inf or the sink logit. Other inputs use +inf with CK enabled
    and zero with CK disabled. Scaled FP8 keeps its convention in both modes.
    A fully masked row in a nonempty KV tensor has LSE -inf or the sink logit.

    Supports multi-query and grouped-query attention (MQA/GQA) by passing in KV with fewer heads
    than Q. Note that the number of heads in Q must be divisible by the number of heads in KV.
    For example, if Q has 6 heads and K, V have 2 heads, head 0, 1, 2 of Q will attention to head
    0 of K, V, and head 3, 4, 5 of Q will attention to head 1 of K, V.

    If causal=True, the causal mask is aligned to the bottom right corner of the attention matrix.
    For example, if seqlen_q = 2 and seqlen_k = 5, the causal mask (1 = keep, 0 = masked out) is:
        1 1 1 1 0
        1 1 1 1 1
    If seqlen_q = 5 and seqlen_k = 2, the causal mask is:
        0 0
        0 0
        0 0
        1 0
        1 1
    If the row of the mask is all zero, the output will be zero.

    If window_size != (-1, -1), implements sliding window local attention. Query at position i
    will only attend to keys between
    [i + seqlen_k - seqlen_q - window_size[0], i + seqlen_k - seqlen_q + window_size[1]] inclusive.

    Arguments:
        q: (batch_size, seqlen, nheads, headdim_q)
        k: (batch_size, seqlen, nheads_k, headdim_q)
        v: (batch_size, seqlen, nheads_k, headdim_v)
        dropout_p: float. Dropout probability.
        softmax_scale: float. The scaling of QK^T before applying softmax.
            Default to 1 / sqrt(headdim_q).
        causal: bool. Whether to apply causal attention mask (e.g., for auto-regressive modeling).
        window_size: (left, right). If not (-1, -1), implements sliding window local attention.
        bias: (seqlen_q, seqlen_k)
        alibi_slopes: (nheads,) or (batch_size, nheads), fp32. A bias of
            (-alibi_slope * |i + seqlen_k - seqlen_q - j|)
            is added to the attention score of query i and key j.
        deterministic: bool. Whether to use the deterministic implementation of the backward pass,
            which is slightly slower and uses more memory. The forward pass is always deterministic.
        return_attn_probs: bool. Whether to return the attention probabilities. This option is for
           testing only. The returned probabilities are not guaranteed to be correct
           (they might not have the right scaling).
        cu_seqlens_q: (batch_size + 1,). The cumulative sequence lengths of the query sequences.
        cu_seqlens_kv: (batch_size + 1,). The cumulative sequence lengths of the key/value sequences.
        sink_ptr: (nheads,), fp32. Optional valueless attention-sink logit per query
            head. The gfx950 FlyDSL dense path also supports sink gradients.
        num_splits: int. Number of key/value splits for the native split-K forward path.
            0 (default) lets aiter decide via a heuristic. 1 disables split-K
            and >=2 forces the native split-K kernel with that many
            splits when that path is applicable, otherwise num_splits is ignored.
    Return:
        out: (batch_size, seqlen, nheads, headdim_v).
        softmax_lse [optional, if return_attn_probs=True]: (batch_size, nheads, seqlen). The
            logsumexp of each row of the matrix QK^T * scaling (e.g., log of the softmax
            normalization factor).
        S_dmask [optional, if return_attn_probs=True]: (batch_size, nheads, seqlen, seqlen).
            The output of softmax (possibly with different scaling). It also encodes the dropout
            pattern (negative means that location was dropped, nonnegative means it was kept).
    """
    _reject_sink_autograd(
        "flash_attn_func", "mha_bwd", torch.is_grad_enabled(), sink_ptr, q, k, v
    )

    # Only the dense kernel consumes sink tokens. The dedicated FP8 and
    # gfx1250 paths must decline them without dropping the mask.
    _descales = (q_descale, k_descale, v_descale)
    _has_any_descale = any(d is not None for d in _descales)
    if _has_any_descale and not all(d is not None for d in _descales):
        raise ValueError(
            "FP8 attention requires q_descale, k_descale, and v_descale together"
        )

    # The dedicated FP8 and gfx1250 kernels bypass FlashAttnFunc autograd.
    is_grad = torch.is_grad_enabled() and any(x.requires_grad for x in [q, k, v])
    dense_flydsl = _supports_dense_flydsl(q, v)
    use_dense_dispatch = dense_flydsl or not _dense_triton_compat()
    if (
        dense_flydsl
        and _is_dense_fp8(q)
        and _has_any_descale
        and not is_grad
        and not dropout_p
        and not return_attn_probs
        and bias is None
        and alibi_slopes is None
        and cu_seqlens_q is None
        and cu_seqlens_kv is None
    ):
        out, lse, _, _ = _flash_attn_forward(
            q,
            k,
            v,
            dropout_p,
            q.size(-1) ** -0.5 if softmax_scale is None else softmax_scale,
            causal,
            window_size[0],
            window_size[1],
            window_size[2] if len(window_size) == 3 else 0,
            bias,
            alibi_slopes,
            q_descale,
            k_descale,
            v_descale,
            return_lse,
            False,
            sink_ptr=sink_ptr,
            num_splits=num_splits,
        )
        return (out, lse) if return_lse else out
    if (
        _FLYDSL_AVAILABLE
        and not is_grad
        and not (
            use_dense_dispatch
            and _dense_on_gfx950()
            and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
        )
        and cu_seqlens_q is None
        and cu_seqlens_kv is None
        and num_splits <= 1
        and (len(window_size) < 3 or window_size[2] == 0)
    ):
        from .flydsl.fmha_kernels import flydsl_flash_attn_batch_fwd

        _flydsl_result = flydsl_flash_attn_batch_fwd(
            q,
            k,
            v,
            softmax_scale=softmax_scale,
            causal=causal,
            return_lse=return_lse,
            dropout_p=dropout_p,
            window_size=window_size,
            bias=bias,
            alibi_slopes=alibi_slopes,
            deterministic=deterministic,
            return_attn_probs=return_attn_probs,
            sink=sink_ptr,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
        )
        if _flydsl_result is not None:
            return _flydsl_result

    # Neither fallback below consumes descales, so a request that got here with them
    # would be served unscaled. Say so rather than return a wrong answer.
    if _has_any_descale:
        raise RuntimeError(
            "batched prequantized FP8 attention requires a supported FlyDSL "
            "configuration with descale support"
        )

    if use_dense_dispatch:
        return FlashAttnFunc.apply(
            q,
            k,
            v,
            dropout_p,
            softmax_scale,
            causal,
            window_size,
            bias,
            alibi_slopes,
            deterministic,
            return_lse,
            return_attn_probs,
            torch.is_grad_enabled(),
            True,  # is_v3_atomic_fp32
            how_v3_bf16_cvt,
            cu_seqlens_q,
            cu_seqlens_kv,
            sink_ptr,
            num_splits,
        )

    # CK-free builds on other GPUs and inputs outside FlyDSL's coverage.
    from .triton.attention.mha import flash_attn_func as flash_attn_func_triton

    return flash_attn_func_triton(
        q=q,
        k=k,
        v=v,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        bias=bias,
        alibi_slopes=alibi_slopes,
        deterministic=deterministic,
        return_lse=return_lse,
        return_attn_probs=return_attn_probs,
        sink=sink_ptr,
    )


@functools.lru_cache(maxsize=1)
def _mha_v4_thd_entry():
    """mha_v4, its BF16 format and its THD Q tile for the varlen THD route, or None where
    mha_v4 cannot be imported: it needs Triton (lse_merge, arch_info), which the rest of this
    module does not."""
    try:
        from .mha_v4 import _MHA_V4_Q_TILE, AttentionFormat, mha_v4
    except ImportError:
        return None
    return mha_v4, AttentionFormat.BF16, _MHA_V4_Q_TILE


def _fmha_v4_thd_kv_splits(max_seqlen: int, causal: bool, q_tile: int):
    """kv_splits for the varlen THD route: AITER_FMHA_V4_THD_KV_SPLITS, "auto" or a positive
    int, as mha_v4 takes it. Unset is one slice: on MI355X "auto" ran 0.58x-1.47x of one slice
    where it split, and each split adds the merge's Triton launch to an eager call. A count is
    clamped to the most mha_v4 takes, one Q tile of keys per slice, so one setting serves short
    documents too."""
    env = os.environ.get("AITER_FMHA_V4_THD_KV_SPLITS", "")
    if env in ("", "1"):
        return 1
    if env == "auto":
        return env
    q_tiles = -(-max_seqlen // q_tile)
    return max(1, min(int(env), q_tiles + 1 if causal else q_tiles))


def flash_attn_varlen_deterministic_supported(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    window_size=(-1, -1),
    dropout_p=0.0,
    logits_soft_cap=0.0,
    bias=None,
    alibi_slopes=None,
    sink_ptr=None,
    block_table=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
) -> bool:
    """Whether deterministic=True covers this valid varlen inference call.

    This guarantees batch invariance, not invariance across different prefill
    chunk boundaries. Pass the same optional features as flash_attn_varlen_func.
    Unsupported calls retain their existing behavior without a batch-invariance
    guarantee.
    """
    return (
        _FMHA_ARCH == "gfx942"
        and (_FLYDSL_AVAILABLE or ENABLE_CK)
        and not (torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, v)))
        and q.dtype == k.dtype == v.dtype == dtypes.bf16
        and q.size(-1) == k.size(-1) == v.size(-1) == 128
        and dropout_p == logits_soft_cap == 0
        and (len(window_size) < 3 or window_size[2] == 0)
        and bias is None
        and alibi_slopes is None
        and sink_ptr is None
        and block_table is None
        and q_descale is None
        and k_descale is None
        and v_descale is None
    )


def _varlen_windowed(left, right):
    return left != -1 or right not in (-1, 0)


def _flash_attn_varlen_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    cu_seqlens_q_padded: torch.Tensor | None,
    cu_seqlens_k_padded: torch.Tensor | None,
    max_seqlen_q: int,
    max_seqlen_k: int,
    min_seqlen_q: int,
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    logits_soft_cap: float = 0.0,
    window_size_left: int = -1,
    window_size_right: int = -1,
    sink_size: int = 0,
    bias: torch.Tensor | None = None,
    alibi_slopes: torch.Tensor | None = None,
    q_descale: torch.Tensor | None = None,
    k_descale: torch.Tensor | None = None,
    v_descale: torch.Tensor | None = None,
    return_lse: bool = False,
    return_softmax: bool = False,
    how_v3_bf16_cvt: int | None = 1,
    block_table: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    zero_tensors: bool = False,
    sink_ptr: Tensor | None = None,
    is_grad: bool = False,
    deterministic_d128: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _, nhead_q, hdim_q = q.shape
    batch_size = cu_seqlens_q.numel() - 1

    nhead_k = v.shape[-2]
    hdim_v = v.shape[-1]
    if sink_ptr is not None:
        assert sink_ptr.device == q.device, "sink_ptr must be on the same device as q"
        assert sink_ptr.shape[0] == nhead_q, "sink_ptr has incorrect shape"
        if sink_ptr.dtype != torch.float32:
            sink_ptr = sink_ptr.to(torch.float32)
    # A short batch can normalize a local window to full attention. Keep the
    # original mask so only genuinely full/causal requests can use ASM.
    windowed = _varlen_windowed(window_size_left, window_size_right)
    # The invariant FlyDSL path normalizes the two bounds independently.
    if not (deterministic_d128 and _FLYDSL_AVAILABLE):
        window_size_left = -1 if window_size_left >= max_seqlen_k else window_size_left
        window_size_right = (
            -1 if window_size_right >= max_seqlen_k else window_size_right
        )
    sink_size = 0 if sink_size >= max_seqlen_k else sink_size

    def is_fmha_v3_fp8():
        if q.dtype != dtypes.fp8 or hdim_q != hdim_v:
            return False
        scales = (q_descale, k_descale, v_descale)
        if any(t is None for t in scales):
            return False
        if _FMHA_ARCH == "gfx950":
            # The gfx950 group ASM reads one scale per tensor even for
            # [batch, Hkv] inputs. Leave independent scales to FlyDSL.
            return hdim_q in (128, 256) and all(
                t.shape == (1,) and t.dtype == torch.float32 and t.device == q.device
                for t in scales
            )
        return (
            _FMHA_ARCH == "gfx942"
            and hdim_q == 128
            and q_descale.shape in ((1,), (batch_size, nhead_k))
            and q_descale.shape == k_descale.shape == v_descale.shape
        )

    def can_impl_fmha_v4_thd():
        # gfx950 BF16 hd256 varlen self-attention on mha_v4's THD rows, MHA or GQA, with no mask
        # or a causal one. The rows read one cu_seqlens for Q and K, so the caller must pass the
        # same tensor for cu_seqlens_q and cu_seqlens_k. Contents are not compared, which would
        # sync every call, and equal totals and maxima do not imply equal lengths. Separate
        # arrays continue to v3 (MHA) or the general varlen kernel (GQA).
        return (
            _FMHA_ARCH == "gfx950"
            and q.dtype == dtypes.bf16
            and hdim_q == 256
            and hdim_v == 256
            and nhead_q % nhead_k == 0
            and os.environ.get("AITER_FMHA_V4_THD", "1") != "0"
            and window_size_left == -1
            and window_size_right in (-1, 0)
            and dropout_p == 0.0
            and logits_soft_cap == 0.0
            and bias is None
            and alibi_slopes is None
            and sink_size == 0
            and sink_ptr is None
            and q_descale is None
            and k_descale is None
            and v_descale is None
            and block_table is None
            and cu_seqlens_q_padded is None
            and cu_seqlens_k_padded is None
            and not return_softmax
            and not zero_tensors
            and max_seqlen_q > 0
            and max_seqlen_q == max_seqlen_k
            and q.shape[0] == k.shape[0] == v.shape[0]
            and all(x.stride(0) >= x.size(-1) for x in (q, k, v))
            and cu_seqlens_q.data_ptr() == cu_seqlens_k.data_ptr()
            and cu_seqlens_q.shape == cu_seqlens_k.shape
            and cu_seqlens_q.dtype == dtypes.i32
            and cu_seqlens_q.is_contiguous()
            and (
                out is None
                or (
                    out.shape == q.shape
                    and out.dtype == q.dtype
                    and out.device == q.device
                    and out.stride(-1) == 1
                )
            )
            and _mha_v4_thd_entry() is not None
        )

    def can_impl_fmha_v3_fwd():
        fp8_v3 = is_fmha_v3_fp8()
        ret = _FMHA_ARCH in ("gfx942", "gfx950")
        ret = ret and (alibi_slopes is None)
        ret = ret and (bias is None)
        ret = ret and (dropout_p == 0.0)
        ret = ret and (
            (hdim_q == 128 and hdim_v == 128)
            or (hdim_q == 192 and hdim_v == 128)
            or (hdim_q == 256 and hdim_v == 256 and fp8_v3)
            or (
                hdim_q == 256
                and hdim_v == 256
                and q.dtype == dtypes.bf16
                and _FMHA_ARCH == "gfx950"
                and nhead_q == nhead_k
                and sink_size == 0
                and sink_ptr is None
            )
        )
        ret = ret and (nhead_q % nhead_k == 0)
        # ASM accepts full or causal attention. A zero left bound still
        # requests a local window. The ABI has no sink arguments.
        ret = ret and window_size_left == -1 and window_size_right in (-1, 0)
        ret = ret and (sink_size == 0 and sink_ptr is None)
        ret = ret and (q.dtype == dtypes.bf16 or fp8_v3)
        ret = ret and logits_soft_cap == 0.0
        ret = ret and (block_table is None)
        # The ASM kernels misread a token stride shorter than a row.
        ret = ret and all(x.stride(0) >= x.size(-1) for x in (q, k, v))
        # FP8 ASM kernels assemble the GQA-shift from a fixed log2 table
        # (1,2,4,8,16). Leave other ratios to the general kernel.
        if fp8_v3:
            gqa_ratio = nhead_q // nhead_k
            ret = ret and gqa_ratio in (1, 2, 4, 8, 16)
        if hdim_q == 192 and hdim_v == 128 and block_table is None:
            ret = ret and not _fmha_kv_byte_extent_ge_u32(max_seqlen_k, k, v)
        return ret

    def _can_impl_fmha_fwd_hd128_bf16_opus_varlen():
        # OPUS gfx950 group/varlen symmetric D=64/128 bf16 forward. Env-gated OFF by
        # default, the same opt-in as the dense path, so enabling varlen does not
        # silently change which backend an existing workload lands on. The sliding
        # window exists at D=128 only, and not with a sink.
        if int(os.environ.get("AITER_ENABLE_FMHA_OPUS", "0")) == 0:
            return False
        if hdim_q != hdim_v or hdim_q not in (64, 128):
            return False
        if window_size_left >= 0 and (hdim_q == 64 or sink_ptr is not None):
            return False
        # Left-bounded causal window only: LOCAL implies CAUSAL and there is no right-hand
        # window. window_size_right == 0 is itself a right bound, so it needs `causal` too.
        if window_size_right not in (-1, 0):
            return False
        if (window_size_left >= 0 or window_size_right == 0) and not causal:
            return False
        # KV byte extent >= 2^32 wraps the kernel's 32-bit async-load soffset. The
        # kernel rebases per sequence, so the bound is the longest sequence.
        return not _fmha_kv_byte_extent_ge_u32(max_seqlen_k, k, v)

    def _can_impl_fmha_fwd_hd192_v128_bf16_opus_varlen():
        # OPUS gfx950 group/varlen D_QK=192 / D_V=128 bf16 forward. Enabled by DEFAULT
        # (no env). AITER_DISABLE_FMHA_OPUS=1 disables this specialization.
        if int(os.environ.get("AITER_DISABLE_FMHA_OPUS", "0")) != 0:
            return False
        if not (hdim_q == 192 and hdim_v == 128):
            return False
        # No sink on this head-dim pair.
        if sink_ptr is not None:
            return False
        # This specialization requires the unbounded window sentinel.
        return window_size_left == -1 and window_size_right == -1

    def can_impl_fmha_fwd_bf16_opus_varlen():
        # Shared eligibility for the OPUS gfx950 bf16 group/varlen forward kernels.
        # Packed THD q/k/v; supports KV padding (cu_seqlens_*_padded), cross-attention
        # (causal bottom-right aligned) and LSE ([H_q, total_q] fp32, natural log).
        # Sink logits on the symmetric kernel; no dropout / bias / alibi / sink_size /
        # quant / paged. Cheapest / most-selective gates first so the per-head-dim
        # helpers (which read env vars) are only evaluated once the common conditions
        # already hold.
        ret = _FMHA_ARCH == "gfx950"
        ret = ret and (q.dtype == dtypes.bf16)
        ret = ret and (nhead_q % nhead_k == 0)
        ret = ret and (dropout_p == 0.0)
        ret = ret and (logits_soft_cap == 0.0)
        ret = ret and (bias is None and alibi_slopes is None)
        # sink_size (the "first N keys are sinks" variant) is unsupported. sink_ptr is
        # validated as the launcher reads it ([nhead_q] fp32, unit stride) so a mismatch
        # falls back; the head-dim helpers decide which kernels take one.
        ret = ret and (sink_size == 0)
        ret = ret and (
            sink_ptr is None
            or (
                sink_ptr.dtype == dtypes.fp32
                and sink_ptr.shape == (nhead_q,)
                and sink_ptr.is_contiguous()
            )
        )
        ret = ret and (q_descale is None and k_descale is None and v_descale is None)
        ret = ret and (block_table is None)
        ret = ret and (not return_softmax)
        ret = ret and (max_seqlen_q > 0 and max_seqlen_k > 0)
        ret = ret and all(x.stride(0) >= x.size(-1) for x in (q, k, v))
        # The window check is per head dim, so it lives in the helpers below.
        ret = ret and (
            _can_impl_fmha_fwd_hd128_bf16_opus_varlen()
            or _can_impl_fmha_fwd_hd192_v128_bf16_opus_varlen()
        )
        return ret

    q, k, v = [_one_token_row_stride(maybe_contiguous(x)) for x in (q, k, v)]
    gfx1250_asm = 0
    if _IS_GFX1250_ASM_DEVICE:
        gfx1250_asm = _select_gfx1250_fmha_fwd_varlen_asm(
            q,
            k,
            v,
            out,
            causal=causal,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            window_size_left=window_size_left,
            window_size_right=window_size_right,
            sink_size=sink_size,
            sink_ptr=sink_ptr,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            dropout_p=dropout_p,
            logits_soft_cap=logits_soft_cap,
            bias=bias,
            alibi_slopes=alibi_slopes,
            block_table=block_table,
            cu_seqlens_q_padded=cu_seqlens_q_padded,
            cu_seqlens_k_padded=cu_seqlens_k_padded,
            return_softmax=return_softmax,
        )

    if can_impl_fmha_fwd_bf16_opus_varlen():
        # OPUS gfx950 group/varlen path (symmetric D=64/128 or D_QK=192/D_V=128,
        # dispatched in C++ by head dim). cu_seqlens_* are the REAL cumulative lengths
        # (masks / tile counts); cu_seqlens_*_padded are the PHYSICAL row offsets (KV
        # padding). When no padded arrays are given, physical == real.
        softmax_lse = torch.empty(
            (nhead_q, q.size(0)) if return_lse else (0,),
            dtype=torch.float32,
            device=q.device,
        )
        out = fmha_fwd_bf16_opus_varlen_fwd(
            q,
            k,
            v,
            softmax_scale=float(softmax_scale),
            causal=bool(causal),
            out=out,
            seqstart_q=cu_seqlens_q,
            seqstart_k=cu_seqlens_k,
            seqstart_q_pad=cu_seqlens_q_padded,
            seqstart_k_pad=cu_seqlens_k_padded,
            max_seqlen_q=int(max_seqlen_q),
            max_seqlen_k=int(max_seqlen_k),
            lse=softmax_lse if return_lse else None,
            window_size_left=int(window_size_left),
            sink=sink_ptr,
        )
        S_dmask = torch.empty((0,), dtype=torch.float32, device=q.device)
        rng_state = torch.empty((2,), dtype=torch.int64, device=q.device)
    elif gfx1250_asm == _GFX1250_VARLEN_ASM_BF16:
        # gfx1250 packed/varlen ASM bf16 path (THD; D192x128 / D256 take strided
        # views).  softmax_scale is forwarded as-is (the kernel applies it
        # internally to Q·K^T).  sink_ptr is passed through verbatim; the gate
        # already enforces the per-hdim (D128 / D192x128 / D256 → no sink, D64 →
        # sink) contract so we never feed a null sink to a D64 binary that
        # unconditionally reads it.
        out, lse_asm = fmha_fwd_with_sink_varlen_asm(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            float(softmax_scale),
            bool(causal),
            True,
            sink_ptr,
            out,
        )
        # The ASM kernel writes packed lse (total_q, nheads, 1); the varlen API
        # convention (mha_varlen_fwd) is (nheads, total_q).  Made contiguous only
        # when it is returned: FlashAttnVarlenFunc needs return_lse for backward.
        softmax_lse = lse_asm.squeeze(-1).transpose(0, 1)
        if return_lse:
            softmax_lse = softmax_lse.contiguous()
        S_dmask = torch.empty((0,), dtype=torch.float32, device=q.device)
        rng_state = torch.empty((2,), dtype=torch.int64, device=q.device)
    elif gfx1250_asm == _GFX1250_VARLEN_ASM_FP8:
        # gfx1250 packed/varlen ASM fp8 path (D192x128, per-tensor descales,
        # strided views used in place).  Output is bf16; softmax_scale is
        # forwarded as-is and the descales are applied inside the kernel.
        out, lse_asm = fmha_fwd_fp8_varlen_asm(
            q,
            k,
            v,
            q_descale,
            k_descale,
            v_descale,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            float(softmax_scale),
            bool(causal),
            bool(return_lse),
            out,
        )
        # packed (total_q, nheads, 1) -> the varlen API's (nheads, total_q),
        # copied only when it is returned (as in the bf16 branch above)
        softmax_lse = lse_asm.squeeze(-1).transpose(0, 1)
        if return_lse:
            softmax_lse = softmax_lse.contiguous()
        S_dmask = torch.empty((0,), dtype=torch.float32, device=q.device)
        rng_state = torch.empty((2,), dtype=torch.int64, device=q.device)
    elif can_impl_fmha_v4_thd():
        # Packed self-attention documents on mha_v4's THD launcher. The backward needs only the
        # output and the LSE ([nhead_q, total_q], natural log), so it does not depend on which
        # launcher ran the forward.
        mha_v4, bf16, q_tile = _mha_v4_thd_entry()
        thd_causal = causal or window_size_right == 0
        ret = mha_v4(
            q,
            k,
            v,
            bf16,
            bf16,
            bf16,
            softmax_scale=softmax_scale,
            out=out,
            return_lse=return_lse,
            kv_splits=_fmha_v4_thd_kv_splits(max_seqlen_q, thd_causal, q_tile),
            cu_seqlens=cu_seqlens_q,
            max_seqlen=max_seqlen_q,
            causal=thd_causal,
        )
        if return_lse:
            out, softmax_lse = ret
        else:
            out = ret
            softmax_lse = torch.empty((0,), dtype=torch.float32, device=q.device)
        S_dmask = torch.empty((0,), dtype=torch.float32, device=q.device)
        rng_state = torch.empty((2,), dtype=torch.int64, device=q.device)
    elif not (deterministic_d128 and windowed) and can_impl_fmha_v3_fwd():
        out, softmax_lse, S_dmask, rng_state = fmha_v3_varlen_fwd(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            0,  # min_seqlen_q
            dropout_p,
            softmax_scale,
            logits_soft_cap,
            zero_tensors,
            causal,
            window_size_left,
            window_size_right,
            return_lse,
            return_softmax,
            how_v3_bf16_cvt,
            out,
            block_table,
            bias,
            alibi_slopes,
            q_descale,
            k_descale,
            v_descale,
            None,
            cu_seqlens_q_padded,
            cu_seqlens_k_padded,
            # custom_build_args={"md_name": md_name, "blob_gen_cmd": blob_gen_cmd},
        )
    else:
        # Input validation for padded cumulative arrays if provided
        def _validate(name: str, t: torch.Tensor):
            assert t.dim() == 1, f"{name} must be 1D"
            assert t.is_cuda, f"{name} must be on CUDA"
            assert t.dtype == torch.int32, f"{name} must be int32, actual: {t.dtype}"
            assert t.is_contiguous(), f"{name} must be contiguous"
            assert (
                t.numel() == cu_seqlens_q.numel()
            ), f"{name} length mismatch with batch"
            torch._assert_async(t[0] == 0, f"{name}[0] must be 0")

        if cu_seqlens_q_padded is not None:
            _validate("cu_seqlens_q_padded", cu_seqlens_q_padded)
        if cu_seqlens_k_padded is not None:
            _validate("cu_seqlens_k_padded", cu_seqlens_k_padded)
        use_flydsl = not is_grad and (
            _FMHA_ARCH == "gfx950" or _use_gfx942_varlen_flydsl(q.dtype)
        )
        fallback = _flydsl_varlen_fwd if use_flydsl else mha_varlen_fwd
        if (
            use_flydsl
            and type(q) is torch.Tensor
            and not torch.compiler.is_compiling()
            and not torch._C._len_torch_dispatch_stack()
        ):
            # An eager call runs the op body directly: the torch.ops dispatch costs
            # about 6 us a call, and short calls are host bound. Tracing, fake
            # tensors and dispatch modes still go through the op.
            fallback = getattr(fallback, "_eager_body", fallback)
        if deterministic_d128:
            fallback = (
                functools.partial(fallback, batch_invariant=True)
                if use_flydsl
                else mha_varlen_fwd_fixed_d128
            )
        out, softmax_lse, S_dmask, rng_state = fallback(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            0,  # min_seqlen_q
            dropout_p,
            softmax_scale,
            logits_soft_cap,
            zero_tensors,
            causal,
            window_size_left,
            window_size_right,
            sink_size,
            return_lse,
            return_softmax,
            out=out,
            block_table=block_table,
            bias=bias,
            alibi_slopes=alibi_slopes,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            cu_seqlens_q_padded=cu_seqlens_q_padded,
            cu_seqlens_k_padded=cu_seqlens_k_padded,
            sink_ptr=sink_ptr,
        )
    return out, softmax_lse, S_dmask, rng_state


def _flash_attn_varlen_backward(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    dq: torch.Tensor | None,
    dk: torch.Tensor | None,
    dv: torch.Tensor | None,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    alibi_slopes: torch.Tensor | None,
    deterministic: bool,
    rng_state: torch.Tensor | None = None,
    is_v3_atomic_fp32: bool | None = True,
    how_v3_bf16_cvt: int | None = 1,
    zero_tensors: bool = False,
    cu_seqlens_q_padded: torch.Tensor | None = None,
    cu_seqlens_k_padded: torch.Tensor | None = None,
    sink: Tensor | None = None,
    d_sink: Tensor | None = None,
) -> torch.Tensor:
    _, nhead_q, hdim_q = q.shape

    nhead_k = v.shape[-2]
    hdim_v = v.shape[-1]

    # mask
    window_size_left = -1 if window_size_left >= max_seqlen_k else window_size_left
    window_size_right = -1 if window_size_right >= max_seqlen_k else window_size_right
    # a left size of 0 is a window too, it keeps only the diagonal
    swa = (window_size_left >= 0) or (window_size_right > 0)

    def pssk():
        # only for hd64 a32 causal/no causal, fp16/bf16-rtne/rtna/rtz cases
        # FIXME: Currently we only support mask_type == mask_enum::no_mask
        # Because python side only support mask_enum::bottom_right
        # However v3 kernel only support mask_enum::top_left
        # bwd_hd64_bf16_a32_rtne_pssk_group
        # bwd_hd64_bf16_a32_rtna_pssk_group
        # bwd_hd64_bf16_a32_rtz_pssk_group
        # bwd_hd64_bf16_causal_a32_rtne_pssk_group
        # bwd_hd64_bf16_causal_a32_rtna_pssk_group
        # bwd_hd64_bf16_causal_a32_rtz_pssk_group
        # bwd_hd64_fp16_a32_pssk_group
        # bwd_hd64_fp16_causal_a32_pssk_group
        # bwd_hd128_bf16_a32_rtne_pssk_group
        # bwd_hd128_bf16_a32_rtna_pssk_group
        # bwd_hd128_bf16_a32_rtz_pssk_group
        # bwd_hd128_bf16_causal_a32_rtne_pssk_group
        # bwd_hd128_bf16_causal_a32_rtna_pssk_group
        # bwd_hd128_bf16_causal_a32_rtz_pssk_group
        # bwd_hd128_fp16_a32_pssk_group
        # bwd_hd128_fp16_causal_a32_pssk_group
        ret = (
            is_v3_atomic_fp32 == True
        )  # nhead_stride_dq_acc >= stride_dq_acc must be guaranteed
        ret &= hdim_q == 64 or hdim_q == 128

        return ret

    def psskddv():
        # bwd_hd128_bf16_a32_rtne_psskddv_group
        # bwd_hd128_bf16_a32_rtna_psskddv_group
        # bwd_hd128_bf16_a32_rtz_psskddv_group
        # bwd_hd128_bf16_causal_a32_rtne_psskddv_group
        # bwd_hd128_bf16_causal_a32_rtna_psskddv_group
        # bwd_hd128_bf16_causal_a32_rtz_psskddv_group
        # bwd_hd128_fp16_a32_psskddv_group
        # bwd_hd128_fp16_causal_a32_psskddv_group
        ret = (
            is_v3_atomic_fp32 == True
        )  # nhead_stride_dq_acc >= stride_dq_acc must be guaranteed
        ret &= hdim_q >= 64 and hdim_q <= 192

        return ret

    def g7():
        # gfx942 hdim_q 192 7-GEMM kernels, run for a16 and a32 requests alike
        # bwd_hd192_{bf16,fp16}_{,causal_,causal_br_}[{rtne,rtna,rtz}_]pssk_group
        # bwd_hd192_128_{bf16,fp16}_{,causal_,causal_br_}[{rtne,rtna,rtz}_]pssk_group
        # They write dq with q's strides; a missing dq is allocated with empty_like(q).
        ret = hdim_q == 192 and hdim_v in (192, 128)
        dq_ = dq if dq is not None else torch.empty_like(q, device="meta")
        ret &= dq_.stride() == q.stride()

        return ret

    def can_impl_fmha_v3_bwd():
        # basic
        ret = get_gfx() == "gfx942"
        ret &= alibi_slopes is None
        # ret &= bias is None
        # ret &= dbias is None
        ret &= dropout_p == 0.0
        ret &= deterministic == False
        # the v3 kernels take no sink, so d_sink would be left unwritten
        ret &= sink is None and d_sink is None
        # 192 / 128 runs the g7 kernels only
        ret &= hdim_q == hdim_v or g7()
        ret &= nhead_q % nhead_k == 0
        ret &= hdim_q >= 64 and hdim_q <= 192 and hdim_q % 8 == 0
        ret &= not swa
        ret &= pssk() or psskddv() or g7()

        return ret

    def can_impl_fmha_v3_bwd_gfx950():
        ret = get_gfx() == "gfx950"
        ret &= alibi_slopes is None
        # ret &= bias is None
        # ret &= dbias is None
        ret &= dropout_p == 0.0
        # the v3 kernels take no sink, so d_sink would be left unwritten
        ret &= sink is None and d_sink is None
        ret &= deterministic == False
        ret &= hdim_q == hdim_v
        ret &= nhead_q % nhead_k == 0
        ret &= (hdim_q > 64 and hdim_q <= 128 and hdim_q % 8 == 0) or hdim_q == 256
        # sliding window kernels are hd128 only
        ret &= not swa or hdim_q <= 128
        if hdim_q == 256:
            ret &= window_size_left == -1 and (causal or window_size_right == -1)
            ret &= q.dtype == dtypes.bf16

        return ret

    def can_impl_fmha_v3_bwd_gfx1250():
        # fmha_v3_varlen_bwd has no CK fallback, so this must match the gfx1250
        # kernel set exactly: bf16, no mask or bottom-right causal, no hdim padding.
        ret = get_gfx() == "gfx1250" and is_gfx1250_asm_supported()
        ret &= q.dtype == dtypes.bf16
        ret &= alibi_slopes is None
        ret &= dropout_p == 0.0
        ret &= (hdim_q, hdim_v) in _GFX1250_BWD_HDIMS
        ret &= not deterministic or hdim_q != 256  # hd256 has no deterministic build
        ret &= nhead_q % nhead_k == 0
        ret &= window_size_left == -1 and (causal or window_size_right == -1)
        ret &= sink is None and d_sink is None

        return ret

    def can_impl_fmha_bwd_flydsl():
        # d_qk=192 / d_v=128 causal varlen self-attention, taken only when no ASM v3
        # kernel covers it: gfx942 runs the hd192_128 pssk kernels unless deterministic.
        # `deterministic` is forwarded rather than gated: 192 / 128 never takes the
        # atomic-dQ fused kernel (its 12 MFMA d tiles exceed the 8 waves), so the flag
        # only matters for the narrower head dims a direct caller may request.
        ret = get_gfx() == "gfx942"
        ret &= alibi_slopes is None
        ret &= dropout_p == 0.0
        ret &= hdim_q == 192 and hdim_v == 128
        ret &= nhead_q == nhead_k
        ret &= not swa
        ret &= causal
        ret &= sink is None and d_sink is None
        ret &= cu_seqlens_q_padded is None and cu_seqlens_k_padded is None
        # Self-attention: one cu_seqlens drives both bounds. Comparing values
        # would need a device sync, so distinct-but-equal tensors are rejected
        # rather than synced on.
        ret &= cu_seqlens_q.data_ptr() == cu_seqlens_k.data_ptr()
        ret &= max_seqlen_q == max_seqlen_k
        ret &= all(x.dtype == dtypes.bf16 for x in (q, k, v, out, dout))
        ret &= all(x.is_contiguous() for x in (q, k, v, out, dout))
        # dq/dk/dv are optional here; the launcher allocates contiguous ones when
        # they are None.
        ret &= all(x is None or x.is_contiguous() for x in (dq, dk, dv))

        return ret

    can_impl_fmha_v3_bwd_ = (
        can_impl_fmha_v3_bwd()
        or can_impl_fmha_v3_bwd_gfx950()
        or can_impl_fmha_v3_bwd_gfx1250()
    )
    # gfx950 hd256 backward uses a16 (atomic32=0)
    if get_gfx() == "gfx950" and hdim_q == 256:
        is_v3_atomic_fp32 = False
    # gfx1250 backward only ships a32 (atomic32=1)
    if get_gfx() == "gfx1250":
        is_v3_atomic_fp32 = True
    # dq, dk, dv are allocated by us so they should already be contiguous
    dout, q, k, v, out = [maybe_contiguous(x) for x in (dout, q, k, v, out)]
    # Evaluated after maybe_contiguous: the gate checks contiguity.
    can_impl_fmha_bwd_flydsl_ = _FLYDSL_AVAILABLE and can_impl_fmha_bwd_flydsl()

    if can_impl_fmha_v3_bwd_:
        (
            dq,
            dk,
            dv,
            softmax_d,
        ) = fmha_v3_varlen_bwd(
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            dropout_p,
            softmax_scale,
            zero_tensors,
            causal,
            window_size_left,
            window_size_right,
            deterministic,
            is_v3_atomic_fp32,
            how_v3_bf16_cvt,
            dq,
            dk,
            dv,
            alibi_slopes,
            rng_state,
            None,
            cu_seqlens_q_padded,
            cu_seqlens_k_padded,
        )
    elif can_impl_fmha_bwd_flydsl_:
        from .flydsl.fmha_kernels import flydsl_flash_attn_varlen_bwd

        (
            dq,
            dk,
            dv,
            softmax_d,
        ) = flydsl_flash_attn_varlen_bwd(
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            dq,
            dk,
            dv,
            cu_seqlens_q,
            max_seqlen_q,
            max_seqlen_k,
            softmax_scale,
            deterministic,
        )
    else:
        (
            dq,
            dk,
            dv,
            softmax_d,
        ) = mha_varlen_bwd(
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            dropout_p,
            softmax_scale,
            zero_tensors,
            causal,
            window_size_left,
            window_size_right,
            deterministic,
            dq,
            dk,
            dv,
            alibi_slopes,
            rng_state,
            None,
            cu_seqlens_q_padded,
            cu_seqlens_k_padded,
            sink=sink,
            d_sink=d_sink,
            # custom_build_args={"md_name": md_name, "blob_gen_cmd": blob_gen_cmd},
        )
    return softmax_d


class FlashAttnVarlenFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        min_seqlen_q,
        dropout_p,
        softmax_scale,
        logits_soft_cap,
        causal,
        window_size,
        bias,
        alibi_slopes,
        deterministic,
        return_lse,
        return_softmax,
        block_table,
        out,
        is_grad_enabled,
        cu_seqlens_q_padded=None,
        cu_seqlens_k_padded=None,
        is_v3_atomic_fp32: bool | None = True,
        how_v3_bf16_cvt: int | None = 1,
        sink_ptr=None,
        q_descale=None,
        k_descale=None,
        v_descale=None,
    ):
        is_grad = is_grad_enabled and any(x.requires_grad for x in [q, k, v])
        _reject_sink_autograd(
            "flash_attn_varlen_func",
            "mha_varlen_bwd",
            is_grad_enabled,
            sink_ptr,
            q,
            k,
            v,
        )
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** (-0.5)
        deterministic_d128 = (
            deterministic
            and not is_grad
            and flash_attn_varlen_deterministic_supported(
                q,
                k,
                v,
                window_size=window_size,
                dropout_p=dropout_p,
                logits_soft_cap=logits_soft_cap,
                bias=bias,
                alibi_slopes=alibi_slopes,
                sink_ptr=sink_ptr,
                block_table=block_table,
                q_descale=q_descale,
                k_descale=k_descale,
                v_descale=v_descale,
            )
        )
        head_size_q_og = q.size(-1)
        head_size_v_og = v.size(-1)
        if head_size_q_og % 8 != 0:
            q = torch.nn.functional.pad(q, [0, 8 - head_size_q_og % 8])
            k = torch.nn.functional.pad(k, [0, 8 - head_size_q_og % 8])
        original_out = None
        if head_size_v_og % 8 != 0:
            pad_v = 8 - head_size_v_og % 8
            v = torch.nn.functional.pad(v, [0, pad_v])
            if (
                not is_grad
                and (
                    (
                        _FMHA_ARCH == "gfx950"
                        and q.dtype in (dtypes.bf16, dtypes.fp16, dtypes.fp8)
                    )
                    or _use_gfx942_varlen_flydsl(q.dtype)
                )
                and out is not None
                and out.size(-1) == head_size_v_og
            ):
                # Use a padded destination for the kernel.
                # Preserve untouched rows when Q is physically padded.
                original_out = out
                out = (
                    torch.nn.functional.pad(out, [0, pad_v])
                    if cu_seqlens_q_padded is not None
                    else out.new_empty((*out.shape[:-1], head_size_v_og + pad_v))
                )
        out_padded, softmax_lse, S_dmask, rng_state = _flash_attn_varlen_forward(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            cu_seqlens_q_padded,
            cu_seqlens_k_padded,
            max_seqlen_q,
            max_seqlen_k,
            min_seqlen_q,
            dropout_p,
            softmax_scale,
            causal=causal,
            logits_soft_cap=logits_soft_cap,
            window_size_left=window_size[0],
            window_size_right=window_size[1],
            sink_size=window_size[2] if len(window_size) > 2 else 0,
            bias=bias,
            alibi_slopes=alibi_slopes,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            return_lse=return_lse,
            return_softmax=return_softmax and dropout_p > 0,
            how_v3_bf16_cvt=how_v3_bf16_cvt,
            block_table=block_table,
            out=out,
            sink_ptr=sink_ptr,
            is_grad=is_grad,
            deterministic_d128=deterministic_d128,
        )
        if is_grad:
            assert return_lse
            ctx.save_for_backward(
                q, k, v, out_padded, softmax_lse, cu_seqlens_q, cu_seqlens_k, rng_state
            )
            ctx.dropout_p = dropout_p
            ctx.max_seqlen_q = max_seqlen_q
            ctx.max_seqlen_k = max_seqlen_k
            ctx.softmax_scale = softmax_scale
            ctx.causal = causal
            ctx.window_size = window_size
            ctx.bias = bias
            ctx.alibi_slopes = alibi_slopes
            ctx.deterministic = deterministic
            ctx.head_size_q_og = head_size_q_og
            ctx.is_v3_atomic_fp32 = is_v3_atomic_fp32
            ctx.how_v3_bf16_cvt = how_v3_bf16_cvt
            ctx.cu_seqlens_q_padded = cu_seqlens_q_padded
            ctx.cu_seqlens_k_padded = cu_seqlens_k_padded

        out = (
            out_padded
            if head_size_v_og == out_padded.size(-1)
            else out_padded[..., :head_size_v_og]
        )

        if original_out is not None:
            out = original_out.copy_(out)
        result = [out]
        if return_lse:
            result.append(softmax_lse)
        if return_softmax:
            result.append(S_dmask)

        return result[0] if len(result) == 1 else tuple(result)

    @staticmethod
    def backward(ctx, dout, *args):
        (
            q,
            k,
            v,
            out,
            softmax_lse,
            cu_seqlens_q,
            cu_seqlens_k,
            rng_state,
        ) = ctx.saved_tensors
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        bias = ctx.bias
        dbias = torch.empty_like(bias) if bias is not None else None
        head_size_q_og = ctx.head_size_q_og
        head_size_v_og = dout.size(2)
        dout_padded = dout
        if head_size_v_og % 8 != 0:
            dout_padded = torch.nn.functional.pad(dout, [0, 8 - head_size_v_og % 8])
        # TODO - dbias
        _flash_attn_varlen_backward(
            dout_padded,
            q,
            k,
            v,
            out,
            softmax_lse,
            dq,
            dk,
            dv,
            cu_seqlens_q,
            cu_seqlens_k,
            ctx.max_seqlen_q,
            ctx.max_seqlen_k,
            ctx.dropout_p,
            ctx.softmax_scale,
            ctx.causal,
            ctx.window_size[0],
            ctx.window_size[1],
            ctx.alibi_slopes,
            ctx.deterministic,
            rng_state=rng_state,
            is_v3_atomic_fp32=ctx.is_v3_atomic_fp32,
            how_v3_bf16_cvt=ctx.how_v3_bf16_cvt,
            cu_seqlens_q_padded=ctx.cu_seqlens_q_padded,
            cu_seqlens_k_padded=ctx.cu_seqlens_k_padded,
            sink=None,
            d_sink=None,
        )
        dq = dq[..., :head_size_q_og]  # We could have padded the head dimension
        dk = dk[..., :head_size_q_og]
        dv = dv[..., :head_size_v_og]
        # Forward signature (positional args):
        # q, k, v,
        # cu_seqlens_q, cu_seqlens_k,
        # max_seqlen_q, max_seqlen_k,
        # min_seqlen_q,
        # dropout_p, softmax_scale, logits_soft_cap,
        # causal,
        # window_size,
        # bias,
        # alibi_slopes,
        # deterministic,
        # return_lse, return_softmax,
        # block_table,
        # out,
        # is_grad_enabled,
        # cu_seqlens_q_padded, cu_seqlens_k_padded,
        # is_v3_atomic_fp32, how_v3_bf16_cvt,
        # sink_ptr, q_descale, k_descale, v_descale
        # (fwd-only inputs; not differentiable via autograd.
        #           bwd sink gradient d_sink is computed inside mha_varlen_bwd kernel,
        #           not returned here as a positional gradient.)
        # We only have gradients for q,k,v (dq,dk,dv) and possibly bias (dbias). Others are None.
        return (
            dq,  # q
            dk,  # k
            dv,  # v
            None,  # cu_seqlens_q
            None,  # cu_seqlens_k
            None,  # max_seqlen_q
            None,  # max_seqlen_k
            None,  # min_seqlen_q
            None,  # dropout_p
            None,  # softmax_scale
            None,  # logits_soft_cap
            None,  # causal
            None,  # window_size (tuple treated as arg)
            dbias,  # bias
            None,  # alibi_slopes
            None,  # deterministic
            None,  # return_lse
            None,  # return_softmax
            None,  # block_table
            None,  # out
            None,  # is_grad_enabled
            None,  # cu_seqlens_q_padded
            None,  # cu_seqlens_k_padded
            None,  # is_v3_atomic_fp32
            None,  # how_v3_bf16_cvt
            None,  # sink_ptr (not differentiable; bwd uses sink/d_sink args separately)
            None,  # q_descale
            None,  # k_descale
            None,  # v_descale
        )


def _check_triton_varlen_options(logits_soft_cap, window_size):
    if logits_soft_cap != 0:
        raise NotImplementedError("Triton varlen does not support logits_soft_cap")
    if len(window_size) > 2 and window_size[2] != 0:
        raise NotImplementedError("Triton varlen does not support sink tokens")


def _align_triton_varlen_heads(q, k, v, dao_ai):
    """Keep native split QK heads when both Triton passes support them."""
    dq, dv = q.size(-1), v.size(-1)
    if dq == dv:
        return q, k, v
    if (
        not dao_ai
        and q.dtype != dtypes.fp8
        and all(n >= 16 and n & (n - 1) == 0 for n in (dv, dq - dv))
    ):
        return q, k, v
    if dq < dv:
        q = torch.nn.functional.pad(q, (0, dv - dq))
        k = torch.nn.functional.pad(k, (0, dv - dq))
    else:
        v = torch.nn.functional.pad(v, (0, dq - dv))
    return q, k, v


def _pack_varlen_for_triton(cu, padded, *tensors):
    """Move physical padding behind the packed rows without a device sync."""
    if (
        padded.shape != cu.shape
        or padded.dtype != cu.dtype
        or padded.device != cu.device
    ):
        raise ValueError(
            "Padded offsets must match the logical offsets in shape, dtype and device"
        )
    rows = torch.arange(tensors[0].size(0), device=cu.device, dtype=cu.dtype)
    seq = torch.searchsorted(padded[1:-1], rows, right=True)
    pos = rows - padded[seq] + cu[seq]
    end = cu[seq + 1]
    valid = pos < end
    # For a padding row, rows - end counts the preceding padding rows.
    index = torch.where(valid, pos, cu[-1] + (rows - end)).long()
    packed = [
        torch.empty_like(t).index_copy_(
            0, index, t.masked_fill(~valid[:, None, None], 0)
        )
        for t in tensors
    ]
    return packed, index, valid


def _use_gfx942_varlen_flydsl(dtype):
    return (
        _FMHA_ARCH == "gfx942"
        and _FLYDSL_AVAILABLE
        and dtype in (dtypes.bf16, dtypes.fp16, dtypes.fp8)
    )


# Routed on the public entry: callers (vLLM's MLA prefill, SGLang's aiter
# backend) use this name, and the gfx1250 ASM, FlyDSL, Triton and CK choices are
# all made beneath it. A provider serves the forward only; see the docstring.
@_route(op="flash_attn_varlen")
def flash_attn_varlen_func(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    min_seqlen_q=0,
    dropout_p=0.0,
    softmax_scale=None,
    logits_soft_cap=0.0,
    causal=False,
    window_size=(-1, -1, 0),  # -1 means infinite context window, 0 means no sink
    bias=None,
    alibi_slopes=None,
    deterministic=False,
    return_lse=False,
    return_attn_probs=False,
    how_v3_bf16_cvt=1,
    block_table=None,
    out=None,
    cu_seqlens_q_padded: torch.Tensor | None = None,
    cu_seqlens_k_padded: torch.Tensor | None = None,
    sink_ptr: Tensor | None = None,
    q_descale: torch.Tensor | None = None,
    k_descale: torch.Tensor | None = None,
    v_descale: torch.Tensor | None = None,
):
    """dropout_p should be set to 0.0 during evaluation
    Supports multi-query and grouped-query attention (MQA/GQA) by passing in K, V with fewer heads
    than Q. Note that the number of heads in Q must be divisible by the number of heads in KV.
    For example, if Q has 6 heads and K, V have 2 heads, head 0, 1, 2 of Q will attention to head
    0 of K, V, and head 3, 4, 5 of Q will attention to head 1 of K, V.

    If causal=True, the causal mask is aligned to the bottom right corner of the attention matrix.
    For example, if seqlen_q = 2 and seqlen_k = 5, the causal mask (1 = keep, 0 = masked out) is:
        1 1 1 1 0
        1 1 1 1 1
    If seqlen_q = 5 and seqlen_k = 2, the causal mask is:
        0 0
        0 0
        0 0
        1 0
        1 1
    If the row of the mask is all zero, the output will be zero.

    If window_size != (-1, -1), implements sliding window local attention. Query at position i
    will only attend to keys between
    [i + seqlen_k - seqlen_q - window_size[0], i + seqlen_k - seqlen_q + window_size[1]] inclusive.

    Self-attention fast path (gfx950, BF16, headdim 256): packed documents whose Q and K lengths
    are equal run their forward on mha_v4's THD kernels, for MHA and GQA, causal or not,
    without a window; the backward is unchanged. It engages only when cu_seqlens_q and
    cu_seqlens_k are the same tensor object (pass one tensor for both), with no
    cu_seqlens_*_padded, block_table, dropout, bias, alibi, soft cap or sink, and needs
    Triton. Separate tensors with equal contents are not detected, since comparing them
    would synchronize with the device. Separate tensors continue to v3 for MHA or
    the general kernel for GQA. Set AITER_FMHA_V4_THD=0 to disable this path, and
    AITER_FMHA_V4_THD_KV_SPLITS to "auto" or a count to split each work-group's key walk.

    On gfx950, BF16, FP16 and FP8 inference tries OPUS, mha_v4 THD and
    ASM v3 before FlyDSL. E4M3 inputs produce BF16 outputs. Use three FP32
    descales, each scalar or shaped (batch, nheads_k), or omit all three
    for unit scales. Training keeps the CK dispatch when ENABLE_CK is set.
    On gfx942 with FlyDSL installed, inference selects ASM v3 or FlyDSL
    independently of ENABLE_CK. Eligible FP8 D128 calls use ASM v3 for
    both full and causal attention. FP8 E4M3 FNUZ inputs produce BF16
    outputs and require packed KV on gfx942.
    The gfx950 Triton fallback does not support paged KV, logit soft caps
    or sink tokens. Its default implementation also rejects a zero left window.

    Arguments:
        q: (total_q, nheads, headdim_q), where total_q = total number of query tokens in the batch.
        k: (total_k, nheads_k, headdim_q), where total_k = total number of key tokens in the batch.
        v: (total_k, nheads_k, headdim_v), where total_k = total number of key tokens in the batch.
        cu_seqlens_q: (batch_size + 1,), dtype dtypes.i32. The cumulative sequence lengths
           of the sequences in the batch, used to index into q.
        cu_seqlens_k: (batch_size + 1,), dtype dtypes.i32. The cumulative sequence lengths
           of the sequences in the batch, used to index into kv. For self-attention, pass the
           cu_seqlens_q tensor itself to enable the fast path described above.
        max_seqlen_q: int. Maximum query sequence length in the batch.
        max_seqlen_k: int. Maximum key sequence length in the batch.
        min_seqlen_q: int. Unused; kept for API compatibility. Every sequence is
            computed regardless of its query length.
        dropout_p: float. Dropout probability.
        softmax_scale: float. The scaling of QK^T before applying softmax.
            Default to 1 / sqrt(headdim_q).
        causal: bool. Whether to apply causal attention mask (e.g., for auto-regressive modeling).
        window_size: (left, right). If not (-1, -1), implements sliding window local attention.
        bias: (seqlen_q, seqlen_k)
        alibi_slopes: (nheads,) or (batch_size, nheads), fp32. A bias of
            (-alibi_slope * |i + seqlen_k - seqlen_q - j|)
            is added to the attention score of query i and key j.
        deterministic: bool. Whether to use the deterministic implementation of the backward pass,
            which is slightly slower and uses more memory. On gfx942, plain BF16
            D128 inference keeps eligible full attention on ASM. Sliding windows
            and other fallbacks use a fixed FlyDSL tile with no KV splitting,
            or a fixed CK tile when FlyDSL is unavailable and CK is enabled.
            See flash_attn_varlen_deterministic_supported for eligibility.
            Batch invariance requires unchanged per-request Q, K, V and mask.
            Splitting a prefill into multiple extend calls can change the KV
            accumulation order in the ASM kernel and produce different output bits.
        return_attn_probs: bool. Whether to return the attention probabilities. This option is for
           testing only. The returned probabilities are not guaranteed to be correct
           (they might not have the right scaling).
        sink_ptr: (nheads,), fp32. Optional valueless attention-sink logit per query
            head. Sink-enabled calls are forward-only and must run without autograd.
    Return:
        out: (total, nheads, headdim_v).
        softmax_lse [optional, if return_attn_probs=True]: (nheads, total_q_seqlen). The
            logsumexp of each row of the matrix QK^T * scaling (e.g., log of the softmax
            normalization factor).
        S_dmask [optional, if return_attn_probs=True]: (batch_size, nheads, seqlen, seqlen).
            The output of softmax (possibly with different scaling). It also encodes the dropout
            pattern (negative means that location was dropped, nonnegative means it was kept).

    Contract for a provider:
        Returns ``out`` alone when neither ``return_lse`` nor
        ``return_attn_probs`` is set; otherwise a tuple of ``out``, then
        ``softmax_lse`` (``(nheads, total_q)``, fp32) when ``return_lse``, then
        ``S_dmask`` when ``return_attn_probs``. When ``out`` is passed the
        result is written into it in place and that tensor is returned. The
        result carries no autograd
        graph, so a provider declines a call whose q, k or v requires grad
        while grad is enabled; AITER's own path keeps the backward.
        ``how_v3_bf16_cvt`` tunes AITER's kernels and may be ignored;
        ``min_seqlen_q`` is unused; ``q_descale``, ``k_descale`` and
        ``v_descale`` come together for fp8 inputs; ``block_table`` reads k
        and v from a paged cache, and ``cu_seqlens_*_padded`` give physical
        row offsets.
    """
    _reject_sink_autograd(
        "flash_attn_varlen_func",
        "mha_varlen_bwd",
        torch.is_grad_enabled(),
        sink_ptr,
        q,
        k,
        v,
    )
    if block_table is not None and _FMHA_ARCH == "gfx942" and q.dtype == dtypes.fp8:
        raise NotImplementedError("gfx942 varlen does not support paged FP8 KV")
    if block_table is not None and (
        cu_seqlens_q_padded is not None or cu_seqlens_k_padded is not None
    ):
        raise NotImplementedError(
            "Paged/Split-KV attention (using block_table) does not currently support "
            "physical sequence padding (cu_seqlens_*_padded)."
        )
    descales = (q_descale, k_descale, v_descale)
    has_any_descale = any(descale is not None for descale in descales)
    has_all_descales = all(descale is not None for descale in descales)
    if has_any_descale and not has_all_descales:
        raise ValueError(
            "FP8 attention requires q_descale, k_descale, and v_descale together"
        )

    # gfx1250 varlen ASM goes ahead of FlyDSL.  _flash_attn_varlen_forward asks
    # the same gate with the arguments FlashAttnVarlenFunc passes it, so an
    # accepted call is served by that ASM kernel.
    # A call that needs gradients goes to the ASM forward only for head dims the
    # gfx1250 ASM backward has; FlyDSL below takes none.
    is_grad = torch.is_grad_enabled() and any(x.requires_grad for x in [q, k, v])
    if _IS_GFX1250_ASM_DEVICE:
        gfx1250_asm = _select_gfx1250_fmha_fwd_varlen_asm(
            q,
            k,
            v,
            out,
            causal=causal,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            window_size_left=window_size[0],
            window_size_right=window_size[1],
            sink_size=window_size[2] if len(window_size) > 2 else 0,
            sink_ptr=sink_ptr,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            dropout_p=dropout_p,
            logits_soft_cap=logits_soft_cap,
            bias=bias,
            alibi_slopes=alibi_slopes,
            block_table=block_table,
            cu_seqlens_q_padded=cu_seqlens_q_padded,
            cu_seqlens_k_padded=cu_seqlens_k_padded,
            return_softmax=return_attn_probs and dropout_p > 0,
            dense_last_dim_later=True,  # _flash_attn_varlen_forward fixes it
        )
        if gfx1250_asm == _GFX1250_VARLEN_ASM_FP8 or (
            gfx1250_asm == _GFX1250_VARLEN_ASM_BF16
            and not _prefer_flydsl_over_gfx1250_bf16_varlen_asm(q, causal)
            and not (is_grad and (q.size(-1), v.size(-1)) not in _GFX1250_BWD_HDIMS)
        ):
            return FlashAttnVarlenFunc.apply(
                q,
                k,
                v,
                cu_seqlens_q,
                cu_seqlens_k,
                max_seqlen_q,
                max_seqlen_k,
                min_seqlen_q,
                dropout_p,
                softmax_scale,
                logits_soft_cap,
                causal,
                window_size,
                bias,
                alibi_slopes,
                deterministic,
                return_lse,
                return_attn_probs,
                block_table,
                out,
                torch.is_grad_enabled(),
                cu_seqlens_q_padded,
                cu_seqlens_k_padded,
                True,
                how_v3_bf16_cvt,
                sink_ptr,
                q_descale,
                k_descale,
                v_descale,
            )

    gfx950_inference = _FMHA_ARCH == "gfx950" and not is_grad
    gfx942_inference = _FMHA_ARCH == "gfx942" and not is_grad and _FLYDSL_AVAILABLE
    cdna_varlen = (gfx950_inference or gfx942_inference) and q.dtype in (
        dtypes.bf16,
        dtypes.fp16,
        dtypes.fp8,
    )
    if cdna_varlen:
        # All packed launchers read flat int32 arrays. Normalize once before
        # dispatch while preserving shared offsets for THD.
        if cu_seqlens_k is None:
            raise ValueError(
                f"cu_seqlens_k is required for {_FMHA_ARCH} varlen attention"
            )
        same_cu = cu_seqlens_q is cu_seqlens_k
        cu_seqlens_q = cu_seqlens_q.contiguous()
        cu_seqlens_k = cu_seqlens_q if same_cu else cu_seqlens_k.contiguous()
        cu_seqlens_q_padded = maybe_contiguous(cu_seqlens_q_padded)
        cu_seqlens_k_padded = maybe_contiguous(cu_seqlens_k_padded)
        alibi_slopes = maybe_contiguous(alibi_slopes)

        # A deterministic local window always uses the fixed FlyDSL tile.
        # Avoid autograd and ASM selection for short, host-bound eager calls.
        # Padded offsets still need the checks in _flash_attn_varlen_forward.
        if (
            deterministic
            and gfx942_inference
            and _varlen_windowed(window_size[0], window_size[1])
            and cu_seqlens_q_padded is None
            and cu_seqlens_k_padded is None
            and type(q) is torch.Tensor
            and not torch.compiler.is_compiling()
            and not torch._C._len_torch_dispatch_stack()
            and flash_attn_varlen_deterministic_supported(
                q,
                k,
                v,
                window_size=window_size,
                dropout_p=dropout_p,
                logits_soft_cap=logits_soft_cap,
                bias=bias,
                alibi_slopes=alibi_slopes,
                sink_ptr=sink_ptr,
                block_table=block_table,
                q_descale=q_descale,
                k_descale=k_descale,
                v_descale=v_descale,
            )
        ):
            from .flydsl.fmha_kernels import flydsl_mha_varlen_fwd

            return flydsl_mha_varlen_fwd(
                q,
                k,
                v,
                cu_seqlens_q,
                cu_seqlens_k,
                max_seqlen_q,
                max_seqlen_k,
                softmax_scale=softmax_scale,
                causal=causal,
                window_size=window_size,
                return_lse=return_lse,
                return_attn_probs=return_attn_probs,
                out=out,
                strict=True,
                batch_invariant=True,
            )

    # gfx942/gfx950 try their specialized kernels before the FlyDSL fallback.
    if (
        _FLYDSL_AVAILABLE
        and not cdna_varlen
        and not is_grad
        and cu_seqlens_q_padded is None
        and cu_seqlens_k_padded is None
    ):
        from .flydsl.fmha_kernels import flydsl_flash_attn_varlen_fwd

        _flydsl_result = flydsl_flash_attn_varlen_fwd(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=causal,
            return_lse=return_lse,
            dropout_p=dropout_p,
            window_size=window_size,
            bias=bias,
            alibi_slopes=alibi_slopes,
            deterministic=deterministic,
            return_attn_probs=return_attn_probs,
            block_table=block_table,
            out=out,
            sink=sink_ptr,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            logits_soft_cap=logits_soft_cap,
        )
        if _flydsl_result is not None:
            return _flydsl_result

    if gfx950_inference:
        use_triton = not _FLYDSL_AVAILABLE or not cdna_varlen
    else:
        # gfx1250-strict lacks the fp8 WMMA the CK varlen kernels use.
        use_triton = not cdna_varlen and (
            not ENABLE_CK
            or (get_gfx_runtime() == "gfx1250-strict" and not has_all_descales)
        )
    if use_triton:
        if has_all_descales:
            raise RuntimeError(
                "The Triton varlen fallback does not support prequantized FP8 descales"
            )
        from .triton.attention.mha import (
            flash_attn_varlen_func as flash_attn_varlen_func_triton,
        )

        if gfx950_inference:
            from .triton.attention.mha import _resolve_implementation

            _check_triton_varlen_options(logits_soft_cap, window_size)
            if block_table is not None:
                raise NotImplementedError("Triton varlen does not support paged KV")
            dao_ai = _resolve_implementation(None) == "dao_ai"
            left, right = window_size[:2]
            if not dao_ai:
                if left == 0:
                    raise NotImplementedError(
                        "Default Triton varlen does not support a zero left window"
                    )
                # A zero right window is the bottom-right causal mask.
                if right == 0 or causal:
                    causal, window_size = True, (left, -1)
            if alibi_slopes is not None:
                batch = cu_seqlens_q.numel() - 1
                if alibi_slopes.shape == (q.size(1),):
                    alibi_slopes = alibi_slopes.expand(batch, -1).contiguous()
                elif alibi_slopes.shape != (batch, q.size(1)):
                    raise ValueError(
                        "alibi_slopes must have shape (Hq,) or (batch, Hq)"
                    )
            dv = v.size(-1)
            out_dtype = dtypes.bf16 if q.dtype == dtypes.fp8 else q.dtype
            if out is not None and (
                out.shape != (*q.shape[:-1], dv)
                or out.device != q.device
                or out.dtype != out_dtype
            ):
                raise ValueError(
                    "out must match the varlen result shape, device and dtype"
                )
            if softmax_scale is None and q.size(-1) != dv:
                # Padding Q/K must not change the original scale.
                softmax_scale = q.size(-1) ** -0.5
            # Dao-AI and the masked packing operations require a 16-bit input.
            if q.dtype == dtypes.fp8 and (
                dao_ai
                or cu_seqlens_q_padded is not None
                or cu_seqlens_k_padded is not None
            ):
                q, k, v = (t.to(out_dtype) for t in (q, k, v))
            q, k, v = _align_triton_varlen_heads(q, k, v, dao_ai)

        # Triton only reads logical offsets. Pack padded inputs
        # and restore Q's physical layout on return.
        q_index = None
        if cdna_varlen and cu_seqlens_q_padded is not None:
            (q,), q_index, valid = _pack_varlen_for_triton(
                cu_seqlens_q, cu_seqlens_q_padded, q
            )
        if cdna_varlen and cu_seqlens_k_padded is not None:
            (k, v), _, _ = _pack_varlen_for_triton(
                cu_seqlens_k, cu_seqlens_k_padded, k, v
            )
        result = flash_attn_varlen_func_triton(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            bias=bias,
            alibi_slopes=alibi_slopes,
            deterministic=deterministic,
            return_lse=return_lse,
            return_attn_probs=return_attn_probs,
            block_table=block_table,
            out=None if gfx950_inference else out,
            sink=sink_ptr,
        )
        if not gfx950_inference:
            return result
        values = list(result) if isinstance(result, tuple) else [result]
        y = values[0]
        if y.size(-1) != dv:
            y = y[..., :dv]
        if y.dtype != out_dtype:
            y = y.to(out_dtype)
        if q_index is not None:
            y = y.index_select(0, q_index)
            y = torch.where(valid[:, None, None], y, 0 if out is None else out)
        values[0] = y if out is None else out.copy_(y)
        if return_lse:
            lse = values[1] if dao_ai else values[1].transpose(0, 1)
            if q_index is not None:
                lse = lse.index_select(1, q_index).masked_fill(
                    ~valid[None, :], -torch.inf
                )
            values[1] = lse
        return tuple(values) if isinstance(result, tuple) else values[0]
    return FlashAttnVarlenFunc.apply(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        min_seqlen_q,
        dropout_p,
        softmax_scale,
        logits_soft_cap,
        causal,
        window_size,
        bias,
        alibi_slopes,
        deterministic,
        return_lse,
        return_attn_probs,
        block_table,
        out,
        torch.is_grad_enabled(),
        cu_seqlens_q_padded,
        cu_seqlens_k_padded,
        True,
        how_v3_bf16_cvt,
        sink_ptr,
        q_descale,
        k_descale,
        v_descale,
    )


def mha_batch_prefill_fake_tensors(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_page_indices: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float,
    softmax_scale: float,
    logits_soft_cap: float,
    zero_tensors: bool,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    sink_size: int,
    return_softmax_lse: bool,
    return_dropout_randval: bool,
    out: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    alibi_slopes: torch.Tensor | None = None,
    # Per-tensor descale for PERTENSOR mode
    q_descale: torch.Tensor | None = None,  # [1] per-tensor Q descale
    k_descale: torch.Tensor | None = None,  # [1] per-tensor K descale
    v_descale: torch.Tensor | None = None,  # [1] per-tensor V descale
    # Per-page descale for KV_BLOCKSCALE mode (mutually exclusive with k_descale/v_descale)
    kv_block_descale: torch.Tensor | None = None,  # [num_block, num_kv_head, 2]
    kv_last_page_lens: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    seqlen_k: torch.Tensor | None = None,
    sink_ptr: Tensor | None = None,
    gen: Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    # ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    is_vectorized = k.dim() == 5 and v.dim() == 5
    is_linear = (k.dim() == 4 and v.dim() == 4) or (k.dim() == 3 and v.dim() == 3)
    if not (is_vectorized or is_linear):
        raise ValueError(
            "Batch prefill requires 5D vectorized, 4D linear, or 3D linear (page_size=1) K/V"
            " tensors"
        )
    num_heads = q.size(1)  # num_heads = q.sizes()[1]
    head_size_v = v.size(-2) if is_vectorized else v.size(-1)
    total_q = q.size(0)  # total_q = q.size(0)

    if out is None:
        out_dtype = dtypes.bf16 if q.dtype == dtypes.fp8 else q.dtype
        out = torch.empty(
            (total_q, num_heads, head_size_v),  # {total_q, num_heads, head_size_v}
            dtype=out_dtype,
            device=q.device,
            requires_grad=q.requires_grad,
        )

    if return_softmax_lse:
        softmax_lse = torch.empty(
            (num_heads, total_q),  # {num_heads, total_q}
            dtype=torch.float32,
            device=q.device,
        )
    else:
        softmax_lse = torch.empty((0,), dtype=torch.float32, device=q.device)

    if return_dropout_randval:
        assert dropout_p > 0, "return_dropout_randval requires p_dropout > 0"
        p = torch.empty(
            (num_heads, total_q, max_seqlen_k),  # {num_heads, total_q, max_seqlen_k}
            dtype=torch.uint8,
            device=q.device,
        )
    else:
        p = q.new_empty((0,))

    rng_state = torch.empty((2,), dtype=torch.int64, device=q.device)

    return (out, softmax_lse, p, rng_state)


@compile_ops(
    "module_mha_batch_prefill",
    fc_name="mha_batch_prefill",
    gen_func=cmdGenFunc_mha_batch_prefill,
    gen_fake=mha_batch_prefill_fake_tensors,
)
def _mha_batch_prefill_cpp(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu_seqlens_q: Tensor,
    kv_indptr: Tensor,
    kv_page_indices: Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float,
    softmax_scale: float,
    logits_soft_cap: float,
    zero_tensors: bool,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    sink_size: int,
    return_softmax_lse: bool,
    return_dropout_randval: bool,
    out: Tensor | None = None,
    bias: Tensor | None = None,
    alibi_slopes: Tensor | None = None,
    # Per-tensor descale for PERTENSOR mode
    q_descale: torch.Tensor | None = None,  # [1] per-tensor Q descale
    k_descale: torch.Tensor | None = None,  # [1] per-tensor K descale
    v_descale: torch.Tensor | None = None,  # [1] per-tensor V descale
    # Per-page descale for KV_BLOCKSCALE mode (mutually exclusive with k_descale/v_descale)
    kv_block_descale: torch.Tensor | None = None,  # [num_block, num_kv_head, 2]
    kv_last_page_lens: Tensor | None = None,
    block_table: Tensor | None = None,
    seqlen_k: Tensor | None = None,
    sink_ptr: Tensor | None = None,
    gen: Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]: ...


@torch_compile_guard(device="cuda", gen_fake=mha_batch_prefill_fake_tensors)
def mha_batch_prefill(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu_seqlens_q: Tensor,
    kv_indptr: Tensor,
    kv_page_indices: Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float,
    softmax_scale: float,
    logits_soft_cap: float,
    zero_tensors: bool,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    sink_size: int,
    return_softmax_lse: bool,
    return_dropout_randval: bool,
    out: Tensor | None = None,
    bias: Tensor | None = None,
    alibi_slopes: Tensor | None = None,
    # Per-tensor descale for PERTENSOR mode
    q_descale: torch.Tensor | None = None,  # [1] per-tensor Q descale
    k_descale: torch.Tensor | None = None,  # [1] per-tensor K descale
    v_descale: torch.Tensor | None = None,  # [1] per-tensor V descale
    # Per-page descale for KV_BLOCKSCALE mode (mutually exclusive with k_descale/v_descale)
    kv_block_descale: torch.Tensor | None = None,  # [num_block, num_kv_head, 2]
    kv_last_page_lens: Tensor | None = None,
    block_table: Tensor | None = None,
    seqlen_k: Tensor | None = None,
    sink_ptr: Tensor | None = None,
    gen: Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    if _FLYDSL_AVAILABLE:
        from .flydsl.fmha_kernels import flydsl_mha_batch_prefill

        result = flydsl_mha_batch_prefill(
            q,
            k,
            v,
            cu_seqlens_q,
            kv_indptr,
            kv_page_indices,
            max_seqlen_q,
            max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=is_causal,
            dropout_p=dropout_p,
            logits_soft_cap=logits_soft_cap,
            window_size=(window_size_left, window_size_right),
            alibi_slopes=alibi_slopes,
            return_lse=return_softmax_lse,
            return_attn_probs=return_dropout_randval,
            out=out,
            kv_last_page_lens=kv_last_page_lens,
            block_table=block_table,
            seqlen_k=seqlen_k,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            kv_block_descale=kv_block_descale,
            sink_ptr=sink_ptr,
            sink_size=sink_size,
            bias=bias,
            zero_tensors=zero_tensors,
            gen=gen,
            return_raw=True,
        )
        if result is not None:
            return result

    return _mha_batch_prefill_cpp(
        q,
        k,
        v,
        cu_seqlens_q,
        kv_indptr,
        kv_page_indices,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p,
        softmax_scale,
        logits_soft_cap,
        zero_tensors,
        is_causal,
        window_size_left,
        window_size_right,
        sink_size,
        return_softmax_lse,
        return_dropout_randval,
        out,
        bias,
        alibi_slopes,
        q_descale,
        k_descale,
        v_descale,
        kv_block_descale,
        kv_last_page_lens,
        block_table,
        seqlen_k,
        sink_ptr,
        gen,
    )


def mha_batch_prefill_func(
    q,
    k,
    v,
    cu_seqlens_q,
    kv_indptr,
    kv_page_indices,
    max_seqlen_q,
    max_seqlen_k,
    dropout_p=0.0,
    softmax_scale=None,
    logits_soft_cap=0.0,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite context window
    alibi_slopes=None,
    deterministic=False,
    return_lse=False,
    return_attn_probs=False,
    out=None,
    kv_last_page_lens=None,
    block_table=None,
    seqlen_k=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    kv_block_descale=None,  # [num_block, num_kv_head, 2] per-page K/V descales
    sink_ptr=None,
    sink_size: int = 0,
):
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** (-0.5)
    if sink_ptr is not None:
        assert sink_ptr.device == q.device, "sink_ptr must be on the same device as q"
        assert sink_ptr.shape[0] == q.size(1), "sink_ptr has incorrect shape"
        if sink_ptr.dtype != torch.float32:
            sink_ptr = sink_ptr.to(torch.float32)
    head_size_q_og = q.size(-1)
    # 16 bytes = 128-bit (dwordx4) vector width assumed by CK kernels.
    k_vector_size = 16 // k.element_size()
    is_vectorized = k.dim() == 5 and v.dim() == 5
    is_linear = (k.dim() == 4 and v.dim() == 4) or (k.dim() == 3 and v.dim() == 3)
    if not (is_vectorized or is_linear):
        raise ValueError(
            "Batch prefill requires 5D vectorized, 4D linear, or 3D linear (page_size=1) K/V"
            " tensors"
        )
    head_size_v_og = v.size(-2) if is_vectorized else v.size(-1)
    if head_size_q_og % k_vector_size != 0 or head_size_v_og % k_vector_size != 0:
        raise ValueError("Batch prefill requires head size divisible by vector size")
    if is_vectorized:
        if k.size(-3) * k_vector_size != head_size_q_og:
            raise ValueError("K vectorized layout does not match Q head size")
        if k.size(-2) % k_vector_size != 0:
            raise ValueError(
                "Vectorized KV requires page size divisible by vector size"
            )
        if v.size(-1) != k_vector_size:
            raise ValueError("Vectorized KV requires last dim equal to vector size")
    else:
        if k.size(-1) != head_size_q_og:
            raise ValueError("K linear layout does not match Q head size")
        if k.shape[:-1] != v.shape[:-1]:
            raise ValueError(
                "K/V linear layout must match page count, page size and head count"
            )
    if k.stride(-1) != 1 or v.stride(-1) != 1:
        raise ValueError("Batch prefill requires K/V with contiguous last dimension")
    if _FLYDSL_AVAILABLE:
        from .flydsl.fmha_kernels import flydsl_mha_batch_prefill

        _flydsl_result = flydsl_mha_batch_prefill(
            q,
            k,
            v,
            cu_seqlens_q,
            kv_indptr,
            kv_page_indices,
            max_seqlen_q,
            max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=causal,
            dropout_p=dropout_p,
            logits_soft_cap=logits_soft_cap,
            window_size=window_size,
            alibi_slopes=alibi_slopes,
            return_lse=return_lse,
            return_attn_probs=return_attn_probs,
            out=out,
            kv_last_page_lens=kv_last_page_lens,
            block_table=block_table,
            seqlen_k=seqlen_k,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            kv_block_descale=kv_block_descale,
            sink_ptr=sink_ptr,
            sink_size=sink_size,
        )
        if _flydsl_result is not None:
            return _flydsl_result
    out_padded, softmax_lse, S_dmask, _rng_state = _mha_batch_prefill_cpp(
        maybe_contiguous(q),
        k,
        v,
        cu_seqlens_q,
        kv_indptr,
        kv_page_indices,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p,
        softmax_scale,
        logits_soft_cap,
        False,
        causal,
        window_size[0],
        window_size[1],
        sink_size,
        return_lse,
        return_attn_probs and dropout_p > 0,
        alibi_slopes=alibi_slopes,
        out=out,
        kv_last_page_lens=kv_last_page_lens,
        block_table=block_table,
        seqlen_k=seqlen_k,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        kv_block_descale=kv_block_descale,
        sink_ptr=sink_ptr,
    )
    out = out_padded[..., :head_size_v_og]

    result = [out]
    if return_lse:
        result.append(softmax_lse)
    if return_attn_probs:
        result.append(S_dmask)

    return result[0] if len(result) == 1 else tuple(result)


def mha_paged_fwd_prefill(
    q,
    k,
    v,
    qo_indptr,
    kv_indptr,
    kv_page_indices,
    kv_last_page_lens,
    max_seqlen_q=None,
    max_seqlen_k=None,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    return_lse=False,
    out=None,
    sink=None,
):
    """Forward prefill against a PAGED K/V cache.

    ``k``/``v`` are the page pool -- ``[num_blocks, page_size, nheads_k, hdim]``, or
    ``[num_blocks, nheads_k, hdim]`` at page size 1. ``qo_indptr`` carries this batch's
    query token offsets; ``kv_indptr`` is a cumulative PAGE count (not tokens) into
    ``kv_page_indices``, and ``kv_last_page_lens`` gives each request's fill of its
    last page.

    Routes to the gfx1250 FlyDSL kernel when it can serve the configuration, and falls
    back to ``mha_batch_prefill_func`` (FlyDSL on gfx942/gfx950, selected ASM
    shapes on gfx950, CK on other supported GPUs) otherwise. Its signature
    carries options (kv_block_descale, logits_soft_cap, the vLLM 2-D block_table)
    that the gfx1250 path does not implement.
    """
    if _FLYDSL_AVAILABLE and (len(window_size) < 3 or window_size[2] == 0):
        from .flydsl.fmha_kernels import flydsl_flash_attn_paged_fwd

        _flydsl_result = flydsl_flash_attn_paged_fwd(
            q,
            k,
            v,
            qo_indptr,
            kv_indptr,
            kv_page_indices,
            kv_last_page_lens=kv_last_page_lens,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            return_lse=return_lse,
            out=out,
            sink=sink,
        )
        if _flydsl_result is not None:
            return _flydsl_result

    if max_seqlen_q is None or max_seqlen_k is None:
        raise ValueError(
            "max_seqlen_q/max_seqlen_k are required when the gfx1250 paged kernel "
            "declines the configuration"
        )
    return mha_batch_prefill_func(
        q,
        k,
        v,
        qo_indptr,
        kv_indptr,
        kv_page_indices,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        return_lse=return_lse,
        out=out,
        kv_last_page_lens=kv_last_page_lens,
        sink_size=int(window_size[2]) if len(window_size) > 2 else 0,
        sink_ptr=sink,
    )


def flash_attn_fp8_pertensor_func(
    q,
    k,
    v,
    q_descale,
    k_descale,
    v_descale,
    causal=False,
    window_size=(-1, -1, 0),  # -1 means infinite context window, 0 means no sink
    softmax_scale=None,
    sink_ptr=None,
):
    if (
        _dense_triton_compat()
        and sink_ptr is None
        and _supports_dense_flydsl(q, v)
        and q.dtype == torch.float8_e4m3fn
        and not (torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)))
    ):
        # The Triton v3 interface returns FP32. Store its accumulator directly
        # instead of rounding through the BF16 result used by ASM.
        out, _ = _dense_fp8_forward(
            q,
            k,
            v,
            q_descale,
            k_descale,
            v_descale,
            softmax_scale,
            causal,
            window_size[0],
            window_size[1],
            window_size[2] if len(window_size) == 3 else 0,
            sink_ptr,
            False,
            True,
        )
        return out
    if _dense_triton_compat() and sink_ptr is None:
        from .triton.attention.mha_v3 import (
            flash_attn_func as flash_attn_func_v3_triton,
        )

        return flash_attn_func_v3_triton(
            q=q,
            k=k,
            v=v,
            softmax_scale=softmax_scale,
            causal=causal,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            window_size=(window_size[0], window_size[1]),
        )
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** (-0.5)
    head_size_q_og = q.size(3)
    head_size_v_og = v.size(3)
    if head_size_q_og % 8 != 0:
        q = torch.nn.functional.pad(q, [0, 8 - head_size_q_og % 8])
        k = torch.nn.functional.pad(k, [0, 8 - head_size_q_og % 8])
    if head_size_v_og % 8 != 0:
        v = torch.nn.functional.pad(v, [0, 8 - head_size_v_og % 8])
    out_padded, _, _, _ = _flash_attn_forward(
        q,
        k,
        v,
        0.0,
        softmax_scale,
        causal=causal,
        window_size_left=int(window_size[0]),
        window_size_right=int(window_size[1]),
        sink_size=int(window_size[2]) if len(window_size) == 3 else 0,
        bias=None,
        alibi_slopes=None,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        return_lse=False,
        return_softmax=False,
        sink_ptr=sink_ptr,
    )
    out = out_padded[..., :head_size_v_og]
    return out


def flash_attn_varlen_fp8_pertensor_func(
    q,
    k,
    v,
    q_descale,
    k_descale,
    v_descale,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    min_seqlen_q=0,
    logits_soft_cap=0.0,
    causal=False,
    window_size=(-1, -1, 0),  # -1 means infinite context window
    softmax_scale=None,
    sink_ptr=None,
):
    if (_FMHA_ARCH == "gfx950" and _FLYDSL_AVAILABLE) or _use_gfx942_varlen_flydsl(
        q.dtype
    ):
        return flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            min_seqlen_q=min_seqlen_q,
            softmax_scale=softmax_scale,
            logits_soft_cap=logits_soft_cap,
            causal=causal,
            window_size=window_size,
            sink_ptr=sink_ptr,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
        )
    if _FMHA_ARCH == "gfx950":
        _check_triton_varlen_options(logits_soft_cap, window_size)
        if sink_ptr is not None:
            raise NotImplementedError("Triton FP8 varlen does not support sink_ptr")
    # The gfx1250 FP8 D192x128 ASM kernel is reached through
    # _flash_attn_varlen_forward, which takes it before CK; with CK disabled,
    # go there only for calls that kernel accepts (same gate, same arguments).
    use_fp8_varlen_asm = _IS_GFX1250_ASM_DEVICE and (
        _select_gfx1250_fmha_fwd_varlen_asm(
            q,
            k,
            v,
            None,
            causal=causal,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            window_size_left=int(window_size[0]),
            window_size_right=int(window_size[1]),
            sink_size=int(window_size[2]) if len(window_size) == 3 else 0,
            sink_ptr=sink_ptr,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            dropout_p=0.0,
            logits_soft_cap=logits_soft_cap,
            bias=None,
            alibi_slopes=None,
            block_table=None,
            cu_seqlens_q_padded=None,
            cu_seqlens_k_padded=None,
            return_softmax=False,
            dense_last_dim_later=True,  # _flash_attn_varlen_forward fixes it
        )
        == _GFX1250_VARLEN_ASM_FP8
    )
    if (
        (_FMHA_ARCH == "gfx950" or not ENABLE_CK)
        and sink_ptr is None
        and not use_fp8_varlen_asm
    ):
        from .triton.attention.mha_v3 import (
            flash_attn_varlen_func as flash_attn_varlen_func_v3_triton,
        )

        return flash_attn_varlen_func_v3_triton(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=causal,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            window_size=(window_size[0], window_size[1]),
        )
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** (-0.5)
    head_size_q_og = q.size(-1)
    head_size_v_og = v.size(-1)
    if head_size_q_og % 8 != 0:
        q = torch.nn.functional.pad(q, [0, 8 - head_size_q_og % 8])
        k = torch.nn.functional.pad(k, [0, 8 - head_size_q_og % 8])
    if head_size_v_og % 8 != 0:
        v = torch.nn.functional.pad(v, [0, 8 - head_size_v_og % 8])
    out_padded, _, _, _ = _flash_attn_varlen_forward(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        None,
        None,
        max_seqlen_q,
        max_seqlen_k,
        min_seqlen_q,
        0.0,
        softmax_scale,
        causal=causal,
        logits_soft_cap=logits_soft_cap,
        window_size_left=int(window_size[0]),
        window_size_right=int(window_size[1]),
        sink_size=int(window_size[2]) if len(window_size) == 3 else 0,
        bias=None,
        alibi_slopes=None,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        return_lse=False,
        return_softmax=False,
        sink_ptr=sink_ptr,
    )
    out = out_padded[..., :head_size_v_og]
    return out
