# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import enum as _enum
import functools as _functools
import math
import operator as _operator
import os as _os
import warnings as _warnings
from collections import namedtuple as _namedtuple
from dataclasses import dataclass as _dataclass
from dataclasses import field as _field
from numbers import Real as _Real
from typing import Any

import numpy as _np
import torch
import triton
import triton.language as tl

from aiter import dtypes
from aiter.ops.enum import Enum, MlaVersion, QuantType
from aiter.ops.triton.gluon.pa_decode_gluon import pa_decode_gluon
from aiter.utility.aiter_types import aiter_dtypes as _aiter_dtype_ids
from aiter.utility.dtypes import _aiter_dtype_id, _torch_to_aiter_dtype
from csrc.cpp_itfs.pa.pa import paged_attention_rocm as paged_attention_rocm_core
from csrc.cpp_itfs.pa.pa_ragged import (
    paged_attention_ragged as paged_attention_ragged_core,
)
from csrc.cpp_itfs.pa.pa_v1 import paged_attention_v1 as paged_attention_v1_core
from csrc.cpp_itfs.torch_utils import direct_register_custom_op

from ..jit.core import _atoi_flag, compile_ops, env_flag_atoi, is_experimental_enabled
from ..jit.utils.asm_guard import (
    is_gfx1250_a0,
    is_gfx1250_asm_supported,
    require_gfx1250_asm,
)
from ..jit.utils.chip_info import get_cu_num, get_gfx, get_gfx_runtime
from ..plugin import route as _route
from .opus.mla import (  # noqa: F401
    opus_mla_decode_flat_fwd,
    opus_mla_decode_flat_plan,
    opus_mla_decode_fwd,
    opus_mla_decode_mxfp8_fwd,
)

MD_NAME = "module_attention"
_PA_FWD_ASM_SUPPORTED_ARCHS = ("gfx942", "gfx950")


@_functools.cache
def pa_fwd_asm_supports_arch() -> bool:
    """Whether the paged-attention ASM backend supports the current GPU."""
    return get_gfx_runtime() in _PA_FWD_ASM_SUPPORTED_ARCHS


direct_register_custom_op(
    "pa_decode_gluon",
    pa_decode_gluon,
    ["output", "exp_sums", "max_logits", "temporary_output"],
)


def gen_pa_fwd_native_fake(
    # [num_seqs, num_heads, head_size]
    query: torch.Tensor,
    # [num_blocks, num_kv_heads, head_size/x, block_size, x]
    key_cache: torch.Tensor,
    # [num_blocks, num_kv_heads, head_size, block_size]
    value_cache: torch.Tensor,
    # [num_seqs, max_num_blocks_per_seq]
    block_tables: torch.Tensor,
    # [num_seqs]
    context_lens: torch.Tensor,
    k_dequant_scales: torch.Tensor,
    v_dequant_scales: torch.Tensor,
    max_seq_len: int,
    num_kv_heads: int,
    scale_s: float,
    scale_k: float,
    scale_v: float,
    block_size: int,
    quant_algo: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if out is not None:
        return out
    else:
        return torch.empty_like(query)


def gen_pa_fwd_asm(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables_stride0: int,
    max_qlen: int = 1,
    K_QScale: torch.Tensor | None = None,
    V_QScale: torch.Tensor | None = None,
    out_: torch.Tensor | None = None,
    qo_indptr: torch.Tensor | None = None,
    high_precision: (
        int | None
    ) = 1,  # [0, 1, 2] 2 is the highest precision, this is only for fp8 kvcache
    kernelName: str | None = None,
):
    if out_ is not None:
        return out_
    else:
        return torch.empty_like(Q)


@compile_ops("module_attention", gen_fake=gen_pa_fwd_native_fake)
def pa_fwd_naive(
    # [num_seqs, num_heads, head_size]
    query: torch.Tensor,
    # [num_blocks, num_kv_heads, head_size/x, block_size, x]
    key_cache: torch.Tensor,
    # [num_blocks, num_kv_heads, head_size, block_size]
    value_cache: torch.Tensor,
    # [num_seqs, max_num_blocks_per_seq]
    block_tables: torch.Tensor,
    # [num_seqs]
    context_lens: torch.Tensor,
    k_dequant_scales: torch.Tensor,
    v_dequant_scales: torch.Tensor,
    max_seq_len: int,
    num_kv_heads: int,
    scale_s: float,
    scale_k: float,
    scale_v: float,
    block_size: int,
    quant_algo: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor: ...


@compile_ops(
    "module_attention_asm", fc_name="pa_fwd", ffi_type="ctypes", gen_fake=gen_pa_fwd_asm
)
def _pa_fwd_asm(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables_stride0: int,
    max_qlen: int = 1,
    K_QScale: torch.Tensor | None = None,
    V_QScale: torch.Tensor | None = None,
    out_: torch.Tensor | None = None,
    qo_indptr: torch.Tensor | None = None,
    high_precision: int | None = 1,
    kernelName: str | None = None,
) -> None: ...


def _check_backend(op: str, backend: str | None, backends: tuple) -> None:
    """Reject a pin naming a backend this op does not have."""
    if backend is not None and backend not in backends:
        raise ValueError(
            f"{op}: backend must be one of {backends} or None, got {backend!r}"
        )


def _pa_fwd_native(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables_stride0: int,
    max_qlen: int,
    K_QScale: torch.Tensor | None,
    V_QScale: torch.Tensor | None,
    out_: torch.Tensor | None,
    qo_indptr: torch.Tensor | None,
    high_precision: int | None,
    kernelName: str | None,
) -> torch.Tensor:
    """The asm binding, with the output buffer settled. Not public."""
    output = out_ if out_ is not None else torch.empty_like(Q)
    _pa_fwd_asm(
        Q,
        K,
        V,
        block_tables,
        context_lens,
        block_tables_stride0,
        max_qlen,
        K_QScale,
        V_QScale,
        output,
        qo_indptr,
        high_precision,
        kernelName,
    )
    return output


# Routed here rather than on a public spelling, for the reason `rmsnorm` is:
# `pa_fwd` and `pa_fwd_asm` are two public names for one op and both arrive
# here, so this is where the op begins.
#
# What this signature leaves out is the point. `kernelName` picks one asm
# kernel and `backend` picks an implementation -- both name something AITER
# has and a provider does not, so a provider handed either would have to
# decline every call that passes one. They stay above this layer, where a
# caller passing one bypasses routing entirely and gets exactly the kernel it
# asked for. Nothing a provider cannot honour reaches the contract.
def _pa_fwd_contract_fake(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables_stride0: int,
    max_qlen: int = 1,
    K_QScale: torch.Tensor | None = None,
    V_QScale: torch.Tensor | None = None,
    qo_indptr: torch.Tensor | None = None,
    high_precision: int | None = 1,
) -> torch.Tensor:
    """The tensor the v2 contract returns, shaped but not filled.

    Allocating rather than handing back an argument is the whole reason v2
    carries no output buffer: see :func:`_pa_fwd_routed`.
    """
    return torch.empty_like(Q)


# v2 drops the ``out_=`` buffer v1 carried. The older version stays acceptable:
# the only change is removing an OPTIONAL output buffer, so a v1 provider handed
# a v2 call sees ``out_=None`` and allocates -- which is v2's semantics exactly.
# (`rmsnorm` v1 was left out of its own supersedes for the opposite reason: a v1
# kernel handed a v2 call writes the caller's INPUT.)
# `mutates_args=[]` here, unlike `pa_decode_bf16` above: dropping `out_` leaves
# this contract with no scratch at all -- every remaining argument is read, and
# the result is freshly allocated -- so the conservative default would buy an
# `auto_functionalized_v2` wrap for nothing.
@_route(
    op="pa_fwd",
    version=2,
    supersedes={1: "a later aiter release"},
    fake=_pa_fwd_contract_fake,
    mutates_args=[],
)
def _pa_fwd_contract(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables_stride0: int,
    max_qlen: int = 1,
    K_QScale: torch.Tensor | None = None,
    V_QScale: torch.Tensor | None = None,
    qo_indptr: torch.Tensor | None = None,
    high_precision: int | None = 1,
) -> torch.Tensor:
    """Paged attention forward over a block table -- the routed contract.

    Arguments and meanings are those of :func:`_pa_fwd_routed`, minus its
    output buffer.

    Returns a newly allocated tensor shaped like ``Q``. It writes through none
    of its arguments: a provider serving this contract must allocate its result
    too, and a caller that wants the result in a buffer it owns passes ``out_``,
    which does not route.
    """
    return _pa_fwd_native(
        Q,
        K,
        V,
        block_tables,
        context_lens,
        block_tables_stride0,
        max_qlen,
        K_QScale,
        V_QScale,
        None,
        qo_indptr,
        high_precision,
        None,
    )


def _pa_fwd_routed(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables_stride0: int,
    max_qlen: int = 1,
    K_QScale: torch.Tensor | None = None,
    V_QScale: torch.Tensor | None = None,
    out_: torch.Tensor | None = None,
    qo_indptr: torch.Tensor | None = None,
    high_precision: int | None = 1,
) -> torch.Tensor:
    """Paged attention forward over a block table.

    Args:
        Q: ``[sum_qlen, heads, head_dim]`` query.
        K, V: paged caches indexed through ``block_tables``.
        block_tables: ``[batch, max_blocks]`` page ids per sequence.
        context_lens: ``[batch]`` KV length per sequence.
        block_tables_stride0: row stride of ``block_tables``.
        max_qlen: longest query in the batch; 1 is plain decode.
        K_QScale, V_QScale: fp8 dequant scales, ``None`` for unquantized KV.
        out_: optional output buffer. Given, it is written and returned;
            otherwise one shaped like ``Q`` is allocated.
        qo_indptr: ``[batch+1]`` query offsets for a ragged batch.
        high_precision: 0, 1 or 2 for fp8 KV, 2 being the most precise.

    Returns the output tensor -- ``out_`` itself when one was passed.

    Passing ``out_`` bypasses routing. The reason is a schema one rather than
    a policy one: with a buffer this op RETURNS the tensor it was given, while
    the schema a custom op is registered under declares that its results do
    not alias its inputs. `opcheck` reports the contradiction, and under
    compile both ways of resolving it are wrong -- a fake that allocates
    leaves the caller's buffer UNWRITTEN while still returning the right
    value, with nothing to say so.

    The v2 contract (:func:`_pa_fwd_contract`) leaves the buffer out instead
    of picking a side. A provider serves the allocating form only; the
    buffered form runs AITER's own kernel, which is what naming the buffer
    asked for -- and what pins the result to a fixed address.
    """
    if out_ is None:
        return _pa_fwd_contract(
            Q,
            K,
            V,
            block_tables,
            context_lens,
            block_tables_stride0,
            max_qlen,
            K_QScale,
            V_QScale,
            qo_indptr,
            high_precision,
        )
    return _pa_fwd_native(
        Q,
        K,
        V,
        block_tables,
        context_lens,
        block_tables_stride0,
        max_qlen,
        K_QScale,
        V_QScale,
        out_,
        qo_indptr,
        high_precision,
        None,
    )


def pa_fwd(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables_stride0: int,
    max_qlen: int = 1,
    K_QScale: torch.Tensor | None = None,
    V_QScale: torch.Tensor | None = None,
    out_: torch.Tensor | None = None,
    qo_indptr: torch.Tensor | None = None,
    high_precision: int | None = 1,
    backend: str | None = None,
) -> torch.Tensor:
    """Paged attention forward -- the neutral name for this op.

    Arguments and output are those of the routed contract; see
    :func:`_pa_fwd_routed`. ``backend`` pins which implementation AITER runs
    and bypasses routing when given, so a deployment that wants the asm
    kernel specifically still gets it.
    """
    _check_backend("pa_fwd", backend, ("asm",))
    args = (
        Q,
        K,
        V,
        block_tables,
        context_lens,
        block_tables_stride0,
        max_qlen,
        K_QScale,
        V_QScale,
        out_,
        qo_indptr,
        high_precision,
    )
    if backend is None:
        return _pa_fwd_routed(*args)
    return _pa_fwd_native(*args, None)


def pa_fwd_asm(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables_stride0: int,
    max_qlen: int = 1,
    K_QScale: torch.Tensor | None = None,
    V_QScale: torch.Tensor | None = None,
    out_: torch.Tensor | None = None,
    qo_indptr: torch.Tensor | None = None,
    high_precision: (
        int | None
    ) = 1,  # [0, 1, 2] 2 is the highest precision, this is only for fp8 kvcache
    kernelName: str | None = None,
) -> torch.Tensor:
    """The historical spelling of :func:`pa_fwd`. Signature unchanged.

    This name predates the neutral one -- `pa_fwd` had no public spelling, so
    a caller wanting paged attention had to write the backend into the call.
    That makes the `_asm` here a historical artifact rather than a caller
    asking for the asm kernel, which is why an ordinary call routes: a
    provider serves callers of either name.

    ``kernelName`` is the exception, and the only one. It pins a specific asm
    kernel, which no provider has, so passing it bypasses routing and runs
    that kernel directly.
    """
    args = (
        Q,
        K,
        V,
        block_tables,
        context_lens,
        block_tables_stride0,
        max_qlen,
        K_QScale,
        V_QScale,
        out_,
        qo_indptr,
        high_precision,
    )
    if kernelName is None:
        return _pa_fwd_routed(*args)
    return _pa_fwd_native(*args, kernelName)


def _should_use_asm_kernel(
    num_seqs: int,
    num_heads: int,
    head_size: int,
    kv_cache_tensor_dtype: torch.dtype,
    high_precision: int,
) -> bool:
    # ASM kernel only supports head_size == 128; all other head sizes use HIP.
    if head_size != 128:
        return False

    # high_precision == 2 forces ASM for maximum precision (fp8 kvcache only)
    if high_precision == 2:
        return True

    # int8 kv cache always uses ASM
    if kv_cache_tensor_dtype == torch.int8:
        return True

    # Get GPU compute units (CUs)
    gpu = torch.cuda.current_device()
    device_properties = torch.cuda.get_device_properties(gpu)
    cu_num = device_properties.multi_processor_count
    # ASM kernel becomes relevant, once the total_heads is sufficiently large compared to CUs
    total_heads = num_seqs * num_heads
    return total_heads > 2 * cu_num


def paged_attention_common(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    exp_sums: torch.Tensor,
    max_logits: torch.Tensor,
    tmp_out: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables_stride0: int,
    scale: float,
    max_qlen: int = 1,
    max_seq_len: int = 1,
    K_QScale_hip: torch.Tensor | None = None,  # [num_seqs, num_heads]
    V_QScale_hip: torch.Tensor | None = None,
    K_QScale_asm: torch.Tensor | None = None,  # [num_blocks, num_kv_heads, block_size]
    V_QScale_asm: torch.Tensor | None = None,
    out_: torch.Tensor | None = None,
    qo_indptr: torch.Tensor | None = None,
    high_precision: (
        int | None
    ) = 1,  # [0, 1, 2] 2 is the highest precision, this is only for fp8 kvcache
    kernelName: str | None = None,
    kv_cache_dtype: str = "auto",
    kv_cache_tensor_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """
    Paged attention forward pass with automatic kernel selection.
    ASM is favored for int8 kv caches, for short ctx_len, or when the workload exceeds
    the heuristic thresholds for larger ctx_len values.
    PA is normally using per tensor quant and this is what has been tested, however,
    per head quant can be supported as well in principle, but not tested.
    """
    kv_cache_tensor_dtype = (
        kv_cache_tensor_dtype if kv_cache_tensor_dtype is not None else K.dtype
    )
    num_seqs, num_heads, head_size = Q.shape

    use_asm_kernel = _should_use_asm_kernel(
        num_seqs, num_heads, head_size, kv_cache_tensor_dtype, high_precision
    )

    if use_asm_kernel:
        output = pa_fwd_asm(
            Q,
            K,
            V,
            block_tables,
            context_lens,
            block_tables_stride0,
            max_qlen,
            K_QScale_asm,
            V_QScale_asm,
            out_,
            qo_indptr,
            high_precision,
            kernelName,
        )
        return output

    # Use ROCm paged attention kernel for smaller workloads / common path.
    output = out_ if out_ is not None else torch.empty_like(Q)

    paged_attention_rocm(
        out=output,
        exp_sums=exp_sums,
        max_logits=max_logits,
        tmp_out=tmp_out,
        query=Q,
        key_cache=K,
        value_cache=V,
        num_kv_heads=int(K.size(1)),
        scale=scale,
        block_tables=block_tables,
        context_lens=context_lens,
        block_size=int(K.size(3)),
        max_context_len=max_seq_len,
        alibi_slopes=None,
        kv_cache_dtype=kv_cache_dtype,
        k_scale=K_QScale_hip,
        v_scale=V_QScale_hip,
        fp8_out_scale=None,
        partition_size=256,
        mtp=1,
        q_scale=None,
    )
    return output


def gen_pa_ps_fwd_asm(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_page_indices: torch.Tensor,
    context_lens: torch.Tensor,
    softmax_scale: float,  # better have ?
    max_qlen: int = 1,
    K_QScale: torch.Tensor | None = None,
    V_QScale: torch.Tensor | None = None,
    out_: torch.Tensor | None = None,
    qo_indptr: torch.Tensor | None = None,
    # work_meta_data: Optional[torch.Tensor] = None,
    work_indptr: torch.Tensor | None = None,
    work_info: torch.Tensor | None = None,
    splitData: torch.Tensor | None = None,
    splitLse: torch.Tensor | None = None,
    high_precision: (
        int | None
    ) = 1,  # [0, 1, 2] 2 is the highest precision, this is only for fp8 kvcache
    kernelName: str | None = None,
    quant_type: Enum | None = QuantType.per_Token.value,
) -> torch.Tensor:
    if out_ is not None:
        return out_
    else:
        return torch.empty_like(Q)


@compile_ops(
    "module_attention_asm",
    fc_name="pa_ps_fwd",
    ffi_type="ctypes",
    gen_fake=gen_pa_ps_fwd_asm,
)
def _pa_ps_fwd_asm(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_page_indices: torch.Tensor,
    context_lens: torch.Tensor,
    softmax_scale: float,
    max_qlen: int = 1,
    K_QScale: torch.Tensor | None = None,
    V_QScale: torch.Tensor | None = None,
    out_: torch.Tensor | None = None,
    qo_indptr: torch.Tensor | None = None,
    work_indptr: torch.Tensor | None = None,
    work_info: torch.Tensor | None = None,
    splitData: torch.Tensor | None = None,
    splitLse: torch.Tensor | None = None,
    mask: int = 0,
    high_precision: int | None = 1,
    kernelName: str | None = None,
    quant_type: Enum | None = QuantType.per_Token.value,
) -> None: ...


def pa_ps_fwd_asm(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_page_indices: torch.Tensor,
    context_lens: torch.Tensor,
    softmax_scale: float,
    max_qlen: int = 1,
    K_QScale: torch.Tensor | None = None,
    V_QScale: torch.Tensor | None = None,
    out_: torch.Tensor | None = None,
    qo_indptr: torch.Tensor | None = None,
    work_indptr: torch.Tensor | None = None,
    work_info: torch.Tensor | None = None,
    splitData: torch.Tensor | None = None,
    splitLse: torch.Tensor | None = None,
    mask: int = 0,
    high_precision: (
        int | None
    ) = 1,  # [0, 1, 2] 2 is the highest precision, this is only for fp8 kvcache
    kernelName: str | None = None,
    quant_type: Enum | None = QuantType.per_Token.value,
) -> torch.Tensor:
    output = out_ if out_ is not None else torch.empty_like(Q)
    if K.dtype in (dtypes.bf16, dtypes.fp16):
        quant_type = QuantType.No.value
    _pa_ps_fwd_asm(
        Q,
        K,
        V,
        kv_indptr,
        kv_page_indices,
        context_lens,
        softmax_scale,
        max_qlen,
        K_QScale,
        V_QScale,
        output,
        qo_indptr,
        work_indptr,
        work_info,
        splitData,
        splitLse,
        mask,
        high_precision,
        kernelName,
        quant_type,
    )
    return output


# ---------------------------------------------------------------------------
# pa_decode_bf16_asm (gfx1250) -- persistent / split-KV paged-attention decode.
#
# kv_layout="default" (below) is the tq16 kernel on the tiled page-256 cache;
# kv_layout="head_major" (the section after pa_decode_bf16_asm) runs the
# head-major page-256 cache kernels with GPU / host persistent metadata,
# the sliding-window verify kernels and the fused RMSNorm * sigmoid(gate)
# epilogue. Both are reached through the same public functions.
#
# Wraps the SP3 kernel PA_DECODE_D64_1TG_4W_PS (head_dim=64, page_size=256,
# gqa=8).  FP8 Q **and** FP8 paged KV cache, bf16 output, **per-tensor** scalar
# dequant scales for Q/K/V (distinct from the per-token/per-block scale tensors
# used by pa_ps_fwd_asm).  GPT-OSS style attention sink (per-Q-head fp32 logits
# in the SCALED-logit domain, exp(sink); kernel divides by s_eff internally) is
# always read by the kernel.
#
# Memory-allocation policy: all GPU tensors are allocated on the Python side;
# the C++ entry point performs only pointer + stride bookkeeping and the kernel
# launch (no torch dependency).  The public wrapper `pa_decode_bf16_asm` below
# handles output/scale/sink allocation and folds the attention softmax scale
# into key_scale (matching the reference host file sched2/pa_ps.cpp).
# ---------------------------------------------------------------------------
@compile_ops(
    "module_pa_decode_bf16_asm",
    fc_name="pa_decode_bf16_asm",
    ffi_type="ctypes",
)
def _pa_decode_bf16_asm(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    kv_indices: torch.Tensor,
    context_lens: torch.Tensor,
    softmax_scale: float,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    out: torch.Tensor,
    qo_indptr: torch.Tensor | None,
    kv_indptr: torch.Tensor,
    work_indptr: torch.Tensor | None,
    work_info: torch.Tensor | None,
    split_o: torch.Tensor | None,
    split_lse: torch.Tensor | None,
    sink: torch.Tensor,
    gqa: int,
    mtp: int,
    kernelName: str | None,
) -> None: ...


def _pa_decode_bf16_native(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    kv_indices: torch.Tensor,
    context_lens: torch.Tensor,
    softmax_scale: float,
    kv_indptr: torch.Tensor,
    gqa: int = 8,
    mtp: int = 0,
    query_scale: torch.Tensor | None = None,
    key_scale: torch.Tensor | None = None,
    value_scale: torch.Tensor | None = None,
    qo_indptr: torch.Tensor | None = None,
    work_indptr: torch.Tensor | None = None,
    work_info: torch.Tensor | None = None,
    split_o: torch.Tensor | None = None,
    split_lse: torch.Tensor | None = None,
    sink: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    kernelName: str | None = None,
) -> torch.Tensor:
    """The asm binding with its buffers settled. Not public."""
    require_gfx1250_asm("pa_decode_bf16_asm")
    device = Q.device
    kv_head_num = K.shape[1]
    q_head_num = kv_head_num * gqa

    if out is None:
        out = torch.empty(Q.shape, dtype=torch.bfloat16, device=device)

    # query/key/value_scale are 1-element fp32 dequant scales, passed straight to
    # the kernel. softmax_scale is passed BY VALUE (kernarg 0x60); the kernel
    # applies it, so do NOT pre-fold it into key_scale.

    if sink is None:
        # The kernel is compiled sink-enabled (always reads + merges the sink
        # slot), so default to a FINITE large-negative buffer (numerical no-op:
        # exp2((sink-max)*scl) underflows to 0) rather than -inf, which can
        # produce inf/NaN in the in-kernel sink merge.
        sink = torch.full((q_head_num,), -1.0e30, dtype=torch.float32, device=device)
    else:
        assert sink.dtype == torch.float32, "sink must be in fp32 for pa ASM"

    _pa_decode_bf16_asm(
        Q,
        K,
        V,
        kv_indices,
        context_lens,
        softmax_scale,
        query_scale,
        key_scale,
        value_scale,
        out,
        qo_indptr,
        kv_indptr,
        work_indptr,
        work_info,
        split_o,
        split_lse,
        sink,
        gqa,
        mtp,
        kernelName,
    )
    return out


def _pa_decode_bf16_contract_fake(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    kv_indices: torch.Tensor,
    context_lens: torch.Tensor,
    softmax_scale: float,
    kv_indptr: torch.Tensor,
    gqa: int = 8,
    mtp: int = 0,
    query_scale: torch.Tensor | None = None,
    key_scale: torch.Tensor | None = None,
    value_scale: torch.Tensor | None = None,
    qo_indptr: torch.Tensor | None = None,
    work_indptr: torch.Tensor | None = None,
    work_info: torch.Tensor | None = None,
    split_o: torch.Tensor | None = None,
    split_lse: torch.Tensor | None = None,
    sink: torch.Tensor | None = None,
) -> torch.Tensor:
    """The tensor the v2 contract returns, shaped but not filled.

    Allocating rather than handing back an argument is the whole reason v2
    carries no output buffer: see :func:`_pa_decode_bf16_routed`.
    """
    return torch.empty(Q.shape, dtype=torch.bfloat16, device=Q.device)


# Routed below the pins, as `pa_fwd` is: `kernelName` names one asm kernel and
# `backend` one implementation, neither of which a provider has. Both stay
# above this layer, so the contract carries nothing a provider cannot honour.
#
# v2 drops the ``out=`` buffer v1 carried. The older version stays acceptable:
# the only change is removing an OPTIONAL output buffer, so a v1 provider handed
# a v2 call sees ``out=None`` and allocates -- which is v2's semantics exactly.
# (`rmsnorm` v1 was left out of its own supersedes for the opposite reason: a v1
# kernel handed a v2 call writes the caller's INPUT.)
# No `mutates_args=[]` here, unlike the other contracts this change touches.
# Dropping `out` removes the buffer this op RETURNED, but `split_o`, `split_lse`
# and `work_info` are still handed to the asm binding as split-KV scratch, and
# nothing in the tree establishes that the kernel leaves them alone. `route()`
# says the conservative default costs an `auto_functionalized_v2` wrap while a
# declared list that lies is undefined behaviour, so the wrap is the cheaper of
# the two until someone can state per buffer that it is read-only.
@_route(
    op="pa_decode_bf16",
    version=2,
    supersedes={1: "a later aiter release"},
    fake=_pa_decode_bf16_contract_fake,
)
def _pa_decode_bf16_contract(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    kv_indices: torch.Tensor,
    context_lens: torch.Tensor,
    softmax_scale: float,
    kv_indptr: torch.Tensor,
    gqa: int = 8,
    mtp: int = 0,
    query_scale: torch.Tensor | None = None,
    key_scale: torch.Tensor | None = None,
    value_scale: torch.Tensor | None = None,
    qo_indptr: torch.Tensor | None = None,
    work_indptr: torch.Tensor | None = None,
    work_info: torch.Tensor | None = None,
    split_o: torch.Tensor | None = None,
    split_lse: torch.Tensor | None = None,
    sink: torch.Tensor | None = None,
) -> torch.Tensor:
    """Paged-attention decode on fp8 KV, returning bf16 -- the routed contract.

    Arguments and meanings are those of :func:`_pa_decode_bf16_routed`, minus
    its output buffer.

    Returns a newly allocated bf16 tensor with ``Q``'s logical shape. It writes
    through none of its arguments: a provider serving this contract must
    allocate its result too, and a caller that wants the result in a buffer it
    owns passes ``out=``, which does not route.
    """
    return _pa_decode_bf16_native(
        Q,
        K,
        V,
        kv_indices,
        context_lens,
        softmax_scale,
        kv_indptr,
        gqa,
        mtp,
        query_scale,
        key_scale,
        value_scale,
        qo_indptr,
        work_indptr,
        work_info,
        split_o,
        split_lse,
        sink,
        None,
        None,
    )


def _pa_decode_bf16_routed(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    kv_indices: torch.Tensor,
    context_lens: torch.Tensor,
    softmax_scale: float,
    kv_indptr: torch.Tensor,
    gqa: int = 8,
    mtp: int = 0,
    query_scale: torch.Tensor | None = None,
    key_scale: torch.Tensor | None = None,
    value_scale: torch.Tensor | None = None,
    qo_indptr: torch.Tensor | None = None,
    work_indptr: torch.Tensor | None = None,
    work_info: torch.Tensor | None = None,
    split_o: torch.Tensor | None = None,
    split_lse: torch.Tensor | None = None,
    sink: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Paged-attention decode on fp8 KV, returning bf16.

    Contract details:
      * ``Q``/``K``/``V`` are FP8; ``out`` is bf16 with Q's logical shape.
      * ``query_scale``/``key_scale``/``value_scale`` are the per-tensor FP8
        dequant scales as 1-element fp32 tensors (None means 1.0); the
        attention ``softmax_scale`` (typically 1/sqrt(head_dim)) is passed BY
        VALUE and the kernel forms
        ``scl_log2e = query_scale * key_scale * softmax_scale * log2e``.
      * ``sink`` (optional) holds per-Q-head fp32 logits in the SCALED-logit
        domain (exp(sink), Triton/GPT-OSS convention), shape
        ``[kv_head_num * gqa]``. A finite large-negative buffer stands in when
        it is None, making the sink a numerical no-op.

    ``out`` is an optional caller-owned buffer: given, it is written and
    returned; otherwise one is allocated.

    Passing it bypasses routing. The reason is a schema one rather than a
    policy one: with a buffer this op RETURNS the tensor it was given, while
    the schema a custom op is registered under declares that its results do not
    alias its inputs. `opcheck` reports the contradiction, and under compile
    both ways of resolving it are wrong -- a fake that allocates leaves the
    caller's buffer UNWRITTEN while still returning the right value, with
    nothing to say so.

    The v2 contract (:func:`_pa_decode_bf16_contract`) leaves the buffer out
    instead of picking a side. A provider serves the allocating form only; the
    buffered form runs AITER's own kernel, which is what naming the buffer
    asked for.
    """
    if out is None:
        return _pa_decode_bf16_contract(
            Q,
            K,
            V,
            kv_indices,
            context_lens,
            softmax_scale,
            kv_indptr,
            gqa,
            mtp,
            query_scale,
            key_scale,
            value_scale,
            qo_indptr,
            work_indptr,
            work_info,
            split_o,
            split_lse,
            sink,
        )
    return _pa_decode_bf16_native(
        Q,
        K,
        V,
        kv_indices,
        context_lens,
        softmax_scale,
        kv_indptr,
        gqa,
        mtp,
        query_scale,
        key_scale,
        value_scale,
        qo_indptr,
        work_indptr,
        work_info,
        split_o,
        split_lse,
        sink,
        out,
        None,
    )


def pa_decode_bf16(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    kv_indices: torch.Tensor,
    context_lens: torch.Tensor,
    softmax_scale: float,
    kv_indptr: torch.Tensor | None,
    gqa: int = 8,
    mtp: int = 0,
    query_scale: torch.Tensor | float | None = None,
    key_scale: torch.Tensor | float | None = None,
    value_scale: torch.Tensor | float | None = None,
    qo_indptr: torch.Tensor | None = None,
    work_indptr: torch.Tensor | None = None,
    work_info: torch.Tensor | None = None,
    split_o: torch.Tensor | None = None,
    split_lse: torch.Tensor | None = None,
    sink: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    backend: str | None = None,
    *,
    kv_layout: str = "default",
    window_left: int = -1,
    gate: torch.Tensor | None = None,
    gate_eps: float = 1e-5,
    metadata: "PaDecodeBf16Metadata | None" = None,
) -> torch.Tensor:
    """Paged-attention fp8 decode -- the neutral name for this op.

    Arguments and output are those of the routed contract; see
    :func:`_pa_decode_bf16_routed`. ``backend`` pins the implementation and
    bypasses routing when given.

    The keyword-only parameters select the head_major kernels; any
    non-default value bypasses routing (the routed contract covers the
    default layout only):
      * ``kv_layout``: ``"default"`` (the tiled ``K[pages, Hkv, 4, 256, 16]``
        cache) or ``"head_major"`` (256-token pages, every KV head's 16 KiB
        contiguous in WMMA fragment order, V transposed; one ``kv_cache
        [pages, 2, Hkv, 16384]`` fp8 buffer per layer passed as the views
        ``K = kv_cache[:, 0]``, ``V = kv_cache[:, 1]``). head_major takes
        ``Q [B * q_len, Hkv * 8, 64]`` (or ``[B, q_len, Hkv, 8, 64]``) with
        ``q_len = mtp + 1``: ``mtp=0`` decode, ``mtp=7`` q_len-8 speculative
        verify (per-row causal mask). ``qo_indptr``/``work_*``/``split_*``
        must be None. With ``window_left >= 0`` (and ``mtp=7``, no
        ``metadata``) the sliding-window verify kernels run (``kv_indptr`` =
        the request starts in ``kv_indices`` in 256-token pages, or
        ``arange(B) * row_stride`` for a block table); otherwise ``kv_indptr``
        must be None and the persistent kernels run on ``metadata`` (built
        here on the host when None: a sync).
      * ``window_left``: -1 (full attention) or the window (head_major only):
        the persistent kernels (with ``metadata``, or ``mtp=0``) take -1 or
        2047, the sliding-window kernels (``mtp=7``, no ``metadata``) 0..2047.
      * ``gate``/``gate_eps``: head_major's fused epilogue
        ``out = bf16(o * rsqrt(mean(o^2) + gate_eps) * sigmoid(gate))`` per
        64-wide head row (``gate`` bf16 ``[B * q_len, Hkv * 8 * 64]`` with a
        contiguous last dimension and a 16-byte-multiple row stride below
        16 MiB); None: the plain attention output.
      * ``metadata``: see below.

    kv_layout="head_major" (gfx1250; byte layout: pa_decode_bf16_kv_offsets)::

        kv_cache = aiter.pa_decode_bf16_kv_cache(num_pages, Hkv, "cuda")
        aiter.pa_decode_bf16_write_kv(k, v, kv_cache, slot_mapping)
        K, V = kv_cache[:, 0], kv_cache[:, 1]
        # full-attention layers: persistent kernels, GPU metadata (once per step)
        m = aiter.get_pa_decode_bf16_metadata(None, 8, Hkv, max_batch=B)
        aiter.update_pa_decode_bf16_metadata_(m, context_lens)
        out = aiter.pa_decode_bf16(q, K, V, kv_indices, context_lens, 0.125, None,
                                   mtp=7, kv_layout="head_major", metadata=m,
                                   gate=g)
        # sliding-window verify layers: no metadata, kv_indptr in pages
        out = aiter.pa_decode_bf16(q, K, V, kv_indices, context_lens, 0.125,
                                   page_indptr, mtp=7, kv_layout="head_major",
                                   window_left=2047, gate=g)

    head_major specifics:
      * ``metadata``: :func:`get_pa_decode_bf16_metadata` for these lengths,
        q_len and Hkv (refreshed in place with
        :func:`update_pa_decode_bf16_metadata_`); it carries the work list,
        split buffers, merge counters, the chunk-unit kv_indptr (pass
        ``kv_indptr=None``) and the launch settings (``fuse_mode``,
        ``timeout_us``, ``check``, ``records``, ``use_q8``, ``use_h2``,
        ``cluster``: change them with ``dataclasses.replace``). Requests past
        the metadata's batch (CUDA-graph padding) get no work; padding
        requests must have length 0. A length in [1, q_len) is invalid: the
        host generator raises, the GPU generator drops that request (its rows
        are not written, the others are computed; status 6 in
        :func:`pa_decode_bf16_metadata_info`, and ``check=True`` /
        ``AITER_PA_DECODE_BF16_CHECK=1`` raise). A metadata built
        with ``window_left >= 0`` is valid only for launches with that window.
        With checks disabled, no allocation and no sync with ``metadata`` and
        ``out`` given and by-value scales (CUDA-graph safe). Check mode also
        validates the scheduled page-table entries before launching.
      * scales: ``query_scale``/``key_scale``/``value_scale`` as Python floats
        (graph-safe) or 1-element tensors (read on the host: a GPU tensor
        syncs); None = 1. ``softmax_scale`` by value. Logit = softmax_scale *
        query_scale * key_scale * (q . k); ``sink`` (fp32 ``[Hkv * 8]``) is in
        the same units.
      * sliding window (``window_left >= 0``, ``metadata=None``, ``mtp=7``):
        every request is computed (graph padding requests need length 0 or a
        valid page table); the kernel follows the batch
        (:func:`pa_decode_bf16_swa_kernel`); ``pa_decode_bf16_asm(...,
        kernelName=<its knl_name>)`` pins one (bitwise the same output).
    """
    _check_backend("pa_decode_bf16", backend, ("asm",))
    if _pa_decode_bf16_head_major_layout(
        kv_layout, window_left, gate, gate_eps, metadata
    ):
        return _pa_decode_bf16_head_major(
            Q, K, V, kv_indices, context_lens, softmax_scale, kv_indptr, gqa, mtp,
            query_scale, key_scale, value_scale, qo_indptr, work_indptr, work_info,
            split_o, split_lse, sink, out, None, window_left, gate, gate_eps,
            metadata,
        )  # fmt: skip
    if backend is None:
        return _pa_decode_bf16_routed(
            Q,
            K,
            V,
            kv_indices,
            context_lens,
            softmax_scale,
            kv_indptr,
            gqa,
            mtp,
            query_scale,
            key_scale,
            value_scale,
            qo_indptr,
            work_indptr,
            work_info,
            split_o,
            split_lse,
            sink,
            out,
        )
    return _pa_decode_bf16_native(
        Q,
        K,
        V,
        kv_indices,
        context_lens,
        softmax_scale,
        kv_indptr,
        gqa,
        mtp,
        query_scale,
        key_scale,
        value_scale,
        qo_indptr,
        work_indptr,
        work_info,
        split_o,
        split_lse,
        sink,
        out,
        None,
    )


def pa_decode_bf16_asm(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    kv_indices: torch.Tensor,
    context_lens: torch.Tensor,
    softmax_scale: float,
    kv_indptr: torch.Tensor | None,
    gqa: int = 8,
    mtp: int = 0,
    query_scale: torch.Tensor | float | None = None,
    key_scale: torch.Tensor | float | None = None,
    value_scale: torch.Tensor | float | None = None,
    qo_indptr: torch.Tensor | None = None,
    work_indptr: torch.Tensor | None = None,
    work_info: torch.Tensor | None = None,
    split_o: torch.Tensor | None = None,
    split_lse: torch.Tensor | None = None,
    sink: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    kernelName: str | None = None,
    *,
    kv_layout: str = "default",
    window_left: int = -1,
    gate: torch.Tensor | None = None,
    gate_eps: float = 1e-5,
    metadata: "PaDecodeBf16Metadata | None" = None,
) -> torch.Tensor:
    """The historical spelling of :func:`pa_decode_bf16`. Signature unchanged
    up to ``kernelName``; the keyword-only parameters are those of
    :func:`pa_decode_bf16` and bypass routing when not default.

    An ordinary call routes: the ``_asm`` is a historical artifact of there
    having been no neutral spelling, not a caller asking for that backend.
    ``kernelName`` is the exception -- it pins one asm kernel, which no
    provider has, so passing it bypasses routing. With kv_layout="head_major"
    it pins a sliding-window kernel by its csv knl_name (see
    :func:`pa_decode_bf16_swa_kernel`).
    """
    if _pa_decode_bf16_head_major_layout(
        kv_layout, window_left, gate, gate_eps, metadata
    ):
        return _pa_decode_bf16_head_major(
            Q, K, V, kv_indices, context_lens, softmax_scale, kv_indptr, gqa, mtp,
            query_scale, key_scale, value_scale, qo_indptr, work_indptr, work_info,
            split_o, split_lse, sink, out, kernelName, window_left, gate, gate_eps,
            metadata,
        )  # fmt: skip
    if kernelName is None:
        return _pa_decode_bf16_routed(
            Q,
            K,
            V,
            kv_indices,
            context_lens,
            softmax_scale,
            kv_indptr,
            gqa,
            mtp,
            query_scale,
            key_scale,
            value_scale,
            qo_indptr,
            work_indptr,
            work_info,
            split_o,
            split_lse,
            sink,
            out,
        )
    return _pa_decode_bf16_native(
        Q,
        K,
        V,
        kv_indices,
        context_lens,
        softmax_scale,
        kv_indptr,
        gqa,
        mtp,
        query_scale,
        key_scale,
        value_scale,
        qo_indptr,
        work_indptr,
        work_info,
        split_o,
        split_lse,
        sink,
        out,
        kernelName,
    )


# ---------------------------------------------------------------------------
# pa_decode_bf16, kv_layout="head_major" (gfx1250): decode (mtp=0, q_len 1) and
# speculative verify (mtp=7, q_len 8) on a page-256 KV cache with contiguous KV heads,
# optionally fusing out = head_RMSNorm(o) * sigmoid(gate) into the output stores.
# Kernels: csv rows with head_major 1, selected by variant.
#   * Full attention: persistent kernels (main / q8 / h2) on metadata that gives each
#     workgroup a list of work items (one request, all KV heads, a range of 64-token
#     chunks); split requests are merged in the same launch. Metadata is built on the
#     GPU (graph-capturable, once per step) or on the host (reference; the only one
#     for the Hkv 2 pair-aware schedule). Cluster launch of 16 workgroups unless the
#     stream is CU-masked or AITER_PA_DECODE_BF16_CLUSTER=0.
#   * Sliding-window verify (window_left >= 0, no metadata): swa_plain / swa_rs / swa_rv / swa_q4.
# Wait mode assumes every workgroup is resident; if other streams hold CUs a merger
# gives up after `timeout_us` and the group's completion merges instead (counted in
# the status words; check=True / AITER_PA_DECODE_BF16_CHECK=1 warns).
# ---------------------------------------------------------------------------
_PA_HM_GQA = 8
_PA_HM_HEAD_DIM = 64
_PA_HM_CHUNK = 64  # work items split at 64-token chunks (4 per 256-token page)
_PA_HM_ITEM_PAGES = 12.0  # chunks charged per extra item of a worker (decode)
_PA_HM_ITEM_PAGES_VERIFY = 16.0  # same, verify (q_len 8)
_PA_HM_H2_STALL = 8.0  # h2: lockstep stall per extra item of a worker pair
_PA_HM_H2_SLOTS = 5  # h2: LDS ring slots of each half
# Cluster launch size (grid padded with empty workers); 0 via env or cluster=0: plain launches.
_PA_HM_CLUSTER = 16
_PA_HM_COUNTER_BYTES = 64  # per reduce group (<= one per request)
# Wait-mode poll limit per merger (a normal wait is < 20 us). After it the merger leaves its
# share to the group's completion: correct output, slower launch.
_PA_HM_TIMEOUT_US = 2000
_PA_HM_STATUS_WORDS = 4  # timed-out mergers, 3 fallback-merge counters
_PA_HM_MODES = {"last": 0, "wait": 1, "off": 2}
_PA_HM_MODE_NAMES = {v: k for k, v in _PA_HM_MODES.items()}
# check=None reads this once at import (the eager launch path does no per-call environment lookups)
_PA_HM_CHECK_ENV = _os.environ.get("AITER_PA_DECODE_BF16_CHECK", "0") not in ("", "0")
# window_left of the persistent kernels and their metadata (full attention or the model's 2048-token window)
_PA_HM_PERSISTENT_WINDOWS = (-1, 2047)
# GPU metadata info words (pa_decode_bf16_ps_meta.h): status values and the dropped-request words
_PA_HM_META_STATUS = {
    0: "ok",
    1: "invalid arguments or overlong request (empty schedule)",
    2: "no feasible cap (empty schedule)",
    4: "work-item capacity exceeded (empty schedule)",
    6: "requests dropped (length in [1, q_len) or more pages than row_stride; their rows are "
    "not written, the other requests are computed)",
}
_PA_HM_INFO_DROPPED = 18  # dropped requests; [19]: the first dropped request (-1: none)
# KV cache [pages, 2, kv_heads, 16384]: one KV head's K (or V) block of a page
_PA_HM_PAGE = 256
_PA_HM_HEAD_BYTES = _PA_HM_PAGE * _PA_HM_HEAD_DIM
_PA_HM_Q8_SLOTS = 6  # q8 ring slots (the validated value)
_PA_HM_RECORD_DWORDS = 16  # q8 first-item record per grid worker (kernarg 0x78)
_PA_HM_INFO_WORDS = 32  # info words at the end of the metadata buffer
_PA_HM_GPU_MAX = 1024  # GPU metadata: at most 1024 requests and 1024 grid workers
_PA_HM_EPS = 1e-5  # the fused epilogue's default eps
_PA_HM_COUNTERS: dict = {}
_PA_HM_CUS: dict = {}


@compile_ops(
    "module_pa_decode_bf16_asm",
    fc_name="pa_decode_bf16_hm_metadata",
    ffi_type="ctypes",
)
def _pa_decode_bf16_hm_metadata(
    dst: torch.Tensor,
    context_lens: torch.Tensor,
    staging: torch.Tensor,
    info: torch.Tensor,
    q_len: int,
    window_left: int,
    workers: int,
    max_batch: int,
    grid_workers: int,
    item_pages: float,
    stall_pages: float,
    kv_heads: int,
) -> int: ...


@compile_ops(
    "module_pa_decode_bf16_asm",
    fc_name="pa_decode_bf16_hm_metadata_gpu",
    ffi_type="ctypes",
)
def _pa_decode_bf16_hm_metadata_gpu(
    dst: torch.Tensor,
    context_lens: torch.Tensor,
    num_requests: torch.Tensor | None,
    q_len: int,
    window_left: int,
    workers: int,
    pad: int,
    max_batch: int,
    grid_workers: int,
    item_pages: float,
    row_stride: int,
) -> int: ...


@compile_ops(
    "module_pa_decode_bf16_asm",
    fc_name="pa_decode_bf16_hm_asm",
    ffi_type="ctypes",
)
def _pa_decode_bf16_hm_asm(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    context_lens: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    work_indptr: torch.Tensor,
    work_info: torch.Tensor,
    split_o: torch.Tensor,
    split_lse: torch.Tensor,
    reduce_indptr: torch.Tensor,
    reduce_partial_map: torch.Tensor,
    request_table: torch.Tensor,
    counters: torch.Tensor,
    records: torch.Tensor | None,
    out: torch.Tensor,
    sinks: torch.Tensor | None,
    status: torch.Tensor | None,
    gate: torch.Tensor | None,
    q_len: int,
    kv_heads: int,
    window_left: int,
    ring_slots: int,
    q8_slots: int,
    pipe: int,
    fuse_mode: int,
    use_q8: int,
    timeout_us: int,
    use_h2: int,
    h2_slots: int,
    cluster: int,
    softmax_scale: float,
    q_scale: float,
    k_scale: float,
    v_scale: float,
    eps: float,
) -> int: ...


@compile_ops(
    "module_pa_decode_bf16_asm",
    fc_name="pa_decode_bf16_hm_swa_asm",
    ffi_type="ctypes",
)
def _pa_decode_bf16_hm_swa_asm(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    context_lens: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    out: torch.Tensor,
    gate: torch.Tensor | None,
    q_len: int,
    kv_heads: int,
    window_left: int,
    object: int,
    softmax_scale: float,
    q_scale: float,
    k_scale: float,
    v_scale: float,
    eps: float,
) -> int: ...


@compile_ops(
    "module_pa_decode_bf16_asm",
    fc_name="pa_decode_bf16_hm_swa_object",
    ffi_type="ctypes",
)
def _pa_decode_bf16_hm_swa_object(batch: int, kv_heads: int, num_cu: int) -> int: ...


def pa_decode_bf16_counters(
    device: torch.device | int | None = None, batch: int = 1, reset: bool = False
) -> torch.Tensor:
    """Shared fused-reduce counter workspace of a device (64 B per request), zeroed once.

    Every persistent head_major launch leaves its counters zero (also when mergers time out), so
    launches that run one after another (also inside CUDA graphs) reuse the buffer. Launches that may
    run concurrently (other streams) need their own buffer (get_pa_decode_bf16_metadata(...,
    counters=...)). reset=True zeroes it again (e.g. after a launch was aborted). The buffer grows on
    demand; metadata built earlier keeps its own reference.
    """
    if device is None or isinstance(device, int):
        device = torch.device(
            "cuda", torch.cuda.current_device() if device is None else device
        )
    index = device.index if device.index is not None else torch.cuda.current_device()
    need = max(batch, 1) * _PA_HM_COUNTER_BYTES // 4
    buf = _PA_HM_COUNTERS.get(index)
    if buf is None or buf.numel() < need:
        if torch.cuda.is_current_stream_capturing():
            # a capture-time allocation is zeroed only on replay and may reuse graph-private memory
            raise RuntimeError(
                "pa_decode_bf16_counters: the shared counter buffer cannot be created or grown "
                "during CUDA graph capture; build the metadata (get_pa_decode_bf16_metadata) "
                "before capturing"
            )
        buf = torch.zeros(
            max(need, 4096), dtype=torch.int32, device=torch.device("cuda", index)
        )
        _PA_HM_COUNTERS[index] = buf
    elif reset:
        buf.zero_()
    return buf


@_dataclass
class PaDecodeBf16Metadata:
    """Persistent schedule of :func:`pa_decode_bf16` with kv_layout="head_major": metadata, split
    buffers, counters and launch settings.

    Built by get_pa_decode_bf16_metadata for up to max_batch requests and max_workers workers;
    update_pa_decode_bf16_metadata_ rewrites it in place (same device tensors and launch
    configuration, so captured CUDA graphs stay valid).

    generator: "gpu" (tables computed on the device, no host work; num_items / split_rows / groups /
        max_pieces / balanced / pages / batch are then unknown on the host, see
        pa_decode_bf16_metadata_info) or "host" (reference C++ generator, pinned staging buffer and
        one async copy; the only one for the pair-aware Hkv 2 fill).
    Device tensors (int32 unless noted; views of one buffer, each 64-byte aligned):
        work_indptr [grid_workers + 1] (num_workers workers, then empty padding workers),
        work_info [max_batch + grid_workers, 8] (aiter PaWorkInfo), reduce_indptr [max_batch + 1],
        reduce_final_map [max_batch, 2], reduce_partial_map [max_batch + grid_workers],
        request_table [max_batch, 4] ({group, pieces, reduce_indptr[group], mergers}),
        records [grid_workers, 16] (q8 first-item records; None: same output, ~0.5 % slower),
        kv_indptr [max_batch + 1] (64-token chunks: 4 x cumsum(ceil(len / 256)), or 4 b row_stride
        in block-table mode), info [32] (status, split rows, items, groups, ...);
        counters (shared, zero between launches), split_o fp16 [rows, kv_heads * 8, 64],
        split_lse fp32 [rows, kv_heads * 8].
    window_left: -1: items cover whole contexts (valid for any launch window); 2047: only the
        visible pages (valid only for launches with that window).
    Schedule: num_workers (auto_workers: re-picked by host updates, <= max_workers), pipe (-1:
        pipelined verify loop when the grid is <= CUs), ring_slots, use_q8, use_h2 (stall_pages:
        its pair-aware charge, h2_slots: its ring), q8_slots, cluster (0 = plain launch),
        row_stride (GPU block-table mode, 0: flattened kv_indices).
    Launch settings (change with dataclasses.replace):
        fuse_mode: "wait" (needs a merger in every group; GPU schedules always allow it; falls back
            to "last" when the workers cannot all be resident), "last", or "off" (timing only).
        timeout_us: wait-mode poll limit per merger (default 2000); after it the group's completion
            merges the whole group (correct, slower; counted in `status`).
        check: None = env AITER_PA_DECODE_BF16_CHECK (read at import); True: check table bounds and
            physical page IDs for the scheduled chunks before launching, sync after the launch,
            raise if the GPU generator's last update dropped requests or failed
            (info[0] != 0, see pa_decode_bf16_metadata_info), warn about timed-out mergers and
            non-zero counters (then zeroed); not CUDA-graph safe.
    status: int32 [4] status words of this metadata's launches (see pa_decode_bf16_status).
    last_launch: {"mode", "q8", "h2", "cluster", "epilogue"} of the latest launch.
    """

    work_indptr: torch.Tensor
    work_info: torch.Tensor
    reduce_indptr: torch.Tensor
    reduce_final_map: torch.Tensor
    reduce_partial_map: torch.Tensor
    request_table: torch.Tensor
    counters: torch.Tensor
    split_o: torch.Tensor
    split_lse: torch.Tensor
    q_len: int
    kv_heads: int
    num_workers: int
    pipe: int
    ring_slots: int
    use_q8: bool
    fuse_mode: str
    item_pages: float
    num_items: int
    split_rows: int
    groups: int
    max_pieces: int
    balanced: bool
    status: torch.Tensor | None = None
    use_h2: bool = False
    stall_pages: float = 0.0
    h2_slots: int = _PA_HM_H2_SLOTS
    cluster: int = 0
    last_launch: dict | None = None
    window_left: int = -1
    pages: int = 0
    batch: int = 0
    max_batch: int = 0
    max_workers: int = 0
    auto_workers: bool = False
    kv_indptr: torch.Tensor | None = None
    records: torch.Tensor | None = None
    info: torch.Tensor | None = None
    q8_slots: int = 0
    generator: str = "host"
    row_stride: int = 0
    timeout_us: int = _PA_HM_TIMEOUT_US
    check: bool | None = None
    _wait_ok: bool = _field(default=False, repr=False)
    _buffer: torch.Tensor | None = _field(default=None, repr=False)
    _staging: torch.Tensor | None = _field(default=None, repr=False)
    _info: torch.Tensor | None = _field(default=None, repr=False)
    _pad: int = _field(default=1, repr=False)  # build-time grid padding (GPU generator)


def _pa_hm_cus(device: torch.device) -> int:
    index = device.index if device.index is not None else torch.cuda.current_device()
    cus = _PA_HM_CUS.get(index)
    if cus is None:
        cus = torch.cuda.get_device_properties(index).multi_processor_count
        _PA_HM_CUS[index] = cus
    return cus


def _pa_hm_lens(context_lens) -> torch.Tensor:
    """context_lens as a contiguous int32 CPU tensor (a GPU tensor is copied: a device sync)."""
    return torch.as_tensor(context_lens, dtype=torch.int32, device="cpu").contiguous()


def _pa_hm_pages(lens: torch.Tensor, q_len: int, window_left: int):
    """64-token KV chunks the work items cover per request (int64 numpy array): chunks first ..
    ceil(len / 64) - 1, first = max(0, len - q_len - window_left) // 64 (the first chunk of row 0's
    window, the earliest of the query rows) or 0 without a window."""
    n = lens.numpy().astype(_np.int64)
    pages = (n + _PA_HM_CHUNK - 1) // _PA_HM_CHUNK
    if window_left >= 0:
        pages -= _np.maximum(n - q_len - window_left, 0) // _PA_HM_CHUNK
    return pages


def _pa_hm_layout(max_batch: int, grid_workers: int) -> dict:
    """int32 offsets of the metadata buffer (asm_pa_decode_bf16.cu meta_layout: every array 64-byte aligned)."""

    def up(x):
        return -(-x // 16) * 16

    cap = max_batch + grid_workers
    sizes = (
        ("work_indptr", grid_workers + 1),
        ("work_info", 8 * cap),
        ("reduce_indptr", max_batch + 1),
        ("reduce_final_map", 2 * max_batch),
        ("reduce_partial_map", cap),
        ("request_table", 4 * max_batch),
        ("records", _PA_HM_RECORD_DWORDS * grid_workers),
        ("kv_indptr", max_batch + 1),
        ("info", _PA_HM_INFO_WORDS),
    )
    out, at = {}, 0
    for name, n in sizes:
        out[name] = (at, n)
        at = up(at + n) if name != "info" else at + n
    out["total"] = at
    return out


def _pa_hm_schedule(
    pages: int,
    batch: int,
    q_len: int,
    kv_heads: int,
    cus: int,
    window_left: int = -1,
) -> dict:
    """Default schedule for `pages` KV chunks (those the items cover) of `batch` requests
    (see pa_decode_bf16_schedule)."""
    ppc, short = pages / cus, pages < 128 * batch
    half = max(1, cus // 2)
    q8 = h2 = True
    pipe = -1 if kv_heads == 4 else 0
    if kv_heads == 4:
        workers = cus if ppc >= 8 else half
        q8 = q_len == 8 and not (short or ppc < 24)
    elif q_len == 8 and (short or ppc < 64):
        workers = half if ppc < 2 else cus if ppc < 8 else 2 * cus
        h2, pipe = False, -1
    else:
        workers = 2 * cus if ppc >= 32 else cus if ppc >= 2 else half
    h2 = h2 and kv_heads == 2 and q_len == 8 and (workers + 1) // 2 <= cus
    return {
        "num_workers": workers,
        "pipe": pipe,
        "ring_slots": 5 if kv_heads == 4 else 4,
        "item_pages": (_PA_HM_ITEM_PAGES_VERIFY if q_len > 1 else _PA_HM_ITEM_PAGES),
        "stall_pages": _PA_HM_H2_STALL if h2 else 0.0,
        "use_q8": q8 and kv_heads == 4 and q_len == 8,
        "use_h2": h2,
    }


def _pa_hm_max_workers(
    q_len: int, kv_heads: int, cus: int, window_left: int = -1
) -> int:
    """Largest default worker count over all lengths."""
    return 2 * cus if kv_heads == 2 else cus


def pa_decode_bf16_schedule(
    context_lens,
    q_len: int,
    kv_heads: int,
    num_cu: int | None = None,
    window_left: int = -1,
) -> dict:
    """Default persistent head_major schedule over the 64-token KV chunks ("pages" below) the work
    items cover (whole contexts, or with window_left >= 0 only the window chunks). ppc = pages per
    CU, short = fewer than 128 pages per request (every window-2047 layer). Hkv 4: CUs workers (CUs /
    2 under 8 pages per CU), pipelined verify loop, 5 ring slots; verify on the q8 object unless short
    or ppc < 24 (then the main object's Q4P loop). Hkv 2: pipe 0, 4 slots; verify on the h2 object
    with 2x CUs workers unless short or ppc < 64, else the main object (pipe auto) with CUs / 2 (ppc <
    2), CUs (ppc < 8) or 2x CUs workers; decode 2x CUs workers from 32 pages per CU, CUs / 2 under 2,
    else CUs. Metadata charge per extra item of a worker: 16 pages for verify, 12 for decode;
    h2 adds the pair-aware stall charge of 8 pages. context_lens None: long contexts (the GPU
    generator's default)."""
    cus = num_cu or _pa_hm_cus(torch.device("cuda", torch.cuda.current_device()))
    if context_lens is None:
        return _pa_hm_schedule(1 << 30, 1, q_len, kv_heads, cus, window_left)
    lens = _pa_hm_lens(context_lens)
    pages = _pa_hm_pages(lens, q_len, window_left)
    return _pa_hm_schedule(
        int(pages.sum()), lens.numel(), q_len, kv_heads, cus, window_left
    )


def _pa_hm_fill(meta: PaDecodeBf16Metadata, lens: torch.Tensor, workers: int) -> None:
    """Host generator: the metadata of `lens` (int32 CPU) into meta's pinned staging buffer (after its
    previous copy finished), copied to meta's device buffer (one async copy on the current stream);
    updates the host fields."""
    _pa_decode_bf16_hm_metadata(
        meta._buffer,
        lens,
        meta._staging,
        meta._info,
        meta.q_len,
        meta.window_left,
        workers,
        meta.max_batch,
        meta.work_indptr.numel() - 1,
        meta.item_pages,
        meta.stall_pages,
        meta.kv_heads,
    )
    items, split_rows, groups, _, max_pieces, mergers, _, balanced, pages = (
        meta._info.tolist()
    )
    waves = 2 if meta.use_h2 else 8 if meta.use_q8 else meta.q_len * meta.kv_heads // 2
    fuse = "wait" if mergers and max_pieces * waves <= 65535 else "last"
    if meta.fuse_mode == "wait" and fuse != "wait":
        # not expected with the built-in generators (contiguous fills always have a merger)
        raise RuntimeError(
            "pa_decode_bf16 metadata: these lengths need last-arrival mode, the metadata was built "
            "for wait mode (launches captured with it would be wrong); build a new metadata"
        )
    meta.fuse_mode = meta.fuse_mode or fuse
    meta._wait_ok = fuse == "wait"
    meta.num_workers, meta.batch, meta.pages = workers, lens.numel(), pages
    meta.num_items, meta.split_rows, meta.groups = items, split_rows, groups
    meta.max_pieces, meta.balanced = max_pieces, bool(balanced)


def _pa_hm_fill_gpu(
    meta: PaDecodeBf16Metadata, lens: torch.Tensor, num_requests
) -> None:
    """GPU generator: one workgroup on the current stream reads `lens` (int32 on meta's device) and
    writes the tables (graph-capturable, no host sync)."""
    if num_requests is not None:
        num_requests = torch.as_tensor(
            num_requests, dtype=torch.int32, device=meta._buffer.device
        )
    _pa_decode_bf16_hm_metadata_gpu(
        meta._buffer,
        lens,
        num_requests,
        meta.q_len,
        meta.window_left,
        meta.num_workers,
        meta._pad,  # the allocated grid's padding, not the (replaceable) launch cluster
        meta.max_batch,
        meta.work_indptr.numel() - 1,
        meta.item_pages,
        meta.row_stride,
    )
    meta.batch = lens.numel()


def _pa_hm_gpu_lens(context_lens, device) -> torch.Tensor:
    if isinstance(context_lens, torch.Tensor) and context_lens.is_cuda:
        if context_lens.dtype != torch.int32 or not context_lens.is_contiguous():
            raise ValueError(
                "pa_decode_bf16 metadata: the GPU generator needs a contiguous int32 context_lens"
            )
        return context_lens
    return torch.as_tensor(context_lens, dtype=torch.int32).to(device).contiguous()


def get_pa_decode_bf16_metadata(
    context_lens,
    q_len: int,
    kv_heads: int,
    num_workers: int | None = None,
    item_pages: float | None = None,
    pipe: int | None = None,
    ring_slots: int | None = None,
    device: torch.device | None = None,
    counters: torch.Tensor | None = None,
    use_h2: bool | None = None,
    stall_pages: float | None = None,
    cluster: int | None = None,
    window_left: int = -1,
    max_batch: int | None = None,
    max_workers: int | None = None,
    use_q8: bool | None = None,
    generator: str | None = None,
    row_stride: int = 0,
    num_requests: torch.Tensor | None = None,
) -> PaDecodeBf16Metadata:
    """Persistent schedule for :func:`pa_decode_bf16` with kv_layout="head_major" (``metadata=``).

    context_lens: [batch] KV lengths incl. the q_len new tokens (>= q_len): a list, a CPU int tensor
                  or a GPU tensor. None (GPU generator only): no lengths yet (an empty schedule;
                  max_batch required), the schedule of long contexts. CUDA-graph padding requests
                  must have length 0 (GPU generator: the first length <= 0 ends the batch). A length
                  in [1, q_len) is invalid: the host generator raises; the GPU generator drops that
                  request (no work, its output rows are not written; status 6, see
                  pa_decode_bf16_metadata_info) and computes the others.
    q_len       : 1 (decode, mtp=0) or 8 (speculative verify, mtp=7).
    kv_heads    : 2 or 4 (KV heads of the layer, K.shape[1]).
    generator   : "gpu" (default when it applies): the tables are computed on the device by a
                  one-workgroup kernel (update_pa_decode_bf16_metadata_ with a device context_lens:
                  no host work, no sync, capturable in a CUDA graph; ~10 us per step for all
                  layers of the step). The worker count, objects and fuse mode ("wait") are fixed
                  at build time (from these lengths, or long contexts for None). It applies when
                  max_batch and the grid are <= 1024 (generator None falls back to "host" beyond
                  that, or for stall_pages > 0 / a non-integral item_pages); Hkv 2 verify runs the h2 object on the plain
                  balanced fill (stall_pages 0: ~1 % slower than the host's pair-aware fill, ~7 %
                  faster than the main object). "host": the reference C++ generator (pinned staging
                  buffer + one async copy per update; a GPU context_lens is copied to the host: a
                  sync), every schedule. Both write the same tables bit for bit where both apply.
    window_left : -1 (default): items cover whole contexts (the metadata is valid for launches with
                  any window). 2047 (the only window of the persistent kernels): items cover only the
                  pages the query rows can see (from the first page of row 0's window); the default
                  schedule counts those pages, and the metadata is valid only for launches with the
                  same window_left (the launch checks it). Other values raise.
                  Sliding-window verify layers run without metadata (pa_decode_bf16 with
                  window_left in [0, 2047] and metadata=None).
    num_workers / pipe / ring_slots / item_pages: None = pa_decode_bf16_schedule defaults.
                  item_pages <= 0 gives aiter's get_pa_metadata_v1 split points (num_heads_k=1,
                  num_heads_per_head_k=8, kv_granularity=block_size=64) on the 64-token chunks.
    max_batch   : request capacity for update_pa_decode_bf16_metadata_ (None: this batch).
    max_workers : metadata-worker capacity: the launch grid holds max_workers workers (the unused
                  ones are empty). None: num_workers when given; else, with max_batch given and the
                  host generator, the default schedule's largest worker count for (q_len, kv_heads)
                  so that every update can re-pick the worker count for its lengths; else this
                  call's count.
    counters    : fused-reduce counters (>= 64 B per request, zero); None = the shared
                  per-device buffer of pa_decode_bf16_counters.
    use_h2      : Hkv 2 verify on the h2 object (two metadata workers per workgroup; host
                  generator: pair-aware metadata, GPU generator: the plain balanced fill); None = the
                  default schedule's choice (with num_workers given: whenever Hkv 2, q_len 8,
                  ceil(max_workers / 2) <= CUs), env AITER_PA_DECODE_BF16_H2=0 disables. It runs in
                  wait mode.
    use_q8      : Hkv 4 verify on the q8 object (pipelined loop only); None = the default
                  schedule's choice (with num_workers given: always). False: the main object.
    stall_pages : pair-aware charge of the h2 metadata (host generator; None: 8 with use_h2,
                  else 0).
    cluster     : cluster launch size (None: env AITER_PA_DECODE_BF16_CLUSTER, default 16; 0 = plain
                  launches). work_indptr is padded with empty workers to a multiple of it; the launch
                  is plain on a CU-masked stream (a cluster launch there may never start). A cluster
                  launch waits for whole free shader engines, so a kernel running concurrently on
                  another stream delays it; use cluster=0 when PA overlaps such kernels. The grid
                  padding is fixed at build time: dataclasses.replace(m, cluster=...) changes only
                  the launch (a cluster that does not divide the grid launches plainly).
    row_stride  : GPU generator only: > 0 = block-table mode, kv_indptr[b] = 4 b row_stride, i.e. the
                  launches take kv_indices = a [max_batch, row_stride] page-256 block table (flattened);
                  0 = kv_indices holds request b's pages at kv_indptr[b] / 4 = the cumsum of
                  ceil(len / 256). 4 max_batch row_stride must fit in int32; a request with more
                  than row_stride pages is dropped by the update (no work, rows not written,
                  status 6).
    num_requests: GPU generator: optional device int32 [1] bounding the batch (CUDA-graph padding);
                  without it the first length <= 0 ends the batch.
    """
    fn = "get_pa_decode_bf16_metadata"
    if q_len not in (1, 8):
        raise ValueError(f"{fn}: q_len must be 1 or 8, got {q_len}")
    if kv_heads not in (2, 4):
        raise ValueError(f"{fn}: kv_heads must be 2 or 4, got {kv_heads}")
    window_left = int(window_left)
    if window_left not in _PA_HM_PERSISTENT_WINDOWS:
        raise ValueError(
            f"{fn}: window_left must be -1 or 2047 (the persistent kernels' windows), got "
            f"{window_left}; other windows run on the sliding-window kernels without metadata"
        )
    if generator not in (None, "gpu", "host"):
        raise ValueError(f"{fn}: generator must be 'gpu' or 'host', got {generator}")
    if device is None:
        device = (
            context_lens.device
            if isinstance(context_lens, torch.Tensor) and context_lens.is_cuda
            else torch.device("cuda", torch.cuda.current_device())
        )
    cus = _pa_hm_cus(device)
    if not torch.cuda.is_current_stream_capturing():
        pa_decode_bf16_kv_offsets(device)
    if context_lens is None:
        if generator == "host" or max_batch is None:
            raise ValueError(
                f"{fn}: context_lens None needs the GPU generator and max_batch"
            )
        generator, lens, batch = "gpu", None, 0
        sched = pa_decode_bf16_schedule(None, q_len, kv_heads, cus, window_left)
    else:
        if (
            generator == "gpu"
            and isinstance(context_lens, torch.Tensor)
            and context_lens.is_cuda
            and num_workers is not None
        ):
            lens = None  # explicit schedule: no host copy of the lengths
            batch = context_lens.numel()
            sched = pa_decode_bf16_schedule(None, q_len, kv_heads, cus, window_left)
        else:
            lens = _pa_hm_lens(context_lens)
            batch = lens.numel()
            if batch < 1:
                raise ValueError(f"{fn}: empty batch")
            pages = _pa_hm_pages(lens, q_len, window_left)
            sched = _pa_hm_schedule(
                int(pages.sum()), batch, q_len, kv_heads, cus, window_left
            )
    capacity = max_batch is not None
    max_batch = batch if max_batch is None else int(max_batch)
    if max_batch < max(batch, 1):
        raise ValueError(f"{fn}: max_batch {max_batch} < batch {batch}")
    workers = int(num_workers or sched["num_workers"])
    if num_workers is not None:  # explicit worker count: fixed object rules
        sched.update(
            pipe=-1 if kv_heads == 4 else 0,
            use_q8=kv_heads == 4 and q_len == 8,
            use_h2=True,
        )
    if cluster is None:
        cluster = int(
            _os.environ.get("AITER_PA_DECODE_BF16_CLUSTER", str(_PA_HM_CLUSTER)) or 0
        )
    cluster = int(cluster) if int(cluster) > 1 else 0
    if cluster > 16:
        raise ValueError(f"{fn}: cluster must be 0 or 2..16, got {cluster}")
    if generator is None:
        # GPU unless it needs the pair-aware fill or exceeds the GPU generator's capacity
        # (row_stride / num_requests exist only there: keep "gpu" so its checks report it)
        mw = max(int(max_workers or workers), workers)
        grid = -(-mw // cluster) * cluster if cluster else mw
        ip = None if item_pages is None else float(item_pages)
        gpu_fits = (
            max_batch <= _PA_HM_GPU_MAX
            and grid <= _PA_HM_GPU_MAX
            and (ip is None or ip <= 0 or ip == int(ip))
        )
        gpu_only = context_lens is None or row_stride or num_requests is not None
        generator = "gpu" if not stall_pages and (gpu_fits or gpu_only) else "host"
    if generator == "gpu":
        if stall_pages:
            raise ValueError(
                f"{fn}: the GPU generator has no pair-aware Hkv 2 (stall_pages > 0) metadata; "
                "use generator='host'"
            )
        stall_pages = 0.0  # h2 runs on the plain balanced fill
        if max_workers is None:
            max_workers = workers
    elif row_stride or num_requests is not None:
        raise ValueError(f"{fn}: row_stride / num_requests need the GPU generator")
    if max_workers is None:
        max_workers = (
            _pa_hm_max_workers(q_len, kv_heads, cus, window_left)
            if num_workers is None and capacity
            else workers
        )
    max_workers = max(int(max_workers), workers)
    if generator == "gpu":
        workers = max_workers  # a captured grid keeps its worker count
    pipe = sched["pipe"] if pipe is None else int(pipe)
    ring_slots = sched["ring_slots"] if ring_slots is None else int(ring_slots)
    item_pages = sched["item_pages"] if item_pages is None else float(item_pages)
    h2_ok = kv_heads == 2 and q_len == 8 and (max_workers + 1) // 2 <= cus
    if use_h2 is None:
        use_h2 = (
            sched["use_h2"]
            and h2_ok
            and _os.environ.get("AITER_PA_DECODE_BF16_H2", "1") not in ("", "0")
        )
    use_h2 = bool(use_h2) and h2_ok
    if stall_pages is None:
        stall_pages = _PA_HM_H2_STALL if use_h2 else 0.0
    stall_pages = float(stall_pages) if use_h2 and item_pages > 0 else 0.0
    # main / q8 objects: the grid is the (padded) worker count; h2 pads its own grid
    grid_workers = (
        -(-max_workers // cluster) * cluster if cluster and not use_h2 else max_workers
    )
    if generator == "gpu":
        if max_batch > _PA_HM_GPU_MAX or grid_workers > _PA_HM_GPU_MAX:
            raise ValueError(
                f"{fn}: the GPU generator takes at most {_PA_HM_GPU_MAX} requests and "
                f"grid workers, got {max_batch} / {grid_workers}; use generator='host'"
            )
        if item_pages > 0 and item_pages != int(item_pages):
            raise ValueError(f"{fn}: the GPU generator needs an integral item_pages")
        if int(row_stride) < 0:
            raise ValueError(f"{fn}: row_stride must be >= 0")
        if 4 * max_batch * int(row_stride) > 2**31 - 1:
            raise ValueError(
                f"{fn}: 4 * max_batch * row_stride must fit in int32 (chunk indices), got "
                f"{max_batch} x {row_stride}"
            )
    pipelined = q_len > 1 and (pipe != 0 if pipe >= 0 else grid_workers <= cus)
    use_q8 = (sched["use_q8"] if use_q8 is None else bool(use_q8)) and pipelined
    use_q8 = use_q8 and kv_heads == 4 and q_len == 8
    heads = kv_heads * _PA_HM_GQA
    # a worker holds at most two split items (its first and its last), every split item q_len rows
    rows = max(1, q_len * min(2 * max_workers, max_batch + max_workers))
    if rows * heads * _PA_HM_HEAD_DIM * 4 > 1 << 31:
        raise ValueError(
            f"{fn}: up to {rows} split rows x {heads} heads exceed the 2 GiB split limit; use "
            "fewer workers or a smaller batch"
        )
    if counters is None:
        counters = pa_decode_bf16_counters(device, max_batch)
    elif counters.numel() * counters.element_size() < max_batch * _PA_HM_COUNTER_BYTES:
        raise ValueError(f"{fn}: counters need 64 bytes per request")
    cap = max_batch + grid_workers
    lay = _pa_hm_layout(max_batch, grid_workers)
    buf = torch.zeros(lay["total"], dtype=torch.int32, device=device)

    def part(name):
        at, n = lay[name]
        return buf[at : at + n]

    meta = PaDecodeBf16Metadata(
        work_indptr=part("work_indptr"),
        work_info=part("work_info").view(cap, 8),
        reduce_indptr=part("reduce_indptr"),
        reduce_final_map=part("reduce_final_map").view(max_batch, 2),
        reduce_partial_map=part("reduce_partial_map"),
        request_table=part("request_table").view(max_batch, 4),
        counters=counters,
        split_o=torch.empty(
            rows, heads, _PA_HM_HEAD_DIM, dtype=torch.float16, device=device
        ),
        split_lse=torch.empty(rows, heads, dtype=torch.float32, device=device),
        q_len=q_len,
        kv_heads=kv_heads,
        num_workers=workers,
        pipe=pipe,
        ring_slots=ring_slots,
        use_q8=use_q8,
        fuse_mode="wait" if generator == "gpu" else "",
        item_pages=item_pages,
        num_items=-1 if generator == "gpu" else 0,
        split_rows=-1 if generator == "gpu" else 0,
        groups=-1 if generator == "gpu" else 0,
        max_pieces=-1 if generator == "gpu" else 0,
        balanced=False,
        status=torch.zeros(_PA_HM_STATUS_WORDS, dtype=torch.int32, device=device),
        use_h2=use_h2,
        stall_pages=stall_pages,
        h2_slots=_PA_HM_H2_SLOTS,
        cluster=cluster,
        window_left=window_left,
        max_batch=max_batch,
        max_workers=max_workers,
        auto_workers=num_workers is None and generator == "host",
        kv_indptr=part("kv_indptr"),
        records=part("records").view(grid_workers, _PA_HM_RECORD_DWORDS),
        info=part("info"),
        q8_slots=_PA_HM_Q8_SLOTS,
        generator=generator,
        row_stride=int(row_stride),
        _wait_ok=generator == "gpu",
        _buffer=buf,
        _staging=(
            torch.empty(buf.numel(), dtype=torch.int32, device="cpu", pin_memory=True)
            if generator == "host"
            else None
        ),
        _info=torch.zeros(9, dtype=torch.int32, device="cpu"),
        _pad=cluster if cluster and not use_h2 else 1,
    )
    if generator == "host":
        _pa_hm_fill(meta, lens, workers)
    elif context_lens is not None:
        _pa_hm_fill_gpu(meta, _pa_hm_gpu_lens(context_lens, device), num_requests)
    return meta


def update_pa_decode_bf16_metadata_(
    metadata: PaDecodeBf16Metadata,
    context_lens,
    num_requests: torch.Tensor | None = None,
) -> PaDecodeBf16Metadata:
    """Rewrites `metadata` in place for new context_lens, same q_len / kv_heads / window_left /
    charges / launch configuration. No device allocation (for a device context_lens), so launches
    captured in a CUDA graph on this metadata read the new metadata when replayed after the update
    (replay on the stream that ran the update, or order the streams; requests past the new batch get
    no work).
      GPU generator: context_lens = device int32 [<= max_batch] (the PA launches' context_lens
        buffer; the first length <= 0 ends the batch, so CUDA-graph padding requests must have
        length 0; num_requests (device int32 [1]) bounds it too). One kernel on the current stream,
        no host work and no sync: call it once per step before the step's PA launches, or capture it
        in the step's graph. A request with a length in [1, q_len) (or more pages than row_stride) is
        dropped: no work, its output rows are not written, the other requests are computed; status 6
        (pa_decode_bf16_metadata_info; check=True raises). Status 1, 2 or 4 gives an empty schedule
        (no row written).
      Host generator: context_lens = [batch <= max_batch], a list or a CPU int tensor (no device
        sync; a GPU tensor is copied: a sync). With the default schedule (num_workers None at build
        time) the worker count is re-picked for the new lengths (<= max_workers, the rest of the grid
        stays empty workers). The metadata is generated into the pinned staging buffer (after
        waiting for its previous copy) and copied to the same device tensors with one asynchronous
        copy on the current stream.
    Returns `metadata`."""
    fn = "update_pa_decode_bf16_metadata_"
    if metadata.generator == "gpu":
        lens = _pa_hm_gpu_lens(context_lens, metadata._buffer.device)
        if not 1 <= lens.numel() <= metadata.max_batch:
            raise ValueError(
                f"{fn}: {lens.numel()} lengths not in [1, max_batch {metadata.max_batch}]"
            )
        _pa_hm_fill_gpu(metadata, lens, num_requests)
        return metadata
    lens = _pa_hm_lens(context_lens)
    if not 1 <= lens.numel() <= metadata.max_batch:
        raise ValueError(
            f"{fn}: batch {lens.numel()} not in [1, max_batch {metadata.max_batch}]"
        )
    workers = metadata.num_workers
    if metadata.auto_workers:
        pages = int(_pa_hm_pages(lens, metadata.q_len, metadata.window_left).sum())
        sched = _pa_hm_schedule(
            pages,
            lens.numel(),
            metadata.q_len,
            metadata.kv_heads,
            _pa_hm_cus(metadata._buffer.device),
            metadata.window_left,
        )
        workers = min(metadata.max_workers, sched["num_workers"])
    _pa_hm_fill(metadata, lens, workers)
    return metadata


def pa_decode_bf16_metadata_info(metadata: PaDecodeBf16Metadata) -> dict:
    """Read the last update's device info words (syncs the current stream).

    GPU status: 0 = success (including an empty batch), 6 = requests dropped (length in
    [1, q_len) or more pages than row_stride; their rows are untouched, the rest are scheduled).
    Status 1 (invalid arguments, length > 2^30 or at least 2^21 scheduled chunks in one
    request), 2 (no feasible cap) and 4 (work-item capacity exceeded) leave the schedule
    empty. The host generator raises instead of dropping.

    Also returns dropped, first_dropped (-1 if none), split_rows, items, groups, max_items
    (largest item count per worker) and balanced (the cost-aware fill was chosen).
    """
    torch.cuda.current_stream().synchronize()
    w = metadata.info.tolist()
    return {
        "status": w[0],
        "dropped": w[_PA_HM_INFO_DROPPED],
        "first_dropped": w[_PA_HM_INFO_DROPPED + 1] if w[_PA_HM_INFO_DROPPED] else -1,
        "split_rows": w[1],
        "items": w[2],
        "groups": w[3],
        "max_items": w[4],
        "balanced": bool(w[5]),
    }


# ---------------------------------------------------------------------------
# head_major KV cache: 256-token pages, every KV head contiguous. One KV buffer per layer:
#
#   kv_cache [num_pages, 2, kv_heads, 16384] float8_e4m3fn (2 * kv_heads * 16 KiB per page), passed to
#   pa_decode_bf16 as K = kv_cache[:, 0], V = kv_cache[:, 1]
#     page e holds tokens 256 n .. 256 n + 255 of the request whose n-th page it is;
#     kv_cache[e, 0, h] = K of KV head h, kv_cache[e, 1, h] = V of KV head h, each 4 chunks of 64
#     tokens x 4096 bytes (chunk j = tokens 64 j .. 64 j + 63 of the page, at byte 4096 j).
#     Byte of K[token t of the page][head h][dim d] = kv_cache[e, 0, h].view(-1)[k_off[t, d]],
#     V likewise with v_off (pa_decode_bf16_kv_offsets):
#     t = 64 j + tau, tau = 16 tt + r, c = d // 32,
#       hh = (d % 32) // 16, i = d % 16:  k_off = 4096 j + (2 tt + c) * 512 + 16 (r + 16 hh) + i
#       (16-byte rows = the WMMA A operand: token 16 tt + lane % 16, dims 32 c + 16 (lane // 16) + 0..15);
#       ch = tau // 16, dd = d // 16, n16 = d % 16, hv = (tau % 16) // 8, k = tau % 8:
#       v_off = 4096 j + (2 dd + ch // 2) * 512 + 16 (n16 + 16 hv) + 8 (ch % 2) + k  (V transposed:
#       16-byte rows of 8 + 8 tokens of one dim).
#   Unused tokens of a page (the tail of a request's last page) may hold anything, also NaN.
#   kv_indices: one int32 per 256-token page, request b's ceil(len_b / 256) pages in order at
#   kv_indices[kv_indptr[b] / 4 ..] (persistent kernels: kv_indptr of the metadata, in 64-token chunks;
#   sliding-window kernels: the kv_indptr argument, in pages), or a [batch, row_stride] page-256 block table.
# Writers: pa_decode_bf16_write_kv (reference, torch: new tokens' K / V by slot_mapping, slot =
# page * 256 + token), pa_decode_bf16_from_paged (paged cache conversion: migration, tests).
# ---------------------------------------------------------------------------
_PA_HM_OFFSETS: dict = {}


def pa_decode_bf16_kv_offsets(device=None):
    """(k_off, v_off): int64 [256, 64] byte offsets of K / V [token t of the page][dim d] inside one
    KV head's 16 KiB block (kv_cache[page, 0, h] for K, kv_cache[page, 1, h] for V) of the
    head_major cache, see the layout comment above. Cached per device; a CUDA device's tables are
    built outside CUDA-graph capture (pa_decode_bf16_kv_cache and get_pa_decode_bf16_metadata
    build them for their device), a first call during capture raises."""
    device = torch.device("cpu") if device is None else torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    key = str(device)
    if key not in _PA_HM_OFFSETS:
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            # a capture-time build is only recorded: the cached tensors would stay unset
            raise RuntimeError(
                "pa_decode_bf16_kv_offsets: the offset tables of a device cannot be built "
                "during CUDA graph capture; create the cache (pa_decode_bf16_kv_cache) or call "
                "pa_decode_bf16_kv_offsets(device) before capturing"
            )
        t = torch.arange(_PA_HM_PAGE, dtype=torch.int64, device=device).view(-1, 1)
        d = torch.arange(_PA_HM_HEAD_DIM, dtype=torch.int64, device=device).view(1, -1)
        j, tau = t // _PA_HM_CHUNK, t % _PA_HM_CHUNK
        tt, r, c, hh, i = tau // 16, tau % 16, d // 32, (d % 32) // 16, d % 16
        k_off = 4096 * j + (2 * tt + c) * 512 + 16 * (r + 16 * hh) + i
        ch, dd, n16, hv, k = tau // 16, d // 16, d % 16, (tau % 16) // 8, tau % 8
        v_off = (
            4096 * j
            + (2 * dd + ch // 2) * 512
            + 16 * (n16 + 16 * hv)
            + 8 * (ch % 2)
            + k
        )
        _PA_HM_OFFSETS[key] = (k_off, v_off)
    return _PA_HM_OFFSETS[key]


def pa_decode_bf16_kv_cache(
    num_pages: int, kv_heads: int, device=None, fill: int | None = None
) -> torch.Tensor:
    """A head_major KV cache [num_pages, 2, kv_heads, 16384] float8_e4m3fn (2 * kv_heads * 16 KiB per
    256-token page). pa_decode_bf16 takes it as K = kv_cache[:, 0], V = kv_cache[:, 1]. fill:
    optional byte value (e.g. 0x7f = FP8 NaN) for every byte; None leaves it uninitialized.
    """
    shape = (int(num_pages), 2, int(kv_heads), _PA_HM_HEAD_BYTES)
    if fill is None:
        cache = torch.empty(shape, dtype=dtypes.fp8, device=device)
    else:
        cache = torch.full(shape, int(fill), dtype=torch.uint8, device=device).view(
            dtypes.fp8
        )
    if cache.is_cuda and not torch.cuda.is_current_stream_capturing():
        pa_decode_bf16_kv_offsets(
            cache.device
        )  # the writer's tables, before any capture
    return cache


def _pa_hm_fp8(x: torch.Tensor, scale) -> torch.Tensor:
    if x.dtype == dtypes.fp8:
        if scale is not None:
            raise ValueError("pa_decode_bf16_write_kv: fp8 input takes no scale")
        return x
    x = x.float()
    if scale is not None:
        x = x / scale
    fmax = torch.finfo(dtypes.fp8).max
    return x.clamp(-fmax, fmax).to(dtypes.fp8)


def pa_decode_bf16_write_kv(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_scale: torch.Tensor | float | None = None,
    v_scale: torch.Tensor | float | None = None,
) -> None:
    """Reference KV-cache writer for the head_major layout (torch; correctness over speed, no device
    sync, CUDA-graph capturable).

    key, value  : [num_tokens, kv_heads, 64] (or [num_tokens, kv_heads * 64]) bf16 / fp16 / fp32,
                  quantized here as clamp(x / scale, +-448).to(float8_e4m3fn) (scale None = 1, the
                  per-tensor scale the kernel's key_scale / value_scale undo; the clamp keeps
                  out-of-range values finite), or float8_e4m3fn (stored as is).
    kv_cache    : [num_pages, 2, kv_heads, 16384] float8_e4m3fn (pa_decode_bf16_kv_cache).
    slot_mapping: [num_tokens] int, slot = page * 256 + token in the page (< num_pages * 256);
                  negative slots (padding) are skipped.
    Other bytes of the cache are not touched. Under CUDA-graph capture the cache's device must
    already have its offset tables (see pa_decode_bf16_kv_offsets).
    """
    if (
        kv_cache.dtype != dtypes.fp8
        or kv_cache.dim() != 4
        or kv_cache.shape[1] != 2
        or kv_cache.shape[3] != _PA_HM_HEAD_BYTES
        or not kv_cache.is_contiguous()
    ):
        raise ValueError(
            "pa_decode_bf16_write_kv: kv_cache must be contiguous fp8 [pages, 2, kv_heads, 16384]"
        )
    hkv = kv_cache.shape[2]
    n = slot_mapping.numel()
    if n == 0 or kv_cache.shape[0] == 0:  # no slot can be valid in a zero-page cache
        return
    k8 = _pa_hm_fp8(key.reshape(n, hkv, _PA_HM_HEAD_DIM), k_scale).view(torch.uint8)
    v8 = _pa_hm_fp8(value.reshape(n, hkv, _PA_HM_HEAD_DIM), v_scale).view(torch.uint8)
    k_off, v_off = pa_decode_bf16_kv_offsets(kv_cache.device)
    slot = slot_mapping.to(device=kv_cache.device, dtype=torch.int64).view(n)
    valid = slot >= 0
    s = slot.clamp(min=0)
    page_bytes = 2 * hkv * _PA_HM_HEAD_BYTES
    head = torch.arange(hkv, device=kv_cache.device, dtype=torch.int64).view(1, hkv, 1)
    base = (s // _PA_HM_PAGE * page_bytes).view(n, 1, 1) + head * _PA_HM_HEAD_BYTES
    t = s % _PA_HM_PAGE
    k_idx = base + k_off[t].view(n, 1, _PA_HM_HEAD_DIM)
    v_idx = base + hkv * _PA_HM_HEAD_BYTES + v_off[t].view(n, 1, _PA_HM_HEAD_DIM)
    idx = torch.cat([k_idx, v_idx], dim=1)  # [n, 2 * hkv, head_dim]
    val = torch.cat([k8, v8], dim=1)
    flat = kv_cache.view(torch.uint8).view(-1)
    # Skipped tokens rewrite the bytes of the first valid token with its own values (or, without
    # any valid token, slot 0's bytes with their current values): duplicates carry equal values,
    # so one index_put_ without a host sync is deterministic.
    # Index with a 1-element tensor: a 0-dim GPU index becomes .item(), a host sync that breaks
    # CUDA-graph capture.
    first = torch.argmax(valid.to(torch.int32)).view(1)
    h = head.view(hkv, 1) * _PA_HM_HEAD_BYTES
    slot0 = torch.cat(
        [
            h + k_off[0].view(1, _PA_HM_HEAD_DIM),
            h + hkv * _PA_HM_HEAD_BYTES + v_off[0].view(1, _PA_HM_HEAD_DIM),
        ]
    )
    any_valid = valid.any()
    keep_idx = torch.where(any_valid, idx.index_select(0, first).squeeze(0), slot0)
    keep_val = torch.where(
        any_valid, val.index_select(0, first).squeeze(0), flat[keep_idx]
    )
    m = valid.view(n, 1, 1)
    idx = torch.where(m, idx, keep_idx.unsqueeze(0))
    val = torch.where(m, val, keep_val.unsqueeze(0))
    flat.index_put_((idx.reshape(-1),), val.reshape(-1))


def pa_decode_bf16_from_paged(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    context_lens,
    kv_indptr,
    kv_indices,
    page_ids=None,
    num_pages: int | None = None,
    fill: int = 0x7F,
):
    """Converts a paged fp8 cache (key_cache / value_cache [pages, src_page_size, kv_heads, 64],
    request b's pages kv_indices[kv_indptr[b]:kv_indptr[b + 1]]) into a new head_major cache
    (tests, migration). The source page size (e.g. 64) must divide 256. Each source page is copied
    whole, including its unused tail. The remaining tokens of the new pages hold `fill` (0x7f =
    FP8 NaN). page_ids: physical 256-token page of every new page in request order (None: 0, 1,
    ..); num_pages: cache size (None: max id + 1).
    Returns (kv_cache, kv_indices [int32, one per 256-token page], page_indptr [batch + 1]).
    """
    src_page_size = key_cache.shape[1]
    if (
        not src_page_size
        or _PA_HM_PAGE % src_page_size
        or value_cache.shape[1] != src_page_size
    ):
        raise ValueError(
            f"pa_decode_bf16_from_paged: K and V page sizes must match and divide {_PA_HM_PAGE}, "
            f"got {src_page_size} and {value_cache.shape[1]}"
        )
    lens = [int(x) for x in _pa_hm_lens(context_lens).tolist()]
    indptr = [int(x) for x in torch.as_tensor(kv_indptr).tolist()]
    device = key_cache.device
    n256 = [-(-n // _PA_HM_PAGE) for n in lens]
    page_indptr = [0]
    for n in n256:
        page_indptr.append(page_indptr[-1] + n)
    if page_ids is None:
        page_ids = torch.arange(page_indptr[-1], dtype=torch.int32)
    page_ids = torch.as_tensor(page_ids, dtype=torch.int32).cpu()
    if page_ids.numel() != page_indptr[-1]:
        raise ValueError(
            f"pa_decode_bf16_from_paged: {page_ids.numel()} page_ids for {page_indptr[-1]} pages"
        )
    if num_pages is None:
        num_pages = int(page_ids.max()) + 1 if page_ids.numel() else 1
    hkv = key_cache.shape[2]
    kv_cache = pa_decode_bf16_kv_cache(num_pages, hkv, device, fill)
    src = torch.as_tensor(kv_indices).to(device=device, dtype=torch.int64)
    for b, n in enumerate(lens):
        num_src_pages = -(-n // src_page_size)
        src_pages = src[indptr[b] : indptr[b] + num_src_pages]
        num_tokens = num_src_pages * src_page_size
        tok = torch.arange(num_tokens, device=device)
        slots = page_ids[page_indptr[b] : page_indptr[b + 1]].to(
            device=device, dtype=torch.int64
        )
        slots = slots[tok // _PA_HM_PAGE] * _PA_HM_PAGE + tok % _PA_HM_PAGE
        k = (
            key_cache.view(torch.uint8)[src_pages]
            .reshape(num_tokens, hkv, _PA_HM_HEAD_DIM)
            .view(dtypes.fp8)
        )
        v = (
            value_cache.view(torch.uint8)[src_pages]
            .reshape(num_tokens, hkv, _PA_HM_HEAD_DIM)
            .view(dtypes.fp8)
        )
        pa_decode_bf16_write_kv(k, v, kv_cache, slots)
    return (
        kv_cache,
        page_ids.to(device=device),
        torch.tensor(page_indptr, dtype=torch.int32, device=device),
    )


def _pa_hm_scale(fn: str, name: str, x) -> float:
    """A by-value kernel scale: None -> 0.0 (the kernel's default: 1/8 for softmax_scale, else 1),
    a Python number or a 1-element tensor (read on the host)."""
    if x is None:
        return 0.0
    if type(x) is float and 0.0 < x < math.inf:  # the by-value fast path
        return x
    if isinstance(x, torch.Tensor):
        if x.numel() != 1:
            raise ValueError(f"{fn}: {name} must be a float or a 1-element tensor")
        x = x.item()
    x = float(x)
    if not (math.isfinite(x) and x > 0):
        raise ValueError(f"{fn}: {name} must be finite and > 0, got {x}")
    return x


def _pa_hm_gate(fn: str, gate, query: torch.Tensor, eps) -> tuple:
    """(gate as a 2-D or 3-D bf16 view, eps) for the fused epilogue; (None, eps) without a gate."""
    eps = float(_PA_HM_EPS if eps is None else eps)
    if not (math.isfinite(eps) and eps >= 0):
        raise ValueError(f"{fn}: gate_eps must be finite and >= 0, got {eps}")
    if gate is None:
        return None, eps
    if gate.dtype != torch.bfloat16 or gate.device != query.device:
        raise ValueError(f"{fn}: gate must be bf16 on the device of the query")
    if gate.dim() == 3 and gate.stride(1) == _PA_HM_HEAD_DIM and gate.stride(2) == 1:
        gate = gate.flatten(1) if gate.shape[0] else gate
    return gate, eps


def _pa_decode_bf16_head_major_layout(
    kv_layout, window_left, gate, gate_eps, metadata
) -> bool:
    """True for kv_layout "head_major"; for "default" the head_major-only arguments must keep their
    defaults."""
    if kv_layout == "head_major":
        return True
    if kv_layout != "default":
        raise ValueError(
            f"pa_decode_bf16: kv_layout must be 'default' or 'head_major', got {kv_layout!r}"
        )
    if (
        window_left != -1
        or gate is not None
        or gate_eps != _PA_HM_EPS
        or metadata is not None
    ):
        raise ValueError(
            "pa_decode_bf16: window_left / gate / gate_eps / metadata need kv_layout='head_major'"
        )
    return False


@_functools.cache
def _pa_hm_swa_kernels() -> tuple[str, ...]:
    """Names for explicit pins and queries, in C++ object-code order, not CSV row order."""
    from ..jit.core import AITER_ASM_DIR
    from .asm.asm_utils import load_asm_cfg_csv

    path = _os.path.join(
        AITER_ASM_DIR, "gfx1250", "pa_decode_bf16", "pa_decode_bf16.csv"
    )
    rows = load_asm_cfg_csv(
        path, frozenset({"qdtype", "kvdtype", "variant", "knl_name", "co_name"})
    )
    names = []
    for variant in ("swa_plain", "swa_rs", "swa_rv", "swa_q4"):
        matches = [
            row["knl_name"]
            for row in rows
            if row["head_major"] == 1
            and row["variant"] == variant
            and row["qdtype"] == row["kvdtype"] == "fp8"
            and row["hdim"] == _PA_HM_HEAD_DIM
            and row["page_size"] == _PA_HM_PAGE
            and row["gqa"] == _PA_HM_GQA
        ]
        if len(matches) != 1 or not matches[0] or matches[0] in names:
            raise RuntimeError(f"{path}: expected a unique kernel for {variant}")
        names.append(matches[0])
    return tuple(names)


def _pa_hm_swa_object(fn: str, kernel_name: str) -> int:
    kernels = _pa_hm_swa_kernels()
    if kernel_name not in kernels:
        raise ValueError(
            f"{fn}: kernelName must be a sliding-window kernel {kernels}, got {kernel_name!r}"
        )
    return kernels.index(kernel_name)


def pa_decode_bf16_swa_kernel(
    batch: int,
    kv_heads: int = 4,
    num_cu: int | None = None,
    device: torch.device | int | None = None,
) -> str:
    """knl_name of the sliding-window kernel pa_decode_bf16 (kv_layout="head_major",
    window_left >= 0, mtp=7, no metadata) runs for `batch` requests (N = batch * kv_heads, CUs):
    the four-way row-split kernel (..._4tg_8w_qlen8_msk1_swa: four workgroups per request and KV
    head, two query rows each, one per CU) while 4 N <= CUs, the row-split kernel
    (..._2tg_8w_qlen8_msk1_swa: two workgroups, one per CU) while 2 N <= CUs, the row-split 256-VGPR
    kernel (..._swa_v256: two workgroups per CU) while N < CUs, else the plain kernel
    (..._1tg_8w_qlen8_msk1_swa: one workgroup per request and KV head). Hkv 4 on 256 CUs: B <= 16
    q4, 17..32 row split, 33..63 v256, >= 64 plain. CUs: num_cu, else
    those of `device` (None: the current device; the launch uses the query's device). The rule is
    the launch's own (pa_decode_bf16_hm_swa_object). Every kernel gives the same output bitwise;
    pass the name as pa_decode_bf16_asm(..., kernelName=...) to pin one.
    """
    if num_cu is None:
        if device is None or isinstance(device, int):
            device = torch.device(
                "cuda", torch.cuda.current_device() if device is None else device
            )
        num_cu = _pa_hm_cus(torch.device(device))
    return _pa_hm_swa_kernels()[
        _pa_decode_bf16_hm_swa_object(int(batch), int(kv_heads), int(num_cu))
    ]


def _pa_decode_bf16_head_major(
    Q, K, V, kv_indices, context_lens, softmax_scale, kv_indptr, gqa, mtp, query_scale,
    key_scale, value_scale, qo_indptr, work_indptr, work_info, split_o, split_lse, sink, out,
    kernelName, window_left, gate, gate_eps, metadata,
) -> torch.Tensor:  # fmt: skip
    """pa_decode_bf16 with kv_layout="head_major" (see :func:`pa_decode_bf16`)."""
    fn = "pa_decode_bf16(kv_layout='head_major')"
    if gqa != _PA_HM_GQA:
        raise ValueError(f"{fn}: gqa must be {_PA_HM_GQA}, got {gqa}")
    if any(
        t is not None for t in (qo_indptr, work_indptr, work_info, split_o, split_lse)
    ):
        raise ValueError(
            f"{fn}: qo_indptr / work_indptr / work_info / split_o / split_lse must be None "
            "(the persistent schedule and its split buffers are in `metadata`)"
        )
    q_len = int(mtp) + 1
    if q_len not in (1, 8):
        raise ValueError(
            f"{fn}: mtp must be 0 (decode) or 7 (q_len 8 verify), got {mtp}"
        )
    if K.dim() != 3:
        raise ValueError(
            f"{fn}: K / V must be kv_cache[:, 0] / kv_cache[:, 1] of a [pages, 2, kv_heads, 16384] cache"
        )
    kv_heads = K.shape[1]
    heads = kv_heads * _PA_HM_GQA
    if (
        Q.shape[-1] != _PA_HM_HEAD_DIM
        or Q.numel() % (heads * _PA_HM_HEAD_DIM)
        or not Q.is_contiguous()
    ):
        raise ValueError(
            f"{fn}: Q must be contiguous [B * q_len, kv_heads * {_PA_HM_GQA}, {_PA_HM_HEAD_DIM}] "
            f"(or [B, q_len, kv_heads, {_PA_HM_GQA}, {_PA_HM_HEAD_DIM}])"
        )
    query = Q.view(-1, heads, _PA_HM_HEAD_DIM)
    window_left = int(window_left)
    gate, eps = _pa_hm_gate(fn, gate, query, gate_eps)
    if out is None:
        out = torch.empty(Q.shape, dtype=torch.bfloat16, device=Q.device)
    elif (
        out.dtype != torch.bfloat16
        or out.numel() != Q.numel()
        or not out.is_contiguous()
    ):
        raise ValueError(f"{fn}: out must be contiguous bf16 with Q's shape")
    output = out.view(query.shape)
    scales = [
        _pa_hm_scale(fn, name, x)
        for name, x in (
            ("softmax_scale", softmax_scale),
            ("query_scale", query_scale),
            ("key_scale", key_scale),
            ("value_scale", value_scale),
        )
    ]
    if metadata is None and window_left >= 0 and q_len == 8:
        # sliding-window verify: no metadata, the window from context_lens in the kernel
        if window_left > 2047:
            raise ValueError(
                f"{fn}: the sliding-window kernels take window_left in [0, 2047], got {window_left}"
            )
        if kv_indptr is None:
            raise ValueError(
                f"{fn}: the sliding-window kernels need kv_indptr (in 256-token pages)"
            )
        if sink is not None:
            raise ValueError(f"{fn}: the sliding-window kernels take no sink")
        code = -1 if kernelName is None else _pa_hm_swa_object(fn, kernelName)
        require_gfx1250_asm("pa_decode_bf16_asm")
        _pa_decode_bf16_hm_swa_asm(
            query, K, V, context_lens, kv_indptr, kv_indices, output, gate, q_len, kv_heads,
            window_left, code, *scales, eps,
        )  # fmt: skip
        return out
    if kernelName is not None:
        raise ValueError(
            f"{fn}: kernelName pins a sliding-window kernel only (window_left >= 0, mtp=7, no "
            "metadata); the persistent kernels follow the metadata (use_q8 / use_h2)"
        )
    if kv_indptr is not None:
        raise ValueError(
            f"{fn}: kv_indptr must be None for the persistent kernels (the metadata holds the "
            "request starts in 64-token chunks)"
        )
    if window_left not in _PA_HM_PERSISTENT_WINDOWS:
        raise ValueError(
            f"{fn}: the persistent kernels take window_left -1 or 2047, got {window_left} "
            "(other windows: the sliding-window kernels, mtp=7 without metadata)"
        )
    if metadata is None:  # tests / debugging: host metadata for this call (a sync)
        with torch.cuda.device(Q.device):
            metadata = get_pa_decode_bf16_metadata(
                context_lens, q_len, kv_heads, device=Q.device, window_left=window_left,
                generator="host",
            )  # fmt: skip
            # the pinned staging buffer is released with this metadata: let its copy finish first
            torch.cuda.current_stream(Q.device).synchronize()
    if metadata.q_len != q_len or metadata.kv_heads != kv_heads:
        raise ValueError(
            f"{fn}: metadata built for q_len {metadata.q_len} / kv_heads {metadata.kv_heads}, "
            f"launched with q_len {q_len} (mtp + 1) / kv_heads {kv_heads}"
        )
    if metadata.window_left >= 0 and metadata.window_left != window_left:
        raise ValueError(
            f"{fn}: metadata built for window_left {metadata.window_left} "
            f"(its items skip the pages outside that window), launched with {window_left}"
        )
    if metadata.batch > context_lens.numel():
        raise ValueError(f"{fn}: metadata built for more requests than context_lens")
    mode = metadata.fuse_mode
    if mode not in _PA_HM_MODES:
        raise ValueError(
            f"{fn}: metadata.fuse_mode must be wait / last / off, got {mode}"
        )
    if mode == "wait" and not metadata._wait_ok:
        raise ValueError(f"{fn}: wait mode needs a merger in every group")
    check = metadata.check
    if check is None:
        check = _PA_HM_CHECK_ENV
    if check:
        _pa_hm_check_pages(metadata, kv_indices, K.size(0))
    before = metadata.status.tolist() if check and metadata.status is not None else None
    require_gfx1250_asm("pa_decode_bf16_asm")
    code = _pa_decode_bf16_hm_asm(
        query,
        K,
        V,
        context_lens,
        metadata.kv_indptr,
        kv_indices,
        metadata.work_indptr,
        metadata.work_info,
        metadata.split_o,
        metadata.split_lse,
        metadata.reduce_indptr,
        metadata.reduce_partial_map,
        metadata.request_table,
        metadata.counters,
        metadata.records,
        output,
        sink,
        metadata.status,
        gate,
        q_len,
        kv_heads,
        window_left,
        metadata.ring_slots,
        metadata.q8_slots,
        metadata.pipe,
        _PA_HM_MODES[mode],
        1 if metadata.use_q8 else 0,
        int(metadata.timeout_us),
        -1 if metadata.use_h2 else 0,
        metadata.h2_slots,
        metadata.cluster,
        *scales,
        eps,
    )
    metadata.last_launch = {
        "mode": _PA_HM_MODE_NAMES[code & 3],
        "q8": bool(code & 4),
        "h2": bool(code & 8),
        "cluster": (code >> 8) & 31,
        "epilogue": gate is not None,
    }
    if check:
        _pa_hm_check(metadata, before)
    return out


def pa_decode_bf16_status(metadata: PaDecodeBf16Metadata, reset: bool = False) -> dict:
    """Status of the launches of `metadata` so far (syncs the current stream):
    timed_out_mergers (wait-mode mergers that stopped polling: not every workgroup was
    resident), fallback_merges (whole-group merges that replaced their shares:
    [by a merger ready after a timeout, by the group's last F add, by a worker's exit check]),
    counter_groups_nonzero (reduce groups whose 64-byte counters are not zero: 0 between
    launches). reset=True zeroes the status words."""
    torch.cuda.current_stream().synchronize()
    words = metadata.status.tolist() if metadata.status is not None else [0] * 4
    groups = metadata.groups
    if groups < 0:  # GPU generator: the group count of the last update is on the device
        groups = int(metadata.info[3].item())
    ctr = metadata.counters.reshape(-1).view(torch.uint8)
    ctr = ctr[
        : min(max(groups, 1), ctr.numel() // _PA_HM_COUNTER_BYTES)
        * _PA_HM_COUNTER_BYTES
    ]
    nonzero = int((ctr.view(-1, _PA_HM_COUNTER_BYTES) != 0).any(dim=1).sum().item())
    if reset and metadata.status is not None:
        metadata.status.zero_()
    return {
        "timed_out_mergers": words[0],
        "fallback_merges": words[1:4],
        "counter_groups_nonzero": nonzero,
    }


def _pa_hm_check_pages(
    metadata: PaDecodeBf16Metadata, kv_indices: torch.Tensor, num_pages: int
) -> None:
    """Check the scheduled chunk ranges, not unused block-table slots or padding."""
    items = int(metadata.work_indptr[-1].item())
    if not items:
        return
    chunks = _PA_HM_PAGE // _PA_HM_CHUNK
    table = kv_indices.view(-1).cpu().numpy()
    for start, stop in metadata.work_info[:items, 4:6].tolist():
        if not 0 <= start < stop <= table.size * chunks:
            raise ValueError(
                f"pa_decode_bf16: scheduled chunks [{start}, {stop}) outside "
                f"kv_indices ({table.size} pages)"
            )
        first = start // chunks
        ids = table[first : (stop + chunks - 1) // chunks]
        bad = _np.flatnonzero((ids < 0) | (ids >= num_pages))
        if bad.size:
            i = first + bad[0]
            raise ValueError(
                f"pa_decode_bf16: kv_indices[{i}] = {table[i]} outside KV cache [0, {num_pages})"
            )


def _pa_hm_check(metadata: PaDecodeBf16Metadata, before) -> None:
    if metadata.generator == "gpu":
        info = pa_decode_bf16_metadata_info(metadata)
        if info["status"]:
            what = _PA_HM_META_STATUS.get(info["status"], "unknown status")
            raise RuntimeError(
                f"pa_decode_bf16: the GPU metadata of this launch has status {info['status']}: "
                f"{what}; {info['dropped']} request(s) dropped (first: {info['first_dropped']}). "
                "CUDA-graph padding requests need length 0, every other length must be >= q_len "
                "(and fit in row_stride pages)"
            )
    st = pa_decode_bf16_status(metadata)
    timed_out = st["timed_out_mergers"] - (before[0] if before else 0)
    merges = [
        a - b for a, b in zip(st["fallback_merges"], before[1:4] if before else [0] * 3)
    ]
    if timed_out or any(merges):
        _warnings.warn(
            f"pa_decode_bf16: {timed_out} wait-mode mergers timed out in this launch (not "
            f"every workgroup was resident: CUs held by other streams or a CU mask?); the output "
            f"is correct ({sum(merges)} whole-group fallback merges) but the launch was slow. "
            f"Use fuse_mode='last' or fewer workers if this persists.",
            RuntimeWarning,
            stacklevel=4,
        )
    if st["counter_groups_nonzero"]:
        _warnings.warn(
            f"pa_decode_bf16: {st['counter_groups_nonzero']} reduce-group counters left "
            "non-zero (aborted launch?); zeroing them",
            RuntimeWarning,
            stacklevel=4,
        )
        metadata.counters.zero_()


def pa_reduce_v1(
    partial_output: torch.Tensor,
    partial_lse: torch.Tensor,
    reduce_indptr: torch.Tensor,
    reduce_final_map: torch.Tensor | None,
    reduce_partial_map: torch.Tensor,
    max_seqlen_q: int,
    final_output: torch.Tensor,
    final_lse: torch.Tensor | None = None,
    # num_kv_splits is trailing+optional so the ATOM call site (which passes 8
    # positional args, no split count) stays aligned. The kernel uses
    # max(SM_count, num_kv_splits), so the default 0 means "auto" (SM_count).
    num_kv_splits: int = 0,
) -> None:
    mla_reduce_v1(
        partial_output,
        partial_lse,
        reduce_indptr,
        reduce_final_map,
        reduce_partial_map,
        max_seqlen_q,
        num_kv_splits,
        final_output,
        final_lse,
    )


@compile_ops(
    "module_attention_ps_reduce_asm", fc_name="attention_ps_reduce", ffi_type="ctypes"
)
def _attention_ps_reduce_asm(
    partial_output: torch.Tensor,
    partial_lse: torch.Tensor,
    reduce_indptr: torch.Tensor,
    reduce_final_map: torch.Tensor,
    reduce_partial_map: torch.Tensor,
    max_seqlen_q: int,
    final_output: torch.Tensor,
    final_lse: torch.Tensor | None = None,
    merge_waves: int = 0,
) -> None:
    """Merge compatible PS-mode split-attention outputs and LSE on gfx950.

    Contiguous SplitO is FP32 or BF16. BF16 requires space for
    reduce_partial_map.numel() * max_seqlen_q rows. SplitLSE is always FP32.
    Output is BF16/FP16 [queries, heads,
    128]; optional final LSE is FP32. The producer must follow the same partial
    layout and LSE convention. No paged-KV or causal-mask inputs are consumed.
    merge_waves is 0 for automatic selection, or 1/2/4/8 for an explicit choice.
    """


def _pa_ps_reduce_waves(
    batch_size: int, kv_pages: int, num_cu: int, *, compact_partials: bool = False
) -> int:
    """Estimate Q4/GQA16 reduction work from packed, used 16-token KV pages."""
    if batch_size < 1 or kv_pages < batch_size or num_cu < 1:
        return 0
    average_pages = (kv_pages + batch_size - 1) // batch_size
    average_splits = (average_pages + 15) // 16
    split_budget = min((num_cu + batch_size - 1) // batch_size, 256)
    estimated_splits = max(1, min(average_splits, split_budget))
    if estimated_splits <= 8:
        waves = 1
        output_rows = batch_size * 64
        while waves < 8 and output_rows * waves < num_cu:
            waves *= 2
        return max(4, waves) if compact_partials else waves
    if estimated_splits <= 16 and not compact_partials:
        return 2
    if estimated_splits <= 32:
        return 4
    return 8


@_route(op="pa_persistent_fwd", version=2)
def pa_persistent_fwd(
    Q: torch.Tensor,  # [sum_qlen, kv_heads * gqa + kv_heads * 2, head_dim]
    K: torch.Tensor,  # [num_blocks, kv_heads, head_dim / x, block_size, x]
    V: torch.Tensor,  # [num_blocks, kv_heads, block_size / x, head_dim, x]
    output: torch.Tensor,
    max_qlen: int,  # default = 1
    qo_indptr: torch.Tensor,  # [batch+1], qolen prefix sum
    kv_indptr: torch.Tensor,  # [batch+1], kv_used_pages prefix sum
    kv_indices: torch.Tensor,  # [sum_kv_used_pages], packed kv ids
    context_lens: torch.Tensor,  # [batch]
    # work_meta_data: torch.Tensor,
    work_indptr: torch.Tensor,
    work_info: torch.Tensor,
    reduce_indptr: torch.Tensor,
    reduce_final_map: torch.Tensor,
    reduce_partial_map: torch.Tensor,
    K_QScale: torch.Tensor | None = None,  # [num_blocks, kv_heads, block_size]
    V_QScale: torch.Tensor | None = None,  # [num_blocks, kv_heads, block_size]
    softmax_scale: float | None = None,
    mask: int = 0,
    quant_type: QuantType = QuantType.per_Token,
    high_precision: int = 1,
    reduce_waves: int = 0,
    return_lse: bool = True,
    compact_partials: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run persistent attention and merge only materialized partial outputs.

    Work records with partial index -1 write directly to output. Their final
    LSE is undefined and must not be read; the forward kernel does not produce it.
    Empty reduction maps skip the reducer; preallocated GPU maps are handled on
    device without reading metadata back to the host.
    reduce_waves selects the gfx950/page16/D128 ASM reducer: 0 applies a static
    PA workload heuristic, while 1/2/4/8 explicitly overrides it. The Q4/GQA16
    policy expects packed kv_indices containing only used pages. Other paths
    retain the original heuristic. No tuning or device-to-host readback occurs.
    return_lse=False skips final LSE allocation and computation and returns None
    for the second result. The default preserves the existing LSE output.
    Split work returns FP32 partials by default. On supported gfx950 MTP calls,
    compact_partials=True returns BF16 SplitO; SplitLSE stays FP32 in both modes.
    Provider contract v2 includes compact_partials. Version-1 providers cannot
    implement the BF16 return contract and are not offered this operation.
    Use the padded WorkInfo from get_pa_metadata_info_v1. Metadata partial=-1
    selects direct output in Q's dtype without materializing a partial or LSE.
    """
    device = Q.device
    total_s, nhead, v_head_dim = output.shape
    if reduce_waves not in (0, 1, 2, 4, 8):
        raise ValueError("reduce_waves must be 0, 1, 2, 4, or 8")
    use_asm_reduce = (
        K.shape[3] == 16
        and v_head_dim == 128
        and output.dtype in (dtypes.bf16, dtypes.fp16)
        and reduce_final_map is not None
        and get_gfx_runtime() == "gfx950"
    )
    if reduce_waves and not use_asm_reduce:
        raise ValueError(
            "explicit reduce_waves requires the gfx950/page16/D128 ASM reducer"
        )
    if compact_partials:
        scale_shape = (K.shape[0], 1, 16)
        if not (
            use_asm_reduce
            and 2 <= max_qlen <= 4
            and nhead == 16
            and Q.shape == output.shape
            and Q.dtype == output.dtype
            and Q.device == K.device == V.device == output.device
            and Q.stride(-1) == 1
            and Q.stride(1) == v_head_dim
            and output.is_contiguous()
            and K.shape[1:] == (1, 8, 16, 16)
            and V.shape == (K.shape[0], 1, 1, 128, 16)
            and K.dtype == V.dtype == dtypes.fp8
            and K.is_contiguous()
            and V.is_contiguous()
            and all(
                scale is not None
                and scale.dtype == torch.float32
                and scale.device == K.device
                and scale.is_contiguous()
                and tuple(scale.shape) in (scale_shape, scale_shape + (1,))
                for scale in (K_QScale, V_QScale)
            )
            and (
                softmax_scale is None
                or (
                    isinstance(softmax_scale, _Real)
                    and math.isclose(softmax_scale, v_head_dim**-0.5, rel_tol=1e-7)
                )
            )
            and quant_type == QuantType.per_Token
            and high_precision == 1
            and mask in (0, 1)
        ):
            raise ValueError(
                "compact_partials requires gfx950 page16/D128 GQA16 FP8 MTP "
                "with packed buffers and the default softmax scale"
            )
    if softmax_scale is None:
        softmax_scale = 1.0 / (v_head_dim**0.5)
    logits = torch.empty(
        (reduce_partial_map.size(0) * max_qlen, 1, nhead, v_head_dim),
        dtype=dtypes.bf16 if compact_partials else dtypes.fp32,
        device=device,
    )
    splitLse = torch.empty(
        (reduce_partial_map.size(0) * max_qlen, 1, nhead, 1),
        dtype=dtypes.fp32,
        device=device,
    )
    final_lse = (
        torch.empty((total_s, nhead), dtype=dtypes.fp32, device=device)
        if return_lse
        else None
    )

    pa_ps_fwd_asm(
        Q,
        K,
        V,
        kv_indptr,
        kv_indices,
        context_lens,
        softmax_scale,
        max_qlen,
        K_QScale,
        V_QScale,
        output,
        qo_indptr,
        work_indptr,
        work_info,
        logits,
        splitLse,
        mask,
        high_precision=high_precision,
        quant_type=quant_type,
    )
    if reduce_partial_map.numel() == 0 or reduce_indptr.numel() == 1:
        return logits, final_lse

    batch_size = qo_indptr.numel() - 1
    if (
        use_asm_reduce
        and reduce_waves == 0
        and max_qlen == 4
        and total_s == batch_size * 4
        and nhead == 16
        and K.shape[1] == 1
        and K.dtype == dtypes.fp8
        and V.dtype == dtypes.fp8
        and quant_type == QuantType.per_Token
        and mask == 1
    ):
        reduce_waves = _pa_ps_reduce_waves(
            batch_size,
            kv_indices.numel(),
            torch.cuda.get_device_properties(device).multi_processor_count,
            compact_partials=compact_partials,
        )
    reduce_fn = _attention_ps_reduce_asm if use_asm_reduce else pa_reduce_v1
    reduce_args = (reduce_waves,) if use_asm_reduce else ()
    reduce_fn(
        logits,
        splitLse,
        reduce_indptr,
        reduce_final_map,
        reduce_partial_map,
        max_qlen,
        output,
        final_lse,
        *reduce_args,
    )

    return logits, final_lse


def paged_attention_rocm(
    out: torch.Tensor,
    exp_sums: torch.Tensor,
    max_logits: torch.Tensor,
    tmp_out: torch.Tensor,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    num_kv_heads: int,
    scale: float,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    block_size: int,
    max_context_len: int,
    alibi_slopes: torch.Tensor | None,
    kv_cache_dtype: str,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    fp8_out_scale: torch.Tensor | None = None,
    partition_size: int = 256,
    mtp: int = 1,
    q_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    paged_attention_rocm_core(
        out,
        exp_sums,
        max_logits,
        tmp_out,
        query,
        key_cache,
        value_cache,
        num_kv_heads,
        scale,
        block_tables,
        context_lens,
        block_size,
        max_context_len,
        alibi_slopes,
        kv_cache_dtype,
        k_scale,
        v_scale,
        fp8_out_scale,
        partition_size,
        mtp,
        q_scale,
    )
    return out


direct_register_custom_op(
    "paged_attention_rocm",
    paged_attention_rocm,
    ["out", "exp_sums", "max_logits", "tmp_out"],
)


def paged_attention_v1(
    out: torch.Tensor,
    workspace_buffer: torch.Tensor,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    scale: float,
    block_tables: torch.Tensor,
    cu_query_lens: torch.Tensor | None,
    context_lens: torch.Tensor,
    max_context_len: int,
    alibi_slopes: torch.Tensor | None,
    kv_cache_dtype: str,
    kv_cache_layout: str,
    logits_soft_cap: float,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    fp8_out_scale: torch.Tensor | None = None,
    partition_size: int = 256,
    mtp: int = 1,
    sliding_window: int = 0,
) -> torch.Tensor:
    paged_attention_v1_core(
        out,
        workspace_buffer,
        query,
        key_cache,
        value_cache,
        scale,
        block_tables,
        cu_query_lens,
        context_lens,
        max_context_len,
        alibi_slopes,
        kv_cache_dtype,
        kv_cache_layout,
        logits_soft_cap,
        k_scale,
        v_scale,
        fp8_out_scale,
        partition_size,
        mtp,
        sliding_window=sliding_window,
    )
    return out


direct_register_custom_op(
    "paged_attention_v1",
    paged_attention_v1,
    ["out", "workspace_buffer"],
)


def paged_attention_ragged(
    out: torch.Tensor,
    workspace_buffer: torch.Tensor,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    scale: float,
    kv_indptr: torch.Tensor,
    kv_page_indices: torch.Tensor,
    kv_last_page_lens: torch.Tensor,
    block_size: int,
    max_num_partitions: int,
    alibi_slopes: torch.Tensor | None,
    kv_cache_dtype: str,
    kv_cache_layout: str,
    logits_soft_cap: float,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    fp8_out_scale: torch.Tensor | None = None,
    partition_size: int = 256,
    mtp: int = 1,
) -> torch.Tensor:
    paged_attention_ragged_core(
        out,
        workspace_buffer,
        query,
        key_cache,
        value_cache,
        scale,
        kv_indptr,
        kv_page_indices,
        kv_last_page_lens,
        block_size,
        max_num_partitions,
        alibi_slopes,
        kv_cache_dtype,
        kv_cache_layout,
        logits_soft_cap,
        k_scale,
        v_scale,
        fp8_out_scale,
        partition_size,
        mtp,
    )
    return out


direct_register_custom_op(
    "paged_attention_ragged",
    paged_attention_ragged,
    ["out", "workspace_buffer"],
)


MD_NAME = "module_mla_asm"


@compile_ops(MD_NAME, ffi_type="ctypes")
def mla_ps64_qh128_fp8_asm_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor | None,
    q_scale: torch.Tensor,
    kv_scale: torch.Tensor,
    softmax_scale: float,
) -> None: ...


@compile_ops(MD_NAME, ffi_type="ctypes")
def mla_decode_stage1_asm_fwd(
    # [total_q, num_heads, head_size]
    Q: torch.Tensor,
    # [num_page, page_size, num_kv_heads, kv_lora_rank + qk_rope_head_dim]
    KV: torch.Tensor,
    # [batch_size+1]
    qo_indptr: torch.Tensor,
    # [batch_size+1]
    kv_indptr: torch.Tensor,
    # [num_page_used]
    kv_page_indices: torch.Tensor,
    # [batch_size]
    kv_last_page_lens: torch.Tensor,
    num_kv_splits_indptr: torch.Tensor | None,
    work_meta_data: torch.Tensor | None,
    work_indptr: torch.Tensor | None,
    work_info_set: torch.Tensor | None,
    max_seqlen_q: int,
    page_size: int,
    nhead_kv: int,
    softmax_scale: float,
    # [total_q, num_kv_splits, num_heads, v_head_dim]
    splitData: torch.Tensor,
    # [total_q, num_kv_splits, num_heads, 1]
    splitLse: torch.Tensor,
    output: torch.Tensor,
    # [total_q, num_heads] final natural-log LSE
    lse: torch.Tensor | None = None,
    # [1] per-tensor
    q_scale: torch.Tensor | None = None,
    kv_scale: torch.Tensor | None = None,
    # round-robin context-parallel (CP) extension:
    #   g_kv_indptr   : [batch_size+1] GLOBAL kv_indptr (per-request global KV length)
    #   cp_world_size : number of CP ranks (W); 1 == disabled
    #   cp_rank       : this rank id (r); local kv idx j -> global pos j*W + r
    g_kv_indptr: torch.Tensor | None = None,
    cp_world_size: int = 1,
    cp_rank: int = 0,
    # [batch_size] scratch for gfx1250 packed MLA kernels
    valid_split_count: torch.Tensor | None = None,
    use_valid_split_count_reduce: int = 0,
    # QH64 shuffled: right-aligned mask per query from qo_indptr.
    causal: bool = True,
    kv_shuffled: int = 0,
    # Shuffled QH64 only: indptr counts tokens, indices contain page64 slot IDs.
    kv_indptr_is_token_level: bool = False,
) -> None: ...


@compile_ops(MD_NAME, ffi_type="ctypes")
def mla_ps1_fp8_asm_fwd(
    # [num_partials, num_heads, 512] fp32
    split_data: torch.Tensor,
    # [num_partials, num_heads] fp32
    split_lse: torch.Tensor,
    # [total_q, num_heads, 512] bf16
    final_output: torch.Tensor,
    # [total_q, num_heads] fp32; None skips the un-split rows' LSE
    final_lse: torch.Tensor | None,
    # [total_q, num_heads, 576] fp8
    q: torch.Tensor,
    # [num_pages, 1, 1, 576] fp8
    kv_buffer: torch.Tensor,
    kv_page_indices: torch.Tensor,
    work_indptr: torch.Tensor,
    work_info_set: torch.Tensor,
    softmax_scale: float,
    q_scale: torch.Tensor,
    kv_scale: torch.Tensor,
    max_seqlen_q: int,
    causal: bool,
    # round-robin CP only (cp_world_size > 1 and causal)
    qo_indptr: torch.Tensor | None = None,
    kv_indptr: torch.Tensor | None = None,
    g_kv_indptr: torch.Tensor | None = None,
    cp_world_size: int = 1,
    cp_rank: int = 0,
) -> None: ...


@compile_ops(MD_NAME, ffi_type="ctypes")
def mla_prefill_asm_fwd(
    # [num_seqs, num_heads, head_size]
    Q: torch.Tensor,
    # [num_page, page_size, num_kv_heads, kv_lora_rank + qk_rope_head_dim]
    KV: torch.Tensor,
    # [batch_size+1]
    qo_indptr: torch.Tensor,
    # [batch_size+1]
    kv_indptr: torch.Tensor,
    # [num_page_used]
    kv_page_indices: torch.Tensor,
    # [batch_size]
    kv_last_page_lens: torch.Tensor,
    max_seqlen_q: int,
    softmax_scale: float,
    # [batch_size, num_kv_splits, num_heads, v_head_dim]
    splitData: torch.Tensor,
    # [batch_size, num_kv_splits, num_heads,  1]
    splitLse: torch.Tensor,
) -> None: ...


def get_pa_metadata_info_v1(batch_size: int, num_head_k: int = 1):
    """
    Allocate PA metadata buffers. Batches from 513 to 32768 reserve an internal
    work-info scratch tail for parallel planning when KV heads divide the CU
    count. Existing smaller buffers remain usable through the serial fallback.
    Only records before work_indptr[-1] are attention tasks.

    Returns:
        1. Shape of work_metadata_ptrs followed by its scalar type.
        2. Shape of work_indptr followed by its scalar type.
        3. Shape of work_info_set followed by its scalar type.
        4. Shape of reduce_indptr followed by its scalar type.
        5. Shape of reduce_final_map followed by its scalar type.
        6. Shape of reduce_partial_map followed by its scalar type.
    """

    gpu = torch.cuda.current_device()
    device_properties = torch.cuda.get_device_properties(gpu)
    cu_num = device_properties.multi_processor_count
    tile_cnt = batch_size
    max_work = (tile_cnt + cu_num - 1) * num_head_k
    max_split_tiles = min(batch_size + cu_num - 1, (cu_num - 1) * 2)

    if (
        512 < batch_size <= 32768
        and 1 <= num_head_k <= cu_num
        and cu_num % num_head_k == 0
    ):
        max_work += batch_size + 2 * ((batch_size + 511) // 512)

    return (
        ((2), torch.uint64),  # work_metadata_ptrs
        ((cu_num + 1), torch.int32),  # work_indptr
        ((max_work, 8), torch.int32),  # work_info_set
        ((tile_cnt + 1), torch.int32),  # reduce_indptr
        ((tile_cnt, 2), torch.int32),  # reduce_final_map
        (max_split_tiles, torch.int32),  # reduce_partial_map
    )


@compile_ops("module_pa_metadata", develop=True)
def get_pa_metadata_v1(
    seqlens_qo_indptr: torch.Tensor,
    pages_kv_indptr: torch.Tensor,
    context_lens: torch.Tensor,
    num_heads_per_head_k: int,
    num_heads_k: int,
    is_causal: bool,
    work_metadata_ptrs: torch.Tensor,
    work_indptr: torch.Tensor,
    work_info: torch.Tensor,
    reduce_indptr: torch.Tensor,
    reduce_final_map: torch.Tensor,
    reduce_partial_map: torch.Tensor,
    kv_granularity: int = 16,
    block_size: int = 16,
    max_seqlen_qo: int = -1,
    uni_seqlen_qo: int = -1,
    fast_mode: bool = True,
    topk: int = -1,
    max_split_per_batch: int = -1,
) -> None:
    """
    Inputs:
        cumulated seqlens of q/o: (batch_size + 1), dtype torch.int32.
        cumulated used pages of k/v: (batch_size + 1), dtype torch.int32.
        context_lens: seqlens of k/v, dtype torch.int32.
        num_heads_per_head_k: Equals to num_heads_q // num_heads_k.
        num_heads_k: num_heads_k.
        is_causal: Whether causal mask is enabled.
        Work records use partial_qo_loc=-1 for direct output and nonnegative
        indexes for split output. The metadata does not encode buffer dtype.
        For block_size=16, KV split granularity is overridden internally: page16 uses
        256-token tiles when fast_mode=True on 256-CU gfx950, causal Q4/GQA16,
        one KV head, 1-64 requests, max_seqlen_qo=uni_seqlen_qo=4 and the full
        CU worker budget. Other page16 configurations retain page-granularity
        planning. Other page sizes use the supplied kv_granularity unchanged,
        including the original page1024 path when kv_granularity=1024.
        Tile-aligned splits can change rounding, so attention need not be
        bit-exact to the original page16 plan.
        Options: Detailed settings for spliting. All of them are optional.
            kv_granularity: default=16. KV split granularity in tokens; overridden for page16 as above.
            max_seqlen_qo: default=-1. Used to check lds usage and save time. value less than 1 means unknown.
            uni_seqlen_qo: default=-1. Sequence length of qo is uniform across batches. value less than 1 means the
                           length is not fixed.
            fast_mode: default=True. In addition to the automatic tile path above, uses parallel
                       generation for dense, single-Q-tile inputs
                       with page size 16, up to 32768 requests and
                       the full CU worker budget. False, other page sizes or configurations, or
                       buffers without the extra scratch space (see get_pa_metadata_info_v1) use
                       the serial generator with identical metadata. Valid inputs require consistent
                       indptrs, context lengths and positive Q lengths. Empty contexts have no
                       attention work in the parallel path; callers own their outputs.
            topk: default=-1. Top-k tokens selected for sparse attention. -1 means non-sparse attention.
            max_split_per_batch: Global worker budget:
                       negative uses the CU count, otherwise min(CUs, batch * value).
                       The budget must be positive and divisible by the KV-head count.
    Outputs:
        [0] work_metadata_ptrs  (2)                 Two 64-bits pointers point to the 1st element of work_indptr and
                                                    work_info.
        [1] work_indptr:        (#cu_part + 1),     The IDs of work handled by each cu_part.
        [2] work_info           (#work, 8)
        [2.0] bs_index:         (#work),            The index of batch handled by each work.
        [2.1] partial_index:    (#work),            The index of tile in output buffer when splits. -1 means no split.
        [2.2] q_start:          (#work),            The global index in seq where q/o starts. Use global index here can
                                                    reduce memory access count in kernel.
        [2.3] q_end:            (#work),            The global index in seq where q/o ends (not included).
        [2.4] kv_start:         (#work),            The global index in kv_indices where k/v starts.
        [2.5] kv_end:           (#work),            The global index in kv_indices where k/v ends (not included). Note
                                                    that this value indicates the end of last qo sequence if there are
                                                    multiple qo sequences included in the current work and causal mask
                                                    is enabled.
        [2.6] kv_offset:        (#work),            Not used.
        [2.7] pad               (#work, 1),         The start index(low 16bits) and end index(high 16bits) of q heads.
        [3] reduce_indptr:      (sum(qo_seqlen_blk_count) + 1),
                                                    The IDs in reduce_partial_map indicates the tiles should be merged
                                                    together.
        [4] reduce_final_map:   (sum(qo_seqlen_blk_count)),
                                                    The final output location of each group of tiles.
        [5] reduce_partial_map: (#partial_tiles),   The locations in partial buffer of partial tiles waiting for being
                                                    reduced.
    """


def get_ps_metadata_info_v1(
    batch_size: int,
    num_head_k: int,
    max_qlen: int,
    qlen_granularity: int = 256,
    total_qlen: int | None = None,
):
    """
    Args:
        total_qlen: Upper bound on the sum of query lengths over the batch of a
            single call, e.g. the serving engine's token budget. None means
            unknown, in which case every batch is assumed to carry max_qlen query
            tokens.
    Returns:
        1. Shape of work_metadata_ptrs followed by its scalar type.
        2. Shape of work_indptr followed by its scalar type.
        3. Shape of work_info followed by its scalar type.
        4. Shape of reduce_indptr followed by its scalar type.
        5. Shape of reduce_final_map followed by its scalar type.
        6. Shape of reduce_partial_map followed by its scalar type. Its entries
           index a partial pool of reduce_partial_map_size * qlen_granularity
           rows, so allocate the partial logits as (rows, num_head_q,
           v_head_dim) and the partial lse as (rows, num_head_q).
    """

    device = torch.cuda.current_device()
    device_properties = torch.cuda.get_device_properties(device)
    cu_num = device_properties.multi_processor_count

    num_clusters = math.gcd(num_head_k, cu_num)
    cus_per_cluster = cu_num // num_clusters

    max_qo_split_per_batch = math.ceil(max_qlen / qlen_granularity)

    qo_tile_cnt = batch_size * max_qo_split_per_batch
    if total_qlen is not None:
        assert total_qlen > 0, "total_qlen must be positive, use None if unknown"
        # sum_i ceil(qlen_i / g) <= ceil(sum_i qlen_i / g) + (batch_size - 1),
        # since only the last tile of each batch is a partially filled one.
        budget_qo_tile_cnt = math.ceil(total_qlen / qlen_granularity) + batch_size - 1
        qo_tile_cnt = min(qo_tile_cnt, max(budget_qo_tile_cnt, max_qo_split_per_batch))
    # a work item is created either
    #   1. for every qo tile (no split)
    #   2. every split qo tile, which can be done at most #TG times in total
    # TODO: consider split q to reduce max_works & max_partials
    max_works = (batch_size + cus_per_cluster - 1) * max_qo_split_per_batch * num_head_k
    max_partials = qo_tile_cnt + (cus_per_cluster - 1)

    return (
        (2, torch.uint64),  # work_metadata_ptrs
        (cu_num + 1, torch.int32),  # work_indptr
        ((max_works, 8), torch.int32),  # work_info
        (qo_tile_cnt + 1, torch.int32),  # reduce_indptr
        ((qo_tile_cnt, 2), torch.int32),  # reduce_final_map
        (max_partials, torch.int32),  # reduce_partial_map
    )


@compile_ops("module_ps_metadata", develop=True)
def get_ps_metadata_v1(
    seqlens_qo_indptr: torch.Tensor,
    pages_kv_indptr: torch.Tensor,
    context_lens: torch.Tensor,
    gqa_ratio: int,
    num_heads_k: int,
    work_metadata_ptrs: torch.Tensor,
    work_indptr: torch.Tensor,
    work_info: torch.Tensor,
    reduce_indptr: torch.Tensor,
    reduce_final_map: torch.Tensor,
    reduce_partial_map: torch.Tensor,
    qhead_granularity: int = 1,
    qlen_granularity: int = 256,
    kvlen_granularity: int = 16,
    block_size: int = 16,
    is_causal: bool = True,
    need_lse: bool = False,
) -> None: ...


@compile_ops(MD_NAME, fc_name="mla_prefill_ps_asm_fwd", ffi_type="ctypes")
def _mla_prefill_ps_asm_fwd_binding(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_page_indices: torch.Tensor,
    work_indptr: torch.Tensor | None,
    work_info_set: torch.Tensor | None,
    max_seqlen_q: int,
    softmax_scale: float,
    is_causal: bool,
    splitData: torch.Tensor,
    splitLse: torch.Tensor,
    output: torch.Tensor,
    q_scale: torch.Tensor | None = None,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
) -> None: ...


# Routed here, on the public name SGLang's MLA prefill and aiter.mla call, with
# the ASM binding beneath it under its own name. The op name drops the backend:
# a provider serves the persistent-schedule prefill, not this kernel.
@_route(op="mla_prefill_ps")
def mla_prefill_ps_asm_fwd(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_page_indices: torch.Tensor,
    work_indptr: torch.Tensor | None,
    work_info_set: torch.Tensor | None,
    max_seqlen_q: int,
    softmax_scale: float,
    is_causal: bool,
    splitData: torch.Tensor,
    splitLse: torch.Tensor,
    output: torch.Tensor,
    q_scale: torch.Tensor | None = None,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
) -> None:
    """Persistent-schedule MLA prefill (the "PS" prefill) over a paged KV.

    It runs the work items of a schedule from ``get_ps_metadata_v1``: each
    ``(query tile, kv split)`` in ``work_info_set``, grouped per worker by
    ``work_indptr``. A query tile whose KV is not split is finished here and
    written into ``output``; a split one leaves its partial attention in
    ``splitData`` and its log-sum-exp in ``splitLse``, which
    :func:`mla_reduce_v1` then merges into ``output``. So the result is the
    pair of calls, and a provider that computes the whole prefill in this
    call must leave ``mla_reduce_v1`` nothing to merge for it.

    Args:
        Q: ``[total_q, h, d_qk]``; K: paged ``[pages, h_kv, d_qk]``;
            V: ``[pages, h_kv, d_v]`` (fp8 with ``q_scale``/``k_scale``/
            ``v_scale``, else bf16).
        qo_indptr, kv_indptr: per-sequence offsets into Q and the pages;
            ``kv_page_indices`` lists each sequence's pages.
        work_indptr, work_info_set: the schedule.
        max_seqlen_q, softmax_scale, is_causal: the attention's parameters.
        splitData, splitLse: fp32 partial-output and lse scratch.
        output: ``[total_q, h, d_v]`` destination.

    Writes ``output`` (and ``splitData``/``splitLse``) in place and returns
    None.
    """
    _mla_prefill_ps_asm_fwd_binding(
        Q,
        K,
        V,
        qo_indptr,
        kv_indptr,
        kv_page_indices,
        work_indptr,
        work_info_set,
        max_seqlen_q,
        softmax_scale,
        is_causal,
        splitData,
        splitLse,
        output,
        q_scale,
        k_scale,
        v_scale,
    )


class MlaBackend(str, _enum.Enum):
    ASM = "asm"
    FLYDSL_PS1 = "flydsl_ps1"
    OPUS = "opus"
    HK = "hk"
    PS1_FP8_ASM = "ps1_fp8_asm"


class MlaAsmStatus(str, _enum.Enum):
    OK = "ok"
    REMAP_REJECT = "remap_reject"
    NO_KERNEL = "no_kernel"
    NOT_ASM = "not_asm"
    ARCH_NOT_BUILT = "arch_not_built"
    UNKNOWN = "unknown"


@_dataclass(frozen=True)
class MlaDecodeShapeSupport:
    """Result of get_mla_decode_shape_support for one MLA decode shape.

    natively_supported is the planner's native-head rule; native also requires
    fold_factor == 1 and seqlen_fold == 1, i.e. the KV cache is read once.
    fold_factor is the number of 16-head pseudo-batches each request is split
    into, and kernel_num_heads the head count the kernel and reducer see.
    planner_accepts is False where get_mla_metadata_v1 would reject the shape.
    The planner fields and reduce_supported describe the persistent route; with
    persistent=False mla_decode_fwd does not fold and only the asm table
    decides supported.
    supported is True when the selected backend has a kernel for the shape,
    False when it does not, and None when it cannot be determined (opus, HK
    and FlyDSL routes, or a failed asm query); reasons explains every
    False/None. Some routes write no final LSE for a KV split of one, so
    return_lse is False on them: HK always, and gfx1250 stage 1 unless the Q
    head count is 64. HK is also False with causal=False at max_seqlen_qo > 1
    (it always masks) and with round-robin CP, and it ignores q_scale/kv_scale.
    opus is False with cp_world_size > 1 unless Q is fp8 and cp_round_robin.
    Launch-size limits are not checked: the gfx950 non-persistent fp8 64-head
    kernel still raises at launch when kv_split > 1 and
    total_q * kv_split > 32768.
    arch, enable_experimental and flydsl_ps1 echo the values that were used.
    """

    arch: str
    enable_experimental: bool
    flydsl_ps1: bool
    planner: str
    planner_accepts: bool
    natively_supported: bool
    fold_factor: int
    seqlen_fold: int
    native: bool
    kernel_num_heads: int
    reduce_supported: bool
    backend: MlaBackend
    asm_status: MlaAsmStatus
    asm_kernel: str | None
    supported: bool | None
    reasons: tuple[str, ...]


@compile_ops("module_mla_metadata")
def get_mla_decode_head_plan_v1(
    num_heads_k: int,
    num_heads_per_head_k: int,
    max_seqlen_qo: int,
    uni_seqlen_qo: int,
    dtype_q_nope: int,
    dtype_kv_nope: int,
    fast_mode: bool,
    intra_batch_mode: bool,
    arch: str,
    enable_experimental: int,
    flydsl_ps1: int,
    v_head_dim: int,
    page_size: int,
    cp_world_size: int,
    cp_round_robin: bool,
    has_scales: bool,
    use_opus: bool,
    use_ps1_asm: bool,
    gfx1250_b0: bool = False,
) -> tuple[str, bool, bool, int, int, bool, int, int, int, int, bool, int]: ...


@compile_ops("module_mla_metadata")
def mla_reduce_v1_supports(num_heads: int, head_dim: int) -> bool: ...


_MLA_PLANNER_NAMES = ("v1_0", "v1_1", "v1_2")


class _MlaHeadPlanKind(_enum.IntEnum):
    NATIVE = 0
    FOLDED = 1
    ACCEPTED_NON_NATIVE = 2
    UNSUPPORTED = 3


class _MlaBackendId(_enum.IntEnum):
    ASM = 0
    FLYDSL_PS1 = 1
    OPUS = 2
    HK = 3
    PS1_FP8_ASM = 4


class _MlaAsmStatusCode(_enum.IntEnum):
    OK = 0
    REMAP_REJECT = 1
    NO_KERNEL = 2
    ARCH_NOT_BUILT = 3


_MLA_BACKENDS = {
    _MlaBackendId.ASM: MlaBackend.ASM,
    _MlaBackendId.FLYDSL_PS1: MlaBackend.FLYDSL_PS1,
    _MlaBackendId.OPUS: MlaBackend.OPUS,
    _MlaBackendId.HK: MlaBackend.HK,
    _MlaBackendId.PS1_FP8_ASM: MlaBackend.PS1_FP8_ASM,
}
_MLA_ASM_STATUSES = {
    _MlaAsmStatusCode.OK: MlaAsmStatus.OK,
    _MlaAsmStatusCode.REMAP_REJECT: MlaAsmStatus.REMAP_REJECT,
    _MlaAsmStatusCode.NO_KERNEL: MlaAsmStatus.NO_KERNEL,
    _MlaAsmStatusCode.ARCH_NOT_BUILT: MlaAsmStatus.ARCH_NOT_BUILT,
}

_MlaHeadPlan = _namedtuple(
    "_MlaHeadPlan",
    "arch enable_experimental flydsl_ps1 planner plan natively_supported "
    "qk_batch_ratio kernel_num_heads seqlen_fold packed_qo_len_per_wg "
    "reduce_supported backend",
)


def _mla_opus_enabled() -> bool:
    return env_flag_atoi("AITER_MLA_USE_OPUS")


def _mla_ps1_asm_enabled() -> bool:
    # The exported PS1 code objects target gfx1250 B0. On A0, keep the same
    # FlyDSL PS1 plan but JIT the kernel instead of asking the runtime to
    # translate the B0 code object (#7781).
    return env_flag_atoi("AITER_MLA_DECODE_PS1_ASM", "1") and is_gfx1250_asm_supported()


_MLA_SHAPE_DTYPES = {
    torch.float8_e4m3fn: (_aiter_dtype_ids["fp8"], "fp8"),
    torch.float8_e4m3fnuz: (_aiter_dtype_ids["fp8"], "fp8"),
    torch.bfloat16: (_aiter_dtype_ids["bf16"], "bf16"),
    torch.float16: (_aiter_dtype_ids["fp16"], "fp16"),
    torch.int8: (_aiter_dtype_ids["fp8"], "byte"),
    torch.uint8: (_aiter_dtype_ids["fp8"], "byte"),
}


def _mla_asm_only(arch: str, q_dtype: torch.dtype, kv_dtype: torch.dtype) -> bool:
    arch_fp8 = dtypes.defaultDtypes.get(arch, {"fp8": dtypes.fp8})["fp8"]
    return any(
        d in (torch.int8, torch.uint8)
        or (d in (torch.float8_e4m3fn, torch.float8_e4m3fnuz) and d != arch_fp8)
        for d in (q_dtype, kv_dtype)
    )


def _mla_shape_dtype(dtype: torch.dtype) -> tuple[int, str]:
    if not isinstance(dtype, torch.dtype):
        raise TypeError(f"MLA decode dtype must be a torch.dtype, got {dtype!r}")
    try:
        return _MLA_SHAPE_DTYPES[dtype]
    except KeyError:
        raise ValueError(f"unsupported MLA decode dtype: {dtype}") from None


@_functools.cache
def _mla_cpp_gpu_arch(device_index: int) -> str:
    bf16 = _aiter_dtype_ids["bf16"]
    plan = get_mla_decode_head_plan_v1(
        1, 16, 1, 1, bf16, bf16, True, False, "", 0, 0, 512, 1, 1, *(False,) * 4
    )
    if plan[0] == "gfx1250-strict":
        _os.environ.setdefault("AITER_MLA_DECODE_PS1_FLYDSL", "1")
    return plan[0]


def _mla_resolve_arch(arch: str | None) -> str:
    if arch is not None:
        return arch
    return _mla_cpp_gpu_arch(torch.cuda.current_device())


@_functools.lru_cache(maxsize=4096)
def _mla_decode_head_plan_cached(
    num_heads: int,
    max_seqlen_qo: int,
    q_id: int,
    kv_id: int,
    fast_mode: bool,
    intra_batch_mode: bool,
    arch: str,
    enable_experimental: bool,
    flydsl_ps1: bool,
    v_head_dim: int,
    page_size: int,
    cp_world_size: int,
    cp_round_robin: bool,
    has_scales: bool,
    use_opus: bool,
    use_ps1_asm: bool,
    asm_only: bool,
) -> _MlaHeadPlan:
    plan = _MlaHeadPlan(
        *get_mla_decode_head_plan_v1(
            1,
            num_heads,
            max_seqlen_qo,
            max_seqlen_qo,
            q_id,
            kv_id,
            fast_mode,
            intra_batch_mode,
            arch,
            int(enable_experimental),
            int(flydsl_ps1),
            v_head_dim,
            page_size,
            cp_world_size,
            cp_round_robin,
            has_scales,
            use_opus,
            use_ps1_asm,
            # Fixed for the process, so in no plan cache's key.
            not is_gfx1250_a0(),
        )
    )
    return plan._replace(backend=_MlaBackendId.ASM) if asm_only else plan


def _mla_decode_head_plan(
    num_heads: int,
    max_seqlen_qo: int,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    *,
    fast_mode: bool = True,
    intra_batch_mode: bool = False,
    page_size: int = 1,
    cp_world_size: int = 1,
    cp_round_robin: bool = False,
    has_scales: bool = True,
    use_opus: bool | None = None,
    use_ps1_asm: bool | None = None,
    v_head_dim: int = 512,
    arch: str | None = None,
    enable_experimental: bool | None = None,
    flydsl_ps1: bool | None = None,
) -> _MlaHeadPlan:
    # mla_decode_fwd calls this on every eager step: resolve the env flags and
    # the arch here and leave everything else to one cache lookup.
    return _mla_decode_head_plan_by_dtype(
        int(num_heads),
        int(max_seqlen_qo),
        q_dtype,
        kv_dtype,
        bool(fast_mode),
        bool(intra_batch_mode),
        _mla_resolve_arch(arch),
        (
            env_flag_atoi("AITER_ENABLE_EXPERIMENTAL")
            if enable_experimental is None
            else bool(enable_experimental)
        ),
        (
            env_flag_atoi("AITER_MLA_DECODE_PS1_FLYDSL")
            if flydsl_ps1 is None
            else bool(flydsl_ps1)
        ),
        int(v_head_dim),
        int(page_size),
        int(cp_world_size),
        bool(cp_round_robin),
        bool(has_scales),
        _mla_opus_enabled() if use_opus is None else bool(use_opus),
        _mla_ps1_asm_enabled() if use_ps1_asm is None else bool(use_ps1_asm),
    )


@_functools.lru_cache(maxsize=4096)
def _mla_decode_head_plan_by_dtype(
    num_heads: int,
    max_seqlen_qo: int,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    fast_mode: bool,
    intra_batch_mode: bool,
    arch: str,
    enable_experimental: bool,
    flydsl_ps1: bool,
    v_head_dim: int,
    page_size: int,
    cp_world_size: int,
    cp_round_robin: bool,
    has_scales: bool,
    use_opus: bool,
    use_ps1_asm: bool,
) -> _MlaHeadPlan:
    q_id = _MLA_SHAPE_DTYPES.get(q_dtype, _MLA_SHAPE_DTYPES[torch.uint8])[0]
    kv_id = _MLA_SHAPE_DTYPES.get(kv_dtype, _MLA_SHAPE_DTYPES[torch.uint8])[0]
    asm_only = any(
        d not in _MLA_SHAPE_DTYPES for d in (q_dtype, kv_dtype)
    ) or _mla_asm_only(arch, q_dtype, kv_dtype)
    return _mla_decode_head_plan_cached(
        num_heads,
        max_seqlen_qo,
        q_id,
        kv_id,
        fast_mode,
        intra_batch_mode,
        arch,
        enable_experimental,
        flydsl_ps1,
        v_head_dim,
        page_size,
        cp_world_size,
        cp_round_robin,
        has_scales,
        use_opus,
        use_ps1_asm,
        asm_only,
    )


def _mla_decode_launch_plan(
    num_heads: int,
    max_seqlen_qo: int,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    fast_mode: bool,
    intra_batch_mode: bool,
    page_size: int,
    cp_world_size: int,
    cp_round_robin: bool,
    has_scales: bool,
) -> tuple[_MlaHeadPlan, int]:
    """mla_decode_fwd's persistent gate: the head plan and the split bound.

    It runs on every eager step, so it reads the env flags as raw strings and
    leaves parsing, the arch and both C++ rules to one cache lookup. PS1 code
    objects and queries of several qo tiles additionally use the process-wide
    gfx1250 stepping gate.
    """
    _mla_cpp_gpu_arch(torch.cuda.current_device())
    env = _os.environ
    return _mla_decode_launch_plan_cached(
        num_heads,
        max_seqlen_qo,
        q_dtype,
        kv_dtype,
        fast_mode,
        intra_batch_mode,
        page_size,
        cp_world_size,
        cp_round_robin,
        has_scales,
        torch.cuda.current_device(),
        env.get("AITER_ENABLE_EXPERIMENTAL", ""),
        env.get("AITER_MLA_DECODE_PS1_FLYDSL", ""),
        env.get("AITER_MLA_USE_OPUS", ""),
        "1" if _mla_ps1_asm_enabled() else "0",
    )


@_functools.lru_cache(maxsize=4096)
def _mla_decode_launch_plan_cached(
    num_heads: int,
    max_seqlen_qo: int,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    fast_mode: bool,
    intra_batch_mode: bool,
    page_size: int,
    cp_world_size: int,
    cp_round_robin: bool,
    has_scales: bool,
    device_index: int,
    experimental: str,
    flydsl_ps1: str,
    use_opus: str,
    use_ps1_asm: str,
) -> tuple[_MlaHeadPlan, int]:
    arch = _mla_cpp_gpu_arch(device_index)
    plan = _mla_decode_head_plan(
        num_heads,
        max_seqlen_qo,
        q_dtype,
        kv_dtype,
        fast_mode=fast_mode,
        intra_batch_mode=intra_batch_mode,
        page_size=page_size,
        cp_world_size=cp_world_size,
        cp_round_robin=cp_round_robin,
        has_scales=has_scales,
        use_opus=_atoi_flag(use_opus),
        use_ps1_asm=_atoi_flag(use_ps1_asm),
        arch=arch,
        enable_experimental=_atoi_flag(experimental),
        flydsl_ps1=_atoi_flag(flydsl_ps1),
    )
    # A byte KV buffer (3-buffer layout) is sized as fp8, like its callers do.
    if kv_dtype in (torch.int8, torch.uint8):
        kv_dtype = dtypes.fp8
    occupancy = _mla_decode_fwd_occupancy_cached(
        arch,
        _atoi_flag(experimental),
        num_heads,
        max_seqlen_qo,
        MlaVersion.V32.value,
        q_dtype,
        q_dtype,
        kv_dtype,
        kv_dtype,
    )
    return plan, get_cu_num() * occupancy


@_functools.lru_cache(maxsize=1)
def _mla_asm_query_lib() -> Any:
    import ctypes

    from ..jit.core import build_ctypes_module

    lib = ctypes.CDLL(build_ctypes_module("module_mla_asm"))
    out_args = [ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p]
    lib.mla_decode_asm_query.argtypes = (
        [ctypes.c_char_p] * 3 + [ctypes.c_int] * 8 + out_args
    )
    lib.mla_ps1_fp8_asm_query.argtypes = (
        [ctypes.c_char_p] + [ctypes.c_int] * 5 + out_args
    )
    for fn in (lib.mla_decode_asm_query, lib.mla_ps1_fp8_asm_query):
        fn.restype = ctypes.c_int
    err = getattr(lib, "aiter_get_last_error", None)
    if err is not None:
        err.argtypes = []
        err.restype = ctypes.c_char_p
    return lib


def _mla_asm_query_call(name: str, *args: bytes | int) -> tuple[int, str]:
    import ctypes

    lib = _mla_asm_query_lib()
    buf = ctypes.create_string_buffer(256)
    packed = getattr(lib, name)(*args, buf, len(buf), None)
    if packed < 0:
        err = getattr(lib, "aiter_get_last_error", None)
        msg = err() if err is not None else None
        raise RuntimeError((msg.decode() if msg else None) or f"{name} failed")
    return packed, buf.value.decode()


def mla_decode_asm_query(
    arch: str,
    q_type: str,
    kv_type: str,
    num_heads: int,
    nhead_kv: int,
    max_seqlen_q: int,
    persistent: bool,
    causal: bool,
    has_lse: bool,
    has_cprr: bool,
    page_size: int = 1,
) -> tuple[int, int, int, str]:
    packed, kernel = _mla_asm_query_call(
        "mla_decode_asm_query",
        arch.encode(),
        q_type.encode(),
        kv_type.encode(),
        num_heads,
        nhead_kv,
        max_seqlen_q,
        int(persistent),
        int(causal),
        int(has_lse),
        int(has_cprr),
        page_size,
    )
    return packed & 0xFF, (packed >> 8) & 0xFF, (packed >> 16) & 0xFF, kernel


def mla_ps1_fp8_asm_query(
    arch: str,
    num_heads: int,
    max_seqlen_q: int,
    causal: bool,
    has_lse: bool,
    has_cprr: bool,
) -> tuple[int, str]:
    return _mla_asm_query_call(
        "mla_ps1_fp8_asm_query",
        arch.encode(),
        num_heads,
        max_seqlen_q,
        int(causal),
        int(has_lse),
        int(has_cprr),
    )


@_functools.lru_cache(maxsize=4096)
def _get_mla_decode_shape_support_cached(
    num_heads: int,
    max_seqlen_qo: int,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    v_head_dim: int,
    return_lse: bool,
    causal: bool,
    persistent: bool,
    cp_world_size: int,
    cp_round_robin: bool,
    page_size: int,
    fast_mode: bool,
    intra_batch_mode: bool,
    arch: str,
    enable_experimental: bool,
    flydsl_ps1: bool,
    use_opus: bool,
    use_ps1_asm: bool,
) -> MlaDecodeShapeSupport:
    q_id, q_type = _mla_shape_dtype(q_dtype)
    kv_id, kv_type = _mla_shape_dtype(kv_dtype)
    p = _mla_decode_head_plan_cached(
        num_heads,
        max_seqlen_qo,
        q_id,
        kv_id,
        fast_mode,
        intra_batch_mode,
        arch,
        enable_experimental,
        flydsl_ps1,
        v_head_dim,
        page_size,
        cp_world_size,
        cp_round_robin,
        True,
        use_opus,
        use_ps1_asm,
        _mla_asm_only(arch, q_dtype, kv_dtype),
    )
    planner = _MLA_PLANNER_NAMES[p.planner]
    planner_accepts = p.plan != _MlaHeadPlanKind.UNSUPPORTED
    reasons = []

    backend = _MLA_BACKENDS[p.backend] if persistent else MlaBackend.ASM
    asm_route = backend in (MlaBackend.ASM, MlaBackend.PS1_FP8_ASM)
    ps1_folded = backend in (MlaBackend.FLYDSL_PS1, MlaBackend.PS1_FP8_ASM) and (
        p.qk_batch_ratio != 1 or p.seqlen_fold != 1
    )
    asm_heads = (
        p.kernel_num_heads if persistent and backend is MlaBackend.ASM else num_heads
    )
    asm_status, asm_kernel = MlaAsmStatus.NOT_ASM, None
    # Stage 1 picks its cprr kernel from g_kv_indptr, PS1 from cp_world_size > 1.
    cprr = cp_round_robin if backend is MlaBackend.ASM else cp_world_size > 1
    if asm_route:
        try:
            if backend is MlaBackend.ASM:
                code, gqa, qlen, kernel = mla_decode_asm_query(
                    arch,
                    q_type,
                    kv_type,
                    asm_heads,
                    1,
                    max_seqlen_qo,
                    persistent,
                    causal,
                    return_lse,
                    cprr,
                    page_size,
                )
            else:
                code, kernel = mla_ps1_fp8_asm_query(
                    arch, asm_heads, max_seqlen_qo, causal, return_lse, cprr
                )
                gqa, qlen = asm_heads, max_seqlen_qo
            asm_status = _MLA_ASM_STATUSES.get(code, MlaAsmStatus.UNKNOWN)
            if asm_status is MlaAsmStatus.UNKNOWN:
                reasons.append(f"asm status code {code} unrecognised")
        except Exception as e:  # noqa: BLE001
            asm_status, gqa, qlen, kernel = MlaAsmStatus.UNKNOWN, 0, 0, ""
            reasons.append(f"asm query failed: {e}")
        if asm_status is MlaAsmStatus.OK:
            asm_kernel = kernel
        elif asm_status is not MlaAsmStatus.UNKNOWN:
            reasons.append(
                f"{backend.value} {asm_status.value} on {arch}: q={q_type} kv={kv_type} "
                f"heads={asm_heads} qlen={max_seqlen_qo} (table gqa={gqa} "
                f"qseqlen={qlen}) persistent={int(persistent)} "
                f"causal={int(causal)} lse={int(return_lse)} cprr={int(cprr)}"
            )
    a0_blocked = (
        backend is MlaBackend.ASM
        and arch == "gfx1250"
        and not is_gfx1250_asm_supported()
    )
    if a0_blocked:
        reasons.append("gfx1250 A0: the shipped stage-1 asm needs B0+")

    if persistent and not planner_accepts:
        reasons.insert(
            0,
            f"planner {planner} rejects {num_heads} heads on {arch} "
            f"(max_seqlen_qo={max_seqlen_qo}, {q_type}/{kv_type})",
        )
    if persistent and not p.reduce_supported:
        reasons.append(
            f"mla_reduce_v1 has no ({p.kernel_num_heads} heads, "
            f"head_dim {v_head_dim}) case"
        )
    # The stage-1 asm kernels and opus_mla_decode_fwd are built for the 512-element
    # MLA latent row, however many reduce cases exist for other head dims (those
    # serve prefill).
    bad_v_dim = (asm_route or backend is MlaBackend.OPUS) and v_head_dim != 512
    if bad_v_dim:
        kernels = (
            "opus_mla_decode_fwd only supports"
            if backend is MlaBackend.OPUS
            else f"{backend.value} decode kernels only support"
        )
        reasons.append(f"{kernels} v_head_dim 512, got {v_head_dim}")
    if ps1_folded:
        reasons.append(
            f"{backend.value} kernels read unfolded heads; planner {planner} folds "
            f"{num_heads} heads {p.qk_batch_ratio * p.seqlen_fold}x"
        )
    hk_problems = []
    if backend is MlaBackend.HK:
        if return_lse:
            hk_problems.append("writes no final LSE for work that is not split")
        if not causal and max_seqlen_qo > 1:
            hk_problems.append("always applies the causal mask")
        if cp_round_robin:
            hk_problems.append("takes no g_kv_indptr (round-robin CP)")
        reasons.extend(f"hk_mla_v32_decode_fwd {r}" for r in hk_problems)
        reasons.append("hk_mla_v32_decode_fwd ignores q_scale and kv_scale")
    opus_problems = []
    if backend is MlaBackend.OPUS and cp_world_size > 1:
        if q_type != "fp8":
            opus_problems.append("runs round-robin CP in the fp8 builds only")
        if not cp_round_robin:
            opus_problems.append("needs g_kv_indptr when cp_world_size > 1")
        reasons.extend(f"opus_mla_decode_fwd {r}" for r in opus_problems)

    if (
        (persistent and not planner_accepts)
        or (persistent and not p.reduce_supported)
        or bad_v_dim
        or ps1_folded
        or hk_problems
        or opus_problems
        or a0_blocked
        or (asm_route and asm_status not in (MlaAsmStatus.OK, MlaAsmStatus.UNKNOWN))
    ):
        supported = False
    elif asm_route and asm_status is MlaAsmStatus.OK:
        supported = True
    else:
        supported = None
        if not asm_route:
            reasons.append(f"{backend.value} backend has no availability table")

    return MlaDecodeShapeSupport(
        arch=arch,
        enable_experimental=enable_experimental,
        flydsl_ps1=flydsl_ps1,
        planner=planner,
        planner_accepts=planner_accepts,
        natively_supported=p.natively_supported,
        fold_factor=p.qk_batch_ratio,
        seqlen_fold=p.seqlen_fold,
        native=p.natively_supported and p.qk_batch_ratio == 1 and p.seqlen_fold == 1,
        kernel_num_heads=p.kernel_num_heads,
        reduce_supported=p.reduce_supported,
        backend=backend,
        asm_status=asm_status,
        asm_kernel=asm_kernel,
        supported=supported,
        reasons=tuple(reasons),
    )


def get_mla_decode_shape_support(
    num_heads: int,
    max_seqlen_qo: int,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    *,
    num_heads_k: int = 1,
    v_head_dim: int = 512,
    return_lse: bool = False,
    causal: bool = True,
    persistent: bool = True,
    cp_world_size: int = 1,
    cp_round_robin: bool = False,
    page_size: int = 1,
    fast_mode: bool = True,
    intra_batch_mode: bool = False,
    arch: str | None = None,
    enable_experimental: bool | None = None,
    flydsl_ps1: bool | None = None,
) -> MlaDecodeShapeSupport:
    """Report how mla_decode_fwd will run an MLA decode shape, without launching.

    The answer comes from the same C++ rules the metadata planner, the reducer
    and the asm dispatch use: whether num_heads is native or folded into 16-head
    pseudo-batches, which backend is selected, and whether a kernel exists.

    num_heads is the Q head count per rank as passed to mla_decode_fwd (after any
    DCP gather) and max_seqlen_qo the per-request query length (>= 1). The
    keyword arguments describe the call the caller will make: cp_world_size is
    mla_decode_fwd's cp_world_size, cp_round_robin is True when it is given
    g_kv_indptr, and persistent is True when it is given work_meta_data. fp8 Q is
    assumed to come with q_scale and kv_scale. Only kv_layout="token_major" (the
    default) is described, not the gfx1250 kv_shuffled layouts.
    persistent=True describes the persistent route. With num_kv_splits=None,
    mla_decode_fwd runs gfx950 bf16 16-head single-token decode non-persistent
    at batch >= AITER_MLA_DECODE_PERSISTENT_MAX_BATCH; persistent=False
    describes that route.
    arch=None uses the current device's arch; an explicit arch needs no device,
    but asm availability is only known for arches compiled into the build.
    enable_experimental and flydsl_ps1 default to the AITER_ENABLE_EXPERIMENTAL
    and AITER_MLA_DECODE_PS1_FLYDSL env vars. Results are cached; call
    get_mla_decode_shape_support.cache_clear() after changing env vars.

    Raises TypeError for a non-int count or a non-torch.dtype, and ValueError
    for num_heads < 1, max_seqlen_qo < 1, num_heads_k != 1, cp_world_size < 1
    or an unsupported dtype.
    """

    def _as_int(name: str, value: object) -> int:
        if isinstance(value, bool):
            raise TypeError(f"{name} must be an int, got {value!r}")
        try:
            return _operator.index(value)
        except TypeError:
            raise TypeError(f"{name} must be an int, got {value!r}") from None

    num_heads = _as_int("num_heads", num_heads)
    max_seqlen_qo = _as_int("max_seqlen_qo", max_seqlen_qo)
    num_heads_k = _as_int("num_heads_k", num_heads_k)
    v_head_dim = _as_int("v_head_dim", v_head_dim)
    page_size = _as_int("page_size", page_size)
    cp_world_size = _as_int("cp_world_size", cp_world_size)
    if num_heads < 1:
        raise ValueError(f"num_heads must be >= 1, got {num_heads}")
    if max_seqlen_qo < 1:
        raise ValueError(f"max_seqlen_qo must be >= 1, got {max_seqlen_qo}")
    if num_heads_k != 1:
        raise ValueError(
            f"num_heads_k must be 1 (asm MLA decode requires it), got {num_heads_k}"
        )
    if cp_world_size < 1:
        raise ValueError(f"cp_world_size must be >= 1, got {cp_world_size}")
    _mla_shape_dtype(q_dtype)
    _mla_shape_dtype(kv_dtype)
    return _get_mla_decode_shape_support_cached(
        num_heads,
        max_seqlen_qo,
        q_dtype,
        kv_dtype,
        v_head_dim,
        bool(return_lse),
        bool(causal),
        bool(persistent),
        cp_world_size,
        bool(cp_round_robin),
        page_size,
        bool(fast_mode),
        bool(intra_batch_mode),
        _mla_resolve_arch(arch),
        (
            env_flag_atoi("AITER_ENABLE_EXPERIMENTAL")
            if enable_experimental is None
            else bool(enable_experimental)
        ),
        (
            env_flag_atoi("AITER_MLA_DECODE_PS1_FLYDSL")
            if flydsl_ps1 is None
            else bool(flydsl_ps1)
        ),
        _mla_opus_enabled(),
        _mla_ps1_asm_enabled(),
    )


get_mla_decode_shape_support.cache_clear = (  # type: ignore[attr-defined]
    _get_mla_decode_shape_support_cached.cache_clear
)

# Head counts get_mla_decode_num_heads pads to. Source of truth: the widths the
# decode backends are built for (per-arch asm tables, FlyDSL / OPUS kernels).
MLA_DECODE_KERNEL_HEAD_COUNTS = (16, 32, 64, 96, 128)

# JIT routes (no availability table) whose supported=None counts as running.
# HK is left out: it ignores q_scale and kv_scale.
_MLA_DECODE_JIT_BACKENDS_THAT_RUN = (MlaBackend.FLYDSL_PS1, MlaBackend.OPUS)


def get_mla_decode_num_heads(
    num_heads: int,
    max_seqlen_qo: int,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    **kwargs,
) -> int | None:
    """The first of num_heads and the wider MLA_DECODE_KERNEL_HEAD_COUNTS that runs.

    For a caller that pads its query heads (e.g. a DCP gather). Each candidate
    goes through get_mla_decode_shape_support with kwargs, which must describe
    the call the caller will make (return_lse, cp_world_size, ...). It runs if
    supported is True, or None on a FlyDSL PS1 / OPUS route. None if no
    candidate up to 128 runs.

    "Runs" is the shape rules' answer with their limits (MlaDecodeShapeSupport);
    nothing is launched. Narrower counts some arches accept (gfx950 fp8: 8 and
    12 heads) are not tried, and fewer heads are not always faster: on a gfx1250
    B0, 32 or 64 heads with a query of more than 128 head-rows (64 x 4 tokens)
    can lose to 96 heads at small batches or short KV. Such a query runs, up to 8
    tokens, but counts here only with AITER_MLA_DECODE_PS1_TILED_Q=1. That switch
    is temporary: remove it once 64 heads is no slower than 96 at batch 8 to 64.
    """
    tiled_query = env_flag_atoi("AITER_MLA_DECODE_PS1_TILED_Q")
    for heads in sorted(
        {num_heads, *(n for n in MLA_DECODE_KERNEL_HEAD_COUNTS if n > num_heads)}
    ):
        s = get_mla_decode_shape_support(
            heads, max_seqlen_qo, q_dtype, kv_dtype, **kwargs
        )
        if (
            not tiled_query
            and s.backend is MlaBackend.FLYDSL_PS1
            and heads <= 64
            and heads * max_seqlen_qo > 128
        ):
            continue
        if s.supported or (
            s.supported is None
            and s.asm_status is MlaAsmStatus.NOT_ASM
            and s.backend in _MLA_DECODE_JIT_BACKENDS_THAT_RUN
        ):
            return heads
    return None


@compile_ops("module_mla_metadata")
def mla_metadata_cluster_multiplier_v1(
    arch: str,
    enable_experimental: int,
    num_heads: int,
    max_seqlen_qo: int,
    mla_version: int,
    dtype_q_nope: int,
    dtype_q_rope: int,
    dtype_kv_nope: int,
    dtype_kv_rope: int,
) -> int: ...


def _mla_metadata_dtype_id(dtype: torch.dtype) -> int:
    if dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
        return _aiter_dtype_ids["fp8"]
    return _torch_to_aiter_dtype.get(dtype, _aiter_dtype_ids["u8"])


@_functools.lru_cache(maxsize=1024)
def _mla_decode_fwd_occupancy_cached(
    arch: str,
    enable_experimental: bool,
    num_head_qo: int,
    max_seqlen_qo: int,
    mla_version: int,
    *dtypes_: torch.dtype,
) -> int:
    return mla_metadata_cluster_multiplier_v1(
        arch,
        int(enable_experimental),
        num_head_qo,
        max_seqlen_qo,
        mla_version,
        *map(_mla_metadata_dtype_id, dtypes_),
    )


def get_mla_decode_fwd_occupancy(
    num_head_qo: int,
    max_seqlen_qo: int,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    mla_version: int | MlaVersion = MlaVersion.V32.value,
    q_rope_dtype: torch.dtype | None = None,
    kv_rope_dtype: torch.dtype | None = None,
) -> int:
    """Occupancy of the HK MLA decode fwd kernel that will be dispatched for
    these (num_head_qo, max_seqlen_qo, dtypes). The m16x4 kernel (gfx950 +
    fp8/fp8, 64 q-tokens per tile, gated on AITER_ENABLE_EXPERIMENTAL) runs at
    occupancy=2; all other kernels run at occupancy=1.

    mla_version and the rope dtypes select the dtype rule (V32: all fp8; V40:
    fp8 nope with bf16 rope); the rope dtypes default to the nope dtypes.

    Used wherever code must agree with the metadata kernel's cluster count
    (which is `multiProcessorCount * occupancy / num_heads_k`):
      - get_mla_metadata_info_v1 (buffer sizing)
      - mla_decode_fwd (per-tile num_kv_splits upper bound for the reduce)
      - C++ metadata, via mla_metadata_cluster_multiplier in
        csrc/include/mla_decode_shape.h
    """
    return _mla_decode_fwd_occupancy_cached(
        _mla_resolve_arch(None),
        env_flag_atoi("AITER_ENABLE_EXPERIMENTAL"),
        int(num_head_qo),
        int(max_seqlen_qo),
        int(getattr(mla_version, "value", mla_version)),
        q_dtype,
        q_dtype if q_rope_dtype is None else q_rope_dtype,
        kv_dtype,
        kv_dtype if kv_rope_dtype is None else kv_rope_dtype,
    )


def get_mla_decode_fwd_max_splits(
    num_head_qo: int,
    max_seqlen_qo: int,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    mla_version: int = MlaVersion.V32.value,
    q_rope_dtype: torch.dtype | None = None,
    kv_rope_dtype: torch.dtype | None = None,
) -> int:
    """Upper bound on per-tile num_splits produced by the metadata kernel for
    the HK MLA decode fwd dispatch. Equals `cu_num * occupancy` (num_heads_k=1
    is assumed, matching the only configuration the HK kernels support). This
    is the value `mla_reduce_v1` needs for its LDS layout so
    `p_lds_reduce_partial_map` is sized to fit every split the fwd kernel can
    emit.
    """
    occupancy = get_mla_decode_fwd_occupancy(
        num_head_qo,
        max_seqlen_qo,
        q_dtype,
        kv_dtype,
        mla_version=mla_version,
        q_rope_dtype=q_rope_dtype,
        kv_rope_dtype=kv_rope_dtype,
    )
    return get_cu_num() * occupancy


def _mla_metadata_head_plan(
    num_head_qo: int,
    max_seqlen_qo: int,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    fast_mode: bool,
    intra_batch_mode: bool,
) -> _MlaHeadPlan:
    return _mla_decode_head_plan_cached(
        int(num_head_qo),
        max(1, int(max_seqlen_qo)),
        _mla_metadata_dtype_id(q_dtype),
        _mla_metadata_dtype_id(kv_dtype),
        bool(fast_mode),
        bool(intra_batch_mode),
        _mla_resolve_arch(None),
        env_flag_atoi("AITER_ENABLE_EXPERIMENTAL"),
        env_flag_atoi("AITER_MLA_DECODE_PS1_FLYDSL"),
        512,
        1,
        1,
        False,
        True,
        False,
        False,
        False,
    )


def _mla_legacy_max_qo_tiles_per_batch(
    max_seqlen_qo: int,
    num_head_qo: int,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    is_sparse: bool,
    fast_mode: bool,
) -> int:
    effective_seqlen_qo = 1 if is_sparse else max_seqlen_qo
    packed_qo_len = effective_seqlen_qo * num_head_qo
    max_qo_tiles_per_batch = math.ceil(packed_qo_len / 16)

    if (
        get_gfx() == "gfx950"
        and q_dtype == dtypes.bf16
        and kv_dtype == dtypes.bf16
        and packed_qo_len >= 64
        and num_head_qo <= 64
        and (packed_qo_len < 128 or num_head_qo == 48)
    ) or (
        get_gfx() == "gfx950"
        and q_dtype == dtypes.fp8
        and kv_dtype == dtypes.fp8
        and (num_head_qo == 32)
        and (effective_seqlen_qo == 3)
    ):
        if num_head_qo * 2 > 64:
            # e.g. nhead=48: C++ does  `return seqlen_qo`  (not ceil)
            max_qo_tiles_per_batch = effective_seqlen_qo
        else:
            max_qo_tiles_per_batch = math.ceil(packed_qo_len / 64)
    elif (
        num_head_qo == 16
        or (
            get_gfx() == "gfx942"
            and num_head_qo == 128
            and kv_dtype == dtypes.fp8
            and q_dtype == dtypes.fp8
        )
        or (
            get_gfx() == "gfx942"
            and num_head_qo in (16, 32, 64)
            and num_head_qo * effective_seqlen_qo == 128
            and kv_dtype == dtypes.fp8
            and q_dtype == dtypes.fp8
            and is_experimental_enabled()
        )
        or (
            get_gfx() == "gfx950"
            and kv_dtype == dtypes.fp8
            and q_dtype == dtypes.fp8
            and (
                (num_head_qo == 32 and effective_seqlen_qo == 4)
                or (num_head_qo == 64)
                or (num_head_qo == 128)
            )
        )
        or (
            # Sparse sizing returns before the shared head plan is applied.
            # Reserve four PS1 QH16 tiles there; dense sizing already covers the
            # fold through the plan, so keep its smaller legacy estimate.
            (get_gfx() == "gfx950" or (get_gfx() == "gfx942" and not is_sparse))
            and num_head_qo == 64
            and q_dtype == dtypes.fp8
            and kv_dtype == dtypes.fp8
            and effective_seqlen_qo == 1
        )
        or (
            # The planner's FlyDSL PS1 gate at one token; it tests max_seqlen_qo
            # rather than the sparse-collapsed length. The planner also leaves
            # longer queries of 32 and 64 heads unfolded, up to 128 head-rows on an
            # A0 and up to 8 tokens on a B0. Dense sizing reads that from the plan;
            # sparse sizing keeps the larger 16-head estimate, which holds a dense
            # plan of the same step too.
            get_gfx() in ("gfx1250", "gfx1250-strict")
            and env_flag_atoi("AITER_MLA_DECODE_PS1_FLYDSL")
            and q_dtype == dtypes.fp8
            and kv_dtype == dtypes.fp8
            and num_head_qo in (32, 64, 128)
            and max_seqlen_qo == 1
        )
    ):
        max_qo_tiles_per_batch = math.ceil(packed_qo_len / 128)
    elif (
        (
            get_gfx() == "gfx950"
            and (packed_qo_len >= 128 or num_head_qo > 64)
            and kv_dtype == dtypes.bf16
            and q_dtype == dtypes.bf16
            and num_head_qo != 48
        )
        or (
            get_gfx() == "gfx950"
            and q_dtype == dtypes.fp8
            and kv_dtype == dtypes.fp8
            and num_head_qo == 96
            and effective_seqlen_qo <= 6
        )
        or (
            get_gfx() == "gfx950"
            and q_dtype == dtypes.fp8
            and kv_dtype == dtypes.fp8
            and num_head_qo == 12
            and packed_qo_len <= 128
            and fast_mode
        )
        or (
            get_gfx() in ("gfx1250", "gfx1250-strict")
            and env_flag_atoi("AITER_MLA_DECODE_PS1_FLYDSL")
            and q_dtype == dtypes.fp8
            and kv_dtype == dtypes.fp8
            and num_head_qo == 96
        )
    ):
        if num_head_qo * 2 > 128:
            max_qo_tiles_per_batch = effective_seqlen_qo
        else:
            max_qo_tiles_per_batch = math.ceil(packed_qo_len / 128)

    return max_qo_tiles_per_batch


def get_mla_metadata_info_v1(
    batch_size: int,
    max_seqlen_qo: int,
    num_head_qo: int,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    is_sparse: bool,
    fast_mode: bool = True,
    num_kv_splits: int = 32,
    intra_batch_mode: bool = False,
    max_split_per_batch: int = -1,
):
    """
    Returns:
        1. Shape of work_metadata_ptrs followed by its scalar type.
        2. Shape of work_indptr followed by its scalar type.
        3. Shape of work_info_set followed by its scalar type.
        4. Shape of reduce_indptr followed by its scalar type.
        5. Shape of reduce_final_map followed by its scalar type.
        6. Shape of reduce_partial_map followed by its scalar type.
    """
    # Sizing is a pure function of the arguments, the arch, two env flags and the
    # gfx1250 stepping, which is fixed for the process; cache it, since callers
    # can ask on every step.
    return _mla_metadata_info_v1_cached(
        int(batch_size),
        int(max_seqlen_qo),
        int(num_head_qo),
        q_dtype,
        kv_dtype,
        bool(is_sparse),
        bool(fast_mode),
        None if num_kv_splits is None else int(num_kv_splits),
        bool(intra_batch_mode),
        None if max_split_per_batch is None else int(max_split_per_batch),
        _mla_resolve_arch(None),
        env_flag_atoi("AITER_ENABLE_EXPERIMENTAL"),
        env_flag_atoi("AITER_MLA_DECODE_PS1_FLYDSL"),
    )


@_functools.lru_cache(maxsize=1024)
def _mla_metadata_info_v1_cached(
    batch_size: int,
    max_seqlen_qo: int,
    num_head_qo: int,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    is_sparse: bool,
    fast_mode: bool,
    num_kv_splits: int,
    intra_batch_mode: bool,
    max_split_per_batch: int,
    _arch: str,
    _enable_experimental: bool,
    _flydsl_ps1: bool,
):
    if is_sparse or num_head_qo < 1:
        assert num_head_qo % 4 == 0
    max_splits = get_mla_decode_fwd_max_splits(
        num_head_qo, max_seqlen_qo, q_dtype, kv_dtype
    )
    sizes = _functools.partial(
        _mla_metadata_info_sizes,
        max_splits=max_splits,
        fast_mode=fast_mode,
        num_kv_splits=num_kv_splits,
        intra_batch_mode=intra_batch_mode,
        max_split_per_batch=max_split_per_batch,
    )
    legacy_tiles = None
    if num_head_qo % 4 == 0:
        legacy_tiles = _mla_legacy_max_qo_tiles_per_batch(
            max_seqlen_qo=max_seqlen_qo,
            num_head_qo=num_head_qo,
            q_dtype=q_dtype,
            kv_dtype=kv_dtype,
            is_sparse=is_sparse,
            fast_mode=fast_mode,
        )

    if is_sparse:
        return sizes(batch_size * max_seqlen_qo, legacy_tiles)
    if num_head_qo < 1:
        return sizes(batch_size, legacy_tiles)

    plan = _mla_metadata_head_plan(
        num_head_qo=num_head_qo,
        max_seqlen_qo=max_seqlen_qo,
        q_dtype=q_dtype,
        kv_dtype=kv_dtype,
        fast_mode=fast_mode,
        intra_batch_mode=intra_batch_mode,
    )
    if plan.plan == _MlaHeadPlanKind.UNSUPPORTED:
        assert num_head_qo % 4 == 0
    if plan.kernel_num_heads * 2 > plan.packed_qo_len_per_wg:
        max_qo_tiles_per_batch = max_seqlen_qo
    else:
        max_qo_tiles_per_batch = math.ceil(
            max_seqlen_qo * plan.kernel_num_heads / plan.packed_qo_len_per_wg
        )
    planned = sizes(
        batch_size * plan.qk_batch_ratio, max_qo_tiles_per_batch, v12_intra=True
    )
    # The legacy estimate takes a FlyDSL PS1 shape it does not list as folded to
    # 16 heads, e.g. 16 tiles a request for the two of 64 heads x 4 tokens.
    # An A0 keeps it: nothing has run there with less.
    unfolded_ps1 = (
        _flydsl_ps1
        and fast_mode
        and _arch == "gfx1250"
        and not is_gfx1250_a0()
        and plan.natively_supported
    )
    if legacy_tiles is None or unfolded_ps1:
        return planned
    return tuple(
        (_mla_max_shape(a[0], b[0]), a[1])
        for a, b in zip(planned, sizes(batch_size, legacy_tiles))
    )


def _mla_max_shape(
    a: int | tuple[int, ...], b: int | tuple[int, ...]
) -> int | tuple[int, ...]:
    if isinstance(a, tuple):
        return tuple(max(x, y) for x, y in zip(a, b))
    return max(a, b)


def _mla_metadata_info_sizes(
    batch_size: int,
    max_qo_tiles_per_batch: int,
    max_splits: int,
    fast_mode: bool,
    num_kv_splits: int,
    intra_batch_mode: bool,
    max_split_per_batch: int,
    v12_intra: bool = False,
) -> tuple[tuple[int | tuple[int, ...], torch.dtype], ...]:
    tile_cnt = batch_size * max_qo_tiles_per_batch

    if fast_mode:
        max_work = (batch_size + max_splits - 1) * max_qo_tiles_per_batch
        max_split_tiles = (
            min(batch_size + max_splits - 1, (max_splits - 1) * 2)
            * max_qo_tiles_per_batch
        )
    else:
        max_work = tile_cnt * max_splits
        max_split_tiles = tile_cnt * max_splits

    # Metadata's global split cap is `min(cu_num, max_split_per_batch * batch_size)`
    # (see csrc/kernels/mla/metadata/v1_2_device.cuh:560-562). This is a GLOBAL
    # budget shared across all tiles, so the total number of partial reduce
    # entries is bounded by the base tiles (one per tile) plus at most the global
    # split budget of EXTRA splits distributed across them:
    #     reduce_partial_map <= tile_cnt + per_tile_cap
    # The previous `tile_cnt * per_tile_cap` assumed every tile could individually
    # absorb the whole global budget simultaneously, which the shared budget
    # forbids. With cudagraph batch_size >> cu_num that product collapsed to
    # tile_cnt * cu_num (e.g. 512 * 256 = 131072), and aiter mla_decode_fwd sizes
    # its fp32 `logits` from reduce_partial_map.size(0) -> ~32 GiB OOM at capture.
    if max_split_per_batch > 0:
        per_tile_cap = min(max_splits, max_split_per_batch * batch_size)
        max_split_tiles = max(max_split_tiles, tile_cnt + per_tile_cap)

    if not intra_batch_mode:
        return (
            ((2), torch.uint64),  # work_metadata_ptrs
            ((max_splits + 1), torch.int32),  # work_indptr
            ((max_work, 8), torch.int32),  # work_info_set
            ((tile_cnt + 1), torch.int32),  # reduce_indptr
            ((tile_cnt, 2), torch.int32),  # reduce_final_map
            (max_split_tiles, torch.int32),  # reduce_partial_map
        )
    else:
        intra_tiles = tile_cnt * num_kv_splits
        if fast_mode and v12_intra:
            intra_tiles = max(intra_tiles, max_work, max_split_tiles)
        return (
            ((2), torch.uint64),  # work_metadata_ptrs
            (max_splits + 1, torch.int32),  # work_indptr
            ((intra_tiles, 8), torch.int32),  # work_info_set
            ((tile_cnt + 1), torch.int32),  # reduce_indptr
            ((tile_cnt, 2), torch.int32),  # reduce_final_map
            (intra_tiles, torch.int32),  # reduce_partial_map
        )


@compile_ops("module_mla_metadata", fc_name="get_mla_metadata_v1", develop=True)
def _get_mla_metadata_v1_impl(
    seqlens_qo_indptr: torch.Tensor,
    seqlens_kv_indptr: torch.Tensor,
    kv_last_page_lens: torch.Tensor,
    num_heads_per_head_k: int,
    num_heads_k: int,
    is_causal: bool,
    work_metadata_ptrs: torch.Tensor,
    work_info_set: torch.Tensor,
    work_indptr: torch.Tensor,
    reduce_indptr: torch.Tensor,
    reduce_final_map: torch.Tensor,
    reduce_partial_map: torch.Tensor,
    page_size: int = 1,
    kv_granularity: int = 16,
    max_seqlen_qo: int = -1,
    uni_seqlen_qo: int = -1,
    fast_mode: bool = True,
    topk: int = -1,
    max_split_per_batch: int = -1,
    intra_batch_mode: bool = False,
    is_cp_round_robin: bool = False,
    mla_version: int = MlaVersion.V32.value,
    dtype_q_nope: int | None = None,
    dtype_q_rope: int | None = None,
    dtype_kv_nope: int | None = None,
    dtype_kv_rope: int | None = None,
    gfx1250_b0: bool = False,
) -> None:
    """Compiled binding for ``get_mla_metadata_v1`` (bound via ``fc_name``).

    Internal: call the ``get_mla_metadata_v1`` wrapper below instead, which also
    accepts the legacy ``dtype_q`` / ``dtype_kv`` aliases. This entry takes the
    per-component dtypes directly.

    Args:
        seqlens_qo_indptr: (batch_size + 1) int32. Cumulative q/o seqlens.
        seqlens_kv_indptr: (batch_size + 1) int32. Cumulative k/v page indices.
        kv_last_page_lens: (batch_size) int32. Length of the last k/v page.
        num_heads_per_head_k: num_heads_q // num_heads_k.
        num_heads_k: Number of k heads.
        is_causal: Whether the causal mask is enabled.
        work_metadata_ptrs / work_info_set / work_indptr / reduce_indptr /
            reduce_final_map / reduce_partial_map: Pre-allocated output buffers
            (see get_mla_metadata_info_v1 for shapes/dtypes) filled in place.
        page_size: Page size (default 1).
        kv_granularity: Granularity of kv page counts when splitting a batch (default 16).
        max_seqlen_qo: Max qo seqlen; used to bound LDS usage. < 1 means unknown (default -1).
        uni_seqlen_qo: Uniform qo seqlen across batches. < 1 means not fixed (default -1).
        fast_mode: Prefer fastest metadata generation; may hurt overall perf (default True).
        topk: Top-k tokens for sparse attention. -1 means non-sparse (default -1).
        max_split_per_batch: Cap on KV splits per batch. -1 means unbounded (default -1).
        intra_batch_mode: Fake non-persistent mode; same split count per batch (default False).
        is_cp_round_robin: Context-parallel round-robin work assignment (default False).
        mla_version: MLA kernel version (default V32).
        dtype_q_nope / dtype_kv_nope: Q/KV NoPE dtypes. None -> bf16 (C++ default).
        dtype_q_rope / dtype_kv_rope: Q/KV RoPE dtypes. None -> the matching NoPE dtype.
        gfx1250_b0: False plans as on an MI450 A0. Pass what get_mla_decode_head_plan_v1
            got: the decode reads the plan by the host's head count (default False).

    Outputs (written into the buffers above):
        [0] work_metadata_ptrs  (2)             Two 64-bit pointers to the 1st elements of
                                                work_indptr and work_info.
        [1] work_indptr         (#cu_part + 1)  IDs of the work handled by each cu_part.
        [2] work_info           (#work, 8)      Per-work descriptor, 8 DWs each:
              [.0] bs_index        Batch index handled by this work.
              [.1] partial_index   Output-buffer tile index when split; -1 means no split.
              [.2] q_start         Global seq index where q/o starts.
              [.3] q_end           Global seq index where q/o ends (exclusive).
              [.4] kv_start        Global page index where k/v starts.
              [.5] kv_end          Global page index where k/v ends (exclusive). With causal
                                   mask and page_size==1, this is the end of the last qo seq
                                   when the work covers multiple qo sequences.
              [.6] kv_offset       Remaining seq length from kv_end to the end of the batch.
              [.7] pad             Padding to 8 DWs.
        [3] reduce_indptr       (sum(qo_seqlen_blk_count) + 1)  Groups reduce_partial_map
                                                entries that must be merged together.
        [4] reduce_final_map    (sum(qo_seqlen_blk_count))      Final output location per group.
        [5] reduce_partial_map  (#partial_tiles)                Partial-buffer locations of the
                                                tiles awaiting reduction.
    """


def get_mla_metadata_v1(
    seqlens_qo_indptr: torch.Tensor,
    seqlens_kv_indptr: torch.Tensor,
    kv_last_page_lens: torch.Tensor,
    num_heads_per_head_k: int,
    num_heads_k: int,
    is_causal: bool,
    work_metadata_ptrs: torch.Tensor,
    work_info_set: torch.Tensor,
    work_indptr: torch.Tensor,
    reduce_indptr: torch.Tensor,
    reduce_final_map: torch.Tensor,
    reduce_partial_map: torch.Tensor,
    page_size: int = 1,
    kv_granularity: int = 16,
    max_seqlen_qo: int = -1,
    uni_seqlen_qo: int = -1,
    fast_mode: bool = True,
    topk: int = -1,
    max_split_per_batch: int = -1,
    intra_batch_mode: bool = False,
    is_cp_round_robin: bool = False,
    mla_version: int = MlaVersion.V32.value,
    dtype_q_nope: torch.dtype | None = None,
    dtype_q_rope: torch.dtype | None = None,
    dtype_kv_nope: torch.dtype | None = None,
    dtype_kv_rope: torch.dtype | None = None,
    dtype_q: torch.dtype | None = None,
    dtype_kv: torch.dtype | None = None,
) -> None:
    """Forward-compatible wrapper around the compiled ``get_mla_metadata_v1``.

    ``dtype_q`` / ``dtype_kv`` are legacy aliases kept for callers written
    before the NoPE/RoPE dtype split. When provided, each fills in the
    corresponding NoPE and RoPE dtype only if that specific one was not already
    given (an explicit ``dtype_q_nope`` / ``dtype_q_rope`` etc. always wins).
    See the compiled op's docstring for the full input/output description.
    """
    if dtype_q is not None:
        if dtype_q_nope is None:
            dtype_q_nope = dtype_q
        if dtype_q_rope is None:
            dtype_q_rope = dtype_q
    if dtype_kv is not None:
        if dtype_kv_nope is None:
            dtype_kv_nope = dtype_kv
        if dtype_kv_rope is None:
            dtype_kv_rope = dtype_kv

    # develop=True auto-converts torch.Tensor args to aiter_tensor_t but NOT
    # torch.dtype, so map the per-component dtypes to their AiterDtype enum ids
    # here (None stays None -> C++ defaults to bf16). Both fp8 torch variants
    # (e4m3fnuz / e4m3fn) collapse to the single AITER_DTYPE_fp8 id, matching the
    # C++ side which only distinguishes "is fp8".
    def _dtype_id(d):
        return _aiter_dtype_id(d) if d is not None else None

    return _get_mla_metadata_v1_impl(
        seqlens_qo_indptr,
        seqlens_kv_indptr,
        kv_last_page_lens,
        num_heads_per_head_k,
        num_heads_k,
        is_causal,
        work_metadata_ptrs,
        work_info_set,
        work_indptr,
        reduce_indptr,
        reduce_final_map,
        reduce_partial_map,
        page_size=page_size,
        kv_granularity=kv_granularity,
        max_seqlen_qo=max_seqlen_qo,
        uni_seqlen_qo=uni_seqlen_qo,
        fast_mode=fast_mode,
        topk=topk,
        max_split_per_batch=max_split_per_batch,
        intra_batch_mode=intra_batch_mode,
        is_cp_round_robin=is_cp_round_robin,
        mla_version=int(mla_version),
        dtype_q_nope=_dtype_id(dtype_q_nope),
        dtype_q_rope=_dtype_id(dtype_q_rope),
        dtype_kv_nope=_dtype_id(dtype_kv_nope),
        dtype_kv_rope=_dtype_id(dtype_kv_rope),
        gfx1250_b0=not is_gfx1250_a0(),
    )


@compile_ops("module_mla_reduce", fc_name="mla_reduce_v1", develop=True)
def _mla_reduce_v1_binding(
    partial_output: torch.Tensor,
    partial_lse: torch.Tensor,
    reduce_indptr: torch.Tensor,
    reduce_final_map: torch.Tensor | None,
    reduce_partial_map: torch.Tensor,
    max_seqlen_q: int,
    num_kv_splits: int,
    final_output: torch.Tensor,
    final_lse: torch.Tensor | None = None,
) -> None: ...


# Routed on the public name: SGLang calls it after mla_prefill_ps_asm_fwd, and
# AITER's own MLA decode calls it after its split-KV kernels, so both reach it.
# The HIP binding beneath keeps its symbol under a private name.
@_route(op="mla_reduce")
def mla_reduce_v1(
    partial_output: torch.Tensor,
    partial_lse: torch.Tensor,
    reduce_indptr: torch.Tensor,
    reduce_final_map: torch.Tensor | None,
    reduce_partial_map: torch.Tensor,
    max_seqlen_q: int,
    num_kv_splits: int,
    final_output: torch.Tensor,
    final_lse: torch.Tensor | None = None,
) -> None:
    """
    Cross-split (flash-style) reduction for split-KV MLA decode.

    The decode kernel splits each (batch, head) sequence into KV tiles and
    writes one *partial* attention output + log-sum-exp per split. This op
    combines the partials belonging to the same query tile into the final
    output using the standard online-softmax combine
    (``out = sum_k exp(lse_k - lse*) * out_k``), then normalizes.

    Args:
        partial_output: [max(reduce_partial_map)+s, h, dv] fp32. Per-split
            partial attention outputs (unnormalized numerators) to merge.
        partial_lse: [max(reduce_partial_map)+s, h] fp32. Per-split
            log-sum-exp denominators paired with ``partial_output``.
        reduce_indptr: [#reduce_tiles + 1] int32. Group boundaries into
            ``reduce_partial_map``: the partials for reduce tile ``i`` are
            ``reduce_partial_map[reduce_indptr[i] : reduce_indptr[i+1]]``.
        reduce_final_map: optional [#reduce_tiles, 2] int32. The final-output
            location of each merged group. ``None`` means the reduce tiles
            map to final rows in order (no indirection).
        reduce_partial_map: [reduce_indptr[-1]] int32. Locations in the
            partial buffer of the tiles waiting to be reduced.
        max_seqlen_q: max query length (tokens) per decode step.
        num_kv_splits: sizing hint for the reducer's per-split LDS scratch
            (``max_splits = max(device_cu_count, num_kv_splits)``).
            **``0`` means auto** -- size to the device CU count. Pass a value
            larger than the CU count only to force a bigger split budget;
            values <= CU count (incl. 0) are clamped up to it.
        final_output: [bs, h, dv]. Combined, normalized output (written
            in-place).
        final_lse: optional [bs, h] fp32. Combined LSE; written only when
            provided.

    Writes ``final_output`` (and ``final_lse`` when given) in place and
    returns None.
    """
    _mla_reduce_v1_binding(
        partial_output,
        partial_lse,
        reduce_indptr,
        reduce_final_map,
        reduce_partial_map,
        max_seqlen_q,
        num_kv_splits,
        final_output,
        final_lse,
    )


@triton.jit(do_not_specialize=["tile_reduce_cnt"])
def decode_update_mla_metadata_v1_kernel(
    seqlens_qo_indptr,
    seqlens_kv_indptr,
    kv_last_page_lens,
    num_heads_per_head_k: tl.constexpr,
    num_heads_k: tl.constexpr,
    is_causal: tl.constexpr,
    work_info,
    work_indptr,
    reduce_indptr,
    reduce_final_map,
    reduce_partial_map,
    page_size: tl.constexpr,
    kv_granularity: tl.constexpr,
    cu_num: tl.constexpr,
    qk_batch_ratio: tl.constexpr,
    tile_reduce_cnt,
    num_reject_tokens,
    has_num_reject_tokens: tl.constexpr,
):
    work_id = tl.program_id(0)
    num_workers = tl.load(work_indptr + cu_num)
    if work_id >= num_workers:
        return
    batch_id = tl.load(work_info + work_id * 8 + 0)
    real_batch_id = batch_id // qk_batch_ratio

    # seq_kv_start = tl.load(seqlens_kv_indptr + real_batch_id).to(tl.int32)
    seq_kv_end = tl.load(seqlens_kv_indptr + real_batch_id + 1).to(tl.int32)
    # seq_kv_last = tl.load(kv_last_page_lens + real_batch_id).to(tl.int32)
    # seq_kv_len = (seq_kv_end - seq_kv_start - 1) + seq_kv_last

    seq_kv_delta = 1
    if has_num_reject_tokens:
        seq_kv_delta -= tl.load(num_reject_tokens + real_batch_id).to(tl.int32)

    q_len = 1
    partial_index = tl.load(work_info + work_id * 8 + 1)
    q_start = tl.load(work_info + work_id * 8 + 2)
    q_end = tl.load(work_info + work_id * 8 + 3)
    kv_start = tl.load(work_info + work_id * 8 + 4)
    kv_end = tl.load(work_info + work_id * 8 + 5)
    kv_offset = tl.load(work_info + work_id * 8 + 6)
    ori_partial_index = partial_index
    work_kv_len = kv_end - kv_start
    if kv_offset == 0:
        if work_kv_len > 0:
            kv_end = seq_kv_end
            if work_kv_len + seq_kv_delta > 0:
                kv_start = kv_end - work_kv_len - seq_kv_delta
            else:
                kv_start = kv_end - 1
    else:
        kv_offset += seq_kv_delta
        if kv_offset <= 0:
            work_kv_len += kv_offset - 1
            work_kv_len = max(work_kv_len, 1)
            kv_offset = 1
        kv_end = seq_kv_end - kv_offset
        kv_start = kv_end - work_kv_len

    q_len = q_end - q_start
    if q_len > 1:
        q_start = batch_id
        q_end = batch_id + 1
        if partial_index >= 0:
            partial_index = partial_index // q_len  # qlen must be same for all batches
            # partial_index = work_id

    tl.store(work_info + work_id * 8 + 1, partial_index)
    tl.store(work_info + work_id * 8 + 2, q_start)
    tl.store(work_info + work_id * 8 + 3, q_end)
    tl.store(work_info + work_id * 8 + 4, kv_start)
    tl.store(work_info + work_id * 8 + 5, kv_end)
    tl.store(work_info + work_id * 8 + 6, kv_offset)
    tl.store(work_info + work_id * 8 + 7, 0)

    if q_len > 1 and ori_partial_index >= 0:
        tile_idx = batch_id
        partial_start = tl.load(reduce_indptr + tile_idx)
        partial_end = tl.load(reduce_indptr + tile_idx + 1)
        if kv_offset == 0:
            tl.store(reduce_final_map + tile_idx * 2, q_start)
            tl.store(reduce_final_map + tile_idx * 2 + 1, q_end)
        found_partial_index = False
        for i in range(partial_start, partial_end):
            if not found_partial_index:
                partial_index_i = tl.load(reduce_partial_map + i)
                if partial_index_i == ori_partial_index:
                    tl.store(reduce_partial_map + i, partial_index)
                    found_partial_index = True


def decode_update_mla_metadata_v1(
    seqlens_qo_indptr: torch.Tensor,
    seqlens_kv_indptr: torch.Tensor,
    kv_last_page_lens: torch.Tensor,
    num_heads_per_head_k: int,
    num_heads_k: int,
    is_causal: bool,
    work_metadata_ptrs: torch.Tensor,
    work_info_set: torch.Tensor,
    work_indptr: torch.Tensor,
    reduce_indptr: torch.Tensor,
    reduce_final_map: torch.Tensor,
    reduce_partial_map: torch.Tensor,
    page_size: int = 1,
    kv_granularity: int = 16,
    max_seqlen_qo: int = 1,
    dtype_q: torch.dtype = dtypes.bf16,
    dtype_kv: torch.dtype = dtypes.bf16,
    num_reject_tokens: torch.Tensor | None = None,
) -> None:
    """
    Update MLA metadata incrementally for decode steps where the batch
    composition has not changed. It will also convert qlen > 1 to qlen = 1.

    It keeps the plan's work items, so the longer query's plan must have one qo
    tile a request and the head fold of a one-token plan. After any other plan,
    plan the single token with get_mla_metadata_v1. Of those only the ones of 32
    and 64 heads on FlyDSL PS1 are refused, e.g. 64 heads x 4 tokens: by
    max_seqlen_qo, so also if the queries were shorter. The rest, e.g. 96 heads x 2
    tokens there or 128 x 2 on gfx942 and gfx950, is not checked.
    """
    assert kv_granularity % page_size == 0
    assert num_heads_k == 1
    assert kv_granularity >= 16
    assert page_size == 1
    assert (
        max_seqlen_qo >= 1
    ), "pass the max_seqlen_qo get_mla_metadata_v1 was planned with (>= 1)"
    head_plan = _mla_metadata_head_plan(
        num_heads_per_head_k,
        max_seqlen_qo,
        dtype_q,
        dtype_kv,
        fast_mode=True,
        intra_batch_mode=False,
    )
    # FlyDSL PS1 decodes these lengths as several qo tiles a request. The items of
    # every tile would stay, some on a row that a one-token query does not have.
    if (
        head_plan.backend == _MlaBackendId.FLYDSL_PS1
        and head_plan.kernel_num_heads in (32, 64)
        and head_plan.kernel_num_heads * max_seqlen_qo > head_plan.packed_qo_len_per_wg
    ):
        raise ValueError(
            f"max_seqlen_qo={max_seqlen_qo} allows a {num_heads_per_head_k}-head query "
            "several qo tiles, which this update can't turn into a one-token plan: "
            "plan the token with get_mla_metadata_v1"
        )
    qk_batch_ratio = head_plan.qk_batch_ratio
    num_heads_per_head_k = head_plan.kernel_num_heads
    cu_num = work_indptr.shape[0] - 1
    tile_reduce_cnt = reduce_indptr.shape[0] - 1
    max_work = work_info_set.shape[0]
    grid = (max_work,)
    decode_update_mla_metadata_v1_kernel[grid](
        seqlens_qo_indptr,
        seqlens_kv_indptr,
        kv_last_page_lens,
        num_heads_per_head_k,
        num_heads_k,
        is_causal,
        work_info_set,
        work_indptr,
        reduce_indptr,
        reduce_final_map,
        reduce_partial_map,
        page_size,
        kv_granularity,
        cu_num,
        qk_batch_ratio,
        tile_reduce_cnt,
        num_reject_tokens,
        num_reject_tokens is not None,
    )


@compile_ops(
    "module_hk_mla_v32_fwd_mi3xx", fc_name="hk_mla_v32_decode_fwd", develop=True
)
def hk_mla_v32_decode_fwd_mi3xx(
    # [num_seqs, num_heads, head_size]
    query: torch.Tensor,
    # [num_page, page_size, num_kv_heads, kv_lora_rank + qk_rope_head_dim]
    kv_buffer: torch.Tensor,
    # [batch_size+1]
    qo_indptr: torch.Tensor,
    # [batch_size+1]
    kv_indptr: torch.Tensor,
    # [num_page_used]
    kv_page_indices: torch.Tensor,
    # [batch_size]
    kv_last_page_lens: torch.Tensor,
    work_indptr: torch.Tensor,
    work_info_set: torch.Tensor,
    max_seqlen_q: int,
    softmax_scale: float,
    # [batch_size, num_kv_splits, num_heads, v_head_dim]
    split_output: torch.Tensor,
    # [batch_size, num_kv_splits, num_heads,  1]
    split_lse: torch.Tensor,
    final_output: torch.Tensor,
) -> None: ...


def hk_mla_v32_decode_fwd(
    query: torch.Tensor,
    kv_buffer: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_page_indices: torch.Tensor,
    kv_last_page_lens: torch.Tensor,
    work_indptr: torch.Tensor,
    work_info_set: torch.Tensor,
    max_seqlen_q: int,
    softmax_scale: float,
    split_output: torch.Tensor,
    split_lse: torch.Tensor,
    final_output: torch.Tensor,
) -> None:
    """Arch-dispatching entry point for the HK V3.2 MLA decode kernel."""
    arch_id = get_gfx()
    if arch_id in ("gfx942", "gfx950"):
        hk_mla_v32_decode_fwd_mi3xx(
            query,
            kv_buffer,
            qo_indptr,
            kv_indptr,
            kv_page_indices,
            kv_last_page_lens,
            work_indptr,
            work_info_set,
            max_seqlen_q,
            softmax_scale,
            split_output,
            split_lse,
            final_output,
        )
    else:
        raise NotImplementedError(
            f"hk_mla_v32_decode_fwd has no implementation for arch {arch_id}"
        )


@compile_ops(
    "module_hk_mla_v40_fwd_mi3xx", fc_name="hk_mla_v40_decode_fwd", develop=True
)
def hk_mla_v40_decode_fwd_mi3xx(
    # [total_q, num_heads, V4_DIM_QK_PACKED=512]  FP8
    #   per-token bytes: NOPE 448 + dup-E8M0 14 + pad 50
    query: torch.Tensor,
    # [total_q, num_heads, V4_DIM_ROPE=64]        BF16
    query_rope: torch.Tensor,
    # [num_page, page_size, num_kv_heads=1, 512]  FP8 (same packing as Q)
    kv_buffer: torch.Tensor,
    # [num_page, page_size, num_kv_heads=1, 64]   BF16
    kv_buffer_rope: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_page_indices: torch.Tensor,
    kv_last_page_lens: torch.Tensor,
    work_indptr: torch.Tensor,
    work_info_set: torch.Tensor,
    max_seqlen_q: int,
    softmax_scale: float,
    split_output: torch.Tensor,
    split_lse: torch.Tensor,
    final_output: torch.Tensor,
    attn_sink: torch.Tensor | None = None,
) -> None: ...


def hk_mla_v40_decode_fwd(
    query: torch.Tensor,
    query_rope: torch.Tensor,
    kv_buffer: torch.Tensor,
    kv_buffer_rope: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_page_indices: torch.Tensor,
    kv_last_page_lens: torch.Tensor,
    work_indptr: torch.Tensor,
    work_info_set: torch.Tensor,
    max_seqlen_q: int,
    softmax_scale: float,
    split_output: torch.Tensor,
    split_lse: torch.Tensor,
    final_output: torch.Tensor,
    attn_sink: torch.Tensor | None = None,
) -> None:
    """Arch-dispatching entry point for the HK V4.0 MLA decode kernel."""
    arch_id = get_gfx()
    if arch_id in ("gfx942", "gfx950"):
        hk_mla_v40_decode_fwd_mi3xx(
            query,
            query_rope,
            kv_buffer,
            kv_buffer_rope,
            qo_indptr,
            kv_page_indices,
            kv_last_page_lens,
            work_indptr,
            work_info_set,
            max_seqlen_q,
            softmax_scale,
            split_output,
            split_lse,
            final_output,
            attn_sink,
        )
    else:
        raise NotImplementedError(
            f"hk_mla_v40_decode_fwd has no implementation for arch {arch_id}"
        )
