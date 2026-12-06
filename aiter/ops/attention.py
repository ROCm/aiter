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
from numbers import Real as _Real
from typing import Any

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
from ..jit.utils.asm_guard import is_gfx1250_asm_supported, require_gfx1250_asm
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
    backend: str | None = None,
) -> torch.Tensor:
    """Paged-attention fp8 decode -- the neutral name for this op.

    Arguments and output are those of the routed contract; see
    :func:`_pa_decode_bf16_routed`. ``backend`` pins the implementation and
    bypasses routing when given.
    """
    _check_backend("pa_decode_bf16", backend, ("asm",))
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
    """The historical spelling of :func:`pa_decode_bf16`. Signature unchanged.

    An ordinary call routes: the ``_asm`` is a historical artifact of there
    having been no neutral spelling, not a caller asking for that backend.
    ``kernelName`` is the exception -- it pins one asm kernel, which no
    provider has, so passing it bypasses routing.
    """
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
# pa_muse_fp8_asm (gfx1250) -- Muse Spark paged attention: decode (q_len 1) and
# speculative verify (q_len 8), full causal or 2048-token sliding window.
#
# FP8 e4m3fn Q/K/V with unit per-tensor scales, BF16 output, head_dim 64, page 64,
# GQA 8, kv_heads 2 (TP8) or 4 (TP4). One workgroup per (sequence, KV split)
# covers all KV heads and query rows, so each K/V page is read from HBM once.
# Splits > 1 are merged by a second (reduce) kernel. All GPU tensors are
# allocated here; the C++ entry point only fills kernel arguments and launches.
# ---------------------------------------------------------------------------
@compile_ops(
    "module_pa_muse_fp8_asm",
    fc_name="pa_muse_fp8_asm",
    ffi_type="ctypes",
)
def _pa_muse_fp8_asm(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    page_table: torch.Tensor,
    kv_lens: torch.Tensor,
    out: torch.Tensor,
    partial_o: torch.Tensor | None,
    partial_lse: torch.Tensor | None,
    q_len: int,
    window_left: int,
    splits: int,
    ring_slots: int,
) -> None: ...


def pa_muse_fp8_splits(
    batch: int,
    q_len: int,
    kv_heads: int,
    max_kv_len: int,
    window_left: int = -1,
    num_cu: int | None = None,
) -> int:
    """KV split count for :func:`pa_muse_fp8_asm`.

    Doubles S while the grid stays within 4 waves per CU for decode (16 for
    verify) and every split keeps at least 4 pages, capped at 32. Within 3% of
    the best power of two on average over the Muse decode/SWA/verify shapes.
    """
    pages = -(-max_kv_len // 64)
    if window_left >= 0:
        pages = min(pages, (window_left + q_len + 63) // 64 + 1)
    waves_per_workgroup = q_len * kv_heads // 2
    target = (4 if q_len == 1 else 16) * (num_cu or get_cu_num())
    splits = 1
    while (
        splits < 32
        and batch * 2 * splits * waves_per_workgroup <= target
        and pages // (2 * splits) >= 4
    ):
        splits *= 2
    return splits


def pa_muse_fp8_asm(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    kv_lens: torch.Tensor,
    q_len: int = 1,
    window_left: int = -1,
    splits: int | None = None,
    ring_slots: int = 4,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Muse Spark FP8 paged attention on gfx1250.

    q          : [batch * q_len, kv_heads * 8, 64] float8_e4m3fn
    k_cache    : [num_pages, 64, kv_heads, 64] float8_e4m3fn (v_cache likewise)
    page_table : [batch, max_pages] int32, rows may be wider than needed
    kv_lens    : [batch] int32, KV length including the q_len new tokens
    q_len      : 1 (decode) or 8 (speculative verify, per-row causal mask)
    window_left: -1 (full attention) or 2047 (2048-token window incl. the query)
    splits     : KV splits (power of two <= 32); None picks pa_muse_fp8_splits()
                 from the page_table width, without a device sync.
    The softmax scale is fixed to 1/sqrt(64); Q/K/V scales are 1. Returns bf16
    [batch * q_len, kv_heads * 8, 64].
    """
    require_gfx1250_asm("pa_muse_fp8_asm")
    batch, kv_heads = page_table.shape[0], k_cache.shape[2]
    if splits is None:
        splits = pa_muse_fp8_splits(
            batch, q_len, kv_heads, page_table.shape[1] * 64, window_left
        )
    if out is None:
        out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    partial_o = partial_lse = None
    if splits > 1:
        rows = batch * q_len * kv_heads * 8
        partial_o = torch.empty(
            rows * splits * 64, dtype=torch.float32, device=q.device
        )
        partial_lse = torch.empty(rows * splits, dtype=torch.float32, device=q.device)
    _pa_muse_fp8_asm(
        q,
        k_cache,
        v_cache,
        page_table,
        kv_lens,
        out,
        partial_o,
        partial_lse,
        q_len,
        window_left,
        splits,
        ring_slots,
    )
    return out


# ---------------------------------------------------------------------------
# pa_muse_fp8_ps_asm (gfx1250) -- persistent-scheduling mode (PS8 = PS7R's robust wait mode
# + PS7H's Hkv 2 verify object + PS7K's cluster launch + PS7E's WMMA reuse + PS7S's per-path
# metadata charge) of the Muse Spark FP8 paged attention. Same numerics and tensor contract as
# pa_muse_fp8_asm; the work is distributed by PS metadata (one persistent workgroup per
# worker walks its items, each covering all KV heads of a page range of one request) and
# the split requests are merged inside the same launch (fused reduce: fp16 split_o,
# device-scope counters that every launch leaves zero, sinks on every row). Three code
# objects: a 512-VGPR one for Hkv 4 q_len 8 with the pipelined verify loop, a 512-VGPR one
# for Hkv 2 q_len 8 in wait mode (two metadata workers per workgroup, pair-aware metadata)
# and a 256-VGPR one for everything else. Launched in clusters of 16 workgroups (grid padded
# with empty workers) unless the stream is CU-masked or AITER_PA_MUSE_PS_CLUSTER=0. Best for
# ragged / small-batch verify; see the op test for numbers against the grid entry
# (pa_muse_fp8_asm).
# Wait mode assumes every workgroup is resident. When kernels on other streams hold CUs
# (TP communication) or the stream is CU-masked, a merger stops waiting after
# `timeout_us` and the group's completion merges its share instead (status words count
# such launches; check=True / AITER_PA_MUSE_PS_CHECK=1 warns about them).
# ---------------------------------------------------------------------------
_PA_MUSE_PS_GQA = 8
_PA_MUSE_PS_PAGE = 64
_PA_MUSE_PS_ITEM_PAGES = 12.0  # PS6 cost-aware metadata: pages charged per extra item (decode)
_PA_MUSE_PS_ITEM_PAGES_VERIFY = 16.0  # PS7S: verify (q_len 8) charge
_PA_MUSE_PS_H2_STALL = 8.0  # PS7H: lockstep stall per extra item of an Hkv 2 verify worker pair (ps8_h2)
_PA_MUSE_PS_H2_SLOTS = 5  # PS7H: LDS ring of each half of the ps8_h2 object
# PS7K: cluster launch size (clusters of 16 workgroups, grid padded with empty workers);
# AITER_PA_MUSE_PS_CLUSTER=0 (or cluster=0 in get_pa_muse_fp8_ps_metadata) launches plainly.
_PA_MUSE_PS_CLUSTER = 16
_PA_MUSE_PS_COUNTER_BYTES = 64  # per reduce group (<= one per request)
# Wait-mode poll limit per merger. A normal wait is < 20 us; after the limit the merger leaves
# its share to the group's completion (PS7R fallback: correct output, slower launch), so the
# limit bounds the stall when other streams hold CUs (PS6 used 20 ms as a hang guard only).
_PA_MUSE_PS_TIMEOUT_US = 2000
_PA_MUSE_PS_STATUS_WORDS = 4  # timed-out mergers, fallback merges (ready / last F add / exit check)
# Optional dispatch rule (dispatch="auto" or AITER_PA_MUSE_PS_DISPATCH=auto; the default "ps"
# always runs PS so that verify rows stay bitwise equal to decode rows), default schedule only,
# _pa_muse_ps_use_grid: equal-length decode (q_len 1, full attention, no sinks) runs the grid entry (V5 + reduce, pa_muse_fp8_splits)
# instead of PS when the grid's batch x splits workgroups fill whole waves (a multiple of the CU
# count) and either the K+V bytes are at most _PA_MUSE_PS_GRID_KV_PER_CU per CU (short kernels:
# PS's fixed cost of the fused merge chain dominates) or, for Hkv 4, the requests are short
# (<= 64 pages) with at least 4 x CUs of them (PS: many items per worker). Same-process
# interleaved cold-KV measurements on MI450, 256 CUs (poc_kl_merg/.../pa_muse README, "PS7R"),
# PS / grid: 1.02-1.24 on the 16 measured dispatched shapes; PS ties or wins on b1024d (16K),
# 128 x 128K, 2048 x 4K Hkv 2 (0.985), every non-whole-wave shape (e.g. 12 x 128K: 0.95), every
# verify (0.78-0.82) and ragged (trace 0.61) shape.
_PA_MUSE_PS_GRID_KV_PER_CU = 4 << 20


def _pa_muse_ps_use_grid(page_counts, q_len, kv_heads, cus):
    """Dispatch rule above; returns the grid split count (0: run PS)."""
    batch, pages = len(page_counts), page_counts[0]
    if q_len != 1 or any(p != pages for p in page_counts):
        return 0
    splits = pa_muse_fp8_splits(batch, q_len, kv_heads, pages * _PA_MUSE_PS_PAGE, -1, num_cu=cus)
    kv_bytes = batch * pages * _PA_MUSE_PS_PAGE * kv_heads * 64 * 2
    small = kv_bytes <= _PA_MUSE_PS_GRID_KV_PER_CU * cus
    many_short = kv_heads == 4 and pages <= 64 and batch >= 4 * cus
    return splits if (batch * splits) % cus == 0 and (small or many_short) else 0
_PA_MUSE_PS_MODES = {"last": 0, "wait": 1, "off": 2}
_PA_MUSE_PS_COUNTERS: dict = {}


@compile_ops(
    "module_pa_muse_fp8_asm",
    fc_name="pa_muse_fp8_ps_metadata",
    ffi_type="ctypes",
)
def _pa_muse_fp8_ps_metadata(
    context_lens: torch.Tensor,
    work_indptr: torch.Tensor,
    work_info: torch.Tensor,
    reduce_indptr: torch.Tensor,
    reduce_final_map: torch.Tensor,
    reduce_partial_map: torch.Tensor,
    request_table: torch.Tensor,
    info: torch.Tensor,
    q_len: int,
    workers: int,
    item_pages: float,
    stall_pages: float,
) -> int: ...


@compile_ops(
    "module_pa_muse_fp8_asm",
    fc_name="pa_muse_fp8_ps_asm",
    ffi_type="ctypes",
)
def _pa_muse_fp8_ps_asm(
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
    out: torch.Tensor,
    sinks: torch.Tensor | None,
    status: torch.Tensor | None,
    q_len: int,
    kv_heads: int,
    window_left: int,
    ring_slots: int,
    pipe: int,
    fuse_mode: int,
    use_q8: int,
    timeout_us: int,
    use_h2: int,
    h2_slots: int,
    cluster: int,
) -> int: ...


def pa_muse_fp8_ps_counters(
    device: torch.device | int | None = None, batch: int = 1, reset: bool = False
) -> torch.Tensor:
    """Shared fused-reduce counter workspace of a device (64 B per request), zeroed once.

    Every PS8 launch leaves its counters zero (also when mergers time out), so launches that run one after another
    (also inside CUDA graphs) reuse the buffer. Launches that may run concurrently (other
    streams) need their own buffer (get_pa_muse_fp8_ps_metadata(..., counters=...)).
    reset=True zeroes it again (e.g. after a launch was aborted). The buffer grows on demand;
    metadata built earlier keeps its own reference.
    """
    if device is None or isinstance(device, int):
        device = torch.device(
            "cuda", torch.cuda.current_device() if device is None else device
        )
    index = device.index if device.index is not None else torch.cuda.current_device()
    need = max(batch, 1) * _PA_MUSE_PS_COUNTER_BYTES // 4
    buf = _PA_MUSE_PS_COUNTERS.get(index)
    if buf is None or buf.numel() < need:
        buf = torch.zeros(
            max(need, 4096), dtype=torch.int32, device=torch.device("cuda", index)
        )
        _PA_MUSE_PS_COUNTERS[index] = buf
    elif reset:
        buf.zero_()
    return buf


@_dataclass
class PaMuseFp8PsMetadata:
    """PS8 metadata, split buffers, counters and schedule for :func:`pa_muse_fp8_ps_asm`.

    Device tensors (int32 unless noted): work_indptr [grid_workers + 1] (num_workers metadata
    workers, padded with empty workers to a multiple of `cluster`), work_info
    [batch + num_workers, 8] (aiter PaWorkInfo, first num_items rows used), reduce_indptr
    [batch + 1], reduce_final_map [batch, 2], reduce_partial_map [batch + num_workers],
    request_table [batch, 4] ({group, pieces, reduce_indptr[group], mergers}), counters
    (shared, zero between launches), split_o fp16 [split_rows, kv_heads * 8, 64],
    split_lse fp32 [split_rows, kv_heads * 8]. Schedule: num_workers, pipe (-1: pipelined
    verify loop when workers <= CUs), ring_slots, use_q8 (the 512-VGPR Q8P object runs),
    use_h2 (the Hkv 2 verify object runs; stall_pages: its pair-aware metadata charge, h2_slots:
    its ring), cluster (cluster launch size, 0 = plain),
    fuse_mode ("wait" when every group has a merger and no worker has two split items
    before its last one, else "last"; the launch still falls back to "last" when the
    workers cannot all be resident). status: int32 [4] status words of the launches of this
    metadata (the kernel adds, see pa_muse_fp8_ps_status). dispatch: "grid" when
    pa_muse_fp8_ps_asm runs the grid entry for these lengths (grid_splits, grid_pages per
    request, grid_partial_o / grid_partial_lse its split buffers), else "ps". last_launch is
    filled by every pa_muse_fp8_ps_asm call: {"mode": fuse mode used ("grid" for the grid
    entry), "q8": Q8P object used, "h2": Hkv 2 verify object used, "cluster": cluster size of the
    launch (0: plain, e.g. on a CU-masked stream)}.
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
    h2_slots: int = _PA_MUSE_PS_H2_SLOTS
    cluster: int = 0
    dispatch: str = "ps"
    grid_splits: int = 0
    grid_pages: int = 0
    grid_partial_o: torch.Tensor | None = None
    grid_partial_lse: torch.Tensor | None = None
    last_launch: dict | None = None


def pa_muse_fp8_ps_schedule(
    context_lens, q_len: int, kv_heads: int, num_cu: int | None = None
) -> dict:
    """PS8 default schedule (muse_fp8_ps8.h choose_schedule = PS6's): Hkv 4 -> CU-count workers,
    pipelined verify loop (Q8P object for q_len 8), 5 ring slots; Hkv 2 -> 2x CU-count
    workers when there are >= 32 pages per CU, pipe 0, 4 slots; fewer than 4 pages per CU ->
    CUs / 2 workers. Metadata charge per extra item of a worker: 16 pages for verify, 12 for
    decode (PS7S); Hkv 2 verify on the ps8_h2 object (ceil(workers / 2) <= CUs) adds the
    pair-aware stall charge of 8 pages (PS7H)."""
    cus = (
        num_cu
        or torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
    )
    lens = (
        context_lens.tolist()
        if isinstance(context_lens, torch.Tensor)
        else context_lens
    )
    pages = sum((int(n) + _PA_MUSE_PS_PAGE - 1) // _PA_MUSE_PS_PAGE for n in lens)
    workers = cus
    if kv_heads == 2 and pages >= 32 * cus:
        workers = 2 * cus
    if pages < 4 * cus:
        workers = max(1, cus // 2)
    h2 = kv_heads == 2 and q_len == 8 and (workers + 1) // 2 <= cus
    return {
        "num_workers": workers,
        "pipe": -1 if kv_heads == 4 else 0,
        "ring_slots": 5 if kv_heads == 4 else 4,
        "item_pages": _PA_MUSE_PS_ITEM_PAGES_VERIFY if q_len > 1 else _PA_MUSE_PS_ITEM_PAGES,
        "stall_pages": _PA_MUSE_PS_H2_STALL if h2 else 0.0,
        "use_h2": h2,
    }


def get_pa_muse_fp8_ps_metadata(
    context_lens,
    q_len: int,
    kv_heads: int,
    num_workers: int | None = None,
    item_pages: float | None = None,
    pipe: int | None = None,
    ring_slots: int | None = None,
    device: torch.device | None = None,
    counters: torch.Tensor | None = None,
    dispatch: str | None = None,
    use_h2: bool | None = None,
    stall_pages: float | None = None,
    cluster: int | None = None,
) -> PaMuseFp8PsMetadata:
    """PS8 metadata + buffers for :func:`pa_muse_fp8_ps_asm`.

    context_lens: [batch] KV lengths incl. the q_len new tokens (>= q_len): a list or a CPU
                  int tensor (no device sync), or a GPU tensor (one device -> host copy, i.e.
                  a sync). The metadata is generated on the host (PS6's cost-aware generator,
                  C++, ~us for 1000 requests) and copied to the device with one pinned
                  non-blocking copy.
    num_workers / pipe / ring_slots / item_pages: None = pa_muse_fp8_ps_schedule defaults.
                  item_pages <= 0 gives exactly aiter's get_pa_metadata_v1 metadata
                  (num_heads_k=1, num_heads_per_head_k=8, kv_granularity=block_size=64).
    counters    : fused-reduce counters (>= 64 B per request, zero); None = the shared
                  per-device buffer of pa_muse_fp8_ps_counters.
    use_h2      : Hkv 2 verify on the ps8_h2 object (two metadata workers per workgroup); None =
                  auto (Hkv 2, q_len 8, ceil(workers / 2) <= CUs; env AITER_PA_MUSE_PS_H2=0 disables).
                  It runs in wait mode (the main object runs last-arrival mode).
    stall_pages : pair-aware charge of the ps8_h2 metadata (None: 8 with use_h2, else 0).
    cluster     : cluster launch size (None: env AITER_PA_MUSE_PS_CLUSTER, default 16; 0 = plain
                  launches). work_indptr is padded with empty workers to a multiple of it; the launch
                  is plain on a CU-masked stream (a cluster launch there may never start). A cluster
                  launch waits for whole free shader engines, so a kernel running concurrently on
                  another stream delays it; use cluster=0 when PA overlaps such kernels.
    dispatch    : "ps" (default), "auto" or "grid"; None reads env AITER_PA_MUSE_PS_DISPATCH
                  (default "ps"). ps: always PS, so PS verify rows equal decode rows bitwise.
                  auto (opt-in): with the default schedule (num_workers None), the equal-length decode
                  shapes of _pa_muse_ps_use_grid (small K+V or many short requests, grid filling
                  whole waves) are run by the grid entry (pa_muse_fp8_asm kernels, auto split
                  count; page table = kv_indices viewed as [batch, pages]) when the call has no
                  sinks and full attention; everything else runs PS. Grid rows are not bitwise
                  equal to PS rows (both within the FP8 error bound), so with auto the dispatched
                  decode rows no longer equal PS verify rows bitwise.
                  "grid" forces the grid entry (equal lengths only).
    """
    if q_len not in (1, 8):
        raise ValueError(f"pa_muse_fp8_ps: q_len must be 1 or 8, got {q_len}")
    if kv_heads not in (2, 4):
        raise ValueError(f"pa_muse_fp8_ps: kv_heads must be 2 or 4, got {kv_heads}")
    if device is None:
        device = (
            context_lens.device
            if isinstance(context_lens, torch.Tensor) and context_lens.is_cuda
            else torch.device("cuda", torch.cuda.current_device())
        )
    lens = torch.as_tensor(context_lens, dtype=torch.int32, device="cpu").contiguous()
    batch = lens.numel()
    if batch < 1:
        raise ValueError("pa_muse_fp8_ps: empty batch")
    cus = torch.cuda.get_device_properties(device).multi_processor_count
    if dispatch is None:
        dispatch = _os.environ.get("AITER_PA_MUSE_PS_DISPATCH", "ps")
    if dispatch not in ("auto", "ps", "grid"):
        raise ValueError(f"pa_muse_fp8_ps: dispatch must be auto / ps / grid, got {dispatch}")
    lens_list = lens.tolist()
    page_counts = [(n + _PA_MUSE_PS_PAGE - 1) // _PA_MUSE_PS_PAGE for n in lens_list]
    equal = all(p == page_counts[0] for p in page_counts)
    if dispatch == "grid" and not equal:
        raise ValueError("pa_muse_fp8_ps: dispatch='grid' needs equal page counts")
    use_grid = dispatch == "grid" or (
        dispatch == "auto"
        and num_workers is None
        and _pa_muse_ps_use_grid(page_counts, q_len, kv_heads, cus) > 0
    )
    sched = pa_muse_fp8_ps_schedule(lens, q_len, kv_heads, cus)
    workers = int(num_workers or sched["num_workers"])
    pipe = sched["pipe"] if pipe is None else int(pipe)
    ring_slots = sched["ring_slots"] if ring_slots is None else int(ring_slots)
    item_pages = sched["item_pages"] if item_pages is None else float(item_pages)
    h2_ok = kv_heads == 2 and q_len == 8 and (workers + 1) // 2 <= cus
    if use_h2 is None:
        use_h2 = h2_ok and _os.environ.get("AITER_PA_MUSE_PS_H2", "1") not in ("", "0")
    use_h2 = bool(use_h2) and h2_ok
    if stall_pages is None:
        stall_pages = _PA_MUSE_PS_H2_STALL if use_h2 else 0.0
    stall_pages = float(stall_pages) if use_h2 and item_pages > 0 else 0.0
    if cluster is None:
        cluster = int(_os.environ.get("AITER_PA_MUSE_PS_CLUSTER", str(_PA_MUSE_PS_CLUSTER)) or 0)
    cluster = int(cluster) if int(cluster) > 1 else 0
    if cluster > 16:
        raise ValueError(f"pa_muse_fp8_ps: cluster must be 0 or 2..16, got {cluster}")
    # main / q8 objects: the grid is the (padded) worker count; ps8_h2 pads its own grid
    grid_workers = -(-workers // cluster) * cluster if cluster and not use_h2 else workers

    cap = batch + workers
    sizes = [grid_workers + 1, 8 * cap, batch + 1, 2 * batch, cap, 4 * batch]
    host = torch.empty(sum(sizes), dtype=torch.int32, device="cpu", pin_memory=True)
    views = list(torch.split(host, sizes))
    info = torch.zeros(8, dtype=torch.int32, device="cpu")
    _pa_muse_fp8_ps_metadata(
        lens,
        views[0],
        views[1],
        views[2],
        views[3],
        views[4],
        views[5],
        info,
        q_len,
        workers,
        item_pages,
        stall_pages,
    )
    num_items, split_rows, groups, _, max_pieces, mergers, _, balanced = info.tolist()
    dev = host.to(device, non_blocking=True)
    w_indptr, w_info, r_indptr, f_map, p_map, table = torch.split(dev, sizes)

    pipelined = q_len > 1 and (pipe != 0 if pipe >= 0 else grid_workers <= cus)
    use_q8 = kv_heads == 4 and q_len == 8 and pipelined
    waves = 2 if use_h2 else 8 if use_q8 else q_len * kv_heads // 2
    fuse = "wait" if mergers and max_pieces * waves <= 65535 else "last"
    heads = kv_heads * _PA_MUSE_PS_GQA
    rows = max(split_rows, 1)
    if rows * heads * 64 * 4 > 1 << 31:
        raise ValueError(
            f"pa_muse_fp8_ps: {split_rows} split rows x {heads} heads exceed the 2 GiB "
            "split limit; use fewer workers or a smaller batch"
        )
    if counters is None:
        counters = pa_muse_fp8_ps_counters(device, batch)
    elif counters.numel() * counters.element_size() < batch * _PA_MUSE_PS_COUNTER_BYTES:
        raise ValueError("pa_muse_fp8_ps: counters need 64 bytes per request")
    grid_splits, grid_o, grid_lse = 0, None, None
    if use_grid:
        grid_splits = pa_muse_fp8_splits(
            batch, q_len, kv_heads, max(lens_list), -1, num_cu=cus
        )
        if grid_splits > 1:
            grid_rows = batch * q_len * heads
            grid_o = torch.empty(grid_rows * grid_splits * 64, dtype=torch.float32, device=device)
            grid_lse = torch.empty(grid_rows * grid_splits, dtype=torch.float32, device=device)
    return PaMuseFp8PsMetadata(
        work_indptr=w_indptr,
        work_info=w_info.view(cap, 8),
        reduce_indptr=r_indptr,
        reduce_final_map=f_map.view(batch, 2),
        reduce_partial_map=p_map,
        request_table=table.view(batch, 4),
        counters=counters,
        split_o=torch.empty(rows, heads, 64, dtype=torch.float16, device=device),
        split_lse=torch.empty(rows, heads, dtype=torch.float32, device=device),
        q_len=q_len,
        kv_heads=kv_heads,
        num_workers=workers,
        pipe=pipe,
        ring_slots=ring_slots,
        use_q8=use_q8,
        fuse_mode=fuse,
        item_pages=item_pages,
        num_items=num_items,
        split_rows=split_rows,
        groups=groups,
        max_pieces=max_pieces,
        balanced=bool(balanced),
        status=torch.zeros(_PA_MUSE_PS_STATUS_WORDS, dtype=torch.int32, device=device),
        use_h2=use_h2,
        stall_pages=stall_pages,
        h2_slots=_PA_MUSE_PS_H2_SLOTS,
        cluster=cluster,
        dispatch="grid" if use_grid else "ps",
        grid_splits=grid_splits,
        grid_pages=page_counts[0] if equal else 0,
        grid_partial_o=grid_o,
        grid_partial_lse=grid_lse,
    )


def pa_muse_fp8_ps_asm(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    context_lens: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    metadata: PaMuseFp8PsMetadata | None = None,
    output: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    q_len: int = 1,
    window_left: int = -1,
    num_workers: int | None = None,
    fuse_mode: str | None = None,
    timeout_us: int | None = None,
    check: bool | None = None,
) -> torch.Tensor:
    """Muse Spark FP8 paged attention on gfx1250, persistent-scheduling mode (PS8), one launch.

    query        : [batch * q_len, kv_heads * 8, 64] float8_e4m3fn
    key_cache    : [num_pages, 64, kv_heads, 64] float8_e4m3fn (value_cache likewise)
    context_lens : [batch] int32 on the GPU, KV length including the q_len new tokens
    kv_indptr    : [batch + 1] int32 on the GPU, cumsum of ceil(context_lens / 64)
    kv_indices   : int32 physical pages, request b at kv_indices[kv_indptr[b]:kv_indptr[b+1]]
    metadata     : get_pa_muse_fp8_ps_metadata(...) for these context_lens / q_len / kv_heads;
                   None builds it here (copies context_lens to the host: a device sync).
    sinks        : optional fp32 [kv_heads * 8] attention sinks (natural log), every row.
    q_len        : 1 (decode) or 8 (speculative verify, per-row causal mask)
    window_left  : -1 (full attention) or 2047 (2048-token window incl. the query)
    fuse_mode    : None (metadata.fuse_mode), "wait", "last" or "off" (timing only).
    timeout_us   : wait-mode poll limit per merger (None: 2000 us). A merger that waits longer
                   (its pieces' workgroups are not running: other streams hold the CUs) stops and
                   leaves its share to the group's completion, which merges the whole group:
                   always correct, slower. Counted in metadata.status (pa_muse_fp8_ps_status).
    check        : debug check after the launch (None: env AITER_PA_MUSE_PS_CHECK=1): syncs the
                   stream, warns when mergers timed out during this launch (fallback merges ran:
                   not every workgroup was resident) and, if a launch left counters non-zero (not
                   expected with PS8), warns and zeroes them. Not CUDA-graph safe.
    Softmax scale 1/sqrt(64), unit Q/K/V scales. Returns bf16 [batch * q_len, kv_heads * 8, 64].
    No allocation and no sync when `metadata` and `output` are given and check is off
    (CUDA-graph safe).
    """
    require_gfx1250_asm("pa_muse_fp8_ps_asm")
    kv_heads = key_cache.shape[2]
    if metadata is None:
        metadata = get_pa_muse_fp8_ps_metadata(
            context_lens, q_len, kv_heads, num_workers, device=query.device
        )
    if metadata.q_len != q_len or metadata.kv_heads != kv_heads:
        raise ValueError(
            "pa_muse_fp8_ps_asm: metadata built for another q_len / kv_heads"
        )
    mode = metadata.fuse_mode if fuse_mode is None else fuse_mode
    if mode not in _PA_MUSE_PS_MODES:
        raise ValueError(
            f"pa_muse_fp8_ps_asm: fuse_mode must be wait / last / off, got {mode}"
        )
    if mode == "wait" and metadata.fuse_mode != "wait":
        raise ValueError("pa_muse_fp8_ps_asm: wait mode needs a merger in every group")
    if output is None:
        output = torch.empty(query.shape, dtype=torch.bfloat16, device=query.device)
    if timeout_us is None:
        timeout_us = _PA_MUSE_PS_TIMEOUT_US
    if check is None:
        check = _os.environ.get("AITER_PA_MUSE_PS_CHECK", "0") not in ("", "0")
    if (
        metadata.dispatch == "grid"
        and sinks is None
        and window_left < 0
        and fuse_mode is None
    ):
        # dispatch rule (get_pa_muse_fp8_ps_metadata): equal lengths -> kv_indices is the page table
        batch = metadata.request_table.shape[0]
        table = kv_indices[: batch * metadata.grid_pages].view(batch, metadata.grid_pages)
        _pa_muse_fp8_asm(
            query,
            key_cache,
            value_cache,
            table,
            context_lens,
            output,
            metadata.grid_partial_o,
            metadata.grid_partial_lse,
            q_len,
            window_left,
            metadata.grid_splits,
            4,
        )
        metadata.last_launch = {
            "mode": "grid", "q8": False, "h2": False, "cluster": 0, "splits": metadata.grid_splits
        }
        return output
    before = metadata.status.tolist() if check and metadata.status is not None else None
    code = _pa_muse_fp8_ps_asm(
        query,
        key_cache,
        value_cache,
        context_lens,
        kv_indptr,
        kv_indices,
        metadata.work_indptr,
        metadata.work_info,
        metadata.split_o,
        metadata.split_lse,
        metadata.reduce_indptr,
        metadata.reduce_partial_map,
        metadata.request_table,
        metadata.counters,
        output,
        sinks,
        metadata.status,
        q_len,
        kv_heads,
        window_left,
        metadata.ring_slots,
        metadata.pipe,
        _PA_MUSE_PS_MODES[mode],
        1 if metadata.use_q8 else 0,
        int(timeout_us),
        -1 if metadata.use_h2 else 0,
        metadata.h2_slots,
        metadata.cluster,
    )
    names = {v: k for k, v in _PA_MUSE_PS_MODES.items()}
    metadata.last_launch = {
        "mode": names[code & 3],
        "q8": bool(code & 4),
        "h2": bool(code & 8),
        "cluster": (code >> 8) & 31,
    }
    if check:
        _pa_muse_fp8_ps_check(metadata, before)
    return output


def pa_muse_fp8_ps_status(metadata: PaMuseFp8PsMetadata, reset: bool = False) -> dict:
    """Status of the launches of `metadata` so far (syncs the current stream):
    timed_out_mergers (wait-mode mergers that stopped polling: not every workgroup was
    resident), fallback_merges (whole-group merges that replaced their shares:
    [by a merger ready after a timeout, by the group's last F add, by a worker's exit check]),
    counter_groups_nonzero (reduce groups whose 64-byte counters are not zero: 0 between
    launches). reset=True zeroes the status words."""
    torch.cuda.current_stream().synchronize()
    words = metadata.status.tolist() if metadata.status is not None else [0] * 4
    ctr = metadata.counters[: max(metadata.groups, 1) * _PA_MUSE_PS_COUNTER_BYTES // 4]
    nonzero = int((ctr.view(-1, _PA_MUSE_PS_COUNTER_BYTES // 4) != 0).any(dim=1).sum().item())
    if reset and metadata.status is not None:
        metadata.status.zero_()
    return {
        "timed_out_mergers": words[0],
        "fallback_merges": words[1:4],
        "counter_groups_nonzero": nonzero,
    }


def _pa_muse_fp8_ps_check(metadata: PaMuseFp8PsMetadata, before) -> None:
    st = pa_muse_fp8_ps_status(metadata)
    timed_out = st["timed_out_mergers"] - (before[0] if before else 0)
    merges = [a - b for a, b in zip(st["fallback_merges"], before[1:4] if before else [0] * 3)]
    if timed_out or any(merges):
        _warnings.warn(
            f"pa_muse_fp8_ps_asm: {timed_out} wait-mode mergers timed out in this launch (not "
            f"every workgroup was resident: CUs held by other streams or a CU mask?); the output "
            f"is correct ({sum(merges)} whole-group fallback merges) but the launch was slow. "
            f"Use fuse_mode='last' or fewer workers if this persists.",
            RuntimeWarning,
            stacklevel=3,
        )
    if st["counter_groups_nonzero"]:
        _warnings.warn(
            f"pa_muse_fp8_ps_asm: {st['counter_groups_nonzero']} reduce-group counters left "
            "non-zero (aborted launch?); zeroing them",
            RuntimeWarning,
            stacklevel=3,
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
    return env_flag_atoi("AITER_MLA_DECODE_PS1_ASM", "1")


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
    leaves parsing, the arch and both C++ rules to one cache lookup.
    """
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
        env.get("AITER_MLA_DECODE_PS1_ASM", "1"),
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
            # Mirrors the C++ gate, which tests max_seqlen_qo rather than the
            # sparse-collapsed length; a mismatch here would size the reduce
            # buffers for a fold the planner does not perform.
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
    # Sizing is a pure function of the arguments, the arch and two env flags;
    # cache it, since callers can ask on every step.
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
    if legacy_tiles is None:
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
