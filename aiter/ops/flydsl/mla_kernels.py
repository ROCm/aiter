# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
from contextlib import nullcontext

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.runtime.device import get_rocm_arch

from aiter.jit.utils.chip_info import get_gfx_runtime, get_lds_capacity_bytes
from aiter.ops.mla_sparse_prefill_fp8 import (
    _HEADS_PER_GROUP,
    _KV_DIM,
    _MAX_I32,
    _MAX_Q_HEADS,
    _MAX_TOPK,
    _MAX_U32,
    _NOPE_DIM,
    _Q_DTYPES,
    _ROPE_DIM,
    _as_kv_2d,
    _check_no_storage_overlap,
    _is_fake_tensor,
    _is_plain_tensor,
    _is_valid_softmax_scale,
    _max_head_stride,
    _safe_get_gfx_runtime,
    _try_flatten_kv_2d,
    _validate_i32_1d,
    _validate_indices,
    _validate_lse_out,
    _validate_out,
    _validate_q_pair,
    _validate_scale,
    _validate_softmax_scale,
    _validate_valid_rows,
)

from .kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg

__all__ = [
    "flydsl_mla_decode_reduce",
    "flydsl_mla_pagesize1_bf16_bf16",
    "flydsl_mla_pagesize1_fp8_fp8",
    "flydsl_mla_pagesize64_fp8_fp8",
    "flydsl_mla_prefill_sparse_fp8",
    "flydsl_mla_prefill_sparse_fp8_supported",
]

_PAGESIZE1_NUM_Q_HEADS = (16, 32, 64, 96, 128)
_PAGESIZE1_PACKED_Q_HEADS = 64


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _require_runtime(condition, message):
    if not condition:
        raise RuntimeError(message)


def _require_layout(name, tensor, dtype, shape=None):
    """Check the dtype, shape and contiguity a kernel argument must satisfy.

    ``shape`` entries may be ``None`` to leave a dimension free.
    """
    _require(tensor.dtype == dtype, f"{name}: expected {dtype}, got {tensor.dtype}")
    if shape is not None:
        actual = tuple(tensor.shape)
        ok = len(actual) == len(shape) and all(
            want is None or got == want for got, want in zip(actual, shape)
        )
        _require(ok, f"{name}: expected shape {list(shape)}, got {list(actual)}")
    _require(tensor.is_contiguous(), f"{name}: expected a contiguous tensor")


def _validate_pagesize1_inputs(
    split_data,
    split_lse,
    final_output,
    q,
    kv_buffer,
    kv_page_indices,
    work_indptr,
    work_info,
    softmax_scale,
    q_scale,
    kv_scale,
    final_lse,
    max_seqlen_q,
    causal,
    qkv_dtype,
):
    arch = str(get_rocm_arch() or "").split(":", 1)[0]
    _require_runtime(
        arch in ("gfx1250", "gfx1250-strict"),
        f"expected gfx1250, got {arch or 'unknown'}",
    )
    softmax_scale = float(softmax_scale)
    max_seqlen_q = int(max_seqlen_q)
    total_q = q.size(0)
    num_q_heads = q.size(1)
    _require(
        num_q_heads in _PAGESIZE1_NUM_Q_HEADS,
        f"q: expected one of {list(_PAGESIZE1_NUM_Q_HEADS)} heads, got {num_q_heads}",
    )
    _require(
        max_seqlen_q in (1, 2, 3, 4) or num_q_heads > _PAGESIZE1_PACKED_Q_HEADS,
        f"max_seqlen_q: expected one of [1, 2, 3, 4], got {max_seqlen_q}",
    )
    _require(
        num_q_heads > _PAGESIZE1_PACKED_Q_HEADS
        or num_q_heads * max_seqlen_q <= 2 * _PAGESIZE1_PACKED_Q_HEADS,
        f"q: {num_q_heads} heads support max_seqlen_q up to "
        f"{min(4, 2 * _PAGESIZE1_PACKED_Q_HEADS // num_q_heads)}, got {max_seqlen_q}",
    )
    _require_layout("q", q, qkv_dtype, (total_q, num_q_heads, 576))
    _require_layout("kv_buffer", kv_buffer, qkv_dtype, (None, 1, 1, 576))
    _require_layout("split_data", split_data, torch.float32, (None, num_q_heads, 512))
    _require_layout(
        "split_lse", split_lse, torch.float32, (split_data.size(0), num_q_heads)
    )
    _require_layout(
        "final_output", final_output, torch.bfloat16, (total_q, num_q_heads, 512)
    )
    _require_layout("kv_page_indices", kv_page_indices, torch.int32)
    _require_layout("work_indptr", work_indptr, torch.int32)
    _require_layout("work_info", work_info, torch.int32, (None, 8))
    if qkv_dtype == torch.float8_e4m3fn:
        for name, scale in (("q_scale", q_scale), ("kv_scale", kv_scale)):
            _require(scale is not None, f"{name}: expected a float32 scalar tensor")
    # Only the work items the planner left un-split write here; the ones it did
    # split are the reduce's job. None means the caller wants no LSE at all.
    if final_lse is not None:
        _require_layout("final_lse", final_lse, torch.float32, (total_q, num_q_heads))

    properties = torch.cuda.get_device_properties(q.device)
    lds_size = getattr(properties, "shared_memory_per_multiprocessor", None)
    lds_size = int(lds_size) if lds_size is not None else get_lds_capacity_bytes(arch)
    return (
        work_indptr.numel() - 1,
        lds_size,
        softmax_scale,
        num_q_heads,
        max_seqlen_q,
        int(bool(causal)),
        int(final_lse is not None),
    )


def _run_pagesize1(
    launch,
    qkv_dtype,
    qkv_type,
    split_data,
    split_lse,
    final_output,
    q,
    kv_buffer,
    kv_page_indices,
    work_indptr,
    work_info,
    softmax_scale,
    q_scale,
    kv_scale,
    final_lse,
    max_seqlen_q,
    causal,
    qo_indptr,
    kv_indptr,
    g_kv_indptr,
    cp_world_size,
    cp_rank,
    stream,
):
    (
        num_cus,
        lds_size,
        softmax_scale,
        num_q_heads,
        max_seqlen_q,
        causal,
        write_final_lse,
    ) = _validate_pagesize1_inputs(
        split_data,
        split_lse,
        final_output,
        q,
        kv_buffer,
        kv_page_indices,
        work_indptr,
        work_info,
        softmax_scale,
        q_scale,
        kv_scale,
        final_lse,
        max_seqlen_q,
        causal,
        qkv_dtype,
    )
    cp_world_size = int(cp_world_size)
    cp_rank = int(cp_rank)
    _require(cp_world_size >= 1, f"cp_world_size: expected >= 1, got {cp_world_size}")
    cp_round_robin = int(cp_world_size > 1 and bool(causal))
    if cp_round_robin:
        _require(
            0 <= cp_rank < cp_world_size,
            f"cp_rank: expected in [0, {cp_world_size}), got {cp_rank}",
        )
        _require(
            qo_indptr is not None and kv_indptr is not None and g_kv_indptr is not None,
            "round-robin CP needs qo_indptr, kv_indptr and g_kv_indptr",
        )
        _require_layout("qo_indptr", qo_indptr, torch.int32, (None,))
        _require_layout("kv_indptr", kv_indptr, torch.int32, (qo_indptr.numel(),))
        _require_layout("g_kv_indptr", g_kv_indptr, torch.int32, (qo_indptr.numel(),))
    if stream is None:
        stream = torch.cuda.current_stream(q.device)
    buffers = (
        ptr_arg(split_data, fx.Float32),
        ptr_arg(split_lse, fx.Float32),
        ptr_arg(final_output, fx.BFloat16),
        (
            flyc.from_c_void_p(fx.Float32, 0)
            if final_lse is None
            else ptr_arg(final_lse, fx.Float32)
        ),
        ptr_arg(q, qkv_type),
        ptr_arg(kv_buffer, qkv_type),
        ptr_arg(kv_page_indices, fx.Int32),
        ptr_arg(work_indptr, fx.Int32),
        ptr_arg(work_info, fx.Int32),
        *(
            (
                flyc.from_c_void_p(fx.Float32, 0)
                if scale is None
                else ptr_arg(scale, fx.Float32)
            )
            for scale in (q_scale, kv_scale)
        ),
        softmax_scale,
        kv_buffer.size(0),
        kv_page_indices.numel(),
        (
            ptr_arg(qo_indptr, fx.Int32)
            if cp_round_robin
            else flyc.from_c_void_p(fx.Int32, 0)
        ),
        (
            ptr_arg(kv_indptr, fx.Int32)
            if cp_round_robin
            else flyc.from_c_void_p(fx.Int32, 0)
        ),
        (
            ptr_arg(g_kv_indptr, fx.Int32)
            if cp_round_robin
            else flyc.from_c_void_p(fx.Int32, 0)
        ),
        cp_world_size if cp_round_robin else 1,
        cp_rank if cp_round_robin else 0,
    )
    _run_compiled(
        launch,
        *buffers,
        num_q_heads,
        max_seqlen_q,
        causal,
        cp_round_robin,
        write_final_lse,
        num_cus,
        lds_size,
        stream,
        specialization_key=(
            num_q_heads,
            max_seqlen_q,
            causal,
            cp_round_robin,
            write_final_lse,
            num_cus,
            lds_size,
        ),
    )


def flydsl_mla_pagesize1_fp8_fp8(
    split_data,
    split_lse,
    final_output,
    q,
    kv_buffer,
    kv_page_indices,
    work_indptr,
    work_info,
    softmax_scale,
    *,
    q_scale,
    kv_scale,
    final_lse=None,
    max_seqlen_q=1,
    causal=False,
    qo_indptr=None,
    kv_indptr=None,
    g_kv_indptr=None,
    cp_world_size=1,
    cp_rank=0,
    stream=None,
):
    from .kernels.mla_gfx1250.mla_pagesize1_fp8_fp8 import (
        launch_mla_pagesize1_fp8_fp8,
    )

    _run_pagesize1(
        launch_mla_pagesize1_fp8_fp8,
        torch.float8_e4m3fn,
        fx.Int8,
        split_data,
        split_lse,
        final_output,
        q,
        kv_buffer,
        kv_page_indices,
        work_indptr,
        work_info,
        softmax_scale,
        q_scale,
        kv_scale,
        final_lse,
        max_seqlen_q,
        causal,
        qo_indptr,
        kv_indptr,
        g_kv_indptr,
        cp_world_size,
        cp_rank,
        stream,
    )


def flydsl_mla_pagesize1_bf16_bf16(
    split_data,
    split_lse,
    final_output,
    q,
    kv_buffer,
    kv_page_indices,
    work_indptr,
    work_info,
    softmax_scale,
    *,
    final_lse=None,
    max_seqlen_q=1,
    causal=False,
    qo_indptr=None,
    kv_indptr=None,
    g_kv_indptr=None,
    cp_world_size=1,
    cp_rank=0,
    stream=None,
):
    """BF16 Q/KV form of :func:`flydsl_mla_pagesize1_fp8_fp8`; no scales."""
    from .kernels.mla_gfx1250.mla_pagesize1_bf16_bf16 import (
        launch_mla_pagesize1_bf16_bf16,
    )

    _run_pagesize1(
        launch_mla_pagesize1_bf16_bf16,
        torch.bfloat16,
        fx.BFloat16,
        split_data,
        split_lse,
        final_output,
        q,
        kv_buffer,
        kv_page_indices,
        work_indptr,
        work_info,
        softmax_scale,
        None,
        None,
        final_lse,
        max_seqlen_q,
        causal,
        qo_indptr,
        kv_indptr,
        g_kv_indptr,
        cp_world_size,
        cp_rank,
        stream,
    )


def _validate_pagesize64_inputs(
    split_data,
    split_lse,
    q,
    kv_buffer,
    kv_indptr,
    kv_page_indices,
    kv_last_page_lens,
    qo_indptr,
    num_kv_splits_indptr,
    q_scale,
    kv_scale,
    num_splits,
    page_size,
):

    batch = q.size(0)
    fp8 = torch.float8_e4m3fn
    _require_layout("kv_buffer", kv_buffer, fp8, (None, 64 * 576))
    for name, tensor, shape in (
        ("kv_indptr", kv_indptr, (batch + 1,)),
        ("kv_page_indices", kv_page_indices, None),
        ("kv_last_page_lens", kv_last_page_lens, (batch,)),
        ("qo_indptr", qo_indptr, (batch + 1,)),
        ("num_kv_splits_indptr", num_kv_splits_indptr, (batch + 1,)),
        ("q_scale", q_scale, (1,)),
        ("kv_scale", kv_scale, (1,)),
    ):
        dtype = torch.float32 if name.endswith("scale") else torch.int32
        _require_layout(name, tensor, dtype, shape)

    if num_splits == 1:
        _require_layout("split_data", split_data, torch.bfloat16, (batch, 128, 512))
    else:
        _require_layout(
            "split_data", split_data, torch.float32, (batch, num_splits, 128, 512)
        )
    _require_layout("split_lse", split_lse, torch.float32, (batch, num_splits, 128, 1))
    return batch


def flydsl_mla_pagesize64_fp8_fp8(
    split_data,
    split_lse,
    q,
    kv_buffer,
    kv_indptr,
    kv_page_indices,
    kv_last_page_lens,
    qo_indptr,
    num_kv_splits_indptr,
    q_scale,
    kv_scale,
    softmax_scale,
    num_splits,
    *,
    page_size=64,
    stream=None,
):
    batch = _validate_pagesize64_inputs(
        split_data,
        split_lse,
        q,
        kv_buffer,
        kv_indptr,
        kv_page_indices,
        kv_last_page_lens,
        qo_indptr,
        num_kv_splits_indptr,
        q_scale,
        kv_scale,
        num_splits,
        page_size,
    )
    from .kernels.mla_gfx1250.mla_pagesize64_fp8_fp8 import (
        launch_mla_pagesize64_fp8_fp8,
    )

    if stream is None:
        stream = torch.cuda.current_stream(q.device)
    output_type = fx.BFloat16 if num_splits == 1 else fx.Float32
    _run_compiled(
        launch_mla_pagesize64_fp8_fp8,
        ptr_arg(split_data, output_type),
        ptr_arg(split_lse, fx.Float32),
        ptr_arg(q, fx.Int8),
        ptr_arg(kv_buffer, fx.Int8),
        ptr_arg(kv_indptr, fx.Int32),
        ptr_arg(kv_page_indices, fx.Int32),
        ptr_arg(kv_last_page_lens, fx.Int32),
        ptr_arg(qo_indptr, fx.Int32),
        ptr_arg(num_kv_splits_indptr, fx.Int32),
        ptr_arg(q_scale, fx.Float32),
        ptr_arg(kv_scale, fx.Float32),
        float(softmax_scale),
        batch,
        num_splits,
        int(num_splits == 1),
        stream,
        specialization_key=int(num_splits == 1),
    )


def flydsl_mla_decode_reduce(
    split_data,  # fp32 [total_tokens, num_splits, num_heads, v_head_dim]
    split_lse,  # fp32 [total_tokens, num_splits, num_heads, 1]
    seqused_k,  # int32 [batch]
    out,  # [total_tokens, num_heads, v_head_dim]
    num_splits,
    num_tokens_per_seq,
    stream=None,
):
    """Merge the per-split partials of :func:`flydsl_mla_decode_fwd` into ``out``.

    Split out as its own entry point so a caller that ran stage 1 with
    ``skip_reduce`` can drive the merge itself, and so the two stages can be
    timed independently.
    """
    from .kernels.mla_reduce import compile_mla_decode_reduce

    total_tokens, _, num_heads, v_head_dim = split_data.shape
    out_dtype = "bf16" if out.dtype == torch.bfloat16 else "fp16"
    launch = compile_mla_decode_reduce(H=num_heads, Dv=v_head_dim, out_dtype=out_dtype)
    if stream is None:
        stream = torch.cuda.current_stream(out.device)
    out_type = fx.BFloat16 if out_dtype == "bf16" else fx.Float16
    _run_compiled(
        launch,
        ptr_arg(split_data, fx.Float32),
        ptr_arg(split_lse, fx.Float32),
        ptr_arg(seqused_k, fx.Int32),
        ptr_arg(out, out_type),
        total_tokens,
        seqused_k.numel(),
        num_splits,
        num_tokens_per_seq,
        stream,
    )
    return out


_SPARSE_PREFILL_INT16_MAX_ROWS = 32767
_SPARSE_PREFILL_KV_DTYPES = (torch.float8_e4m3fn,)


def _launch_mla_prefill_sparse_fp8_validated(
    q_nope,
    q_rope,
    kv_a_2d,
    idx_a_buf,
    out,
    lse,
    sm_scale,
    device,
    M,
    H,
    *,
    indptr_a=None,
    tl_a=None,
    q_scale=None,
    kv_scale_a=None,
    kv_b_2d=None,
    idx_b=None,
    indptr_b=None,
    tl_b=None,
    kv_scale_b=None,
    vr=None,
    allow_int16_idx=True,
    num_waves=None,
    pad_amount=16,
    num_stages=2,
    split_kv=1,
    stream=None,
):
    """Launch the gfx1250 kernel on already-validated tensors (caller holds stream_ctx)."""
    P_a = int(kv_a_2d.shape[0])
    csr_a = indptr_a is not None
    len_a = tl_a is not None
    if csr_a:
        topk_a = 0
        idx_a_stride_m = 0
        indptr_a_ptr = ptr_arg(indptr_a, fx.Int32)
    else:
        topk_a = int(idx_a_buf.shape[1])
        idx_a_stride_m = int(idx_a_buf.stride(0))
        indptr_a_ptr = flyc.from_c_void_p(fx.Int32, 0)
    tl_a_ptr = ptr_arg(tl_a, fx.Int32) if len_a else flyc.from_c_void_p(fx.Int32, 0)
    even_n = int((not csr_a) and (not len_a) and ((topk_a % 64) == 0))
    use_i16 = int(bool(allow_int16_idx) and (P_a <= _SPARSE_PREFILL_INT16_MAX_ROWS))

    two_banks = int(kv_b_2d is not None)
    if two_banks:
        P_b = int(kv_b_2d.shape[0])
        csr_b = indptr_b is not None
        len_b = tl_b is not None
        if csr_b:
            topk_b = 0
            idx_b_stride_m = 0
            indptr_b_ptr = ptr_arg(indptr_b, fx.Int32)
        else:
            topk_b = int(idx_b.shape[1])
            idx_b_stride_m = int(idx_b.stride(0))
            indptr_b_ptr = flyc.from_c_void_p(fx.Int32, 0)
        tl_b_ptr = ptr_arg(tl_b, fx.Int32) if len_b else flyc.from_c_void_p(fx.Int32, 0)
        even_n = int(
            bool(even_n) and (not csr_b) and (not len_b) and ((topk_b % 64) == 0)
        )
        use_i16 = int(bool(use_i16) and (P_b <= _SPARSE_PREFILL_INT16_MAX_ROWS))
        kv_b_stride_n = int(kv_b_2d.stride(0))
        kv_b_arg = kv_b_2d
        idx_b_arg = idx_b
    else:
        csr_b = False
        len_b = False
        kv_b_arg = kv_a_2d
        idx_b_arg = idx_a_buf
        P_b = 1
        topk_b = 0
        kv_b_stride_n = int(kv_a_2d.stride(0))
        idx_b_stride_m = idx_a_stride_m
        indptr_b_ptr = flyc.from_c_void_p(fx.Int32, 0)
        tl_b_ptr = flyc.from_c_void_p(fx.Int32, 0)

    if csr_a and (csr_b or not two_banks):
        use_csr = 1
    elif csr_a:
        use_csr = 2
    elif csr_b:
        use_csr = 3
    else:
        use_csr = 0
    has_topk_len = int(len_a) | (int(len_b) << 1)

    q_is_fp8 = int(q_nope.dtype == torch.float8_e4m3fn)
    eff_q_scale = q_scale if q_is_fp8 else None
    has_scales = int(
        eff_q_scale is not None
        or kv_scale_a is not None
        or (bool(two_banks) and kv_scale_b is not None)
    )
    q_scale_ptr = (
        ptr_arg(eff_q_scale, fx.Float32)
        if eff_q_scale is not None
        else flyc.from_c_void_p(fx.Float32, 0)
    )
    kv_scale_a_ptr = (
        ptr_arg(kv_scale_a, fx.Float32)
        if kv_scale_a is not None
        else flyc.from_c_void_p(fx.Float32, 0)
    )
    kv_scale_b_ptr = (
        ptr_arg(kv_scale_b, fx.Float32)
        if (two_banks and kv_scale_b is not None)
        else flyc.from_c_void_p(fx.Float32, 0)
    )
    has_valid_rows = int(vr is not None)
    vr_ptr = ptr_arg(vr, fx.Int8) if has_valid_rows else flyc.from_c_void_p(fx.Int8, 0)

    return_lse = lse is not None
    if return_lse:
        lse_ptr = ptr_arg(lse, fx.Float32)
        lse_stride_m, lse_stride_h = int(lse.stride(0)), int(lse.stride(1))
    else:
        lse_ptr = flyc.from_c_void_p(fx.Float32, 0)
        lse_stride_m, lse_stride_h = 0, 0

    from .kernels.mla_gfx1250.mla_prefill_sparse_fp8 import (
        launch_mla_prefill_sparse_fp8,
    )

    q_fx_ty = fx.Int8 if q_is_fp8 else fx.BFloat16
    kv_a_stride_n = int(kv_a_2d.stride(0))
    if num_waves is None:
        num_waves = 1 if use_i16 else 2

    spec_key = (
        int(H),
        kv_a_stride_n,
        kv_b_stride_n,
        q_is_fp8,
        two_banks,
        even_n,
        has_valid_rows,
        int(return_lse),
        use_i16,
        int(num_waves),
        int(pad_amount),
        int(num_stages),
        int(split_kv),
        use_csr,
        has_topk_len,
        has_scales,
    )

    if stream is None:
        launch_stream = current_stream_arg(device)
    elif isinstance(stream, torch.cuda.Stream):
        launch_stream = fx.Stream(stream.cuda_stream)
    else:
        launch_stream = stream

    with torch.cuda.device(device):
        _run_compiled(
            launch_mla_prefill_sparse_fp8,
            ptr_arg(q_nope, q_fx_ty),
            ptr_arg(q_rope, q_fx_ty),
            ptr_arg(kv_a_2d, fx.Int8),
            ptr_arg(idx_a_buf, fx.Int32),
            ptr_arg(kv_b_arg, fx.Int8),
            ptr_arg(idx_b_arg, fx.Int32),
            vr_ptr,
            indptr_a_ptr,
            indptr_b_ptr,
            tl_a_ptr,
            tl_b_ptr,
            q_scale_ptr,
            kv_scale_a_ptr,
            kv_scale_b_ptr,
            ptr_arg(out, fx.BFloat16),
            lse_ptr,
            int(M),
            P_a,
            P_b,
            topk_a,
            topk_b,
            int(q_nope.stride(0)),
            int(q_nope.stride(1)),
            int(q_rope.stride(0)),
            int(q_rope.stride(1)),
            idx_a_stride_m,
            idx_b_stride_m,
            int(out.stride(0)),
            int(out.stride(1)),
            lse_stride_m,
            lse_stride_h,
            float(sm_scale),
            *spec_key,
            launch_stream,
            specialization_key=spec_key,
        )


def flydsl_mla_prefill_sparse_fp8_supported(
    q_nope, q_rope, kv, d_v=512, *, softmax_scale=None, topk=None
):
    """Return True if inputs match the gfx1250 raw-576B FlyDSL sparse MLA prefill kernel."""
    arch = _safe_get_gfx_runtime(get_gfx_runtime)
    if arch != "gfx1250" or d_v != _NOPE_DIM:
        return False
    if softmax_scale is not None and not _is_valid_softmax_scale(softmax_scale):
        return False
    if topk is not None and (
        isinstance(topk, bool)
        or not isinstance(topk, int)
        or not (0 <= topk <= _MAX_TOPK)
    ):
        return False
    if not (
        _is_plain_tensor(q_nope) and _is_plain_tensor(q_rope) and _is_plain_tensor(kv)
    ):
        return False
    if not (
        q_nope.is_cuda
        and q_rope.device == q_nope.device
        and kv.device == q_nope.device
        and q_nope.ndim == 3
        and q_rope.ndim == 3
    ):
        return False
    M, H, d_nope = q_nope.shape
    if not (
        0 <= M <= _MAX_I32
        and H > 0
        and H % _HEADS_PER_GROUP == 0
        and H <= _MAX_Q_HEADS
        and d_nope == _NOPE_DIM
        and tuple(q_rope.shape) == (M, H, _ROPE_DIM)
        and q_nope.dtype in _Q_DTYPES
        and q_rope.dtype == q_nope.dtype
        and q_nope.stride(-1) == 1
        and q_rope.stride(-1) == 1
    ):
        return False
    q_elem = q_nope.element_size()
    if not (
        0 <= q_nope.stride(1) <= _max_head_stride(q_elem, _NOPE_DIM)
        and 0 <= q_rope.stride(1) <= _max_head_stride(q_elem, _ROPE_DIM)
    ):
        return False
    if (
        (q_nope.stride(1) * q_elem) % 16 != 0
        or (q_rope.stride(1) * q_elem) % 16 != 0
        or (M > 1 and (q_nope.stride(0) * q_elem) % 16 != 0)
        or (M > 1 and (q_rope.stride(0) * q_elem) % 16 != 0)
    ):
        return False
    if M > 0 and (
        (not _is_fake_tensor(q_nope) and q_nope.data_ptr() % 16 != 0)
        or (not _is_fake_tensor(q_rope) and q_rope.data_ptr() % 16 != 0)
    ):
        return False
    if kv.ndim < 2 or kv.dtype not in _SPARSE_PREFILL_KV_DTYPES:
        return False
    kv_2d = _try_flatten_kv_2d(kv)
    if kv_2d is None:
        return False
    if not (
        (M == 0 or kv_2d.shape[0] > 0)
        and kv_2d.shape[0] <= _MAX_I32
        and kv_2d.shape[1] >= _KV_DIM
        and kv_2d.stride(1) == 1
        and _KV_DIM <= kv_2d.stride(0) <= _MAX_U32
        and (kv_2d.stride(0) % 4) == 0
    ):
        return False
    return not (
        kv_2d.numel() > 0 and not _is_fake_tensor(kv_2d) and kv_2d.data_ptr() % 4 != 0
    )


def flydsl_mla_prefill_sparse_fp8(
    q_nope,
    q_rope,
    kv_a,
    indices_a,
    sm_scale,
    *,
    indptr_a=None,
    topk_length_a=None,
    q_scale=None,
    kv_scale_a=None,
    kv_b=None,
    indices_b=None,
    indptr_b=None,
    topk_length_b=None,
    kv_scale_b=None,
    valid_rows=None,
    return_lse=False,
    out=None,
    lse_out=None,
    allow_int16_idx=True,
    num_waves=None,
    pad_amount=16,
    num_stages=2,
    split_kv=1,
    stream=None,
):
    """Raw-576B FP8 sparse MLA prefill & single-launch dual-bank on gfx1250.

    Shapes and layouts:
    - ``q_nope`` ``[M, H, 512]`` and ``q_rope`` ``[M, H, 64]``: matching
      ``bfloat16`` or ``float8_e4m3fn`` CUDA tensors with ``H`` a positive
      multiple of 16 up to ``65535 * 16``, 16-byte aligned ``data_ptr`` and
      row/head strides, unit last stride, and head strides bounded so
      16-head-group 32-bit byte offsets never wrap
      (``15 * stride_h * elem_bytes + row_bytes <= 0xFFFFFFFF``).
    - ``kv_a`` / ``kv_b``: raw 576-byte ``float8_e4m3fn`` KV pools (``[N, 576]``,
      ``[N, 1, 576]``, or view-flattenable ``>=3D``) with 4-byte aligned
      ``data_ptr`` and 4-byte aligned row stride in ``[576, 0xFFFFFFFF]``.
    - ``indices_a`` / ``indices_b``: dense ``[M, K]`` (or ``[M, 1, K]``) with
      ``K <= (1 << 29) - 64``, or 1D CSR ``indices[nnz]`` paired with
      ``indptr[M + 1]``. ``int64`` indices are range-masked in ``int64`` against
      ``[0, N)`` before narrowing to ``int32``; ``int64`` ``topk_length`` values
      are clamped to ``[0, max_k]`` before narrowing to ``int32``.
    - ``q_scale``: optional 1-element device FP32 scale applied only for FP8
      queries and ignored when ``q_nope.dtype == torch.bfloat16``.
    - ``kv_scale_a`` / ``kv_scale_b``: optional per-bank 1-element device FP32
      decoding scales.
    - ``stream``: ``None`` (current stream), a ``torch.cuda.Stream`` on the
      same device (all metadata casts/copies, output allocations, and launch run
      on that stream, normalized to ``fx.Stream``), or an opaque ``fx.Stream``
      (inputs requiring internal temporary casts/copies are rejected).

    Host-validated vs device-side preconditions:
    - CSR ``indptr`` contents are not synchronized to the host: callers must
      ensure ``0 <= indptr[r] <= indptr[r + 1] <= nnz`` and
      ``indptr[r + 1] - indptr[r] <= (1 << 29) - 64`` for every row ``r``.
    - ``|sm_scale| * log2(e) <= fp32.max`` is enforced on the host.

    HIPGraph note:
    - Warm up each specialization eagerly before HIPGraph capture.
    """
    arch = _safe_get_gfx_runtime(get_gfx_runtime)
    if arch != "gfx1250":
        raise NotImplementedError(
            "flydsl_mla_prefill_sparse_fp8 requires non-strict gfx1250 "
            f"(plain FP8 K128 WMMA), got {arch or 'unknown'}"
        )
    sm_scale_f = _validate_softmax_scale("sm_scale", sm_scale)
    M, H, device = _validate_q_pair(q_nope, q_rope)
    _require(
        (kv_b is None) == (indices_b is None),
        "kv_b and indices_b must be provided together",
    )
    _require(
        kv_b is not None
        or (indptr_b is None and topk_length_b is None and kv_scale_b is None),
        "bank-B arguments require kv_b and indices_b",
    )
    _require(
        lse_out is None or return_lse,
        "supplying lse_out requires return_lse=True",
    )
    if num_waves is not None:
        _require(
            type(num_waves) is int and num_waves in (1, 2, 4),
            f"num_waves: expected 1, 2, or 4, got {num_waves!r}",
        )
    _require(
        type(pad_amount) is int and pad_amount in (0, 16),
        f"pad_amount: expected 0 or 16, got {pad_amount!r}",
    )
    _require(
        type(num_stages) is int and num_stages in (2, 3),
        f"num_stages: expected 2 or 3, got {num_stages!r}",
    )
    _require(
        type(split_kv) is int and split_kv in (0, 1),
        f"split_kv: expected 0 or 1, got {split_kv!r}",
    )

    allow_copies = True
    if stream is None:
        stream_ctx = nullcontext()
    elif isinstance(stream, torch.cuda.Stream):
        _require(
            stream.device == device,
            f"stream: expected device {device}, got {stream.device}",
        )
        stream_ctx = torch.cuda.stream(stream)
    elif isinstance(stream, fx.Stream):
        allow_copies = False
        stream_ctx = nullcontext()
    else:
        raise ValueError(
            f"stream: expected torch.cuda.Stream or fx.Stream, got {type(stream).__name__}"
        )

    kv_a_2d = _as_kv_2d("kv_a", kv_a, device, allow_empty=(M == 0))
    kv_rows_a = kv_a_2d.shape[0]
    two_banks = kv_b is not None
    kv_b_2d = (
        _as_kv_2d("kv_b", kv_b, device, allow_empty=(M == 0)) if two_banks else None
    )
    kv_rows_b = kv_b_2d.shape[0] if two_banks else 0
    q_is_fp8 = q_nope.dtype == torch.float8_e4m3fn

    with torch.cuda.device(device), stream_ctx:
        if indptr_a is not None:
            idx_a_buf = _validate_indices(
                "indices_a",
                indices_a,
                True,
                M,
                kv_rows_a,
                device,
                allow_copies=allow_copies,
            )
            indptr_a_1d = _validate_i32_1d(
                "indptr_a",
                indptr_a,
                M + 1,
                device,
                max_val=idx_a_buf.numel(),
                allow_copies=allow_copies,
            )
            max_tl_a = _MAX_TOPK
        else:
            indptr_a_1d = None
            idx_a_buf = _validate_indices(
                "indices_a",
                indices_a,
                False,
                M,
                kv_rows_a,
                device,
                allow_copies=allow_copies,
            )
            max_tl_a = idx_a_buf.shape[1]
        tl_a_1d = _validate_i32_1d(
            "topk_length_a",
            topk_length_a,
            M,
            device,
            max_val=max_tl_a,
            allow_copies=allow_copies,
        )

        if two_banks:
            if indptr_b is not None:
                idx_b_buf = _validate_indices(
                    "indices_b",
                    indices_b,
                    True,
                    M,
                    kv_rows_b,
                    device,
                    allow_copies=allow_copies,
                )
                indptr_b_1d = _validate_i32_1d(
                    "indptr_b",
                    indptr_b,
                    M + 1,
                    device,
                    max_val=idx_b_buf.numel(),
                    allow_copies=allow_copies,
                )
                max_tl_b = _MAX_TOPK
            else:
                indptr_b_1d = None
                idx_b_buf = _validate_indices(
                    "indices_b",
                    indices_b,
                    False,
                    M,
                    kv_rows_b,
                    device,
                    allow_copies=allow_copies,
                )
                max_tl_b = idx_b_buf.shape[1]
            tl_b_1d = _validate_i32_1d(
                "topk_length_b",
                topk_length_b,
                M,
                device,
                max_val=max_tl_b,
                allow_copies=allow_copies,
            )
        else:
            indptr_b_1d = None
            idx_b_buf = None
            tl_b_1d = None

        vr = _validate_valid_rows(valid_rows, M, device, allow_copies=allow_copies)
        out = _validate_out(out, M, H, device)
        lse = _validate_lse_out(lse_out, M, H, device) if return_lse else None

        q_scale_v = _validate_scale(
            "q_scale",
            q_scale,
            device,
            allow_copies=allow_copies,
            materialize=q_is_fp8,
        )
        kv_scale_a_v = _validate_scale(
            "kv_scale_a", kv_scale_a, device, allow_copies=allow_copies
        )
        kv_scale_b_v = (
            _validate_scale("kv_scale_b", kv_scale_b, device, allow_copies=allow_copies)
            if two_banks
            else None
        )

        _check_no_storage_overlap(
            [("out", out), ("lse_out", lse)],
            [
                ("q_nope", q_nope),
                ("q_rope", q_rope),
                ("kv_a", kv_a),
                ("indices_a", indices_a),
                ("indptr_a", indptr_a),
                ("topk_length_a", topk_length_a),
                ("q_scale", q_scale),
                ("kv_scale_a", kv_scale_a),
                ("kv_b", kv_b),
                ("indices_b", indices_b),
                ("indptr_b", indptr_b),
                ("topk_length_b", topk_length_b),
                ("kv_scale_b", kv_scale_b),
                ("valid_rows", valid_rows),
            ],
        )

        if M == 0:
            if return_lse:
                return out, lse
            return out

        _launch_mla_prefill_sparse_fp8_validated(
            q_nope,
            q_rope,
            kv_a_2d,
            idx_a_buf,
            out,
            lse,
            sm_scale_f,
            device,
            M,
            H,
            indptr_a=indptr_a_1d,
            tl_a=tl_a_1d,
            q_scale=q_scale_v,
            kv_scale_a=kv_scale_a_v,
            kv_b_2d=kv_b_2d,
            idx_b=idx_b_buf,
            indptr_b=indptr_b_1d,
            tl_b=tl_b_1d,
            kv_scale_b=kv_scale_b_v,
            vr=vr,
            allow_int16_idx=allow_int16_idx,
            num_waves=num_waves,
            pad_amount=pad_amount,
            num_stages=num_stages,
            split_kv=split_kv,
            stream=stream,
        )
    if return_lse:
        return out, lse
    return out
