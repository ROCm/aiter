// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

#include "aiter_tensor.h"

#include "aiter_ctypes_error.h"

#include "aiter_hip_common.h"
#include "mla_decode_a16w8_qh16_gfx942.hpp"

AITER_CTYPES_ERROR_DEF

namespace {

void check_tensor(const aiter_tensor_t* t, AiterDtype dtype, const char* name)
{
    AITER_CHECK(t != nullptr && t->dtype() == dtype && t->is_contiguous() && t->is_gpu(),
                "mla_decode_a16w8_qh16_gfx942_fwd: ",
                name,
                " must be a contiguous ",
                AiterDtype_to_str(dtype),
                " GPU tensor.");
}

} // namespace

AITER_CTYPES_DEFINE_ENTRYPOINT_VOID(mla_decode_a16w8_qh16_gfx942_fwd,
                                    (aiter_tensor_t * q,
                                     aiter_tensor_t* kv,
                                     aiter_tensor_t* kv_indices,
                                     aiter_tensor_t* work_indptr,
                                     aiter_tensor_t* work_info_set,
                                     float softmax_scale,
                                     aiter_tensor_t* logits,
                                     aiter_tensor_t* attn_lse,
                                     aiter_tensor_t* out,
                                     aiter_tensor_t* kv_scale,
                                     hipStream_t stream),
                                    (q,
                                     kv,
                                     kv_indices,
                                     work_indptr,
                                     work_info_set,
                                     softmax_scale,
                                     logits,
                                     attn_lse,
                                     out,
                                     kv_scale,
                                     stream))
{
    AITER_CHECK(get_gpu_arch() == "gfx942", __func__, ": gfx942 only.");
    check_tensor(q, AITER_DTYPE_bf16, "q");
    check_tensor(kv, AITER_DTYPE_fp8, "kv");
    check_tensor(kv_indices, AITER_DTYPE_i32, "kv_indices");
    check_tensor(work_indptr, AITER_DTYPE_i32, "work_indptr");
    check_tensor(work_info_set, AITER_DTYPE_i32, "work_info_set");
    check_tensor(logits, AITER_DTYPE_fp32, "logits");
    check_tensor(attn_lse, AITER_DTYPE_fp32, "attn_lse");
    check_tensor(out, AITER_DTYPE_bf16, "out");
    check_tensor(kv_scale, AITER_DTYPE_fp32, "kv_scale");
    AITER_CHECK(q->dim() == 3 && q->size(1) == 16 && q->size(2) == 576,
                __func__,
                ": q must be [total_q, 16, 576].");
    AITER_CHECK(kv->size(-1) == 576 && kv->numel() % 576 == 0,
                __func__,
                ": kv rows must be 576 wide, page_size 1.");
    AITER_CHECK(
        kv->numel() <= (size_t(1) << 32), __func__, ": kv must hold at most 2^32 elements.");
    AITER_CHECK(out->dim() == 3 && out->size(0) == q->size(0) && out->size(1) == 16 &&
                    out->size(2) == 512,
                __func__,
                ": out must be [total_q, 16, 512].");
    AITER_CHECK(
        work_info_set->numel() % 8 == 0, __func__, ": work_info_set must be [num_work, 8].");
    AITER_CHECK(kv_scale->numel() >= 1, __func__, ": kv_scale must hold one value.");

    const int num_workers = static_cast<int>(work_indptr->numel()) - 1;
    if(num_workers <= 0)
        return;
    const HipDeviceGuard device_guard(q->device_id);
    HIP_CALL(aiter_mla_a16w8_qh16_gfx942::launch(kv->data_ptr(),
                                                 static_cast<const int*>(kv_indices->data_ptr()),
                                                 q->data_ptr(),
                                                 static_cast<const int*>(work_indptr->data_ptr()),
                                                 static_cast<const int*>(work_info_set->data_ptr()),
                                                 static_cast<float*>(logits->data_ptr()),
                                                 static_cast<float*>(attn_lse->data_ptr()),
                                                 out->data_ptr(),
                                                 softmax_scale,
                                                 static_cast<const float*>(kv_scale->data_ptr()),
                                                 num_workers,
                                                 stream,
                                                 static_cast<int>(work_info_set->size(0))));
}
