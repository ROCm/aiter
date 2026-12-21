// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Register the OPUS launch interfaces on the host pass only.
#ifndef __HIP_DEVICE_COMPILE__

#include "rocm_ops.hpp"
#include "aiter_stream.h"
#include "opus_bmm.h"
#include "opus_gemm.h"
#include "opus_gemm_grouped.h"

PYBIND11_MODULE(AITER_EXTENSION_NAME, m)
{
    AITER_SET_STREAM_PYBIND
    OPUS_GEMM_A16W16_LAUNCH_PYBIND;
    OPUS_GEMM_A16W16_GROUPED_LAUNCH_PYBIND;
    OPUS_GEMM_A16W16_K_GROUPED_LAUNCH_PYBIND;
    OPUS_GEMM_A8W8_LAUNCH_PYBIND;
    OPUS_GEMM_A8W8_BLOCKSCALE_LAUNCH_PYBIND;
    OPUS_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE_LAUNCH_PYBIND;
    OPUS_GEMM_A8W8_BLOCKSCALE_MXFP8_LAUNCH_PYBIND;
    OPUS_GEMM_A8W8_MXSCALE_BMM_LAUNCH_PYBIND;
    OPUS_GEMM_A4W4_LAUNCH_PYBIND;
    OPUS_GEMM_A4W4_K_GROUPED_LAUNCH_PYBIND;
}

#endif // !__HIP_DEVICE_COMPILE__
