// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#include "aiter_stream.h"
#include "rocm_ops.hpp"

namespace aiter {
void two_rank_quant_reduce_scatter(int64_t _fa,
                                   const aiter_tensor_t& inp,
                                   const aiter_tensor_t& out,
                                   int64_t self_buf,
                                   int64_t peer_buf,
                                   int64_t scale_off,
                                   int64_t slot_bytes,
                                   bool hw_cvt);
}

PYBIND11_MODULE(AITER_EXTENSION_NAME, m)
{
    AITER_SET_STREAM_PYBIND;
    m.def("two_rank_quant_reduce_scatter",
          &aiter::two_rank_quant_reduce_scatter,
          py::arg("_fa"),
          py::arg("inp"),
          py::arg("out"),
          py::arg("self_buf"),
          py::arg("peer_buf"),
          py::arg("scale_off"),
          py::arg("slot_bytes"),
          py::arg("hw_cvt") = true);
}
