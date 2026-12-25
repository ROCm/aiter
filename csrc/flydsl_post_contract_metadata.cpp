// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Read current ordinary-Tensor metadata in one host-only call. The Python
// caller retains the original Tensor-subclass/FakeTensor validation path.
#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <cstdint>
#include <initializer_list>
#include <optional>

namespace py = pybind11;

namespace {
bool shape_is(const at::Tensor& tensor, std::initializer_list<int64_t> shape)
{
    if(tensor.dim() != static_cast<int64_t>(shape.size()))
        return false;
    int64_t axis = 0;
    for(const auto size : shape)
        if(tensor.size(axis++) != size)
            return false;
    return true;
}

py::object operand_metadata(const at::Tensor& out,
                            const at::Tensor& x,
                            const at::Tensor& residual,
                            const at::Tensor& post,
                            const at::Tensor& comb,
                            const std::optional<at::Tensor>& pre,
                            int reduce_mode)
{
    if(residual.dim() != 3 || residual.size(1) != 4 || residual.size(2) != 5120)
        return py::bool_(false);
    const auto device = residual.device();
    if(!device.is_cuda() || out.device() != device || x.device() != device ||
       post.device() != device || comb.device() != device ||
       (pre && pre->device() != device))
        return py::bool_(false);
    if(out.scalar_type() != at::kBFloat16 || x.scalar_type() != at::kBFloat16 ||
       residual.scalar_type() != at::kBFloat16)
        return py::bool_(false);
    const auto m = residual.size(0);
    const auto hidden = residual.size(2);
    if(!shape_is(x, {m, hidden}) || x.stride(1) != 1 ||
       residual.stride(2) != 1 || residual.stride(1) != hidden)
        return py::bool_(false);
    const bool out_shape = reduce_mode ? shape_is(out, {m, hidden})
                                      : shape_is(out, {m, 4, hidden});
    if(!out_shape || !out.is_contiguous())
        return py::bool_(false);
    if(post.scalar_type() != at::kFloat ||
       !(shape_is(post, {m, 4}) || shape_is(post, {m, 4, 1})) ||
       !post.is_contiguous() || comb.scalar_type() != at::kFloat ||
       !shape_is(comb, {m, 4, 4}) || !comb.is_contiguous())
        return py::bool_(false);
    if(reduce_mode == 1 &&
       (!pre || pre->scalar_type() != at::kFloat || !shape_is(*pre, {m, 4}) ||
        !pre->is_contiguous()))
        return py::bool_(false);

    const auto x_stride = x.stride(0);
    const auto residual_stride = residual.stride(0);
    std::array<uintptr_t, 6> addresses{};
    if(m != 0)
    {
        addresses = {reinterpret_cast<uintptr_t>(out.const_data_ptr()),
                     reinterpret_cast<uintptr_t>(x.const_data_ptr()),
                     reinterpret_cast<uintptr_t>(residual.const_data_ptr()),
                     reinterpret_cast<uintptr_t>(post.const_data_ptr()),
                     reinterpret_cast<uintptr_t>(comb.const_data_ptr()),
                     pre ? reinterpret_cast<uintptr_t>(pre->const_data_ptr()) : 0};
        if(reduce_mode != 0)
        {
            const auto out_begin = addresses[0];
            const auto out_end = out_begin + static_cast<uintptr_t>(m * hidden * 2);
            const std::array<uintptr_t, 5> extents = {
                static_cast<uintptr_t>(((m - 1) * x_stride + hidden) * 2),
                static_cast<uintptr_t>(((m - 1) * residual_stride + 4 * hidden) * 2),
                static_cast<uintptr_t>(m * 4 * 4),
                static_cast<uintptr_t>(m * 16 * 4),
                static_cast<uintptr_t>(m * 4 * 4)};
            for(size_t index = 0; index < (pre ? 5u : 4u); ++index)
                if(out_begin < addresses[index + 1] + extents[index] &&
                   addresses[index + 1] < out_end)
                    return py::bool_(false);
        }
        for(size_t index = 0; index < addresses.size(); ++index)
            if(addresses[index] % (index < 3 ? 16 : 4))
                return py::bool_(false);
    }
    py::tuple pointers(addresses.size());
    for(size_t index = 0; index < addresses.size(); ++index)
        pointers[index] = py::int_(addresses[index]);
    return py::make_tuple(m, hidden, device.index(), x_stride, residual_stride, pointers);
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module)
{
    module.def("operand_metadata", &operand_metadata);
}
