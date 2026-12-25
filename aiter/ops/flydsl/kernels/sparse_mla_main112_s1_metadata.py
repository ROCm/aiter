# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host-only metadata validation for the complete main112/S1 FlyDSL call.

The extension reads Tensor metadata and storage envelopes only. It neither
loads a GPU image nor launches a kernel, allocates workspace, reads CSR values,
or caches an invocation's Tensor, pointer, scalar, or stream. GPU computation
continues through the ordinary public CompiledFunction in the caller.
"""

import functools
import hashlib
from pathlib import Path
import time


_CPP_SOURCE = r"""
#include <ATen/core/Tensor.h>
#include <c10/core/Storage.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>

namespace py = pybind11;

namespace {
bool dense_storage_contains(const at::Tensor& tensor, uint64_t address,
                            uint64_t elements, uint64_t element_bytes) {
    // Empty operands preserve the Python validator's unconditional success.
    if (elements == 0) return true;
    if (address == 0 || address % element_bytes != 0) return false;
    const auto storage = tensor.storage();
    const uint64_t base = reinterpret_cast<uintptr_t>(storage.data_ptr().get());
    // Widen the entire envelope, including its one-past-end address. This is
    // the same <= 2^64 policy as the original Python integer calculation.
    using Wide = unsigned __int128;
    const Wide end = Wide(address) + Wide(elements) * element_bytes;
    const Wide limit = Wide(1) << 64;
    return base <= address && end <= Wide(base) + storage.nbytes() && end <= limit;
}

bool vector_i32(const at::Tensor& tensor) {
    return tensor.dim() == 1 && tensor.scalar_type() == at::kInt &&
           tensor.stride(0) == 1;
}

bool dense_kv(const at::Tensor& tensor) {
    return tensor.dim() == 2 && tensor.size(1) == 512 &&
           tensor.scalar_type() == at::kBFloat16 &&
           tensor.stride(0) == 512 && tensor.stride(1) == 1;
}

py::object validate(const at::Tensor& query, const at::Tensor& prefix,
                    const at::Tensor& prefix_ids, const at::Tensor& prefix_ptr,
                    const at::Tensor& extend, const at::Tensor& extend_ids,
                    const at::Tensor& extend_ptr,
                    const std::optional<at::Tensor>& sink,
                    const std::optional<at::Tensor>& output,
                    double scale, py::object query_device) {
    constexpr int64_t I32_END = int64_t(1) << 31;
    if (!query.is_cuda() || query.dim() != 3 ||
        query.scalar_type() != at::kBFloat16 ||
        query.size(0) < 1 || query.size(0) >= I32_END ||
        query.size(1) != 64 || query.size(2) != 512 ||
        query.stride(0) != 32768 || query.stride(1) != 512 || query.stride(2) != 1)
        return py::none();
    const int64_t tokens = query.size(0);
    if (!dense_kv(prefix) || !dense_kv(extend) ||
        prefix.size(0) < 0 || prefix.size(0) >= I32_END ||
        extend.size(0) < 0 || extend.size(0) >= I32_END)
        return py::none();
    if (!vector_i32(prefix_ids) || !vector_i32(prefix_ptr) ||
        !vector_i32(extend_ids) || !vector_i32(extend_ptr) ||
        prefix_ptr.size(0) != tokens + 1 || extend_ptr.size(0) != tokens + 1)
        return py::none();
    if (sink && (sink->dim() != 1 || sink->size(0) != 64 ||
                 sink->scalar_type() != at::kFloat || !sink->is_contiguous()))
        return py::none();
    if (output && (output->sizes() != query.sizes() ||
                   output->scalar_type() != at::kBFloat16 ||
                   output->strides() != query.strides()))
        return py::none();
    if (!std::isfinite(static_cast<float>(scale))) return py::none();

    const auto device = query.device();
    const std::array<const at::Tensor*, 9> tensors = {
        &query, &prefix, &extend, sink ? &*sink : nullptr,
        output ? &*output : nullptr, &prefix_ptr, &prefix_ids, &extend_ptr, &extend_ids};
    const std::array<uint64_t, 9> elements = {
        uint64_t(tokens) * 32768, uint64_t(prefix.size(0)) * 512,
        uint64_t(extend.size(0)) * 512, 64, uint64_t(tokens) * 32768,
        uint64_t(tokens + 1), uint64_t(prefix_ids.size(0)),
        uint64_t(tokens + 1), uint64_t(extend_ids.size(0))};
    constexpr std::array<uint64_t, 9> element_bytes = {2, 2, 2, 4, 2, 4, 4, 4, 4};
    py::tuple addresses(9);
    for (size_t index = 0; index < tensors.size(); ++index) {
        const auto* tensor = tensors[index];
        if (tensor && tensor->device() != device) return py::none();
        const uint64_t address = tensor ? reinterpret_cast<uintptr_t>(tensor->data_ptr()) : 0;
        if (tensor && !dense_storage_contains(*tensor, address, elements[index], element_bytes[index]))
            return py::none();
        addresses[index] = py::int_(address);
    }
    // Only shapes/strides/device and this call's addresses leave the helper.
    // No Tensor owner is held by the returned metadata or any module cache.
    auto metadata = py::make_tuple(
        py::make_tuple(tokens, 64, 512), py::make_tuple(32768, 512, 1),
        py::make_tuple(prefix.size(0), 512), py::make_tuple(extend.size(0), 512),
        py::make_tuple(512, 1), query_device);
    return py::make_tuple(metadata, addresses);
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("validate", &validate);
    module.attr("metadata_only") = true;
    module.attr("gpu_launches") = 0;
}
"""

_BUILD_RECEIPT = None


@functools.lru_cache(maxsize=1)
def build_main112_metadata_extension():
    """Build/load one content-keyed host module; keep cold time outside timing."""
    global _BUILD_RECEIPT
    from torch.utils.cpp_extension import load_inline

    started = time.perf_counter()
    source_sha = hashlib.sha256(_CPP_SOURCE.encode()).hexdigest()
    module = load_inline(
        name="aiter_flydsl_main112_metadata_" + source_sha[:16],
        cpp_sources=_CPP_SOURCE,
        functions=None,
        with_cuda=False,
        extra_cflags=["-O3"],
        no_implicit_headers=True,
        verbose=False,
    )
    _BUILD_RECEIPT = {
        "module": module.__name__,
        "module_file": str(Path(module.__file__).resolve()),
        "module_sha256": hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest(),
        "cpp_source_sha256": source_sha,
        "build_or_load_ms": 1000 * (time.perf_counter() - started),
        "with_cuda": False,
        "metadata_only": bool(module.metadata_only),
        "gpu_launches": int(module.gpu_launches),
        "live_argument_cache": False,
    }
    return module


def main112_metadata_build_receipt():
    """Return build evidence without initializing a runtime or invoking the GPU."""
    return None if _BUILD_RECEIPT is None else dict(_BUILD_RECEIPT)
