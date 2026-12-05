// lamport_ipc.cpp -- pybind11 module (_lamport_ipc) for the Gluon push
// probe (gluon_lamport.py). 2026-11-15.
//
// Same exchange as trms_ipc.cpp's FusedIpcBuffer, but the allocation is
// UNCACHED device memory (hipExtMallocWithFlags + hipDeviceMallocUncached)
// filled with one byte value. A receiver polls its own inbox with plain loads;
// on gfx950 only uncached memory makes peers' XGMI stores visible to those
// loads without cache maintenance (Gluon CDNA4 cache hints never affect
// coherence). aiter's gfx9 Lamport kernels use the same kind of inbox.
//
//   UncachedIpcBuffer(rank, nGPU, bytes, fill_byte, device)
//     rank: position in the group; device: local HIP ordinal (they differ
//     e.g. for a group on devices 4-7, or one visible GPU per process)
//     .exchange(gloo_group)   collective
//     .get_peer_bases_cpu()   int64 CPU tensor[nGPU]
//     .local_view()           uint8 CUDA tensor over the local allocation

#include <hip/hip_runtime.h>
#include <pybind11/pybind11.h>
#include <torch/extension.h>

#include <cstring>
#include <stdexcept>
#include <vector>

#include "hip_check.h"

namespace py = pybind11;

class UncachedIpcBuffer {
public:
    UncachedIpcBuffer(int rank, int nGPU, size_t bytes, int fill, int device)
        : rank_(rank), dev_(device), nGPU_(nGPU), bytes_(bytes)
    {
        HIP_CALL(hipSetDevice(dev_));
        // >= 2 MiB (coarse grained) so the IPC handle always exports, as aiter's
        // own Lamport buffer (custom_all_reduce.py); small uncached
        // allocations can fail to export
        constexpr size_t granularity = 2 * 1024 * 1024;
        bytes_ = ((bytes_ + granularity - 1) / granularity) * granularity;
        HIP_CALL(hipExtMallocWithFlags(&base_, bytes_, hipDeviceMallocUncached));
        HIP_CALL(hipMemset(base_, fill, bytes_));
        HIP_CALL(hipDeviceSynchronize());
    }

    ~UncachedIpcBuffer()
    {
        (void)hipSetDevice(dev_);
        for (int r = 0; r < (int)peers_.size(); ++r)
            if (r != rank_ && peers_[r]) (void)hipIpcCloseMemHandle(peers_[r]);
        if (base_) (void)hipFree(base_);
    }

    UncachedIpcBuffer(const UncachedIpcBuffer&) = delete;
    UncachedIpcBuffer& operator=(const UncachedIpcBuffer&) = delete;

    void exchange(py::object& gloo_group)
    {
        if (!peers_.empty()) return;
        HIP_CALL(hipSetDevice(dev_));
        hipIpcMemHandle_t h;
        HIP_CALL(hipIpcGetMemHandle(&h, base_));
        const int n = (int)sizeof(h);
        auto opts = torch::TensorOptions().dtype(torch::kByte).device(at::kCPU);
        at::Tensor mine = at::empty(n, opts);
        std::memcpy(mine.data_ptr(), &h, n);
        std::vector<at::Tensor> all(nGPU_);
        py::list lst;
        for (int i = 0; i < nGPU_; ++i) {
            all[i] = at::empty_like(mine);
            lst.append(all[i]);
        }
        py::module::import("torch.distributed").attr("all_gather")(
            lst, mine, py::arg("group") = gloo_group, py::arg("async_op") = false);
        peers_.assign(nGPU_, nullptr);
        for (int r = 0; r < nGPU_; ++r) {
            if (r == rank_) { peers_[r] = base_; continue; }
            hipIpcMemHandle_t ph;
            std::memcpy(&ph, all[r].data_ptr(), n);
            HIP_CALL(hipIpcOpenMemHandle(&peers_[r], ph, hipIpcMemLazyEnablePeerAccess));
        }
    }

    at::Tensor get_peer_bases_cpu() const
    {
        if (peers_.empty()) throw std::runtime_error("call exchange() first");
        auto t = at::empty(nGPU_, torch::TensorOptions().dtype(torch::kInt64));
        auto a = t.accessor<int64_t, 1>();
        for (int r = 0; r < nGPU_; ++r) a[r] = (int64_t)(uintptr_t)peers_[r];
        return t;
    }

    at::Tensor local_view() const
    {
        auto opts = torch::TensorOptions().dtype(torch::kByte).device(torch::kCUDA, dev_);
        return torch::from_blob(base_, {(int64_t)bytes_}, opts);
    }

private:
    int rank_, dev_, nGPU_;
    size_t bytes_;
    void* base_ = nullptr;
    std::vector<void*> peers_;
};

PYBIND11_MODULE(_lamport_ipc, m)
{
    py::class_<UncachedIpcBuffer>(m, "UncachedIpcBuffer", py::module_local())
        .def(py::init<int, int, size_t, int, int>(), py::arg("rank"), py::arg("nGPU"),
             py::arg("bytes"), py::arg("fill"), py::arg("device"))
        .def("exchange", &UncachedIpcBuffer::exchange, py::arg("gloo_group"))
        .def("get_peer_bases_cpu", &UncachedIpcBuffer::get_peer_bases_cpu)
        .def("local_view", &UncachedIpcBuffer::local_view, py::keep_alive<0, 1>());
}
